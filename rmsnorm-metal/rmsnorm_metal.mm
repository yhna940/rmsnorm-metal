// Metal (MPS) host side of the RMSNorm kernel. Kernels are encoded on torch's
// current MPS stream, so they are ordered with the rest of the model's work.
// Manual reference counting (no ARC), like the other Hub Metal kernels.

#include <torch/torch.h>

#include <ATen/mps/MPSDevice.h>
#include <ATen/mps/MPSStream.h>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <mutex>
#include <string>
#include <unordered_map>

#include "torch_binding.h"

#if defined(EMBEDDED_METALLIB_HEADER)
#include EMBEDDED_METALLIB_HEADER  // kernel-builder: the compiled metallib
#elif defined(RMSNORM_DEV_SOURCE)
#include "rmsnorm_metal_source.h"  // dev/build_local.py: the shader source as a string
#endif

namespace {

// Must match RMSNormParams in rmsnorm.metal.
struct RMSNormParams {
  uint32_t rows;
  uint32_t hidden;
  uint32_t block;
  uint32_t nblocks;
  float eps;
};

constexpr int64_t kMaxBlock = 64;
constexpr int64_t kTargetBlocks = 256;  // enough threadgroups to fill the GPU
constexpr int64_t kMaxSimds = 16;

// Simdgroups per threadgroup. With few threadgroups (decode) spread each row
// wider, or most of the GPU would be idle. Measured on M4.
NSUInteger simds_for(int64_t hidden, int64_t threadgroups) {
  return std::clamp<int64_t>(hidden / (threadgroups < 128 ? 128 : 512), 1, kMaxSimds);
}

id<MTLLibrary> library() {
  static id<MTLLibrary> lib = nil;
  static std::once_flag once;
  static std::string message;
  std::call_once(once, [] {
    id<MTLDevice> device = at::mps::MPSDevice::getInstance()->device();
    NSError *error = nil;
#if defined(EMBEDDED_METALLIB_HEADER)
    lib = EMBEDDED_METALLIB_NAMESPACE::createLibrary(device, &error);
#elif defined(RMSNORM_DEV_SOURCE)
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_1;  // bfloat
    opts.mathMode = MTLMathModeSafe;
    lib = [device newLibraryWithSource:[NSString stringWithUTF8String:rmsnorm_metal_source]
                               options:opts
                                 error:&error];
    [opts release];
#endif
    if (lib == nil && error != nil) message = error.localizedDescription.UTF8String;
  });
  TORCH_CHECK(lib != nil, "rms_norm: could not load the Metal library: ", message);
  return lib;
}

id<MTLComputePipelineState> pipeline(const std::string &name) {
  static std::unordered_map<std::string, id<MTLComputePipelineState>> cache;
  static std::mutex mu;
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(name);
  if (it != cache.end()) return it->second;
  id<MTLFunction> fn =
      [library() newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
  TORCH_CHECK(fn != nil, "rms_norm: no Metal function ", name);
  NSError *error = nil;
  id<MTLComputePipelineState> pso =
      [at::mps::MPSDevice::getInstance()->device() newComputePipelineStateWithFunction:fn
                                                                                 error:&error];
  [fn release];
  TORCH_CHECK(pso != nil, "rms_norm: pipeline ", name, " failed: ",
              error ? error.localizedDescription.UTF8String : "");
  cache[name] = pso;
  return pso;
}

const char *tag(at::ScalarType t) {
  switch (t) {
    case at::kFloat: return "f32";
    case at::kHalf: return "f16";
    case at::kBFloat16: return "bf16";
    default: TORCH_CHECK(false, "rms_norm: unsupported dtype ", t);
  }
  return "";
}

// Not called `bind`: ADL could then pick std::bind and silently bind nothing.
void set_tensor(id<MTLComputeCommandEncoder> enc, const at::Tensor &t, NSUInteger index) {
  [enc setBuffer:__builtin_bit_cast(id<MTLBuffer>, t.storage().data())
          offset:t.storage_offset() * t.element_size()
         atIndex:index];
}

RMSNormParams make_params(const at::Tensor &x, const at::Tensor &weight, double eps) {
  TORCH_CHECK(x.device().is_mps() && weight.device().is_mps(), "rms_norm: inputs must be on mps");
  TORCH_CHECK(x.dim() >= 1 && weight.dim() == 1 && x.size(-1) == weight.size(0),
              "rms_norm: the last dim of x must match the size of weight, got ", x.sizes(), " and ",
              weight.sizes());
  const int64_t hidden = weight.size(0);
  const int64_t rows = hidden == 0 ? 0 : x.numel() / hidden;
  // Offsets within a block of rows are 32-bit in the shader.
  TORCH_CHECK(rows <= INT32_MAX && hidden * kMaxBlock <= INT32_MAX, "rms_norm: input too large");
  RMSNormParams p{};
  p.rows = static_cast<uint32_t>(rows);
  p.hidden = static_cast<uint32_t>(hidden);
  p.block = static_cast<uint32_t>(
      std::clamp<int64_t>((rows + kTargetBlocks - 1) / kTargetBlocks, 1, kMaxBlock));
  p.nblocks = (p.rows + p.block - 1) / p.block;
  p.eps = static_cast<float>(eps);
  return p;
}

// Threadgroup memory lengths must be multiples of 16.
NSUInteger align16(NSUInteger n) { return (n + 15) & ~NSUInteger(15); }

// `n` threadgroups of `simds` simdgroups each.
void dispatch_simdgroups(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
                         NSUInteger n, NSUInteger simds) {
  const NSUInteger width = pso.threadExecutionWidth;
  simds = std::min(simds, pso.maxTotalThreadsPerThreadgroup / width);
  [enc dispatchThreadgroups:MTLSizeMake(n, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(simds * width, 1, 1)];
}

}  // namespace

at::Tensor rms_norm_mps(const at::Tensor &x_, const at::Tensor &weight_, double eps) {
  const RMSNormParams p = make_params(x_, weight_, eps);
  const at::Tensor x = x_.contiguous();
  const at::Tensor weight = weight_.contiguous();
  at::Tensor out = at::empty(
      x.sizes(), x.options().dtype(at::promote_types(x.scalar_type(), weight.scalar_type())));
  id<MTLComputePipelineState> pso = pipeline(std::string("rms_norm_fwd_") + tag(x.scalar_type()) +
                                             "_" + tag(weight.scalar_type()));
  if (p.rows == 0) return out;
  const NSUInteger simds = simds_for(p.hidden, p.rows);

  at::mps::MPSStream *stream = at::mps::getCurrentMPSStream();
  dispatch_sync(stream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      set_tensor(enc, x, 0);
      set_tensor(enc, weight, 1);
      set_tensor(enc, out, 2);
      [enc setBytes:&p length:sizeof(p) atIndex:3];
      [enc setThreadgroupMemoryLength:kMaxSimds * sizeof(float) atIndex:0];
      dispatch_simdgroups(enc, pso, p.rows, simds);
    }
  });
  return out;
}

std::tuple<at::Tensor, at::Tensor> rms_norm_backward_mps(const at::Tensor &grad_,
                                                         const at::Tensor &x_,
                                                         const at::Tensor &weight_, double eps) {
  const RMSNormParams p = make_params(x_, weight_, eps);
  const auto out_dtype = at::promote_types(x_.scalar_type(), weight_.scalar_type());
  TORCH_CHECK(grad_.device().is_mps() && grad_.sizes() == x_.sizes(),
              "rms_norm_backward: grad must be on mps with the shape of x");
  const at::Tensor grad = grad_.to(out_dtype).contiguous();
  const at::Tensor x = x_.contiguous();
  const at::Tensor weight = weight_.contiguous();
  const std::string wtag = tag(weight.scalar_type());
  id<MTLComputePipelineState> pso =
      pipeline(std::string("rms_norm_bwd_") + tag(x.scalar_type()) + "_" + wtag);
  id<MTLComputePipelineState> rpso = pipeline("rms_norm_bwd_reduce_" + wtag);
  at::Tensor dx = at::empty(x.sizes(), x.options());
  if (p.rows == 0) return {dx, at::zeros(weight.sizes(), weight.options())};
  at::Tensor dweight = at::empty(weight.sizes(), weight.options());
  const NSUInteger simds = simds_for(p.hidden, p.nblocks);
  // Returned to the MPS allocator after encoding; it keeps stream order.
  const at::Tensor partial = at::empty({p.nblocks, p.hidden}, x.options().dtype(at::kFloat));

  at::mps::MPSStream *stream = at::mps::getCurrentMPSStream();
  dispatch_sync(stream->queue(), ^{
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      [enc setComputePipelineState:pso];
      set_tensor(enc, grad, 0);
      set_tensor(enc, x, 1);
      set_tensor(enc, weight, 2);
      set_tensor(enc, dx, 3);
      set_tensor(enc, partial, 4);
      [enc setBytes:&p length:sizeof(p) atIndex:5];
      [enc setThreadgroupMemoryLength:p.block * kMaxSimds * 2 * sizeof(float) atIndex:0];
      [enc setThreadgroupMemoryLength:align16(p.block * 2 * sizeof(float)) atIndex:1];
      dispatch_simdgroups(enc, pso, p.nblocks, simds);

      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
      [enc setComputePipelineState:rpso];
      set_tensor(enc, partial, 0);
      set_tensor(enc, dweight, 1);
      [enc setBytes:&p length:sizeof(p) atIndex:2];
      [enc dispatchThreads:MTLSizeMake(p.hidden, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(
                                    std::min<NSUInteger>(p.hidden, rpso.maxTotalThreadsPerThreadgroup),
                                    1, 1)];
    }
  });
  return {dx, dweight};
}
