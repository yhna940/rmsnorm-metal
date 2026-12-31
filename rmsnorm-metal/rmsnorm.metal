// RMSNorm forward and backward with the numerics of transformers' eager
// LlamaRMSNorm / Qwen3RMSNorm:
//
//   n = (x * rsqrt(mean(x^2) + eps)).to(x.dtype)     (computed in fp32)
//   y = weight * n                                   (in promote(x, weight))
//
// x is contiguous (rows, hidden). Each row (forward) or block of rows (backward)
// is one threadgroup; the host picks its number of simdgroups from the row length
// and count. Lane t handles elements t, t + lanes, t + 2 * lanes, ...
//
// Self-contained (no project headers), so it can also be compiled at runtime.

#include <metal_stdlib>
using namespace metal;

// Must match RMSNormParams in rmsnorm_metal.mm.
struct RMSNormParams {
  uint rows;
  uint hidden;
  uint block;    // backward: rows per threadgroup
  uint nblocks;  // backward: number of threadgroups
  float eps;
};

template <typename T, typename W, typename O>
kernel void rms_norm_fwd(device const T *x_ [[buffer(0)]],
                         device const W *weight [[buffer(1)]],
                         device O *out_ [[buffer(2)]],
                         constant RMSNormParams &p [[buffer(3)]],
                         threadgroup float *sums [[threadgroup(0)]],
                         uint row [[threadgroup_position_in_grid]],
                         uint lane [[thread_position_in_threadgroup]],
                         uint lanes [[threads_per_threadgroup]],
                         uint simd_lane [[thread_index_in_simdgroup]],
                         uint simd_id [[simdgroup_index_in_threadgroup]],
                         uint nsimd [[simdgroups_per_threadgroup]]) {
  device const T *x = x_ + ulong(row) * p.hidden;
  device O *out = out_ + ulong(row) * p.hidden;
  float s = 0.0f;
  for (uint h = lane; h < p.hidden; h += lanes) {
    const float v = float(x[h]);
    s += v * v;
  }
  s = simd_sum(s);
  if (nsimd > 1) {
    if (simd_lane == 0) sums[simd_id] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = 0.0f;
    for (uint i = 0; i < nsimd; ++i) s += sums[i];
  }
  const float r = rsqrt(s / float(p.hidden) + p.eps);
  for (uint h = lane; h < p.hidden; h += lanes) {
    out[h] = O(float(weight[h]) * float(T(float(x[h]) * r)));
  }
}

// With gn = g * weight (gradient of n) and r = rsqrt(mean(x^2) + eps):
//   dx      = r * gn - x * r^3 * mean(gn * x)
//   dweight = sum over rows of g * n
// dweight is written as one partial sum per block and reduced by
// rms_norm_bwd_reduce in a fixed order, so it is deterministic.
template <typename T, typename W, typename O>
kernel void rms_norm_bwd(device const O *g_ [[buffer(0)]],
                         device const T *x_ [[buffer(1)]],
                         device const W *weight [[buffer(2)]],
                         device T *dx_ [[buffer(3)]],
                         device float *partial_ [[buffer(4)]],
                         constant RMSNormParams &p [[buffer(5)]],
                         threadgroup float2 *sums [[threadgroup(0)]],
                         threadgroup float2 *coef [[threadgroup(1)]],
                         uint blk [[threadgroup_position_in_grid]],
                         uint lane [[thread_position_in_threadgroup]],
                         uint lanes [[threads_per_threadgroup]],
                         uint simd_lane [[thread_index_in_simdgroup]],
                         uint simd_id [[simdgroup_index_in_threadgroup]],
                         uint nsimd [[simdgroups_per_threadgroup]]) {
  const uint first = blk * p.block;
  const uint n = min(p.block, p.rows - first);
  const ulong base = ulong(first) * p.hidden;
  device const O *g = g_ + base;
  device const T *x = x_ + base;
  device T *dx = dx_ + base;
  device float *partial = partial_ + ulong(blk) * p.hidden;

  for (uint i = 0; i < n; ++i) {
    float sxx = 0.0f, sgx = 0.0f;
    for (uint h = lane; h < p.hidden; h += lanes) {
      const float v = float(x[i * p.hidden + h]);
      sxx += v * v;
      sgx += float(T(float(g[i * p.hidden + h]) * float(weight[h]))) * v;
    }
    const float2 s = simd_sum(float2(sxx, sgx));
    if (simd_lane == 0) sums[i * nsimd + simd_id] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = lane; i < n; i += lanes) {
    float2 s = 0.0f;
    for (uint k = 0; k < nsimd; ++k) s += sums[i * nsimd + k];
    s /= float(p.hidden);
    const float r = rsqrt(s.x + p.eps);
    coef[i] = float2(r, r * r * r * s.y);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint h = lane; h < p.hidden; h += lanes) {
    const float w = float(weight[h]);
    float dw = 0.0f;
    for (uint i = 0; i < n; ++i) {
      const float2 k = coef[i];
      const float v = float(x[i * p.hidden + h]);
      const float gv = float(g[i * p.hidden + h]);
      dx[i * p.hidden + h] = T(k.x * float(T(gv * w)) - k.y * v);
      dw += gv * float(T(v * k.x));
    }
    partial[h] = dw;
  }
}

template <typename W>
kernel void rms_norm_bwd_reduce(device const float *partial [[buffer(0)]],
                                device W *dweight [[buffer(1)]],
                                constant RMSNormParams &p [[buffer(2)]],
                                uint h [[thread_position_in_grid]]) {
  // Two levels, to keep the rounding error below that of one long running sum.
  float s = 0.0f;
  for (uint i = 0; i < p.nblocks; i += 16) {
    float t = 0.0f;
    for (uint j = i; j < min(i + 16, p.nblocks); ++j) t += partial[ulong(j) * p.hidden + h];
    s += t;
  }
  dweight[h] = W(s);
}

// Names are <kernel>_<x dtype>_<weight dtype>; O is their promoted type.
#define INST(T, TN, W, WN, O)                                                             \
  template [[host_name("rms_norm_fwd_" #TN "_" #WN)]] kernel void rms_norm_fwd<T, W, O>(  \
      device const T *, device const W *, device O *, constant RMSNormParams &,           \
      threadgroup float *, uint, uint, uint, uint, uint, uint);                                                                        \
  template [[host_name("rms_norm_bwd_" #TN "_" #WN)]] kernel void rms_norm_bwd<T, W, O>(  \
      device const O *, device const T *, device const W *, device T *, device float *,   \
      constant RMSNormParams &, threadgroup float2 *, threadgroup float2 *, uint, uint,   \
      uint, uint, uint, uint);
#define INST_REDUCE(W, WN)                                                                \
  template [[host_name("rms_norm_bwd_reduce_" #WN)]] kernel void rms_norm_bwd_reduce<W>(  \
      device const float *, device W *, constant RMSNormParams &, uint);

INST(float, f32, float, f32, float)
INST(float, f32, half, f16, float)
INST(float, f32, bfloat, bf16, float)
INST(half, f16, float, f32, float)
INST(half, f16, half, f16, half)
INST(half, f16, bfloat, bf16, float)
INST(bfloat, bf16, float, f32, float)
INST(bfloat, bf16, half, f16, float)
INST(bfloat, bf16, bfloat, bf16, bfloat)
INST_REDUCE(float, f32)
INST_REDUCE(half, f16)
INST_REDUCE(bfloat, bf16)
