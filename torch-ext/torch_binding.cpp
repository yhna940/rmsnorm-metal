#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/csrc/autograd/autograd_not_implemented_fallback.h>
#include <torch/library.h>
#include <torch/torch.h>

#include "registration.h"
#include "torch_binding.h"

// Two functional ops, with Meta and Autograd kernels in C++: eager calls carry
// no Python overhead, and torch.compile traces them like built-in ops.

namespace {

using at::Tensor;

template <typename Sig>
c10::TypedOperatorHandle<Sig> find_op(const char *name) {
  return c10::Dispatcher::singleton().findSchemaOrThrow(name, "").typed<Sig>();
}

Tensor call_rms_norm(const Tensor &x, const Tensor &weight, double eps) {
  static auto op = find_op<Tensor(const Tensor &, const Tensor &, double)>(
      STRINGIFY(TORCH_EXTENSION_NAME) "::rms_norm");
  return op.call(x, weight, eps);
}

std::tuple<Tensor, Tensor> call_rms_norm_backward(const Tensor &grad, const Tensor &x,
                                                  const Tensor &weight, double eps) {
  static auto op =
      find_op<std::tuple<Tensor, Tensor>(const Tensor &, const Tensor &, const Tensor &, double)>(
          STRINGIFY(TORCH_EXTENSION_NAME) "::rms_norm_backward");
  return op.call(grad, x, weight, eps);
}

// Shape checks live here so that they also run on fake tensors.
void check(const Tensor &x, const Tensor &weight) {
  TORCH_CHECK(x.dim() >= 1 && weight.dim() == 1, "rms_norm: x needs at least 1 dim, weight exactly 1");
  TORCH_SYM_CHECK(x.sym_size(-1).sym_eq(weight.sym_size(0)),
                  "rms_norm: the last dim of x must match the size of weight");
}

Tensor rms_norm_meta(const Tensor &x, const Tensor &weight, double eps) {
  check(x, weight);
  return at::empty_symint(x.sym_sizes(),
                          x.options().dtype(at::promote_types(x.scalar_type(), weight.scalar_type())));
}

std::tuple<Tensor, Tensor> rms_norm_backward_meta(const Tensor &grad, const Tensor &x,
                                                  const Tensor &weight, double eps) {
  check(x, weight);
  return {at::empty_symint(x.sym_sizes(), x.options()),
          at::empty_symint(weight.sym_sizes(), weight.options())};
}

struct RMSNormFunction : public torch::autograd::Function<RMSNormFunction> {
  static Tensor forward(torch::autograd::AutogradContext *ctx, const Tensor &x,
                        const Tensor &weight, double eps) {
    at::AutoDispatchBelowADInplaceOrView guard;
    ctx->save_for_backward({x, weight});
    ctx->saved_data["eps"] = eps;
    return call_rms_norm(x, weight, eps);
  }

  static torch::autograd::variable_list backward(torch::autograd::AutogradContext *ctx,
                                                 torch::autograd::variable_list grads) {
    if (!grads[0].defined()) return {Tensor(), Tensor(), Tensor()};
    auto saved = ctx->get_saved_variables();
    auto [dx, dweight] =
        call_rms_norm_backward(grads[0], saved[0], saved[1], ctx->saved_data["eps"].toDouble());
    return {dx, dweight, Tensor()};
  }
};

Tensor rms_norm_autograd(const Tensor &x, const Tensor &weight, double eps) {
  const bool needs_graph =
      (at::GradMode::is_enabled() && (x.requires_grad() || weight.requires_grad())) ||
      x._fw_grad(0).defined() || weight._fw_grad(0).defined();
  if (needs_graph) return RMSNormFunction::apply(x, weight, eps);
  at::AutoDispatchBelowADInplaceOrView guard;
  return call_rms_norm(x, weight, eps);
}

}  // namespace

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
  ops.def("rms_norm(Tensor x, Tensor weight, float eps) -> Tensor",
          {at::Tag::pt2_compliant_tag});
  ops.def(
      "rms_norm_backward(Tensor grad, Tensor x, Tensor weight, float eps) -> (Tensor, Tensor)",
      {at::Tag::pt2_compliant_tag});
#if defined(METAL_KERNEL)
  ops.impl("rms_norm", torch::kMPS, &rms_norm_mps);
  ops.impl("rms_norm_backward", torch::kMPS, &rms_norm_backward_mps);
#endif
  ops.impl("rms_norm", torch::kMeta, &rms_norm_meta);
  ops.impl("rms_norm_backward", torch::kMeta, &rms_norm_backward_meta);
  ops.impl("rms_norm", torch::kAutograd, &rms_norm_autograd);
  // Double backward raises instead of returning silently wrong gradients.
  ops.impl("rms_norm_backward", torch::kAutograd, torch::autograd::autogradNotImplementedFallback());
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
