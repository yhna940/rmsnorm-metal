#pragma once

#include <tuple>

#include <torch/torch.h>

at::Tensor rms_norm_mps(const at::Tensor &x, const at::Tensor &weight, double eps);

std::tuple<at::Tensor, at::Tensor> rms_norm_backward_mps(const at::Tensor &grad,
                                                         const at::Tensor &x,
                                                         const at::Tensor &weight, double eps);
