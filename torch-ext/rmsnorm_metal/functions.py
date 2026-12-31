import torch

from ._ops import ops


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """RMSNorm over the last dim: `weight * (x * rsqrt(mean(x^2) + eps))`, in fp32 internally.

    Differentiable in `x` and `weight`; works under `torch.compile`.
    """
    return ops.rms_norm(x, weight, eps)


def rms_norm_backward(
    grad: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gradients `(dx, dweight)` of `rms_norm` for the output gradient `grad`."""
    return ops.rms_norm_backward(grad, x, weight, eps)
