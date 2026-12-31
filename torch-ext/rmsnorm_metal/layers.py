import torch

from ._ops import ops


class RMSNorm(torch.nn.Module):
    """Drop-in forward for transformers' RMSNorm layers (`weight`, `variance_epsilon`)."""

    can_torch_compile = True
    has_backward = True

    weight: torch.Tensor
    variance_epsilon: float

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return ops.rms_norm(hidden_states, self.weight, self.variance_epsilon)
