---
library_name: kernels
license: apache-2.0
tags:
  - kernel
  - metal
---

# rmsnorm-metal

RMSNorm for Apple silicon (PyTorch MPS) with a backward pass and `torch.compile` support, as a drop-in for the
RMSNorm layers of transformers (Llama, Qwen3, ...).

## How to use

```python
# pip install -U kernels
import torch
from kernels import get_kernel

# trust_remote_code: yhna is not a trusted kernel publisher on the Hub.
kernel = get_kernel("yhna/rmsnorm-metal", version=0, trust_remote_code=True)

x = torch.randn(1, 1024, 2048, device="mps", dtype=torch.bfloat16)
weight = torch.ones(2048, device="mps", dtype=torch.bfloat16)
y = kernel.rms_norm(x, weight, eps=1e-6)
```

Builds are available for torch 2.10, 2.15 and 2.16, and need macOS 26 or later.

## Available functions

- `rms_norm`
- `rms_norm_backward`

## Available layers

- `RMSNorm`

## Links

- [Documentation and benchmarks](https://yhna940.github.io/rmsnorm-metal/)
- [Source](https://github.com/yhna940/rmsnorm-metal)
