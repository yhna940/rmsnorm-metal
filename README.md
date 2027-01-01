# rmsnorm-metal

RMSNorm for Apple silicon (PyTorch MPS) with a backward pass and `torch.compile` support, as a drop-in for the
RMSNorm layers of transformers (Llama, Qwen3, ...).

## Install and use

```bash
pip install torch kernels
```

```python
import torch
from kernels import get_kernel

# trust_remote_code: yhna is not a trusted kernel publisher on the Hub.
kernel = get_kernel("yhna/rmsnorm-metal", version=0, trust_remote_code=True)

x = torch.randn(1, 1024, 2048, device="mps", dtype=torch.bfloat16)
weight = torch.ones(2048, device="mps", dtype=torch.bfloat16)
y = kernel.rms_norm(x, weight, eps=1e-6)
```

Needs macOS 26 or later. Use in a transformers model, and building from source:
**[yhna940.github.io/rmsnorm-metal](https://yhna940.github.io/rmsnorm-metal/)**

## Numbers

Time saved against the stock eager model (M4, torch 2.16, bf16):

| | forward 1x1024 | train step 2x512 | decode |
|---|---|---|---|
| qwen3-0.6b shape | 10.2% | 8.1% | 4.9% |
| llama-1b shape | 3.2% | 3.3% | 0.8% (within noise) |

With the whole model under `torch.compile` there is no gain.
[Why, and all other benchmarks](https://yhna940.github.io/rmsnorm-metal/benchmarks/).

## License

Apache-2.0
