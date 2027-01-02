# rmsnorm-metal

RMSNorm for Apple silicon, running on PyTorch's MPS stream. It replaces the RMSNorm layers of transformers
models (Llama, Qwen3, ...) and gives the same results up to rounding.

- Forward and backward Metal kernels, so it works for training
- fp32, fp16 and bf16, in any combination of input and weight, with fp32 math inside
- Any leading dimensions, contiguous or not
- Works under `torch.compile(fullgraph=True)` without graph breaks

In eager mode it saves 3 to 10% of a forward pass or training step on the two models measured.
Under `torch.compile` it saves nothing: see [Limits](limits.md).

## The Mac kernel set

Each of these replaces one CUDA-only kernel that transformers loads from the Hub, or a layer it runs as PyTorch ops:

| Kernel | Replaces | Models |
|---|---|---|
| [rmsnorm-metal](https://yhna940.github.io/rmsnorm-metal/) | RMSNorm layers | Llama, Qwen3, ... |
| [gated-delta-metal](https://yhna940.github.io/gated-delta-metal/) | fla `chunk_gated_delta_rule`, `fused_recurrent_gated_delta_rule` | Qwen3.5, Qwen3-Next |
| [rmsnormgated-metal](https://yhna940.github.io/rmsnormgated-metal/) | fla `FusedRMSNormGated`, Mamba2's gated norm | Qwen3.5, Qwen3-Next, Mamba2 |
| [causal-conv1d-metal](https://yhna940.github.io/causal-conv1d-metal/) | `causal_conv1d_fn`, `causal_conv1d_update` | Mamba, Mamba2, Qwen3.5 |
| [mamba2-scan-metal](https://yhna940.github.io/mamba2-scan-metal/) | mamba_ssm `mamba_chunk_scan_combined`, `selective_state_update` | Mamba2 |
| [selective-scan-metal](https://yhna940.github.io/selective-scan-metal/) | mamba_ssm `selective_scan_fn`, `mamba_inner_fn` | Mamba |
| [rotary-metal](https://yhna940.github.io/rotary-metal/) | rotary embedding | Llama, Qwen3, ... |
| [flash-attn-metal](https://yhna940.github.io/flash-attn-metal/) | flash-attn `flash_attn_func`, `flash_attn_varlen_func` (training) | Llama, Qwen3, Mistral, ... |

## Install

```bash
pip install torch kernels
```

See the [support matrix](support.md) for the macOS and torch versions.

## Call the function

```python
import torch
from kernels import get_kernel

kernel = get_kernel("yhna/rmsnorm-metal", version=0, trust_remote_code=True)

x = torch.randn(1, 1024, 2048, device="mps", dtype=torch.bfloat16)
weight = torch.ones(2048, device="mps", dtype=torch.bfloat16)
y = kernel.rms_norm(x, weight, eps=1e-6)
```

`trust_remote_code=True` is needed because `yhna` is not a trusted kernel publisher on the Hub.

## Use it in a transformers model

```python
from kernels import LayerRepository, Mode, kernelize, use_kernel_mapping

repo = LayerRepository(
    "yhna/rmsnorm-metal", layer_name="RMSNorm", version=0, trust_remote_code=True
)
with use_kernel_mapping({"RMSNorm": {"mps": {Mode.INFERENCE: repo}}}):
    kernelize(model, mode=Mode.INFERENCE, device="mps")
```

For training, use `Mode.TRAINING` in both places and call `model.train()` first.

## API

| Name | Description |
|---|---|
| `rms_norm(x, weight, eps=1e-6)` | `weight * (x * rsqrt(mean(x^2) + eps))` over the last dimension. Differentiable in `x` and `weight`. |
| `rms_norm_backward(grad, x, weight, eps=1e-6)` | The gradients `(dx, dweight)` for the output gradient `grad`. |
| `layers.RMSNorm` | Layer for `kernelize`. Reads `weight` and `variance_epsilon` from the layer it replaces. |

The output has the promoted dtype of `x` and `weight`, like the transformers layer.

## Build from source

```bash
pip install torch kernels transformers pytest ninja
python dev/build_local.py              # without Nix, into ./build
python -m pytest -q tests
python dev/bench_micro.py
python dev/bench_e2e.py qwen3-0.6b     # add --compile for torch.compile
```

Release builds come from `kernel-builder build --variant torch216-metal-aarch64-darwin .`
