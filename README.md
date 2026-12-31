---
license: apache-2.0
tags:
  - kernel
  - metal
---

## RMSNorm (Metal)

RMSNorm for Apple silicon (MPS) with a backward pass and `torch.compile` support. Drop-in for the
`RMSNorm` layers of transformers (Llama, Qwen3, ...): fp32 / fp16 / bf16 inputs and weights in any
combination, any leading dims, math and accumulation in fp32, deterministic gradients.

- `layers.RMSNorm`: `can_torch_compile = True`, `has_backward = True`, uses `weight` and `variance_epsilon`
- `rms_norm(x, weight, eps)` and `rms_norm_backward(grad, x, weight, eps)`

Not supported: double backward (raises), `vmap` / `torch.func` transforms.

## Numbers

M4 (16 GB), macOS 27.2, torch 2.16, transformers 5.27.1, bf16, random weights. End to end is the time
saved against the stock model; the ceiling is the same model with RMSNorm replaced by `x * weight`.

| | forward 1x1024 | train step 2x512 | decode |
|---|---|---|---|
| qwen3-0.6b shape | 10.2% (ceiling 10.5%) | 8.1% (9.0%) | 4.9% (6.1%) |
| llama-1b shape | 3.2% (3.2%) | 3.3% (3.1%) | 0.8% (1.4%) |

With the whole model under `torch.compile` there is no gain (-0.1% to 0.3%): inductor already fuses the
stock RMSNorm. Micro benchmarks: `micro.json`.

## Development

```bash
pip install torch kernels transformers pytest ninja
python dev/build_local.py              # build without Nix, into ./build
python -m pytest -q tests
python dev/bench_micro.py
python dev/bench_e2e.py qwen3-0.6b     # add --compile for torch.compile
```

`kernel-builder build --variant torch216-metal-aarch64-darwin .` makes the release build; its output is
the `result` link. With that variant in `./build`, `RMSNORM_BACKEND=local` tests it instead.
