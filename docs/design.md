# Design

## Numerics

The kernel follows the eager `LlamaRMSNorm` / `Qwen3RMSNorm` step by step, including where values are rounded:

```
n = (x * rsqrt(mean(x^2) + eps)).to(x.dtype)     # computed in fp32
y = weight * n                                   # in promote(x, weight)
```

With `gn = grad * weight` and `r = rsqrt(mean(x^2) + eps)`, the backward is:

```
dx      = r * gn - x * r^3 * mean(gn * x)
dweight = sum over rows of grad * n
```

## Forward

Each row is one threadgroup. Its threads add up the squares with `simd_sum`, combine the simdgroup sums in
threadgroup memory, and then write the scaled row.

The host picks the number of simdgroups per row. With many rows, one simdgroup per 512 elements keeps the GPU
busy. With fewer than 128 threadgroups, as in decoding, it uses one per 128 elements, because otherwise most of
the GPU would be idle. The limit is 16.

## Backward

The backward reads `x` again and needs nothing saved from the forward except its inputs. Rows are grouped into
blocks of up to 64, aiming for 256 threadgroups:

1. Each block computes the two sums per row, writes `dx`, and writes its own partial sum of `dweight`.
2. A second kernel adds up the partial sums.

The partial sums are added in a fixed order, without atomics, so gradients are the same on every run. They are
added in groups of 16 to keep the rounding error down.

## Accuracy

Measured against fp64:

- Outputs and `dx` match eager or are slightly closer to fp64.
- `dweight` is closer than eager in fp16 and bf16.
- `dweight` in fp32 has about 1.13 times the mean error of eager at 2048 rows (4.6e-6 against 4.05e-6).

## PyTorch integration

Both functions are registered operators with MPS, Meta and Autograd implementations. The Meta versions are
what lets `torch.compile` trace them without graph breaks. Kernels are encoded on torch's current MPS stream,
so they run in order with the rest of the model and need no extra synchronization.
