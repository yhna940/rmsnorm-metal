# Benchmarks

Measured on an M4 with 16 GB, macOS 27.2, transformers 5.27.1, kernels 0.19.3. Variants alternate within every
round and the tables show medians. The raw data is in
[`bench/`](https://github.com/yhna940/rmsnorm-metal/tree/main/bench).

## End to end

Models with the real shapes and random weights, bf16, torch 2.16, 6 rounds. Savings are against the stock model in
the same round, with the lowest and highest round in brackets.

### Eager

| Model | Case | Stock | This kernel | Time saved | mlx-rmsnorm saves |
|---|---|---|---|---|---|
| qwen3-0.6b | forward 1x1024 | 378.1 ms | 339.3 ms | 10.2% (10.1 to 10.5) | 9.1% |
| qwen3-0.6b | train step 2x512 | 1630.2 ms | 1496.9 ms | 8.1% (8.0 to 8.4) | no backward |
| qwen3-0.6b | decode, per token | 15.4 ms | 14.6 ms | 4.9% (4.6 to 5.2) | 4.2% |
| llama-1b | forward 1x1024 | 630.2 ms | 610.1 ms | 3.2% (3.1 to 3.2) | 3.0% |
| llama-1b | train step 2x512 | 2537.3 ms | 2452.4 ms | 3.3% (3.3 to 3.4) | no backward |
| llama-1b | decode, per token | 24.9 ms | 24.7 ms | 0.8% (-0.3 to 1.1) | 0.9% |

For llama decoding the range includes zero, so that saving is within the noise. `mlx-rmsnorm` is
`kernels-community/mlx-rmsnorm`, which has no backward.

### Whole model under torch.compile

| Model | Case | Stock | This kernel | Time saved |
|---|---|---|---|---|
| qwen3-0.6b | forward 1x1024 | 353.0 ms | 352.8 ms | 0.1% (-0.1 to 0.1) |
| qwen3-0.6b | train step 2x512 | 1422.2 ms | 1424.0 ms | -0.1% (-0.2 to 0.1) |
| llama-1b | forward 1x1024 | 617.8 ms | 617.0 ms | 0.1% (0.1 to 0.2) |
| llama-1b | train step 2x512 | 2409.0 ms | 2401.4 ms | 0.3% (0.2 to 0.5) |

No gain: [Limits](limits.md#no-gain-under-torchcompile) explains why. Decoding was not measured compiled.

## Micro

One RMSNorm call, torch 2.16. Times in ms, and how many times faster this kernel is than each alternative.
"Compiled" is the eager layer under `torch.compile`.

### bf16, forward

| Shape | This kernel | vs eager | vs compiled | vs mlx-rmsnorm |
|---|---|---|---|---|
| (1, 1, 1024) | 0.011 | 2.28x | 1.42x | 4.36x |
| (8, 1, 2048) | 0.013 | 2.17x | 1.13x | 3.74x |
| (1, 1024, 1024) | 0.055 | 5.21x | 1.41x | 1.30x |
| (1, 1024, 2048) | 0.090 | 8.09x | 1.03x | 1.23x |
| (2, 512, 1024) | 0.054 | 5.60x | 1.38x | 1.21x |
| (2, 512, 2048) | 0.087 | 8.41x | 1.06x | 1.27x |
| (4, 512, 1024) | 0.086 | 8.25x | 1.30x | 1.27x |
| (4, 512, 2048) | 0.193 | 7.65x | 1.01x | 1.32x |
| (2, 512, 4096) | 0.201 | 7.43x | 1.00x | 1.29x |
| (1, 512, 8192) | 0.203 | 7.47x | 0.96x | 1.29x |

### bf16, forward and backward

| Shape | This kernel | vs eager | vs compiled |
|---|---|---|---|
| (1, 1, 1024) | 0.036 | 2.64x | 1.41x |
| (8, 1, 2048) | 0.041 | 2.41x | 1.30x |
| (1, 1024, 1024) | 0.189 | 5.61x | 1.26x |
| (1, 1024, 2048) | 0.382 | 6.19x | 1.42x |
| (2, 512, 1024) | 0.199 | 5.39x | 1.19x |
| (2, 512, 2048) | 0.382 | 6.18x | 1.38x |
| (4, 512, 1024) | 0.384 | 6.13x | 1.43x |
| (4, 512, 2048) | 0.696 | 7.07x | 1.54x |
| (2, 512, 4096) | 0.682 | 7.22x | 1.59x |
| (1, 512, 8192) | 0.690 | 7.14x | 1.17x |

### fp32, forward

| Shape | This kernel | vs eager | vs compiled | vs mlx-rmsnorm |
|---|---|---|---|---|
| (1, 1, 1024) | 0.009 | 2.03x | 1.71x | 5.84x |
| (8, 1, 2048) | 0.009 | 2.17x | 1.64x | 5.09x |
| (1, 1024, 1024) | 0.087 | 2.71x | 1.04x | 1.17x |
| (1, 1024, 2048) | 0.191 | 2.95x | 1.01x | 1.29x |
| (2, 512, 1024) | 0.082 | 2.79x | 1.09x | 1.19x |
| (2, 512, 2048) | 0.193 | 2.92x | 1.00x | 1.28x |
| (4, 512, 1024) | 0.195 | 3.05x | 1.01x | 1.27x |
| (4, 512, 2048) | 0.368 | 3.17x | 1.00x | 1.40x |
| (2, 512, 4096) | 0.369 | 3.20x | 0.99x | 1.40x |
| (1, 512, 8192) | 0.371 | 3.20x | 1.00x | 1.40x |

### fp32, forward and backward

| Shape | This kernel | vs eager | vs compiled |
|---|---|---|---|
| (1, 1, 1024) | 0.028 | 2.68x | 1.73x |
| (8, 1, 2048) | 0.032 | 2.57x | 1.68x |
| (1, 1024, 1024) | 0.354 | 2.97x | 1.13x |
| (1, 1024, 2048) | 0.629 | 3.61x | 1.28x |
| (2, 512, 1024) | 0.331 | 3.26x | 1.16x |
| (2, 512, 2048) | 0.630 | 3.61x | 1.18x |
| (4, 512, 1024) | 0.660 | 3.50x | 1.28x |
| (4, 512, 2048) | 1.244 | 3.69x | 1.32x |
| (2, 512, 4096) | 1.128 | 4.09x | 1.44x |
| (1, 512, 8192) | 1.105 | 4.17x | 1.26x |

## Micro on other torch versions

The range over the same 10 shapes, bf16 and fp32 together:

| torch | Case | vs eager | vs compiled | vs mlx-rmsnorm |
|---|---|---|---|---|
| 2.16 | forward | 2.03 to 8.41x | 0.96 to 1.71x | 1.17 to 5.84x |
| 2.16 | forward and backward | 2.41 to 7.22x | 1.13 to 1.73x | - |
| 2.15 | forward | 2.45 to 13.61x | 0.98 to 1.48x | 1.07 to 4.00x |
| 2.15 | forward and backward | 3.02 to 11.72x | 1.20 to 2.17x | - |
| 2.10 | forward | 3.99 to 15.13x | 0.98 to 1.99x | 0.92 to 5.69x |
| 2.10 | forward and backward | 4.87 to 12.16x | 1.22 to 2.26x | - |

The gain over eager is larger on older versions because eager itself is slower there. The time of this kernel is
about the same.
