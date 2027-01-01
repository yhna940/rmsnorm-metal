# Profiling and bottlenecks

## How much can RMSNorm give?

Before looking at the kernel, it helps to know the most any RMSNorm kernel could save. To estimate that, the
benchmark also runs the model with every RMSNorm replaced by a plain `x * weight`:

| Time saved, eager bf16 | forward 1x1024 | train step 2x512 | decode |
|---|---|---|---|
| qwen3-0.6b, this kernel | 10.2% | 8.1% | 4.9% |
| qwen3-0.6b, `x * weight` | 10.5% | 9.0% | 6.1% |
| llama-1b, this kernel | 3.2% | 3.3% | 0.8% |
| llama-1b, `x * weight` | 3.2% | 3.1% | 1.4% |

The kernel is close to this estimate for forward and training, so a faster RMSNorm would hardly change the
model. The estimate is not a strict limit: for llama training the kernel measured slightly better.

Qwen3 gains more because it has more norms: 113 in 28 layers, since it also normalizes queries and keys.
The llama shape has 33 in 16 layers, and its matrix multiplications are larger.

## Where the time goes in the kernel

**Long inputs: memory.** At (4, 512, 2048) the forward reads and writes 33.6 MB in 0.37 ms for fp32 and 16.8 MB
in 0.19 ms for bf16, close to 90 GB/s in both cases. Halving the bytes halves the time, which points to memory
traffic and not arithmetic. It also fits that compiled eager code reaches about the same speed there.

**Decoding: idle GPU.** With one row, one simdgroup uses a small part of the GPU. Spreading each row over more
simdgroups fixed cases where an earlier version was slower than eager.

**Backward: `dweight`.** Summing over rows is the one step that crosses threadgroups. Partial sums per block
followed by a short reduction avoid atomics and keep the result deterministic.
