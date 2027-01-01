# Limits

## No gain under torch.compile

With the whole model compiled, the difference is between -0.1% and 0.3%. The kernel does run: for the qwen3-0.6b
forward, the compiled graph contains all 113 `rms_norm` calls.

Eager RMSNorm is slow because it is a chain of separate operations, each with its own pass over memory.
`torch.compile` already turns that chain into fused shaders, which removes most of what this kernel improves.
What is left is small. Going by the micro benchmarks, the 57 full-width norms in the qwen3-0.6b forward would
save about 1.3 ms out of 353 ms, or 0.4%. The measured difference was 0.1%.

If you compile the whole model, you do not need this kernel.

## Needs trust_remote_code

`kernels` loads without extra flags only from publishers that the Hub marks as trusted, such as
`kernels-community`. This repository is not one, so pass `trust_remote_code=True`, or a list with its name.

## Only one machine measured

All tests and benchmarks ran on a single M4 with 16 GB. The number of simdgroups per row was tuned there, and
other chips may prefer other values.

## End-to-end numbers

The models have the real shapes but random weights, and they were measured with torch 2.16 only. fp16 is tested
for correctness but not benchmarked.

## Not supported

- Double backward, which raises an error
- `vmap` and the `torch.func` transforms
- Devices other than `mps`
