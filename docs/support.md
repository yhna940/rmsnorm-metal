# Support matrix

| | Supported |
|---|---|
| Device | Apple silicon GPU through PyTorch `mps` |
| macOS | 26 or later, which `kernels` requires for Metal. Tested on 27.2. |
| dtypes | fp32, fp16 and bf16, in any combination of input and weight |
| Hidden size | Any. Tuned and benchmarked for 1024 to 8192. |

## torch versions

| torch | Release build | Test suite (248 tests) | Micro benchmark | End-to-end benchmark |
|---|---|---|---|---|
| 2.16 | yes | pass | yes | yes |
| 2.15 | yes | pass | yes | no |
| 2.11 to 2.14 | not built | not run | no | no |
| 2.10 | yes | pass | yes | no |

The test suite ran against both the release build and the source build for each of the three versions. Python was
3.14 for torch 2.16 and 3.13 for the others.

## Chips

| Chip | Tested |
|---|---|
| M4, 16 GB | yes |
| Everything else | no |
