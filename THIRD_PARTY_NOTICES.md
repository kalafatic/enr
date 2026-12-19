# Third-Party Notices

ENR contains source code and derived algorithms ported from
[llama.cpp](https://github.com/ggml-org/llama.cpp), used under the MIT License.

## llama.cpp (ggml)

Upstream revision referenced for the ports in this repository:
`eb25b7263e1604b4382295563f5a924002d6f87c` (2026-08-25).

Adapted/ported components:

- `enr-core/src/main/java/ai/enr/core/gguf/GgufQuant.java` — GGUF/GGML block
  dequantization (`ggml/src/ggml-common.h`, `ggml/src/ggml-quants.c`).
- `enr-compute-cuda/src/main/cuda/prefill_kernels.cu` —
  - branchless fp16→fp32 conversion (`ggml-impl.h`,
    `ggml_compute_fp16_to_fp32`);
  - flash-attention MMA prefill kernel (Flash Attention MMA strategy from
    `ggml/src/ggml-cuda/fattn-mma-f16.cuh`);
  - Q4_K DP4A MMQ reference path (`ggml-cuda/mmq.cuh`,
    `mmq-vec-dot.cuh`, `mmq-load-tiles.cuh`, `quantize.cu`,
    `ggml-quants.c`, `ggml-common.h`);
  - Q4_K/Q6_K INT8 Tensor-Core MMQ path: `quantize_x_mmq_q8_1`,
    `gemm_q4_k_mmq_mma`, `gemm_q6_k_mmq_mma` and their tile/dot/write-back
    helpers (`ggml-cuda/mmq.cuh`, `mmq-vec-dot.cuh`, `mmq-load-tiles.cuh`,
    `mma.cuh`, `quantize.cu`, `ggml-quants.c`, `ggml-common.h`).

### MIT License

```
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
