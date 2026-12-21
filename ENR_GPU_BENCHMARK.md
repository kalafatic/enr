# ENR GPU Benchmark Report

**Date:** 2026-12-20  
**Repository:** `/home/petr/git/enr-221126`  
**Companion JSON:** `ENR_GPU_BENCHMARK.json`  
**Test class:** `enr-compute-cuda/src/test/java/ai/enr/compute/cuda/Sm120KernelBenchmarkTest.java`  
**Command:** `JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -q -o -pl enr-compute-cuda -Dtest=Sm120KernelBenchmarkTest -Denr.gpu.benchmark=true test`

## 1. Scope and Classification

| Item | Status |
|---|---|
| Isolated SM120 Q8_0 decode kernel vs generic CUDA split-layout kernel | **BENCHMARKED** (shapes listed below; bit-exact verified) |
| Isolated SM120 Q8_0 batch kernel vs generic exact-batch kernel | **BENCHMARKED** (shapes listed below; bit-exact verified) |
| Numerical parity generic vs SM120 (all measured shapes) | **TESTED / PASS** (bit-exact `assertArrayEquals(..., 0.0f)`) |
| Thresholding so slower shapes do not become default | **IMPLEMENTED** (selection restricted to `inDim >= 1024`, `outDim >= 1024`, batch `seq >= 8`; disabled shapes stay on generic) |
| Real-model end-to-end throughput vs existing ENR CUDA | **BLOCKED** — external `llama-server` occupies ~14.5 GiB VRAM (≈0.86–1.03 GiB free); model-size allocations cannot run safely |
| Full-vocabulary `248320 x 4096` Q8_0 decode shape | **BLOCKED (SKIPPED_VRAM)** — requires 1,080,688,640 B; observed free 907,083,776 B |
| ENR vs `llama.cpp` / Ollama model benchmark | **NOT PERFORMED** in this wave (same VRAM blocker; no results fabricated) |
| CUDA graph capture/replay with selected kernel | **TESTED** (`Sm120KernelValidationTest.selectedKernelIsCudaGraphCompatible`, PASS) |

**Measurement method:** `Sm120KernelBenchmarkTest` allocates the split-layout Q8_0 weight and activation buffers, verifies bit-exact output, then runs 5 interleaved A/B rounds (order alternates per round) with CUDA events on stream 0 and reports the median per-launch time and effective bandwidth over weight bytes (+ activation for batch). Warmup launches run before timing. External GPU contention caused visible run-to-run variance (documented below), so small-shape and `seq=4` batch measurements were used to set conservative selection thresholds rather than make performance claims.

## 2. Run B (latest controlled A/B; `final_sm120_bench.log`)

Environment at run time: RTX 5070 Ti, driver 595.112.07 / CUDA 13.2, Java 25; external `llama-server` still resident (~14.5 GiB VRAM). Bandwidth is effective bytes/time and can exceed HBM bandwidth where the weight fits in the 48 MiB L2 after warmup.

### 2.1 Decode (single token, Q8_0 aligned split layout, bit-exact)

| in | out | Weight bytes (data+scale) | Generic ms | SM120 ms | Speedup | Generic GB/s | SM120 GB/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 128 | 69,632 | 0.00770 | 0.01358 | 0.567x | 9.0 | 5.1 |
| 4096 | 127 | 545,280 | 0.00734 | 0.01104 | 0.665x | 75.3 | 50.1 |
| 4096 | 4096 | 17,694,720 | 0.01308 | 0.00943 | 1.387x | 1363.2 | 1890.9 |
| 8192 | 4096 | 35,389,440 | 0.02392 | 0.01575 | 1.519x | 1490.8 | 2264.2 |
| 4096 | 12288 | 53,084,160 | 0.06056 | 0.06036 | 1.003x | 883.0 | 886.0 |
| 16384 | 4096 | 70,778,880 | 0.12947 | 0.08661 | 1.495x | 550.7 | 823.2 |
| 248320 | 4096 | 1,080,688,640 | — | — | — | — | **SKIPPED_VRAM** (free 907,083,776 B) |

### 2.2 Batch (Q8_0 aligned split exact batch, bit-exact)

| in | out | seq | Generic ms | SM120 ms | Speedup | Generic GB/s | SM120 GB/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 4096 | 4 | 0.04082 | 0.06633 | 0.615x | 438.3 | 269.7 |
| 4096 | 4096 | 16 | 0.12513 | 0.07935 | 1.577x | 144.5 | 227.9 |
| 8192 | 4096 | 8 | 0.10216 | 0.07986 | 1.279x | 351.5 | 449.7 |

## 3. Run A (earlier A/B, same environment; `sm120_bench.log`)

The same harness run earlier in the session produced:

| Kernel | Shape | Generic ms | SM120 ms | Speedup |
|---|---|---:|---:|---:|
| Decode | 512 x 128 | 0.00687 | 0.00734 | 0.936x |
| Decode | 4096 x 127 | 0.00677 | 0.00816 | 0.830x |
| Decode | 4096 x 4096 | 0.01504 | 0.00883 | 1.703x |
| Decode | 8192 x 4096 | 0.02521 | 0.01575 | 1.600x |
| Decode | 4096 x 12288 | 0.06082 | 0.06035 | 1.008x |
| Decode | 16384 x 4096 | 0.12988 | 0.08671 | 1.498x |
| Batch | 4096 x 4096, seq 4 | 0.04419 | 0.04173 | 1.059x |
| Batch | 4096 x 4096, seq 16 | 0.10308 | 0.07883 | 1.308x |
| Batch | 8192 x 4096, seq 8 | 0.09799 | 0.07989 | 1.226x |

**Variance analysis:** large decode shapes were consistently faster with the SM120 kernel across both runs (≈1.39–1.70x for 16 MiB–70 MiB weights; 4096x12288 ≈1.00–1.01x); batch `seq >= 8` was consistently faster (≈1.23–1.58x). Small grids (`512x128`, `4096x127`) and batch `seq=4` were slower in at least one run due to latency/occupancy and external contention. No performance guarantee is claimed for those shapes — they were excluded from exact-architecture selection.

## 4. Selection Guarding Based on Evidence

The SM120 descriptors in `GpuKernelDescriptors` are enabled by default (`-Denr.gpu.sm120.enabled=true` / `ENR_GPU_SM120`; set false to force generic) with measured-safe constraints:

- Decode (`sm120.gemv_q8_0_split_exact`): `Q8_0`, `inDim >= 1024`, `outDim >= 1024`, `in % 32 == 0`, `DECODE`, `seq == 1`.
- Batch (`sm120.gemv_q8_0_batch_exact_split`): `Q8_0`, `inDim >= 1024`, `outDim >= 1024`, `in % 32 == 0`, `PREFILL`, `seq >= 8`.

Any non-matching shape or non-SM120/no-module environment falls back to the existing generic CUDA kernel (`generic.gemv_q8_0_split_exact` / `generic.gemv_q8_0_batch_exact_split`), never CPU through the registry. Numerical outputs were bit-exact vs generic on every benchmarked shape.

## 5. Remaining Benchmark Work (Not Performed / Blocked)

1. Real-model prefill/decode and TTFT/tokens-per-second comparison against the pre-change ENR CUDA path using the same GGUF/model/prompt/config once VRAM is free.
2. Full-vocabulary `248320 x 4096` Q8_0 head shape (blocked by currently free VRAM < 1.04 GiB).
3. Same-model ENR vs `llama.cpp`/Ollama comparison under identical settings (not performed; external process was not touched).
4. End-to-end validation that model-level planning chooses the SM120 kernel in `GpuTransformer` for a real Q8_0 hybrid model (requires model load; blocked by VRAM contention).
