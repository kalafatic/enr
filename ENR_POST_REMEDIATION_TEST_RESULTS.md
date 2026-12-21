# ENR — Post-Remediation Real Model Validation: Complete Test Results

**Date:** 2026-12-21  
**Repository:** `/home/petr/git/enr-221126`  
**HEAD:** `00eb1fd543c882a1e4ba65e28c24098b73df2b95`  
**Hardware:** NVIDIA GeForce RTX 5070 Ti, 16 GB, Blackwell SM 12.0, driver 595.112.07, CUDA 13.2, Java 25.0.5.1  
**Companion report:** `ENR_POST_REMEDIATION_REAL_MODEL_VALIDATION.md`  
**Purpose:** Complete tabular record of every test and measurement executed during post-remediation validation. Statuses use only PASS / FAIL / BLOCKED / NOT VERIFIED.

## 0. Environment and Occupancy

| Item | Value |
| --- | --- |
| Validation start | 2026-12-21 05:16:00 +01:00 |
| Validation end | 2026-12-21 05:55:35 +01:00 |
| GPU | NVIDIA GeForce RTX 5070 Ti, SM 12.0 (BLACKWELL_SM120) |
| nvidia-smi total memory | 16,303 MiB |
| cuMemGetInfo total memory | 16,611,278,848 B (15,841 MiB) |
| Driver / CUDA driver | 595.112.07 / 13200 (13.2) |
| Java / Maven | OpenJDK 25.0.5.1 / Maven 3.8.7 (offline) |
| GPU occupancy start/end | 285 MiB used, 15,558 MiB free, 0% utilization |
| External GPU processes | None observed; none terminated by validation |
| Lifecycle internal free memory before/after every cycle | 16,070,868,992 B |

## 1. Maven Reactor Test Results

Command:
```bash
JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 mvn -o test \
  -Denr.sm120.model.path=/home/petr/.enr/models/MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0/MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0.gguf \
  -Denr.lifecycle.model.path=/home/petr/.enr/models/cuda-verify/gemma-3-270m-it-Q8_0.gguf \
  -Denr.gpu.benchmark=true
```

**Reactor result: BUILD SUCCESS** — 649 tests run, 0 failures, 0 errors, 102 skipped.

### 1.1 Module summary

| Module | Test classes | Tests | Failures | Errors | Skipped | Executed | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| enr-model-loader | 7 | 40 | 0 | 0 | 0 | 40 | PASS |
| enr-tokenizer | 5 | 16 | 0 | 0 | 0 | 16 | PASS |
| enr-compute-cpu | 3 | 19 | 0 | 0 | 0 | 19 | PASS |
| enr-compute-cuda | 7 | 48 | 0 | 0 | 0 | 48 | PASS |
| enr-inference | 21 | 70 | 0 | 0 | 8 | 62 | PASS |
| enr-runtime | 4 | 15 | 0 | 0 | 0 | 15 | PASS |
| enr-tests | 117 | 441 | 0 | 0 | 94 | 347 | PASS |

Modules with no tests (`enr-core`, `enr-compute`, `enr-manager`, `enr-server`, `enr-java-api`, `enr-cli`) built successfully. Total: **649 run, 0 failures, 0 errors, 102 skipped**.

### 1.2 All test classes (per module)

#### enr-model-loader

| Test class | Tests | Failures | Errors | Skipped | Status |
| --- | --- | --- | --- | --- | --- |
| ModelSourcesTest | 4 | 0 | 0 | 0 | PASS |
| RealModelLoadTest | 4 | 0 | 0 | 0 | PASS |
| GgufQuantInputValidationTest | 3 | 0 | 0 | 0 | PASS |
| GgufQuantTest | 7 | 0 | 0 | 0 | PASS |
| GgufQuantizedModelTest | 6 | 0 | 0 | 0 | PASS |
| GgufReaderValidationTest | 13 | 0 | 0 | 0 | PASS |
| GgufRowMappingPolicyTest | 3 | 0 | 0 | 0 | PASS |

#### enr-tokenizer

| Test class | Tests | Failures | Errors | Skipped | Status |
| --- | --- | --- | --- | --- | --- |
| BpeDecoderDebugTest | 1 | 0 | 0 | 0 | PASS |
| BpeScalingTest | 2 | 0 | 0 | 0 | PASS |
| ByteLevelBpeTokenizerTest | 1 | 0 | 0 | 0 | PASS |
| EvoBpeTokenizerTest | 10 | 0 | 0 | 0 | PASS |
| LlamaBpePretokenizerTest | 2 | 0 | 0 | 0 | PASS |

#### enr-compute-cpu

| Test class | Tests | Failures | Errors | Skipped | Status |
| --- | --- | --- | --- | --- | --- |
| CpuBackendOpsTest | 12 | 0 | 0 | 0 | PASS |
| CpuBackendParallelTest | 6 | 0 | 0 | 0 | PASS |
| QuantizedSliceMatmulTest | 1 | 0 | 0 | 0 | PASS |

#### enr-compute-cuda

| Test class | Tests | Failures | Errors | Skipped | Status |
| --- | --- | --- | --- | --- | --- |
| CudaBackendTest | 16 | 0 | 0 | 0 | PASS |
| CudaContextLifecycleTest | 2 | 0 | 0 | 0 | PASS |
| CudaHybridKernelTest | 4 | 0 | 0 | 0 | PASS |
| GpuCapabilityDetectionTest | 8 | 0 | 0 | 0 | PASS |
| KernelRegistrySelectionTest | 10 | 0 | 0 | 0 | PASS |
| Sm120KernelBenchmarkTest | 2 | 0 | 0 | 0 | PASS |
| Sm120KernelValidationTest | 6 | 0 | 0 | 0 | PASS |

#### enr-inference

| Test class | Tests | Failures | Errors | Skipped | Status |
| --- | --- | --- | --- | --- | --- |
| DecodeProfileTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| GemvProfileTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| GenerationErrorPropagationTest | 1 | 0 | 0 | 0 | PASS |
| GenerationGreedyFastPathTest | 1 | 0 | 0 | 0 | PASS |
| GenerationStopTokenTest | 1 | 0 | 0 | 0 | PASS |
| GqaTest | 2 | 0 | 0 | 0 | PASS |
| KVCacheTest | 8 | 0 | 0 | 0 | PASS |
| Mamba2Test | 2 | 0 | 0 | 0 | PASS |
| QsaIndexerTest | 5 | 0 | 0 | 0 | PASS |
| QuantizedInferenceTest | 8 | 0 | 0 | 0 | PASS |
| QuantizedMatmulTest | 6 | 0 | 0 | 0 | PASS |
| Qwen3TemplateTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| Qwen4SparseAttentionTest | 4 | 0 | 0 | 0 | PASS |
| RealModelAcceptanceTest | 2 | 0 | 0 | 2 | NOT VERIFIED |
| RealModelInferenceTest | 2 | 0 | 0 | 2 | NOT VERIFIED |
| TokenizerDebugTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| TransformerOracleTest | 5 | 0 | 0 | 0 | PASS |
| TransformerTiedEmbeddingTest | 1 | 0 | 0 | 0 | PASS |
| AdapterReuseTest | 7 | 0 | 0 | 0 | PASS |
| DenseTransformerLayoutTest | 7 | 0 | 0 | 0 | PASS |
| SamplerSemanticsTest | 4 | 0 | 0 | 0 | PASS |

#### enr-runtime

| Test class | Tests | Failures | Errors | Skipped | Status |
| --- | --- | --- | --- | --- | --- |
| EnrRuntimeTest | 8 | 0 | 0 | 0 | PASS |
| GpuGrowthCapacityTest | 2 | 0 | 0 | 0 | PASS |
| InferenceSessionConcurrencyTest | 4 | 0 | 0 | 0 | PASS |
| RuntimeObservabilityTest | 1 | 0 | 0 | 0 | PASS |

#### enr-tests

| Test class | Tests | Failures | Errors | Skipped | Status |
| --- | --- | --- | --- | --- | --- |
| AdapterIsolationTest | 8 | 0 | 0 | 0 | PASS |
| ApiIntegrationTest | 12 | 0 | 0 | 0 | PASS |
| ArchitectureFrameworkTest | 8 | 0 | 0 | 0 | PASS |
| ArgmaxKernelTest | 1 | 0 | 0 | 0 | PASS |
| ChatMLTokenizationTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| ChatTemplatesTest | 13 | 0 | 0 | 0 | PASS |
| CliLoggingEndToEndTest | 5 | 0 | 0 | 0 | PASS |
| ConfigDumpTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| CpuThroughputTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| CriticalRemediationHeavyGpuTest | 4 | 0 | 0 | 4 | NOT VERIFIED |
| CriticalRemediationRealGpuTest | 5 | 0 | 0 | 5 | NOT VERIFIED |
| CudaConcurrencyLifecycleStressTest | 3 | 0 | 0 | 2 | PASS |
| CudaDriverPrimitiveCostTest | 1 | 0 | 0 | 0 | PASS |
| CudaForwardTimingTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| CudaInferenceIntegrationTest | 2 | 0 | 0 | 0 | PASS |
| CudaMutableUploadTest | 2 | 0 | 0 | 0 | PASS |
| CudaOpsCorrectnessTest | 4 | 0 | 0 | 0 | PASS |
| CudaProfileTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| CudaQuantizedLogitsTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| CudaStabilizationBenchmarkTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| DecodeBandwidthTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| DecodeGraphMmvqTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| DecodeGreedyArgmaxTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| DeepSeekCudaMlaTest | 1 | 0 | 0 | 0 | PASS |
| DeepSeekRuntimeIntegrationTest | 4 | 0 | 0 | 0 | PASS |
| DeepSeekTransformerTest | 5 | 0 | 0 | 0 | PASS |
| DeepSeekV1RealModelCudaTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| DeepSeekV1ReferenceTest | 2 | 0 | 0 | 0 | PASS |
| DenseExtensionKernelsTest | 5 | 0 | 0 | 0 | PASS |
| DenseExtensionsReferenceTest | 6 | 0 | 0 | 0 | PASS |
| DenseFamilyCudaTest | 7 | 0 | 0 | 7 | NOT VERIFIED |
| DenseFamilyRealModelTest | 10 | 0 | 0 | 10 | NOT VERIFIED |
| DeqBlockDiagTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| DualBackendTest | 8 | 0 | 0 | 0 | PASS |
| FamilyApiIntegrationTest | 7 | 0 | 0 | 0 | PASS |
| ForceRemoveHttpTest | 1 | 0 | 0 | 0 | PASS |
| FusedFallbackTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| FusedOpDiagTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| GatedDeltaNetTest | 2 | 0 | 0 | 0 | PASS |
| GemvBandwidthTest | 1 | 0 | 0 | 0 | PASS |
| GpuAcceptanceTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| GpuAllocationLifecycleTest | 8 | 0 | 0 | 0 | PASS |
| GpuConcurrentTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| GpuLongContextTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| GpuPrefillAndLifecycleTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| GpuTransformerBenchmarkTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| GpuTransformerCorrectnessTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| GpuUnloadDuringInferenceTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| GqaDecodeSplitAttentionTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| HuggingFaceCatalogTest | 17 | 0 | 0 | 0 | PASS |
| HuggingFacePullApiTest | 5 | 0 | 0 | 0 | PASS |
| HybridOpsTest | 4 | 0 | 0 | 0 | PASS |
| HyperConnectionTest | 2 | 0 | 0 | 0 | PASS |
| LlamaQualityRegressionTest | 2 | 0 | 0 | 2 | NOT VERIFIED |
| LoggingConfigTest | 5 | 0 | 0 | 0 | PASS |
| LongContextAttentionTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| LongContextSplitParityTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| Mamba2CudaTest | 1 | 0 | 0 | 0 | PASS |
| ManagerTest | 14 | 0 | 0 | 0 | PASS |
| MiMoCudaOracleTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| MiMoCudaPathTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| MiMoHybridOracleTest | 3 | 0 | 0 | 3 | NOT VERIFIED |
| MiMoMemoryAndConcurrencyTest | 2 | 0 | 0 | 2 | NOT VERIFIED |
| MiMoMultiPromptOracleTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| Mimo2ReferenceTest | 2 | 0 | 0 | 0 | PASS |
| MimoDecodeProfileTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| MlaAttentionTest | 1 | 0 | 0 | 0 | PASS |
| MmqMmaNumericalTest | 1 | 0 | 0 | 0 | PASS |
| MmvqNumericalTest | 1 | 0 | 0 | 0 | PASS |
| ModelIdentityTest | 2 | 0 | 0 | 0 | PASS |
| ModelManagementHttpTest | 13 | 0 | 0 | 0 | PASS |
| ModelManagementServiceTest | 14 | 0 | 0 | 0 | PASS |
| ModelStoreForceRemoveTest | 2 | 0 | 0 | 0 | PASS |
| ModelTestActionTest | 2 | 0 | 0 | 0 | PASS |
| MoeBlockQuantizedTest | 2 | 0 | 0 | 0 | PASS |
| MoeBlockTest | 1 | 0 | 0 | 0 | PASS |
| MoeRoutingTest | 6 | 0 | 0 | 0 | PASS |
| MultiWarpAttentionTest | 3 | 0 | 0 | 0 | PASS |
| NativeIndependenceAcceptanceTest | 2 | 0 | 0 | 2 | NOT VERIFIED |
| NemotronHRealModelCudaTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| NemotronHRealModelTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| NemotronHReferenceTest | 3 | 0 | 0 | 0 | PASS |
| NewArchitectureRuntimeTest | 3 | 0 | 0 | 3 | NOT VERIFIED |
| NumericalConsistencyDiagnosticsTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| OllamaCompatibilityTest | 15 | 0 | 0 | 0 | PASS |
| OllamaModelDiscoveryTest | 4 | 0 | 0 | 0 | PASS |
| OllamaModelProviderTest | 12 | 0 | 0 | 0 | PASS |
| OllamaToolCallingTest | 21 | 0 | 0 | 0 | PASS |
| OpenAiCompatibilityTest | 8 | 0 | 0 | 0 | PASS |
| PrefillKernelsTest | 6 | 0 | 0 | 6 | NOT VERIFIED |
| PrefillPerformanceTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| ProviderErrorPropagationTest | 6 | 0 | 0 | 0 | PASS |
| Q6KBlockDiagTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| QuantizedCudaKernelTest | 2 | 0 | 0 | 0 | PASS |
| Qwen4CudaGenerationTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| Qwen4DeltaLayerTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| Qwen4ForwardTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| Qwen4GenerationTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| Qwen4IndexerRealModelTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| Qwen4LoadTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| Qwen4RealModelLifecycleTest | 2 | 0 | 0 | 2 | NOT VERIFIED |
| Qwen4RuntimeTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| Qwen4TokenizerParityTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| QwenKernelNumericalTest | 3 | 0 | 0 | 0 | PASS |
| QwenRealModelCudaTest | 2 | 0 | 0 | 2 | NOT VERIFIED |
| QwenTransformerReferenceTest | 2 | 0 | 0 | 0 | PASS |
| RealHuggingFaceRepoTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| RealModelTokenizerParityTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| RealQuantizedCudaTest | 1 | 0 | 0 | 1 | NOT VERIFIED |
| ReasoningContentTest | 8 | 0 | 0 | 0 | PASS |
| RemainingArchitectureSupportTest | 4 | 0 | 0 | 0 | PASS |
| RemediationUnitTest | 7 | 0 | 0 | 0 | PASS |
| RopeFrequenciesTest | 5 | 0 | 0 | 0 | PASS |
| StreamingFallbackGuardTest | 1 | 0 | 0 | 0 | PASS |
| SystemdSupportTest | 3 | 0 | 0 | 0 | PASS |
| TwoModeRoutingTest | 27 | 0 | 0 | 0 | PASS |
| WebControlCenterCorsTest | 11 | 0 | 0 | 0 | PASS |

### 1.3 Skipped classes (property/model-path gated; not counted as PASS)

| Module | Test class | Total tests | Skipped | Status |
| --- | --- | --- | --- | --- |
| enr-inference | DecodeProfileTest | 1 | 1 | NOT VERIFIED |
| enr-inference | GemvProfileTest | 1 | 1 | NOT VERIFIED |
| enr-inference | Qwen3TemplateTest | 1 | 1 | NOT VERIFIED |
| enr-inference | RealModelAcceptanceTest | 2 | 2 | NOT VERIFIED |
| enr-inference | RealModelInferenceTest | 2 | 2 | NOT VERIFIED |
| enr-inference | TokenizerDebugTest | 1 | 1 | NOT VERIFIED |
| enr-tests | ChatMLTokenizationTest | 1 | 1 | NOT VERIFIED |
| enr-tests | ConfigDumpTest | 1 | 1 | NOT VERIFIED |
| enr-tests | CpuThroughputTest | 1 | 1 | NOT VERIFIED |
| enr-tests | CriticalRemediationHeavyGpuTest | 4 | 4 | NOT VERIFIED |
| enr-tests | CriticalRemediationRealGpuTest | 5 | 5 | NOT VERIFIED |
| enr-tests | CudaConcurrencyLifecycleStressTest | 3 | 2 | NOT VERIFIED |
| enr-tests | CudaForwardTimingTest | 1 | 1 | NOT VERIFIED |
| enr-tests | CudaProfileTest | 1 | 1 | NOT VERIFIED |
| enr-tests | CudaQuantizedLogitsTest | 1 | 1 | NOT VERIFIED |
| enr-tests | CudaStabilizationBenchmarkTest | 1 | 1 | NOT VERIFIED |
| enr-tests | DecodeBandwidthTest | 1 | 1 | NOT VERIFIED |
| enr-tests | DecodeGraphMmvqTest | 1 | 1 | NOT VERIFIED |
| enr-tests | DecodeGreedyArgmaxTest | 1 | 1 | NOT VERIFIED |
| enr-tests | DeepSeekV1RealModelCudaTest | 1 | 1 | NOT VERIFIED |
| enr-tests | DenseFamilyCudaTest | 7 | 7 | NOT VERIFIED |
| enr-tests | DenseFamilyRealModelTest | 10 | 10 | NOT VERIFIED |
| enr-tests | DeqBlockDiagTest | 1 | 1 | NOT VERIFIED |
| enr-tests | FusedFallbackTest | 1 | 1 | NOT VERIFIED |
| enr-tests | FusedOpDiagTest | 1 | 1 | NOT VERIFIED |
| enr-tests | GpuAcceptanceTest | 1 | 1 | NOT VERIFIED |
| enr-tests | GpuConcurrentTest | 1 | 1 | NOT VERIFIED |
| enr-tests | GpuLongContextTest | 1 | 1 | NOT VERIFIED |
| enr-tests | GpuPrefillAndLifecycleTest | 1 | 1 | NOT VERIFIED |
| enr-tests | GpuTransformerBenchmarkTest | 1 | 1 | NOT VERIFIED |
| enr-tests | GpuTransformerCorrectnessTest | 1 | 1 | NOT VERIFIED |
| enr-tests | GpuUnloadDuringInferenceTest | 1 | 1 | NOT VERIFIED |
| enr-tests | GqaDecodeSplitAttentionTest | 1 | 1 | NOT VERIFIED |
| enr-tests | LlamaQualityRegressionTest | 2 | 2 | NOT VERIFIED |
| enr-tests | LongContextAttentionTest | 1 | 1 | NOT VERIFIED |
| enr-tests | LongContextSplitParityTest | 1 | 1 | NOT VERIFIED |
| enr-tests | MiMoCudaOracleTest | 1 | 1 | NOT VERIFIED |
| enr-tests | MiMoCudaPathTest | 1 | 1 | NOT VERIFIED |
| enr-tests | MiMoHybridOracleTest | 3 | 3 | NOT VERIFIED |
| enr-tests | MiMoMemoryAndConcurrencyTest | 2 | 2 | NOT VERIFIED |
| enr-tests | MiMoMultiPromptOracleTest | 1 | 1 | NOT VERIFIED |
| enr-tests | MimoDecodeProfileTest | 1 | 1 | NOT VERIFIED |
| enr-tests | NativeIndependenceAcceptanceTest | 2 | 2 | NOT VERIFIED |
| enr-tests | NemotronHRealModelCudaTest | 1 | 1 | NOT VERIFIED |
| enr-tests | NemotronHRealModelTest | 1 | 1 | NOT VERIFIED |
| enr-tests | NewArchitectureRuntimeTest | 3 | 3 | NOT VERIFIED |
| enr-tests | NumericalConsistencyDiagnosticsTest | 1 | 1 | NOT VERIFIED |
| enr-tests | PrefillKernelsTest | 6 | 6 | NOT VERIFIED |
| enr-tests | PrefillPerformanceTest | 1 | 1 | NOT VERIFIED |
| enr-tests | Q6KBlockDiagTest | 1 | 1 | NOT VERIFIED |
| enr-tests | Qwen4CudaGenerationTest | 1 | 1 | NOT VERIFIED |
| enr-tests | Qwen4DeltaLayerTest | 1 | 1 | NOT VERIFIED |
| enr-tests | Qwen4ForwardTest | 1 | 1 | NOT VERIFIED |
| enr-tests | Qwen4GenerationTest | 1 | 1 | NOT VERIFIED |
| enr-tests | Qwen4IndexerRealModelTest | 1 | 1 | NOT VERIFIED |
| enr-tests | Qwen4LoadTest | 1 | 1 | NOT VERIFIED |
| enr-tests | Qwen4RealModelLifecycleTest | 2 | 2 | NOT VERIFIED |
| enr-tests | Qwen4RuntimeTest | 1 | 1 | NOT VERIFIED |
| enr-tests | Qwen4TokenizerParityTest | 1 | 1 | NOT VERIFIED |
| enr-tests | QwenRealModelCudaTest | 2 | 2 | NOT VERIFIED |
| enr-tests | RealHuggingFaceRepoTest | 1 | 1 | NOT VERIFIED |
| enr-tests | RealModelTokenizerParityTest | 1 | 1 | NOT VERIFIED |
| enr-tests | RealQuantizedCudaTest | 1 | 1 | NOT VERIFIED |

## 2. Allocation Lifecycle Regression Tests (GpuAllocationLifecycleTest)

Direct free-window evidence: `direct_alloc_tests.log`, `direct_testE.log`, `post_remediation_full_test_final.log`.

| Test | Result | Evidence / counters |
| --- | --- | --- |
| A — uncachedQ8UploadDoesNotLeak | PASS | 8 repeated uncached Q8_0 ops; blocker=baseAllocated=endAllocated=15,800,336,384 B; active 30→30; cache 0; allocFailures=0; cleanup=0 |
| B — failedQ8RepackRollsBackRawAllocation | PASS | baseAllocated=endAllocated=16,052,636,877 B; active 31→31; cacheEntries=1/cacheBytes=1,114,112 unchanged; allocFailures=1; cleanup=0; cached output identical |
| C — cacheInsertionFailureRollsBackNewAllocation | PASS | injected map put failure; baseAllocated=endAllocated=1,114,112 B; active 1→1; cacheEntries=1 unchanged; original failure preserved; cleanup=0 |
| D — cacheEvictionReleasesDeviceAllocations | PASS | blocker=15,015,755,776 B; rawWeightBytes=4,456,448; entriesAfterW3=2/entriesAfterW1=2; allocated=15,024,668,672 B; cacheBytes=8,912,896 B; cleanup=0; outputs identical |
| E — repeatedOomRecoveryKeepsBackendUsable | PASS | 2 rounds; 24 controlled allocation failures + launch failure; base/end allocated=1,114,112 B; active 1→1; cache entries 1; cleanup=0; RMSNorm output identical after failures |
| F — concurrentAllocationAndEvictionHaveNoRaces | PASS | 3 threads × 40 requests; failures=0; allocated=15,028,600,832 B; active=29; cacheEntries=1/cacheBytes=2,228,224; cleanup=0; post-stress outputs matched CPU reference |
| G — modelLoadUnloadReloadReclaimsAllDeviceMemory | PASS | Gemma3-270m 3 cycles; each cycle allocated=0 active=0 cleanup=0 closed=true; free before=free after |
| H — sm120RealModelExecutionSelectionAndLeakRegression | PASS | Real MiMo Q8_0: generic and specialized tokens both [11751, 13, 271, 22365]; steadyVram=8,441,724,928 B; closed=true; SM120 module/symbol/selection verified in enabled profile |

**GpuAllocationLifecycleTest suite result:** 8 tests, 0 failures, 0 errors, 0 skipped — **PASS**.

## 3. Real Model Lifecycle Stress Tests (3 cycles per model)

Common result for every loaded model/cycle: controlled allocation failure `cuMemAlloc failed: 2` increments `allocationFailureCount` 0→1; recovery inference succeeded and matched baseline tokens; 2-thread concurrent inference matched sequential tokens; after unload `allocated=0`, `active=0`, `cacheEntries=0`, `cacheBytes=0`, `cleanupFailures=0`, `closed=true`, `deviceAllocs==deviceFrees`, `freeBefore=freeAfter=16,070,868,992 B`.

### 3.1 Model load / inference / residency per cycle

| Model | Cycle | Executor | Fallback | Load ms | Cold infer ms | Allocated after infer (B) | Peak (B) | Active | Cache entries | Cache bytes | Unload ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0.gguf | 0 | HybridTransformer | HybridTransformer | 623.07 | 12770.37 | 8441724928 | 9572728832 | 393 | 249 | 8431599616 | 610.06 |
| MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0.gguf | 1 | HybridTransformer | HybridTransformer | 494.36 | 12120.58 | 8441724928 | 9572728832 | 393 | 249 | 8431599616 | 582.76 |
| MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0.gguf | 2 | HybridTransformer | HybridTransformer | 308.26 | 12337.01 | 8441724928 | 9572728832 | 393 | 249 | 8431599616 | 586.79 |
| Qwen3-0.6B-Q4_K_M.gguf | 0 | GpuTransformer | — | 1205.12 | 38.96 | 412859392 | 479468544 | 310 | 197 | 390491136 | 212.70 |
| Qwen3-0.6B-Q4_K_M.gguf | 1 | GpuTransformer | — | 981.85 | 9.98 | 412859392 | 479468544 | 310 | 197 | 390491136 | 250.52 |
| Qwen3-0.6B-Q4_K_M.gguf | 2 | GpuTransformer | — | 845.64 | 9.69 | 412859392 | 479468544 | 310 | 197 | 390491136 | 266.38 |
| Qwen3-8B.Q2_K.gguf | 0 | GpuTransformer | — | 6078.20 | 118.91 | 3276034048 | 3455389452 | 399 | 254 | 3274543104 | 322.59 |
| Qwen3-8B.Q2_K.gguf | 1 | GpuTransformer | — | 3872.15 | 95.12 | 3276034048 | 3455389452 | 399 | 254 | 3274543104 | 343.07 |
| Qwen3-8B.Q2_K.gguf | 2 | GpuTransformer | — | 3803.57 | 95.63 | 3276034048 | 3455389452 | 399 | 254 | 3274543104 | 303.69 |
| Qwen2.5-1.5B-Instruct-Q4_K_M.gguf | 0 | GpuTransformer | — | 2667.75 | 46.26 | 1116260864 | 1130240512 | 339 | 198 | 1110790656 | 234.05 |
| Qwen2.5-1.5B-Instruct-Q4_K_M.gguf | 1 | GpuTransformer | — | 1746.42 | 15.30 | 1116260864 | 1130240512 | 339 | 198 | 1110790656 | 213.75 |
| Qwen2.5-1.5B-Instruct-Q4_K_M.gguf | 2 | GpuTransformer | — | 1842.03 | 14.43 | 1116260864 | 1130240512 | 339 | 198 | 1110790656 | 257.31 |
| qwen2.5-0.5b-instruct-q4_k_m.gguf | 0 | GpuTransformer | unsupported quantized weights (token_embd.weight) | 849.19 | 1687.26 | 218533888 | 363209728 | 37 | 37 | 218423296 | 206.35 |
| qwen2.5-0.5b-instruct-q4_k_m.gguf | 1 | GpuTransformer | unsupported quantized weights (token_embd.weight) | 474.08 | 1131.81 | 218533888 | 363209728 | 37 | 37 | 218423296 | 228.98 |
| qwen2.5-0.5b-instruct-q4_k_m.gguf | 2 | GpuTransformer | unsupported quantized weights (token_embd.weight) | 586.75 | 921.05 | 218533888 | 363209728 | 37 | 37 | 218423296 | 244.65 |
| deepseek-moe-16b-base-q2_k.gguf | 0 | GpuTransformer | MoE dense execution is not implemented in the fused CUDA path | 361.83 | 9805.12 | 3015245824 | 3015778304 | 2204 | 2177 | 2865922048 | 418.49 |
| deepseek-moe-16b-base-q2_k.gguf | 1 | GpuTransformer | MoE dense execution is not implemented in the fused CUDA path | 506.54 | 8279.20 | 3015245824 | 3015778304 | 2204 | 2177 | 2865922048 | 379.95 |
| deepseek-moe-16b-base-q2_k.gguf | 2 | GpuTransformer | MoE dense execution is not implemented in the fused CUDA path | 221.79 | 7532.03 | 3015245824 | 3015778304 | 2204 | 2177 | 2865922048 | 350.72 |
| DeepSeek-R1-Distill-Llama-3B.Q5_K_M.gguf | 0 | GpuTransformer | — | 4246.78 | 76.81 | 2314549248 | 2426075724 | 254 | 197 | 2313615360 | 289.99 |
| DeepSeek-R1-Distill-Llama-3B.Q5_K_M.gguf | 1 | GpuTransformer | — | 2928.88 | 51.59 | 2314549248 | 2426075724 | 254 | 197 | 2313615360 | 346.27 |
| DeepSeek-R1-Distill-Llama-3B.Q5_K_M.gguf | 2 | GpuTransformer | — | 2793.23 | 51.86 | 2314549248 | 2426075724 | 254 | 197 | 2313615360 | 243.63 |
| deepseek-coder-1.3b-instruct.Q5_K_M.gguf | 0 | GpuTransformer | unsupported quantized weights (blk.3.ffn_down.weight) | 496.91 | 2467.95 | 853401600 | 854515712 | 157 | 157 | 853401600 | 154.03 |
| deepseek-coder-1.3b-instruct.Q5_K_M.gguf | 1 | GpuTransformer | unsupported quantized weights (blk.3.ffn_down.weight) | 259.87 | 1323.82 | 853401600 | 854515712 | 157 | 157 | 853401600 | 96.17 |
| deepseek-coder-1.3b-instruct.Q5_K_M.gguf | 2 | GpuTransformer | unsupported quantized weights (blk.3.ffn_down.weight) | 262.43 | 1287.16 | 853401600 | 854515712 | 157 | 157 | 853401600 | 100.95 |
| nvidia_Nemotron-H-8B-Reasoning-128K-Q2_K.gguf | 0 | NemotronHTransformer | n/a | 477.45 | 5916.16 | 2968846336 | 3075407872 | 113 | 113 | 2968846336 | 386.26 |
| nvidia_Nemotron-H-8B-Reasoning-128K-Q2_K.gguf | 1 | NemotronHTransformer | n/a | 655.09 | 5139.59 | 2968846336 | 3075407872 | 113 | 113 | 2968846336 | 344.05 |
| nvidia_Nemotron-H-8B-Reasoning-128K-Q2_K.gguf | 2 | NemotronHTransformer | n/a | 335.20 | 4528.81 | 2968846336 | 3075407872 | 113 | 113 | 2968846336 | 330.50 |
| Minitron-4B-Base-Q4_K_M.gguf | 0 | GpuTransformer | — | 6313.87 | 114.02 | 2691579904 | 2818313932 | 324 | 194 | 2689449984 | 479.79 |
| Minitron-4B-Base-Q4_K_M.gguf | 1 | GpuTransformer | — | 4023.19 | 61.57 | 2691579904 | 2818313932 | 324 | 194 | 2689449984 | 436.79 |
| Minitron-4B-Base-Q4_K_M.gguf | 2 | GpuTransformer | — | 3719.95 | 61.50 | 2691579904 | 2818313932 | 324 | 194 | 2689449984 | 450.95 |
| Llama-3.2-3B-Instruct-Q4_K_M.gguf | 0 | GpuTransformer | — | 3813.85 | 47.57 | 2011772928 | 2048055884 | 254 | 197 | 2010839040 | 289.99 |
| Llama-3.2-3B-Instruct-Q4_K_M.gguf | 1 | GpuTransformer | — | 2377.46 | 19.36 | 2011772928 | 2048055884 | 254 | 197 | 2010839040 | 287.57 |
| Llama-3.2-3B-Instruct-Q4_K_M.gguf | 2 | GpuTransformer | — | 3171.52 | 19.10 | 2011772928 | 2048055884 | 254 | 197 | 2010839040 | 310.05 |
| gemma-3-270m-it-Q8_0.gguf | 0 | GpuTransformer | — | 1235.30 | 73.59 | 301092864 | 356515840 | 236 | 127 | 284794880 | 288.15 |
| gemma-3-270m-it-Q8_0.gguf | 1 | GpuTransformer | — | 889.51 | 26.48 | 301092864 | 356515840 | 236 | 127 | 284794880 | 245.47 |
| gemma-3-270m-it-Q8_0.gguf | 2 | GpuTransformer | — | 726.43 | 26.04 | 301092864 | 356515840 | 236 | 127 | 284794880 | 270.07 |
| Phi-3-mini-4k-instruct-Q4_K_M.gguf | 0 | GpuTransformer | — | 4142.84 | 75.20 | 2392759808 | 2646855168 | 195 | 130 | 2391694848 | 160.79 |
| Phi-3-mini-4k-instruct-Q4_K_M.gguf | 1 | GpuTransformer | — | 2946.15 | 46.05 | 2392759808 | 2646855168 | 195 | 130 | 2391694848 | 107.18 |
| Phi-3-mini-4k-instruct-Q4_K_M.gguf | 2 | GpuTransformer | — | 2869.17 | 46.15 | 2392759808 | 2646855168 | 195 | 130 | 2391694848 | 99.03 |

### 3.2 Failure recovery and unload reclamation per cycle

| Model | Cycle | Controlled failure | Failures | Recovery match | Concurrent ok | Tokens A | Tokens B | Alloc before unload | Active before unload | Alloc after unload | Active after unload | Cache entries after | Cache bytes after | Cleanup failures | Dev allocs=frees | Closed | Free before=after | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0.gguf | 0 | true | 0→1 | true | true | [11751, 13] | [279, 15217] | 8441724928 | 393 | 0 | 0 | 0 | 0 | 0 | 849=849 | true | 16070868992=16070868992 | PASS |
| MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0.gguf | 1 | true | 0→1 | true | true | [11751, 13] | [279, 15217] | 8441724928 | 393 | 0 | 0 | 0 | 0 | 0 | 849=849 | true | 16070868992=16070868992 | PASS |
| MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0.gguf | 2 | true | 0→1 | true | true | [11751, 13] | [279, 15217] | 8441724928 | 393 | 0 | 0 | 0 | 0 | 0 | 849=849 | true | 16070868992=16070868992 | PASS |
| Qwen3-0.6B-Q4_K_M.gguf | 0 | true | 0→1 | true | true | [12095, 13] | [279, 15678] | 412859392 | 310 | 0 | 0 | 0 | 0 | 0 | 348=348 | true | 16070868992=16070868992 | PASS |
| Qwen3-0.6B-Q4_K_M.gguf | 1 | true | 0→1 | true | true | [12095, 13] | [279, 15678] | 412859392 | 310 | 0 | 0 | 0 | 0 | 0 | 348=348 | true | 16070868992=16070868992 | PASS |
| Qwen3-0.6B-Q4_K_M.gguf | 2 | true | 0→1 | true | true | [12095, 13] | [279, 15678] | 412859392 | 310 | 0 | 0 | 0 | 0 | 0 | 348=348 | true | 16070868992=16070868992 | PASS |
| Qwen3-8B.Q2_K.gguf | 0 | true | 0→1 | true | true | [12095, 13] | [279, 15678] | 3276034048 | 399 | 0 | 0 | 0 | 0 | 0 | 442=442 | true | 16070868992=16070868992 | PASS |
| Qwen3-8B.Q2_K.gguf | 1 | true | 0→1 | true | true | [12095, 13] | [279, 15678] | 3276034048 | 399 | 0 | 0 | 0 | 0 | 0 | 442=442 | true | 16070868992=16070868992 | PASS |
| Qwen3-8B.Q2_K.gguf | 2 | true | 0→1 | true | true | [12095, 13] | [279, 15678] | 3276034048 | 399 | 0 | 0 | 0 | 0 | 0 | 442=442 | true | 16070868992=16070868992 | PASS |
| Qwen2.5-1.5B-Instruct-Q4_K_M.gguf | 0 | true | 0→1 | true | true | [12095, 13] | [279, 15678] | 1116260864 | 339 | 0 | 0 | 0 | 0 | 0 | 374=374 | true | 16070868992=16070868992 | PASS |
| Qwen2.5-1.5B-Instruct-Q4_K_M.gguf | 1 | true | 0→1 | true | true | [12095, 13] | [279, 15678] | 1116260864 | 339 | 0 | 0 | 0 | 0 | 0 | 374=374 | true | 16070868992=16070868992 | PASS |
| Qwen2.5-1.5B-Instruct-Q4_K_M.gguf | 2 | true | 0→1 | true | true | [12095, 13] | [279, 15678] | 1116260864 | 339 | 0 | 0 | 0 | 0 | 0 | 374=374 | true | 16070868992=16070868992 | PASS |
| qwen2.5-0.5b-instruct-q4_k_m.gguf | 0 | true | 0→1 | true | true | [12095, 13] | [264, 15678] | 218533888 | 37 | 0 | 0 | 0 | 0 | 0 | 65=65 | true | 16070868992=16070868992 | PASS |
| qwen2.5-0.5b-instruct-q4_k_m.gguf | 1 | true | 0→1 | true | true | [12095, 13] | [264, 15678] | 218533888 | 37 | 0 | 0 | 0 | 0 | 0 | 61=61 | true | 16070868992=16070868992 | PASS |
| qwen2.5-0.5b-instruct-q4_k_m.gguf | 2 | true | 0→1 | true | true | [12095, 13] | [264, 15678] | 218533888 | 37 | 0 | 0 | 0 | 0 | 0 | 61=61 | true | 16070868992=16070868992 | PASS |
| deepseek-moe-16b-base-q2_k.gguf | 0 | true | 0→1 | true | true | [8913, 13] | [254, 24547] | 4272324608 | 3218 | 0 | 0 | 0 | 0 | 0 | 3251=3251 | true | 16070868992=16070868992 | PASS |
| deepseek-moe-16b-base-q2_k.gguf | 1 | true | 0→1 | true | true | [8913, 13] | [254, 24547] | 4272324608 | 3218 | 0 | 0 | 0 | 0 | 0 | 3249=3249 | true | 16070868992=16070868992 | PASS |
| deepseek-moe-16b-base-q2_k.gguf | 2 | true | 0→1 | true | true | [8913, 13] | [254, 24547] | 4272324608 | 3218 | 0 | 0 | 0 | 0 | 0 | 3253=3253 | true | 16070868992=16070868992 | PASS |
| DeepSeek-R1-Distill-Llama-3B.Q5_K_M.gguf | 0 | true | 0→1 | true | true | [12366, 382] | [279, 16053] | 2314549248 | 254 | 0 | 0 | 0 | 0 | 0 | 297=297 | true | 16070868992=16070868992 | PASS |
| DeepSeek-R1-Distill-Llama-3B.Q5_K_M.gguf | 1 | true | 0→1 | true | true | [12366, 382] | [279, 16053] | 2314549248 | 254 | 0 | 0 | 0 | 0 | 0 | 297=297 | true | 16070868992=16070868992 | PASS |
| DeepSeek-R1-Distill-Llama-3B.Q5_K_M.gguf | 2 | true | 0→1 | true | true | [12366, 382] | [279, 16053] | 2314549248 | 254 | 0 | 0 | 0 | 0 | 0 | 297=297 | true | 16070868992=16070868992 | PASS |
| deepseek-coder-1.3b-instruct.Q5_K_M.gguf | 0 | true | 0→1 | true | true | [8873, 13] | [254, 24656] | 853401600 | 157 | 0 | 0 | 0 | 0 | 0 | 191=191 | true | 16070868992=16070868992 | PASS |
| deepseek-coder-1.3b-instruct.Q5_K_M.gguf | 1 | true | 0→1 | true | true | [8873, 13] | [254, 24656] | 853401600 | 157 | 0 | 0 | 0 | 0 | 0 | 192=192 | true | 16070868992=16070868992 | PASS |
| deepseek-coder-1.3b-instruct.Q5_K_M.gguf | 2 | true | 0→1 | true | true | [8873, 13] | [254, 24656] | 853401600 | 157 | 0 | 0 | 0 | 0 | 0 | 190=190 | true | 16070868992=16070868992 | PASS |
| nvidia_Nemotron-H-8B-Reasoning-128K-Q2_K.gguf | 0 | true | 0→1 | true | true | [6993, 1046] | [1278, 42757] | 2968846336 | 113 | 0 | 0 | 0 | 0 | 0 | 329=329 | true | 16070868992=16070868992 | PASS |
| nvidia_Nemotron-H-8B-Reasoning-128K-Q2_K.gguf | 1 | true | 0→1 | true | true | [6993, 1046] | [1278, 42757] | 2968846336 | 113 | 0 | 0 | 0 | 0 | 0 | 329=329 | true | 16070868992=16070868992 | PASS |
| nvidia_Nemotron-H-8B-Reasoning-128K-Q2_K.gguf | 2 | true | 0→1 | true | true | [6993, 1046] | [1278, 42757] | 2968846336 | 113 | 0 | 0 | 0 | 0 | 0 | 329=329 | true | 16070868992=16070868992 | PASS |
| Minitron-4B-Base-Q4_K_M.gguf | 0 | true | 0→1 | true | true | [8045, 252327] | [1276, 29944] | 2691579904 | 324 | 0 | 0 | 0 | 0 | 0 | 367=367 | true | 16070868992=16070868992 | PASS |
| Minitron-4B-Base-Q4_K_M.gguf | 1 | true | 0→1 | true | true | [8045, 252327] | [1276, 29944] | 2691579904 | 324 | 0 | 0 | 0 | 0 | 0 | 367=367 | true | 16070868992=16070868992 | PASS |
| Minitron-4B-Base-Q4_K_M.gguf | 2 | true | 0→1 | true | true | [8045, 252327] | [1276, 29944] | 2691579904 | 324 | 0 | 0 | 0 | 0 | 0 | 367=367 | true | 16070868992=16070868992 | PASS |
| Llama-3.2-3B-Instruct-Q4_K_M.gguf | 0 | true | 0→1 | true | true | [12366, 627] | [279, 16053] | 2011772928 | 254 | 0 | 0 | 0 | 0 | 0 | 293=293 | true | 16070868992=16070868992 | PASS |
| Llama-3.2-3B-Instruct-Q4_K_M.gguf | 1 | true | 0→1 | true | true | [12366, 627] | [279, 16053] | 2011772928 | 254 | 0 | 0 | 0 | 0 | 0 | 293=293 | true | 16070868992=16070868992 | PASS |
| Llama-3.2-3B-Instruct-Q4_K_M.gguf | 2 | true | 0→1 | true | true | [12366, 627] | [279, 16053] | 2011772928 | 254 | 0 | 0 | 0 | 0 | 0 | 293=293 | true | 16070868992=16070868992 | PASS |
| gemma-3-270m-it-Q8_0.gguf | 0 | true | 0→1 | true | true | [992, 506] | [236761, 107] | 301092864 | 236 | 0 | 0 | 0 | 0 | 0 | 331=331 | true | 16070868992=16070868992 | PASS |
| gemma-3-270m-it-Q8_0.gguf | 1 | true | 0→1 | true | true | [992, 506] | [236761, 107] | 301092864 | 236 | 0 | 0 | 0 | 0 | 0 | 331=331 | true | 16070868992=16070868992 | PASS |
| gemma-3-270m-it-Q8_0.gguf | 2 | true | 0→1 | true | true | [992, 506] | [236761, 107] | 301092864 | 236 | 0 | 0 | 0 | 0 | 0 | 331=331 | true | 16070868992=16070868992 | PASS |
| Phi-3-mini-4k-instruct-Q4_K_M.gguf | 0 | true | 0→1 | true | true | [3681, 29889] | [278, 17366] | 2392759808 | 195 | 0 | 0 | 0 | 0 | 0 | 236=236 | true | 16070868992=16070868992 | PASS |
| Phi-3-mini-4k-instruct-Q4_K_M.gguf | 1 | true | 0→1 | true | true | [3681, 29889] | [278, 17366] | 2392759808 | 195 | 0 | 0 | 0 | 0 | 0 | 237=237 | true | 16070868992=16070868992 | PASS |
| Phi-3-mini-4k-instruct-Q4_K_M.gguf | 2 | true | 0→1 | true | true | [3681, 29889] | [278, 17366] | 2392759808 | 195 | 0 | 0 | 0 | 0 | 0 | 236=236 | true | 16070868992=16070868992 | PASS |

### 3.3 Blocked lifecycle models

| Lifecycle log line | Status |
| --- | --- |
| LIFE_BLOCKED model=qwen4.gguf reason=insufficient-vram fileBytes=36078191648 freeBytes=16070868992 | BLOCKED |

Qwen4 35B metadata/adapter recognition is verified; load/inference is **BLOCKED** because file size 36,078,191,648 B exceeds available GPU memory 16,070,868,992 B. DeepSeek2 real-model lifecycle is **BLOCKED / NOT VERIFIED** because no local DeepSeek2 GGUF artifact exists.

## 4. ENR Benchmarks (Generic vs SM120)

### 4.1 ENR benchmark runs (median + dispersion)

| Run | Prompt tokens | Prefill reps | Decode sessions | Decode tokens/session | Warm TTFT median ms | Warm TTFT var | Min ms | Max ms | Prefill tok/s median | Prefill var | TPOT median ms | TPOT var | TPOT min | TPOT max | Decode tok/s median | Decode var | Peak internal B | Alloc fail | Cleanup fail | Tokens identical |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MiMo short r1 disabled | 16 | 5 | 5 | 16 | 253.325 | 424.1218 | 250.531 | 295.316 | 63.16 | 20.20 | 19.790 | 0.89800 | 18.844 | 26.813 | 50.58 | 4.03 | 9674440704 | 0 | 0 | true |
| MiMo short r1 enabled | 16 | 5 | 5 | 16 | 247.222 | 1926.3272 | 170.012 | 271.409 | 64.72 | 233.95 | 18.042 | 2.67897 | 17.036 | 25.678 | 55.47 | 14.28 | 9674440704 | 0 | 0 | true |
| MiMo short r2 disabled | 16 | 5 | 5 | 16 | 253.472 | 106.4099 | 248.475 | 274.809 | 63.12 | 5.74 | 19.833 | 4.44515 | 19.265 | 31.815 | 50.46 | 14.94 | 9674440704 | 0 | 0 | true |
| MiMo short r2 enabled | 16 | 5 | 5 | 16 | 235.499 | 4891.4971 | 145.258 | 313.618 | 67.94 | 676.33 | 17.486 | 0.63996 | 16.512 | 23.522 | 57.19 | 4.70 | 9674440704 | 0 | 0 | true |
| MiMo 8K disabled | 8182 | 5 | 1 | 16 | 52612.186 | 13328808.7126 | 48253.189 | 57709.595 | 155.52 | 114.79 | 97.171 | 12485.93017 | 96.463 | 545.054 | 10.31 | 4.45 | 10897080320 | 0 | 0 | true |
| MiMo 8K enabled | 8182 | 5 | 1 | 16 | 47173.167 | 2010418.9786 | 44403.298 | 47815.913 | 173.45 | 29.87 | 94.292 | 13043.20716 | 94.057 | 551.478 | 10.61 | 4.81 | 10846748672 | 0 | 0 | true |
| deepseek-coder short disabled | 20 | 5 | 5 | 16 | 411.533 | 1139.0732 | 377.085 | 457.215 | 48.60 | 15.07 | 64.184 | 115.53834 | 54.832 | 109.782 | 15.60 | 3.90 | 856244224 | 0 | 0 | true |
| deepseek-coder short enabled | 20 | 5 | 5 | 16 | 478.468 | 607.3611 | 443.677 | 511.399 | 41.80 | 4.72 | 62.367 | 155.02751 | 51.657 | 131.394 | 16.09 | 4.69 | 856244224 | 0 | 0 | true |
| Qwen2.5-1.5B short disabled | 16 | 5 | 5 | 16 | 11.112 | 0.2354 | 11.060 | 12.196 | 1439.91 | 3289.79 | 2.368 | 0.00146 | 2.326 | 2.510 | 422.39 | 43.78 | 1133206016 | 0 | 0 | true |
| Qwen2.5-1.5B short enabled | 16 | 5 | 5 | 16 | 11.218 | 0.1601 | 11.144 | 12.089 | 1426.30 | 2260.38 | 2.435 | 0.00398 | 2.384 | 2.734 | 410.78 | 99.97 | 1133206016 | 0 | 0 | true |

### 4.2 ENR residency, counters and GPU utilization

| Run | Cold steady VRAM B | Warm steady VRAM B | Active before | Active after | Cache entries | Cache bytes | Dev allocs after decode | Dev frees after | Free bytes | GPU sampler | Sample tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MiMo short r1 disabled | 8538161152 | 8542388224 | 394 | 394 | 249 | 8431599616 | 1801 | 1407 | 7325745152 | samples=38 gpuUtilMedian=74.0 gpuUtilMean=56.8 gpuUtilMax=80.0 nvidiaPeakUsedMiB=8906 | [11, 321, 4779, 41453, 3808, 264, 220, 16, 17, 23, 18295, 21966, 6937, 13, 271, 332, 16] |
| MiMo short r1 enabled | 8538161152 | 8542388224 | 394 | 394 | 249 | 8431599616 | 1801 | 1407 | 7325745152 | samples=37 gpuUtilMedian=67.0 gpuUtilMean=55.9 gpuUtilMax=74.0 nvidiaPeakUsedMiB=8906 | [11, 321, 4779, 41453, 3808, 264, 220, 16, 17, 23, 18295, 21966, 6937, 13, 271, 332, 16] |
| MiMo short r2 disabled | 8538161152 | 8542388224 | 394 | 394 | 249 | 8431599616 | 1801 | 1407 | 7325745152 | samples=39 gpuUtilMedian=63.0 gpuUtilMean=54.5 gpuUtilMax=74.0 nvidiaPeakUsedMiB=8906 | [11, 321, 4779, 41453, 3808, 264, 220, 16, 17, 23, 18295, 21966, 6937, 13, 271, 332, 16] |
| MiMo short r2 enabled | 8538161152 | 8542388224 | 394 | 394 | 249 | 8431599616 | 1801 | 1407 | 7325745152 | samples=35 gpuUtilMedian=62.0 gpuUtilMean=61.0 gpuUtilMax=74.0 nvidiaPeakUsedMiB=8906 | [11, 321, 4779, 41453, 3808, 264, 220, 16, 17, 23, 18295, 21966, 6937, 13, 271, 332, 16] |
| MiMo 8K disabled | 8538161152 | 8542388224 | 394 | 394 | 249 | 8431599616 | 115143 | 114749 | 7329939456 | samples=3249 gpuUtilMedian=26.0 gpuUtilMean=28.1 gpuUtilMax=96.0 nvidiaPeakUsedMiB=10532 | [96220, 112523, 96847, 104980, 109120, 271, 104980, 109120, 141267, 332, 99958, 108695, 95726, 97252, 96022, 109120, 9616] |
| MiMo 8K enabled | 8538161152 | 8542388224 | 394 | 394 | 249 | 8431599616 | 115143 | 114749 | 7329939456 | samples=2788 gpuUtilMedian=29.0 gpuUtilMean=30.9 gpuUtilMax=96.0 nvidiaPeakUsedMiB=10532 | [96220, 112523, 96847, 104980, 109120, 271, 104980, 109120, 141267, 332, 99958, 108695, 95726, 97252, 96022, 109120, 9616] |
| deepseek-coder short disabled | 853401600 | 853401600 | 157 | 157 | 157 | 853401600 | 197 | 26 | 15055847424 | samples=98 gpuUtilMedian=10.0 gpuUtilMean=11.7 gpuUtilMax=28.0 nvidiaPeakUsedMiB=1488 | [11, 285, 1182, 915, 13, 3398, 185, 185, 15466, 14054, 10105, 334, 4740, 11, 3082, 8, 17896] |
| deepseek-coder short enabled | 853401600 | 853401600 | 157 | 157 | 157 | 853401600 | 197 | 26 | 15055847424 | samples=98 gpuUtilMedian=10.0 gpuUtilMean=11.5 gpuUtilMax=21.0 nvidiaPeakUsedMiB=1484 | [11, 285, 1182, 915, 13, 3398, 185, 185, 15466, 14054, 10105, 334, 4740, 11, 3082, 8, 17896] |
| Qwen2.5-1.5B short disabled | 1116260864 | 1116260864 | 339 | 339 | 198 | 1110790656 | 393 | 42 | 14860812288 | samples=3 gpuUtilMedian=9.0 gpuUtilMean=9.0 gpuUtilMax=9.0 nvidiaPeakUsedMiB=1684 | [11, 323, 13403, 13, 576, 3974, 13876, 38835, 34208, 916, 279, 15678, 5562, 1393, 28990, 72349, 44378] |
| Qwen2.5-1.5B short enabled | 1116260864 | 1116260864 | 339 | 339 | 198 | 1110790656 | 393 | 42 | 14860812288 | samples=3 gpuUtilMedian=0.0 gpuUtilMean=0.0 gpuUtilMax=0.0 nvidiaPeakUsedMiB=1684 | [11, 323, 13403, 13, 576, 3974, 13876, 38835, 34208, 916, 279, 15678, 5562, 1393, 28990, 72349, 44378] |

### 4.3 llama.cpp reference summary

| Reference | Status | Runs | Prompt tokens | Predicted tokens | Prompt ms median ± stdev | Prefill tok/s median | Predicted ms median | Decode tok/s median | TPOT ms median ± stdev | Load/ready ms | GPU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MiMo short (16 tok) | OK | 5 | 16 | 16 | 67.453 ± 0.567 | 237.20 | 181.626 | 82.59 | 12.108 ± 0.107 | 4458.6 | samples=9, utilMedian=51, utilMean=51.2, utilMax=53, peakMiB=8710 |
| MiMo 8K (8182 tok) | OK | 5 | 8182 | 16 | 1518.661 ± 0.813 | 5387.64 | 208.414 | 71.97 | 13.894 ± 0.244 | 3813.0 | samples=63, utilMedian=99, utilMean=94.7, utilMax=100, peakMiB=9600 |
| MiMo 16K (16390 tok) | OK | 5 | 16390 | 16 | 3383.417 ± 6.557 | 4844.22 | 229.943 | 65.23 | 15.330 ± 0.093 | 3814.5 | samples=130, utilMedian=99, utilMean=94.0, utilMax=100, peakMiB=10384 |
| MiMo 32K (32779 tok) | OK | 5 | 32779 | 16 | 8090.501 ± 11.425 | 4051.54 | 281.767 | 53.24 | 18.784 ± 0.114 | 3682.4 | samples=298, utilMedian=99, utilMean=94.9, utilMax=100, peakMiB=11952 |
| deepseek-coder short (20 tok) | OK | 5 | 20 | 16 | 4.775 ± 0.421 | 4188.48 | 33.163 | 452.31 | 2.211 ± 0.299 | 779.0 | samples=2, utilMedian=0, utilMean=0.0, utilMax=0, peakMiB=1678 |
| Qwen2.5-1.5B short (16 tok) | OK | 5 | 16 | 16 | 5.691 ± 0.123 | 2811.46 | 39.769 | 377.18 | 2.651 ± 0.033 | 1281.8 | samples=2, utilMedian=3, utilMean=3.0, utilMax=3, peakMiB=1526 |

### 4.4 llama.cpp per-run measurements

| Reference | Run | Wall ms | Prompt tokens | Pred tokens | Prompt ms | Prefill tok/s | Predicted ms | Decode tok/s | TPOT ms | Tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MiMo short (16 tok) | 0 | 254.7 | 16 | 16 | 68.069 | 235.06 | 184.068 | 81.49 | 12.271 | [11, 321, 4779, 41453, 3808, 264, 220, 16, 17, 23, 18295, 21966, 6937, 13, 271, 332] |
| MiMo short (16 tok) | 1 | 254.0 | 16 | 16 | 67.745 | 236.18 | 181.027 | 82.86 | 12.068 | [11, 321, 4779, 41453, 3808, 264, 220, 16, 17, 23, 18295, 21966, 6937, 13, 271, 332] |
| MiMo short (16 tok) | 2 | 253.2 | 16 | 16 | 66.829 | 239.42 | 181.149 | 82.80 | 12.077 | [11, 321, 4779, 41453, 3808, 264, 220, 16, 17, 23, 18295, 21966, 6937, 13, 271, 332] |
| MiMo short (16 tok) | 3 | 256.8 | 16 | 16 | 66.771 | 239.62 | 184.289 | 81.39 | 12.286 | [11, 321, 4779, 41453, 3808, 264, 220, 16, 17, 23, 18295, 21966, 6937, 13, 271, 332] |
| MiMo short (16 tok) | 4 | 254.1 | 16 | 16 | 67.453 | 237.20 | 181.626 | 82.59 | 12.108 | [11, 321, 4779, 41453, 3808, 264, 220, 16, 17, 23, 18295, 21966, 6937, 13, 271, 332] |
| MiMo 8K (8182 tok) | 0 | 1789.7 | 8182 | 16 | 1517.397 | 5392.13 | 208.221 | 72.04 | 13.881 | [96220, 112523, 96847, 104980, 109120, 271, 104980, 109120, 141267, 332, 99958, 108695, 95726, 97252, 96022, 109120] |
| MiMo 8K (8182 tok) | 1 | 1789.5 | 8182 | 16 | 1518.642 | 5387.71 | 208.414 | 71.97 | 13.894 | [96220, 112523, 96847, 104980, 109120, 271, 104980, 109120, 141267, 332, 99958, 108695, 95726, 97252, 96022, 109120] |
| MiMo 8K (8182 tok) | 2 | 1791.1 | 8182 | 16 | 1518.661 | 5387.64 | 208.815 | 71.83 | 13.921 | [96220, 112523, 96847, 104980, 109120, 271, 104980, 109120, 141267, 332, 99958, 108695, 95726, 97252, 96022, 109120] |
| MiMo 8K (8182 tok) | 3 | 1762.2 | 8182 | 16 | 1518.804 | 5387.13 | 207.715 | 72.21 | 13.848 | [96220, 112523, 96847, 104980, 109120, 271, 104980, 109120, 141267, 332, 99958, 108695, 95726, 97252, 96022, 109120] |
| MiMo 8K (8182 tok) | 4 | 1797.5 | 8182 | 16 | 1519.676 | 5384.04 | 216.420 | 69.31 | 14.428 | [96220, 112523, 96847, 104980, 109120, 271, 104980, 109120, 141267, 332, 99958, 108695, 95726, 97252, 96022, 109120] |
| MiMo 16K (16390 tok) | 0 | 3702.3 | 16390 | 16 | 3374.151 | 4857.52 | 229.754 | 65.29 | 15.317 | [96220, 112523, 96847, 104980, 109120, 271, 104980, 109120, 95726, 332, 96356, 95912, 96621, 332, 95761, 4960] |
| MiMo 16K (16390 tok) | 1 | 3719.2 | 16390 | 16 | 3383.417 | 4844.22 | 232.039 | 64.64 | 15.469 | [96220, 112523, 96847, 104980, 109120, 271, 104980, 109120, 95726, 332, 96356, 95912, 96621, 332, 95761, 4960] |
| MiMo 16K (16390 tok) | 2 | 3677.5 | 16390 | 16 | 3378.395 | 4851.42 | 229.408 | 65.39 | 15.294 | [96220, 112523, 96847, 104980, 109120, 271, 104980, 109120, 95726, 332, 96356, 95912, 96621, 332, 95761, 4960] |
| MiMo 16K (16390 tok) | 3 | 3705.1 | 16390 | 16 | 3391.171 | 4833.14 | 229.943 | 65.23 | 15.330 | [96220, 112523, 96847, 104980, 109120, 271, 104980, 109120, 95726, 332, 96356, 95912, 96621, 332, 95761, 4960] |
| MiMo 16K (16390 tok) | 4 | 3715.2 | 16390 | 16 | 3385.569 | 4841.14 | 232.371 | 64.55 | 15.491 | [96220, 112523, 96847, 104980, 109120, 271, 104980, 109120, 95726, 332, 96356, 95912, 96621, 332, 95761, 4960] |
| MiMo 32K (32779 tok) | 0 | 8542.5 | 32779 | 16 | 8090.994 | 4051.29 | 282.624 | 53.07 | 18.842 | [96220, 112523, 96620, 96125, 100778, 7693, 220, 113728, 97792, 9616, 39, 4716, 7313, 95726, 108777, 97406] |
| MiMo 32K (32779 tok) | 1 | 8534.0 | 32779 | 16 | 8090.501 | 4051.54 | 282.249 | 53.14 | 18.817 | [96220, 112523, 96620, 96125, 100778, 7693, 220, 113728, 97792, 9616, 39, 4716, 7313, 95726, 108777, 97406] |
| MiMo 32K (32779 tok) | 2 | 8531.9 | 32779 | 16 | 8086.701 | 4053.45 | 281.767 | 53.24 | 18.784 | [96220, 112523, 96620, 96125, 100778, 7693, 220, 113728, 97792, 9616, 39, 4716, 7313, 95726, 108777, 97406] |
| MiMo 32K (32779 tok) | 3 | 8527.8 | 32779 | 16 | 8080.230 | 4056.69 | 279.936 | 53.58 | 18.662 | [96220, 112523, 96620, 96125, 100778, 7693, 220, 113728, 97792, 9616, 39, 4716, 7313, 95726, 108777, 97406] |
| MiMo 32K (32779 tok) | 4 | 8554.4 | 32779 | 16 | 8110.771 | 4041.42 | 278.592 | 53.84 | 18.573 | [96220, 112523, 96620, 96125, 100778, 7693, 220, 113728, 97792, 9616, 39, 4716, 7313, 95726, 108777, 97406] |
| deepseek-coder short (20 tok) | 0 | 44.3 | 20 | 16 | 5.044 | 3965.11 | 33.163 | 452.31 | 2.211 | [11, 285, 1182, 915, 13, 3398, 185, 185, 15466, 14054, 10105, 334, 4740, 11, 3082, 8] |
| deepseek-coder short (20 tok) | 1 | 39.8 | 20 | 16 | 4.514 | 4430.66 | 32.239 | 465.27 | 2.149 | [11, 285, 1182, 915, 13, 3398, 185, 185, 15466, 14054, 10105, 334, 4740, 11, 3082, 8] |
| deepseek-coder short (20 tok) | 2 | 43.1 | 20 | 16 | 4.775 | 4188.48 | 32.563 | 460.65 | 2.171 | [11, 285, 1182, 915, 13, 3398, 185, 185, 15466, 14054, 10105, 334, 4740, 11, 3082, 8] |
| deepseek-coder short (20 tok) | 3 | 50.1 | 20 | 16 | 4.667 | 4285.41 | 42.944 | 349.29 | 2.863 | [11, 285, 1182, 915, 13, 3398, 185, 185, 15466, 14054, 10105, 334, 4740, 11, 3082, 8] |
| deepseek-coder short (20 tok) | 4 | 45.3 | 20 | 16 | 5.587 | 3579.74 | 34.409 | 435.93 | 2.294 | [11, 285, 1182, 915, 13, 3398, 185, 185, 15466, 14054, 10105, 334, 4740, 11, 3082, 8] |
| Qwen2.5-1.5B short (16 tok) | 0 | 49.8 | 16 | 16 | 5.728 | 2793.30 | 40.752 | 368.08 | 2.717 | [11, 323, 13403, 13, 576, 3974, 13876, 38835, 34208, 916, 279, 15678, 5562, 1393, 28990, 72349] |
| Qwen2.5-1.5B short (16 tok) | 1 | 48.3 | 16 | 16 | 5.935 | 2695.87 | 39.513 | 379.62 | 2.634 | [11, 323, 13403, 13, 576, 3974, 13876, 38835, 34208, 916, 279, 15678, 5562, 1393, 28990, 72349] |
| Qwen2.5-1.5B short (16 tok) | 2 | 50.9 | 16 | 16 | 5.648 | 2832.86 | 39.849 | 376.42 | 2.657 | [11, 323, 13403, 13, 576, 3974, 13876, 38835, 34208, 916, 279, 15678, 5562, 1393, 28990, 72349] |
| Qwen2.5-1.5B short (16 tok) | 3 | 50.5 | 16 | 16 | 5.691 | 2811.46 | 39.618 | 378.62 | 2.641 | [11, 323, 13403, 13, 576, 3974, 13876, 38835, 34208, 916, 279, 15678, 5562, 1393, 28990, 72349] |
| Qwen2.5-1.5B short (16 tok) | 4 | 51.1 | 16 | 16 | 5.627 | 2843.43 | 39.769 | 377.18 | 2.651 | [11, 323, 13403, 13, 576, 3974, 13876, 38835, 34208, 916, 279, 15678, 5562, 1393, 28990, 72349] |


## 5. SM120 Kernel A/B Microbenchmark (Real Device)

| Op | In | Out | Seq | Generic ms | SM120 ms | Speedup | Generic GB/s | SM120 GB/s | Bit exact | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BATCH | 4096 | 4096 | 4 | 0.04273 | 0.04535 | 0.942× | 418.7 | 394.5 | True | OK |
| BATCH | 4096 | 4096 | 16 | 0.10080 | 0.07876 | 1.280× | 179.4 | 229.7 | True | OK |
| BATCH | 8192 | 4096 | 8 | 0.09796 | 0.07988 | 1.226× | 366.6 | 449.6 | True | OK |
| DECODE | 512 | 128 | 1 | 0.00877 | 0.00956 | 0.917× | 7.9 | 7.3 | True | OK |
| DECODE | 4096 | 127 | 1 | 0.00827 | 0.00992 | 0.833× | 66.8 | 55.7 | True | OK |
| DECODE | 4096 | 4096 | 1 | 0.01300 | 0.00868 | 1.497× | 1370.9 | 2052.5 | True | OK |
| DECODE | 8192 | 4096 | 1 | 0.02395 | 0.01584 | 1.512× | 1488.5 | 2250.7 | True | OK |
| DECODE | 4096 | 12288 | 1 | 0.05670 | 0.05205 | 1.089× | 943.1 | 1027.4 | True | OK |
| DECODE | 16384 | 4096 | 1 | 0.12102 | 0.08647 | 1.399× | 589.2 | 824.6 | True | OK |
| DECODE | 248320 | 4096 | 1 | 1.77910 | 1.30583 | 1.362× | 607.4 | 827.6 | True | OK |

## 6. Runtime Kernel Profile Evidence

| Kernel | MiMo short disabled | MiMo short enabled | MiMo 8K disabled | MiMo 8K enabled | deepseek-coder enabled | Qwen2.5 enabled |
| --- | --- | --- | --- | --- | --- | --- |
| add | 48 calls / 0.165 ms / host 0.199 ms | 48 calls / 0.159 ms / host 0.223 ms | 48 calls / 0.157 ms / host 0.181 ms | 48 calls / 0.162 ms / host 0.174 ms | — | — |
| add_qkv_bias_batch | — | — | — | — | — | 28 calls / 0.115 ms / host 0.197 ms |
| attention_decode_warps_f16 | — | — | — | — | — | 28 calls / 0.330 ms / host 0.203 ms |
| attention_prefill_mma_mw16_f16 | — | — | — | — | — | 28 calls / 0.348 ms / host 0.206 ms |
| conv1d_batch_causal_silu | 48 calls / 0.494 ms / host 0.338 ms | 48 calls / 0.592 ms / host 0.402 ms | 48 calls / 0.425 ms / host 0.231 ms | 48 calls / 0.398 ms / host 0.229 ms | — | — |
| delta_rule_batch | 48 calls / 5.346 ms / host 0.463 ms | 48 calls / 5.487 ms / host 0.529 ms | 48 calls / 5.243 ms / host 0.304 ms | 48 calls / 5.227 ms / host 0.292 ms | — | — |
| dequant_q8_0_split_to_f16 | 96 calls / 17.790 ms / host 0.615 ms | 96 calls / 17.863 ms / host 0.692 ms | 96 calls / 17.673 ms / host 0.396 ms | 96 calls / 17.608 ms / host 0.389 ms | — | — |
| embedding | — | — | — | — | — | 1 calls / 0.017 ms / host 0.010 ms |
| embedding_batch_q4_k | — | — | — | — | — | 1 calls / 0.044 ms / host 0.013 ms |
| gate_up_silu_q4_k | — | — | — | — | — | 28 calls / 0.885 ms / host 0.163 ms |
| gemm_f16_mma | 96 calls / 37.948 ms / host 0.548 ms | 96 calls / 38.111 ms / host 0.593 ms | 96 calls / 38.214 ms / host 0.334 ms | 96 calls / 37.910 ms / host 0.328 ms | — | — |
| gemm_q4_k_mmq_mma | — | — | — | — | — | 126 calls / 3.818 ms / host 0.772 ms |
| gemm_q4_k_mmq_mma_add | — | — | — | — | — | 42 calls / 2.624 ms / host 0.256 ms |
| gemm_q6_k_mmq_mma | — | — | — | — | — | 14 calls / 0.610 ms / host 0.085 ms |
| gemm_q6_k_mmq_mma_add | — | — | — | — | — | 14 calls / 3.476 ms / host 0.094 ms |
| gemv_q4_k_add | — | — | — | — | — | 28 calls / 0.319 ms / host 0.165 ms |
| gemv_q5_k_batch | — | — | — | — | 132 calls / 49.646 ms / host 1.213 ms | — |
| gemv_q5_k_warp | — | — | — | — | 132 calls / 4.410 ms / host 1.029 ms | — |
| gemv_q6_k_fast | — | — | — | — | 13 calls / 5.574 ms / host 0.128 ms | — |
| gemv_q6_k_warp | — | — | — | — | 13 calls / 0.256 ms / host 0.104 ms | 1 calls / 0.231 ms / host 0.005 ms |
| gemv_q8_0_batch_exact_split | 152 calls / 18.975 ms / host 1.309 ms | 48 calls / 2.363 ms / host 0.418 ms | 152 calls / 18.432 ms / host 0.820 ms | 48 calls / 2.211 ms / host 0.254 ms | — | — |
| gemv_q8_0_split_exact | 250 calls / 15.360 ms / host 1.279 ms | 48 calls / 0.628 ms / host 0.248 ms | 250 calls / 15.253 ms / host 0.954 ms | 48 calls / 0.628 ms / host 0.174 ms | — | — |
| hybrid_attention | 16 calls / 0.483 ms / host 0.146 ms | 16 calls / 0.484 ms / host 0.151 ms | 16 calls / 0.432 ms / host 0.094 ms | 16 calls / 0.426 ms / host 0.089 ms | — | — |
| kernel_129888542690944 | — | — | — | — | 48 calls / 0.615 ms / host 0.343 ms | — |
| kernel_129888562884944 | — | — | — | — | 48 calls / 0.713 ms / host 0.421 ms | — |
| kv_append_batch_f16 | — | — | — | — | — | 28 calls / 0.151 ms / host 0.211 ms |
| matmul | — | — | — | — | 48 calls / 1.583 ms / host 0.385 ms | — |
| matmulT | — | — | — | — | 48 calls / 1.092 ms / host 0.460 ms | — |
| mmvq_q4_k_add | — | — | — | — | — | 14 calls / 0.195 ms / host 0.075 ms |
| mmvq_q6_k | — | — | — | — | — | 1 calls / 0.242 ms / host 0.006 ms |
| mmvq_q6_k_add | — | — | — | — | — | 14 calls / 0.290 ms / host 0.078 ms |
| qkv_gather | 24 calls / 0.058 ms / host 0.108 ms | 24 calls / 0.100 ms / host 0.133 ms | 24 calls / 0.068 ms / host 0.090 ms | 24 calls / 0.075 ms / host 0.093 ms | — | — |
| qkv_rope_fused | — | — | — | — | — | 28 calls / 0.482 ms / host 0.256 ms |
| quantize_q8_1_decode | — | — | — | — | — | 29 calls / 0.087 ms / host 0.148 ms |
| quantize_x_mmq_q8_1 | — | — | — | — | — | 112 calls / 0.843 ms / host 0.661 ms |
| rmsnorm | 130 calls / 1.520 ms / host 0.930 ms | 130 calls / 1.699 ms / host 1.019 ms | 130 calls / 1.366 ms / host 0.654 ms | 130 calls / 1.394 ms / host 0.695 ms | 98 calls / 1.778 ms / host 1.113 ms | 114 calls / 0.821 ms / host 0.698 ms |
| rmsnorm_gated_silu | 48 calls / 0.425 ms / host 0.319 ms | 48 calls / 0.447 ms / host 0.352 ms | 48 calls / 0.484 ms / host 0.219 ms | 48 calls / 0.329 ms / host 0.226 ms | — | — |
| rope_half_batch | 32 calls / 0.416 ms / host 0.242 ms | 32 calls / 0.428 ms / host 0.240 ms | 32 calls / 0.388 ms / host 0.214 ms | 32 calls / 0.445 ms / host 0.214 ms | — | — |
| rope_llama_batch | — | — | — | — | — | 56 calls / 0.278 ms / host 0.355 ms |
| rope_llama_dual | — | — | — | — | — | 28 calls / 0.404 ms / host 0.175 ms |
| sigmoid_mul | 16 calls / 0.201 ms / host 0.105 ms | 16 calls / 0.238 ms / host 0.106 ms | 16 calls / 0.193 ms / host 0.078 ms | 16 calls / 0.173 ms / host 0.078 ms | — | — |
| silu_mul | 64 calls / 0.242 ms / host 0.293 ms | 64 calls / 0.236 ms / host 0.354 ms | 64 calls / 0.240 ms / host 0.232 ms | 64 calls / 0.245 ms / host 0.243 ms | 48 calls / 0.701 ms / host 0.400 ms | — |
| silu_mul_quantize_mmq | — | — | — | — | — | 28 calls / 0.116 ms / host 0.169 ms |
| sm120_gemv_q8_0_batch_exact_split | — | 104 calls / 12.236 ms / host 1.015 ms | — | 104 calls / 11.788 ms / host 0.552 ms | 12 calls / 1.030 ms / host 0.128 ms | — |
| sm120_gemv_q8_0_split_exact | — | 202 calls / 12.302 ms / host 1.142 ms | — | 202 calls / 12.157 ms / host 0.835 ms | 12 calls / 0.311 ms / host 0.100 ms | — |
| ssm_gate_activation | 24 calls / 0.124 ms / host 0.111 ms | 24 calls / 0.120 ms / host 0.144 ms | 24 calls / 0.118 ms / host 0.088 ms | 24 calls / 0.117 ms / host 0.091 ms | — | — |

Profiles show `sm120_gemv_q8_0_split_exact` and `sm120_gemv_q8_0_batch_exact_split` execute only in SM120-enabled runs for MiMo/deepseek-coder; Qwen2.5 enabled has zero `sm120_*` kernels because it has no Q8_0 weights. MiMo prefill for sequence length ≥32 uses `dequant_q8_0_split_to_f16` + `gemm_f16_mma` (generic) rather than SM120 batch.

## 7. Adapter and Model Compatibility Results

| Model | Family / adapter | Quantization | Executor / fused | Inference result | Compatibility status |
| --- | --- | --- | --- | --- | --- |
| MiMo-V2.6-Distill-Qwen-9B-heretic-Q8_0 | qwen35 / Qwen35Adapter VERIFIED | Q8_0 250, F32 177 | HybridTransformer; SM120 decode+batch selected | PASS; tokens identical generic/SM120/llama.cpp | PASS |
| Qwen3-8B Q2_K | qwen3 / Qwen3Adapter VERIFIED | Q2_K/Q3_K/Q4_K/Q6_K | GpuTransformer fused=true | PASS | PASS |
| Qwen2.5-1.5B Q4_K_M | qwen2 / Qwen2Adapter VERIFIED | Q4_K/Q6_K | GpuTransformer fused=true | PASS | PASS |
| Qwen2.5-0.5B Q5_0 mixed | qwen2 / Qwen2Adapter VERIFIED | Q5_0 133, Q8_0 13, Q6_K 12, Q4_K 12 | GpuTransformer fused=false; token_embd.weight rejected | PASS via CPU fallback (Q5_0 matmul: 0 CUDA kernels, 224 ms) | FAIL for GPU compatibility; unsupported Q5_0, not VRAM |
| Qwen3-0.6B Q4_K_M | qwen3 / Qwen3Adapter VERIFIED | Q4_K/Q6_K | GpuTransformer fused=true | PASS | PASS |
| Qwen4 35B A3B | qwen4exp / Qwen4ExpAdapter VERIFIED | Q4_K/Q6_K/BF16/Q5_0/F16 | Not instantiated | Not executed | BLOCKED — insufficient VRAM (33.6 GiB > 16 GB) |
| DeepSeek-MoE-16B Q2_K | deepseek V1 / DeepSeekV1Adapter VERIFIED | Q2_K/Q3_K/IQ4_NL/Q6_K | GpuTransformer fused=false; fused MoE not implemented; per-op CUDA works | PASS (slow: 7.5–9.8 s cold 2-token infer) | PASS per-op / fused MoE NOT VERIFIED |
| DeepSeek-R1-Distill-Llama-3B Q5_K_M | llama / Llama3Adapter VERIFIED | Q5_K/Q6_K | GpuTransformer fused=true | PASS | PASS |
| deepseek-coder-1.3B Q5_K_M | llama / Llama3Adapter VERIFIED | Q5_K 133, Q5_1 12, Q8_0 12, Q6_K 13 | GpuTransformer fused=false; blk.3.ffn_down rejected; SM120 executes 12 Q8_0 tensors | PASS via CPU fallback for Q5_1; tokens match llama.cpp | FAIL for GPU compatibility; unsupported Q5_1, not VRAM |
| Nemotron-H-8B Q2_K | nemotron_h / NemotronHAdapter VERIFIED | Q2_K/Q3_K/Q6_K | NemotronHTransformer | PASS; cold 2-token infer 4.5–5.9 s | PASS (slow) |
| Minitron-4B Q4_K_M | nemotron / NemotronAdapter VERIFIED | Q4_K/Q6_K | GpuTransformer fused=true | PASS | PASS |
| Gemma3-270m Q8_0 | gemma3 / Gemma3Adapter VERIFIED | Q8_0 127, F32 109 | GpuTransformer fused=true; dModel 640 below SM120 threshold | PASS | PASS (generic kernel by guard) |
| Llama3.2-3B Q4_K_M | llama / Llama3Adapter VERIFIED | Q4_K/Q6_K | GpuTransformer fused=true | PASS | PASS |
| Phi-3-mini Q4_K_M | phi3 / Phi3Adapter VERIFIED | Q4_K/Q5_K/Q6_K | GpuTransformer fused=true | PASS | PASS |
| DeepSeek2 | no local artifact | — | Not executed | Not executed | BLOCKED / NOT VERIFIED — no local GGUF |


## 8. Java Coding Workload Results

| Prompt task | MiMo Q8_0 (SM120 enabled) | Qwen2.5-1.5B Q4_K_M |
| --- | --- | --- |
| 1. Java 25 code analysis | FAIL — unrelated code, incorrect reasoning, repetition, no complete fix | FAIL — partial defect spotting, incomplete code, dialogue drift |
| 2. OOP architecture design | FAIL — degenerate repeated text, no coherent design | FAIL — generic responsibilities, invented interfaces |
| 3. Existing method reuse | FAIL — hallucinated helper signatures; corrected code frees result before returning | FAIL — repeats draft as corrected code |
| 4. Refactoring recommendation | FAIL — meta-loop, incomplete | FAIL — invents cache.getOrPut, repeats text |
| 5. JUnit test generation | FAIL — disallowed dependencies, nonexistent APIs, incomplete | FAIL — repeated imports, no valid tests |
| 6. Debugging concurrent defect | FAIL — corrupted/fragmented output, hallucinated overflow, no usable fix/test | FAIL — repeats original code unchanged |
| 7. Eclipse/OSGi/Tycho review | FAIL — fabricated enumeration/loops, partial points, no concrete fix | FAIL — generic boilerplate, no concrete fix |

Raw outputs: `/tmp/opencode/enr_sm120_validation/post/java_out/` and `java_out_qwen25/`. MiMo task-1 first 40 generated tokens match llama.cpp reference `llama_mimo_java_p1.json` exactly, confirming model-output quality rather than ENR decode corruption. Greedy raw completion without chat template was used.

## 9. Failures and Blockers Register

| Item | Category | Status | Details |
| --- | --- | --- | --- |
| Qwen2.5-0.5B Q5_0 token embedding | Unsupported quant format + silent CPU fallback | FAIL | Q5_0 token_embd.weight unsupported by fused path and CudaBackend.matmulQuantized; 0 CUDA kernels for Q5_0 matmul; CPU output correct; not VRAM |
| deepseek-coder-1.3B Q5_1 ffn_down | Unsupported quant format + silent CPU fallback | FAIL | 12 Q5_1 blk.*.ffn_down tensors unsupported; CPU fallback; 15.6–16.1 tok/s vs llama 452 tok/s |
| Qwen4 35B A3B | Insufficient VRAM | BLOCKED | 36,078,191,648 B file > 16,070,868,992 B free; adapter metadata verified only |
| DeepSeek2 real model | Missing local artifact | BLOCKED / NOT VERIFIED | No local DeepSeek2 GGUF; unit/reference tests pass |
| MiMo ENR 16K and 32K context | Not executed | NOT VERIFIED | llama.cpp reference measured; ENR limited to short + 8K |
| ENR vs llama.cpp performance parity | Performance gap | FAIL | MiMo 8K: ENR prefill 155–173 vs 5,388 tok/s; decode 10.3–10.6 vs 72 tok/s; short decode 50–57 vs 82.6 tok/s |
| MiMo SM120 prefill acceleration | Design limitation | FAIL | Prefill seq≥32 uses generic dequant+GEMM; SM120 batch only 2–31 tokens and decode only seq=1 |
| DeepSeek-MoE fused path | Fused executor unavailable | NOT VERIFIED | fallbackReason: MoE dense execution is not implemented in fused CUDA path; per-op CUDA runs correctly |
| Nemotron-H / DeepSeek-MoE speed | Performance | FAIL | NemotronH cold 2-token 4.5–5.9 s; DeepSeek-MoE 7.5–9.8 s; correct but slow |
| Cache hit rate metric | Instrumentation missing | NOT VERIFIED | No backend hit/miss counter; cache entries/bytes constant across repeats |
| Qwen2.5 tiny-run GPU utilization | Insufficient samples | NOT VERIFIED | 2–3 sampler samples due ~0.1 s run |
| Java coding quality | Model quality / prompt format | FAIL | Both tested models failed all 7 tasks for production quality |
| Test H initial assertion order | Validation test harness only | PASS after fix | Added cuda.ensureFusedReady() before assertion in test; production unchanged; Test H now PASS |


## 10. Build & Final Verdict

| Validation area | Status | Summary |
| --- | --- | --- |
| A. CUDA allocation lifecycle | PASS | Leaks fixed, transactional ownership, leases/eviction, OOM recovery, exact cleanup and counters; A–H and 13 models × 3 cycles PASS |
| B. SM120 kernel correctness | PASS | Module/symbol/selection verified, bit-exact microbenchmark, runtime SM120 calls in real models, identical tokens |
| C. SM120 real-model performance | PASS for decode gain; FAIL for llama.cpp parity; NOT VERIFIED for ENR 16K/32K | MiMo short decode +11.5% tok/s / −10.3% TPOT; 8K +2.9% / −3.0%; prefill unaffected by SM120; ENR far below llama.cpp |
| D. Adapter compatibility | FAIL overall; architecture adapters PASS | Supported formats/families pass; Q5_0/Q5_1 unsupported format CPU fallbacks; Qwen4 blocked by VRAM; DeepSeek2 no model |
| E. Java coding workload quality | FAIL | 7 tasks × 2 models failed correctness/completeness/architecture adherence |
| F. Production readiness | FAIL | Allocation infrastructure verified, but performance parity, silent CPU fallback for unsupported formats, blocked model/context coverage and coding quality prevent production readiness |

All raw logs and artifacts are under `/tmp/opencode/enr_sm120_validation/post/`. No Git mutations, destructive operations, downloads, quantization changes, SM120 threshold changes, or external process terminations were performed. Only test-harness ordering was adjusted in `enr-tests/src/test/java/ai/enr/tests/GpuAllocationLifecycleTest.java`; no application source was modified.
