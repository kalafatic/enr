# ENR GPU Architecture Audit

**Date:** 2026-12-20  
**Repository:** `/home/petr/git/enr-221126`  
**HEAD:** `00eb1fd543c882a1e4ba65e28c24098b73df2b95`  
**Mode:** Investigation + implementation audit (working tree preserved)

---

## 1. Executive Summary

ENR already has a single, substantial CUDA backend rather than a set of isolated toy kernels. The correct evolutionary path is to extend `CudaBackend`/`CudaDriver`/`GpuTransformer` with capability discovery, a declarative kernel registry/plan and an isolated SM120 kernel module, while keeping the existing generic CUDA kernels, adapters, inference engine, KV cache, session manager and memory/residency mechanisms untouched.

The audit confirmed:

1. GPU specialization belongs in the existing compute backend and optional kernel interfaces (`ComputeBackend`, `HybridKernels`, `MlaKernels`), below model adapters.
2. `GpuTransformer` already implements explicit compatibility checking and an explicit fallback reason; it is the natural planning point for per-model kernel selection.
3. `CudaBackend` already owns PTX modules, function handles, weight caches, scratch pool, graphs and profiling; the registry must integrate there, not create a second runtime.
4. Existing `CudaBackend` dispatch contains hard-coded shape/format branches and property switches; replacing them wholesale would be high regression risk. The minimal safe integration is to register the existing kernels as generic CUDA descriptors and route the first optimized operation (Q8_0 quantized matvec/matmul) through planning-time selection, leaving existing generic kernels as reference/fallback.
5. A real pre-existing defect exists on the uncached Q8_0 weight path under low free VRAM (repack skipped when cache budget became 0). It was fixed as part of the memory-aware capability work.

## 2. Class and Component Inventory

### 2.1 Existing (inspected, preserved)

| Component | Responsibility | Audit notes |
|---|---|---|
| `ai.enr.compute.ComputeBackend` | Backend contract (`matmul`, `matmulStableWeight`, `matmulQuantized`, norm/activation/attention) | Public API preserved; defaults provide CPU reference semantics |
| `ai.enr.compute.HybridKernels` | Optional hybrid/MiMo/Qwen35 extension (`deltaRuleBatch`, `causalConv1dBatch`, gated norm, hybrid attention, Mamba-2, fused Q8 decode blocks) | Existing extension pattern reused; unchanged by this wave |
| `ai.enr.compute.MlaKernels` | Optional DeepSeek absorbed MLA decode | Unchanged |
| `ai.enr.compute.DeviceInfo` / `DeviceType` / `Backends` | Device metadata and ServiceLoader backend discovery | Unchanged; CUDA backend remains single ServiceLoader entry |
| `ai.enr.compute.cuda.CudaDriver` | FFM bindings for driver API (init, device query, context, memory, module, launch, stream, graph, event, function attributes) | Extended with verified attribute constants and `cuDriverGetVersion` error check; no API break |
| `ai.enr.compute.cuda.CudaBackend` | Full CUDA backend + optional interfaces | Extended with capability snapshot, registry/plan, SM120 module, selected Q8_0 dispatch, explicit support status, uncached repack fix; no duplicate backend |
| `ai.enr.runtime.GpuTransformer` | Fused dense GPU executor (standard and spec-extended paths) | Extended to plan model kernel selections at `prepare()` and use selected Q8_0 handles; fallback semantics preserved |
| `ai.enr.runtime.ArchitectureExecutors` | Maps adapter `ExecutorKind` to runtime executor | Unchanged; STANDARD + CudaBackend still yields `GpuTransformer` |
| `ai.enr.runtime.ModelManager` / `EnrRuntime` / `ModelInstance` | Model lifecycle, backend selection, sessions | Unchanged; no new managers/engines/caches |
| `ai.enr.inference.*` (Transformer, HybridTransformer, DeepSeekTransformer, Qwen4Transformer, NemotronHTransformer, ModelWeights, KVCache) | Inference execution, shared KV/weight infrastructure | Unchanged |
| `ai.enr.inference.arch.*` | Registered architecture adapters and shared adapter hierarchy | Unchanged |

### 2.2 New components (this wave)

| Class | Package | Responsibility |
|---|---|---|
| `GpuProfile` | `ai.enr.compute.cuda` | Architecture profile/family/target mapping (`BLACKWELL_SM120`, `BLACKWELL_SM100`, `HOPPER_SM90`, `ADA_SM89`, `AMPERE_SM86/SM80`, `TURING_SM75`, `VOLTA_SM70`, `GENERIC_CUDA`, `UNKNOWN`); exact vs compatible-family predicates |
| `GpuCapabilities` | `ai.enr.compute.cuda` | Immutable verified hardware/driver snapshot with builder, unavailable factory, feature predicates derived from compute capability/driver |
| `GpuSupportStatus` | `ai.enr.compute.cuda` | Explicit four-layer status: hardware / toolkit / kernel / runtime |
| `GpuDetector` | `ai.enr.compute.cuda` | Probe-based discovery (real driver + injectable fake probe for tests); queries only attributes/name/total memory/driver version; inspects bundled PTX headers for toolkit compatibility; no context/VRAM allocation |
| `KernelTier` | `ai.enr.compute.cuda` | Explicit fallback hierarchy rank: `EXACT_ARCH` → `COMPATIBLE_FAMILY` → `GENERIC_CUDA` → `EXISTING_FALLBACK` |
| `KernelOp` | `ai.enr.compute.cuda` | Extensible operation kinds (matmul, quant matvec/matmul/repack, dequant, rmsnorm, rope, kv append, attention prefill/decode/hybrid, MLA, MLP fusion, activation, embedding, argmax, CUDA graph and future coding ops) |
| `ExecutionMode` | `ai.enr.compute.cuda` | `DECODE`, `PREFILL`, `GENERIC` with sequence-derived default |
| `KernelQuery` | `ai.enr.compute.cuda` | Complete selection request: op, ggml type, in/out dims, seq/batch, head geometry, context length, nkey, mode, required/available VRAM, required feature flags; builder |
| `KernelDescriptor` | `ai.enr.compute.cuda` | Declarative registration: id, op, tier, module resource/function, target profile/min CC, quant type set, in/out dim ranges, alignment, modes, seq/batch/context ranges, VRAM minimum, feature requirements, priority, enabled |
| `KernelSelection` | `ai.enr.compute.cuda` | Immutable selection result with chosen kernel, tier, reason and evaluation diagnostics (`considered`) |
| `KernelRegistry` | `ai.enr.compute.cuda` | Deterministic selection with tier ranking, priority, specificity; explicit rejection reasons; `selectRequired` throws `KernelUnavailableException`; no CPU kernel selection |
| `KernelPlan` | `ai.enr.compute.cuda` | Thread-safe planning-time cache of selections per unique query; runtime availability predicate; invalidation |
| `GpuKernelDescriptors` | `ai.enr.compute.cuda` | Built-in 104-descriptor registry: 102 generic existing kernel descriptors + 2 isolated SM120 exact-architecture descriptors |

### 2.3 New resources

| Path | Purpose |
|---|---|
| `enr-compute-cuda/src/main/cuda/sm120_kernels.cu` | Isolated Blackwell SM120 Q8_0 split-layout decode and batch kernel source |
| `enr-compute-cuda/src/main/resources/ai/enr/compute/cuda/enr_sm120_kernels.ptx` | Compiled PTX resource (`.version 8.8`, `.target sm_120`) loaded only on exact SM120 |
| `scripts/compile_sm120_ptx.py` | NVRTC build script mirrors existing prefill/hybrid scripts; build-time only |

## 3. Existing Execution Flows and Data Paths

### 3.1 Model Load to GPU Dispatch

1. `ModelInstance` constructs `TransformerConfig` and `ModelWeights`, then calls `ArchitectureExecutors.create(...)`.
2. For `STANDARD` + `CudaBackend`, `GpuTransformer` constructor:
   - determines extended vs legacy dense path and validates layout/spec/weights;
   - computes explicit `fallbackReason` (`computeFallbackReason`) and sets `fused = fallbackReason == null`;
   - computes `kvHalf` via `cuda.supportsMultiWarpAttention(...)`.
3. `ModelInstance` calls `gpu.ensureReadyForInference()` → `CudaBackend.ensureReady()` + `GpuTransformer.prepare()`.
4. `prepare()` uploads/pins model weights (Q8_0 repacked to split layout), norms, biases, then plans model kernel selections (`planModelKernels`).
5. `forward()` locks per-model `gpuLock`, ensures context on the current virtual-thread carrier, grows KV if needed, dispatches decode/prefill, downloads logits.

### 3.2 Existing Memory and KV Ownership

- Model weights: `ModelWeights` host arrays → `CudaBackend` quantized weight cache (`pinned=true` for model weights; unpinned LRU for transient per-op weights).
- Activations: `GpuTransformer` session scratch allocation plus transient prefill allocations tracked/freed in `finally`; `CudaBackend` scratch pool recycles short-lived allocations.
- KV cache: `GpuTransformer.FusedSession` device-resident K/V per `KVCache`, weakly keyed + explicit `releaseSession`; `HybridTransformer`/`Qwen4Transformer` use `CudaBackend` resident buffers keyed by host `float[]` identity.
- Shared CUDA context persists across model unload/reload; `close()` unloads backend modules (including new SM120 module), frees backend caches/buffers, leaves shared context for other models.
- No new memory manager or KV cache was introduced.

### 3.3 Quantization Mapping

| Type | Layout | CUDA production paths | Constraints |
|---|---|---|---|
| `Q4_K` | 256-block, 144 B/block | warp decode, batch, MMQ-MMA prefill, FP16-MMA, fused gate/up, QKV/add, dp4a optional | `in % 256 == 0` |
| `Q6_K` | 256-block, 210 B/block | warp decode, batch, MMQ-MMA prefill, FP16-MMA, fused gate/up, QKV/add | `in % 256 == 0` |
| `Q8_0` | 32-block, 34 B/block → repacked split `[int8 data | fp16 scales]` | split exact decode, split exact batch, FP16-MMA batch for seq>=32, embedding, hybrid fused decode blocks | `in % 32 == 0`; split pointer layout expects `wPtr + rows*cols` scales |
| `Q5_K` | 256-block, 176 B/block | warp/batch/embedding | `in % 256 == 0` |
| `Q2_K`/`Q3_K` | 256-block, 84/110 B/block | extra warp/batch/embedding | `in % 256 == 0` |
| `IQ4_NL` | 32-block, 18 B/block | extra kernel path in `CudaBackend.matmulQuantized` | `in % 32 == 0` |
| `F32`/`F16`/`BF16` | tensor | base `matmul`, generic per-op path | non-quantized |

### 3.4 CUDA Graphs and Profiling

- `CudaBackend` captures decode sequences on a dedicated non-blocking stream; kernel launches route through `launchStreamOverride`; `launchDecodeGraph` updates pinned parameter slots and replays; failure disables graphs with explicit reason.
- `GpuTransformer.canUseDecodeGraph()` checks backend availability, profiling off, opt-in switches, shapes/quant types.
- Kernel selection is done before capture/planning (model `prepare()` + plan cache), so graph topology sees stable selected handles.
- Profiler records event timings keyed by `kernelNames` (including SM120 symbols when loaded).

## 4. Compatibility Risks and Mitigations

| Risk | Assessment | Mitigation implemented |
|---|---|---|
| Breaking existing adapters/executors | No adapter touched; `ArchitectureExecutors` unchanged | Existing adapter/executor selection preserved; regression tests run |
| Breaking existing generic kernel behavior | SM120 specialization only replaces Q8_0 paths when exact arch + thresholds + property enabled; generic remains fallback | Bit-exact parity tests vs generic + CPU; property `-Denr.gpu.sm120.enabled=false` disables; runtime module failure falls back |
| PTX target assumptions | Four resources are `sm_120`; base is `sm_90` | Registry descriptors declare actual minimum CC; unavailable/unsupported hardware yields explicit fallback rather than silent CPU |
| Silent CPU fallback | Selection registry never returns a CPU kernel | `KernelSelection` explicit `EXISTING_FALLBACK` + reason; `selectRequired` throws; existing legacy CPU fallback documented separately |
| PTX module load failure of optional SM120 module | Could break backend init | Modern `loadSm120Module` catches errors, unloads partial module, logs warning, sets runtime unavailable; registry then selects generic CUDA |
| Per-launch registry scan overhead | Could add decode overhead | `KernelPlan` caches immutable selection per query; model-level planning in `GpuTransformer.prepare()`; dispatch uses cached selection |
| Q8_0 uncached repack regression | Pre-existing defect under low free VRAM | Fixed in both cached and uncached upload paths; tests exercise low-VRAM conditions |
| API compatibility | Added methods/classes only; no removed/changed existing signatures | `CudaBackend` existing getters/fields retained; `ComputeBackend`/`HybridKernels`/`MlaKernels` unchanged |

## 5. Minimal Extension Points Established

1. **Detection:** `CudaBackend.capabilities()` / `GpuDetector.detect()`; no allocations.
2. **Registration:** add a `KernelDescriptor` in `GpuKernelDescriptors` (or construct a `KernelRegistry` in tests/extensions).
3. **Selection:** `KernelQuery` + `KernelRegistry.select`/`KernelPlan.select`.
4. **Backend resolution:** new module resources loaded/verified in `CudaBackend.initModule()` with runtime availability predicate `isKernelRuntimeAvailable`.
5. **Model planning:** `GpuTransformer.prepare()` pre-plans model shapes and exposes `plannedKernels()` diagnostics.
6. **Dispatch:** replace existing hard-coded branch incrementally with selected handle; generic handle remains explicit fallback.

This satisfies the modular/extensible target while preserving the existing inference engine, adapters, memory/KV/session infrastructure and provider API behavior.
