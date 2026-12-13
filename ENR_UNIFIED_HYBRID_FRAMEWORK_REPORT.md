# ENR — Unified Hybrid Inference Architecture Framework: Report

**Date:** 2026-12-12 · **Repo:** `/home/petr/git/enr-221126` · **Java 25** · RTX 5070 Ti 16 GB

This report covers the *architectural-framework* deliverable and states precisely what is and is not implemented. It does not overclaim execution.

---

## 1. Final shared architecture

```
GGUF (metadata) ──► GgufReader.inspect (family-gate-free metadata view)
                         │
                         ▼
        ArchitectureRegistry  ── finds one ArchitectureAdapter by family
                         │
        ┌────────────────┼───────────────────────────┐
   LlamaLayoutAdapter  Qwen35Adapter             Qwen4ExpAdapter
   (llama/mistral/     (qwen35 / MiMo:           (qwen4exp: DeltaNet +
    qwen2/qwen3/…)      DeltaNet + gated attn)    MoE + hyper-connection + PLE …)
        └────────────────┴───────────────────────────┘
                         │  produces
                         ▼
             ArchitectureDescriptor  (unified, execution-agnostic:
             dims, layer schedule ↑↓, norm variant, rope, SSM/MoE/HC specs,
             required Capability set)
                         │
                         ▼
             ExecutionPlanner + RuntimeCapabilities
                         │  → ExecutionPlan { executable?, missing Capability + reason }
                         ▼
        (future) Shared Hybrid Execution Engine  → verified GatedDeltaNet primitive,
                 shared CUDA/tensor/cache/generation infrastructure
```

One metadata reader, one registry, one descriptor, one planner. Adapters describe *what* the model is; the shared core owns *how* to run it. `GatedDeltaNet` (the verified delta-rule primitive) is reused, not duplicated.

## 2. MiMo adapter implementation

`Qwen35Adapter` parses the real `qwen35` GGUF into a descriptor: family, dims, **hybrid layer schedule** (24 Gated DeltaNet + 8 gated full-attention — derived from `full_attention_interval`, matching the HF `layer_types` 3:1 pattern), **`SsmSpec`** (`conv_kernel`, `state_size`, `group_count`, `inner_size`, `time_step_rank` from `ssm.*`), **1-centered RMSNorm**, **M-RoPE** (`rope.dimension_sections`), dense SwiGLU MLP, and required capabilities `{GATED_ATTENTION, DELTANET, CONV1D, DENSE_SWIGLU, MROPE, RMS_NORM_ONE_CENTERED}`.

## 3. Qwen adapter implementation

`Qwen4ExpAdapter` reuses `QwenHybrid.parse` (shared base: dims/schedule/SSM/rope) and adds: **`MoeSpec`** (`expert_count=256`, `expert_used_count=8`, expert/shared FFN sizes), **`HyperConnectionSpec`** (`count=4`, `low_rank`), and required capabilities `{…, MOE_TOPK, HYPER_CONNECTION, PER_LAYER_EMBEDDINGS, ATTENTION_INDEXER, MTP}`. All values verified against the real GGUF.

## 4. Shared components reused

- `GatedDeltaNet` (verified delta-rule core) — reused as the `DELTANET` primitive (marked "primitives implemented, wiring pending").
- `GgufReader` — reused (new `inspect()` exposes metadata without the execution gate; the existing `read()` path is untouched).
- `QwenHybrid.parse` — shared by both Qwen adapters (composition, not inheritance).
- `ArchitectureDescriptor.hybridMixers` — shared schedule builder.

## 5. New architecture-specific operations

Descriptor parsing per family, hybrid layer-schedule derivation, SSM/MoE/HC spec extraction, and capability requirement sets. No new inference kernels were added this session.

## 6. CUDA implementation details

**Not implemented this session.** No delta-rule / gated-attention / MoE CUDA kernels were added. The verified delta rule is a CPU reference (`GatedDeltaNet`).

## 7. Real-model acceptance evidence — MiMo

**Framework recognition + planning: VERIFIED.** `ArchitectureFrameworkTest.realMiMoDescriptorAndPlan` ran against the real 8.9 GB MiMo GGUF (not skipped) and asserted: family `qwen35`, 32 layers, **24 DeltaNet + 8 full-attention**, `SsmSpec.inner=4096/state=128`, `MROPE`, `RMS_NORM_ONE_CENTERED`; and the plan is **not executable** with `DELTANET` reported as *"primitive implemented and numerically verified; layer wiring pending"* plus missing `GATED_ATTENTION`, `MROPE`, `CONV1D`, `RMS_NORM_ONE_CENTERED`.

**Actual inference: NOT IMPLEMENTED / NOT VERIFIED.** MiMo prefill/decode/streaming/multi-turn were **not** run natively. The loader still rejects `qwen35` for execution with a precise diagnostic.

## 8. Real-model acceptance evidence — Qwen

**Framework recognition + planning: VERIFIED.** `realQwen4DescriptorAndPlan` ran against the real 34 GB Qwen4 GGUF and asserted: family `qwen4exp`, 41 layers, hybrid, `MoeSpec{256 experts, top-8}`, `HyperConnectionSpec{count=4}`, not executable, with `MOE_TOPK`, `HYPER_CONNECTION`, `PER_LAYER_EMBEDDINGS`, `ATTENTION_INDEXER` all reported missing.

**Actual inference: NOT IMPLEMENTED / NOT VERIFIED.** Not run; 34 GB also exceeds the 16 GB VRAM budget.

## 9. Numerical correctness results

- **Gated DeltaNet: NUMERICALLY-VERIFIED.** `GatedDeltaNetTest` proves the recurrent (decode) and chunked (prefill) formulations agree to ≤8.5e-8 relative, with the recurrent **state bit-identical** across all shapes/padding/chunk sizes, and an exact hand-computed case. (No external reference runtime is available in this environment; verification is by independent mathematical cross-check.)
- Descriptor correctness: verified against the real GGUF metadata (§7, §8).

## 10. Performance and memory measurements

**Not applicable** — the models are not executed natively. No throughput/VRAM numbers are claimed.

## 11. Full regression results

`mvn clean test` → **BUILD SUCCESS, 329 tests, 0 failures** (includes the new framework tests and the real-MiMo/real-Qwen4 descriptor tests). Existing architectures (Llama, Mistral, Qwen2, Qwen3) and all prior work remain intact; no regression.

## 12. Remaining limitations

1. **Hybrid execution engine not implemented.** Recognition and planning work; the executor that wires the (verified) delta rule + conv1d + gated norm + gated attention + M-RoPE + dense/MoE MLP into a per-layer run, with KV + recurrent state, is not built. Exact missing capabilities are reported per-model by the planner.
2. **Qwen4 MoE / hyper-connections / PLE / attention-indexer / MTP** primitives not implemented; **34 GB** exceeds 16 GB VRAM (needs offload).
3. **No external reference oracle** (`transformers`/`torch`/`llama.cpp` absent) for end-to-end logit verification — the delta rule was verified by independent cross-check only.
4. **No CUDA kernels** for the hybrid ops (delta-rule CUDA, gated attention, MoE); MiMo is Q8_0, outside the fast Q4_K/Q6_K path.

## Capability classification

| Capability | Status |
|---|---|
| Extensible adapter framework (registry, adapters, descriptor) | **IMPLEMENTED**, **UNIT-TESTED** |
| Capability detection + missing-capability diagnostics + execution plans | **IMPLEMENTED**, **UNIT-TESTED** (real GGUFs) |
| Separation of recognition vs execution readiness | **IMPLEMENTED** |
| New adapter registers without touching others | **IMPLEMENTED**, **TESTED** |
| Gated DeltaNet primitive (recurrent + chunked) | **IMPLEMENTED**, **UNIT-TESTED**, **NUMERICALLY-VERIFIED** |
| MiMo (`qwen35`) recognition + descriptor | **IMPLEMENTED**, **UNIT-TESTED** (real GGUF) |
| Qwen4 (`qwen4exp`) recognition + descriptor incl. MoE/HC | **IMPLEMENTED**, **UNIT-TESTED** (real GGUF) |
| MiMo native execution | **NOT IMPLEMENTED** |
| Qwen4 native execution | **NOT IMPLEMENTED** |
| CUDA kernels for hybrid ops | **NOT IMPLEMENTED** |
| Real-model inference (MiMo/Qwen4) | **NOT VERIFIED** |
| Existing architectures (Llama/Mistral/Qwen2/Qwen3) regression | **VERIFIED** (329 tests) |

## Conclusion

The **extensible, architecture-agnostic framework** — unified descriptor, adapter registry, capability detection, execution planning with explicit missing-capability diagnostics, and a demonstrated third-adapter-extension path — is implemented, tested against the real MiMo and Qwen4 GGUFs, and reuses the numerically verified `GatedDeltaNet` core without duplication. **Full native execution of MiMo/Qwen4 is not delivered**: the hybrid execution engine, MoE/hyper-connection/PLE/indexer/MTP operations, and CUDA kernels remain unimplemented, and there is no reference oracle in this environment for end-to-end numerical verification. The framework now makes those gaps explicit and per-model rather than silent. No commits/pushes/resets were performed; all user changes are preserved.
