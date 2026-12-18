# ENR Architecture Adapter Isolation Report

**Date:** 2026-12-17 · **Repository:** `/home/petr/git/enr-221126` · **Java 25**

## Scope

Phase A of the remediation task: verify and harden the one-runtime / independent-architecture-adapter boundary so each model family's architecture-specific behaviour is owned by its adapter, and shared-core changes cannot silently leak into another family.

## Actual architecture boundaries (inspected, not assumed)

The adapter framework already exists and is the single extension point:

- `enr-inference/src/main/java/ai/enr/inference/arch/ArchitectureAdapter.java` — adapter contract: `id()`, `recognizes(family)`, `describe(GgufModelView)` → `ArchitectureDescriptor`, and `ExecutorKind` (STANDARD / HYBRID / QWEN4 / DEEPSEEK).
- `ArchitectureRegistry.java` — `withBuiltins()` registers exactly `LlamaLayoutAdapter`, `Qwen35Adapter`, `Qwen4ExpAdapter`, `DeepSeekAdapter`; `find(family)` is deterministic first-match; `describe()` throws for unknown families (no ambiguous fallback).
- `ArchitectureDescriptor.java` — unified descriptor + `Capability` enum (`ATTENTION_GQA, GATED_ATTENTION, DELTANET, CONV1D, DENSE_SWIGLU, MOE_TOPK, HYPER_CONNECTION, PER_LAYER_EMBEDDINGS, ATTENTION_INDEXER, MTP, PARTIAL_ROPE, MROPE, RMS_NORM_ONE_CENTERED, MLA, MLA_LEGACY_KV_B`) and nested specs (`MlaSpec`, `RopeSpec`, `SsmSpec`, `MoeSpec`, `HyperConnectionSpec`).
- `RuntimeCapabilities.java` — engine execution capability set (declarative), separated from recognition.
- `ExecutionPlanner.java` / `ExecutionPlan.java` — computes executability and lists missing capabilities explicitly.
- `ModelIntrospector.java` — `introspect(Path)` → recognition + plan.
- `enr-runtime/.../ArchitectureExecutors.java` — maps `adapter.executorKind()` to the single shared executor (`GpuTransformer`/`Transformer`, `HybridTransformer`, `Qwen4Transformer`, `DeepSeekTransformer`).

## Implemented changes

1. **Removed the duplicated family switch in `HybridTransformer.supports(Architecture)`.** It previously hard-coded `case "qwen35", "qwen3next"`; it now delegates to the adapter registry (`ArchitectureRegistry.withBuiltins().find(family)` and checks `executorKind() == HYBRID`). File: `enr-inference/src/main/java/ai/enr/inference/HybridTransformer.java`.

## Added tests

`enr-tests/src/test/java/ai/enr/tests/AdapterIsolationTest.java` (new, 6 tests):

| Test | Asserts |
|---|---|
| familiesAreRecognizedByExactlyOneAdapter | 12 families map to their adapter id; each family is recognised by exactly one built-in adapter |
| unknownFamilyFailsExplicitly | unknown family → `find` empty and `describe` throws `IllegalArgumentException` |
| executorKindsAreDeterministicAndDistinct | STANDARD/HYBRID/QWEN4/DEEPSEEK mapping |
| qwen35AndQwen4RequiredCapabilitiesAreIndependent | Qwen4 extra caps (MOE_TOPK, HYPER_CONNECTION, PER_LAYER_EMBEDDINGS, ATTENTION_INDEXER) not required by Qwen35; Qwen35 carries no MoE/hyper-connection spec |
| deepSeekLegacyAndSplitDifferOnlyByLegacyCapability | split attn_k_b/attn_v_b → no `MLA_LEGACY_KV_B`; legacy attn_kv_b → requires it; both require `MLA` |
| runtimeCapabilitiesDoNotOverclaim | executable contains MLA + MLA_LEGACY_KV_B + MOE_TOPK + DELTANET; does not claim MTP |

Existing coverage retained: `ArchitectureFrameworkTest` (8 tests — registry recognition, real MiMo/Qwen4 descriptor+plan, DeepSeek legacy/split, planner missing-capability, custom adapter registration).

## Verification

- `mvn test -pl enr-tests -Dtest=AdapterIsolationTest,ArchitectureFrameworkTest` → **14 tests, 0 failures**.
- Full default suite → **469 tests, 0 failures, 0 errors, 55 skipped** (BUILD SUCCESS).

## Status

- Adapter contract + capability model + registry + planner: **IMPLEMENTED** (pre-existing), **UNIT_TESTED**.
- Family-switch deduplication (`HybridTransformer.supports`): **IMPLEMENTED**, **UNIT_TESTED**.
- Remaining isolation observation (documented, not changed in this phase): `RuntimeCapabilities` is consulted at load time via `NativeReadiness`/`ExecutionPlanner`, while `ArchitectureExecutors` selects the executor by `executorKind()`; `GpuTransformer.computeFallbackReason` encodes the llama-layout tensor/quant assumptions. These are single-owner (llama executor) and do not currently require a shared-interface change.
