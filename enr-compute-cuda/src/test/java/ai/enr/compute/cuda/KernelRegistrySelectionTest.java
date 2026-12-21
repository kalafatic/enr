package ai.enr.compute.cuda;

import ai.enr.core.gguf.GgufQuant;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.*;

/** Pure-Java kernel registry/selection tests with mocked capability snapshots. */
class KernelRegistrySelectionTest {

    private static final int Q4_K = GgufQuant.GGML_TYPE_Q4_K;
    private static final int Q6_K = GgufQuant.GGML_TYPE_Q6_K;
    private static final int Q8_0 = GgufQuant.GGML_TYPE_Q8_0;

    private static GpuCapabilities caps(int major, int minor) {
        return caps(major, minor, 13020, true, 16L << 30);
    }

    private static GpuCapabilities caps(int major, int minor, int driverVersion,
                                        boolean toolkit, long totalMemory) {
        return GpuCapabilities.builder()
                .hardwareSupported(true).deviceIndex(0).deviceName("Mock")
                .computeCapability(major, minor).totalMemoryBytes(totalMemory)
                .smCount(70).warpSize(32).maxThreadsPerBlock(1024)
                .maxThreadsPerMultiProcessor(1536).maxBlocksPerMultiProcessor(24)
                .maxSharedMemoryPerBlock(49152).maxSharedMemoryPerBlockOptin(101376)
                .maxSharedMemoryPerMultiProcessor(102400).maxRegistersPerBlock(65536)
                .maxRegistersPerMultiProcessor(65536).l2CacheSizeBytes(48 << 20)
                .driverCudaVersion(driverVersion).asyncEngineCount(2)
                .toolkitSupported(toolkit, toolkit ? "ok" : "old driver").build();
    }

    private static KernelQuery matvec(int type, int in, int out) {
        return KernelQuery.builder(KernelOp.QUANT_MATVEC)
                .ggmlType(type).inDim(in).outDim(out).seqLen(1)
                .mode(ExecutionMode.DECODE).build();
    }

    private static KernelQuery matmul(int type, int in, int out, int seq) {
        return KernelQuery.builder(KernelOp.QUANT_MATMUL)
                .ggmlType(type).inDim(in).outDim(out).seqLen(seq)
                .mode(ExecutionMode.PREFILL).build();
    }

    @Test
    void sm120ExactKernelSelectedOnBlackwellWhenValidatedAndEnabled() {
        KernelRegistry registry = KernelRegistry.builtins(true);
        KernelSelection selection = registry.select(caps(12, 0), matvec(Q8_0, 4096, 4096));
        assertTrue(selection.available());
        assertEquals(KernelTier.EXACT_ARCH, selection.tier());
        assertEquals("sm120.gemv_q8_0_split_exact", selection.kernelId());
        assertTrue(selection.considered().stream()
                .anyMatch(s -> s.contains("generic.gemv_q8_0_split_exact: eligible")));
    }

    @Test
    void sm120KernelNotSelectedWhenDisabledByConfiguration() {
        KernelRegistry registry = KernelRegistry.builtins(false);
        KernelSelection selection = registry.select(caps(12, 0), matvec(Q8_0, 4096, 4096));
        assertTrue(selection.available());
        assertEquals(KernelTier.GENERIC_CUDA, selection.tier());
        assertEquals("generic.gemv_q8_0_split_exact", selection.kernelId());
    }

    @Test
    void sm120KernelRespectsDimensionConstraintAndFallsBackToGeneric() {
        KernelRegistry registry = KernelRegistry.builtins(true);
        KernelSelection small = registry.select(caps(12, 0), matvec(Q8_0, 512, 128));
        assertEquals("generic.gemv_q8_0_split_exact", small.kernelId());
        assertTrue(small.considered().stream()
                .anyMatch(s -> s.startsWith("sm120.gemv_q8_0_split_exact: inDim")));
        // Small output shapes also stay on the generic kernel (specialization
        // was measured slower for tiny grids).
        KernelSelection shortOut = registry.select(caps(12, 0), matvec(Q8_0, 4096, 127));
        assertEquals("generic.gemv_q8_0_split_exact", shortOut.kernelId());
        assertTrue(shortOut.considered().stream()
                .anyMatch(s -> s.startsWith("sm120.gemv_q8_0_split_exact: outDim")));
    }

    @Test
    void runtimeUnavailableExactKernelFallsBackExplicitlyToGeneric() {
        KernelRegistry registry = KernelRegistry.builtins(true);
        KernelSelection selection = registry.select(caps(12, 0), matvec(Q8_0, 4096, 4096),
                d -> !d.id().startsWith("sm120."));
        assertTrue(selection.available());
        assertEquals(KernelTier.GENERIC_CUDA, selection.tier());
        assertEquals("generic.gemv_q8_0_split_exact", selection.kernelId());
        assertTrue(selection.considered().stream()
                .anyMatch(s -> s.contains("runtime module/function unavailable")));
    }

    @Test
    void fallbackHierarchyOrdersExactThenFamilyThenGeneric() {
        GpuProfile profile = GpuProfile.BLACKWELL_SM120;
        KernelRegistry registry = new KernelRegistry(List.of(
                KernelDescriptor.builder("generic", KernelOp.QUANT_MATVEC, KernelTier.GENERIC_CUDA,
                                "m", "f")
                        .targetProfile(GpuProfile.GENERIC_CUDA).minComputeCapability(8, 0)
                        .build(),
                KernelDescriptor.builder("family", KernelOp.QUANT_MATVEC,
                                KernelTier.COMPATIBLE_FAMILY, "m", "f")
                        .targetProfile(profile).minComputeCapability(12, 0).build(),
                KernelDescriptor.builder("exact", KernelOp.QUANT_MATVEC, KernelTier.EXACT_ARCH,
                                "m", "f")
                        .targetProfile(profile).minComputeCapability(12, 0).build()));
        KernelQuery q = matvec(Q8_0, 4096, 4096);
        assertEquals("exact", registry.select(caps(12, 0), q).kernelId());
        assertEquals("family", registry.select(caps(12, 1), q).kernelId());
        assertEquals("generic", registry.select(caps(9, 0), q).kernelId());
        assertEquals("generic", registry.select(caps(8, 6), q).kernelId());
        KernelSelection none = registry.select(caps(7, 5), q);
        assertFalse(none.available());
        assertEquals(KernelTier.EXISTING_FALLBACK, none.tier());
    }

    @Test
    void noEligibleCudaKernelReturnsExplicitFallbackAndNeverSilentCpu() {
        KernelRegistry registry = KernelRegistry.builtins(true);
        KernelQuery q = matvec(Q8_0, 4096, 4096);
        KernelSelection sm90 = registry.select(caps(9, 0), q);
        assertFalse(sm90.available());
        assertEquals(KernelTier.EXISTING_FALLBACK, sm90.tier());
        assertTrue(sm90.reason().contains("no eligible CUDA kernel"));
        assertTrue(sm90.reason().contains("no silent CPU fallback"));
    }

    @Test
    void selectRequiredThrowsWithSelectionDiagnostics() {
        KernelRegistry registry = KernelRegistry.builtins(true);
        KernelQuery q = matvec(Q8_0, 4096, 4096);
        KernelRegistry.KernelUnavailableException ex = assertThrows(
                KernelRegistry.KernelUnavailableException.class,
                () -> registry.selectRequired(caps(9, 0), q));
        assertNotNull(ex.selection());
        assertEquals(KernelTier.EXISTING_FALLBACK, ex.selection().tier());
        assertFalse(ex.selection().available());
    }

    @Test
    void unavailableHardwareOrToolkitIsReportedBeforeDescriptorSelection() {
        KernelRegistry registry = KernelRegistry.builtins(true);
        KernelQuery q = matvec(Q8_0, 4096, 4096);
        KernelSelection noHw = registry.select(GpuCapabilities.unavailable("no device"), q);
        assertFalse(noHw.available());
        assertEquals(KernelTier.EXISTING_FALLBACK, noHw.tier());
        assertTrue(noHw.reason().contains("hardware unavailable"));

        KernelSelection noToolkit = registry.select(
                caps(12, 0, 12080, false, 16L << 30), q);
        assertFalse(noToolkit.available());
        assertTrue(noToolkit.reason().contains("driver/toolkit unsupported"));
    }

    @Test
    void constraintsConsiderQuantShapeModeContextVramAndFeatures() {
        KernelRegistry registry = KernelRegistry.builtins(true);
        GpuCapabilities sm120 = caps(12, 0);

        // Quantization + alignment: Q4_K requires K % 256 == 0.
        assertTrue(registry.select(sm120, matvec(Q4_K, 4096, 4096)).available());
        assertEquals("generic.gemv_q4_k_warp",
                registry.select(sm120, matvec(Q4_K, 4096, 4096)).kernelId());
        assertFalse(registry.select(sm120, matvec(Q4_K, 384, 4096)).available());

        // Quantization mismatch: Q6_K query never selects Q4_K descriptor.
        KernelSelection q6 = registry.select(sm120, matvec(Q6_K, 4096, 4096));
        assertEquals("generic.gemv_q6_k_warp", q6.kernelId());

        // Execution mode + sequence ranges: decode-only descriptor rejects prefill.
        // Q5_K has only a decode-only warp descriptor for QUANT_MATVEC.
        KernelSelection wrongMode = registry.select(sm120,
                KernelQuery.builder(KernelOp.QUANT_MATVEC).ggmlType(GgufQuant.GGML_TYPE_Q5_K)
                        .inDim(4096).outDim(4096).seqLen(4).mode(ExecutionMode.PREFILL).build());
        assertFalse(wrongMode.available());
        // Q8_0 batch specialization is only selected in the measured-faster
        // token range; small batches keep the generic exact batch kernel.
        KernelSelection q8SmallBatch = registry.select(sm120,
                KernelQuery.builder(KernelOp.QUANT_MATMUL).ggmlType(Q8_0)
                        .inDim(4096).outDim(4096).seqLen(4).mode(ExecutionMode.PREFILL).build());
        assertEquals("generic.gemv_q8_0_batch_exact_split", q8SmallBatch.kernelId());
        KernelSelection q8Prefill = registry.select(sm120,
                KernelQuery.builder(KernelOp.QUANT_MATMUL).ggmlType(Q8_0)
                        .inDim(4096).outDim(4096).seqLen(8).mode(ExecutionMode.PREFILL).build());
        assertEquals("sm120.gemv_q8_0_batch_exact_split", q8Prefill.kernelId());

        // Built-in MMQ-MMA selection for Q4_K prefill with INT8 tensor cores.
        KernelSelection mmq = registry.select(sm120, matmul(Q4_K, 1024, 1024, 32));
        assertEquals("generic.gemm_q4_k_mmq_mma", mmq.kernelId());
        KernelSelection mmqNoTensorCores = registry.select(caps(12, 0), matmul(Q4_K, 1024, 1024, 32),
                d -> !d.id().equals("generic.gemm_q4_k_mmq_mma"));
        assertEquals("generic.gemm_q4_k_mmq", mmqNoTensorCores.kernelId());

        // Dimension-sensitive attention selection.
        KernelQuery attention = KernelQuery.builder(KernelOp.ATTENTION_PREFILL)
                .inDim(128).outDim(128).headDim(128).heads(24).kvHeads(8)
                .seqLen(32).mode(ExecutionMode.PREFILL).build();
        assertEquals("generic.attention_prefill_mma_mw",
                registry.select(sm120, attention).kernelId());
        KernelQuery attentionOdd = KernelQuery.builder(KernelOp.ATTENTION_PREFILL)
                .inDim(64).outDim(64).headDim(64).heads(8).kvHeads(4)
                .seqLen(32).mode(ExecutionMode.PREFILL).build();
        assertEquals("generic.attention_prefill_ext",
                registry.select(sm120, attentionOdd).kernelId());

        // Context length constraint on a synthetic descriptor.
        KernelRegistry contextRegistry = new KernelRegistry(List.of(
                KernelDescriptor.builder("long-ctx", KernelOp.ATTENTION_DECODE,
                                KernelTier.GENERIC_CUDA, "m", "f")
                        .targetProfile(GpuProfile.GENERIC_CUDA).minComputeCapability(8, 0)
                        .contextRange(192, 0).build()));
        KernelQuery shortCtx = KernelQuery.builder(KernelOp.ATTENTION_DECODE)
                .inDim(128).outDim(128).seqLen(1).contextLength(64)
                .mode(ExecutionMode.DECODE).build();
        KernelQuery longCtx = KernelQuery.builder(KernelOp.ATTENTION_DECODE)
                .inDim(128).outDim(128).seqLen(1).contextLength(512)
                .mode(ExecutionMode.DECODE).build();
        assertFalse(contextRegistry.select(sm120, shortCtx).available());
        assertTrue(contextRegistry.select(sm120, longCtx).available());

        // Batch-size constraint on a synthetic descriptor.
        KernelRegistry batchRegistry = new KernelRegistry(List.of(
                KernelDescriptor.builder("batch-capped", KernelOp.QUANT_MATMUL,
                                KernelTier.GENERIC_CUDA, "m", "f")
                        .targetProfile(GpuProfile.GENERIC_CUDA).minComputeCapability(8, 0)
                        .batchRange(1, 4).build()));
        KernelQuery batchOk = KernelQuery.builder(KernelOp.QUANT_MATMUL)
                .inDim(1024).outDim(1024).seqLen(4).batchSize(4).build();
        KernelQuery batchTooLarge = KernelQuery.builder(KernelOp.QUANT_MATMUL)
                .inDim(1024).outDim(1024).seqLen(4).batchSize(16).build();
        assertTrue(batchRegistry.select(sm120, batchOk).available());
        assertFalse(batchRegistry.select(sm120, batchTooLarge).available());

        // VRAM constraints.
        KernelRegistry vramRegistry = new KernelRegistry(List.of(
                KernelDescriptor.builder("large-scratch", KernelOp.QUANT_MATMUL,
                                KernelTier.GENERIC_CUDA, "m", "f")
                        .targetProfile(GpuProfile.GENERIC_CUDA).minComputeCapability(8, 0)
                        .minAvailableVramBytes(8L << 30).build()));
        KernelQuery lowFree = KernelQuery.builder(KernelOp.QUANT_MATMUL)
                .inDim(1024).outDim(1024).seqLen(4)
                .availableVramBytes(4L << 30).build();
        KernelQuery enoughFree = KernelQuery.builder(KernelOp.QUANT_MATMUL)
                .inDim(1024).outDim(1024).seqLen(4)
                .availableVramBytes(10L << 30).build();
        assertFalse(vramRegistry.select(sm120, lowFree).available());
        assertTrue(vramRegistry.select(sm120, enoughFree).available());
        KernelQuery demandTooLarge = KernelQuery.builder(KernelOp.QUANT_MATMUL)
                .inDim(1024).outDim(1024).seqLen(4)
                .requiredVramBytes(12L << 30).build();
        assertFalse(vramRegistry.select(sm120, demandTooLarge).available());

        // Feature requirements: synthetic INT8 tensor-core kernel rejected on sm75.
        KernelRegistry featureRegistry = new KernelRegistry(List.of(
                KernelDescriptor.builder("int8", KernelOp.QUANT_MATMUL, KernelTier.GENERIC_CUDA,
                                "m", "f")
                        .targetProfile(GpuProfile.GENERIC_CUDA).minComputeCapability(7, 0)
                        .requiresInt8TensorCores(true).build()));
        assertFalse(featureRegistry.select(caps(7, 5), matmul(Q4_K, 1024, 1024, 32)).available());
        assertTrue(featureRegistry.select(caps(8, 0), matmul(Q4_K, 1024, 1024, 32)).available());
    }

    @Test
    void kernelPlanCachesSelectionsAndIsThreadSafe() throws Exception {
        GpuCapabilities caps = caps(12, 0);
        KernelRegistry registry = KernelRegistry.builtins(true);
        KernelPlan plan = new KernelPlan(caps, registry, d -> true);
        KernelQuery q = matvec(Q8_0, 4096, 4096);
        KernelSelection first = plan.select(q);
        KernelSelection second = plan.select(q);
        assertSame(first, second);
        assertEquals(1, plan.plannedQueries());

        ExecutorService pool = Executors.newFixedThreadPool(8);
        CountDownLatch go = new CountDownLatch(1);
        CountDownLatch ready = new CountDownLatch(8);
        List<Future<KernelSelection>> futures = new ArrayList<>();
        KernelQuery concurrentQuery = matvec(Q4_K, 4096, 4096);
        for (int i = 0; i < 8; i++) {
            futures.add(pool.submit(() -> {
                ready.countDown();
                go.await(10, TimeUnit.SECONDS);
                return plan.select(concurrentQuery);
            }));
        }
        assertTrue(ready.await(10, TimeUnit.SECONDS));
        go.countDown();
        KernelSelection expected = null;
        for (Future<KernelSelection> f : futures) {
            KernelSelection sel = f.get(10, TimeUnit.SECONDS);
            if (expected == null) {
                expected = sel;
            } else {
                assertEquals(expected.kernelId(), sel.kernelId());
            }
        }
        pool.shutdownNow();
        assertEquals(2, plan.plannedQueries());
        plan.invalidate();
        assertEquals(0, plan.plannedQueries());
    }
}
