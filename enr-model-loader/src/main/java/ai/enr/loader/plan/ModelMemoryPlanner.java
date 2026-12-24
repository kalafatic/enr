package ai.enr.loader.plan;

import ai.enr.core.gguf.GgufQuant;
import ai.enr.core.json.JsonArray;
import ai.enr.core.json.JsonObject;
import ai.enr.loader.api.Architecture;
import ai.enr.loader.api.LoadedModel;
import ai.enr.loader.api.TensorEntry;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Architecture-independent memory planner for dense and MoE models.
 *
 * <p>The planner works from actual tensor metadata ({@link LoadedModel}) and
 * architecture fields — never from parameter counts or the compressed file size
 * alone. It estimates GPU-resident vs host-resident weights, GPU KV cache and
 * runtime workspace, applies a configurable GPU reserve and expert-cache
 * capacity, and produces either a placement plan or an explicit resource error.</p>
 *
 * <p>This class is pure planning: it computes placement decisions and resource
 * feasibility. Execution routing to the planned device is performed by the
 * runtime/executor integration, which consumes this plan.</p>
 */
public final class ModelMemoryPlanner {

    /** Placement strategy requested by the user/configuration. */
    public enum PlacementPolicy {
        /** Place as much as possible on GPU; remainder on host. */
        GPU_FIRST,
        /** Keep all model weights on host; GPU only for runtime/configured use. */
        CPU_FIRST,
        /** Split: dense weights on GPU up to budget, MoE experts streamed via cache. */
        HYBRID,
        /** Pick GPU_FIRST if it fits, else HYBRID if host memory suffices, else infeasible. */
        AUTO
    }

    /** Requested KV-cache placement policy. */
    public enum KvPlacementPolicy {
        /** Use GPU KV when it fits and is supported, else host. */
        AUTO,
        /** Keep the KV cache in host memory. */
        HOST,
        /** Require the whole KV cache in device memory (infeasible when it does not fit). */
        GPU,
        /** Place as many attention layers' KV in device memory as fit; remainder on host. */
        HYBRID
    }

    /** Effective KV-cache placement selected by the plan. */
    public enum KvPlacement {
        HOST_RESIDENT,
        GPU_RESIDENT,
        HYBRID
    }

    /** Placement of one tensor in the plan. */
    public enum TensorPlacement {
        GPU_RESIDENT,
        HOST_RESIDENT,
        /** MoE expert tensor: host-resident weights uploaded on demand into a bounded GPU cache. */
        EXPERT_STREAMED
    }

    public record TensorPlan(String name, long bytes, boolean moeExpert, int experts,
                             TensorPlacement placement) {
        JsonObject toJson() {
            JsonObject o = new JsonObject();
            o.put("name", name);
            o.put("bytes", bytes);
            o.put("moe_expert", moeExpert);
            o.put("experts", experts);
            o.put("placement", placement.name());
            return o;
        }
    }

    public record Plan(boolean feasible, String error, PlacementPolicy policy,
                       int contextLength, int batchSize,
                       long totalWeightBytes, long gpuWeightBytes, long hostWeightBytes,
                       long expertTensorBytes, long expertCacheBytes,
                       long kvBytes, long workspaceBytes, long reserveBytes,
                       long estimatedPeakGpuBytes, long estimatedPeakHostBytes,
                       long availableGpuBytes, long availableHostBytes,
                       String executionClass, List<TensorPlan> tensors,
                       KvPlacement kvPlacement, long kvGpuBytes, long kvHostBytes,
                       int kvGpuLayers, int kvHostLayers) {

        public JsonObject toJson() {
            JsonObject o = new JsonObject();
            o.put("feasible", feasible);
            o.put("error", error == null ? "" : error);
            o.put("policy", policy.name());
            o.put("context_length", contextLength);
            o.put("batch_size", batchSize);
            o.put("execution_class", executionClass);
            o.put("total_weight_bytes", totalWeightBytes);
            o.put("gpu_weight_bytes", gpuWeightBytes);
            o.put("host_weight_bytes", hostWeightBytes);
            o.put("expert_tensor_bytes", expertTensorBytes);
            o.put("expert_cache_bytes", expertCacheBytes);
            o.put("kv_bytes", kvBytes);
            o.put("workspace_bytes", workspaceBytes);
            o.put("reserve_bytes", reserveBytes);
            o.put("estimated_peak_gpu_bytes", estimatedPeakGpuBytes);
            o.put("estimated_peak_host_bytes", estimatedPeakHostBytes);
            o.put("available_gpu_bytes", availableGpuBytes);
            o.put("available_host_bytes", availableHostBytes);
            o.put("kv_placement", kvPlacement.name());
            o.put("kv_gpu_bytes", kvGpuBytes);
            o.put("kv_host_bytes", kvHostBytes);
            o.put("kv_gpu_layers", kvGpuLayers);
            o.put("kv_host_layers", kvHostLayers);
            JsonArray arr = new JsonArray();
            for (TensorPlan t : tensors) {
                arr.add(t.toJson());
            }
            o.put("tensors", arr);
            return o;
        }
    }

    private static final long DEFAULT_MIN_RESERVE = 512L << 20; // 512 MiB

    private ModelMemoryPlanner() {
    }

    /** Plans with automatic policy selection. */
    public static Plan planAuto(LoadedModel model, int contextLength, int batchSize,
                                long availableGpuBytes, long availableHostBytes,
                                long gpuReserveBytes, long expertCacheBytes) {
        return plan(model, contextLength, batchSize, availableGpuBytes, availableHostBytes,
                gpuReserveBytes, expertCacheBytes, PlacementPolicy.AUTO);
    }

    /**
     * Produces a placement plan for the model under the given resource budget.
     *
     * @param model              loaded model metadata (tensor inventory)
     * @param contextLength      requested context length
     * @param batchSize          concurrent sequences (>= 1)
     * @param availableGpuBytes  currently free device memory (actual)
     * @param availableHostBytes currently available host memory (actual)
     * @param gpuReserveBytes    device memory to keep free for runtime/allocator
     * @param expertCacheBytes   maximum device bytes reserved for streamed MoE expert cache
     * @param policy             requested placement policy
     */
    public static Plan plan(LoadedModel model, int contextLength, int batchSize,
                            long availableGpuBytes, long availableHostBytes,
                            long gpuReserveBytes, long expertCacheBytes,
                            PlacementPolicy policy) {
        return plan(model, contextLength, batchSize, availableGpuBytes, availableHostBytes,
                gpuReserveBytes, expertCacheBytes, policy, KvPlacementPolicy.AUTO);
    }

    /**
     * Plans weight placement together with KV-cache placement.
     *
     * @param kvPolicy requested KV placement policy (null behaves as AUTO)
     */
    public static Plan plan(LoadedModel model, int contextLength, int batchSize,
                            long availableGpuBytes, long availableHostBytes,
                            long gpuReserveBytes, long expertCacheBytes,
                            PlacementPolicy policy, KvPlacementPolicy kvPolicy) {
        if (model == null) {
            throw new IllegalArgumentException("LoadedModel is required");
        }
        if (contextLength <= 0) {
            contextLength = Math.max(1, model.architecture().maxSeqLen());
        }
        if (batchSize <= 0) {
            batchSize = 1;
        }
        Architecture arch = model.architecture();
        long reserve = Math.max(gpuReserveBytes,
                Math.max(DEFAULT_MIN_RESERVE, availableGpuBytes / 10));
        long kvBytes = estimateKvBytes(arch, contextLength, batchSize);
        long workspaceBytes = estimateWorkspaceBytes(arch, batchSize, contextLength);
        long expertCache = Math.max(0, expertCacheBytes);
        PlacementPolicy effectivePolicy = policy == null ? PlacementPolicy.AUTO : policy;

        List<TensorEntry> entries = model.tensors();
        List<TensorEntry> moeTensors = new ArrayList<>();
        List<TensorEntry> denseTensors = new ArrayList<>();
        long totalWeightBytes = 0;
        long expertTensorBytes = 0;
        for (TensorEntry e : entries) {
            long bytes = weightBytes(e);
            totalWeightBytes += bytes;
            if (isMoeExpertTensor(e)) {
                moeTensors.add(e);
                expertTensorBytes += bytes;
            } else {
                denseTensors.add(e);
            }
        }

        if (effectivePolicy == PlacementPolicy.AUTO) {
            long gpuBudget = availableGpuBytes - reserve - kvBytes - workspaceBytes;
            if (gpuBudget >= totalWeightBytes && totalWeightBytes > 0) {
                effectivePolicy = PlacementPolicy.GPU_FIRST;
            } else {
                effectivePolicy = PlacementPolicy.HYBRID;
            }
        }

        // ---- KV placement decision (explicit; never silently moved later) ----
        int attentionLayers = attentionLayerCount(arch);
        long perLayerKvBytes = perLayerKvBytes(arch, contextLength, batchSize);
        long gpuHeadroomForKv = availableGpuBytes - reserve - workspaceBytes;
        KvPlacementPolicy effectiveKvPolicy = kvPolicy == null ? KvPlacementPolicy.AUTO : kvPolicy;
        String kvError = null;
        long kvGpuBytes = 0;
        int kvGpuLayers = 0;
        boolean gpuKvCapable = gpuKvSupported(arch);
        if (effectiveKvPolicy == KvPlacementPolicy.AUTO
                && (effectivePolicy == PlacementPolicy.CPU_FIRST || !gpuKvCapable)) {
            // Host KV: no device requirement.
        } else if (!gpuKvCapable) {
            kvError = "GPU KV placement is not supported for architecture '" + arch.family()
                    + "' (requires standard GQA key/value dims <= 256, no sliding window, "
                    + "softcap or value scaling, and no MLA latent cache)";
        } else if (effectiveKvPolicy == KvPlacementPolicy.HOST) {
            // Host KV explicitly requested.
        } else if (availableGpuBytes <= 0) {
            if (effectiveKvPolicy == KvPlacementPolicy.AUTO) {
                // no device -> host KV
            } else {
                kvError = "Insufficient GPU memory for KV cache: requested " + effectiveKvPolicy
                        + " placement but available GPU memory is 0";
            }
        } else if (effectiveKvPolicy == KvPlacementPolicy.GPU) {
            if (gpuHeadroomForKv < kvBytes) {
                kvError = "Insufficient GPU memory for KV cache: KV (" + kvBytes
                        + ") exceeds GPU headroom (" + gpuHeadroomForKv + ") after reserve ("
                        + reserve + ") and workspace (" + workspaceBytes + ")";
            } else {
                kvGpuBytes = kvBytes;
                kvGpuLayers = attentionLayers;
            }
        } else if (effectiveKvPolicy == KvPlacementPolicy.HYBRID) {
            long budget = Math.max(0L, gpuHeadroomForKv);
            int layers = (int) Math.min(attentionLayers,
                    budget / Math.max(1L, perLayerKvBytes));
            kvGpuLayers = Math.max(0, layers);
            kvGpuBytes = Math.min(kvBytes, kvGpuLayers * perLayerKvBytes);
        } else { // AUTO
            if (gpuHeadroomForKv >= kvBytes) {
                kvGpuBytes = kvBytes;
                kvGpuLayers = attentionLayers;
            } else if (gpuHeadroomForKv > 0 && perLayerKvBytes > 0) {
                int layers = (int) Math.min(attentionLayers,
                        gpuHeadroomForKv / perLayerKvBytes);
                kvGpuLayers = Math.max(0, layers);
                kvGpuBytes = Math.min(kvBytes, kvGpuLayers * perLayerKvBytes);
            }
        }
        long kvHostBytes = Math.max(0L, kvBytes - kvGpuBytes);
        int kvHostLayers = Math.max(0, attentionLayers - kvGpuLayers);
        KvPlacement kvPlacement = kvGpuLayers <= 0 || kvGpuBytes <= 0
                ? KvPlacement.HOST_RESIDENT
                : (kvHostLayers == 0 && kvGpuBytes >= kvBytes
                        ? KvPlacement.GPU_RESIDENT : KvPlacement.HYBRID);

        long gpuBudget = availableGpuBytes - reserve - kvGpuBytes - workspaceBytes;
        List<TensorPlan> plans = new ArrayList<>(entries.size());
        long gpuWeightBytes = 0;
        long hostWeightBytes = 0;
        long expertStreamedBytes = 0;

        switch (effectivePolicy) {
            case CPU_FIRST -> {
                for (TensorEntry e : entries) {
                    long bytes = weightBytes(e);
                    boolean moe = isMoeExpertTensor(e);
                    plans.add(new TensorPlan(e.name(), bytes, moe, expertsOf(e, arch),
                            TensorPlacement.HOST_RESIDENT));
                    hostWeightBytes += bytes;
                }
            }
            case GPU_FIRST, HYBRID -> {
                // Dense/non-expert tensors: place on GPU until the weight budget is
                // exhausted, then host. MoE expert tensors are placed as a whole on GPU
                // only if they fit in the remaining budget; otherwise they are streamed
                // through the bounded expert cache.
                long remaining = Math.max(0L, gpuBudget);
                long expertCacheCandidate = Math.max(0L, expertCache);
                // In HYBRID mode with streamed MoE experts, reserve part of the GPU
                // weight budget for the bounded expert cache before placing dense
                // tensors, so streamed experts have a real device cache to use.
                if (effectivePolicy == PlacementPolicy.HYBRID && !moeTensors.isEmpty()
                        && expertCacheCandidate > 0) {
                    long cacheReserve = Math.min(expertCacheCandidate, remaining);
                    remaining = Math.max(0L, remaining - cacheReserve);
                }
                for (TensorEntry e : denseTensors) {
                    long bytes = weightBytes(e);
                    if (cudaExecutable(e) && remaining >= bytes) {
                        plans.add(new TensorPlan(e.name(), bytes, false, expertsOf(e, arch),
                                TensorPlacement.GPU_RESIDENT));
                        gpuWeightBytes += bytes;
                        remaining -= bytes;
                    } else {
                        plans.add(new TensorPlan(e.name(), bytes, false, expertsOf(e, arch),
                                TensorPlacement.HOST_RESIDENT));
                        hostWeightBytes += bytes;
                    }
                }
                for (TensorEntry e : moeTensors) {
                    long bytes = weightBytes(e);
                    boolean wholeTensorOnGpu = cudaExecutable(e) && remaining >= bytes
                            && (expertCacheCandidate == 0 || bytes <= expertCacheCandidate);
                    if (wholeTensorOnGpu) {
                        plans.add(new TensorPlan(e.name(), bytes, true, expertsOf(e, arch),
                                TensorPlacement.GPU_RESIDENT));
                        gpuWeightBytes += bytes;
                        remaining -= bytes;
                        if (expertCacheCandidate > 0) {
                            expertCacheCandidate = Math.max(0, expertCacheCandidate - bytes);
                        }
                    } else {
                        plans.add(new TensorPlan(e.name(), bytes, true, expertsOf(e, arch),
                                TensorPlacement.EXPERT_STREAMED));
                        hostWeightBytes += bytes;
                        expertStreamedBytes += bytes;
                    }
                }
            }
            default -> throw new IllegalStateException("Unhandled policy " + effectivePolicy);
        }

        // Reserve for the expert cache: min(configured, remaining GPU headroom after weights).
        long gpuHeadroom = Math.max(0L, gpuBudget - gpuWeightBytes);
        long effectiveExpertCache = effectivePolicy == PlacementPolicy.CPU_FIRST
                ? 0L : Math.min(Math.max(0L, expertCache), Math.max(0L, gpuHeadroom));
        // Expert cache capacity is exactly the configured/budgeted value; 0 disables
        // the GPU expert cache (streamed experts then execute on the CPU backend).

        long estimatedPeakGpu = gpuWeightBytes + effectiveExpertCache + kvGpuBytes + workspaceBytes + reserve;
        long estimatedPeakHost = hostWeightBytes + workspaceBytes + kvHostBytes;

        boolean kvOnHost = kvHostBytes > 0;
        String executionClass;
        if (hostWeightBytes == 0 && expertStreamedBytes == 0 && !kvOnHost) {
            executionClass = "FULL_GPU";
        } else if (gpuWeightBytes > 0 || effectiveExpertCache > 0 || kvGpuBytes > 0) {
            executionClass = "PARTIAL_GPU";
        } else {
            executionClass = "CPU_ONLY";
        }

        boolean feasible = kvError == null;
        String error = kvError;
        if (feasible && availableGpuBytes > 0 && gpuHeadroomForKv < 0) {
            feasible = false;
            error = "Insufficient GPU memory: reserve (" + reserve + ") + workspace ("
                    + workspaceBytes + ") exceed available GPU bytes ("
                    + availableGpuBytes + "); required overhead "
                    + (reserve + workspaceBytes) + " bytes";
        }
        if (feasible && availableGpuBytes > 0 && gpuBudget < 0) {
            feasible = false;
            error = "Insufficient GPU memory: reserve (" + reserve + ") + KV (" + kvGpuBytes
                    + ") + workspace (" + workspaceBytes + ") exceed available GPU bytes ("
                    + availableGpuBytes + "); required overhead "
                    + (reserve + kvGpuBytes + workspaceBytes) + " bytes";
        }
        long hostNeed = hostWeightBytes + workspaceBytes + kvHostBytes;
        if (feasible && hostNeed > availableHostBytes) {
            feasible = false;
            error = "Insufficient host memory: host weights (" + hostWeightBytes
                    + ") + workspace (" + workspaceBytes + ")"
                    + (kvOnHost ? " + KV (" + kvHostBytes + ")" : "")
                    + " exceed available host bytes (" + availableHostBytes + "); required "
                    + hostNeed + " bytes";
        }

        return new Plan(feasible, error, effectivePolicy, contextLength, batchSize,
                totalWeightBytes, gpuWeightBytes, hostWeightBytes, expertTensorBytes,
                effectiveExpertCache, kvBytes, workspaceBytes, reserve,
                estimatedPeakGpu, estimatedPeakHost, availableGpuBytes, availableHostBytes,
                executionClass, plans, kvPlacement, kvGpuBytes, kvHostBytes,
                kvGpuLayers, kvHostLayers);
    }

    /** Actual on-disk/packed bytes of a tensor (never estimated from parameter count). */
    private static long weightBytes(TensorEntry e) {
        long compressed = e.compressedSize();
        if (compressed > 0) {
            return compressed;
        }
        return Math.max(0L, e.uncompressedSize());
    }

    /**
     * Whether the existing CUDA backend natively executes this tensor's GGUF
     * quant type (F32 dense path, or Q4_K/Q6_K/Q8_0/Q5_K/Q2_K/Q3_K/IQ4_NL).
     * Tensors with other quant types (e.g. BF16, F16, Q4_0, Q5_0) execute on the
     * CPU backend; the planner keeps them host-resident instead of overstating
     * GPU placement.
     */
    static boolean cudaExecutable(TensorEntry e) {
        int t = e.ggmlType();
        if (t < 0 || t == GgufQuant.GGML_TYPE_F32) {
            return true;
        }
        return t == GgufQuant.GGML_TYPE_Q4_K || t == GgufQuant.GGML_TYPE_Q6_K
                || t == GgufQuant.GGML_TYPE_Q8_0 || t == GgufQuant.GGML_TYPE_Q5_K
                || t == GgufQuant.GGML_TYPE_Q2_K || t == GgufQuant.GGML_TYPE_Q3_K
                || t == GgufQuant.GGML_TYPE_IQ4_NL;
    }

    private static boolean isMoeExpertTensor(TensorEntry e) {
        String n = e.name() == null ? "" : e.name().toLowerCase(Locale.ROOT);
        return n.endsWith("_exps.weight") || n.contains("_exps.");
    }

    private static int expertsOf(TensorEntry e, Architecture arch) {
        long[] shape = e.shape();
        if (isMoeExpertTensor(e) && shape != null && shape.length == 3) {
            return (int) shape[2];
        }
        return arch.expertCount();
    }

    /**
     * Estimates KV-cache bytes for the requested context and batch.
     * Only full-attention layers own a growing KV cache; linear/SSM layers
     * have fixed recurrent state accounted in workspace.
     */
    public static long estimateKvBytes(Architecture arch, int contextLength, int batchSize) {
        return perLayerKvBytes(arch, contextLength, batchSize)
                * attentionLayerCount(arch);
    }

    /** Number of layers that own a growing full-attention KV cache. */
    public static int attentionLayerCount(Architecture arch) {
        int totalBlocks = Math.max(1, arch.numBlocks());
        // Trailing MTP/next-token-prediction blocks are not executed by the
        // primary pass and therefore never allocate a session KV cache.
        int blocks = Math.max(1, totalBlocks - Math.max(0, arch.nextnPredictLayers()));
        boolean[] recurrent = arch.recurrentLayers();
        if (recurrent != null && recurrent.length > 0) {
            int limit = Math.min(recurrent.length, blocks);
            int attn = 0;
            for (int i = 0; i < limit; i++) {
                if (!recurrent[i]) {
                    attn++;
                }
            }
            return Math.max(1, attn);
        }
        if (arch.fullAttentionInterval() > 0) {
            return Math.max(1, (int) Math.ceil(blocks / (double) arch.fullAttentionInterval()));
        }
        return blocks;
    }

    /** KV-cache bytes for one attention layer at the configured context/batch (F32 storage). */
    public static long perLayerKvBytes(Architecture arch, int contextLength, int batchSize) {
        int kvHeads = Math.max(1, arch.numKvHeads());
        int key = Math.max(1, arch.keyLength());
        int value = Math.max(1, arch.valueLength());
        // Runtime KVCache storage is 32-bit floats for both K and V.
        return 4L * kvHeads * (key + value) * (long) Math.max(1, contextLength)
                * Math.max(1, batchSize);
    }

    /**
     * Whether the existing CUDA device-KV kernel can execute attention for this
     * architecture: standard GQA with equal key/value head dims <= 256, no
     * sliding window/softcap/value scaling, and no MLA latent cache. Qwen4 QSA
     * sparse selection is supported through the indexed attention kernel.
     */
    public static boolean gpuKvSupported(Architecture arch) {
        if (arch == null) {
            return false;
        }
        int heads = arch.numHeads();
        int kvHeads = arch.numKvHeads();
        int key = arch.keyLength();
        int value = arch.valueLength();
        if (heads <= 0 || kvHeads <= 0 || heads % kvHeads != 0
                || key <= 0 || key > 256 || key != value) {
            return false;
        }
        if (arch.kvLoraRank() > 0) {
            return false;
        }
        if (arch.slidingWindow() > 0 || arch.attentionLogitSoftcap() > 0f
                || arch.attentionValueScale() != 1.0f) {
            return false;
        }
        boolean[] sw = arch.slidingWindowLayers();
        if (sw != null) {
            for (boolean b : sw) {
                if (b) {
                    return false;
                }
            }
        }
        return true;
    }

    /**
     * Conservative runtime workspace estimate (activation, attention and MoE
     * scratch) based on hidden width, blocks, batch and context. This is an
     * estimate; actual allocation is measured by the runtime.
     */
    public static long estimateWorkspaceBytes(Architecture arch, int batchSize, int contextLength) {
        long d = Math.max(1, arch.dModel());
        long blocks = Math.max(1, arch.numBlocks());
        long batch = Math.max(1, batchSize);
        long ffn = Math.max(d, arch.dff());
        long perToken = d * 4L * 8L; // a handful of activation vectors
        long base = perToken * batch * 64L; // fixed floor for small models
        long moeScratch = arch.isMoe() ? ffn * 4L * batch * 8L : 0L;
        long attnScratch = 4L * d * batch * 4L * 8L;
        long contextScratch = Math.min(contextLength, 1024) * d * 4L * batch * 2L;
        long estimate = base + moeScratch + attnScratch + contextScratch;
        // Keep the estimate bounded and deterministic.
        long ceiling = 4L << 30;
        return Math.min(estimate, ceiling);
    }
}
