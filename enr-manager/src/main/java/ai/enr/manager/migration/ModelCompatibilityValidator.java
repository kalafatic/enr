package ai.enr.manager.migration;

import ai.enr.compute.Backends;
import ai.enr.core.gguf.GgufQuant;
import ai.enr.core.json.Json;
import ai.enr.core.json.JsonArray;
import ai.enr.core.json.JsonObject;
import ai.enr.inference.arch.ArchitectureAdapter;
import ai.enr.inference.arch.ArchitectureDescriptor;
import ai.enr.inference.arch.ExecutionPlan;
import ai.enr.inference.arch.ModelIntrospector;
import ai.enr.manager.store.GgufInspector;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;

/**
 * Architecture and execution compatibility validation for a local GGUF model.
 *
 * <p>Reuses the existing GGUF inspector, ArchitectureRegistry/ArchitectureAdapter
 * framework and ExecutionPlanner. It verifies supported tensor types and CUDA
 * quantization compatibility, and explicitly classifies execution as
 * {@code FULL_GPU}, {@code PARTIAL_GPU} or {@code CPU_FALLBACK} (or rejects the
 * model). Unsupported CUDA quantization is never silently treated as CPU
 * fallback when CUDA is the explicitly preferred backend.</p>
 */
public final class ModelCompatibilityValidator {

    public static final String STATUS_SUPPORTED = "SUPPORTED";
    public static final String STATUS_INVALID_GGUF = "INVALID_GGUF";
    public static final String STATUS_UNSUPPORTED_ARCHITECTURE = "UNSUPPORTED_ARCHITECTURE";
    public static final String STATUS_UNSUPPORTED_TENSOR_TYPE = "UNSUPPORTED_TENSOR_TYPE";
    public static final String STATUS_UNSUPPORTED_CUDA_QUANTIZATION = "UNSUPPORTED_CUDA_QUANTIZATION";
    public static final String STATUS_UNSUPPORTED_EXECUTION_CAPABILITY = "UNSUPPORTED_EXECUTION_CAPABILITY";
    public static final String STATUS_CONTEXT_CONFIGURATION_INVALID = "CONTEXT_CONFIGURATION_INVALID";

    public static final String CLASS_FULL_GPU = "FULL_GPU";
    public static final String CLASS_PARTIAL_GPU = "PARTIAL_GPU";
    public static final String CLASS_CPU_FALLBACK = "CPU_FALLBACK";
    public static final String CLASS_UNSUPPORTED = "UNSUPPORTED";

    /** Quantized matrix types supported by the fused/extended CUDA transformer path. */
    private static final Set<String> CUDA_FUSED_MATRIX_TYPES = Set.of(
            "Q4_K", "Q6_K", "Q8_0", "Q5_K", "Q2_K", "Q3_K");
    /** Quantized matrix types handled by the CUDA backend's per-operation path. */
    private static final Set<String> CUDA_SUPPORTED_MATRIX_TYPES = Set.of(
            "Q4_K", "Q6_K", "Q8_0", "Q5_K", "Q2_K", "Q3_K", "IQ4_NL");

    public record Compatibility(
            String status,
            boolean supported,
            String executionClass,
            String preferredBackend,
            boolean cudaAvailable,
            String architecture,
            String adapterId,
            String adapterSupportStatus,
            String quantization,
            long contextLength,
            long parameterCount,
            String reason,
            List<String> missingCapabilities,
            List<String> unsupportedTensorTypes,
            List<String> cudaSupportedMatrixTypes,
            List<String> cudaUnsupportedMatrixTypes,
            JsonObject details) {

        public JsonObject toJson() {
            JsonObject out = new JsonObject();
            out.put("status", status);
            out.put("supported", supported);
            out.put("execution_class", executionClass);
            out.put("preferred_backend", preferredBackend == null ? "" : preferredBackend);
            out.put("cuda_available", cudaAvailable);
            out.put("architecture", architecture == null ? "" : architecture);
            out.put("adapter_id", adapterId == null ? "" : adapterId);
            out.put("adapter_support_status", adapterSupportStatus == null ? "" : adapterSupportStatus);
            out.put("quantization", quantization == null ? "" : quantization);
            out.put("context_length", contextLength);
            out.put("parameter_count", parameterCount);
            out.put("reason", reason == null ? "" : reason);
            JsonArray missing = new JsonArray();
            for (String v : missingCapabilities) missing.add(v);
            out.put("missing_capabilities", missing);
            JsonArray unsupported = new JsonArray();
            for (String v : unsupportedTensorTypes) unsupported.add(v);
            out.put("unsupported_tensor_types", unsupported);
            JsonArray cudaOk = new JsonArray();
            for (String v : cudaSupportedMatrixTypes) cudaOk.add(v);
            out.put("cuda_supported_matrix_types", cudaOk);
            JsonArray cudaBad = new JsonArray();
            for (String v : cudaUnsupportedMatrixTypes) cudaBad.add(v);
            out.put("cuda_unsupported_matrix_types", cudaBad);
            out.put("details", details == null ? new JsonObject() : details);
            return out;
        }
    }

    private final Boolean cudaAvailableOverride;

    public ModelCompatibilityValidator() {
        this(null);
    }

    /** Test-friendly constructor; {@code null} uses actual device detection. */
    public ModelCompatibilityValidator(Boolean cudaAvailableOverride) {
        this.cudaAvailableOverride = cudaAvailableOverride;
    }

    public boolean cudaAvailable() {
        return cudaAvailableOverride != null
                ? cudaAvailableOverride : Backends.cuda().isPresent();
    }

    public Compatibility validate(Path file, String format, String preferredBackend,
                                  boolean allowCudaFallback) {
        String preferred = preferredBackend == null || preferredBackend.isBlank()
                ? "cpu" : preferredBackend.strip().toLowerCase(java.util.Locale.ROOT);
        boolean cudaAvailable = cudaAvailable();
        if (file == null || !Files.isRegularFile(file)) {
            return failure(STATUS_INVALID_GGUF, "Model artifact is missing: " + file,
                    preferred, cudaAvailable, "", "", "", "", 0, 0);
        }
        if (!"gguf".equalsIgnoreCase(format)) {
            return failure(STATUS_UNSUPPORTED_ARCHITECTURE,
                    "Only GGUF model artifacts can be validated for native execution",
                    preferred, cudaAvailable, "", "", "", "", 0, 0);
        }
        JsonObject metadata;
        try {
            metadata = GgufInspector.inspect(file);
        } catch (Exception e) {
            return failure(STATUS_INVALID_GGUF, "Invalid GGUF metadata: " + e.getMessage(),
                    preferred, cudaAvailable, "", "", "", "", 0, 0);
        }
        String architecture = metadata.getString("architecture", "");
        String quantization = metadata.getString("file_type", "");
        long contextLength = metadata.getLong("context_length", 0);
        long parameterCount = metadata.getLong("parameter_count", 0);
        JsonObject matrixTypes = metadata.getObject("matrix_weight_types");
        JsonArray unsupportedMeta = metadata.getArray("unsupported_tensor_types");
        List<String> unsupportedTensorTypes = new ArrayList<>();
        if (unsupportedMeta != null) {
            for (int i = 0; i < unsupportedMeta.size(); i++) {
                String label = unsupportedMeta.getString(i);
                if (label != null) unsupportedTensorTypes.add(label);
            }
        }
        List<String> cudaSupported = new ArrayList<>();
        List<String> cudaUnsupported = new ArrayList<>();
        if (matrixTypes != null) {
            for (var entry : matrixTypes.entries()) {
                String label = entry.getKey();
                if (CUDA_SUPPORTED_MATRIX_TYPES.contains(label)) {
                    cudaSupported.add(label);
                } else {
                    cudaUnsupported.add(label);
                }
            }
        }
        cudaSupported.sort(String::compareTo);
        cudaUnsupported.sort(String::compareTo);
        if (!unsupportedTensorTypes.isEmpty()) {
            return new Compatibility(STATUS_UNSUPPORTED_TENSOR_TYPE, false, CLASS_UNSUPPORTED,
                    preferred, cudaAvailable, architecture, "", "", quantization, contextLength,
                    parameterCount,
                    "GGUF contains tensor types not supported by the native loader: "
                            + String.join(", ", unsupportedTensorTypes),
                    List.of(), unsupportedTensorTypes, cudaSupported, cudaUnsupported,
                    metadata);
        }
        if (contextLength <= 0) {
            return new Compatibility(STATUS_CONTEXT_CONFIGURATION_INVALID, false, CLASS_UNSUPPORTED,
                    preferred, cudaAvailable, architecture, "", "", quantization, contextLength,
                    parameterCount, "GGUF context_length metadata is missing or invalid",
                    List.of(), unsupportedTensorTypes, cudaSupported, cudaUnsupported, metadata);
        }
        ModelIntrospector introspector = new ModelIntrospector();
        ExecutionPlan plan;
        try {
            plan = introspector.introspect(file);
        } catch (Exception e) {
            return new Compatibility(STATUS_UNSUPPORTED_ARCHITECTURE, false, CLASS_UNSUPPORTED,
                    preferred, cudaAvailable, architecture, "", "", quantization, contextLength,
                    parameterCount,
                    "Architecture/time introspection failed: "
                            + (e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage()),
                    List.of(), unsupportedTensorTypes, cudaSupported, cudaUnsupported, metadata);
        }
        ArchitectureDescriptor descriptor = plan.descriptor();
        ArchitectureAdapter adapter = introspector.registry().find(descriptor.family()).orElse(null);
        String adapterId = adapter == null ? "" : adapter.id();
        String adapterStatus = plan.supportStatus().name();
        List<String> missing = new ArrayList<>();
        for (ExecutionPlan.MissingCapability gap : plan.missing()) {
            missing.add(gap.capability().name() + ": " + gap.reason());
        }
        if (!plan.executable() || plan.supportStatus() == ArchitectureAdapter.SupportStatus.UNSUPPORTED) {
            return new Compatibility(STATUS_UNSUPPORTED_EXECUTION_CAPABILITY, false, CLASS_UNSUPPORTED,
                    preferred, cudaAvailable, descriptor.family(), adapterId, adapterStatus,
                    quantization, contextLength, parameterCount,
                    "Model architecture is recognized but not executable by the native engine: "
                            + String.join("; ", missing),
                    missing, unsupportedTensorTypes, cudaSupported, cudaUnsupported, metadata);
        }
        boolean preferredCuda = "cuda".equals(preferred);
        String executionClass;
        String reason;
        if (!preferredCuda) {
            executionClass = CLASS_CPU_FALLBACK;
            reason = "Preferred backend is cpu; explicit CPU execution";
        } else if (!cudaAvailable) {
            executionClass = CLASS_CPU_FALLBACK;
            reason = "CUDA device unavailable; explicit CPU fallback (allow_cuda_fallback="
                    + allowCudaFallback + ")";
        } else if (!cudaUnsupported.isEmpty()) {
            return new Compatibility(STATUS_UNSUPPORTED_CUDA_QUANTIZATION, false, CLASS_UNSUPPORTED,
                    preferred, cudaAvailable, descriptor.family(), adapterId, adapterStatus,
                    quantization, contextLength, parameterCount,
                    "Matrix weight quantization is not supported for CUDA execution: "
                            + String.join(", ", cudaUnsupported)
                            + "; no silent CPU fallback is performed",
                    missing, unsupportedTensorTypes, cudaSupported, cudaUnsupported, metadata);
        } else {
            boolean standard = adapter != null
                    && adapter.executorKind() == ArchitectureAdapter.ExecutorKind.STANDARD;
            boolean allFusedTypes = !cudaSupported.isEmpty()
                    && CUDA_FUSED_MATRIX_TYPES.containsAll(cudaSupported);
            boolean fusedGeometry = standard && descriptor.moe() == null
                    && !hasFusedUnsupportedFeature(descriptor);
            if (fusedGeometry && allFusedTypes) {
                executionClass = CLASS_FULL_GPU;
                reason = "Standard dense architecture with CUDA-supported matrix quantization "
                        + "and fused-path geometry";
            } else {
                executionClass = CLASS_PARTIAL_GPU;
                reason = "CUDA is available and matrix quantization is supported, but the model "
                        + "uses the per-operation/extended or non-standard CUDA execution path "
                        + "(not classified as FULL_GPU)";
            }
        }
        JsonObject details = metadata;
        return new Compatibility(STATUS_SUPPORTED, true, executionClass, preferred, cudaAvailable,
                descriptor.family(), adapterId, adapterStatus, quantization, contextLength,
                parameterCount, reason, missing, unsupportedTensorTypes, cudaSupported,
                cudaUnsupported, details);
    }

    private static boolean hasFusedUnsupportedFeature(ArchitectureDescriptor descriptor) {
        Set<ArchitectureDescriptor.Capability> caps = descriptor.requiredCapabilities() == null
                ? Set.of() : descriptor.requiredCapabilities();
        if (caps.contains(ArchitectureDescriptor.Capability.ATTENTION_SINKS)
                || caps.contains(ArchitectureDescriptor.Capability.ATTENTION_VALUE_SCALE)) {
            return true;
        }
        if (descriptor.rope() == null
                || descriptor.rope().type() == ArchitectureDescriptor.RopeType.NONE) {
            return true;
        }
        if (descriptor.layerMixers() != null && descriptor.layerMixers().stream().anyMatch(
                k -> k != ArchitectureDescriptor.TokenMixerKind.FULL_ATTENTION)) {
            return true;
        }
        return descriptor.numHeads() <= 0 || descriptor.dModel() <= 0
                || descriptor.numHeads() * descriptor.headDim() != descriptor.dModel();
    }

    private static Compatibility failure(String status, String reason, String preferred,
                                         boolean cudaAvailable, String architecture, String adapterId,
                                         String adapterStatus, String quantization, long contextLength,
                                         long parameterCount) {
        JsonObject details = new JsonObject();
        details.put("status", status);
        return new Compatibility(status, false, CLASS_UNSUPPORTED, preferred, cudaAvailable,
                architecture, adapterId, adapterStatus, quantization, contextLength, parameterCount,
                reason, List.of(), List.of(), List.of(), List.of(), details);
    }

    /** Tensor type label helper shared by discovery diagnostics. */
    public static String label(Integer type) {
        return switch (type) {
            case GgufQuant.GGML_TYPE_F32 -> "F32";
            case GgufQuant.GGML_TYPE_F16 -> "F16";
            case GgufQuant.GGML_TYPE_Q4_0 -> "Q4_0";
            case GgufQuant.GGML_TYPE_Q4_1 -> "Q4_1";
            case GgufQuant.GGML_TYPE_Q5_0 -> "Q5_0";
            case GgufQuant.GGML_TYPE_Q5_1 -> "Q5_1";
            case GgufQuant.GGML_TYPE_Q8_0 -> "Q8_0";
            case GgufQuant.GGML_TYPE_Q2_K -> "Q2_K";
            case GgufQuant.GGML_TYPE_Q3_K -> "Q3_K";
            case GgufQuant.GGML_TYPE_Q4_K -> "Q4_K";
            case GgufQuant.GGML_TYPE_Q5_K -> "Q5_K";
            case GgufQuant.GGML_TYPE_Q6_K -> "Q6_K";
            case GgufQuant.GGML_TYPE_IQ4_NL -> "IQ4_NL";
            case GgufQuant.GGML_TYPE_BF16 -> "BF16";
            default -> "type-" + type;
        };
    }
}
