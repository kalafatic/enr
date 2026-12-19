package ai.enr.inference;

import java.util.Locale;

/**
 * Device KV cache storage precision shared by fused executors. Llama 3.2 uses
 * F16 by default (matching llama.cpp/Ollama and halving long-context KV
 * memory/bandwidth); F32 remains selectable for strict numerical comparison or
 * kernels without an fp16 path. Precision selection is a property of the shared
 * KV cache mechanism, not of an individual model adapter.
 */
public enum KvCachePrecision {
    F32(4),
    F16(2);

    private final int bytesPerElement;

    KvCachePrecision(int bytesPerElement) {
        this.bytesPerElement = bytesPerElement;
    }

    public int bytesPerElement() {
        return bytesPerElement;
    }

    public boolean isHalf() {
        return this == F16;
    }

    public static KvCachePrecision parse(String value) {
        if (value == null || value.isBlank()) {
            return F16;
        }
        String normalized = value.trim().toUpperCase(Locale.ROOT);
        return switch (normalized) {
            case "F32", "FP32", "32" -> F32;
            case "F16", "FP16", "HALF", "16" -> F16;
            default -> throw new IllegalArgumentException(
                    "Unsupported KV cache precision '" + value + "'; expected F16 or F32");
        };
    }
}
