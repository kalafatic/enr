package ai.enr.runtime;

import java.util.concurrent.atomic.AtomicLong;

/**
 * Runtime-wide metrics and counters (genuine values only).
 */
public final class Metrics {

    private final AtomicLong totalRequests = new AtomicLong();
    private final AtomicLong totalGeneratedTokens = new AtomicLong();
    private final AtomicLong totalPromptTokens = new AtomicLong();
    private final AtomicLong totalInferenceTimeMs = new AtomicLong();
    private final AtomicLong totalTokenizationMicros = new AtomicLong();
    private final AtomicLong totalPrefillMicros = new AtomicLong();
    private final AtomicLong totalDecodeMicros = new AtomicLong();
    private final AtomicLong totalTimeToFirstTokenMicros = new AtomicLong();
    private final AtomicLong failedRequests = new AtomicLong();
    private final AtomicLong cancelledRequests = new AtomicLong();
    private final long startedAt = System.currentTimeMillis();

    public void recordRequest(int promptTokens, int generatedTokens, long elapsedMs,
                              boolean failed, boolean cancelled) {
        recordRequest(promptTokens, generatedTokens, elapsedMs, failed, cancelled, 0.0, 0.0, 0.0, 0.0);
    }

    public void recordRequest(int promptTokens, int generatedTokens, long elapsedMs,
                              boolean failed, boolean cancelled, double tokenizationMs,
                              double prefillMs, double decodeMs, double ttftMs) {
        totalRequests.incrementAndGet();
        totalPromptTokens.addAndGet(promptTokens);
        totalGeneratedTokens.addAndGet(generatedTokens);
        totalInferenceTimeMs.addAndGet(elapsedMs);
        totalTokenizationMicros.addAndGet(Math.round(tokenizationMs * 1000.0));
        totalPrefillMicros.addAndGet(Math.round(prefillMs * 1000.0));
        totalDecodeMicros.addAndGet(Math.round(decodeMs * 1000.0));
        totalTimeToFirstTokenMicros.addAndGet(Math.round(ttftMs * 1000.0));
        if (failed) {
            failedRequests.incrementAndGet();
        }
        if (cancelled) {
            cancelledRequests.incrementAndGet();
        }
    }

    public long totalRequests() {
        return totalRequests.get();
    }

    public long totalGeneratedTokens() {
        return totalGeneratedTokens.get();
    }

    public long totalPromptTokens() {
        return totalPromptTokens.get();
    }

    public long totalInferenceTimeMs() {
        return totalInferenceTimeMs.get();
    }

    public long failedRequests() {
        return failedRequests.get();
    }

    public long cancelledRequests() {
        return cancelledRequests.get();
    }

    public long uptimeMs() {
        return System.currentTimeMillis() - startedAt;
    }

    public double tokensPerSecond() {
        long ms = totalInferenceTimeMs.get();
        if (ms == 0) {
            return 0;
        }
        return totalGeneratedTokens.get() * 1000.0 / ms;
    }

    public ai.enr.core.json.JsonObject toJson() {
        ai.enr.core.json.JsonObject obj = new ai.enr.core.json.JsonObject();
        obj.put("uptime_ms", uptimeMs());
        obj.put("total_requests", totalRequests());
        obj.put("total_prompt_tokens", totalPromptTokens());
        obj.put("total_generated_tokens", totalGeneratedTokens());
        obj.put("total_inference_time_ms", totalInferenceTimeMs());
        obj.put("failed_requests", failedRequests());
        obj.put("cancelled_requests", cancelledRequests());
        obj.put("tokens_per_second", (double) Math.round(tokensPerSecond() * 100) / 100);
        obj.put("total_tokenization_ms", totalTokenizationMicros.get() / 1000.0);
        obj.put("total_prefill_ms", totalPrefillMicros.get() / 1000.0);
        obj.put("total_decode_ms", totalDecodeMicros.get() / 1000.0);
        obj.put("total_ttft_ms", totalTimeToFirstTokenMicros.get() / 1000.0);
        long prefillUs = totalPrefillMicros.get();
        long decodeUs = totalDecodeMicros.get();
        long tokUs = totalTokenizationMicros.get();
        obj.put("prefill_tokens_per_second", prefillUs > 0
                ? Math.round(totalPromptTokens.get() * 1_000_000_000.0 / prefillUs) / 100.0 : 0.0);
        obj.put("decode_tokens_per_second", decodeUs > 0
                ? Math.round(Math.max(0, totalGeneratedTokens.get() - totalRequests.get())
                        * 1_000_000_000.0 / decodeUs) / 100.0 : 0.0);
        obj.put("tokenization_tokens_per_second", tokUs > 0
                ? Math.round(totalPromptTokens.get() * 1_000_000_000.0 / tokUs) / 100.0 : 0.0);
        return obj;
    }
}
