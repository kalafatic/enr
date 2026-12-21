package ai.enr.inference.session;

import ai.enr.inference.KVCache;
import ai.enr.inference.TransformerConfig;

import java.util.ArrayList;
import java.util.List;
import java.util.UUID;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * An inference session: independent context, KV cache and generation state.
 * Sessions are independent of model instances and never share context.
 */
public final class InferenceSession {

    private final String id;
    private final String modelId;
    private final TransformerConfig config;
    private final KVCache kvCache;
    private final List<Integer> contextTokens;
    private final long createdAt = System.currentTimeMillis();
    private long lastActiveAt = createdAt;
    private volatile boolean cancelled;
    private final Object cancellationLock = new Object();
    private final Object generationLock = new Object();
    private final AtomicInteger activeGenerations = new AtomicInteger();

    public InferenceSession(String modelId, TransformerConfig config) {
        this.id = UUID.randomUUID().toString();
        this.modelId = modelId;
        this.config = config;
        this.kvCache = KVCache.withHeadDims(config.numBlocks(), config.numKvHeads(),
                config.headDim(), config.valueHeadDim(), config.maxSeqLen());
        this.contextTokens = new ArrayList<>();
    }

    public InferenceSession(String id, String modelId, TransformerConfig config) {
        this.id = id;
        this.modelId = modelId;
        this.config = config;
        this.kvCache = KVCache.withHeadDims(config.numBlocks(), config.numKvHeads(),
                config.headDim(), config.valueHeadDim(), config.maxSeqLen());
        this.contextTokens = new ArrayList<>();
    }

    public String id() {
        return id;
    }

    public String modelId() {
        return modelId;
    }

    public KVCache kvCache() {
        return kvCache;
    }

    public List<Integer> contextTokens() {
        return contextTokens;
    }

    public int contextLength() {
        return contextTokens.size();
    }

    public int remainingContext() {
        return config.maxSeqLen() - contextTokens.size();
    }

    public boolean contextExhausted() {
        return contextTokens.size() >= config.maxSeqLen();
    }

    public void touch() {
        lastActiveAt = System.currentTimeMillis();
    }

    public long lastActiveAt() {
        return lastActiveAt;
    }

    public long createdAt() {
        return createdAt;
    }

    public void cancel() {
        synchronized (cancellationLock) {
            cancelled = true;
        }
    }

    public boolean isCancelled() {
        return cancelled;
    }

    /**
     * Guard shared by session cancellation and request-token cancellation.
     * GenerationEngine holds this lock while checking cancellation and emitting
     * a token so a cancel response cannot race with a post-cancel token event.
     */
    public Object cancellationLock() {
        return cancellationLock;
    }

    /**
     * Serializes stateful generation on this session. A session owns one KV
     * cache and mutable context token list, so two concurrent generations on the
     * same session must not execute simultaneously.
     */
    public Object generationLock() {
        return generationLock;
    }

    /** Marks the start of a generation that holds {@link #generationLock()}. */
    public void beginGeneration() {
        activeGenerations.incrementAndGet();
    }

    /**
     * Marks the end of a generation and clears a session-level cancellation flag
     * so a cancelled/timed-out request does not make the session permanently
     * unusable for subsequent requests.
     */
    public void endGeneration() {
        activeGenerations.decrementAndGet();
        synchronized (cancellationLock) {
            cancelled = false;
        }
    }

    /** Whether a generation currently holds this session's generation lock. */
    public boolean isGenerating() {
        return activeGenerations.get() > 0;
    }

    public void reset() {
        kvCache.clear();
        contextTokens.clear();
        synchronized (cancellationLock) {
            cancelled = false;
        }
        touch();
    }
}
