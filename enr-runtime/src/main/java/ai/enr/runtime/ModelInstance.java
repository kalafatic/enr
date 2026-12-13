package ai.enr.runtime;

import ai.enr.compute.ComputeBackend;
import ai.enr.compute.DeviceInfo;
import ai.enr.inference.GenerationEngine;
import ai.enr.inference.HybridTransformer;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.Qwen4Transformer;
import ai.enr.inference.DeepSeekTransformer;
import ai.enr.inference.Transformer;
import ai.enr.inference.TransformerConfig;
import ai.enr.loader.api.LoadedModel;
import ai.enr.tokenizer.EvoBpeTokenizer;

import java.nio.file.Path;
import java.util.concurrent.atomic.AtomicLong;

/**
 * A loaded model instance bound to a compute backend. Weights are lazily
 * materialized; the instance owns its residency and execution permits.
 */
public final class ModelInstance implements AutoCloseable {

    public enum State {
        LOADING, READY, UNLOADING, UNLOADED, ERROR
    }

    private final String id;
    private final Path path;
    private final LoadedModel loadedModel;
    private final Transformer transformer;
    private final EvoBpeTokenizer tokenizer;
    private final ComputeBackend backend;
    private volatile State state = State.READY;
    private volatile String error;
    private final AtomicLong activeSessions = new AtomicLong();
    private final AtomicLong activeGenerations = new AtomicLong();
    private final AtomicLong totalRequests = new AtomicLong();
    private final long loadedAt = System.currentTimeMillis();

    public ModelInstance(String id, Path path, LoadedModel loadedModel, ComputeBackend backend) {
        this.id = id;
        this.path = path;
        this.loadedModel = loadedModel;
        this.backend = backend;
        TransformerConfig config = TransformerConfig.from(loadedModel.architecture());
        ModelWeights weights = new ModelWeights(loadedModel);
        // Hybrid Qwen3.5/Qwen3-Next models use the shared hybrid executor. All
        // other models use the fused GPU-resident transformer when the CUDA
        // backend is active (it falls back to the per-operation path internally
        // when unsupported), otherwise the portable per-operation transformer.
        if ("qwen4exp".equals(loadedModel.architecture().family())) {
            this.transformer = new Qwen4Transformer(loadedModel.architecture(), config, weights, backend);
        } else if ("deepseek2".equals(loadedModel.architecture().family())) {
            this.transformer = new DeepSeekTransformer(loadedModel.architecture(), config, weights, backend);
        } else if (HybridTransformer.supports(loadedModel.architecture())) {
            this.transformer = new HybridTransformer(loadedModel.architecture(), config, weights, backend);
        } else {
            this.transformer = backend instanceof ai.enr.compute.cuda.CudaBackend
                    ? new GpuTransformer(config, weights, backend)
                    : new Transformer(config, weights, backend);
        }
        this.tokenizer = new EvoBpeTokenizer(
                loadedModel.tokenizer().tokenToId(),
                loadedModel.tokenizer().bosTokenId(),
                loadedModel.tokenizer().eosTokenId(),
                loadedModel.tokenizer().unkTokenId(),
                loadedModel.tokenizer().padTokenId(),
                loadedModel.tokenizer().merges(),
                loadedModel.tokenizer().tokenTypes());
    }

    public String id() {
        return id;
    }

    public Path path() {
        return path;
    }

    public LoadedModel loadedModel() {
        return loadedModel;
    }

    public Transformer transformer() {
        return transformer;
    }

    public EvoBpeTokenizer tokenizer() {
        return tokenizer;
    }

    public ComputeBackend backend() {
        return backend;
    }

    /**
     * The concrete inference execution path in use: {@code fused_cuda} (device-resident
     * fused transformer), {@code cuda} (native CUDA, per-operation), or {@code cpu}.
     */
    public String executionPath() {
        if (transformer instanceof GpuTransformer g) {
            return g.fused() ? "fused_cuda" : backend.name();
        }
        return backend.name();
    }

    /** Whether the device-resident fused CUDA transformer is active for this model. */
    public boolean fused() {
        return transformer instanceof GpuTransformer g && g.fused();
    }

    /** Reason the fused CUDA path is inactive, or {@code null} when it is active. */
    public String fusedFallbackReason() {
        return transformer instanceof GpuTransformer g ? g.fallbackReason() : null;
    }

    /** Device VRAM bytes currently allocated for this model's backend (0 on CPU). */
    public long vramBytes() {
        if (backend instanceof ai.enr.compute.cuda.CudaBackend c) {
            return c.allocatedVramBytes();
        }
        return 0;
    }

    public State state() {
        return state;
    }

    public void state(State state) {
        this.state = state;
    }

    public String error() {
        return error;
    }

    public void error(String error) {
        this.error = error;
    }

    public long activeSessions() {
        return activeSessions.get();
    }

    public void beginSession() {
        activeSessions.incrementAndGet();
        totalRequests.incrementAndGet();
    }

    public void endSession() {
        activeSessions.decrementAndGet();
    }

    public long totalRequests() {
        return totalRequests.get();
    }

    /** Marks the start of an in-flight generation (used for safe unload draining). */
    public void beginGeneration() {
        activeGenerations.incrementAndGet();
    }

    /** Marks the end of an in-flight generation. */
    public void endGeneration() {
        activeGenerations.decrementAndGet();
    }

    /** Number of generations currently executing against this model. */
    public long activeGenerations() {
        return activeGenerations.get();
    }

    /** Waits (up to {@code timeoutMs}) for in-flight generations to drain. */
    public void drainGenerations(long timeoutMs) {
        long deadline = System.currentTimeMillis() + timeoutMs;
        while (activeGenerations.get() > 0 && System.currentTimeMillis() < deadline) {
            try {
                Thread.sleep(5);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                return;
            }
        }
    }

    public long loadedAt() {
        return loadedAt;
    }

    public long weightBytesLoaded() {
        return transformer.weights().loadedBytes();
    }

    public long totalWeightBytes() {
        return loadedModel.weightBytes();
    }

    public DeviceInfo deviceInfo() {
        return backend.deviceInfo();
    }

    public GenerationEngine newGenerationEngine() {
        return new GenerationEngine(transformer);
    }

    /**
     * Releases everything this instance owns. The compute backend is closed,
     * which for the CUDA backend destroys the device context and returns all
     * VRAM allocated for the model's weights, KV cache and inference buffers.
     * Removing an instance from the model registry alone is not enough.
     */
    @Override
    public void close() {
        state = State.UNLOADED;
        try {
            backend.close();
        } catch (RuntimeException e) {
            error = "Backend close failed: " + e.getMessage();
        }
    }

    @Override
    public String toString() {
        return "ModelInstance[" + id + " state=" + state + " active=" + activeSessions.get()
                + " " + loadedModel.architecture() + "]";
    }
}
