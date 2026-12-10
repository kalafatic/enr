package ai.enr.tests;

import ai.enr.compute.cuda.CudaBackend;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.TransformerConfig;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import ai.enr.runtime.GpuTransformer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Path;

/** Fused GPU transformer throughput benchmark on the real model (gated). */
@EnabledIfSystemProperty(named = "enr.model.path", matches = ".+")
class GpuTransformerBenchmarkTest {

    @Test
    void benchmark() throws Exception {
        LoadedModel model = ModelSources.open(Path.of(System.getProperty("enr.model.path")));
        TransformerConfig config = TransformerConfig.from(model.architecture());
        CudaBackend cuda = new CudaBackend();
        org.junit.jupiter.api.Assumptions.assumeTrue(cuda.deviceInfo().available(), "no CUDA");
        try {
            GpuTransformer fused = new GpuTransformer(config, new ModelWeights(model), cuda);
            System.out.println("fused=" + fused.fused());
            int maxTokens = 128;
            KVCache kv = new KVCache(config.numBlocks(), config.numKvHeads(), config.headDim(), 4096);

            int[] prompt = {128000, 2716, 11, 358, 1057, 279, 6497, 30}; // a short real prompt
            long t0 = System.nanoTime();
            float[] logits = fused.forward(prompt, kv);
            long ttftMs = (System.nanoTime() - t0) / 1_000_000;
            System.out.println("ttft_ms=" + ttftMs + " (prefill " + prompt.length + ")");

            // warm-up
            for (int i = 0; i < 4; i++) {
                int tok = argmax(logits);
                logits = fused.forward(new int[]{tok}, kv);
            }

            // 32-token measurement
            long[] perToken32 = measure(fused, kv, logits, 32);
            // 128-token measurement (continues from current position)
            long[] perToken128 = measure(fused, kv, logits, 128);

            System.out.println("32-token:  total_ms=" + sum(perToken32)
                    + " tok/s=" + String.format("%.1f", 32 * 1000.0 / sum(perToken32)));
            System.out.println("128-token: total_ms=" + sum(perToken128)
                    + " tok/s=" + String.format("%.1f", 128 * 1000.0 / sum(perToken128)));
            System.out.println("vram_used_bytes=" + cuda.allocatedVramBytes());
        } finally {
            cuda.close();
        }
    }

    private static long[] measure(GpuTransformer fused, KVCache kv, float[] logits, int steps) {
        long[] times = new long[steps];
        float[] last = logits;
        for (int i = 0; i < steps; i++) {
            int tok = argmax(last);
            long t0 = System.nanoTime();
            last = fused.forward(new int[]{tok}, kv);
            times[i] = (System.nanoTime() - t0) / 1_000_000;
        }
        return times;
    }

    private static long sum(long[] a) {
        long s = 0;
        for (long x : a) {
            s += x;
        }
        return s;
    }

    private static int argmax(float[] v) {
        int m = 0;
        for (int i = 1; i < v.length; i++) {
            if (v[i] > v[m]) {
                m = i;
            }
        }
        return m;
    }
}
