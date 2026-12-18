package ai.enr.tests;

import ai.enr.compute.cuda.CudaBackend;
import ai.enr.inference.HybridTransformer;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.TransformerConfig;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Map;

/**
 * Decode-path attribution for the production MIMO/Qwen35 executor: runs a real
 * prefill + decode on {@link HybridTransformer} with the CudaBackend kernel
 * profiler enabled and prints, per operator, CUDA kernel time versus host
 * launch time. Used to rank bottlenecks from measurement rather than guesswork.
 *
 * Gated on {@code -Denr.model.path=<gguf>} (same convention as
 * {@link GpuTransformerBenchmarkTest}); skipped otherwise.
 */
@EnabledIfSystemProperty(named = "enr.model.path", matches = ".+")
class MimoDecodeProfileTest {

    @Test
    void profileDecodeAttribution() throws Exception {
        LoadedModel model = ModelSources.open(Path.of(System.getProperty("enr.model.path")));
        TransformerConfig config = TransformerConfig.from(model.architecture());
        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "no CUDA");
        try {
            HybridTransformer t = new HybridTransformer(
                    model.architecture(), config, new ModelWeights(model), cuda);
            KVCache kv = new KVCache(config.numBlocks(), config.numKvHeads(),
                    config.headDim(), 4096);

            // Warm-up: one short prefill + 8 decode steps (lazy weight upload,
            // JIT-free steady state), profiler off.
            int[] prompt = {128000, 2716, 11, 358, 1057, 279, 6497, 30};
            float[] logits = t.forward(prompt, kv);
            for (int i = 0; i < 8; i++) {
                logits = t.forward(new int[]{argmax(logits)}, kv);
            }

            int steps = 64;
            // JFR attribution over exactly the measured decode window: started
            // after warm-up so every sample belongs to steady-state decode.
            java.time.Duration period = java.time.Duration.ofMillis(2);
            jdk.jfr.Recording rec = new jdk.jfr.Recording();
            rec.setName("decode-attribution");
            rec.enable("jdk.ExecutionSample").withPeriod(period);
            rec.enable("jdk.NativeMethodSample").withPeriod(period);
            rec.enable("jdk.GCPhaseParallel").withPeriod(period);
            rec.setToDisk(true);
            rec.start();
            cuda.beginKernelProfile();
            long t0 = System.nanoTime();
            for (int i = 0; i < steps; i++) {
                logits = t.forward(new int[]{argmax(logits)}, kv);
            }
            long decodeNanos = System.nanoTime() - t0;
            Map<String, double[]> prof = cuda.endKernelProfile();
            rec.stop();
            java.nio.file.Path jfr = java.nio.file.Path.of(
                    System.getProperty("enr.jfr.out", "/tmp/opencode/decode_attribution.jfr"));
            rec.dump(jfr);
            rec.close();
            System.out.println("jfr=" + jfr);

            double kernelTotal = 0, hostTotal = 0, calls = 0;
            for (double[] st : prof.values()) {
                kernelTotal += st[1];
                hostTotal += st[2];
                calls += st[0];
            }
            double decodeMs = decodeNanos / 1_000_000.0;
            System.out.printf("decode steps=%d total_ms=%.1f tok_s=%.2f%n",
                    steps, decodeMs, steps * 1000.0 / decodeMs);
            System.out.printf("kernel_ms=%.1f (%.1f%%) host_launch_ms=%.1f (%.1f%%) "
                            + "other_ms=%.1f (%.1f%%) calls=%.0f%n",
                    kernelTotal, 100 * kernelTotal / decodeMs,
                    hostTotal, 100 * hostTotal / decodeMs,
                    decodeMs - kernelTotal - hostTotal,
                    100 * (decodeMs - kernelTotal - hostTotal) / decodeMs, calls);

            List<Map.Entry<String, double[]>> rows = new ArrayList<>(prof.entrySet());
            rows.sort(Comparator.comparingDouble(e -> -(e.getValue()[1] + e.getValue()[2])));
            System.out.println("op                      calls   kernel_ms  host_ms  per_call_us");
            for (Map.Entry<String, double[]> e : rows) {
                double[] st = e.getValue();
                System.out.printf("%-24s %6.0f %10.2f %8.2f %10.1f%n",
                        e.getKey(), st[0], st[1], st[2],
                        (st[1] + st[2]) * 1000.0 / Math.max(st[0], 1));
            }
        } finally {
            cuda.close();
        }
    }

    private static int argmax(float[] logits) {
        int best = 0;
        for (int i = 1; i < logits.length; i++) {
            if (logits[i] > logits[best]) {
                best = i;
            }
        }
        return best;
    }
}
