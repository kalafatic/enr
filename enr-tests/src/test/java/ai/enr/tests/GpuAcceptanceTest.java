package ai.enr.tests;

import ai.enr.inference.GenerationEngine;
import ai.enr.inference.sample.SamplingConfig;
import ai.enr.runtime.EnrRuntime;
import ai.enr.runtime.GpuTransformer;
import ai.enr.runtime.ModelInstance;
import ai.enr.runtime.RuntimeConfig;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.*;

/** Real llama3.2:3b fused-GPU acceptance test (gated). */
@EnabledIfSystemProperty(named = "enr.model.path", matches = ".+")
class GpuAcceptanceTest {

    @Test
    void fullRuntimeAcceptance() throws Exception {
        Path modelPath = Path.of(System.getProperty("enr.model.path"));
        RuntimeConfig config = RuntimeConfig.builder()
                .preferredBackend("cuda")
                .defaultMaxTokens(128)
                .requestTimeoutSeconds(120)
                .build();
        EnrRuntime runtime = new EnrRuntime(config);

        long baselineVram = vramUsed();
        System.out.println("baseline_vram_mib=" + baselineVram);

        List<Long> vramAfterLoad = new ArrayList<>();
        List<Long> vramAfterUnload = new ArrayList<>();

        for (int cycle = 0; cycle < 5; cycle++) {
            ModelInstance model = runtime.loadModel(modelPath, "cuda");
            assertTrue(model.transformer() instanceof GpuTransformer,
                    "expected GpuTransformer, got " + model.transformer().getClass().getSimpleName());
            GpuTransformer gpu = (GpuTransformer) model.transformer();
            assertTrue(gpu.fused(), "fused path not active");
            System.out.println("cycle=" + cycle + " fused=" + gpu.fused()
                    + " backend=" + model.backend().name());

            if (cycle == 0) {
                // correctness + streaming on first cycle
                runStreaming(runtime, model, modelPath, 32);
                runInference(runtime, model, 128);
            } else {
                runInference(runtime, model, 32);
            }

            vramAfterLoad.add(vramUsed());
            String id = model.id();
            runtime.unloadModel(id, true);
            vramAfterUnload.add(vramUsed());
        }

        long finalVram = vramUsed();
        System.out.println("final_vram_mib=" + finalVram);
        System.out.println("vram_after_load=" + vramAfterLoad);
        System.out.println("vram_after_unload=" + vramAfterUnload);

        // VRAM after unload must return close to baseline (no leak).
        long leak = finalVram - baselineVram;
        assertTrue(leak < 300, "VRAM leak detected after unload: +" + leak + " MiB");
        runtime.shutdown();
    }

    private static void runStreaming(EnrRuntime runtime, ModelInstance model, Path path, int maxTokens) {
        AtomicInteger tokens = new AtomicInteger();
        StringBuilder sb = new StringBuilder();
        var options = new EnrRuntime.InferenceOptions(maxTokens, SamplingConfig.defaults(), java.util.Set.of(), null, 120);
        var result = runtime.infer(model.id(), "Explain what a neural network is in one sentence:",
                options, new GenerationEngine.TokenListener() {
                    @Override
                    public void onToken(int tokenId, String tokenText) {
                        tokens.incrementAndGet();
                        sb.append(tokenText);
                    }
                });
        System.out.println("stream_32 tokens=" + tokens.get() + " failed=" + result.failed()
                + " text=" + truncate(sb.toString(), 80));
        assertFalse(result.failed(), "streaming failed: " + result.error());
        assertTrue(tokens.get() > 0, "no streamed tokens");
    }

    private static void runInference(EnrRuntime runtime, ModelInstance model, int maxTokens) {
        var options = new EnrRuntime.InferenceOptions(maxTokens, SamplingConfig.defaults(), java.util.Set.of(), null, 120);
        var result = runtime.infer(model.id(), "The quick brown fox", options, null);
        System.out.println("infer_" + maxTokens + " generated=" + result.generatedTokens()
                + " failed=" + result.failed() + " elapsed_ms=" + result.elapsedMs());
        assertFalse(result.failed(), "inference failed: " + result.error());
        assertTrue(result.generatedTokens() > 0, "no generated tokens");
    }

    private static String truncate(String s, int n) {
        s = s.replace('\n', ' ').replace('\r', ' ');
        return s.length() <= n ? s : s.substring(0, n) + "...";
    }

    private static long vramUsed() {
        try {
            Process p = new ProcessBuilder("nvidia-smi",
                    "--query-gpu=memory.used", "--format=csv,noheader,nounits")
                    .redirectErrorStream(true).start();
            String out = new String(p.getInputStream().readAllBytes()).trim();
            p.waitFor();
            return Long.parseLong(out.split("\\R")[0].trim());
        } catch (Exception e) {
            return -1;
        }
    }
}
