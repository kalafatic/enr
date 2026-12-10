package ai.enr.tests;

import ai.enr.inference.GenerationEngine;
import ai.enr.inference.sample.SamplingConfig;
import ai.enr.runtime.EnrRuntime;
import ai.enr.runtime.ModelInstance;
import ai.enr.runtime.RuntimeConfig;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.*;

/** Unload-during-active-inference safety and reload (gated). */
@EnabledIfSystemProperty(named = "enr.model.path", matches = ".+")
class GpuUnloadDuringInferenceTest {

    @Test
    void unloadWhileGeneratingThenReload() throws Exception {
        Path modelPath = Path.of(System.getProperty("enr.model.path"));
        RuntimeConfig config = RuntimeConfig.builder()
                .preferredBackend("cuda")
                .defaultMaxTokens(512)
                .requestTimeoutSeconds(120)
                .build();
        EnrRuntime runtime = new EnrRuntime(config);
        ModelInstance model = runtime.loadModel(modelPath, "cuda");
        assertTrue(model.fused(), "fused not active");
        long baseline = vramUsed();

        // start a long streaming generation, then force-unload mid-flight
        var options = new EnrRuntime.InferenceOptions(512, SamplingConfig.defaults(), java.util.Set.of(), null, 120);
        var stream = runtime.inferStream(model.id(),
                "Write a detailed essay about the history of computing and its impact on society.",
                options, new GenerationEngine.TokenListener() {
                    @Override public void onToken(int tokenId, String tokenText) {}
                });

        Thread.sleep(300); // let a few tokens generate
        runtime.unloadModel(model.id(), true);

        // the in-flight generation must terminate without crashing the runtime
        var result = stream.future().get(60, java.util.concurrent.TimeUnit.SECONDS);
        System.out.println("post-unload generation reason=" + result.reason()
                + " tokens=" + result.generatedTokens() + " failed=" + result.failed());
        assertNotEquals(GenerationEngine.TerminationReason.ERROR, result.reason(),
                "unload during inference produced an ERROR result: " + result.error());

        // VRAM released
        Thread.sleep(500);
        long after = vramUsed();
        System.out.println("vram baseline=" + baseline + " after_unload=" + after);
        assertTrue(after < baseline + 400, "VRAM not released after unload: " + baseline + " -> " + after);

        // reload and verify inference works again
        ModelInstance reloaded = runtime.loadModel(modelPath, "cuda");
        assertTrue(reloaded.fused(), "reload did not re-activate fused path");
        var opts2 = new EnrRuntime.InferenceOptions(16, SamplingConfig.defaults(), java.util.Set.of(), null, 120);
        var r2 = runtime.infer(reloaded.id(), "Hello world", opts2, null);
        System.out.println("reload inference generated=" + r2.generatedTokens() + " failed=" + r2.failed());
        assertFalse(r2.failed(), "inference after reload failed: " + r2.error());
        assertTrue(r2.generatedTokens() > 0, "no tokens after reload");
        runtime.shutdown();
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
