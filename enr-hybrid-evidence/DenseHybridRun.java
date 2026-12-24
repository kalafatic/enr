import ai.enr.runtime.*;
import ai.enr.inference.sample.SamplingConfig;
import ai.enr.inference.hybrid.HybridComputeBackend;
import java.nio.file.Path;
import java.util.Set;

public class DenseHybridRun {
    public static void main(String[] a) throws Exception {
        Path blob = Path.of("/usr/share/ollama/.ollama/models/blobs/sha256-398b52f33677f7c2ea336f385fe1c8a60899d17150cbaed7a00c71fcc7f56a3f");
        RuntimeConfig cfg = RuntimeConfig.builder()
                .preferredBackend("hybrid")
                .maxConcurrentSessions(1)
                .defaultMaxTokens(2)
                .build();
        EnrRuntime runtime = new EnrRuntime(cfg);
        int cycles = a.length > 0 ? Integer.parseInt(a[0]) : 1;
        for (int cycle = 0; cycle < cycles; cycle++) {
        System.out.println("=== CYCLE " + cycle + " ===");
        long t0 = System.currentTimeMillis();
        ModelInstance inst;
        try {
            inst = runtime.loadModel(blob, "dense", "hybrid");
        } catch (Throwable e) {
            System.out.println("LOAD_FAILED ms=" + (System.currentTimeMillis() - t0));
            e.printStackTrace(System.out);
            runtime.shutdown();
            return;
        }
        System.out.println("LOADED ms=" + (System.currentTimeMillis() - t0)
                + " backend=" + inst.backend().name()
                + " plan=" + (inst.memoryPlan() == null ? "null"
                        : inst.memoryPlan().executionClass()
                          + " gpuW=" + inst.memoryPlan().gpuWeightBytes()
                          + " hostW=" + inst.memoryPlan().hostWeightBytes()
                          + " cache=" + inst.memoryPlan().expertCacheBytes()
                          + " kv=" + inst.memoryPlan().kvBytes()
                          + " tensors=" + inst.memoryPlan().tensors().size()));
        System.out.println("metrics0=" + metrics(inst));
        SamplingConfig greedy = new SamplingConfig(0.0f, 1.0f, 0, 1.0f, 0.0f, 0.0f, 42L);
        long t1 = System.currentTimeMillis();
        try {
            var res = runtime.infer("dense", "The capital of France", new EnrRuntime.InferenceOptions(2, greedy, Set.of(), null, 300), null);
            System.out.println("INFER ms=" + (System.currentTimeMillis() - t1));
            System.out.println("text=" + res.text());
            System.out.println("tokens=" + res.tokenIds());
            System.out.println("promptTokens=" + res.promptTokens() + " generated=" + res.generatedTokens() + " reason=" + res.reason() + " err=" + res.error());
            System.out.println("prefillMs=" + res.prefillMs() + " decodeMs=" + res.decodeMs() + " ttft=" + res.ttftMs());
        } catch (Throwable e) {
            System.out.println("INFER_FAILED ms=" + (System.currentTimeMillis() - t1));
            e.printStackTrace(System.out);
        }
        System.out.println("metrics1=" + metrics(inst));
        runtime.unloadModel("dense", true);
        System.out.println("UNLOADED");
        System.gc();
        Runtime rt = Runtime.getRuntime();
        System.out.println("HEAP usedMiB=" + ((rt.totalMemory() - rt.freeMemory()) >> 20)
                + " committedMiB=" + (rt.totalMemory() >> 20) + " maxMiB=" + (rt.maxMemory() >> 20));
        }
        runtime.shutdown();
    }

    private static String metrics(ModelInstance inst) {
        if (inst.backend() instanceof HybridComputeBackend h) {
            return h.metricsJson().toString();
        }
        return "n/a";
    }
}
