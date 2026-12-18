package ai.enr.tests;

import ai.enr.compute.cpu.CpuBackend;
import ai.enr.compute.cuda.CudaBackend;
import ai.enr.core.gguf.GgufQuant;
import ai.enr.core.tensor.FloatTensor;
import ai.enr.core.tensor.QuantizedWeight;
import ai.enr.inference.HybridTransformer;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.TransformerConfig;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import ai.enr.tokenizer.EvoBpeTokenizer;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.*;

/** Real-model MIMO long-prompt memory safety and concurrent execution safety. */
@EnabledIfSystemProperty(named = "enr.mimo.path", matches = ".+")
class MiMoMemoryAndConcurrencyTest {

    private static final int[] PROMPT = {
            248045, 846, 198, 760, 6511, 314, 9338, 369, 248046, 248045, 74455, 198};

    private static int argmax(float[] v) {
        int b = 0;
        for (int i = 1; i < v.length; i++) if (v[i] > v[b]) b = i;
        return b;
    }

    @Test
    void realQ8TensorMmaPrefillDriftBounded() throws Exception {
        Path path = Path.of(System.getProperty("enr.mimo.path"));
        Assumptions.assumeTrue(Files.exists(path), "MiMo GGUF not present");
        LoadedModel model = ModelSources.open(path);
        QuantizedWeight qw = model.requireTensor("blk.0.attn_qkv.weight").quantizedWeight();
        Assumptions.assumeTrue(qw != null && qw.ggmlType() == GgufQuant.GGML_TYPE_Q8_0,
                "expected Q8_0 real tensor");
        int in = qw.cols(), out = qw.rows(), seq = 64;
        java.util.Random rnd = new java.util.Random(7);
        float[] xd = new float[seq * in];
        for (int i = 0; i < xd.length; i++) xd[i] = (float) rnd.nextGaussian();
        FloatTensor x = FloatTensor.of(xd, seq, in);
        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "CUDA unavailable");
        CpuBackend cpu = new CpuBackend(1);
        try {
            float[] cudaY = cuda.matmulQuantized(x, qw).data();
            float[] cpuY = cpu.matmulQuantized(x, qw).data();
            float maxAbs = 0f, maxDiff = 0f;
            for (int i = 0; i < cpuY.length; i++) {
                maxAbs = Math.max(maxAbs, Math.abs(cpuY[i]));
                maxDiff = Math.max(maxDiff, Math.abs(cpuY[i] - cudaY[i]));
            }
            System.out.println("real Q8_0 MMA seq=" + seq + " out=" + out + " in=" + in
                    + " maxAbs=" + maxAbs + " maxDiff=" + maxDiff);
            assertTrue(maxDiff <= 5e-3f * Math.max(maxAbs, 1f),
                    "real Q8_0 MMA drift too large: " + maxDiff + " / " + maxAbs);
        } finally {
            cuda.close();
            cpu.close();
        }
    }

    @Test
    void largePrefillAndConcurrentSessionsStayAlive() throws Exception {
        Path path = Path.of(System.getProperty("enr.mimo.path"));
        Assumptions.assumeTrue(Files.exists(path), "MiMo GGUF not present");
        LoadedModel model = ModelSources.open(path);
        var arch = model.architecture();
        TransformerConfig config = TransformerConfig.from(arch);
        EvoBpeTokenizer tok = new EvoBpeTokenizer(model.tokenizer().tokenToId(),
                model.tokenizer().bosTokenId(), model.tokenizer().eosTokenId(),
                model.tokenizer().unkTokenId(), model.tokenizer().padTokenId(),
                model.tokenizer().merges(), model.tokenizer().tokenTypes(),
                model.tokenizer().preTokenizer());
        CudaBackend cuda = new CudaBackend();
        Assumptions.assumeTrue(cuda.deviceInfo().available(), "CUDA unavailable");
        HybridTransformer t = new HybridTransformer(arch, config, new ModelWeights(model), cuda);
        try {
            KVCache warm = new KVCache(config.numBlocks(), config.numKvHeads(), config.headDim(), 4096);
            float[] wl = t.forward(PROMPT, warm);
            assertEquals(248068, argmax(wl));
            t.releaseSession(warm);

            StringBuilder sb = new StringBuilder();
            while (sb.length() < 6000) sb.append("the quick brown fox jumps over the lazy dog ");
            int[] encoded = tok.encodeToArray(sb.toString());
            int[] longPrompt = Arrays.copyOf(encoded, Math.min(encoded.length, 512));
            KVCache kv = new KVCache(config.numBlocks(), config.numKvHeads(), config.headDim(), 4096);
            long t0 = System.currentTimeMillis();
            float[] logits = t.forward(longPrompt, kv);
            long ms = System.currentTimeMillis() - t0;
            float maxAbs = 0f;
            for (float v : logits) {
                assertTrue(Float.isFinite(v), "non-finite logit");
                maxAbs = Math.max(maxAbs, Math.abs(v));
            }
            assertTrue(maxAbs > 0f);
            t.releaseSession(kv);
            System.out.println("MiMo 512-token prefill ms=" + ms + " maxAbs=" + maxAbs
                    + " fallbacks=" + t.cpuFallbackCounts());
            assertTrue(t.cpuFallbackCounts().isEmpty(), "unexpected CPU fallback: " + t.cpuFallbackCounts());

            ExecutorService ex = Executors.newFixedThreadPool(2);
            try {
                Future<Integer> f1 = ex.submit(() -> {
                    KVCache k1 = new KVCache(config.numBlocks(), config.numKvHeads(), config.headDim(), 4096);
                    try {
                        return argmax(t.forward(PROMPT, k1));
                    } finally {
                        t.releaseSession(k1);
                    }
                });
                Future<Integer> f2 = ex.submit(() -> {
                    KVCache k2 = new KVCache(config.numBlocks(), config.numKvHeads(), config.headDim(), 4096);
                    try {
                        return argmax(t.forward(PROMPT, k2));
                    } finally {
                        t.releaseSession(k2);
                    }
                });
                assertEquals(248068, f1.get());
                assertEquals(248068, f2.get());
            } finally {
                ex.shutdownNow();
            }
        } finally {
            t.releaseAllSessions();
            cuda.close();
        }
    }
}
