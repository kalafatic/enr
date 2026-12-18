package ai.enr.tests;

import ai.enr.compute.cuda.CudaBackend;
import ai.enr.inference.KVCache;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.TransformerConfig;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import ai.enr.runtime.GpuTransformer;
import ai.enr.tokenizer.EvoBpeTokenizer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Path;

/** Warm prefill/tokenizer/decode performance on the real model (gated). */
@EnabledIfSystemProperty(named = "enr.model.path", matches = ".+")
class PrefillPerformanceTest {
    @Test
    void measure() throws Exception {
        LoadedModel model = ModelSources.open(Path.of(System.getProperty("enr.model.path")));
        TransformerConfig config = TransformerConfig.from(model.architecture());
        EvoBpeTokenizer tok = new EvoBpeTokenizer(
                model.tokenizer().tokenToId(), model.tokenizer().bosTokenId(),
                model.tokenizer().eosTokenId(), model.tokenizer().unkTokenId(),
                model.tokenizer().padTokenId(), model.tokenizer().merges(),
                model.tokenizer().tokenTypes(),
                model.tokenizer().preTokenizer());
        String text = "the quick brown fox jumps over the lazy dog ".repeat(1200);
        for (int target : new int[]{1024, 4096, 8192}) {
            String p = "x ".repeat(target) + ".";
            long t0 = System.nanoTime();
            int[] ids = tok.encodeToArray(p);
            long tokMs = (System.nanoTime() - t0) / 1_000_000;
            System.out.println("tokenizer target=" + target + " tokens=" + ids.length + " ms=" + tokMs);
        }
        CudaBackend cuda = new CudaBackend();
        org.junit.jupiter.api.Assumptions.assumeTrue(cuda.deviceInfo().available(), "no CUDA");
        GpuTransformer fused = new GpuTransformer(config, new ModelWeights(model), cuda);
        try {
            int[] small = tok.encodeToArray("Hello world");
            KVCache warm = new KVCache(config.numBlocks(), config.numKvHeads(), config.headDim(), 4096);
            fused.forward(small, warm);
            fused.releaseSession(warm);
            for (int target : new int[]{128, 512, 1024, 2048}) {
                StringBuilder sb = new StringBuilder();
                while (sb.length() < target * 5) sb.append("word ");
                int[] ids = tok.encodeToArray(sb.toString());
                int[] use = java.util.Arrays.copyOf(ids, Math.min(ids.length, target));
                KVCache kv = new KVCache(config.numBlocks(), config.numKvHeads(), config.headDim(), target + 64);
                long t0 = System.nanoTime();
                fused.forward(use, kv);
                long ms = (System.nanoTime() - t0) / 1_000_000;
                fused.releaseSession(kv);
                System.out.println("prefill tokens=" + use.length + " ms=" + ms
                        + " tok/s=" + String.format("%.1f", use.length * 1000.0 / Math.max(1, ms)));
            }
        } finally {
            cuda.close();
        }
    }
}
