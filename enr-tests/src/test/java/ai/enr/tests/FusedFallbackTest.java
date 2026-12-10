package ai.enr.tests;

import ai.enr.compute.cuda.CudaBackend;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.TransformerConfig;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import ai.enr.runtime.GpuTransformer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.*;

/** Verifies fused-path capability detection and transparent fallback (gated). */
@EnabledIfSystemProperty(named = "enr.model.path", matches = ".+")
class FusedFallbackTest {

    @Test
    void nonRopeModelFallsBackTransparently() throws Exception {
        // tiny-evo is F32 + sinusoidal positional encoding: the fused path must
        // decline with a clear reason, while the model still runs (non-fused).
        Path tiny = Path.of("../enr-model-loader/src/test/resources/models/tiny-evo.gguf");
        LoadedModel model = ModelSources.open(tiny);
        TransformerConfig config = TransformerConfig.from(model.architecture());
        CudaBackend cuda = new CudaBackend();
        org.junit.jupiter.api.Assumptions.assumeTrue(cuda.deviceInfo().available(), "no CUDA");
        try {
            GpuTransformer tr = new GpuTransformer(config, new ModelWeights(model), cuda);
            assertFalse(tr.fused(), "tiny-evo (F32/sinusoidal) must not be fused");
            assertNotNull(tr.fallbackReason(), "fallback reason must be reported");
            System.out.println("tiny-evo fused=" + tr.fused() + " fallbackReason=" + tr.fallbackReason());
            // the model must still execute correctly via the inherited per-op path
            var kv = new ai.enr.inference.KVCache(config.numBlocks(), config.numKvHeads(),
                    config.headDim(), 32);
            float[] logits = tr.forward(new int[]{1, 2, 3}, kv);
            assertNotNull(logits);
            assertTrue(logits.length > 0);
        } finally {
            cuda.close();
        }
    }
}
