package ai.enr.tests;

import ai.enr.inference.DeepSeekTransformer;
import ai.enr.inference.arch.ArchitectureDescriptor;
import ai.enr.inference.arch.ExecutionPlan;
import ai.enr.inference.arch.ModelIntrospector;
import ai.enr.inference.sample.SamplingConfig;
import ai.enr.loader.api.Architecture;
import ai.enr.loader.api.LoadedModel;
import ai.enr.loader.api.TensorEntry;
import ai.enr.loader.gguf.GgufReader;
import ai.enr.runtime.EnrRuntime;
import ai.enr.runtime.ModelInstance;
import ai.enr.runtime.RuntimeConfig;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;

/**
 * End-to-end synthetic {@code deepseek2} GGUF path: real GGUF binary → GgufReader
 * → ArchitectureRegistry/DeepSeekAdapter → ExecutionPlanner → ModelInstance →
 * EnrRuntime generation. Synthetic metadata/weights only; real DeepSeek model
 * validation remains BLOCKED without a local GGUF.
 */
class DeepSeekRuntimeIntegrationTest {

    @Test
    void ggufLoadsWithMappedDeepSeekTensors(@TempDir Path dir) throws Exception {
        Path gguf = DeepSeekFixtures.writeGguf(dir);
        LoadedModel model = new GgufReader().read(gguf, false);
        Architecture arch = model.architecture();

        assertEquals("deepseek2", arch.family());
        assertEquals(DeepSeekFixtures.N_EMB, arch.dModel());
        assertEquals(DeepSeekFixtures.N_HEAD, arch.numHeads());
        assertEquals(DeepSeekFixtures.BLOCKS, arch.numBlocks());
        assertEquals(DeepSeekFixtures.KV_LORA, arch.kvLoraRank());
        assertEquals(DeepSeekFixtures.Q_LORA, arch.qLoraRank());
        assertEquals(DeepSeekFixtures.KEY_MLA, arch.keyLength());
        assertEquals(DeepSeekFixtures.V_HEAD, arch.valueLength());
        assertEquals(DeepSeekFixtures.V_HEAD, arch.vHeadDim());
        assertEquals(DeepSeekFixtures.DENSE_LEAD, arch.leadingDenseBlockCount());
        assertEquals(DeepSeekFixtures.EXPERTS, arch.expertCount());
        assertEquals(DeepSeekFixtures.EXPERTS_USED, arch.expertUsedCount());
        assertEquals(DeepSeekFixtures.SHARED, arch.expertSharedCount());
        assertEquals(DeepSeekFixtures.FF_EXP, arch.expertFfnLength());
        assertTrue(arch.expertWeightsNorm());

        TensorEntry gateExps = model.requireTensor("blk.1.ffn_gate_exps.weight");
        assertArrayEquals(new long[]{DeepSeekFixtures.N_EMB, DeepSeekFixtures.FF_EXP,
                DeepSeekFixtures.EXPERTS}, gateExps.shape());
        assertNotNull(model.requireTensor("blk.1.attn_k_b.weight"));
        assertNotNull(model.requireTensor("blk.1.attn_v_b.weight"));
        assertNotNull(model.requireTensor("blk.1.attn_kv_a_mqa.weight"));
        assertNotNull(model.requireTensor("blk.1.ffn_down_shexp.weight"));
    }

    @Test
    void descriptorPlansDeepSeekExecutable(@TempDir Path dir) throws Exception {
        Path gguf = DeepSeekFixtures.writeGguf(dir);
        ExecutionPlan plan = new ModelIntrospector().introspect(gguf);
        ArchitectureDescriptor d = plan.descriptor();
        assertEquals("deepseek2", d.family());
        assertNotNull(d.mla());
        assertEquals(DeepSeekFixtures.Q_LORA, d.mla().qLoraRank());
        assertEquals(DeepSeekFixtures.KV_LORA, d.mla().kvLoraRank());
        assertEquals(DeepSeekFixtures.NOPE, d.mla().nopeHeadDim());
        assertEquals(DeepSeekFixtures.ROPE, d.mla().ropeHeadDim());
        assertTrue(plan.executable(), "missing=" + plan.missing());
    }

    @Test
    void generationThroughEnrRuntime(@TempDir Path dir) throws Exception {
        Path gguf = DeepSeekFixtures.writeGguf(dir);
        RuntimeConfig config = RuntimeConfig.builder()
                .preferredBackend("cpu")
                .defaultMaxTokens(3)
                .requestTimeoutSeconds(120)
                .build();
        EnrRuntime runtime = new EnrRuntime(config);
        try {
            ModelInstance model = runtime.loadModel(gguf, "cpu");
            assertTrue(model.transformer() instanceof DeepSeekTransformer,
                    "DeepSeek executor not selected: " + model.transformer().getClass());

            var options = new EnrRuntime.InferenceOptions(3, SamplingConfig.defaults(),
                    Set.of(), null, 120);
            var result = runtime.infer(model.id(), "abc", options, null);
            assertFalse(result.failed(), "runtime inference failed: " + result.error());
            assertEquals(3, result.promptTokens());
            assertTrue(result.generatedTokens() <= 3);
            assertTrue(model.weightBytesLoaded() >= 0);
        } finally {
            runtime.shutdown();
        }
    }

    @Test
    void unloadReleasesModel(@TempDir Path dir) throws Exception {
        Path gguf = DeepSeekFixtures.writeGguf(dir);
        RuntimeConfig config = RuntimeConfig.builder().preferredBackend("cpu")
                .defaultMaxTokens(2).requestTimeoutSeconds(120).build();
        EnrRuntime runtime = new EnrRuntime(config);
        try {
            ModelInstance model = runtime.loadModel(gguf, "cpu");
            String id = model.id();
            runtime.unloadModel(id, true);
            assertThrows(IllegalArgumentException.class, () -> runtime.createSession(id));
        } finally {
            runtime.shutdown();
        }
    }
}
