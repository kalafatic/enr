package ai.enr.tests;

import ai.enr.compute.cpu.CpuBackend;
import ai.enr.core.tensor.FloatTensor;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.QsaIndexer;
import ai.enr.loader.api.LoadedModel;
import ai.enr.loader.gguf.GgufReader;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Real Qwen4 tensor verification for the QSA indexer: BF16→F32 canonical
 * projection layout, real 4-head/128-dim/rope-64 geometry, and the real
 * kpool=4/top_k=2048 budget selected beyond the 2048-token boundary.
 */
@EnabledIfSystemProperty(named = "enr.qwen4.path", matches = ".+")
class Qwen4IndexerRealModelTest {

    @Test
    void indexerProjectionLayoutAndBudgetSelectionOnRealGeometry() throws Exception {
        Path path = Path.of(System.getProperty("enr.qwen4.path"));
        Assumptions.assumeTrue(Files.exists(path), "Qwen4 GGUF not present");
        LoadedModel model = new GgufReader().read(path, false);
        var arch = model.architecture();
        Assumptions.assumeTrue(arch.indexerHeadCount() == 4 && arch.indexerKeyLength() == 128
                && arch.indexerTopK() == 2048 && arch.compressRatios().length > 3
                && arch.compressRatios()[3] == 4, "not the 41-block Qwen4 geometry");
        ModelWeights weights = new ModelWeights(model);
        CpuBackend cpu = new CpuBackend(1);
        try {
            FloatTensor qProj = weights.get("blk.3.indexer.q_proj.weight"); // [2048][512]
            FloatTensor kProj = weights.get("blk.3.indexer.k_proj.weight"); // [2048][128]
            int nEmb = arch.dModel();
            assertEquals(nEmb, qProj.shape()[0]);
            assertEquals(4 * 128, qProj.shape()[1]);
            assertEquals(nEmb, kProj.shape()[0]);
            assertEquals(128, kProj.shape()[1]);

            Random rnd = new Random(53);
            float[] x = new float[nEmb];
            for (int i = 0; i < nEmb; i++) x[i] = (float) rnd.nextGaussian();
            FloatTensor xt = FloatTensor.of(x, 1, nEmb);
            float[] qGot = cpu.matmul(xt, FloatTensor.of(qProj.data(), 2048, 512)).data();
            float[] qRef = new float[512];
            for (int o = 0; o < 512; o++) {
                double acc = 0;
                for (int i = 0; i < nEmb; i++) acc += (double) x[i] * qProj.data()[i * 512 + o];
                qRef[o] = (float) acc;
            }
            assertArrayEquals(qRef, qGot, 2e-4f, "q_proj canonical [in][out] layout");

            // Real geometry: 4 heads x 128 dims, kpool=4, top_k=2048 => 512 blocks.
            int kpool = arch.compressRatios()[3];
            int heads = arch.indexerHeadCount();
            int idxDim = arch.indexerKeyLength();
            float eps = arch.normEps();
            QsaIndexer.Cache cache = new QsaIndexer.Cache(heads, idxDim, kpool,
                    arch.indexerTopK(), eps, arch.ropeDim(), arch.ropeTheta());
            float[] kNorm = weights.get("blk.3.indexer.k_norm.weight").data();
            float[] qNorm = weights.get("blk.3.indexer.q_norm.weight").data();
            float[] rawKey = new float[idxDim];
            int tokens = 513 * kpool + 2; // 2054: 513 complete blocks + 2-cell tail
            for (int t = 0; t < tokens; t++) {
                for (int d = 0; d < idxDim; d++) {
                    rawKey[d] = (float) Math.sin(0.013 * (t + 1) * (d + 1));
                }
                cache.appendKey(rawKey, t, kNorm);
            }
            assertEquals(513, cache.pooledBlockCount());
            assertEquals(2, cache.tailCount());
            float[] qRaw = new float[heads * idxDim];
            for (int i = 0; i < qRaw.length; i++) qRaw[i] = (float) Math.cos(0.017 * (i + 1));
            float[] scores = cache.scores(qRaw, qNorm, tokens - 1);
            assertEquals(513, scores.length);
            for (float s : scores) assertTrue(Float.isFinite(s) && s >= 0f, "invalid indexer score");
            int[] cells = cache.selectCells(qRaw, qNorm, tokens - 1);
            assertEquals(2048 + 2, cells.length, "512 blocks x 4 + 2 tail cells");
            for (int i = 1; i < cells.length; i++) {
                assertTrue(cells[i] > cells[i - 1], "selected cells must be unique and ascending");
            }
            assertEquals(513 * kpool, cells[cells.length - 2], "tail cell 0");
            assertEquals(513 * kpool + 1, cells[cells.length - 1], "tail cell 1");
        } finally {
            cpu.close();
        }
    }
}
