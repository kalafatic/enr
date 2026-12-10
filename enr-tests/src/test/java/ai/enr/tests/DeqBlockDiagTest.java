package ai.enr.tests;

import ai.enr.compute.cuda.CudaBackend;
import ai.enr.core.gguf.GgufQuant;
import ai.enr.core.tensor.QuantizedWeight;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Path;

/** Direct element-wise Q4_K/Q6_K dequantization comparison (gated). */
@EnabledIfSystemProperty(named = "enr.model.path", matches = ".+")
class DeqBlockDiagTest {

    @Test
    void diag() throws Exception {
        LoadedModel model = ModelSources.open(Path.of(System.getProperty("enr.model.path")));
        CudaBackend cuda = new CudaBackend();
        org.junit.jupiter.api.Assumptions.assumeTrue(cuda.deviceInfo().available(), "no CUDA");
        try {
            cuda.ensureFusedReady();
            for (String name : new String[]{"blk.0.attn_q.weight", "blk.0.attn_k.weight",
                    "blk.0.attn_v.weight", "blk.0.ffn_down.weight", "token_embd.weight"}) {
                QuantizedWeight w = model.tensor(name).orElseThrow().quantizedWeight();
                int type = w.ggmlType();
                int blockBytes = type == GgufQuant.GGML_TYPE_Q4_K ? 144 : 210;
                byte[] data = w.data();
                // compare first 4 blocks
                int bad = 0;
                double worst = 0;
                for (int blkIdx = 0; blkIdx < Math.min(4, w.blocksPerRow()); blkIdx++) {
                    byte[] blk = java.util.Arrays.copyOfRange(data, blkIdx * blockBytes, blkIdx * blockBytes + blockBytes);
                    float[] cpu = new float[256];
                    GgufQuant.dequantizeBlock(cpu, 0, blk, 0, type);
                    long bp = cuda.uploadRawBytes(blk);
                    long op = cuda.allocateDevice(256 * 4L);
                    cuda.launchRaw(cuda.fnDeqBlock(), new long[]{bp, op}, new int[]{type}, 1, 1, 256, 1, 0);
                    cuda.syncDevice();
                    float[] dev = cuda.downloadFloats(op, 256);
                    for (int e = 0; e < 256; e++) {
                        double d = Math.abs((double) cpu[e] - (double) dev[e]);
                        if (d > 1e-4) {
                            bad++;
                            if (d > worst) worst = d;
                        }
                    }
                    cuda.freeDevicePtr(bp, blockBytes);
                    cuda.freeDevicePtr(op, 256 * 4L);
                }
                System.out.println(name + " type=" + type + " badElements=" + bad + " worst=" + worst);
            }
        } finally {
            cuda.close();
        }
    }
}
