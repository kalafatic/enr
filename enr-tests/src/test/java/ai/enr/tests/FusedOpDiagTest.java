package ai.enr.tests;

import ai.enr.compute.cpu.CpuBackend;
import ai.enr.compute.cuda.CudaBackend;
import ai.enr.core.gguf.GgufQuant;
import ai.enr.core.tensor.FloatTensor;
import ai.enr.core.tensor.QuantizedWeight;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.TransformerConfig;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Path;

/** Full layer-0 fused forward vs CPU (gated). */
@EnabledIfSystemProperty(named = "enr.model.path", matches = ".+")
class FusedOpDiagTest {

    private static final int BLOCK = 256;

    @Test
    void diag() throws Exception {
        LoadedModel model = ModelSources.open(Path.of(System.getProperty("enr.model.path")));
        TransformerConfig config = TransformerConfig.from(model.architecture());
        ModelWeights weights = new ModelWeights(model);
        CudaBackend cuda = new CudaBackend();
        org.junit.jupiter.api.Assumptions.assumeTrue(cuda.deviceInfo().available(), "no CUDA");
        CpuBackend cpu = new CpuBackend();
        try {
            cuda.ensureFusedReady();
            int dModel = config.dModel();
            int kvDim = config.numKvHeads() * config.headDim();
            int dff = config.dff();

            QuantizedWeight emb = weights.quantizedWeight("token_embd.weight");
            float[] x = new float[dModel];
            emb.getRow(128000, x);

            String p = "blk.0.";
            // CPU reference layer 0
            FloatTensor xT = FloatTensor.of(x, 1, dModel);
            FloatTensor xnC = cpu.rmsNorm(xT, weights.get(p + "attn_norm.weight").data(), config.normEps());
            FloatTensor qC = mm(cpu, xnC, weights, p + "attn_q.weight");
            FloatTensor kC = mm(cpu, xnC, weights, p + "attn_k.weight");
            FloatTensor vC = mm(cpu, xnC, weights, p + "attn_v.weight");
            // pos 0 -> rope identity, attention = v (expand kvHeads -> heads)
            float[] attnC = new float[dModel];
            int qPer = config.numHeads() / config.numKvHeads();
            for (int h = 0; h < config.numHeads(); h++) {
                int kh = h / qPer;
                System.arraycopy(vC.data(), kh * config.headDim(), attnC, h * config.headDim(), config.headDim());
            }
            FloatTensor oC = mm(cpu, FloatTensor.of(attnC, 1, dModel), weights, p + "attn_output.weight");
            float[] xAfterAttnC = new float[dModel];
            for (int i = 0; i < dModel; i++) xAfterAttnC[i] = x[i] + oC.data()[i];
            FloatTensor xn2C = cpu.rmsNorm(FloatTensor.of(xAfterAttnC, 1, dModel), weights.get(p + "ffn_norm.weight").data(), config.normEps());
            FloatTensor gateC = mm(cpu, xn2C, weights, p + "ffn_gate.weight");
            FloatTensor upC = mm(cpu, xn2C, weights, p + "ffn_up.weight");
            FloatTensor hC = cpu.siluMul(gateC, upC);
            FloatTensor downC = mm(cpu, hC, weights, p + "ffn_down.weight");
            float[] hiddenC = new float[dModel];
            for (int i = 0; i < dModel; i++) hiddenC[i] = xAfterAttnC[i] + downC.data()[i];

            // ---- fused ----
            long xd = cuda.uploadRawFloats(x);
            long nd0 = cuda.uploadRawFloats(weights.get(p + "attn_norm.weight").data());
            long nd1 = cuda.uploadRawFloats(weights.get(p + "ffn_norm.weight").data());
            long xn = cuda.allocateDevice(dModel * 4L);
            long q = cuda.allocateDevice(dModel * 4L);
            long k = cuda.allocateDevice(kvDim * 4L);
            long v = cuda.allocateDevice(kvDim * 4L);
            long attn = cuda.allocateDevice(dModel * 4L);
            long gate = cuda.allocateDevice(dff * 4L);
            long up = cuda.allocateDevice(dff * 4L);
            long h = cuda.allocateDevice(dff * 4L);

            cuda.launchRaw(cuda.fnRmsnorm(), new long[]{xd, nd0, xn},
                    new int[]{dModel, Float.floatToIntBits(config.normEps())}, 1, 1, BLOCK, 1, BLOCK * 4);
            gemv(cuda, xn, weights, p + "attn_q.weight", q, dModel, dModel);
            gemv(cuda, xn, weights, p + "attn_k.weight", k, kvDim, dModel);
            gemv(cuda, xn, weights, p + "attn_v.weight", v, kvDim, dModel);

            // kv append + attention at pos 0 (kvLen=1 -> attention = v broadcast)
            long kvK = cuda.allocateDevice((long) config.numKvHeads() * 64 * config.headDim() * 4L);
            long kvV = cuda.allocateDevice((long) config.numKvHeads() * 64 * config.headDim() * 4L);
            cuda.launchRaw(cuda.fnKvAppend(), new long[]{kvK, kvV, k, v},
                    new int[]{kvDim, config.headDim(), 64, 0}, 1, 1, BLOCK, 1, 0);
            cuda.launchRaw(cuda.fnAttentionDecode(), new long[]{q, kvK, kvV, attn},
                    new int[]{config.numHeads(), config.numKvHeads(), config.headDim(), 1, 64,
                            Float.floatToIntBits(1.0f / (float) Math.sqrt(config.headDim()))},
                    (dModel + BLOCK - 1) / BLOCK, 1, BLOCK, 1, 0);

            cuda.syncDevice();
            float[] attnF = cuda.downloadFloats(attn, dModel);
            float[] vF = cuda.downloadFloats(v, kvDim);
            System.out.println("v proj: maxDiff=" + maxDiff(vF, vC.data()));
            System.out.println("attn:   maxDiff=" + maxDiff(attnF, attnC));

            gemv(cuda, attn, weights, p + "attn_output.weight", xn, dModel, dModel);
            cuda.launchRaw(cuda.fnAddInplace(), new long[]{xd, xn}, new int[]{dModel},
                    (dModel + BLOCK - 1) / BLOCK, 1, BLOCK, 1, 0);
            cuda.syncDevice();
            float[] xAfterAttnF = cuda.downloadFloats(xd, dModel);
            System.out.println("xAfterAttn: maxDiff=" + maxDiff(xAfterAttnF, xAfterAttnC));

            cuda.launchRaw(cuda.fnRmsnorm(), new long[]{xd, nd1, xn},
                    new int[]{dModel, Float.floatToIntBits(config.normEps())}, 1, 1, BLOCK, 1, BLOCK * 4);
            gemv(cuda, xn, weights, p + "ffn_gate.weight", gate, dff, dModel);
            gemv(cuda, xn, weights, p + "ffn_up.weight", up, dff, dModel);
            cuda.launchRaw(cuda.fnSiluMul(), new long[]{gate, up, h}, new int[]{dff},
                    (dff + BLOCK - 1) / BLOCK, 1, BLOCK, 1, 0);
            cuda.syncDevice();
            float[] hF = cuda.downloadFloats(h, dff);
            System.out.println("h (silu_mul): maxDiff=" + maxDiff(hF, hC.data()));
            gemv(cuda, h, weights, p + "ffn_down.weight", xn, dModel, dff);
            cuda.launchRaw(cuda.fnAddInplace(), new long[]{xd, xn}, new int[]{dModel},
                    (dModel + BLOCK - 1) / BLOCK, 1, BLOCK, 1, 0);

            cuda.syncDevice();
            float[] hiddenF = cuda.downloadFloats(xd, dModel);
            System.out.println("layer0 hidden: maxDiff=" + maxDiff(hiddenF, hiddenC));
        } finally {
            cuda.close();
        }
    }

    private static void gemv(CudaBackend cuda, long xPtr, ModelWeights w, String name, long yPtr, int in, int out) {
        QuantizedWeight qw = w.quantizedWeight(name);
        long wPtr = cuda.quantizedWeightDevicePtr(qw);
        long fn = qw.ggmlType() == GgufQuant.GGML_TYPE_Q4_K ? cuda.fnGemvQ4KFast() : cuda.fnGemvQ6KFast();
        cuda.launchRaw(fn, new long[]{xPtr, wPtr, yPtr}, new int[]{in, out, 1}, out, 1, BLOCK, 1, 0);
    }

    private static FloatTensor mm(CpuBackend cpu, FloatTensor x, ModelWeights w, String name) {
        QuantizedWeight qw = w.quantizedWeight(name);
        return cpu.matmulQuantized(x, qw);
    }

    private static double maxDiff(float[] a, float[] b) {
        int n = Math.min(a.length, b.length);
        double m = 0;
        for (int i = 0; i < n; i++) {
            m = Math.max(m, Math.abs((double) a[i] - (double) b[i]));
        }
        return m;
    }
}
