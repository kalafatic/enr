package ai.enr.tests;

import ai.enr.compute.cpu.CpuBackend;
import ai.enr.compute.cuda.CudaBackend;
import ai.enr.core.tensor.FloatTensor;
import ai.enr.core.tensor.QuantizedWeight;
import ai.enr.loader.ModelSources;
import ai.enr.loader.api.LoadedModel;
import ai.enr.loader.api.TensorEntry;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.nio.file.Path;
import java.util.Arrays;

/** Block-level Q6_K CUDA-vs-CPU diagnostic on the real token_embd (gated). */
@EnabledIfSystemProperty(named = "enr.model.path", matches = ".+")
class Q6KBlockDiagTest {

    @Test
    void diagnose() throws Exception {
        LoadedModel model = ModelSources.open(Path.of(System.getProperty("enr.model.path")));
        TensorEntry te = model.tensor("token_embd.weight").orElseThrow();
        QuantizedWeight w = te.quantizedWeight();
        byte[] data = w.data();
        int blockBytes = 210;
        System.out.println("token_embd type=" + w.ggmlType() + " rows=" + w.rows() + " cols=" + w.cols()
                + " dataLen=" + data.length + " blocksPerRow=" + w.blocksPerRow());

        CudaBackend cuda = new CudaBackend();
        org.junit.jupiter.api.Assumptions.assumeTrue(cuda.deviceInfo().available(), "no CUDA");
        CpuBackend cpu = new CpuBackend(1);

        // x = [1.0, 2.0, 3.0, ...] for easy manual verification
        int in = 256;
        float[] xd = new float[in];
        for (int i = 0; i < in; i++) xd[i] = 1.0f;
        FloatTensor x = FloatTensor.of(xd, 1, in);

        // Test a few real blocks (row 0, blocks 0,1,2)
        for (int b = 0; b < 3; b++) {
            byte[] block = Arrays.copyOfRange(data, b * blockBytes, (b + 1) * blockBytes);
            QuantizedWeight w1 = new QuantizedWeight(w.ggmlType(), 1, in, block);
            float c = cuda.matmulQuantized(x, w1).data()[0];
            float r = cpu.matmulQuantized(x, w1).data()[0];
            System.out.println("block " + b + ": cuda=" + c + " cpu=" + r + " diff=" + Math.abs(c - r)
                    + " dRaw=" + Integer.toHexString((block[208] & 0xFF) | ((block[209] & 0xFF) << 8)));
        }
        cuda.close();
        cpu.close();
    }
}
