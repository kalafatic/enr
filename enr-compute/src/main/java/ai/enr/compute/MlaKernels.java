package ai.enr.compute;

/** Optional compute-backend extension for DeepSeek Multi-head Latent Attention. */
public interface MlaKernels {

    /** True when accelerated MLA decode is available on this backend. */
    boolean mlaCudaAvailable();

    /**
     * Absorbed MLA decode for one token over {@code seq} cached positions.
     * Layouts match {@link ai.enr.inference.MlaAttention#decode}:
     * qNope [nHead][nopeDim], qPe [nHead][ropeDim], kvC [seq][kvLora],
     * kPe [seq][ropeDim], wkB [nHead][nopeDim][kvLora],
     * wvB [nHead][kvLora][vDim]; returns [nHead][vDim].
     */
    float[] mlaDecode(float[] qNope, float[] qPe, float[] kvC, float[] kPe,
                      float[] wkB, float[] wvB, int nHead, int nopeDim, int ropeDim,
                      int kvLora, int vDim, int seq, float scale);
}
