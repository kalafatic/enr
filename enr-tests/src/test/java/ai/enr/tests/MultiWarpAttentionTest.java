package ai.enr.tests;

import ai.enr.compute.cuda.CudaBackend;
import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Numerical and determinism verification of the multi-warp FP16-MMA prefill
 * attention kernel (D=128, causal, GQA/MHA) against an independent FP32 CPU
 * reference and against the retained one-warp MMA kernel.
 *
 * <p>Tolerances: both kernels use FP16 MMA operands with FP32 accumulation
 * (matching llama.cpp's Flash Attention MMA precision), so the comparison to
 * the FP32 CPU reference uses relRMS &lt; 5e-3 and maxAbs &lt; 0.2 (observed
 * ~3.6e-4 relRMS and ~1e-3 maxAbs for unit-variance inputs); the selected
 * multi-warp kernel (8 warps, key tile 32) must be bit-identical to the
 * existing one-warp kernel (same per-warp arithmetic and key-tile order),
 * preventing a hidden numerical regression without loosening existing tests.</p>
 */
class MultiWarpAttentionTest {
    private static final int D = 128;
    private static final int WARPS = 8;
    private static final int KTILE = 32;

    @Test
    void multiWarpAttentionMatchesCpuReferenceAcrossLengths() {
        CudaBackend cuda = new CudaBackend();
        org.junit.jupiter.api.Assumptions.assumeTrue(cuda.deviceInfo().available(), "no CUDA");
        cuda.ensureFusedReady();
        try {
            assertTrue(cuda.supportsMultiWarpAttention(128, 24, 8));
            assertTrue(cuda.supportsMultiWarpAttention(128, 4, 4));
            assertFalse(cuda.supportsMultiWarpAttention(64, 4, 2));
            assertFalse(cuda.supportsMultiWarpAttention(128, 3, 2));
            assertFalse(cuda.supportsMultiWarpAttention(128, 0, 1));

            int[][] cases = {
                    // seq, heads, kvHeads
                    {128, 2, 1},
                    {512, 2, 1},
                    {1024, 2, 1},
                    {4096, 1, 1},
                    {8192, 1, 1},
            };
            Random rnd = new Random(20261218);
            for (int[] cs : cases) {
                int seq = cs[0], heads = cs[1], kvHeads = cs[2];
                verifyCase(cuda, rnd, seq, heads, kvHeads, 0, 1.0f, true);
            }
        } finally {
            cuda.close();
        }
    }

    @Test
    void multiWarpAttentionBoundaryAndDistributionCases() {
        CudaBackend cuda = new CudaBackend();
        org.junit.jupiter.api.Assumptions.assumeTrue(cuda.deviceInfo().available(), "no CUDA");
        cuda.ensureFusedReady();
        try {
            Random rnd = new Random(99991);
            // Partial query/key tiles, causal boundaries, prefix KV (pos0 > 0),
            // GQA and MHA head ratios, small and large attention scores.
            verifyCase(cuda, rnd, 1, 4, 2, 0, 1.0f, true);
            verifyCase(cuda, rnd, 37, 4, 2, 0, 0.05f, true);
            verifyCase(cuda, rnd, 130, 4, 2, 17, 8.0f, true);
            verifyCase(cuda, rnd, 257, 4, 4, 0, 1.0f, true);
            verifyCase(cuda, rnd, 129, 4, 2, 31, 1.0f, true);
        } finally {
            cuda.close();
        }
    }

    @Test
    void alternativeKeyTileVariantsMatchCpuReference() {
        CudaBackend cuda = new CudaBackend();
        org.junit.jupiter.api.Assumptions.assumeTrue(cuda.deviceInfo().available(), "no CUDA");
        cuda.ensureFusedReady();
        try {
            Random rnd = new Random(5150);
            int seq = 130, heads = 2, kvHeads = 1, pos0 = 17;
            int total = pos0 + seq, capacity = total + 16;
            float scale = 1.0f / (float) Math.sqrt(D);
            float[] q = rand(rnd, seq * heads * D, 1.0f);
            float[] kAll = rand(rnd, total * kvHeads * D, 1.0f);
            float[] vAll = rand(rnd, total * kvHeads * D, 1.0f);
            long ck = cuda.allocateDevice((long) kvHeads * capacity * D * 4L);
            long cv = cuda.allocateDevice((long) kvHeads * capacity * D * 4L);
            long dq = cuda.uploadRawFloats(q);
            long dy = cuda.allocateDevice((long) seq * heads * D * 4L);
            long dk = cuda.uploadRawFloats(kAll);
            long dv = cuda.uploadRawFloats(vAll);
            try {
                cuda.launchRaw(cuda.fnKvAppendBatch(), new long[]{ck, cv, dk, dv},
                        new int[]{kvHeads * D, D, capacity, 0, total},
                        (total * kvHeads * D + 255) / 256, 1, 256, 1, 0);
                cuda.syncDevice();
                float[] ref = cpuRef(q, kAll, vAll, seq, heads, kvHeads, total, pos0, scale);
                for (int ktile : new int[]{16, 64}) {
                    float[] out = launch(cuda, false, ktile, dq, ck, cv, dy,
                            seq, heads, kvHeads, capacity, pos0, scale);
                    Metrics m = metrics(ref, out, seq, heads);
                    assertTrue(m.finite == seq * heads * D, "ktile=" + ktile + " non-finite");
                    assertTrue(m.relRms < 5e-3, "ktile=" + ktile + " relRMS=" + m.relRms);
                    assertTrue(m.maxAbs < 0.2, "ktile=" + ktile + " maxAbs=" + m.maxAbs);
                    assertTrue(m.argmax >= (int) Math.ceil(seq * heads * 0.99),
                            "ktile=" + ktile + " argmax=" + m.argmax);
                    float[] out2 = launch(cuda, false, ktile, dq, ck, cv, dy,
                            seq, heads, kvHeads, capacity, pos0, scale);
                    assertArrayEquals(out, out2, 0.0f, "ktile=" + ktile + " non-deterministic");
                }
            } finally {
                cuda.freeDevicePtr(ck, (long) kvHeads * capacity * D * 4L);
                cuda.freeDevicePtr(cv, (long) kvHeads * capacity * D * 4L);
                cuda.freeDevicePtr(dq, (long) q.length * 4L);
                cuda.freeDevicePtr(dy, (long) seq * heads * D * 4L);
                cuda.freeDevicePtr(dk, (long) kAll.length * 4L);
                cuda.freeDevicePtr(dv, (long) vAll.length * 4L);
            }
        } finally {
            cuda.close();
        }
    }

    private static void verifyCase(CudaBackend cuda, Random rnd, int seq, int heads, int kvHeads,
                                   int pos0, float inputScale, boolean checkOld) {
        int total = pos0 + seq;
        int capacity = total + 16;
        float scale = 1.0f / (float) Math.sqrt(D);
        float[] q = rand(rnd, seq * heads * D, inputScale);
        float[] kAll = rand(rnd, total * kvHeads * D, inputScale);
        float[] vAll = rand(rnd, total * kvHeads * D, 1.0f);
        long ck = cuda.allocateDevice((long) kvHeads * capacity * D * 4L);
        long cv = cuda.allocateDevice((long) kvHeads * capacity * D * 4L);
        long dq = cuda.uploadRawFloats(q);
        long dy = cuda.allocateDevice((long) seq * heads * D * 4L);
        long dk = cuda.uploadRawFloats(kAll);
        long dv = cuda.uploadRawFloats(vAll);
        try {
            cuda.launchRaw(cuda.fnKvAppendBatch(), new long[]{ck, cv, dk, dv},
                    new int[]{kvHeads * D, D, capacity, 0, total},
                    (total * kvHeads * D + 255) / 256, 1, 256, 1, 0);
            cuda.syncDevice();
            float[] ref = cpuRef(q, kAll, vAll, seq, heads, kvHeads, total, pos0, scale);
            float[] old = launch(cuda, true, 32, dq, ck, cv, dy, seq, heads, kvHeads, capacity, pos0, scale);
            float[] mw = launch(cuda, false, KTILE, dq, ck, cv, dy, seq, heads, kvHeads, capacity, pos0, scale);
            String tag = "seq=" + seq + " heads=" + heads + " kvHeads=" + kvHeads + " pos0=" + pos0;

            Metrics mCpu = metrics(ref, mw, seq, heads);
            assertTrue(mCpu.finite == seq * heads * D, tag + " non-finite output");
            assertTrue(mCpu.relRms < 5e-3, tag + " multi-warp vs CPU relRMS=" + mCpu.relRms);
            assertTrue(mCpu.maxAbs < 0.2, tag + " multi-warp vs CPU maxAbs=" + mCpu.maxAbs);
            assertTrue(mCpu.argmax >= (int) Math.ceil(seq * heads * 0.99),
                    tag + " multi-warp vs CPU argmax=" + mCpu.argmax + "/" + (seq * heads));

            if (checkOld) {
                // Selected configuration (8 warps, key tile 32) must reproduce the
                // verified one-warp kernel bit-for-bit.
                assertArrayEquals(old, mw, 0.0f, tag + " multi-warp differs from one-warp");

                Metrics oldCpu = metrics(ref, old, seq, heads);
                assertTrue(oldCpu.relRms < 5e-3, tag + " one-warp vs CPU relRMS=" + oldCpu.relRms);
                assertTrue(oldCpu.maxAbs < 0.2, tag + " one-warp vs CPU maxAbs=" + oldCpu.maxAbs);
            }

            // Deterministic execution for the selected configuration.
            float[] mw2 = launch(cuda, false, KTILE, dq, ck, cv, dy, seq, heads, kvHeads, capacity, pos0, scale);
            assertArrayEquals(mw, mw2, 0.0f, tag + " non-deterministic multi-warp attention");
        } finally {
            cuda.freeDevicePtr(ck, (long) kvHeads * capacity * D * 4L);
            cuda.freeDevicePtr(cv, (long) kvHeads * capacity * D * 4L);
            cuda.freeDevicePtr(dq, (long) q.length * 4L);
            cuda.freeDevicePtr(dy, (long) seq * heads * D * 4L);
            cuda.freeDevicePtr(dk, (long) kAll.length * 4L);
            cuda.freeDevicePtr(dv, (long) vAll.length * 4L);
        }
    }

    private static float[] launch(CudaBackend cuda, boolean old, int ktile, long q, long ck, long cv, long out,
                                  int seq, int heads, int kvHeads, int capacity, int pos0, float scale) {
        if (old) {
            cuda.launchRaw(cuda.fnAttentionPrefillMma(), new long[]{q, ck, cv, out},
                    new int[]{seq, heads, kvHeads, D, capacity, pos0, Float.floatToIntBits(scale)},
                    (seq + 15) / 16, heads, 32, 1, 0);
        } else {
            long fn = ktile == 16 ? cuda.fnAttentionPrefillMmaMw16()
                    : ktile == 64 ? cuda.fnAttentionPrefillMmaMw64()
                    : cuda.fnAttentionPrefillMmaMw();
            int group = heads / kvHeads;
            int maxWarps = cuda.maxWarpsForMultiWarpAttention(ktile, false);
            int shared = cuda.maxMultiWarpAttentionSharedBytes();
            int byShared = 1;
            for (int w = 1; w <= 32; w++) {
                if (cuda.multiWarpAttentionSharedBytes(w, ktile) <= shared) byShared = w;
                else break;
            }
            maxWarps = Math.min(maxWarps, byShared);
            int warpsPerHead = group <= 1 ? Math.min(WARPS, maxWarps)
                    : Math.max(1, Math.min(8, maxWarps / group));
            int totalWarps = warpsPerHead * group;
            int qt = 16 * warpsPerHead;
            cuda.launchRaw(fn, new long[]{q, ck, cv, out},
                    new int[]{seq, heads, kvHeads, D, capacity, pos0, Float.floatToIntBits(scale)},
                    (seq + qt - 1) / qt, kvHeads, totalWarps * 32, 1,
                    cuda.multiWarpAttentionSharedBytes(totalWarps, ktile));
        }
        cuda.syncDevice();
        return cuda.downloadFloats(out, seq * heads * D);
    }

    private static float[] cpuRef(float[] q, float[] kAll, float[] vAll, int seq, int heads, int kvHeads,
                                  int total, int pos0, float scale) {
        float[] out = new float[seq * heads * D];
        int group = heads / kvHeads;
        for (int h = 0; h < heads; h++) {
            int kh = h / group;
            for (int r = 0; r < seq; r++) {
                int qpos = pos0 + r;
                int qoff = (r * heads + h) * D;
                int nkeys = qpos + 1;
                float[] sc = new float[nkeys];
                float mx = -Float.MAX_VALUE;
                for (int c = 0; c < nkeys; c++) {
                    int koff = (c * kvHeads + kh) * D;
                    double dot = 0;
                    for (int d = 0; d < D; d++) dot += (double) q[qoff + d] * kAll[koff + d];
                    float s = (float) (dot * scale);
                    sc[c] = s;
                    if (s > mx) mx = s;
                }
                double sum = 0;
                for (int c = 0; c < nkeys; c++) {
                    double e = Math.exp(sc[c] - mx);
                    sc[c] = (float) e;
                    sum += e;
                }
                int ooff = (r * heads + h) * D;
                float inv = (float) (1.0 / sum);
                for (int c = 0; c < nkeys; c++) {
                    float p = sc[c] * inv;
                    int voff = (c * kvHeads + kh) * D;
                    for (int d = 0; d < D; d++) out[ooff + d] += p * vAll[voff + d];
                }
            }
        }
        return out;
    }

    private static final class Metrics {
        double maxAbs;
        double relRms;
        int argmax;
        int finite;
    }

    private static Metrics metrics(float[] ref, float[] got, int seq, int heads) {
        Metrics m = new Metrics();
        double sq = 0, refSq = 0;
        for (int r = 0; r < seq; r++) {
            for (int h = 0; h < heads; h++) {
                int base = (r * heads + h) * D;
                int bR = base, bG = base;
                for (int d = 0; d < D; d++) {
                    int i = base + d;
                    double diff = Math.abs((double) ref[i] - got[i]);
                    m.maxAbs = Math.max(m.maxAbs, diff);
                    sq += diff * diff;
                    refSq += (double) ref[i] * ref[i];
                    if (Float.isFinite(got[i])) m.finite++;
                    if (ref[i] > ref[bR]) bR = i;
                    if (got[i] > got[bG]) bG = i;
                }
                if (bR == bG) m.argmax++;
            }
        }
        double rms = Math.sqrt(sq / Math.max(ref.length, 1));
        double refRms = Math.sqrt(refSq / Math.max(ref.length, 1));
        m.relRms = rms / Math.max(refRms, 1e-30);
        return m;
    }

    private static float[] rand(Random rnd, int n, float scale) {
        float[] a = new float[n];
        for (int i = 0; i < n; i++) a[i] = (float) (rnd.nextGaussian() * scale);
        return a;
    }
}
