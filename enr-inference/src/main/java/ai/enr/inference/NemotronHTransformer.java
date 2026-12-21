package ai.enr.inference;

import ai.enr.compute.ComputeBackend;
import ai.enr.compute.HybridKernels;
import ai.enr.core.tensor.FloatTensor;
import ai.enr.core.tensor.QuantizedWeight;
import ai.enr.inference.arch.DenseTransformerLayout;
import ai.enr.inference.arch.NemotronHAdapter;
import ai.enr.loader.api.Architecture;

import java.util.Arrays;
import java.util.Collections;
import java.util.Map;
import java.util.WeakHashMap;
import java.util.concurrent.locks.ReentrantLock;

/**
 * Shared hybrid executor for NVIDIA Nemotron-H ({@code nemotron_h} and
 * {@code nemotron_h_moe}): each layer is one of Mamba-2 selective SSM,
 * NoPE full attention, or ReLU² dense/MoE FFN, with a shared RMS pre-norm and
 * residual. Reuses {@link Mamba2} for the SSM mixer, the inherited
 * {@link Transformer} attention/MoE/projection paths, {@link MoeRouting} and
 * {@link MoeBlock}, and the shared KV cache/session lifecycle.
 */
public final class NemotronHTransformer extends Transformer {

    private final Architecture arch;
    private final ModelWeights modelWeights;
    private final ComputeBackend compute;
    private final int dModel;
    private final int heads;
    private final int keyDim;
    private final int valueDim;
    private final int trunk;
    private final float eps;
    private final boolean[] recurrent;
    private final boolean[] attention;
    private final boolean[] ffnLayer;
    private final int[] layerKvHeads;
    private final int[] layerFf;
    private final boolean anyRecurrent;
    private final boolean lastIsAttention;
    private final Mamba2.Config mamba;
    private final HybridKernels hybridKernels;

    private final Map<KVCache, State> sessions =
            Collections.synchronizedMap(new WeakHashMap<>());
    private final ReentrantLock lock = new ReentrantLock();

    private final class State {
        float[][] conv;
        float[][] ssm;

        State(int layers) {
            conv = new float[layers][];
            ssm = new float[layers][];
        }

        void reset() {
            for (int i = 0; i < conv.length; i++) {
                if (conv[i] != null) {
                    if (hybridKernels != null) hybridKernels.releaseResidentBuffer(conv[i]);
                    Arrays.fill(conv[i], 0f);
                }
                if (ssm[i] != null) {
                    if (hybridKernels != null) hybridKernels.releaseResidentBuffer(ssm[i]);
                    Arrays.fill(ssm[i], 0f);
                }
            }
        }

        float[] convState(int layer, int len) {
            if (conv[layer] == null) conv[layer] = new float[len];
            return conv[layer];
        }

        float[] ssmState(int layer, int len) {
            if (ssm[layer] == null) ssm[layer] = new float[len];
            return ssm[layer];
        }
    }

    public NemotronHTransformer(Architecture arch, TransformerConfig config,
                                ModelWeights weights, ComputeBackend backend) {
        super(config, weights, backend, DenseTransformerLayout.nemotronH(),
                new NemotronHAdapter().denseTransformerSpec(arch));
        this.arch = arch;
        this.modelWeights = weights;
        this.compute = backend;
        this.hybridKernels = (backend instanceof HybridKernels hk && hk.hybridCudaAvailable())
                ? hk : null;
        this.dModel = arch.dModel();
        this.heads = arch.numHeads();
        this.keyDim = arch.keyLength();
        this.valueDim = arch.valueLength();
        this.trunk = config.numBlocks();
        this.eps = arch.normEps();
        this.recurrent = new boolean[trunk];
        this.attention = new boolean[trunk];
        this.ffnLayer = new boolean[trunk];
        this.layerKvHeads = new int[trunk];
        this.layerFf = new int[trunk];
        boolean rec = false;
        for (int b = 0; b < trunk; b++) {
            int kv = arch.numKvHeadsForLayer(b);
            int ff = arch.feedForwardForLayer(b);
            layerKvHeads[b] = kv;
            layerFf[b] = ff;
            recurrent[b] = arch.isRecurrentLayer(b);
            attention[b] = !recurrent[b] && ff == 0 && kv > 0;
            ffnLayer[b] = !recurrent[b] && ff > 0;
            rec |= recurrent[b];
            if (!recurrent[b] && !attention[b] && !ffnLayer[b]) {
                throw new IllegalStateException("Unclassified Nemotron-H layer " + b
                        + " (kvHeads=" + kv + ", ff=" + ff + ")");
            }
        }
        this.anyRecurrent = rec;
        this.lastIsAttention = attention[trunk - 1];
        if (rec) {
            if (arch.ssmInnerSize() <= 0 || arch.ssmStateSize() <= 0 || arch.ssmTimeStepRank() <= 0
                    || arch.ssmGroupCount() <= 0 || arch.ssmConvKernel() <= 1) {
                throw new IllegalStateException("Nemotron-H metadata missing Mamba2 dimensions: "
                        + "inner=" + arch.ssmInnerSize() + " state=" + arch.ssmStateSize()
                        + " dt_rank=" + arch.ssmTimeStepRank() + " groups=" + arch.ssmGroupCount()
                        + " conv=" + arch.ssmConvKernel());
            }
            this.mamba = new Mamba2.Config(arch.ssmInnerSize(), arch.ssmStateSize(),
                    arch.ssmTimeStepRank(), arch.ssmGroupCount(), arch.ssmConvKernel(), eps);
            mamba.validate();
        } else {
            this.mamba = null;
        }
    }

    public static boolean supports(Architecture arch) {
        return ai.enr.inference.arch.ArchitectureRegistry.withBuiltins()
                .supportsExecutor(arch.family(),
                        ai.enr.inference.arch.ArchitectureAdapter.ExecutorKind.NEMOTRON_H);
    }

    @Override
    public float[] forward(int[] ids, KVCache kvCache) {
        return run(ids, kvCache, false);
    }

    @Override
    public float[] forwardHidden(int[] ids, KVCache kvCache) {
        return run(ids, kvCache, true);
    }

    private float[] run(int[] ids, KVCache kvCache, boolean hiddenOnly) {
        lock.lock();
        try {
            int seqLen = ids.length;
            int startPos = kvCache.size();
            int cacheKvHeads = kvCache.numKvHeads();
            State state;
            synchronized (sessions) {
                state = sessions.computeIfAbsent(kvCache, k -> new State(trunk));
            }
            if (startPos == 0) {
                state.reset();
            }
            float[] x = new float[seqLen * dModel];
            embedTokens(ids, x);
            for (int b = 0; b < trunk; b++) {
                float[] residual = x.clone();
                FloatTensor xn = applyNorm(FloatTensor.of(x, seqLen, dModel),
                        "blk." + b + ".attn_norm.weight", eps);
                float[] mixer;
                if (recurrent[b]) {
                    mixer = mamba2Layer(b, xn.data(), seqLen, state);
                } else if (attention[b]) {
                    mixer = attentionBlock(b, xn, seqLen, startPos, kvCache);
                } else {
                    mixer = denseOrMoeFfn(xn, b);
                }
                for (int i = 0; i < x.length; i++) {
                    x[i] = residual[i] + mixer[i];
                }
            }
            if (!lastIsAttention) {
                int kStride = cacheKvHeads * keyDim;
                int vStride = cacheKvHeads * valueDim;
                kvCache.append(trunk - 1, new float[seqLen * kStride],
                        new float[seqLen * vStride], seqLen);
            }
            FloatTensor xn = applyNorm(FloatTensor.of(x, seqLen, dModel),
                    layout().outputNorm(), eps);
            if (hiddenOnly) {
                return xn.data().clone();
            }
            return projectLogits(xn, seqLen, arch.vocabSize());
        } finally {
            lock.unlock();
        }
    }

    private float[] mamba2Layer(int b, float[] xn, int seqLen, State state) {
        String p = "blk." + b + ".";
        float[] proj = matmulWeight(FloatTensor.of(xn, seqLen, dModel), p + "ssm_in.weight").data();
        float[] convKernel = modelWeights.get(p + "ssm_conv1d.weight").data();
        FloatTensor convBiasT = modelWeights.getOptional(p + "ssm_conv1d.bias");
        float[] convBias = convBiasT == null ? null : convBiasT.data();
        float[] dtBias = modelWeights.get(p + "ssm_dt.bias").data();
        float[] a = modelWeights.get(p + "ssm_a").data();
        float[] d = modelWeights.get(p + "ssm_d").data();
        float[] normWeight = modelWeights.get(p + "ssm_norm.weight").data();
        float[] convState = state.convState(b, (mamba.dConv() - 1) * mamba.convDim());
        float[] ssmState = state.ssmState(b, mamba.dInner() * mamba.dState());
        float[] y = null;
        if (hybridKernels != null) {
            y = hybridKernels.mamba2Forward(proj, seqLen, mamba.dInner(), mamba.dState(),
                    mamba.nHead(), mamba.nGroup(), mamba.dConv(), convKernel, convBias,
                    dtBias, a, d, normWeight, convState, ssmState, eps);
        }
        if (y == null) {
            y = Mamba2.forward(mamba, proj, seqLen, convKernel, convBias, dtBias,
                    a, d, normWeight, convState, ssmState);
        }
        return matmulWeight(FloatTensor.of(y, seqLen, mamba.dInner()), p + "ssm_out.weight").data();
    }

    @Override
    public void releaseSession(KVCache kvCache) {
        State removed;
        synchronized (sessions) {
            removed = sessions.remove(kvCache);
        }
        releaseState(removed);
    }

    @Override
    public void releaseAllSessions() {
        java.util.List<State> removed;
        synchronized (sessions) {
            removed = new java.util.ArrayList<>(sessions.values());
            sessions.clear();
        }
        for (State st : removed) {
            releaseState(st);
        }
    }

    private void releaseState(State state) {
        if (state == null || hybridKernels == null) {
            return;
        }
        for (int i = 0; i < state.conv.length; i++) {
            if (state.conv[i] != null) hybridKernels.releaseResidentBuffer(state.conv[i]);
            if (state.ssm[i] != null) hybridKernels.releaseResidentBuffer(state.ssm[i]);
        }
    }
}
