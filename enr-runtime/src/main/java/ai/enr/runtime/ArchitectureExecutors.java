package ai.enr.runtime;

import ai.enr.compute.ComputeBackend;
import ai.enr.compute.cuda.CudaBackend;
import ai.enr.inference.DeepSeekTransformer;
import ai.enr.inference.HybridTransformer;
import ai.enr.inference.ModelWeights;
import ai.enr.inference.NemotronHTransformer;
import ai.enr.inference.Qwen4Transformer;
import ai.enr.inference.Transformer;
import ai.enr.inference.TransformerConfig;
import ai.enr.inference.arch.ArchitectureAdapter;
import ai.enr.inference.arch.ArchitectureRegistry;
import ai.enr.inference.arch.DenseTransformerLayout;
import ai.enr.inference.arch.DenseTransformerSpec;
import ai.enr.loader.api.Architecture;

/**
 * Maps an architecture adapter's declared {@link ArchitectureAdapter.ExecutorKind}
 * to the single shared inference runtime implementation. Executor selection is
 * capability/adapter driven — never a silent cross-architecture fallback.
 */
final class ArchitectureExecutors {

    private ArchitectureExecutors() {
    }

    static Transformer create(Architecture arch, TransformerConfig config,
                              ModelWeights weights, ComputeBackend backend) {
        ArchitectureAdapter adapter = ArchitectureRegistry.withBuiltins().find(arch.family())
                .orElseThrow(() -> new IllegalStateException(
                        "No architecture adapter registered for family '" + arch.family()
                                + "' (supported: " + ArchitectureRegistry.withBuiltins().families() + ")"));
        return switch (adapter.executorKind()) {
            case QWEN4 -> new Qwen4Transformer(arch, config, weights, backend);
            case DEEPSEEK -> new DeepSeekTransformer(arch, config, weights, backend);
            case NEMOTRON_H -> new NemotronHTransformer(arch, config, weights, backend);
            case HYBRID -> {
                if (!HybridTransformer.supports(arch)) {
                    throw new IllegalStateException("Architecture '" + arch.family()
                            + "' (" + adapter.id() + ") requires the hybrid executor, but the model "
                            + "metadata is not hybrid-compatible");
                }
                yield new HybridTransformer(arch, config, weights, backend);
            }
            case STANDARD -> {
                DenseTransformerLayout layout = adapter.denseTransformerLayout();
                DenseTransformerSpec spec = adapter.denseTransformerSpec(arch);
                yield backend instanceof CudaBackend
                        ? new GpuTransformer(config, weights, backend, layout, spec)
                        : new Transformer(config, weights, backend, layout, spec);
            }
        };
    }
}
