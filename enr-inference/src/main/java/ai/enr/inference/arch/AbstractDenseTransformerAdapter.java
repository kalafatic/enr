package ai.enr.inference.arch;

import ai.enr.loader.api.Architecture;

/**
 * Shared base for architecture adapters that describe a dense transformer
 * execution contract ({@link DenseTransformerSpec}).
 *
 * <p>Concrete adapters implement only {@link #buildSpec(Architecture)} for the
 * genuine behavioral differences; the no-arg overload delegates with
 * {@code null}, so metadata-aware and static specs use one override point.
 * Adapters whose executor is not dense do not extend this class.</p>
 */
public abstract class AbstractDenseTransformerAdapter implements ArchitectureAdapter {

    @Override
    public DenseTransformerSpec denseTransformerSpec() {
        return buildSpec(null);
    }

    @Override
    public DenseTransformerSpec denseTransformerSpec(Architecture arch) {
        return buildSpec(arch);
    }

    /** Builds the behavioral contract; {@code arch} is {@code null} for static/default requests. */
    protected DenseTransformerSpec buildSpec(Architecture arch) {
        return DenseTransformerSpec.standard();
    }
}
