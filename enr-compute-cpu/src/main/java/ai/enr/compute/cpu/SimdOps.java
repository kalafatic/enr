package ai.enr.compute.cpu;

/**
 * Removed — the SIMD (jdk.incubator.vector) kernels were dropped because they
 * hard-required the incubator module at compile/fork time, which is not present
 * in every Java 25 runtime (e.g. the Eclipse JustJ/Temurin JRE) and broke the
 * build with {@code Module jdk.incubator.vector not found}. The scalar block-wise
 * GEMV in {@link CpuBackend} is the verified correctness reference and is what
 * production uses. This placeholder is retained so the source file can be cleaned
 * up by the next source-control operation.
 */
final class SimdOps {
    private SimdOps() {
    }
}
