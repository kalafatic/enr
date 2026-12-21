package ai.enr.compute.cuda;

/**
 * Four-level support report kept distinct so failures are never conflated:
 * hardware presence, driver/toolkit PTX compatibility, kernel eligibility for
 * the planned request, and runtime module/function readiness.
 */
public record GpuSupportStatus(
        boolean hardwareSupported,
        boolean toolkitSupported,
        boolean kernelSupported,
        boolean runtimeReady,
        String detail) {

    public GpuSupportStatus {
        detail = detail == null ? "" : detail;
    }

    public boolean fullyOperational() {
        return hardwareSupported && toolkitSupported && kernelSupported && runtimeReady;
    }
}
