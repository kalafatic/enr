package ai.enr.compute.cuda;

import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.util.Optional;

/**
 * Minimal CUDA driver API bindings via the FFM API (JEP 454).
 * No toolkit required at runtime; the driver JIT-compiles the bundled PTX.
 */
public final class CudaDriver {

    public static final int CUDA_SUCCESS = 0;
    public static final int CUDA_ERROR_NOT_READY = 600;
    public static final int CU_CTX_SCHED_AUTO = 0;
    public static final int CU_MEMCPY_HOST_TO_DEVICE = 1;
    public static final int CU_MEMCPY_DEVICE_TO_HOST = 2;

    private static final Linker LINKER = Linker.nativeLinker();
    private static final Arena LIB_ARENA = Arena.ofShared();

    private static final SymbolLookup CUDA;
    private static final SymbolLookup FALLBACK;

    static {
        SymbolLookup cuda = null;
        SymbolLookup fallback = null;
        try {
            cuda = SymbolLookup.libraryLookup("libcuda.so.1", LIB_ARENA);
        } catch (IllegalArgumentException e) {
            try {
                cuda = SymbolLookup.libraryLookup("libcuda.so", LIB_ARENA);
            } catch (IllegalArgumentException e2) {
                fallback = SymbolLookup.libraryLookup(System.mapLibraryName("cuda"), LIB_ARENA);
            }
        }
        CUDA = cuda;
        FALLBACK = fallback;
    }

    public static boolean available() {
        return lookup("cuInit") != null;
    }

    private static Optional<MemorySegment> lookup(String name) {
        try {
            SymbolLookup lookup = CUDA != null ? CUDA : FALLBACK;
            return lookup.find(name);
        } catch (RuntimeException e) {
            return Optional.empty();
        }
    }

    private static MethodHandle handle(String name, FunctionDescriptor descriptor) {
        Optional<MemorySegment> found = lookup(name);
        if (found.isEmpty()) {
            throw new IllegalStateException("CUDA driver function not available: " + name);
        }
        return LINKER.downcallHandle(found.get(), descriptor);
    }

    private static final MethodHandle CU_INIT = handle("cuInit",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_INT));
    private static final MethodHandle CU_DRIVER_GET_VERSION = handle("cuDriverGetVersion",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
    private static final MethodHandle CU_DEVICE_GET_COUNT = handle("cuDeviceGetCount",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
    private static final MethodHandle CU_DEVICE_GET = handle("cuDeviceGet",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT));
    private static final MethodHandle CU_DEVICE_GET_ATTRIBUTE = handle("cuDeviceGetAttribute",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT));
    private static final MethodHandle CU_DEVICE_GET_NAME = handle("cuDeviceGetName",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT));
    private static final MethodHandle CU_DEVICE_TOTAL_MEM = handle("cuDeviceTotalMem_v2",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT));
    private static final MethodHandle CU_CTX_CREATE = handle("cuCtxCreate_v2",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT));
    private static final MethodHandle CU_CTX_DESTROY = handle("cuCtxDestroy_v2",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
    private static final MethodHandle CU_CTX_SET_CURRENT = handle("cuCtxSetCurrent",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
    private static final MethodHandle CU_CTX_GET_CURRENT = handle("cuCtxGetCurrent",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
    private static final MethodHandle CU_CTX_SYNCHRONIZE = handle("cuCtxSynchronize",
            FunctionDescriptor.of(ValueLayout.JAVA_INT));
    private static final MethodHandle CU_MEM_GET_INFO = handle("cuMemGetInfo_v2",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));
    private static final MethodHandle CU_MEM_ALLOC = handle("cuMemAlloc_v2",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG));
    private static final MethodHandle CU_MEM_FREE = handle("cuMemFree_v2",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
    private static final MethodHandle CU_MEMCPY_HTO_D = handle("cuMemcpyHtoD_v2",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG));
    private static final MethodHandle CU_MEMCPY_DTO_H = handle("cuMemcpyDtoH_v2",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG));
    private static final MethodHandle CU_MEMCPY_DTO_D = handle("cuMemcpyDtoD_v2",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG));
    private static final MethodHandle CU_MEM_HOST_ALLOC = handle("cuMemHostAlloc",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT));
    private static final MethodHandle CU_MEM_HOST_FREE = handle("cuMemFreeHost",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
    private static final MethodHandle CU_MODULE_LOAD_DATA = handle("cuModuleLoadData",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));
    private static final MethodHandle CU_MODULE_GET_FUNCTION = handle("cuModuleGetFunction",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS));
    private static final MethodHandle CU_LAUNCH_KERNEL = handle("cuLaunchKernel",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS));
    private static final MethodHandle CU_MODULE_UNLOAD = handle("cuModuleUnload",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
    private static final MethodHandle CU_EVENT_CREATE = handle("cuEventCreate",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT));
    private static final MethodHandle CU_EVENT_RECORD = handle("cuEventRecord",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));
    private static final MethodHandle CU_EVENT_ELAPSED_TIME = handle("cuEventElapsedTime",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS));
    private static final MethodHandle CU_EVENT_DESTROY = handle("cuEventDestroy_v2",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
    private static final MethodHandle CU_EVENT_QUERY = handle("cuEventQuery",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
    private static final MethodHandle CU_FUNC_GET_ATTRIBUTE = handle("cuFuncGetAttribute",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
    private static final MethodHandle CU_FUNC_SET_ATTRIBUTE = handle("cuFuncSetAttribute",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT));
    private static final MethodHandle CU_STREAM_CREATE = handle("cuStreamCreate",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT));
    private static final MethodHandle CU_STREAM_DESTROY = handle("cuStreamDestroy_v2",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
    private static final MethodHandle CU_STREAM_SYNCHRONIZE = handle("cuStreamSynchronize",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
    private static final MethodHandle CU_STREAM_BEGIN_CAPTURE = handle("cuStreamBeginCapture_v2",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT));
    private static final MethodHandle CU_STREAM_END_CAPTURE = handle("cuStreamEndCapture",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));
    private static final MethodHandle CU_GRAPH_INSTANTIATE = handle("cuGraphInstantiateWithFlags",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG));
    private static final MethodHandle CU_GRAPH_DESTROY = handle("cuGraphDestroy",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
    private static final MethodHandle CU_GRAPH_EXEC_DESTROY = handle("cuGraphExecDestroy",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
    private static final MethodHandle CU_GRAPH_LAUNCH = handle("cuGraphLaunch",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));
    private static final MethodHandle CU_MEMCPY_HTO_D_ASYNC = handle("cuMemcpyHtoDAsync_v2",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));

    /** CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES. */
    public static final int CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8;
    /** CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK. */
    public static final int CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 1;
    /** CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK. */
    public static final int CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK = 8;
    /** CU_DEVICE_ATTRIBUTE_WARP_SIZE. */
    public static final int CU_DEVICE_ATTRIBUTE_WARP_SIZE = 10;
    /** CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK. */
    public static final int CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK = 12;
    /** CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT. */
    public static final int CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16;
    /** CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE. */
    public static final int CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE = 38;
    /** CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR. */
    public static final int CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR = 39;
    /** CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT. */
    public static final int CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT = 40;
    /** CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR. */
    public static final int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75;
    /** CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR. */
    public static final int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76;
    /** CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR. */
    public static final int CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR = 81;
    /** CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR. */
    public static final int CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR = 82;
    /** CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN. */
    public static final int CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN = 97;
    /** CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR. */
    public static final int CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR = 106;
    /** CU_STREAM_NON_BLOCKING. */
    public static final int CU_STREAM_NON_BLOCKING = 1;
    /** CU_STREAM_CAPTURE_MODE_RELAXED. */
    public static final int CU_STREAM_CAPTURE_MODE_RELAXED = 2;

    private CudaDriver() {
    }

    public static int cuInit(int flags) throws Throwable {
        return (int) CU_INIT.invoke(flags);
    }

    public static int cuDriverGetVersion(Arena arena) throws Throwable {
        MemorySegment version = arena.allocate(ValueLayout.JAVA_INT);
        int rc = (int) CU_DRIVER_GET_VERSION.invoke(version);
        if (rc != CUDA_SUCCESS) {
            return 0;
        }
        return version.get(ValueLayout.JAVA_INT, 0);
    }

    public static int cuDeviceGetCount(Arena arena) throws Throwable {
        MemorySegment count = arena.allocate(ValueLayout.JAVA_INT);
        int rc = (int) CU_DEVICE_GET_COUNT.invoke(count);
        if (rc != CUDA_SUCCESS) {
            return 0;
        }
        return count.get(ValueLayout.JAVA_INT, 0);
    }

    public static int cuDeviceGet(Arena arena, int ordinal) throws Throwable {
        MemorySegment device = arena.allocate(ValueLayout.JAVA_INT);
        int rc = (int) CU_DEVICE_GET.invoke(device, ordinal);
        if (rc != CUDA_SUCCESS) {
            return -1;
        }
        return device.get(ValueLayout.JAVA_INT, 0);
    }

    public static String cuDeviceGetName(Arena arena, int device) throws Throwable {
        MemorySegment name = arena.allocate(256);
        int rc = (int) CU_DEVICE_GET_NAME.invoke(name, 256, device);
        if (rc != CUDA_SUCCESS) {
            return "unknown";
        }
        byte[] bytes = new byte[256];
        for (int i = 0; i < 256; i++) {
            byte b = name.get(ValueLayout.JAVA_BYTE, i);
            if (b == 0) {
                return new String(bytes, 0, i, java.nio.charset.StandardCharsets.UTF_8);
            }
            bytes[i] = b;
        }
        return new String(bytes, java.nio.charset.StandardCharsets.UTF_8);
    }

    public static long cuDeviceTotalMem(Arena arena, int device) throws Throwable {
        MemorySegment total = arena.allocate(ValueLayout.JAVA_LONG);
        int rc = (int) CU_DEVICE_TOTAL_MEM.invoke(total, device);
        if (rc != CUDA_SUCCESS) {
            return 0;
        }
        return total.get(ValueLayout.JAVA_LONG, 0);
    }

    /** Queries a CUdevice_attribute (e.g. SM count) for the given device. */
    public static int cuDeviceGetAttribute(Arena arena, int attribute, int device) throws Throwable {
        MemorySegment value = arena.allocate(ValueLayout.JAVA_INT);
        int rc = (int) CU_DEVICE_GET_ATTRIBUTE.invoke(value, attribute, device);
        if (rc != CUDA_SUCCESS) {
            throw new IllegalStateException("cuDeviceGetAttribute failed: " + rc);
        }
        return value.get(ValueLayout.JAVA_INT, 0);
    }

    /**
     * Creates a CUDA context on {@code device} and returns its native handle.
     * The previous implementation discarded the out-parameter, so the context
     * could never be destroyed and its device memory was leaked until process
     * exit (observed as ~220 MiB of VRAM retained after model unload).
     */
    public static long cuCtxCreate(Arena arena, int device) throws Throwable {
        MemorySegment ctx = arena.allocate(ValueLayout.ADDRESS);
        int rc = (int) CU_CTX_CREATE.invoke(ctx, CU_CTX_SCHED_AUTO, device);
        if (rc != CUDA_SUCCESS) {
            throw new IllegalStateException("cuCtxCreate failed: " + rc);
        }
        return ctx.get(ValueLayout.ADDRESS, 0).address();
    }

    public static int cuCtxDestroy(long ctx) throws Throwable {
        return (int) CU_CTX_DESTROY.invoke(MemorySegment.ofAddress(ctx));
    }

    /** Makes {@code ctx} current on the calling thread (needed before freeing). */
    public static int cuCtxSetCurrent(long ctx) throws Throwable {
        return (int) CU_CTX_SET_CURRENT.invoke(MemorySegment.ofAddress(ctx));
    }

    /** Returns the context currently bound to the calling OS thread, or 0 if none. */
    public static long cuCtxGetCurrent(Arena arena) throws Throwable {
        MemorySegment ctx = arena.allocate(ValueLayout.ADDRESS);
        int rc = (int) CU_CTX_GET_CURRENT.invoke(ctx);
        if (rc != CUDA_SUCCESS) {
            throw new IllegalStateException("cuCtxGetCurrent failed: " + rc);
        }
        return ctx.get(ValueLayout.ADDRESS, 0).address();
    }

    public static int cuCtxSynchronize() throws Throwable {
        return (int) CU_CTX_SYNCHRONIZE.invoke();
    }

    public static long[] cuMemGetInfo(Arena arena) throws Throwable {
        MemorySegment free = arena.allocate(ValueLayout.JAVA_LONG);
        MemorySegment total = arena.allocate(ValueLayout.JAVA_LONG);
        int rc = (int) CU_MEM_GET_INFO.invoke(free, total);
        if (rc != CUDA_SUCCESS) {
            return new long[]{0, 0};
        }
        return new long[]{free.get(ValueLayout.JAVA_LONG, 0), total.get(ValueLayout.JAVA_LONG, 0)};
    }

    public static long cuMemAlloc(Arena arena, long bytes) throws Throwable {
        MemorySegment ptr = arena.allocate(ValueLayout.ADDRESS);
        int rc = (int) CU_MEM_ALLOC.invoke(ptr, bytes);
        if (rc != CUDA_SUCCESS) {
            throw new IllegalStateException("cuMemAlloc failed: " + rc);
        }
        return ptr.get(ValueLayout.ADDRESS, 0).address();
    }

    public static int cuMemFree(long devicePtr) throws Throwable {
        MemorySegment ptr = MemorySegment.ofAddress(devicePtr);
        return (int) CU_MEM_FREE.invoke(ptr);
    }

    /** Allocates page-locked (pinned) host memory for fast H2D/D2H transfers. */
    public static long cuMemHostAlloc(long bytes) throws Throwable {
        try (Arena local = Arena.ofConfined()) {
            MemorySegment ptr = local.allocate(ValueLayout.ADDRESS);
            int rc = (int) CU_MEM_HOST_ALLOC.invoke(ptr, bytes, 0);
            if (rc != CUDA_SUCCESS) {
                throw new IllegalStateException("cuMemHostAlloc failed: " + rc);
            }
            return ptr.get(ValueLayout.ADDRESS, 0).address();
        }
    }

    public static int cuMemHostFree(long hostPtr) throws Throwable {
        if (hostPtr == 0L) return CUDA_SUCCESS;
        return (int) CU_MEM_HOST_FREE.invoke(MemorySegment.ofAddress(hostPtr));
    }

    public static int cuMemcpyHtoD(long devicePtr, MemorySegment host, long bytes) throws Throwable {
        MemorySegment d = MemorySegment.ofAddress(devicePtr);
        return (int) CU_MEMCPY_HTO_D.invoke(d, host, bytes);
    }

    public static int cuMemcpyDtoH(MemorySegment host, long devicePtr, long bytes) throws Throwable {
        MemorySegment d = MemorySegment.ofAddress(devicePtr);
        return (int) CU_MEMCPY_DTO_H.invoke(host, d, bytes);
    }

    public static int cuMemcpyDtoD(long dstDevicePtr, long srcDevicePtr, long bytes) throws Throwable {
        MemorySegment d = MemorySegment.ofAddress(dstDevicePtr);
        MemorySegment s = MemorySegment.ofAddress(srcDevicePtr);
        return (int) CU_MEMCPY_DTO_D.invoke(d, s, bytes);
    }

    public static long cuModuleLoadData(Arena arena, MemorySegment ptx) throws Throwable {
        MemorySegment module = arena.allocate(ValueLayout.ADDRESS);
        int rc = (int) CU_MODULE_LOAD_DATA.invoke(module, ptx);
        if (rc != CUDA_SUCCESS) {
            throw new IllegalStateException("cuModuleLoadData failed: " + rc);
        }
        return module.get(ValueLayout.ADDRESS, 0).address();
    }

    public static long cuModuleGetFunction(Arena arena, long module, String name) throws Throwable {
        MemorySegment function = arena.allocate(ValueLayout.ADDRESS);
        try (Arena local = Arena.ofConfined()) {
            MemorySegment nameSeg = local.allocateFrom(name);
            int rc = (int) CU_MODULE_GET_FUNCTION.invoke(function, MemorySegment.ofAddress(module), nameSeg);
            if (rc != CUDA_SUCCESS) {
                throw new IllegalStateException("cuModuleGetFunction(" + name + ") failed: " + rc);
            }
        }
        return function.get(ValueLayout.ADDRESS, 0).address();
    }

    public static int cuLaunchKernel(long function, int gridX, int gridY, int gridZ,
                                      int blockX, int blockY, int blockZ, int sharedMem,
                                      MemorySegment kernelParams) throws Throwable {
        return cuLaunchKernel(function, gridX, gridY, gridZ, blockX, blockY, blockZ,
                sharedMem, 0L, kernelParams);
    }

    /** Launches a kernel on an explicit CUDA stream ({@code 0} = legacy default stream). */
    public static int cuLaunchKernel(long function, int gridX, int gridY, int gridZ,
                                      int blockX, int blockY, int blockZ, int sharedMem,
                                      long stream, MemorySegment kernelParams) throws Throwable {
        MemorySegment f = MemorySegment.ofAddress(function);
        MemorySegment streamSeg = stream == 0L ? MemorySegment.NULL : MemorySegment.ofAddress(stream);
        return (int) CU_LAUNCH_KERNEL.invoke(f, gridX, gridY, gridZ, blockX, blockY, blockZ,
                sharedMem, streamSeg, kernelParams, MemorySegment.NULL);
    }

    /** Creates a non-blocking CUDA stream. */
    public static long cuStreamCreate() throws Throwable {
        try (Arena local = Arena.ofConfined()) {
            MemorySegment out = local.allocate(ValueLayout.ADDRESS);
            int rc = (int) CU_STREAM_CREATE.invoke(out, CU_STREAM_NON_BLOCKING);
            if (rc != CUDA_SUCCESS) {
                throw new IllegalStateException("cuStreamCreate failed: " + rc);
            }
            return out.get(ValueLayout.ADDRESS, 0).address();
        }
    }

    public static int cuStreamDestroy(long stream) throws Throwable {
        return (int) CU_STREAM_DESTROY.invoke(MemorySegment.ofAddress(stream));
    }

    public static int cuStreamSynchronize(long stream) throws Throwable {
        return (int) CU_STREAM_SYNCHRONIZE.invoke(MemorySegment.ofAddress(stream));
    }

    public static int cuStreamBeginCapture(long stream) throws Throwable {
        return (int) CU_STREAM_BEGIN_CAPTURE.invoke(MemorySegment.ofAddress(stream),
                CU_STREAM_CAPTURE_MODE_RELAXED);
    }

    /** Ends capture and returns the captured graph handle. */
    public static long cuStreamEndCapture(long stream) throws Throwable {
        try (Arena local = Arena.ofConfined()) {
            MemorySegment out = local.allocate(ValueLayout.ADDRESS);
            int rc = (int) CU_STREAM_END_CAPTURE.invoke(MemorySegment.ofAddress(stream), out);
            if (rc != CUDA_SUCCESS) {
                throw new IllegalStateException("cuStreamEndCapture failed: " + rc);
            }
            return out.get(ValueLayout.ADDRESS, 0).address();
        }
    }

    /** Instantiates an executable graph from a captured graph. */
    public static long cuGraphInstantiate(long graph) throws Throwable {
        try (Arena local = Arena.ofConfined()) {
            MemorySegment out = local.allocate(ValueLayout.ADDRESS);
            int rc = (int) CU_GRAPH_INSTANTIATE.invoke(out, MemorySegment.ofAddress(graph), 0L);
            if (rc != CUDA_SUCCESS) {
                throw new IllegalStateException("cuGraphInstantiateWithFlags failed: " + rc);
            }
            return out.get(ValueLayout.ADDRESS, 0).address();
        }
    }

    public static int cuGraphDestroy(long graph) throws Throwable {
        return (int) CU_GRAPH_DESTROY.invoke(MemorySegment.ofAddress(graph));
    }

    public static int cuGraphExecDestroy(long graphExec) throws Throwable {
        return (int) CU_GRAPH_EXEC_DESTROY.invoke(MemorySegment.ofAddress(graphExec));
    }

    public static int cuGraphLaunch(long graphExec, long stream) throws Throwable {
        return (int) CU_GRAPH_LAUNCH.invoke(MemorySegment.ofAddress(graphExec),
                stream == 0L ? MemorySegment.NULL : MemorySegment.ofAddress(stream));
    }

    public static int cuMemcpyHtoDAsync(long devicePtr, MemorySegment host, long bytes, long stream) throws Throwable {
        return (int) CU_MEMCPY_HTO_D_ASYNC.invoke(MemorySegment.ofAddress(devicePtr), host, bytes,
                stream == 0L ? MemorySegment.NULL : MemorySegment.ofAddress(stream));
    }

    public static long cuEventCreate() throws Throwable {
        try (Arena local = Arena.ofConfined()) {
            MemorySegment ev = local.allocate(ValueLayout.ADDRESS);
            int rc = (int) CU_EVENT_CREATE.invoke(ev, 0);
            if (rc != CUDA_SUCCESS) {
                throw new IllegalStateException("cuEventCreate failed: " + rc);
            }
            return ev.get(ValueLayout.ADDRESS, 0).address();
        }
    }

    public static int cuEventRecord(long event, long stream) throws Throwable {
        return (int) CU_EVENT_RECORD.invoke(MemorySegment.ofAddress(event),
                stream == 0L ? MemorySegment.NULL : MemorySegment.ofAddress(stream));
    }

    public static int cuEventQuery(long event) throws Throwable {
        return (int) CU_EVENT_QUERY.invoke(MemorySegment.ofAddress(event));
    }

    public static float cuEventElapsedTime(long start, long end) throws Throwable {
        try (Arena local = Arena.ofConfined()) {
            MemorySegment ms = local.allocate(ValueLayout.JAVA_FLOAT);
            int rc = (int) CU_EVENT_ELAPSED_TIME.invoke(ms, MemorySegment.ofAddress(start),
                    MemorySegment.ofAddress(end));
            if (rc != CUDA_SUCCESS) {
                throw new IllegalStateException("cuEventElapsedTime failed: " + rc);
            }
            return ms.get(ValueLayout.JAVA_FLOAT, 0);
        }
    }

    public static int cuEventDestroy(long event) throws Throwable {
        return (int) CU_EVENT_DESTROY.invoke(MemorySegment.ofAddress(event));
    }

    /** Queries a CUfunction attribute (0=max threads, 1=shared, 2=local, 4=registers). */
    public static int cuFuncGetAttribute(int attribute, long function) throws Throwable {
        try (Arena local = Arena.ofConfined()) {
            MemorySegment out = local.allocate(ValueLayout.JAVA_INT);
            int rc = (int) CU_FUNC_GET_ATTRIBUTE.invoke(out, attribute,
                    MemorySegment.ofAddress(function));
            if (rc != CUDA_SUCCESS) {
                throw new IllegalStateException("cuFuncGetAttribute failed: " + rc);
            }
            return out.get(ValueLayout.JAVA_INT, 0);
        }
    }

    /** Sets a CUfunction attribute (e.g. max dynamic shared memory > 48 KiB). */
    public static int cuFuncSetAttribute(int attribute, long function, int value) throws Throwable {
        return (int) CU_FUNC_SET_ATTRIBUTE.invoke(MemorySegment.ofAddress(function), attribute, value);
    }

    public static int cuModuleUnload(long module) throws Throwable {
        return (int) CU_MODULE_UNLOAD.invoke(MemorySegment.ofAddress(module));
    }
}