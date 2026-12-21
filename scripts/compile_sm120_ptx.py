#!/usr/bin/env python3
"""Compiles enr-compute-cuda/src/main/cuda/sm120_kernels.cu to PTX via NVRTC.

Build-time / development tooling only (never a runtime dependency). Mirrors
scripts/compile_prefill_ptx.py and keeps the SM120 specialization in its own
resource so it can be loaded/selected independently from the generic kernels.

Usage: python3 scripts/compile_sm120_ptx.py [--arch sm_120]
"""
import ctypes, glob, os, sys

ARCH = "sm_120"

def find_nvrtc_dir():
    for pat in [
        os.path.expanduser("~/.local/lib/python*/site-packages/nvidia/cuda_nvrtc/lib"),
        "/usr/local/cuda*/lib64",
        "/usr/lib/x86_64-linux-gnu",
    ]:
        for h in glob.glob(pat):
            if os.path.exists(os.path.join(h, "libnvrtc.so")) or \
               os.path.exists(os.path.join(h, "libnvrtc.so.12")):
                return h
    return None

def main():
    arch = ARCH
    for a in sys.argv[1:]:
        if a.startswith("--arch"):
            arch = a.split("=")[1] if "=" in a else "sm_120"
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src_path = os.path.join(repo, "enr-compute-cuda/src/main/cuda/sm120_kernels.cu")
    out_path = os.path.join(repo,
        "enr-compute-cuda/src/main/resources/ai/enr/compute/cuda/enr_sm120_kernels.ptx")
    src = open(src_path, "rb").read()

    d = find_nvrtc_dir()
    if d is None:
        print("ERROR: libnvrtc not found", file=sys.stderr); sys.exit(2)
    os.environ["LD_LIBRARY_PATH"] = d + ":" + os.environ.get("LD_LIBRARY_PATH", "")
    lib = ctypes.CDLL(os.path.join(d, "libnvrtc.so.12"))
    lib.nvrtcCreateProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p,
                                       ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.nvrtcCreateProgram.restype = ctypes.c_int
    lib.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    lib.nvrtcCompileProgram.restype = ctypes.c_int
    lib.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    lib.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    lib.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]

    prog = ctypes.c_void_p()
    rc = lib.nvrtcCreateProgram(ctypes.byref(prog), src, b"sm120_kernels.cu", 0, None, None)
    if rc != 0:
        print("nvrtcCreateProgram rc", rc, file=sys.stderr); sys.exit(1)
    opts = (ctypes.c_char_p * 2)(b"--gpu-architecture=" + arch.encode(), b"--std=c++17")
    rc = lib.nvrtcCompileProgram(prog, 2, opts)
    if rc != 0:
        sz = ctypes.c_size_t(0)
        lib.nvrtcGetProgramLogSize(prog, ctypes.byref(sz))
        buf = ctypes.create_string_buffer(sz.value)
        lib.nvrtcGetProgramLog(prog, buf)
        print("compile failed rc", rc, "\n", buf.value.decode()[:4000], file=sys.stderr)
        sys.exit(1)
    sz = ctypes.c_size_t(0)
    lib.nvrtcGetPTXSize(prog, ctypes.byref(sz))
    buf = ctypes.create_string_buffer(sz.value)
    lib.nvrtcGetPTX(prog, buf)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(buf.raw[:sz.value])
    print(f"wrote {out_path} ({sz.value} bytes, arch {arch})")

if __name__ == "__main__":
    main()
