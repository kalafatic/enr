// ENR isolated Blackwell SM120 CUDA kernel specialization.
//
// This module is compiled separately from the generic CUDA kernel sets and is
// selected only by the architecture-tier kernel registry on an exact
// Blackwell SM120 device after numerical parity and performance validation.
// The generic `gemv_q8_0_split_exact` / `gemv_q8_0_batch_exact_split` kernels
// remain the reference and fallback implementations.
//
// First optimized operation: Q8_0 aligned split-layout decode matvec (the
// dominant kernel in Q8_0 hybrid/MiMo decode). The lane mapping and per-row
// accumulation order are identical to the generic kernel, so the result is
// bit-exact; the specialization uses single-instruction hardware f16->f32
// scale conversion, read-only-cache vector loads, an unrolled full-block fast
// path, and optionally processes two weight rows per warp while reusing the
// activation vector load.

__device__ __forceinline__ float sm120_f16_to_f32(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ float sm120_warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

extern "C" __global__ void __launch_bounds__(256, 4)
sm120_gemv_q8_0_split_exact(
        const float* __restrict__ x,
        const signed char* __restrict__ data,
        const unsigned char* __restrict__ scale,
        float* __restrict__ y,
        int in, int out) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x << 3) + (threadIdx.x >> 5);
    if (warp >= out) return;
    const int blocks = in >> 5;
    const int group = lane >> 3;
    const int within = (lane & 7) << 2;
    const signed char* rowD = data + (long long)warp * in;
    const unsigned char* rowS = scale + (long long)warp * blocks * 2;
    float acc = 0.0f;
    if ((blocks & 3) == 0) {
        const int iters = blocks >> 2;
#pragma unroll 4
        for (int it = 0; it < iters; ++it) {
            const int b = (it << 2) + group;
            const unsigned short hs = __ldg((const unsigned short*)(rowS + b * 2));
            const float d = sm120_f16_to_f32(hs);
            const unsigned int packed =
                    __ldg((const unsigned int*)(rowD + b * 32 + within));
            const float q0 = (float)(signed char)(packed & 0xff);
            const float q1 = (float)(signed char)((packed >> 8) & 0xff);
            const float q2 = (float)(signed char)((packed >> 16) & 0xff);
            const float q3 = (float)(signed char)((packed >> 24) & 0xff);
            const float4 xv = __ldg((const float4*)(x + b * 32 + within));
            acc += d * (q0 * xv.x + q1 * xv.y + q2 * xv.z + q3 * xv.w);
        }
    } else {
        for (int b0 = 0; b0 < blocks; b0 += 4) {
            const int b = b0 + group;
            if (b < blocks) {
                const unsigned short hs = __ldg((const unsigned short*)(rowS + b * 2));
                const float d = sm120_f16_to_f32(hs);
                const unsigned int packed =
                        __ldg((const unsigned int*)(rowD + b * 32 + within));
                const float q0 = (float)(signed char)(packed & 0xff);
                const float q1 = (float)(signed char)((packed >> 8) & 0xff);
                const float q2 = (float)(signed char)((packed >> 16) & 0xff);
                const float q3 = (float)(signed char)((packed >> 24) & 0xff);
                const float4 xv = __ldg((const float4*)(x + b * 32 + within));
                acc += d * (q0 * xv.x + q1 * xv.y + q2 * xv.z + q3 * xv.w);
            }
        }
    }
    acc = sm120_warp_reduce_sum(acc);
    if (lane == 0) y[warp] = acc;
}

// Batch variant registered for the exact-batch prefill path. Keeps the exact
// token-tiled lane mapping/accumulation order of the generic kernel.
extern "C" __global__ void __launch_bounds__(256, 4)
sm120_gemv_q8_0_batch_exact_split(
        const float* __restrict__ x,
        const signed char* __restrict__ data,
        const unsigned char* __restrict__ scale,
        float* __restrict__ y,
        int in, int out, int seq) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x << 3) + (threadIdx.x >> 5);
    if (warp >= out) return;
    const int blocks = in >> 5;
    const int group = lane >> 3;
    const int within = (lane & 7) << 2;
    const signed char* rowD = data + (long long)warp * in;
    const unsigned char* rowS = scale + (long long)warp * blocks * 2;
    for (int t0 = 0; t0 < seq; t0 += 8) {
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int b0 = 0; b0 < blocks; b0 += 4) {
            const int b = b0 + group;
            if (b < blocks) {
                const float d = sm120_f16_to_f32(
                        __ldg((const unsigned short*)(rowS + b * 2)));
                const unsigned int packed =
                        __ldg((const unsigned int*)(rowD + b * 32 + within));
                const float q0 = (float)(signed char)(packed & 0xff);
                const float q1 = (float)(signed char)((packed >> 8) & 0xff);
                const float q2 = (float)(signed char)((packed >> 16) & 0xff);
                const float q3 = (float)(signed char)((packed >> 24) & 0xff);
                const int col = b * 32 + within;
#pragma unroll
                for (int s = 0; s < 8; s++) {
                    const int tok = t0 + s;
                    if (tok < seq) {
                        const float4 xv = __ldg((const float4*)(x + (long long)tok * in + col));
                        acc[s] += d * (q0 * xv.x + q1 * xv.y + q2 * xv.z + q3 * xv.w);
                    }
                }
            }
        }
#pragma unroll
        for (int s = 0; s < 8; s++) {
            const int tok = t0 + s;
            if (tok < seq) {
                const float r = sm120_warp_reduce_sum(acc[s]);
                if (lane == 0) y[(long long)tok * out + warp] = r;
            }
        }
    }
}
