// ENR fused/optimized inference kernels: warp-parallel Q4_K/Q6_K GEMV,
// token-tiled quantized prefill kernels, batch embedding/RoPE/KV append and
// tiled causal prefill attention.
// Compiled to PTX at build time with NVRTC (see scripts/compile_prefill_ptx.py).

// Branchless fp16 -> fp32, ported from llama.cpp ggml-impl.h
// (ggml_compute_fp16_to_fp32; MIT License, Copyright (c) 2023-2026 The ggml
// authors). Bit-identical to the previous branchy conversion for all finite and
// infinite inputs; NaN inputs become quiet NaN.
__device__ __forceinline__ float f16_to_f32(unsigned short h) {
    const unsigned int w = ((unsigned int) h) << 16;
    const unsigned int sign = w & 0x80000000u;
    const unsigned int two_w = w + w;
    const unsigned int exp_offset = 0xE0u << 23;
    const float exp_scale = __uint_as_float(15u << 23); // 2^-112
    const float normalized_value =
            __uint_as_float((two_w >> 4) + exp_offset) * exp_scale;
    const unsigned int magic_mask = 126u << 23;
    const float denormalized_value =
            __uint_as_float((two_w >> 17) | magic_mask) - 0.5f;
    const unsigned int denormalized_cutoff = 1u << 27;
    const unsigned int result = sign |
            (two_w < denormalized_cutoff ? __float_as_uint(denormalized_value)
                                         : __float_as_uint(normalized_value));
    return __uint_as_float(result);
}

// Hardware fp16 -> fp32 conversion (single cvt.f32.f16 instruction), used in
// the bandwidth/latency-critical decode attention inner loop where the branchy
// bit-manipulation f16_to_f32 above costs noticeable instruction issue.
__device__ __forceinline__ float f16_to_f32_hw(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ unsigned short load_u16(const unsigned char* p) {
    return *(const unsigned short*)p;
}

__device__ __forceinline__ float load_f16(const unsigned char* p) {
    return f16_to_f32(load_u16(p));
}

__device__ __forceinline__ unsigned short f32_to_f16(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

// Matches GgufQuant.scaleMinK4(j, raw, sBase) for j in [0,8).
__device__ __forceinline__ int scale_min_k4(int j, const unsigned char* s) {
    int d;
    int m;
    if (j < 4) {
        d = s[j] & 63;
        m = s[j + 4] & 63;
    } else {
        int qj4 = s[j + 4] & 0xFF;
        d = (qj4 & 0xF) | (((s[j - 4] & 0xFF) >> 6) << 4);
        m = (qj4 >> 4) | (((s[j] & 0xFF) >> 6) << 4);
    }
    return (m << 8) | d;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_sum_all(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max_all(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

// Fast exponential via SFU ex2.approx (relative error ~2^-22; attention softmax only).
__device__ __forceinline__ float fast_exp(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x * 1.4426950408889634f));
    return y;
}

__device__ __forceinline__ float dot_q4k_row_partial(const float* __restrict__ x,
        const unsigned char* __restrict__ row, int blocks, int lane) {
    float acc = 0.0f;
    const int chunk = lane >> 3;              // 0..3 (64-element chunk per scale pair)
    const int within = (lane & 7) << 2;       // 0,4,..,28 byte offset inside the chunk
    const int elemLow = chunk * 64 + within;  // 4 contiguous low-nibble elements
    const int elemHigh = elemLow + 32;        // matching 4 high-nibble elements
    const int scLowIdx = chunk * 2;
    const int scHighIdx = chunk * 2 + 1;
    for (int b = 0; b < blocks; b++) {
        const unsigned char* blk = row + (long long)b * 144;
        float d = load_f16(blk);
        float dmin = load_f16(blk + 2);
        const unsigned char* sc = blk + 4;
        const unsigned char* qs = blk + 16;
        const float* xb = x + b * 256;
        int smL = scale_min_k4(scLowIdx, sc);
        int smH = scale_min_k4(scHighIdx, sc);
        unsigned int qw = *(const unsigned int*)(qs + (lane << 2));
        float4 xl = *(const float4*)(xb + elemLow);
        float4 xh = *(const float4*)(xb + elemHigh);
        float sL = d * (float)(smL & 0xFF);
        float mL = dmin * (float)((smL >> 8) & 0xFF);
        float sH = d * (float)(smH & 0xFF);
        float mH = dmin * (float)((smH >> 8) & 0xFF);
        int b0 = qw & 0xFF, b1 = (qw >> 8) & 0xFF, b2 = (qw >> 16) & 0xFF, b3 = (qw >> 24) & 0xFF;
        acc += (sL * (float)(b0 & 0xF) - mL) * xl.x
                + (sL * (float)(b1 & 0xF) - mL) * xl.y
                + (sL * (float)(b2 & 0xF) - mL) * xl.z
                + (sL * (float)(b3 & 0xF) - mL) * xl.w
                + (sH * (float)(b0 >> 4) - mH) * xh.x
                + (sH * (float)(b1 >> 4) - mH) * xh.y
                + (sH * (float)(b2 >> 4) - mH) * xh.z
                + (sH * (float)(b3 >> 4) - mH) * xh.w;
    }
    return acc;
}

__device__ __forceinline__ float dot_q6k_row_partial(const float* __restrict__ x,
        const unsigned char* __restrict__ row, int blocks, int lane) {
    float acc = 0.0f;
    const int half = lane >> 4;             // lanes 0..15 -> half 0, 16..31 -> half 1
    const int laneLocal = lane & 15;
    const int l = laneLocal << 1;           // two adjacent l positions (4 elements per stream)
    for (int b = 0; b < blocks; b++) {
        const unsigned char* blk = row + (long long)b * 210;
        const unsigned char* ql = blk;
        const unsigned char* qh = blk + 128;
        const unsigned char* sc = blk + 192;
        float d = load_f16(blk + 208);
        const float* xb = x + b * 256;
        unsigned short qll2 = *(const unsigned short*)(ql + half * 64 + l);
        unsigned short qll32_2 = *(const unsigned short*)(ql + half * 64 + 32 + l);
        unsigned short qh2 = *(const unsigned short*)(qh + half * 32 + l);
        const float* xbase = xb + half * 128 + l;
        float2 x1 = *(const float2*)(xbase);
        float2 x2 = *(const float2*)(xbase + 32);
        float2 x3 = *(const float2*)(xbase + 64);
        float2 x4 = *(const float2*)(xbase + 96);
        int sci = half * 8 + (l >> 4);
        float s1 = (float)(signed char)sc[sci + 0] * d;
        float s2 = (float)(signed char)sc[sci + 2] * d;
        float s3 = (float)(signed char)sc[sci + 4] * d;
        float s4 = (float)(signed char)sc[sci + 6] * d;
        // Two adjacent values per byte/stream: byte 0 = l, byte 1 = l+1.
        int qa0 = qll2 & 0xFF, qa1 = qll2 >> 8;
        int qb0 = qll32_2 & 0xFF, qb1 = qll32_2 >> 8;
        int h0 = qh2 & 0xFF, h1 = qh2 >> 8;
        int q10 = ((qa0 & 0xF) | (((h0 >> 0) & 3) << 4)) - 32;
        int q11 = ((qa1 & 0xF) | (((h1 >> 0) & 3) << 4)) - 32;
        int q20 = ((qb0 & 0xF) | (((h0 >> 2) & 3) << 4)) - 32;
        int q21 = ((qb1 & 0xF) | (((h1 >> 2) & 3) << 4)) - 32;
        int q30 = ((qa0 >> 4) | (((h0 >> 4) & 3) << 4)) - 32;
        int q31 = ((qa1 >> 4) | (((h1 >> 4) & 3) << 4)) - 32;
        int q40 = ((qb0 >> 4) | (((h0 >> 6) & 3) << 4)) - 32;
        int q41 = ((qb1 >> 4) | (((h1 >> 6) & 3) << 4)) - 32;
        acc += s1 * ((float)q10 * x1.x + (float)q11 * x1.y)
                + s2 * ((float)q20 * x2.x + (float)q21 * x2.y)
                + s3 * ((float)q30 * x3.x + (float)q31 * x3.y)
                + s4 * ((float)q40 * x4.x + (float)q41 * x4.y);
    }
    return acc;
}

extern "C" __global__ void gemv_q4_k_warp(
        const float* __restrict__ x,
        const unsigned char* __restrict__ w,
        float* __restrict__ y,
        int in, int out) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x << 3) + (threadIdx.x >> 5);
    if (warp >= out) return;
    const int blocks = in >> 8;
    float acc = dot_q4k_row_partial(x, w + (long long)warp * blocks * 144, blocks, lane);
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[warp] = acc;
}

extern "C" __global__ void gemv_q6_k_warp(
        const float* __restrict__ x,
        const unsigned char* __restrict__ w,
        float* __restrict__ y,
        int in, int out) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x << 3) + (threadIdx.x >> 5);
    if (warp >= out) return;
    const int blocks = in >> 8;
    float acc = dot_q6k_row_partial(x, w + (long long)warp * blocks * 210, blocks, lane);
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[warp] = acc;
}

// ---------------------------------------------------------------- decoded batch GEMV
// Token-tiled quantized GEMV/GEMM: one block handles 8 output rows x TOK_TILE
// tokens, reusing the quantized weight bytes across the token tile. Shared x
// tile is staged once per 256-element superblock for all 8 warps.
#define TOK_TILE 16

extern "C" __global__ void gemv_q4_k_batch(
        const float* __restrict__ x,
        const unsigned char* __restrict__ w,
        float* __restrict__ y,
        int in, int out, int seq) {
    extern __shared__ float sx[];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row = (blockIdx.x << 3) + warp;
    const int t0 = blockIdx.y * TOK_TILE;
    float acc[TOK_TILE];
#pragma unroll
    for (int s = 0; s < TOK_TILE; s++) acc[s] = 0.0f;
    const int blocks = in >> 8;
    const unsigned char* rowW = (row < out) ? w + (long long)row * blocks * 144 : 0;
    for (int b = 0; b < blocks; b++) {
        // stage x tile [TOK_TILE][256] for this superblock
        for (int idx = tid; idx < TOK_TILE * 256; idx += blockDim.x) {
            int s = idx >> 8;
            int e = idx & 255;
            int tok = t0 + s;
            sx[idx] = (tok < seq) ? x[(long long)tok * in + b * 256 + e] : 0.0f;
        }
        __syncthreads();
        if (row < out) {
            const unsigned char* blk = rowW + (long long)b * 144;
            float d = load_f16(blk);
            float dmin = load_f16(blk + 2);
            const unsigned char* sc = blk + 4;
            const unsigned char* qs = blk + 16;
#pragma unroll
            for (int p = 0; p < 4; p++) {
                int sm0 = scale_min_k4(2 * p, sc);
                int sm1 = scale_min_k4(2 * p + 1, sc);
                int byte = qs[p * 32 + lane];
                float v0 = d * (float)(sm0 & 0xFF) * (float)(byte & 0xF)
                        - dmin * (float)((sm0 >> 8) & 0xFF);
                float v1 = d * (float)(sm1 & 0xFF) * (float)(byte >> 4)
                        - dmin * (float)((sm1 >> 8) & 0xFF);
                int e0 = (2 * p) * 32 + lane;
                int e1 = (2 * p + 1) * 32 + lane;
#pragma unroll
                for (int s = 0; s < TOK_TILE; s++) {
                    acc[s] += v0 * sx[(s << 8) + e0] + v1 * sx[(s << 8) + e1];
                }
            }
        }
        __syncthreads();
    }
    if (row < out) {
        for (int s = 0; s < TOK_TILE; s++) {
            float r = warp_reduce_sum(acc[s]);
            if (lane == 0) {
                int tok = t0 + s;
                if (tok < seq) y[(long long)tok * out + row] = r;
            }
        }
    }
}

extern "C" __global__ void gemv_q6_k_batch(
        const float* __restrict__ x,
        const unsigned char* __restrict__ w,
        float* __restrict__ y,
        int in, int out, int seq) {
    extern __shared__ float sx[];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row = (blockIdx.x << 3) + warp;
    const int t0 = blockIdx.y * TOK_TILE;
    float acc[TOK_TILE];
#pragma unroll
    for (int s = 0; s < TOK_TILE; s++) acc[s] = 0.0f;
    const int blocks = in >> 8;
    const unsigned char* rowW = (row < out) ? w + (long long)row * blocks * 210 : 0;
    for (int b = 0; b < blocks; b++) {
        for (int idx = tid; idx < TOK_TILE * 256; idx += blockDim.x) {
            int s = idx >> 8;
            int e = idx & 255;
            int tok = t0 + s;
            sx[idx] = (tok < seq) ? x[(long long)tok * in + b * 256 + e] : 0.0f;
        }
        __syncthreads();
        if (row < out) {
            const unsigned char* blk = rowW + (long long)b * 210;
            const unsigned char* ql = blk;
            const unsigned char* qh = blk + 128;
            const unsigned char* sc = blk + 192;
            float d = load_f16(blk + 208);
#pragma unroll
            for (int half = 0; half < 2; half++) {
                int qll = ql[half * 64 + lane];
                int qll32 = ql[half * 64 + lane + 32];
                int qb = qh[half * 32 + lane];
                int q1 = ((qll & 0xF) | (((qb >> 0) & 3) << 4)) - 32;
                int q2 = ((qll32 & 0xF) | (((qb >> 2) & 3) << 4)) - 32;
                int q3 = ((qll >> 4) | (((qb >> 4) & 3) << 4)) - 32;
                int q4 = ((qll32 >> 4) | (((qb >> 6) & 3) << 4)) - 32;
                int sci = half * 8 + (lane >> 4);
                float s1 = (float)(signed char)sc[sci + 0] * d;
                float s2 = (float)(signed char)sc[sci + 2] * d;
                float s3 = (float)(signed char)sc[sci + 4] * d;
                float s4 = (float)(signed char)sc[sci + 6] * d;
                float v1 = s1 * (float)q1;
                float v2 = s2 * (float)q2;
                float v3 = s3 * (float)q3;
                float v4 = s4 * (float)q4;
                int base = half * 128 + lane;
                int e0 = base;
                int e1 = base + 32;
                int e2 = base + 64;
                int e3 = base + 96;
#pragma unroll
                for (int s = 0; s < TOK_TILE; s++) {
                    acc[s] += v1 * sx[(s << 8) + e0] + v2 * sx[(s << 8) + e1]
                            + v3 * sx[(s << 8) + e2] + v4 * sx[(s << 8) + e3];
                }
            }
        }
        __syncthreads();
    }
    if (row < out) {
        for (int s = 0; s < TOK_TILE; s++) {
            float r = warp_reduce_sum(acc[s]);
            if (lane == 0) {
                int tok = t0 + s;
                if (tok < seq) y[(long long)tok * out + row] = r;
            }
        }
    }
}

// ---------------------------------------------------------------- embedding batch
extern "C" __global__ void embedding_batch_q4_k(
        const float* __restrict__ unused,
        const unsigned char* __restrict__ w,
        const int* __restrict__ tokens,
        float* __restrict__ out,
        int dModel, int seq) {
    (void)unused;
    int row = blockIdx.x;
    if (row >= seq) return;
    int tok = tokens[row];
    int blocks = dModel >> 8;
    const unsigned char* rowW = w + (long long)tok * blocks * 144;
    for (int d = threadIdx.x; d < dModel; d += blockDim.x) {
        int b = d >> 8;
        int rem = d & 255;
        int g = rem >> 5;
        int lane = rem & 31;
        const unsigned char* blk = rowW + (long long)b * 144;
        float dh = load_f16(blk);
        float dm = load_f16(blk + 2);
        int sm = scale_min_k4(g, blk + 4);
        int byte = blk[16 + (g >> 1) * 32 + lane];
        int qv = (g & 1) ? (byte >> 4) : (byte & 0xF);
        out[(long long)row * dModel + d] = dh * (float)(sm & 0xFF) * (float)qv
                - dm * (float)((sm >> 8) & 0xFF);
    }
}

extern "C" __global__ void embedding_batch_q6_k(
        const float* __restrict__ unused,
        const unsigned char* __restrict__ w,
        const int* __restrict__ tokens,
        float* __restrict__ out,
        int dModel, int seq) {
    (void)unused;
    int row = blockIdx.x;
    if (row >= seq) return;
    int tok = tokens[row];
    int blocks = dModel >> 8;
    const unsigned char* rowW = w + (long long)tok * blocks * 210;
    for (int d = threadIdx.x; d < dModel; d += blockDim.x) {
        int b = d >> 8;
        int rem = d & 255;
        int half = rem >> 7;
        int rr = rem & 127;
        int stream = rr >> 5;
        int lane = rr & 31;
        const unsigned char* blk = rowW + (long long)b * 210;
        const unsigned char* ql = blk;
        const unsigned char* qh = blk + 128;
        const unsigned char* sc = blk + 192;
        float dh = load_f16(blk + 208);
        int qb = qh[half * 32 + lane];
        int qa = ql[half * 64 + lane];
        int qb32 = ql[half * 64 + lane + 32];
        int qv;
        if (stream == 0) qv = ((qa & 0xF) | (((qb >> 0) & 3) << 4)) - 32;
        else if (stream == 1) qv = ((qb32 & 0xF) | (((qb >> 2) & 3) << 4)) - 32;
        else if (stream == 2) qv = ((qa >> 4) | (((qb >> 4) & 3) << 4)) - 32;
        else qv = ((qb32 >> 4) | (((qb >> 6) & 3) << 4)) - 32;
        int sci = half * 8 + (lane >> 4) + stream * 2;
        float s = (float)(signed char)sc[sci];
        out[(long long)row * dModel + d] = dh * s * (float)qv;
    }
}

// CUDA-graph-friendly single-token embedding: token id is read from the fixed
// device params buffer ([0]=token, [1]=position) so graph kernel arguments do
// not change between replays. Math matches the fused embedding kernel.
extern "C" __global__ void embedding_dyn(
        const unsigned char* __restrict__ w,
        float* __restrict__ out,
        const int* __restrict__ params,
        int dModel, int type) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dModel) return;
    int tok = params[0];
    int blocks = dModel >> 8;
    if (type == 12) {
        const unsigned char* rowW = w + (long long)tok * blocks * 144;
        int b = d >> 8;
        int rem = d & 255;
        int g = rem >> 5;
        int lane = rem & 31;
        const unsigned char* blk = rowW + (long long)b * 144;
        float dh = load_f16(blk);
        float dm = load_f16(blk + 2);
        int sm = scale_min_k4(g, blk + 4);
        int byte = blk[16 + (g >> 1) * 32 + lane];
        int qv = (g & 1) ? (byte >> 4) : (byte & 0xF);
        out[d] = dh * (float)(sm & 0xFF) * (float)qv
                - dm * (float)((sm >> 8) & 0xFF);
    } else {
        const unsigned char* rowW = w + (long long)tok * blocks * 210;
        int b = d >> 8;
        int rem = d & 255;
        int half = rem >> 7;
        int rr = rem & 127;
        int stream = rr >> 5;
        int lane = rr & 31;
        const unsigned char* blk = rowW + (long long)b * 210;
        const unsigned char* ql = blk;
        const unsigned char* qh = blk + 128;
        const unsigned char* sc = blk + 192;
        float dh = load_f16(blk + 208);
        int qb = qh[half * 32 + lane];
        int qa = ql[half * 64 + lane];
        int qb32 = ql[half * 64 + lane + 32];
        int qv;
        if (stream == 0) qv = ((qa & 0xF) | (((qb >> 0) & 3) << 4)) - 32;
        else if (stream == 1) qv = ((qb32 & 0xF) | (((qb >> 2) & 3) << 4)) - 32;
        else if (stream == 2) qv = ((qa >> 4) | (((qb >> 4) & 3) << 4)) - 32;
        else qv = ((qb32 >> 4) | (((qb >> 6) & 3) << 4)) - 32;
        int sci = half * 8 + (lane >> 4) + stream * 2;
        float s = (float)(signed char)sc[sci];
        out[d] = dh * s * (float)qv;
    }
}

// ---------------------------------------------------------------- batch RoPE / KV append
// Interleaved RoPE matching Transformer.applyRope / fused rope kernel:
// pairs (i,i+1) for i in [0,ropeDim) with invFreq = 1/theta^(i/ropeDim).
extern "C" __global__ void rope_llama_batch(
        float* __restrict__ buf,
        int totalPerRow, int headDim, int ropeDim,
        float theta, float freqScale, int pos0, int seq, int neox) {
    int pairsPerHead = ropeDim >> 1;
    int heads = totalPerRow / headDim;
    int pairsPerRow = heads * pairsPerHead;
    long long totalPairs = (long long)seq * pairsPerRow;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= totalPairs) return;
    int row = (int)(idx / pairsPerRow);
    int rem = (int)(idx - (long long)row * pairsPerRow);
    int head = rem / pairsPerHead;
    int pair = rem - head * pairsPerHead;
    int i = neox ? pair : (pair << 1);
    int j = neox ? pair + pairsPerHead : (pair << 1) + 1;
    float invFreq = powf(theta, -(2.0f * (float)pair / (float)ropeDim)) * freqScale;
    float angle = (float)(pos0 + row) * invFreq;
    float c = cosf(angle);
    float s = sinf(angle);
    long long base = (long long)row * totalPerRow + (long long)head * headDim;
    float a = buf[base + i];
    float b = buf[base + j];
    buf[base + i] = a * c - b * s;
    buf[base + j] = a * s + b * c;
}

template <bool HALF_KV>
__device__ __forceinline__ void kv_append_batch_impl(
        void* __restrict__ cacheK,
        void* __restrict__ cacheV,
        const float* __restrict__ k,
        const float* __restrict__ v,
        int kvDim, int headDim, int capacity, int pos0, int seq) {
    long long total = (long long)seq * kvDim;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int row = (int)(idx / kvDim);
    int dim = (int)(idx - (long long)row * kvDim);
    int head = dim / headDim;
    int d = dim - head * headDim;
    long long dst = ((long long)head * capacity + (pos0 + row)) * headDim + d;
    if (HALF_KV) {
        ((unsigned short*) cacheK)[dst] = f32_to_f16(k[idx]);
        ((unsigned short*) cacheV)[dst] = f32_to_f16(v[idx]);
    } else {
        ((float*) cacheK)[dst] = k[idx];
        ((float*) cacheV)[dst] = v[idx];
    }
}

extern "C" __global__ void kv_append_batch(
        void* __restrict__ cacheK, void* __restrict__ cacheV,
        const float* __restrict__ k, const float* __restrict__ v,
        int kvDim, int headDim, int capacity, int pos0, int seq) {
    kv_append_batch_impl<false>(cacheK, cacheV, k, v, kvDim, headDim, capacity, pos0, seq);
}

extern "C" __global__ void kv_append_batch_f16(
        void* __restrict__ cacheK, void* __restrict__ cacheV,
        const float* __restrict__ k, const float* __restrict__ v,
        int kvDim, int headDim, int capacity, int pos0, int seq) {
    kv_append_batch_impl<true>(cacheK, cacheV, k, v, kvDim, headDim, capacity, pos0, seq);
}

// ---------------------------------------------------------------- tiled causal prefill attention
// Block: 256 threads = 8 warps. Each block handles one head and up to 16 query
// tokens (2 per warp), looping over 32-token K/V tiles cached in shared memory.
// Grid: (ceil(seq / 16), heads). Q layout [seq][heads*headDim] (interleaved
// heads); output uses the same layout.
#define Q_TILE 16
#define K_TILE 32
#define A_DIM 128

extern "C" __global__ void attention_prefill(
        const float* __restrict__ q,
        const float* __restrict__ cacheK,
        const float* __restrict__ cacheV,
        float* __restrict__ out,
        int seq, int heads, int kvHeads, int headDim,
        int capacity, int pos0, float scale) {
    // Two-phase tiled causal online-softmax attention.
    // Phase 1: warp-per-2-queries, lane-per-key; K transposed in shared so each
    // lane computes one query/key dot with no warp reduction.
    // Phase 2: shuffle-broadcast probabilities across keys, lanes split head
    // dimensions for weighted V accumulation (no reduction).
    extern __shared__ float sh[];
    const int K_STRIDE = K_TILE + 1;
    float* shKt = sh;                              // [headDim][K_TILE+1]
    float* shV = shKt + headDim * K_STRIDE;        // [K_TILE][headDim]
    float* shQ = shV + K_TILE * headDim;           // [Q_TILE][headDim]
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int head = blockIdx.y;
    const int group = heads / kvHeads;
    const int kvHead = head / group;
    const int qBase = blockIdx.x * Q_TILE;
    const int avail = seq - qBase;
    const int nq = avail < Q_TILE ? avail : Q_TILE;
    if (nq <= 0) return;

    const int dpl = headDim / 32; // headDim % 32 == 0
    const int maxAbs = pos0 + qBase + nq - 1;
    const int kvBase = kvHead * capacity;

    // Stage the query tile once (interleaved-head layout -> contiguous head rows).
    for (int idx = tid; idx < Q_TILE * headDim; idx += blockDim.x) {
        int qi = idx / headDim;
        int d = idx - qi * headDim;
        int tok = qBase + qi;
        float v = 0.0f;
        if (qi < nq) {
            long long qoff = (long long)tok * heads * headDim + (long long)head * headDim;
            v = q[qoff + d];
        }
        shQ[idx] = v;
    }

    int qslot0 = warp;
    int qslot1 = warp + 8;
    int qvalid0 = qslot0 < nq;
    int qvalid1 = qslot1 < nq;
    int qpos0 = pos0 + qBase + qslot0;
    int qpos1 = pos0 + qBase + qslot1;
    float m0 = -3.402823466e+38f, m1 = -3.402823466e+38f;
    float l0 = 0.0f, l1 = 0.0f;
    float o0[A_DIM / 32], o1[A_DIM / 32];
#pragma unroll
    for (int d = 0; d < A_DIM / 32; d++) { o0[d] = 0.0f; o1[d] = 0.0f; }

    for (int c0 = 0; c0 <= maxAbs; c0 += K_TILE) {
        // Stage transposed K (padded stride for bank-conflict-free lane reads)
        // and row-major V for the current key tile.
        for (int idx = tid; idx < K_TILE * headDim; idx += blockDim.x) {
            int r = idx / headDim;
            int d = idx - r * headDim;
            int pos = c0 + r;
            float kv = 0.0f, vv = 0.0f;
            if (pos <= maxAbs) {
                long long off = ((long long)kvBase + pos) * headDim + d;
                kv = cacheK[off];
                vv = cacheV[off];
            }
            shKt[d * K_STRIDE + r] = kv;
            shV[r * headDim + d] = vv;
        }
        __syncthreads();

        // Phase 1: each lane owns one key (r = lane); accumulate query dots.
        float s0 = 0.0f, s1 = 0.0f;
        const float* qrow0 = shQ + qslot0 * headDim;
        const float* qrow1 = shQ + qslot1 * headDim;
        for (int d = 0; d < headDim; d++) {
            float kt = shKt[d * K_STRIDE + lane];
            s0 += qrow0[d] * kt;
            s1 += qrow1[d] * kt;
        }
        int pos = c0 + lane;
        float sc0 = (qvalid0 && pos <= qpos0 && pos <= maxAbs) ? s0 * scale : -1.0e30f;
        float sc1 = (qvalid1 && pos <= qpos1 && pos <= maxAbs) ? s1 * scale : -1.0e30f;
        float tmax0 = warp_reduce_max_all(sc0);
        float tmax1 = warp_reduce_max_all(sc1);
        float newM0 = fmaxf(m0, tmax0);
        float newM1 = fmaxf(m1, tmax1);
        float alpha0 = 1.0f, alpha1 = 1.0f;
        if (newM0 > m0) {
            alpha0 = (m0 <= -1.0e29f) ? 0.0f : fast_exp(m0 - newM0);
            m0 = newM0;
        }
        if (newM1 > m1) {
            alpha1 = (m1 <= -1.0e29f) ? 0.0f : fast_exp(m1 - newM1);
            m1 = newM1;
        }
        float p0 = (sc0 <= -1.0e29f) ? 0.0f : fast_exp(sc0 - m0);
        float p1 = (sc1 <= -1.0e29f) ? 0.0f : fast_exp(sc1 - m1);
        float tsum0 = warp_reduce_sum_all(p0);
        float tsum1 = warp_reduce_sum_all(p1);
        l0 = l0 * alpha0 + tsum0;
        l1 = l1 * alpha1 + tsum1;
#pragma unroll
        for (int d = 0; d < A_DIM / 32; d++) {
            if (alpha0 != 1.0f) o0[d] *= alpha0;
            if (alpha1 != 1.0f) o1[d] *= alpha1;
        }

        // Phase 2: broadcast each key's probability and accumulate V.
#pragma unroll 4
        for (int r = 0; r < K_TILE; r++) {
            float pr0 = __shfl_sync(0xffffffffu, p0, r);
            float pr1 = __shfl_sync(0xffffffffu, p1, r);
            if (pr0 == 0.0f && pr1 == 0.0f) continue;
            if (c0 + r > maxAbs) break;
            const float* vrow = shV + r * headDim;
#pragma unroll
            for (int d = 0; d < A_DIM / 32; d++) {
                if (d < dpl) {
                    float vv = vrow[d * 32 + lane];
                    o0[d] += pr0 * vv;
                    o1[d] += pr1 * vv;
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int k = 0; k < 2; k++) {
        int qslot = k == 0 ? qslot0 : qslot1;
        if (qslot >= nq) continue;
        long long ooff = (long long)(qBase + qslot) * heads * headDim
                + (long long)head * headDim;
        float inv = (k == 0 ? l0 : l1);
        inv = inv > 0.0f ? 1.0f / inv : 0.0f;
#pragma unroll
        for (int d = 0; d < A_DIM / 32; d++) {
            if (d < dpl) {
                out[ooff + d * 32 + lane] = (k == 0 ? o0[d] : o1[d]) * inv;
            }
        }
    }
}

// ---------------------------------------------------------------- fused decode primitives
#define DEFINE_QKV_KERNEL(NAME, PARTIAL, BLOCK_BYTES) \
extern "C" __global__ void NAME(const float* x, const unsigned char* wq, const unsigned char* wk, \
        const unsigned char* wv, float* yq, float* yk, float* yv, \
        int in, int outQ, int outK, int outV) { \
    const int lane = threadIdx.x & 31; \
    const int warp = (blockIdx.x << 3) + (threadIdx.x >> 5); \
    const int total = outQ + outK + outV; \
    if (warp >= total) return; \
    const int blocks = in >> 8; \
    const unsigned char* wrow; \
    float* yptr; \
    int localRow; \
    if (warp < outQ) { wrow = wq + (long long)warp * blocks * BLOCK_BYTES; yptr = yq; localRow = warp; } \
    else if (warp < outQ + outK) { localRow = warp - outQ; wrow = wk + (long long)localRow * blocks * BLOCK_BYTES; yptr = yk; } \
    else { localRow = warp - outQ - outK; wrow = wv + (long long)localRow * blocks * BLOCK_BYTES; yptr = yv; } \
    float acc = PARTIAL(x, wrow, blocks, lane); \
    acc = warp_reduce_sum(acc); \
    if (lane == 0) yptr[localRow] = acc; \
}

DEFINE_QKV_KERNEL(gemv_q4_k_qkv, dot_q4k_row_partial, 144)
DEFINE_QKV_KERNEL(gemv_q6_k_qkv, dot_q6k_row_partial, 210)

// Shared-x two-row dot helpers and optimized fused decode kernels.
__device__ __forceinline__ float q4k_block_dot(float4 xl, float4 xh,
        const unsigned char* blk, int lane) {
    const int chunk = lane >> 3;
    const int scLowIdx = chunk * 2;
    const int scHighIdx = chunk * 2 + 1;
    float d = load_f16(blk);
    float dmin = load_f16(blk + 2);
    const unsigned char* sc = blk + 4;
    int smL = scale_min_k4(scLowIdx, sc);
    int smH = scale_min_k4(scHighIdx, sc);
    unsigned int qw = *(const unsigned int*)(blk + 16 + (lane << 2));
    float sL = d * (float)(smL & 0xFF), mL = dmin * (float)((smL >> 8) & 0xFF);
    float sH = d * (float)(smH & 0xFF), mH = dmin * (float)((smH >> 8) & 0xFF);
    int b0 = qw & 0xFF, b1 = (qw >> 8) & 0xFF, b2 = (qw >> 16) & 0xFF, b3 = (qw >> 24) & 0xFF;
    return (sL * (float)(b0 & 0xF) - mL) * xl.x
            + (sL * (float)(b1 & 0xF) - mL) * xl.y
            + (sL * (float)(b2 & 0xF) - mL) * xl.z
            + (sL * (float)(b3 & 0xF) - mL) * xl.w
            + (sH * (float)(b0 >> 4) - mH) * xh.x
            + (sH * (float)(b1 >> 4) - mH) * xh.y
            + (sH * (float)(b2 >> 4) - mH) * xh.z
            + (sH * (float)(b3 >> 4) - mH) * xh.w;
}

__device__ __forceinline__ float q6k_block_dot(float2 x1, float2 x2, float2 x3, float2 x4,
        const unsigned char* blk, int lane) {
    const int half = lane >> 4;
    const int laneLocal = lane & 15;
    const int l = laneLocal << 1;
    const int sci = half * 8 + (l >> 4);
    const unsigned char* ql = blk;
    const unsigned char* qh = blk + 128;
    const unsigned char* sc = blk + 192;
    float d = load_f16(blk + 208);
    unsigned short qll2 = *(const unsigned short*)(ql + half * 64 + l);
    unsigned short qll32_2 = *(const unsigned short*)(ql + half * 64 + 32 + l);
    unsigned short qh2 = *(const unsigned short*)(qh + half * 32 + l);
    float s1 = (float)(signed char)sc[sci + 0] * d;
    float s2 = (float)(signed char)sc[sci + 2] * d;
    float s3 = (float)(signed char)sc[sci + 4] * d;
    float s4 = (float)(signed char)sc[sci + 6] * d;
    int qa0 = qll2 & 0xFF, qa1 = qll2 >> 8;
    int qb0 = qll32_2 & 0xFF, qb1 = qll32_2 >> 8;
    int h0 = qh2 & 0xFF, h1 = qh2 >> 8;
    int q10 = ((qa0 & 0xF) | (((h0 >> 0) & 3) << 4)) - 32;
    int q11 = ((qa1 & 0xF) | (((h1 >> 0) & 3) << 4)) - 32;
    int q20 = ((qb0 & 0xF) | (((h0 >> 2) & 3) << 4)) - 32;
    int q21 = ((qb1 & 0xF) | (((h1 >> 2) & 3) << 4)) - 32;
    int q30 = ((qa0 >> 4) | (((h0 >> 4) & 3) << 4)) - 32;
    int q31 = ((qa1 >> 4) | (((h1 >> 4) & 3) << 4)) - 32;
    int q40 = ((qb0 >> 4) | (((h0 >> 6) & 3) << 4)) - 32;
    int q41 = ((qb1 >> 4) | (((h1 >> 6) & 3) << 4)) - 32;
    return s1 * ((float)q10 * x1.x + (float)q11 * x1.y)
            + s2 * ((float)q20 * x2.x + (float)q21 * x2.y)
            + s3 * ((float)q30 * x3.x + (float)q31 * x3.y)
            + s4 * ((float)q40 * x4.x + (float)q41 * x4.y);
}

__device__ __forceinline__ void dot_q4k_pair(const float* __restrict__ x,
        const unsigned char* __restrict__ rowA, const unsigned char* __restrict__ rowB,
        int blocks, int lane, float& accA, float& accB) {
    const int chunk = lane >> 3;
    const int within = (lane & 7) << 2;
    const int elemLow = chunk * 64 + within;
    const int elemHigh = elemLow + 32;
    for (int b = 0; b < blocks; b++) {
        const float* xb = x + b * 256;
        float4 xl = *(const float4*)(xb + elemLow);
        float4 xh = *(const float4*)(xb + elemHigh);
        accA += q4k_block_dot(xl, xh, rowA + (long long)b * 144, lane);
        accB += q4k_block_dot(xl, xh, rowB + (long long)b * 144, lane);
    }
}

__device__ __forceinline__ void dot_q6k_pair(const float* __restrict__ x,
        const unsigned char* __restrict__ rowA, const unsigned char* __restrict__ rowB,
        int blocks, int lane, float& accA, float& accB) {
    const int half = lane >> 4;
    const int laneLocal = lane & 15;
    const int l = laneLocal << 1;
    const int xbaseOff = half * 128 + l;
    for (int b = 0; b < blocks; b++) {
        const float* xb = x + b * 256;
        float2 x1 = *(const float2*)(xb + xbaseOff);
        float2 x2 = *(const float2*)(xb + xbaseOff + 32);
        float2 x3 = *(const float2*)(xb + xbaseOff + 64);
        float2 x4 = *(const float2*)(xb + xbaseOff + 96);
        accA += q6k_block_dot(x1, x2, x3, x4, rowA + (long long)b * 210, lane);
        accB += q6k_block_dot(x1, x2, x3, x4, rowB + (long long)b * 210, lane);
    }
}

#define DEFINE_ADD_KERNEL(NAME, PARTIAL, BLOCK_BYTES) \
extern "C" __global__ void NAME(const float* x, const unsigned char* w, float* y, int in, int out) { \
    const int lane = threadIdx.x & 31; \
    const int warp = (blockIdx.x << 3) + (threadIdx.x >> 5); \
    if (warp >= out) return; \
    const int blocks = in >> 8; \
    float acc = PARTIAL(x, w + (long long)warp * blocks * BLOCK_BYTES, blocks, lane); \
    acc = warp_reduce_sum(acc); \
    if (lane == 0) y[warp] += acc; \
}

DEFINE_ADD_KERNEL(gemv_q4_k_add, dot_q4k_row_partial, 144)
DEFINE_ADD_KERNEL(gemv_q6_k_add, dot_q6k_row_partial, 210)

#define DEFINE_GATE_UP_SILU(NAME, PARTIAL, BLOCK_BYTES) \
extern "C" __global__ void NAME(const float* x, const unsigned char* wg, const unsigned char* wu, \
        float* h, int in, int out) { \
    const int lane = threadIdx.x & 31; \
    const int warp = (blockIdx.x << 3) + (threadIdx.x >> 5); \
    if (warp >= out) return; \
    const int blocks = in >> 8; \
    float g = PARTIAL(x, wg + (long long)warp * blocks * BLOCK_BYTES, blocks, lane); \
    float u = PARTIAL(x, wu + (long long)warp * blocks * BLOCK_BYTES, blocks, lane); \
    g = warp_reduce_sum(g); \
    u = warp_reduce_sum(u); \
    if (lane == 0) { \
        float s = g / (1.0f + expf(-g)); \
        h[warp] = s * u; \
    } \
}

DEFINE_GATE_UP_SILU(gate_up_silu_q4_k, dot_q4k_row_partial, 144)
DEFINE_GATE_UP_SILU(gate_up_silu_q6_k, dot_q6k_row_partial, 210)

// Fused QKV projection + Q/K RoPE. Each warp computes a pair of adjacent rows
// (one RoPE pair) sharing x loads; supports mixed Q4_K/Q6_K types per matrix.
__device__ __forceinline__ void qkv_rope_fused_impl(
        const float* __restrict__ x,
        const unsigned char* __restrict__ wq,
        const unsigned char* __restrict__ wk,
        const unsigned char* __restrict__ wv,
        const float* __restrict__ bq,
        const float* __restrict__ bk,
        const float* __restrict__ bv,
        float* __restrict__ yq,
        float* __restrict__ yk,
        float* __restrict__ yv,
        int in, int outQ, int outK, int tq, int tk, int tv,
        int headDim, int ropeDim, float theta, float freqScale, int pos) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x << 3) + (threadIdx.x >> 5);
    const int row0 = warp * 2;
    const int total = outQ + outK + outK;
    if (row0 >= total) return;
    int localRow;
    int type;
    const unsigned char* wBase;
    const float* biasPtr;
    float* yptr;
    int isQk = 1;
    if (row0 < outQ) {
        localRow = row0;
        type = tq;
        wBase = wq;
        biasPtr = bq;
        yptr = yq;
    } else if (row0 < outQ + outK) {
        localRow = row0 - outQ;
        type = tk;
        wBase = wk;
        biasPtr = bk;
        yptr = yk;
    } else {
        localRow = row0 - outQ - outK;
        type = tv;
        wBase = wv;
        biasPtr = bv;
        yptr = yv;
        isQk = 0;
    }
    const int blocks = in >> 8;
    const int blockBytes = (type == 12) ? 144 : 210;
    const unsigned char* wA = wBase + (long long)localRow * blocks * blockBytes;
    const unsigned char* wB = wA + blocks * blockBytes;
    float accA = 0.0f, accB = 0.0f;
    if (type == 12) {
        dot_q4k_pair(x, wA, wB, blocks, lane, accA, accB);
    } else {
        dot_q6k_pair(x, wA, wB, blocks, lane, accA, accB);
    }
    accA = warp_reduce_sum(accA);
    accB = warp_reduce_sum(accB);
    if (lane == 0) {
        if (biasPtr != nullptr) {
            accA += biasPtr[localRow];
            accB += biasPtr[localRow + 1];
        }
        int elem = localRow % headDim;
        if (isQk && ropeDim > 0 && elem < ropeDim) {
            float invFreq = powf(theta, -((float)elem / (float)ropeDim)) * freqScale;
            float angle = (float)pos * invFreq;
            float c = cosf(angle), s = sinf(angle);
            yptr[localRow] = accA * c - accB * s;
            yptr[localRow + 1] = accA * s + accB * c;
        } else {
            yptr[localRow] = accA;
            yptr[localRow + 1] = accB;
        }
    }
}

extern "C" __global__ void qkv_rope_fused(
        const float* __restrict__ x,
        const unsigned char* __restrict__ wq,
        const unsigned char* __restrict__ wk,
        const unsigned char* __restrict__ wv,
        const float* __restrict__ bq,
        const float* __restrict__ bk,
        const float* __restrict__ bv,
        float* __restrict__ yq,
        float* __restrict__ yk,
        float* __restrict__ yv,
        int in, int outQ, int outK, int tq, int tk, int tv,
        int headDim, int ropeDim, float theta, float freqScale, int pos) {
    qkv_rope_fused_impl(x, wq, wk, wv, bq, bk, bv, yq, yk, yv, in, outQ, outK, tq, tk, tv,
            headDim, ropeDim, theta, freqScale, pos);
}

extern "C" __global__ void qkv_rope_fused_dyn(
        const float* __restrict__ x,
        const unsigned char* __restrict__ wq,
        const unsigned char* __restrict__ wk,
        const unsigned char* __restrict__ wv,
        const float* __restrict__ bq,
        const float* __restrict__ bk,
        const float* __restrict__ bv,
        float* __restrict__ yq,
        float* __restrict__ yk,
        float* __restrict__ yv,
        const int* __restrict__ params,
        int in, int outQ, int outK, int tq, int tk, int tv,
        int headDim, int ropeDim, float theta, float freqScale) {
    qkv_rope_fused_impl(x, wq, wk, wv, bq, bk, bv, yq, yk, yv, in, outQ, outK, tq, tk, tv,
            headDim, ropeDim, theta, freqScale, params[1]);
}

__device__ __forceinline__ void apply_rope_pair(float* base, int pair, int headDim,
        int ropeDim, float theta, float freqScale, int pos, int neox) {
    int pairsPerHead = ropeDim >> 1;
    int i = neox ? pair : (pair << 1);
    int j = neox ? pair + pairsPerHead : (pair << 1) + 1;
    float invFreq = powf(theta, -(2.0f * (float)pair / (float)ropeDim)) * freqScale;
    float angle = (float)pos * invFreq;
    float c = cosf(angle);
    float s = sinf(angle);
    float a = base[i];
    float b = base[j];
    base[i] = a * c - b * s;
    base[j] = a * s + b * c;
}

extern "C" __global__ void rope_llama_dual(
        float* q, float* k,
        int qTotal, int kTotal, int headDim, int ropeDim,
        float theta, float freqScale, int pos, int neox) {
    int pairsPerHead = ropeDim >> 1;
    int qHeads = qTotal / headDim;
    int kHeads = kTotal / headDim;
    int qPairs = qHeads * pairsPerHead;
    int kPairs = kHeads * pairsPerHead;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= qPairs + kPairs) return;
    if (idx < qPairs) {
        int head = idx / pairsPerHead;
        int pair = idx - head * pairsPerHead;
        apply_rope_pair(q + head * headDim, pair, headDim, ropeDim, theta, freqScale, pos, neox);
    } else {
        int local = idx - qPairs;
        int head = local / pairsPerHead;
        int pair = local - head * pairsPerHead;
        apply_rope_pair(k + head * headDim, pair, headDim, ropeDim, theta, freqScale, pos, neox);
    }
}

extern "C" __global__ void rope_llama_dual_dyn(
        float* q, float* k,
        const int* __restrict__ params,
        int qTotal, int kTotal, int headDim, int ropeDim,
        float theta, float freqScale, int neox) {
    int pairsPerHead = ropeDim >> 1;
    int qHeads = qTotal / headDim;
    int kHeads = kTotal / headDim;
    int qPairs = qHeads * pairsPerHead;
    int kPairs = kHeads * pairsPerHead;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= qPairs + kPairs) return;
    int pos = params[1];
    if (idx < qPairs) {
        int head = idx / pairsPerHead;
        int pair = idx - head * pairsPerHead;
        apply_rope_pair(q + head * headDim, pair, headDim, ropeDim, theta, freqScale, pos, neox);
    } else {
        int local = idx - qPairs;
        int head = local / pairsPerHead;
        int pair = local - head * pairsPerHead;
        apply_rope_pair(k + head * headDim, pair, headDim, ropeDim, theta, freqScale, pos, neox);
    }
}

// Per-head weight-scaled RMSNorm applied in place to projected Q and K over
// every row. One warp handles one (row, head); headDim must be <= 128 so the
// input values fit in four registers per lane (matching the shared fused
// attention contract). Q and K may have different head counts and weights.
extern "C" __global__ void rmsnorm_heads_batch(
        float* __restrict__ q,
        float* __restrict__ k,
        const float* __restrict__ qWeight,
        const float* __restrict__ kWeight,
        int seq, int qHeads, int kHeads, int headDim, float eps) {
    const int lane = threadIdx.x & 31;
    const int warpGlobal = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int itemsPerRow = qHeads + kHeads;
    const long long total = (long long) seq * itemsPerRow;
    if (warpGlobal >= total) return;
    const int row = (int) (warpGlobal / itemsPerRow);
    const int item = (int) (warpGlobal - (long long) row * itemsPerRow);
    float* rowBuf;
    const float* weight;
    int head;
    if (item < qHeads) {
        head = item;
        rowBuf = q + (long long) row * qHeads * headDim;
        weight = qWeight;
    } else {
        head = item - qHeads;
        rowBuf = k + (long long) row * kHeads * headDim;
        weight = kWeight;
    }
    float* base = rowBuf + (long long) head * headDim;
    float vals[8];
    int count = 0;
    float sumSq = 0.0f;
    for (int d = lane; d < headDim; d += 32) {
        float v = base[d];
        vals[count++] = v;
        sumSq += v * v;
    }
    sumSq = warp_reduce_sum_all(sumSq);
    float inv = rsqrtf(sumSq / (float) headDim + eps);
    int i = 0;
    for (int d = lane; d < headDim; d += 32) {
        base[d] = vals[i++] * inv * weight[d];
    }
}

// Adds optional per-layer Q/K/V bias vectors to a batch of projection rows.
extern "C" __global__ void add_qkv_bias_batch(
        float* __restrict__ q,
        float* __restrict__ k,
        float* __restrict__ v,
        const float* __restrict__ bq,
        const float* __restrict__ bk,
        const float* __restrict__ bv,
        int seq, int qDim, int kvDim) {
    const long long qTotal = (long long) seq * qDim;
    const long long kvTotal = (long long) seq * kvDim;
    const long long total = qTotal + 2 * kvTotal;
    const long long idx = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    if (idx < qTotal) {
        if (bq != nullptr) q[idx] += bq[idx % qDim];
    } else if (idx < qTotal + kvTotal) {
        const long long j = idx - qTotal;
        if (bk != nullptr) k[j] += bk[j % kvDim];
    } else {
        const long long j = idx - qTotal - kvTotal;
        if (bv != nullptr) v[j] += bv[j % kvDim];
    }
}

// Adds an optional output-projection bias vector (Qwen2 output.bias) to logits.
extern "C" __global__ void add_bias_vec(
        float* __restrict__ y,
        const float* __restrict__ bias,
        int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += bias[i];
}

// ---------------------------------------------------------------- Tensor-core prefill GEMM
// FP16 MMA with FP32 accumulation for quantized matrix-matrix prefill:
// Y[M=seq][N=out] = X[seq][K] * W[N][K]^T.
// Tile: 16 tokens x 64 output rows per block (8 warps, each warp computes
// m16n8k16 via mma.sync.aligned). Weight superblock (256 elements) is
// dequantized on the fly into shared FP16 once and reused across the 16-token
// tile; the original quantized representation stays in global memory.
// Numerical tolerance: operands are rounded to FP16 (RN), accumulation FP32.
#define MMA_M 16
#define MMA_N_TILE 64
#define MMA_K_BLOCK 256
#define MMA_STRIDE 264 // 256 + 8 half padding to avoid shared bank conflicts

__device__ __forceinline__ void ldmatrix_x4_b16(unsigned& r0, unsigned& r1,
        unsigned& r2, unsigned& r3, const void* addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "l"(addr));
}

__device__ __forceinline__ void ldmatrix_x2_b16(unsigned& r0, unsigned& r1,
        const void* addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.b16 {%0, %1}, [%2];"
        : "=r"(r0), "=r"(r1) : "l"(addr));
}

__device__ __forceinline__ void mma_m16n8k16(float& d0, float& d1, float& d2, float& d3,
        unsigned a0, unsigned a1, unsigned a2, unsigned a3,
        unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ---------------------------------------------------------------- Flash Attention (prefill, MMA)
// Ported from llama.cpp's Flash Attention MMA strategy (ggml/src/ggml-cuda/
// fattn-mma-f16.cuh, MIT License, Copyright (c) 2023-2026 The ggml authors):
// query tile x key tile online-softmax tiling with tensor-core m16n8k16 MMA for
// both QK^T and PV. One warp per (16-query tile, head); Llama3 GQA, D=128.
// Numerical note: Q/K/V and the softmax probabilities are staged as FP16 for the
// MMA operands; the QK^T, softmax and PV accumulation are FP32 (mma .f32.f16.f16.f32).
#define FA_Q 16
#define FA_K 32
#define FA_DIM 128
#define FA_QSTRIDE (FA_DIM + 8)   // 136 halves
#define FA_VSTRIDE (FA_K + 8)     // 40 halves
#define FA_PSTRIDE (FA_K + 8)     // 40 halves
#define FA_SMEM_HALVES (FA_Q * FA_QSTRIDE + FA_K * FA_QSTRIDE + FA_DIM * FA_VSTRIDE + FA_Q * FA_PSTRIDE)

extern "C" __global__ void attention_prefill_mma(
        const float* __restrict__ q,
        const float* __restrict__ cacheK,
        const float* __restrict__ cacheV,
        float* __restrict__ out,
        int seq, int heads, int kvHeads, int headDim,
        int capacity, int pos0, float scale) {
    __shared__ unsigned short smem[FA_SMEM_HALVES];
    unsigned short* sQ  = smem;                                  // [16][136] fp16
    unsigned short* sK  = sQ  + FA_Q * FA_QSTRIDE;               // [32][136] fp16
    unsigned short* sVt = sK  + FA_K * FA_QSTRIDE;               // [128][40] fp16 (V transposed)
    unsigned short* sP  = sVt + FA_DIM * FA_VSTRIDE;             // [16][40] fp16 (softmax probs)

    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;    // 0..7 (row group: rows group and group+8)
    const int tig = lane & 3;       // 0..3 (2-col pair within an 8-col N-tile)
    const int head = blockIdx.y;
    const int groupRatio = heads / kvHeads;
    const int kvHead = head / groupRatio;
    const int qBase = blockIdx.x * FA_Q;
    const int nq = min(FA_Q, seq - qBase);
    if (nq <= 0) return;
    const int maxAbs = pos0 + qBase + nq - 1;
    const int kvBase = kvHead * capacity;

    // Stage Q [16][128] -> fp16 once.
    for (int idx = lane; idx < FA_Q * FA_DIM; idx += 32) {
        int qi = idx / FA_DIM;
        int d = idx - qi * FA_DIM;
        float v = 0.0f;
        if (qi < nq) v = q[((long long)(qBase + qi) * heads + head) * FA_DIM + d];
        sQ[qi * FA_QSTRIDE + d] = f32_to_f16(v);
    }
    __syncwarp();

    // Online-softmax accumulators (per row group and row group+8).
    float mG = -3.402823466e+38f, mG8 = -3.402823466e+38f;
    float lG = 0.0f, lG8 = 0.0f;
    float o0[16], o1[16], o2[16], o3[16];
#pragma unroll
    for (int nd = 0; nd < 16; nd++) { o0[nd] = 0.0f; o1[nd] = 0.0f; o2[nd] = 0.0f; o3[nd] = 0.0f; }

    const int qposG = pos0 + qBase + group;
    const int qposG8 = pos0 + qBase + group + 8;

    for (int kt = 0; kt <= maxAbs; kt += FA_K) {
        // Stage K [32][128] and V transposed [128][32] -> fp16.
        for (int idx = lane; idx < FA_K * FA_DIM; idx += 32) {
            int r = idx / FA_DIM;
            int d = idx - r * FA_DIM;
            int kpos = kt + r;
            float kv = 0.0f, vv = 0.0f;
            if (kpos <= maxAbs) {
                long long off = ((long long)kvBase + kpos) * FA_DIM + d;
                kv = cacheK[off];
                vv = cacheV[off];
            }
            sK[r * FA_QSTRIDE + d] = f32_to_f16(kv);
            sVt[d * FA_VSTRIDE + r] = f32_to_f16(vv);
        }
        __syncwarp();

        // ---- QK^T: S[16][32] = Q[16][128] @ K[32][128]^T (4 N-tiles of 8 keys)
        float s0[4], s1[4], s2[4], s3[4];
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
            for (int kk = 0; kk < FA_DIM; kk += 16) {
                int c0 = tig * 2;
                int r0 = group, r1 = group + 8;
                unsigned a0 = *(const unsigned*)(&sQ[r0 * FA_QSTRIDE + kk + c0]);
                unsigned a1 = *(const unsigned*)(&sQ[r1 * FA_QSTRIDE + kk + c0]);
                unsigned a2 = *(const unsigned*)(&sQ[r0 * FA_QSTRIDE + kk + c0 + 8]);
                unsigned a3 = *(const unsigned*)(&sQ[r1 * FA_QSTRIDE + kk + c0 + 8]);
                int kn = nt * 8 + group;
                unsigned b0 = *(const unsigned*)(&sK[kn * FA_QSTRIDE + kk + c0]);
                unsigned b1 = *(const unsigned*)(&sK[kn * FA_QSTRIDE + kk + c0 + 8]);
                mma_m16n8k16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            s0[nt] = d0; s1[nt] = d1; s2[nt] = d2; s3[nt] = d3;
        }
        // Scale + causal mask.
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            int kc0 = kt + nt * 8 + tig * 2;
            int kc1 = kc0 + 1;
            s0[nt] = (kc0 <= qposG && kc0 <= maxAbs) ? s0[nt] * scale : -1.0e30f;
            s1[nt] = (kc1 <= qposG && kc1 <= maxAbs) ? s1[nt] * scale : -1.0e30f;
            s2[nt] = (kc0 <= qposG8 && kc0 <= maxAbs) ? s2[nt] * scale : -1.0e30f;
            s3[nt] = (kc1 <= qposG8 && kc1 <= maxAbs) ? s3[nt] * scale : -1.0e30f;
        }
        // Per-row tile max (lane-local over 4 nt x 2 cols, then across tig=0..3).
        float rowMaxG = -1.0e30f, rowMaxG8 = -1.0e30f;
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            rowMaxG = fmaxf(rowMaxG, fmaxf(s0[nt], s1[nt]));
            rowMaxG8 = fmaxf(rowMaxG8, fmaxf(s2[nt], s3[nt]));
        }
        rowMaxG = fmaxf(rowMaxG, __shfl_xor_sync(0xffffffffu, rowMaxG, 1));
        rowMaxG = fmaxf(rowMaxG, __shfl_xor_sync(0xffffffffu, rowMaxG, 2));
        rowMaxG8 = fmaxf(rowMaxG8, __shfl_xor_sync(0xffffffffu, rowMaxG8, 1));
        rowMaxG8 = fmaxf(rowMaxG8, __shfl_xor_sync(0xffffffffu, rowMaxG8, 2));

        float newMG = fmaxf(mG, rowMaxG);
        float newMG8 = fmaxf(mG8, rowMaxG8);
        float alphaG = (newMG > mG) ? ((mG <= -1.0e29f) ? 0.0f : fast_exp(mG - newMG)) : 1.0f;
        float alphaG8 = (newMG8 > mG8) ? ((mG8 <= -1.0e29f) ? 0.0f : fast_exp(mG8 - newMG8)) : 1.0f;
        mG = newMG; mG8 = newMG8;
        if (alphaG != 1.0f || alphaG8 != 1.0f) {
#pragma unroll
            for (int nd = 0; nd < 16; nd++) {
                o0[nd] *= alphaG; o1[nd] *= alphaG; o2[nd] *= alphaG8; o3[nd] *= alphaG8;
            }
        }
        // P = exp(S - m); accumulate row sums; stage P to shared fp16.
        float pSumG = 0.0f, pSumG8 = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            float p0 = (s0[nt] <= -1.0e29f) ? 0.0f : fast_exp(s0[nt] - mG);
            float p1 = (s1[nt] <= -1.0e29f) ? 0.0f : fast_exp(s1[nt] - mG);
            float p2 = (s2[nt] <= -1.0e29f) ? 0.0f : fast_exp(s2[nt] - mG8);
            float p3 = (s3[nt] <= -1.0e29f) ? 0.0f : fast_exp(s3[nt] - mG8);
            pSumG += p0 + p1; pSumG8 += p2 + p3;
            int col0 = nt * 8 + tig * 2;
            sP[group * FA_PSTRIDE + col0] = f32_to_f16(p0);
            sP[group * FA_PSTRIDE + col0 + 1] = f32_to_f16(p1);
            sP[(group + 8) * FA_PSTRIDE + col0] = f32_to_f16(p2);
            sP[(group + 8) * FA_PSTRIDE + col0 + 1] = f32_to_f16(p3);
        }
        pSumG += __shfl_xor_sync(0xffffffffu, pSumG, 1);
        pSumG += __shfl_xor_sync(0xffffffffu, pSumG, 2);
        pSumG8 += __shfl_xor_sync(0xffffffffu, pSumG8, 1);
        pSumG8 += __shfl_xor_sync(0xffffffffu, pSumG8, 2);
        lG = lG * alphaG + pSumG;
        lG8 = lG8 * alphaG8 + pSumG8;
        __syncwarp();

        // ---- PV: O[16][128] += P[16][32] @ V[32][128] (16 N-tiles of 8 dims, 2 K-steps of 16)
#pragma unroll
        for (int nd = 0; nd < 16; nd++) {
            float d0 = o0[nd], d1 = o1[nd], d2 = o2[nd], d3 = o3[nd];
#pragma unroll
            for (int kk = 0; kk < FA_K; kk += 16) {
                int c0 = tig * 2;
                int r0 = group, r1 = group + 8;
                unsigned a0 = *(const unsigned*)(&sP[r0 * FA_PSTRIDE + kk + c0]);
                unsigned a1 = *(const unsigned*)(&sP[r1 * FA_PSTRIDE + kk + c0]);
                unsigned a2 = *(const unsigned*)(&sP[r0 * FA_PSTRIDE + kk + c0 + 8]);
                unsigned a3 = *(const unsigned*)(&sP[r1 * FA_PSTRIDE + kk + c0 + 8]);
                int vn = nd * 8 + group;
                unsigned b0 = *(const unsigned*)(&sVt[vn * FA_VSTRIDE + kk + c0]);
                unsigned b1 = *(const unsigned*)(&sVt[vn * FA_VSTRIDE + kk + c0 + 8]);
                mma_m16n8k16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            o0[nd] = d0; o1[nd] = d1; o2[nd] = d2; o3[nd] = d3;
        }
        __syncwarp();
    }

    // Normalize and write O.
#pragma unroll
    for (int k = 0; k < 2; k++) {
        int r = k == 0 ? group : group + 8;
        float inv = (k == 0 ? lG : lG8);
        inv = inv > 0.0f ? 1.0f / inv : 0.0f;
        if (r < nq) {
            long long obase = ((long long)(qBase + r) * heads + head) * FA_DIM;
#pragma unroll
            for (int nd = 0; nd < 16; nd++) {
                int col = nd * 8 + tig * 2;
                out[obase + col] = (k == 0 ? o0[nd] : o2[nd]) * inv;
                out[obase + col + 1] = (k == 0 ? o1[nd] : o3[nd]) * inv;
            }
        }
    }
}

// Multi-warp Flash Attention MMA prefill kernel (D = 128, causal, GQA/MHA).
// A block handles all query heads that share one KV head (group = heads/kvHeads),
// so each staged K/V tile is reused across the GQA group. Each warp owns 16 query
// rows of one query head and keeps its own online-softmax state (max, rowsum, FP32
// V accumulation). Query tile per head = 16 * warpsPerHead.
// Dynamic shared layout (halves): nwarps*[16][136] Q + [NKEY][136] K +
// [128][NKEY+8] V^T + nwarps*[16][NKEY+8] P.
template <bool HALF_KV>
__device__ __forceinline__ unsigned short load_kv_half(const void* base, long long idx) {
    if (HALF_KV) {
        return ((const unsigned short*) base)[idx];
    }
    return f32_to_f16(((const float*) base)[idx]);
}

template <int NKEY, bool HALF_KV>
__device__ __forceinline__ void attention_prefill_mma_mw_impl(
        const float* __restrict__ q,
        const void* __restrict__ cacheK,
        const void* __restrict__ cacheV,
        float* __restrict__ out,
        int seq, int heads, int kvHeads, int headDim,
        int capacity, int pos0, float scale,
        unsigned short* smem_mw) {
    constexpr int NT = NKEY / 8;
    constexpr int VSTRIDE = NKEY + 8;
    constexpr int PSTRIDE = NKEY + 8;
    const int nwarps = blockDim.x >> 5;
    const int group = heads / kvHeads;
    const int warpsPerHead = nwarps / group;
    unsigned short* sQ  = smem_mw;
    unsigned short* sK  = sQ  + nwarps * FA_Q * FA_QSTRIDE;
    unsigned short* sVt = sK  + NKEY * FA_QSTRIDE;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int headLocal = warp / warpsPerHead;
    const int warpInHead = warp - headLocal * warpsPerHead;
    const int kvHead = blockIdx.y;
    const int head = kvHead * group + headLocal;
    const int qTile = FA_Q * warpsPerHead;
    // Launch long (late-sequence) query blocks first so the short tail blocks
    // fill in the final wave and keep all SMs busy.
    const int qBase = (gridDim.x - 1 - blockIdx.x) * qTile;
    const int nqBlock = min(qTile, seq - qBase);
    if (nqBlock <= 0) return;
    const int maxAbs = pos0 + qBase + nqBlock - 1;
    const int kvBase = kvHead * capacity;

    const int qBaseW = qBase + warpInHead * FA_Q;
    const int nq = min(FA_Q, max(0, seq - qBaseW));
    unsigned short* sQw = sQ + warp * FA_Q * FA_QSTRIDE;

    // Stage this warp's 16 query rows -> fp16 once (warp-private), vectorized
    // with 16-byte float4 loads and packed 8-byte shared stores.
    for (int v = lane; v < FA_Q * (FA_DIM / 4); v += 32) {
        int qi = v >> 5;
        int d4 = (v & 31) << 2;
        float4 f = {0.0f, 0.0f, 0.0f, 0.0f};
        if (qi < nq) {
            f = *(const float4*) (q + ((long long) (qBaseW + qi) * heads + head) * FA_DIM + d4);
        }
        unsigned int lo = (unsigned int) f32_to_f16(f.x)
                | ((unsigned int) f32_to_f16(f.y) << 16);
        unsigned int hi = (unsigned int) f32_to_f16(f.z)
                | ((unsigned int) f32_to_f16(f.w) << 16);
        unsigned int* dst = (unsigned int*) (sQw + qi * FA_QSTRIDE + d4);
        dst[0] = lo;
        dst[1] = hi;
    }
    __syncwarp();

    float mG = -3.402823466e+38f, mG8 = -3.402823466e+38f;
    float lG = 0.0f, lG8 = 0.0f;
    float o0[16], o1[16], o2[16], o3[16];
#pragma unroll
    for (int nd = 0; nd < 16; nd++) { o0[nd] = 0.0f; o1[nd] = 0.0f; o2[nd] = 0.0f; o3[nd] = 0.0f; }

    const int qposG = pos0 + qBaseW + (lane >> 2);
    const int qposG8 = qposG + 8;

    for (int kt = 0; kt <= maxAbs; kt += NKEY) {
        // Cooperative K/V staging shared by every warp in the block.
        for (int idx = threadIdx.x; idx < NKEY * FA_DIM; idx += blockDim.x) {
            int r = idx >> 7;
            int d = idx & 127;
            int kpos = kt + r;
            unsigned short kh = 0, vh = 0;
            if (kpos <= maxAbs) {
                long long off = ((long long) kvBase + kpos) * FA_DIM + d;
                kh = load_kv_half<HALF_KV>(cacheK, off);
                vh = load_kv_half<HALF_KV>(cacheV, off);
            }
            sK[r * FA_QSTRIDE + d] = kh;
            sVt[d * VSTRIDE + r] = vh;
        }
        __syncthreads();

        if (nq > 0) {
            // ---- QK^T: S[16][NKEY] = Q[16][128] @ K[NKEY][128]^T.
            // Load each Q fragment once per K step and reuse it across all NKEY/8
            // key minitiles (cuts shared Q traffic by NT).
            float s0[NT], s1[NT], s2[NT], s3[NT];
#pragma unroll
            for (int nt = 0; nt < NT; nt++) { s0[nt] = 0.0f; s1[nt] = 0.0f; s2[nt] = 0.0f; s3[nt] = 0.0f; }
#pragma unroll
            for (int kk = 0; kk < FA_DIM; kk += 16) {
                unsigned a0, a1, a2, a3;
                const unsigned* qaddr = (const unsigned*) (sQw
                        + (lane & 15) * FA_QSTRIDE + kk + ((lane >> 4) & 1) * 8);
                ldmatrix_x4_b16(a0, a1, a2, a3, qaddr);
#pragma unroll
                for (int nt = 0; nt < NT; nt++) {
                    unsigned b0, b1;
                    const unsigned* kaddr = (const unsigned*) (sK
                            + (nt * 8 + (lane & 7)) * FA_QSTRIDE + kk
                            + (((lane >> 3) & 1) * 8));
                    ldmatrix_x2_b16(b0, b1, kaddr);
                    mma_m16n8k16(s0[nt], s1[nt], s2[nt], s3[nt], a0, a1, a2, a3, b0, b1);
                }
            }
            // Scale + causal mask.
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                int kc0 = kt + nt * 8 + (lane & 3) * 2;
                int kc1 = kc0 + 1;
                s0[nt] = (kc0 <= qposG && kc0 <= maxAbs) ? s0[nt] * scale : -1.0e30f;
                s1[nt] = (kc1 <= qposG && kc1 <= maxAbs) ? s1[nt] * scale : -1.0e30f;
                s2[nt] = (kc0 <= qposG8 && kc0 <= maxAbs) ? s2[nt] * scale : -1.0e30f;
                s3[nt] = (kc1 <= qposG8 && kc1 <= maxAbs) ? s3[nt] * scale : -1.0e30f;
            }
            // Per-row tile max.
            float rowMaxG = -1.0e30f, rowMaxG8 = -1.0e30f;
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                rowMaxG = fmaxf(rowMaxG, fmaxf(s0[nt], s1[nt]));
                rowMaxG8 = fmaxf(rowMaxG8, fmaxf(s2[nt], s3[nt]));
            }
            rowMaxG = fmaxf(rowMaxG, __shfl_xor_sync(0xffffffffu, rowMaxG, 1));
            rowMaxG = fmaxf(rowMaxG, __shfl_xor_sync(0xffffffffu, rowMaxG, 2));
            rowMaxG8 = fmaxf(rowMaxG8, __shfl_xor_sync(0xffffffffu, rowMaxG8, 1));
            rowMaxG8 = fmaxf(rowMaxG8, __shfl_xor_sync(0xffffffffu, rowMaxG8, 2));

            float newMG = fmaxf(mG, rowMaxG);
            float newMG8 = fmaxf(mG8, rowMaxG8);
            float alphaG = (newMG > mG) ? ((mG <= -1.0e29f) ? 0.0f : fast_exp(mG - newMG)) : 1.0f;
            float alphaG8 = (newMG8 > mG8) ? ((mG8 <= -1.0e29f) ? 0.0f : fast_exp(mG8 - newMG8)) : 1.0f;
            mG = newMG; mG8 = newMG8;
            if (alphaG != 1.0f || alphaG8 != 1.0f) {
#pragma unroll
                for (int nd = 0; nd < 16; nd++) {
                    o0[nd] *= alphaG; o1[nd] *= alphaG; o2[nd] *= alphaG8; o3[nd] *= alphaG8;
                }
            }
            // P = exp(S - m); pack directly into half2 MMA A fragments in
            // registers (two packed values per key minitile) — no shared P tile.
            unsigned pA[NT], pB[NT];
            float pSumG = 0.0f, pSumG8 = 0.0f;
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                float p0 = (s0[nt] <= -1.0e29f) ? 0.0f : fast_exp(s0[nt] - mG);
                float p1 = (s1[nt] <= -1.0e29f) ? 0.0f : fast_exp(s1[nt] - mG);
                float p2 = (s2[nt] <= -1.0e29f) ? 0.0f : fast_exp(s2[nt] - mG8);
                float p3 = (s3[nt] <= -1.0e29f) ? 0.0f : fast_exp(s3[nt] - mG8);
                pA[nt] = (unsigned) f32_to_f16(p0) | ((unsigned) f32_to_f16(p1) << 16);
                pB[nt] = (unsigned) f32_to_f16(p2) | ((unsigned) f32_to_f16(p3) << 16);
                pSumG += p0 + p1; pSumG8 += p2 + p3;
            }
            pSumG += __shfl_xor_sync(0xffffffffu, pSumG, 1);
            pSumG += __shfl_xor_sync(0xffffffffu, pSumG, 2);
            pSumG8 += __shfl_xor_sync(0xffffffffu, pSumG8, 1);
            pSumG8 += __shfl_xor_sync(0xffffffffu, pSumG8, 2);
            lG = lG * alphaG + pSumG;
            lG8 = lG8 * alphaG8 + pSumG8;

            // ---- PV: O[16][128] += P[16][NKEY] @ V[NKEY][128].
#pragma unroll
            for (int kk = 0; kk < NKEY; kk += 16) {
                int nb = kk >> 3;
                unsigned a0 = pA[nb];
                unsigned a1 = pB[nb];
                unsigned a2 = pA[nb + 1];
                unsigned a3 = pB[nb + 1];
#pragma unroll
                for (int nd = 0; nd < 16; nd++) {
                    unsigned b0, b1;
                    const unsigned* vaddr = (const unsigned*) (sVt
                            + (nd * 8 + (lane & 7)) * VSTRIDE + kk
                            + (((lane >> 3) & 1) * 8));
                    ldmatrix_x2_b16(b0, b1, vaddr);
                    mma_m16n8k16(o0[nd], o1[nd], o2[nd], o3[nd], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    // Normalize and write O for this warp's 16 rows.
    for (int k = 0; k < 2; k++) {
        int r = k == 0 ? (lane >> 2) : ((lane >> 2) + 8);
        float inv = (k == 0 ? lG : lG8);
        inv = inv > 0.0f ? 1.0f / inv : 0.0f;
        if (r < nq) {
            long long obase = ((long long) (qBaseW + r) * heads + head) * FA_DIM;
#pragma unroll
            for (int nd = 0; nd < 16; nd++) {
                int col = nd * 8 + (lane & 3) * 2;
                out[obase + col] = (k == 0 ? o0[nd] : o2[nd]) * inv;
                out[obase + col + 1] = (k == 0 ? o1[nd] : o3[nd]) * inv;
            }
        }
    }
}

#define DEFINE_ATTENTION_MW(NAME, NKEY, HALF_KV) \
extern "C" __global__ void NAME( \
        const float* __restrict__ q, \
        const void* __restrict__ cacheK, \
        const void* __restrict__ cacheV, \
        float* __restrict__ out, \
        int seq, int heads, int kvHeads, int headDim, \
        int capacity, int pos0, float scale) { \
    extern __shared__ unsigned short smem_mw[]; \
    attention_prefill_mma_mw_impl<NKEY, HALF_KV>(q, cacheK, cacheV, out, seq, heads, kvHeads, \
            headDim, capacity, pos0, scale, smem_mw); \
}

DEFINE_ATTENTION_MW(attention_prefill_mma_mw, 32, false)
DEFINE_ATTENTION_MW(attention_prefill_mma_mw16, 16, false)
DEFINE_ATTENTION_MW(attention_prefill_mma_mw64, 64, false)
DEFINE_ATTENTION_MW(attention_prefill_mma_mw_f16, 32, true)
DEFINE_ATTENTION_MW(attention_prefill_mma_mw16_f16, 16, true)
DEFINE_ATTENTION_MW(attention_prefill_mma_mw64_f16, 64, true)

__device__ __forceinline__ void stage_w_q4_k_mma(
        const unsigned char* __restrict__ w, int out, int kb, int blocks,
        int tid, int rowBase, unsigned short* sW) {
    const int localRow = tid >> 2;
    const int chunk = tid & 3;
    const int row = rowBase + localRow;
    if (row >= out) {
        // zero unused rows to keep lanes well-defined
        int base = localRow * MMA_STRIDE + chunk * 64;
        for (int q = 0; q < 64; q++) sW[base + q] = 0;
        return;
    }
    const unsigned char* blk = w + ((long long)row * blocks + kb) * 144;
    float d = load_f16(blk);
    float dmin = load_f16(blk + 2);
    const unsigned char* sc = blk + 4;
    int smL = scale_min_k4(2 * chunk, sc);
    int smH = scale_min_k4(2 * chunk + 1, sc);
    float sL = d * (float)(smL & 0xFF);
    float mL = dmin * (float)((smL >> 8) & 0xFF);
    float sH = d * (float)(smH & 0xFF);
    float mH = dmin * (float)((smH >> 8) & 0xFF);
    const unsigned char* qs = blk + 16 + chunk * 32;
    int base = localRow * MMA_STRIDE + chunk * 64;
    const unsigned int* words = (const unsigned int*)qs;
#pragma unroll
    for (int wi = 0; wi < 8; wi++) {
        unsigned int word = words[wi];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int byte = (word >> (j * 8)) & 0xFF;
            int q = wi * 4 + j;
            int low = byte & 0xF;
            int high = byte >> 4;
            sW[base + q] = f32_to_f16(sL * (float)low - mL);
            sW[base + 32 + q] = f32_to_f16(sH * (float)high - mH);
        }
    }
}

__device__ __forceinline__ void stage_w_q6_k_mma(
        const unsigned char* __restrict__ w, int out, int kb, int blocks,
        int tid, int rowBase, unsigned short* sW) {
    const int localRow = tid >> 2;
    const int chunk = tid & 3;
    const int row = rowBase + localRow;
    int base = localRow * MMA_STRIDE + chunk * 64;
    if (row >= out) {
        for (int q = 0; q < 64; q++) sW[base + q] = 0;
        return;
    }
    const unsigned char* blk = w + ((long long)row * blocks + kb) * 210;
    const unsigned char* ql = blk;
    const unsigned char* qh = blk + 128;
    const signed char* sc = (const signed char*)(blk + 192);
    float d = load_f16(blk + 208);
    for (int q = 0; q < 64; q++) {
        int e = chunk * 64 + q;
        int half = e >> 7;
        int rem = e & 127;
        int stream = rem >> 5;
        int rr = rem & 31;
        int qlIdx = half * 64 + ((stream & 1) ? 32 : 0) + rr;
        int qlByte = ql[qlIdx];
        int nib = (stream >= 2) ? ((qlByte >> 4) & 0xF) : (qlByte & 0xF);
        int qhByte = qh[half * 32 + rr];
        int qv = nib | (((qhByte >> (2 * stream)) & 3) << 4);
        int sIdx = half * 8 + (rr >> 4) + 2 * stream;
        float v = d * (float)sc[sIdx] * (float)(qv - 32);
        sW[base + q] = f32_to_f16(v);
    }
}

#define DEFINE_GEMM_MMA(NAME, STAGE_W) \
extern "C" __global__ void NAME( \
        const float* __restrict__ x, \
        const unsigned char* __restrict__ w, \
        float* __restrict__ y, \
        int in, int out, int seq) { \
    extern __shared__ unsigned char smem[]; \
    unsigned short* sA = (unsigned short*)smem; \
    unsigned short* sW = sA + MMA_M * MMA_STRIDE; \
    const int tid = threadIdx.x; \
    const int lane = tid & 31; \
    const int warp = tid >> 5; \
    const int rowTokBase = blockIdx.y * MMA_M; \
    const int rowOutBase = blockIdx.x * MMA_N_TILE; \
    const int blocks = in >> 8; \
    const int group = lane >> 2; \
    const int tig = lane & 3; \
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f; \
    for (int kb = 0; kb < blocks; kb++) { \
        for (int idx = tid; idx < MMA_M * 256; idx += 256) { \
            int r = idx >> 8; \
            int k = idx & 255; \
            int tok = rowTokBase + r; \
            float v = (tok < seq) ? x[(long long)tok * in + kb * 256 + k] : 0.0f; \
            sA[r * MMA_STRIDE + k] = f32_to_f16(v); \
        } \
        STAGE_W \
        __syncthreads(); \
        const int nBase = warp * 8; \
        for (int kk = 0; kk < 256; kk += 16) { \
            int c0 = tig * 2; \
            int r0 = group; \
            int r1 = group + 8; \
            unsigned a0 = *(const unsigned*)(&sA[r0 * MMA_STRIDE + kk + c0]); \
            unsigned a1 = *(const unsigned*)(&sA[r1 * MMA_STRIDE + kk + c0]); \
            unsigned a2 = *(const unsigned*)(&sA[r0 * MMA_STRIDE + kk + c0 + 8]); \
            unsigned a3 = *(const unsigned*)(&sA[r1 * MMA_STRIDE + kk + c0 + 8]); \
            int n = nBase + group; \
            unsigned b0 = *(const unsigned*)(&sW[n * MMA_STRIDE + kk + c0]); \
            unsigned b1 = *(const unsigned*)(&sW[n * MMA_STRIDE + kk + c0 + 8]); \
            mma_m16n8k16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1); \
        } \
        __syncthreads(); \
    } \
    const int nBase2 = warp * 8; \
    const int col0 = rowOutBase + nBase2 + tig * 2; \
    const int col1 = col0 + 1; \
    const int tok0 = rowTokBase + group; \
    const int tok1 = tok0 + 8; \
    if (tok0 < seq) { \
        if (col0 < out) y[(long long)tok0 * out + col0] = d0; \
        if (col1 < out) y[(long long)tok0 * out + col1] = d1; \
    } \
    if (tok1 < seq) { \
        if (col0 < out) y[(long long)tok1 * out + col0] = d2; \
        if (col1 < out) y[(long long)tok1 * out + col1] = d3; \
    } \
}

DEFINE_GEMM_MMA(gemm_q4_k_mma,
    stage_w_q4_k_mma(w, out, kb, blocks, tid, rowOutBase, sW);)
DEFINE_GEMM_MMA(gemm_q6_k_mma,
    stage_w_q6_k_mma(w, out, kb, blocks, tid, rowOutBase, sW);)

// ---------------------------------------------------------------- FP16 weight conversion + MMA GEMM
// Converts a Q4_K/Q6_K matrix to a reusable row-major FP16 device buffer
// (original quantized bytes stay in model memory; the buffer is reused across
// all token tiles of a prefill chunk). Each thread converts one 64-element
// chunk of one 256-element superblock.
extern "C" __global__ void dequant_q4_k_to_f16(
        const unsigned char* __restrict__ w,
        unsigned short* __restrict__ out,
        int in, int outRows) {
    const int row = blockIdx.x;
    if (row >= outRows) return;
    const int e = threadIdx.x; // 0..255 element within 256-element superblock
    const int blocks = in >> 8;
    const int chunk = e >> 6;          // 0..3
    const int within = e & 63;         // 0..63
    const int q = within & 31;
    const int high = within >> 5;
    const int scIdx = chunk * 2 + high;
    const unsigned char* rowW = w + (long long)row * blocks * 144;
    unsigned short* rowOut = out + (long long)row * in;
    for (int kb = 0; kb < blocks; kb++) {
        const unsigned char* blk = rowW + (long long)kb * 144;
        float d = load_f16(blk);
        float dmin = load_f16(blk + 2);
        const unsigned char* sc = blk + 4;
        int sm = scale_min_k4(scIdx, sc);
        int byte = blk[16 + chunk * 32 + q];
        int nib = high ? (byte >> 4) : (byte & 0xF);
        float v = d * (float)(sm & 0xFF) * (float)nib
                - dmin * (float)((sm >> 8) & 0xFF);
        rowOut[kb * 256 + e] = f32_to_f16(v);
    }
}

extern "C" __global__ void dequant_q6_k_to_f16(
        const unsigned char* __restrict__ w,
        unsigned short* __restrict__ out,
        int in, int outRows) {
    const int row = blockIdx.x;
    if (row >= outRows) return;
    const int e = threadIdx.x; // 0..255
    const int blocks = in >> 8;
    const int half = e >> 7;
    const int rem = e & 127;
    const int stream = rem >> 5;
    const int rr = rem & 31;
    const int qlIdx = half * 64 + ((stream & 1) ? 32 : 0) + rr;
    const int qhIdx = half * 32 + rr;
    const int sIdx = half * 8 + (rr >> 4) + 2 * stream;
    const unsigned char* rowW = w + (long long)row * blocks * 210;
    unsigned short* rowOut = out + (long long)row * in;
    for (int kb = 0; kb < blocks; kb++) {
        const unsigned char* blk = rowW + (long long)kb * 210;
        const unsigned char* ql = blk;
        const unsigned char* qh = blk + 128;
        const signed char* sc = (const signed char*)(blk + 192);
        float d = load_f16(blk + 208);
        int qlByte = ql[qlIdx];
        int nib = (stream >= 2) ? ((qlByte >> 4) & 0xF) : (qlByte & 0xF);
        int qhByte = qh[qhIdx];
        int qv = nib | (((qhByte >> (2 * stream)) & 3) << 4);
        rowOut[kb * 256 + e] = f32_to_f16(d * (float)sc[sIdx] * (float)(qv - 32));
    }
}

// Pure FP16-operand MMA GEMM: Y[seq][out] = X[seq][in] * W_f16[out][in]^T.
// Each block computes up to 128 tokens x 64 outputs; the FP16 weight tile is
// loaded to shared once per K-superblock and reused across 8 token sub-tiles.
#define GEMM_M_BLOCK 128
#define GEMM_M_SUB 16
#define GEMM_M_SUBS 8
#define GEMM_K_CHUNK 64
#define GEMM_A_STRIDE 72
#define GEMM_W_STRIDE 72

extern "C" __global__ void gemm_f16_mma(
        const float* __restrict__ x,
        const unsigned short* __restrict__ wf16,
        float* __restrict__ y,
        int in, int out, int seq) {
    extern __shared__ unsigned char smem[];
    unsigned short* sA = (unsigned short*)smem;                    // [128][72]
    unsigned short* sW = sA + GEMM_M_BLOCK * GEMM_A_STRIDE;        // [64][72]
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int rowTokBase = blockIdx.y * GEMM_M_BLOCK;
    const int rowOutBase = blockIdx.x * MMA_N_TILE;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int nBase = warp * 8;
    float d0[GEMM_M_SUBS], d1[GEMM_M_SUBS], d2[GEMM_M_SUBS], d3[GEMM_M_SUBS];
#pragma unroll
    for (int mt = 0; mt < GEMM_M_SUBS; mt++) {
        d0[mt] = 0.0f; d1[mt] = 0.0f; d2[mt] = 0.0f; d3[mt] = 0.0f;
    }
    for (int k0 = 0; k0 < in; k0 += GEMM_K_CHUNK) {
        // Stage A tile [128 tokens][64 K] as packed FP16. Each warp handles 16
        // rows; 32 lanes read two floats each (coalesced 256B) and write one
        // packed half2 per lane (coalesced, bank-conflict free with stride 72).
        int rowBase = warp * 16;
        for (int r = 0; r < 16; r++) {
            int tok = rowTokBase + rowBase + r;
            int k = lane * 2;
            float v0 = 0.0f, v1 = 0.0f;
            if (tok < seq) {
                const float* src = x + (long long)tok * in + k0 + k;
                v0 = src[0];
                v1 = src[1];
            }
            unsigned int packed = (unsigned int)f32_to_f16(v0)
                    | (((unsigned int)f32_to_f16(v1)) << 16);
            *(unsigned int*)(&sA[(rowBase + r) * GEMM_A_STRIDE + k]) = packed;
        }
        // Stage W tile [64 outputs][64 K] from FP16 global buffer.
        int wRowBase = warp * 8;
        for (int r = 0; r < 8; r++) {
            int gr = rowOutBase + wRowBase + r;
            int k = lane * 2;
            unsigned int packed = 0u;
            if (gr < out) {
                packed = *(const unsigned int*)(&wf16[(long long)gr * in + k0 + k]);
            }
            *(unsigned int*)(&sW[(wRowBase + r) * GEMM_W_STRIDE + k]) = packed;
        }
        __syncthreads();
        int c0 = tig * 2;
        int n = nBase + group;
#pragma unroll
        for (int kk = 0; kk < GEMM_K_CHUNK; kk += 16) {
            unsigned b0 = *(const unsigned*)(&sW[n * GEMM_W_STRIDE + kk + c0]);
            unsigned b1 = *(const unsigned*)(&sW[n * GEMM_W_STRIDE + kk + c0 + 8]);
#pragma unroll
            for (int mt = 0; mt < GEMM_M_SUBS; mt++) {
                int rbase = mt * GEMM_M_SUB;
                unsigned a0 = *(const unsigned*)(&sA[(rbase + group) * GEMM_A_STRIDE + kk + c0]);
                unsigned a1 = *(const unsigned*)(&sA[(rbase + group + 8) * GEMM_A_STRIDE + kk + c0]);
                unsigned a2 = *(const unsigned*)(&sA[(rbase + group) * GEMM_A_STRIDE + kk + c0 + 8]);
                unsigned a3 = *(const unsigned*)(&sA[(rbase + group + 8) * GEMM_A_STRIDE + kk + c0 + 8]);
                mma_m16n8k16(d0[mt], d1[mt], d2[mt], d3[mt], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int mt = 0; mt < GEMM_M_SUBS; mt++) {
        int tok0 = rowTokBase + mt * GEMM_M_SUB + group;
        int tok1 = tok0 + 8;
        int col0 = rowOutBase + nBase + tig * 2;
        int col1 = col0 + 1;
        if (tok0 < seq) {
            if (col0 < out) y[(long long)tok0 * out + col0] = d0[mt];
            if (col1 < out) y[(long long)tok0 * out + col1] = d1[mt];
        }
        if (tok1 < seq) {
            if (col0 < out) y[(long long)tok1 * out + col0] = d2[mt];
            if (col1 < out) y[(long long)tok1 * out + col1] = d3[mt];
        }
    }
}

// ---------------------------------------------------------------- decode GEMV variants (shared x)
// Block 128 threads = 4 warps, each warp computes 2 output rows (8 rows/block).
// x superblock (256 floats) is staged once in shared memory and reused across
// all 8 rows and both rows per warp, eliminating redundant L1/L2 x traffic and
// amortizing shared loads across two weight streams.
extern "C" __global__ void gemv_q4_k_row2(
        const float* __restrict__ x,
        const unsigned char* __restrict__ w,
        float* __restrict__ y,
        int in, int out) {
    extern __shared__ float sx[];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int rowA = blockIdx.x * 8 + warp * 2;
    const int rowB = rowA + 1;
    const int blocks = in >> 8;
    float accA = 0.0f, accB = 0.0f;
    const int chunk = lane >> 3;
    const int within = (lane & 7) << 2;
    const int elemLow = chunk * 64 + within;
    const int elemHigh = elemLow + 32;
    const int scLowIdx = chunk * 2;
    const int scHighIdx = chunk * 2 + 1;
    const unsigned char* rowWA = (rowA < out) ? w + (long long)rowA * blocks * 144 : 0;
    const unsigned char* rowWB = (rowB < out) ? w + (long long)rowB * blocks * 144 : 0;
    for (int b = 0; b < blocks; b++) {
        for (int i = tid; i < 256; i += 128) sx[i] = x[b * 256 + i];
        __syncthreads();
        float4 xl = *(const float4*)(sx + elemLow);
        float4 xh = *(const float4*)(sx + elemHigh);
        if (rowA < out) {
            const unsigned char* blk = rowWA + (long long)b * 144;
            float d = load_f16(blk);
            float dmin = load_f16(blk + 2);
            const unsigned char* sc = blk + 4;
            int smL = scale_min_k4(scLowIdx, sc);
            int smH = scale_min_k4(scHighIdx, sc);
            unsigned int qw = *(const unsigned int*)(blk + 16 + (lane << 2));
            float sL = d * (float)(smL & 0xFF), mL = dmin * (float)((smL >> 8) & 0xFF);
            float sH = d * (float)(smH & 0xFF), mH = dmin * (float)((smH >> 8) & 0xFF);
            int b0 = qw & 0xFF, b1 = (qw >> 8) & 0xFF, b2 = (qw >> 16) & 0xFF, b3 = (qw >> 24) & 0xFF;
            accA += (sL * (float)(b0 & 0xF) - mL) * xl.x
                    + (sL * (float)(b1 & 0xF) - mL) * xl.y
                    + (sL * (float)(b2 & 0xF) - mL) * xl.z
                    + (sL * (float)(b3 & 0xF) - mL) * xl.w
                    + (sH * (float)(b0 >> 4) - mH) * xh.x
                    + (sH * (float)(b1 >> 4) - mH) * xh.y
                    + (sH * (float)(b2 >> 4) - mH) * xh.z
                    + (sH * (float)(b3 >> 4) - mH) * xh.w;
        }
        if (rowB < out) {
            const unsigned char* blk = rowWB + (long long)b * 144;
            float d = load_f16(blk);
            float dmin = load_f16(blk + 2);
            const unsigned char* sc = blk + 4;
            int smL = scale_min_k4(scLowIdx, sc);
            int smH = scale_min_k4(scHighIdx, sc);
            unsigned int qw = *(const unsigned int*)(blk + 16 + (lane << 2));
            float sL = d * (float)(smL & 0xFF), mL = dmin * (float)((smL >> 8) & 0xFF);
            float sH = d * (float)(smH & 0xFF), mH = dmin * (float)((smH >> 8) & 0xFF);
            int b0 = qw & 0xFF, b1 = (qw >> 8) & 0xFF, b2 = (qw >> 16) & 0xFF, b3 = (qw >> 24) & 0xFF;
            accB += (sL * (float)(b0 & 0xF) - mL) * xl.x
                    + (sL * (float)(b1 & 0xF) - mL) * xl.y
                    + (sL * (float)(b2 & 0xF) - mL) * xl.z
                    + (sL * (float)(b3 & 0xF) - mL) * xl.w
                    + (sH * (float)(b0 >> 4) - mH) * xh.x
                    + (sH * (float)(b1 >> 4) - mH) * xh.y
                    + (sH * (float)(b2 >> 4) - mH) * xh.z
                    + (sH * (float)(b3 >> 4) - mH) * xh.w;
        }
        __syncthreads();
    }
    accA = warp_reduce_sum(accA);
    accB = warp_reduce_sum(accB);
    if (lane == 0) {
        if (rowA < out) y[rowA] = accA;
        if (rowB < out) y[rowB] = accB;
    }
}

extern "C" __global__ void gemv_q6_k_row2(
        const float* __restrict__ x,
        const unsigned char* __restrict__ w,
        float* __restrict__ y,
        int in, int out) {
    extern __shared__ float sx[];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int rowA = blockIdx.x * 8 + warp * 2;
    const int rowB = rowA + 1;
    const int blocks = in >> 8;
    float accA = 0.0f, accB = 0.0f;
    const int half = lane >> 4;
    const int laneLocal = lane & 15;
    const int l = laneLocal << 1;
    const int sci = half * 8 + (l >> 4);
    const int xbaseOff = half * 128 + l;
    const unsigned char* rowWA = (rowA < out) ? w + (long long)rowA * blocks * 210 : 0;
    const unsigned char* rowWB = (rowB < out) ? w + (long long)rowB * blocks * 210 : 0;
    for (int b = 0; b < blocks; b++) {
        for (int i = tid; i < 256; i += 128) sx[i] = x[b * 256 + i];
        __syncthreads();
        float2 x1 = *(const float2*)(sx + xbaseOff);
        float2 x2 = *(const float2*)(sx + xbaseOff + 32);
        float2 x3 = *(const float2*)(sx + xbaseOff + 64);
        float2 x4 = *(const float2*)(sx + xbaseOff + 96);
        if (rowA < out) {
            const unsigned char* blk = rowWA + (long long)b * 210;
            const unsigned char* ql = blk;
            const unsigned char* qh = blk + 128;
            const unsigned char* sc = blk + 192;
            float d = load_f16(blk + 208);
            unsigned short qll2 = *(const unsigned short*)(ql + half * 64 + l);
            unsigned short qll32_2 = *(const unsigned short*)(ql + half * 64 + 32 + l);
            unsigned short qh2 = *(const unsigned short*)(qh + half * 32 + l);
            float s1 = (float)(signed char)sc[sci + 0] * d;
            float s2 = (float)(signed char)sc[sci + 2] * d;
            float s3 = (float)(signed char)sc[sci + 4] * d;
            float s4 = (float)(signed char)sc[sci + 6] * d;
            int qa0 = qll2 & 0xFF, qa1 = qll2 >> 8;
            int qb0 = qll32_2 & 0xFF, qb1 = qll32_2 >> 8;
            int h0 = qh2 & 0xFF, h1 = qh2 >> 8;
            int q10 = ((qa0 & 0xF) | (((h0 >> 0) & 3) << 4)) - 32;
            int q11 = ((qa1 & 0xF) | (((h1 >> 0) & 3) << 4)) - 32;
            int q20 = ((qb0 & 0xF) | (((h0 >> 2) & 3) << 4)) - 32;
            int q21 = ((qb1 & 0xF) | (((h1 >> 2) & 3) << 4)) - 32;
            int q30 = ((qa0 >> 4) | (((h0 >> 4) & 3) << 4)) - 32;
            int q31 = ((qa1 >> 4) | (((h1 >> 4) & 3) << 4)) - 32;
            int q40 = ((qb0 >> 4) | (((h0 >> 6) & 3) << 4)) - 32;
            int q41 = ((qb1 >> 4) | (((h1 >> 6) & 3) << 4)) - 32;
            accA += s1 * ((float)q10 * x1.x + (float)q11 * x1.y)
                    + s2 * ((float)q20 * x2.x + (float)q21 * x2.y)
                    + s3 * ((float)q30 * x3.x + (float)q31 * x3.y)
                    + s4 * ((float)q40 * x4.x + (float)q41 * x4.y);
        }
        if (rowB < out) {
            const unsigned char* blk = rowWB + (long long)b * 210;
            const unsigned char* ql = blk;
            const unsigned char* qh = blk + 128;
            const unsigned char* sc = blk + 192;
            float d = load_f16(blk + 208);
            unsigned short qll2 = *(const unsigned short*)(ql + half * 64 + l);
            unsigned short qll32_2 = *(const unsigned short*)(ql + half * 64 + 32 + l);
            unsigned short qh2 = *(const unsigned short*)(qh + half * 32 + l);
            float s1 = (float)(signed char)sc[sci + 0] * d;
            float s2 = (float)(signed char)sc[sci + 2] * d;
            float s3 = (float)(signed char)sc[sci + 4] * d;
            float s4 = (float)(signed char)sc[sci + 6] * d;
            int qa0 = qll2 & 0xFF, qa1 = qll2 >> 8;
            int qb0 = qll32_2 & 0xFF, qb1 = qll32_2 >> 8;
            int h0 = qh2 & 0xFF, h1 = qh2 >> 8;
            int q10 = ((qa0 & 0xF) | (((h0 >> 0) & 3) << 4)) - 32;
            int q11 = ((qa1 & 0xF) | (((h1 >> 0) & 3) << 4)) - 32;
            int q20 = ((qb0 & 0xF) | (((h0 >> 2) & 3) << 4)) - 32;
            int q21 = ((qb1 & 0xF) | (((h1 >> 2) & 3) << 4)) - 32;
            int q30 = ((qa0 >> 4) | (((h0 >> 4) & 3) << 4)) - 32;
            int q31 = ((qa1 >> 4) | (((h1 >> 4) & 3) << 4)) - 32;
            int q40 = ((qb0 >> 4) | (((h0 >> 6) & 3) << 4)) - 32;
            int q41 = ((qb1 >> 4) | (((h1 >> 6) & 3) << 4)) - 32;
            accB += s1 * ((float)q10 * x1.x + (float)q11 * x1.y)
                    + s2 * ((float)q20 * x2.x + (float)q21 * x2.y)
                    + s3 * ((float)q30 * x3.x + (float)q31 * x3.y)
                    + s4 * ((float)q40 * x4.x + (float)q41 * x4.y);
        }
        __syncthreads();
    }
    accA = warp_reduce_sum(accA);
    accB = warp_reduce_sum(accB);
    if (lane == 0) {
        if (rowA < out) y[rowA] = accA;
        if (rowB < out) y[rowB] = accB;
    }
}

// ---------------------------------------------------------------- optimized decode attention
// One block per query head, nwarps each process a strided subset of keys with
// online softmax in registers (coalesced K/V reads), then combine partial
// (max, sum, weighted V) states in shared memory. Supports GQA and headDim<=128.
// HALF_KV selects fp16 device KV storage (f32 inputs/outputs unchanged).
template <bool HALF_KV, bool DYN>
__device__ __forceinline__ void attention_decode_warps_impl(
        const float* __restrict__ q,
        const float* __restrict__ kNew,
        const float* __restrict__ vNew,
        void* __restrict__ cacheK,
        void* __restrict__ cacheV,
        float* __restrict__ out,
        const int* __restrict__ params,
        int heads, int kvHeads, int headDim, int kvLen, int capacity, float scale) {
    if (DYN) {
        kvLen = params[1] + 1;
    }
    extern __shared__ float sh[];
    const int head = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    const int group = heads / kvHeads;
    const int kvHead = head / group;
    const int dpl = headDim >> 5;
    const int stride = headDim + 1;
    float* shO = sh;                      // [nwarps][headDim+1]
    float* shM = shO + nwarps * stride;   // [nwarps]
    float* shL = shM + nwarps;            // [nwarps]
    const int newPos = kvLen - 1;
    // One block per kvHead appends the new token to the layer cache; readers
    // in this kernel bypass the cache for newPos (they read kNew/vNew), so no
    // cross-block ordering is required. The next stream kernel sees this write.
    if ((head % group) == 0 && tid < headDim) {
        long long off = ((long long)kvHead * capacity + newPos) * headDim + tid;
        float kf = kNew[(long long)kvHead * headDim + tid];
        float vf = vNew[(long long)kvHead * headDim + tid];
        if (HALF_KV) {
            ((unsigned short*) cacheK)[off] = f32_to_f16(kf);
            ((unsigned short*) cacheV)[off] = f32_to_f16(vf);
        } else {
            ((float*) cacheK)[off] = kf;
            ((float*) cacheV)[off] = vf;
        }
    }

    float qreg[4];
#pragma unroll
    for (int d = 0; d < 4; d++) {
        qreg[d] = (d < dpl) ? q[(long long)head * headDim + d * 32 + lane] : 0.0f;
    }
    float m = -3.402823466e+38f;
    float l = 0.0f;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const long long headBase = (long long)kvHead * capacity * headDim;
    for (int pos = warp; pos < kvLen; pos += nwarps) {
        const bool last = (pos == newPos);
        float kv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float vv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (last) {
            long long baseNew = (long long) kvHead * headDim + lane;
#pragma unroll
            for (int d = 0; d < 4; d++) {
                if (d < dpl) {
                    kv[d] = kNew[baseNew + d * 32];
                    vv[d] = vNew[baseNew + d * 32];
                }
            }
        } else {
            long long idx0 = headBase + (long long) pos * headDim + lane;
            if (HALF_KV) {
                const unsigned short* ck = (const unsigned short*) cacheK;
                const unsigned short* cv = (const unsigned short*) cacheV;
#pragma unroll
                for (int d = 0; d < 4; d++) {
                    if (d < dpl) {
                        kv[d] = f16_to_f32_hw(ck[idx0 + d * 32]);
                        vv[d] = f16_to_f32_hw(cv[idx0 + d * 32]);
                    }
                }
            } else {
                const float* ck = (const float*) cacheK;
                const float* cv = (const float*) cacheV;
#pragma unroll
                for (int d = 0; d < 4; d++) {
                    if (d < dpl) {
                        kv[d] = ck[idx0 + d * 32];
                        vv[d] = cv[idx0 + d * 32];
                    }
                }
            }
        }
        float dot = 0.0f;
#pragma unroll
        for (int d = 0; d < 4; d++) {
            if (d < dpl) dot += qreg[d] * kv[d];
        }
        dot = warp_reduce_sum_all(dot) * scale;
        float newM = fmaxf(m, dot);
        float p = fast_exp(dot - newM);
        if (newM > m) {
            float alpha = (m <= -1.0e29f) ? 0.0f : fast_exp(m - newM);
            l = l * alpha + p;
#pragma unroll
            for (int d = 0; d < 4; d++) o[d] *= alpha;
            m = newM;
        } else {
            l += p;
        }
#pragma unroll
        for (int d = 0; d < 4; d++) {
            if (d < dpl) o[d] += p * vv[d];
        }
    }
#pragma unroll
    for (int d = 0; d < 4; d++) {
        if (d < dpl) shO[warp * stride + d * 32 + lane] = o[d];
    }
    if (lane == 0) {
        shM[warp] = m;
        shL[warp] = l;
    }
    __syncthreads();
    if (tid < headDim) {
        float maxM = -3.402823466e+38f;
        for (int w = 0; w < nwarps; w++) {
            if (shL[w] > 0.0f) maxM = fmaxf(maxM, shM[w]);
        }
        float acc = 0.0f, sumL = 0.0f;
        for (int w = 0; w < nwarps; w++) {
            if (shL[w] > 0.0f) {
                float a = fast_exp(shM[w] - maxM);
                sumL += shL[w] * a;
                acc += shO[w * stride + tid] * a;
            }
        }
        out[(long long)head * headDim + tid] = sumL > 0.0f ? acc / sumL : 0.0f;
    }
}

extern "C" __global__ void attention_decode_warps(
        const float* __restrict__ q, const float* __restrict__ kNew,
        const float* __restrict__ vNew, void* __restrict__ cacheK,
        void* __restrict__ cacheV, float* __restrict__ out,
        int heads, int kvHeads, int headDim, int kvLen, int capacity, float scale) {
    attention_decode_warps_impl<false, false>(q, kNew, vNew, cacheK, cacheV, out, nullptr,
            heads, kvHeads, headDim, kvLen, capacity, scale);
}

extern "C" __global__ void attention_decode_warps_f16(
        const float* __restrict__ q, const float* __restrict__ kNew,
        const float* __restrict__ vNew, void* __restrict__ cacheK,
        void* __restrict__ cacheV, float* __restrict__ out,
        int heads, int kvHeads, int headDim, int kvLen, int capacity, float scale) {
    attention_decode_warps_impl<true, false>(q, kNew, vNew, cacheK, cacheV, out, nullptr,
            heads, kvHeads, headDim, kvLen, capacity, scale);
}

extern "C" __global__ void attention_decode_warps_dyn(
        const float* __restrict__ q, const float* __restrict__ kNew,
        const float* __restrict__ vNew, void* __restrict__ cacheK,
        void* __restrict__ cacheV, float* __restrict__ out,
        const int* __restrict__ params,
        int heads, int kvHeads, int headDim, int capacity, float scale) {
    attention_decode_warps_impl<false, true>(q, kNew, vNew, cacheK, cacheV, out, params,
            heads, kvHeads, headDim, 0, capacity, scale);
}

extern "C" __global__ void attention_decode_warps_f16_dyn(
        const float* __restrict__ q, const float* __restrict__ kNew,
        const float* __restrict__ vNew, void* __restrict__ cacheK,
        void* __restrict__ cacheV, float* __restrict__ out,
        const int* __restrict__ params,
        int heads, int kvHeads, int headDim, int capacity, float scale) {
    attention_decode_warps_impl<true, true>(q, kNew, vNew, cacheK, cacheV, out, params,
            heads, kvHeads, headDim, 0, capacity, scale);
}

// ---------------------------------------------------------------- grouped split-KV decode attention
// For long decode KV lengths, one block per (kvHead, split) uses 16 warps to
// cover a key segment while sharing every K/V load across all GROUP query heads
// of the GQA group. Warp partials are reduced in shared memory and written to
// per-split partial buffers; attention_decode_combine merges the splits.
template <int GROUP, bool HALF_KV, bool DYN>
__device__ __forceinline__ void attention_decode_gqa_split_impl(
        const float* __restrict__ q,
        const float* __restrict__ kNew,
        const float* __restrict__ vNew,
        void* __restrict__ cacheK,
        void* __restrict__ cacheV,
        float* __restrict__ partialO,
        float* __restrict__ partialML,
        const int* __restrict__ params,
        int heads, int kvHeads, int headDim, int kvLen, int capacity,
        int splits, float scale) {
    if (DYN) {
        kvLen = params[1] + 1;
    }
    extern __shared__ float sh[];
    const int kvHead = blockIdx.x;
    const int split = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    const int dpl = headDim >> 5;
    const int stride = headDim + 1;
    float* shM = sh;                                  // [GROUP][nwarps]
    float* shL = shM + GROUP * nwarps;                // [GROUP][nwarps]
    float* shO = shL + GROUP * nwarps;                // [GROUP][nwarps][stride]
    const int newPos = kvLen - 1;
    if (split == 0 && tid < headDim) {
        long long off = ((long long) kvHead * capacity + newPos) * headDim + tid;
        float kf = kNew[(long long) kvHead * headDim + tid];
        float vf = vNew[(long long) kvHead * headDim + tid];
        if (HALF_KV) {
            ((unsigned short*) cacheK)[off] = f32_to_f16(kf);
            ((unsigned short*) cacheV)[off] = f32_to_f16(vf);
        } else {
            ((float*) cacheK)[off] = kf;
            ((float*) cacheV)[off] = vf;
        }
    }
    float qreg[GROUP][4];
#pragma unroll
    for (int g = 0; g < GROUP; g++) {
        int head = kvHead * GROUP + g;
#pragma unroll
        for (int d = 0; d < 4; d++) {
            qreg[g][d] = (d < dpl)
                    ? q[(long long) head * headDim + d * 32 + lane] : 0.0f;
        }
    }
    float m[GROUP], l[GROUP], o[GROUP][4];
#pragma unroll
    for (int g = 0; g < GROUP; g++) {
        m[g] = -3.402823466e+38f; l[g] = 0.0f;
#pragma unroll
        for (int d = 0; d < 4; d++) o[g][d] = 0.0f;
    }
    const int chunk = (kvLen + splits - 1) / splits;
    const int start = split * chunk;
    const int end = min(kvLen, start + chunk);
    const long long headBase = (long long) kvHead * capacity * headDim;
    for (int pos = start + warp; pos < end; pos += nwarps) {
        const bool last = (pos == newPos);
        float kv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float vv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (last) {
            long long baseNew = (long long) kvHead * headDim + lane;
#pragma unroll
            for (int d = 0; d < 4; d++) {
                if (d < dpl) {
                    kv[d] = kNew[baseNew + d * 32];
                    vv[d] = vNew[baseNew + d * 32];
                }
            }
        } else {
            long long idx0 = headBase + (long long) pos * headDim + lane;
            if (HALF_KV) {
                const unsigned short* ck = (const unsigned short*) cacheK;
                const unsigned short* cv = (const unsigned short*) cacheV;
#pragma unroll
                for (int d = 0; d < 4; d++) {
                    if (d < dpl) {
                        kv[d] = f16_to_f32_hw(ck[idx0 + d * 32]);
                        vv[d] = f16_to_f32_hw(cv[idx0 + d * 32]);
                    }
                }
            } else {
                const float* ck = (const float*) cacheK;
                const float* cv = (const float*) cacheV;
#pragma unroll
                for (int d = 0; d < 4; d++) {
                    if (d < dpl) {
                        kv[d] = ck[idx0 + d * 32];
                        vv[d] = cv[idx0 + d * 32];
                    }
                }
            }
        }
#pragma unroll
        for (int g = 0; g < GROUP; g++) {
            float dot = 0.0f;
#pragma unroll
            for (int d = 0; d < 4; d++) {
                if (d < dpl) dot += qreg[g][d] * kv[d];
            }
            dot = warp_reduce_sum_all(dot) * scale;
            float newM = fmaxf(m[g], dot);
            float p = fast_exp(dot - newM);
            if (newM > m[g]) {
                float alpha = (m[g] <= -1.0e29f) ? 0.0f : fast_exp(m[g] - newM);
                l[g] = l[g] * alpha + p;
#pragma unroll
                for (int d = 0; d < 4; d++) o[g][d] *= alpha;
                m[g] = newM;
            } else {
                l[g] += p;
            }
#pragma unroll
            for (int d = 0; d < 4; d++) {
                if (d < dpl) o[g][d] += p * vv[d];
            }
        }
    }
#pragma unroll
    for (int g = 0; g < GROUP; g++) {
#pragma unroll
        for (int d = 0; d < 4; d++) {
            if (d < dpl) {
                shO[(g * nwarps + warp) * stride + d * 32 + lane] = o[g][d];
            }
        }
        if (lane == 0) {
            shM[g * nwarps + warp] = m[g];
            shL[g * nwarps + warp] = l[g];
        }
    }
    __syncthreads();
    if (tid < headDim) {
#pragma unroll
        for (int g = 0; g < GROUP; g++) {
            float maxM = -3.402823466e+38f;
            for (int w = 0; w < nwarps; w++) {
                if (shL[g * nwarps + w] > 0.0f) {
                    maxM = fmaxf(maxM, shM[g * nwarps + w]);
                }
            }
            float acc = 0.0f, sumL = 0.0f;
            for (int w = 0; w < nwarps; w++) {
                float lw = shL[g * nwarps + w];
                if (lw > 0.0f) {
                    float a = fast_exp(shM[g * nwarps + w] - maxM);
                    sumL += lw * a;
                    acc += shO[(g * nwarps + w) * stride + tid] * a;
                }
            }
            int head = kvHead * GROUP + g;
            partialO[((long long) split * heads + head) * headDim + tid]
                    = sumL > 0.0f ? acc / sumL : 0.0f;
            if (tid == 0) {
                partialML[((long long) split * heads + head) * 2 + 0] = maxM;
                partialML[((long long) split * heads + head) * 2 + 1] = sumL;
            }
        }
    }
}

#define DEFINE_DECODE_SPLIT(NAME, GROUP) \
extern "C" __global__ void NAME( \
        const float* __restrict__ q, const float* __restrict__ kNew, \
        const float* __restrict__ vNew, void* __restrict__ cacheK, \
        void* __restrict__ cacheV, float* __restrict__ partialO, \
        float* __restrict__ partialML, int heads, int kvHeads, int headDim, \
        int kvLen, int capacity, int splits, float scale) { \
    attention_decode_gqa_split_impl<GROUP, true, false>(q, kNew, vNew, cacheK, cacheV, \
            partialO, partialML, nullptr, heads, kvHeads, headDim, kvLen, capacity, splits, scale); \
}

DEFINE_DECODE_SPLIT(attention_decode_gqa_split_g1, 1)
DEFINE_DECODE_SPLIT(attention_decode_gqa_split_g2, 2)
DEFINE_DECODE_SPLIT(attention_decode_gqa_split_g3, 3)
DEFINE_DECODE_SPLIT(attention_decode_gqa_split_g4, 4)

#define DEFINE_DECODE_SPLIT_DYN(NAME, GROUP) \
extern "C" __global__ void NAME( \
        const float* __restrict__ q, const float* __restrict__ kNew, \
        const float* __restrict__ vNew, void* __restrict__ cacheK, \
        void* __restrict__ cacheV, float* __restrict__ partialO, \
        float* __restrict__ partialML, const int* __restrict__ params, \
        int heads, int kvHeads, int headDim, int capacity, int splits, float scale) { \
    attention_decode_gqa_split_impl<GROUP, true, true>(q, kNew, vNew, cacheK, cacheV, \
            partialO, partialML, params, heads, kvHeads, headDim, 0, capacity, splits, scale); \
}

DEFINE_DECODE_SPLIT_DYN(attention_decode_gqa_split_g1_dyn, 1)
DEFINE_DECODE_SPLIT_DYN(attention_decode_gqa_split_g2_dyn, 2)
DEFINE_DECODE_SPLIT_DYN(attention_decode_gqa_split_g3_dyn, 3)
DEFINE_DECODE_SPLIT_DYN(attention_decode_gqa_split_g4_dyn, 4)

extern "C" __global__ void attention_decode_combine(
        const float* __restrict__ partialO,
        const float* __restrict__ partialML,
        float* __restrict__ out,
        int heads, int headDim, int splits) {
    const int head = blockIdx.x;
    const int dim = threadIdx.x;
    if (dim >= headDim) return;
    float maxM = -3.402823466e+38f;
    for (int s = 0; s < splits; s++) {
        long long base = ((long long) s * heads + head) * 2;
        if (partialML[base + 1] > 0.0f) {
            maxM = fmaxf(maxM, partialML[base + 0]);
        }
    }
    float acc = 0.0f, sumL = 0.0f;
    for (int s = 0; s < splits; s++) {
        long long baseML = ((long long) s * heads + head) * 2;
        float l = partialML[baseML + 1];
        if (l > 0.0f) {
            float a = fast_exp(partialML[baseML + 0] - maxM);
            float w = l * a;
            sumL += w;
            acc += partialO[((long long) s * heads + head) * headDim + dim] * w;
        }
    }
    out[(long long) head * headDim + dim] = sumL > 0.0f ? acc / sumL : 0.0f;
}

// ---------------------------------------------------------------- Q8 activation quant + Q4_K dp4a decode
__device__ __forceinline__ int dp4a_s8(unsigned int a, unsigned int b) {
    int c;
    asm("dp4a.s32.s32 %0, %1, %2, 0;" : "=r"(c) : "r"(a), "r"(b));
    return c;
}

// Affine signed-int8 activation quantization per 4-element group:
// x_i = off_g + sx_g * q_i, q_i in [-128,127]. One warp handles 32 values
// (8 groups of 4); groups of 4 lanes compute min/max with width-4 shuffles.
extern "C" __global__ void quantize_q8_0(
        const float* __restrict__ x,
        signed char* __restrict__ qx,
        float* __restrict__ sx,
        float* __restrict__ off,
        int n) {
    const int warpGlobal = (blockIdx.x << 3) + (threadIdx.x >> 5);
    const int chunks = n >> 5;
    if (warpGlobal >= chunks) return;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int within = lane & 3;
    const int base = warpGlobal * 32;
    float v = x[base + lane];
    float vmin = v, vmax = v;
    vmin = fminf(vmin, __shfl_xor_sync(0xffffffffu, vmin, 1, 4));
    vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, 1, 4));
    vmin = fminf(vmin, __shfl_xor_sync(0xffffffffu, vmin, 2, 4));
    vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, 2, 4));
    float range = vmax - vmin;
    float scale = range > 0.0f ? range / 255.0f : 0.0f;
    int q;
    if (scale > 0.0f) {
        float qf = (v - vmin) / scale;
        q = (int)(qf + 0.5f);
        if (q < 0) q = 0;
        if (q > 255) q = 255;
        q -= 128;
    } else {
        q = 0;
    }
    qx[base + lane] = (signed char)q;
    if (within == 0) {
        int idx = warpGlobal * 8 + group;
        sx[idx] = scale;
        off[idx] = scale > 0.0f ? (vmin + 128.0f * scale) : vmin;
    }
}

// Q4_K GEMV using Q8_0-quantized activations and dp4a integer dot products.
extern "C" __global__ void gemv_q4_k_dp4a(
        const signed char* __restrict__ qx,
        const float* __restrict__ sx,
        const float* __restrict__ off,
        const unsigned char* __restrict__ w,
        float* __restrict__ y,
        int in, int out) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x << 3) + (threadIdx.x >> 5);
    if (warp >= out) return;
    const int blocks = in >> 8;
    const int chunk = lane >> 3;
    const int within = (lane & 7) << 2;
    const int elemLow = chunk * 64 + within;
    const int elemHigh = elemLow + 32;
    const int scLowIdx = chunk * 2;
    const int scHighIdx = chunk * 2 + 1;
    const unsigned char* rowW = w + (long long)warp * blocks * 144;
    float acc = 0.0f;
    for (int b = 0; b < blocks; b++) {
        const unsigned char* blk = rowW + (long long)b * 144;
        float d = load_f16(blk);
        float dmin = load_f16(blk + 2);
        const unsigned char* sc = blk + 4;
        int smL = scale_min_k4(scLowIdx, sc);
        int smH = scale_min_k4(scHighIdx, sc);
        float sL = d * (float)(smL & 0xFF);
        float mL = dmin * (float)((smL >> 8) & 0xFF);
        float sH = d * (float)(smH & 0xFF);
        float mH = dmin * (float)((smH >> 8) & 0xFF);
        unsigned int xl = *(const unsigned int*)(qx + b * 256 + elemLow);
        unsigned int xh = *(const unsigned int*)(qx + b * 256 + elemHigh);
        unsigned int qw = *(const unsigned int*)(blk + 16 + (lane << 2));
        unsigned int wl = qw & 0x0F0F0F0Fu;
        unsigned int wh = (qw >> 4) & 0x0F0F0F0Fu;
        int dotL = dp4a_s8(xl, wl);
        int sumQL = dp4a_s8(xl, 0x01010101u);
        int sumNL = dp4a_s8(0x01010101u, wl);
        int dotH = dp4a_s8(xh, wh);
        int sumQH = dp4a_s8(xh, 0x01010101u);
        int sumNH = dp4a_s8(0x01010101u, wh);
        int gL = b * 64 + (elemLow >> 2);
        int gH = b * 64 + (elemHigh >> 2);
        float sxl = sx[gL], offL = off[gL];
        float sxh = sx[gH], offH = off[gH];
        float wDotL = (float)dotL * sL - (float)sumQL * mL;
        float wSumL = (float)sumNL * sL - 4.0f * mL;
        float wDotH = (float)dotH * sH - (float)sumQH * mH;
        float wSumH = (float)sumNH * sH - 4.0f * mH;
        acc += sxl * wDotL + offL * wSumL + sxh * wDotH + offH * wSumH;
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[warp] = acc;
}

// Residual-accumulating Q4_K dp4a GEMV (y += W*x_q8) with Q8_0 activation.
extern "C" __global__ void gemv_q4_k_dp4a_add(
        const signed char* __restrict__ qx,
        const float* __restrict__ sx,
        const float* __restrict__ off,
        const unsigned char* __restrict__ w,
        float* __restrict__ y,
        int in, int out) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x << 3) + (threadIdx.x >> 5);
    if (warp >= out) return;
    const int blocks = in >> 8;
    const int chunk = lane >> 3;
    const int within = (lane & 7) << 2;
    const int elemLow = chunk * 64 + within;
    const int elemHigh = elemLow + 32;
    const int scLowIdx = chunk * 2;
    const int scHighIdx = chunk * 2 + 1;
    const unsigned char* rowW = w + (long long)warp * blocks * 144;
    float acc = 0.0f;
    for (int b = 0; b < blocks; b++) {
        const unsigned char* blk = rowW + (long long)b * 144;
        float d = load_f16(blk);
        float dmin = load_f16(blk + 2);
        const unsigned char* sc = blk + 4;
        int smL = scale_min_k4(scLowIdx, sc);
        int smH = scale_min_k4(scHighIdx, sc);
        float sL = d * (float)(smL & 0xFF);
        float mL = dmin * (float)((smL >> 8) & 0xFF);
        float sH = d * (float)(smH & 0xFF);
        float mH = dmin * (float)((smH >> 8) & 0xFF);
        unsigned int xl = *(const unsigned int*)(qx + b * 256 + elemLow);
        unsigned int xh = *(const unsigned int*)(qx + b * 256 + elemHigh);
        unsigned int qw = *(const unsigned int*)(blk + 16 + (lane << 2));
        unsigned int wl = qw & 0x0F0F0F0Fu;
        unsigned int wh = (qw >> 4) & 0x0F0F0F0Fu;
        int dotL = dp4a_s8(xl, wl);
        int sumQL = dp4a_s8(xl, 0x01010101u);
        int sumNL = dp4a_s8(0x01010101u, wl);
        int dotH = dp4a_s8(xh, wh);
        int sumQH = dp4a_s8(xh, 0x01010101u);
        int sumNH = dp4a_s8(0x01010101u, wh);
        int gL = b * 64 + (elemLow >> 2);
        int gH = b * 64 + (elemHigh >> 2);
        float sxl = sx[gL], offL = off[gL];
        float sxh = sx[gH], offH = off[gH];
        float wDotL = (float)dotL * sL - (float)sumQL * mL;
        float wSumL = (float)sumNL * sL - 4.0f * mL;
        float wDotH = (float)dotH * sH - (float)sumQH * mH;
        float wSumH = (float)sumNH * sH - 4.0f * mH;
        acc += sxl * wDotL + offL * wSumL + sxh * wDotH + offH * wSumH;
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[warp] += acc;
}

// Fused gate/up + SiLU using Q4_K dp4a and shared Q8_0 x.
extern "C" __global__ void gate_up_silu_q4_k_dp4a(
        const signed char* __restrict__ qx,
        const float* __restrict__ sx,
        const float* __restrict__ off,
        const unsigned char* __restrict__ wg,
        const unsigned char* __restrict__ wu,
        float* __restrict__ h,
        int in, int out) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x << 3) + (threadIdx.x >> 5);
    if (warp >= out) return;
    const int blocks = in >> 8;
    const int chunk = lane >> 3;
    const int within = (lane & 7) << 2;
    const int elemLow = chunk * 64 + within;
    const int elemHigh = elemLow + 32;
    const int scLowIdx = chunk * 2;
    const int scHighIdx = chunk * 2 + 1;
    const unsigned char* wgRow = wg + (long long)warp * blocks * 144;
    const unsigned char* wuRow = wu + (long long)warp * blocks * 144;
    float accG = 0.0f, accU = 0.0f;
    for (int b = 0; b < blocks; b++) {
        const unsigned char* blkG = wgRow + (long long)b * 144;
        const unsigned char* blkU = wuRow + (long long)b * 144;
        float dG = load_f16(blkG);
        float dmG = load_f16(blkG + 2);
        const unsigned char* scG = blkG + 4;
        int smLG = scale_min_k4(scLowIdx, scG);
        int smHG = scale_min_k4(scHighIdx, scG);
        float sLG = dG * (float)(smLG & 0xFF);
        float mLG = dmG * (float)((smLG >> 8) & 0xFF);
        float sHG = dG * (float)(smHG & 0xFF);
        float mHG = dmG * (float)((smHG >> 8) & 0xFF);
        float dU = load_f16(blkU);
        float dmU = load_f16(blkU + 2);
        const unsigned char* scU = blkU + 4;
        int smLU = scale_min_k4(scLowIdx, scU);
        int smHU = scale_min_k4(scHighIdx, scU);
        float sLU = dU * (float)(smLU & 0xFF);
        float mLU = dmU * (float)((smLU >> 8) & 0xFF);
        float sHU = dU * (float)(smHU & 0xFF);
        float mHU = dmU * (float)((smHU >> 8) & 0xFF);
        unsigned int xl = *(const unsigned int*)(qx + b * 256 + elemLow);
        unsigned int xh = *(const unsigned int*)(qx + b * 256 + elemHigh);
        unsigned int qwG = *(const unsigned int*)(blkG + 16 + (lane << 2));
        unsigned int qwU = *(const unsigned int*)(blkU + 16 + (lane << 2));
        unsigned int wGL = qwG & 0x0F0F0F0Fu;
        unsigned int wGH = (qwG >> 4) & 0x0F0F0F0Fu;
        unsigned int wUL = qwU & 0x0F0F0F0Fu;
        unsigned int wUH = (qwU >> 4) & 0x0F0F0F0Fu;
        int sumQL = dp4a_s8(xl, 0x01010101u);
        int sumQH = dp4a_s8(xh, 0x01010101u);
        int dGL = dp4a_s8(xl, wGL);
        int dGH = dp4a_s8(xh, wGH);
        int dUL = dp4a_s8(xl, wUL);
        int dUH = dp4a_s8(xh, wUH);
        int nGL = dp4a_s8(0x01010101u, wGL);
        int nGH = dp4a_s8(0x01010101u, wGH);
        int nUL = dp4a_s8(0x01010101u, wUL);
        int nUH = dp4a_s8(0x01010101u, wUH);
        int gL = b * 64 + (elemLow >> 2);
        int gH = b * 64 + (elemHigh >> 2);
        float sxl = sx[gL], offL = off[gL];
        float sxh = sx[gH], offH = off[gH];
        accG += sxl * ((float)dGL * sLG - (float)sumQL * mLG)
                + offL * ((float)nGL * sLG - 4.0f * mLG)
                + sxh * ((float)dGH * sHG - (float)sumQH * mHG)
                + offH * ((float)nGH * sHG - 4.0f * mHG);
        accU += sxl * ((float)dUL * sLU - (float)sumQL * mLU)
                + offL * ((float)nUL * sLU - 4.0f * mLU)
                + sxh * ((float)dUH * sHU - (float)sumQH * mHU)
                + offH * ((float)nUH * sHU - 4.0f * mHU);
    }
    accG = warp_reduce_sum(accG);
    accU = warp_reduce_sum(accU);
    if (lane == 0) {
        float s = accG / (1.0f + expf(-accG));
        h[warp] = s * accU;
    }
}

// Shared-x fused kernels for Q4_K decode: stage each 256-element x superblock
// once per block (256 threads) and reuse it across all 8 output warps.
extern "C" __global__ void gate_up_silu_q4_k_shared(
        const float* __restrict__ x,
        const unsigned char* __restrict__ wg,
        const unsigned char* __restrict__ wu,
        float* __restrict__ h,
        int in, int out) {
    extern __shared__ float sx[];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row = (blockIdx.x << 3) + warp;
    const int blocks = in >> 8;
    const int chunk = lane >> 3;
    const int within = (lane & 7) << 2;
    const int elemLow = chunk * 64 + within;
    const int elemHigh = elemLow + 32;
    const bool valid = row < out;
    const unsigned char* wgRow = valid ? wg + (long long)row * blocks * 144 : 0;
    const unsigned char* wuRow = valid ? wu + (long long)row * blocks * 144 : 0;
    float g = 0.0f, u = 0.0f;
    for (int b = 0; b < blocks; b++) {
        sx[tid] = x[b * 256 + tid];
        __syncthreads();
        if (valid) {
            float4 xl = *(const float4*)(sx + elemLow);
            float4 xh = *(const float4*)(sx + elemHigh);
            g += q4k_block_dot(xl, xh, wgRow + (long long)b * 144, lane);
            u += q4k_block_dot(xl, xh, wuRow + (long long)b * 144, lane);
        }
        __syncthreads();
    }
    g = warp_reduce_sum(g);
    u = warp_reduce_sum(u);
    if (valid && lane == 0) {
        float s = g / (1.0f + expf(-g));
        h[row] = s * u;
    }
}

extern "C" __global__ void gemv_q4_k_add_shared(
        const float* __restrict__ x,
        const unsigned char* __restrict__ w,
        float* __restrict__ y,
        int in, int out) {
    extern __shared__ float sx[];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row = (blockIdx.x << 3) + warp;
    const int blocks = in >> 8;
    const int chunk = lane >> 3;
    const int within = (lane & 7) << 2;
    const int elemLow = chunk * 64 + within;
    const int elemHigh = elemLow + 32;
    const bool valid = row < out;
    const unsigned char* rowW = valid ? w + (long long)row * blocks * 144 : 0;
    float acc = 0.0f;
    for (int b = 0; b < blocks; b++) {
        sx[tid] = x[b * 256 + tid];
        __syncthreads();
        if (valid) {
            float4 xl = *(const float4*)(sx + elemLow);
            float4 xh = *(const float4*)(sx + elemHigh);
            acc += q4k_block_dot(xl, xh, rowW + (long long)b * 144, lane);
        }
        __syncthreads();
    }
    acc = warp_reduce_sum(acc);
    if (valid && lane == 0) y[row] += acc;
}

extern "C" __global__ void gemv_q4_k_shared(
        const float* __restrict__ x,
        const unsigned char* __restrict__ w,
        float* __restrict__ y,
        int in, int out) {
    extern __shared__ float sx[];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row = (blockIdx.x << 3) + warp;
    const int blocks = in >> 8;
    const int chunk = lane >> 3;
    const int within = (lane & 7) << 2;
    const int elemLow = chunk * 64 + within;
    const int elemHigh = elemLow + 32;
    const bool valid = row < out;
    const unsigned char* rowW = valid ? w + (long long)row * blocks * 144 : 0;
    float acc = 0.0f;
    for (int b = 0; b < blocks; b++) {
        sx[tid] = x[b * 256 + tid];
        __syncthreads();
        if (valid) {
            float4 xl = *(const float4*)(sx + elemLow);
            float4 xh = *(const float4*)(sx + elemHigh);
            acc += q4k_block_dot(xl, xh, rowW + (long long)b * 144, lane);
        }
        __syncthreads();
    }
    acc = warp_reduce_sum(acc);
    if (valid && lane == 0) y[row] = acc;
}

// ---------------------------------------------------------------- Q8_0 fast decode + FP16 conversion
// Warp-per-row Q8_0 GEMV: each warp handles 4 consecutive 32-element blocks
// per iteration (8 lanes per block, 4 elements/lane) and one final reduction.
extern "C" __global__ void gemv_q8_0_warp(
        const float* __restrict__ x,
        const unsigned char* __restrict__ w,
        float* __restrict__ y,
        int in, int out) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x << 3) + (threadIdx.x >> 5);
    if (warp >= out) return;
    const int blocks = in >> 5;
    const int group = lane >> 3;
    const int within = (lane & 7) << 2;
    const unsigned char* rowW = w + (long long)warp * blocks * 34;
    float acc = 0.0f;
    for (int b0 = 0; b0 < blocks; b0 += 4) {
        int b = b0 + group;
        if (b < blocks) {
            const unsigned char* blk = rowW + (long long)b * 34;
            float d = load_f16(blk);
            const signed char* qs = (const signed char*)(blk + 2) + within;
            float4 xv = *(const float4*)(x + b * 32 + within);
            acc += d * ((float)qs[0] * xv.x + (float)qs[1] * xv.y
                    + (float)qs[2] * xv.z + (float)qs[3] * xv.w);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[warp] = acc;
}

// Q8_0 GEMV using Q8_0-quantized activations (per-4-element affine groups from
// quantize_q8_0) and dp4a integer dot products. Mirrors llama.cpp's Q8_0 x Q8_1
// MMVQ path: each warp computes one output row; the 4-element group dot product
// and the 4-element weight sum are each a single dp4a instruction instead of
// four float FMAs plus sign-extension conversions. The quantized activation
// bytes are 4-byte aligned; the Q8_0 weight bytes sit at a 2-byte-aligned
// offset so they are read as two aligned u16 loads.
extern "C" __global__ void gemv_q8_0_dp4a(
        const signed char* __restrict__ qx,
        const float* __restrict__ sx,
        const float* __restrict__ off,
        const unsigned char* __restrict__ w,
        float* __restrict__ y,
        int in, int out) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x << 3) + (threadIdx.x >> 5);
    if (warp >= out) return;
    const int blocks = in >> 5;
    const int chunk = lane >> 3;        // 0..3: which of 4 blocks this lane handles per iteration
    const int within = (lane & 7) << 2; // 0,4,..,28: 4-element offset within a 32-block
    const unsigned char* rowW = w + (long long)warp * blocks * 34;
    float acc = 0.0f;
    for (int b0 = 0; b0 < blocks; b0 += 4) {
        int b = b0 + chunk;
        if (b < blocks) {
            const unsigned char* blk = rowW + (long long)b * 34;
            float d = load_f16(blk);
            const unsigned char* qp = blk + 2 + within;
            unsigned short u0 = *(const unsigned short*)(qp);
            unsigned short u1 = *(const unsigned short*)(qp + 2);
            unsigned int qw = (unsigned int)u0 | ((unsigned int)u1 << 16);
            unsigned int xq = *(const unsigned int*)(qx + b * 32 + within);
            int dot = dp4a_s8(xq, qw);
            int sumW = dp4a_s8(0x01010101u, qw);
            int g = b * 8 + (within >> 2);
            float s = sx[g];
            float o = off[g];
            acc += d * (o * (float)sumW + s * (float)dot);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[warp] = acc;
}

// Dequantize Q8_0 rows to a row-major FP16 matrix (one block per row).
extern "C" __global__ void dequant_q8_0_to_f16(
        const unsigned char* __restrict__ w,
        unsigned short* __restrict__ out,
        int in, int outRows) {
    const int row = blockIdx.x;
    if (row >= outRows) return;
    const int tid = threadIdx.x;
    const int group = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int blocks = in >> 5;
    const unsigned char* rowW = w + (long long)row * blocks * 34;
    unsigned short* rowOut = out + (long long)row * in;
    for (int b = group; b < blocks; b += 8) {
        const unsigned char* blk = rowW + (long long)b * 34;
        float d = load_f16(blk);
        int q = (int)(signed char)blk[2 + lane];
        rowOut[b * 32 + lane] = f32_to_f16(d * (float)q);
    }
}

// ---------------------------------------------------------------- DeepSeek MLA decode
// One block per attention head. qAbs = qNope @ wkB (shared), scores over seq
// latent positions, softmax in scratch, latent = sum p_c kvC_c (shared), output
// = latent @ wvB. Uses shared [kvLora] floats + 2 floats for block reductions.
__device__ __forceinline__ float block_reduce_sum(float v, float* sh) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    float total = 0.0f;
    if (warp == 0) {
        float x = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.0f;
        total = warp_reduce_sum(x);
        if (threadIdx.x == 0) sh[0] = total;
    }
    __syncthreads();
    return sh[0];
}

__device__ __forceinline__ float block_reduce_max(float v, float* sh) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    if (warp == 0) {
        float x = (threadIdx.x < nw) ? sh[threadIdx.x] : -3.402823466e+38f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, off));
        if (threadIdx.x == 0) sh[0] = x;
    }
    __syncthreads();
    return sh[0];
}

extern "C" __global__ void mla_decode(
        const float* __restrict__ qNope,
        const float* __restrict__ qPe,
        const float* __restrict__ kvC,
        const float* __restrict__ kPe,
        const float* __restrict__ wkB,
        const float* __restrict__ wvB,
        float* __restrict__ scores,
        float* __restrict__ out,
        int nopeDim, int ropeDim, int kvLora, int vDim, int seq, float scale) {
    extern __shared__ float sh[];
    float* shQ = sh;                 // [kvLora] qAbs then latent
    float* shRed = sh + kvLora;      // [32] reduction scratch
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nw = (blockDim.x + 31) >> 5;
    const float* qN = qNope + (long long)h * nopeDim;
    const float* qP = qPe + (long long)h * ropeDim;
    const float* wk = wkB + (long long)h * nopeDim * kvLora;

    // 1. qAbs[j] = sum_i qNope[i] * wkB[i][j]
    for (int j = tid; j < kvLora; j += blockDim.x) {
        float acc = 0.0f;
        for (int i = 0; i < nopeDim; i++) {
            acc += qN[i] * wk[(long long)i * kvLora + j];
        }
        shQ[j] = acc;
    }
    __syncthreads();

    // 2. Scores: each warp handles keys strided by nw; lanes split latent/rope dims.
    for (int c = warp; c < seq; c += nw) {
        const float* kvRow = kvC + (long long)c * kvLora;
        const float* peRow = kPe + (long long)c * ropeDim;
        float s = 0.0f;
        for (int j = lane; j < kvLora; j += 32) s += shQ[j] * kvRow[j];
        for (int d = lane; d < ropeDim; d += 32) s += qP[d] * peRow[d];
        s = warp_reduce_sum(s) * scale;
        if (lane == 0) scores[c] = s;
    }
    __syncthreads();

    // 3. Softmax over scores (block-parallel max/sum), normalize scores in place.
    float tmax = -3.402823466e+38f;
    for (int c = tid; c < seq; c += blockDim.x) tmax = fmaxf(tmax, scores[c]);
    float maxVal = block_reduce_max(tmax, shRed);
    float tsum = 0.0f;
    for (int c = tid; c < seq; c += blockDim.x) {
        float e = expf(scores[c] - maxVal);
        scores[c] = e;
        tsum += e;
    }
    float sumVal = block_reduce_sum(tsum, shRed);
    float invSum = sumVal > 0.0f ? 1.0f / sumVal : 0.0f;
    for (int c = tid; c < seq; c += blockDim.x) scores[c] *= invSum;
    __syncthreads();

    // 4. latent[j] = sum_c p[c] * kvC[c][j], reuse shQ
    for (int j = tid; j < kvLora; j += blockDim.x) {
        float acc = 0.0f;
        for (int c = 0; c < seq; c++) {
            acc += scores[c] * kvC[(long long)c * kvLora + j];
        }
        shQ[j] = acc;
    }
    __syncthreads();

    // 5. out[h][v] = sum_j latent[j] * wvB[j][v]
    const float* wv = wvB + (long long)h * kvLora * vDim;
    for (int v = tid; v < vDim; v += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < kvLora; j++) {
            acc += shQ[j] * wv[(long long)j * vDim + v];
        }
        out[(long long)h * vDim + v] = acc;
    }
}

// Exact FP32-accumulation Q8_0 token-tiled GEMV/GEMM (used by public matmulQuantized
// so strict CPU-equivalence tolerances are preserved without FP16 operand rounding).
extern "C" __global__ void gemv_q8_0_batch_exact(
        const float* __restrict__ x,
        const unsigned char* __restrict__ w,
        float* __restrict__ y,
        int in, int out, int seq) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x << 3) + (threadIdx.x >> 5);
    if (warp >= out) return;
    const int blocks = in >> 5;
    const int group = lane >> 3;
    const int within = (lane & 7) << 2;
    const unsigned char* rowW = w + (long long)warp * blocks * 34;
    for (int t0 = 0; t0 < seq; t0 += 8) {
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int b0 = 0; b0 < blocks; b0 += 4) {
            int b = b0 + group;
            if (b < blocks) {
                const unsigned char* blk = rowW + (long long)b * 34;
                float d = load_f16(blk);
                const signed char* qs = (const signed char*)(blk + 2) + within;
                float q0 = (float)qs[0], q1 = (float)qs[1], q2 = (float)qs[2], q3 = (float)qs[3];
                const int col = b * 32 + within;
#pragma unroll
                for (int s = 0; s < 8; s++) {
                    int tok = t0 + s;
                    if (tok < seq) {
                        float4 xv = *(const float4*)(x + (long long)tok * in + col);
                        acc[s] += d * (q0 * xv.x + q1 * xv.y + q2 * xv.z + q3 * xv.w);
                    }
                }
            }
        }
#pragma unroll
        for (int s = 0; s < 8; s++) {
            int tok = t0 + s;
            if (tok < seq) {
                float r = warp_reduce_sum(acc[s]);
                if (lane == 0) y[(long long)tok * out + warp] = r;
            }
        }
    }
}

// ================================================================ experimental
// Q8_0 GEMV variants for bandwidth comparison. These are benchmark/validation
// kernels; production dispatch is unchanged unless a variant is adopted.

// Variant B: same 34-byte Q8_0 layout as gemv_q8_0_warp, but the 4 weight
// bytes are read as two 2-byte-aligned uint16 loads packed into one int
// (llama.cpp get_int_b2 style), instead of four separate signed-byte loads.
extern "C" __global__ void gemv_q8_0_warp_b2(
        const float* __restrict__ x,
        const unsigned char* __restrict__ w,
        float* __restrict__ y,
        int in, int out) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x << 3) + (threadIdx.x >> 5);
    if (warp >= out) return;
    const int blocks = in >> 5;
    const int group = lane >> 3;
    const int within = (lane & 7) << 2;
    const unsigned char* rowW = w + (long long)warp * blocks * 34;
    float acc = 0.0f;
    for (int b0 = 0; b0 < blocks; b0 += 4) {
        int b = b0 + group;
        if (b < blocks) {
            const unsigned char* blk = rowW + (long long)b * 34;
            float d = load_f16(blk);
            const unsigned char* qp = blk + 2 + within;
            unsigned int packed = (unsigned int)*(const unsigned short*)(qp)
                    | ((unsigned int)*(const unsigned short*)(qp + 2) << 16);
            float q0 = (float)(signed char)(packed & 0xff);
            float q1 = (float)(signed char)((packed >> 8) & 0xff);
            float q2 = (float)(signed char)((packed >> 16) & 0xff);
            float q3 = (float)(signed char)((packed >> 24) & 0xff);
            float4 xv = *(const float4*)(x + b * 32 + within);
            acc += d * (q0 * xv.x + q1 * xv.y + q2 * xv.z + q3 * xv.w);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[warp] = acc;
}

// Repacks Q8_0 (34-byte blocks: f16 scale d + 32 i8) into a split layout:
//   data  : int8 [out][in]      (row-major, each row 32-byte aligned)
//   scale : fp16 [out][in/32]   (row-major, 2 bytes per block)
// Total bytes are identical to the source; only the organisation changes.
extern "C" __global__ void repack_q8_0_split(
        const unsigned char* __restrict__ w,
        signed char* __restrict__ data,
        unsigned char* __restrict__ scale,
        int in, int out) {
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)out * in;
    if (idx >= total) return;
    const int row = (int)(idx / in);
    const int col = (int)(idx % in);
    const int blk = col >> 5;
    const int within = col & 31;
    const unsigned char* src = w + ((long long)row * (in >> 5) + blk) * 34;
    data[idx] = (signed char)src[2 + within];
    if (within == 0) {
        unsigned short s = (unsigned short)src[0] | ((unsigned short)src[1] << 8);
        *(unsigned short*)(scale + ((long long)row * (in >> 5) + blk) * 2) = s;
    }
}

// Variant C: GEMV over the split/aligned layout. Each lane reads 8 consecutive
// weight bytes with a single 8-byte-aligned load (vs 4 unaligned bytes in the
// 34-byte layout), so weight reads are fully coalesced/vectorized. Same float
// FMA accumulation order as gemv_q8_0_warp.
extern "C" __global__ void gemv_q8_0_split(
        const float* __restrict__ x,
        const signed char* __restrict__ data,
        const unsigned char* __restrict__ scale,
        float* __restrict__ y,
        int in, int out) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x << 3) + (threadIdx.x >> 5);
    if (warp >= out) return;
    const int blocks = in >> 5;
    const signed char* rowD = data + (long long)warp * in;
    const unsigned char* rowS = scale + (long long)warp * blocks * 2;
    float acc = 0.0f;
    // 8 blocks (256 elements) per iteration; lane handles 8 elements of one block.
    for (int b0 = 0; b0 < blocks; b0 += 8) {
        int blk = b0 + (lane >> 2);
        int off = (lane & 3) << 3;
        if (blk < blocks) {
            float d = load_f16(rowS + blk * 2);
            const signed char* q = rowD + blk * 32 + off;
            unsigned long long packed = *(const unsigned long long*)q;
            float q0 = (float)(signed char)(packed & 0xff);
            float q1 = (float)(signed char)((packed >> 8) & 0xff);
            float q2 = (float)(signed char)((packed >> 16) & 0xff);
            float q3 = (float)(signed char)((packed >> 24) & 0xff);
            float q4 = (float)(signed char)((packed >> 32) & 0xff);
            float q5 = (float)(signed char)((packed >> 40) & 0xff);
            float q6 = (float)(signed char)((packed >> 48) & 0xff);
            float q7 = (float)(signed char)((packed >> 56) & 0xff);
            float4 xv0 = *(const float4*)(x + blk * 32 + off);
            float4 xv1 = *(const float4*)(x + blk * 32 + off + 4);
            acc += d * (q0 * xv0.x + q1 * xv0.y + q2 * xv0.z + q3 * xv0.w
                      + q4 * xv1.x + q5 * xv1.y + q6 * xv1.z + q7 * xv1.w);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[warp] = acc;
}

// Variant D: split/aligned layout, but with the EXACT same lane mapping and
// accumulation order as gemv_q8_0_warp (4 elements per lane per block, same
// warp reduction). Only the weight load changes: 4 aligned bytes (uint32) from
// the contiguous data array + a separate contiguous scale array. Bit-exact vs
// gemv_q8_0_warp because q values and accumulation order are identical.
extern "C" __global__ void gemv_q8_0_split_exact(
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
    for (int b0 = 0; b0 < blocks; b0 += 4) {
        int b = b0 + group;
        if (b < blocks) {
            float d = load_f16(rowS + b * 2);
            const signed char* qs = rowD + b * 32 + within;
            unsigned int packed = *(const unsigned int*)qs;
            float q0 = (float)(signed char)(packed & 0xff);
            float q1 = (float)(signed char)((packed >> 8) & 0xff);
            float q2 = (float)(signed char)((packed >> 16) & 0xff);
            float q3 = (float)(signed char)((packed >> 24) & 0xff);
            float4 xv = *(const float4*)(x + b * 32 + within);
            acc += d * (q0 * xv.x + q1 * xv.y + q2 * xv.z + q3 * xv.w);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[warp] = acc;
}

// Split-layout token-tiled exact FP32 GEMV/GEMM (same lane mapping and
// accumulation order as gemv_q8_0_batch_exact, but over the aligned split
// layout). Bit-exact vs the 34-byte path.
extern "C" __global__ void gemv_q8_0_batch_exact_split(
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
            int b = b0 + group;
            if (b < blocks) {
                float d = load_f16(rowS + b * 2);
                const signed char* qs = rowD + b * 32 + within;
                unsigned int packed = *(const unsigned int*)qs;
                float q0 = (float)(signed char)(packed & 0xff);
                float q1 = (float)(signed char)((packed >> 8) & 0xff);
                float q2 = (float)(signed char)((packed >> 16) & 0xff);
                float q3 = (float)(signed char)((packed >> 24) & 0xff);
                const int col = b * 32 + within;
#pragma unroll
                for (int s = 0; s < 8; s++) {
                    int tok = t0 + s;
                    if (tok < seq) {
                        float4 xv = *(const float4*)(x + (long long)tok * in + col);
                        acc[s] += d * (q0 * xv.x + q1 * xv.y + q2 * xv.z + q3 * xv.w);
                    }
                }
            }
        }
#pragma unroll
        for (int s = 0; s < 8; s++) {
            int tok = t0 + s;
            if (tok < seq) {
                float r = warp_reduce_sum(acc[s]);
                if (lane == 0) y[(long long)tok * out + warp] = r;
            }
        }
    }
}

// Split-layout Q8_0 -> FP16 dequantization (one block per row), producing the
// same FP16 values as dequant_q8_0_to_f16 (identical d and q), so the FP16 MMA
// prefill path is bit-identical.
extern "C" __global__ void dequant_q8_0_split_to_f16(
        const signed char* __restrict__ data,
        const unsigned char* __restrict__ scale,
        unsigned short* __restrict__ out,
        int in, int outRows) {
    const int row = blockIdx.x;
    if (row >= outRows) return;
    const int tid = threadIdx.x;
    const int group = tid >> 5;
    const int lane = tid & 31;
    const int blocks = in >> 5;
    const signed char* rowD = data + (long long)row * in;
    const unsigned char* rowS = scale + (long long)row * blocks * 2;
    unsigned short* rowOut = out + (long long)row * in;
    for (int b = group; b < blocks; b += 8) {
        float d = load_f16(rowS + b * 2);
        int q = (int)rowD[b * 32 + lane];
        rowOut[b * 32 + lane] = f32_to_f16(d * (float)q);
    }
}

// ================================================================ Q4_K MMQ (quantized tensor-core-free prefill GEMM)
// Ported from llama.cpp's quantized MMQ execution strategy (MIT License,
// Copyright (c) 2023-2026 The ggml authors): upstream sources
//   ggml/src/ggml-cuda/quantize.cu  (quantize_q8_1 / quantize_mmq_q8_1)
//   ggml/src/ggml-cuda/mmq.cuh      (load_tiles_q4_K, mul_mat_q tile/warp mapping, write_back_dp4a)
//   ggml/src/ggml-cuda/mmq-vec-dot.cuh (vec_dot_q4_K_q8_1_impl_mmq / _dp4a)
//   ggml/src/ggml-quants.c          (quantize_row_q8_1, block_q4_K layout, get_scale_min_k4)
// The activation is quantized to Q8_1 (block_q8_1: half2(d, sum) + 32 int8) and the
// Q4_K weights are read directly (no FP16 dequant buffer) with dp4a integer dot
// products and the upstream per-scale/min application.

__device__ __forceinline__ int dp4a_s8_acc(unsigned int a, unsigned int b, int acc) {
    int d;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(acc));
    return d;
}

// Hardware half->float (single cvt.f32.f16 instruction).
__device__ __forceinline__ float h2f(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

// Q8_1 activation quantization: 8 threads per 32-element block (4 floats each).
// yq_qs[t*in/4 + w] = 4 packed int8; yq_ds[t*in/32 + b] = half2(d, sum_raw_x).
extern "C" __global__ void quantize_x_q8_1(
        const float* __restrict__ x,
        int* __restrict__ yq_qs,
        unsigned int* __restrict__ yq_ds,
        int n4) {
    const int gid = (int)((long long) blockIdx.x * blockDim.x + threadIdx.x);
    if (gid >= n4) return;
    const float4 xi = ((const float4*) x)[gid];
    float amax = fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    float sum = xi.x + xi.y + xi.z + xi.w;
    sum += __shfl_xor_sync(0xffffffffu, sum, 4);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    const float d = amax / 127.0f;
    const float inv = (amax == 0.0f) ? 0.0f : 1.0f / d;
    int q0 = (int) roundf(xi.x * inv);
    int q1 = (int) roundf(xi.y * inv);
    int q2 = (int) roundf(xi.z * inv);
    int q3 = (int) roundf(xi.w * inv);
    yq_qs[gid] = (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
    if ((gid & 7) == 0) {
        unsigned short dh = f32_to_f16(d);
        unsigned short sh = f32_to_f16(sum);
        yq_ds[gid >> 3] = (unsigned int) dh | ((unsigned int) sh << 16);
    }
}

// Q4_K x Q8_1 MMQ prefill GEMM. Block = 256 threads (8 warps), I=128 output rows,
// J=32 tokens; warp->token (j = warp + 8*tj), lane->row (i = lane + 32*ri).
#define MMQ_I 128
#define MMQ_JB 32
#define MMQ_QS_STRIDE 33   // MMQ_TILE_NE_K+1: pad to avoid 32-way shared bank conflicts (as upstream)
#define MMQ_SC_STRIDE 9
#define MMQ_SMEM_INTS (MMQ_I * MMQ_QS_STRIDE + MMQ_I + MMQ_I * MMQ_SC_STRIDE + MMQ_JB * 64 + MMQ_JB * 8)

extern "C" __global__ void gemm_q4_k_mmq(
        const int* __restrict__ yq_qs,
        const unsigned int* __restrict__ yq_ds,
        const unsigned char* __restrict__ w,
        float* __restrict__ y,
        int in, int out, int seq) {
    extern __shared__ int smem_mmq[];
    int* sW_qs = smem_mmq;                      // [128][33] (padded qs)
    int* sW_dm = sW_qs + MMQ_I * MMQ_QS_STRIDE; // [128] half2(d, dmin)
    int* sW_sc = sW_dm + MMQ_I;                 // [128][9] (sc | m<<8)
    int* sY_qs = sW_sc + MMQ_I * MMQ_SC_STRIDE; // [32][64]
    int* sY_ds = sY_qs + MMQ_JB * 64;           // [32][8] half2(d, sum)

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int iBase = blockIdx.x * MMQ_I;
    const int jBase = blockIdx.y * MMQ_JB;
    const int inBlocks = in >> 8;
    const int in4 = in >> 2;
    const int in32 = in >> 5;

    float acc[4][4];
#pragma unroll
    for (int ri = 0; ri < 4; ri++)
#pragma unroll
        for (int tj = 0; tj < 4; tj++) acc[ri][tj] = 0.0f;

    for (int kb = 0; kb < inBlocks; kb++) {
        // Load Q4_K weight tile (128 rows x one 256-element block per row).
        for (int idx = tid; idx < MMQ_I; idx += 256) {
            int row = iBase + idx;
            if (row < out) {
                const unsigned char* blk = w + ((long long) row * inBlocks + kb) * 144;
                sW_dm[idx] = ((const int*) blk)[0];
                const int* qs = (const int*) (blk + 16);
#pragma unroll
                for (int wq = 0; wq < 32; wq++) sW_qs[idx * MMQ_QS_STRIDE + wq] = qs[wq];
#pragma unroll
                for (int smi = 0; smi < 8; smi++) sW_sc[idx * MMQ_SC_STRIDE + smi] = scale_min_k4(smi, blk + 4);
            } else {
                sW_dm[idx] = 0;
#pragma unroll
                for (int wq = 0; wq < 32; wq++) sW_qs[idx * MMQ_QS_STRIDE + wq] = 0;
#pragma unroll
                for (int smi = 0; smi < 8; smi++) sW_sc[idx * MMQ_SC_STRIDE + smi] = 0;
            }
        }
        // Load Q8_1 activation tile (32 tokens x 256 K = 64 int32 + 8 uint32).
        for (int idx = tid; idx < MMQ_JB; idx += 256) {
            int tok = jBase + idx;
            int* dq = sY_qs + idx * 64;
            int* dd = sY_ds + idx * 8;
            if (tok < seq) {
                const int* qsrc = yq_qs + (long long) tok * in4 + kb * 64;
#pragma unroll
                for (int wq = 0; wq < 64; wq++) dq[wq] = qsrc[wq];
                const unsigned int* dsrc = yq_ds + (long long) tok * in32 + kb * 8;
#pragma unroll
                for (int b = 0; b < 8; b++) dd[b] = (int) dsrc[b];
            } else {
#pragma unroll
                for (int wq = 0; wq < 64; wq++) dq[wq] = 0;
#pragma unroll
                for (int b = 0; b < 8; b++) dd[b] = 0;
            }
        }
        __syncthreads();

#pragma unroll
        for (int ri = 0; ri < 4; ri++) {
            int i = lane + 32 * ri;
            int dm = sW_dm[i];
            float dW = h2f((unsigned short) (dm & 0xFFFF));
            float dmW = h2f((unsigned short) ((dm >> 16) & 0xFFFF));
#pragma unroll
            for (int tj = 0; tj < 4; tj++) {
                int j = warp + 8 * tj;
                float result = 0.0f;
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    int lowDot = 0;
                    int highDot = 0;
#pragma unroll
                    for (int wq = 0; wq < 8; wq++) {
                        int qw = sW_qs[i * MMQ_QS_STRIDE + c * 8 + wq];
                        int actL = sY_qs[j * 64 + c * 16 + wq];
                        int actH = sY_qs[j * 64 + c * 16 + 8 + wq];
                        lowDot = dp4a_s8_acc(qw & 0x0F0F0F0F, actL, lowDot);
                        highDot = dp4a_s8_acc((qw >> 4) & 0x0F0F0F0F, actH, highDot);
                    }
                    int sc0 = sW_sc[i * MMQ_SC_STRIDE + c * 2];
                    int sc1 = sW_sc[i * MMQ_SC_STRIDE + c * 2 + 1];
                    int ds0 = sY_ds[j * 8 + c * 2];
                    int ds1 = sY_ds[j * 8 + c * 2 + 1];
                    float dL = h2f((unsigned short) (ds0 & 0xFFFF));
                    float sL = h2f((unsigned short) ((ds0 >> 16) & 0xFFFF));
                    float dH = h2f((unsigned short) (ds1 & 0xFFFF));
                    float sH = h2f((unsigned short) ((ds1 >> 16) & 0xFFFF));
                    result += dW * dL * (float) (sc0 & 0xFF) * (float) lowDot
                            - dmW * sL * (float) ((sc0 >> 8) & 0xFF);
                    result += dW * dH * (float) (sc1 & 0xFF) * (float) highDot
                            - dmW * sH * (float) ((sc1 >> 8) & 0xFF);
                }
                acc[ri][tj] += result;
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int ri = 0; ri < 4; ri++) {
        int row = iBase + lane + 32 * ri;
        if (row >= out) continue;
#pragma unroll
        for (int tj = 0; tj < 4; tj++) {
            int tok = jBase + warp + 8 * tj;
            if (tok < seq) y[(long long) tok * out + row] = acc[ri][tj];
        }
    }
}

// ================================================================ Q4_K / Q6_K INT8 Tensor-Core MMQ
// Ported from llama.cpp's INT8 Tensor-Core MMQ execution path (MIT License,
// Copyright (c) 2023-2026 The ggml authors). On sm_120 llama.cpp selects the
// Turing-MMA data layout for Q4_K and Q6_K (ggml_cuda_mmq_get_config_blackwell
// falls through to ggml_cuda_mmq_get_config_ampere; use_mma_data_layout is true
// for turing_mma_available(cc)):
//   Q4_K: ggml_cuda_mmq_load_tiles_q4_K + ggml_cuda_mmq_vec_dot_q8_1_q8_1_mma
//         + ggml_cuda_mmq_write_back_mma
//   Q6_K: ggml_cuda_mmq_load_tiles_q6_K + ggml_cuda_mmq_vec_dot_q6_K_q8_1_mma
//         + ggml_cuda_mmq_write_back_mma
// Upstream sources (llama.cpp @ eb25b7263):
//   ggml/src/ggml-cuda/mmq.cuh (tile/warp mapping, write_back_mma, mma config)
//   ggml/src/ggml-cuda/mmq-load-tiles.cuh (load_tiles_q4_K / load_tiles_q6_K)
//   ggml/src/ggml-cuda/mmq-vec-dot.cuh (vec_dot_q8_1_q8_1_mma / q6_K_mma)
//   ggml/src/ggml-cuda/mma.cuh (tile<16,8>, tile<8,8>, tile<16,4>, ldmatrix, mma)
//   ggml/src/ggml-cuda/quantize.cu (quantize_mmq_q8_1, DS4/D4 layouts)
//   ggml/src/ggml-common.h (block_q8_1_mmq, block_q4_K, block_q6_K)
// Configuration (one of the upstream CASE configs for Q4_K/Q6_K): I=128 output
// rows, J=64 tokens, 256 threads (8 warps), rows_per_warp=32, ntx=2, K iteration 256.
// Shared weight tile stride: Q8_1 layout 2*32 + 2*32/8 + 4 = 76 ints (64 int8
// qs ints + 8 half2 d*sc/-dmin*m), Q6_K layout 2*32 + 32/32 + 32/8 + 7 = 76 ints
// (64 int8 qs ints + float d + 4 int8-scale ints). Activation block_q8_1_mmq is
// 36 ints (4 scale/sum slots + 32 int8 qs ints) in layout [in/128][seq][36].

#define MMQ_MMA_I 128
#define MMQ_MMA_J 64
#define MMQ_MMA_NTX 2          // rows_per_warp / tile_C::I = 32 / 16 (upstream rows_per_warp for J>=48)
#define MMQ_MMA_ROWSPW 32
#define MMQ_MMA_TILE_NE_K 32
#define MMQ_MMA_Y_K 36
#define MMQ_MMA_STRIDE_Q8_1 76
#define MMQ_MMA_STRIDE_Q6_K 76
#define MMQ_MMA_SUM (MMQ_MMA_J * MMQ_MMA_I / 256)

// get_int_b2 from vecdotq.cuh: 2-byte aligned 32-bit read (Q6_K blocks are 210
// bytes, so odd blocks are only 2-byte aligned).
__device__ __forceinline__ int load_int_b2(const unsigned char* p, int i) {
    const unsigned short* p16 = (const unsigned short*) p;
    return (int) p16[2 * i] | ((int) p16[2 * i + 1] << 16);
}

// unpack_scales_q45_K from mmq-load-tiles.cuh. Equivalent to four
// scale_min_k4() calls for the ksc/ksc+2 sub-block groups.
__device__ __forceinline__ int unpack_scales_q45_K(const int* scales, int ksc) {
    return ((scales[(ksc & 1) + (ksc != 0 ? 1 : 0)] >> (4 * (ksc & (ksc >> 1)))) & 0x0F0F0F0F)
            | ((scales[ksc >> 1] >> (2 * (ksc & 1))) & 0x30303030);
}

// tile<16,8,int> (Turing/Ampere DATA_LAYOUT_I_MAJOR) from mma.cuh.
__device__ __forceinline__ int tile16x8_get_i(int l, int lane) {
    return ((l >> 1) * 8) + (lane >> 2);
}
__device__ __forceinline__ int tile16x8_get_j(int l, int lane) {
    return ((lane & 3) * 2) + (l & 1);
}

// load_ldmatrix<16,8> (mma.cuh): ldmatrix.x4.b16 of 16 rows x 8 int32.
__device__ __forceinline__ void mmq_ldmatrix_16x8(int* t, const int* xs0, int stride, int lane) {
    const int* xs = xs0 + (lane & 15) * stride + (lane >> 4) * 4;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(t[0]), "=r"(t[1]), "=r"(t[2]), "=r"(t[3])
        : "l"(xs));
}

// load_ldmatrix<16,4> (mma.cuh): ldmatrix.x2.b16 of 16 rows x 4 int32.
__device__ __forceinline__ void mmq_ldmatrix_16x4(int* t, const int* xs0, int stride, int lane) {
    const int* xs = xs0 + (lane & 15) * stride;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.b16 {%0, %1}, [%2];"
        : "=r"(t[0]), "=r"(t[1])
        : "l"(xs));
}

// mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 (mma.cuh, Ampere+).
__device__ __forceinline__ void mmq_mma_m16n8k32_s8(int* d, const int* a, const int* b) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 (mma.cuh, Turing/Ampere).
__device__ __forceinline__ void mmq_mma_m16n8k16_s8(int* d, const int* a, const int* b) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(b[0]));
}

// MMQ Q8_1 activation quantization (port of quantize_mmq_q8_1 in quantize.cu,
// grid over tokens x 4*128-element chunks). ds4 != 0 selects the DS4 layout
// used by Q4_K/Q5_K: half2(d, sum_raw_x) per 32-element block; ds4 == 0 selects
// D4 used by Q6_K: float d per 32-element block. Output layout is
// [in/128][seq][36 ints] == block_q8_1_mmq with 128 int8 qs + 4 header slots.
extern "C" __global__ void quantize_x_mmq_q8_1(
        const float* __restrict__ x,
        int* __restrict__ y,
        int in, int seq, int ds4) {
    const int g = blockIdx.y * 128 + threadIdx.x; // float4 index within a token row
    const int n4 = in >> 2;
    if (g >= n4) return;
    const int token = blockIdx.x;
    const float4 xi = ((const float4*) x)[(long long) token * n4 + g];
    float amax = fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    float sum = 0.0f;
    if (ds4) {
        sum = xi.x + xi.y + xi.z + xi.w;
        sum += __shfl_xor_sync(0xffffffffu, sum, 4);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    }
    const float d_inv = (amax == 0.0f) ? 0.0f : 127.0f / amax;
    const float d = (amax == 0.0f) ? 0.0f : 1.0f / d_inv;
    int q0 = 0, q1 = 0, q2 = 0, q3 = 0;
    if (amax != 0.0f) {
        q0 = (int) roundf(xi.x * d_inv);
        q1 = (int) roundf(xi.y * d_inv);
        q2 = (int) roundf(xi.z * d_inv);
        q3 = (int) roundf(xi.w * d_inv);
    }
    const int k_block = g >> 5;
    const long long base = ((long long) k_block * seq + token) * MMQ_MMA_Y_K;
    char4 q;
    q.x = (char) q0;
    q.y = (char) q1;
    q.z = (char) q2;
    q.w = (char) q3;
    ((char4*) (y + base + 4))[g & 31] = q;
    if ((g & 7) == 0) {
        const int slot = (g >> 3) & 3;
        if (ds4) {
            y[base + slot] = (int) ((unsigned) f32_to_f16(d)
                    | ((unsigned) f32_to_f16(sum) << 16));
        } else {
            ((float*) y)[base + slot] = d;
        }
    }
}

// Fused SwiGLU activation + MMQ Q8_1 activation quantization for the FFN down
// projection. Replaces a silu_mul kernel writing h[seq][dff] followed by
// quantize_x_mmq_q8_1 reading it back (saves a global round-trip and launch).
__device__ __forceinline__ float silu_mul_fast(float g, float u) {
    float e;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(g * -1.4426950216293335f));
    float r;
    asm("rcp.rn.f32 %0, %1;" : "=f"(r) : "f"(1.0f + e));
    return g * r * u;
}

extern "C" __global__ void silu_mul_quantize_mmq(
        const float* __restrict__ gate,
        const float* __restrict__ up,
        int* __restrict__ y,
        int in, int seq, int ds4) {
    const int g = blockIdx.y * 128 + threadIdx.x;
    const int n4 = in >> 2;
    if (g >= n4) return;
    const int token = blockIdx.x;
    const long long off = (long long) token * n4 + g;
    const float4 gv = ((const float4*) gate)[off];
    const float4 uv = ((const float4*) up)[off];
    float x0 = silu_mul_fast(gv.x, uv.x);
    float x1 = silu_mul_fast(gv.y, uv.y);
    float x2 = silu_mul_fast(gv.z, uv.z);
    float x3 = silu_mul_fast(gv.w, uv.w);
    float amax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    float sum = 0.0f;
    if (ds4) {
        sum = x0 + x1 + x2 + x3;
        sum += __shfl_xor_sync(0xffffffffu, sum, 4);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    }
    const float d_inv = (amax == 0.0f) ? 0.0f : 127.0f / amax;
    const float d = (amax == 0.0f) ? 0.0f : 1.0f / d_inv;
    int q0 = 0, q1 = 0, q2 = 0, q3 = 0;
    if (amax != 0.0f) {
        q0 = (int) roundf(x0 * d_inv);
        q1 = (int) roundf(x1 * d_inv);
        q2 = (int) roundf(x2 * d_inv);
        q3 = (int) roundf(x3 * d_inv);
    }
    const int k_block = g >> 5;
    const long long base = ((long long) k_block * seq + token) * MMQ_MMA_Y_K;
    char4 q;
    q.x = (char) q0; q.y = (char) q1; q.z = (char) q2; q.w = (char) q3;
    ((char4*) (y + base + 4))[g & 31] = q;
    if ((g & 7) == 0) {
        const int slot = (g >> 3) & 3;
        if (ds4) {
            y[base + slot] = (int) ((unsigned) f32_to_f16(d)
                    | ((unsigned) f32_to_f16(sum) << 16));
        } else {
            ((float*) y)[base + slot] = d;
        }
    }
}

// Load one 128-element Q8_1 MMQ activation chunk (J tokens x 36 ints) into
// shared memory. Tokens >= seq are zero-filled (bounds handled in write-back).
template <int J>
__device__ __forceinline__ void mmq_load_y_tile(
        const int* __restrict__ yq, int* __restrict__ sY,
        int kBlock, int jBase, int seq) {
    const int* src = yq + ((long long) kBlock * seq + jBase) * MMQ_MMA_Y_K;
    for (int l = threadIdx.x; l < J * MMQ_MMA_Y_K; l += 256) {
        const int j = l / MMQ_MMA_Y_K;
        sY[l] = (jBase + j < seq) ? src[l] : 0;
    }
}

// ggml_cuda_mmq_load_tiles_q4_K (Turing/Ampere MMA branch).
__device__ __forceinline__ void mmq_load_w_q4_k(
        const unsigned char* __restrict__ w, int* __restrict__ sW,
        int iBase, int out, int kb, int inBlocks) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int stride = MMQ_MMA_STRIDE_Q8_1;
    // qs: one warp per row (32 lanes load the 32 qs ints), 8 rows per iteration.
    for (int i0 = 0; i0 < MMQ_MMA_I; i0 += 8) {
        const int local = i0 + warp;
        const int row = (iBase + local < out) ? (iBase + local) : (out - 1);
        const unsigned char* blk = w + ((long long) row * inBlocks + kb) * 144;
        const int qs0 = ((const int*) (blk + 16))[lane];
        const int base = local * stride + 16 * (lane >> 3) + (lane & 7);
        sW[base + 0] = (qs0 >> 0) & 0x0F0F0F0F;
        sW[base + 8] = (qs0 >> 4) & 0x0F0F0F0F;
    }
    // dm/scales: 8 warps x 16 rows = 128 rows; lane/2 selects the row,
    // lane%2 selects scale groups 0..3 or 4..7; stored as half2(d*sc, -dmin*m).
    {
        const int local = warp * 16 + (lane >> 1);
        const int ksc = lane & 1;
        const int row = (iBase + local < out) ? (iBase + local) : (out - 1);
        const unsigned char* blk = w + ((long long) row * inBlocks + kb) * 144;
        const int* scales = (const int*) (blk + 4);
        const int sc32 = unpack_scales_q45_K(scales, ksc);
        const int m32 = unpack_scales_q45_K(scales, ksc + 2);
        const float d = load_f16(blk);
        const float dmin = load_f16(blk + 2);
        const int base = local * stride + 64 + 4 * ksc;
#pragma unroll
        for (int l = 0; l < 4; l++) {
            const float scv = (float) ((sc32 >> (8 * l)) & 0xFF);
            const float mv = (float) ((m32 >> (8 * l)) & 0xFF);
            const unsigned short h0 = f32_to_f16(d * scv);
            const unsigned short h1 = f32_to_f16(-dmin * mv);
            sW[base + l] = (int) ((unsigned) h0 | ((unsigned) h1 << 16));
        }
    }
}

// ggml_cuda_mmq_load_tiles_q6_K (Turing/Ampere MMA branch).
__device__ __forceinline__ void mmq_load_w_q6_k(
        const unsigned char* __restrict__ w, int* __restrict__ sW,
        int iBase, int out, int kb, int inBlocks) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int stride = MMQ_MMA_STRIDE_Q6_K;
    // ql (low nibbles) + qh (high 2 bits) -> signed 6-bit int8 (q - 32) in
    // logical K order, 64 ints per row.
    for (int i0 = 0; i0 < MMQ_MMA_I; i0 += 8) {
        const int local = i0 + warp;
        const int row = (iBase + local < out) ? (iBase + local) : (out - 1);
        const unsigned char* blk = w + ((long long) row * inBlocks + kb) * 210;
        const int txi = lane;
        const int ql = load_int_b2(blk, txi);
        const int ql0 = (ql >> 0) & 0x0F0F0F0F;
        const int ql1 = (ql >> 4) & 0x0F0F0F0F;
        const int qh = load_int_b2(blk + 128, 8 * (txi >> 4) + (txi & 7));
        const int sh = (txi & 0x08) >> 2;
        const int qh0 = ((qh >> sh) << 4) & 0x30303030;
        const int qh1 = (qh >> sh) & 0x30303030;
        const int kq0 = 2 * txi - (txi & 15);
        sW[local * stride + kq0] = (int) __vsubss4((unsigned) (ql0 | qh0), 0x20202020u);
        sW[local * stride + kq0 + 16] = (int) __vsubss4((unsigned) (ql1 | qh1), 0x20202020u);
    }
    // x_df: superblock scale d (float) at row offset 64.
    if (threadIdx.x < MMQ_MMA_I) {
        const int local = threadIdx.x;
        const int row = (iBase + local < out) ? (iBase + local) : (out - 1);
        const unsigned char* blk = w + ((long long) row * inBlocks + kb) * 210;
        ((float*) sW)[local * stride + 64] = load_f16(blk + 208);
    }
    // x_sc: 16 int8 scales (4 ints) at row offset 65..68.
    for (int i0 = 0; i0 < MMQ_MMA_I; i0 += 64) {
        const int local = (i0 + warp * 8 + (lane >> 2)) & 127;
        const int row = (iBase + local < out) ? (iBase + local) : (out - 1);
        const unsigned char* blk = w + ((long long) row * inBlocks + kb) * 210;
        const int slot = lane & 3;
        sW[local * stride + 65 + slot] = load_int_b2(blk + 192, slot);
    }
}

// ggml_cuda_mmq_vec_dot_q8_1_q8_1_mma (Turing branch, ntx=2).
template <int J>
__device__ __forceinline__ void mmq_vec_dot_q4_k_mma(
        const int* __restrict__ x, const int* __restrict__ y,
        float* __restrict__ sum, int k00, int lane, int warp) {
    constexpr int ntx = MMQ_MMA_NTX;
    const int stride = MMQ_MMA_STRIDE_Q8_1;
    const int* x_qs = x;
    const int* x_dm = x + 64;
    const int* y_adj = y + (warp % ntx) * (8 * MMQ_MMA_Y_K);
    const int* y_qs = y_adj + 4;
    const int* y_dm = y_adj;
    const int i0 = (warp / ntx) * MMQ_MMA_ROWSPW;

    int A[ntx][4][4];
    int dmW[ntx][2][4];
#pragma unroll
    for (int n = 0; n < ntx; n++) {
#pragma unroll
        for (int ki = 0; ki < 4; ki++) {
            const int k0 = k00 + ki * 8;
            mmq_ldmatrix_16x8(A[n][ki], x_qs + (i0 + n * 16) * stride + k0, stride, lane);
        }
#pragma unroll
        for (int l = 0; l < 2; l++) {
            const int i = i0 + n * 16 + tile16x8_get_i(2 * l, lane);
#pragma unroll
            for (int ki = 0; ki < 4; ki++) {
                const int k0 = k00 + ki * 8;
                dmW[n][l][ki] = x_dm[i * stride + (k0 >> 3)];
            }
        }
    }
#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx * 8) {
#pragma unroll
        for (int ki = 0; ki < 4; ki++) {
            const int* bptr = y_qs + j0 * MMQ_MMA_Y_K + ki * 8;
            int B[2];
            B[0] = bptr[(lane >> 2) * MMQ_MMA_Y_K + (lane & 3)];
            B[1] = bptr[(lane >> 2) * MMQ_MMA_Y_K + 4 + (lane & 3)];
            const int d0 = y_dm[(j0 + tile16x8_get_j(0, lane)) * MMQ_MMA_Y_K + ki];
            const int d1 = y_dm[(j0 + tile16x8_get_j(1, lane)) * MMQ_MMA_Y_K + ki];
            const float dsBx0 = h2f((unsigned short) (d0 & 0xFFFF));
            const float dsBy0 = h2f((unsigned short) ((d0 >> 16) & 0xFFFF));
            const float dsBx1 = h2f((unsigned short) (d1 & 0xFFFF));
            const float dsBy1 = h2f((unsigned short) ((d1 >> 16) & 0xFFFF));
#pragma unroll
            for (int n = 0; n < ntx; n++) {
                int C[4] = {0, 0, 0, 0};
                mmq_mma_m16n8k32_s8(C, A[n][ki], B);
#pragma unroll
                for (int l = 0; l < 4; l++) {
                    const int idx = ((j0 >> 3) + n) * 4 + l;
                    const bool col1 = (l & 1) != 0;
                    const float dsBx = col1 ? dsBx1 : dsBx0;
                    const float dsBy = col1 ? dsBy1 : dsBy0;
                    const int dw = dmW[n][l >> 1][ki];
                    const float dmAx = h2f((unsigned short) (dw & 0xFFFF));
                    const float dmAy = h2f((unsigned short) ((dw >> 16) & 0xFFFF));
                    sum[idx] += dmAx * dsBx * (float) C[l];
                    sum[idx] += dmAy * dsBy;
                }
            }
        }
    }
}

// ggml_cuda_mmq_vec_dot_q6_K_q8_1_mma (Turing branch, ntx=2).
template <int J>
__device__ __forceinline__ void mmq_vec_dot_q6_k_mma(
        const int* __restrict__ x, const int* __restrict__ y,
        float* __restrict__ sum, int k00, int lane, int warp) {
    constexpr int ntx = MMQ_MMA_NTX;
    const int stride = MMQ_MMA_STRIDE_Q6_K;
    const int* x_qs = x;
    const float* x_df = (const float*) (x + 64);
    const int* x_sc = x + 65;
    const int* y_adj = y + (warp % ntx) * (8 * MMQ_MMA_Y_K);
    const int* y_qs = y_adj + 4;
    const float* y_df = (const float*) y_adj;
    const int i0 = (warp / ntx) * MMQ_MMA_ROWSPW;

    int A[ntx][8][2];
    int scP[ntx][2][2];
    float dA[ntx][2];
#pragma unroll
    for (int n = 0; n < ntx; n++) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_MMA_TILE_NE_K; k01 += 8) {
            const int k0 = k00 + k01;
            const int ai = k01 >> 2;
            mmq_ldmatrix_16x4(A[n][ai + 0], x_qs + (i0 + n * 16) * stride + (k0 + 0), stride, lane);
            mmq_ldmatrix_16x4(A[n][ai + 1], x_qs + (i0 + n * 16) * stride + (k0 + 4), stride, lane);
        }
#pragma unroll
        for (int l = 0; l < 2; l++) {
            const int i = i0 + n * 16 + tile16x8_get_i(2 * l, lane);
#pragma unroll
            for (int g = 0; g < 2; g++) {
                const int k0 = k00 + g * 16;
                scP[n][l][g] = x_sc[i * stride + (k0 >> 4)];
            }
            dA[n][l] = x_df[i * stride];
        }
    }
#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx * 8) {
        float tmp[ntx][4];
#pragma unroll
        for (int n = 0; n < ntx; n++)
#pragma unroll
            for (int l = 0; l < 4; l++) tmp[n][l] = 0.0f;
#pragma unroll
        for (int k01 = 0; k01 < MMQ_MMA_TILE_NE_K; k01 += 8) {
            const int ai = k01 >> 2;
            const int* b0p = y_qs + j0 * MMQ_MMA_Y_K + 0 + k01;
            const int* b1p = y_qs + j0 * MMQ_MMA_Y_K + 4 + k01;
            int B0[1];
            int B1[1];
            B0[0] = b0p[(lane >> 2) * MMQ_MMA_Y_K + (lane & 3)];
            B1[0] = b1p[(lane >> 2) * MMQ_MMA_Y_K + (lane & 3)];
            const float dB0 = y_df[(j0 + tile16x8_get_j(0, lane)) * MMQ_MMA_Y_K + (k01 >> 3)];
            const float dB1 = y_df[(j0 + tile16x8_get_j(1, lane)) * MMQ_MMA_Y_K + (k01 >> 3)];
#pragma unroll
            for (int n = 0; n < ntx; n++) {
                int C0[4] = {0, 0, 0, 0};
                int C1[4] = {0, 0, 0, 0};
                mmq_mma_m16n8k16_s8(C0, A[n][ai + 0], B0);
                mmq_mma_m16n8k16_s8(C1, A[n][ai + 1], B1);
                const int scGroup = k01 >> 4;
                const int scShift = ((k01 >> 3) & 1) * 16;
#pragma unroll
                for (int l = 0; l < 4; l++) {
                    const int sp = scP[n][l >> 1][scGroup];
                    const int s0 = (int) (signed char) ((sp >> scShift) & 0xFF);
                    const int s1 = (int) (signed char) ((sp >> (scShift + 8)) & 0xFF);
                    const int t = C0[l] * s0 + C1[l] * s1;
                    tmp[n][l] += (float) t * ((l & 1) ? dB1 : dB0);
                }
            }
        }
#pragma unroll
        for (int n = 0; n < ntx; n++)
#pragma unroll
            for (int l = 0; l < 4; l++) {
                sum[((j0 >> 3) + n) * 4 + l] += tmp[n][l] * dA[n][l >> 1];
            }
    }
}

// ggml_cuda_mmq_write_back_mma (ntx=2). ADD accumulates into an existing
// residual destination (eliminates a separate add_inplace launch/pass).
template <int J, bool ADD>
__device__ __forceinline__ void mmq_write_back_mma(
        const float* __restrict__ sum, float* __restrict__ dst,
        int iBase, int jBase, int out, int seq, int lane, int warp) {
    constexpr int ntx = MMQ_MMA_NTX;
    const int i0 = (warp / ntx) * (ntx * 16);
#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx * 8) {
#pragma unroll
        for (int n = 0; n < ntx; n++) {
#pragma unroll
            for (int l = 0; l < 4; l++) {
                const int j = jBase + j0 + (warp % ntx) * 8 + tile16x8_get_j(l, lane);
                const int i = iBase + i0 + n * 16 + tile16x8_get_i(l, lane);
                if (j < seq && i < out) {
                    long long idx = (long long) j * out + i;
                    float v = sum[((j0 >> 3) + n) * 4 + l];
                    if (ADD) {
                        dst[idx] += v;
                    } else {
                        dst[idx] = v;
                    }
                }
            }
        }
    }
}

template <int J, bool ADD = false>
__device__ __forceinline__ void gemm_q4_k_mmq_mma_impl(
        const int* __restrict__ yq,
        const unsigned char* __restrict__ w,
        float* __restrict__ y,
        int in, int out, int seq, int* smem_mma) {
    int* sY = smem_mma;
    int* sW = smem_mma + J * MMQ_MMA_Y_K;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int iBase = blockIdx.x * MMQ_MMA_I;
    const int jBase = blockIdx.y * J;
    const int inBlocks = in >> 8;
    float sum[J * MMQ_MMA_I / 256];
#pragma unroll
    for (int i = 0; i < J * MMQ_MMA_I / 256; i++) sum[i] = 0.0f;
    for (int kb = 0; kb < inBlocks; kb++) {
        mmq_load_w_q4_k(w, sW, iBase, out, kb, inBlocks);
        mmq_load_y_tile<J>(yq, sY, 2 * kb + 0, jBase, seq);
        __syncthreads();
        mmq_vec_dot_q4_k_mma<J>(sW, sY, sum, 0, lane, warp);
        __syncthreads();
        mmq_load_y_tile<J>(yq, sY, 2 * kb + 1, jBase, seq);
        __syncthreads();
        mmq_vec_dot_q4_k_mma<J>(sW, sY, sum, 32, lane, warp);
        __syncthreads();
    }
    mmq_write_back_mma<J, ADD>(sum, y, iBase, jBase, out, seq, lane, warp);
}

template <int J, bool ADD = false>
__device__ __forceinline__ void gemm_q6_k_mmq_mma_impl(
        const int* __restrict__ yq,
        const unsigned char* __restrict__ w,
        float* __restrict__ y,
        int in, int out, int seq, int* smem_mma) {
    int* sY = smem_mma;
    int* sW = smem_mma + J * MMQ_MMA_Y_K;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int iBase = blockIdx.x * MMQ_MMA_I;
    const int jBase = blockIdx.y * J;
    const int inBlocks = in >> 8;
    float sum[J * MMQ_MMA_I / 256];
#pragma unroll
    for (int i = 0; i < J * MMQ_MMA_I / 256; i++) sum[i] = 0.0f;
    for (int kb = 0; kb < inBlocks; kb++) {
        mmq_load_w_q6_k(w, sW, iBase, out, kb, inBlocks);
        mmq_load_y_tile<J>(yq, sY, 2 * kb + 0, jBase, seq);
        __syncthreads();
        mmq_vec_dot_q6_k_mma<J>(sW, sY, sum, 0, lane, warp);
        __syncthreads();
        mmq_load_y_tile<J>(yq, sY, 2 * kb + 1, jBase, seq);
        __syncthreads();
        mmq_vec_dot_q6_k_mma<J>(sW, sY, sum, 32, lane, warp);
        __syncthreads();
    }
    mmq_write_back_mma<J, ADD>(sum, y, iBase, jBase, out, seq, lane, warp);
}

extern "C" __global__ void __launch_bounds__(256, 2) gemm_q4_k_mmq_mma(
        const int* __restrict__ yq,
        const unsigned char* __restrict__ w,
        float* __restrict__ y,
        int in, int out, int seq) {
    extern __shared__ int smem_mma[];
    gemm_q4_k_mmq_mma_impl<64>(yq, w, y, in, out, seq, smem_mma);
}

extern "C" __global__ void __launch_bounds__(256, 2) gemm_q6_k_mmq_mma(
        const int* __restrict__ yq,
        const unsigned char* __restrict__ w,
        float* __restrict__ y,
        int in, int out, int seq) {
    extern __shared__ int smem_mma[];
    gemm_q6_k_mmq_mma_impl<64>(yq, w, y, in, out, seq, smem_mma);
}

extern "C" __global__ void __launch_bounds__(256, 2) gemm_q4_k_mmq_mma_add(
        const int* __restrict__ yq,
        const unsigned char* __restrict__ w,
        float* __restrict__ y,
        int in, int out, int seq) {
    extern __shared__ int smem_mma[];
    gemm_q4_k_mmq_mma_impl<64, true>(yq, w, y, in, out, seq, smem_mma);
}

extern "C" __global__ void __launch_bounds__(256, 2) gemm_q6_k_mmq_mma_add(
        const int* __restrict__ yq,
        const unsigned char* __restrict__ w,
        float* __restrict__ y,
        int in, int out, int seq) {
    extern __shared__ int smem_mma[];
    gemm_q6_k_mmq_mma_impl<64, true>(yq, w, y, in, out, seq, smem_mma);
}


// ---------------------------------------------------------------------------
// Stream-K work partitioning for the MMQ MMA prefill GEMM (J=64 config).
// Port of llama.cpp ggml/src/ggml-cuda/mmq.cuh: mul_mat_q stream-k branch,
// mul_mat_q_process_tile, and mul_mat_q_stream_k_fixup. Tiles are ordered as
// (output tile it, token tile jt) in continuous K-block space; when the tiled
// grid under-fills the device (tile efficiency < 90%), blocks are assigned
// contiguous slices of total (tile, K-block) work so all SMs stay busy. Partial
// results at block boundaries are accumulated through tmp_fixup and combined by
// the fixup kernel. The launch decision mirrors launch_mul_mat_q in mmq.cuh,
// parameterized by resident block capacity (nsm * occupancy).
// ---------------------------------------------------------------------------

template <int J>
__device__ __forceinline__ void mmq_write_back_fixup_mma(
        const float* __restrict__ sum, float* __restrict__ tmp,
        int lane, int warp) {
    constexpr int ntx = MMQ_MMA_NTX;
    const int i0 = (warp / ntx) * (ntx * 16);
#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx * 8) {
#pragma unroll
        for (int n = 0; n < ntx; n++) {
#pragma unroll
            for (int l = 0; l < 4; l++) {
                const int j = j0 + (warp % ntx) * 8 + tile16x8_get_j(l, lane);
                const int i = i0 + n * 16 + tile16x8_get_i(l, lane);
                tmp[(long long) j * MMQ_MMA_I + i] = sum[((j0 >> 3) + n) * 4 + l];
            }
        }
    }
}

template <int J, bool ADD, bool FIXUP>
__device__ __forceinline__ void gemm_q4_k_mmq_mma_tile(
        const int* __restrict__ yq,
        const unsigned char* __restrict__ w,
        float* __restrict__ y,
        float* __restrict__ tmp_fixup,
        int in, int out, int seq,
        int iBase, int jBase, int kbStart, int kbStop,
        int* smem_mma) {
    int* sY = smem_mma;
    int* sW = smem_mma + J * MMQ_MMA_Y_K;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int inBlocks = in >> 8;
    float sum[J * MMQ_MMA_I / 256];
#pragma unroll
    for (int i = 0; i < J * MMQ_MMA_I / 256; i++) sum[i] = 0.0f;
    for (int kb = kbStart; kb < kbStop; kb++) {
        mmq_load_w_q4_k(w, sW, iBase, out, kb, inBlocks);
        mmq_load_y_tile<J>(yq, sY, 2 * kb + 0, jBase, seq);
        __syncthreads();
        mmq_vec_dot_q4_k_mma<J>(sW, sY, sum, 0, lane, warp);
        __syncthreads();
        mmq_load_y_tile<J>(yq, sY, 2 * kb + 1, jBase, seq);
        __syncthreads();
        mmq_vec_dot_q4_k_mma<J>(sW, sY, sum, 32, lane, warp);
        __syncthreads();
    }
    if (FIXUP) {
        mmq_write_back_fixup_mma<J>(sum, tmp_fixup + (long long) blockIdx.x * (J * MMQ_MMA_I), lane, warp);
    } else {
        mmq_write_back_mma<J, ADD>(sum, y, iBase, jBase, out, seq, lane, warp);
    }
}

template <int J, bool ADD, bool FIXUP>
__device__ __forceinline__ void gemm_q6_k_mmq_mma_tile(
        const int* __restrict__ yq,
        const unsigned char* __restrict__ w,
        float* __restrict__ y,
        float* __restrict__ tmp_fixup,
        int in, int out, int seq,
        int iBase, int jBase, int kbStart, int kbStop,
        int* smem_mma) {
    int* sY = smem_mma;
    int* sW = smem_mma + J * MMQ_MMA_Y_K;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int inBlocks = in >> 8;
    float sum[J * MMQ_MMA_I / 256];
#pragma unroll
    for (int i = 0; i < J * MMQ_MMA_I / 256; i++) sum[i] = 0.0f;
    for (int kb = kbStart; kb < kbStop; kb++) {
        mmq_load_w_q6_k(w, sW, iBase, out, kb, inBlocks);
        mmq_load_y_tile<J>(yq, sY, 2 * kb + 0, jBase, seq);
        __syncthreads();
        mmq_vec_dot_q6_k_mma<J>(sW, sY, sum, 0, lane, warp);
        __syncthreads();
        mmq_load_y_tile<J>(yq, sY, 2 * kb + 1, jBase, seq);
        __syncthreads();
        mmq_vec_dot_q6_k_mma<J>(sW, sY, sum, 32, lane, warp);
        __syncthreads();
    }
    if (FIXUP) {
        mmq_write_back_fixup_mma<J>(sum, tmp_fixup + (long long) blockIdx.x * (J * MMQ_MMA_I), lane, warp);
    } else {
        mmq_write_back_mma<J, ADD>(sum, y, iBase, jBase, out, seq, lane, warp);
    }
}

template <int J, bool ADD, bool Q6>
__device__ __forceinline__ void gemm_mmq_mma_stream_k_impl(
        const int* __restrict__ yq,
        const unsigned char* __restrict__ w,
        float* __restrict__ y,
        float* __restrict__ tmp_fixup,
        int in, int out, int seq,
        int* smem_mma) {
    const int inBlocks = in >> 8;
    const int nty = (out + MMQ_MMA_I - 1) / MMQ_MMA_I;
    const int ntx = (seq + J - 1) / J;
    const int ntiles = nty * ntx;
    const long long totalK = (long long) ntiles * inBlocks;
    int kbc = (int) ((long long) blockIdx.x * totalK / gridDim.x);
    int kbc_stop = (int) ((long long) (blockIdx.x + 1) * totalK / gridDim.x);
    int kb0_start = kbc - (kbc / inBlocks) * inBlocks;
    int remaining = kbc_stop - kbc;
    int kb0_stop = kb0_start + remaining;
    if (kb0_stop > inBlocks) kb0_stop = inBlocks;
    while (kbc < kbc_stop && kb0_stop == inBlocks) {
        const int tile = kbc / inBlocks;
        const int it = tile / ntx;
        const int jt = tile - it * ntx;
        if (Q6) {
            gemm_q6_k_mmq_mma_tile<J, ADD, false>(yq, w, y, tmp_fixup,
                    in, out, seq, it * MMQ_MMA_I, jt * J, kb0_start, kb0_stop, smem_mma);
        } else {
            gemm_q4_k_mmq_mma_tile<J, ADD, false>(yq, w, y, tmp_fixup,
                    in, out, seq, it * MMQ_MMA_I, jt * J, kb0_start, kb0_stop, smem_mma);
        }
        kbc += inBlocks;
        kbc -= kbc % inBlocks;
        kb0_start = 0;
        kb0_stop = kbc_stop - kbc;
        if (kb0_stop > inBlocks) kb0_stop = inBlocks;
    }
    if (kbc >= kbc_stop) return;
    const int tile = kbc / inBlocks;
    const int it = tile / ntx;
    const int jt = tile - it * ntx;
    if (Q6) {
        gemm_q6_k_mmq_mma_tile<J, ADD, true>(yq, w, y, tmp_fixup,
                in, out, seq, it * MMQ_MMA_I, jt * J, kb0_start, kb0_stop, smem_mma);
    } else {
        gemm_q4_k_mmq_mma_tile<J, ADD, true>(yq, w, y, tmp_fixup,
                in, out, seq, it * MMQ_MMA_I, jt * J, kb0_start, kb0_stop, smem_mma);
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) gemm_q4_k_mmq_mma_stream_k(
        const int* __restrict__ yq,
        const unsigned char* __restrict__ w,
        float* __restrict__ y,
        float* __restrict__ tmp_fixup,
        int in, int out, int seq) {
    extern __shared__ int smem_mma[];
    gemm_mmq_mma_stream_k_impl<64, false, false>(yq, w, y, tmp_fixup, in, out, seq, smem_mma);
}

extern "C" __global__ void __launch_bounds__(256, 2) gemm_q6_k_mmq_mma_stream_k(
        const int* __restrict__ yq,
        const unsigned char* __restrict__ w,
        float* __restrict__ y,
        float* __restrict__ tmp_fixup,
        int in, int out, int seq) {
    extern __shared__ int smem_mma[];
    gemm_mmq_mma_stream_k_impl<64, false, true>(yq, w, y, tmp_fixup, in, out, seq, smem_mma);
}

extern "C" __global__ void __launch_bounds__(256, 2) gemm_q4_k_mmq_mma_stream_k_add(
        const int* __restrict__ yq,
        const unsigned char* __restrict__ w,
        float* __restrict__ y,
        float* __restrict__ tmp_fixup,
        int in, int out, int seq) {
    extern __shared__ int smem_mma[];
    gemm_mmq_mma_stream_k_impl<64, true, false>(yq, w, y, tmp_fixup, in, out, seq, smem_mma);
}

extern "C" __global__ void __launch_bounds__(256, 2) gemm_q6_k_mmq_mma_stream_k_add(
        const int* __restrict__ yq,
        const unsigned char* __restrict__ w,
        float* __restrict__ y,
        float* __restrict__ tmp_fixup,
        int in, int out, int seq) {
    extern __shared__ int smem_mma[];
    gemm_mmq_mma_stream_k_impl<64, true, true>(yq, w, y, tmp_fixup, in, out, seq, smem_mma);
}

// mul_mat_q_stream_k_fixup (mmq.cuh). Combines partial tile results written to
// tmp_fixup by preceding stream-k blocks into the destination tile. Each block
// handles one I=128 x J=64 tile via 4 warp-sized column slices (blockIdx.y) and
// 4 row groups (threadIdx.y), matching upstream's nwarps = block_warps / 2.
extern "C" __global__ void __launch_bounds__(128) gemm_mmq_stream_k_fixup(
        const float* __restrict__ tmp_fixup,
        float* __restrict__ y,
        int in, int out, int seq) {
    constexpr int J = MMQ_MMA_J;
    constexpr int I = MMQ_MMA_I;
    constexpr int FIX_WARPS = 4;
    const int iLocal = blockIdx.y * 32 + threadIdx.x;
    const int wy = threadIdx.y;
    const int inBlocks = in >> 8;
    const int nty = (out + I - 1) / I;
    const int ntx = (seq + J - 1) / J;
    const int totalK = nty * ntx * inBlocks;
    int kbc0 = (int) ((long long) blockIdx.x * totalK / gridDim.x);
    int kbc0_stop = (int) ((long long) (blockIdx.x + 1) * totalK / gridDim.x);
    if (kbc0 == kbc0_stop) return;
    const int tile0 = kbc0 / inBlocks;
    const int off0 = kbc0 - tile0 * inBlocks;
    if (off0 == 0) return;
    const int stopTile = kbc0_stop / inBlocks;
    const int stopOff = kbc0_stop - stopTile * inBlocks;
    if (tile0 == stopTile && stopOff != 0) return;
    float sum[J / FIX_WARPS];
#pragma unroll
    for (int i = 0; i < J / FIX_WARPS; i++) sum[i] = 0.0f;
    bool any_fixup = false;
    int bidx = blockIdx.x - 1;
    int kbc_stop = kbc0;
    while (bidx >= 0) {
        int kbc = (int) ((long long) bidx * totalK / gridDim.x);
        if (kbc == kbc_stop) {
            bidx--;
            kbc_stop = kbc;
            continue;
        }
        any_fixup = true;
#pragma unroll
        for (int j0 = 0; j0 < J; j0 += FIX_WARPS) {
            const int j = j0 + wy;
            sum[j0 / FIX_WARPS] += tmp_fixup[(long long) bidx * (J * I)
                    + (long long) j * I + iLocal];
        }
        const int prevTile = kbc / inBlocks;
        const int prevOff = kbc - prevTile * inBlocks;
        if (prevOff == 0 || prevTile < tile0) break;
        bidx--;
        kbc_stop = kbc;
    }
    if (!any_fixup) return;
    const int it = tile0 / ntx;
    const int jt = tile0 - it * ntx;
    const int iBase = it * I;
    const int jBase = jt * J;
    if (iBase + iLocal >= out) return;
#pragma unroll
    for (int j0 = 0; j0 < J; j0 += FIX_WARPS) {
        const int j = j0 + wy;
        if (jBase + j >= seq) break;
        y[(long long) (jBase + j) * out + (iBase + iLocal)] += sum[j0 / FIX_WARPS];
    }
}

// ---------------------------------------------------------------------------
// MMVQ: quantized matrix-vector kernels for decode, ported from llama.cpp:
//   ggml/src/ggml-cuda/quantize.cu  (quantize_q8_1 / quantize_row_q8_1_cuda)
//   ggml/src/ggml-cuda/mmvq.cu      (mul_mat_vec_q, ncols_dst=1, generic
//                                    table: 4 warps/block, 1 row/block,
//                                    fused GLU path)
//   ggml/src/ggml-cuda/vecdotq.cuh  (vec_dot_q4_K_q8_1, vec_dot_q6_K_q8_1,
//                                    _impl_vmmq / _impl_mmvq)
// Block formats are the existing GGUF Q4_K (144 B) / Q6_K (210 B) and the
// upstream activation format block_q8_1 (36 B: half2(d,sum) + 32 int8 qs).
// ---------------------------------------------------------------------------

#define MMVQ_Q8_1_INTS 9
#define MMVQ_Q8_1_BYTES 36

// quantize_q8_1: one warp quantizes one 32-value block; blockDim=256 (8 warps),
// grid=in/256 (contiguous single-token activation, in % 256 == 0).
extern "C" __global__ void quantize_q8_1_decode(
        const float* __restrict__ x,
        int* __restrict__ y,
        int in) {
    const int i0 = blockIdx.x * 256 + threadIdx.x;
    if (i0 >= in) return;
    const int lane = threadIdx.x & 31;
    const float xi = x[i0];
    float amax = fabsf(xi);
    float sum = xi;
    amax = warp_reduce_max_all(amax);
    sum = warp_reduce_sum_all(sum);
    const float d = amax / 127.0f;
    const int qv = (amax == 0.0f) ? 0 : (int) roundf(xi / d);
    const int blockIndex = i0 >> 5;
    ((signed char*) y)[blockIndex * MMVQ_Q8_1_BYTES + 4 + lane] = (signed char) qv;
    if (lane == 0) {
        const unsigned int hd = (unsigned int) f32_to_f16(d);
        const unsigned int hs = (unsigned int) f32_to_f16(sum);
        ((unsigned int*) y)[blockIndex * MMVQ_Q8_1_INTS] = hd | (hs << 16);
    }
}

// vec_dot_q4_K_q8_1 (vecdotq.cuh), MMVQ variant with 2 int32 weight words and
// block_q8_1 activation chunks. y8 points to the Q8_1 buffer base; kbx is the
// 256-element superblock index.
__device__ __forceinline__ float vec_dot_q4_K_q8_1_mmvq(
        const unsigned char* __restrict__ blk,
        const int* __restrict__ y8,
        int kbx, int iqs) {
    const int* yb = y8 + (long long) kbx * 8 * MMVQ_Q8_1_INTS;
    int v[2];
    int u[4];
    float d8[2];
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int* q4 = (const int*) (blk + 16 + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    v[0] = q4[0];
    v[1] = q4[4];
    const unsigned short* scales = (const unsigned short*) (blk + 4);
    unsigned short aux[2];
    const int j = bq8_offset / 2;
    if (j < 2) {
        aux[0] = scales[j + 0] & 0x3f3f;
        aux[1] = scales[j + 2] & 0x3f3f;
    } else {
        aux[0] = (unsigned short) (((scales[j + 2] >> 0) & 0x0f0f) | ((scales[j - 2] & 0xc0c0) >> 2));
        aux[1] = (unsigned short) (((scales[j + 2] >> 4) & 0x0f0f) | ((scales[j - 0] & 0xc0c0) >> 2));
    }
    const unsigned char* sc = (const unsigned char*) aux;
    const unsigned char* m = sc + 2;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int* b8 = yb + (bq8_offset + i) * MMVQ_Q8_1_INTS;
        d8[i] = f16_to_f32((unsigned short) ((unsigned int) b8[0] & 0xFFFFu));
        const int* q8 = b8 + 1 + ((iqs / 2) % 4);
        u[2 * i + 0] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0F0F0F0F;
        const int v1i = (v[1] >> (4 * i)) & 0x0F0F0F0F;
        const int dot1 = dp4a_s8_acc((unsigned) v1i, (unsigned) u[2 * i + 1],
                dp4a_s8_acc((unsigned) v0i, (unsigned) u[2 * i + 0], 0));
        const int dot2 = dp4a_s8_acc(0x01010101u, (unsigned) u[2 * i + 1],
                dp4a_s8_acc(0x01010101u, (unsigned) u[2 * i + 0], 0));
        sumf_d += d8[i] * (dot1 * (int) sc[i]);
        sumf_m += d8[i] * (dot2 * (int) m[i]);
    }
    const float d = f16_to_f32(load_u16(blk));
    const float dmin = f16_to_f32(load_u16(blk + 2));
    return d * sumf_d - dmin * sumf_m;
}

// vec_dot_q6_K_q8_1 (vecdotq.cuh), MMVQ variant.
__device__ __forceinline__ float vec_dot_q6_K_q8_1_mmvq(
        const unsigned char* __restrict__ blk,
        const int* __restrict__ y8,
        int kbx, int iqs) {
    const int* yb = y8 + (long long) kbx * 8 * MMVQ_Q8_1_INTS;
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const int vl = load_int_b2(blk, iqs);
    const int vh = load_int_b2(blk + 128, 8 * (iqs / 16) + (iqs % 8)) >> vh_shift;
    const signed char* scales = (const signed char*) (blk + 192 + scale_offset);
    int u[2];
    float d8[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int* b8 = yb + (bq8_offset + 2 * i) * MMVQ_Q8_1_INTS;
        u[i] = b8[1 + (iqs % 8)];
        d8[i] = f16_to_f32((unsigned short) ((unsigned int) b8[0] & 0xFFFFu));
    }
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int sc = (int) scales[4 * i];
        const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = (int) __vsubss4((unsigned) (vil | vih), 0x20202020u);
        const int dot = dp4a_s8_acc((unsigned) vi, (unsigned) u[i], 0);
        sumf += d8[i] * (dot * sc);
    }
    const float d6 = f16_to_f32(load_u16(blk + 208));
    return d6 * sumf;
}

// Upstream mul_mat_vec_q Q4_K/Q6_K ncols_dst=1 generic config: 4 warps/block,
// 1 output row/block, each warp contributes a partial over its K-block stride;
// warp 0 reduces the other 3 warps through shared memory.
template <bool Q6, bool ADD>
__device__ __forceinline__ void mmvq_gemv_impl(
        const int* __restrict__ yq,
        const unsigned char* __restrict__ w,
        float* __restrict__ y,
        int in, int out) {
    constexpr int BLOCK_BYTES = Q6 ? 210 : 144;
    constexpr int VDR = Q6 ? 1 : 2;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row = blockIdx.x;
    if (row >= out) return;
    const int blocks = in >> 8;
    const unsigned char* wrow = w + (long long) row * blocks * BLOCK_BYTES;
    const int qi_over_vdr = 32 / VDR;
    const int blocks_per_iter = VDR * 4 * 32 / 32;
    float tmp = 0.0f;
    for (int kbx = tid / qi_over_vdr; kbx < blocks; kbx += blocks_per_iter) {
        const int iqs = VDR * (tid % qi_over_vdr);
        const unsigned char* blk = wrow + (long long) kbx * BLOCK_BYTES;
        tmp += Q6 ? vec_dot_q6_K_q8_1_mmvq(blk, yq, kbx, iqs)
                  : vec_dot_q4_K_q8_1_mmvq(blk, yq, kbx, iqs);
    }
    __shared__ float sh[3][32];
    if (warp > 0) sh[warp - 1][lane] = tmp;
    __syncthreads();
    if (warp > 0) return;
#pragma unroll
    for (int l = 0; l < 3; ++l) tmp += sh[l][lane];
    tmp = warp_reduce_sum(tmp);
    if (lane == 0) {
        if (ADD) y[row] += tmp;
        else y[row] = tmp;
    }
}

extern "C" __global__ void __launch_bounds__(128, 1) mmvq_q4_k(
        const int* __restrict__ yq, const unsigned char* __restrict__ w,
        float* __restrict__ y, int in, int out) {
    mmvq_gemv_impl<false, false>(yq, w, y, in, out);
}

extern "C" __global__ void __launch_bounds__(128, 1) mmvq_q6_k(
        const int* __restrict__ yq, const unsigned char* __restrict__ w,
        float* __restrict__ y, int in, int out) {
    mmvq_gemv_impl<true, false>(yq, w, y, in, out);
}

extern "C" __global__ void __launch_bounds__(128, 1) mmvq_q4_k_add(
        const int* __restrict__ yq, const unsigned char* __restrict__ w,
        float* __restrict__ y, int in, int out) {
    mmvq_gemv_impl<false, true>(yq, w, y, in, out);
}

extern "C" __global__ void __launch_bounds__(128, 1) mmvq_q6_k_add(
        const int* __restrict__ yq, const unsigned char* __restrict__ w,
        float* __restrict__ y, int in, int out) {
    mmvq_gemv_impl<true, true>(yq, w, y, in, out);
}

// Fused gate/up + SiLU MMVQ: upstream mul_mat_vec_q has_fusion (fused GLU)
// computes the gate and up matvecs in the same K loop over shared Q8_1 blocks,
// writes two shared partials per non-zero warp, and emits up * silu(gate).
template <bool Q6>
__device__ __forceinline__ void mmvq_gate_up_silu_impl(
        const int* __restrict__ yq,
        const unsigned char* __restrict__ wg,
        const unsigned char* __restrict__ wu,
        float* __restrict__ h,
        int in, int out) {
    constexpr int BLOCK_BYTES = Q6 ? 210 : 144;
    constexpr int VDR = Q6 ? 1 : 2;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row = blockIdx.x;
    if (row >= out) return;
    const int blocks = in >> 8;
    const unsigned char* wgrow = wg + (long long) row * blocks * BLOCK_BYTES;
    const unsigned char* wurow = wu + (long long) row * blocks * BLOCK_BYTES;
    const int qi_over_vdr = 32 / VDR;
    const int blocks_per_iter = VDR * 4 * 32 / 32;
    float tg = 0.0f;
    float tu = 0.0f;
    for (int kbx = tid / qi_over_vdr; kbx < blocks; kbx += blocks_per_iter) {
        const int iqs = VDR * (tid % qi_over_vdr);
        const unsigned char* bg = wgrow + (long long) kbx * BLOCK_BYTES;
        const unsigned char* bu = wurow + (long long) kbx * BLOCK_BYTES;
        tg += Q6 ? vec_dot_q6_K_q8_1_mmvq(bg, yq, kbx, iqs)
                 : vec_dot_q4_K_q8_1_mmvq(bg, yq, kbx, iqs);
        tu += Q6 ? vec_dot_q6_K_q8_1_mmvq(bu, yq, kbx, iqs)
                 : vec_dot_q4_K_q8_1_mmvq(bu, yq, kbx, iqs);
    }
    __shared__ float shg[3][32];
    __shared__ float shu[3][32];
    if (warp > 0) {
        shg[warp - 1][lane] = tg;
        shu[warp - 1][lane] = tu;
    }
    __syncthreads();
    if (warp > 0) return;
#pragma unroll
    for (int l = 0; l < 3; ++l) {
        tg += shg[l][lane];
        tu += shu[l][lane];
    }
    tg = warp_reduce_sum(tg);
    tu = warp_reduce_sum(tu);
    if (lane == 0) {
        const float s = tg / (1.0f + expf(-tg));
        h[row] = s * tu;
    }
}

extern "C" __global__ void __launch_bounds__(128, 1) mmvq_gate_up_silu_q4_k(
        const int* __restrict__ yq, const unsigned char* __restrict__ wg,
        const unsigned char* __restrict__ wu, float* __restrict__ h,
        int in, int out) {
    mmvq_gate_up_silu_impl<false>(yq, wg, wu, h, in, out);
}

extern "C" __global__ void __launch_bounds__(128, 1) mmvq_gate_up_silu_q6_k(
        const int* __restrict__ yq, const unsigned char* __restrict__ wg,
        const unsigned char* __restrict__ wu, float* __restrict__ h,
        int in, int out) {
    mmvq_gate_up_silu_impl<true>(yq, wg, wu, h, in, out);
}

// ---------------------------------------------------------------- GPU greedy argmax
// Port of llama.cpp ggml/src/ggml-cuda/argmax.cu argmax_f32 (MIT License,
// Copyright (c) 2023-2026 The ggml authors), used by the upstream backend
// sampler (llama_sampler_greedy_backend_apply -> ggml_argmax). One block per
// row, warp/block reduction. Adaptation: deterministic lower-token-id tie-break
// matching ENR's Sampler greedy path, and fixed one-row decode output.
extern "C" __global__ void argmax_f32(
        const float* __restrict__ x,
        int* __restrict__ dst,
        int ncols) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* rowx = x + (long long) row * ncols;
    float maxval = -3.402823466e+38f;
    int argmax = -1;
    for (int col = tid; col < ncols; col += blockDim.x) {
        const float val = rowx[col];
        if (val > maxval || (val == maxval && (argmax < 0 || col < argmax))) {
            maxval = val;
            argmax = col;
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float oval = __shfl_xor_sync(0xffffffffu, maxval, offset);
        const int ocol = __shfl_xor_sync(0xffffffffu, argmax, offset);
        if (oval > maxval || (oval == maxval && ocol >= 0 && (argmax < 0 || ocol < argmax))) {
            maxval = oval;
            argmax = ocol;
        }
    }
    const int nwarps = blockDim.x / 32;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (nwarps > 1) {
        __shared__ float sMax[32];
        __shared__ int sArg[32];
        if (lane == 0) {
            sMax[warp] = maxval;
            sArg[warp] = argmax;
        }
        __syncthreads();
        if (warp == 0) {
            maxval = lane < nwarps ? sMax[lane] : -3.402823466e+38f;
            argmax = lane < nwarps ? sArg[lane] : -1;
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                const float oval = __shfl_xor_sync(0xffffffffu, maxval, offset);
                const int ocol = __shfl_xor_sync(0xffffffffu, argmax, offset);
                if (oval > maxval || (oval == maxval && ocol >= 0 && (argmax < 0 || ocol < argmax))) {
                    maxval = oval;
                    argmax = ocol;
                }
            }
        }
    }
    if (warp == 0 && lane == 0) {
        dst[row] = argmax;
    }
}

// ---------------------------------------------------------------- reusable dense extensions
// Generic row normalization for the shared dense executor extensions:
// mode 0 = RMSNorm, mode 1 = LayerNorm. Optional weight and bias pointers may be
// null. One block per row; reduction uses shared double accumulators to match
// the CPU reference's double precision semantics without lowering tolerances.
extern "C" __global__ void row_norm(
        const float* __restrict__ x,
        const float* __restrict__ w,
        const float* __restrict__ b,
        float* __restrict__ y,
        int rows, int dim, float eps, int mode) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    __shared__ double red[256];
    const float* src = x + (long long) row * dim;
    float* dst = y + (long long) row * dim;
    if (mode == 0) {
        double sumSq = 0.0;
        for (int i = tid; i < dim; i += blockDim.x) {
            double v = (double) src[i];
            sumSq += v * v;
        }
        red[tid] = sumSq;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) red[tid] += red[tid + s];
            __syncthreads();
        }
        double inv = 1.0 / sqrt(red[0] / (double) dim + (double) eps);
        for (int i = tid; i < dim; i += blockDim.x) {
            double v = (double) src[i] * inv;
            if (w) v *= (double) w[i];
            if (b) v += (double) b[i];
            dst[i] = (float) v;
        }
    } else {
        double sum = 0.0;
        for (int i = tid; i < dim; i += blockDim.x) sum += (double) src[i];
        red[tid] = sum;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) red[tid] += red[tid + s];
            __syncthreads();
        }
        double mean = red[0] / (double) dim;
        __syncthreads();
        double varSum = 0.0;
        for (int i = tid; i < dim; i += blockDim.x) {
            double v = (double) src[i] - mean;
            varSum += v * v;
        }
        red[tid] = varSum;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) red[tid] += red[tid + s];
            __syncthreads();
        }
        double inv = 1.0 / sqrt(red[0] / (double) dim + (double) eps);
        for (int i = tid; i < dim; i += blockDim.x) {
            double v = ((double) src[i] - mean) * inv;
            if (w) v *= (double) w[i];
            if (b) v += (double) b[i];
            dst[i] = (float) v;
        }
    }
}

// Generic dense activation kernels:
// gated mode 0 = silu(g)*u, 1 = gelu(g)*u, 2 = relu(g)^2*u.
// in-place mode 0 = silu(x), 1 = gelu(x), 2 = relu(x)^2.
__device__ __forceinline__ float dense_gelu(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

extern "C" __global__ void gated_activation(
        const float* __restrict__ g,
        const float* __restrict__ u,
        float* __restrict__ y,
        int n, int mode) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gv = g[i];
    float a;
    if (mode == 0) {
        a = gv / (1.0f + expf(-gv));
    } else if (mode == 1) {
        a = dense_gelu(gv);
    } else {
        a = gv > 0.0f ? gv * gv : 0.0f;
    }
    y[i] = a * u[i];
}

extern "C" __global__ void inplace_activation(float* __restrict__ x, int n, int mode) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float xv = x[i];
    if (mode == 0) {
        x[i] = xv / (1.0f + expf(-xv));
    } else if (mode == 1) {
        x[i] = dense_gelu(xv);
    } else {
        x[i] = xv > 0.0f ? xv * xv : 0.0f;
    }
}

// Adds an optional per-output bias to every row of a [rows][dim] activation.
extern "C" __global__ void add_bias_batch(
        float* __restrict__ y,
        const float* __restrict__ bias,
        int rows, int dim) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    float* dst = y + (long long) row * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        dst[i] += bias[i];
    }
}

// Final-logit softcap: y = cap * tanh(y / cap).
extern "C" __global__ void logit_softcap(float* __restrict__ y, int n, float cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = cap * tanhf(y[i] / cap);
}

// ---------------------------------------------------------------- generic extended attention
// Supports arbitrary headDim <= 256, optional sliding-window mask and optional
// attention-logit softcap. The cache layout is the same head-major layout used
// by the standard GpuTransformer kernels:
//   cacheK/V: [kvHead][capacity][headDim]; q/out: [seq][heads][headDim].
// The new K/V row is written to the cache by the owning head block; GQA sibling
// blocks read the new row from kNew/vNew directly, so no cross-block ordering is
// required. The direct and dyn wrappers share the implementation via template.
template <bool HALF_KV, bool DYN>
__device__ __forceinline__ void attention_decode_ext_impl(
        const float* __restrict__ q,
        const float* __restrict__ kNew,
        const float* __restrict__ vNew,
        void* __restrict__ cacheK,
        void* __restrict__ cacheV,
        float* __restrict__ out,
        const int* __restrict__ params,
        int heads, int kvHeads, int headDim, int kvLen, int capacity,
        int window, float scale, float softcap, int explicitPos) {
    const int head = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    const int group = heads / kvHeads;
    const int kvHead = head / group;
    const int pos = DYN ? params[1] : explicitPos;
    const int totalKv = DYN ? (pos + 1) : kvLen;
    const int dpl = (headDim + 31) >> 5;
    const int stride = headDim + 1;
    extern __shared__ float sh[];
    float* shO = sh;
    float* shM = shO + nwarps * stride;
    float* shL = shM + nwarps;

    if ((head % group) == 0 && tid < headDim) {
        long long off = ((long long) kvHead * capacity + pos) * headDim + tid;
        float kf = kNew[(long long) kvHead * headDim + tid];
        float vf = vNew[(long long) kvHead * headDim + tid];
        if (HALF_KV) {
            ((unsigned short*) cacheK)[off] = f32_to_f16(kf);
            ((unsigned short*) cacheV)[off] = f32_to_f16(vf);
        } else {
            ((float*) cacheK)[off] = kf;
            ((float*) cacheV)[off] = vf;
        }
    }

    float qreg[8];
#pragma unroll
    for (int d = 0; d < 8; d++) {
        int col = lane + 32 * d;
        qreg[d] = (col < headDim) ? q[(long long) head * headDim + col] : 0.0f;
    }
    float m = -3.402823466e+38f;
    float l = 0.0f;
    float o[8];
#pragma unroll
    for (int d = 0; d < 8; d++) o[d] = 0.0f;
    const long long headBase = (long long) kvHead * capacity * headDim;
    const int minPos = (window > 0) ? max(0, pos - window + 1) : 0;
    for (int p = warp; p < totalKv; p += nwarps) {
        if (p < minPos) continue;
        const bool last = (p == pos);
        float dot = 0.0f;
        if (last) {
            const float* kn = kNew + (long long) kvHead * headDim;
#pragma unroll
            for (int d = 0; d < 8; d++) {
                int col = lane + 32 * d;
                if (col < headDim) dot += qreg[d] * kn[col];
            }
        } else if (HALF_KV) {
            const unsigned short* ck = (const unsigned short*) cacheK;
#pragma unroll
            for (int d = 0; d < 8; d++) {
                int col = lane + 32 * d;
                if (col < headDim) dot += qreg[d] * f16_to_f32_hw(ck[headBase + (long long) p * headDim + col]);
            }
        } else {
            const float* ck = (const float*) cacheK;
#pragma unroll
            for (int d = 0; d < 8; d++) {
                int col = lane + 32 * d;
                if (col < headDim) dot += qreg[d] * ck[headBase + (long long) p * headDim + col];
            }
        }
        dot = warp_reduce_sum_all(dot) * scale;
        if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);
        float newM = fmaxf(m, dot);
        float pval = fast_exp(dot - newM);
        if (newM > m) {
            float alpha = (m <= -1.0e29f) ? 0.0f : fast_exp(m - newM);
            l = l * alpha + pval;
#pragma unroll
            for (int d = 0; d < 8; d++) o[d] *= alpha;
            m = newM;
        } else {
            l += pval;
        }
        if (last) {
            const float* vn = vNew + (long long) kvHead * headDim;
#pragma unroll
            for (int d = 0; d < 8; d++) {
                int col = lane + 32 * d;
                if (col < headDim) o[d] += pval * vn[col];
            }
        } else if (HALF_KV) {
            const unsigned short* cv = (const unsigned short*) cacheV;
#pragma unroll
            for (int d = 0; d < 8; d++) {
                int col = lane + 32 * d;
                if (col < headDim) o[d] += pval * f16_to_f32_hw(cv[headBase + (long long) p * headDim + col]);
            }
        } else {
            const float* cv = (const float*) cacheV;
#pragma unroll
            for (int d = 0; d < 8; d++) {
                int col = lane + 32 * d;
                if (col < headDim) o[d] += pval * cv[headBase + (long long) p * headDim + col];
            }
        }
    }
#pragma unroll
    for (int d = 0; d < 8; d++) {
        int col = lane + 32 * d;
        if (col < headDim) shO[warp * stride + col] = o[d];
    }
    if (lane == 0) {
        shM[warp] = m;
        shL[warp] = l;
    }
    __syncthreads();
    if (tid < headDim) {
        float maxM = -3.402823466e+38f;
        for (int w = 0; w < nwarps; w++) {
            if (shL[w] > 0.0f) maxM = fmaxf(maxM, shM[w]);
        }
        float acc = 0.0f, sumL = 0.0f;
        for (int w = 0; w < nwarps; w++) {
            if (shL[w] > 0.0f) {
                float a = fast_exp(shM[w] - maxM);
                sumL += shL[w] * a;
                acc += shO[w * stride + tid] * a;
            }
        }
        out[(long long) head * headDim + tid] = sumL > 0.0f ? acc / sumL : 0.0f;
    }
}

extern "C" __global__ void attention_decode_ext(
        const float* __restrict__ q, const float* __restrict__ kNew,
        const float* __restrict__ vNew, void* __restrict__ cacheK,
        void* __restrict__ cacheV, float* __restrict__ out,
        int heads, int kvHeads, int headDim, int kvLen, int capacity,
        int window, float scale, float softcap, int pos) {
    attention_decode_ext_impl<false, false>(q, kNew, vNew, cacheK, cacheV, out, nullptr,
            heads, kvHeads, headDim, kvLen, capacity, window, scale, softcap, pos);
}

extern "C" __global__ void attention_decode_ext_f16(
        const float* __restrict__ q, const float* __restrict__ kNew,
        const float* __restrict__ vNew, void* __restrict__ cacheK,
        void* __restrict__ cacheV, float* __restrict__ out,
        int heads, int kvHeads, int headDim, int kvLen, int capacity,
        int window, float scale, float softcap, int pos) {
    attention_decode_ext_impl<true, false>(q, kNew, vNew, cacheK, cacheV, out, nullptr,
            heads, kvHeads, headDim, kvLen, capacity, window, scale, softcap, pos);
}

extern "C" __global__ void attention_decode_ext_dyn(
        const float* __restrict__ q, const float* __restrict__ kNew,
        const float* __restrict__ vNew, void* __restrict__ cacheK,
        void* __restrict__ cacheV, float* __restrict__ out,
        const int* __restrict__ params,
        int heads, int kvHeads, int headDim, int capacity,
        int window, float scale, float softcap) {
    attention_decode_ext_impl<false, true>(q, kNew, vNew, cacheK, cacheV, out, params,
            heads, kvHeads, headDim, 0, capacity, window, scale, softcap, 0);
}

extern "C" __global__ void attention_decode_ext_f16_dyn(
        const float* __restrict__ q, const float* __restrict__ kNew,
        const float* __restrict__ vNew, void* __restrict__ cacheK,
        void* __restrict__ cacheV, float* __restrict__ out,
        const int* __restrict__ params,
        int heads, int kvHeads, int headDim, int capacity,
        int window, float scale, float softcap) {
    attention_decode_ext_impl<true, true>(q, kNew, vNew, cacheK, cacheV, out, params,
            heads, kvHeads, headDim, 0, capacity, window, scale, softcap, 0);
}

// Generic prefill attention: one warp per query token (8 queries per block),
// causal + optional sliding window + optional softcap, arbitrary headDim <= 256.
// K/V are read from the head-major cache after kv_append_batch.
extern "C" __global__ void attention_prefill_ext(
        const float* __restrict__ q,
        const float* __restrict__ cacheK,
        const float* __restrict__ cacheV,
        float* __restrict__ out,
        int seq, int heads, int kvHeads, int headDim,
        int capacity, int pos0, int window, float scale, float softcap) {
    const int head = blockIdx.y;
    const int qslot = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    if (qslot >= seq) return;
    const int group = heads / kvHeads;
    const int kvHead = head / group;
    const int qpos = pos0 + qslot;
    const int minC = (window > 0) ? max(0, qpos - window + 1) : 0;
    const int dpl = (headDim + 31) >> 5;
    float qreg[8];
#pragma unroll
    for (int d = 0; d < 8; d++) {
        int col = lane + 32 * d;
        qreg[d] = (col < headDim)
                ? q[((long long) qslot * heads + head) * headDim + col] : 0.0f;
    }
    float m = -3.402823466e+38f;
    float l = 0.0f;
    float o[8];
#pragma unroll
    for (int d = 0; d < 8; d++) o[d] = 0.0f;
    const long long headBase = (long long) kvHead * capacity * headDim;
    // One warp owns this query and scans all attended keys.
    for (int c = minC; c <= qpos; c++) {
        float dot = 0.0f;
        const float* ck = cacheK + headBase + (long long) c * headDim;
#pragma unroll
        for (int d = 0; d < 8; d++) {
            int col = lane + 32 * d;
            if (col < headDim) dot += qreg[d] * ck[col];
        }
        dot = warp_reduce_sum_all(dot) * scale;
        if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);
        float newM = fmaxf(m, dot);
        float pval = fast_exp(dot - newM);
        if (newM > m) {
            float alpha = (m <= -1.0e29f) ? 0.0f : fast_exp(m - newM);
            l = l * alpha + pval;
#pragma unroll
            for (int d = 0; d < 8; d++) o[d] *= alpha;
            m = newM;
        } else {
            l += pval;
        }
        const float* cv = cacheV + headBase + (long long) c * headDim;
#pragma unroll
        for (int d = 0; d < 8; d++) {
            int col = lane + 32 * d;
            if (col < headDim) o[d] += pval * cv[col];
        }
    }
    // Reduce the per-warp partial online-softmax into the block output using
    // shared memory indexed by warp. Because each query is owned by exactly one
    // warp in this simpler layout, write directly from that warp.
    float inv = l > 0.0f ? 1.0f / l : 0.0f;
    long long outOff = ((long long) qslot * heads + head) * headDim;
#pragma unroll
    for (int d = 0; d < 8; d++) {
        int col = lane + 32 * d;
        if (col < headDim) out[outOff + col] = o[d] * inv;
    }
}

// Q8_0 split-layout embedding lookup (repacked layout: [rows*cols int8 | rows*cols/32 fp16 scales]).
extern "C" __global__ void embedding_q8_0_split(
        const unsigned char* __restrict__ w,
        float* __restrict__ out,
        int token,
        int dModel, int rows) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dModel) return;
    const int blocks = dModel >> 5;
    const signed char* rowD = (const signed char*) w + (long long) token * dModel;
    const unsigned char* rowS = w + (long long) rows * dModel
            + (long long) token * blocks * 2;
    const int b = d >> 5;
    const float scale = load_f16(rowS + b * 2);
    out[d] = scale * (float) rowD[d];
}

extern "C" __global__ void embedding_q8_0_split_dyn(
        const unsigned char* __restrict__ w,
        float* __restrict__ out,
        const int* __restrict__ params,
        int dModel, int rows) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dModel) return;
    const int token = params[0];
    const int blocks = dModel >> 5;
    const signed char* rowD = (const signed char*) w + (long long) token * dModel;
    const unsigned char* rowS = w + (long long) rows * dModel
            + (long long) token * blocks * 2;
    const int b = d >> 5;
    const float scale = load_f16(rowS + b * 2);
    out[d] = scale * (float) rowD[d];
}

extern "C" __global__ void embedding_batch_q8_0_split(
        const unsigned char* __restrict__ w,
        const int* __restrict__ tokens,
        float* __restrict__ out,
        int dModel, int seq, int rows) {
    const int row = blockIdx.x;
    if (row >= seq) return;
    const int token = tokens[row];
    const int blocks = dModel >> 5;
    const signed char* rowD = (const signed char*) w + (long long) token * dModel;
    const unsigned char* rowS = w + (long long) rows * dModel
            + (long long) token * blocks * 2;
    float* dst = out + (long long) row * dModel;
    for (int d = threadIdx.x; d < dModel; d += blockDim.x) {
        const int b = d >> 5;
        const float scale = load_f16(rowS + b * 2);
        dst[d] = scale * (float) rowD[d];
    }
}

// Q5_K decode/batch GEMV and embedding: 176-byte super-blocks (d, dmin,
// 12 scale bytes, 32 high-bit bytes, 128 low-nibble bytes) matching
// GgufQuant.dequantizeBlockQ5_K. Reused by the shared extended dense path for
// mixed-quant profiles such as Phi-2/Phi-3 Q4_K_M (Q5_K attn_qkv).
__device__ __forceinline__ float q5_k_value(const unsigned char* blk, int e) {
    const float d = load_f16(blk);
    const float dmin = load_f16(blk + 2);
    const int group = e >> 6;
    const int rem = e & 63;
    const int half = rem >> 5;
    const int l = rem & 31;
    const int is = group * 2 + half;
    const int sm = scale_min_k4(is, blk + 4);
    const int ql = blk[48 + group * 32 + l] & 0xFF;
    const int qh = blk[16 + l] & 0xFF;
    const int nib = half ? (ql >> 4) : (ql & 0xF);
    const int mask = 1 << (2 * group + half);
    const int v = nib + ((qh & mask) ? 16 : 0);
    return d * (float) (sm & 0xFF) * (float) v - dmin * (float) ((sm >> 8) & 0xFF);
}

extern "C" __global__ void gemv_q5_k_warp(
        const float* __restrict__ x,
        const unsigned char* __restrict__ w,
        float* __restrict__ y,
        int in, int out) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x << 3) + (threadIdx.x >> 5);
    if (warp >= out) return;
    const int blocks = in >> 8;
    const unsigned char* rowW = w + (long long) warp * blocks * 176;
    float acc = 0.0f;
    for (int b = 0; b < blocks; b++) {
        const unsigned char* blk = rowW + (long long) b * 176;
        const float* xb = x + b * 256;
        for (int e = lane; e < 256; e += 32) {
            acc += xb[e] * q5_k_value(blk, e);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[warp] = acc;
}

extern "C" __global__ void gemv_q5_k_batch(
        const float* __restrict__ x,
        const unsigned char* __restrict__ w,
        float* __restrict__ y,
        int in, int out, int seq) {
    const int lane = threadIdx.x & 31;
    const int row = (blockIdx.x << 3) + (threadIdx.x >> 5);
    const int tok = blockIdx.y;
    if (row >= out || tok >= seq) return;
    const int blocks = in >> 8;
    const unsigned char* rowW = w + (long long) row * blocks * 176;
    const float* xr = x + (long long) tok * in;
    float acc = 0.0f;
    for (int b = 0; b < blocks; b++) {
        const unsigned char* blk = rowW + (long long) b * 176;
        const float* xb = xr + b * 256;
        for (int e = lane; e < 256; e += 32) {
            acc += xb[e] * q5_k_value(blk, e);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[(long long) tok * out + row] = acc;
}

extern "C" __global__ void embedding_q5_k(
        const unsigned char* __restrict__ w,
        float* __restrict__ out,
        int token,
        int dModel, int rows) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dModel) return;
    const int blocks = dModel >> 8;
    const unsigned char* rowW = w + (long long) token * blocks * 176;
    const int b = d >> 8;
    const int e = d & 255;
    out[d] = q5_k_value(rowW + (long long) b * 176, e);
}

extern "C" __global__ void embedding_q5_k_dyn(
        const unsigned char* __restrict__ w,
        float* __restrict__ out,
        const int* __restrict__ params,
        int dModel, int rows) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dModel) return;
    const int token = params[0];
    const int blocks = dModel >> 8;
    const unsigned char* rowW = w + (long long) token * blocks * 176;
    const int b = d >> 8;
    const int e = d & 255;
    out[d] = q5_k_value(rowW + (long long) b * 176, e);
}

extern "C" __global__ void embedding_batch_q5_k(
        const unsigned char* __restrict__ w,
        const int* __restrict__ tokens,
        float* __restrict__ out,
        int dModel, int seq, int rows) {
    const int row = blockIdx.x;
    if (row >= seq) return;
    const int token = tokens[row];
    const int blocks = dModel >> 8;
    const unsigned char* rowW = w + (long long) token * blocks * 176;
    float* dst = out + (long long) row * dModel;
    for (int d = threadIdx.x; d < dModel; d += blockDim.x) {
        const int b = d >> 8;
        const int e = d & 255;
        dst[d] = q5_k_value(rowW + (long long) b * 176, e);
    }
}

// Generic additional K-quant GEMV/embedding helpers for the extended dense
// path: Q2_K (10) and Q3_K (11), matching GgufQuant.dequantizeBlockQ2_K /
// dequantizeBlockQ3_K. The packed block layout and arithmetic are read from
// the GGUF bytes directly.
__device__ __forceinline__ unsigned int load_u32(const unsigned char* p) {
    return (unsigned int) p[0] | ((unsigned int) p[1] << 8)
            | ((unsigned int) p[2] << 16) | ((unsigned int) p[3] << 24);
}

__device__ __forceinline__ int int8_byte_word(unsigned int word, int idx) {
    int b = (int) ((word >> ((idx & 3) * 8)) & 0xFFu);
    return (b & 0x80) != 0 ? b - 256 : b;
}

__device__ __forceinline__ float q2_k_value(const unsigned char* blk, int e) {
    const float d = load_f16(blk + 80);
    const float dmin = load_f16(blk + 82);
    const int n = e >> 7;
    const int local = e & 127;
    const int j = local >> 5;
    const int rem = local & 31;
    const int half = rem >> 4;
    const int l = rem & 15;
    const int is = n * 8 + j * 2 + half;
    const int sc = blk[is] & 0xFF;
    const float dl = d * (float) (sc & 0xF);
    const float ml = dmin * (float) (sc >> 4);
    const int qOff = 16 + n * 32 + half * 16;
    const int qv = ((blk[qOff + l] & 0xFF) >> (2 * j)) & 3;
    return dl * (float) qv - ml;
}

__device__ __forceinline__ float q3_k_value(const unsigned char* blk, int e) {
    const float d = load_f16(blk + 108);
    const unsigned int kmask1 = 0x03030303u;
    const unsigned int kmask2 = 0x0f0f0f0fu;
    unsigned int a0 = load_u32(blk + 96);
    unsigned int a1 = load_u32(blk + 100);
    unsigned int tmp = load_u32(blk + 104);
    unsigned int a2 = ((a0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    unsigned int a3 = ((a1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    a0 = (a0 & kmask2) | (((tmp >> 0) & kmask1) << 4);
    a1 = (a1 & kmask2) | (((tmp >> 2) & kmask1) << 4);
    const int n = e >> 7;
    const int local = e & 127;
    const int j = local >> 5;
    const int rem = local & 31;
    const int half = rem >> 4;
    const int l = rem & 15;
    const int is = n * 8 + j * 2 + half;
    unsigned int word = is < 4 ? a0 : is < 8 ? a1 : is < 12 ? a2 : a3;
    const int sc = int8_byte_word(word, is) - 32;
    const float dl = d * (float) sc;
    const int mBit = 1 << (n * 4 + j);
    const int hmOff = half * 16 + l;
    const int hm = (blk[hmOff] & mBit) != 0 ? 0 : 4;
    const int qOff = 32 + n * 32 + half * 16 + l;
    const int qv = ((blk[qOff] & 0xFF) >> (2 * j)) & 3;
    return dl * (float) (qv - hm);
}

__device__ __forceinline__ float iq4_nl_value(const unsigned char* blk, int e) {
    const float d = load_f16(blk);
    const int b = blk[2 + (e & 15)] & 0xFF;
    const int nib = e < 16 ? (b & 0xF) : (b >> 4);
    const int table[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
            1, 13, 25, 38, 53, 69, 89, 113};
    return d * (float) table[nib];
}

__device__ __forceinline__ float extra_quant_value(const unsigned char* blk, int e, int type) {
    if (type == 20) return iq4_nl_value(blk, e);
    return type == 10 ? q2_k_value(blk, e) : q3_k_value(blk, e);
}

__device__ __forceinline__ int extra_block_bytes(int type) {
    return type == 20 ? 18 : (type == 10 ? 84 : 110);
}

__device__ __forceinline__ int extra_block_elems(int type) {
    return type == 20 ? 32 : 256;
}

extern "C" __global__ void gemv_extra_warp(
        const float* __restrict__ x,
        const unsigned char* __restrict__ w,
        float* __restrict__ y,
        int in, int out, int type) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x << 3) + (threadIdx.x >> 5);
    if (warp >= out) return;
    const int be = extra_block_elems(type);
    const int blocks = in / be;
    const int bb = extra_block_bytes(type);
    const unsigned char* rowW = w + (long long) warp * blocks * bb;
    float acc = 0.0f;
    for (int b = 0; b < blocks; b++) {
        const unsigned char* blk = rowW + (long long) b * bb;
        const float* xb = x + b * be;
        for (int e = lane; e < be; e += 32) {
            acc += xb[e] * extra_quant_value(blk, e, type);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[warp] = acc;
}

extern "C" __global__ void gemv_extra_batch(
        const float* __restrict__ x,
        const unsigned char* __restrict__ w,
        float* __restrict__ y,
        int in, int out, int seq, int type) {
    const int lane = threadIdx.x & 31;
    const int row = (blockIdx.x << 3) + (threadIdx.x >> 5);
    const int tok = blockIdx.y;
    if (row >= out || tok >= seq) return;
    const int be = extra_block_elems(type);
    const int blocks = in / be;
    const int bb = extra_block_bytes(type);
    const unsigned char* rowW = w + (long long) row * blocks * bb;
    const float* xr = x + (long long) tok * in;
    float acc = 0.0f;
    for (int b = 0; b < blocks; b++) {
        const unsigned char* blk = rowW + (long long) b * bb;
        const float* xb = xr + b * be;
        for (int e = lane; e < be; e += 32) {
            acc += xb[e] * extra_quant_value(blk, e, type);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[(long long) tok * out + row] = acc;
}

extern "C" __global__ void embedding_extra(
        const unsigned char* __restrict__ w,
        float* __restrict__ out,
        int token,
        int dModel, int type) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dModel) return;
    const int be = extra_block_elems(type);
    const int blocks = dModel / be;
    const int bb = extra_block_bytes(type);
    const unsigned char* rowW = w + (long long) token * blocks * bb;
    const int b = d / be;
    const int e = d - b * be;
    out[d] = extra_quant_value(rowW + (long long) b * bb, e, type);
}

extern "C" __global__ void embedding_extra_dyn(
        const unsigned char* __restrict__ w,
        float* __restrict__ out,
        const int* __restrict__ params,
        int dModel, int type) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dModel) return;
    const int token = params[0];
    const int be = extra_block_elems(type);
    const int blocks = dModel / be;
    const int bb = extra_block_bytes(type);
    const unsigned char* rowW = w + (long long) token * blocks * bb;
    const int b = d / be;
    const int e = d - b * be;
    out[d] = extra_quant_value(rowW + (long long) b * bb, e, type);
}

extern "C" __global__ void embedding_extra_batch(
        const unsigned char* __restrict__ w,
        const int* __restrict__ tokens,
        float* __restrict__ out,
        int dModel, int seq, int type) {
    const int row = blockIdx.x;
    if (row >= seq) return;
    const int token = tokens[row];
    const int be = extra_block_elems(type);
    const int blocks = dModel / be;
    const int bb = extra_block_bytes(type);
    const unsigned char* rowW = w + (long long) token * blocks * bb;
    float* dst = out + (long long) row * dModel;
    for (int d = threadIdx.x; d < dModel; d += blockDim.x) {
        const int b = d / be;
        const int e = d - b * be;
        dst[d] = extra_quant_value(rowW + (long long) b * bb, e, type);
    }
}
