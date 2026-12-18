// ENR fused/optimized inference kernels: warp-parallel Q4_K/Q6_K GEMV,
// token-tiled quantized prefill kernels, batch embedding/RoPE/KV append and
// tiled causal prefill attention.
// Compiled to PTX at build time with NVRTC (see scripts/compile_prefill_ptx.py).

__device__ __forceinline__ float f16_to_f32(unsigned short h) {
    unsigned sign = (h >> 15) & 1u;
    unsigned exp  = (h >> 10) & 0x1fu;
    unsigned man  = h & 0x3ffu;
    unsigned bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign << 31;
        } else {
            int e = -14;
            while ((man & 0x400u) == 0) { man <<= 1; --e; }
            man &= 0x3ffu;
            bits = (sign << 31) | ((unsigned)(e + 127) << 23) | (man << 13);
        }
    } else if (exp == 0x1f) {
        bits = (sign << 31) | 0x7f800000u | (man << 13);
    } else {
        bits = (sign << 31) | ((exp - 15 + 127) << 23) | (man << 13);
    }
    return __int_as_float(bits);
}

__device__ __forceinline__ unsigned short load_u16(const unsigned char* p) {
    return *(const unsigned short*)p;
}

__device__ __forceinline__ float load_f16(const unsigned char* p) {
    return f16_to_f32(load_u16(p));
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

// ---------------------------------------------------------------- batch RoPE / KV append
// Interleaved RoPE matching Transformer.applyRope / fused rope kernel:
// pairs (i,i+1) for i in [0,ropeDim) with invFreq = 1/theta^(i/ropeDim).
extern "C" __global__ void rope_llama_batch(
        float* __restrict__ buf,
        int totalPerRow, int headDim, int ropeDim,
        float theta, float freqScale, int pos0, int seq) {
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
    int i = pair << 1;
    float invFreq = powf(theta, -((float)i / (float)ropeDim)) * freqScale;
    float angle = (float)(pos0 + row) * invFreq;
    float c = cosf(angle);
    float s = sinf(angle);
    long long off = (long long)row * totalPerRow + (long long)head * headDim + i;
    float a = buf[off];
    float b = buf[off + 1];
    buf[off] = a * c - b * s;
    buf[off + 1] = a * s + b * c;
}

extern "C" __global__ void kv_append_batch(
        float* __restrict__ cacheK,
        float* __restrict__ cacheV,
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
    cacheK[dst] = k[idx];
    cacheV[dst] = v[idx];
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
extern "C" __global__ void qkv_rope_fused(
        const float* __restrict__ x,
        const unsigned char* __restrict__ wq,
        const unsigned char* __restrict__ wk,
        const unsigned char* __restrict__ wv,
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
    float* yptr;
    int isQk = 1;
    if (row0 < outQ) {
        localRow = row0;
        type = tq;
        wBase = wq;
        yptr = yq;
    } else if (row0 < outQ + outK) {
        localRow = row0 - outQ;
        type = tk;
        wBase = wk;
        yptr = yk;
    } else {
        localRow = row0 - outQ - outK;
        type = tv;
        wBase = wv;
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

__device__ __forceinline__ void apply_rope_pair(float* base, int pair, int headDim,
        int ropeDim, float theta, float freqScale, int pos) {
    int i = pair << 1;
    float invFreq = powf(theta, -((float)i / (float)ropeDim)) * freqScale;
    float angle = (float)pos * invFreq;
    float c = cosf(angle);
    float s = sinf(angle);
    float a = base[i];
    float b = base[i + 1];
    base[i] = a * c - b * s;
    base[i + 1] = a * s + b * c;
}

extern "C" __global__ void rope_llama_dual(
        float* q, float* k,
        int qTotal, int kTotal, int headDim, int ropeDim,
        float theta, float freqScale, int pos) {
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
        apply_rope_pair(q + head * headDim, pair, headDim, ropeDim, theta, freqScale, pos);
    } else {
        int local = idx - qPairs;
        int head = local / pairsPerHead;
        int pair = local - head * pairsPerHead;
        apply_rope_pair(k + head * headDim, pair, headDim, ropeDim, theta, freqScale, pos);
    }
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

__device__ __forceinline__ unsigned short f32_to_f16(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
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
// One block per query head, 8 warps each process a strided subset of keys with
// online softmax in registers (coalesced K/V reads), then combine partial
// (max, sum, weighted V) states in shared memory. Supports GQA and headDim<=128.
extern "C" __global__ void attention_decode_warps(
        const float* __restrict__ q,
        const float* __restrict__ kNew,
        const float* __restrict__ vNew,
        float* __restrict__ cacheK,
        float* __restrict__ cacheV,
        float* __restrict__ out,
        int heads, int kvHeads, int headDim, int kvLen, int capacity, float scale) {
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
        cacheK[off] = kNew[(long long)kvHead * headDim + tid];
        cacheV[off] = vNew[(long long)kvHead * headDim + tid];
    }

    float qreg[4];
#pragma unroll
    for (int d = 0; d < 4; d++) {
        qreg[d] = (d < dpl) ? q[(long long)head * headDim + d * 32 + lane] : 0.0f;
    }
    const float* kbase = cacheK + (long long)kvHead * capacity * headDim;
    const float* vbase = cacheV + (long long)kvHead * capacity * headDim;
    float m = -3.402823466e+38f;
    float l = 0.0f;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int pos = warp; pos < kvLen; pos += nwarps) {
        const bool last = (pos == newPos);
        const float* kr = last ? (kNew + (long long)kvHead * headDim)
                : (kbase + (long long)pos * headDim);
        const float* vr = last ? (vNew + (long long)kvHead * headDim)
                : (vbase + (long long)pos * headDim);
        float dot = 0.0f;
#pragma unroll
        for (int d = 0; d < 4; d++) {
            if (d < dpl) dot += qreg[d] * kr[d * 32 + lane];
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
            if (d < dpl) o[d] += p * vr[d * 32 + lane];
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
