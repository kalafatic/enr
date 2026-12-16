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
    return (unsigned short)p[0] | ((unsigned short)p[1] << 8);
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
    extern __shared__ float sh[];
    float* shK = sh;                                // [K_TILE][headDim]
    float* shV = sh + K_TILE * headDim;             // [K_TILE][headDim]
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

    const int dpl = headDim / 32; // dims per lane (headDim % 32 == 0)
    const int maxAbs = pos0 + qBase + nq - 1;
    const int kvBase = kvHead * capacity;

    // Each warp handles query slot `warp` and `warp + 8`.
    float qreg[2][A_DIM / 32];
    float oreg[2][A_DIM / 32];
    float mval[2];
    float lval[2];
    int qpos[2];
    int qvalid[2];
#pragma unroll
    for (int k = 0; k < 2; k++) {
        int qi = warp + k * 8;
        qvalid[k] = qi < nq;
        mval[k] = -3.402823466e+38f;
        lval[k] = 0.0f;
        qpos[k] = pos0 + qBase + qi;
        for (int d = 0; d < A_DIM / 32; d++) {
            oreg[k][d] = 0.0f;
            qreg[k][d] = 0.0f;
        }
        if (qvalid[k]) {
            long long qoff = (long long)(qBase + qi) * heads * headDim + (long long)head * headDim;
            for (int d = 0; d < dpl; d++) {
                qreg[k][d] = q[qoff + d * 32 + lane];
            }
        }
    }

    for (int c0 = 0; c0 <= maxAbs; c0 += K_TILE) {
        // Stage K/V tile [K_TILE][headDim] for this kv head.
        int nte = K_TILE * headDim;
        for (int idx = tid; idx < nte; idx += blockDim.x) {
            int r = idx / headDim;
            int d = idx - r * headDim;
            int pos = c0 + r;
            float kv = 0.0f;
            float vv = 0.0f;
            if (pos <= maxAbs) {
                long long off = ((long long)kvBase + pos) * headDim + d;
                kv = cacheK[off];
                vv = cacheV[off];
            }
            shK[idx] = kv;
            shV[idx] = vv;
        }
        __syncthreads();

        for (int r = 0; r < K_TILE; r++) {
            int pos = c0 + r;
            if (pos > maxAbs) break;
            const float* kptr = shK + r * headDim;
            const float* vptr = shV + r * headDim;
#pragma unroll
            for (int k = 0; k < 2; k++) {
                if (!qvalid[k] || pos > qpos[k]) continue;
                float dot = 0.0f;
                for (int d = 0; d < dpl; d++) {
                    dot += qreg[k][d] * kptr[d * 32 + lane];
                }
                dot = warp_reduce_sum_all(dot) * scale;
                float newM = fmaxf(mval[k], dot);
                float alpha = (mval[k] <= -3.402823466e+38f) ? 0.0f : expf(mval[k] - newM);
                float p = expf(dot - newM);
                lval[k] = lval[k] * alpha + p;
                for (int d = 0; d < dpl; d++) {
                    oreg[k][d] = oreg[k][d] * alpha + p * vptr[d * 32 + lane];
                }
                mval[k] = newM;
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int k = 0; k < 2; k++) {
        if (!qvalid[k]) continue;
        int qi = warp + k * 8;
        long long ooff = (long long)(qBase + qi) * heads * headDim + (long long)head * headDim;
        float inv = lval[k] > 0.0f ? 1.0f / lval[k] : 0.0f;
        for (int d = 0; d < dpl; d++) {
            out[ooff + d * 32 + lane] = oreg[k][d] * inv;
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
