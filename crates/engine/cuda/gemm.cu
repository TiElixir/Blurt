// Prefill: Y[t][r] = sum_k X[t][k] W[r][k] for T tokens at once. Tiled: each block reconstructs a
// BN x 32 piece of W into shared memory once and reuses it for BM tokens.
#include "weight.h"

constexpr int BK = 32;
// K tiles summed in registers before they are added to the running total in y.
constexpr int SUM_TILES = 32;

template <Layout L, int BM, int BN>
__global__ __launch_bounds__(256) void gemm_kernel(const Weight w, const float* x, float* y, const int T) {
    constexpr int TM = BM / 16, TN = BN / 16;                   // outputs per thread: TM tokens x TN rows
    constexpr int NW = BN * BK / 256, NX = BM * BK / 256;       // values each thread fetches per step
    __shared__ float ws[BK][BN + 4];
    __shared__ float xs[BK][BM + 4];
    const int tid = threadIdx.x, ti = tid / 16, tj = tid % 16;
    const int t0 = blockIdx.x * BM, r0 = blockIdx.y * BN;
    const int wr = tid % BN, wk = tid / BN * NW;
    const int xt = tid % BM, xk = tid / BM * NX;

    float wreg[NW], xreg[NX], acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.f;

    // The next tile is fetched into registers while the current one is multiplied.
    auto fetch = [&](int k0) {
        if (r0 + wr < w.rows) {
            load_w<L, NW>(w, r0 + wr, k0 + wk, wreg);
        } else {
            #pragma unroll
            for (int i = 0; i < NW; ++i) wreg[i] = 0.f;
        }
        const float4* p = reinterpret_cast<const float4*>(x + int64_t(t0 + xt) * w.cols + k0 + xk);
        #pragma unroll
        for (int i = 0; i < NX / 4; ++i) {
            const float4 v = t0 + xt < T ? p[i] : make_float4(0.f, 0.f, 0.f, 0.f);
            xreg[4 * i] = v.x; xreg[4 * i + 1] = v.y; xreg[4 * i + 2] = v.z; xreg[4 * i + 3] = v.w;
        }
    };

    // One float32 accumulator over thousands of products drops the small ones once it is large (Qwen has
    // activations in the thousands), so sums of SUM_TILES tiles are collected in y instead.
    bool started = false;
    auto collect = [&](bool last) {
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int r = r0 + tj * TN + j;
            if (r >= w.rows) continue;
            const float bias = last && w.bias ? bf16(w.bias[r]) : 0.f;
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                const int t = t0 + ti * TM + i;
                if (t >= T) continue;
                float* out = y + int64_t(t) * w.rows + r;
                *out = (started ? *out : 0.f) + acc[i][j] + bias;
                acc[i][j] = 0.f;
            }
        }
        started = true;
    };

    fetch(0);
    for (int k0 = 0; k0 < w.cols; k0 += BK) {
        if (k0 && k0 % (SUM_TILES * BK) == 0) collect(false);
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < NW; ++i) ws[wk + i][wr] = wreg[i];
        #pragma unroll
        for (int i = 0; i < NX; ++i) xs[xk + i][xt] = xreg[i];
        __syncthreads();
        if (k0 + BK < w.cols) fetch(k0 + BK);
        #pragma unroll 2
        for (int k = 0; k < BK; ++k) {
            float a[TM], b[TN];
            #pragma unroll
            for (int i = 0; i < TM / 4; ++i) {
                const float4 v = reinterpret_cast<const float4*>(&xs[k][ti * TM])[i];
                a[4 * i] = v.x; a[4 * i + 1] = v.y; a[4 * i + 2] = v.z; a[4 * i + 3] = v.w;
            }
            #pragma unroll
            for (int j = 0; j < TN / 4; ++j) {
                const float4 v = reinterpret_cast<const float4*>(&ws[k][tj * TN])[j];
                b[4 * j] = v.x; b[4 * j + 1] = v.y; b[4 * j + 2] = v.z; b[4 * j + 3] = v.w;
            }
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
    }

    collect(true);
}

extern "C" int di_gemm(const Weight* w, const float* x, float* y, int T, void* stream) {
    // Large tiles are the most efficient, but a small matrix then gives too few blocks to fill 48 SMs.
    const bool large = int64_t((T + 127) / 128) * ((w->rows + 127) / 128) >= 48;
    if (large) {
        const dim3 grid((T + 127) / 128, (w->rows + 127) / 128);
        DISPATCH_LAYOUT(*w, (gemm_kernel<L, 128, 128><<<grid, 256, 0, (cudaStream_t)stream>>>(*w, x, y, T)));
    } else {
        const dim3 grid((T + 63) / 64, (w->rows + 63) / 64);
        DISPATCH_LAYOUT(*w, (gemm_kernel<L, 64, 64><<<grid, 256, 0, (cudaStream_t)stream>>>(*w, x, y, T)));
    }
    return int(cudaGetLastError());
}
