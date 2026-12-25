// Decode: y = W x for one token, bound by reading W. A warp walks R rows together: a lane loads its
// piece of x once into registers and uses it for all R rows, because re-reading x for every row
// costs far more bandwidth than the packed weights themselves.
#include "weight.h"

// Several matrices that share x (q, k, v; gate, up) run as one launch: a launch costs several
// microseconds under Windows, and independent products overlap instead of waiting for each other.
constexpr int MAX_BATCH = 3;

struct Batch {
    Weight w[MAX_BATCH];
    float* y[MAX_BATCH];
    int first_block[MAX_BATCH + 1];     // unused entries repeat the total
};

template <Layout L, int R>
__global__ void gemv_kernel(const Batch b, const float* x) {
    constexpr int N = L == FULL ? 8 : 32;   // weights a lane takes per step: 16 bytes of bf16, or half a group
    const int m = int(blockIdx.x >= unsigned(b.first_block[1])) + int(blockIdx.x >= unsigned(b.first_block[2]));
    const Weight& w = b.w[m];
    float* y = b.y[m];
    const int lane = threadIdx.x & 31;
    const int first = ((blockIdx.x - b.first_block[m]) * (blockDim.x / 32) + (threadIdx.x >> 5)) * R;
    if (first >= w.rows) return;
    const int rows = min(R, w.rows - first);
    float acc[R][4] = {};
    for (int col = lane * N; col < w.cols; col += 32 * N) {
        float4 xv[N / 4];
        #pragma unroll
        for (int j = 0; j < N / 4; ++j) xv[j] = reinterpret_cast<const float4*>(x + col)[j];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r >= rows) break;
            float v[N];
            load_w<L, N>(w, first + r, col, v);
            #pragma unroll
            for (int j = 0; j < N / 4; ++j) {
                acc[r][0] = fmaf(v[4 * j], xv[j].x, acc[r][0]);
                acc[r][1] = fmaf(v[4 * j + 1], xv[j].y, acc[r][1]);
                acc[r][2] = fmaf(v[4 * j + 2], xv[j].z, acc[r][2]);
                acc[r][3] = fmaf(v[4 * j + 3], xv[j].w, acc[r][3]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float sum = (acc[r][0] + acc[r][1]) + (acc[r][2] + acc[r][3]);
        #pragma unroll
        for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
        if (lane == 0 && r < rows) y[first + r] = w.bias ? sum + bf16(w.bias[first + r]) : sum;
    }
}

template <int R>
static int launch(Batch& b, int count, const float* x, cudaStream_t s) {
    const int block = 256, per_block = block / 32 * R;
    int total = 0;
    for (int m = 0; m <= MAX_BATCH; ++m) {
        b.first_block[m] = total;
        if (m < count) total += (b.w[m].rows + per_block - 1) / per_block;
    }
    DISPATCH_LAYOUT(b.w[0], (gemv_kernel<L, R><<<total, block, 0, s>>>(b, x)));
    return int(cudaGetLastError());
}

// y[m] = w[m] x for m < count. The matrices must have the same layout and row length.
extern "C" int di_gemv(const Weight* const* w, float* const* y, int count, const float* x, void* stream) {
    if (count < 1 || count > MAX_BATCH) return int(cudaErrorInvalidValue);
    Batch b = {};
    int rows = 0;
    for (int m = 0; m < count; ++m) {
        b.w[m] = *w[m];
        b.y[m] = y[m];
        rows += w[m]->rows;
        if (layout_of(*w[m]) != layout_of(*w[0]) || w[m]->cols != w[0]->cols) return int(cudaErrorInvalidValue);
    }
    // Sharing rows leaves a quarter of the warps, which pays only for packed weights (where x is the
    // larger read) and with rows to spare. Measured with `bench-kernels`.
    return !w[0]->full && rows >= 1024 ? launch<4>(b, count, x, (cudaStream_t)stream)
                                       : launch<1>(b, count, x, (cudaStream_t)stream);
}
