// The small operations around the matrix products. Activations are float32 everywhere.
#include "weight.h"

template <Layout L>
__global__ void embed_kernel(const Weight w, const int* ids, const int T, float* out) {
    constexpr int N = 16;
    const int chunks = w.cols / N;
    for (int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; i < int64_t(T) * chunks;
         i += int64_t(gridDim.x) * blockDim.x) {
        const int t = int(i / chunks), col = int(i % chunks) * N;
        float v[N];
        load_w<L, N>(w, ids[t], col, v);
        float4* o = reinterpret_cast<float4*>(out + int64_t(t) * w.cols + col);
        #pragma unroll
        for (int j = 0; j < N / 4; ++j) o[j] = make_float4(v[4 * j], v[4 * j + 1], v[4 * j + 2], v[4 * j + 3]);
    }
}

extern "C" int di_embed(const Weight* w, const int* ids, int T, float* out, void* stream) {
    const int64_t n = int64_t(T) * (w->cols / 16);
    const int grid = int(n / 256 + 1 < 4096 ? n / 256 + 1 : 4096);
    DISPATCH_LAYOUT(*w, (embed_kernel<L><<<grid, 256, 0, (cudaStream_t)stream>>>(*w, ids, T, out)));
    return int(cudaGetLastError());
}

// One block per token. eps is added to the mean square, as in Qwen2. With `add`, the residual update
// x += add happens first, so it needs no launch of its own.
__global__ void rmsnorm_kernel(float* x, const float* add, const uint16_t* weight, float* out, const int H,
                               const float eps) {
    __shared__ float partial[8];
    if (add) {
        add += int64_t(blockIdx.x) * H;
        for (int i = threadIdx.x; i < H; i += blockDim.x) x[int64_t(blockIdx.x) * H + i] += add[i];
    }
    x += int64_t(blockIdx.x) * H;
    out += int64_t(blockIdx.x) * H;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float sum = 0.f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) sum = fmaf(x[i], x[i], sum);
    #pragma unroll
    for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
    if (lane == 0) partial[warp] = sum;
    __syncthreads();
    float total = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) total += partial[i];
    const float scale = rsqrtf(total / H + eps);
    for (int i = threadIdx.x; i < H; i += blockDim.x) out[i] = x[i] * scale * bf16(weight[i]);
}

extern "C" int di_rmsnorm(float* x, const float* add, const uint16_t* weight, float* out, int T, int H, float eps,
                          void* stream) {
    rmsnorm_kernel<<<T, 256, 0, (cudaStream_t)stream>>>(x, add, weight, out, H, eps);
    return int(cudaGetLastError());
}

__global__ void add_kernel(float* y, const float* x, const int64_t n) {
    for (int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; i < n; i += int64_t(gridDim.x) * blockDim.x)
        y[i] += x[i];
}

// up = silu(gate) * up
__global__ void silu_mul_kernel(const float* gate, float* up, const int64_t n) {
    for (int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; i < n; i += int64_t(gridDim.x) * blockDim.x) {
        const float g = gate[i];
        up[i] *= g / (1.f + expf(-g));
    }
}

static int grid_for(int64_t n) { const int64_t g = (n + 255) / 256; return int(g < 2048 ? g : 2048); }

extern "C" int di_add(float* y, const float* x, int64_t n, void* stream) {
    add_kernel<<<grid_for(n), 256, 0, (cudaStream_t)stream>>>(y, x, n);
    return int(cudaGetLastError());
}

extern "C" int di_silu_mul(const float* gate, float* up, int64_t n, void* stream) {
    silu_mul_kernel<<<grid_for(n), 256, 0, (cudaStream_t)stream>>>(gate, up, n);
    return int(cudaGetLastError());
}

// Rotary embedding in place on q [T][heads][head_dim] and k [T][kv_heads][head_dim], token t being
// at position start + t. cos and sin are [position][head_dim / 2], computed on the host.
__global__ void rope_kernel(float* q, float* k, const float* cos_t, const float* sin_t, const int start,
                            const int64_t pairs, const int64_t q_pairs, const int heads, const int kv_heads,
                            const int head_dim) {
    const int half = head_dim / 2;
    for (int64_t n = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; n < pairs; n += int64_t(gridDim.x) * blockDim.x) {
        const bool key = n >= q_pairs;
        const int64_t i = key ? n - q_pairs : n;
        const int j = int(i % half);
        const int64_t vec = i / half, t = vec / (key ? kv_heads : heads);
        float* p = (key ? k : q) + vec * head_dim + j;
        const int64_t at = (start + t) * half + j;
        const float a = p[0], b = p[half], c = cos_t[at], s = sin_t[at];
        p[0] = a * c - b * s;
        p[half] = b * c + a * s;
    }
}

extern "C" int di_rope(float* q, float* k, const float* cos_t, const float* sin_t, int start, int T, int heads,
                       int kv_heads, int head_dim, void* stream) {
    const int64_t q_pairs = int64_t(T) * heads * (head_dim / 2);
    const int64_t pairs = q_pairs + int64_t(T) * kv_heads * (head_dim / 2);
    rope_kernel<<<grid_for(pairs), 256, 0, (cudaStream_t)stream>>>(q, k, cos_t, sin_t, start, pairs, q_pairs, heads,
                                                                  kv_heads, head_dim);
    return int(cudaGetLastError());
}

// Greedy sampling. The key orders by value, then by the lower index, as argmax does.
__global__ void argmax_kernel(const float* x, const int n, unsigned long long* out) {
    unsigned long long best = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        uint32_t u = __float_as_uint(x[i] + 0.f);          // + 0 turns -0 into +0
        u = u & 0x80000000u ? ~u : u | 0x80000000u;        // unsigned order equals float order
        const unsigned long long key = (unsigned long long)u << 32 | (0xffffffffu - uint32_t(i));
        if (key > best) best = key;
    }
    #pragma unroll
    for (int d = 16; d; d >>= 1) {
        const unsigned long long other = __shfl_xor_sync(0xffffffffu, best, d);
        if (other > best) best = other;
    }
    if ((threadIdx.x & 31) == 0) atomicMax(out, best);
}

// The index is 0xffffffff - (*out & 0xffffffff).
extern "C" int di_argmax(const float* x, int n, unsigned long long* out, void* stream) {
    cudaStream_t s = (cudaStream_t)stream;
    cudaMemsetAsync(out, 0, sizeof(*out), s);
    argmax_kernel<<<grid_for(n), 256, 0, s>>>(x, n, out);
    return int(cudaGetLastError());
}
