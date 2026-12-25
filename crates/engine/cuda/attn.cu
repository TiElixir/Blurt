// Causal grouped-query attention. Query t sits at position start + t and sees keys 0..=start + t.
// Both kernels keep an online softmax, so neither needs a score buffer however long the cache is.
// keys, values: [position][kv_heads * HD]. q, out: [T][heads * HD].
#include <cuda_runtime.h>
#include <cstdint>

constexpr int MAX_WARPS = 8;
#define NEG_INF __int_as_float(0xff800000)

// Decode (few queries): one block per (token, query head), its warps splitting the positions.
// A lane owns HD / 32 dimensions.
template <int HD>
__global__ void attn_kernel(const float* q, const float* keys, const float* values, float* out,
                            const int start, const int heads, const int kv_heads) {
    constexpr int K = HD / 32;
    __shared__ float top[MAX_WARPS], mass[MAX_WARPS], part[MAX_WARPS][HD];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x / 32;
    const int t = blockIdx.x / heads, h = blockIdx.x % heads;
    const int n = start + t + 1, stride = kv_heads * HD;
    const int at = (h / (heads / kv_heads)) * HD + lane * K;
    const float scale = 1.f / sqrtf(float(HD));

    float mine[K], acc[K];
    #pragma unroll
    for (int i = 0; i < K; ++i) {
        mine[i] = q[int64_t(t) * heads * HD + h * HD + lane * K + i] * scale;
        acc[i] = 0.f;
    }
    float m = NEG_INF, sum = 0.f;
    for (int p = warp; p < n; p += warps) {
        const float* k = keys + int64_t(p) * stride + at;
        const float* v = values + int64_t(p) * stride + at;
        float s = 0.f;
        #pragma unroll
        for (int i = 0; i < K; ++i) s = fmaf(mine[i], k[i], s);
        #pragma unroll
        for (int d = 16; d; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d);
        if (s > m) {
            const float shrink = expf(m - s);
            sum *= shrink;
            #pragma unroll
            for (int i = 0; i < K; ++i) acc[i] *= shrink;
            m = s;
        }
        const float e = expf(s - m);
        sum += e;
        #pragma unroll
        for (int i = 0; i < K; ++i) acc[i] = fmaf(e, v[i], acc[i]);
    }
    if (lane == 0) { top[warp] = m; mass[warp] = sum; }
    #pragma unroll
    for (int i = 0; i < K; ++i) part[warp][lane * K + i] = acc[i];
    __syncthreads();
    if (warp) return;
    float best = top[0];
    for (int w = 1; w < warps; ++w) best = fmaxf(best, top[w]);
    float total = 0.f, o[K] = {};
    for (int w = 0; w < warps; ++w) {
        if (top[w] == NEG_INF) continue;          // no position fell to this warp
        const float f = expf(top[w] - best);
        total += mass[w] * f;
        #pragma unroll
        for (int i = 0; i < K; ++i) o[i] += part[w][lane * K + i] * f;
    }
    #pragma unroll
    for (int i = 0; i < K; ++i) out[int64_t(t) * heads * HD + h * HD + lane * K + i] = o[i] / total;
}

// Prefill: one block per (32 tokens, query head). Each 16-position tile of keys and values is read
// once for all 32 queries.
constexpr int QB = 32, KB = 16;           // larger tiles exceed the shared memory limit

template <int HD>
__global__ __launch_bounds__(256) void attn_tiled_kernel(const float* q, const float* keys, const float* values,
                                                         float* out, const int start, const int T, const int heads,
                                                         const int kv_heads) {
    __shared__ __align__(16) float qs[QB][HD], ks[KB][HD], vs[KB][HD];
    __shared__ __align__(16) float ps[KB][QB + 4];      // scores, then probabilities
    __shared__ float top[QB], mass[QB], shrink[QB];
    const int tid = threadIdx.x, t0 = blockIdx.x * QB, h = blockIdx.y;
    const int stride = kv_heads * HD, kvh = h / (heads / kv_heads);
    const int quarter = HD / 4;                         // float4s in a row of qs, ks, vs
    const float scale = 1.f / sqrtf(float(HD));

    for (int i = tid; i < QB * quarter; i += 256) {
        const int t = t0 + i / quarter, d = i % quarter;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (t < T) v = reinterpret_cast<const float4*>(q + int64_t(t) * heads * HD + h * HD)[d];
        reinterpret_cast<float4*>(qs)[i] = make_float4(v.x * scale, v.y * scale, v.z * scale, v.w * scale);
    }
    if (tid < QB) { top[tid] = NEG_INF; mass[tid] = 0.f; }

    // Scores: a thread takes 2 queries x 1 key. Output: 4 queries x 4 dimensions.
    const int sq = (tid / 16) * 2, sk = tid % 16;
    constexpr int DG = HD / 4, QG = 256 / DG;           // dimension groups, and threads per group
    constexpr int PER = QB / QG;                        // queries a thread accumulates
    const int oq = (tid / DG) * PER, od = tid % DG;
    float acc[PER][4] = {};

    const int last = start + min(t0 + QB, T);           // positions any query here can see
    for (int k0 = 0; k0 < last; k0 += KB) {
        __syncthreads();
        for (int i = tid; i < KB * quarter; i += 256) {
            const int p = k0 + i / quarter, d = i % quarter;
            float4 k = make_float4(0.f, 0.f, 0.f, 0.f), v = k;
            if (p < last) {
                const int64_t at = int64_t(p) * stride + kvh * HD;
                k = reinterpret_cast<const float4*>(keys + at)[d];
                v = reinterpret_cast<const float4*>(values + at)[d];
            }
            reinterpret_cast<float4*>(ks)[i] = k;
            reinterpret_cast<float4*>(vs)[i] = v;
        }
        __syncthreads();
        float s0 = 0.f, s1 = 0.f;
        #pragma unroll 4
        for (int d = 0; d < quarter; ++d) {
            const float4 a = reinterpret_cast<const float4*>(qs[sq])[d], b = reinterpret_cast<const float4*>(qs[sq + 1])[d];
            const float4 x = reinterpret_cast<const float4*>(ks[sk])[d];
            s0 += a.x * x.x + a.y * x.y + a.z * x.z + a.w * x.w;
            s1 += b.x * x.x + b.y * x.y + b.z * x.z + b.w * x.w;
        }
        ps[sk][sq] = s0;
        ps[sk][sq + 1] = s1;
        __syncthreads();
        if (tid < QB) {
            // Keys a query may see in this tile.
            const int seen = max(0, min(KB, start + t0 + tid + 1 - k0));
            float m = top[tid];
            for (int c = 0; c < seen; ++c) m = fmaxf(m, ps[c][tid]);
            const float f = m > top[tid] ? expf(top[tid] - m) : 1.f;
            float sum = mass[tid] * f;
            for (int c = 0; c < KB; ++c) {
                const float e = c < seen ? expf(ps[c][tid] - m) : 0.f;
                ps[c][tid] = e;
                sum += e;
            }
            top[tid] = m; mass[tid] = sum; shrink[tid] = f;
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < PER; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] *= shrink[oq + i];
        #pragma unroll 4
        for (int c = 0; c < KB; ++c) {
            const float4 v = reinterpret_cast<const float4*>(vs[c])[od];
            #pragma unroll
            for (int i = 0; i < PER; ++i) {
                const float p = ps[c][oq + i];
                acc[i][0] = fmaf(p, v.x, acc[i][0]);
                acc[i][1] = fmaf(p, v.y, acc[i][1]);
                acc[i][2] = fmaf(p, v.z, acc[i][2]);
                acc[i][3] = fmaf(p, v.w, acc[i][3]);
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < PER; ++i) {
        const int t = t0 + oq + i;
        if (t >= T) continue;
        const float inv = 1.f / mass[oq + i];
        reinterpret_cast<float4*>(out + int64_t(t) * heads * HD + h * HD)[od] =
            make_float4(acc[i][0] * inv, acc[i][1] * inv, acc[i][2] * inv, acc[i][3] * inv);
    }
}

template <int HD>
static void launch(const float* q, const float* keys, const float* values, float* out, int start, int T, int heads,
                   int kv_heads, cudaStream_t s) {
    if (T >= 16) {
        const dim3 grid((T + QB - 1) / QB, heads);
        attn_tiled_kernel<HD><<<grid, 256, 0, s>>>(q, keys, values, out, start, T, heads, kv_heads);
    } else {
        // Few blocks: split the positions over more warps to use the GPU.
        const int warps = T * heads >= 256 ? 4 : MAX_WARPS;
        attn_kernel<HD><<<T * heads, 32 * warps, 0, s>>>(q, keys, values, out, start, heads, kv_heads);
    }
}

extern "C" int di_attention(const float* q, const float* keys, const float* values, float* out, int start, int T,
                            int heads, int kv_heads, int head_dim, void* stream) {
    switch (head_dim) {
        case 64: launch<64>(q, keys, values, out, start, T, heads, kv_heads, (cudaStream_t)stream); break;
        case 128: launch<128>(q, keys, values, out, start, T, heads, kv_heads, (cudaStream_t)stream); break;
        default: return int(cudaErrorInvalidValue);
    }
    return int(cudaGetLastError());
}
