// Reconstructs bf16 weights from packed stage codes. Loaded with ctypes by native.py.
#include <cuda_runtime.h>
#include <cstdint>

static __device__ __forceinline__ float bf16_to_f32(uint16_t v) {
    return __uint_as_float(uint32_t(v) << 16);
}
static __device__ __forceinline__ uint16_t f32_to_bf16(float f) {  // round to nearest even
    uint32_t u = __float_as_uint(f);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// scales is laid out [stages][rows][cols / group].
__global__ void dequant_kernel(const uint8_t* codes, const uint16_t* scales, uint16_t* out,
                               int64_t rows, int cols, int group, int stages, int embed) {
    const int64_t n = rows * cols, plane = rows * (cols / group);
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < n;
         i += (int64_t)gridDim.x * blockDim.x) {
        const int64_t g = i / group;
        const uint32_t c = codes[i];
        float v;
        if (embed) {
            v = (float(c & 15u) - 7.5f) * bf16_to_f32(scales[g]);
            if (stages > 1) v += (float(c >> 4) - 7.5f) * bf16_to_f32(scales[plane + g]);
        } else {
            v = (float(c & 3u) - 1.5f) * bf16_to_f32(scales[g]);
            if (stages > 1) v += (float((c >> 2) & 3u) - 1.5f) * bf16_to_f32(scales[plane + g]);
            if (stages > 2) v += (float(c >> 4) - 7.5f) * bf16_to_f32(scales[2 * plane + g]);
        }
        out[i] = f32_to_bf16(v);
    }
}

// Runs on the caller's current device and default stream, so it orders with PyTorch work.
extern "C" __declspec(dllexport) int pq_dequant(const void* codes, const void* scales, void* out,
                                                int64_t rows, int cols, int group, int stages, int embed) {
    const int64_t n = rows * cols;
    const int block = 256;
    const int64_t want = (n + block - 1) / block;
    const int grid = int(want < 65536 ? want : 65536);
    dequant_kernel<<<grid, block>>>((const uint8_t*)codes, (const uint16_t*)scales, (uint16_t*)out,
                                    rows, cols, group, stages, embed);
    return int(cudaGetLastError());
}
