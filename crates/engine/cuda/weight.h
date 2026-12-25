// A weight matrix as the kernels see it, and the one definition of how it is reconstructed
// (docs/FORMAT.md section 5). Every kernel that reads weights goes through load_w.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

// Mirrors `Weight` in src/cuda.rs. A null pointer means "not loaded"; the path is picked from what is
// set, so attaching a residual is only a pointer assignment.
struct Weight {
    const uint8_t* codes[3];    // bit-packed codes per active stage, exactly as in the file
    const uint16_t* scales[3];  // bf16 [rows][cols / group]
    const uint16_t* full;       // bf16 [rows][cols]; overrides the stages
    const uint16_t* bias;       // bf16 [rows] or null
    int rows, cols, group, embed;
};

// FULL: 16-bit. L2/L22/L224: linear at 2, 4, 8 bits. L4/L44: embedding/head at 4 (or 2) and 8 bits.
enum Layout { FULL, L2, L22, L224, L4, L44, BAD_LAYOUT };

inline Layout layout_of(const Weight& w) {
    if (w.full) return FULL;
    if (!w.codes[0] || w.group % 32 || w.cols % w.group) return BAD_LAYOUT;
    if (w.embed) return w.codes[1] ? L44 : L4;
    return !w.codes[1] ? L2 : !w.codes[2] ? L22 : L224;
}

__device__ __forceinline__ float bf16(uint16_t v) { return __uint_as_float(uint32_t(v) << 16); }

// Adds (or, for the first stage, sets) level * scale for N weights starting at (row, col).
template <int N, int BITS, bool FIRST>
__device__ __forceinline__ void add_stage(const Weight& w, int k, int64_t row, int col, float* out) {
    constexpr int BYTES = N * BITS / 8;
    const uint8_t* p = w.codes[k] + (row * w.cols + col) * BITS / 8;
    uint32_t words[(BYTES + 3) / 4];
    if constexpr (BYTES == 2) {
        words[0] = *reinterpret_cast<const uint16_t*>(p);
    } else if constexpr (BYTES == 4) {
        words[0] = *reinterpret_cast<const uint32_t*>(p);
    } else if constexpr (BYTES == 8) {
        const uint2 v = *reinterpret_cast<const uint2*>(p);
        words[0] = v.x; words[1] = v.y;
    } else {
        static_assert(BYTES == 16, "unsupported chunk");
        const uint4 v = *reinterpret_cast<const uint4*>(p);
        words[0] = v.x; words[1] = v.y; words[2] = v.z; words[3] = v.w;
    }
    const float scale = bf16(w.scales[k][row * (w.cols / w.group) + col / w.group]);
    constexpr uint32_t mask = (1u << BITS) - 1;
    // level = code - (L - 1) / 2, exactly. An integer-to-float conversion per weight would run at a
    // fraction of the FMA rate, so the code is ORed into 2^22 (spacing 0.5) and the offset subtracted.
    constexpr float base = 4194304.f + mask * 0.5f;
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        const uint32_t code = (words[j * BITS / 32] >> (j * BITS % 32)) & mask;
        const float v = (__uint_as_float(0x4a800000u | code << 1) - base) * scale;
        if constexpr (FIRST) out[j] = v; else out[j] += v;
    }
}

// out[0..N) = weights (row, col..col+N). N is 8, 16 or 32 and col a multiple of N; FULL takes 8 or 16.
template <Layout L, int N>
__device__ __forceinline__ void load_w(const Weight& w, int64_t row, int col, float* out) {
    if constexpr (L == FULL) {
        const uint4* p = reinterpret_cast<const uint4*>(w.full + row * w.cols + col);
        #pragma unroll
        for (int i = 0; i < N / 8; ++i) {
            const uint4 v = p[i];
            const uint32_t u[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                out[i * 8 + j * 2] = __uint_as_float(u[j] << 16);
                out[i * 8 + j * 2 + 1] = __uint_as_float(u[j] & 0xffff0000u);
            }
        }
    } else if constexpr (L == L4 || L == L44) {
        add_stage<N, 4, true>(w, 0, row, col, out);
        if constexpr (L == L44) add_stage<N, 4, false>(w, 1, row, col, out);
    } else {
        add_stage<N, 2, true>(w, 0, row, col, out);
        if constexpr (L != L2) add_stage<N, 2, false>(w, 1, row, col, out);
        if constexpr (L == L224) add_stage<N, 4, false>(w, 2, row, col, out);
    }
}

// Calls fn.template operator()<L>() for the layout of w.
#define DISPATCH_LAYOUT(w, call)                      \
    switch (layout_of(w)) {                           \
        case FULL: { constexpr Layout L = FULL; call; break; } \
        case L2:   { constexpr Layout L = L2;   call; break; } \
        case L22:  { constexpr Layout L = L22;  call; break; } \
        case L224: { constexpr Layout L = L224; call; break; } \
        case L4:   { constexpr Layout L = L4;   call; break; } \
        case L44:  { constexpr Layout L = L44;  call; break; } \
        default: return int(cudaErrorInvalidValue);   \
    }
