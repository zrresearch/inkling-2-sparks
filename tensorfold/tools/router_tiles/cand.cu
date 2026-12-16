// Candidates for a faster tf_ink2_rowdot_tiles with the same bits: lane l of a warp still sums columns l, l + 32, ...
// in order (fmul then fadd, as --fmad=false compiles the original) and the same xor tree; tiles stay bf16 in shared
// memory, filled by cp.async in two stages, and a thread holds R rows x J outputs.
#include <cstdint>

namespace ink2c {
constexpr int kCols = 128;
__device__ __forceinline__ float bf(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }
__device__ __forceinline__ void cp16(void* s, const void* g, bool ok) {
    const unsigned sa = static_cast<unsigned>(__cvta_generic_to_shared(s));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(g), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void wait1() { asm volatile("cp.async.wait_group 1;\n" ::); }

template <int R, int J, int WR>
__device__ __forceinline__ void rowdot(const uint16_t* __restrict__ x, const uint16_t* __restrict__ W, float* __restrict__ out,
                                       int rows, int nJ, int C, int act) {
    constexpr int WJ = 8 / WR, BR = WR * R, BJ = WJ * J, T = BR + BJ;
    __shared__ __align__(16) uint16_t sm[2][T][kCols];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, rg = warp % WR, og = warp / WR;
    const int j0 = blockIdx.x * BJ, r0 = blockIdx.y * BR;
    constexpr int L = (T * (kCols / 8) + 255) / 256;  // 16-byte copies a thread a stage
    const uint16_t* gp[L];
    unsigned sp[L];
    bool gok[L];
#pragma unroll
    for (int k = 0; k < L; ++k) {
        const int e = threadIdx.x + 256 * k, r = e / (kCols / 8), c = (e % (kCols / 8)) * 8;
        const bool wrow = r >= BR;
        const int src = wrow ? j0 + r - BR : r0 + r;
        gok[k] = e < T * (kCols / 8) && src < (wrow ? nJ : rows);
        gp[k] = (wrow ? W : x) + (gok[k] ? static_cast<size_t>(src) * C + c : 0);
        sp[k] = static_cast<unsigned>(__cvta_generic_to_shared(&sm[0][e < T * (kCols / 8) ? r : 0][c]));
    }
    auto load = [&](int st, int c0) {
#pragma unroll
        for (int k = 0; k < L; ++k) {
            if (T * (kCols / 8) % 256 != 0 && threadIdx.x + 256 * k >= T * (kCols / 8)) continue;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sp[k] + st * T * kCols * 2),
                         "l"(gp[k] + (gok[k] ? c0 : 0)), "r"(gok[k] ? 16 : 0));
        }
        commit();
    };
    float acc[R][J];
#pragma unroll
    for (int i = 0; i < R; ++i)
#pragma unroll
        for (int j = 0; j < J; ++j) acc[i][j] = 0.0f;
    const int n = C / kCols;
    load(0, 0);
    for (int t = 0; t < n; ++t) {
        if (t + 1 < n) load((t + 1) & 1, (t + 1) * kCols); else commit();
        wait1();
        __syncthreads();
        const int st = t & 1;
#pragma unroll
        for (int m = 0; m < kCols / 32; ++m) {
            const int c = m * 32 + lane;
            float xv[R], wv[J];
#pragma unroll
            for (int i = 0; i < R; ++i) xv[i] = bf(sm[st][rg * R + i][c]);
#pragma unroll
            for (int j = 0; j < J; ++j) wv[j] = bf(sm[st][BR + og * J + j][c]);
#pragma unroll
            for (int i = 0; i < R; ++i)
#pragma unroll
                for (int j = 0; j < J; ++j) acc[i][j] = __fadd_rn(acc[i][j], __fmul_rn(xv[i], wv[j]));
        }
        __syncthreads();
    }
    // every lane ends the xor tree with the same bits (each step adds the same two values), so lane q % 32 keeps
    // output q and the sigmoid runs once a lane rather than once a warp an output
    constexpr int Q = (R * J + 31) / 32;
    float mine[Q];
#pragma unroll
    for (int q = 0; q < R * J; ++q) {
        float v = acc[q / J][q % J];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == q % 32) mine[q / 32] = v;
    }
#pragma unroll
    for (int k = 0; k < Q; ++k) {
        const int q = k * 32 + lane;
        if (q >= R * J) break;
        const int row = r0 + rg * R + q / J, col = j0 + og * J + q % J;
        if (row >= rows || col >= nJ) continue;
        const float s = mine[k];
        out[static_cast<size_t>(row) * nJ + col] = act == 1 ? 1.0f / (1.0f + expf(-s)) : s;
    }
}
}  // namespace ink2c

#define CAND(R, J, WR, MINB)                                                                                              \
    extern "C" __global__ void __launch_bounds__(256, MINB) tf_cand_##R##_##J##_##WR(                                   \
        const uint16_t* __restrict__ x, const uint16_t* __restrict__ W, float* __restrict__ out, int rows, int nJ, int C, \
        int act) {                                                                                                        \
        ink2c::rowdot<R, J, WR>(x, W, out, rows, nJ, C, act);                                                             \
    }
CAND(8, 16, 4, 1)  // 32 rows x 32 outs
CAND(4, 16, 8, 2)  // 32 x 16 (the original's tile)
CAND(8, 8, 4, 2)   // 32 x 16
CAND(8, 8, 8, 2)   // 64 x 8
CAND(4, 8, 4, 2)   // 16 x 16
CAND(16, 8, 4, 1)  // 64 x 16
