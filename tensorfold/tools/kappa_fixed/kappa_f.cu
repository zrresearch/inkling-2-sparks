// Round 9 screen: tf_ink2s_kappa with the live row count (7) and C (4608) fixed, the k < C branch split into two loops.
// Each lane walks the same k in the same order and keeps the same separate multiply and add (--fmad=false), so the sums
// are unchanged.
#include "inkling2/mtp.cu"
template <int RF, int CF>
__device__ __forceinline__ void kappaFixed(const uint16_t* __restrict__ hidden, const uint16_t* __restrict__ f,
                                           const uint16_t* __restrict__ W, const uint16_t* __restrict__ bias,
                                           float* __restrict__ out, int R) {
    using namespace ink2s;
    const int o = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (o >= 3 * R) return;
    const uint16_t* w = W + static_cast<size_t>(o) * (2 * R + 2 * CF) + 2 * R;
    float acc[RF];
#pragma unroll
    for (int r = 0; r < RF; ++r) acc[r] = 0.0f;
    float fsum = 0.0f;
#pragma unroll 4
    for (int k = lane; k < CF; k += 32) {
        const float wk = bf(w[k]);
#pragma unroll
        for (int r = 0; r < RF; ++r) acc[r] += wk * bf(hidden[static_cast<size_t>(r) * CF + k]);
    }
#pragma unroll 4
    for (int k = lane; k < CF; k += 32) fsum += bf(w[CF + k]) * bf(f[k]);
    fsum = tf_common::warp_sum(fsum);
#pragma unroll
    for (int r = 0; r < RF; ++r) {
        const float s = tf_common::warp_sum(acc[r]);
        if (lane == 0) out[static_cast<size_t>(r) * 3 * R + o] = s + fsum + bf(bias[o]);
    }
}
extern "C" __global__ void __launch_bounds__(256) tf_ink2s_kappa_r7(const uint16_t* __restrict__ hidden, const uint16_t* __restrict__ f,
                                                                    const uint16_t* __restrict__ W, const uint16_t* __restrict__ bias,
                                                                    float* __restrict__ out, int rows, int C, int R) {
    kappaFixed<7, 4608>(hidden, f, W, bias, out, R);
}

// Round 9 screen: tf_ink2s_resnorm_parts with P = 2 and C = 4608 fixed (18 columns a thread at 256 threads); each
// column's s is kept in a register between the sum-of-squares pass and the output pass instead of re-reading both
// partials and resid. Same s bits, same ss order, same outputs.
extern "C" __global__ void __launch_bounds__(256) tf_ink2s_resnorm_parts_c(const float* __restrict__ parts, long long stride, int P,
                                                                           const uint16_t* resid, const uint16_t* __restrict__ w,
                                                                           uint16_t* new_resid, uint16_t* __restrict__ out, int C,
                                                                           float eps) {
    using namespace ink2s;
    constexpr int CF = 4608, NI = CF / 256;
    __shared__ float sh[32];
    const size_t row = blockIdx.x;
    float sv[NI];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < NI; ++i) {
        const size_t at = row * CF + threadIdx.x + i * 256;
        float y = parts[at];
        y += parts[stride + at];
        const float s = bfr(y) + bf(resid[at]);
        sv[i] = s;
        ss += s * s;
    }
    const float r = rsqrtf(blockSum(ss, sh) / CF + eps);
#pragma unroll
    for (int i = 0; i < NI; ++i) {
        const int d = threadIdx.x + i * 256;
        const size_t at = row * CF + d;
        new_resid[at] = tobf(sv[i]);
        out[at] = tobf(sv[i] * r * bf(w[d]));
    }
}
