// Patch 0018's check: tf_exl3_experts_rot_in4 (blocks of 4 warps, gate and up per warp) against
// tf_exl3_experts_rot_in (one warp a block a matrix): xg and xu byte-equal over prompt rows 768 / 2048 / 4096, 8 slots,
// K 4608, 384 experts, picks uniform or skewed with skipped slots (-1 and E); then their times.
// usage: rot_in4 EXL3_EXPERTS.cubin
#include <cuda.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#define CK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* s_; cuGetErrorString(r_, &s_); fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, s_); exit(2); } } while (0)
struct RotInArgs { CUdeviceptr x; int x_stride; int x_dtype; CUdeviceptr pick, suh0, suh1, out0, out1; int k, slots, experts; };
static std::mt19937_64 rng(0x180u);
static uint16_t tobf(float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7fff + ((u >> 16) & 1); return u >> 16; }
static uint16_t tohalf(float f) { uint32_t u; memcpy(&u, &f, 4); const uint32_t s = (u >> 16) & 0x8000; const int e = (int)((u >> 23) & 0xff) - 127 + 15; if (e <= 0) return s; return s | (e << 10) | ((u >> 13) & 0x3ff); }
int main(int argc, char** argv) {
    CK(cuInit(0)); CUdevice dev; CK(cuDeviceGet(&dev, 0)); CUcontext ctx; CK(cuDevicePrimaryCtxRetain(&ctx, dev)); CK(cuCtxSetCurrent(ctx));
    CUmodule m; CK(cuModuleLoad(&m, argv[1])); CUfunction f1, f4;
    CK(cuModuleGetFunction(&f1, m, "tf_exl3_experts_rot_in")); CK(cuModuleGetFunction(&f4, m, "tf_exl3_experts_rot_in4"));
    CUstream st; CK(cuStreamCreate(&st, CU_STREAM_DEFAULT));
    const int K = 4608, E = 384, slots = 8;
    std::normal_distribution<float> g(0.0f, 1.0f);
    std::vector<uint16_t> s0((size_t)E * K), s1((size_t)E * K);
    for (auto& v : s0) v = tohalf(0.5f + 0.25f * std::fabs(g(rng))); for (auto& v : s1) v = tohalf(-(0.5f + 0.25f * std::fabs(g(rng))));
    CUdeviceptr S0, S1; CK(cuMemAlloc(&S0, s0.size() * 2)); CK(cuMemcpyHtoD(S0, s0.data(), s0.size() * 2)); CK(cuMemAlloc(&S1, s1.size() * 2)); CK(cuMemcpyHtoD(S1, s1.data(), s1.size() * 2));
    int pass = 0, fail = 0;
    for (int rows : {768, 2048, 4096}) for (int skew = 0; skew < 2; ++skew) {
        const int P = rows * slots;
        std::vector<uint16_t> x((size_t)rows * K); for (auto& v : x) v = tobf(g(rng));
        std::vector<int> pick(P);
        for (int i = 0; i < P; ++i) { int e = skew ? (int)(std::fabs(g(rng)) * 12) % E : (int)(rng() % E); if (rng() % 17 == 0) e = (rng() & 1) ? -1 : E; pick[i] = e; }
        CUdeviceptr X, Pk, O[2][2]; CK(cuMemAlloc(&X, x.size() * 2)); CK(cuMemcpyHtoD(X, x.data(), x.size() * 2)); CK(cuMemAlloc(&Pk, P * 4)); CK(cuMemcpyHtoD(Pk, pick.data(), P * 4));
        const size_t ob = (size_t)P * K * 2;
        for (int v = 0; v < 2; ++v) for (int mtx = 0; mtx < 2; ++mtx) { CK(cuMemAlloc(&O[v][mtx], ob)); CK(cuMemsetD8(O[v][mtx], 0x3c, ob)); }
        RotInArgs a1{X, K, 1, Pk, S0, S1, O[0][0], O[0][1], K, slots, E}, a4{X, K, 1, Pk, S0, S1, O[1][0], O[1][1], K, slots, E};
        void* p1[] = {&a1}; void* p4[] = {&a4};
        auto l1 = [&] { CK(cuLaunchKernel(f1, P, K / 128, 2, 32, 1, 1, 0, st, p1, nullptr)); };
        auto l4 = [&] { CK(cuLaunchKernel(f4, P, K / 512, 1, 128, 1, 1, 0, st, p4, nullptr)); };
        l1(); l4(); CK(cuStreamSynchronize(st));
        bool same = true;
        for (int mtx = 0; mtx < 2; ++mtx) { std::vector<uint8_t> h1(ob), h4(ob); CK(cuMemcpyDtoH(h1.data(), O[0][mtx], ob)); CK(cuMemcpyDtoH(h4.data(), O[1][mtx], ob)); same = same && h1 == h4; }
        if (same) ++pass; else { ++fail; printf("FAIL rows=%d skew=%d\n", rows, skew); }
        CUevent e0, e1; CK(cuEventCreate(&e0, 0)); CK(cuEventCreate(&e1, 0)); float ms[2];
        for (int v = 0; v < 2; ++v) {
            for (int i = 0; i < 3; ++i) { if (v) l4(); else l1(); }
            CK(cuEventRecord(e0, st)); for (int i = 0; i < 20; ++i) { if (v) l4(); else l1(); } CK(cuEventRecord(e1, st)); CK(cuEventSynchronize(e1)); CK(cuEventElapsedTime(&ms[v], e0, e1));
        }
        printf("time rows=%4d %s: rot_in %8.1f us, rot_in4 %8.1f us (%.2fx)\n", rows, skew ? "skewed " : "uniform", ms[0] * 50, ms[1] * 50, ms[0] / ms[1]);
        cuMemFree(X); cuMemFree(Pk); for (int v = 0; v < 2; ++v) for (int mtx = 0; mtx < 2; ++mtx) cuMemFree(O[v][mtx]);
    }
    printf("%d cases byte-equal, %d differ\n", pass, fail);
    return fail ? 1 : 0;
}
