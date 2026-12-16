// Patch 0018's check: tf_ink2_route_ilp against tf_ink2_route (the fused router, E 384, C 4608, top 8): scores, picks
// and weights byte-equal over random rows (some with tied scores), rows 1..16; then each kernel's time a call.
// usage: route_ilp OPS.cubin
#include <cuda.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#define CK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* s_; cuGetErrorString(r_, &s_); fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, s_); exit(2); } } while (0)
static std::mt19937_64 rng(0x18u);
static uint16_t tobf(float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7fff + ((u >> 16) & 1); return u >> 16; }
int main(int argc, char** argv) {
    CK(cuInit(0)); CUdevice dev; CK(cuDeviceGet(&dev, 0)); CUcontext ctx; CK(cuDevicePrimaryCtxRetain(&ctx, dev)); CK(cuCtxSetCurrent(ctx));
    CUmodule m; CK(cuModuleLoad(&m, argv[1]));
    CUfunction f[2]; CK(cuModuleGetFunction(&f[0], m, "tf_ink2_route")); CK(cuModuleGetFunction(&f[1], m, "tf_ink2_route_ilp"));
    CUstream st; CK(cuStreamCreate(&st, CU_STREAM_DEFAULT));
    int E = 384, C = 4608, K = 8; float scale = 2.5f;
    std::normal_distribution<float> g(0.0f, 1.0f);
    std::vector<uint16_t> w(static_cast<size_t>(E) * C);
    for (auto& v : w) v = tobf(0.02f * g(rng));
    for (int c = 0; c < C; ++c) w[static_cast<size_t>(7) * C + c] = w[static_cast<size_t>(300) * C + c];  // tied experts 7, 300
    std::vector<float> bias(E); for (auto& b : bias) b = 0.01f * g(rng);
    CUdeviceptr W, B; CK(cuMemAlloc(&W, w.size() * 2)); CK(cuMemcpyHtoD(W, w.data(), w.size() * 2)); CK(cuMemAlloc(&B, E * 4)); CK(cuMemcpyHtoD(B, bias.data(), E * 4));
    int pass = 0, fail = 0;
    for (int rows : {1, 2, 3, 4, 6, 8, 12, 16}) for (int trial = 0; trial < 4; ++trial) {
        std::vector<uint16_t> x(static_cast<size_t>(rows) * C); for (auto& v : x) v = tobf(g(rng));
        CUdeviceptr X; CK(cuMemAlloc(&X, x.size() * 2)); CK(cuMemcpyHtoD(X, x.data(), x.size() * 2));
        std::vector<uint8_t> outs[2];
        CUdeviceptr Sc[2], P[2], Wt[2], Dn[2];
        for (int k = 0; k < 2; ++k) {
            CK(cuMemAlloc(&Sc[k], rows * E * 4)); CK(cuMemAlloc(&P[k], rows * K * 4)); CK(cuMemAlloc(&Wt[k], rows * K * 4)); CK(cuMemAlloc(&Dn[k], rows * 4));
            CK(cuMemsetD8(Sc[k], 0x11 * (k + 1), rows * E * 4)); CK(cuMemsetD8(Dn[k], 0, rows * 4));
            void* a[] = {&X, &W, &Sc[k], &E, &C, &B, &P[k], &Wt[k], &K, &scale, &Dn[k]};
            CK(cuLaunchKernel(f[k], rows, (E + 7) / 8, 1, 256, 1, 1, 0, st, a, nullptr)); CK(cuStreamSynchronize(st));
            std::vector<uint8_t> o(rows * (E + 2 * K + 1) * 4);
            CK(cuMemcpyDtoH(o.data(), Sc[k], rows * E * 4)); CK(cuMemcpyDtoH(o.data() + rows * E * 4, P[k], rows * K * 4));
            CK(cuMemcpyDtoH(o.data() + rows * (E + K) * 4, Wt[k], rows * K * 4)); CK(cuMemcpyDtoH(o.data() + rows * (E + 2 * K) * 4, Dn[k], rows * 4));
            outs[k] = o;
        }
        if (outs[0] == outs[1]) ++pass; else { ++fail; printf("FAIL rows=%d trial=%d\n", rows, trial); }
        if (trial == 0) {
            CUevent e0, e1; CK(cuEventCreate(&e0, 0)); CK(cuEventCreate(&e1, 0)); float ms[2];
            for (int k = 0; k < 2; ++k) {
                void* a[] = {&X, &W, &Sc[k], &E, &C, &B, &P[k], &Wt[k], &K, &scale, &Dn[k]};
                for (int i = 0; i < 50; ++i) CK(cuLaunchKernel(f[k], rows, (E + 7) / 8, 1, 256, 1, 1, 0, st, a, nullptr));
                CK(cuEventRecord(e0, st));
                for (int i = 0; i < 500; ++i) CK(cuLaunchKernel(f[k], rows, (E + 7) / 8, 1, 256, 1, 1, 0, st, a, nullptr));
                CK(cuEventRecord(e1, st)); CK(cuEventSynchronize(e1)); CK(cuEventElapsedTime(&ms[k], e0, e1));
            }
            printf("time rows=%2d: route %6.2f us, route_ilp %6.2f us (%.2fx, %.1f us saved)\n", rows, ms[0] * 2, ms[1] * 2, ms[0] / ms[1], (ms[0] - ms[1]) * 2);
        }
        for (int k = 0; k < 2; ++k) { cuMemFree(Sc[k]); cuMemFree(P[k]); cuMemFree(Wt[k]); cuMemFree(Dn[k]); }
        cuMemFree(X);
    }
    printf("%d cases byte-equal, %d differ\n", pass, fail);
    return fail ? 1 : 0;
}
