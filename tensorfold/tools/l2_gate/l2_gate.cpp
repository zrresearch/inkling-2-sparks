// The go/kill gate for staging dense Q8 weights in L2 before their reader (panel idea claude-1): tf_ink2_q8dot_r1_c1 at
// one row on the o (4608 x 3072) and q (3072 x 4608) shapes, timed alone after: an L2 flush (cold), the same call
// (warm), tf_ink2_l2_prefetch's bulk hint, and a real-load touch. Kill the idea below 1.5x cold/touched.
// usage: l2_gate OPS.cubin TOUCH.cubin
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* s_; cuGetErrorString(r_, &s_); fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, s_); exit(2); } } while (0)
int main(int argc, char** argv) {
    CK(cuInit(0)); CUdevice dev; CK(cuDeviceGet(&dev, 0)); CUcontext ctx; CK(cuDevicePrimaryCtxRetain(&ctx, dev)); CK(cuCtxSetCurrent(ctx));
    CUmodule m, t; CK(cuModuleLoad(&m, argv[1])); CK(cuModuleLoad(&t, argv[2]));
    CUfunction q8, pf, touch; CK(cuModuleGetFunction(&q8, m, "tf_ink2_q8dot_r1_c1")); CK(cuModuleGetFunction(&pf, m, "tf_ink2_l2_prefetch")); CK(cuModuleGetFunction(&touch, t, "l2g_touch"));
    CUstream st; CK(cuStreamCreate(&st, CU_STREAM_DEFAULT));
    const long long flushB = 96ll << 20; CUdeviceptr fl, sink; CK(cuMemAlloc(&fl, flushB)); CK(cuMemsetD8(fl, 1, flushB)); CK(cuMemAlloc(&sink, 64));
    struct Shape { const char* name; int J, C; } shapes[] = {{"o 4608x3072", 4608, 3072}, {"q 3072x4608", 3072, 4608}};
    for (auto& sh : shapes) {
        const size_t wb = static_cast<size_t>(sh.J) * sh.C, sb = static_cast<size_t>(sh.J) * (sh.C / 128) * 4;
        CUdeviceptr W, S, X, O; CK(cuMemAlloc(&W, wb)); CK(cuMemAlloc(&S, sb)); CK(cuMemAlloc(&X, sh.C * 2)); CK(cuMemAlloc(&O, sh.J * 4));
        CK(cuMemsetD8(W, 3, wb)); CK(cuMemsetD32(S, 0x3c000000, sb / 4)); CK(cuMemsetD16(X, 0x3f80, sh.C));
        int rows = 1, J = sh.J, C = sh.C, ob = 1, act = 0;
        void* qa[] = {&X, &W, &S, &O, &rows, &J, &C, &ob, &act};
        auto q = [&] { CK(cuLaunchKernel(q8, (J + 7) / 8, 1, 1, 256, 1, 1, 0, st, qa, nullptr)); };
        long long fw = flushB / 4; void* fa[] = {&fl, &fw, &sink};
        auto flush = [&] { CK(cuLaunchKernel(touch, 192, 1, 1, 256, 1, 1, 0, st, fa, nullptr)); };
        long long ww = wb / 4; long long ws = sb / 4; void* ta[] = {&W, &ww, &sink}; void* tsa[] = {&S, &ws, &sink};
        auto tch = [&] { CK(cuLaunchKernel(touch, 192, 1, 1, 256, 1, 1, 0, st, ta, nullptr)); CK(cuLaunchKernel(touch, 48, 1, 1, 256, 1, 1, 0, st, tsa, nullptr)); };
        long long pb = wb, ps = sb; void* pa[] = {&W, &pb}; void* psa[] = {&S, &ps};
        auto hint = [&] { CK(cuLaunchKernel(pf, 48, 1, 1, 256, 1, 1, 0, st, pa, nullptr)); CK(cuLaunchKernel(pf, 8, 1, 1, 256, 1, 1, 0, st, psa, nullptr)); };
        CUevent a, b; CK(cuEventCreate(&a, 0)); CK(cuEventCreate(&b, 0));
        auto timed = [&](auto pre, bool syncPre) {
            double tot = 0; const int n = 60;
            for (int i = 0; i < n; ++i) {
                flush(); pre(); if (syncPre) CK(cuStreamSynchronize(st));
                CK(cuEventRecord(a, st)); q(); CK(cuEventRecord(b, st)); CK(cuEventSynchronize(b));
                float ms; CK(cuEventElapsedTime(&ms, a, b)); tot += ms;
            }
            return tot / n * 1000.0;
        };
        // every step queued without host syncs: the events then time the GPU alone (a synced host adds its submit gap)
        const double cold = timed([] {}, false), warm = timed([&] { q(); }, false), hinted = timed([&] { hint(); }, false),
                     touched = timed([&] { tch(); }, false);
        printf("%s (%.1f MB): cold %.1f us (%.0f GB/s), warm %.1f us (%.2fx, %.0f GB/s), after hint %.1f us (%.2fx), after touch %.1f us (%.2fx)\n",
               sh.name, (wb + sb) / 1e6, cold, (wb + sb) / cold / 1e3, warm, cold / warm, (wb + sb) / warm / 1e3, hinted, cold / hinted, touched, cold / touched);
    }
    return 0;
}
