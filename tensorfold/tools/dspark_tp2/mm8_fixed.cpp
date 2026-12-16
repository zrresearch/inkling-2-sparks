// Panel V5 round 8 U4: tf_ink2s_mm8{,f}_m1 at 8 rows against the same body with the row count fixed (_r8): outputs
// byte for byte and time on the TP=2 drafter projections (cold weights). usage: mm8_fixed MTP.fatbin
#include <cuda.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include <algorithm>
#define CK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* s; cuGetErrorString(r_, &s); fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, s); exit(2); } } while (0)
static uint16_t tobf(float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7fff + ((u >> 16) & 1); return u >> 16; }
int main(int argc, char** argv) {
  CK(cuInit(0)); CUdevice dev; CK(cuDeviceGet(&dev, 0)); CUcontext ctx; CK(cuDevicePrimaryCtxRetain(&ctx, dev)); CK(cuCtxSetCurrent(ctx));
  CUmodule m; CK(cuModuleLoad(&m, argv[1]));
  CUstream st; CK(cuStreamCreate(&st, 0)); CUevent e0, e1; CK(cuEventCreate(&e0, 0)); CK(cuEventCreate(&e1, 0));
  std::mt19937 rng(4); std::normal_distribution<float> nd(0, 1);
  const size_t flushb = 64u << 20; CUdeviceptr flush; CK(cuMemAlloc(&flush, flushb));
  float fl = 1e30f; for (int k = 0; k < 3; ++k) { CK(cuEventRecord(e0, st)); for (int i = 0; i < 20; ++i) CK(cuMemsetD8Async(flush, i, flushb, st)); CK(cuEventRecord(e1, st)); CK(cuEventSynchronize(e1)); float ms; CK(cuEventElapsedTime(&ms, e0, e1)); fl = std::min(fl, ms / 20); }
  struct P { const char* n; int N, K; bool f; } ps[] = {{"qkv", 4096, 4608, false}, {"o", 4608, 3072, true}, {"gu", 18432, 4608, false}, {"down", 4608, 9216, true}};
  printf("proj  N      K      rows  base us   r8 us   speedup  out\n");
  float tb = 0, tf = 0;
  for (auto& p : ps) {
    std::vector<uint8_t> w((size_t)p.N * p.K); for (auto& v : w) { uint8_t b = rng() & 0xff; if ((b & 0x7f) == 0x7f) b ^= 1; v = b; }
    std::vector<float> sc(p.N); for (auto& v : sc) v = 0.01f;
    std::vector<uint16_t> x((size_t)8 * p.K); for (auto& v : x) v = tobf(nd(rng));
    CUdeviceptr dw, ds, dx, o[2]; CK(cuMemAlloc(&dw, w.size())); CK(cuMemcpyHtoD(dw, w.data(), w.size())); CK(cuMemAlloc(&ds, sc.size() * 4)); CK(cuMemcpyHtoD(ds, sc.data(), sc.size() * 4));
    CK(cuMemAlloc(&dx, x.size() * 2)); CK(cuMemcpyHtoD(dx, x.data(), x.size() * 2)); CK(cuMemAlloc(&o[0], (size_t)8 * p.N * 4)); CK(cuMemAlloc(&o[1], (size_t)8 * p.N * 4));
    const std::string b = p.f ? "tf_ink2s_mm8f_m1" : "tf_ink2s_mm8_m1";
    CUfunction f[2]; CK(cuModuleGetFunction(&f[0], m, b.c_str())); CK(cuModuleGetFunction(&f[1], m, (b + "_r8").c_str()));
    float t[2]; std::vector<uint8_t> h[2];
    for (int v = 0; v < 2; ++v) {
      int K = p.K, N = p.N, rows = 8; CUdeviceptr out = o[v]; void* a[] = {&dx, &K, &dw, &ds, &out, &N, &rows, &N, &K};
      CK(cuMemsetD8Async(o[v], v ? 0x5a : 0xa5, (size_t)8 * p.N * 4, st)); CK(cuLaunchKernel(f[v], (p.N + 31) / 32, 1, 1, 256, 1, 1, 0, st, a, 0)); CK(cuStreamSynchronize(st));
      h[v].resize((size_t)8 * p.N * (p.f ? 4 : 2)); CK(cuMemcpyDtoH(h[v].data(), o[v], h[v].size()));
      t[v] = 1e30f;
      for (int k = 0; k < 5; ++k) { CK(cuEventRecord(e0, st)); for (int i = 0; i < 20; ++i) { CK(cuMemsetD8Async(flush, i, flushb, st)); CK(cuLaunchKernel(f[v], (p.N + 31) / 32, 1, 1, 256, 1, 1, 0, st, a, 0)); }
        CK(cuEventRecord(e1, st)); CK(cuEventSynchronize(e1)); float ms; CK(cuEventElapsedTime(&ms, e0, e1)); t[v] = std::min(t[v], (ms / 20 - fl) * 1000); }
    }
    tb += 5 * t[0]; tf += 5 * t[1];
    printf("%-5s %-6d %-6d %4d  %8.1f  %8.1f   %5.3fx  %s\n", p.n, p.N, p.K, 8, t[0], t[1], t[0] / t[1], h[0] == h[1] ? "equal" : "DIFF");
  }
  printf("five layers' projections: %.1f -> %.1f us (%.1f us saved a hold)\n", tb, tf, tb - tf);
}
