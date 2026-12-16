// Panel V5 round 8 U1: tf_ink2s_attn_f (48 query rows and a complete tile's 32 keys fixed at compile time) against
// tf_ink2s_attn on the TP=2 drafter shape (T rows x 24 query heads, 4 key heads, d 128): po and pml byte for byte, and
// time, over key ranges from 64 keys to 8K, unaligned starts, a wrapped ring, and T = 7 (the run-time path).
// usage: attn_fixed MTP.fatbin
#include <cuda.h>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>
#include <algorithm>
#define CK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* s; cuGetErrorString(r_, &s); fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, s); exit(2); } } while (0)
struct AttnArgs { CUdeviceptr q, kc, vc, po, pml; int T, hq, hk, ring, lo, hi, c0; float scale; };
static uint16_t tobf(float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7fff + ((u >> 16) & 1); return u >> 16; }
int main(int argc, char** argv) {
  CK(cuInit(0)); CUdevice dev; CK(cuDeviceGet(&dev, 0)); CUcontext ctx; CK(cuDevicePrimaryCtxRetain(&ctx, dev)); CK(cuCtxSetCurrent(ctx));
  CUmodule m; CK(cuModuleLoad(&m, argv[1])); CUfunction f[2]; CK(cuModuleGetFunction(&f[0], m, "tf_ink2s_attn")); CK(cuModuleGetFunction(&f[1], m, "tf_ink2s_attn_f"));
  CUstream st; CK(cuStreamCreate(&st, 0)); CUevent e0, e1; CK(cuEventCreate(&e0, 0)); CK(cuEventCreate(&e1, 0));
  const int HQ = 24, HK = 4, D = 128, RING = 16384; std::mt19937 rng(9); std::normal_distribution<float> nd(0, 1);
  auto bfv = [&](size_t n) { std::vector<uint16_t> v(n); for (auto& x : v) x = tobf(nd(rng)); CUdeviceptr p; CK(cuMemAlloc(&p, n * 2)); CK(cuMemcpyHtoD(p, v.data(), n * 2)); return p; };
  CUdeviceptr q = bfv((size_t)8 * HQ * D), kc = bfv((size_t)RING * HK * D), vc = bfv((size_t)RING * HK * D);
  const size_t maxc = 16, pob = maxc * 8 * HQ * D * 4, mlb = maxc * 8 * HQ * 2 * 4;
  CUdeviceptr po[2], pml[2]; for (int v = 0; v < 2; ++v) { CK(cuMemAlloc(&po[v], pob)); CK(cuMemAlloc(&pml[v], mlb)); }
  struct Case { int T, ring, lo, hi; } cases[] = {{8, RING, 0, 63}, {8, RING, 0, 255}, {8, RING, 0, 1023}, {8, RING, 0, 8191}, {8, RING, 5, 1000},
                                                  {8, RING, 1000, 3070}, {8, 1024, 3000, 4023}, {7, RING, 0, 1023}, {8, RING, 7000, 8191}};
  int fails = 0;
  printf("T  ring   lo     hi     chunks  attn us   attn_f us  speedup  po,pml\n");
  for (auto& c : cases) {
    const int c0 = c.lo / 1024, nch = c.hi / 1024 - c0 + 1;
    float t[2]; std::vector<uint8_t> h[2], g[2];
    for (int v = 0; v < 2; ++v) {
      AttnArgs a{q, kc, vc, po[v], pml[v], c.T, HQ, HK, c.ring, c.lo, c.hi, c0, 1.0f / sqrtf((float)D)};
      void* args[] = {&a};
      CK(cuMemsetD8Async(po[v], v ? 0x5a : 0xa5, pob, st)); CK(cuMemsetD8Async(pml[v], v ? 0x5a : 0xa5, mlb, st));
      CK(cuLaunchKernel(f[v], nch, HK, 1, 256, 1, 1, 0, st, args, 0)); CK(cuStreamSynchronize(st));
      const size_t n1 = (size_t)nch * c.T * HQ * D * 4, n2 = (size_t)nch * c.T * HQ * 2 * 4;
      h[v].resize(n1); g[v].resize(n2); CK(cuMemcpyDtoH(h[v].data(), po[v], n1)); CK(cuMemcpyDtoH(g[v].data(), pml[v], n2));
      t[v] = 1e30f;
      for (int k = 0; k < 5; ++k) { CK(cuEventRecord(e0, st)); for (int i = 0; i < 50; ++i) CK(cuLaunchKernel(f[v], nch, HK, 1, 256, 1, 1, 0, st, args, 0)); CK(cuEventRecord(e1, st)); CK(cuEventSynchronize(e1)); float ms; CK(cuEventElapsedTime(&ms, e0, e1)); t[v] = std::min(t[v], ms * 20); }
    }
    const bool eq = h[0] == h[1] && g[0] == g[1]; fails += !eq;
    printf("%d  %-5d  %-5d  %-5d  %3d     %8.1f  %8.1f   %5.3fx  %s\n", c.T, c.ring, c.lo, c.hi, nch, t[0], t[1], t[0] / t[1], eq ? "equal" : "DIFF");
  }
  printf("%s\n", fails ? "FAIL" : "all partials byte-equal");
  return fails != 0;
}
