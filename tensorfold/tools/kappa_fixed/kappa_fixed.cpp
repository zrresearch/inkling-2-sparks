// tf_ink2s_kappa_r7 vs tf_ink2s_kappa at the drafter's shape (7 rows, C 4608, R 256): out bytes and time, warm and cold W.
// usage: kappa_fixed KAPPA.fatbin
#include <cuda.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>
#include <algorithm>
#define CK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* s; cuGetErrorString(r_, &s); fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, s); exit(2); } } while (0)
static uint16_t tobf(float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7fff + ((u >> 16) & 1); return u >> 16; }
int main(int argc, char** argv) {
  CK(cuInit(0)); CUdevice dev; CK(cuDeviceGet(&dev, 0)); CUcontext ctx; CK(cuDevicePrimaryCtxRetain(&ctx, dev)); CK(cuCtxSetCurrent(ctx));
  CUmodule m; CK(cuModuleLoad(&m, argv[1])); CUfunction f[2];
  CK(cuModuleGetFunction(&f[0], m, "tf_ink2s_kappa")); CK(cuModuleGetFunction(&f[1], m, "tf_ink2s_kappa_r7"));
  CUstream st; CK(cuStreamCreate(&st, 0)); CUevent e0, e1; CK(cuEventCreate(&e0, 0)); CK(cuEventCreate(&e1, 0));
  const int C = 4608, R = 256, ROWS = 7, NCOPY = 8;  // NCOPY weight copies for the cold timing (8 x 14 MB > L2)
  std::mt19937 rng(11); std::normal_distribution<float> nd(0, 1);
  auto bfv = [&](size_t n, float sc) { std::vector<uint16_t> v(n); for (auto& x : v) x = tobf(nd(rng) * sc); CUdeviceptr p; CK(cuMemAlloc(&p, n * 2)); CK(cuMemcpyHtoD(p, v.data(), n * 2)); return p; };
  const size_t wn = (size_t)3 * R * (2 * R + 2 * C);
  std::vector<CUdeviceptr> W(NCOPY); for (auto& p : W) p = bfv(wn, 0.02f);
  CUdeviceptr bias = bfv(3 * R, 0.1f);
  const size_t ob = (size_t)ROWS * 3 * R * 4; CUdeviceptr out[2]; for (auto& p : out) CK(cuMemAlloc(&p, ob));
  int fails = 0;
  printf("case  kappa us(warm/cold)  kappa_r7 us(warm/cold)  speedup(warm/cold)  out\n");
  for (int cs = 0; cs < 6; ++cs) {
    float sc = cs < 3 ? 1.0f : 30.0f;  // ordinary and large activations
    CUdeviceptr hid = bfv((size_t)8 * C, sc), fv = bfv(C, sc);
    float tw[2], tc[2]; std::vector<uint8_t> h[2];
    for (int v = 0; v < 2; ++v) {
      int rows = ROWS, c = C, r = R; CUdeviceptr wp = W[0];
      void* args[] = {&hid, &fv, &wp, &bias, &out[v], &rows, &c, &r};
      CK(cuMemsetD8Async(out[v], v ? 0x5a : 0xa5, ob, st));
      CK(cuLaunchKernel(f[v], 3 * R / 8, 1, 1, 256, 1, 1, 0, st, args, 0)); CK(cuStreamSynchronize(st));
      h[v].resize(ob); CK(cuMemcpyDtoH(h[v].data(), out[v], ob));
      tw[v] = tc[v] = 1e30f;
      for (int k = 0; k < 5; ++k) {
        CK(cuEventRecord(e0, st)); for (int i = 0; i < 64; ++i) CK(cuLaunchKernel(f[v], 3 * R / 8, 1, 1, 256, 1, 1, 0, st, args, 0));
        CK(cuEventRecord(e1, st)); CK(cuEventSynchronize(e1)); float ms; CK(cuEventElapsedTime(&ms, e0, e1)); tw[v] = std::min(tw[v], ms * 1000 / 64);
        CK(cuEventRecord(e0, st));
        for (int i = 0; i < 64; ++i) { wp = W[i % NCOPY]; void* a2[] = {&hid, &fv, &wp, &bias, &out[v], &rows, &c, &r}; CK(cuLaunchKernel(f[v], 3 * R / 8, 1, 1, 256, 1, 1, 0, st, a2, 0)); }
        CK(cuEventRecord(e1, st)); CK(cuEventSynchronize(e1)); CK(cuEventElapsedTime(&ms, e0, e1)); tc[v] = std::min(tc[v], ms * 1000 / 64);
      }
    }
    const bool eq = h[0] == h[1]; fails += !eq;
    printf("%d     %6.1f / %6.1f      %6.1f / %6.1f        %5.3fx / %5.3fx   %s\n", cs, tw[0], tc[0], tw[1], tc[1], tw[0] / tw[1], tc[0] / tc[1], eq ? "equal" : "DIFF");
    cuMemFree(hid); cuMemFree(fv);
  }
  printf("%s\n", fails ? "FAIL" : "all outputs byte-equal");
  return fails != 0;
}
