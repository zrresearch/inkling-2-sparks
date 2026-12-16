// tf_ink2s_resnorm_parts_c vs tf_ink2s_resnorm_parts (P = 2, C = 4608, rows 1..8, resid in place and not):
// new_resid and out bytes, and time.  usage: resnorm_c KAPPA.fatbin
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
  CK(cuModuleGetFunction(&f[0], m, "tf_ink2s_resnorm_parts")); CK(cuModuleGetFunction(&f[1], m, "tf_ink2s_resnorm_parts_c"));
  CUstream st; CK(cuStreamCreate(&st, 0)); CUevent e0, e1; CK(cuEventCreate(&e0, 0)); CK(cuEventCreate(&e1, 0));
  const int C = 4608, MAXR = 16; std::mt19937 rng(5); std::normal_distribution<float> nd(0, 1);
  std::vector<float> hp((size_t)2 * MAXR * C); for (auto& x : hp) x = nd(rng) * 3;
  std::vector<uint16_t> hr((size_t)MAXR * C), hw(C); for (auto& x : hr) x = tobf(nd(rng) * 5); for (auto& x : hw) x = tobf(1 + 0.1f * nd(rng));
  CUdeviceptr parts, w; CK(cuMemAlloc(&parts, hp.size() * 4)); CK(cuMemcpyHtoD(parts, hp.data(), hp.size() * 4));
  CK(cuMemAlloc(&w, C * 2)); CK(cuMemcpyHtoD(w, hw.data(), C * 2));
  CUdeviceptr resid[2], nres[2], out[2]; const size_t rb = (size_t)MAXR * C * 2;
  for (int v = 0; v < 2; ++v) { CK(cuMemAlloc(&resid[v], rb)); CK(cuMemAlloc(&nres[v], rb)); CK(cuMemAlloc(&out[v], rb)); }
  int fails = 0; float eps = 1e-6f;
  printf("rows inplace  parts us  parts_c us  speedup  bytes\n");
  for (int rows : {1, 7, 8, 16}) for (int inpl = 0; inpl < 2; ++inpl) {
    float t[2]; std::vector<uint8_t> a[2], b[2];
    for (int v = 0; v < 2; ++v) {
      CK(cuMemcpyHtoD(resid[v], hr.data(), rb)); CK(cuMemsetD8(nres[v], v ? 0x5a : 0xa5, rb)); CK(cuMemsetD8(out[v], v ? 0x5a : 0xa5, rb));
      long long stride = (long long)rows * C; int P = 2, c = C; CUdeviceptr nr = inpl ? resid[v] : nres[v];
      void* args[] = {&parts, &stride, &P, &resid[v], &w, &nr, &out[v], &c, &eps};
      CK(cuLaunchKernel(f[v], rows, 1, 1, 256, 1, 1, 0, st, args, 0)); CK(cuStreamSynchronize(st));
      a[v].resize((size_t)rows * C * 2); b[v].resize((size_t)rows * C * 2);
      CK(cuMemcpyDtoH(a[v].data(), nr, a[v].size())); CK(cuMemcpyDtoH(b[v].data(), out[v], b[v].size()));
      CUdeviceptr nr2 = nres[v]; void* targs[] = {&parts, &stride, &P, &resid[v], &w, &nr2, &out[v], &c, &eps};
      t[v] = 1e30f;
      for (int k = 0; k < 5; ++k) { CK(cuEventRecord(e0, st)); for (int i = 0; i < 100; ++i) CK(cuLaunchKernel(f[v], rows, 1, 1, 256, 1, 1, 0, st, targs, 0));
        CK(cuEventRecord(e1, st)); CK(cuEventSynchronize(e1)); float ms; CK(cuEventElapsedTime(&ms, e0, e1)); t[v] = std::min(t[v], ms * 10); }
    }
    const bool eq = a[0] == a[1] && b[0] == b[1]; fails += !eq;
    printf("%-4d %-7d  %7.2f   %7.2f    %5.3fx  %s\n", rows, inpl, t[0], t[1], t[0] / t[1], eq ? "equal" : "DIFF");
  }
  printf("%s\n", fails ? "FAIL" : "all byte-equal");
  return fails != 0;
}
