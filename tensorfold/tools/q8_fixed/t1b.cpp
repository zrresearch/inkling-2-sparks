// Panel V5 round 7 T1 screen: the Q8 head launch (tf_ink2_q8dot_r8_c2, rows 1..8 at run time) against the same body
// with the live rows fixed at compile time (tf_ink2_q8dot_r8_c2_f{rows}): outputs byte-equal and time at the TP=2 head
// shape (J = 100,512 vocab rows a rank, C = 4,608, int8 g32... scales a group), fp32 and bf16 outputs.
#include <cuda.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include <algorithm>
#define CK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* s; cuGetErrorString(r_, &s); fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, s); exit(2); } } while (0)
int main(int argc, char** argv) {
  CK(cuInit(0)); CUdevice dev; CK(cuDeviceGet(&dev, 0)); CUcontext ctx; CK(cuDevicePrimaryCtxRetain(&ctx, dev)); CK(cuCtxSetCurrent(ctx));
  CUmodule m; CK(cuModuleLoad(&m, argv[1])); const int group = atoi(argv[2]);
  CUstream st; CK(cuStreamCreate(&st, 0)); CUevent e0, e1; CK(cuEventCreate(&e0, 0)); CK(cuEventCreate(&e1, 0));
  const int J = 100512, C = 4608, G = C / group; std::mt19937 rng(5);
  std::vector<int8_t> w((size_t)J * C); for (auto& v : w) v = (int8_t)(rng() & 0xff);
  std::vector<float> sc((size_t)J * G); for (auto& v : sc) v = 1e-3f * (1 + (rng() % 1000) / 1000.f);
  std::vector<uint16_t> x((size_t)16 * C); for (auto& v : x) { float f = std::normal_distribution<float>(0, 1)(rng); uint32_t u; memcpy(&u, &f, 4); v = u >> 16; }
  CUdeviceptr dw, ds, dx, o0, o1; CK(cuMemAlloc(&dw, w.size())); CK(cuMemcpyHtoD(dw, w.data(), w.size())); CK(cuMemAlloc(&ds, sc.size() * 4)); CK(cuMemcpyHtoD(ds, sc.data(), sc.size() * 4));
  CK(cuMemAlloc(&dx, x.size() * 2)); CK(cuMemcpyHtoD(dx, x.data(), x.size() * 2)); CK(cuMemAlloc(&o0, (size_t)16 * J * 4)); CK(cuMemAlloc(&o1, (size_t)16 * J * 4));
  CUfunction f0; CK(cuModuleGetFunction(&f0, m, "tf_ink2_q8dot_r16_c2"));
  const unsigned gx = (J + 15) / 16;  // 8 warps x NC 2 outputs a block
  printf("rows  out    r8_c2 us   fixed us   speedup  bytes\n");
  for (int bf = 0; bf < 1; ++bf) for (int rows = 9; rows <= 16; ++rows) {
    CUfunction f1; CK(cuModuleGetFunction(&f1, m, ("tf_ink2_q8dot_r16_c2_f" + std::to_string(rows)).c_str()));
    float t[2]; std::vector<uint8_t> h[2];
    for (int v = 0; v < 2; ++v) {
      CUdeviceptr o = v ? o1 : o0; int r = rows, j = J, c = C, ob = bf, act = 0; void* a[] = {&dx, &dw, &ds, &o, &r, &j, &c, &ob, &act};
      CK(cuMemsetD8Async(o, v ? 0x5a : 0xa5, (size_t)rows * J * 4, st));
      CK(cuLaunchKernel(v ? f1 : f0, gx, 1, 1, 256, 1, 1, 0, st, a, 0)); CK(cuStreamSynchronize(st));
      h[v].resize((size_t)rows * J * (bf ? 2 : 4)); CK(cuMemcpyDtoH(h[v].data(), o, h[v].size()));
      t[v] = 1e30f;
      for (int k = 0; k < 5; ++k) { CK(cuEventRecord(e0, st)); for (int i = 0; i < 10; ++i) CK(cuLaunchKernel(v ? f1 : f0, gx, 1, 1, 256, 1, 1, 0, st, a, 0)); CK(cuEventRecord(e1, st)); CK(cuEventSynchronize(e1)); float ms; CK(cuEventElapsedTime(&ms, e0, e1)); t[v] = std::min(t[v], ms * 100); }
    }
    printf("%4d  %-5s %9.1f  %9.1f   %5.3fx  %s\n", rows, bf ? "bf16" : "fp32", t[0], t[1], t[0] / t[1], h[0] == h[1] ? "equal" : "DIFF");
  }
}
