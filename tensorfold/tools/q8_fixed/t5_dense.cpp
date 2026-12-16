// Panel V5 round 7 T5 screen: dense decode q8dot launches (r2/r4 x c1/c2) against _x (full block rows on the
// fixed-count body) at verify widths: out byte-equal and time; J x C as Inkling's TP=2 q/gate (3072 x 4608) and o (4608 x 3072).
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
  CUmodule m; CK(cuModuleLoad(&m, argv[1]));
  CUstream st; CK(cuStreamCreate(&st, 0)); CUevent e0, e1; CK(cuEventCreate(&e0, 0)); CK(cuEventCreate(&e1, 0));
  std::mt19937 rng(5);
  const size_t flushb = 64u << 20; CUdeviceptr flush; CK(cuMemAlloc(&flush, flushb));
  printf("J     C     launch  rows   base us   _x us   speedup  bytes\n");
  for (auto jc : std::vector<std::pair<int,int>>{{3072, 4608}, {4608, 3072}}) {
    const int J = jc.first, C = jc.second, G = C / 128;
    std::vector<int8_t> w((size_t)J * C); for (auto& v : w) v = (int8_t)(rng() & 0xff);
    std::vector<float> sc((size_t)J * G); for (auto& v : sc) v = 1e-3f;
    std::vector<uint16_t> x((size_t)16 * C); for (auto& v : x) { float f = std::normal_distribution<float>(0, 1)(rng); uint32_t u; memcpy(&u, &f, 4); v = u >> 16; }
    CUdeviceptr dw, ds, dx, o0, o1; CK(cuMemAlloc(&dw, w.size())); CK(cuMemcpyHtoD(dw, w.data(), w.size())); CK(cuMemAlloc(&ds, sc.size() * 4)); CK(cuMemcpyHtoD(ds, sc.data(), sc.size() * 4));
    CK(cuMemAlloc(&dx, x.size() * 2)); CK(cuMemcpyHtoD(dx, x.data(), x.size() * 2)); CK(cuMemAlloc(&o0, (size_t)16 * J * 4)); CK(cuMemAlloc(&o1, (size_t)16 * J * 4));
    for (auto rn : std::vector<std::pair<int,int>>{{2, 2}, {4, 2}, {4, 1}}) for (int rows : {3, 4, 5, 6, 7, 8, 12, 16}) {
      const int R = rn.first, NC = rn.second;
      const std::string b = "tf_ink2_q8dot_r" + std::to_string(R) + "_c" + std::to_string(NC);
      CUfunction f[2]; CK(cuModuleGetFunction(&f[0], m, b.c_str())); CK(cuModuleGetFunction(&f[1], m, (b + "_x").c_str()));
      const unsigned gx = (J + 8 * NC - 1) / (8 * NC), gy = (rows + R - 1) / R;
      float t[2]; std::vector<uint8_t> h[2];
      for (int v = 0; v < 2; ++v) {
        CUdeviceptr o = v ? o1 : o0; int r = rows, j = J, c = C, ob = 0, act = 0; void* a[] = {&dx, &dw, &ds, &o, &r, &j, &c, &ob, &act};
        CK(cuMemsetD8Async(o, v ? 0x5a : 0xa5, (size_t)rows * J * 4, st)); CK(cuLaunchKernel(f[v], gx, gy, 1, 256, 1, 1, 0, st, a, 0)); CK(cuStreamSynchronize(st));
        h[v].resize((size_t)rows * J * 4); CK(cuMemcpyDtoH(h[v].data(), o, h[v].size()));
        // cold weights: a 64 MB fill before each launch (its time measured alone and subtracted)
        float fl = 1e30f; for (int k = 0; k < 3; ++k) { CK(cuEventRecord(e0, st)); for (int i = 0; i < 20; ++i) CK(cuMemsetD8Async(flush, i, flushb, st)); CK(cuEventRecord(e1, st)); CK(cuEventSynchronize(e1)); float ms; CK(cuEventElapsedTime(&ms, e0, e1)); fl = std::min(fl, ms / 20); }
        t[v] = 1e30f;
        for (int k = 0; k < 5; ++k) { CK(cuEventRecord(e0, st)); for (int i = 0; i < 20; ++i) { CK(cuMemsetD8Async(flush, i, flushb, st)); CK(cuLaunchKernel(f[v], gx, gy, 1, 256, 1, 1, 0, st, a, 0)); }
          CK(cuEventRecord(e1, st)); CK(cuEventSynchronize(e1)); float ms; CK(cuEventElapsedTime(&ms, e0, e1)); t[v] = std::min(t[v], (ms / 20 - fl) * 1000); }
      }
      printf("%-5d %-5d r%d_c%d  %4d  %8.1f  %8.1f   %5.3fx  %s\n", J, C, R, NC, rows, t[0], t[1], t[0] / t[1], h[0] == h[1] ? "equal" : "DIFF");
    }
  }
}
