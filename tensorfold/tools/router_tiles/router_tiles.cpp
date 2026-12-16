// Router prompt-row check: tools/router_tiles/cand.cu's kernels against tf_ink2_rowdot_tiles (rows.cu): fp32 outputs
// byte-equal for sigmoid and plain sums over rows/J edge cases, and time a call at the router's shape.
// usage: router_tiles ROWS.fatbin CAND.fatbin [KERNEL BR BJ [OPS.fatbin: bf16 outputs against tf_ink2_rowdot]]  (default: cand.cu's list; e.g. tf_ink2_rowdot_tiles2 32 16)
#include <cuda.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#define CK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* s; cuGetErrorString(r_, &s); fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, s); exit(2); } } while (0)
struct Cand { const char* name; int BR, BJ; };
static const Cand cands[] = {{"tf_cand_8_16_4", 32, 32}, {"tf_cand_4_16_8", 32, 16}, {"tf_cand_8_8_4", 32, 16},
                             {"tf_cand_8_8_8", 64, 8},   {"tf_cand_4_8_4", 16, 16}, {"tf_cand_16_8_4", 64, 16}};
static CUstream st;
static std::mt19937_64 rng(7);
static uint16_t bfr(float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7fff + ((u >> 16) & 1); return u >> 16; }
static CUdeviceptr rnd(size_t n, float sc) { std::normal_distribution<float> d(0, sc); std::vector<uint16_t> h(n); for (auto& v : h) v = bfr(d(rng)); CUdeviceptr p; CK(cuMemAlloc(&p, n * 2)); CK(cuMemcpyHtoD(p, h.data(), n * 2)); return p; }
static void run(CUfunction f, int gx, int gy, CUdeviceptr x, CUdeviceptr w, CUdeviceptr o, int rows, int J, int C, int act, int obf = 0) {
  void* a[] = {&x, &w, &o, &rows, &J, &C, &act, &obf};  // extra entries past a kernel's parameters are not read
  CK(cuLaunchKernel(f, gx, gy, 1, 256, 1, 1, 0, st, a, 0));
}
int main(int argc, char** argv) {
  CK(cuInit(0)); CUdevice dev; CK(cuDeviceGet(&dev, 0)); CUcontext ctx; CK(cuDevicePrimaryCtxRetain(&ctx, dev)); CK(cuCtxSetCurrent(ctx));
  CK(cuStreamCreate(&st, CU_STREAM_DEFAULT));
  CUmodule m0, m1; CK(cuModuleLoad(&m0, argv[1])); CK(cuModuleLoad(&m1, argv[2]));
  CUfunction ref; CK(cuModuleGetFunction(&ref, m0, "tf_ink2_rowdot_tiles"));
  const int C = 4608, RMAX = 4096, JMAX = 384;
  CUdeviceptr x = rnd((size_t)RMAX * C, 1.0f), w = rnd((size_t)JMAX * C, 0.02f), o0, o1;
  if (getenv("XODD")) {  // tf_ink2_rowdot_tiles3's guard: subnormal, tiny, huge, inf and nan entries in a few x rows
    const uint16_t odd[] = {0x0001, 0x8003, 0x0f80, 0x1e00, 0x6100, 0x7f80, 0xff80, 0x7fc1, 0x2000, 0x5f00};
    for (int i = 0; i < 10; ++i) { const size_t at = (size_t)(37 * i + 5) * C + 131 * i; CK(cuMemcpyHtoD(x + at * 2, &odd[i], 2)); }
    printf("XODD: 10 x entries off the guard's range (rows 5, 42, ...)\n");
  }
  CK(cuMemAlloc(&o0, (size_t)RMAX * JMAX * 4)); CK(cuMemAlloc(&o1, (size_t)RMAX * JMAX * 4));
  struct Shape { int rows, J; } shapes[] = {{4096, 384}, {683, 384}, {33, 384}, {100, 24}, {2048, 40}, {777, 200}, {32, 1}};
  int fails = 0;
  std::vector<Cand> list(std::begin(cands), std::end(cands));
  if (argc > 5) list = {{argv[3], atoi(argv[4]), atoi(argv[5])}};
  for (auto& c : list) {
    CUfunction f; CK(cuModuleGetFunction(&f, m1, c.name));
    int ok = 0, n = 0;
    for (auto& s : shapes) for (int act = 0; act < 2; ++act) {
      const size_t bytes = (size_t)s.rows * s.J * 4;
      CK(cuMemsetD8Async(o0, 0xA5, bytes, st)); CK(cuMemsetD8Async(o1, 0x5A, bytes, st));
      run(ref, (s.rows + 31) / 32, (s.J + 15) / 16, x, w, o0, s.rows, s.J, C, act);
      run(f, (s.J + c.BJ - 1) / c.BJ, (s.rows + c.BR - 1) / c.BR, x, w, o1, s.rows, s.J, C, act);
      std::vector<uint8_t> a(bytes), b(bytes);
      CK(cuStreamSynchronize(st)); CK(cuMemcpyDtoH(a.data(), o0, bytes)); CK(cuMemcpyDtoH(b.data(), o1, bytes));
      ++n; if (!memcmp(a.data(), b.data(), bytes)) ++ok; else { ++fails; size_t i = 0; while (a[i] == b[i]) ++i; fprintf(stderr, "  %s rows %d J %d act %d: first diff float %zu\n", c.name, s.rows, s.J, act, i / 4); }
    }
    // timing at the router shape, 4096 rows
    CUevent e0, e1; CK(cuEventCreate(&e0, 0)); CK(cuEventCreate(&e1, 0));
    auto tm = [&](CUfunction g, int gx, int gy) { for (int i = 0; i < 3; ++i) run(g, gx, gy, x, w, o1, 4096, 384, C, 1);
      CK(cuEventRecord(e0, st)); for (int i = 0; i < 20; ++i) run(g, gx, gy, x, w, o1, 4096, 384, C, 1); CK(cuEventRecord(e1, st));
      CK(cuEventSynchronize(e1)); float ms; CK(cuEventElapsedTime(&ms, e0, e1)); return ms / 20; };
    const float t0 = tm(ref, 128, 24), t1 = tm(f, (384 + c.BJ - 1) / c.BJ, (4096 + c.BR - 1) / c.BR);
    printf("%-18s byte-equal %d/%d  4096x384: ref %.3f ms, cand %.3f ms (%.2fx)\n", c.name, ok, n, t0, t1, t0 / t1);
  }
  if (argc > 6) {  // bf16 outputs (attention sinks): tiles2 against the scalar tf_ink2_rowdot (ops.cu), as ops.rowdot
    CUmodule m2; CK(cuModuleLoad(&m2, argv[6]));
    CUfunction sc, t2; CK(cuModuleGetFunction(&sc, m2, "tf_ink2_rowdot")); CK(cuModuleGetFunction(&t2, m1, argv[3]));
    int ok = 0, n = 0;
    for (auto& s : shapes) for (int act = 0; act < 2; ++act) {
      const size_t bytes = (size_t)s.rows * s.J * 2;
      CK(cuMemsetD8Async(o0, 0xA5, bytes, st)); CK(cuMemsetD8Async(o1, 0x5A, bytes, st));
      int J = s.J, Cc = C, one = 1, a2 = act; CUdeviceptr xx = x, ww = w, oo = o0;
      void* ra[] = {&xx, &ww, &oo, &J, &Cc, &one, &a2};
      CK(cuLaunchKernel(sc, s.rows, (s.J + 7) / 8, 1, 256, 1, 1, 0, st, ra, 0));
      run(t2, (s.J + 15) / 16, (s.rows + 31) / 32, x, w, o1, s.rows, s.J, C, act, 1);
      std::vector<uint8_t> a(bytes), b(bytes);
      CK(cuStreamSynchronize(st)); CK(cuMemcpyDtoH(a.data(), o0, bytes)); CK(cuMemcpyDtoH(b.data(), o1, bytes));
      ++n; if (!memcmp(a.data(), b.data(), bytes)) ++ok; else { ++fails; fprintf(stderr, "  bf16 rows %d J %d act %d differ\n", s.rows, s.J, act); }
    }
    printf("%s bf16 out vs tf_ink2_rowdot: byte-equal %d/%d\n", argv[3], ok, n);
  }
  printf(fails ? "FAIL\n" : "PASS\n");
  return fails ? 1 : 0;
}
