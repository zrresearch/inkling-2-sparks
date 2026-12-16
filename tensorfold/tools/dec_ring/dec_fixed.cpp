// Panel V5 round 8 U2 (TF_INKLING2_EXL3_DEC_FIXED): tf_exl3_grouped_dec_1f (2- and 4-bit tiles at a compile-time 18 k
// tiles a warp, and a literal-zero upper half for tiles of at most 8 members) against tf_exl3_grouped_dec_1:
// matrices) and down (k 1152 -> n 4608, sk 1) at decode, verify and prompt-tail rows, 384 experts (weights beyond L2).
// usage: dec_ring EXPERTS.fatbin
#include <cuda.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#define CK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* s; cuGetErrorString(r_, &s); fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, s); exit(2); } } while (0)
struct GroupedArgs { CUdeviceptr x0, x1, tp0, tp1, k2_0, k2_1, uids, ucount, members, z; int k, n, p, sk, maxm, slots, nexp_max, mats, ns, standard, skip; };
static std::mt19937_64 rng(21);
static CUdeviceptr dalloc(size_t n) { CUdeviceptr p; CK(cuMemAlloc(&p, n < 256 ? 256 : n)); return p; }
template <class T> static CUdeviceptr up(const std::vector<T>& v) { CUdeviceptr p = dalloc(v.size() * sizeof(T)); CK(cuMemcpyHtoD(p, v.data(), v.size() * sizeof(T))); return p; }
static void fillRand(CUdeviceptr p, size_t bytes) { std::vector<uint32_t> h(bytes / 4); for (auto& w : h) w = (uint32_t)rng(); CK(cuMemcpyHtoD(p, h.data(), bytes)); }
static void fillHalves(CUdeviceptr p, size_t n) {  // fp16 in [-0.5, 0.5)
  std::vector<uint16_t> h(n); std::uniform_real_distribution<float> u(-0.5f, 0.5f);
  for (auto& x : h) { float f = u(rng); uint32_t b; memcpy(&b, &f, 4); int e = ((b >> 23) & 0xff) - 112; x = (b >> 16 & 0x8000) | (e <= 0 ? 0 : (e << 10) | ((b >> 13) & 0x3ff)); }
  CK(cuMemcpyHtoD(p, h.data(), n * 2)); }
int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: %s EXPERTS.fatbin\n", argv[0]); return 2; }
  CK(cuInit(0)); CUdevice dev; CK(cuDeviceGet(&dev, 0)); CUcontext ctx; CK(cuDevicePrimaryCtxRetain(&ctx, dev)); CK(cuCtxSetCurrent(ctx));
  CUmodule mod; CK(cuModuleLoad(&mod, argv[1]));
  CUfunction f0, f1; CK(cuModuleGetFunction(&f0, mod, "tf_exl3_grouped_dec_1")); CK(cuModuleGetFunction(&f1, mod, getenv("F1") ? getenv("F1") : "tf_exl3_grouped_dec_1f"));  // F1: another candidate (tf_exl3_grouped_dec_1s)
  CUstream st; CK(cuStreamCreate(&st, CU_STREAM_DEFAULT)); CUevent e0, e1; CK(cuEventCreate(&e0, 0)); CK(cuEventCreate(&e1, 0));
  const int E = 384, slots = 8, M = 16, maxrows = 767, maxP = maxrows * slots;
  const size_t flushb = 64u << 20; CUdeviceptr flush = dalloc(flushb); float flush_ms = 1e30f;
  for (int r = 0; r < 5; ++r) { CK(cuEventRecord(e0, st)); for (int i = 0; i < 50; ++i) CK(cuMemsetD8Async(flush, (unsigned char)i, flushb, st)); CK(cuEventRecord(e1, st)); CK(cuEventSynchronize(e1)); float ms; CK(cuEventElapsedTime(&ms, e0, e1)); flush_ms = std::min(flush_ms, ms / 50); }
  printf("L2 flush (64 MB fill) %.4f ms, subtracted at <= 32 rows\n", flush_ms);
  printf("proj     k2  rows   items   dec_1 ms   dec_1f ms   speedup   z\n");
  int fails = 0;
  for (int gu = 1; gu >= 0; --gu) for (int k2 : gu ? std::vector<int>{4} : std::vector<int>{8}) {
    const int k = gu ? 4608 : 1152, n = gu ? 1152 : 4608, sk = gu ? 4 : 1, mats = gu ? 2 : 1;
    const size_t words = (size_t)(k / 16) * (n / 16) * 4 * k2;
    CUdeviceptr t[2]; std::vector<long long> tp[2];
    for (int m = 0; m < mats; ++m) { t[m] = dalloc(words * 4 * E); fillRand(t[m], words * 4 * E); for (int e = 0; e < E; ++e) tp[m].push_back((long long)(t[m] + (size_t)e * words * 4)); }
    CUdeviceptr tp0 = up(tp[0]), tp1 = up(mats == 2 ? tp[1] : tp[0]), k2s = up(std::vector<int>(E, k2));
    CUdeviceptr x0 = dalloc((size_t)maxP * k * 2), x1 = dalloc((size_t)maxP * k * 2); fillHalves(x0, (size_t)maxP * k); fillHalves(x1, (size_t)maxP * k);
    const size_t zb = (size_t)mats * sk * maxP * n * 4; CUdeviceptr z[2] = {dalloc(zb), dalloc(zb)};
    for (int rows : {1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 32, 256, 720}) {
      const int P = rows * slots;
      std::vector<std::vector<int>> by(E);
      for (int r = 0; r < rows; ++r) { std::vector<int> pick; while ((int)pick.size() < slots) { int e = (int)(rng() % E); if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e); }
        for (int s = 0; s < slots; ++s) by[pick[s]].push_back(r * slots + s); }
      std::vector<int> uids, members;
      for (int e = 0; e < E; ++e) for (size_t f = 0; f < by[e].size(); f += M) { int cnt = (int)std::min<size_t>(M, by[e].size() - f);
        uids.insert(uids.end(), {e, (int)members.size(), cnt}); for (int m = 0; m < cnt; ++m) members.push_back(by[e][f + m]); }
      const int items = (int)(uids.size() / 3), nx = std::min(P, E + 1) + P / M;
      while ((int)uids.size() < 3 * nx) uids.insert(uids.end(), {E, 0, 0});
      members.resize(std::max<size_t>(members.size(), P), -1);
      CUdeviceptr du = up(uids), dc = up(std::vector<int>{items}), dm = up(members);
      std::vector<uint8_t> h[2]; float best[2];
      for (int v = 0; v < 2; ++v) {
        GroupedArgs a{x0, mats == 2 ? x1 : x0, tp0, tp1, k2s, k2s, du, dc, dm, z[v], k, n, P, sk, M, slots, nx, mats, 0, 1, E};
        void* args[] = {&a};
        CUfunction f = v ? f1 : f0;
        const size_t zn = (size_t)mats * sk * P * n * 4;
        CK(cuMemsetD8Async(z[v], v ? 0x5a : 0xa5, zn, st));
        CK(cuLaunchKernel(f, nx, n / 64, mats * sk, 128, 1, 1, 0, st, args, nullptr));
        CK(cuStreamSynchronize(st)); h[v].resize(zn); CK(cuMemcpyDtoH(h[v].data(), z[v], zn));
        // cold weights at decode widths: a 64 MB fill before each launch evicts the L2; its own time is subtracted
        const bool cold = rows <= 32;
        best[v] = 1e30f; const int reps = rows <= 32 ? 50 : 10;
        for (int r = 0; r < 3; ++r) { CK(cuEventRecord(e0, st)); for (int i = 0; i < reps; ++i) { if (cold) CK(cuMemsetD8Async(flush, (unsigned char)i, flushb, st)); CK(cuLaunchKernel(f, nx, n / 64, mats * sk, 128, 1, 1, 0, st, args, nullptr)); }
          CK(cuEventRecord(e1, st)); CK(cuEventSynchronize(e1)); float ms; CK(cuEventElapsedTime(&ms, e0, e1)); best[v] = std::min(best[v], ms / reps - (cold ? flush_ms : 0.f)); }
      }
      // compare only the z rows the plan wrote (pairs with members): the poisons differ elsewhere
      size_t diff = 0;
      for (int m = 0; m < mats * sk; ++m) for (int p = 0; p < P; ++p) { const size_t o = ((size_t)m * P + p) * n * 4; diff += memcmp(h[0].data() + o, h[1].data() + o, (size_t)n * 4) != 0; }
      fails += diff != 0;
      printf("%-7s  %2d  %4d  %6d   %8.4f   %8.4f    %5.3fx   %s\n", gu ? "gate/up" : "down", k2, rows, items, best[0], best[1], best[0] / best[1], diff ? "DIFF" : "equal");
      CK(cuMemFree(du)); CK(cuMemFree(dc)); CK(cuMemFree(dm));
    }
    for (int m = 0; m < mats; ++m) CK(cuMemFree(t[m])); CK(cuMemFree(tp0)); CK(cuMemFree(tp1)); CK(cuMemFree(k2s)); CK(cuMemFree(x0)); CK(cuMemFree(x1)); CK(cuMemFree(z[0])); CK(cuMemFree(z[1]));
  }
  printf("%s\n", fails ? "FAIL: some z differ" : "all z byte-equal");
  return fails != 0;
}
