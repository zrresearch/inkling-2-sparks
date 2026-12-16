// Panel V5 round 6 P1 (TF_INKLING2_DOWN_FUSE): tf_exl3_prompt_down{,_k6}_fuse (the tiled down with the slot combine in
// its epilogue, completion counters a (row, 256-column block); after MiaAI-Lab GLM-5.3-DERISKED-Cyber 0208 and Matt
// Mastracci's gr8 fused combine) against tf_exl3_prompt_down{,_k6} + tf_exl3_slots_combine: final fp32 rows byte for
// byte and time (counter clear included), 768/2,048/4,096 rows, uniform, skewed and skip-pair picks, bands 18/6/3/1.
// usage: down_fuse EXPERTS.fatbin (run.sh TREE builds it)
#include <cuda.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#define CK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* s; cuGetErrorString(r_, &s); fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, s); exit(2); } } while (0)
struct Args { std::vector<std::vector<char>> st; std::vector<void*> p;
  template <class T> Args& a(T v) { std::vector<char> b(sizeof(T)); memcpy(b.data(), &v, sizeof(T)); st.push_back(b); return *this; }
  void** ptrs() { p.clear(); for (auto& b : st) p.push_back(b.data()); return p.data(); } };
static CUmodule mod;
static CUfunction fn(const char* n) { CUfunction f; CK(cuModuleGetFunction(&f, mod, n)); return f; }
static CUdeviceptr dalloc(size_t n) { CUdeviceptr p; CK(cuMemAlloc(&p, n < 256 ? 256 : n)); return p; }
template <class T> static CUdeviceptr up(const std::vector<T>& v) { CUdeviceptr p = dalloc(v.size() * sizeof(T)); CK(cuMemcpyHtoD(p, v.data(), v.size() * sizeof(T))); return p; }
template <class T> static std::vector<T> down(CUdeviceptr p, size_t n) { std::vector<T> v(n); CK(cuCtxSynchronize()); CK(cuMemcpyDtoH(v.data(), p, n * sizeof(T))); return v; }
static uint16_t f2h(float f) {  // round to nearest fp16 (finite, normal range used here)
  uint32_t u; memcpy(&u, &f, 4); const uint32_t s = (u >> 16) & 0x8000; int e = ((u >> 23) & 0xff) - 127 + 15; uint32_t m = u & 0x7fffff;
  if (e <= 0) return s; if (e >= 31) return s | 0x7bff; uint32_t h = s | (e << 10) | (m >> 13); if ((m & 0x1fff) > 0x1000 || ((m & 0x1fff) == 0x1000 && (h & 1))) ++h; return h; }
static float h2f(uint16_t h) { const uint32_t s = (h & 0x8000) << 16; int e = (h >> 10) & 31; uint32_t m = h & 0x3ff; uint32_t u;
  if (e == 0) { if (!m) u = s; else { float f = ldexpf((float)m, -24); memcpy(&u, &f, 4); u |= s; } } else u = s | ((e - 15 + 127) << 23) | (m << 13); float f; memcpy(&f, &u, 4); return f; }
static std::mt19937_64 rng(16);
static float U(float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); }

constexpr int E = 384, TOP = 8, DIMS = 4608, WIDTH = 1152;
static int smem128[3];
static int kidx(int k2) { return k2 == 4 ? 0 : k2 == 6 ? 1 : 2; }

struct Weights { std::vector<CUdeviceptr> bufs; CUdeviceptr ptrs; };
// one expert's tiles: (K / 16) x (N / 16) tiles of 4 * K2 words
static Weights tiles(int K, int N, int k2) {
  Weights w; std::vector<uint64_t> p(E);
  const size_t words = (size_t)(K / 16) * (N / 16) * 4 * k2;
  std::vector<uint32_t> h(words);
  for (int e = 0; e < E; ++e) { for (auto& x : h) x = (uint32_t)rng(); w.bufs.push_back(up(h)); p[e] = w.bufs.back(); }
  w.ptrs = up(p);
  return w;
}
static CUdeviceptr halves(size_t n, float lo, float hi) { std::vector<uint16_t> h(n); for (auto& x : h) x = f2h(U(lo, hi) * (rng() & 1 ? 1 : -1)); return up(h); }
static CUdeviceptr scales(size_t n, float lo, float hi) { std::vector<uint16_t> h(n); for (auto& x : h) x = f2h(U(lo, hi)); return up(h); }

struct PlanH { std::vector<int> members, items; int n; };
static PlanH plan(const std::vector<int>& pick, int pairs, int tile) {
  std::vector<std::vector<int>> by(E + 1);
  for (int p = 0; p < pairs; ++p) by[pick[p]].push_back(p);
  PlanH r; r.n = 0;
  for (int e = 0; e <= E; ++e) for (size_t f = 0; f < by[e].size(); f += tile) {
    const int cnt = (int)std::min<size_t>(tile, by[e].size() - f);
    r.items.push_back(e); r.items.push_back((int)r.members.size()); r.items.push_back(cnt); r.n++;
    for (int i = 0; i < cnt; ++i) r.members.push_back(by[e][f + i]);
  }
  return r;
}
static std::vector<int> picks(int rows, bool skew) {
  std::vector<int> pk((size_t)rows * TOP);
  for (int r = 0; r < rows; ++r) for (int s = 0; s < TOP; ++s) {
    int e; bool dup;
    do { e = skew && (rng() % 3 == 0) ? (int)(rng() % 32) : (int)(rng() % E); dup = false; for (int q = 0; q < s; ++q) dup |= pk[(size_t)r * TOP + q] == e; } while (dup);
    pk[(size_t)r * TOP + s] = e;
  }
  return pk;
}


struct RotInArgs { const void* x; int x_stride; int x_dtype; const int* pick; const void* suh0; const void* suh1; void* out0; void* out1; int k, slots, experts; };
struct RotRowsArgs { const void* x; int x_stride; int x_dtype; const void* suh; void* out; int k; };
static CUstream st;
static void launch(CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned t, void** a) { CK(cuLaunchKernel(f, gx, gy, gz, t, 1, 1, 0, st, a, 0)); }
struct DownFuse { CUdeviceptr cnt, wts, out; int band, items; };
int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: %s EXPERTS.fatbin\n", argv[0]); return 2; }
  CK(cuInit(0)); CUdevice dev; CK(cuDeviceGet(&dev, 0)); CUcontext ctx; CK(cuDevicePrimaryCtxRetain(&ctx, dev)); CK(cuCtxSetCurrent(ctx));
  CK(cuModuleLoad(&mod, argv[1])); CK(cuStreamCreate(&st, CU_STREAM_DEFAULT));
  const int maxrows = 4096, maxp = maxrows * TOP, XS = DIMS + 64, CBS = DIMS / 256;
  CUdeviceptr x = halves((size_t)maxrows * XS, 0.0f, 2.0f);
  std::vector<uint16_t> s1(DIMS); for (auto& v : s1) v = f2h(U(0.5f, 1.5f) * (rng() & 1 ? 1 : -1));
  CUdeviceptr suh = up(s1), xr = dalloc((size_t)maxrows * DIMS * 2), xd = dalloc((size_t)maxp * WIDTH * 2);
  CUdeviceptr y = dalloc((size_t)maxp * DIMS * 4), out[2] = {dalloc((size_t)maxrows * DIMS * 4), dalloc((size_t)maxrows * DIMS * 4)};
  CUdeviceptr cnt = dalloc((size_t)maxrows * CBS * 4), wts = dalloc((size_t)maxp * 4);
  CUdeviceptr items = dalloc((size_t)3 * (E + 1 + maxp / 64 + 8) * 4), counts = dalloc(16), members = dalloc((size_t)maxp * 4);
  { std::vector<float> w(maxp); for (auto& v : w) v = U(0.01f, 0.3f); CK(cuMemcpyHtoD(wts, w.data(), w.size() * 4)); }
  CUevent e0, e1; CK(cuEventCreate(&e0, 0)); CK(cuEventCreate(&e1, 0));
  int fails = 0, n = 0;
  printf("down k2 picks         rows   band   down+combine ms   fused ms   speedup   out\n");
  Weights g = tiles(DIMS, WIDTH, 4), u = tiles(DIMS, WIDTH, 4);
  CUdeviceptr svh_g = scales((size_t)E * WIDTH, 0.005f, 0.02f), svh_u = scales((size_t)E * WIDTH, 0.005f, 0.02f), suh_d = scales((size_t)E * WIDTH, 0.5f, 1.5f), svh_d = scales((size_t)E * DIMS, 0.005f, 0.02f);
  for (int k2 : {6, 8}) {
    Weights d = tiles(WIDTH, DIMS, k2);
    const std::string dn = k2 == 6 ? "tf_exl3_prompt_down_k6" : "tf_exl3_prompt_down", fz = dn + (k2 == 6 ? "_fuse" : "_fuse");
    for (int pk_kind = 0; pk_kind < 3; ++pk_kind) for (int rows : {768, 2048, 4096}) {   // uniform, skewed, uniform with skip pairs
      const int pairs = rows * TOP;
      auto pk = picks(rows, pk_kind == 1);
      if (pk_kind == 2) for (size_t i = 0; i < pk.size(); i += 97) pk[i] = E;   // ~1% of pairs on the skip id
      PlanH P = plan(pk, pairs, 64);
      CK(cuMemcpyHtoD(items, P.items.data(), P.items.size() * 4)); CK(cuMemcpyHtoD(members, P.members.data(), P.members.size() * 4));
      CK(cuMemcpyHtoD(counts, &P.n, 4));
      { RotRowsArgs r{(void*)x, XS, 1, (void*)suh, (void*)xr, DIMS}; void* a[] = {&r}; launch(fn("tf_exl3_experts_rot_rows"), rows, DIMS / 128, 1, 32, a); }
      { Args a; a.a(xr).a(xr).a(g.ptrs).a(u.ptrs).a(items).a(counts).a(members).a(svh_g).a(svh_u).a(suh_d).a(xd).a(DIMS).a(WIDTH).a(TOP).a(0.0f).a(3).a(E).a(4.0f).a(25.0f);
        launch(fn("tf_exl3_prompt_gu_capped_k4"), WIDTH / 128, P.n, 1, 256, a.ptrs()); }
      auto ref = [&]() {
        Args a; a.a(xd).a(d.ptrs).a(items).a(counts).a(members).a(svh_d).a(y).a(WIDTH).a(DIMS).a(E);
        launch(fn(dn.c_str()), CBS, P.n, 1, 256, a.ptrs());
        Args c; c.a(y).a(wts).a(out[0]).a(DIMS).a(TOP); launch(fn("tf_exl3_slots_combine"), rows, DIMS / 128, 1, 32, c.ptrs());
      };
      for (int band : {CBS, 6, 3, 1}) {
        auto fused = [&]() {
          CK(cuMemsetD32Async(cnt, 0, (size_t)rows * CBS, st));
          DownFuse f{cnt, wts, out[1], band, P.n};
          Args a; a.a(xd).a(d.ptrs).a(items).a(counts).a(members).a(svh_d).a(y).a(WIDTH).a(DIMS).a(E).a(f);
          launch(fn(fz.c_str()), CBS * P.n, 1, 1, 256, a.ptrs());
        };
        // the same poison in y before each side (skip pairs' rows are read as left), distinct poisons in out
        CK(cuMemsetD8Async(y, 0x3c, (size_t)pairs * DIMS * 4, st)); CK(cuMemsetD8Async(out[0], 0xa5, (size_t)rows * DIMS * 4, st)); ref();
        CK(cuMemsetD8Async(y, 0x3c, (size_t)pairs * DIMS * 4, st)); CK(cuMemsetD8Async(out[1], 0x5a, (size_t)rows * DIMS * 4, st)); fused();
        auto a0 = down<uint32_t>(out[0], (size_t)rows * DIMS), a1 = down<uint32_t>(out[1], (size_t)rows * DIMS);
        size_t diff = 0; for (size_t i = 0; i < a0.size(); ++i) diff += a0[i] != a1[i];
        float t[2];
        for (int v = 0; v < 2; ++v) { t[v] = 1e30f; for (int r = 0; r < 3; ++r) { CK(cuEventRecord(e0, st)); for (int i = 0; i < 10; ++i) { if (v) fused(); else ref(); }
          CK(cuEventRecord(e1, st)); CK(cuEventSynchronize(e1)); float ms; CK(cuEventElapsedTime(&ms, e0, e1)); t[v] = std::min(t[v], ms / 10); } }
        ++n; fails += diff != 0;
        printf("%d  %-13s %5d   %3d     %8.3f        %8.3f   %5.3fx   %s\n", k2, pk_kind == 0 ? "uniform" : pk_kind == 1 ? "skewed" : "uniform+skip", rows, band, t[0], t[1], t[0] / t[1], diff ? "DIFF" : "equal");
      }
    }
  }
  printf("%s (%d/%d byte-equal)\n", fails ? "FAIL" : "all fused outputs byte-equal", n - fails, n);
  return fails != 0;
}
