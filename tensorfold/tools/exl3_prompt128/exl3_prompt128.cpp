// Patch 0016's checks of TF_INKLING2_EXL3_PROMPT_128 on one GB10, from the NEW tree's exl3_experts fatbin: Inkling 2
// Small's TP=2 expert shapes (gate/up K 4608 -> N 1152 a matrix, down K 1152 -> D 4608), 384 experts, top 8, random
// distinct picks a row (uniform, and a skewed mix where a third of the picks go to 32 hot experts), random mcg tiles.
// For layer mixes 2/3, 2/4 and 3/3 (gate/up bits / down bits) and calls of 2,048, 3,072 and 4,096 rows:
//  - accuracy: the 128-member kernels' xd (gate/up) and y (down) against the 64-member kernels' (bits differing, rel L2);
//  - time: a layer's gate/up + down on 64- and 128-member items (median of 3 x 10), and us a row.
// usage: exl3_prompt128 EXPERTS.fatbin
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
  std::vector<std::vector<int>> by(E);
  for (int p = 0; p < pairs; ++p) by[pick[p]].push_back(p);
  PlanH r; r.n = 0;
  for (int e = 0; e < E; ++e) for (size_t f = 0; f < by[e].size(); f += tile) {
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

struct Layer { int kg, kd; Weights g, u, d; CUdeviceptr svh_g, svh_u, suh_d, svh_d; };
struct Bufs { CUdeviceptr xg, xu, xd, y, items, counts, members; int n; };

static void launch(CUfunction f, unsigned gx, unsigned gy, unsigned t, unsigned sh, Args& a) { CK(cuLaunchKernel(f, gx, gy, 1, t, 1, 1, sh, 0, a.ptrs(), 0)); }

static void runLayer(const Layer& L, const Bufs& b, bool wide) {
  CUfunction gu = fn(wide ? (L.kg == 4 ? "tf_exl3_prompt128_gu_capped_k4" : L.kg == 6 ? "tf_exl3_prompt128_gu_capped_k6" : "tf_exl3_prompt128_gu_capped_k8") : (L.kg == 4 ? "tf_exl3_prompt_gu_capped_k4" : L.kg == 6 ? "tf_exl3_prompt_gu_capped_k6" : "tf_exl3_prompt_gu_capped_k8"));
  CUfunction dn = fn(wide ? (L.kd == 4 ? "tf_exl3_prompt128_down_k4" : L.kd == 6 ? "tf_exl3_prompt128_down_k6" : "tf_exl3_prompt128_down_k8") : (L.kd == 4 ? "tf_exl3_prompt_down_k4" : L.kd == 6 ? "tf_exl3_prompt_down_k6" : "tf_exl3_prompt_down"));
  const unsigned t = wide ? 512 : 256;
  { Args a; a.a(b.xg).a(b.xu).a(L.g.ptrs).a(L.u.ptrs).a(b.items).a(b.counts).a(b.members).a(L.svh_g).a(L.svh_u).a(L.suh_d).a(b.xd).a(DIMS).a(WIDTH).a(1).a(0.0f).a(3).a(E).a(4.0f).a(25.0f);
    launch(gu, WIDTH / 128, b.n, t, wide ? smem128[kidx(L.kg)] : 0, a); }
  { Args a; a.a(b.xd).a(L.d.ptrs).a(b.items).a(b.counts).a(b.members).a(L.svh_d).a(b.y).a(WIDTH).a(DIMS).a(E);
    launch(dn, DIMS / 256, b.n, t, wide ? smem128[kidx(L.kd)] : 0, a); }
}

int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: %s EXPERTS.fatbin\n", argv[0]); return 2; }
  CK(cuInit(0)); CUdevice dev; CK(cuDeviceGet(&dev, 0)); CUcontext ctx; CK(cuDevicePrimaryCtxRetain(&ctx, dev)); CK(cuCtxSetCurrent(ctx));
  CK(cuModuleLoad(&mod, argv[1]));
  { CUdeviceptr g; size_t n; CK(cuModuleGetGlobal(&g, &n, mod, "tf_exl3_prompt128_smem")); CK(cuMemcpyDtoH(smem128, g, sizeof smem128)); }
  printf("tf_exl3_prompt128_smem: k4 %d, k6 %d, k8 %d bytes\n", smem128[0], smem128[1], smem128[2]);
  for (const char* k : {"tf_exl3_prompt128_gu_capped_k4", "tf_exl3_prompt128_gu_capped_k6", "tf_exl3_prompt128_gu_capped_k8", "tf_exl3_prompt128_down_k4", "tf_exl3_prompt128_down_k6", "tf_exl3_prompt128_down_k8"})
    CK(cuFuncSetAttribute(fn(k), CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem128[2]));
  const int maxrows = 4096, maxp = maxrows * TOP;
  Bufs b{};
  b.xg = halves((size_t)maxp * DIMS, 0.0f, 1.0f); b.xu = halves((size_t)maxp * DIMS, 0.0f, 1.0f);
  b.xd = dalloc((size_t)maxp * WIDTH * 2); b.y = dalloc((size_t)maxp * DIMS * 4);
  b.items = dalloc((size_t)3 * (E + maxp / 64 + 8) * 4); b.counts = dalloc(16); b.members = dalloc((size_t)maxp * 4);
  CUdeviceptr xd2 = dalloc((size_t)maxp * WIDTH * 2), y2 = dalloc((size_t)maxp * DIMS * 4);
  const int mixes[3][2] = {{4, 6}, {4, 8}, {6, 6}};
  CUevent e0, e1; CK(cuEventCreate(&e0, 0)); CK(cuEventCreate(&e1, 0));
  int fails = 0;
  printf("\nmix  picks    rows  items64/128  ms 64 / 128 (gate/up + down, a layer)  us a row 64 / 128   128 vs 64: xd bits, y bits, y relL2\n");
  for (auto& mx : mixes) {
    Layer L{mx[0], mx[1], tiles(DIMS, WIDTH, mx[0]), tiles(DIMS, WIDTH, mx[0]), tiles(WIDTH, DIMS, mx[1]),
            scales((size_t)E * WIDTH, 0.005f, 0.02f), scales((size_t)E * WIDTH, 0.005f, 0.02f), scales((size_t)E * WIDTH, 0.5f, 1.5f), scales((size_t)E * DIMS, 0.005f, 0.02f)};
    for (bool skew : {false, true}) for (int rows : {2048, 3072, 4096}) {
      const int pairs = rows * TOP;
      auto pk = picks(rows, skew);
      float ms[2]; std::vector<uint16_t> xdo[2]; std::vector<float> yo[2]; int nitems[2];
      for (int w = 0; w < 2; ++w) {
        PlanH P = plan(pk, pairs, w ? 128 : 64);
        nitems[w] = P.n;
        CK(cuMemcpyHtoD(b.items, P.items.data(), P.items.size() * 4)); CK(cuMemcpyHtoD(b.members, P.members.data(), P.members.size() * 4));
        CK(cuMemcpyHtoD(b.counts, &P.n, 4));
        Bufs bb = b; bb.n = P.n; if (w) { bb.xd = xd2; bb.y = y2; }
        CK(cuMemsetD8(bb.xd, 0, (size_t)pairs * WIDTH * 2)); CK(cuMemsetD8(bb.y, 0, (size_t)pairs * DIMS * 4));
        runLayer(L, bb, w);
        xdo[w] = down<uint16_t>(bb.xd, (size_t)pairs * WIDTH); yo[w] = down<float>(bb.y, (size_t)pairs * DIMS);
        float best[3];
        for (int r = 0; r < 3; ++r) { CK(cuEventRecord(e0, 0)); for (int i = 0; i < 10; ++i) runLayer(L, bb, w); CK(cuEventRecord(e1, 0)); CK(cuEventSynchronize(e1)); float t; CK(cuEventElapsedTime(&t, e0, e1)); best[r] = t / 10; }
        std::sort(best, best + 3); ms[w] = best[1];
      }
      size_t xbits = 0, ybits = 0, nonfinite = 0; double d2 = 0, r2 = 0;
      for (size_t i = 0; i < xdo[0].size(); ++i) xbits += xdo[0][i] != xdo[1][i];
      for (size_t i = 0; i < yo[0].size(); ++i) { uint32_t a, c; memcpy(&a, &yo[0][i], 4); memcpy(&c, &yo[1][i], 4); ybits += a != c; if (!std::isfinite(yo[0][i])) nonfinite++; double d = (double)yo[1][i] - yo[0][i]; d2 += d * d; r2 += (double)yo[0][i] * yo[0][i]; }
      const double rel = r2 > 0 ? sqrt(d2 / r2) : 0;
      printf("%d/%d  %-7s %5d  %5d/%5d   %7.3f / %7.3f                       %6.2f / %6.2f      %zu, %zu, %.2e%s\n", mx[0] / 2, mx[1] / 2, skew ? "skewed" : "uniform", rows, nitems[0], nitems[1], ms[0], ms[1], 1e3 * ms[0] / rows, 1e3 * ms[1] / rows, xbits, ybits, rel, nonfinite ? " NONFINITE" : "");
      if (rel > 1e-4 || nonfinite) fails++;
    }
    for (auto* w : {&L.g, &L.u, &L.d}) { for (auto p : w->bufs) cuMemFree(p); cuMemFree(w->ptrs); }
    for (auto p : {L.svh_g, L.svh_u, L.suh_d, L.svh_d}) cuMemFree(p);
  }
  printf("\n%s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
