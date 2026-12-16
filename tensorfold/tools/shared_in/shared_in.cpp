// Patch 0021's check (TF_INKLING2_EXL3_SHARED_IN): with one gate/up input scale for the layer (as every s28 layer has),
// rotating each row once (tf_exl3_experts_rot_rows) and reading it with xdiv = 8 against today's per-slot rot_in and
// xdiv = 1: the rotated rows, gate/up's xd and down's y byte-equal, and a layer's time (rot + gate/up + down).
// usage: shared_in EXPERTS.fatbin (build like tools/exl3_prompt128/run.sh)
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


struct RotInArgs { const void* x; int x_stride; int x_dtype; const int* pick; const void* suh0; const void* suh1; void* out0; void* out1; int k, slots, experts; };
struct RotRowsArgs { const void* x; int x_stride; int x_dtype; const void* suh; void* out; int k; };
struct Layer { int kg, kd; Weights g, u, d; CUdeviceptr svh_g, svh_u, suh_d, svh_d; };
static CUstream st;
static void launch(CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned t, void** a) { CK(cuLaunchKernel(f, gx, gy, gz, t, 1, 1, 0, st, a, 0)); }
// shared = false: rot_in per pair into xg|xu, gate/up xdiv 1; true: rot_rows per row into xr, gate/up (xr, xr) xdiv 8
static void runLayer(const Layer& L, bool shared, CUdeviceptr x, int xs, CUdeviceptr pick, CUdeviceptr suh, CUdeviceptr xg, CUdeviceptr xu,
                     CUdeviceptr xr, CUdeviceptr xd, CUdeviceptr y, CUdeviceptr items, CUdeviceptr counts, CUdeviceptr members, int n, int rows) {
  if (shared) { RotRowsArgs r{(void*)x, xs, 1, (void*)suh, (void*)xr, DIMS}; void* a[] = {&r}; launch(fn("tf_exl3_experts_rot_rows"), rows, DIMS / 128, 1, 32, a); }
  else { RotInArgs r{(void*)x, xs, 1, (const int*)pick, (void*)suh, (void*)suh, (void*)xg, (void*)xu, DIMS, TOP, E}; void* a[] = {&r}; launch(fn("tf_exl3_experts_rot_in"), rows * TOP, DIMS / 128, 2, 32, a); }
  CUfunction gu = fn(L.kg == 4 ? "tf_exl3_prompt_gu_capped_k4" : L.kg == 6 ? "tf_exl3_prompt_gu_capped_k6" : "tf_exl3_prompt_gu_capped_k8");
  CUfunction dn = fn(L.kd == 4 ? "tf_exl3_prompt_down_k4" : L.kd == 6 ? "tf_exl3_prompt_down_k6" : "tf_exl3_prompt_down");
  { Args a; a.a(shared ? xr : xg).a(shared ? xr : xu).a(L.g.ptrs).a(L.u.ptrs).a(items).a(counts).a(members).a(L.svh_g).a(L.svh_u).a(L.suh_d).a(xd).a(DIMS).a(WIDTH).a(shared ? TOP : 1).a(0.0f).a(3).a(E).a(4.0f).a(25.0f);
    launch(gu, WIDTH / 128, n, 1, 256, a.ptrs()); }
  { Args a; a.a(xd).a(L.d.ptrs).a(items).a(counts).a(members).a(L.svh_d).a(y).a(WIDTH).a(DIMS).a(E);
    launch(dn, DIMS / 256, n, 1, 256, a.ptrs()); }
}
int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: %s EXPERTS.fatbin\n", argv[0]); return 2; }
  CK(cuInit(0)); CUdevice dev; CK(cuDeviceGet(&dev, 0)); CUcontext ctx; CK(cuDevicePrimaryCtxRetain(&ctx, dev)); CK(cuCtxSetCurrent(ctx));
  CK(cuModuleLoad(&mod, argv[1])); CK(cuStreamCreate(&st, CU_STREAM_DEFAULT));
  const int maxrows = 4096, maxp = maxrows * TOP, XS = DIMS + 64;
  CUdeviceptr x = halves((size_t)maxrows * XS, 0.0f, 2.0f);   // bf16 bits from fp16 randoms: finite, varied
  std::vector<uint16_t> s1(DIMS); for (auto& v : s1) v = f2h(U(0.5f, 1.5f) * (rng() & 1 ? 1 : -1));
  std::vector<uint16_t> sE((size_t)E * DIMS); for (int e = 0; e < E; ++e) memcpy(&sE[(size_t)e * DIMS], s1.data(), DIMS * 2);
  CUdeviceptr suh = up(sE);
  CUdeviceptr xg = dalloc((size_t)maxp * DIMS * 2), xu = dalloc((size_t)maxp * DIMS * 2), xr = dalloc((size_t)maxrows * DIMS * 2);
  CUdeviceptr xd[2] = {dalloc((size_t)maxp * WIDTH * 2), dalloc((size_t)maxp * WIDTH * 2)}, y[2] = {dalloc((size_t)maxp * DIMS * 4), dalloc((size_t)maxp * DIMS * 4)};
  CUdeviceptr items = dalloc((size_t)3 * (E + maxp / 64 + 8) * 4), counts = dalloc(16), members = dalloc((size_t)maxp * 4), pick = dalloc((size_t)maxp * 4);
  const int mixes[3][2] = {{4, 6}, {4, 8}, {6, 6}};
  CUevent e0, e1; CK(cuEventCreate(&e0, 0)); CK(cuEventCreate(&e1, 0));
  int fails = 0;
  printf("mix  picks    rows   ms per-slot / shared (rot + gate/up + down)   speedup   rot rows diff, xd diff, y diff\n");
  for (auto& mx : mixes) {
    Layer L{mx[0], mx[1], tiles(DIMS, WIDTH, mx[0]), tiles(DIMS, WIDTH, mx[0]), tiles(WIDTH, DIMS, mx[1]),
            scales((size_t)E * WIDTH, 0.005f, 0.02f), scales((size_t)E * WIDTH, 0.005f, 0.02f), scales((size_t)E * WIDTH, 0.5f, 1.5f), scales((size_t)E * DIMS, 0.005f, 0.02f)};
    for (bool skew : {false, true}) for (int rows : {768, 1683, 2048, 4096}) {
      const int pairs = rows * TOP;
      auto pk = picks(rows, skew);
      PlanH P = plan(pk, pairs, 64);
      CK(cuMemcpyHtoD(items, P.items.data(), P.items.size() * 4)); CK(cuMemcpyHtoD(members, P.members.data(), P.members.size() * 4));
      CK(cuMemcpyHtoD(counts, &P.n, 4)); CK(cuMemcpyHtoD(pick, pk.data(), pk.size() * 4));
      float ms[2];
      for (int v = 0; v < 2; ++v) {
        CK(cuMemsetD8Async(xd[v], 0x11 * (v + 1), (size_t)pairs * WIDTH * 2, st)); CK(cuMemsetD8Async(y[v], 0x22 * (v + 1), (size_t)pairs * DIMS * 4, st));
        runLayer(L, v, x, XS, pick, suh, xg, xu, xr, xd[v], y[v], items, counts, members, P.n, rows);
        CK(cuStreamSynchronize(st));
        float best[3];
        for (int r = 0; r < 3; ++r) { CK(cuEventRecord(e0, st)); for (int i = 0; i < 10; ++i) runLayer(L, v, x, XS, pick, suh, xg, xu, xr, xd[v], y[v], items, counts, members, P.n, rows); CK(cuEventRecord(e1, st)); CK(cuEventSynchronize(e1)); float t; CK(cuEventElapsedTime(&t, e0, e1)); best[r] = t / 10; }
        std::sort(best, best + 3); ms[v] = best[1];
      }
      // the per-slot rotation's rows against the shared rows (xg after a fresh per-slot pass)
      runLayer(L, false, x, XS, pick, suh, xg, xu, xr, xd[0], y[0], items, counts, members, P.n, rows);
      auto g = down<uint16_t>(xg, (size_t)pairs * DIMS), u = down<uint16_t>(xu, (size_t)pairs * DIMS);
      runLayer(L, true, x, XS, pick, suh, xg, xu, xr, xd[1], y[1], items, counts, members, P.n, rows);
      auto rr = down<uint16_t>(xr, (size_t)rows * DIMS);
      size_t rd = 0;
      for (int p = 0; p < pairs; ++p) for (int k = 0; k < DIMS; ++k) { const uint16_t want = rr[(size_t)(p / TOP) * DIMS + k]; rd += (g[(size_t)p * DIMS + k] != want) + (u[(size_t)p * DIMS + k] != want); }
      auto a0 = down<uint16_t>(xd[0], (size_t)pairs * WIDTH), a1 = down<uint16_t>(xd[1], (size_t)pairs * WIDTH);
      auto y0 = down<uint32_t>(y[0], (size_t)pairs * DIMS), y1 = down<uint32_t>(y[1], (size_t)pairs * DIMS);
      size_t xdd = 0, yd = 0; for (size_t i = 0; i < a0.size(); ++i) xdd += a0[i] != a1[i]; for (size_t i = 0; i < y0.size(); ++i) yd += y0[i] != y1[i];
      printf("%d/%d  %-7s %5d   %8.3f / %8.3f                         %5.2fx    %zu, %zu, %zu\n", mx[0] / 2, mx[1] / 2, skew ? "skewed" : "uniform", rows, ms[0], ms[1], ms[0] / ms[1], rd, xdd, yd);
      if (rd || xdd || yd) fails++;
    }
    for (auto* w : {&L.g, &L.u, &L.d}) { for (auto p : w->bufs) cuMemFree(p); cuMemFree(w->ptrs); }
    for (auto p : {L.svh_g, L.svh_u, L.suh_d, L.svh_d}) cuMemFree(p);
  }
  printf("\n%s\n", fails ? "FAIL" : "PASS (byte-equal)");
  return fails ? 1 : 0;
}
