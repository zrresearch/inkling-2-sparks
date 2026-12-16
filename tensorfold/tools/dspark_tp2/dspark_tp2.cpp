// Patch 0015's checks of TF_INKLING2_DSPARK_TP2 on one GB10, from the NEW tree's inkling2_mtp and inkling2_ops fatbins:
//  1. pick: tf_ink2s_pick over the whole vocabulary vs each rank's pick_part + pick_local over its rows and pick_join,
//     on logits with many ties (and the ranks' boundary tied), B = 1..4 streams: ids must be identical.
//  2. heads: block_qkv + attn + merge at 48/8 heads vs two ranks' 24/4 (sliced qkv and rings): bit-identical.
//  3. split K: mm8f's fp32 at the whole K rounded == mm8's bf16 (bits); resnorm_parts(P=1) == resnorm (bits); the two
//     ranks' halves (whole-row scales) vs the whole-K kernel and an fp64 reference: rel L2.
//  4. time: each projection, the head and the walk's vocab step at the whole and the split shapes.
// usage: dspark_tp2 MTP.fatbin OPS.fatbin
#include <cuda.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <algorithm>
#include <cstdint>
#define CK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* s; cuGetErrorString(r_, &s); fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, s); exit(2); } } while (0)

struct dim3 { unsigned x, y, z; dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {} };
static CUmodule mtp, opsm;
static CUfunction fn(CUmodule m, const char* n) { CUfunction f; CK(cuModuleGetFunction(&f, m, n)); return f; }
struct Args { std::vector<std::vector<char>> st; std::vector<void*> p;
  template <class T> Args& a(T v) { std::vector<char> b(sizeof(T)); memcpy(b.data(), &v, sizeof(T)); st.push_back(b); return *this; }
  void** ptrs() { p.clear(); for (auto& b : st) p.push_back(b.data()); return p.data(); } };
static void go(CUfunction f, dim3 g, int t, Args& a) { CK(cuLaunchKernel(f, g.x, g.y, g.z, t, 1, 1, 0, 0, a.ptrs(), 0)); }
static CUdeviceptr dalloc(size_t n) { CUdeviceptr p; CK(cuMemAlloc(&p, n < 256 ? 256 : n)); return p; }
template <class T> static CUdeviceptr up(const std::vector<T>& v) { CUdeviceptr p = dalloc(v.size() * sizeof(T)); CK(cuMemcpyHtoD(p, v.data(), v.size() * sizeof(T))); return p; }
template <class T> static std::vector<T> down(CUdeviceptr p, size_t n) { std::vector<T> v(n); CK(cuCtxSynchronize()); CK(cuMemcpyDtoH(v.data(), p, n * sizeof(T))); return v; }
static uint16_t tobf(float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7fff + ((u >> 16) & 1); return u >> 16; }
static float bf(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }
static float e4m3(uint8_t c) { int s = c >> 7, e = (c >> 3) & 15, m = c & 7; float v = e == 0 ? ldexpf(m / 8.0f, -6) : ldexpf(1 + m / 8.0f, e - 7); return s ? -v : v; }
static std::mt19937_64 rng(15);
static float U(float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); }
static std::vector<uint16_t> rbf(size_t n, float a) { std::vector<uint16_t> v(n); for (auto& x : v) x = tobf(U(-a, a)); return v; }
static std::vector<uint8_t> rcodes(size_t n) { std::vector<uint8_t> v(n); for (auto& x : v) { do x = rng() & 0xff; while ((x & 0x7f) == 0x7f); } return v; }
static int fails = 0;

static void testPick() {
  CUfunction part = fn(mtp, "tf_ink2s_pick_part"), pick = fn(mtp, "tf_ink2s_pick"), local = fn(mtp, "tf_ink2s_pick_local"), join = fn(mtp, "tf_ink2s_pick_join");
  const int V = 201024, cut = 100512, MB = 4;  // rank 0 takes [0, 100512): the TP=2 head split
  CUdeviceptr x = dalloc((size_t)MB * V * 4), parts = dalloc(MB * 64 * 8), pairs = dalloc(2 * MB * 8), wb = dalloc(2 * MB * 8 * 4), walks = dalloc(2 * MB * 8);
  std::vector<uint64_t> wp(2 * MB); for (int i = 0; i < 2 * MB; ++i) wp[i] = wb + i * 32;
  CK(cuMemcpyHtoD(walks, wp.data(), wp.size() * 8));
  int trials = 0, same = 0, boundary = 0;
  for (int t = 0; t < 600; ++t) {
    const int B = 1 + t % MB;
    std::vector<float> h((size_t)B * V);
    for (int s = 0; s < B; ++s) {
      float* r = h.data() + (size_t)s * V;
      const int kind = (t / 4) % 6;
      for (int i = 0; i < V; ++i) r[i] = kind == 5 && s == 0 ? -INFINITY : (float)(int)(U(0, 7)) - 3;  // 7 values: ties everywhere
      if (kind == 1) r[cut] = r[cut - 1] = 30;      // tied across the boundary: rank 0's id wins
      if (kind == 2) r[V - 1] = 31;                 // the very last id
      if (kind == 3) { r[cut + 5] = 40; r[cut + 900] = 40; }  // tied on rank 1 alone
      if (kind == 4) for (int i = cut; i < V; ++i) r[i] = -INFINITY;  // rank 1 has nothing finite
      if (kind == 1) boundary++;
    }
    CK(cuMemcpyHtoD(x, h.data(), h.size() * 4));
    // whole
    const int P = (V + 4095) / 4096;
    { Args a; a.a(x).a((long long)V).a(V).a(parts); go(part, dim3(P, B), 256, a); }
    { Args a; a.a(parts).a(P).a(walks).a(0); go(pick, dim3(B), 256, a); }
    // split: rank r's rows at x + lo, its parts, its pair slot; then the join into the other walks
    const int lo[2] = {0, cut}, n[2] = {cut, V - cut};
    for (int r = 0; r < 2; ++r) {
      const int Pr = (n[r] + 4095) / 4096;
      { Args a; a.a(x + (size_t)lo[r] * 4).a((long long)V).a(n[r]).a(parts); go(part, dim3(Pr, B), 256, a); }
      { Args a; a.a(parts).a(Pr).a(lo[r]).a(pairs + r * MB * 8); go(local, dim3(B), 256, a); }
    }
    { Args a; a.a(pairs).a(2).a(MB).a(B).a(walks + MB * 8).a(0); go(join, dim3(1), 32, a); }
    auto w = down<int>(wb, 2 * MB * 8);
    for (int s = 0; s < B; ++s) {
      // the host's first maximum
      const float* r = h.data() + (size_t)s * V; float bv = -INFINITY; int bi = 0;
      for (int i = 0; i < V; ++i) if (r[i] > bv) { bv = r[i]; bi = i; }
      trials++;
      const int a0 = w[s * 8 + 1], a1 = w[(MB + s) * 8 + 1];
      if (a0 == a1 && a1 == bi) same++;
      else if (fails++ < 10) printf("  pick MISMATCH t=%d s=%d whole %d split %d host %d\n", t, s, a0, a1, bi);
    }
  }
  printf("pick: %d/%d streams identical (whole kernel == split kernels == host first max; %d boundary-tie trials)\n", same, trials, boundary);
}

static void testHeads() {
  CUfunction bq = fn(mtp, "tf_ink2s_block_qkv"), at = fn(mtp, "tf_ink2s_attn"), mg = fn(mtp, "tf_ink2s_merge");
  struct AttnArgs { CUdeviceptr q, kc, vc, po, pml; int T, hq, hk, ring, lo, hi, c0; float scale; };
  const int D = 128, H = 48, K = 8, T = 8, ring = 4096, anchor = 2500, hi = anchor + T - 1, nc = hi / 1024 + 1;
  auto qkv = rbf((size_t)T * (H + 2 * K) * D, 2), qw = rbf(D, 1.5), kw = rbf(D, 1.5);
  auto kc = rbf((size_t)ring * K * D, 1.5), vc = rbf((size_t)ring * K * D, 1.5);
  auto run = [&](int hq, int hk, const std::vector<uint16_t>& qkv_, const std::vector<uint16_t>& kc_, const std::vector<uint16_t>& vc_, std::vector<uint16_t>& att, std::vector<uint16_t>& kout, std::vector<uint16_t>& vout) {
    CUdeviceptr dq = up(qkv_), dqw = up(qw), dkw = up(kw), dk = up(kc_), dv = up(vc_), qo = dalloc((size_t)T * hq * D * 2);
    CUdeviceptr po = dalloc((size_t)nc * T * hq * D * 4), pml = dalloc((size_t)nc * T * hq * 8), out = dalloc((size_t)T * hq * D * 2);
    { Args a; a.a(dq).a((hq + 2 * hk) * D).a(dqw).a(dkw).a(qo).a(dk).a(dv).a(hq).a(hk).a(anchor).a(ring).a(1e-6f).a(10000.0f); go(bq, dim3(T, hq + hk), 128, a); }
    AttnArgs aa{qo, dk, dv, po, pml, T, hq, hk, ring, 0, hi, 0, 1.0f / sqrtf(128.0f)};
    { Args a; a.a(aa); go(at, dim3(nc, hk), 256, a); }
    { Args a; a.a(po).a(pml).a(nc).a(T * hq).a(out); go(mg, dim3(T * hq), 128, a); }
    att = down<uint16_t>(out, (size_t)T * hq * D); kout = down<uint16_t>(dk, (size_t)ring * hk * D); vout = down<uint16_t>(dv, (size_t)ring * hk * D);
    for (auto p : {dq, dqw, dkw, dk, dv, qo, po, pml, out}) cuMemFree(p);
  };
  std::vector<uint16_t> att, ko, vo; run(H, K, qkv, kc, vc, att, ko, vo);
  size_t diff = 0, n = 0;
  for (int r = 0; r < 2; ++r) {
    const int hq = H / 2, hk = K / 2, ld = (hq + 2 * hk) * D, LD = (H + 2 * K) * D;
    std::vector<uint16_t> q2((size_t)T * ld), k2((size_t)ring * hk * D), v2((size_t)ring * hk * D);
    for (int t = 0; t < T; ++t) {
      memcpy(&q2[(size_t)t * ld], &qkv[(size_t)t * LD + r * hq * D], hq * D * 2);
      memcpy(&q2[(size_t)t * ld + hq * D], &qkv[(size_t)t * LD + (H + r * hk) * D], hk * D * 2);
      memcpy(&q2[(size_t)t * ld + (hq + hk) * D], &qkv[(size_t)t * LD + (H + K + r * hk) * D], hk * D * 2);
    }
    for (int p = 0; p < ring; ++p) { memcpy(&k2[(size_t)p * hk * D], &kc[(size_t)p * K * D + r * hk * D], hk * D * 2); memcpy(&v2[(size_t)p * hk * D], &vc[(size_t)p * K * D + r * hk * D], hk * D * 2); }
    std::vector<uint16_t> a2, k2o, v2o; run(hq, hk, q2, k2, v2, a2, k2o, v2o);
    for (int t = 0; t < T; ++t) for (int j = 0; j < hq * D; ++j) { n++; diff += a2[(size_t)t * hq * D + j] != att[(size_t)t * H * D + r * hq * D + j]; }
    for (int p = 0; p < ring; ++p) for (int j = 0; j < hk * D; ++j) { n += 2; diff += k2o[(size_t)p * hk * D + j] != ko[(size_t)p * K * D + r * hk * D + j]; diff += v2o[(size_t)p * hk * D + j] != vo[(size_t)p * K * D + r * hk * D + j]; }
  }
  printf("heads: %zu/%zu values differ between 48/8 heads and two ranks' 24/4 (attention out, the block's k/v in the rings)\n", diff, n);
  if (diff) fails++;
}

static void testSplitK(int K, int T) {
  CUfunction mm8 = fn(mtp, T > 16 ? "tf_ink2s_mm8_m2" : "tf_ink2s_mm8_m1"), mm8f = fn(mtp, T > 16 ? "tf_ink2s_mm8f_m2" : "tf_ink2s_mm8f_m1");
  CUfunction rn = fn(mtp, "tf_ink2s_resnorm"), rp = fn(mtp, "tf_ink2s_resnorm_parts");
  const int N = 4608, Kh = K / 2;
  auto x = rbf((size_t)T * K, 1), resid = rbf((size_t)T * N, 4), nw = rbf(N, 1.2);
  auto codes = rcodes((size_t)N * K);
  std::vector<float> sc(N); for (auto& s : sc) s = U(0.0005f, 0.004f);
  CUdeviceptr dx = up(x), dc = up(codes), ds = up(sc), dr = up(resid), dw = up(nw), yb = dalloc((size_t)T * N * 2), yf = dalloc((size_t)T * N * 4);
  { Args a; a.a(dx).a(K).a(dc).a(ds).a(yb).a(N).a(T).a(N).a(K); go(mm8, dim3((N + 31) / 32), 256, a); }
  { Args a; a.a(dx).a(K).a(dc).a(ds).a(yf).a(N).a(T).a(N).a(K); go(mm8f, dim3((N + 31) / 32), 256, a); }
  auto hb = down<uint16_t>(yb, (size_t)T * N); auto hf = down<float>(yf, (size_t)T * N);
  size_t bits = 0; for (size_t i = 0; i < hb.size(); ++i) bits += hb[i] != tobf(hf[i]);
  // resnorm(bf16 y) vs resnorm_parts(P = 1, fp32 y)
  CUdeviceptr o1 = dalloc((size_t)T * N * 2), r1 = dalloc((size_t)T * N * 2), o2 = dalloc((size_t)T * N * 2), r2 = dalloc((size_t)T * N * 2);
  { Args a; a.a(yb).a(dr).a(dw).a(r1).a(o1).a(N).a(0).a(1e-6f); go(rn, dim3(T), 256, a); }
  { Args a; a.a(yf).a((long long)T * N).a(1).a(dr).a(dw).a(r2).a(o2).a(N).a(1e-6f); go(rp, dim3(T), 256, a); }
  auto ho1 = down<uint16_t>(o1, (size_t)T * N), ho2 = down<uint16_t>(o2, (size_t)T * N), hr1 = down<uint16_t>(r1, (size_t)T * N), hr2 = down<uint16_t>(r2, (size_t)T * N);
  size_t rbits = 0; for (size_t i = 0; i < ho1.size(); ++i) rbits += (ho1[i] != ho2[i]) + (hr1[i] != hr2[i]);
  // the two ranks' halves: column-sliced codes, whole-row scales, gathered [2][T][N]
  CUdeviceptr gath = dalloc((size_t)2 * T * N * 4);
  for (int r = 0; r < 2; ++r) {
    std::vector<uint8_t> cr((size_t)N * Kh); for (int n = 0; n < N; ++n) memcpy(&cr[(size_t)n * Kh], &codes[(size_t)n * K + r * Kh], Kh);
    std::vector<uint16_t> xr((size_t)T * Kh); for (int t = 0; t < T; ++t) memcpy(&xr[(size_t)t * Kh], &x[(size_t)t * K + r * Kh], Kh * 2);
    CUdeviceptr dcr = up(cr), dxr = up(xr);
    Args a; a.a(dxr).a(Kh).a(dcr).a(ds).a(gath + (size_t)r * T * N * 4).a(N).a(T).a(N).a(Kh); go(mm8f, dim3((N + 31) / 32), 256, a);
    CK(cuCtxSynchronize()); cuMemFree(dcr); cuMemFree(dxr);
  }
  auto g = down<float>(gath, (size_t)2 * T * N);
  CUdeviceptr o3 = dalloc((size_t)T * N * 2), r3 = dalloc((size_t)T * N * 2);
  { Args a; a.a(gath).a((long long)T * N).a(2).a(dr).a(dw).a(r3).a(o3).a(N).a(1e-6f); go(rp, dim3(T), 256, a); }
  auto ho3 = down<uint16_t>(o3, (size_t)T * N);
  // fp64 reference of y, and rel L2 of the whole kernel's and the split's bf16 y against it
  double e_whole = 0, e_split = 0, e_ws = 0, ref2 = 0, o_d = 0, o_n = 0; size_t ydiff = 0;
  for (int t = 0; t < T; ++t) for (int n = 0; n < N; ++n) {
    double s = 0; for (int k = 0; k < K; ++k) s += (double)bf(x[(size_t)t * K + k]) * e4m3(codes[(size_t)n * K + k]);
    s *= sc[n];
    const size_t i = (size_t)t * N + n;
    const float ys = bf(tobf(g[i] + g[(size_t)T * N + i])), yw = bf(hb[i]);
    ydiff += tobf(ys) != hb[i];
    e_whole += (yw - s) * (yw - s); e_split += (ys - s) * (ys - s); e_ws += (double)(ys - yw) * (ys - yw); ref2 += s * s;
    o_d += (double)(bf(ho3[i]) - bf(ho1[i])) * (bf(ho3[i]) - bf(ho1[i])); o_n += (double)bf(ho1[i]) * bf(ho1[i]);
  }
  printf("splitK K=%d T=%d: mm8f bits vs mm8 %zu/%zu, resnorm_parts(P=1) vs resnorm %zu/%zu; y rel L2 vs fp64: whole %.3e, split %.3e; split vs whole %.3e (%zu/%zu bf16 differ, 1-ulp order); resnorm out split vs whole %.3e\n",
         K, T, bits, hb.size(), rbits, 2 * ho1.size(), sqrt(e_whole / ref2), sqrt(e_split / ref2), sqrt(e_ws / ref2), ydiff, hb.size(), sqrt(o_d / o_n));
  if (bits || rbits || sqrt(e_split / ref2) > 2 * sqrt(e_whole / ref2) + 1e-6) fails++;
  for (auto p : {dx, dc, ds, dr, dw, yb, yf, o1, r1, o2, r2, gath, o3, r3}) cuMemFree(p);
}

// ms a launch, median of 3 x 20, each launch on the next of `copies` weight copies (together past the 24 MB L2, so a
// small split weight is read from DRAM as in a real round, not from L2)
static float timeIt(CUfunction f, dim3 g, int t, std::vector<Args>& as) {
  CUevent e0, e1; CK(cuEventCreate(&e0, 0)); CK(cuEventCreate(&e1, 0));
  for (auto& a : as) go(f, g, t, a);
  float best[3];
  for (int r = 0; r < 3; ++r) { CK(cuEventRecord(e0, 0)); for (int i = 0; i < 20; ++i) go(f, g, t, as[i % as.size()]); CK(cuEventRecord(e1, 0)); CK(cuEventSynchronize(e1)); float ms; CK(cuEventElapsedTime(&ms, e0, e1)); best[r] = ms / 20; }
  std::sort(best, best + 3); return best[1];
}
static int copiesFor(size_t bytes) { return (int)std::min<size_t>(8, std::max<size_t>(1, (256u << 20) / bytes + 1)); }

static float mm(bool f32, int N, int K, int T) {
  CUfunction f = fn(mtp, f32 ? (T > 16 ? "tf_ink2s_mm8f_m2" : "tf_ink2s_mm8f_m1") : (T > 16 ? "tf_ink2s_mm8_m2" : "tf_ink2s_mm8_m1"));
  CUdeviceptr x = dalloc((size_t)T * K * 2), s = dalloc(N * 4), o = dalloc((size_t)T * N * 4);
  CK(cuMemsetD8(x, 0, (size_t)T * K * 2)); CK(cuMemsetD8(s, 0, N * 4));
  std::vector<CUdeviceptr> ws; std::vector<Args> as;
  for (int c = 0; c < copiesFor((size_t)N * K); ++c) { ws.push_back(dalloc((size_t)N * K)); CK(cuMemsetD8(ws.back(), 0x11, (size_t)N * K)); Args a; a.a(x).a(K).a(ws.back()).a(s).a(o).a(N).a(T).a(N).a(K); as.push_back(a); }
  float ms = timeIt(f, dim3((N + 31) / 32), 256, as);
  for (auto p : ws) cuMemFree(p);
  for (auto p : {x, s, o}) cuMemFree(p);
  return ms;
}

static float q8(int J, int C, int rows) {
  CUfunction f = fn(opsm, rows <= 8 ? "tf_ink2_q8dot_r8_c2" : "tf_ink2_q8dot_r16_c2");
  const int R = rows <= 8 ? 8 : 16;
  CUdeviceptr x = dalloc((size_t)rows * C * 2), s = dalloc((size_t)J * C / 128 * 4), o = dalloc((size_t)rows * J * 2);
  CK(cuMemsetD8(x, 0, (size_t)rows * C * 2)); CK(cuMemsetD8(s, 0, (size_t)J * C / 128 * 4));
  std::vector<CUdeviceptr> ws; std::vector<Args> as;
  for (int c = 0; c < copiesFor((size_t)J * C); ++c) { ws.push_back(dalloc((size_t)J * C)); CK(cuMemsetD8(ws.back(), 1, (size_t)J * C)); Args a; a.a(x).a(ws.back()).a(s).a(o).a(rows).a(J).a(C).a(1).a(0); as.push_back(a); }
  float ms = timeIt(f, dim3((J + 15) / 16, (rows + R - 1) / R), 256, as);
  for (auto p : ws) cuMemFree(p);
  for (auto p : {x, s, o}) cuMemFree(p);
  return ms;
}

static float vocab8(int nv, int n) {
  CUfunction f = fn(mtp, "tf_ink2s_vocab8");
  CUdeviceptr base = dalloc((size_t)8 * n * nv * 2), lat = dalloc(n * 512), sc = dalloc(nv * 4), beta = dalloc(nv * 2), out = dalloc((size_t)n * nv * 4);
  std::vector<CUdeviceptr> ws; std::vector<Args> as;
  for (int c = 0; c < copiesFor((size_t)nv * 256); ++c) { ws.push_back(dalloc((size_t)nv * 256)); CK(cuMemsetD8(ws.back(), 0x11, (size_t)nv * 256)); Args a; a.a(base).a((long long)8 * nv).a(lat).a(ws.back()).a(sc).a(beta).a(30.0f).a(nv).a(nv).a(n).a(out); as.push_back(a); }
  float ms = timeIt(f, dim3((nv + 7) / 8), 256, as);
  for (auto p : ws) cuMemFree(p);
  for (auto p : {base, lat, sc, beta, out}) cuMemFree(p);
  return ms;
}

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: %s MTP.fatbin OPS.fatbin\n", argv[0]); return 2; }
  CK(cuInit(0)); CUdevice dev; CK(cuDeviceGet(&dev, 0)); CUcontext ctx; CK(cuDevicePrimaryCtxRetain(&ctx, dev)); CK(cuCtxSetCurrent(ctx));
  CK(cuModuleLoad(&mtp, argv[1])); CK(cuModuleLoad(&opsm, argv[2]));
  testPick();
  testHeads();
  for (int T : {8, 16, 32}) { testSplitK(6144, T); testSplitK(18432, T); }
  printf("\ntime (ms a launch, GB10)            T=8 whole / split      T=16 whole / split\n");
  const int H = 4608;
  float tot[2][2] = {{0, 0}, {0, 0}};
  struct P { const char* n; int N, K, Ns, Ks; bool f; } ps[] = {{"qkv  [q|k|v] x H", 8192, H, 4096, H, false}, {"o    H x q", H, 6144, H, 3072, true}, {"gu   [g|u] x H", 36864, H, 18432, H, false}, {"down H x inter", H, 18432, H, 9216, true}};
  for (auto& p : ps) {
    float w8 = mm(false, p.N, p.K, 8), s8 = mm(p.f, p.Ns, p.Ks, 8), w16 = mm(false, p.N, p.K, 16), s16 = mm(p.f, p.Ns, p.Ks, 16);
    printf("  %-30s %7.3f / %7.3f      %7.3f / %7.3f\n", p.n, w8, s8, w16, s16);
    tot[0][0] += 5 * w8; tot[0][1] += 5 * s8; tot[1][0] += 5 * w16; tot[1][1] += 5 * s16;
  }
  const float hw7 = mm(false, 201024, H, 7), hs7 = q8(100512, H, 7), hw15 = mm(false, 201024, H, 15), hs15 = q8(100512, H, 15);
  printf("  %-30s %7.3f / %7.3f      %7.3f / %7.3f\n", "head (7 / 15 rows): e4m3 all vs q8 half", hw7, hs7, hw15, hs15);
  const float vw1 = vocab8(201024, 1), vs1 = vocab8(100512, 1), vw2 = vocab8(201024, 2), vs2 = vocab8(100512, 2);
  printf("  %-30s %7.3f / %7.3f      %7.3f / %7.3f\n", "walk vocab8 (1 / 2 streams)", vw1, vs1, vw2, vs2);
  printf("  five layers' projections            %7.3f / %7.3f      %7.3f / %7.3f\n", tot[0][0], tot[0][1], tot[1][0], tot[1][1]);
  printf("  + head + 7 walk steps' vocab8       %7.3f / %7.3f      %7.3f / %7.3f\n", tot[0][0] + hw7 + 7 * vw1, tot[0][1] + hs7 + 7 * vs1, tot[1][0] + hw15 + 7 * vw2, tot[1][1] + hs15 + 7 * vs2);
  printf("\n%s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
