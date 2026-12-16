// Round 9: tf_ink2_conv_b vs tf_ink2_conv over the prompt's four conv sites: K/V (mode 0, static taps or dynamic on
// global layers), attn (mode 1, fp32 rank partials, base or none) and mlp (mode 2): out/resid/hist/state bytes and time.
// usage: conv_batch OPS.fatbin
#include <cuda.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>
#include <algorithm>
#define CK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* s; cuGetErrorString(r_, &s); fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, s); exit(2); } } while (0)
struct ConvArgs { CUdeviceptr x, state, w, dyn, base, resid, out, segs, hist; long long part_stride, state_stride; int parts, x_bf16, round_in, heads, C, rows, mode; };
static uint16_t tobf(float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7fff + ((u >> 16) & 1); return u >> 16; }
static std::mt19937 rng(3);
static CUdeviceptr upf(size_t n, float sc) { std::normal_distribution<float> nd(0, sc); std::vector<float> v(n); for (auto& x : v) x = nd(rng); CUdeviceptr p; CK(cuMemAlloc(&p, n * 4)); CK(cuMemcpyHtoD(p, v.data(), n * 4)); return p; }
static CUdeviceptr upb(size_t n, float sc) { std::normal_distribution<float> nd(0, sc); std::vector<uint16_t> v(n); for (auto& x : v) x = tobf(nd(rng)); CUdeviceptr p; CK(cuMemAlloc(&p, n * 2)); CK(cuMemcpyHtoD(p, v.data(), n * 2)); return p; }
static std::vector<uint8_t> get(CUdeviceptr p, size_t b) { std::vector<uint8_t> h(b); CK(cuMemcpyDtoH(h.data(), p, b)); return h; }
int main(int argc, char** argv) {
  CK(cuInit(0)); CUdevice dev; CK(cuDeviceGet(&dev, 0)); CUcontext ctx; CK(cuDevicePrimaryCtxRetain(&ctx, dev)); CK(cuCtxSetCurrent(ctx));
  CUmodule m; CK(cuModuleLoad(&m, argv[1])); CUfunction f[2];
  CK(cuModuleGetFunction(&f[0], m, "tf_ink2_conv")); CK(cuModuleGetFunction(&f[1], m, "tf_ink2_conv_b"));
  CUstream st; CK(cuStreamCreate(&st, 0)); CUevent e0, e1; CK(cuEventCreate(&e0, 0)); CK(cuEventCreate(&e1, 0));
  struct Case { const char* name; int C, rows, mode, dyn, parts, xbf, heads, streams; };
  const Case cases[] = {
    {"K static   4096", 512, 4096, 0, 0, 1, 1, 4, 1}, {"K dyn      4096", 512, 4096, 0, 1, 1, 1, 4, 1},
    {"attn p2    4096", 4608, 4096, 1, 0, 2, 0, 1, 1}, {"attn bf16  4096", 4608, 4096, 1, 0, 1, 1, 1, 1},
    {"attn nobase 4096", 4608, 4096, 1, 0, 2, 0, 1, 1}, {"mlp p2     4096", 4608, 4096, 2, 0, 2, 0, 1, 1},
    {"mlp p2     4093", 4608, 4093, 2, 0, 2, 0, 1, 1}, {"attn p2    2x700", 4608, 1400, 1, 0, 2, 0, 1, 2},
    {"mlp p2     7", 4608, 7, 2, 0, 2, 0, 1, 1}, {"K dyn      77", 512, 77, 0, 1, 1, 1, 4, 1}};
  int fails = 0;
  printf("case               conv us   conv_b us  speedup  bytes\n");
  for (int ci = 0; ci < (int)(sizeof(cases) / sizeof(cases[0])); ++ci) {
    const Case& k = cases[ci];
    const size_t n = (size_t)k.rows * k.C;
    CUdeviceptr x = k.xbf ? upb(n, 1) : upf(n * k.parts, 1), w = upb((size_t)4 * k.C, 0.5f), dyn = k.dyn ? upf((size_t)k.rows * k.heads * 4, 0.3f) : 0;
    CUdeviceptr base = (k.mode == 1 && ci != 4) ? upb(n, 2) : 0;
    CUdeviceptr st0 = upf((size_t)3 * k.C * k.streams, 1), segs = 0;
    if (k.streams == 2) { int sg[8] = {0, 700, 0, 0, 700, 700, 1, 0}; CK(cuMemAlloc(&segs, 32)); CK(cuMemcpyHtoD(segs, sg, 32)); }
    CUdeviceptr rs0 = upf(n, 3);
    float t[2]; std::vector<uint8_t> h[2][4];
    for (int v = 0; v < 2; ++v) {
      CUdeviceptr state, resid, out, hist; CK(cuMemAlloc(&state, 12 * k.C * k.streams)); CK(cuMemcpyDtoD(state, st0, 12 * k.C * k.streams));
      CK(cuMemAlloc(&resid, n * 4)); CK(cuMemcpyDtoD(resid, rs0, n * 4)); CK(cuMemAlloc(&out, n * 2)); CK(cuMemAlloc(&hist, n * 4));
      CK(cuMemsetD8(out, v ? 0x5a : 0xa5, n * 2)); CK(cuMemsetD8(hist, v ? 0x5a : 0xa5, n * 4));
      ConvArgs a{x, state, w, dyn, base, resid, k.mode ? resid : 0, segs, hist, (long long)n, 3LL * k.C, k.parts, k.xbf, !k.xbf, k.heads, k.C, k.streams == 2 ? 700 : k.rows, k.mode};
      if (k.mode != 1) a.out = out; else a.out = 0;
      if (k.mode == 0) a.resid = 0;
      void* args[] = {&a};
      const int zb = (a.rows + 31) / 32;
      CK(cuLaunchKernel(f[v], (k.C + 127) / 128, k.streams, zb, 128, 1, 1, 0, st, args, 0)); CK(cuStreamSynchronize(st));
      h[v][0] = get(out, n * 2); h[v][1] = get(resid, n * 4); h[v][2] = get(hist, n * 4); h[v][3] = get(state, 12 * k.C * k.streams);
      // time on scratch outputs (mode 2 reads resid: unchanged by it; mode 1 rewrites resid with the same values)
      t[v] = 1e30f;
      for (int r = 0; r < 5; ++r) { CK(cuEventRecord(e0, st)); for (int i = 0; i < 20; ++i) { CK(cuMemcpyDtoDAsync(state, st0, 12 * k.C * k.streams, st)); CK(cuLaunchKernel(f[v], (k.C + 127) / 128, k.streams, zb, 128, 1, 1, 0, st, args, 0)); }
        CK(cuEventRecord(e1, st)); CK(cuEventSynchronize(e1)); float ms; CK(cuEventElapsedTime(&ms, e0, e1)); t[v] = std::min(t[v], ms * 50); }
      cuMemFree(state); cuMemFree(resid); cuMemFree(out); cuMemFree(hist);
    }
    const bool eq = h[0][0] == h[1][0] && h[0][1] == h[1][1] && h[0][2] == h[1][2] && h[0][3] == h[1][3];
    fails += !eq;
    printf("%-17s %9.1f %10.1f   %5.3fx  %s\n", k.name, t[0], t[1], t[0] / t[1], eq ? "equal" : "DIFF");
  }
  printf("%s\n", fails ? "FAIL" : "all bytes equal");
  return fails != 0;
}
