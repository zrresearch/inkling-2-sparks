// Patch 0032 (TF_INKLING2_MIX_PRE) check: tf_ink2_mix_pre (each completed block's rr and its scores against a list of
// later queries) + tf_ink2_mix_rows_pre against tf_ink2_mix_rows, the same ops cubin: bf16 outputs byte for byte over
// 0..8 blocks, 1 and 3 queries, bf16 and fp32 partials, 33 / 683 / 4,096 rows (row counts off the producer's 4-row
// grid included); then the time of mix_rows against the consumer, and of the producer for one block.
// usage: mix_pre OPS.cubin   (run.sh builds it with the engine's glue nvcc flags)
#include <cuda.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#define CK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* s_; cuGetErrorString(r_, &s_); fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, s_); exit(2); } } while (0)
struct MixArgs { CUdeviceptr blocks[8], partial, query, norm[3], out; int n_blocks, partial_bf16, nq, rows, C; float eps; };
struct MixPre { CUdeviceptr p[8]; int stride[8]; int slot[8]; };
static std::mt19937_64 rng(32);
static uint16_t tobf(float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7fff + ((u >> 16) & 1); return u >> 16; }
static float gauss(float s) { return std::normal_distribution<float>(0.f, s)(rng); }
static CUdeviceptr up(const void* p, size_t n) { CUdeviceptr d; CK(cuMemAlloc(&d, n)); CK(cuMemcpyHtoD(d, p, n)); return d; }
static CUdeviceptr bfs(size_t n, float s, float m = 0.f) { std::vector<uint16_t> v(n); for (auto& x : v) x = tobf(m + gauss(s)); return up(v.data(), n * 2); }
static CUdeviceptr f32s(size_t n, float s) { std::vector<float> v(n); for (auto& x : v) x = gauss(s); return up(v.data(), n * 4); }
static CUstream st;
static void go(CUfunction f, unsigned gx, unsigned th, void** p) { CK(cuLaunchKernel(f, gx, 1, 1, th, 1, 1, 0, st, p, nullptr)); }
int main(int argc, char** argv) {
  CK(cuInit(0)); CUdevice dev; CK(cuDeviceGet(&dev, 0)); CUcontext ctx; CK(cuDevicePrimaryCtxRetain(&ctx, dev)); CK(cuCtxSetCurrent(ctx));
  CK(cuStreamCreate(&st, CU_STREAM_DEFAULT));
  CUmodule m; CK(cuModuleLoad(&m, argv[1]));
  CUfunction rows_f, pre_f, cons_f;
  CK(cuModuleGetFunction(&rows_f, m, "tf_ink2_mix_rows")); CK(cuModuleGetFunction(&pre_f, m, "tf_ink2_mix_pre")); CK(cuModuleGetFunction(&cons_f, m, getenv("CONS") ? getenv("CONS") : "tf_ink2_mix_rows_pre"));
  const int C = 4608, NQS = 9;  // each block's query list: 9 vectors; the consumer's queries sit at slot 2 (3 of them)
  int pass = 0, fail = 0;
  CUdeviceptr qmat = f32s((size_t)NQS * C, 1.f);  // the list's vectors, contiguous; the consumer's 3 are 2..4
  std::vector<CUdeviceptr> qp(NQS); for (int i = 0; i < NQS; ++i) qp[i] = qmat + (size_t)i * C * 4;
  CUdeviceptr qlist = up(qp.data(), NQS * 8);
  CUdeviceptr norms[3]; for (int q = 0; q < 3; ++q) norms[q] = bfs(C, 0.2f, 1.f);
  for (int rows : {33, 683, 4096}) for (int nb = 0; nb <= 8; ++nb) for (int nq : {1, 3}) for (int pbf : {1, 0}) {
    MixArgs a{}; MixPre pre{};
    for (int j = 0; j < nb; ++j) a.blocks[j] = bfs((size_t)rows * C, 1.f);
    a.partial = pbf ? bfs((size_t)rows * C, 1.f) : f32s((size_t)rows * C, 1.f);
    a.query = qp[2]; for (int q = 0; q < 3; ++q) a.norm[q] = norms[q];
    a.n_blocks = nb; a.partial_bf16 = pbf; a.nq = nq; a.rows = rows; a.C = C; a.eps = 1e-6f;
    std::vector<CUdeviceptr> pbufs;
    for (int j = 0; j < nb; ++j) {
      CUdeviceptr pb; CK(cuMemAlloc(&pb, (size_t)rows * (1 + NQS) * 4)); pbufs.push_back(pb);
      int nqs = NQS, R = rows, CC = C; void* p[] = {&a.blocks[j], &qlist, &nqs, &R, &CC, &pb};
      go(pre_f, (rows + 7) / 8, 512, p);
      pre.p[j] = pb; pre.stride[j] = 1 + NQS; pre.slot[j] = 2;
    }
    const size_t ob = (size_t)nq * rows * C * 2;
    CUdeviceptr o1, o2; CK(cuMemAlloc(&o1, ob)); CK(cuMemAlloc(&o2, ob));
    CK(cuMemsetD8Async(o1, 0xa5, ob, st)); CK(cuMemsetD8Async(o2, 0x5a, ob, st));
    a.out = o1; { void* p[] = {&a}; go(rows_f, rows, 512, p); }
    CUdeviceptr pre_d = up(&pre, sizeof(pre));
    a.out = o2; { void* p[] = {&a, &pre_d}; go(cons_f, rows, 512, p); }
    CK(cuStreamSynchronize(st));
    std::vector<uint8_t> h1(ob), h2(ob); CK(cuMemcpyDtoH(h1.data(), o1, ob)); CK(cuMemcpyDtoH(h2.data(), o2, ob));
    size_t diff = 0; for (size_t i = 0; i < ob; ++i) diff += h1[i] != h2[i];
    if (diff) { ++fail; printf("FAIL rows=%d blocks=%d nq=%d %s: %zu of %zu bytes differ\n", rows, nb, nq, pbf ? "bf16" : "f32", diff, ob); } else ++pass;
    if (rows == 4096 && (nb == 1 || nb == 4 || nb == 8) && pbf == (nq == 3)) {
      CUevent e0, e1; CK(cuEventCreate(&e0, 0)); CK(cuEventCreate(&e1, 0)); float ms[3];
      for (int w = 0; w < 3; ++w) {
        auto one = [&] {
          if (w == 0) { void* p[] = {&a}; go(rows_f, rows, 512, p); }
          else if (w == 1) { void* p[] = {&a, &pre_d}; go(cons_f, rows, 512, p); }
          else { int nqs = 112, R = rows, CC = C; CUdeviceptr ql = qlist; void* p[] = {&a.blocks[0], &ql, &nqs, &R, &CC, &pbufs[0]}; (void)p; }
        };
        if (w == 2) {  // the producer for one block with the longest list (block 0: 112 queries; the list reuses 9 vectors)
          std::vector<CUdeviceptr> big(112); for (int i = 0; i < 112; ++i) big[i] = qp[i % NQS];
          CUdeviceptr bl = up(big.data(), 112 * 8), pb; CK(cuMemAlloc(&pb, (size_t)rows * 113 * 4));
          int nqs = 112, R = rows, CC = C; void* p[] = {&a.blocks[0], &bl, &nqs, &R, &CC, &pb};
          for (int i = 0; i < 3; ++i) go(pre_f, (rows + 7) / 8, 512, p);
          CK(cuEventRecord(e0, st)); for (int i = 0; i < 10; ++i) go(pre_f, (rows + 7) / 8, 512, p); CK(cuEventRecord(e1, st));
          CK(cuEventSynchronize(e1)); CK(cuEventElapsedTime(&ms[2], e0, e1)); ms[2] /= 10; cuMemFree(bl); cuMemFree(pb); continue;
        }
        for (int i = 0; i < 3; ++i) one();
        CK(cuEventRecord(e0, st)); for (int i = 0; i < 20; ++i) one(); CK(cuEventRecord(e1, st));
        CK(cuEventSynchronize(e1)); CK(cuEventElapsedTime(&ms[w], e0, e1)); ms[w] /= 20;
      }
      printf("time rows=4096 blocks=%d nq=%d: mix_rows %.3f ms, mix_rows_pre %.3f ms (%.2fx); mix_pre (112 queries) %.3f ms\n", nb, nq, ms[0], ms[1], ms[0] / ms[1], ms[2]);
    }
    for (auto p : pbufs) cuMemFree(p);
    for (int j = 0; j < nb; ++j) cuMemFree(a.blocks[j]);
    cuMemFree(a.partial); cuMemFree(o1); cuMemFree(o2); cuMemFree(pre_d);
  }
  printf("%d shapes byte-equal, %d differ\n", pass, fail);
  return fail ? 1 : 0;
}
