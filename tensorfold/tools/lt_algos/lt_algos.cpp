// R4 screen (PANEL-PLAN-V5 round 4): for each inkling2 TP=2 prompt GEMM shape (forward.zig Bf16Prompt: D[m,n] =
// X[m,k] . W[n,k]^T, bf16 in, fp32 compute, the engine's layouts), list cuBLASLt's heuristic candidates, time each,
// and byte-compare its D with candidate 0 (the engine's pick). Only byte-equal faster candidates can replace it.
// usage: lt_algos [reps]
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <random>
#include <vector>
#define CK(x) do { auto r_ = (x); if ((int)r_ != 0) { fprintf(stderr, "%s:%d %s = %d\n", __FILE__, __LINE__, #x, (int)r_); exit(2); } } while (0)
struct Shape { const char* name; int n, k; cudaDataType out; };
int main(int argc, char** argv) {
  const int reps = argc > 1 ? atoi(argv[1]) : 20;
  const Shape shapes[] = {{"q", 3072, 4608, CUDA_R_16BF}, {"gate", 3072, 4608, CUDA_R_16BF}, {"r", 384, 4608, CUDA_R_16BF},
                          {"k/v", 512, 4608, CUDA_R_32F}, {"o", 4608, 3072, CUDA_R_32F}};
  const int ms[] = {4096, 2048, 720};
  cublasLtHandle_t h; CK(cublasLtCreate(&h));
  const size_t wsb = 32 << 20; void* ws; CK(cudaMalloc(&ws, wsb));
  std::mt19937 rng(7); std::normal_distribution<float> nd(0.f, 1.f);
  auto bf = [&](size_t n, float sc) { std::vector<uint16_t> v(n); for (auto& x : v) { float f = nd(rng) * sc; uint32_t u; memcpy(&u, &f, 4); x = (u + 0x7fff + ((u >> 16) & 1)) >> 16; } return v; };
  const int maxm = 4096, maxk = 4608, maxn = 4608;
  auto hx = bf((size_t)maxm * maxk, 1.0f), hw = bf((size_t)maxn * maxk, 0.02f);
  void *X, *W, *D0, *D1; CK(cudaMalloc(&X, hx.size() * 2)); CK(cudaMalloc(&W, hw.size() * 2));
  CK(cudaMemcpy(X, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(W, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMalloc(&D0, (size_t)maxm * maxn * 4)); CK(cudaMalloc(&D1, (size_t)maxm * maxn * 4));
  cudaStream_t st; CK(cudaStreamCreate(&st)); cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  printf("shape    m      cand  cfg tile stages splitk red  ws(MB)   ms       vs cand0  bytes\n");
  double tot0 = 0, totbest = 0;
  for (auto& s : shapes) for (int m : ms) {
    cublasLtMatmulDesc_t d; CK(cublasLtMatmulDescCreate(&d, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    CK(cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta)); CK(cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb));
    cublasLtMatrixLayout_t la, lb, lc;
    CK(cublasLtMatrixLayoutCreate(&la, CUDA_R_16BF, s.k, s.n, s.k)); CK(cublasLtMatrixLayoutCreate(&lb, CUDA_R_16BF, s.k, m, s.k)); CK(cublasLtMatrixLayoutCreate(&lc, s.out, s.n, m, s.n));
    cublasLtMatmulPreference_t p; CK(cublasLtMatmulPreferenceCreate(&p)); uint64_t lim = wsb;
    CK(cublasLtMatmulPreferenceSetAttribute(p, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lim, sizeof lim));
    cublasLtMatmulHeuristicResult_t r[64]; int cnt = 0;
    CK(cublasLtMatmulAlgoGetHeuristic(h, d, la, lb, lc, lc, p, 64, r, &cnt));
    const size_t ob = (size_t)s.n * m * (s.out == CUDA_R_32F ? 4 : 2);
    std::vector<uint8_t> ref(ob), got(ob); float t0 = 0, tb_ = 1e30f;
    const float one = 1, zero = 0;
    for (int i = 0; i < cnt; ++i) {
      if (r[i].state != 0) continue;
      void* out = i == 0 ? D0 : D1;
      CK(cudaMemsetAsync(out, 0xA5, ob, st));
      if (cublasLtMatmul(h, d, &one, W, la, X, lb, &zero, out, lc, out, lc, &r[i].algo, ws, wsb, st) != 0) { printf("%-6s %5d  %3d  launch failed\n", s.name, m, i); continue; }
      CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(i == 0 ? ref.data() : got.data(), out, ob, cudaMemcpyDeviceToHost));
      size_t diff = 0; if (i) for (size_t j = 0; j < ob; ++j) diff += ref[j] != got[j];
      float best = 1e30f;
      for (int t = 0; t < 3; ++t) { CK(cudaEventRecord(e0, st)); for (int q = 0; q < reps; ++q) cublasLtMatmul(h, d, &one, W, la, X, lb, &zero, out, lc, out, lc, &r[i].algo, ws, wsb, st);
        CK(cudaEventRecord(e1, st)); CK(cudaEventSynchronize(e1)); float ms_; CK(cudaEventElapsedTime(&ms_, e0, e1)); if (ms_ / reps < best) best = ms_ / reps; }
      if (i == 0) t0 = best; if (diff == 0 && best < tb_) tb_ = best;
      int cfg[5] = {0}; size_t w_;
      cublasLtMatmulAlgoConfigGetAttribute(&r[i].algo, CUBLASLT_ALGO_CONFIG_ID, &cfg[0], sizeof(int), &w_);
      cublasLtMatmulAlgoConfigGetAttribute(&r[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &cfg[1], sizeof(int), &w_);
      cublasLtMatmulAlgoConfigGetAttribute(&r[i].algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &cfg[2], sizeof(int), &w_);
      cublasLtMatmulAlgoConfigGetAttribute(&r[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &cfg[3], sizeof(int), &w_);
      cublasLtMatmulAlgoConfigGetAttribute(&r[i].algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &cfg[4], sizeof(int), &w_);
      printf("%-6s %5d  %3d  %4d %4d %5d %5d %4d %6.1f  %8.4f  %6.3fx  %s\n", s.name, m, i, cfg[0], cfg[1], cfg[2], cfg[3], cfg[4], r[i].workspaceSize / 1048576.0, best, t0 / best, i == 0 ? "ref" : diff ? "DIFF" : "equal");
    }
    printf("%-6s %5d  engine %.4f ms, best byte-equal %.4f ms\n", s.name, m, t0, tb_);
    tot0 += t0; totbest += tb_;
    cublasLtMatmulPreferenceDestroy(p); cublasLtMatrixLayoutDestroy(la); cublasLtMatrixLayoutDestroy(lb); cublasLtMatrixLayoutDestroy(lc); cublasLtMatmulDescDestroy(d);
  }
  printf("sum over shapes x rows (one call each): engine %.3f ms, best byte-equal %.3f ms\n", tot0, totbest);
}
