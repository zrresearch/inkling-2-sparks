// The go/kill gate for one Q8 grid over a layer's q, gate, r, k, v (panel idea C2, 0018 tf_ink2_q8dot_set): byte-compare
// its five outputs with the separate tf_ink2_q8dot launches ops.zig picks, then time fork-to-join (q and gate on the
// main stream, r/k/v on a side stream, as forward.zig) against the one launch. Rows 1, 2, 4, 6. Gate: >= 8 us a layer
// better at 1 row, no loss at 2/4/6.   usage: q8_set OPS.cubin
#include <cuda.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#define CK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* s_; cuGetErrorString(r_, &s_); fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, s_); exit(2); } } while (0)
struct Q8Set { CUdeviceptr x[5], W[5], scale[5], out[5]; int J[5], out_bf16[5], start[6]; int n, rows, C; };
static const int L[8][2] = {{1, 1}, {1, 2}, {2, 1}, {2, 2}, {4, 1}, {4, 2}, {8, 2}, {16, 2}};
static int launchFor(int n, int C, int rows) {  // ops.zig q8Launch
    const size_t bytes = (size_t)n * C;
    if (n < 1024) return rows <= 4 ? 0 : rows <= 8 ? 1 : 3;
    if (bytes > (16u << 20)) return rows == 1 ? 0 : rows == 2 ? 2 : rows <= 4 ? 4 : rows <= 8 ? 6 : 7;
    return rows == 1 ? 0 : rows == 2 ? 2 : 5;
}
int main(int argc, char** argv) {
    CK(cuInit(0)); CUdevice dev; CK(cuDeviceGet(&dev, 0)); CUcontext ctx; CK(cuDevicePrimaryCtxRetain(&ctx, dev)); CK(cuCtxSetCurrent(ctx));
    CUmodule m; CK(cuModuleLoad(&m, argv[1]));
    CUfunction f[8], set; for (int i = 0; i < 8; ++i) CK(cuModuleGetFunction(&f[i], m, ("tf_ink2_q8dot_r" + std::to_string(L[i][0]) + "_c" + std::to_string(L[i][1])).c_str()));
    CK(cuModuleGetFunction(&set, m, "tf_ink2_q8dot_set"));
    CUstream A, B; CK(cuStreamCreate(&A, CU_STREAM_DEFAULT)); CK(cuStreamCreate(&B, CU_STREAM_DEFAULT));
    CUevent fork, join, e0, e1; CK(cuEventCreate(&fork, CU_EVENT_DISABLE_TIMING)); CK(cuEventCreate(&join, CU_EVENT_DISABLE_TIMING)); CK(cuEventCreate(&e0, 0)); CK(cuEventCreate(&e1, 0));
    const int C = 4608; const int Js[5] = {3072, 3072, 384, 512, 512}; const int obf[5] = {1, 1, 1, 0, 0};  // q, gate, r: bf16; k, v: fp32
    std::mt19937_64 rng(0x5e7); std::uniform_int_distribution<int> code(-127, 127); std::normal_distribution<float> g(0, 1);
    CUdeviceptr W[5], S[5]; for (int i = 0; i < 5; ++i) {
        std::vector<int8_t> w((size_t)Js[i] * C); for (auto& v : w) v = (int8_t)code(rng);
        std::vector<float> sc((size_t)Js[i] * (C / 128)); for (auto& v : sc) v = 0.001f + 0.01f * std::fabs(g(rng));
        CK(cuMemAlloc(&W[i], w.size())); CK(cuMemcpyHtoD(W[i], w.data(), w.size())); CK(cuMemAlloc(&S[i], sc.size() * 4)); CK(cuMemcpyHtoD(S[i], sc.data(), sc.size() * 4)); }
    int pass = 0, fail = 0;
    for (int rows : {1, 2, 4, 6}) {
        CUdeviceptr X[3]; for (int i = 0; i < 3; ++i) { std::vector<uint16_t> x((size_t)rows * C); for (auto& v : x) { float fv = g(rng); uint32_t u; memcpy(&u, &fv, 4); v = (u + 0x7fff + ((u >> 16) & 1)) >> 16; } CK(cuMemAlloc(&X[i], x.size() * 2)); CK(cuMemcpyHtoD(X[i], x.data(), x.size() * 2)); }
        const CUdeviceptr xin[5] = {X[0], X[0], X[0], X[1], X[2]};  // a global layer: k and v take their own normed rows
        CUdeviceptr O[2][5]; for (int v = 0; v < 2; ++v) for (int i = 0; i < 5; ++i) { CK(cuMemAlloc(&O[v][i], (size_t)rows * Js[i] * 4)); CK(cuMemsetD8(O[v][i], 0x5a + v, (size_t)rows * Js[i] * 4)); }
        int rr = rows, J[5], ob[5], CC = C, act = 0; CUdeviceptr xs[5], ws[5], ss[5], os[5];
        auto sep = [&](CUstream s, int i) {
            const int li = launchFor(Js[i], C, rows), r = L[li][0], nc = L[li][1];
            xs[i] = xin[i]; ws[i] = W[i]; ss[i] = S[i]; os[i] = O[0][i]; J[i] = Js[i]; ob[i] = obf[i];
            void* a[] = {&xs[i], &ws[i], &ss[i], &os[i], &rr, &J[i], &CC, &ob[i], &act};
            CK(cuLaunchKernel(f[li], (Js[i] + 8 * nc - 1) / (8 * nc), (rows + r - 1) / r, 1, 256, 1, 1, 0, s, a, nullptr)); };
        auto separate = [&] { CK(cuEventRecord(fork, A)); CK(cuStreamWaitEvent(B, fork, 0)); sep(B, 2); sep(B, 3); sep(B, 4); sep(A, 0); sep(A, 1); CK(cuEventRecord(join, B)); CK(cuStreamWaitEvent(A, join, 0)); };
        Q8Set q{}; int blocks = 0; q.n = 5; q.rows = rows; q.C = C;
        for (int i = 0; i < 5; ++i) { q.x[i] = xin[i]; q.W[i] = W[i]; q.scale[i] = S[i]; q.out[i] = O[1][i]; q.J[i] = Js[i]; q.out_bf16[i] = obf[i]; q.start[i] = blocks; blocks += (Js[i] + 7) / 8; }
        q.start[5] = blocks; void* qa[] = {&q};
        auto merged = [&] { CK(cuLaunchKernel(set, blocks, rows, 1, 256, 1, 1, 0, A, qa, nullptr)); };
        separate(); merged(); CK(cuStreamSynchronize(A));
        bool same = true;
        for (int i = 0; i < 5; ++i) { const size_t nb = (size_t)rows * Js[i] * (obf[i] ? 2 : 4); std::vector<uint8_t> h0(nb), h1(nb); CK(cuMemcpyDtoH(h0.data(), O[0][i], nb)); CK(cuMemcpyDtoH(h1.data(), O[1][i], nb)); same = same && h0 == h1; }
        if (same) ++pass; else { ++fail; printf("FAIL rows=%d\n", rows); }
        float ms[2];
        for (int v = 0; v < 2; ++v) {
            for (int i = 0; i < 20; ++i) { if (v) merged(); else separate(); }
            CK(cuEventRecord(e0, A)); for (int i = 0; i < 200; ++i) { if (v) merged(); else separate(); } CK(cuEventRecord(e1, A)); CK(cuEventSynchronize(e1)); CK(cuEventElapsedTime(&ms[v], e0, e1));
        }
        printf("rows=%d: separate fork-to-join %6.1f us, merged %6.1f us (%.2fx, %+.1f us a layer)\n", rows, ms[0] * 5, ms[1] * 5, ms[0] / ms[1], (ms[0] - ms[1]) * 5);
    }
    printf("%d row counts byte-equal, %d differ\n", pass, fail);
    return fail ? 1 : 0;
}
