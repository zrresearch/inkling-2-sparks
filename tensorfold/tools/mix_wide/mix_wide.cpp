// Prompt-row mixes: tf_ink2_mix_rows2 (TF_INKLING2_MIX_ROWS2: batched block sums) against
// tf_ink2_mix_rows (today's wide-call kernel, which reads each source four times), the same ops cubin: every output bit equal over block counts
// 0..8, 1..3 queries, with and without a query, bf16 / fp32 partials, 33..4,096 rows; then each kernel's time a call.
// usage: mix_wide OPS.cubin   (run.sh builds it with the engine's glue nvcc flags)
#include <cuda.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CK(x)                                                                                 \
    do {                                                                                      \
        CUresult r_ = (x);                                                                    \
        if (r_ != CUDA_SUCCESS) {                                                             \
            const char* s_ = nullptr;                                                         \
            cuGetErrorString(r_, &s_);                                                        \
            fprintf(stderr, "%s:%d: %s failed: %s\n", __FILE__, __LINE__, #x, s_ ? s_ : "?"); \
            exit(2);                                                                          \
        }                                                                                     \
    } while (0)

struct MixArgs {  // ops.cu
    CUdeviceptr blocks[8], partial, query, norm[3], out;
    int n_blocks, partial_bf16, nq, rows, C;
    float eps;
};

static std::mt19937_64 rng(0x17u);
static uint16_t tobf(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7fff + ((u >> 16) & 1);
    return static_cast<uint16_t>(u >> 16);
}
static float gauss(float s) { return std::normal_distribution<float>(0.0f, s)(rng); }

static CUdeviceptr up(const void* p, size_t n) {
    CUdeviceptr d;
    CK(cuMemAlloc(&d, n));
    CK(cuMemcpyHtoD(d, p, n));
    return d;
}
static CUdeviceptr bfs(size_t n, float s, float mean = 0.0f) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = tobf(mean + gauss(s));
    return up(v.data(), n * 2);
}
static CUdeviceptr f32s(size_t n, float s) {
    std::vector<float> v(n);
    for (auto& x : v) x = gauss(s);
    return up(v.data(), n * 4);
}

static void launch(CUfunction f, unsigned gx, unsigned gy, unsigned threads, MixArgs& a, CUstream st, unsigned smem = 0) {
    void* p[] = {&a};
    CK(cuLaunchKernel(f, gx, gy, 1, threads, 1, 1, smem, st, p, nullptr));
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s OPS.cubin\n", argv[0]);
        return 2;
    }
    CK(cuInit(0));
    CUdevice dev;
    CK(cuDeviceGet(&dev, 0));
    CUcontext ctx;
    CK(cuDevicePrimaryCtxRetain(&ctx, dev));
    CK(cuCtxSetCurrent(ctx));
    CUmodule m;
    CK(cuModuleLoad(&m, argv[1]));
    CUfunction one, cl;
    CK(cuModuleGetFunction(&one, m, "tf_ink2_mix_rows"));
    CK(cuModuleGetFunction(&cl, m, "tf_ink2_mix_rows2"));

    CUstream st;
    CK(cuStreamCreate(&st, CU_STREAM_DEFAULT));
    int pass = 0, fail = 0;
    struct Shape { int rows, nb, nq; bool query, pbf; int C; };
    std::vector<Shape> shapes;
    for (int C : {4608})
        for (int rows : {33, 683, 4096})
            for (int nb = 0; nb <= 8; ++nb) {
                shapes.push_back({rows, nb, 3, true, true, C});        // a global layer's three queries
                shapes.push_back({rows, nb, 1, true, false, C});       // an mlp mix (fp32 residual)
                shapes.push_back({rows, nb, 1, true, true, C});        // the final mix
                shapes.push_back({rows, nb, 1, false, true, C});       // layer 0 (no query)
            }
    for (const Shape& sh : shapes) {
        const int C = sh.C, rows = sh.rows;
        MixArgs a{};
        for (int j = 0; j < 8; ++j) a.blocks[j] = j < sh.nb ? bfs(static_cast<size_t>(rows) * C, 1.0f) : 0;
        a.partial = sh.pbf ? bfs(static_cast<size_t>(rows) * C, 1.0f) : f32s(static_cast<size_t>(rows) * C, 1.0f);
        a.query = sh.query ? f32s(3ull * C, 1.0f) : 0;
        for (int q = 0; q < 3; ++q) a.norm[q] = bfs(C, 0.2f, 1.0f);
        const size_t ob = static_cast<size_t>(sh.nq) * rows * C * 2;
        CUdeviceptr o1, o2;
        CK(cuMemAlloc(&o1, ob));
        CK(cuMemAlloc(&o2, ob));
        CK(cuMemsetD8(o1, 0xa5, ob));
        CK(cuMemsetD8(o2, 0x5a, ob));
        a.n_blocks = sh.nb;
        a.partial_bf16 = sh.pbf;
        a.nq = sh.nq;
        a.rows = rows;
        a.C = C;
        a.eps = 1e-6f;
        a.out = o1;
        launch(one, rows, 1, 512, a, st);
        a.out = o2;
        const unsigned smem = 0;
        launch(cl, rows, 1, 512, a, st, smem);
        CK(cuStreamSynchronize(st));
        std::vector<uint8_t> h1(ob), h2(ob);
        CK(cuMemcpyDtoH(h1.data(), o1, ob));
        CK(cuMemcpyDtoH(h2.data(), o2, ob));
        size_t diff = 0;
        for (size_t i = 0; i < ob; ++i) diff += h1[i] != h2[i];
        if (diff) {
            ++fail;
            printf("FAIL rows=%d blocks=%d nq=%d%s %s C=%d: %zu of %zu bytes differ\n", rows, sh.nb, sh.nq,
                   sh.query ? "" : " no-query", sh.pbf ? "bf16" : "f32", C, diff, ob);
        } else {
            ++pass;
        }
        const bool timed = rows == 4096 && (sh.nb == 1 || sh.nb == 4 || sh.nb == 8);
        if (timed) {
            CUevent e0, e1;
            CK(cuEventCreate(&e0, 0));
            CK(cuEventCreate(&e1, 0));
            float ms[2];
            for (int w = 0; w < 2; ++w) {
                CUfunction f = w ? cl : one;
                for (int i = 0; i < 5; ++i) launch(f, rows, 1, 512, a, st, w ? smem : 0);
                CK(cuEventRecord(e0, st));
                for (int i = 0; i < 20; ++i) launch(f, rows, 1, 512, a, st, w ? smem : 0);
                CK(cuEventRecord(e1, st));
                CK(cuEventSynchronize(e1));
                CK(cuEventElapsedTime(&ms[w], e0, e1));
            }
            printf("time rows=%4d blocks=%d nq=%d%s %s: mix_rows %7.3f ms, mix_rows2 %7.3f ms (%.2fx)\n", rows, sh.nb, sh.nq,
                   sh.query ? "" : " no-query", sh.pbf ? "bf16" : "f32", ms[0] / 20, ms[1] / 20, ms[0] / ms[1]);
            CK(cuEventDestroy(e0));
            CK(cuEventDestroy(e1));
        }
        for (int j = 0; j < 8; ++j) if (a.blocks[j]) cuMemFree(a.blocks[j]);
        cuMemFree(a.partial);
        if (a.query) cuMemFree(a.query);
        for (int q = 0; q < 3; ++q) cuMemFree(a.norm[q]);
        cuMemFree(o1);
        cuMemFree(o2);
    }
    printf("%d shapes bit-equal, %d differ\n", pass, fail);
    return fail ? 1 : 0;
}
