// Wave 2 (patch 0011) bit-exactness and speed check, standalone: the 77accbf kernels (BASE fatbins) against the
// patched ones (NEW fatbins) on the same random inputs, every output buffer compared byte for byte.
//
//   router:   base tf_ink2_rowdot (sigmoid, fp32) + tf_ink2_topk  vs  new tf_ink2_route (scores, picks, weights)
//   attention: base tf_ink2_attn{,8,4} and tf_ink2_attn_fold{,8,4}  vs  new tf_ink2_attn{,8,4}, tf_ink2_attn_db{,8,4}
//              and tf_ink2_attn_fold{,8,4} (sliding chunks and split global sub-chunks; bf16, fp8 and int4 caches)
//   conv+prep: base tf_ink2_conv (K, V) + tf_ink2_prep{,8,4}  vs  new tf_ink2_prep_conv{,8,4} and new tf_ink2_prep{,8,4}
//              (q, rel, the caches and their scales, both conv states and both hist planes)
//
// usage: wave2_exact BASE_DIR NEW_DIR [bench|bench-sliding|bench-prompt|rel|db-prompt]   (dirs with inkling2_attn.fatbin, inkling2_ops.fatbin;
//        run.sh BASE_TREE NEW_TREE [mode] builds them with the engine's nvcc flags)
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include <unistd.h>

#define CK(x)                                                                                    \
    do {                                                                                         \
        CUresult r_ = (x);                                                                       \
        if (r_ != CUDA_SUCCESS) {                                                                \
            const char* s_ = nullptr;                                                            \
            cuGetErrorString(r_, &s_);                                                           \
            fprintf(stderr, "%s:%d: %s failed: %s\n", __FILE__, __LINE__, #x, s_ ? s_ : "?");    \
            exit(2);                                                                             \
        }                                                                                        \
    } while (0)

static int g_fail = 0, g_pass = 0;

struct Mod {
    CUmodule m{};
    explicit Mod(const std::string& path) { CK(cuModuleLoad(&m, path.c_str())); }
    CUfunction fn(const char* name, int shared = 0) const {
        CUfunction f;
        CK(cuModuleGetFunction(&f, m, name));
        if (shared > 48 * 1024) CK(cuFuncSetAttribute(f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, shared));
        return f;
    }
};

struct Dev {
    CUdeviceptr p = 0;
    size_t n = 0;
    Dev() = default;
    explicit Dev(size_t bytes) : n(bytes) { CK(cuMemAlloc(&p, bytes < 256 ? 256 : bytes)); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    Dev(Dev&& o) noexcept : p(o.p), n(o.n) { o.p = 0; }
    Dev& operator=(Dev&& o) noexcept {
        if (this != &o) {
            if (p) cuMemFree(p);
            p = o.p;
            n = o.n;
            o.p = 0;
        }
        return *this;
    }
    ~Dev() {
        if (p) cuMemFree(p);
    }
    template <class T>
    void put(const std::vector<T>& v) {
        CK(cuMemcpyHtoD(p, v.data(), v.size() * sizeof(T)));
    }
    std::vector<uint8_t> get() const {
        std::vector<uint8_t> v(n);
        CK(cuMemcpyDtoH(v.data(), p, n));
        return v;
    }
};

template <class T>
static Dev up(const std::vector<T>& v) {
    Dev d(v.size() * sizeof(T));
    d.put(v);
    return d;
}

static Dev filled(size_t bytes, uint8_t b) {
    Dev d(bytes);
    CK(cuMemsetD8(d.p, b, bytes < 256 ? 256 : bytes));
    return d;
}

static Dev clone(const Dev& s) {
    Dev d(s.n);
    CK(cuMemcpyDtoD(d.p, s.p, s.n));
    return d;
}

static void run(CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned shared,
                std::vector<void*> args) {
    CK(cuLaunchKernel(f, gx, gy, gz, bx, 1, 1, shared, nullptr, args.data(), nullptr));
}

static void devsync() { CK(cuCtxSynchronize()); }

static bool same(const char* what, const std::string& tag, const Dev& a, const Dev& b) {
    auto x = a.get(), y = b.get();
    size_t diff = 0, first = SIZE_MAX;
    for (size_t i = 0; i < x.size(); ++i)
        if (x[i] != y[i]) {
            ++diff;
            if (first == SIZE_MAX) first = i;
        }
    if (diff) {
        printf("  FAIL %-34s %-40s %zu of %zu bytes differ (first at %zu)\n", what, tag.c_str(), diff, x.size(), first);
        ++g_fail;
        return false;
    }
    ++g_pass;
    return true;
}

static uint16_t tobf(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7fffffff) > 0x7f800000) return 0x7fc0;
    u += 0x7fff + ((u >> 16) & 1);
    return static_cast<uint16_t>(u >> 16);
}

static uint16_t tohalf(float f) {  // positive normal range only (the test's scales)
    uint32_t u;
    memcpy(&u, &f, 4);
    const int e = static_cast<int>((u >> 23) & 0xff) - 127 + 15;
    const uint32_t m = (u >> 13) & 0x3ff;
    return static_cast<uint16_t>((e << 10) | m);
}

static std::mt19937_64 rng(0x11u);
static float gauss(float s) { return std::normal_distribution<float>(0.0f, s)(rng); }
static float unif(float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); }
static std::vector<uint16_t> bfs(size_t n, float s, float mean = 0.0f) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = tobf(mean + gauss(s));
    return v;
}
static std::vector<float> f32s(size_t n, float s) {
    std::vector<float> v(n);
    for (auto& x : v) x = gauss(s);
    return v;
}
static std::vector<uint8_t> bytes(size_t n) {
    std::vector<uint8_t> v(n);
    for (auto& x : v) x = static_cast<uint8_t>(rng());
    return v;
}

// ---------------------------------------------------------------- router
static void routerTests(const Mod& base, const Mod& neu) {
    printf("router (E=384, K=8, C=4608, scale 8)\n");
    const int E = 384, K = 8, C = 4608;
    const float scale = 8.0f;
    CUfunction rowdot = base.fn("tf_ink2_rowdot"), topk = base.fn("tf_ink2_topk"), route = neu.fn("tf_ink2_route");
    for (int rows : {1, 2, 3, 4, 5, 8, 9, 16, 17, 31}) {
        auto x = bfs(static_cast<size_t>(rows) * C, 1.0f);
        auto W = bfs(static_cast<size_t>(E) * C, 0.02f);
        auto bias = f32s(E, 0.01f);
        // ties: experts 40/41 and 200/201 identical (equal scores and bias), 300 aligned with row 0 (a top pick)
        for (int c = 0; c < C; ++c) {
            W[41 * C + c] = W[40 * C + c];
            W[201 * C + c] = W[200 * C + c];
            W[300 * C + c] = tobf(0.002f * (static_cast<int16_t>(x[c]) < 0 ? -1.0f : 1.0f));
            W[301 * C + c] = W[300 * C + c];
        }
        bias[41] = bias[40];
        bias[201] = bias[200];
        bias[301] = bias[300];
        Dev dx = up(x), dW = up(W), db = up(bias);
        Dev s0 = filled(rows * E * 4, 0x5a), p0 = filled(rows * K * 4, 0x5a), w0 = filled(rows * K * 4, 0x5a);
        int J = E, Cc = C, ob = 0, act = 1, Ei = E, Ki = K;
        float sc = scale;
        run(rowdot, rows, (E + 7) / 8, 1, 256, 0, {&dx.p, &dW.p, &s0.p, &J, &Cc, &ob, &act});
        run(topk, rows, 1, 1, 512, 0, {&s0.p, &db.p, &p0.p, &w0.p, &Ei, &Ki, &sc});
        devsync();
        Dev done = filled(rows * 4, 0);
        for (int rep = 0; rep < 3; ++rep) {  // the counters left zero: every call the same
            Dev s1 = filled(rows * E * 4, 0x5a), p1 = filled(rows * K * 4, 0x5a), w1 = filled(rows * K * 4, 0x5a);
            run(route, rows, (E + 7) / 8, 1, 256, 0, {&dx.p, &dW.p, &s1.p, &Ei, &Cc, &db.p, &p1.p, &w1.p, &Ki, &sc, &done.p});
            devsync();
            const std::string tag = "rows=" + std::to_string(rows) + " call " + std::to_string(rep);
            same("route scores", tag, s0, s1);
            same("route picks", tag, p0, p1);
            same("route weights", tag, w0, w1);
            Dev zero = filled(rows * 4, 0);
            same("route done counters zero", tag, zero, done);
        }
    }
}

// ---------------------------------------------------------------- attention
constexpr int kDim = 128, kExtent = 1024, kSub = 1024;
struct Seg {
    int row0, n, p0, pad;
    long long off;
};
enum Kind { BF16 = 0, FP8 = 1, INT4 = 2 };
static const char* kname[3] = {"bf16", "fp8", "int4"};
static const char* suffix[3] = {"", "8", "4"};

struct Cache {
    Dev k, v, ks, vs;  // ks/vs: fp8 fp32 a (head, slot); int4 fp16 a 32-dim group
};

static Cache makeCache(Kind kind, size_t elems) {
    Cache c;
    if (kind == BF16) {
        c.k = up(bfs(elems, 1.0f));
        c.v = up(bfs(elems, 1.0f));
        return c;
    }
    if (kind == FP8) {
        auto codes = [&] {
            auto b = bytes(elems);
            for (auto& x : b)
                if ((x & 0x7f) == 0x7f) x &= 0xfe;  // no NaN codes
            return b;
        };
        c.k = up(codes());
        c.v = up(codes());
        std::vector<float> s(elems / kDim);
        for (auto& x : s) x = unif(0.001f, 0.05f);
        c.ks = up(s);
        for (auto& x : s) x = unif(0.001f, 0.05f);
        c.vs = up(s);
        return c;
    }
    c.k = up(bytes(elems / 2));
    c.v = up(bytes(elems / 2));
    std::vector<uint16_t> s(elems / 32);
    for (auto& x : s) x = tohalf(unif(0.01f, 0.3f));
    c.ks = up(s);
    for (auto& x : s) x = tohalf(unif(0.01f, 0.3f));
    c.vs = up(s);
    return c;
}

struct AttnCase {
    std::string name;
    int heads, kv;
    std::vector<int> rows;  // a stream's rows
    std::vector<int> p0;    // its first row's position
    bool global;
    int ring;  // slots a key head
};

static int ringFor(int window, int rows) { return (window + rows - 1 + 63) / 64 * 64; }

struct AttnSetup {
    int heads, kv, group, n, n_tiles, ring, window, chunk, stride, slots_rh, zs, last;
    Dev q, tab, segs, tiles;
    std::vector<Cache> caches;  // by kind
    size_t part_floats;
};

static AttnSetup setupAttn(const AttnCase& c) {
    AttnSetup s;
    s.heads = c.heads;
    s.kv = c.kv;
    s.group = c.heads / c.kv;
    s.n = 0;
    std::vector<Seg> segs;
    std::vector<int> tl;  // int2 pairs
    s.last = 0;
    for (size_t i = 0; i < c.rows.size(); ++i) {
        segs.push_back({s.n, c.rows[i], c.p0[i], 0, static_cast<long long>(i) * c.kv * c.ring * kDim});
        for (int m = 0; m < c.rows[i] * s.group; m += 64) {
            tl.push_back(static_cast<int>(i));
            tl.push_back(m);
        }
        s.n += c.rows[i];
        s.last = std::max(s.last, c.p0[i] + c.rows[i] - 1);
    }
    s.n_tiles = static_cast<int>(tl.size() / 2);
    s.ring = c.ring;
    if (c.global) {
        s.window = 0;
        s.chunk = 16384;
        s.stride = s.last / s.chunk + 1;
        s.slots_rh = s.stride * (s.chunk / kSub);
        s.zs = s.slots_rh;
    } else {
        s.window = 1024;
        s.chunk = 256;
        s.stride = (s.window - 1) / s.chunk + 2;
        s.slots_rh = s.stride;
        s.zs = (63 / s.group + s.window) / s.chunk + 2;
    }
    s.q = up(bfs(static_cast<size_t>(s.n) * s.heads * kDim, 1.0f));
    s.tab = up(bfs(static_cast<size_t>(s.n) * s.heads * kExtent, 1.0f));
    s.segs = up(segs);
    s.tiles = up(tl);
    const size_t elems = c.rows.size() * static_cast<size_t>(c.kv) * c.ring * kDim;
    for (int k = 0; k < 3; ++k) s.caches.push_back(makeCache(static_cast<Kind>(k), elems));
    s.part_floats = static_cast<size_t>(s.n) * s.heads * s.slots_rh;
    return s;
}

// One partials launch: `fold` the per-chunk fold kernel (global, no split), else tf_ink2_attn's (split for global).
static void attnLaunch(CUfunction f, AttnSetup& s, Kind kind, bool fold, unsigned shared, Dev& po, Dev& pml) {
    Cache& c = s.caches[kind];
    const float scale = 1.0f / sqrtf(128.0f);
    int heads = s.heads, kv = s.kv, ring = s.ring, window = s.window, chunk = s.chunk, c0 = 0;
    int chunks = fold ? s.stride : s.slots_rh, split = s.window == 0 ? 1 : 0;
    float sc = scale;
    std::vector<void*> a = {&s.q.p, &c.k.p, &c.v.p, &s.tab.p, &s.segs.p, &s.tiles.p, &po.p, &pml.p, &heads, &kv, &ring};
    if (!fold) a.push_back(&window);
    a.push_back(&chunk);
    a.push_back(&c0);
    a.push_back(&chunks);
    a.push_back(&sc);
    if (!fold) a.push_back(&split);
    if (kind != BF16) {
        a.push_back(&c.ks.p);
        a.push_back(&c.vs.p);
    }
    run(f, s.n_tiles, s.kv, fold ? s.stride : s.zs, 128, shared, a);
}

constexpr int kDbShared = 2 * 2 * 64 * (kDim + 8) * 2;

static void attnTests(const Mod& base, const Mod& neu) {
    printf("decode attention partials (sliding chunks, split global sub-chunks; fold kernels)\n");
    std::vector<AttnCase> cases = {
        {"TP2 sliding 2x1", 24, 4, {1, 1}, {5000, 1500}, false, ringFor(1024, 2)},
        {"TP2 sliding 2x8 (verify)", 24, 4, {8, 8}, {70001, 300}, false, ringFor(1024, 16)},
        {"TP2 sliding 1x5 early", 24, 4, {5}, {37}, false, ringFor(1024, 5)},
        {"TP1 sliding 3x3", 48, 8, {3, 3, 3}, {2047, 64, 999}, false, ringFor(1024, 9)},
        {"TP2 sliding 2x24", 24, 4, {24, 24}, {9000, 1023}, false, ringFor(1024, 48)},
        {"TP2 global 2x1", 24, 4, {1, 1}, {35000, 17}, true, 36864},
        {"TP2 global 2x8 (verify)", 24, 4, {8, 8}, {33000, 16380}, true, 36864},
        {"TP4 global 1x4", 12, 2, {4}, {50001}, true, 51200},
        {"TP1 global 3x2", 48, 8, {2, 2, 2}, {1023, 20000, 16384}, true, 20480},
    };
    for (auto& c : cases) {
        AttnSetup s = setupAttn(c);
        for (int k = 0; k < 3; ++k) {
            const Kind kind = static_cast<Kind>(k);
            const std::string tag = c.name + " " + kname[k];
            const size_t po_b = s.part_floats * kDim * 4, ml_b = s.part_floats * 8;
            Dev po0 = filled(po_b, 0x7f), ml0 = filled(ml_b, 0x7f);
            attnLaunch(base.fn(("tf_ink2_attn" + std::string(suffix[k])).c_str()), s, kind, false, 0, po0, ml0);
            Dev po1 = filled(po_b, 0x7f), ml1 = filled(ml_b, 0x7f);
            attnLaunch(neu.fn(("tf_ink2_attn" + std::string(suffix[k])).c_str()), s, kind, false, 0, po1, ml1);
            const unsigned sh = kind == BF16 ? kDbShared : 0;
            Dev po2 = filled(po_b, 0x7f), ml2 = filled(ml_b, 0x7f);
            attnLaunch(neu.fn(("tf_ink2_attn_db" + std::string(suffix[k])).c_str(), sh), s, kind, false, sh, po2, ml2);
            devsync();
            same("attn (new, sync loads) o", tag, po0, po1);
            same("attn (new, sync loads) m,l", tag, ml0, ml1);
            same("attn_db (prefetch) o", tag, po0, po2);
            same("attn_db (prefetch) m,l", tag, ml0, ml2);
            if (c.global) {  // the fold kernels (attnTile's restructured loop at FOLD)
                const size_t pf = static_cast<size_t>(s.n) * s.heads * s.stride;
                Dev fo0 = filled(pf * kDim * 4, 0x7f), fm0 = filled(pf * 8, 0x7f);
                Dev fo1 = filled(pf * kDim * 4, 0x7f), fm1 = filled(pf * 8, 0x7f);
                attnLaunch(base.fn(("tf_ink2_attn_fold" + std::string(suffix[k])).c_str()), s, kind, true, 0, fo0, fm0);
                attnLaunch(neu.fn(("tf_ink2_attn_fold" + std::string(suffix[k])).c_str()), s, kind, true, 0, fo1, fm1);
                devsync();
                same("attn_fold o", tag, fo0, fo1);
                same("attn_fold m,l", tag, fm0, fm1);
            }
        }
    }
}

// ---------------------------------------------------------------- conv + prep
struct ConvArgs {  // ops.cu
    const void* x;
    float* state;
    const uint16_t* w;
    const float* dyn;
    const uint16_t* base;
    float* resid;
    uint16_t* out;
    const int* segs;
    float* hist;
    long long part_stride;
    long long state_stride;
    int parts, x_bf16, round_in, heads, C, rows, mode;
};
struct ConvPrep {  // attention.cu
    const int* segs;
    int n_streams, pad;
    long long state_stride;
    float *k_state, *v_state;
    const uint16_t *k_w, *v_w;
    const float *k_dyn, *v_dyn;
    float *k_hist, *v_hist;
};

template <class T>
static T* P(const Dev& d) {
    return reinterpret_cast<T*>(d.p);
}

struct PrepCase {
    std::string name;
    int heads, kv;
    std::vector<int> rows, p0, slot;
    bool global, hist;
};

static void prepTests(const Mod& base_ops, const Mod& base, const Mod& neu) {
    printf("decode K/V conv + prep (q, rel, caches and scales, conv states, hist)\n");
    std::vector<PrepCase> cases = {
        {"TP2 sliding 2x1", 24, 4, {1, 1}, {5000, 77}, {1, 0}, false, false},
        {"TP2 sliding 2x8 hist", 24, 4, {8, 8}, {100, 1022}, {0, 1}, false, true},
        {"TP2 global 2x1", 24, 4, {1, 1}, {9000, 2}, {0, 1}, true, false},
        {"TP2 global 2x8 hist", 24, 4, {8, 8}, {40000, 8191}, {1, 0}, true, true},
        {"TP1 global 3x2 hist", 48, 8, {2, 1, 4}, {0, 30000, 12345}, {2, 0, 1}, true, true},
        {"TP4 sliding 1x32", 12, 2, {32}, {4096}, {0}, false, true},
        {"TP4 global 4x1", 12, 2, {1, 1, 1, 1}, {1, 2, 3, 100000}, {3, 2, 1, 0}, true, false},
    };
    const float qk_clip = 22.627416997969522f, rel_clip = 8.0f, floor_pos = 8192.0f, alpha = 0.1f, eps = 1e-6f;
    for (auto& c : cases) {
        const int ns = static_cast<int>(c.rows.size());
        int n = 0;
        for (int r : c.rows) n += r;
        const int C = c.kv * kDim, slots = ns;
        int ring = c.global ? 131072 : ringFor(1024, n);
        std::vector<int> rpos(n), rseg(n), cs;
        std::vector<Seg> segs;
        for (int i = 0, r0 = 0; i < ns; ++i) {
            segs.push_back({r0, c.rows[i], c.p0[i], 0, static_cast<long long>(c.slot[i]) * c.kv * ring * kDim});
            cs.insert(cs.end(), {r0, c.rows[i], c.slot[i], 0});
            for (int j = 0; j < c.rows[i]; ++j) {
                rpos[r0 + j] = c.p0[i] + j;
                rseg[r0 + j] = i;
            }
            r0 += c.rows[i];
        }
        Dev q_raw = up(bfs(static_cast<size_t>(n) * c.heads * kDim, 2.0f)), rel_raw = up(bfs(static_cast<size_t>(n) * c.heads * 16, 2.0f));
        Dev q_scale = up(bfs(c.heads * kDim, 0.2f, 1.0f)), rel_scale = up(bfs(c.heads * 16, 0.2f, 1.0f));
        Dev kf = up(f32s(static_cast<size_t>(n) * C, 1.0f)), vf = up(f32s(static_cast<size_t>(n) * C, 1.0f));
        Dev kw = up(bfs(4 * C, 0.5f)), vw = up(bfs(4 * C, 0.5f));
        Dev dk = up(f32s(static_cast<size_t>(n) * c.kv * 4, 0.2f)), dv = up(f32s(static_cast<size_t>(n) * c.kv * 4, 0.2f));
        Dev drpos = up(rpos), drseg = up(rseg), dsegs = up(segs), dcs = up(cs);
        Dev kst0 = up(f32s(static_cast<size_t>(slots) * 3 * C, 1.0f)), vst0 = up(f32s(static_cast<size_t>(slots) * 3 * C, 1.0f));
        const size_t elems = static_cast<size_t>(slots) * c.kv * ring * kDim;
        for (int k = 0; k < 3; ++k) {
            const Kind kind = static_cast<Kind>(k);
            const std::string tag = c.name + " " + kname[k];
            Cache cache0 = makeCache(kind, elems);
            auto copyCache = [&](const Cache& s) {
                Cache d;
                d.k = clone(s.k);
                d.v = clone(s.v);
                if (kind != BF16) {
                    d.ks = clone(s.ks);
                    d.vs = clone(s.vs);
                }
                return d;
            };
            Cache cache1 = copyCache(cache0), cache2 = copyCache(cache0);
            Dev kst1 = clone(kst0), vst1 = clone(vst0), kst2 = clone(kst0), vst2 = clone(vst0);
            const size_t hb = static_cast<size_t>(n) * C * 4;
            Dev kh0 = filled(hb, 0xa5), vh0 = filled(hb, 0xa5), kh1 = filled(hb, 0xa5), vh1 = filled(hb, 0xa5);
            const size_t qb = static_cast<size_t>(n) * c.heads * kDim * 2, rb = static_cast<size_t>(n) * c.heads * 16 * 2;
            Dev qo0 = filled(qb, 0x33), ro0 = filled(rb, 0x33), qo1 = filled(qb, 0x33), ro1 = filled(rb, 0x33);
            Dev qo2 = filled(qb, 0x33), ro2 = filled(rb, 0x33);
            Dev kraw = filled(static_cast<size_t>(n) * C * 2, 0), vraw = filled(static_cast<size_t>(n) * C * 2, 0);
            int heads = c.heads, kvh = c.kv, ringi = ring, global = c.global ? 1 : 0;
            float a_qk = qk_clip, a_rel = rel_clip, a_fl = floor_pos, a_al = alpha, a_eps = eps;
            // base: the two convs, then prep
            for (int side = 0; side < 2; ++side) {
                ConvArgs a{};
                a.x = reinterpret_cast<const void*>(side ? vf.p : kf.p);
                a.state = side ? P<float>(vst0) : P<float>(kst0);
                a.w = side ? P<uint16_t>(vw) : P<uint16_t>(kw);
                a.dyn = c.global ? (side ? P<float>(dv) : P<float>(dk)) : nullptr;
                a.out = side ? P<uint16_t>(vraw) : P<uint16_t>(kraw);
                a.segs = P<int>(dcs);
                a.hist = c.hist ? (side ? P<float>(vh0) : P<float>(kh0)) : nullptr;
                a.state_stride = 3LL * C;
                a.parts = 1;
                a.heads = c.kv;
                a.C = C;
                a.rows = n;
                a.mode = 0;
                run(base_ops.fn("tf_ink2_conv"), (C + 127) / 128, ns, (n + 31) / 32, 128, 0, {&a});
            }
            auto prepArgs = [&](Dev& kin, Dev& vin, Dev& qo, Dev& ro, Cache& cc) {
                std::vector<void*> a = {&q_raw.p, &kin.p, &vin.p, &rel_raw.p, &q_scale.p, &rel_scale.p, &drpos.p, &drseg.p,
                                        &dsegs.p, &qo.p, &ro.p, &cc.k.p, &cc.v.p, &heads, &kvh, &ringi, &global,
                                        &a_qk, &a_rel, &a_fl, &a_al, &a_eps};
                if (kind != BF16) {
                    a.push_back(&cc.ks.p);
                    a.push_back(&cc.vs.p);
                }
                return a;
            };
            const std::string pn = "tf_ink2_prep" + std::string(suffix[k]);
            run(base.fn(pn.c_str()), n, c.heads + 2 * c.kv, 1, 32, 0, prepArgs(kraw, vraw, qo0, ro0, cache0));
            // new: the fused launch
            ConvPrep cp{};
            cp.segs = P<int>(dcs);
            cp.n_streams = ns;
            cp.state_stride = 3LL * C;
            cp.k_state = P<float>(kst1);
            cp.v_state = P<float>(vst1);
            cp.k_w = P<uint16_t>(kw);
            cp.v_w = P<uint16_t>(vw);
            cp.k_dyn = c.global ? P<float>(dk) : nullptr;
            cp.v_dyn = c.global ? P<float>(dv) : nullptr;
            cp.k_hist = c.hist ? P<float>(kh1) : nullptr;
            cp.v_hist = c.hist ? P<float>(vh1) : nullptr;
            auto fa = prepArgs(kf, vf, qo1, ro1, cache1);
            fa.push_back(&cp);
            const std::string fn = "tf_ink2_prep_conv" + std::string(suffix[k]);
            run(neu.fn(fn.c_str()), std::max(n, ns), c.heads + 2 * c.kv, 1, 32, 0, fa);
            // new tf_ink2_prep (refactored source) on base's conv outputs
            run(neu.fn(pn.c_str()), n, c.heads + 2 * c.kv, 1, 32, 0, prepArgs(kraw, vraw, qo2, ro2, cache2));
            devsync();
            same("prep_conv q", tag, qo0, qo1);
            same("prep_conv rel", tag, ro0, ro1);
            same("prep_conv K cache", tag, cache0.k, cache1.k);
            same("prep_conv V cache", tag, cache0.v, cache1.v);
            if (kind != BF16) {
                same("prep_conv K scales", tag, cache0.ks, cache1.ks);
                same("prep_conv V scales", tag, cache0.vs, cache1.vs);
            }
            same("prep_conv K conv state", tag, kst0, kst1);
            same("prep_conv V conv state", tag, vst0, vst1);
            if (c.hist) {
                same("prep_conv K hist", tag, kh0, kh1);
                same("prep_conv V hist", tag, vh0, vh1);
            }
            same("prep (new source) q", tag, qo0, qo2);
            same("prep (new source) rel", tag, ro0, ro2);
            same("prep (new source) K cache", tag, cache0.k, cache2.k);
            same("prep (new source) V cache", tag, cache0.v, cache2.v);
            if (kind != BF16) {
                same("prep (new source) K scales", tag, cache0.ks, cache2.ks);
                same("prep (new source) V scales", tag, cache0.vs, cache2.vs);
            }
            // restore the states for the next kind (base's ran in place)
            CK(cuMemcpyDtoD(kst0.p, kst2.p, kst0.n));
            CK(cuMemcpyDtoD(vst0.p, vst2.p, vst0.n));
        }
    }
}

// ---------------------------------------------------------------- speed
static float timeIt(const std::function<void()>& f, int iters) {
    CUevent a, b;
    CK(cuEventCreate(&a, 0));
    CK(cuEventCreate(&b, 0));
    for (int i = 0; i < 5; ++i) f();
    CK(cuEventRecord(a, nullptr));
    for (int i = 0; i < iters; ++i) f();
    CK(cuEventRecord(b, nullptr));
    CK(cuEventSynchronize(b));
    float ms;
    CK(cuEventElapsedTime(&ms, a, b));
    cuEventDestroy(a);
    cuEventDestroy(b);
    return ms * 1000.0f / iters;
}

static void benchPrompt(const Mod& base, const Mod& neu) {
    // a 4,096-row sliding prompt pass on int4 caches (tf_ink2_attn_db4's grid 384 x 4 x 6, as in the prefill trace)
    printf("prompt speed (us a launch; median of 5 interleaved runs of 20): base tf_ink2_attn_db4 vs NEW's\n");
    for (int p0 : {0, 4096}) {
        AttnCase c{"TP2 sliding prompt 4096", 24, 4, {4096}, {p0}, false, ringFor(1024, 4096)};
        AttnSetup s = setupAttn(c);
        const size_t po_b = s.part_floats * kDim * 4, ml_b = s.part_floats * 8;
        Dev po = filled(po_b, 0), ml = filled(ml_b, 0);
        CUfunction f0 = base.fn("tf_ink2_attn_db4"), f1 = neu.fn("tf_ink2_attn_db4");
        std::vector<float> t0, t1;
        for (int r = 0; r < 5; ++r) {
            t0.push_back(timeIt([&] { attnLaunch(f0, s, INT4, false, 0, po, ml); }, 20));
            t1.push_back(timeIt([&] { attnLaunch(f1, s, INT4, false, 0, po, ml); }, 20));
        }
        std::sort(t0.begin(), t0.end());
        std::sort(t1.begin(), t1.end());
        printf("  p0 %5d: base %9.1f  new %9.1f  (%+.1f%%)\n", p0, t0[2], t1[2], 100.0f * (t1[2] - t0[2]) / t0[2]);
    }
}

// Panel V5 S3's bound: a 4,096-row sliding prompt pass on an int4 cache (tf_ink2_attn_db4) against the same pass on
// a bf16 cache (tf_ink2_attn_db, the K/V a once-a-pass expansion would leave), NEW's kernels, the same shapes.
static void kvBound(const Mod& neu) {
    printf("S3 bound (us a launch; median of 5 interleaved runs of 20): int4 cache vs bf16 cache, sliding prompt 4096\n");
    for (int p0 : {0, 4096}) {
        AttnCase c{"TP2 sliding prompt 4096", 24, 4, {4096}, {p0}, false, ringFor(1024, 4096)};
        AttnSetup s = setupAttn(c);
        const size_t po_b = s.part_floats * kDim * 4, ml_b = s.part_floats * 8;
        Dev po = filled(po_b, 0), ml = filled(ml_b, 0);
        CUfunction f4 = neu.fn("tf_ink2_attn_db4"), f16 = neu.fn("tf_ink2_attn_db", kDbShared), f16s = neu.fn("tf_ink2_attn");
        std::vector<float> t0, t1, t2;
        for (int r = 0; r < 5; ++r) {
            t0.push_back(timeIt([&] { attnLaunch(f4, s, INT4, false, 0, po, ml); }, 20));
            t1.push_back(timeIt([&] { attnLaunch(f16, s, BF16, false, kDbShared, po, ml); }, 20));
            t2.push_back(timeIt([&] { attnLaunch(f16s, s, BF16, false, 0, po, ml); }, 20));
        }
        std::sort(t0.begin(), t0.end()); std::sort(t1.begin(), t1.end()); std::sort(t2.begin(), t2.end());
        printf("  p0 %5d: int4 db4 %9.1f  bf16 db %9.1f (%+.1f%%)  bf16 sync %9.1f (%+.1f%%)\n", p0, t0[2], t1[2],
               100.0f * (t1[2] - t0[2]) / t0[2], t2[2], 100.0f * (t2[2] - t0[2]) / t0[2]);
    }
}

// TF_INKLING2_REL_FUSED: NEW's tf_ink2_rel_table + tf_ink2_attn_db4 against NEW's tf_ink2_attn_db4r (biases made in
// the tile from rel and rel_logits_proj): partials byte for byte on sliding prompt shapes (early rows, a second pass,
// a wrapped ring, two streams), then the time of each side at 4,096 rows.
static void relTests(const Mod& neu) {
    printf("fused rel bias (sliding int4 prompt calls): rel_table + attn_db4 vs attn_db4r\n");
    std::vector<AttnCase> cases = {
        {"prompt 4096 @0", 24, 4, {4096}, {0}, false, ringFor(1024, 4096)},
        {"prompt 4096 @4096", 24, 4, {4096}, {4096}, false, ringFor(1024, 4096)},
        {"prompt 4096 @70000 (ring wrap)", 24, 4, {4096}, {70000}, false, ringFor(1024, 4096)},
        {"prompt 746 @8192", 24, 4, {746}, {8192}, false, ringFor(1024, 746)},
        {"prompt 33 @1000", 24, 4, {33}, {1000}, false, ringFor(1024, 33)},
        {"two streams 300+500", 24, 4, {300, 500}, {0, 2000}, false, ringFor(1024, 500)},
        {"TP1 prompt 1024 @1023", 48, 8, {1024}, {1023}, false, ringFor(1024, 1024)},
    };
    CUfunction rt = neu.fn("tf_ink2_rel_table"), f0 = neu.fn("tf_ink2_attn_db4"), f1 = neu.fn(getenv("REL_F1") ? getenv("REL_F1") : "tf_ink2_attn_db4r");  // REL_F1: another fused kernel (tf_ink2_attn_db4r_l)
    const bool zero = getenv("REL_ZERO") != nullptr;  // debugging: zero biases on both sides
    Dev proj = up(bfs(16 * kExtent, zero ? 0.0f : 0.5f));
    for (auto& c : cases) {
        AttnSetup s = setupAttn(c);
        Dev rel = up(bfs(static_cast<size_t>(s.n) * s.heads * 16, zero ? 0.0f : 1.0f));
        run(rt, s.n * s.heads, 1, 1, 256, 0, {&rel.p, &proj.p, &s.tab.p});  // tab from rel, as the engine makes it
        const size_t po_b = s.part_floats * kDim * 4, ml_b = s.part_floats * 8;
        Dev po0 = filled(po_b, 0x7f), ml0 = filled(ml_b, 0x7f), po1 = filled(po_b, 0x3c), ml1 = filled(ml_b, 0x3c);
        attnLaunch(f0, s, INT4, false, 0, po0, ml0);
        Cache& kc = s.caches[INT4];
        const float scale = 1.0f / sqrtf(128.0f);
        int heads = s.heads, kv = s.kv, ring = s.ring, window = s.window, chunk = s.chunk, c0 = 0, chunks = s.slots_rh, split = 0;
        float sc = scale;
        auto launch1 = [&] {
            run(f1, s.n_tiles, s.kv, s.zs, 128, 0, {&s.q.p, &kc.k.p, &kc.v.p, &s.tab.p, &s.segs.p, &s.tiles.p, &po1.p, &ml1.p, &heads, &kv,
                                                     &ring, &window, &chunk, &c0, &chunks, &sc, &split, &kc.ks.p, &kc.vs.p, &rel.p, &proj.p});
        };
        // NaN-free unwritten slots differ by poison: compare only after both write the same slots, so poison alike
        CK(cuMemsetD8(po1.p, 0x7f, po_b));
        CK(cuMemsetD8(ml1.p, 0x7f, ml_b));
        if (getenv("REL_SELF")) attnLaunch(f0, s, INT4, false, 0, po1, ml1);  // debugging: the base against itself
        else launch1();
        devsync();
        if (getenv("REL_DUMP")) {
            Dev po2 = filled(po_b, 0x7f), ml2 = filled(ml_b, 0x7f);
            attnLaunch(neu.fn("tf_ink2_attn4"), s, INT4, false, 0, po2, ml2);  // the synchronous-load kernel
            devsync();
            auto a = ml0.get(), b = ml1.get(), sy = ml2.get();
            printf("    ml[0] attn4 %g\n", reinterpret_cast<const float*>(sy.data())[0]);
            const float* fa = reinterpret_cast<const float*>(a.data());
            const float* fb = reinterpret_cast<const float*>(b.data());
            for (int i = 0; i < 8; ++i) printf("    ml[%d] base %g new %g\n", i, fa[i], fb[i]);
        }
        same("partials o", c.name, po0, po1);
        same("partials m, l", c.name, ml0, ml1);
        if (c.rows.size() == 1 && c.rows[0] == 4096) {
            std::vector<float> t0, t1;
            for (int r = 0; r < 5; ++r) {
                t0.push_back(timeIt([&] { run(rt, s.n * s.heads, 1, 1, 256, 0, {&rel.p, &proj.p, &s.tab.p}); attnLaunch(f0, s, INT4, false, 0, po0, ml0); }, 20));
                t1.push_back(timeIt([&] { launch1(); }, 20));
            }
            std::sort(t0.begin(), t0.end());
            std::sort(t1.begin(), t1.end());
            printf("  %-32s rel_table + attn_db4 %8.1f us, attn_db4r %8.1f us (%.2fx)\n", c.name.c_str(), t0[2], t1[2], t0[2] / t1[2]);
        }
    }
}

// tf_ink2_attn_db4 against tf_ink2_attn4 (the synchronous loads; the same tiles and sums) on sliding prompt shapes.
static void dbPromptTests(const Mod& neu) {
    printf("sliding prompt shapes: attn_db4 vs attn4, attn_db8 vs attn8\n");
    std::vector<AttnCase> cases = {
        {"prompt 4096 @0", 24, 4, {4096}, {0}, false, ringFor(1024, 4096)},
        {"prompt 4096 @4096", 24, 4, {4096}, {4096}, false, ringFor(1024, 4096)},
        {"prompt 746 @8192", 24, 4, {746}, {8192}, false, ringFor(1024, 746)},
        {"prompt 64 @0", 24, 4, {64}, {0}, false, ringFor(1024, 64)},
        {"decode-like 2x8", 24, 4, {8, 8}, {70001, 300}, false, ringFor(1024, 16)},
    };
    const char* only = getenv("DB_CASE");  // a case name prefix: one shape (compute-sanitizer runs)
    for (auto& c : cases) {
        if (only && c.name.rfind(only, 0) != 0) continue;
        AttnSetup s = setupAttn(c);
        const size_t po_b = s.part_floats * kDim * 4, ml_b = s.part_floats * 8;
        for (Kind kind : {INT4, FP8}) {
            const std::string a = kind == INT4 ? "tf_ink2_attn4" : "tf_ink2_attn8", b = kind == INT4 ? "tf_ink2_attn_db4" : "tf_ink2_attn_db8";
            Dev po0 = filled(po_b, 0x7f), ml0 = filled(ml_b, 0x7f), po1 = filled(po_b, 0x7f), ml1 = filled(ml_b, 0x7f);
            attnLaunch(neu.fn(a.c_str()), s, kind, false, 0, po0, ml0);
            attnLaunch(neu.fn(b.c_str()), s, kind, false, 0, po1, ml1);
            devsync();
            const std::string tag = c.name + " " + kname[kind];
            if (getenv("DB_MAP")) {  // which (row, head, slot) partials differ: m, l pairs
                auto x = ml0.get(), y = ml1.get();
                const float* fx = reinterpret_cast<const float*>(x.data());
                const float* fy = reinterpret_cast<const float*>(y.data());
                const int slots = s.slots_rh;
                int shown = 0;
                std::vector<int> by_slot(slots, 0), by_head(s.heads, 0), by_row(s.n, 0);
                for (size_t i = 0; i < x.size() / 8; ++i)
                    if (fx[2 * i] != fy[2 * i] || fx[2 * i + 1] != fy[2 * i + 1]) {
                        const int sl = i % slots, rh = static_cast<int>(i / slots), row = rh / s.heads, h = rh % s.heads;
                        ++by_slot[sl]; ++by_head[h]; ++by_row[row];
                        if (shown++ < 12) printf("    diff row %d head %d slot %d: m %g/%g l %g/%g\n", row, h, sl, fx[2 * i], fy[2 * i], fx[2 * i + 1], fy[2 * i + 1]);
                    }
                printf("    by slot:"); for (int v : by_slot) printf(" %d", v); printf("\n    by head:");
                for (int v : by_head) printf(" %d", v); printf("\n    rows with a diff: ");
                int nr = 0; for (int r = 0; r < s.n; ++r) if (by_row[r]) { if (nr++ < 40) printf("%d ", r); } printf("(%d)\n", nr);
            }
            same("partials o", tag, po0, po1);
            same("partials m, l", tag, ml0, ml1);
        }
    }
}

static void bench(const Mod& base, const Mod& neu, bool only_sliding) {
    printf("speed (us a launch, GB10; median of 5 interleaved runs of 200)\n");
    std::vector<AttnCase> cases = {
        {"TP2 sliding 1x1", 24, 4, {1}, {60000}, false, ringFor(1024, 1)},
        {"TP2 sliding 2x1", 24, 4, {1, 1}, {60000, 90000}, false, ringFor(1024, 2)},
        {"TP2 sliding 2x2", 24, 4, {2, 2}, {60000, 90000}, false, ringFor(1024, 4)},
        {"TP2 sliding 2x4", 24, 4, {4, 4}, {60000, 90000}, false, ringFor(1024, 8)},
        {"TP2 sliding 2x8", 24, 4, {8, 8}, {60000, 90000}, false, ringFor(1024, 16)},
        {"TP2 sliding 2x16", 24, 4, {16, 16}, {60000, 90000}, false, ringFor(1024, 32)},
        {"TP2 global 2x1 @32K", 24, 4, {1, 1}, {32000, 32700}, true, 32768},
        {"TP2 global 2x8 @32K", 24, 4, {8, 8}, {32000, 32700}, true, 32768},
        {"TP2 global 2x1 @128K", 24, 4, {1, 1}, {130000, 131000}, true, 131072},
        {"TP2 global 2x8 @128K", 24, 4, {8, 8}, {130000, 131000}, true, 131072},
    };
    for (auto& c : cases) {
        if (only_sliding && c.global) continue;
        AttnSetup s = setupAttn(c);
        for (int k = 0; k < 3; ++k) {
            const Kind kind = static_cast<Kind>(k);
            const size_t po_b = s.part_floats * kDim * 4, ml_b = s.part_floats * 8;
            Dev po = filled(po_b, 0), ml = filled(ml_b, 0);
            CUfunction f0 = base.fn(("tf_ink2_attn" + std::string(suffix[k])).c_str());
            const unsigned sh = kind == BF16 ? kDbShared : 0;
            CUfunction f1 = neu.fn(("tf_ink2_attn_db" + std::string(suffix[k])).c_str(), sh);
            std::vector<float> t0, t1;
            for (int r = 0; r < 5; ++r) {
                t0.push_back(timeIt([&] { attnLaunch(f0, s, kind, false, 0, po, ml); }, 200));
                t1.push_back(timeIt([&] { attnLaunch(f1, s, kind, false, sh, po, ml); }, 200));
            }
            std::sort(t0.begin(), t0.end());
            std::sort(t1.begin(), t1.end());
            printf("  %-24s %-5s base %8.2f  prefetch %8.2f  (%+.1f%%)\n", c.name.c_str(), kname[k], t0[2], t1[2],
                   100.0f * (t1[2] - t0[2]) / t0[2]);
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s BASE_DIR NEW_DIR [bench|bench-sliding]\n", argv[0]);
        return 2;
    }
    // the runtime makes the primary context and the driver API works in it;
    // with unified memory nearly full (a live server beside it), context creation fails now and then: retry
    bool up_ = false;
    for (int t = 0; t < 60 && !up_; ++t) {
        up_ = cudaFree(nullptr) == cudaSuccess;
        if (!up_) {
            cudaGetLastError();
            usleep(500000);
        }
    }
    if (!up_) {
        fprintf(stderr, "no CUDA context after 60 tries\n");
        return 2;
    }
    const std::string b = argv[1], n = argv[2];
    {
        Mod base_ops(b + "/inkling2_ops.fatbin"), new_ops(n + "/inkling2_ops.fatbin");
        Mod base_attn(b + "/inkling2_attn.fatbin"), new_attn(n + "/inkling2_attn.fatbin");
        const std::string mode = argc > 3 ? argv[3] : "";
        if (mode == "bench-prompt") { benchPrompt(base_attn, new_attn); return 0; }
        if (mode == "kv-bound") { kvBound(new_attn); return 0; }
        if (mode == "db-prompt") {
            dbPromptTests(new_attn);
            printf("%d checks byte-equal, %d differ\n", g_pass, g_fail);
            return g_fail ? 1 : 0;
        }
        if (mode == "rel") {
            relTests(new_attn);
            printf("%d checks byte-equal, %d differ\n", g_pass, g_fail);
            return g_fail ? 1 : 0;
        }
        if (mode != "bench-sliding") {
            routerTests(base_ops, new_ops);
            attnTests(base_attn, new_attn);
            prepTests(base_ops, base_attn, new_attn);
        }
        if (mode == "bench" || mode == "bench-sliding") bench(base_attn, new_attn, mode == "bench-sliding");
    }
    printf("\n%d checks identical, %d differ\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
