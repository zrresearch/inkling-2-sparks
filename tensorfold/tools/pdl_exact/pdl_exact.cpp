// Patch 0014 (TF_INKLING2_PDL) bit-exactness check, standalone: every kernel the decode graphs launch dependent, on
// the same random inputs, four ways, every output buffer compared byte for byte:
//
//   base    the 7c9dc8c kernel (BASE fatbins), a plain launch
//   plain   the patched kernel (NEW fatbins), a plain launch                    (TF_INKLING2_PDL=0)
//   pdl     the patched kernel launched dependent (cuLaunchKernelEx, programmatic stream serialization) right after
//           late_copy, which lets it launch at once, spins, and only then writes every one of its inputs (until
//           then they hold garbage)                                             (TF_INKLING2_PDL=1, eager)
//   graph   the same two launches captured into a CUDA graph and replayed      (TF_INKLING2_PDL=1, decode graphs)
//
// plus a two-kernel dependent chain (q8dot then rowdot on its output) and the control: early_read, which loads its
// input before griddepcontrol.wait on purpose, must differ (else the dependent launch did not overlap the producer
// and the pdl/graph checks would prove nothing).
//
// usage: pdl_exact BASE_DIR NEW_DIR LATE_CUBIN   (dirs with inkling2_ops, inkling2_attn and exl3_experts fatbins;
//        run.sh BASE_TREE NEW_TREE builds them with the engine's nvcc flags)
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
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
static std::map<std::string, int> g_kernel_checks;

struct Mod {
    CUmodule m{};
    explicit Mod(const std::string& path) { CK(cuModuleLoad(&m, path.c_str())); }
    CUfunction fn(const std::string& name, unsigned shared = 0) const {
        CUfunction f;
        CK(cuModuleGetFunction(&f, m, name.c_str()));
        if (shared > 48 * 1024) CK(cuFuncSetAttribute(f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, shared));
        return f;
    }
};

struct Dev {
    CUdeviceptr p = 0;
    size_t n = 0;
    explicit Dev(size_t bytes) : n(bytes) { CK(cuMemAlloc(&p, bytes < 256 ? 256 : bytes)); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    ~Dev() {
        if (p) cuMemFree(p);
    }
    std::vector<uint8_t> get() const {
        std::vector<uint8_t> v(n);
        CK(cuMemcpyDtoH(v.data(), p, n));
        return v;
    }
};
using DevP = std::shared_ptr<Dev>;

using Bytes = std::vector<uint8_t>;
template <class T>
static Bytes raw(const std::vector<T>& v) {
    Bytes b(v.size() * sizeof(T));
    memcpy(b.data(), v.data(), b.size());
    return b;
}
static DevP upload(const Bytes& b) {
    auto d = std::make_shared<Dev>(b.size());
    CK(cuMemcpyHtoD(d->p, b.data(), b.size()));
    return d;
}
template <class T>
static DevP upload(const std::vector<T>& v) {
    return upload(raw(v));
}

// ---------------------------------------------------------------- random inputs
static std::mt19937_64 rng(0x14u);
static uint16_t tobf(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7fffffff) > 0x7f800000) return 0x7fc0;
    u += 0x7fff + ((u >> 16) & 1);
    return static_cast<uint16_t>(u >> 16);
}
static uint16_t tohalf(float f) {  // positive normal range only
    uint32_t u;
    memcpy(&u, &f, 4);
    const int e = static_cast<int>((u >> 23) & 0xff) - 127 + 15;
    return static_cast<uint16_t>((e << 10) | ((u >> 13) & 0x3ff));
}
static float gauss(float s) { return std::normal_distribution<float>(0.0f, s)(rng); }
static float unif(float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); }
static std::vector<uint16_t> bfs(size_t n, float s, float mean = 0.0f) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = tobf(mean + gauss(s));
    return v;
}
static std::vector<uint16_t> halves(size_t n, float s) {  // fp16 inputs of the experts (|x| well inside range)
    std::vector<uint16_t> v(n);
    for (auto& x : v) {
        const float g = gauss(s);
        uint16_t h = tohalf(std::max(fabsf(g), 1e-3f));
        x = g < 0 ? static_cast<uint16_t>(h | 0x8000) : h;
    }
    return v;
}
static std::vector<float> f32s(size_t n, float s) {
    std::vector<float> v(n);
    for (auto& x : v) x = gauss(s);
    return v;
}
static std::vector<float> unifs(size_t n, float a, float b) {
    std::vector<float> v(n);
    for (auto& x : v) x = unif(a, b);
    return v;
}
static Bytes randBytes(size_t n) {
    Bytes v(n);
    for (auto& x : v) x = static_cast<uint8_t>(rng());
    return v;
}

// ---------------------------------------------------------------- a case
// Buffers a launch reads or writes that another grid writes in the decode graph (inputs: `dyn`, outputs: `out`,
// both: `inout`); weights and tables loaded once live in the case (`statics`).
enum Role { DYN, OUT, INOUT };
struct Buf {
    Bytes init;       // dyn and inout: the input; out: unused (filled with 0xa5)
    Role role;
    uint8_t garbage;  // what a dyn or inout buffer holds until late_copy writes it (0xff: NaN floats; 0: indices)
    size_t bytes() const { return init.size(); }
};

struct Pack {  // kernel parameters at stable addresses
    alignas(16) uint8_t store[4096];
    size_t used = 0;
    std::vector<void*> ptrs;
    template <class T>
    void add(const T& v) {
        used = (used + alignof(T) - 1) / alignof(T) * alignof(T);
        memcpy(store + used, &v, sizeof(T));
        ptrs.push_back(store + used);
        used += sizeof(T);
    }
};
using Args = std::function<void(const std::vector<CUdeviceptr>&, Pack&)>;

struct Case {
    std::string unit, fn, tag;
    unsigned g[3], block, shared = 0;
    std::vector<Buf> bufs;
    std::vector<DevP> statics;
    Args args;
};

static Buf dyn(const Bytes& b, uint8_t garbage = 0xff) { return {b, DYN, garbage}; }
static Buf inout(const Bytes& b, uint8_t garbage = 0xff) { return {b, INOUT, garbage}; }
static Buf out(size_t n) { return {Bytes(n), OUT, 0}; }

// One run's buffers: dyn/inout at their inputs (or garbage, `late`), outputs at 0xa5; `src`: the pristine inputs.
struct RunBufs {
    std::vector<DevP> d, src;
    std::vector<CUdeviceptr> ptrs() const {
        std::vector<CUdeviceptr> v;
        for (auto& x : d) v.push_back(x->p);
        return v;
    }
};
static RunBufs alloc(const Case& c, bool late) {
    RunBufs r;
    for (auto& b : c.bufs) {
        auto d = std::make_shared<Dev>(b.bytes());
        if (b.role == OUT) {
            CK(cuMemsetD8(d->p, 0xa5, b.bytes()));
            r.src.push_back(nullptr);
        } else if (late) {
            CK(cuMemsetD8(d->p, b.garbage, b.bytes()));
            r.src.push_back(upload(b.init));
        } else {
            CK(cuMemcpyHtoD(d->p, b.init.data(), b.bytes()));
            r.src.push_back(nullptr);
        }
        r.d.push_back(d);
    }
    return r;
}

// late.cu's Copies
struct Copy {
    CUdeviceptr dst, src;
    unsigned long long bytes;
};
constexpr int kCopies = 32;
struct Copies {
    Copy c[kCopies];
    int n, pad;
    unsigned long long spin_ns;
};

static CUfunction g_late, g_early;
static const unsigned long long kSpin = 300000;  // ns late_copy holds every input back

static void lateLaunch(const RunBufs& r, CUstream s) {
    Copies a{};
    for (size_t i = 0; i < r.d.size(); ++i)
        if (r.src[i]) {
            if (a.n == kCopies) {
                fprintf(stderr, "too many inputs\n");
                exit(2);
            }
            a.c[a.n++] = {r.d[i]->p, r.src[i]->p, r.d[i]->n};
        }
    a.spin_ns = kSpin;
    void* p[] = {&a};
    CK(cuLaunchKernel(g_late, 48, 1, 1, 256, 1, 1, 0, s, p, nullptr));
}

static void launch(CUfunction f, const Case& c, Pack& p, CUstream s, bool pdl) {
    CUlaunchConfig cfg{};
    cfg.gridDimX = c.g[0];
    cfg.gridDimY = c.g[1];
    cfg.gridDimZ = c.g[2];
    cfg.blockDimX = c.block;
    cfg.blockDimY = 1;
    cfg.blockDimZ = 1;
    cfg.sharedMemBytes = c.shared;
    cfg.hStream = s;
    CUlaunchAttribute at[1];
    at[0].id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
    at[0].value.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = pdl ? at : nullptr;
    cfg.numAttrs = pdl ? 1 : 0;
    CK(cuLaunchKernelEx(&cfg, f, p.ptrs.data(), nullptr));
}

static bool same(const std::string& what, const std::string& tag, const Dev& a, const Dev& b) {
    auto x = a.get(), y = b.get();
    size_t diff = 0, first = SIZE_MAX;
    for (size_t i = 0; i < x.size(); ++i)
        if (x[i] != y[i]) {
            ++diff;
            if (first == SIZE_MAX) first = i;
        }
    if (diff) {
        printf("  FAIL %-40s %-44s %zu of %zu bytes differ (first at %zu)\n", what.c_str(), tag.c_str(), diff, x.size(), first);
        ++g_fail;
        return false;
    }
    ++g_pass;
    return true;
}

static CUstream g_s;

// base, plain, pdl and graph for one case; every out and inout buffer compared with base's.
static void check(const Mod& base, const Mod& neu, const Case& c) {
    CUfunction fb = base.fn(c.fn, c.shared), fn = neu.fn(c.fn, c.shared);
    RunBufs rb = alloc(c, false), rp = alloc(c, false), rl = alloc(c, true), rg = alloc(c, true);
    auto pack = [&](const RunBufs& r) {
        auto p = std::make_unique<Pack>();
        c.args(r.ptrs(), *p);
        return p;
    };
    auto pb = pack(rb), pp = pack(rp), pl = pack(rl), pg = pack(rg);
    launch(fb, c, *pb, g_s, false);
    launch(fn, c, *pp, g_s, false);
    lateLaunch(rl, g_s);
    launch(fn, c, *pl, g_s, true);
    CK(cuStreamSynchronize(g_s));
    CUgraph graph;
    CUgraphExec exec;
    CK(cuStreamBeginCapture(g_s, CU_STREAM_CAPTURE_MODE_GLOBAL));
    lateLaunch(rg, g_s);
    launch(fn, c, *pg, g_s, true);
    CK(cuStreamEndCapture(g_s, &graph));
    CK(cuGraphInstantiate(&exec, graph, 0));
    CK(cuGraphLaunch(exec, g_s));
    CK(cuStreamSynchronize(g_s));
    cuGraphExecDestroy(exec);
    cuGraphDestroy(graph);
    const std::string tag = c.fn + " " + c.tag;
    for (size_t i = 0; i < c.bufs.size(); ++i) {
        if (c.bufs[i].role == DYN) continue;
        const std::string w = "buf " + std::to_string(i);
        same("plain = base, " + w, tag, *rb.d[i], *rp.d[i]);
        same("pdl after late inputs = base, " + w, tag, *rb.d[i], *rl.d[i]);
        same("graph (pdl) = base, " + w, tag, *rb.d[i], *rg.d[i]);
        g_kernel_checks[c.fn] += 3;
    }
}

// ---------------------------------------------------------------- ops: q8dot, rowdot, route, conv, mix
static const int q8_launches[][2] = {{1, 1}, {1, 2}, {2, 1}, {2, 2}, {4, 1}, {4, 2}, {8, 2}, {16, 2}};

static Case q8Case(int R, int NC, int rows, int J, int C, int out_bf16, int act) {
    Case c;
    c.unit = "ops";
    c.fn = "tf_ink2_q8dot_r" + std::to_string(R) + "_c" + std::to_string(NC);
    c.tag = "rows=" + std::to_string(rows) + " J=" + std::to_string(J) + " C=" + std::to_string(C) + (out_bf16 ? " bf16" : " f32") + (act ? " sigmoid" : "");
    c.g[0] = (J + 8 * NC - 1) / (8 * NC);
    c.g[1] = (rows + R - 1) / R;
    c.g[2] = 1;
    c.block = 256;
    auto W = std::make_shared<Dev>(static_cast<size_t>(J) * C);
    { auto b = randBytes(static_cast<size_t>(J) * C); for (auto& x : b) if (x == 0x80) x = 0x81; CK(cuMemcpyHtoD(W->p, b.data(), b.size())); }
    auto S = upload(unifs(static_cast<size_t>(J) * (C / 128), 0.001f, 0.02f));
    c.statics = {W, S};
    c.bufs = {dyn(raw(bfs(static_cast<size_t>(rows) * C, 1.0f))), out(static_cast<size_t>(rows) * J * (out_bf16 ? 2 : 4))};
    c.args = [=](const std::vector<CUdeviceptr>& d, Pack& p) {
        p.add(d[0]);
        p.add(W->p);
        p.add(S->p);
        p.add(d[1]);
        for (int v : {rows, J, C, out_bf16, act}) p.add(v);
    };
    return c;
}

static Case rowdotCase(int rows, int J, int C, int out_bf16, int act) {
    Case c;
    c.unit = "ops";
    const bool many = rows > 4 && rows <= 16 && J >= 1024;  // ops.zig rowdot: the R-row kernels
    c.fn = many ? (rows > 8 ? "tf_ink2_rowdot_r16" : "tf_ink2_rowdot_r8") : "tf_ink2_rowdot";
    c.tag = "rows=" + std::to_string(rows) + " J=" + std::to_string(J) + (out_bf16 ? " bf16" : " f32") + (act ? " sigmoid" : "");
    c.g[0] = many ? (J + 7) / 8 : rows;
    c.g[1] = many ? 1 : (J + 7) / 8;
    c.g[2] = 1;
    c.block = 256;
    auto W = upload(bfs(static_cast<size_t>(J) * C, 0.02f));
    c.statics = {W};
    c.bufs = {dyn(raw(bfs(static_cast<size_t>(rows) * C, 1.0f))), out(static_cast<size_t>(rows) * J * (out_bf16 ? 2 : 4))};
    c.args = [=](const std::vector<CUdeviceptr>& d, Pack& p) {
        p.add(d[0]);
        p.add(W->p);
        p.add(d[1]);
        if (many) p.add(rows);
        for (int v : {J, C, out_bf16, act}) p.add(v);
    };
    return c;
}

static Case routeCase(int rows) {
    const int E = 384, K = 8, C = 4608;
    Case c;
    c.unit = "ops";
    c.fn = "tf_ink2_route";
    c.tag = "rows=" + std::to_string(rows) + " E=384 K=8";
    c.g[0] = rows;
    c.g[1] = (E + 7) / 8;
    c.g[2] = 1;
    c.block = 256;
    auto W = upload(bfs(static_cast<size_t>(E) * C, 0.02f));
    auto bias = upload(f32s(E, 0.01f));
    c.statics = {W, bias};
    c.bufs = {dyn(raw(bfs(static_cast<size_t>(rows) * C, 1.0f))), out(rows * E * 4), out(rows * K * 4), out(rows * K * 4),
              inout(Bytes(rows * 4, 0), 0)};
    c.args = [=](const std::vector<CUdeviceptr>& d, Pack& p) {
        p.add(d[0]);
        p.add(W->p);
        p.add(d[1]);
        p.add(E);
        p.add(C);
        p.add(bias->p);
        p.add(d[2]);
        p.add(d[3]);
        p.add(K);
        p.add(8.0f);
        p.add(d[4]);
    };
    return c;
}

struct ConvArgs {  // ops.cu
    CUdeviceptr x, state, w, dyn, base, resid, out, segs, hist;
    long long part_stride, state_stride;
    int parts, x_bf16, round_in, heads, C, rows, mode;
};

// mode 0: a decode call's K or V conv (fp32 rows, dynamic taps on global layers); 1: the attention conv (two rank
// partials, rounded, onto the block's base); 2: the experts' conv (two partials onto the residual, bf16 out).
static Case convCase(int mode, std::vector<int> rows, bool global, bool hist) {
    const int ns = static_cast<int>(rows.size());
    int n = 0;
    for (int r : rows) n += r;
    const int C = mode == 0 ? 512 : 4608, heads = 4, parts = mode == 0 ? 1 : 2;
    Case c;
    c.unit = "ops";
    c.fn = "tf_ink2_conv";
    c.tag = "mode " + std::to_string(mode) + " streams=" + std::to_string(ns) + " rows=" + std::to_string(n) + (global ? " dyn" : "") + (hist ? " hist" : "");
    c.g[0] = (C + 127) / 128;
    c.g[1] = ns;
    c.g[2] = (n + 31) / 32;  // ops.zig: the call's rows in blocks of 32
    c.block = 128;
    std::vector<int> segs;
    for (int i = 0, r0 = 0; i < ns; ++i) {
        segs.insert(segs.end(), {r0, rows[i], ns - 1 - i, 0});
        r0 += rows[i];
    }
    auto w = upload(bfs(4 * static_cast<size_t>(C), 0.5f));
    c.statics = {w};
    const size_t xn = static_cast<size_t>(parts) * n * C;
    c.bufs = {
        dyn(raw(f32s(xn, 1.0f))),                                   // 0 x (parts)
        inout(raw(f32s(static_cast<size_t>(ns) * 3 * C, 1.0f))),    // 1 state
        dyn(raw(f32s(static_cast<size_t>(n) * heads * 4, 0.2f))),   // 2 dyn
        dyn(raw(bfs(static_cast<size_t>(n) * C, 1.0f))),            // 3 base
        mode == 2 ? inout(raw(f32s(static_cast<size_t>(n) * C, 1.0f))) : out(static_cast<size_t>(n) * C * 4),  // 4 resid
        out(static_cast<size_t>(n) * C * 2),                        // 5 out
        dyn(raw(segs), 0),                                          // 6 segs
        out(static_cast<size_t>(n) * C * 4),                        // 7 hist
    };
    c.args = [=](const std::vector<CUdeviceptr>& d, Pack& p) {
        ConvArgs a{};
        a.x = d[0];
        a.state = d[1];
        a.w = w->p;
        a.dyn = global ? d[2] : 0;
        a.base = mode == 1 ? d[3] : 0;
        a.resid = mode == 0 ? 0 : d[4];
        a.out = mode == 1 ? 0 : d[5];
        a.segs = d[6];
        a.hist = hist ? d[7] : 0;
        a.part_stride = static_cast<long long>(n) * C;
        a.state_stride = 3LL * C;
        a.parts = parts;
        a.x_bf16 = 0;
        a.round_in = mode == 0 ? 0 : 1;
        a.heads = heads;
        a.C = C;
        a.rows = n;
        a.mode = mode;
        p.add(a);
    };
    return c;
}

struct MixArgs {  // ops.cu
    CUdeviceptr blocks[8], partial, query, norm[3], out;
    int n_blocks, partial_bf16, nq, rows, C;
    float eps;
};

static Case mixCase(int rows, int nb, int nq, bool query, bool partial_bf16) {
    const int C = 4608;
    Case c;
    c.unit = "ops";
    c.fn = "tf_ink2_mix";
    c.tag = "rows=" + std::to_string(rows) + " blocks=" + std::to_string(nb) + " nq=" + std::to_string(nq) + (query ? "" : " no query") + (partial_bf16 ? " bf16" : " f32");
    c.g[0] = rows;
    c.g[1] = c.g[2] = 1;
    c.block = 512;
    auto q = upload(f32s(static_cast<size_t>(nq) * C, 1.0f));
    auto n0 = upload(bfs(C, 0.2f, 1.0f)), n1 = upload(bfs(C, 0.2f, 1.0f)), n2 = upload(bfs(C, 0.2f, 1.0f));
    c.statics = {q, n0, n1, n2};
    for (int j = 0; j < 8; ++j) c.bufs.push_back(dyn(raw(bfs(static_cast<size_t>(rows) * C, 1.0f))));
    c.bufs.push_back(partial_bf16 ? dyn(raw(bfs(static_cast<size_t>(rows) * C, 1.0f))) : dyn(raw(f32s(static_cast<size_t>(rows) * C, 1.0f))));
    c.bufs.push_back(out(static_cast<size_t>(nq) * rows * C * 2));
    c.args = [=](const std::vector<CUdeviceptr>& d, Pack& p) {
        MixArgs a{};
        for (int j = 0; j < 8; ++j) a.blocks[j] = j < nb ? d[j] : 0;
        a.partial = d[8];
        a.query = query ? q->p : 0;
        a.norm[0] = n0->p;
        a.norm[1] = n1->p;
        a.norm[2] = n2->p;
        a.out = d[9];
        a.n_blocks = nb;
        a.partial_bf16 = partial_bf16 ? 1 : 0;
        a.nq = nq;
        a.rows = rows;
        a.C = C;
        a.eps = 1e-6f;
        p.add(a);
    };
    return c;
}

// ---------------------------------------------------------------- attention: prep_conv, rel_table, attn, merge
constexpr int kDim = 128, kExtent = 1024, kSub = 1024;
struct Seg {
    int row0, n, p0, pad;
    long long off;
};
enum Kind { BF16 = 0, FP8 = 1, INT4 = 2 };
static const char* kname[3] = {"bf16", "fp8", "int4"};
static const char* suffix[3] = {"", "8", "4"};

// A cache of `elems` values of a kind: codes (k, v) and scales (ks, vs: fp8 fp32 a (head, slot), int4 fp16 a group).
struct CacheBytes {
    Bytes k, v, ks, vs;
};
static CacheBytes cacheBytes(Kind kind, size_t elems) {
    CacheBytes c;
    if (kind == BF16) {
        c.k = raw(bfs(elems, 1.0f));
        c.v = raw(bfs(elems, 1.0f));
    } else if (kind == FP8) {
        auto codes = [&] {
            auto b = randBytes(elems);
            for (auto& x : b)
                if ((x & 0x7f) == 0x7f) x &= 0xfe;  // no NaN codes
            return b;
        };
        c.k = codes();
        c.v = codes();
        c.ks = raw(unifs(elems / kDim, 0.001f, 0.05f));
        c.vs = raw(unifs(elems / kDim, 0.001f, 0.05f));
    } else {
        c.k = randBytes(elems / 2);
        c.v = randBytes(elems / 2);
        std::vector<uint16_t> s(elems / 32);
        for (auto& x : s) x = tohalf(unif(0.01f, 0.3f));
        c.ks = raw(s);
        for (auto& x : s) x = tohalf(unif(0.01f, 0.3f));
        c.vs = raw(s);
    }
    return c;
}

static int ringFor(int window, int rows) { return (window + rows - 1 + 63) / 64 * 64; }

struct ConvPrep {  // attention.cu
    CUdeviceptr segs;
    int n_streams, pad;
    long long state_stride;
    CUdeviceptr k_state, v_state, k_w, v_w, k_dyn, v_dyn, k_hist, v_hist;
};

static Case prepConvCase(Kind kind, int heads, int kv, std::vector<int> rows, std::vector<int> p0, bool global, bool hist) {
    const int ns = static_cast<int>(rows.size());
    int n = 0;
    for (int r : rows) n += r;
    const int C = kv * kDim;
    const int ring = global ? 32768 : ringFor(1024, n);
    Case c;
    c.unit = "attn";
    c.fn = "tf_ink2_prep_conv" + std::string(suffix[kind]);
    c.tag = std::string(global ? "global" : "sliding") + " streams=" + std::to_string(ns) + " rows=" + std::to_string(n) + " heads=" + std::to_string(heads) + (hist ? " hist" : "");
    c.g[0] = std::max(n, ns);
    c.g[1] = heads + 2 * kv;
    c.g[2] = 1;
    c.block = 32;
    std::vector<int> rpos(n), rseg(n), cs;
    std::vector<Seg> segs;
    for (int i = 0, r0 = 0; i < ns; ++i) {
        const int slot = ns - 1 - i;
        segs.push_back({r0, rows[i], p0[i], 0, static_cast<long long>(slot) * kv * ring * kDim});
        cs.insert(cs.end(), {r0, rows[i], slot, 0});
        for (int j = 0; j < rows[i]; ++j) {
            rpos[r0 + j] = p0[i] + j;
            rseg[r0 + j] = i;
        }
        r0 += rows[i];
    }
    auto q_scale = upload(bfs(heads * kDim, 0.2f, 1.0f)), rel_scale = upload(bfs(heads * 16, 0.2f, 1.0f));
    auto kw = upload(bfs(4 * C, 0.5f)), vw = upload(bfs(4 * C, 0.5f));
    c.statics = {q_scale, rel_scale, kw, vw};
    const size_t elems = static_cast<size_t>(ns) * kv * ring * kDim;
    CacheBytes cb = cacheBytes(kind, elems);
    c.bufs = {
        dyn(raw(bfs(static_cast<size_t>(n) * heads * kDim, 2.0f))),  // 0 q_raw
        dyn(raw(f32s(static_cast<size_t>(n) * C, 1.0f))),           // 1 K conv input
        dyn(raw(f32s(static_cast<size_t>(n) * C, 1.0f))),           // 2 V conv input
        dyn(raw(bfs(static_cast<size_t>(n) * heads * 16, 2.0f))),   // 3 rel_raw
        dyn(raw(rpos), 0),                                          // 4
        dyn(raw(rseg), 0),                                          // 5
        dyn(raw(segs), 0),                                          // 6
        out(static_cast<size_t>(n) * heads * kDim * 2),             // 7 q out
        out(static_cast<size_t>(n) * heads * 16 * 2),               // 8 rel out
        inout(cb.k),                                                // 9 K cache
        inout(cb.v),                                                // 10 V cache
        inout(kind == BF16 ? Bytes(256) : cb.ks),                   // 11 K scales
        inout(kind == BF16 ? Bytes(256) : cb.vs),                   // 12 V scales
        dyn(raw(cs), 0),                                            // 13 conv segments
        inout(raw(f32s(static_cast<size_t>(ns) * 3 * C, 1.0f))),    // 14 K conv state
        inout(raw(f32s(static_cast<size_t>(ns) * 3 * C, 1.0f))),    // 15 V conv state
        dyn(raw(f32s(static_cast<size_t>(n) * kv * 4, 0.2f))),      // 16 K dyn taps
        dyn(raw(f32s(static_cast<size_t>(n) * kv * 4, 0.2f))),      // 17 V dyn taps
        out(static_cast<size_t>(n) * C * 4),                        // 18 K hist
        out(static_cast<size_t>(n) * C * 4),                        // 19 V hist
    };
    c.args = [=](const std::vector<CUdeviceptr>& d, Pack& p) {
        for (int i : {0, 1, 2, 3}) p.add(d[i]);
        p.add(q_scale->p);
        p.add(rel_scale->p);
        for (int i : {4, 5, 6, 7, 8, 9, 10}) p.add(d[i]);
        p.add(heads);
        p.add(kv);
        p.add(ring);
        p.add(global ? 1 : 0);
        for (float v : {22.627416997969522f, 8.0f, 8192.0f, 0.1f, 1e-6f}) p.add(v);
        if (kind != BF16) {
            p.add(d[11]);
            p.add(d[12]);
        }
        ConvPrep cp{};
        cp.segs = d[13];
        cp.n_streams = ns;
        cp.state_stride = 3LL * C;
        cp.k_state = d[14];
        cp.v_state = d[15];
        cp.k_w = kw->p;
        cp.v_w = vw->p;
        cp.k_dyn = global ? d[16] : 0;
        cp.v_dyn = global ? d[17] : 0;
        cp.k_hist = hist ? d[18] : 0;
        cp.v_hist = hist ? d[19] : 0;
        p.add(cp);
    };
    return c;
}

static Case relTableCase(int rows, int heads) {
    Case c;
    c.unit = "attn";
    c.fn = "tf_ink2_rel_table";
    c.tag = "rows=" + std::to_string(rows) + " heads=" + std::to_string(heads);
    c.g[0] = rows * heads;
    c.g[1] = c.g[2] = 1;
    c.block = 256;
    auto proj = upload(bfs(16 * kExtent, 0.5f));
    c.statics = {proj};
    c.bufs = {dyn(raw(bfs(static_cast<size_t>(rows) * heads * 16, 1.0f))), out(static_cast<size_t>(rows) * heads * kExtent * 2)};
    c.args = [=](const std::vector<CUdeviceptr>& d, Pack& p) {
        p.add(d[0]);
        p.add(proj->p);
        p.add(d[1]);
    };
    return c;
}

constexpr unsigned kDbShared = 2 * 2 * 64 * (kDim + 8) * 2;

// tf_ink2_attn{,8,4} / tf_ink2_attn_db{,8,4}: sliding chunks, or a split global call's sub-chunks.
static Case attnCase(Kind kind, bool db, int heads, int kv, std::vector<int> rows, std::vector<int> p0, bool global) {
    const int group = heads / kv;
    int n = 0, last = 0;
    std::vector<Seg> segs;
    std::vector<int> tl;
    int total = 0;
    for (int r : rows) total += r;
    const int ring = global ? 36864 : ringFor(1024, total);
    for (size_t i = 0; i < rows.size(); ++i) {
        segs.push_back({n, rows[i], p0[i], 0, static_cast<long long>(i) * kv * ring * kDim});
        for (int m = 0; m < rows[i] * group; m += 64) tl.insert(tl.end(), {static_cast<int>(i), m});
        n += rows[i];
        last = std::max(last, p0[i] + rows[i] - 1);
    }
    const int n_tiles = static_cast<int>(tl.size() / 2);
    int window, chunk, stride, slots_rh, zs;
    if (global) {
        window = 0;
        chunk = 16384;
        stride = last / chunk + 1;
        slots_rh = stride * (chunk / kSub);
        zs = slots_rh;
    } else {
        window = 1024;
        chunk = 256;
        stride = (window - 1) / chunk + 2;
        slots_rh = stride;
        zs = (63 / group + window) / chunk + 2;
    }
    Case c;
    c.unit = "attn";
    c.fn = std::string(db ? "tf_ink2_attn_db" : "tf_ink2_attn") + suffix[kind];
    c.tag = std::string(global ? "global" : "sliding") + " streams=" + std::to_string(rows.size()) + " rows=" + std::to_string(n) + " " + kname[kind];
    c.g[0] = n_tiles;
    c.g[1] = kv;
    c.g[2] = zs;
    c.block = 128;
    c.shared = db && kind == BF16 ? kDbShared : 0;
    const size_t elems = rows.size() * static_cast<size_t>(kv) * ring * kDim;
    CacheBytes cb = cacheBytes(kind, elems);
    const size_t parts = static_cast<size_t>(n) * heads * slots_rh;
    c.bufs = {
        dyn(raw(bfs(static_cast<size_t>(n) * heads * kDim, 1.0f))),     // 0 q
        dyn(cb.k),                                                      // 1
        dyn(cb.v),                                                      // 2
        dyn(raw(bfs(static_cast<size_t>(n) * heads * kExtent, 1.0f))),  // 3 tab
        dyn(raw(segs), 0),                                              // 4
        dyn(raw(tl), 0),                                                // 5
        out(parts * kDim * 4),                                          // 6 part_o
        out(parts * 8),                                                 // 7 part_ml
        dyn(kind == BF16 ? Bytes(256) : cb.ks),                         // 8
        dyn(kind == BF16 ? Bytes(256) : cb.vs),                         // 9
    };
    const int split = global ? 1 : 0;
    c.args = [=](const std::vector<CUdeviceptr>& d, Pack& p) {
        for (int i = 0; i < 8; ++i) p.add(d[i]);
        for (int v : {heads, kv, ring, window, chunk, 0, slots_rh}) p.add(v);
        p.add(1.0f / sqrtf(128.0f));
        p.add(split);
        if (kind != BF16) {
            p.add(d[8]);
            p.add(d[9]);
        }
    };
    return c;
}

// tf_ink2_merge{,4}: a sliding call's chunks, or a split global call's sub-chunks folded per chunk.
static Case mergeCase(bool kv4, int heads, std::vector<int> pos, bool global) {
    const int rows = static_cast<int>(pos.size());
    int last = 0;
    for (int x : pos) last = std::max(last, x);
    const int window = global ? 0 : 1024, chunk = global ? 16384 : 256;
    const int subs = global ? chunk / kSub : 1;
    const int stride = global ? last / chunk + 1 : (window - 1) / chunk + 2;
    const int chunks = stride * subs;
    Case c;
    c.unit = "attn";
    c.fn = kv4 ? "tf_ink2_merge4" : "tf_ink2_merge";
    c.tag = std::string(global ? "global" : "sliding") + " rows=" + std::to_string(rows) + " heads=" + std::to_string(heads);
    c.g[0] = rows * heads;
    c.g[1] = c.g[2] = 1;
    c.block = kDim;
    const size_t parts = static_cast<size_t>(rows) * heads * chunks;
    std::vector<float> ml(parts * 2);
    for (size_t i = 0; i < parts; ++i) {
        ml[2 * i] = gauss(4.0f);
        ml[2 * i + 1] = unif(0.5f, 40.0f);
    }
    c.bufs = {
        dyn(raw(f32s(parts * kDim, 1.0f))),                            // 0 part_o
        dyn(raw(ml)),                                                  // 1 part_ml
        dyn(raw(bfs(static_cast<size_t>(rows) * heads, 1.0f))),        // 2 sink
        dyn(raw(bfs(static_cast<size_t>(rows) * heads * kDim, 1.0f))), // 3 gate
        dyn(raw(pos), 0),                                              // 4 rpos
        out(static_cast<size_t>(rows) * heads * kDim * 2),             // 5 out
    };
    c.args = [=](const std::vector<CUdeviceptr>& d, Pack& p) {
        for (int i = 0; i < 6; ++i) p.add(d[i]);
        for (int v : {heads, window, chunk, 0, chunks, subs}) p.add(v);
    };
    return c;
}

// ---------------------------------------------------------------- exl3: tf_exl3_grouped_dec_1
struct GroupedArgs {  // exl3_grouped.cuh
    CUdeviceptr x0, x1, tp0, tp1, k2_0, k2_1, uids, ucount, members, z;
    int k, n, p, sk, maxm, slots, nexp_max, mats, ns, standard, skip;
};

// One projection of `rows` rows x 8 slots on the item plan (standard mode, 16-member items, runWith's arguments):
// gate/up (k 4608 -> n 1152, sk 4, two matrices) or down (k 1152 -> n 4608, sk 1), every expert's tiles at `k2`.
static Case decCase(bool gateup, int rows, int k2) {
    const int E = 16, slots = 8, P = rows * slots, M = 16;
    const int k = gateup ? 4608 : 1152, n = gateup ? 1152 : 4608, sk = gateup ? 4 : 1, mats = gateup ? 2 : 1;
    Case c;
    c.unit = "exl3";
    c.fn = "tf_exl3_grouped_dec_1";
    c.tag = std::string(gateup ? "gate/up" : "down") + " rows=" + std::to_string(rows) + " k2=" + std::to_string(k2);
    // picks: each row's slots on distinct experts; items an expert's pairs in runs of 16
    std::vector<std::vector<int>> by(E);
    for (int r = 0; r < rows; ++r) {
        std::vector<int> e(E);
        for (int i = 0; i < E; ++i) e[i] = i;
        std::shuffle(e.begin(), e.end(), rng);
        for (int s = 0; s < slots; ++s) by[e[s]].push_back(r * slots + s);
    }
    std::vector<int> uids, members;
    for (int e = 0; e < E; ++e)
        for (size_t f = 0; f < by[e].size(); f += M) {
            const int cnt = static_cast<int>(std::min<size_t>(M, by[e].size() - f));
            uids.insert(uids.end(), {e, static_cast<int>(members.size()), cnt});
            for (int m = 0; m < cnt; ++m) members.push_back(by[e][f + m]);
        }
    const int items = static_cast<int>(uids.size() / 3);
    const int nx = std::min(P, E + 1) + P / M;  // grouped.maxItems(P, E + 1, 16)
    while (static_cast<int>(uids.size()) < 3 * nx) uids.insert(uids.end(), {E, 0, 0});
    members.resize(std::max<size_t>(members.size(), P), -1);
    const size_t words = static_cast<size_t>(k / 16) * (n / 16) * 4 * k2;  // an expert's tiles
    std::vector<DevP> mat;
    std::vector<long long> tp[2];
    for (int m = 0; m < 2; ++m) {
        auto t = std::make_shared<Dev>(words * 4 * E);
        auto b = randBytes(words * 4 * E);
        CK(cuMemcpyHtoD(t->p, b.data(), b.size()));
        mat.push_back(t);
        for (int e = 0; e < E; ++e) tp[m].push_back(static_cast<long long>(t->p + static_cast<size_t>(e) * words * 4));
    }
    auto tp0 = upload(tp[0]), tp1 = upload(gateup ? tp[1] : tp[0]);
    auto k2s = upload(std::vector<int>(E, k2));
    c.statics = {mat[0], mat[1], tp0, tp1, k2s};
    c.g[0] = nx;
    c.g[1] = n / 64;
    c.g[2] = mats * sk;
    c.block = 128;
    const Bytes x0 = raw(halves(static_cast<size_t>(P) * k, 0.5f));
    c.bufs = {
        dyn(x0),                                                         // 0 x0
        dyn(gateup ? raw(halves(static_cast<size_t>(P) * k, 0.5f)) : x0),  // 1 x1 (down: x0 again)
        dyn(raw(uids), 0),                                               // 2
        dyn(raw(std::vector<int>{items}), 0),                            // 3 ucount
        dyn(raw(members), 0),                                            // 4
        out(static_cast<size_t>(mats) * sk * P * n * 4),                 // 5 z
    };
    c.args = [=](const std::vector<CUdeviceptr>& d, Pack& p) {
        GroupedArgs a{};
        a.x0 = d[0];
        a.x1 = gateup ? d[1] : d[0];
        a.tp0 = tp0->p;
        a.tp1 = tp1->p;
        a.k2_0 = a.k2_1 = k2s->p;
        a.uids = d[2];
        a.ucount = d[3];
        a.members = d[4];
        a.z = d[5];
        a.k = k;
        a.n = n;
        a.p = P;
        a.sk = sk;
        a.maxm = M;
        a.slots = slots;
        a.nexp_max = nx;
        a.mats = mats;
        a.ns = 0;
        a.standard = 1;
        a.skip = E;
        p.add(a);
    };
    return c;
}

// ---------------------------------------------------------------- the chain and the control
// late x -> q8dot (dependent) -> rowdot on its rows (dependent): the second waits on a dependent grid's writes.
static void chainCheck(const Mod& neu) {
    const int rows = 2, J = 3072, C = 4608, J2 = 24;
    Case a = q8Case(1, 2, rows, J, C, 1, 0);
    Case b = rowdotCase(rows, J2, J, 1, 0);
    CUfunction fa = neu.fn(a.fn), fb = neu.fn(b.fn);
    for (int mode = 0; mode < 2; ++mode) {  // 0: plain reference, 1: late producer + two dependent launches
        RunBufs ra = alloc(a, mode == 1);
        Dev o2(static_cast<size_t>(rows) * J2 * 2);
        CK(cuMemsetD8(o2.p, 0xa5, o2.n));
        Pack pa, pb;
        a.args(ra.ptrs(), pa);
        b.args({ra.d[1]->p, o2.p}, pb);  // rowdot's x: q8dot's output
        if (mode == 1) lateLaunch(ra, g_s);
        launch(fa, a, pa, g_s, mode == 1);
        launch(fb, b, pb, g_s, mode == 1);
        CK(cuStreamSynchronize(g_s));
        static std::vector<Bytes> ref;
        if (mode == 0) {
            ref = {ra.d[1]->get(), o2.get()};
        } else {
            const bool ok = ra.d[1]->get() == ref[0] && o2.get() == ref[1];
            printf("  %s chain late x -> q8dot (pdl) -> rowdot (pdl): %s\n", ok ? "ok  " : "FAIL", ok ? "both outputs identical" : "outputs differ");
            ok ? ++g_pass : ++g_fail;
        }
    }
}

static bool controlDetects(const Mod& late) {
    const int n = 1 << 16;
    Case c;
    c.unit = "control";
    c.fn = "early_read";
    c.g[0] = n / 256;
    c.g[1] = c.g[2] = 1;
    c.block = 256;
    c.bufs = {dyn(raw(f32s(n, 1.0f))), out(n * 4)};
    c.args = [=](const std::vector<CUdeviceptr>& d, Pack& p) {
        p.add(d[0]);
        p.add(d[1]);
        p.add(n);
    };
    int early = 0;
    for (int t = 0; t < 3; ++t) {
        RunBufs r = alloc(c, true);
        Pack p;
        c.args(r.ptrs(), p);
        lateLaunch(r, g_s);
        launch(late.fn("early_read"), c, p, g_s, true);
        CK(cuStreamSynchronize(g_s));
        if (r.d[1]->get() != c.bufs[0].init) ++early;
    }
    printf("control: early_read (an __ldg before griddepcontrol.wait) read garbage in %d of 3 dependent launches\n", early);
    return early == 3;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s BASE_DIR NEW_DIR LATE_CUBIN\n", argv[0]);
        return 2;
    }
    bool up_ = false;  // the runtime makes the primary context; with memory nearly full it fails now and then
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
    CK(cuStreamCreate(&g_s, CU_STREAM_DEFAULT));
    const std::string b = argv[1], nw = argv[2];
    {
        Mod late(argv[3]);
        g_late = late.fn("late_copy");
        g_early = late.fn("early_read");
        std::map<std::string, std::unique_ptr<Mod>> base, neu;
        for (const char* u : {"ops", "attn", "exl3"}) {
            const std::string f = std::string(u) == "ops" ? "inkling2_ops" : std::string(u) == "attn" ? "inkling2_attn" : "exl3_experts";
            base[u] = std::make_unique<Mod>(b + "/" + f + ".fatbin");
            neu[u] = std::make_unique<Mod>(nw + "/" + f + ".fatbin");
        }
        const bool control = controlDetects(late);
        std::vector<std::function<Case()>> cases;
        // q8dot: every launch ops.zig picks from, the TP=2 rank's q (3072 x 4608), o (4608 x 3072), a narrow k/v
        // (512 x 4608) and a tail (1000 outputs); rows at R and past it
        for (auto& l : q8_launches) {
            const int R = l[0], NC = l[1];
            for (int rows : {R, std::min(16, R + (R > 1 ? R / 2 + 1 : 2))}) {
                cases.push_back([=] { return q8Case(R, NC, rows, 3072, 4608, 1, 0); });
                cases.push_back([=] { return q8Case(R, NC, rows, 4608, 3072, 0, 0); });
            }
            cases.push_back([=] { return q8Case(R, NC, R, 512, 4608, 0, 0); });
            cases.push_back([=] { return q8Case(R, NC, R, 1000, 4608, 0, 1); });
        }
        for (int rows : {1, 2, 4}) {
            cases.push_back([=] { return rowdotCase(rows, 24, 4608, 1, 0); });   // sink
            cases.push_back([=] { return rowdotCase(rows, 16, 4608, 0, 0); });   // global k/v dyn taps
            cases.push_back([=] { return rowdotCase(rows, 384, 4608, 0, 1); });  // router (unfused)
        }
        for (int rows : {5, 8, 11, 16}) cases.push_back([=] { return rowdotCase(rows, 3072, 4608, 1, 0); });
        for (int rows : {1, 2, 3, 8, 16, 31}) cases.push_back([=] { return routeCase(rows); });
        cases.push_back([] { return convCase(0, {1, 1}, false, false); });
        cases.push_back([] { return convCase(0, {8, 8}, true, true); });
        cases.push_back([] { return convCase(1, {1, 1}, false, false); });
        cases.push_back([] { return convCase(1, {8, 8}, false, true); });
        cases.push_back([] { return convCase(2, {1, 1}, false, false); });
        cases.push_back([] { return convCase(2, {8, 3, 5}, false, true); });
        cases.push_back([] { return mixCase(1, 0, 1, false, true); });   // layer 0's attention: the partial alone
        cases.push_back([] { return mixCase(1, 3, 3, true, true); });    // a global layer's three queries
        cases.push_back([] { return mixCase(2, 5, 1, true, false); });   // an mlp mix (fp32 residual)
        cases.push_back([] { return mixCase(16, 8, 1, true, true); });
        for (int k = 0; k < 3; ++k) {
            const Kind kind = static_cast<Kind>(k);
            cases.push_back([=] { return prepConvCase(kind, 24, 4, {1, 1}, {5000, 77}, false, false); });
            cases.push_back([=] { return prepConvCase(kind, 24, 4, {8, 8}, {100, 1022}, false, true); });
            cases.push_back([=] { return prepConvCase(kind, 24, 4, {1, 1}, {9000, 2}, true, false); });
            cases.push_back([=] { return prepConvCase(kind, 24, 4, {8, 8}, {30000, 8191}, true, true); });
            for (bool db : {false, true}) {
                cases.push_back([=] { return attnCase(kind, db, 24, 4, {1, 1}, {5000, 1500}, false); });
                cases.push_back([=] { return attnCase(kind, db, 24, 4, {8, 8}, {70001, 300}, false); });
                cases.push_back([=] { return attnCase(kind, db, 24, 4, {1, 1}, {35000, 17}, true); });
                cases.push_back([=] { return attnCase(kind, db, 24, 4, {8, 8}, {33000, 16380}, true); });
            }
        }
        for (int rows : {1, 2, 16}) cases.push_back([=] { return relTableCase(rows, 24); });
        for (bool kv4 : {false, true}) {
            cases.push_back([=] { return mergeCase(kv4, 24, {5000, 1500}, false); });
            cases.push_back([=] { return mergeCase(kv4, 24, {70001, 70002, 300, 301}, false); });
            cases.push_back([=] { return mergeCase(kv4, 24, {35000, 17}, true); });
            cases.push_back([=] { return mergeCase(kv4, 24, {33000, 33001, 16380, 16381}, true); });
        }
        for (int rows : {1, 2, 8}) {
            cases.push_back([=] { return decCase(true, rows, 4); });   // 2-bit gate/up
            cases.push_back([=] { return decCase(true, rows, 6); });   // 3-bit gate/up (the ring)
            cases.push_back([=] { return decCase(false, rows, 6); });  // 3-bit down
            cases.push_back([=] { return decCase(false, rows, 8); });  // 4-bit down
        }
        printf("kernels: base plain / new plain / new pdl after late inputs / new pdl in a graph\n");
        // PDL_EXACT_QUICK=1: each kernel's first case alone (compute-sanitizer runs)
        const bool quick = getenv("PDL_EXACT_QUICK") && getenv("PDL_EXACT_QUICK")[0] == '1';
        std::map<std::string, int> seen;
        for (auto& mk : cases) {
            Case c = mk();
            if (quick && seen[c.fn]++) continue;
            check(*base[c.unit], *neu[c.unit], c);
        }
        chainCheck(*neu["ops"]);
        printf("\nchecks by kernel:\n");
        for (auto& kv : g_kernel_checks) printf("  %-28s %d\n", kv.first.c_str(), kv.second);
        printf("\n%d kernels, %d checks identical, %d differ; control %s\n", static_cast<int>(g_kernel_checks.size()), g_pass, g_fail,
               control ? "detects an early read (the dependent launches overlapped)" : "DID NOT detect an early read: pdl checks inconclusive");
        if (!control) return 1;
    }
    return g_fail ? 1 : 0;
}
