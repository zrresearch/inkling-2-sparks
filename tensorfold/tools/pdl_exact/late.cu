// pdl_exact's helper kernels (built for sm_121 by run.sh).
//
//   late_copy:  a plain grid that lets its dependents launch at once (launch_dependents first), spins `spin_ns`, then
//               writes every input of the kernel under test from a pristine copy. A dependent kernel that read any of
//               those inputs before its griddepcontrol.wait would read the garbage they held until then.
//   early_read: the control, a kernel that breaks the rule on purpose: its input is a const __restrict__ __ldg load
//               issued before griddepcontrol.wait. Launched dependent after late_copy it must read garbage, so the
//               harness shows it can see an early read (the dependent launch really overlapped the producer).
#include <cstdint>

struct Copy {
    char* dst;
    const char* src;
    unsigned long long bytes;
};
constexpr int kCopies = 32;
struct Copies {
    Copy c[kCopies];
    int n;
    int pad;
    unsigned long long spin_ns;
};

__device__ __forceinline__ unsigned long long now() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

extern "C" __global__ void late_copy(const Copies a) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    const unsigned long long t0 = now();
    while (now() - t0 < a.spin_ns) {
    }
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (int i = 0; i < a.n; ++i) {
        const Copy c = a.c[i];
        const size_t v = c.bytes / 16;  // every buffer is 256-byte aligned
        const uint4* s = reinterpret_cast<const uint4*>(c.src);
        uint4* d = reinterpret_cast<uint4*>(c.dst);
        for (size_t j = tid; j < v; j += step) d[j] = s[j];
        for (size_t j = v * 16 + tid; j < c.bytes; j += step) c.dst[j] = c.src[j];
    }
}

extern "C" __global__ void early_read(const float* __restrict__ in, float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float v = i < n ? __ldg(in + i) : 0.0f;
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (i < n) out[i] = v;
}
