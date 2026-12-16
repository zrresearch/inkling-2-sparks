// l2_gate's helpers: a real-load L2 touch (one 4-byte load a 128-byte line, kept live) and an eviction sweep.
extern "C" __global__ void __launch_bounds__(256) l2g_touch(const int* __restrict__ p, long long words, int* sink) {
    int acc = 0;
    for (long long i = (static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x) * 32; i < words;
         i += static_cast<long long>(gridDim.x) * blockDim.x * 32)
        acc += __ldcg(p + i);
    if (acc == 0x7fffffff) *sink = acc;
}
