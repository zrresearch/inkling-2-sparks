#!/usr/bin/env bash
# Panel V5 round 6 P1: build TREE's exl3_experts fatbin with the engine's flags and down_fuse, then run it.
# (zig/build/cuda_kernels.zig: torch_flags, -O3 --expt-relaxed-constexpr) and the harness, then run it on this GPU.
# usage: run.sh NEW_TREE   (OUT=dir to keep the build, BUILD_ONLY=1)
set -euo pipefail
NEW=${1:?new tree}; OUT=${OUT:-$(mktemp -d /tmp/down_fuse.XXXXXX)}
NVCC=${NVCC:-nvcc}; SM=${SM:-121}
TORCH=(-D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr -std=c++20)
K=$NEW/zig/kernels/cuda; here=$(cd "$(dirname "$0")" && pwd)
"$NVCC" -fatbin "${TORCH[@]}" -O3 --expt-relaxed-constexpr -I"$K" -gencode=arch=compute_$SM,code=sm_$SM "$K/exl3_experts.cu" -o "$OUT/exl3_experts.fatbin" &
g++ -O2 -std=c++17 -I/usr/local/cuda/include "$here/down_fuse.cpp" -L/usr/local/cuda/lib64 -lcuda -o "$OUT/down_fuse" &
wait
echo "build: $OUT"
[[ ${BUILD_ONLY:-0} == 1 ]] && exit 0
"$OUT/down_fuse" "$OUT/exl3_experts.fatbin"
