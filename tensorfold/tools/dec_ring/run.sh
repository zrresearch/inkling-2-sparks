#!/usr/bin/env bash
# Panel V5 R1: build TREE's exl3_experts fatbin with the engine's flags (as tools/exl3_prompt128/run.sh) and dec_ring.
# usage: run.sh TREE   (OUT=dir keeps the build)
set -euo pipefail
NEW=${1:?tree}; OUT=${OUT:-$(mktemp -d /tmp/dec_ring.XXXXXX)}; NVCC=${NVCC:-nvcc}; SM=${SM:-121}
TORCH=(-D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr -std=c++20)
K=$NEW/zig/kernels/cuda; here=$(cd "$(dirname "$0")" && pwd)
"$NVCC" -fatbin "${TORCH[@]}" -O3 --expt-relaxed-constexpr -I"$K" -gencode=arch=compute_$SM,code=sm_$SM "$K/exl3_experts.cu" -o "$OUT/exl3_experts.fatbin" &
g++ -O2 -std=c++17 -I/usr/local/cuda/include "$here/dec_ring.cpp" -L/usr/local/cuda/lib64 -lcuda -o "$OUT/dec_ring" &
wait
"$OUT/dec_ring" "$OUT/exl3_experts.fatbin"
