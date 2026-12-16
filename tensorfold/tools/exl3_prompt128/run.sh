#!/usr/bin/env bash
# Patch 0016's TF_INKLING2_EXL3_PROMPT_128 checks: build NEW's exl3_experts fatbin with the engine's flags
# (zig/build/cuda_kernels.zig: torch_flags, -O3 --expt-relaxed-constexpr) and the harness, then run it on this GPU.
# usage: run.sh NEW_TREE   (OUT=dir to keep the build, BUILD_ONLY=1)
set -euo pipefail
NEW=${1:?new tree}; OUT=${OUT:-$(mktemp -d /tmp/exl3_prompt128.XXXXXX)}
NVCC=${NVCC:-nvcc}; SM=${SM:-121}
TORCH=(-D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr -std=c++20)
K=$NEW/zig/kernels/cuda; here=$(cd "$(dirname "$0")" && pwd)
"$NVCC" -fatbin "${TORCH[@]}" -O3 --expt-relaxed-constexpr -I"$K" -gencode=arch=compute_$SM,code=sm_$SM "$K/exl3_experts.cu" -o "$OUT/exl3_experts.fatbin" &
g++ -O2 -std=c++17 -I/usr/local/cuda/include "$here/exl3_prompt128.cpp" -L/usr/local/cuda/lib64 -lcuda -o "$OUT/exl3_prompt128" &
wait
echo "build: $OUT"
[[ ${BUILD_ONLY:-0} == 1 ]] && exit 0
"$OUT/exl3_prompt128" "$OUT/exl3_experts.fatbin"
