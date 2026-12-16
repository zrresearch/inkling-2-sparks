#!/usr/bin/env bash
# Patch 0015's TF_INKLING2_DSPARK_TP2 checks: build NEW's inkling2_mtp and inkling2_ops fatbins with the engine's glue
# flags (zig/build/cuda_kernels.zig) and the harness, then run it on this GPU.   usage: run.sh NEW_TREE  (OUT=dir)
set -euo pipefail
NEW=${1:?new tree}; OUT=${OUT:-$(mktemp -d /tmp/dspark_tp2.XXXXXX)}
NVCC=${NVCC:-nvcc}; SM=${SM:-121}
TORCH=(-D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr -std=c++20)
GLUE=(-O3 --fmad=false --ftz=false --prec-div=true --prec-sqrt=true)
G=-gencode=arch=compute_$SM,code=sm_$SM
K=$NEW/zig/kernels/cuda
here=$(cd "$(dirname "$0")" && pwd)
"$NVCC" -fatbin "${TORCH[@]}" "${GLUE[@]}" -I"$K" $G "$K/inkling2/mtp.cu" -o "$OUT/inkling2_mtp.fatbin" &
"$NVCC" -fatbin "${TORCH[@]}" "${GLUE[@]}" -I"$K" $G "$K/inkling2/ops.cu" -o "$OUT/inkling2_ops.fatbin" &
g++ -O2 -std=c++17 -I/usr/local/cuda/include "$here/dspark_tp2.cpp" -L/usr/local/cuda/lib64 -lcuda -o "$OUT/dspark_tp2" &
wait
echo "build: $OUT"
[[ ${BUILD_ONLY:-0} == 1 ]] && exit 0
"$OUT/dspark_tp2" "$OUT/inkling2_mtp.fatbin" "$OUT/inkling2_ops.fatbin"
