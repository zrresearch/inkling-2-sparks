#!/usr/bin/env bash
# Patch 0032 (TF_INKLING2_MIX_PRE) check: build TREE's ops.cu with the engine's glue flags and run mix_pre on this GPU.
# usage: run.sh TREE   (OUT=dir to keep the build)
set -euo pipefail
TREE=${1:?tree}; OUT=${OUT:-$(mktemp -d /tmp/mix_pre.XXXXXX)}; here=$(cd "$(dirname "$0")" && pwd)
K=$TREE/zig/kernels/cuda
nvcc -cubin -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ \
  -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr -std=c++20 -O3 --fmad=false --ftz=false --prec-div=true \
  --prec-sqrt=true -I"$K" -gencode=arch=compute_121,code=sm_121 "$K/inkling2/ops.cu" -o "$OUT/ops.cubin"
g++ -O2 -std=c++17 -I/usr/local/cuda/include "$here/mix_pre.cpp" -L/usr/local/cuda/lib64 -lcuda -o "$OUT/mix_pre"
"$OUT/mix_pre" "$OUT/ops.cubin"
