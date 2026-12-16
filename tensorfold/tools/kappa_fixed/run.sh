#!/usr/bin/env bash
# Round 9 kappa screen. usage: run.sh TREE (run on a GPU host with nvcc; OUT=dir)
set -euo pipefail
NEW=${1:?tree}; OUT=${OUT:-$(mktemp -d /tmp/kappa_fixed.XXXXXX)}; NVCC=${NVCC:-nvcc}; SM=${SM:-121}
TORCH=(-D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr -std=c++20)
GLUE=(-O3 --fmad=false --ftz=false --prec-div=true --prec-sqrt=true)
here=$(cd "$(dirname "$0")" && pwd)
"$NVCC" -fatbin "${TORCH[@]}" "${GLUE[@]}" -I"$NEW/zig/kernels/cuda" -gencode=arch=compute_$SM,code=sm_$SM -Xptxas -v "$here/kappa_f.cu" -o "$OUT/kappa.fatbin" 2>&1 | grep -A1 kappa | grep -E "registers|spill" || true
g++ -O2 -std=c++17 -I/usr/local/cuda/include "$here/kappa_fixed.cpp" -L/usr/local/cuda/lib64 -lcuda -o "$OUT/kappa_fixed"
"$OUT/kappa_fixed" "$OUT/kappa.fatbin" || true
g++ -O2 -std=c++17 -I/usr/local/cuda/include "$here/resnorm_c.cpp" -L/usr/local/cuda/lib64 -lcuda -o "$OUT/resnorm_c"
"$OUT/resnorm_c" "$OUT/kappa.fatbin"
