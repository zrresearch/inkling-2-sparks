#!/usr/bin/env bash
# Patch 0017's check: build TREE's Inkling 2 ops cubin with the engine's glue nvcc flags (zig/build/cuda_kernels.zig:
# torch_flags then glue; sm_121) and the harness, then run it: tf_ink2_mix_cl against tf_ink2_mix bit for bit, and
# their times.   usage: run.sh TREE   (OUT=dir to keep the build; BUILD_ONLY=1 to skip the run)
set -euo pipefail
TREE=${1:?tree}
OUT=${OUT:-$(mktemp -d /tmp/mix_cluster.XXXXXX)}
NVCC=${NVCC:-nvcc}; SM=${SM:-121}
K=$TREE/zig/kernels/cuda
"$NVCC" -cubin -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ \
  -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr -std=c++20 -O3 --fmad=false --ftz=false --prec-div=true \
  --prec-sqrt=true -I"$K" -gencode=arch=compute_$SM,code=sm_$SM "$K/inkling2/ops.cu" -o "$OUT/ops.cubin"
here=$(cd "$(dirname "$0")" && pwd)
g++ -O2 -std=c++17 -I/usr/local/cuda/include "$here/mix_cluster.cpp" -L/usr/local/cuda/lib64 -lcuda -o "$OUT/mix_cluster"
echo "build: $OUT"
[[ ${BUILD_ONLY:-0} == 1 ]] && exit 0
"$OUT/mix_cluster" "$OUT/ops.cubin"
