#!/usr/bin/env bash
# Router prompt-row candidates against tf_ink2_rowdot_tiles, both built with the engine's glue flags
# (zig/build/cuda_kernels.zig: -O3 --fmad=false --ftz=false --prec-div=true --prec-sqrt=true).
# usage: run.sh TREE  (cand.cu's candidates, then rows.cu's tf_ink2_rowdot_tiles2)   (OUT=dir to keep the build)
set -euo pipefail
T=${1:?tree}; OUT=${OUT:-$(mktemp -d /tmp/router_tiles.XXXXXX)}
NVCC=${NVCC:-nvcc}; SM=${SM:-121}; here=$(cd "$(dirname "$0")" && pwd)
G=(-O3 --fmad=false --ftz=false --prec-div=true --prec-sqrt=true -gencode=arch=compute_$SM,code=sm_$SM)
K=$T/zig/kernels/cuda
"$NVCC" -fatbin "${G[@]}" -I"$K" "$K/inkling2/rows.cu" -o "$OUT/rows.fatbin" &
"$NVCC" -fatbin "${G[@]}" -I"$K" "$K/inkling2/ops.cu" -o "$OUT/ops.fatbin" &
"$NVCC" -fatbin "${G[@]}" -I"$K" ${CAND_SRC:-$here/cand.cu} -o "$OUT/cand.fatbin" &
g++ -O2 -std=c++17 -I/usr/local/cuda/include "$here/router_tiles.cpp" -L/usr/local/cuda/lib64 -lcuda -o "$OUT/router_tiles" &
wait
echo "build: $OUT"
"$OUT/router_tiles" "$OUT/rows.fatbin" "$OUT/cand.fatbin"
# the engine's own tf_ink2_rowdot_tiles2 (patch 0027) against tf_ink2_rowdot_tiles, both from rows.cu
"$OUT/router_tiles" "$OUT/rows.fatbin" "$OUT/rows.fatbin" tf_ink2_rowdot_tiles2 32 16 "$OUT/ops.fatbin"
