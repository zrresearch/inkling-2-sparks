#!/usr/bin/env bash
# Patch 0014's checks. Build the BASE (7c9dc8c) and NEW Inkling 2 ops, attention and core exl3 experts fatbins with the
# engine's nvcc flags (zig/build/cuda_kernels.zig: torch_flags, then -O3 for inkling2_attn and exl3_experts (+
# --expt-relaxed-constexpr), the glue flags for inkling2_ops; sm_121), late.cu and the harness; audit NEW's SASS; then
# run pdl_exact unless BUILD_ONLY=1.   usage: run.sh BASE_TREE NEW_TREE   (OUT=dir to keep the build)
set -euo pipefail
BASE=${1:?base tree}; NEW=${2:?new tree}
OUT=${OUT:-$(mktemp -d /tmp/pdl_exact.XXXXXX)}
NVCC=${NVCC:-nvcc}; SM=${SM:-121}
TORCH=(-D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr -std=c++20)
GLUE=(-O3 --fmad=false --ftz=false --prec-div=true --prec-sqrt=true)
G=-gencode=arch=compute_$SM,code=sm_$SM
for side in base new; do
  tree=$BASE; [[ $side == new ]] && tree=$NEW
  K=$tree/zig/kernels/cuda
  mkdir -p "$OUT/$side"
  "$NVCC" -fatbin "${TORCH[@]}" -O3 -I"$K" $G "$K/inkling2/attention.cu" -o "$OUT/$side/inkling2_attn.fatbin" &
  "$NVCC" -fatbin "${TORCH[@]}" "${GLUE[@]}" -I"$K" $G "$K/inkling2/ops.cu" -o "$OUT/$side/inkling2_ops.fatbin" &
  "$NVCC" -fatbin "${TORCH[@]}" -O3 --expt-relaxed-constexpr -I"$K" $G "$K/exl3_experts.cu" -o "$OUT/$side/exl3_experts.fatbin" &
done
here=$(cd "$(dirname "$0")" && pwd)
"$NVCC" -cubin -O3 $G "$here/late.cu" -o "$OUT/late.cubin" &
g++ -O2 -std=c++17 -I/usr/local/cuda/include "$here/pdl_exact.cpp" -L/usr/local/cuda/lib64 -lcudart -lcuda -Wl,-rpath,/usr/local/cuda/lib64 -o "$OUT/pdl_exact" &
wait
echo "build: $OUT"
if command -v cuobjdump >/dev/null; then
  echo "SASS of BASE vs NEW by kernel (changed: the restrict drop and the wait moved code; bits checked below)"
  sass() { cuobjdump -sass "$1" | awk '/Function :/{f=$3} f{print f"\t"$0}' | sed -E 's#/\* 0x[0-9a-f]+ \*/##g; s#/\*[0-9a-f]{4,}\*/##' | tr -s ' ' | grep -vP '^\S+\t\s*$'; }
  for unit in inkling2_ops inkling2_attn exl3_experts; do
    sass "$OUT/base/$unit.fatbin" > "$OUT/base/$unit.sass"; sass "$OUT/new/$unit.fatbin" > "$OUT/new/$unit.sass"
    same=0; changed=""
    for f in $(cut -f1 "$OUT/base/$unit.sass" | sort -u); do
      if diff -q <(grep -P "^$f\t" "$OUT/base/$unit.sass") <(grep -P "^$f\t" "$OUT/new/$unit.sass") >/dev/null; then same=$((same+1)); else changed="$changed $f"; fi
    done
    echo "  $unit: $same kernels identical SASS; changed:${changed:- none}"
  done
  python3 "$here/sass_audit.py" "$OUT/new" "$OUT/late.cubin"
fi
[[ ${BUILD_ONLY:-0} == 1 ]] && exit 0
"$OUT/pdl_exact" "$OUT/base" "$OUT/new" "$OUT/late.cubin"
