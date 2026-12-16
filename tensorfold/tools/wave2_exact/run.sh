#!/usr/bin/env bash
# Build the 77accbf (BASE) and patched (NEW) Inkling 2 attention and ops fatbins with the engine's nvcc flags
# (zig/build/cuda_kernels.zig: torch_flags, then -O3 for inkling2_attn, the glue flags for inkling2_ops; sm_121),
# then run wave2_exact on them. usage: run.sh BASE_TREE NEW_TREE [bench]
set -euo pipefail
BASE=${1:?base tree}; NEW=${2:?new tree}; MODE=${3:-}
OUT=${OUT:-$(mktemp -d /tmp/wave2_exact.XXXXXX)}
NVCC=${NVCC:-nvcc}; SM=${SM:-121}
TORCH=(-D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr -std=c++20)
GLUE=(-O3 --fmad=false --ftz=false --prec-div=true --prec-sqrt=true)
for side in base new; do
  tree=$BASE; [[ $side == new ]] && tree=$NEW
  mkdir -p "$OUT/$side"
  "$NVCC" -fatbin "${TORCH[@]}" -O3 -I"$tree/zig/kernels/cuda" -gencode=arch=compute_$SM,code=sm_$SM \
    "$tree/zig/kernels/cuda/inkling2/attention.cu" -o "$OUT/$side/inkling2_attn.fatbin"
  "$NVCC" -fatbin "${TORCH[@]}" "${GLUE[@]}" -I"$tree/zig/kernels/cuda" -gencode=arch=compute_$SM,code=sm_$SM \
    "$tree/zig/kernels/cuda/inkling2/ops.cu" -o "$OUT/$side/inkling2_ops.fatbin"
  "$NVCC" -fatbin "${TORCH[@]}" -O3 -I"$tree/zig/kernels/cuda" -gencode=arch=compute_$SM,code=sm_$SM \
    "$tree/zig/kernels/cuda/inkling2/prompt_attention.cu" -o "$OUT/$side/inkling2_pattn.fatbin"
done
here=$(cd "$(dirname "$0")" && pwd)
g++ -O2 -std=c++17 -I/usr/local/cuda/include "$here/wave2_exact.cpp" -L/usr/local/cuda/lib64 -lcudart -lcuda -Wl,-rpath,/usr/local/cuda/lib64 -o "$OUT/wave2_exact"
# kernels whose source 0011 leaves alone: identical SASS means identical bits
if command -v cuobjdump >/dev/null; then
  echo "SASS instructions of the 77accbf kernels (same: identical instruction streams, so the same bits;"
  echo "changed: register allocation or scheduling moved, covered by the bit-exact checks below)"
  sass() {  # function name, tab, instruction text (encodings and offsets dropped)
    cuobjdump -sass "$1" | awk '/Function :/{f=$3} f{print f"\t"$0}' \
      | sed -E 's#/\* 0x[0-9a-f]+ \*/##g; s#/\*[0-9a-f]{4,}\*/##' | tr -s ' ' | grep -vP '^\S+\t\s*$'
  }
  for unit in inkling2_ops inkling2_pattn inkling2_attn; do
    sass "$OUT/base/$unit.fatbin" > "$OUT/base/$unit.sass"
    sass "$OUT/new/$unit.fatbin" > "$OUT/new/$unit.sass"
    for f in $(cut -f1 "$OUT/base/$unit.sass" | sort -u); do
      if diff -q <(grep -P "^$f\t" "$OUT/base/$unit.sass") <(grep -P "^$f\t" "$OUT/new/$unit.sass") >/dev/null; then
        echo "  same     $unit $f"
      else
        echo "  changed  $unit $f"
      fi
    done
  done
fi
"$OUT/wave2_exact" "$OUT/base" "$OUT/new" $MODE
