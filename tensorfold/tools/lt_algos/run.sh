#!/usr/bin/env bash
# build and run lt_algos on this GPU (R4 screen)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); OUT=${OUT:-$(mktemp -d /tmp/lt_algos.XXXXXX)}
g++ -O2 -std=c++17 -I/usr/local/cuda/include "$here/lt_algos.cpp" -L/usr/local/cuda/lib64 -lcublasLt -lcudart -o "$OUT/lt_algos"
"$OUT/lt_algos" "${@}"
