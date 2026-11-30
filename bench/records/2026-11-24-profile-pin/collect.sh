#!/usr/bin/env bash
# Copies the outputs of run.sh (default /tmp/pp/<label>) and the `bench profile` run directory each one names into raw/<label>/, with the
# node address replaced by node-3. Then: python3 derive_meta.py
set -eu
here=$(cd "$(dirname "$0")" && pwd); root=$(git -C "$here" rev-parse --show-toplevel); OUT=${OUT:-/tmp/pp}; ADDR=${NODE_ADDR:?}
for L in "$@"; do
  d=$here/raw/$L; mkdir -p "$d"
  run=$(grep -o 'bench/runs/[0-9TZ]*-profile' "$OUT/$L/profile.out" | head -n 1 || true)
  for f in "$OUT/$L"/*; do [[ -f $f ]] && sed "s/$ADDR/node-3/g" "$f" > "$d/$(basename "$f")"; done
  if [[ -n $run ]]; then for f in "$root/$run"/*; do sed "s/$ADDR/node-3/g" "$f" > "$d/run-$(basename "$f")"; done; fi
done
