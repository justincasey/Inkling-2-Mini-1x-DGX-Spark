#!/usr/bin/env bash
# nsys.sh NAME [ENV...]: profile the prefill_curve test of the lab build on node-2 under `nsys profile -t cuda`, export the sqlite, then
# print the stage tables of the first chunk (depth 0) and the last chunk (depth 28K-32K) with tools/prof_pf.py. Env words (K=V) go to
# the test binary (PF_TOKENS default 32768). The GPU lock is taken by the nsys command.
set -u
ROOT=$(cd "$(dirname "$0")/../../../.." && pwd)
NAME=$1; shift
LAB=/home/spark/inkling-2-mini-1x-dgx-spark/lab/rexl3-attn-slots
NODE_ADDR=${NODE_ADDR:-$(sed -n "s/^NODES=//p" "$ROOT/.env")}
"$ROOT/scripts/gpu_cap.sh" "$NODE_ADDR" || exit 1
ssh -o BatchMode=yes "spark@$NODE_ADDR" "set -e; LAB=$LAB; mkdir -p \$LAB/prof; cd \$LAB/src; BIN=\$(cat \$LAB/bin.path); \
  env REXL3_REQUIRE_GPU=1 REXL3_INKLING2_LOOP_DIR=/home/spark/models/Inkling-2-Mini-SAGE-REXL3-4.23bpw \
  PF_IDS_FILE=\$LAB/pf_ids.json PF_TOKENS=32768 PF_DIGEST=1 DROP_CACHES_EVERY_S=0 $* \
  flock -x -n /tmp/rexl3-gpu.lock nsys profile -t cuda -o \$LAB/prof/$NAME --force-overwrite true \$BIN prefill_curve --test-threads=1 --nocapture \
  2>&1 | grep -E '^PF_TOTAL|^PF_DIGEST|rror|panicked'; \
  nsys export --type sqlite -o \$LAB/prof/$NAME.sqlite --force-overwrite true \$LAB/prof/$NAME.nsys-rep >/dev/null 2>&1; ls -l \$LAB/prof/$NAME.sqlite"
scp -q "spark@$NODE_ADDR":$LAB/prof/$NAME.sqlite "$ROOT/bench/records/2026-11-29-prefill-attn-slots/raw/$NAME.sqlite"
python3 "$ROOT/bench/records/2026-11-29-prefill-attn-slots/tools/prof_pf.py" \
  "$ROOT/bench/records/2026-11-29-prefill-attn-slots/raw/$NAME.sqlite" 1,8 12 \
  | tee "$ROOT/bench/records/2026-11-29-prefill-attn-slots/raw/stage-$NAME.txt" | head -40
