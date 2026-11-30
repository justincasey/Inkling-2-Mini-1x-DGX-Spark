#!/usr/bin/env bash
# screen.sh NAME TOKENS [ENV...]: one prefill_curve run of the lab build on node-2 at TOKENS tokens, chunk 4,096, with the last row's candidate
# digest; the PF_ lines are saved under raw/variants/NAME-TOKENS.txt (the GPU lock is taken by scripts/ops_dev.sh run).
set -u
ROOT=$(cd "$(dirname "$0")/../../../.." && pwd)
NAME=$1; TOK=$2; shift 2
OUT=$ROOT/bench/records/2026-11-29-prefill-attn-slots/raw/variants
mkdir -p "$OUT"
NODE=${NODE_ADDR:-$(sed -n "s/^NODES=//p" "$ROOT/.env")} LAB_SRC=$HOME/projects/rexl3-attn-slots PKG=gb-model OPS_GREP='^PF_' OPS_LINES=40 \
  TEST_ENV="PF_IDS_FILE=/home/spark/inkling-2-mini-1x-dgx-spark/lab/rexl3-attn-slots/pf_ids.json PF_TOKENS=$TOK PF_DIGEST=1 DROP_CACHES_EVERY_S=0 $*" \
  "$ROOT/scripts/ops_dev.sh" run inkling2_loop_prefill_perf prefill_curve 2>&1 | grep -E '^PF_|test result' > "$OUT/$NAME-$TOK.txt"
grep -E '^PF_TOTAL|^PF_DIGEST' "$OUT/$NAME-$TOK.txt"
