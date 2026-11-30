#!/usr/bin/env bash
# screen.sh NAME [ENV...]: one 32K prefill_curve run of the lab build with the given env, PF_ lines saved under raw/variants/NAME.txt
# (32,768 real tokens from the pack's tokenizer, chunk 4,096, the last row's candidate digest).
set -u
ROOT=$(cd "$(dirname "$0")/../../../.." && pwd)
NAME=$1; shift
OUT=$ROOT/bench/records/2026-11-29-prefill-ownk/raw/variants
NODE=node-2 LAB_SRC=$HOME/projects/rexl3-inkling2-loop-prefill3k PKG=gb-model OPS_GREP='^PF_' OPS_LINES=40 \
  TEST_ENV="PF_IDS_FILE=/home/spark/inkling-2-mini-1x-dgx-spark/lab/rexl3-inkling2-loop-prefill3k/pf_ids.json PF_TOKENS=32768 PF_DIGEST=1 $*" \
  "$ROOT/scripts/ops_dev.sh" run inkling2_loop_prefill_perf prefill_curve 2>&1 | grep -E '^PF_|test result' > "$OUT/$NAME.txt"
grep -E '^PF_TOTAL|^PF_DIGEST' "$OUT/$NAME.txt"
