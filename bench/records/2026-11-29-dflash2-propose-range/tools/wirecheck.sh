#!/usr/bin/env bash
# wirecheck.sh 0|8|4 [more env...]: the whole draft wiring in one process — `dflash2_mini_acceptance` (gb-model inkling2_loop_dflash2,
# #[ignore]d) loads the real draft with DFLASH2_QUANT, proposes for a small real-id corpus and prints the per-position acceptance and
# the proposal cost. The GPU lock is taken.
set -u
ROOT=$(cd "$(dirname "$0")/../../../.." && pwd)
QUANT=$1; shift
LAB=/home/spark/inkling-2-mini-1x-dgx-spark/lab/rexl3-inkling2-loop-dq8
DRAFT=${DRAFT_DIR:-/home/spark/models/Inkling-2-Mini-DFlash2}
: "${NODE_ADDR:?set NODE_ADDR to the node this lane lab lives on}"
"$ROOT/scripts/gpu_cap.sh" "$NODE_ADDR" || exit 1
ssh -o BatchMode=yes "spark@$NODE_ADDR" "set -e; LAB=$LAB; cd \$LAB/src; BIN=\$(cat \$LAB/bin.path); mkdir -p \$LAB/out; \
  env REXL3_REQUIRE_GPU=1 REXL3_INKLING2_LOOP_DIR=/home/spark/models/Inkling-2-Mini-SAGE-REXL3-4.23bpw \
  REXL3_DFLASH2_DIR=$DRAFT \
  REXL3_DFLASH2_PROMPTS=\$LAB/prompts REXL3_DFLASH2_OUT=\$LAB/out DFLASH2_CTX=256 DFLASH2_GEN=64 DFLASH2_QUANT=$QUANT $* \
  flock -x -n /tmp/rexl3-gpu.lock \$BIN dflash2_mini_acceptance --ignored --test-threads=1 --nocapture 2>&1 \
  | grep -E 'DFLASH2|DRAFTDBG|not run|panicked|test result' "
