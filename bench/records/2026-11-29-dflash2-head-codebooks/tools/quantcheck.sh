#!/usr/bin/env bash
# quantcheck.sh 8|4 [more env...]: the isolated kernel check of the draft's block-scaled linear — `draft_quantised_linear_matches_bf16`
# (gb-model inkling2_loop_dflash2, #[ignore]d, so run with --ignored): the fp8 (8) or fp4 (4) packed weight of layers.0.mlp.gate_proj
# against the bf16 linear on the same weights and inputs, one call. Needs the draft's pack at REXL3_DFLASH2_DIR. The GPU lock is taken.
set -u
ROOT=$(cd "$(dirname "$0")/../../../.." && pwd)
QUANT=$1; shift
LAB=/home/spark/inkling-2-mini-1x-dgx-spark/lab/rexl3-inkling2-loop-dq8
DRAFT=${DRAFT_DIR:-/home/spark/models/Inkling-2-Mini-DFlash2}
: "${NODE_ADDR:?set NODE_ADDR to the node this lane lab lives on}"
"$ROOT/scripts/gpu_cap.sh" "$NODE_ADDR" || exit 1
ssh -o BatchMode=yes "spark@$NODE_ADDR" "set -e; LAB=$LAB; cd \$LAB/src; BIN=\$(cat \$LAB/bin.path); \
  env REXL3_REQUIRE_GPU=1 REXL3_DFLASH2_DIR=$DRAFT DFLASH2_QUANTKERNEL=$QUANT $* \
  flock -x -n /tmp/rexl3-gpu.lock \$BIN draft_quantised_linear_matches_bf16 --ignored --test-threads=1 --nocapture 2>&1 \
  | grep -E 'DFLASH2_QUANTKERNEL|test result|panicked|not run'"
