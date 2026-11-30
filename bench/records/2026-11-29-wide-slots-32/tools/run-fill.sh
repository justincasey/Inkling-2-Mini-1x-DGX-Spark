#!/usr/bin/env bash
# One profile of the wide-slots records: fresh boot, the filled-lane concurrency gate (bench/tools/conc_fill.py), the
# capacity and memory gates, stop.
#   run-fill.sh PROFILE WINDOW OUTDIR STREAMS
# Needs NODES in the environment (or .env) pointing at the node. One server at a time, the guard on, the GPU cap applied by
# `start`. STREAMS must equal the profile's SLOTS: conc_fill refuses otherwise, and its gate refuses to publish a rate when
# the engine does not run that many sequences at once.
# Outputs: $OUTDIR/{start.out,status-ready.txt,print-serve.txt,conc-fill-N.{json,out,err},memwatch.txt,bench-check.out,
# status-final.txt,serve-log-tail.txt,stop.out,gpu-idle.txt,t0,t-ready,t-end}
set -uo pipefail
PROFILE=${1:?usage: run-fill.sh PROFILE WINDOW OUTDIR STREAMS}
WINDOW=${2:?}; D=${3:?}; STREAMS=${4:?}
export PROFILE NODES=${NODES:?set NODES to the node address} DROP_CACHES_EVERY_S=${DROP_CACHES_EVERY_S:-0}
cd "$(git rev-parse --show-toplevel)"
mkdir -p "$D"; PORT=${PORT:-8000} API=http://$NODES:$PORT MODEL=${SERVED_NAME:-inkling-2-mini-1x-dgx-spark}
./inkling2mini.sh print-serve > "$D/print-serve.txt" 2>&1
date -u +%FT%TZ > "$D/t0"
./inkling2mini.sh start > "$D/start.out" 2>&1; echo "start rc=$?" >> "$D/start.out"
if grep -q "start rc=0" "$D/start.out"; then
  date -u +%FT%TZ > "$D/t-ready"
  ./inkling2mini.sh status > "$D/status-ready.txt" 2>&1
  for pass in 1 2; do
    suffix=""; [ "$pass" = 2 ] && suffix="-pass2"
    python3 bench/tools/conc_fill.py --url "$API" --model "$MODEL" --streams "$STREAMS" --wave --tokens 512 \
      --out "$D/conc-fill-wave-$STREAMS$suffix.json" > "$D/conc-fill-wave-$STREAMS$suffix.out" 2> "$D/conc-fill-wave-$STREAMS$suffix.err"
    echo "conc_fill rc=$?" >> "$D/conc-fill-wave-$STREAMS$suffix.out"
  done
  ./inkling2mini.sh bench check > "$D/bench-check.out" 2>&1; echo "check rc=$?" >> "$D/bench-check.out"
  ./inkling2mini.sh memwatch report > "$D/memwatch.txt" 2>&1
  ./inkling2mini.sh status > "$D/status-final.txt" 2>&1
  ./inkling2mini.sh logs 400 > "$D/serve-log-tail.txt" 2>&1
fi
./inkling2mini.sh stop > "$D/stop.out" 2>&1; echo "stop rc=$?" >> "$D/stop.out"
ssh "spark@$NODES" 'nvidia-smi --query-gpu=utilization.gpu,clocks.sm,clocks.max.sm --format=csv,noheader; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader; awk "/^MemAvailable:/ {print}" /proc/meminfo' > "$D/gpu-idle.txt" 2>&1
date -u +%FT%TZ > "$D/t-end"; echo DONE > "$D/DONE"
