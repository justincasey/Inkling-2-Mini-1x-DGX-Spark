#!/usr/bin/env bash
# The measurement of this record: one profile at a time on node-3, run from the recipe worktree (needs .env with NODES=<node-3 address>).
#   NODE_ADDR=<address> ./run.sh bootstrap|long|max|<label>     env: PROFILE, PROFILE_LANES, PREFIX_CACHE, VISION, EXTRA_FLAGS ...
# Order per profile: gpu_cap.sh, start, `bench profile` (capacity line, GPU MiB and MemAvailable at ready, a node-side sampler, one cold
# window prompt, PROFILE_LANES concurrent ones, a decode burst, memcheck), smoke, memwatch report, the server log, stop, the idle GPU.
# Defaults: SPEC=dspark PREFIX_CACHE=on VISION=on, no EXTRA_FLAGS. Outputs go to $OUT/<label>/ (default /tmp/pp), then collect.sh.
set -u
L=${1:?label}; : "${PROFILE:?}" "${NODE_ADDR:?}"; OUT=${OUT:-/tmp/pp}; D=$OUT/$L; mkdir -p "$D"
cd "$(git rev-parse --show-toplevel)"
export SPEC=${SPEC:-dspark} PREFIX_CACHE=${PREFIX_CACHE:-on} VISION=${VISION:-on}
echo "profile=$PROFILE spec=$SPEC cache=$PREFIX_CACHE vision=$VISION lanes=${PROFILE_LANES:-default} extra=${EXTRA_FLAGS:-}" > "$D/config.txt"
./inkling2mini.sh print-serve > "$D/print-serve.txt" 2>&1
scripts/gpu_cap.sh "$NODE_ADDR" > "$D/cap-proof.txt" 2>&1
date -u +%FT%TZ > "$D/t0"
./inkling2mini.sh start > "$D/start.out" 2>&1; echo "start rc=$?" >> "$D/start.out"
if grep -q "start rc=0" "$D/start.out"; then
  date -u +%FT%TZ > "$D/t-ready"
  ./inkling2mini.sh bench profile > "$D/profile.out" 2>&1; echo "profile rc=$?" >> "$D/profile.out"
  ./inkling2mini.sh smoke > "$D/smoke.out" 2>&1; echo "smoke rc=$?" >> "$D/smoke.out"
  ./inkling2mini.sh memwatch report > "$D/memwatch-final.out" 2>&1
  ./inkling2mini.sh status > "$D/status.out" 2>&1
fi
ssh "spark@$NODE_ADDR" 'tail -n 3000 /home/spark/inkling-2-mini-1x-dgx-spark/logs/serve.log' > "$D/serve-log.txt" 2>&1
./inkling2mini.sh stop > "$D/stop.out" 2>&1; echo "stop rc=$?" >> "$D/stop.out"
ssh "spark@$NODE_ADDR" 'nvidia-smi --query-gpu=utilization.gpu,clocks.sm,clocks.max.sm --format=csv; nvidia-smi --query-compute-apps=pid,used_memory --format=csv; awk "/^MemAvailable:/{print}" /proc/meminfo' > "$D/gpu-idle.txt" 2>&1
date -u +%FT%TZ > "$D/t-end"; echo DONE > "$D/DONE"
