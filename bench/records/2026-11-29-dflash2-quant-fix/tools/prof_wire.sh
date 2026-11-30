#!/usr/bin/env bash
# prof_wire.sh NAME QUANT [more env...]: `dflash2_mini_acceptance` for one QUANT under `nsys profile -t cuda`, exported, then the
# kernels of the run by name (launches, total ms, mean us, grid). The GPU lock is taken.
set -u
ROOT=$(cd "$(dirname "$0")/../../../.." && pwd)
NAME=$1; QUANT=$2; shift 2
LAB=/home/spark/inkling-2-mini-1x-dgx-spark/lab/rexl3-inkling2-loop-dq8
DRAFT=${DRAFT_DIR:-/home/spark/models/Inkling-2-Mini-DFlash2}
: "${NODE_ADDR:?set NODE_ADDR to the node this lane lab lives on}"
"$ROOT/scripts/gpu_cap.sh" "$NODE_ADDR" || exit 1
ssh -o BatchMode=yes "spark@$NODE_ADDR" "set -e; LAB=$LAB; mkdir -p \$LAB/prof \$LAB/out; cd \$LAB/src; BIN=\$(cat \$LAB/bin.path); \
  env REXL3_REQUIRE_GPU=1 REXL3_INKLING2_LOOP_DIR=/home/spark/models/Inkling-2-Mini-SAGE-REXL3-4.23bpw \
  REXL3_DFLASH2_DIR=$DRAFT REXL3_DFLASH2_PROMPTS=\$LAB/prompts REXL3_DFLASH2_OUT=\$LAB/out \
  DFLASH2_CTX=256 DFLASH2_GEN=24 DFLASH2_QUANT=$QUANT $* \
  flock -x -n /tmp/rexl3-gpu.lock nsys profile -t cuda -o \$LAB/prof/$NAME --force-overwrite true \$BIN dflash2_mini_acceptance --ignored --test-threads=1 --nocapture \
  2>&1 | grep -E 'DFLASH2_CAT|DFLASH2_TABLE all|test result'; \
  nsys export --type sqlite -o \$LAB/prof/$NAME.sqlite --force-overwrite true \$LAB/prof/$NAME.nsys-rep >/dev/null 2>&1; echo exported"
scp -q "spark@$NODE_ADDR:$LAB/prof/$NAME.sqlite" "/tmp/$NAME.sqlite" 2>/dev/null || scp -q "spark@$NODE_ADDR:/home/spark/inkling-2-mini-1x-dgx-spark/lab/rexl3-inkling2-loop-dq8/prof/$NAME.sqlite" "/tmp/$NAME.sqlite"
python3 - "$NAME" <<'PY'
import sqlite3, sys, collections
db=f"/tmp/{sys.argv[1]}.sqlite"
c=sqlite3.connect(db)
rows=c.execute("select k.start,k.end,s.value,k.gridX,k.gridY,k.gridZ from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.demangledName").fetchall()
agg=collections.defaultdict(lambda:[0,0,set()])
for s,e,n,gx,gy,gz in rows:
    k=(n.split("(")[0].replace("(anonymous namespace)::","").replace("<unnamed>::",""), gx*gy*gz)
    a=agg[k]; a[0]+=1; a[1]+=e-s
print(f"kernels {len(rows)}")
for (k,ctas),(cnt,d) in sorted(agg.items(), key=lambda x:-x[1][1])[:18]:
    print(f"{cnt:6d} {d/1e3:9.1f} {d/1e3/cnt:8.1f} us  ctas {ctas:6d}  {k[:70]}")
PY
