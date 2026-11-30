#!/usr/bin/env bash
cd /home/spark/inkling-2-mini-1x-dgx-spark/lab/loop-oracle
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
exec nice -n 19 /home/spark/inkling-2-mini-1x-dgx-spark/lab/inkling2-mini-k-fp8/venv/bin/python loop_oracle.py freerun --pack /home/spark/models/Inkling-2-Mini-SAGE-REXL3-4.23bpw --oracle oracle --replies loop-text.json --texts prompt-texts2.json --emulate "$1" --workers 6 --threads 3 --weight-cache-gib 12 --new-tokens "$2" --out "freerun/$3.$1.json" "$3"
