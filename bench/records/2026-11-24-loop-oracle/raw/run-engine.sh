#!/usr/bin/env bash
cd /home/spark/inkling-2-mini-1x-dgx-spark/lab/loop-oracle
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
exec nice -n 19 /home/spark/inkling-2-mini-1x-dgx-spark/lab/inkling2-mini-k-fp8/venv/bin/python loop_oracle.py run --pack /home/spark/models/Inkling-2-Mini-SAGE-REXL3-4.23bpw --oracle oracle --replies loop-text.json --texts prompt-texts.json --out tables --emulate engine --workers 4 --threads 4 --weight-cache-gib 12 "$@"
