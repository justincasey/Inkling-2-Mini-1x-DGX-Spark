# wide-slots-8: eight lanes of 131,072 tokens, filled (gate `wide-slots`)

Profile `config/profiles/wide8.env` (`MAX_MODEL_LEN=131072`, `SLOTS=8`; the bootstrap KV pool of 1,048,576 tokens split eight
ways). Node-2, pinned engine `59d08a9c5e9f9d3ce96ed9d2353c68b70169cc1a` (clean; installed binary sha256
`8034d8a1…3853e0`), GPU SM clock capped at 2,200 MHz before the boot (`raw/start.out`: `GPU SM clock capped at 2200 MHz`,
the success line; the GPU reads 2,184-2,190 MHz), one fresh boot, the memory guard armed, `SPEC=dspark PREFIX_CACHE=on
VISION=on`, no `EXTRA_FLAGS`.

Result **pass**: a wave of exactly 8 requests filled all eight lanes (`active_sequences + prefilling_sequences == 8` in
100 % of the sampled window, `queue_depth` 0), every concurrent reply equals its solo reply, and the capacity and memory
gates pass.

## Boot and memory

| | value | source |
|---|---:|---|
| capacity line | `slots=8 max_context=131072 kv_pages=4104 kv_tokens=1048576 kv_gib=18.18 lanes_at_max_context=8 weights_gib=13.88 state_mib_per_slot=174.4 prefix_cache=on prefix_entries=32 prefix_pages=1024 prefix_gib=9.88 prefix_reach_tokens=262144 spare_gib=68.62` | `raw/start.out` |
| boot_s | 16 | `raw/start.out` |
| MemAvailable at ready | 70,921 MiB (69.26 GiB) | `raw/status-ready.txt` |
| guard minimum (after the waves) | 68,709 MiB (67.10 GiB = 59.10 GiB over the 8 GiB floor) | `raw/memwatch.txt` (`min_mib`) |
| guard loading minimum | 70,903 MiB | `raw/memwatch.txt` |
| GPU MiB at ready | 47,626 | `raw/status-ready.txt` |

## The fill gate and the rates

`bench/tools/conc_fill.py --streams 8 --wave --tokens 512` (one wave: eight requests of the four prompt kinds, two of
each, 512 greedy tokens, `prefix_cache: false`, `return_token_ids`; a solo pass first). Every concurrent reply is compared
inside the tool with its solo reply of the same kind (generated ids and finish reason); a difference makes it refuse
(exit 2), and both passes' stderr is empty of that refusal. The gate, verbatim from `raw/conc-fill-wave-8.json`:

```
{"samples": 21, "frac_active_full": 1.0, "round_fill_ratio": 0.9684, "active_min": 8.0, "active_median": 8.0,
 "busy_definition": "active_sequences + prefilling_sequences", "queue_max": 0.0, "streams_per_round": 7.747}
```

| pass | gate_ok | round_fill_ratio | span (tok/s) | steady (tok/s) | per stream (tok/s) | span_s | steady window (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0.9684 | 168.626 | 249.815 | 21.078 | 24.29 | 12.049 |
| 2 | 1 | 0.9691 | 168.006 | 253.756 | 21.001 | 24.38 | 11.933 |

Span: all 4,096 completion tokens over the time from the first request's start to the last request's end (here the
slowest prompt kind, prose, sets it). Steady: the tokens generated over the filled window (from the first full sample to
the steady end, each request's tokens spread over its wall) divided by that window. Per stream: tokens / span / 8.

An earlier boot of the same profile (21:27) had pass 1 refused with `streams_per_round: null`: the tool's round-width
delta iterated only the labels present in its first sample, and on a fresh boot the multi-stream labels first appear
inside the window. The bug was fixed (union of both samples' labels) and both passes of the boot above pass. The refused
JSON is kept at `bench/runs/wide-slots/wide8/void/conc-fill-wave-8-bugrefused.json`; its rates are not published.

## The bracket: 4, 8, 16, 32 lanes (each at c = SLOTS)

| slots | profile | KV pool (tokens) | MemAvailable at ready | span (tok/s) | steady (tok/s) | per stream (tok/s) | source |
|---:|---|---:|---:|---:|---:|---:|---|
| 4 | bootstrap, node-3 | 1,048,576 | 69.84 GiB | 113.42 | not measured | not measured | `2026-11-24-profile-pin` (`bootstrap_decode_c4_tok_s`) |
| 8 | wide8, node-2 | 1,048,576 | 69.26 GiB | 168.6 | 249.8 | 21.08 | this record, pass 1 |
| 16 | wide16, node-2 | 1,048,576 | 63.58 GiB | 228.5 | 343.0 | 14.28 | `2026-11-29-wide-slots-16`, pass 1 |
| 32 | wide32, node-2 | 1,048,576 | 50.60 GiB | 287.6 | 398.7 | 8.99 | `2026-11-29-wide-slots-32`, pass 2 |

The 4-slot row is the existing record of the same pin and shipping defaults on node-3 (a wave of four requests, one per
kind): those runs carried no `active_sequences` sampling, so they have no steady or per-stream figure. The 8/16/32 rows are
waves of exactly N requests on node-2 with the gate above. Within node-2, span rises 168.6 -> 228.5 -> 287.6 tok/s from 8
to 16 to 32 lanes (1.36x then 1.26x), steady 249.8 -> 343.0 -> 398.7 (1.37x then 1.16x), and the per-stream rate falls
21.08 -> 14.28 -> 8.99: the aggregate gain per added lane flattens while each stream slows.

## Commands

```
NODES=<node> PROFILE=wide8 ./inkling2mini.sh start            # 16 s; capacity line and boot_s in raw/start.out
python3 bench/tools/conc_fill.py --url <api> --model inkling-2-mini-1x-dgx-spark \
    --streams 8 --wave --tokens 512 --out raw/conc-fill-wave-8.json      # then -pass2
NODES=<node> PROFILE=wide8 ./inkling2mini.sh bench check      # capacity against the profile, memory above the floor
NODES=<node> PROFILE=wide8 ./inkling2mini.sh memwatch report; ./inkling2mini.sh stop
```

`raw/` holds both passes' JSON (with every 0.5 s gauge sample), the capacity and memory outputs, the stop and the idle
GPU; `tools/` holds `bench.py`, `conc_fill.py`, `inkling_api.py`, `run-fill.sh` and `derive_meta.py` as they were used
(`meta.json` and its metrics are `derive_meta.py`'s output, no number typed).

## What it does not say

Only the 4,096-token waves: no closed-loop sustained rate at c=8 here (the loop shape leaves client gaps between a
worker's requests and was dropped from this bracket), no prefill or long-context measurement at 131,072, no image load.
The c=4 rolling rate of the gate `speed-c4` was not run on this boot. The void runs of the earlier `conc_n.py` (c=4,
c=8/16/24 closed loops, the barrier waves c=16/24 on 8 slots) are listed in `bench/runs/wide-slots/README.md` with the
condition that voids each; none of their numbers is used here.
