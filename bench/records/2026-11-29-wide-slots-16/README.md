# wide-slots-16: sixteen lanes of 65,536 tokens, filled (gate `wide-slots`)

Profile `config/profiles/wide16.env` (`MAX_MODEL_LEN=65536`, `SLOTS=16`; the bootstrap KV pool of 1,048,576 tokens split
sixteen ways). Node-2, pinned engine `59d08a9c5e9f9d3ce96ed9d2353c68b70169cc1a` (clean; installed binary sha256
`8034d8a1…3853e0`), GPU SM clock capped at 2,200 MHz before the boot (`raw/start.out`: `GPU SM clock capped at 2200 MHz`;
the GPU reads 2,190 MHz), one fresh boot, the memory guard armed, `SPEC=dspark PREFIX_CACHE=on VISION=on`, no
`EXTRA_FLAGS`.

Result **pass**: a wave of exactly 16 requests filled all sixteen lanes (`active_sequences + prefilling_sequences == 16`
in 100 % of the sampled window, `queue_depth` 0), every concurrent reply equals its solo reply, and the capacity and
memory gates pass.

## Boot and memory

| | value | source |
|---|---:|---|
| capacity line | `slots=16 max_context=65536 kv_pages=4112 kv_tokens=1048576 kv_gib=18.21 lanes_at_max_context=16 weights_gib=13.88 state_mib_per_slot=174.4 prefix_cache=on prefix_entries=64 prefix_pages=768 prefix_gib=14.09 prefix_reach_tokens=196608 spare_gib=66.76` | `raw/start.out` |
| boot_s | 16 | `raw/start.out` |
| MemAvailable at ready | 65,102 MiB (63.58 GiB) | `raw/status-ready.txt` |
| guard minimum (after the waves) | 62,914 MiB (61.44 GiB = 53.44 GiB over the 8 GiB floor) | `raw/memwatch.txt` (`min_mib`) |
| guard loading minimum | 65,102 MiB | `raw/memwatch.txt` |
| GPU MiB at ready | 53,270 | `raw/status-ready.txt` |

The KV pool is the same 1,048,576 tokens as the four-slot bootstrap, but the training-free prefix cache at `auto` plans by
slot: 64 entries and 14.09 GiB here against 32 entries and 9.88 GiB at 8 lanes (and 9.47 GiB at the 4-slot bootstrap on
node-3), so MemAvailable at ready is 5.7 GiB lower than wide8's.

## The fill gate and the rates

`bench/tools/conc_fill.py --streams 16 --wave --tokens 512` (one wave: sixteen requests of the four prompt kinds, four of
each, 512 greedy tokens, `prefix_cache: false`, `return_token_ids`; a solo pass first). Every concurrent reply is compared
inside the tool with its solo reply of the same kind (generated ids and finish reason); a difference makes it refuse
(exit 2), and both passes' stderr is empty of that refusal. The gate, verbatim from `raw/conc-fill-wave-16.json`:

```
{"samples": 31, "frac_active_full": 1.0, "round_fill_ratio": 0.9363, "active_min": 16.0, "active_median": 16.0,
 "busy_definition": "active_sequences + prefilling_sequences", "queue_max": 0.0, "streams_per_round": 14.981}
```

| pass | gate_ok | round_fill_ratio | span (tok/s) | steady (tok/s) | per stream (tok/s) | span_s | steady window (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0.9363 | 228.517 | 343.019 | 14.282 | 35.849 | 17.253 |
| 2 | 1 | 0.9357 | 235.357 | 343.153 | 14.710 | 34.807 | 17.221 |

Span: all 8,192 completion tokens over the time from the first request's start to the last request's end (the prose kind
sets it). Steady: the tokens over the filled window divided by that window. Per stream: tokens / span / 16. The round
width (14.97-14.98 of 16) is the same wave-boundary effect seen at 8 lanes: the short kinds (code) finish and end their
streams before the wave does, so the late rounds carry fewer rows even though no request waited.

## The bracket: 4, 8, 16, 32 lanes (each at c = SLOTS)

| slots | profile | KV pool (tokens) | MemAvailable at ready | span (tok/s) | steady (tok/s) | per stream (tok/s) | source |
|---:|---|---:|---:|---:|---:|---:|---|
| 4 | bootstrap, node-3 | 1,048,576 | 69.84 GiB | 113.42 | not measured | not measured | `2026-11-24-profile-pin` (`bootstrap_decode_c4_tok_s`) |
| 8 | wide8, node-2 | 1,048,576 | 69.26 GiB | 168.6 | 249.8 | 21.08 | `2026-11-29-wide-slots-8`, pass 1 |
| 16 | wide16, node-2 | 1,048,576 | 63.58 GiB | 228.5 | 343.0 | 14.28 | this record, pass 1 |
| 32 | wide32, node-2 | 1,048,576 | 50.60 GiB | 287.6 | 398.7 | 8.99 | `2026-11-29-wide-slots-32`, pass 2 |

Within node-2, span rises 168.6 -> 228.5 -> 287.6 tok/s from 8 to 16 to 32 lanes (1.36x then 1.26x), steady
249.8 -> 343.0 -> 398.7 (1.37x then 1.16x), while the per-stream rate falls 21.08 -> 14.28 -> 8.99: doubling the lanes buys
about a third more aggregate throughput at 16 and about a sixth more at 32, and each stream slows correspondingly.

## Commands

```
NODES=<node> PROFILE=wide16 ./inkling2mini.sh start           # 16 s; capacity line and boot_s in raw/start.out
python3 bench/tools/conc_fill.py --url <api> --model inkling-2-mini-1x-dgx-spark \
    --streams 16 --wave --tokens 512 --out raw/conc-fill-wave-16.json      # then -pass2
NODES=<node> PROFILE=wide16 ./inkling2mini.sh bench check     # capacity against the profile, memory above the floor
NODES=<node> PROFILE=wide16 ./inkling2mini.sh memwatch report; ./inkling2mini.sh stop
```

`raw/` holds both passes' JSON (with every 0.5 s gauge sample), the capacity and memory outputs, the stop and the idle
GPU; `tools/` holds `bench.py`, `conc_fill.py`, `inkling_api.py`, `run-fill.sh` and `derive_meta.py` as they were used
(`meta.json` and its metrics are `derive_meta.py`'s output, no number typed).

## What it does not say

Only the 8,192-token waves: no closed-loop sustained rate, no prefill or long-context measurement at 65,536, no image
load, no c=4 rolling rate (`speed-c4`) on this boot. No run was discarded for this record: unless the gate passed or refused
lawfully as above, nothing here is a number.
