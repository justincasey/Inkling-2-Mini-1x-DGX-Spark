# wide-slots-32: thirty-two lanes of 32,768 tokens, filled (gate `wide-slots`)

Profile `config/profiles/wide32.env` (`MAX_MODEL_LEN=32768`, `SLOTS=32`; the bootstrap KV pool of 1,048,576 tokens split
thirty-two ways). Node-2, pinned engine `59d08a9c5e9f9d3ce96ed9d2353c68b70169cc1a` (clean; installed binary sha256
`8034d8a1…3853e0`), GPU SM clock capped at 2,200 MHz before the boot (`raw/start.out`: `GPU SM clock capped at 2200 MHz`;
the GPU reads 2,190 MHz), one fresh boot, the memory guard armed, `SPEC=dspark PREFIX_CACHE=on VISION=on`, no
`EXTRA_FLAGS`.

Result **pass** on the second wave pass: 32 requests occupied all thirty-two lanes (`active_sequences +
prefilling_sequences == 32` in 100 % of the sampled window, `queue_depth` 0), every concurrent reply equals its solo
reply, and the capacity and memory gates pass. The first pass was refused by the round-width clause of the same gate
(0.8962 < 0.9 N); its samples are kept and no rate is taken from it (below).

## Boot and memory

| | value | source |
|---|---:|---|
| capacity line | `slots=32 max_context=32768 kv_pages=4128 kv_tokens=1048576 kv_gib=18.28 lanes_at_max_context=32 weights_gib=13.88 state_mib_per_slot=174.4 prefix_cache=on prefix_entries=128 prefix_pages=640 prefix_gib=24.21 prefix_reach_tokens=163840 spare_gib=62.88` | `raw/start.out` |
| boot_s | 16 | `raw/start.out` |
| MemAvailable at ready | 51,818 MiB (50.60 GiB) | `raw/status-ready.txt` |
| guard minimum (after the waves) | 49,646 MiB (48.48 GiB = 40.48 GiB over the 8 GiB floor) | `raw/memwatch.txt` (`min_mib`) |
| guard loading minimum | 51,819 MiB | `raw/memwatch.txt` |
| GPU MiB at ready | 66,441 | `raw/status-ready.txt` |

At the same KV pool the prefix cache at `auto` grows with the slot count: 128 entries and 24.21 GiB here, against 64 and
14.09 GiB at 16 lanes and 32 and 9.88 GiB at 8. That is where the 12.7 GiB less MemAvailable at ready than wide8's goes;
the engine's own spend is 18.28 GiB of KV and 66,441 MiB of device memory at ready.

## The fill gate and the rates

`bench/tools/conc_fill.py --streams 32 --wave --tokens 512` (one wave: thirty-two requests of the four prompt kinds, eight
of each, 512 greedy tokens, `prefix_cache: false`, `return_token_ids`; a solo pass first). Every concurrent reply is
compared inside the tool with its solo reply of the same kind (generated ids and finish reason); a difference makes it
refuse (exit 2), and both passes' stderr is empty of that refusal.

**Pass 1, refused.** Gate verbatim from `raw/conc-fill-wave-32.json`:

```
{"samples": 47, "frac_active_full": 1.0, "round_fill_ratio": 0.8962, "active_min": 32.0, "active_median": 32.0,
 "busy_definition": "active_sequences + prefilling_sequences", "queue_max": 0.0, "streams_per_round": 28.679}
```

Occupancy was full and nothing queued, but the decode rounds averaged 28.679 rows of 32 (0.8962 N), below the gate's 0.9 N
floor, so the tool published no rate (`raw/conc-fill-wave-32.err`: `REFUSED: the engine did not run the offered streams
simultaneously; no rate published.`, exit 2).

**Pass 2, accepted.** Gate verbatim from `raw/conc-fill-wave-32-pass2.json`:

```
{"samples": 51, "frac_active_full": 1.0, "round_fill_ratio": 0.9056, "active_min": 32.0, "active_median": 32.0,
 "busy_definition": "active_sequences + prefilling_sequences", "queue_max": 0.0, "streams_per_round": 28.981}
```

| pass | gate_ok | round_fill_ratio | span (tok/s) | steady (tok/s) | per stream (tok/s) | span_s | steady window (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 0.8962 | not published | not published | not published | 56.253 | 26.297 |
| 2 | 1 | 0.9056 | 287.568 | 398.666 | 8.986 | 56.974 | 28.817 |

Span: all 16,384 completion tokens over the time from the first request's start to the last request's end (the prose kind
again sets it). Steady: the tokens over the filled window divided by that window. Per stream: tokens / span / 32.

Why the round width sits at the floor: a 32-request wave holds eight streams of each kind, and the kinds are not equally
long (the solo decode rates differ), so the short ones (code) end their streams while the prose streams still run; every
late round is narrower than 32 even though all 32 lanes were busy until the shortest stream ended. At 8 and 16 lanes the
same effect stays above 0.9 N (0.968-0.969 and 0.936); at 32 it straddles it, which is why pass 1 was refused and pass 2
accepted on the same boot shape.

## The bracket: 4, 8, 16, 32 lanes (each at c = SLOTS)

| slots | profile | KV pool (tokens) | MemAvailable at ready | span (tok/s) | steady (tok/s) | per stream (tok/s) | source |
|---:|---|---:|---:|---:|---:|---:|---|
| 4 | bootstrap, node-3 | 1,048,576 | 69.84 GiB | 113.42 | not measured | not measured | `2026-11-24-profile-pin` (`bootstrap_decode_c4_tok_s`) |
| 8 | wide8, node-2 | 1,048,576 | 69.26 GiB | 168.6 | 249.8 | 21.08 | `2026-11-29-wide-slots-8`, pass 1 |
| 16 | wide16, node-2 | 1,048,576 | 63.58 GiB | 228.5 | 343.0 | 14.28 | `2026-11-29-wide-slots-16`, pass 1 |
| 32 | wide32, node-2 | 1,048,576 | 50.60 GiB | 287.6 | 398.7 | 8.99 | this record, pass 2 |

Within node-2, span rises 168.6 -> 228.5 -> 287.6 tok/s from 8 to 16 to 32 lanes (1.36x then 1.26x), steady
249.8 -> 343.0 -> 398.7 (1.37x then 1.16x), while the per-stream rate falls 21.08 -> 14.28 -> 8.99. Against the four-slot
bootstrap wave of 113.42 tok/s (a span figure; that record has no steady or per-stream number), a filled 32-lane wave is
287.568 / 113.42 = 2.54x the span rate.

From 16 to 32 lanes the steady aggregate gains 16 % (343.0 -> 398.7 tok/s) while each stream loses 37 %
(14.28 -> 8.99 tok/s): the bracket is past its knee, and the fill ratio sits on the gate's 0.9 N floor (0.8962 and 0.9056
on the two passes).

## Commands

```
NODES=<node> PROFILE=wide32 ./inkling2mini.sh start           # 16 s; capacity line and boot_s in raw/start.out
python3 bench/tools/conc_fill.py --url <api> --model inkling-2-mini-1x-dgx-spark \
    --streams 32 --wave --tokens 512 --out raw/conc-fill-wave-32.json      # then -pass2
NODES=<node> PROFILE=wide32 ./inkling2mini.sh bench check     # capacity against the profile, memory above the floor
NODES=<node> PROFILE=wide32 ./inkling2mini.sh memwatch report; ./inkling2mini.sh stop
```

`raw/` holds both passes' JSON (with every 0.5 s gauge sample), the capacity and memory outputs, the stop and the idle
GPU; `tools/` holds `bench.py`, `conc_fill.py`, `inkling_api.py`, `run-fill.sh` and `derive_meta.py` as they were used
(`meta.json` and its metrics are `derive_meta.py`'s output, no number typed).

## What it does not say

Only the 16,384-token waves: no closed-loop sustained rate, no prefill or long-context measurement at 32,768, no image
load, no c=4 rolling rate (`speed-c4`) on this boot. Whether a longer wave (more tokens per stream) would lift the round
width above 0.9 N at 32 lanes is not measured; the two passes differ by 0.0094 in that ratio on the same boot. No run was discarded for this record: unless the gate passed or refused
lawfully as above, nothing here is a number.
