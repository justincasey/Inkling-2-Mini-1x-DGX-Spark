# Fit — vcruz305/Inkling-2-Mini-SAGE-REXL3-4.23bpw on one Spark (TP1)

Arithmetic from `intake/census.json`, `intake/manifest.tsv` and the pack config; `python3 scripts/roofline.py`
regenerates it. Written before any boot. The first boot's capacity line and `MemAvailable` supersede it.

## Pack

15,070,275,721 B (14.035 GiB) in 13 files (`intake/manifest.tsv`); the weights are 15,032,344,840 B = 14.000 GiB (two
trunk shards 14,795,786,100 B of tensor data by `intake/census.json`, `mtp.safetensors` 236,558,740 B of tensor data in its 236,572,756 B file). One node holds all of it: nothing is sharded.

| Component | GiB |
|---|---:|
| routed experts (EXL3 4/5-bit) | 11.843 |
| attention (EXL3 6-bit) | 0.457 |
| embedding (BF16) | 0.863 |
| unembed (EXL3 6-bit) | 0.324 |
| vision tower | 0.226 |
| loop controllers, routers, glue | 0.067 |
| drafter (`mtp.safetensors`) | 0.220 |
| **total** | **14.000** |

## KV per token

Only the 8 global-attention passes (layers 5, 11 x3, 17 x3, 23) and the drafter's one global layer grow with context;
the 40 sliding passes keep a fixed 1,031-position ring a slot (0.157 GiB bf16).

| KV format | per token | + drafter plane | 1,048,576-token lane |
|---|---:|---:|---:|
| bf16 | 32,768 B | 36,864 B | 36.00 GiB |
| int8 + one exponent byte per (token, KV head) | 16,512 B | 18,576 B | 18.14 GiB |
| q4 (the card) | 8,704 B | 9,792 B | 9.56 GiB |

The card's q4 figures are reproduced exactly. The engine family this recipe starts from runs int8 only.

## KV budget (one node)

| Item | GiB |
|---|---:|
| `MemTotal` | 121.69 |
| OS, CUDA context, unaccounted (Inkling-2-Small FIT) | ~11 |
| `MemAvailable` floor kept under load | ~10 |
| engine budget | ~100.7 |
| weights | 14.00 |
| activations, graphs, scratch (CYBERFROST reserve) | ~5 |
| slot state, 4 slots | 0.63 |
| prefix cache | 8 |
| **KV pool** | **~73.1** |

## Profiles (`PROFILE_MEASURED=1` where a passing record exists)

Measured at the pin `59d08a9` with the shipping defaults (`SPEC=dspark PREFIX_CACHE=on VISION=on`, the cache at its `auto` size, no `EXTRA_FLAGS`), one profile at a time on node-3,
record `2026-11-24-profile-pin` (gate `profile-pin`; `table.md` and `meta.json` come from its raw outputs) for the first three rows; the `wide*` rows are
node-2, records `2026-11-29-wide-slots-{8,16,32}` (gate `wide-slots`). KV is int8 pages plus the drafter plane (18,576 B a token): 18.16 / 36.29 / 72.58 GiB.
The pin raises the request, prefill, decision and queue deadlines to 14,400 s above a 524,288-token window by itself (`apply_family_defaults`), so no flag is needed for a 1M prompt.

| Profile | Window x lanes | kv_tokens, lanes_at_max_context | MemAvailable at ready | Guard minimum | GPU MiB (ready / sampled peak) | Verdict |
|---|---|---|---:|---:|---:|---|
| bootstrap (cache 9.47 GiB), drafter and vision on | 262,144 x 4 | 1,048,576, 4 | 69.84 GiB | 67.65 GiB | 46,690 / 47,931 | holds: one 260K and four concurrent 260K cold prompts, smoke incl. image |
| long (cache 24.01 GiB), drafter and vision on | 1,048,576 x 2 | 2,097,152, 2 | 36.04 GiB | 34.62 GiB | 80,944 / 81,660 | holds: one cold 1,042,547-token prompt in 1910 s, past the old 1,800 s deadline; completes because the pin raises it to 14,400 s |
| max (cache 11.84 GiB), drafter and vision on | 1,048,576 x 4 | 4,194,304, 4 | 11.72 GiB | 9.12 GiB | 106,015 / 107,256 | holds, thin: four 1,042,932-token prompts resident, guard minimum 9.12 GiB = 1.12 GiB over the 8 GiB floor |
| wide8 (cache 9.88 GiB), drafter and vision on, node-2 | 131,072 x 8 | 1,048,576, 8 | 69.26 GiB | 67.10 GiB | 47,626 / not sampled | holds: a wave of 8 requests fills all 8 lanes (168.6 tok/s span, 249.8 steady) |
| wide16 (cache 14.09 GiB), drafter and vision on, node-2 | 65,536 x 16 | 1,048,576, 16 | 63.58 GiB | 61.44 GiB | 53,270 / not sampled | holds: a wave of 16 requests fills all 16 lanes (228.5 tok/s span, 343.0 steady) |
| wide32 (cache 24.21 GiB), drafter and vision on, node-2 | 32,768 x 32 | 1,048,576, 32 | 50.60 GiB | 48.48 GiB | 66,441 / not sampled | holds: a wave of 32 requests fills all 32 lanes (287.6 tok/s span, 398.7 steady; second pass, the first refused at 0.8962 N round width) |

The wide bracket moves the same 1,048,576-token pool to 8, 16 and 32 lanes (`config/profiles/wide{8,16,32}.env`, windows
131,072 / 65,536 / 32,768), measured one fresh boot each on node-2 at the same pin (records `2026-11-29-wide-slots-{8,16,32}`;
the per-run numbers are waves of exactly SLOTS requests, published only when `bench/tools/conc_fill.py` sees
`active_sequences + prefilling_sequences == SLOTS` throughout, `queue_depth` 0, round width at least 0.9 SLOTS and every
concurrent reply equal to its solo reply). KV stays 18.18 / 18.21 / 18.28 GiB, but the prefix cache at `auto` grows with the
slot count — 9.88 / 14.09 / 24.21 GiB (32 / 64 / 128 entries) — so MemAvailable at ready falls 69.26 / 63.58 / 50.60 GiB.
Boot is 16 s on all three. Filled-wave rates (span / steady / per stream, 512 tokens a request): 168.6 / 249.8 / 21.08 tok/s
at 8 lanes, 228.5 / 343.0 / 14.28 at 16, 287.6 / 398.7 / 8.99 at 32. The four-slot bootstrap wave of the same pin reports
113.42 tok/s span (`2026-11-24-profile-pin`, node-3, no steady or per-stream figure).

The engine's plan predicted MemAvailable at ready of 70.22 / 36.75 / 12.28 GiB (`predicted_ready_available_gib`); the processes left 69.84 / 36.04 / 11.72 GiB, 0.4 to 0.7 GiB less.
Boot takes 17 to 21 s with the pack in the page cache. The older engine `918e685` (`SPEC=none`, no expert arena) needed `PREFIX_CACHE=8192` and `VISION=off` at `max` and failed with the cache at `auto`
(`2026-11-23-profile-{bootstrap,long,max}`, the `-capacity` companions and `profile-overhead`); those figures are history, not the shipping behaviour. Not measured: `long` with two concurrent 1M prompts
(`max` ran four), any profile with images under load.

### Overhead: 5 GiB assumed, 8.4 to 9.7 GiB measured (`2026-11-23-profile-overhead`)

The process holds, beyond weights (13,875 MiB), KV pages, slot state and the priced cache and tower, **8.41 GiB at the bootstrap window and 9.55 to 9.74 GiB at
the 1M window**. Measured by difference: KV 16,512 B a token exactly, 161 MiB a slot, 0.411 MiB per prefill row (1,684 MiB at 4,096), ~6.9 GiB fixed;
decode graphs plus overlap lanes +174 MiB at first use (the graphs-on boot's growth from ready, 39,680 to 39,854 MiB; the graphs-off boot grew 4 MiB over the same decode phase, so the two boots differ by 170 MiB; the readings were not saved; decode at one stream 41.5 -> 53.4 tok/s). The prefix cache costs its planned size (+8,799 MiB
for 8.59 GiB); vision on costs +817 MiB at ready. Cold prefill on that engine (`918e685`): 197.7 s for 259,915 tokens (1,315 tok/s), 1,932 s for 1.04M (540 tok/s) (at the pin the same prompt takes 192.4 s, `profile-pin`); four lanes are
served in turn (4 x the solo time for all four first tokens).

Ship `bootstrap`. Re-bracket when the drafter lands: `PROFILE=<p> ./inkling2mini.sh start && ./inkling2mini.sh bench profile`, then
`python3 bench/tools/profile_table.py bench/runs/<run>`.

## Measured

The first boot is in `bench/records/2026-11-23-first-boot/`. The prefix cache, measured on node-3 at the `bootstrap` profile
(`bench/records/2026-11-23-prefix-cache/`, `bench/records/2026-11-23-prefix-cache-speed/`; design and arithmetic in the first README):

| Item | Plan (code arithmetic) | Measured |
|---|---:|---:|
| snapshot slot (40 rings of 1,031 rows 168,919,040 B + conv state of 48 visits 1,916,928 B) | 170,835,968 B | 170,835,968 B (checked against the rank's layout at boot) |
| KV page held by reference (8 visits x K+V x 264,192 B) | 4,227,072 B | 4,227,072 B |
| cache at 4 x 262,144 (window rule: 16 slots + 1,536 pages, reach 393,216 tokens) | 9,226,158,080 B = 8.59 GiB | capacity line `prefix_gib=8.59`; GPU process +8,799 MiB (48,420 vs 39,621 MiB) |
| `MemAvailable` guard minimum, cache on vs off | | 69,417 vs 78,380 MiB (-8,963 MiB) |
| snapshot / restore copy | | 2.14 / 2.2 ms at any length (171 MB each way) |

Where it differs from this file's budget table above: the table's "prefix cache 8 GiB" was a lump; the engine sizes it by the window rule
(8.59 GiB here, the pages of one full window first, then `max(8, 4 x slots)` snapshot slots) out of `spare_gib` 71.66, so the KV pool is the
uncached plan's (4,100 pages) and 63 GiB stay unspent at `bootstrap`. "Slot state, 4 slots 0.63 GiB" is the rings alone; a slot's live state is
166.3 MiB (rings 161.1, conv 1.8, window records 3.4), and a snapshot is 162.92 MiB of it (no window records), fixed whatever the cut: at
`len` >= 1,024 the live part is 161.83 MiB (7 slack rows unread), below 1,024 it is `len x 160 KiB` of rings plus 1.8 MiB, and a compact
layout (not built) would save up to 87 % at a 128-token cut. A cold prompt pays 0.08 to 0.10 s of TTFT for the cut's extra 64-row pass, a
hit at 4K, 12K and 32K gives 0.15 to 0.18 s against 3.3, 9.9 and 27.4 s cold.

The block drafter (`SPEC=dspark`, node-2, `bootstrap` profile 4 x 262,144, `bench/records/2026-11-23-spec-exact/`; the plan prices every figure to the byte, a host test pins it):

| Item | Plan | Measured |
|---|---:|---:|
| drafter weights (the pack's 236,558,740 B less 29 group markers plus the f32 mixing weights plus the fold `[201,088][257]` bf16 103,359,232 B) | 339,917,888 B (0.317 GiB, not the 0.220 GiB of the table above: the fold is new) | 339,917,888 B (boot line `drafter_loaded`) |
| plane of the drafter's global layer (int8, the target's page ids) | 528,384 B a page, 2,064 B a token | 4,100 pages 2,166,374,400 B |
| a slot's rings (two local layers, 1,032 positions) and `f_rnn` | 8,458,752 B | rides in every snapshot: a snapshot slot is 179,294,720 B with the drafter |
| taps buffer (4 x 2,304 bf16 a row, 4,096 rows) | 75,497,472 B | |
| scratch for 4 proposals at 262,144 context (commit rows, block activations, attention partials, base logits, EXL3 workspace 5,308,416 B) | 60,029,312 B | |
| state and scratch at 4 slots and 4,100 pages | 2,335,736,192 B (2.175 GiB) | 2,335,736,192 B |
| capacity line with the drafter | `kv_bytes_per_token=18576`, `weights_gib=13.87`, `spare_gib=70.29`, KV 18.16 GiB | boot 16 s; `MemAvailable` guard minimum 73,628 MiB |

With the vision tower loaded as well (`bench/records/2026-11-23-prefix-cache-images/`, `VISION=on PREFIX_CACHE=on`, decode graphs on): the capacity
line is the text-only one plus `tower_gib=0.79` (`spare_gib` 71.58 after the tower's weights and its feature reserve), the cache is the same 16 slots
and 1,536 pages (8.59 GiB) and the KV pool is unchanged, so the plan prices the two independently: tower first, then the cache from what is
spare. Measured: the server process holds 49,493 MiB on the GPU against 40,501 MiB for the tower alone without a cache or graphs (the cache's
8,799 MiB and about 190 MiB the graphs and side lanes hold), and the guard's `MemAvailable` minimum is 68,439 MiB (66.8 GiB) against 77,682 MiB.
The tower alone adds 880 MiB to the process (40,501 against 39,621 MiB without it) while the plan prices 0.79 GiB of tower plus a 0.28 GiB
feature reserve, 1.07 GiB: consistent with the reserve being held back from the pool's room and not allocated up front [INFERENCE, not read from the allocator].

With the drafter, the cache and the vision tower all on (`bench/records/2026-11-23-spec-images/`, merged engine `e9eeea9`, node-2, `bootstrap` profile, `SPEC=dspark PREFIX_CACHE=on VISION=on`): the plan prices the drafter inside the staged plan and the capacity line says so (`weights_gib=13.87` with the drafter's 0.317, `kv_bytes_per_token=18576`, `prefix_gib=9.47` = the 8.59 of the text-only cache plus 16 slots of the drafter's 8,458,752 B and 1,536 pages of its plane, `step_buffers_gib=2.70` with the taps and the scratch, `fixed_overhead_gib=9.42`):

| configuration | `predicted_ready_available_gib` | `MemAvailable` at engine ready (`mem_stage engine_ready`) | difference | guard minimum after the gate runs |
|---|---:|---:|---:|---:|
| serial, vision on, cache off | 75.57 | 77,930 MiB = 76.10 GiB | +0.53 | 77,576 MiB |
| drafter, vision on, cache off | 73.08 | 75,214 MiB = 73.45 GiB | +0.37 | 74,535 MiB |
| drafter, vision on, cache on (everything) | 62.61 | 65,095 MiB = 63.57 GiB | +0.96 | 63,000 MiB = 61.52 GiB |

The drafter's stage (`mem_stage drafter_loaded`) took 3,142.6 MiB without the cache (priced 2.49 GiB: weights 339,917,888 B, plane for 4,100 pages, 4 slots, taps, scratch) and 3,817.5 MiB with it (5,636 pages, priced 3.25 GiB); the boot-to-boot `MemAvailable` difference of the drafter is 2.65 GiB against 2.49 GiB priced. The prediction stays within 1 GiB with everything on; the guard minimum after the gates is 1.09 GiB under it (graph captures and the pages the gates touched, the plan's 4.72 GiB variable part).
