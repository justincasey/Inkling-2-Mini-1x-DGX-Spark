# moe-occupancy: 64-column MoE GEMV blocks for the decode window (gate `moe-occupancy`)

Engine `169fbfe46d5a25b552112a57f6d05e009f888630` (a LAB build of the pinned `59d08a9c`, `engine.lab_build=true`), node-1, GPU capped at
2,200 MHz (applied by every start and every GPU test, never released), TP1, bootstrap profile, shipping defaults
`SPEC=dspark PREFIX_CACHE=on VISION=on`, greedy, `DROP_CACHES_EVERY_S=0` (the node's sudoers grants `NOPASSWD` only for `/usr/bin/true` and
`nvidia-smi -lgc 2200,2200`; the guard armed and enforced its floors on every boot). Every number is a measured `nsys` kernel statistic, a
measured step (the engine's own replay harness) or a `bench decode` metric. Raw outputs under `raw/`.

## Premise, from the lane before this one

The loop is wait-bound, not launch-bound: removing a launch from the serial chain was worth 0.5-2 us (record `2026-11-29-glue-fusion`). So the
target here is a kernel's own latency at decode occupancy. `moe_gemv` is the biggest block: 12.0 ms of a 1-row window's summed kernel time
(`raw/moe-kernels-r1-128.txt`), 65 % of the 19.4 ms step, against a byte floor of ~142 us a visit.

## What landed

The decode GEMV's block owns **64 columns instead of 128** (`moe_gemv_kernel<K2, CB, WK, NC>`, `csrc/moe_experts.cu`): block
`(n block of NC, matrix * SK + split, expert u)`, so a launch has twice the blocks (gate/up 54 -> 108 an expert, down 18 -> 36) and the same
bytes. Every output column's sum still runs over k alone, in the same order (the mma chains, the warp split `WK` and the split order `SK` are
untouched), so which block computes a column changes no bit — and the block also holds half the reduction buffer (8 KB instead of 16 KB).

- The Inkling 2 rank asks for it explicitly: `inkling2::moe::MOE_GEMV_COLS = 64`, passed through a new `gb_moe_gemv(..., int cols, ...)`
  argument. Prefill (`moe_prefill.cu`) and the other families pass 0 = the plan's 128.
- `REXL3_MOE_GEMV_COLS` (`32|64|128`) overrides the width for one boot: the A/B switch. 32 was measured and rejected (below).
- 128 stays the plan's width, so `REXL3_MOE_GEMV_COLS=128` is the "before" side of every table here.

Engine commits: `72c5d89b` (the generalized kernel, lab switch = off), `1fe8d8c3` (32 columns, lab), `8f3d346b` + `169fbfe4` (the explicit
`cols` argument from the Inkling 2 plan; the 64-column block is the family's default). `changes/unreleased/inkling2-moe-gemv-cols.md`.

## Exactness

| evidence | result | raw |
|---|---|---|
| `cargo test -p gb-cuda --test inkling2_moe -- --test-threads=1`, **64-column default** | 8 passed, 0 failed | `raw/cuda-moe-tests-default.txt` |
| the same suite, `REXL3_MOE_GEMV_COLS=128` | 8 passed, 0 failed | `raw/cuda-moe-tests-128.txt` |
| `mul1_prefill_equals_decode_at_k4_and_k5` — the prefill kernel's rows against this decode kernel's, at 4 and at 5 bits | **passed with the 64-column block**: this is the tile change's bit proof | `raw/engine-test-*.txt` |
| `prefill_equals_decode_and_rows_are_invariant`, `partial_equals_the_float64_reference`, `graph_replay_equals_eager`, `prefill_with_tight_class_grids_equals_decode`, `four_rank_banks_sum_to_the_tp4_result`, `golden_inkling2_moe_hashes` | all passed | same |
| `engine-test goldens`: attention, ops, MoE, vision kernel hashes | 2 + 1 + 1 + 1 passed; the drafter golden is skipped (the Small's pack is not on node-1) | `raw/engine-test-goldens.txt` |
| `engine-test host`: gb-model `families::inkling2`+`inkling2_loop`, gb-cuda `inkling2`, gb-server `formats::inkling2`, `inkling2_format` | 146 + 25 + 1 + 18 passed, 0 failed | `raw/engine-test-host.txt` |
| the server: `bench spec` (drafted == serial, concurrent == solo) | **PASS** | `raw/on-spec/` |
| the server: `bench decode`'s `pin` gate (2,048 generated tokens == `bench/reference.json`) | **PASS** | `raw/on-decode/gates.txt` |
| one 3,687-token / 128-token request: ids and reply text | identical to the previous records' `text_sha256` `0f82aca6…` | `raw/one-request-on.json` |

Note on `real_layers_equal_the_reference_and_the_oracle`: it loads a **rank's 96-expert share of a 256-expert pack** and needs
`REXL3_INKLING2_DIR`; with node-1's Mini pack (128 experts, 24 layers) it stops at `no EXL3 group …experts.131`, which is pack content, not a
kernel result — the suite runs without that variable here and the test skips.

## The step (the engine's replay harness, no drafter, no profiler)

`decode_step_timing` (`LOOP_PROFILE_STEPS=100 LOOP_PROFILE_ROWS=<1|8> LOOP_PROFILE_CTX=3800 LOOP_PROFILE_MODE=graph`): 100 replayed windows
after 5 discarded, at 3,800 positions, median microseconds, one process a boot.

| rows | 128 columns (before) | 64 columns (landed) | delta |
|---|---:|---:|---:|
| 1 | 19,093 / 19,068 / 19,100 → **19,087** | 18,953 / 18,958 / 18,966 → **18,959** | **−128 us (−0.67 %)** |
| 8 | 32,780 / 32,674 / 32,834 → **32,763** | 32,546 / 32,649 / 32,587 → **32,594** | **−169 us (−0.52 %)** |

`raw/step-ab-final.txt` (this binary). A wider sweep on the earlier lab binary (`raw/step-ab-cols64.txt`, `raw/step-ab-cols32.txt`) repeats it —
over seven boots a side at one row, before **19,079.7** and after **18,961.3** (−118 us, −0.62 %) — and shows the 32-column block is *not*
better: 19,027/19,034 at one row (−53 us) and **+420 us worse at 8 rows** (33,188/33,098 against 32,809/32,642), because a 32-column block
halves the bytes a warp step reads and at 8 rows the launch already has all the parallelism it needs.

## The MoE GEMV, per launch (nsys, the same replay harness, 30 windows a trace)

`raw/moe-kernels-r{1,8}-{128,default}.txt` (full tables; `tools/moe_table.py` keeps the template arguments and the grid). `K2` is twice the
weight's bits, so `K2 = 8` is the 4-bit band and `K2 = 10` the 5-bit one; `gridZ` is the plan's bound `min(pairs, band size)`, the route's
distinct experts are not in the trace.

One row — 252 GEMV launches a window in both runs, 110,632 kernels a trace either way (this change adds no launch: 128 columns halves into 64
inside the same launch):

| launch | before (128 cols) | after (64 cols) |
|---|---|---|
| `K2 8` gate/up, 82 launches/window | 67.25 us, 5,342 us/window | **59.58 us, 4,953 us/window (−7.3 %)** |
| `K2 8` down, 48 launches/window | 49.79 us, 2,288 us/window | **47.04 us, 2,116 us/window** |
| `K2 10` gate/up, 27 launches/window | 45.36 us, 1,438 us/window | 45.71 us, 1,364 us/window |
| `K2 10` down, 61 launches/window | 44.85 us, 2,465 us/window | 43.17 us, 2,232 us/window |
| **all GEMV launches** | **67.25 us (4-bit gate/up median), 12,019 us/window** | **59.58, 11,130 us/window (−7.4 %)** |
| all kernels in the window | 37,691 us | 34,932 us (−7.3 %) |

Eight rows: 252 launches a window, GEMV 24,942 -> 23,580 us/window; the 4-bit gate/up median 227.94 -> 219.09 us, 4-bit down 117.54 -> 114.82.

**The bands.** At one row the 5-bit bands (13.8 % of the experts) are **36 % of the MoE GEMV's time in 115 of the 252 launches** (4,300 us of
12,019); at eight rows 28 %. Per expert the 5-bit launch is not slower — it reads 1.25× the bytes for the same 43-45 us — the cost is that a
5-bit band launch is a *one-expert* launch: the same 45 us whether the band's routing found one expert or three, where the big 4-bit band launch
finds ~6 and spends 60-67 us on ~2.9× the bytes. So the 5-bit launches are latency-bound at the bottom of the occupancy range, and the 64-column
block barely moves them (45.36 -> 45.71 gate/up, 44.85 -> 43.17 down): their block count went 54 -> 108, but a single expert's 3.3 MB is
already spread over more blocks than the 18 SMs can keep busy with useful work.

## What was rejected, and the floor

- **32-column blocks** (`REXL3_MOE_GEMV_COLS=32`, engine `1fe8d8c3`): −53 us at one row (worse than 64's −118) and **+420 us at eight rows**.
  Reverted from the family's default; the value stays in the lab switch.
- **Deeper prefetch** (two k-steps in flight): `step_regs<K2>` is 24 words a step at 4 bits, so a second buffer is +24 registers on top of the
  64-float accumulator, and the launch is already at 108 blocks an expert — dropped before measuring, as the register budget would cost
  occupancy, which is the thing that pays here.
- **More warps a block, or more K splits**: `WK` (the warp split of K) and `SK` (the split order) are what the warps' partials are summed in —
  changing either changes the summation order, so both are frozen by the numerics contract. Only the *block's own tile* (columns) and the
  mapping of blocks are free, and the columns were the lever.
- **The floor.** A launch's bytes are (experts the band's routing hit) × per-expert bytes (gate/up 2.654 MB at 4 bits, 3.318 at 5; down 1.327
  and 1.659); the trace does not carry the count, so the per-launch GB/s is not derivable from it. What is: the MoE GEMV's summed time at one
  row, 12.0 ms, against the documented 33.8 MB a visit of routed weights (48 visits = 1.62 GB a window) is **≈135 GB/s of summed kernel
  bandwidth**, and the step shows 1.5× that because the bands overlap on lanes. Reaching the 237 GB/s the earlier records quote as achieved is
  not in reach of this knob: half of the GEMV time is in launches that are latency-bound at one or two experts (the 5-bit bands, 36 %), which is
  a bandwidth *floor* problem at the bottom of the occupancy range, not a tile-shape problem — every band has to read its experts' whole
  matrices.

## `bench decode`, c = 1, one boot a side (the same binary)

| kind | 128 columns | 64 columns |
|---|---:|---:|
| prose | 52.650 | 52.301 |
| code | 128.525 | 124.011 |
| structured | 87.861 | 88.622 |
| json | 97.382 | 98.199 |
| **mean of the four** | **91.604** | **90.783** |
| c = 4 / c = 8 | 112.423 / 133.060 | 114.952 / 142.649 |

`raw/off128-decode/`, `raw/on-decode/`. This metric does not resolve the change either way: its own run-to-run spread on this node is 0.2-3 %
per kind (the drafted c = 1 tok/s follows the acceptance rate, 0.55 both here), and across the records of this day the same code has measured
90.8-91.9 mean4. The step and the kernel tables are the instruments.

## State after the run

`./inkling2mini.sh stop`: server stopped, guard gone, the GPU holds nothing of ours; the 2,200 MHz cap remains applied (2190 MHz at rest). Node 2
was not touched. `git -C ~/projects/rexl3-inkling2-loop-glue status`: clean at `169fbfe46d5a25b552112a57f6d05e009f888630` on branch
`glue-fusion` (the glue-fusion record's rejected chain kernel stays reverted).
