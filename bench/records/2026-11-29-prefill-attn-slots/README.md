# prefill-attn-slots: the global attention's two-slot schedule (negative) and the relative-bias tables' store width (landed)

Engine `a623c38a` (lab build of the pinned `9f361157`, one commit on `attn-slots`), node-2, GPU SM clock capped at 2,200 MHz
(`raw/cap-proof.txt`; applied by every build, test and start, never released), TP1, bootstrap profile, greedy, `DROP_CACHES_EVERY_S=0`.
Raw outputs under `raw/`, the tools that made them under `tools/`.

Two items, one build each, both gated on the 135,168-token chunk's last-row digest `9cab713e…` before any timing run.

| # | Item | Verdict | 32K tok/s (`prefill_curve`, medians) | Chunk at depth 32K |
|---|---|---|---:|---:|
| — | engine `9f361157` (baseline, this lane's build) | — | 2,411.1 | 1,873.94 ms |
| 1 | the two-slot register-recycling schedule (the item as written) | **negative, reverted** | 2,301.6 (−4.5%) | — |
| 1b | the same overlap with PV of the previous tile beside this tile's QK, one mma stream each | **negative, reverted** | 2,358.5 (−2.2%) | 1,945.99 ms |
| 2 | the relative-bias tables written with 8-byte stores | **landed** | **2,413.3 (+0.09%)** | 1,872.59 ms |

Item 3 (bf16 linears + AttnRes mixes) was not started: it was conditional on 1 and 2 landing, and 1 did not.

## 1. The global attention: the axis, the floor, and why the schedule is a loss

`attn_kernel<8, 3, global, RB=32, fold>` is 360.0 ms of the 1,873.9 ms chunk at depth 28-32K (8 launches, one a global visit;
`raw/stage-base.txt`, chunk 8) and 30.7 ms at depth 0 (chunk 1).

**Roofline (the arithmetic, not a measurement).** FLOPs a chunk: 8 visits x `2 x 2 x 24 heads x 128 dims x sum(p)` over the chunk's
4,096 rows (`sum p` = 1.258e8 at depth 32K) = 12.37 TFLOP; at the bf16 ceiling of 93.4 TFLOP/s (48 SMs x 884 FLOP/cycle at 2.2 GHz,
fp32 accumulate) the floor is **132 ms**, so the stage runs at **36.8% of the ceiling**. Bytes: the materialised bias tables the stage
reads (8 x 201 MB) + the KV pages (8 x 67.6 MB) + the output (8 x 25 MB) = 2.35 GB, **10 ms** at 233.8 GB/s: 3% of the time, not
memory-bound. Shared memory: each of the CTA's 6 warps reads the K tile and the V tile by ldmatrix (32 KiB a warp-tile, 192 KiB a
CTA-tile) = **52 ms** of the port's capacity (128 B/cycle/SM): 14%. Occupancy: 92 KiB of the 99 KiB opt-in shared memory and 255
registers a thread give **1 CTA an SM and 6 warps** (1.5 of the 4 subcores' 12 warp slots) — the shape the record's stage table
already named.

**Diagnosis (SASS, `cuobjdump --dump-sass` of this build).** The tile loop is 2,521 SASS instructions a warp-tile: 128 HMMA (the
QK's and PV's 64 each), 72 LDSM, 138 MUFU.EX2, 771 FP32 (294 FMUL, 174 FADD, 171 FSETP, 130 FSEL), 456 MOV, and 56 LDL / 27 STL (the
56-byte spill the register report states). ptxas already hoists the ldmatrix: six consecutive LDSM precede the first HMMA of a
k-step. Per CTA-tile the instruction issue alone is 6 x 2,521 / 4 = 3,782 cycles and the tensor pipe 768 x 4.6 = 3,533; the kernel
takes **9,455** (360.0 ms / (128 blocks x 8 kv heads x ~460 tiles) / 48 SMs), i.e. 2.5x the larger of the two: **dependency-bound**,
with the mma's latency only partly covered because each warp has one stream of 8 (QK) or 16 (PV) accumulators and the softmax phase
has none.

**The change the item asked for.** Two register slots of 32 keys each (`sc[0..3]`, `sc[4..7]`); iteration `it` runs the previous
tile's epilogue, exponentiation and PV while the next tile's QK is issued into each slot the moment that half is packed. Its
arithmetic is the single-phase loop's, operation for operation (the scores' k order, the tile max over the same 64 values, `exp2(t -
m')`, the l sum in key order, the o rescale, the PV k order), and the K and V dequantisations are split so the V tile still holds the
previous tile's when its PV runs. **The digest was the same (`cd885cc4…` at 32K, `dab…` at 8K, `9cab713e…` at 135,168) and the stage
was 19.5% slower.**

| Variant | 32K tok/s | global attention at depth 32K | registers | spill stores / loads | 8K tok/s |
|---|---:|---:|---:|---:|---:|
| baseline | 2,411.1 | 360.01 ms | 255 | 56 / 64 B | 2,622.4 |
| 1: two slots, QK recycled into each half | 2,301.6 | (not profiled) | 255 | 236 / 332 B | — |
| 1b: the previous tile's PV beside this tile's QK, one stream each | 2,358.5 | 430.29 ms (+19.5%) | 255 | 324 / 236 B | — |

Why: the accumulators are 128 registers of the 255 (`o` 64 for the chunk, `o_run` 64 for the fold), the scores 32, the bias pairs 16;
the kernel is at the architectural register ceiling with a spill already. A schedule that overlaps two tiles does not release
registers — the recycled slot is read by the next tile's QK immediately, so the peak score set is 32 either way — it only *adds* the
state that crosses the iteration (the p of the previous tile, its bias, or both), which ptxas then spills into the hot loop. Both
variants' spills are 4-6x the baseline's and the loss tracks them. Item 1b's own stage table shows the attention alone paying it
(+70 ms) with the local path unchanged (86.7 against 88.6 ms, inside its noise). The patch is kept at
`raw/negative-item1-two-slot.patch` and was reverted before item 2's build.

What the numbers say the attention would need instead (not attempted, named as the next lever): the four levers the profile leaves are
the ones the shared-memory footprint and the register ceiling forbid. 2 CTAs an SM need ≤ 50 KiB a CTA (92 now) **and** ≤ 170
registers a thread (255 now, 128 of them accumulators); the fold's `o_run` could only leave registers if the fold state went to shared
memory, which needs 48 KiB the CTA does not have. A 12-warp CTA (RB=64) needs 48 KiB of Q plus the two int8 stages plus the bf16
tiles = 114 KiB. Each of those is a rewrite of the kernel's geometry, not of its schedule.

## 2. The relative-bias tables: 8-byte stores (landed)

`bias_kernel` writes the Mini's per-row tables, `[rows][24 heads][1024 keys]` of bf16 by key, from the 16-term projection
`dot16(r_hat[h], rel_proj[:, (p - j) mod 1024])` — 48 launches a chunk, one an attention visit.

**Roofline.** A launch writes 4,096 rows x 24 heads x 1,024 entries x 2 B = **201.3 MB** and reads the rows' `r` and `r_scale`
(3.0 MB) and `rel_proj` (32 KiB, L1-resident): the write floor at 233.8 GB/s is **0.861 ms**; measured 1.093 ms before, **1.056 ms**
after (184 → 191 GB/s, 79 → 81% of the floor). Stage 53.67 → **50.83 ms** a chunk (−2.84 ms, −5.3%), chunk span 1,873.94 → 1,872.59
(−1.35 ms, +0.09% tok/s). `raw/stage-v3.txt` against `raw/stage-base.txt`.

**The change.** One thread makes 4 consecutive keys of the 6 heads a CTA serves, so a lane's entries store as one 8-byte word and a
warp writes 256 B of a head's table with one instruction (a 2-byte entry a lane made 64 B a warp's store, half-empty sectors, and 4x
the store instructions). The entry's arithmetic is untouched — the same 16 fused multiply-adds in `jj` order, rounded to bf16 — and
`r_hat` is made by the same code. The grid follows: `(rows, 4, 1)` of 256-thread CTAs instead of `(rows, 4, 4)`.

**Why it is only 0.09% and not the item's 1.5-2%.** The kernel is not store-bound at the floor: the 8-byte store moved it 3.5%, which
says the remaining 0.2 ms a launch is the entry's own work — 16 loads and 16 fused multiply-adds an entry, 25.2 M entries a launch,
i.e. ~400 M load+multiply instructions the 4-key thread already amortises 6x (the 16 `rel_proj` values serve all 6 heads). Getting
the rest needs fewer *entries*, and the entries cannot be computed in the attention: an entry's `rel_proj` column is
`(p - k) mod 1024`, so it depends on the *row's* position for a fixed key, while an m16n8k16 mma's `B` operand is fixed for the whole
tile — a tile's 96 (row, head) pairs can only produce the diagonal of the (row, distance) product, and extracting that diagonal is a
cross-lane shuffle an element (6,144 shuffles a CTA-tile against the 12 KiB the materialised table costs to read). That is an
arithmetic argument, not a measurement: the epilogue fusion was not built.

## Byte-exactness

* **The 135,168-token chunk's last row:** `9cab713e14f17f1208628d1b84d374c54b2b362faa6b0a607a6a93dd8aae0eb9`
  (`raw/variants/v3-bias-135168.txt`), the same digest as the baseline engine's record.
* **The 32K and 8K prompts:** `cd885cc4f1723f693a13a89494fd3d97f6d9849287a2c8418f00ee34e9dc1ec9` and
  `d5b7951cea3ed2be7d34e01e4ded2eb75b1080c77810b54283c56c99cdb40f25` on the baseline and on every build above (`raw/variants/`).
* **The engine's attention corpus** (`gb-cuda inkling2_attn`, both shapes; `raw/engine-tests.txt`): `golden_inkling2_attn_hashes`,
  `prologue_matches_the_cpu_transcription_bit_for_bit`, `prologue_log_scaling_past_the_floor_matches_the_cpu`,
  `global_attention_matches_f64_from_the_start_and_past_the_bias_extent`, `global_attention_matches_f64_past_the_floor`,
  `local_attention_matches_f64_through_the_ring_wrap`, `row_block_size_changes_no_bit`, `partial_mode_equals_fold_mode_past_256_chunks`,
  `chunked_prefill_equals_whole_equals_serial_decode_with_neighbours`, `boundary_1020_to_1040_ring_and_page`,
  `per_visit_state_follows_the_loop_schedule`, `verify_windows_with_rejected_rows_equal_serial_replay` — 24 of 24 pass, no failure.
* **The recipe's server gates**, on a boot of `a623c38a` (defaults: `PREFILL_CHUNK=4096 SPEC=dspark PREFIX_CACHE=on VISION=on`):
  `PASS pin` (the pinned replies: the four decode prompts and the 32K, 128K and 224K prefill prompts, `raw/decode.txt`), `PASS spec`
  (drafted == serial, concurrent == solo, `raw/spec.txt`), `PASS exact-record` and `PASS exact-concurrent`
  (`raw/exactness.txt`), and the ids-level diff against the baseline engine's boot of the same configuration,
  `bench/records/2026-11-29-prefill-chunk/raw/exact-chunk4096.json`: **identical: 4 replies** (generated ids, finish reason and
  prompt_logprobs, `raw/exactness-diff.txt`, the two runs' own labels differ only by prefix-cache state).

## Results (the recipe's `prefill-sweep`: a unique prompt every pass, pass 0 discarded, medians of three)

| Boot | 8K tok/s (TTFT) | 32K tok/s (TTFT) | decode after 8K / 32K |
|---|---:|---:|---:|
| engine `9f361157` (the chunk record's 4,096 row, same configuration) | 2,580.8 (3.1742 s) | 2,380.9 (13.7631 s) | — |
| **`a623c38a` (this change)** | 2,575.7 (3.1805 s) | **2,383.8** (13.7464 s) | 109.95 / 87.628 |
| change | −0.20% | **+0.12%** | |

`raw/sweep.txt` (`PASS prefill-sweep`, `PREFILL_SIZES=8192,32768`, four passes a size, the first discarded, medians of three, a unique
prompt every pass). The two runs of the same change disagree in sign at 8K (−0.20% on the sweep, +0.09% and −0.27% on the curve's
three runs' median against the baseline's three), which is the size of the effect: **this change is at the sweep's noise floor at both
sizes, as the 1.35 ms it removes of a 1,873 ms chunk predicts (0.07%).** The opt-in `PREFILL_CHUNK=8192` (+1.7% at 32K on this
engine, the chunk record) multiplies the same kernels and was not re-measured.

## State

Server stopped after the gates (`stop: SIGTERM`, `gpu: nothing of ours`, 02:14); GPU idle under the unchanged 2,200 MHz cap
(`raw/cap-proof.txt`, never released, never raised); node 1 untouched. The engine worktree is `attn-slots` at `a623c38a` (one commit
on the pinned `9f361157`), the lab tree `lab/rexl3-attn-slots` on node-2 keeps the built test binaries and the profiles.
