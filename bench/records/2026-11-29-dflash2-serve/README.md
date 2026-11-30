# dflash2-serve: the trained DFlash2 draft in the serving path (gate `dflash2-serve`)

Engine `d1d4620e` (lab build of the `59d08a9c` lineage), node-1, GPU capped at 2,200 MHz, TP1, greedy. `SPEC=dflash2 DRAFT_QUANT=bf16
PREFIX_CACHE=off`, depth 3 fixed as the control, the draft loaded from `incoai/Inkling-2-Mini-DFlash2` @ `4f9088ea` (990 MB bf16, 81
tensors, 5 layers, block 8, mask 200,056). Raw: `raw/`.

## Verdict

**The draft runs in the serving path and changes no byte, and on this harness it is not faster than the pack's own drafter.** 73 of 73
harness prompts produce identical ids under the trained draft, under the pack's drafter and with no speculation at all; the 3,687-token
request reproduces the pinned `text_sha256 0f82aca6…`. But the served round costs 37.5 ms for 2.525 tokens where the phase-A sweep priced
31.2 ms for 2.49, so the harness reads **70.2 tok/s median (69.7 geomean, 68.5 aggregate)** against the estimate's ~87 and against the
pack's drafter's **68.7 / 70.9 / 68.8** on the same boot shape: a difference the harness cannot resolve (−1.69 %, MDE 80 % 5.3 %, and the
two arms ran in different sessions).

## The harness (external, full mode, 73 prompts x 256 tokens, c=1, T=0, effort low)

| category | n | dflash2 d3 median tok/s | dspark median tok/s | dflash2 tok/step | dspark tok/step | dflash2 step ms | dspark step ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| agentic | 12 | 74.0 | 77.2 | 2.757 | 2.724 | 36.7 | 34.6 |
| code | 14 | 73.3 | 87.0 | 2.589 | 2.893 | 35.9 | 33.5 |
| longctx | 9 | 71.1 | 78.7 | 2.684 | 2.898 | 37.4 | 35.4 |
| multilingual | 8 | 52.7 | 56.1 | 1.862 | 1.266 | 35.6 | 22.4 |
| prose | 18 | 67.8 | 59.0 | 2.429 | 1.530 | 35.7 | 25.9 |
| structured | 12 | 74.3 | 72.5 | 2.727 | 2.319 | 36.2 | 32.6 |
| **ALL** | 73 | **70.2** | **68.7** | 2.525 | 2.179 | 36.09 | 31.49 |

Geomeans over prompts: dflash2 69.7 [67.3, 72.1], dspark 70.9 [67.6, 74.3]; token-weighted aggregates 68.47 and 68.78. Paired over the 73
prompts: **−1.69 % [−5.20, +1.96], p = 0.36, cross-session** — no detectable difference, and the per-category split explains why: prose
**+12.5 %** (the trained draft's survival on prose is far above the Markov head's 0.15-0.3 acceptance), code **−8.75 %**, longctx
**−8.8 %**, agentic **−6.0 %**, multilingual **−5.7 %**, structured −0.3 %. Output identity: 73/73 identical, so the tok/s verdict is the
step-time verdict.

## Why the estimate was wrong (measured, not argued)

`REXL3_ROUND_TRACE=1`, the 3,687-token prompt, 4-row rounds (anchor + 3 drafts):

| phase | us |
|---|---:|
| commit + absorb into the draft's ring | 69 |
| proposal (block + 7 head rows, host readback) | 6,893-6,943 |
| verify window (4 rows) + tail | 30,539-30,724 |
| **round** | **36,449-37,495** |

The phase-A sweep priced the 4-row window at 28.85 ms and the proposal at 5.96; the served round pays 30.5 and 6.9. 2.525 tokens a 37.5 ms
round is 67 tok/s at one stream, which is what the harness's median step time says. The proposal is at its bf16 floor (963 MB of draft
weights at ~240 GB/s is 4.0 ms, the 6-bit head over 7 rows 1.8), so the only lever left is the draft's own form: the 8-bit path halves
the weight read and is not usable yet (`2026-11-29-dflash2-pbc`, acceptance 0).

## Exactness

- **`PASS spec`** (`gates.py spec`, 5 prompts serial + 4 concurrent): identical ids for every pair, acceptance 0.578, 2.717 tokens a round,
  424 rounds over 1,244 drafts. `raw/spec-gate.json`.
- **The 3,687-token request**: with the draft, 114 drafted / 89 accepted over 38 rounds (0.781, 3.37 tokens a round), and on a `--spec
  none` boot 127 rounds at 1.008 — **the same 128 ids and the same `text_sha256 0f82aca6…`**, which is also the pinned value the earlier
  records carry (`2026-11-29-glue-fusion`, `-moe-occupancy`).
- `bench pin` itself is not runnable here: it refuses any engine that is not `REXL3_COMMIT` (`59d08a9c`), and the draft only exists on the
  lab build. The 3,687-token pair above is the pin's own property on this engine, measured rather than asserted.

## The isolated quantisation check (phase A)

`draft_quantised_linear_matches_bf16` was built by the previous phase and never run. It was broken, not the kernels: its generator fed
xorshift64's top 24 bits as a magnitude (up to 1.3e5), the fp16 output every block-scaled projection writes saturated, and cos was NaN on
45,736 of 55,296 elements. With the input at the magnitude an RMS-normed row has (±1):

| quant | cos vs bf16 | relRMS |
|---|---:|---:|
| E4M3 + E8M0 per 32x32 tile | 0.999644 | 2.67e-2 |
| E2M1 + E8M0 per row x 32 | 0.992964 | 1.18e-1 |

So `2026-11-29-dflash2-pbc`'s zero acceptance is a defect in the draft's quantised **wiring**, not in the kernels, and phase E starts from
a kernel that is right.

## What ships

- `--spec dflash2` (engine `SpecMode::Dflash2`) over the same four taps as the pack's drafter, one `RankDraft` enum over one tap buffer, the
  same `feed_drafter` commit/absorb path; the block's noise rows go through the TARGET's embedding module (its f32 `embed_norm` gamma), and
  the plan is priced with the measured DFlash2 round.
- `SPEC=dflash2 DRAFT_QUANT=bf16|8|4 DRAFT_DIR=…` in the recipe, `print-serve` fail-closed (no draft directory, any prefix cache with
  dflash2, a quantisation with another SPEC), `.env.example`, README, `docs/DECISIONS.md`, 9 refused combinations and 5 mapped ones in
  `tests/test_recipe.sh`.
- The default stays `SPEC=dspark`: this record does not justify flipping it (no detectable speed win; a real prose win and a real code
  loss).

## Not done

- **The budget-driven depth is not measured.** The plan policy hit `DraftCost`'s refusal of a 0 ms head row; `3e4f6e5c` fixes the table
  (the head carries the model's 1 us floor) and was committed but not rebuilt inside this item's budget. The fixed-depth-3 run is the only
  served measurement, and the round trace above is what the planner must reproduce.
- **The rings are not in the prefix-cache snapshot**: with dflash2 a cache is refused by name; a restore would otherwise draft on a stale
  ring.
- **No chained round**: the DFlash2 proposal reads its picks on the host, so `chain_round` declines and the engine runs propose-then-window
  (the same launches in the same order; replies unchanged).

## State

Server stopped; GPU idle at 2,184 MHz under the unchanged 2,200 MHz cap; node 2 untouched.
