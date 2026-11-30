# dflash2-prose-depth: the 8-bit draft on prose, per depth (gate `dflash2-prose-depth`)

Engine `65e4e6b0` (`dq8`), node-2, 2,200 MHz cap, TP1, bootstrap profile. Instrument: the one-process harness
(`dflash2_mini_acceptance`) with **only the prose prompts** (`DFLASH2_ONLY=prose`, 3 prompts, 171 blocks) — its `DFLASH2_DEPTH` table
is a forced-depth sweep already, so no engine knob was needed for these numbers.

**Result: pass (measurement).** The 8-bit draft moves the prose column **+2.7 tok/s at depth 3 and +2.2 at depth 5** over the as-stored
draft on the same harness, with the proposal 5,981 → **4,343 us**, and prose position-1 acceptance **0.7602 → 0.7485 (−0.0117, inside
0.03)**.

## Prose, per depth (the harness's model: measured window + measured proposal + its own survival)

| depth | as stored (bf16) | **8-bit** | delta | proposal (bf16 / 8-bit) |
|---:|---:|---:|---:|---:|
| 1 | 72.8 | **77.6** | +4.8 | 5,981 / 4,343 us |
| 2 | 80.2 | **86.5** | +6.3 | |
| **3** | 84.1 | **86.8** | **+2.7** | |
| 4 | 81.3 | 74.6 | −6.7 (window sample, see below) | |
| **5** | 82.0 | **84.2** | **+2.2** | |
| 6 | 79.4 | **83.2** | +3.8 | |
| 8 | 77.6 | **80.1** | +2.5 | |

`raw/prose-q0.txt`, `raw/prose-q8.txt`; a second sample of both precisions is `raw/prose-q0-run2.txt`, `raw/prose-q8-run2.txt`.
**Depth 7 is not in the sweep** (the harness's window table is 1..6 and 8); depth 8 stands in
for it. **The depth-4 row is noise, re-sampled and confirmed**: the 8-bit column read 74.6 on the first run and **84.5 on the second**, with
the same tokens a round (3.047) in both — the sweep's per-depth figure carries a few tok/s of run-to-run spread at that point (d3 86.8
then 88.0, d5 84.2 then 85.1), and the first sample's 74.6 was the outlier. bf16's depth-4 row is stable (81.3 twice). The anomaly
line in the table above is that outlier, not an effect; the proposal is the only thing the quantisation changes and it is 1.64 ms
cheaper at every depth.

These are the *harness's* numbers, not `bench.py`'s: the harness has no HTTP, no batching and its own window measurement (26.6-27.1 ms
at depth 3 against the serving table's 34.1), which is why the absolute figures are above the 70-72 / 78-81 the board arithmetic
predicts. What transfers is the **delta** and the proposal: −1.64 ms of proposal buys +2 to +6 tok/s of prose depending on depth.

## Prose acceptance (the gate)

| position | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| bf16 | 0.7602 | 0.7385 | 0.7500 | 0.7639 | 0.8000 | 0.8409 | 0.8108 |
| 8-bit | 0.7485 | 0.7422 | 0.7579 | 0.7639 | 0.8000 | 0.8409 | 0.8108 |

p1 **−0.0117** (inside the 0.03 bound); p2 +0.004, p3 +0.008, and p4..p7 identical (the later positions are only reached when the
earlier ones were accepted, so they are the same blocks).

## The forced-depth knob for the served measurement, and the merge

The engine has **no forced-depth control** (`grep` over the tree: no `REXL3_*DEPTH`; the planner's depth comes from the round budget
and the drafter's survival curve, `crates/engine/src/lib.rs`). For the served `bench.py` prose cell one is needed; the switch I propose
for the merged build is **`REXL3_DRAFT_DEPTH=<n>`**, read where the planner clamps the round's depth (one `if let Ok(n) =
std::env::var("REXL3_DRAFT_DEPTH")` after the budget's pick, clamping `n` to `1..=block-1`), so both lanes and the board share one knob.

Merge order (as asked): the integration lane's branch carries the pick + the survival curve; this lane's commits are `0712c6d8`
(weights packed from the pack), `1442de96` (taps index visits), `19109d6f` (the plan's drafter subtraction), `5be42fb5` (the head cost
table), `093224e7` (the fp4 bandwidth kernel) and `65e4e6b0` (the narrow-shape note) — cherry-pick them in that order (they are on
`db812088`, which is the wiring commit the pick builds on), then `REXL3_DRAFT_DEPTH` lands once in whichever lane writes it. Nothing
here flips a default: `SPEC=dspark` stays, `DRAFT_QUANT=bf16` stays.

## State

No engine change; `dq8` clean at `65e4e6b0`; no server started; GPU idle under the unchanged 2,200 MHz cap; node 1 untouched.
