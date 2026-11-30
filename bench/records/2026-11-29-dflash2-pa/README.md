# dflash2-pa: the block drafter's forward, acceptance and cost on node 1 (gate `dflash2-pa`)

Engine `90b89271` (lab build of the pinned `59d08a9c` lineage), node-1, GPU capped at 2,200 MHz, TP1, greedy. The draft is
`incoai/Inkling-2-Mini-DFlash2` @ `4f9088ea` (990 MB bf16) on the real target pack. Raw: `raw/phase-a.log`.

## Verdict

**The forward is right and the acceptance is measured: per-position survival 0.68-0.74 on generated text, 3.17 tokens a round at
depth 8 and 2.49 at depth 3, for a proposal of 5.96 ms (bf16) and an 8-row verification window of 38.7 ms.** At bf16 the best depth
(3) is ~80 tok/s against the drafter's 31.96 ms/2.18-token step today — the draft pays even unquantised, and the 8-row round's
44.6 ms is what the depth policy has to be chosen against, not assumed.

## Acceptance per position (conditional on the prefix matching), 16 prompts, 5,008 blocks

| category | pos 1 | 2 | 3 | 4 | 5 | 6 | 7 | tokens/round |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| prose | 0.710 | 0.697 | 0.731 | 0.759 | 0.776 | 0.798 | 0.770 | 3.36 |
| code | 0.793 | 0.779 | 0.795 | 0.784 | 0.801 | 0.798 | 0.763 | 4.03 |
| structured | 0.748 | 0.735 | 0.697 | 0.702 | 0.724 | 0.709 | 0.699 | 3.38 |
| multilingual | 0.464 | 0.475 | 0.504 | 0.504 | 0.529 | 0.460 | 0.176 | 1.90 |
| all | 0.679 | 0.694 | 0.715 | 0.731 | 0.757 | 0.761 | 0.736 | 3.17 |

Four prompts a category, each a real prompt (31-128 tokens) plus 320 tokens the target generated itself; the draft proposes at
every generated position from the taps of the target's teacher-forced pass over that text. tokens/round is `1 + sum of the prefix
products`. Against the drafter's 1.56 / 2.39 / 2.42 / 1.29 tokens a step (prose / code / structured / multilingual,
`2026-11-29-extharness-depth-survival`) this is 2.15 / 1.69 / 1.40 / 1.47x per round.

## Cost

| what | measured |
|---|---:|
| proposal (bf16, 784 MB streamed + the 6-bit head over 7 rows) | **5,958 us** median of 5,008 |
| 8-row verification window on the target | **38.65 ms** median of 80 |
| window, 1 / 2 / 3 / 4 / 5 / 6 / 8 rows | 18.4 / 22.3 / 25.2 / 28.9 / 31.6 / 34.1 / 38.5 ms |

tokens a round at the measured survival and tok/s with a bf16 proposal:

| rows | window ms | tokens/round | tok/s |
|---:|---:|---:|---:|
| 1 | 18.42 | 1.68 | 68.7 |
| 2 | 22.34 | 2.15 | 76.0 |
| 3 | 25.24 | 2.49 | **79.7** |
| 4 | 28.85 | 2.73 | 78.5 |
| 5 | 31.63 | 2.92 | 77.7 |
| 6 | 34.13 | 3.06 | 76.4 |
| 8 | 38.45 | 3.17 | 71.3 |

The reference point is the running drafter: 2.179 tokens a 31.96 ms step (68.2 tok/s). **The measured optimum is depth 3 at
79.7 tok/s with the bf16 draft**; depth 8 is already behind it on this target, whose 8-row window costs 38.5 ms.

## The two things that had to be right, both measured

1. **The noise embedding is the target's `embed_norm`-ed embedding.** The reference block embeds `[anchor, MASK x 7]` from the
   target's input-embedding module; that module normalises (gamma `embed_norm.weight`). Feeding the checkpoint's raw embedding
   table gave **0.03 acceptance at position 1** and top-16 containment 0.19; the normalised table gives **0.65 and 0.81** on the
   same blocks. Without this the forward looks like a tap bug (a hit only at position 1, chance after it).
2. **The forward is the reference's, bit for bit.** The engine's f64 reference (`dflash2::cpu::block_forward`, driven with the
   same weights, taps and block) and the official model code (torch, fp32) produced state rows with **cos 1.000000 on all seven
   rows**; the taps are the engine's own `hidden[5], hidden[23], hidden[41], h_final` planes (the same four the drafter's `tap_of`
   fills), and moving them by one visit (`hidden[6/24/42]`) or to `hidden[48]` left acceptance at ~0, so the plane mapping is not
   a free parameter.

## What ships

- `DraftGeom::INKLING2_MINI` (hidden 2,304, inter 6,912, mask 200,056, bidirectional, rope 1e4, four taps, codebooks over 201,024
  rows), `DraftGeom::tap_layers` as a slice, the codebook width as its own field, and the head's top-k over `vocab` valid columns
  of rows `head.n` apart (`glue::topk_valid`) — the Mini's head is padded to 201,088.
- `Draft::load_geom` / `load_geom_quant` and the lab test `crates/model/tests/inkling2_loop_dflash2.rs`, which is the whole
  method above: generate, teacher-force, dump, absorb, propose, compare, time.
- Not in this record: anything behind `--spec` (the family integration), and the quantised draft (see the next record).

## State

Server never started. GPU idle at 2,190 MHz under the unchanged cap; node 2 untouched. Engine worktree clean at `90b89271`.
