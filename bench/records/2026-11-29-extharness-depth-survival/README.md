# extharness-depth-survival: the gap is draft depth, not the drafter's accuracy (gate `extharness-depth-survival`)

Engine `9f4fcbea46ee7687f72297bf073210e8491d9640` (baseline tree; no change). **Result: fail (no change shipped) — but the measurement settles
Main's (a) vs (b): it is (a), the depth/budget policy.** Four prompts a category, greedy, 256 tokens, on node-1.

## Measured (raw/depth-table.txt, per-prompt in raw/tree-runs.json)

| category | drafts/round | accept per offered draft | tok/step | rounds |
|---|---:|---:|---:|---:|
| prose | **1.36** | 0.412 | 1.562 | 653 |
| code | 2.59 | 0.538 | 2.394 | 426 |
| structured | 3.13 | 0.454 | 2.423 | 421 |
| multilingual | **0.71** | 0.399 | 1.285 | 794 |

Per prompt the spread is wide: prose 0.70-2.30 drafts a round, multilingual 0.18-1.26 (one prompt drafts on 18 % of rounds), code 1.51-3.33.

## The comparison that decides it

The catalogue's stock profile for the same drafter class — acceptance 0.57 / 0.29 / 0.14 / 0.08 by position over 7 offered — is
1.08 accepted a round, i.e. **0.154 accepted per offered draft**. Ours is **0.399-0.538 accepted per offered draft**: our drafter is
2.6-3.5x *more accurate per draft* than the stock profile, and still yields fewer tokens per step because **we offer 0.71-3.13 drafts a round
where the stock offers 7**. So the deficit is not the integration (the taps, embed_norm and softcap are all matching by construction here and
our per-draft accuracy confirms it) — it is that the round's draft-depth policy asks for 1-3 drafts, and on multilingual often for none.

Consequence: the fix is the budget/depth policy, and it is exact — the target verifies every row. A depth-4 on prose (Main's target) is the
first thing to try. What it buys is *not* measurable from this data alone: our survival beyond the offered depth is unknown, so an estimate has
to borrow a decay shape (with the stock's ~0.5 per position applied to our 0.41 first-position accuracy: 0.41 + 0.21 + 0.10 + 0.05 = 0.77 a
round -> 1.77 tok/step on prose against 1.56 today, +13 %; that arithmetic is labelled an estimate, not a measurement).

## What is still missing, precisely

Per-position survival (`P(accept at position k | reached k)`) is not emitted: `/metrics` on this boot has 513 series and **none with
`position="`**. The machinery exists — `gb_spec::stats::SpecStats` (with `AcceptCurve`, per mode and stream count) is held by the engine
(`crates/engine/src/lib.rs:945,1162`) and `crates/server/src/spec_metrics.rs` renders `rexl3_spec_position_*` from it — but this family's round
never feeds it. Wiring that (a lab-only counter of drafted positions and verified rows) is the next instrument, and it is what tells depth 4 from
depth 7 without borrowing a decay shape.

## State

Server stopped; GPU idle at 2,190 MHz under the unchanged cap; node 2 untouched; worktree clean at `86b04e9a` (= `9f4fcbea`'s tree).
