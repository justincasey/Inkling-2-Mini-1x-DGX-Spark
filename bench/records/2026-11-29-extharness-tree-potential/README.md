# extharness-tree-potential: the chain's measured yield, and the statistic the tree gate needs is not in the tree (gate `extharness-tree-potential`)

Engine `9f4fcbea46ee7687f72297bf073210e8491d9640` (baseline tree; no change). **Result: fail — the gate cannot be read yet: neither the branch
statistic (the drafter's top-k per position) nor the chain's per-position counters are emitted by this engine.** ALL stays at 70.89.

## Measured: the chain's yield per category (the baseline any tree must beat)

16 prompts, four a category, from the external harness set on disk, greedy, 256 tokens, on node-1 (`raw/chain-yield.txt`, per-prompt in
`raw/tree-runs.json`):

| category | drafted | accepted | rounds | tok/round | acceptance |
|---|---:|---:|---:|---:|---:|
| prose | 891 | 367 | 653 | 1.562 | 0.412 |
| code | 1,104 | 594 | 426 | 2.394 | 0.538 |
| structured | 1,319 | 599 | 421 | 2.423 | 0.454 |
| multilingual | 566 | 226 | 794 | **1.285** | 0.399 |

Multilingual reproduces the 1.29 tok/step Main quoted for the weakest category — this is the same arithmetic on our own boot.

## Why the gate is unreadable as asked

The gate needs `P(target token in the drafter's top-k | top-1 missed)` per position. Neither half exists in this engine:

1. **The branch statistic.** The proposal takes the top-1 inside the Markov chain (`markov_in -> markov_gate -> slim_pick/slim_scan`); there is
   no per-position distribution leaving the drafter, so a top-4 dump is new instrumentation (a kernel change to emit the 4 ids and their
   probabilities per position, plus a host read a round).
2. **The chain statistic.** `/metrics` on this boot carries **513 series and not one with `position="`**. The counters exist
   (`crates/server/src/spec_metrics.rs` renders `rexl3_spec_position_{offered,verified,reached,accepted}_total` when non-zero) but this family's
   backend does not populate them, so even the chain's per-position survival — which bounds where a tree could pay — is not observable today.

## What the measurement does say about the gate

With per-position acceptance ~0.40 (prose, multilingual) and ~0.5 (code), the chance that position k is *reached* decays as ~0.4^k: the chain
dies early, so a tree's extra rows only earn at depths 1-2. The gate is `added accepted tokens / added row >= 0.18` against 3.4 ms a row and
18.7 ms a serial token; a tree can only clear it if, at the depths still being reached, the target's token sits in the drafter's alternatives
often enough to add ~0.2 accepted tokens per row. That is exactly the number the top-4 dump would give, and it is not guessable: the same
category spans 0.399-0.538 acceptance here, so an assumed branch rate would move the verdict by more than the gate's margin.

## The instrument to build next (as specified, not built)

A lab switch (`REXL3_INKLING2_TREE_DUMP=1`, inert when off) that, per verify round and position 1..8, writes the drafter's top-4 ids and
probabilities and the target's committed token; run over >= 4 prompts a category; then the coverage table `P(target in top-k)`, k = 1..4 by
position, and `P(target in top-2 | top-1 missed)`. If it clears 0.18 added tokens a row, the smallest tree `plan_trees` can price is depth-2
(one anchor, two children at position 1, one verify row extra a round), else the idea closes on the number.

## State

Server stopped; GPU idle at 2,190 MHz under the unchanged cap; node 2 untouched; worktree clean at `86b04e9a` (= `9f4fcbea`'s tree).
