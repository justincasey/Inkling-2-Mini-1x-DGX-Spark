# dflash2-hotvocab-rangecap: the four-range cap is a policy guard, not a structural limit (gate `dflash2-hotvocab-rangecap`)

Engine `65e4e6b0` (`dq8`), node-2. **Answer: the cap is real in code but not in cost — it is one comparison, and the machinery behind it
is sized by total columns, so 32/64 ranges cost the same as 4.** The hot list becomes expressible; nothing else was built or claimed here.

## The cap, and why it is not a cost

`crates/model/src/draft.rs::vocab_strips` (source in `raw/vocab-strips-source.txt`): ranges are widened to 128-column strips, sorted and
merged, and then

```rust
if merged.is_empty() || merged.len() > 4 || strips < 64 { Err(...) }
```

That `> 4` is the whole cap: a **policy parameter** in a validation block, with the 64-strip floor as the only structural companion (it
is there because the decode kernel's K split changes below 64 strips). The merge loop itself is generic over any number of ranges.

The cost behind it is in `crates/cuda/src/exl3_linear.rs::select_strips_timed`, and it is **sized by the total strips kept, not by the
number of ranges**: `kept: usize = ranges.iter().map(|&(lo, hi)| hi - lo).sum()`, then the trellis/svh/bias buffers are allocated by
`kept` and one strip-copy pass runs — once, at boot. Thirty-two ranges of 1,024 columns therefore cost exactly what four ranges of
8,192 do, plus 28 extra loop iterations at boot (microseconds, once).

And the restricted head is **one compacted matrix**, not one launch a range: `restrict_vocab` builds `w` (the selected strips, one
`[kept*128, 256]` EXL3 weight) and the proposal runs a single gemm over it. So the per-proposal cost is proportional to the kept columns
only — the measured **7.5 us per 1,000 columns** (head 1,502 us for 201,088, `2026-11-29-dflash2-propose-range`) — i.e. a 64K list is
**~0.48 ms, one launch**, a 32K list 0.24 ms, and the 64K proposal goes 4.43 → **~3.41 ms**.

## What that unblocks, unchanged from the earlier scoping

One line (`merged.len() > 4` → the intended maximum, 32 or 64, with the error message) makes a token-list-shaped hot vocabulary
expressible; the earlier coverage work stands: a corpus of ~1M tokens a language split build/held by document, a unigram list at
32K/64K, per-language held-out coverage and the out-of-list rate before any speed claim, then the acceptance against the full head. The
4-block lists measured before (`2026-11-29-dflash2-hotvocab`: 72-93 % coverage at 64K-128K) were capped by this guard, not by the data.

## The owner's guardrail, applied to this finding

**Can the cap be raised without touching target-side code or the reply path? Yes — and it needs neither.** The comparison lives in
`crates/model/src/draft.rs::vocab_strips`, which is draft-side by construction:

* its only caller is `Draft::restrict_vocab` (the draft's own module), which *reads* the target's `Exl3Weights` and builds its **own
  copy** of the selected strips (`select_strips_timed`: fresh `trellis`/`suh`/`svh`/`bias` buffers, a strip-copy pass). The target's
  head object is read, never written;
* the shared EXL3 code needs **no** change: `select_strips_timed` has no range-count guard at all (only `kept >= 64` and
  ascending/disjoint ranges), so the cap is the one comparison in `vocab_strips` and nothing below it;
* the proposal path that consumes the restricted head is the draft's own (`SubHead`/`remap_ids`, `propose_batch_scored`), and the target
  verifies every draft, so **the emitted bytes are unchanged by construction** — the list can move a proposal and not a reply.

**Not blocked.** What is not yet done, and is therefore not claimed: the list itself and the gate that must run with it —
**73/73 identical + `PASS spec`** (against the pack-drafter arm and vs serial) and the **acceptance delta ≤ 0.03 at p1**. No number in
this record or the earlier hot-vocabulary records is a speed claim for the list: the 4-range coverage study measured coverage only, and
the head's 1.50 ms / 7.5 us-per-1,000-columns figures are the *full* head's attribution, not a restricted head's.

Nothing in this item proposes or touches sampling, effort, temperature, verify width, near-tie handling, seeding or depth forcing; the
list would be built from a generic multilingual corpus, held out from the measurement, never from the evaluation prompts or their
outputs. The prose claim stands where it was (70.9): the head cost stays 1.50 ms until a list is wired and gated.

## State

No engine change (the finding is a code reading with the source quoted); `dq8` clean at `65e4e6b0`; no server started; GPU idle under
the unchanged 2,200 MHz cap; node 1 untouched; nothing default-flipped.
