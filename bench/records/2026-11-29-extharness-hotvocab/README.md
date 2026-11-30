# extharness-hotvocab: the draft hot vocabulary — measured inputs, not implemented (gate `extharness-hotvocab`)

Engine `9f4fcbea46ee7687f72297bf073210e8491d9640` (the baseline tree; nothing changed). **Result: fail — the mechanism is sized from measured
numbers and the edit is not in the tree.** ALL stays at the baseline 70.89.

## The cost it can move, measured

The drafter's Markov head ends each proposal with the *folded* unembed (`fold_W` bf16 `[201,088][256]` = 103.0 MB, `mini.rs:26-29`), read once a
proposal: **`linear_kernel` grid 1571, 1 launch, median 1,507.78 us of the 3,249.5 us proposal** (68.3 GB/s — this read is not at the node's
240 GB/s). Restricting the read to the hot N columns is linear in N (`raw/fold-read.txt`):

| list | bytes read | read time | step saving |
|---:|---:|---:|---:|
| 32K | 16.3 MB | 0.239 ms | −1.269 |
| 64K | 32.8 MB | 0.478 ms | **−1.030** |
| 96K | 49.2 MB | 0.717 ms | −0.791 |
| 128K | 65.5 MB | 0.956 ms | −0.552 |

At the scout's 64K the item is worth **≈1.0 ms of step** for us — not the 2.3 ms their 39.8 → 37.5 ms move implies (their head is read at a
different size/rate; ours is one 103 MB read at 68.3 GB/s, and 64/201 of that is 0.48 ms). Combined with item 3's −0.36 ms the pair gives
≈1.4 ms of the 2.41 ms that 76.8 needs: 70.89 x 31.22/(31.22 − 1.39) ≈ **74.1**, short. Item 4's acceptance lever would have to carry the rest
(and it scales the numerator, not the denominator).

## What implementing it needs (in order)

1. **The list, from our corpus.** Run the *current* drafter over the 73 harness prompts (or our four kinds), count the drafted-token frequency
   (not the target's: the pick is the Markov head's), rank, keep N. That needs a pick counter in the drafter path — there is none today (the
   `rexl3_spec_position_*` series counts acceptance per position, not the picks' distribution).
2. **A compacted fold at load**: gather the hot rows of `fold_W`/`fold_b` into an N-row buffer (a device-to-device row copy), plus the
   index map from the restricted argmax back to vocabulary ids.
3. **The step's argmax over the N candidates**, and the fallback: the *verification* path is the target's own full head and is untouched (so the
   accepted tokens, and therefore the replies, stay byte-identical); the fallback must also cover every non-greedy request, where a draft pick
   outside the list would be a forced rejection.
4. **The coverage measurement before trusting it**: per-prompt acceptance on the 73 prompts, and multilingual per prompt (our weakest category,
   1.29 tok/step) — the scout's 64K list covers German 96.9 %, Polish 98.6 %, Chinese 98.7 %, so up to ~3 % of drafts are forced rejections
   there; prefer 96K/128K if multilingual loses more than ~5 %.

## Why it is not in the tree

The prerequisite (1) is a corpus instrumentation pass this session did not have left after the three prior items, and an unmeasured hot list
would trade a known negative (the current proposal, 2.21 tok/step) for an unknown one. The measured size of the prize (≈1.0 ms at 64K) and its
ceiling are recorded here so the next item starts from the numbers rather than the scout's 2.3 ms.

## State

No engine change; worktree clean at `86b04e9a` (= `9f4fcbea`'s tree) on `glue-fusion`. Server not started; GPU idle at 2,190 MHz under the
unchanged cap; node 2 untouched.
