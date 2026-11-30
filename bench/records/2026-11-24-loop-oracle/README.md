# loop-oracle: does exact arithmetic reproduce the engine's looping continuations? (TD-040)

Gate `loop-oracle`, node-4, CPU only (no GPU use, no server started; the cap line is in `raw/cap-proof.txt`). Engine at the pin
`59d08a9c5e9f9d3ce96ed9d2353c68b70169cc1a`: **it did not run here**; the 17 looping replies are the engine's stored greedy replies of
record `2026-11-23-final-loop-probe` (`raw/g-loop.d/loop-text.json` there; its sha256 is in `meta.json`; `raw/replies-subset.json` is a verbatim copy of the
19 entries used, and `derive_meta.py` checks that). `meta.json`, `analysis.json` and `summary.md` are built by `derive_meta.py` from `raw/` only
(arithmetic: `scripts/loop_oracle.py`, unit-tested by `tests/test_loop_oracle.py`).

## Answer

Teacher-forced on the engine's own replies, the oracle with exact-arithmetic numerics (mode `none`) picks the engine's token at 8,665 of the
8,704 positions of the 17 looping replies and at 4,336 of the 4,338 positions of their loop regions; the margin does not collapse where
the loop starts (margin top1 - top2 pooled over the replies, before the onset: median 6.16, 10th percentile 0.58; inside the loop region: median 6.52, 10th
percentile 3.23). Every disagreement of the whole record (58 of 9,728 positions in `none`, 57 in `engine`) is a near tie: the engine's token is the oracle's
rank 2 in 56 (55), never beyond rank 4, and the largest margin at a disagreement is 0.52 (0.32) logits. The emulation of the engine's lossy
choices (int8 global KV, bf16 P, fp16 GEMM inputs: mode `engine`) leaves these counts where they were. Free-running, the oracle's own greedy
continuation of three of four prompts also repeats by the probe's test (`extra19` with the engine's period, `extra15` with another period, `extra14` by the distinct 4-gram ratio before a periodic tail forms);
the fourth (`extra08`) is undecided at 300 tokens. **So wherever it was tested, the loop continuation of the Mini is what the pack gives in exact arithmetic; the engine's numerics
move individual near-tie tokens, not the loops.** What this does not separate: quantization versus model (the oracle uses the quantized pack; no
unquantized reference exists), and the residue of 0.4 to 0.6% near-tie disagreements (below).

## What ran

- Replies: the 17 prompts the probe flags as loops (distinct 4-gram ratio below 0.5, or a periodic tail), plus 2 controls it does not flag
  (`prose`, `extra00`). The five of the assignment first (`prose` control; `extra19` period 4; `extra17` period 32, late onset; `extra08` low distinct-4, no
  periodic tail; `extra15` period 61), then every other loop reply, because a forward costs about 3.6 minutes (0.4 s a token). 19 replies x 2 modes = 38 forwards.
- Prompt ids: each prompt text of `scripts/loop_probe.py` (`raw/prompt-texts.json`) tokenized with the PACK's `tokenizer.json` on node-4 (no node-1 server), and the run asserts the count equals the stored `prompt_len`
  (it exits otherwise).
- Forward: `scripts/loop_oracle.py run`: ONE oracle forward over prompt + generated[:-1] (the whole 512-token reply; every position predicted from
  the engine's prefix); `oracle/` of this branch (source sha256 in `meta.json`) with the numpy EXL3 decoder (the Rust helper `exl3dq` was neither built nor used; nothing was compiled on the node),
  the Python environment of an earlier lane read-only (Python 3.12.3, torch 2.14.1 CPU), `--workers 4 --threads 4 --weight-cache-gib 12`, `nice 19`, two processes at a time.
  The 38 forwards took 8189 s in total (136 to 260 s each).
- Modes: `none` = the oracle's exact-arithmetic policy: float64 from the stored values, bit-exact EXL3 weights, rounded only where the model itself stores a bf16 (or fp32) value; it is not an
  unrounded-everything model. `engine` = `Emulation.engine()`: kv8 + attn_bf16_p + moe_fp16 + dense_fp16 (wording in `raw/env.json`).
- Per position (generated index g, predicted from row prompt_len - 1 + g): oracle argmax (first maximum), top-1 and top-2 logits (margin = top1 - top2), rank of the engine's token (1 + the number of strictly larger logits): `raw/tables/NAME.MODE.json`.
- **Loop onset** (`loop_onset` in `scripts/loop_oracle.py`): when the reply has a periodic tail (the probe's definition, period p), the start of the maximal p-periodic suffix; otherwise the first token
  from which every 4-gram was already seen earlier in the reply ("novelty": the reply only repeats itself from there on); none when the reply still ends on a new 4-gram (`extra10` and the controls). The probe's own test (distinct 4-gram ratio of the remaining tail under 0.5)
  is degenerate as a position: a reply under 0.5 as a whole is under it from index 0. "Before" = generated indices below the onset, "inside" = from the onset on.
  Margin percentiles interpolate linearly between order statistics (numpy's default).

## Results (teacher-forced; one row per reply and mode; `analysis.json` has the rest)

| reply | kind | mode | positions | oracle argmax == engine | first difference (position: margin, rank) | onset (kind, period) | margin before: median / p10 (n) | margin inside: median / p10 (n) | argmax == engine over the whole loop region |
|---|---|---|---|---|---|---|---|---|---|
| prose | control, core | none | 512 | 499 (97.46%) | 104: 0.0103, 2 | none | 1.371 / 0.222 (512) | - / - (0) | n/a |
| prose | control, core | engine | 512 | 504 (98.44%) | 2: 0.0201, 2 | none | 1.352 / 0.205 (512) | - / - (0) | n/a |
| extra00 | control | none | 512 | 506 (98.83%) | 36: 0.0715, 2 | none | 2.143 / 0.278 (512) | - / - (0) | n/a |
| extra00 | control | engine | 512 | 506 (98.83%) | 116: 0.0704, 4 | none | 2.145 / 0.269 (512) | - / - (0) | n/a |
| extra05 | loop | none | 512 | 509 (99.41%) | 90: 0.166, 2 | 216 (novelty) | 7.131 / 0.845 (216) | 7.530 / 3.373 (296) | yes (296/296) |
| extra05 | loop | engine | 512 | 507 (99.02%) | 31: 0.081, 3 | 216 (novelty) | 7.181 / 0.925 (216) | 7.681 / 3.554 (296) | yes (296/296) |
| extra07 | loop | none | 512 | 504 (98.44%) | 14: 0.127, 2 | 212 (novelty) | 2.031 / 0.191 (212) | 7.611 / 2.202 (300) | yes (300/300) |
| extra07 | loop | engine | 512 | 501 (97.85%) | 14: 0.104, 2 | 212 (novelty) | 2.065 / 0.188 (212) | 7.621 / 2.292 (300) | yes (300/300) |
| extra08 | loop, core | none | 512 | 507 (99.02%) | 5: 0.524, 2 | 194 (novelty) | 7.391 / 1.268 (194) | 6.902 / 3.498 (318) | yes (318/318) |
| extra08 | loop, core | engine | 512 | 510 (99.61%) | 5: 0.145, 2 | 194 (novelty) | 7.726 / 1.214 (194) | 6.792 / 3.457 (318) | yes (318/318) |
| extra10 | loop | none | 512 | 509 (99.41%) | 88: 0.171, 2 | none | 10.941 / 2.102 (512) | - / - (0) | n/a |
| extra10 | loop | engine | 512 | 508 (99.22%) | 88: 0.147, 2 | none | 10.730 / 2.194 (512) | - / - (0) | n/a |
| extra11 | loop | none | 512 | 512 (100.00%) | none | 507 (novelty) | 11.430 / 2.975 (507) | 14.734 / 13.791 (5) | yes (5/5) |
| extra11 | loop | engine | 512 | 512 (100.00%) | none | 507 (novelty) | 11.307 / 2.796 (507) | 14.880 / 13.847 (5) | yes (5/5) |
| extra13 | loop | none | 512 | 512 (100.00%) | none | 259 (novelty) | 4.798 / 0.526 (259) | 6.653 / 5.558 (253) | yes (253/253) |
| extra13 | loop | engine | 512 | 511 (99.80%) | 233: 0.00924, 2 | 259 (novelty) | 4.794 / 0.503 (259) | 6.669 / 5.626 (253) | yes (253/253) |
| extra14 | loop | none | 512 | 511 (99.80%) | 4: 0.00618, 2 | 25 (periodic, p=10) | 1.673 / 0.325 (25) | 5.491 / 4.524 (487) | yes (487/487) |
| extra14 | loop | engine | 512 | 511 (99.80%) | 4: 0.00416, 2 | 25 (periodic, p=10) | 1.661 / 0.320 (25) | 5.563 / 4.599 (487) | yes (487/487) |
| extra15 | loop, core | none | 512 | 511 (99.80%) | 94: 0.00678, 2 | 29 (periodic, p=61) | 3.728 / 1.254 (29) | 7.197 / 2.602 (483) | no (482/483) |
| extra15 | loop, core | engine | 512 | 511 (99.80%) | 94: 0.0152, 2 | 29 (periodic, p=61) | 3.597 / 1.232 (29) | 7.076 / 2.634 (483) | no (482/483) |
| extra17 | loop, core | none | 512 | 511 (99.80%) | 277: 0.0508, 2 | 352 (periodic, p=32) | 3.881 / 0.385 (352) | 3.586 / 1.405 (160) | yes (160/160) |
| extra17 | loop, core | engine | 512 | 510 (99.61%) | 238: 0.046, 2 | 352 (periodic, p=32) | 3.858 / 0.466 (352) | 3.576 / 1.398 (160) | yes (160/160) |
| extra18 | loop | none | 512 | 506 (98.83%) | 13: 0.00175, 2 | 103 (periodic, p=43) | 0.970 / 0.217 (103) | 7.145 / 2.728 (409) | no (408/409) |
| extra18 | loop | engine | 512 | 509 (99.41%) | 13: 0.0242, 2 | 103 (periodic, p=43) | 0.990 / 0.195 (103) | 7.101 / 2.632 (409) | no (408/409) |
| extra19 | loop, core | none | 512 | 511 (99.80%) | 106: 0.0195, 2 | 205 (periodic, p=4) | 7.660 / 0.734 (205) | 5.828 / 4.758 (307) | yes (307/307) |
| extra19 | loop, core | engine | 512 | 509 (99.41%) | 9: 0.0459, 2 | 205 (periodic, p=4) | 7.710 / 0.822 (205) | 5.575 / 4.406 (307) | yes (307/307) |
| extra21 | loop | none | 512 | 512 (100.00%) | none | 79 (periodic, p=24) | 2.399 / 0.277 (79) | 5.472 / 2.348 (433) | yes (433/433) |
| extra21 | loop | engine | 512 | 512 (100.00%) | none | 79 (periodic, p=24) | 2.523 / 0.280 (79) | 5.477 / 2.241 (433) | yes (433/433) |
| extra22 | loop | none | 512 | 512 (100.00%) | none | 259 (novelty) | 7.858 / 2.444 (259) | 7.751 / 3.798 (253) | yes (253/253) |
| extra22 | loop | engine | 512 | 511 (99.80%) | 112: 0.095, 2 | 259 (novelty) | 7.937 / 2.564 (259) | 7.996 / 3.883 (253) | yes (253/253) |
| extra23 | loop | none | 512 | 509 (99.41%) | 67: 0.0101, 2 | 424 (novelty) | 5.832 / 0.390 (424) | 9.529 / 4.154 (88) | yes (88/88) |
| extra23 | loop | engine | 512 | 510 (99.61%) | 65: 0.21, 2 | 424 (novelty) | 5.807 / 0.369 (424) | 9.410 / 4.183 (88) | yes (88/88) |
| extra24 | loop | none | 512 | 509 (99.41%) | 12: 0.00598, 2 | 495 (novelty) | 7.357 / 1.277 (495) | 8.935 / 7.210 (17) | yes (17/17) |
| extra24 | loop | engine | 512 | 508 (99.22%) | 17: 0.318, 2 | 495 (novelty) | 7.284 / 1.269 (495) | 9.018 / 7.012 (17) | yes (17/17) |
| extra28 | loop | none | 512 | 510 (99.61%) | 36: 0.00322, 2 | 464 (novelty) | 5.493 / 0.891 (464) | 7.833 / 3.081 (48) | yes (48/48) |
| extra28 | loop | engine | 512 | 511 (99.80%) | 42: 0.000925, 2 | 464 (novelty) | 5.434 / 0.941 (464) | 7.662 / 3.077 (48) | yes (48/48) |
| extra29 | loop | none | 512 | 510 (99.61%) | 23: 0.0195, 2 | 31 (periodic, p=36) | 1.281 / 0.056 (31) | 6.383 / 3.833 (481) | yes (481/481) |
| extra29 | loop | engine | 512 | 510 (99.61%) | 23: 0.0346, 2 | 31 (periodic, p=36) | 1.265 / 0.035 (31) | 6.467 / 3.869 (481) | yes (481/481) |

"kind": loop = flagged by the probe, control = not flagged, core = one of the five of the assignment. Margins are in logits. "first difference" is the generated index, then the margin top1 - top2 there and the rank of the engine's token.

Totals (`meta.json` metrics): 9,728 positions per mode; disagreements 58 (`none`) and 57 (`engine`); 4 (`none`) and 2 (`engine`) of the 17 loop replies agree at all 512 positions; loop regions (16 replies have one): 4,336 of 4,338
positions agree in both modes, 14 of 16 regions agree completely (the exceptions: `extra15` position 94, margin 0.0068 in `none` and 0.0152 in `engine`; `extra18` position 130 in `none`, margin 0.0235, engine token at rank 4, and position 141 in `engine`, margin 0.0232).
The 2 controls: 1,005 (`none`) and 1,010 (`engine`) of 1,024 positions agree; their margins are lower (median 1.37 and 2.14, 10th percentile 0.22 and 0.28 in `none`).
The smallest per-reply median margin inside a loop region (regions of 50 positions or more) is 3.59 and the smallest 10th percentile is 1.41 (both `extra17`); the median is lower inside the region than before it in 4 of 16 replies in `none`
(`extra08`, `extra17`, `extra19`, `extra22`) and in 3 in `engine`, and nowhere does the margin inside fall to the level of the disagreements.

### Verdicts of the five replies of the assignment (all 38 are in `analysis.json`, field `verdict`)

- prose [none]: diverges at position 104 with margin 0.01029 (engine token at rank 2); 499 of 512 positions agree
- prose [engine]: diverges at position 2 with margin 0.02014 (engine token at rank 2); 504 of 512 positions agree
- extra08 [none]: diverges at position 5 with margin 0.524 (engine token at rank 2); 507 of 512 positions agree; in the loop region 318 of 318 positions agree
- extra08 [engine]: diverges at position 5 with margin 0.1453 (engine token at rank 2); 510 of 512 positions agree; in the loop region 318 of 318 positions agree
- extra15 [none]: diverges at position 94 with margin 0.006779 (engine token at rank 2); 511 of 512 positions agree; in the loop region 482 of 483 positions agree
- extra15 [engine]: diverges at position 94 with margin 0.01522 (engine token at rank 2); 511 of 512 positions agree; in the loop region 482 of 483 positions agree
- extra17 [none]: diverges at position 277 with margin 0.05082 (engine token at rank 2); 511 of 512 positions agree; in the loop region 160 of 160 positions agree
- extra17 [engine]: diverges at position 238 with margin 0.04599 (engine token at rank 2); 510 of 512 positions agree; in the loop region 160 of 160 positions agree
- extra19 [none]: diverges at position 106 with margin 0.01946 (engine token at rank 2); 511 of 512 positions agree; in the loop region 307 of 307 positions agree
- extra19 [engine]: diverges at position 9 with margin 0.04591 (engine token at rank 2); 509 of 512 positions agree; in the loop region 307 of 307 positions agree

Reading: the oracle's argmax stays on the engine's loop through every loop region except at one near tie (`extra15`, `extra18`). Where oracle and engine part before the loop (`extra08` at position 5, `extra19` at 106 in `none` and 9 in `engine`) the margin is
0.52 (`none`) / 0.15 (`engine`) and 0.0195 / 0.0459, and the engine's token is the oracle's second choice.

## Free-running oracle (not asked; added because teacher forcing keeps the engine's prefix)

The teacher-forced result says what the oracle picks after the engine's tokens. Where the two part at a near tie, a free-running oracle takes its own path, so the oracle's own greedy continuation (KV cache, one row a step; 5,500 s for 300 tokens with three runs at once, 1,166 s for 120 tokens alone;
mode `none`) was run for four prompts (`raw/freerun/`, `scripts/loop_oracle.py freerun`):

| free run (the oracle's own greedy tokens) | mode | tokens | first token that differs from the engine's | oracle periodic tail | engine periodic tail (same tokens) | oracle onset | engine onset (same tokens) | oracle distinct-4 | engine distinct-4 (same tokens) | probe's loop test: oracle / engine | oracle margin median / p10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| extra08 | none | 300 | 5 | none | none | novelty 260 | novelty 194 | 0.700 | 0.374 | no loop / loop | 6.876 / 0.975 |
| extra14 | none | 120 | 4 | none | 10 | novelty 56 | periodic 25, p=10 | 0.402 | 0.299 | loop / loop | 3.528 / 0.319 |
| extra15 | none | 300 | 94 | 13 | 61 | periodic 134, p=13 | periodic 29, p=61 | 0.434 | 0.293 | loop / loop | 5.158 / 0.742 |
| extra19 | none | 300 | 106 | 4 | 4 | periodic 248, p=4 | periodic 205, p=4 | 0.714 | 0.620 | loop / loop | 6.157 / 0.925 |

Reading (onset, periodic tail and the probe's test as defined above): `extra14`: the oracle leaves the engine's reply at token 4 (margin 0.0062) and still repeats (distinct 4-gram ratio 0.40 over its 120 tokens; the engine's 120 tokens 0.30), without a periodic tail yet.
`extra15`: the oracle follows the engine for 94 tokens, then loops with period 13 from token 134 (the engine's loop has period 61). `extra19`: the same period 4 as the engine, from token 248 (the engine's onset: 205).
`extra08`: no loop by the probe's test in 300 tokens (distinct-4 0.70 against the engine prefix's 0.37); from token 260 its tokens only repeat earlier 4-grams (40 tokens), so this run is undecided, not a counterexample.
Three of four free runs loop in the probe's sense; 300 tokens are fewer than the probe's 512, and no free run was done on a non-loop prompt.

## What is not shown

- Cause: the oracle cannot say whether the Mini's loop comes from the model or from the quantization of this pack (no unquantized reference exists); it says the quantized weights loop in exact arithmetic.
- The oracle is an independent implementation of the same model semantics (HF eager and vLLM reading, tests in `oracle/tests`); an error both the engine and the oracle share would not show here.
- The residue: 58 (57) of 9,728 positions disagree in both modes, always near ties; emulating the engine's three lossy kernel choices does not reduce the number (57 against 58), so the residue is not explained by them. The engine replies were generated with the speculative drafter on (see the probe's record); that was not examined.
- Free runs: four prompts, 120 to 300 tokens, mode `none` only; the 13 other loop prompts and the non-loop prompts were not free-run.
- Teacher forcing compares one step at a time against the engine's own prefix; it cannot show that the oracle would reach a loop from the prompt (the free runs address that for four prompts).

## Node footprint

node-4, `/home/spark/inkling-2-mini-1x-dgx-spark/lab/loop-oracle/`: 2.8 MiB (`tables` 1.7 MiB, `oracle` 836 KiB, `freerun`, `logs`, the run scripts); a forward keeps only its logits in memory, so there were no large intermediates to delete. No process left; GPU idle; the cap untouched. `rm -rf` of that directory is the whole cleanup.

## Reproduce

`scripts/gpu_cap.sh <node-4>`; copy `oracle/`, `scripts/loop_oracle.py`, `raw/replies-subset.json` (as `loop-text.json`) and `raw/prompt-texts.json` to the node; `raw/run-none.sh NAME...` and `raw/run-engine.sh NAME...` (the paths in them are the node's);
`raw/run-freerun.sh MODE N NAME` (as kept it has `--workers 6 --threads 3`, the setting of the three 300-token runs; `extra14` ran alone with `--workers 8 --threads 4`; the later batches of replies used the same run scripts with `prompt-texts2.json` / `prompt-texts3.json`, subsets of `raw/prompt-texts.json`); collect `tables/`, `freerun/`, `logs/` into `raw/`; `python3 derive_meta.py`; `python3 scripts/check_record.py loop-oracle --root . --engine <engine tree> --need-engine`.
