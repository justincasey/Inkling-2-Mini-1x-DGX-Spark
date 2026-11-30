# dflash2-hotvocab-list: the list is built, wired and exact — and the 64K sizing fails the coverage gate, because a list can only keep whole 128-column strips (gate `dflash2-hotvocab-list`)

Engine `a5cd93db` (`dq8`), node-2, 2,200 MHz cap, `SPEC=dflash2` depth 3 fixed, `PREFIX_CACHE=off`. **Result: fail at the requested
64K–128K sizes** — at 64K the list covers 81–90 % of held-out text a language (gate: 95 %), at 128K German 93.7 % and Polish 94.7 %.
The smallest list that does meet 95 % a language is **147,456 columns in 166 ranges (a "144K" list)**, and it saves **0.41 ms a
round** (head 1.50 → ~1.09 ms), not the ~1 ms the 64K sizing promised. Everything else is delivered and measured: the range cap is
raised in both places it was enforced (a policy check and a CUDA kernel's parameter struct), `REXL3_DRAFT_HOTVOCAB=<file>` wires a
list into the DFlash2 draft, the restricted head is **bit-exact** (73/73 harness replies identical with the list on and off,
`PASS spec`), p1 acceptance moves **−0.0101** (gate: ≤ 0.03), and the step falls 36.07 → 35.63 ms.

## 1. The corpus (generic, held out by document, zero eval overlap)

Public `wikimedia/wikipedia` through the datasets-server rows API, `20231101.{en,de,pl,zh}`, whole articles, tokenised by the pack's
own `tokenizer.json` (the file the server loads; vocab 200,058, model 201,024, head 201,088 columns). Split **by document**, a
deterministic shuffle then each document to the lighter half. Raw text and ids are on node-2 at `~/hotvocab/corpus/`
(`<lang>.docs.jsonl`, `<lang>.build.ids.json`, `<lang>.held.ids.json`).

| language | docs | build tokens | held tokens | distinct types (build) |
|---|---:|---:|---:|---:|
| en | 400 | 1,286,560 | 1,291,844 | 38,491 |
| de | 400 | 1,271,623 | 1,274,883 | 33,720 |
| pl | 991 | 1,200,396 | 1,215,778 | 25,673 |
| zh | 400 | 1,373,963 | 1,369,363 | 16,488 |

**Eval overlap: 0 dropped of 2,191 documents** (`raw/eval-overlap.txt`). The check is a set test against the spec gate's nine
requests (the five texts of `bench/tools/exactness.py` and the 70k frame, with the four concurrent re-requests) and every string of
the external harness's prompt files: 295 prompt texts, 2,593 distinct prompt sentences; a document is dropped when it contains a
whole prompt verbatim or a prompt sentence of 16+ characters verbatim. None does. The list is never built from a prompt or a reply.

## 2. The coverage table — and why the strip granularity, not the list idea, is the limit

Selection uses the build halves only (per-language token share, averaged, max-min reweighted so no language's corpus size or ease
decides the list); held halves are read only for the report. A list is a set of whole 128-column strips, because that is what
`Draft::restrict_vocab` keeps and what the head's device cost is proportional to.

| size | cols | ranges | held en | held de | held pl | held zh | out en | out de | out pl | out zh |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32K | 32,768 | 89 | 0.8162 | 0.7118 | 0.6975 | 0.7612 | 0.1838 | 0.2882 | 0.3025 | 0.2388 |
| 64K | 65,536 | 164 | **0.8974** | **0.8141** | **0.8127** | **0.8839** | 0.1026 | 0.1859 | 0.1873 | 0.1161 |
| 96K | 98,304 | 179 | 0.9473 | 0.8830 | 0.8919 | 0.9399 | 0.0527 | 0.1170 | 0.1081 | 0.0601 |
| 128K | 131,072 | 168 | 0.9789 | **0.9370** | **0.9471** | 0.9719 | 0.0211 | 0.0630 | 0.0529 | 0.0281 |
| **144K** | **147,456** | **166** | **0.9868** | **0.9579** | **0.9686** | **0.9828** | 0.0132 | 0.0421 | 0.0314 | 0.0172 |
| free-form top-64K *types* | — | — | 0.9893 | 0.9941 | 0.9960 | 0.9960 | — | — | — | — |

`raw/coverage.txt`, `raw/coverage.json`, `raw/ranges-64k.txt`, `raw/ranges-144k.txt`. The gap between the last two rows is the whole
finding: the 64K most frequent **types** cover 99 % of every language, but they occupy **1,538 of the head's 1,571 strips**, so a
strip-aligned list cannot hold them without keeping ~197K columns; a free-form token list is not expressible through
`vocab_strips`, which is the mechanism the draft has. Uniform 1,024-column windows and a finer language-weight grid were both tried
(`tools/explore_minmax.py`); neither reaches 95 % at 128K, and German's own top-1,024 strips bound it at 95.5 %.

**Gate: ≥ 95 % a language at 64K, else 96K/128K — not met.** The smallest list that meets it is 147,456 columns (144K). That is
outside the requested ladder; it is reported as the measured answer, not substituted for it.

## 3. The cap, which is three caps

1. `crates/model/src/draft.rs::vocab_strips` refused `merged.len() > 4` — a policy check with no cost behind it
   (`select_strips_timed` is sized by the kept columns; each range is one extra boot loop iteration). Now `MAX_VOCAB_RANGES = 256`;
   the test checks both sides: 256 disjoint runs pass, 257 are refused by name, four wide ranges still pass, and fewer than 64
   strips is still the K-split error.
2. `crates/cuda/src/dflash2.rs::remap_ids` asserted 1..=4 id ranges — **the only structural one.** Its kernel
   (`crates/cuda/csrc/dflash2.cu`) carried `int cum[5]`/`int base[4]` in the launch parameter block and refused
   `n_ranges > 4` (`the engine failed: … 1 to 4 id ranges`, the first 64-range boot). `MAX_ID_RANGES = 256` (2 KB of parameters,
   same linear walk), and the test maps 8 narrow runs past four.
3. Nothing else: `select_strips_timed` has no range-count guard (re-verified here).

The two constants are documented as a pair (`Draft::MAX_VOCAB_RANGES` ↔ `dflash2::MAX_ID_RANGES`); the lists here need 166–179.

## 4. The switch (no default change)

`REXL3_DRAFT_HOTVOCAB=<path>`: a file of `lo hi` (or `lo-hi`) token-id ranges, one a line, `#` comments and blank lines
skipped. `costs::DraftVocab::hotvocab_from_env()` returns `Ok(None)` when unset — and then the family boots the full head, exactly
as before. A missing file, an empty file, a non-numeric line, and a non-ascending pair are each refused at boot by path and line
(`costs::tests::a_hotvocab_file_is_read_and_a_bad_one_is_refused_by_name`). Two boots show the refusal end to end
(`raw/boot-refusals.txt`): a missing path is `configuration: REXL3_DRAFT_HOTVOCAB=…: No such file or directory`, and a 257-range
file is `draft vocabulary needs 1 to 256 ranges covering at least 64 strips of 128 columns, got 257 ranges and 257 strips`.

The wiring point is **not** `serve.rs`: this family builds its own DFlash2 draft in
`Inkling2LoopRank::attach_dflash`, so the generic `DraftVocab` block never ran for this target (the first boot with the switch set
logged nothing and served the full head). `attach_dflash` now reads the switch, calls `Draft::restrict_vocab` on the target's
`unembed`, counts the restricted bytes in the boot's weight total, and logs
`event=draft_vocab set=hotvocab:<path> columns=147456/201024 added_mib=251 build_ms=12.2`. `REXL3_DRAFT_VOCAB` is still the
generic (Qwen-path) switch and is not read here: this family's default is the full head, which is TensorFold's set's 98 % adaptive
rule's opposite, so only the explicit file switch applies.

## 5. What was measured

**The head and the proposal** (`REXL3_ROUND_TRACE=1`, one 3,600-token request per boot, rows=4 rounds, median of
`proposed − c_committed`; `raw/round-trace.txt`):

| arm | proposal | vs full | head (implied) |
|---|---:|---:|---:|
| full head | 6,893.5 us | — | 1.50 ms |
| 144K list (166 ranges) | 6,485.5 us | −408 us | **~1.09 ms** |
| 64K list (164 ranges) | 5,850.0 us | −1,044 us | **~0.46 ms** |

The 7.5 us/1,000-column model predicts 1,017 us at 64K and 402 us at 144K: the restricted head is linear in the kept columns at
both sizes. **The 0.6 ms head target is met only at 64K, whose coverage fails.** Boot cost: 6.8 ms / 12.2 ms, 112 / 251 MiB.

**The harness** (external, full mode, 73 prompts × 256 tokens, c=1, T=0, effort low, `failed 0` both arms; `raw/harness-summary.txt`):

| category | n | list 144K median | list off median | list step | off step | list tok/step | off tok/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| agentic | 12 | 73.55 | 74.29 | 36.21 | 36.50 | 2.728 | 2.757 |
| code | 14 | 74.09 | 73.24 | 35.45 | 35.96 | 2.589 | 2.589 |
| longctx | 9 | 72.43 | 71.50 | 37.06 | 37.46 | 2.684 | 2.684 |
| multilingual | 8 | 51.12 | 52.66 | 35.13 | 35.59 | 1.802 | 1.862 |
| prose | 18 | 67.78 | 67.73 | 35.19 | 35.54 | 2.394 | 2.429 |
| structured | 12 | 74.70 | 74.08 | 35.67 | 36.21 | 2.670 | 2.727 |
| **ALL** | 73 | **70.01** | **70.22** | **35.63** | **36.07** | **2.500** | **2.525** |

Step −0.44 ms in every category (the measured head saving, as the round trace says); tokens/step −1 % (the list's outside picks
become forced rejections), so net tok/s is flat to −0.3 % (geomean 69.71 vs 69.72). The win that a 64K list would have carried —
~1 ms of step for ~4–5 % coverage loss in German and Polish — is not available under the 95 % gate.

**Acceptance at p1** (`/metrics` deltas over the same run, `raw/position-acceptance.txt`): list **0.6858** vs full **0.6959**,
Δ **−0.0101** over 7,790 verifies (gate ≤ 0.03); p2 −0.0101, p3 −0.0121.

## 6. Exactness

* **73/73 replies identical** with the list on and off (per-prompt generated-text sha256 of the two harness runs;
  `raw/identity.txt`). Two boots, one engine commit, same config apart from the switch.
* **`PASS spec`** on the list boot: 5 solo prompts (short, medium, long, xlong, 70k) + 4 concurrent, every drafted reply equal to
  its serial reference, 1,274 drafted / 709 accepted, 0.5565, 2.65 tokens a round (`raw/spec-gate.json`, `raw/spec.log`).
* By construction the restricted head is the target `unembed`'s own columns, gathered (`select_strips_timed` copies the strips; the
  proposal is one gemm over the compacted matrix), and every draft is verified by the target against the full head. The 73/73 and
  `PASS spec` are the measurement of that, not the argument for it.

## 7. What is not claimed, and state

No speed claim for a 64K list: it is not gated (coverage 81–90 %). No default flips: `SPEC=dflash2` without
`REXL3_DRAFT_HOTVOCAB` boots the full head, unchanged. The boot-alternated prose/ALL pair against the pack's drafter is the
integration lane's.

Engine `a5cd93db` on `dq8` (three commits: `171346a9` the range cap + switch, `e1625341` the family wiring, `a5cd93db` the CUDA
remap cap). Tests, run on node-2: `gb-model --lib` `token_ranges_become_merged_strips`,
`a_hotvocab_file_is_read_and_a_bad_one_is_refused_by_name`, `the_draft_vocabulary_switch_parses_names_and_ranges`,
`a_vocabulary_the_kernel_could_not_keep_exact_is_refused`; `gb-cuda --lib` `remap_ids_follows_the_ranges`. Server stopped after the
last boot (`gpu: nothing of ours`); GPU idle under the unchanged 2,200 MHz cap; node 1 untouched.
