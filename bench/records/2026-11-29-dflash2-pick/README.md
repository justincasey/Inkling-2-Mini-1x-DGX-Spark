# dflash2-pick: the budget-driven depth, and two drafters on one stream set (gate `dflash2-pick`)

Engine `619da828`, node-1, 2,200 MHz cap, TP1, greedy, `PREFIX_CACHE=off`, `DRAFT_QUANT=bf16`. Two questions: does the plan budget pick
the depth the record `dflash2-serve` measured, and does a per-stream choice between the two block drafters beat either one.

## Verdict

**The budget picks depth 3 on prose and 3-4 on code/structured/long context, and lands where the fixed control did** (ALL 69.9 median,
2.602 tokens a step against 2.525). **The per-stream choice is implemented and wired end to end, but its classifier picked the pack's
drafter for all 73 chat prompts, so that arm is the pack's drafter to the byte** (per-prompt SD 0.24 % against it): no gain measured, and
the mechanism is not refuted either — a direct text-completion request on the same boot takes the trained draft (0.642 acceptance, 3.20
tokens a round, where the pack's drafter reads ~2.1).

## The budget-driven depth (task 1)

| category | depth-free control (fixed 3) | Plan budget |
|---|---:|---:|
| ALL tok/s median | 70.23 | 69.87 |
| ALL tok/step | 2.525 | 2.602 |
| prose tok/step | 2.429 | 2.464 |
| code tok/step | 2.589 | 2.716 |
| structured tok/step | 2.727 | 2.917 |
| longctx tok/step | 2.684 | 2.833 |
| multilingual tok/step | 1.862 | 1.520 |
| agentic tok/step | 2.757 | 3.040 |

The planner deepens where acceptance is high (code, structured, long context) and stops at 3 on prose, which is the control's choice: the
measured DFlash2 round (proposal 5.958 ms, windows 18.4/22.3/25.2/28.9/31.6/34.1/37.2/38.5 for 1..8 drafts) is the table it now uses.
It trims multilingual to depth 2 (1.520 against 1.862) and loses half a point of ALL median to it while gaining on the rest.

## The per-stream choice (tasks 2-3)

`SPEC=auto DRAFT_PICK=auto PREFIX_CACHE=off`: both drafters attached over one tap buffer (trained 963 MB + 75 MB of taps, pack drafter
346 MB + 2.33 GB of state), each stream picking one by its own text (`Pick::of_stream`: 8,192 tokens or more takes the pack's, a share of
single-byte ids over the last 128 of 0.20 or more is taken for markup, the rest takes the trained draft). Only the picked drafter proposes,
so a choice costs no second proposal.

| category | pack's drafter | trained, budget depth | per-stream choice |
|---|---:|---:|---:|
| prose | 59.1 | 68.8 | 59.1 |
| code | 87.0 | 73.4 | 87.1 |
| longctx | 78.7 | 69.9 | 78.8 |
| structured | 72.5 | 74.9 | 72.8 |
| multilingual | 56.1 | 57.1 | 56.3 |
| agentic | 77.2 | 74.2 | 77.4 |
| **ALL median** | **68.70** | **69.87** | **68.74** |

Paired against the pack's drafter: +0.22 % [−2.52, +3.04], cross-session. The per-category columns are the pack's drafter's to a tenth,
because the classifier chose it for every prompt: a chat request's template puts enough single-byte tokens in the 128-token window to pass
the 0.20 markup bar for the whole reply. **The classifier, not the mechanism, is what needs the next pass**: the window has to be the
model's own generated tokens (the prompt boundary is not in `ProposeRequest`), and multilingual needs its own signal (the pack's drafter
leads it 56.1 to 52.7 and takes the trained draft's default).

## Exactness

Unchanged by construction (each draft is verified by the window) and unchanged in fact: `PASS spec` on the trained-draft boot, the
3,687-token request identical to the serial path and to the pinned `0f82aca6` bytes (`2026-11-29-dflash2-serve`), and 73/73 prompts
identical between the two drafters and the serial path.

## What ships

`SPEC=dflash2` (one drafter, its own measured cost table), `SPEC=auto DRAFT_PICK=auto|dspark|dflash2` (both, per stream or forced),
`REXL3_INKLING2_LOOP_SPEC_PICK` behind the recipe's `DRAFT_PICK`, the recipe's 324 static tests green. The default stays `SPEC=dspark`:
nothing here beats it with the paired design.

## State

Server stopped; GPU idle under the unchanged 2,200 MHz cap; node 2 untouched.
