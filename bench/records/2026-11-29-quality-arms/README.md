# quality-arms: the quality cost of the claiming decode configuration

`inkqc` (the frozen 295-item list, sha256 `341bde51`), three seeds, the same engine build for both arms (`7c135bfc`, lab build),
node-1, `NODES` explicit, `DROP_CACHES_EVERY_S=0`, GPU under the 2,200 MHz cap. Concurrency 4 — this rig's slot count, not the
reference run's 24 — so the numbers compare the arms to each other and to the board's quality rows with that caveat.

| arm | seed 1 | seed 2 | seed 3 | mean | gsm8k | qeval | lc |
|---|---:|---:|---:|---:|---:|---:|---:|
| default (`SPEC=dspark`) | 287 | 284 | 286 | **285.7** | 196/195/198 of 200 | 71/69/68 of 75 | 20/20 ×3 |
| claiming (`SPEC=auto DRAFT_PICK=auto DRAFT_QUANT=8 PREFIX_CACHE=off`) | 287 | 284 | 286 | **285.7** | 196/195/198 of 200 | 71/69/68 of 75 | 20/20 ×3 |

**885 of 885 replies identical** across the two arms — all 295 items × 3 seeds, compared by each reply's own sha in the inkqc
output, not just by score.

**Identical seed for seed.** The claiming configuration is draft-side only — the target verifies every draft, so no answer can change
— and the run confirms it: same totals, same per-family breakdowns, same fail count (0). The extra wall time of the claiming arm
(1,149/1,140/1,122 s against 971/964/955 s) is the per-stream drafter choice at c=4 — a speed effect, not a quality one.

One env caveat: the claimed boot also runs `EXTRA_ENV=REXL3_INKLING2_LOOP_SPEC_COPY=off`, which this arm did not set, so it is the
claiming decode config without the copy flag. The exact-config arm (with the flag, on engine `0bcd26c4`) is recorded in
`2026-11-29-rexl3-v013-port/raw/`; the reply hashes there are the same certificates.

Reference (public rows, c=24): quality leader 287.3, exact-checkpoint entry 286.7. At the same item list and seeds, the claiming
configuration's 285.7 mean is within the seed noise of both, and its replies are the default's to the byte.

The result carries to engine `0bcd26c4` (REXL3 v0.1.3) by the 73/73 reply identity recorded in `2026-11-29-rexl3-v013-port`; the
quality run itself was on `7c135bfc`.
