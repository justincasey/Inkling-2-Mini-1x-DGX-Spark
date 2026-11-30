# Publication note — 2026-11-29

## What happened

Two branch pushes to the public fork `justincasey/REXL3` (`upstream-v013`, `hotvac-v013`) carried the lab tree's 25 model-derived test fixtures, the paths REXL3 issue #196 lists as withheld. A scan of every ref then found that two of the 25 — `testdata/inkling2/attn_oracle_{global,local}.bin`, the Small's attention dumps — had been public on `inkling2`, `inkling2-a` and `inkling2-b` since 2026-11-17/21/22.

## What was done

- Both pushed branches deleted (objects unreachable by ref).
- The three Small-series branches rewritten without the two files and force-pushed: `f4e27ca`→`e9750ddb`, `a73ff7a`→`3635384b`, `c4a3a26`→`31635e7c`; each diff is exactly the two deletions. Comments on #189 and #196 map the old tips to the new ones.
- Issue #199 was opened for the merge findings and corrected in place (no reference to the withdrawn commits).
- The merge is published as one fixture-free commit on upstream `e496c51`: branch `upstream-v013-export`, commit `967926dd50e1`, re-built and re-gated there (`PASS pin` 7/7, `PASS spec`).
- Live check: tree-only scan of all 45 refs on the fork finds none of the 25 paths.

## Publishing rule (learned the hard way)

This repository's public `main` is a deliberately short, scrubbed history. A branch must be published as **one commit whose
parent is the public `main` and whose tree is the current worktree** — never by pushing the lab history: its commits carry node
addresses and an excluded name that the scrub removed, and the worktree checks do not scan history. The lab history stays local.
The lab-address check now also covers the 100.64/10 range (the exit nodes' addresses) and the records name nodes, not addresses.

## Open action (owner)

Send the data-removal request to GitHub Support. The text, with the five commit SHAs and the 25 blob SHA-1s, is in `docs/PURGE-REQUEST-2026-11-29.txt`.
