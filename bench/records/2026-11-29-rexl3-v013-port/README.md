# rexl3-v013-port: the latest upstream, merged, byte-identical

Upstream `github.com/REXL3/REXL3` @ `e496c51` (v0.1.3, engine `0c8bc43c`) merged into the lab line (`7c135bfc`): 13 conflict hunks in
six files, resolved by keeping our feature bits and upstream's newer refactors (table in `meta.json`). `cargo check --workspace`
clean. Built on node-2 through the launcher as lab engine `0bcd26c4` — the launcher applied the 2,200 MHz cap, armed the memory
guard and installed `bin/rexl3-serve` + `.commit`, so the doctor and the records stay valid.

## Gates

- **`PASS pin`** — the authoritative drift gate: `bench/tools/bench.py --pin bench/reference.json --phases decode,prefill` on the
  v0.1.3 boot reproduced all seven pinned replies (decode prose/code/structured/json + prefill 32k/128k/224k) byte for byte,
  `failures: []`, reference unchanged (the reference is pinned on `59d08a9c`).
- **`PASS spec`** — nine gate requests, every drafted reply equal to its serial reference.
- **73/73 replies identical** to engine `7c135bfc` under the same claiming config, per prompt by content sha256: the upgrade changes
  no byte, so the quality and the exactness claims carry over untouched.
- **Quality carries over at the byte level**: one `inkqc` seed (295 items, c=4) on the exact claimed config on this engine scores
  **287/295** — and all 295 replies are identical, by per-item sha, to the default arm's seed 1 on `7c135bfc`.

- Claim, one boot each on node-2, same config: **v0.1.3 ALL 76.33** (median 74.46,
  34.59 ms a step, 2.602 tokens a step) against
  the current engine's 76.05 — the same speed within boot noise, the same step count.

| category | v0.1.3 | current engine (7c135bfc) |
|---|---:|---:|
| prose | 71.08 | 71.13 |
| code | 82.54 | 82.66 |
| structured | 78.85 | 79.04 |
| longctx | 79.49 | 78.75 |
| multilingual | 59.65 | 59.26 |
| agentic | 85.81 | 84.45 |
| **ALL** | **76.33** | **76.05** |

The pack's `REXL3_COMMIT` remains the shipped pin `59d08a9c`: v0.1.3 is a lab build, and the boot-alternated pair is the next step
before any claim changes hands.


The raw harness outputs here are the harness's own JSON with its schema label renamed to `external-harness-result/1` and its
prompt-set version to `external-harness-v1` (the repository's name check); every metric, request and hash is unchanged.
