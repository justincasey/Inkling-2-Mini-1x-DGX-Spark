# deploy-dflash2-cache: the fast draft and the cache, together, on the A-lane Spark

Engine `5cf49a84` (the DFlash2 window-snapshot change on top of the v0.1.3 merge), installed on node-1 through the recipe's launcher
(2,200 MHz cap, memory guard) and started with the full claimed configuration **and the prefix cache**:

```
SPEC=auto DRAFT_PICK=auto DRAFT_QUANT=8 PREFIX_CACHE=on   (EXTRA_ENV: REXL3_INKLING2_LOOP_SPEC_COPY=off)
```

| gate | result |
|---|---|
| `gates.py cache` | **pass** — cached replies byte-identical to uncached at 532 / 2,041 / 8,345 / 73,165 tokens and two shared-prefix pairs; warm requests served **468 / 1,977 / 8,281 / 73,101** tokens from the cache |
| `gates.py spec` | **pass** — 9 of 9 drafted replies equal to serial (acceptance 0.5247, 2.96 tokens a round) |
| boot | 16 s, cache plan 16 entries / 10.10 GiB / reach 393,216 tokens; `drafter=dflash2 draft_form=e4m3` |

## What it buys, measured on node-1

| probe | result |
|---|---|
| 2,391-token prompt, first token | cold **2.30 s** → warm **1.38 s**, 2,327 tokens from cache |
| the same warm request's draft | drafted 13, accepted 4, 59 rounds — **identical** to the cold request: the restored window drives the same proposals |
| 244-token chat reply | **66.8 / 65.7 tok/s** — DFlash2's rate; the cache-on pack-drafter boot read 60.8 / 57.6 |
| 73-prompt harness (cache on) | **ALL 75.40** (median 73.33, 35.45 ms a step, 2.602 tokens a step), 73/73 valid — and **73/73 replies identical** to the cache-off run on the same node |
| footprint | prefix pool 9.47 → **10.10 GiB** (snapshot 170,835,968 → 221,237,760 B, +48.07 MiB a snapshot, 16 entries) |

| category | deployed |
|---|---:|
| prose | 70.22 |
| code | 81.30 |
| structured | 79.25 |
| longctx | 78.28 |
| multilingual | 58.61 |
| agentic | 84.08 |
| **ALL** | **75.40** |

The binary's sha256 is identical to the node-2 build of the same commit (`384cee45…`).

Rollback: `NODES=node-1 ./inkling2mini.sh stop`, then `./inkling2mini.sh build 967926d…`.
