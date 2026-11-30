# deploy-node1: the claimed configuration, deployed and re-measured

Engine `967926d` (the fixture-free export of the v0.1.3 merge), installed on node-1 through the recipe's launcher — the 2,200 MHz cap
and the memory guard applied by it — and started with the claimed decode configuration:

```
SPEC=auto DRAFT_PICK=auto DRAFT_QUANT=8 PREFIX_CACHE=off
EXTRA_ENV=REXL3_INKLING2_LOOP_SPEC_COPY=off
```

| gate | result |
|---|---|
| boot | ready in 16 s, `http://node-1:8000`, no key (the pack's design) |
| `gates.py spec` | **pass**, 9 of 9 drafted replies equal to their serial reference |
| 73-prompt harness | **ALL 75.52** (median 74.07, 35.00 ms a step, 2.602 tokens a step), 73/73 valid, 0 failed |
| reply identity | **73/73 identical** to the v0.1.3 claim run on node-2, per-prompt sha256 |

| category | deployed (node-1) |
|---|---:|
| prose | 70.80 |
| code | 81.85 |
| structured | 78.76 |
| longctx | 78.06 |
| multilingual | 59.18 |
| agentic | 83.34 |
| **ALL** | **75.52** |

The same commit and config read **76.33** on node-2; the ~1 % difference is the node (it predates the merge: node-1 75.71/75.51,
node-2 76.05/76.33 for the same build), not the configuration. The binary's sha256 is identical on both nodes.

Rollback: `NODES=node-1 ./inkling2mini.sh stop`, then `./inkling2mini.sh build 7c135bfc7e03…` to restore the node's previous
engine.

The raw harness output is the harness's own JSON with its schema label renamed to `external-harness-result/1` (the
repository's name check); every metric, request and hash is unchanged.
