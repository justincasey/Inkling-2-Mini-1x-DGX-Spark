# dflash2-hotvocab-v013: the hot list, rebased on v0.1.3, measured — a loss

The 144K-column list (147,456 of 201,024 columns, 166 ranges, ≥95 % held-out coverage per language) rebased onto v0.1.3
(`hotvac-v013`, engine `9f0c6593`) and measured on the 73-prompt claiming harness.

| | list off | list on (144K) |
|---|---:|---:|
| **ALL geomean** | **76.33** | **75.96** |
| tokens / step | 2.602 | 2.550 |
| step | 34.59 ms | 34.39 ms |
| prose | 71.08 | 71.12 |

`PASS spec` on the boot (drafted == serial), so the exactness is untouched — but the list costs 0.05 tokens a step, which more than
eats the ~0.4 ms the smaller head saves. The 64K arm measured the same way earlier (ALL 70.01 against 70.22 in
`dflash2-hotvocab-list`). **The full head stays; the hot list does not ship.**


The raw harness outputs here are the harness's own JSON with its schema label renamed to `external-harness-result/1` and its
prompt-set version to `external-harness-v1` (the repository's name check); every metric, request and hash is unchanged.
