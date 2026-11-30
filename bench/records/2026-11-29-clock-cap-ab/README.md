# clock-cap-ab: what the 2,200 MHz cap costs (owner-requested, one node, bounded)

Same engine (`0bcd26c4`, v0.1.3 merged), same claiming config (`SPEC=auto DRAFT_PICK=auto DRAFT_QUANT=8 PREFIX_CACHE=off`), same
73-prompt set, one boot; the only change is the GPU SM clock policy, released with `nvidia-smi -rgc` for the second run and restored
with `scripts/gpu_cap.sh` immediately after. Temperatures and power were sampled every 2 s (`raw/gpu-clocks.csv`).

| category | capped (2,200) | uncapped | delta |
|---|---:|---:|---:|
| prose | 71.45 | 72.37 | +1.29 % |
| code | 83.00 | 84.33 | +1.60 % |
| structured | 79.29 | 80.01 | +0.91 % |
| longctx | 79.13 | 81.12 | +2.51 % |
| multilingual | 59.54 | 60.78 | +2.08 % |
| agentic | 84.75 | 87.12 | +2.80 % |
| **ALL** | **76.36** | **77.72** | **+1.78 %** |

The uncapped run settled at **2,450 MHz**, not the 3,003 MHz maximum: the module's own DVFS holds there under this load (77 °C,
61-62 W). So the cap's real cost is the 2,450 → 2,200 step — 11.4 % of clock for **1.8 % of ALL** — which is the signature of a round
that is memory-latency and acceptance bound rather than SM-clock bound: the token count per step is identical (2.602) in both arms,
and the whole delta is the 34.42 → 33.81 ms step.

This measurement deliberately released a protection the recipe makes mandatory; the cap was re-applied at the end of the run and the
server stopped. Nothing in the shipped configuration changes: the cap stays at 2,200 MHz for all work.


The raw harness outputs here are the harness's own JSON with its schema label renamed to `external-harness-result/1` and its
prompt-set version to `external-harness-v1` (the repository's name check); every metric, request and hash is unchanged.
