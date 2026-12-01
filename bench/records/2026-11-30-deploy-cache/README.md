# deploy-cache: the A-lane deployment with the prefix cache on

Engine `967926d`, started by the recipe's launcher (2,200 MHz cap, memory guard) with the shipped drafter and the cache:

```
SPEC=dspark PREFIX_CACHE=on VISION=on
```

| gate | result |
|---|---|
| `gates.py cache` | **pass** — cached replies byte-identical to uncached, cold and warm: 2,042 / 8,346 / 73,166-token prompts and two shared-prefix pairs; warm requests served **1,978 / 8,282 / 73,102** tokens from the cache |
| `gates.py spec` | **pass** — 9 of 9 drafted replies equal to their serial reference (acceptance 0.5046, 2.67 tokens a round) |
| boot | 16 s, `/health` ok, cache plan 16 entries / 9.47 GiB / reach 393,216 tokens |

## The latency trade-off, measured

| configuration | cache | 244-token reply (effort low) |
|---|---|---:|
| trained DFlash2 draft | off | **3.71 s** (65.8 tok/s) |
| pack drafter (`SPEC=dspark`) | on | **4.01-4.24 s** (60.8 / 57.6 tok/s) |
| pack + copy hybrid (`SPEC=auto`) | on | 4.05-4.39 s (60.3 / 55.5 tok/s) |

The cache cannot run with the trained DFlash2 draft until its context rings ride in a snapshot, so cache-on means the pack's drafter: about
9 % slower per token on a short chat prompt, and the cache pays only where prompts repeat or run long — a 2,402-token prompt with a hit
returns its first 64 tokens in 1.38 s with 2,338 from the cache, and a 73K request serves 73,102 tokens warm. For short-prompt chat the
cache alone does not lower the p95; the reply length does (see `docs/RECON-2026-11-29-DEPLOY.md`).

## Production notes

- No API key (the pack's design): the server trusts the network it binds, so keep it on the tailnet.
- No supervisor: the controller starts the server detached with a pid file; a crash needs `./inkling2mini.sh start`. A systemd unit is
  the next step.
- The cache reserves 9.47 GiB; the memory guard and the GPU cap remain in force.
- The path to the fast drafter *with* the cache is the DFlash2 rings-in-snapshot work (engine), not a configuration change.
