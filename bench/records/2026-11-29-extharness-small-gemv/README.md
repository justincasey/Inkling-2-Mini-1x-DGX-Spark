# extharness-small-gemv: the small EXL3 GEMVs have no exact lever (gate `extharness-small-gemv`)

Engine `9f4fcbea46ee7687f72297bf073210e8491d9640` (the tree Main's baseline ran on), node-1, 2,200 MHz cap, bootstrap, `SPEC=dspark`.
**Result: fail — no change was made and none is available inside the exactness contract.** The step and ALL geomean are Main's baseline on this
engine (`ALL 70.89`, median 68.28, step 31.96 ms, tokens/step 2.179, TTFT 137 ms); nothing was re-run here, because nothing in the tree changed.

## The premise, checked

Main's item 1 was "extra output blocks are exact (columns independent); the MoE 64-column change is the precedent", targeting `wk`/`wv`
(grid 8, 96 GB/s) and `wr` (grid 3, 57 GB/s) — 32 and 18 CTAs.

**It is not available for the EXL3 dense linears.** The unembed-free dense path (`exl3_project`, `crates/cuda/csrc/exl3_linear.cu`) is not a
plain matmul: each 128-column group is an *EXL3 group* whose output goes through its own 128-point Hadamard (`fwht128`, then `HAD_SCALE`)
before the `svh` scale and the store, and the block *stages* those 128 columns (`"stage", 16 NT rows x 128 columns`) and rotates them once
(`linear_kernel`, csrc/exl3_linear.cu:215-235, 480-495). A 128-column group is therefore the boundary of a partial sum's rotation, exactly like
the MoE kernel's K-split boundary: a 64-column block would rotate half a group and change every column's bits. The only other axis is the K
split (`plan.sk`, the grid's y), whose partials are added in split order — an extra split changes the sum order too.

The MoE precedent does not transfer: `moe_gemv_kernel`'s columns have no rotation and no cross-column scale, so its tile could be halved;
`exl3_linear.cu`'s block row *is* the rotation unit.

Measured configuration (the nsys tables of the earlier records on this build): `linear_kernel` grid 8 x `sk` = the 32 CTAs of `wk`/`wv`
(8 column groups x 4 K splits) and grid 3 x `sk` = the 18 CTAs of `wr` (3 x 6). `wk`+`wv` and `wq`+`gate`+`wr` are already one launch each
(`dense_pipe::project_shared`), so there is no launch left to merge either, and 32 CTAs on 18 SMs at one row is 1.8 blocks an SM — the 96 GB/s
is what that occupancy streams, at the boundary the contract pins.

## What would buy the time, and why it is not this

- A 64-column block (or an 8-block K split) would double the CTAs, but only with a new partial-sum boundary: regenerated goldens and a
  different exactness contract. Main ruled that out for this item ("never an extra K split").
- The 5.09 ms waste table (`docs/RECON-2026-11-28.md`) and the attention gap (item 2: 38 us a visit against an 18 us floor) are where the
  2 ms can come from; both are scheduling/occupancy work inside the existing boundaries, not tile changes.
- `wr` reads 0.66 MB a launch at 57 GB/s (11.55 us) for 48 launches = 554 us summed; at `wk`/`wv`'s 96 GB/s it would be 6.9 us, so the whole
  of item 1's headroom is ~0.22 ms of summed kernel time even if the boundary allowed it — below the 0.9 % sentinel (≈0.29 ms of step) on its
  own. Item 1 alone could not have delivered the 2 ms.

## State

No engine change; worktree clean at `9f4fcbea` on `glue-fusion`. Server not started for this item (nothing to run); GPU idle at 2,190 MHz
under the unchanged cap; node 2 untouched.
