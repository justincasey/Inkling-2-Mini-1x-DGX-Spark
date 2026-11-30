// SPDX-License-Identifier: Apache-2.0
//! Probe, for a scratch extraction only (run.sh step 4e): what GLM's prefill-chunk bounds say at the `gb_cuda::moe_prefill::MAX_ROWS` of the
//! tree it is built in, with no CUDA kernels. It is added to `crates/model/src/families/glm/` as `zz_probe.rs` plus a `mod zz_probe;` line, and
//! calls only public items, so `alloc.rs` stays as it is. The base's own test `the_chunk_scratch_is_priced_by_name_and_a_window_sized_chunk_adds_nothing`
//! returns before its first assertion on a build without kernels; this prints the two things its refusals depend on.
use super::alloc::{prefill_chunk_for_contract, AllocPlan, MAX_PREFILL_CHUNK, P2_MAX_PREFILL_CHUNK};
use super::config::GlmConfig;
use super::contract::PrefillContract::{P1, P2};

const GLM_CONFIG: &str = include_str!("../../../../../testdata/glm53/config.json");

#[test]
fn zz_probe_glm_chunk_bounds() {
    let c = GlmConfig::from_json(&serde_json::from_str(GLM_CONFIG).unwrap()).unwrap();
    eprintln!("PROBE moe_prefill::MAX_ROWS = {}", gb_cuda::moe_prefill::MAX_ROWS);
    eprintln!("PROBE glm P2_MAX_PREFILL_CHUNK = {P2_MAX_PREFILL_CHUNK}, MAX_PREFILL_CHUNK = {MAX_PREFILL_CHUNK}");
    eprintln!("PROBE P2_MAX_PREFILL_CHUNK == moe_prefill::MAX_ROWS: {}", P2_MAX_PREFILL_CHUNK == gb_cuda::moe_prefill::MAX_ROWS);
    for chunk in [127usize, 128, 4096, 4097, 8192, 8193] {
        let r = AllocPlan::scratch_items_chunked(&c, 128, chunk, 262_144, false).map(|v| format!("Ok ({} items)", v.len()));
        eprintln!("PROBE scratch_items_chunked(window 128, chunk {chunk}): {}", r.unwrap_or_else(|e| format!("Err: {e}")));
    }
    for (flag, contract) in [(9000usize, P2), (4096, P2), (8192, P2), (3000, P1), (9000, P1)] {
        let name = if contract == P2 { "P2" } else { "P1" };
        eprintln!("PROBE prefill_chunk_for_contract({flag}, {name}) = {}", prefill_chunk_for_contract(flag, contract));
    }
}
