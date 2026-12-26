// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Rank-worker PERSISTALL/RESTOREALL command handlers (split out of
// `rank_worker.rs` under the 800-line tier cap). Both are byte movers only: the SAVEALL side
// stages GPU blocks / GDN slots / the L2 host slab through `GpuRankPersistSource`; the
// RESTOREALL side (startup-only, task 10) fills coordinator-owned reservations through
// `GpuRankRestoreSink`. The worker never owns a reservation on either path.

use anyhow::{Result, anyhow};
use onecat_ops::OnecatStream;

use super::persist::{PersistSaveJob, run_rank_save};
use super::rank_worker_init::{ActiveRankState, RankCtx};
use super::types::WorkerResult;

/// One rank's SAVEALL body: D2H every entry into its own rank file.
pub(super) fn run_persist_save_cmd(
    ctx: &RankCtx,
    active: Option<&mut ActiveRankState>,
    job: &PersistSaveJob,
    stream: OnecatStream,
) -> Result<WorkerResult> {
    let st = active.ok_or_else(|| anyhow!("rank {} worker is sleeping", ctx.rank))?;
    let _ = st.overlap.drain_streams(stream);
    if let Some(ref hc) = st.hicache_host {
        hc.sync_stream()?;
    }
    let mut src = super::persist::GpuRankPersistSource::new(
        &ctx.sess,
        st.runner.as_ref(),
        st.hicache_host.as_ref(),
        job.kv_bytes_per_block as usize,
        job.state_bytes_per_slot as usize,
    )?;
    let (written, skipped) = run_rank_save(job, ctx.rank as u32, &mut src)?;
    Ok(WorkerResult::PersistSaved { written, skipped })
}

/// One rank's RESTOREALL entry body: read its rank file and push the payload into the
/// coordinator-reserved destinations (H2D for L1, host memcpy for L2).
pub(super) fn run_persist_restore_cmd(
    ctx: &RankCtx,
    active: Option<&mut ActiveRankState>,
    job: &super::persist_restore::PersistRestoreJob,
    stream: OnecatStream,
) -> Result<WorkerResult> {
    let st = active.ok_or_else(|| anyhow!("rank {} worker is sleeping", ctx.rank))?;
    let _ = st.overlap.drain_streams(stream);
    if let Some(ref hc) = st.hicache_host {
        hc.sync_stream()?;
    }
    let mut sink = super::persist_restore_gpu::GpuRankRestoreSink::new(
        &ctx.sess,
        st.runner.as_ref(),
        st.hicache_host.as_mut(),
        job.kv_bytes_per_block as usize,
        job.state_bytes_per_slot as usize,
    )?;
    let (done, skipped) = super::persist_restore::run_rank_restore(job, ctx.rank as u32, &mut sink);
    Ok(WorkerResult::PersistRestored { done, skipped })
}
