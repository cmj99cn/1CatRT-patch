// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Coordinator-side SAVEALL pending state: holds the drained persist request,
// waits for the in-flight drain gate, then dispatches per-rank `WorkerCmd::PersistSave` workers
// and commits `index.bin` LAST (spec §5 ordering).

use std::sync::mpsc as std_mpsc;
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow, bail};

use crate::scheduler::{ContinuousScheduler, PersistSnapshot};

use super::persist::{
    PersistSaveReport, PersistSaveRequest, SystemSpaceProbe, save_all_from_snapshot,
};
use super::persist_restore::{PersistRestoreReport, execute_persist_restore_workers};
use super::types::{ControlCmd, SharedState, WorkerCmd, WorkerResult, reject_incoming_fast};
use super::{OnecatEngine, persist_fingerprint};

/// Caller-side grace beyond the save timeout so the coordinator's own deadline trips and
/// reports first; this is only a hang backstop (mirrored by `ENGINE_RESTORE_CALLER_GRACE`).
const ENGINE_SAVE_CALLER_GRACE: Duration = Duration::from_secs(2);

/// Caller-side grace on top of the scaled restore budget (mirrors the save side's
/// `ENGINE_SAVE_CALLER_GRACE`).
const ENGINE_RESTORE_CALLER_GRACE: Duration = Duration::from_secs(2);

pub(super) type PendingPersist = (
    Box<PersistSaveRequest>,
    std_mpsc::Sender<Result<PersistSaveReport>>,
);

/// Pending RESTOREALL request (startup-only; executed immediately once absorbed, no drain gate).
pub(super) type PendingPersistRestore = (
    Box<super::persist_restore::PersistRestoreRequest>,
    std_mpsc::Sender<Result<super::persist_restore::PersistRestoreReport>>,
);

/// Driver for one prefix-cache SAVEALL: budget-gates the manifest snapshot, dispatches
/// `WorkerCmd::PersistSave` to every rank and commits `index.bin` LAST (spec §5 ordering).
pub(super) fn execute_persist_save_workers(
    worker_txs: &[std_mpsc::Sender<WorkerCmd>],
    worker_done_rxs: &[std_mpsc::Receiver<Result<WorkerResult>>],
    snapshot: &PersistSnapshot,
    request: &PersistSaveRequest,
    probe: &dyn super::persist::SpaceProbe,
) -> Result<PersistSaveReport> {
    save_all_from_snapshot(snapshot, request, worker_txs, worker_done_rxs, probe)
}

/// Drains in-flight work for a pending SAVEALL, then runs the save (or reports the deadline
/// timeout). Returns `true` when the pending slot was consumed or timed out (metrics changed).
#[allow(clippy::too_many_arguments)]
pub(super) fn drain_persist_pending(
    shared: &SharedState,
    scheduler: &mut ContinuousScheduler,
    pending_controls: &mut super::single_node_control::PendingControls,
    worker_txs: &[std_mpsc::Sender<WorkerCmd>],
    worker_done_rxs: &[std_mpsc::Receiver<Result<WorkerResult>>],
) -> bool {
    let Some((request, _)) = pending_controls.persist.as_ref() else {
        return false;
    };
    reject_incoming_fast(shared);
    if !scheduler.has_work()
        && !scheduler.has_active_lane_jobs()
        && pending_controls.embeds.is_empty()
    {
        if let Some((request, reply_tx)) = pending_controls.persist.take() {
            let snapshot = scheduler.persist_snapshot();
            let res = execute_persist_save_workers(
                worker_txs,
                worker_done_rxs,
                &snapshot,
                &request,
                &SystemSpaceProbe,
            );
            let _ = reply_tx.send(res);
        }
        return true;
    }
    if Instant::now() >= request.deadline
        && let Some((_, reply_tx)) = pending_controls.persist.take()
    {
        let active =
            scheduler.running_count() + scheduler.waiting_count() + scheduler.lane_active_jobs();
        let _ = reply_tx.send(Err(anyhow!(
            "persist saveall timed out: {active} active request(s) still draining"
        )));
    }
    false
}

/// RESTOREALL is startup-only (task 11 boots it before traffic), so unlike SAVEALL it needs no
/// in-flight drain gate: run it as soon as it is absorbed and reply with the report. Returns
/// `true` when a restore ran (scheduler state changed → refresh metrics).
pub(super) fn drain_persist_restore_pending(
    pending_controls: &mut super::single_node_control::PendingControls,
    scheduler: &mut ContinuousScheduler,
    worker_txs: &[std_mpsc::Sender<WorkerCmd>],
    worker_done_rxs: &[std_mpsc::Receiver<Result<WorkerResult>>],
) -> bool {
    let Some((request, reply_tx)) = pending_controls.restore.take() else {
        return false;
    };
    let res = execute_persist_restore_workers(scheduler, worker_txs, worker_done_rxs, &request);
    if let Err(err) = &res {
        tracing::error!(error = %err, "persist: restoreall aborted (archive files kept)");
    }
    let _ = reply_tx.send(res);
    true
}

impl OnecatEngine {
    /// Saves every prefix-cache tier (L1 GPU blocks, GPU GDN checkpoints, L2 host HiCache) plus
    /// the adaptive-spec counters to `config.persist.dir` and commits `index.bin` LAST (spec §5).
    /// Waits for in-flight requests to drain, then dispatches per-rank SAVEALL workers.
    /// Disabled configs (or a dead engine) return before touching the filesystem.
    pub fn persist_save_all(&self) -> Result<PersistSaveReport> {
        let Some(dir) = self.config.persist.dir.as_deref() else {
            return Ok(PersistSaveReport::default());
        };
        if !self.is_alive() {
            bail!("engine is unavailable");
        }
        let _guard = self.shared.lifecycle_lock.lock();
        if self.is_sleeping() {
            bail!("engine is currently sleeping (GPU weights released)");
        }
        if self.config.pp_size > 1 {
            bail!(
                "prefix-cache persistence is only supported in single-node TP mode (pp_size == 1)"
            );
        }
        onecat_kv::persist::format::validate_persist_dir(dir)?;
        let timeout = Duration::from_secs(self.config.persist.save_timeout_secs.max(1));
        let request =
            persist_fingerprint::build_persist_save_request(&self.config, &self.plan, timeout)?;
        let (reply_tx, reply_rx) = std_mpsc::channel();
        self.shared.push_control_cmd(ControlCmd::PersistSave {
            request: Box::new(request),
            reply_tx,
        })?;
        match reply_rx.recv_timeout(timeout + ENGINE_SAVE_CALLER_GRACE) {
            Ok(reply) => reply,
            Err(_) => bail!(
                "persist saveall timed out after {}s waiting for the coordinator",
                (timeout + ENGINE_SAVE_CALLER_GRACE).as_secs()
            ),
        }
    }

    /// Restores every committed prefix-cache entry from `config.persist.dir` BEFORE traffic
    /// (spec §6/§8, task 10): L1 chains are adopted back into the RadixCache (H2D + GDN slot
    /// claims), L2 entries re-register in the host HiCache with zero DMA, and `adaptive.bin`
    /// overwrites the spec-pricing state. A missing directory is a cold start (`Ok` with zero
    /// restores); per-entry anomalies skip, they never fail the call. Startup-only: the engine
    /// must be idle (task 11 wires the boot hook).
    pub fn persist_restore_all(&self) -> Result<PersistRestoreReport> {
        let Some(dir) = self.config.persist.dir.as_deref() else {
            return Ok(PersistRestoreReport::default());
        };
        if !self.is_alive() {
            bail!("engine is unavailable");
        }
        let _guard = self.shared.lifecycle_lock.lock();
        if self.is_sleeping() {
            bail!("engine is currently sleeping (GPU weights released)");
        }
        if self.config.pp_size > 1 {
            bail!(
                "prefix-cache persistence is only supported in single-node TP mode (pp_size == 1)"
            );
        }
        onecat_kv::persist::format::validate_persist_dir(dir)?;
        let per_entry = Duration::from_secs(self.config.persist.restore_limit_secs.max(1));
        // Cheap count-up-front so the overall deadline scales with the committed entry count.
        let index_len = onecat_kv::persist::index::read_index(dir)
            .map(|records| records.len())
            .unwrap_or(0);
        let request = persist_fingerprint::build_persist_restore_request(
            &self.config,
            &self.plan,
            per_entry,
            index_len,
        )?;
        let overall = per_entry
            .saturating_mul(index_len.saturating_add(1).try_into().unwrap_or(u32::MAX))
            + ENGINE_RESTORE_CALLER_GRACE;
        let (reply_tx, reply_rx) = std_mpsc::channel();
        self.shared
            .push_control_cmd(ControlCmd::PersistRestoreAll {
                request: Box::new(request),
                reply_tx,
            })?;
        match reply_rx.recv_timeout(overall) {
            Ok(reply) => reply,
            Err(_) => bail!(
                "persist restoreall timed out after {}s waiting for the coordinator",
                overall.as_secs()
            ),
        }
    }
}
