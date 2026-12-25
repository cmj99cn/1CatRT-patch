// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Coordinator-side SAVEALL pending state: holds the drained persist request,
// waits for the in-flight drain gate, then dispatches per-rank `WorkerCmd::PersistSave` workers
// and commits `index.bin` LAST (spec §5 ordering).

use std::sync::mpsc as std_mpsc;
use std::time::Instant;

use anyhow::{Result, anyhow};

use crate::scheduler::{ContinuousScheduler, PersistSnapshot};

use super::persist::{
    PersistSaveReport, PersistSaveRequest, SystemSpaceProbe, save_all_from_snapshot,
};
use super::types::{SharedState, WorkerCmd, WorkerResult, reject_incoming_fast};

pub(super) type PendingPersist = (
    Box<PersistSaveRequest>,
    std_mpsc::Sender<Result<PersistSaveReport>>,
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
