// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Coordinator rank-ack receive plane (split out of `single_node_control.rs`
// under the 800-line tier cap): pending worker-ack bookkeeping, requeue of un-executed step
// side effects and the rank-0 token reply. Re-exported from `single_node_control` so every
// existing path keeps compiling.

use std::collections::VecDeque;
use std::sync::mpsc as std_mpsc;

use anyhow::Result;
use tracing::error;

use crate::request::TokenLogprobInfo;
use crate::scheduler::{ContinuousScheduler, ScheduledStep};

use super::types::{WorkerResult, recv_worker_reply};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PendingAck {
    StandardTail,
    MtpRoundTail,
    MtpSyncAll,
}

/// Re-queues side-effect ops (released GDN slots & HiCache DMA ops) that were drained into a
/// `ScheduledStep` consumed locally via OverlapScheduler v2 without sending `WorkerCmd::Step`.
pub(super) fn requeue_unexecuted_step_ops(
    scheduler: &mut ContinuousScheduler,
    step: &mut ScheduledStep,
) -> bool {
    let mut had_ops = false;
    if !step.tail_saves.is_empty() {
        scheduler.requeue_tail_saves(&step.tail_saves);
        step.tail_saves.clear();
        had_ops = true;
    }
    if !step.released_gdn_slots.is_empty() {
        scheduler.requeue_released_gdn_slots(&step.released_gdn_slots);
        step.released_gdn_slots.clear();
        had_ops = true;
    }
    if !step.hicache_evict_ops.is_empty() || !step.hicache_prefetch_ops.is_empty() {
        scheduler.requeue_hicache_ops(&step.hicache_evict_ops, &step.hicache_prefetch_ops);
        step.hicache_evict_ops.clear();
        step.hicache_prefetch_ops.clear();
        had_ops = true;
    }
    if !step.state_l2_demote_ops.is_empty() || !step.state_l2_promote_ops.is_empty() {
        scheduler.requeue_state_l2_ops(&step.state_l2_demote_ops, &step.state_l2_promote_ops);
        step.state_l2_demote_ops.clear();
        step.state_l2_promote_ops.clear();
        had_ops = true;
    }
    had_ops
}

pub(super) type Rank0TokenReply = (Vec<i32>, Option<Vec<Option<TokenLogprobInfo>>>, bool);

pub(super) fn recv_rank0_tokens(
    rx: &std_mpsc::Receiver<Result<WorkerResult>>,
) -> Option<Option<Rank0TokenReply>> {
    match recv_worker_reply(rx) {
        Ok(Ok(WorkerResult::Tokens {
            tokens,
            logprobs,
            lookahead_launched,
        })) => Some(Some((tokens, logprobs, lookahead_launched))),
        Ok(Ok(WorkerResult::Aborted)) => Some(None),
        Ok(Err(e)) => {
            error!(rank = 0, error = %e, "rank 0 worker step execution failed");
            None
        }
        _ => {
            error!(rank = 0, "rank 0 worker channel closed or unexpected");
            None
        }
    }
}

pub(super) fn drain_pending_acks(
    worker_done_rxs: &[std_mpsc::Receiver<Result<WorkerResult>>],
    pending_acks: &mut VecDeque<PendingAck>,
) -> bool {
    while let Some(ack) = pending_acks.pop_front() {
        let (skip, label) = match ack {
            PendingAck::StandardTail => (1, "Standard step"),
            PendingAck::MtpRoundTail => (1, "MtpRound"),
            PendingAck::MtpSyncAll => (0, "MtpSync"),
        };
        let mut failed = false;
        for (rank, rx) in worker_done_rxs.iter().enumerate().skip(skip) {
            let ok = match recv_worker_reply(rx) {
                Ok(Ok(ref r)) => match ack {
                    PendingAck::StandardTail => {
                        matches!(r, WorkerResult::Tokens { .. } | WorkerResult::Aborted)
                    }
                    PendingAck::MtpRoundTail => matches!(r, WorkerResult::MtpRound { .. }),
                    PendingAck::MtpSyncAll => matches!(r, WorkerResult::Synced),
                },
                Ok(Err(e)) => {
                    error!(rank, label, error = %e, "rank worker execution failed");
                    false
                }
                Err(_) => {
                    error!(rank, label, "rank worker channel closed");
                    false
                }
            };
            if !ok {
                failed = true;
            }
        }
        if failed {
            return false;
        }
    }
    true
}
