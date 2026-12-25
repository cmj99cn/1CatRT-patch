// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Fake RESTOREALL rank workers for the task 10B orchestration tests (split
// out of `persist_restore_tests.rs` under the 800-line tier cap). Every fake records its full
// GPU-touch / host-slab write log, and the gated/reordering variants synchronize PURELY on
// channel signals (never sleeps) so the coordinator-side timeout, stale-discard and final
// drain branches are pinned deterministically. Test-only module.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, mpsc as std_mpsc};
use std::thread;
use std::time::Duration;

use super::super::persist_restore::{PersistRestoreJob, RankRestoreSink, run_rank_restore};
use super::super::types::{WorkerCmd, WorkerResult};

// ---------------------------------------------------------------------------
// Fake restore workers: record every H2D / host-slab write so tests can assert
// "L1 restored via H2D" and "L2 restored with zero GPU touch".
// ---------------------------------------------------------------------------

#[derive(Clone, Default)]
pub(super) struct SinkLog {
    /// GPU-touch calls in dispatch order: ("kv-block" | "gdn-slot", gpu id, bytes).
    pub(super) h2d: Vec<(String, i64, Vec<u8>)>,
    /// L2 host-slab KV writes: reserved slot id -> bytes (zero DMA).
    pub(super) l2_kv: HashMap<usize, Vec<u8>>,
    /// L2 host GDN buffer writes: reserved slot id -> bytes (zero DMA).
    pub(super) l2_gdn: HashMap<usize, Vec<u8>>,
}

pub(super) struct FakeSink {
    log: Arc<Mutex<SinkLog>>,
    /// Simulated slow H2D: slept once inside the very first GPU write (timeout flow).
    delay_first_gpu_write: Option<Duration>,
}

impl FakeSink {
    fn maybe_delay(&mut self) {
        if let Some(delay) = self.delay_first_gpu_write.take() {
            thread::sleep(delay);
        }
    }
}

impl RankRestoreSink for FakeSink {
    fn write_l1_block(&mut self, block: i32, bytes: &[u8]) -> anyhow::Result<usize> {
        self.maybe_delay();
        let mut log = self.log.lock().unwrap();
        log.h2d
            .push(("kv-block".to_string(), i64::from(block), bytes.to_vec()));
        Ok(bytes.len())
    }

    fn write_l1_state(&mut self, gdn_slot: i32, bytes: &[u8]) -> anyhow::Result<usize> {
        self.maybe_delay();
        let mut log = self.log.lock().unwrap();
        log.h2d
            .push(("gdn-slot".to_string(), i64::from(gdn_slot), bytes.to_vec()));
        Ok(bytes.len())
    }

    fn write_l2_kv(&mut self, l2_slot: usize, bytes: &[u8]) -> anyhow::Result<usize> {
        self.log
            .lock()
            .unwrap()
            .l2_kv
            .insert(l2_slot, bytes.to_vec());
        Ok(bytes.len())
    }

    fn write_l2_gdn(&mut self, l2_slot: usize, bytes: &[u8]) -> anyhow::Result<usize> {
        self.log
            .lock()
            .unwrap()
            .l2_gdn
            .insert(l2_slot, bytes.to_vec());
        Ok(bytes.len())
    }
}

pub(super) type FakeRestoreWorkers = (
    Vec<std_mpsc::Sender<WorkerCmd>>,
    Vec<std_mpsc::Receiver<anyhow::Result<WorkerResult>>>,
    Vec<thread::JoinHandle<()>>,
    Vec<Arc<Mutex<SinkLog>>>,
);

/// Worker threads executing `WorkerCmd::PersistRestore` against a `FakeSink`.
/// `delay_first_gpu_write[rank]` makes that rank's first GPU write slow (per-entry limit flow).
pub(super) fn spawn_restore_workers(delay_first_gpu_write: Vec<Duration>) -> FakeRestoreWorkers {
    let mut txs = Vec::new();
    let mut rxs = Vec::new();
    let mut handles = Vec::new();
    let mut logs = Vec::new();
    for (rank, delay) in delay_first_gpu_write.into_iter().enumerate() {
        let (cmd_tx, cmd_rx) = std_mpsc::channel::<WorkerCmd>();
        let (done_tx, done_rx) = std_mpsc::channel::<anyhow::Result<WorkerResult>>();
        txs.push(cmd_tx);
        rxs.push(done_rx);
        let log = Arc::new(Mutex::new(SinkLog::default()));
        logs.push(Arc::clone(&log));
        handles.push(thread::spawn(move || {
            let mut sink = FakeSink {
                log,
                delay_first_gpu_write: (!delay.is_zero()).then_some(delay),
            };
            while let Ok(cmd) = cmd_rx.recv() {
                match cmd {
                    WorkerCmd::PersistRestore(job) => {
                        let (done, skipped) = run_rank_restore(&job, rank as u32, &mut sink);
                        let res = Ok(WorkerResult::PersistRestored { done, skipped });
                        if done_tx.send(res).is_err() {
                            break;
                        }
                    }
                    WorkerCmd::Shutdown => break,
                    other => {
                        drop(other);
                        let _ = done_tx.send(Err(anyhow::anyhow!(
                            "fake restore worker got unexpected command"
                        )));
                        break;
                    }
                }
            }
        }));
    }
    (txs, rxs, handles, logs)
}

pub(super) fn shutdown_restore_workers(
    txs: &[std_mpsc::Sender<WorkerCmd>],
    handles: Vec<thread::JoinHandle<()>>,
) {
    for tx in txs {
        let _ = tx.send(WorkerCmd::Shutdown);
    }
    for handle in handles {
        let _ = handle.join();
    }
}

pub(super) type SingleRestoreWorker = (
    std_mpsc::Sender<WorkerCmd>,
    std_mpsc::Receiver<anyhow::Result<WorkerResult>>,
    thread::JoinHandle<()>,
);

/// One rank whose FIRST `PersistRestore` reply is parked until `gate` fires: the coordinator
/// provably cannot receive it before the test opens the gate (no timing guesses).
pub(super) fn spawn_gated_restore_worker(gate: std_mpsc::Receiver<()>) -> SingleRestoreWorker {
    let (cmd_tx, cmd_rx) = std_mpsc::channel::<WorkerCmd>();
    let (done_tx, done_rx) = std_mpsc::channel::<anyhow::Result<WorkerResult>>();
    let handle = thread::spawn(move || {
        let mut sink = FakeSink {
            log: Arc::new(Mutex::new(SinkLog::default())),
            delay_first_gpu_write: None,
        };
        let mut gate = Some(gate);
        while let Ok(cmd) = cmd_rx.recv() {
            match cmd {
                WorkerCmd::PersistRestore(job) => {
                    if let Some(gate) = gate.take() {
                        let _ = gate.recv();
                    }
                    let (done, skipped) = run_rank_restore(&job, 0, &mut sink);
                    if done_tx
                        .send(Ok(WorkerResult::PersistRestored { done, skipped }))
                        .is_err()
                    {
                        break;
                    }
                }
                WorkerCmd::Shutdown => break,
                other => {
                    drop(other);
                    let _ = done_tx.send(Err(anyhow::anyhow!(
                        "fake restore worker got unexpected command"
                    )));
                    break;
                }
            }
        }
    });
    (cmd_tx, done_rx, handle)
}

/// One rank that reproduces the FULL late-reply choreography deterministically, driven only
/// by COMMAND arrival (never by sleeps):
/// * entry #1 (LRU-newest): the reply is parked, so the coordinator's per-entry budget
///   expires first → coordinator-side `Timeout` skip + `stale_pending` accounting;
/// * when entry #2's command arrives (which can only happen AFTER that timeout), the worker
///   flushes the stale entry-#1 reply (coordinator must DISCARD it by hash mismatch),
///   answers entry #2 normally, and then emits a duplicate stale reply for entry #1 that
///   must be swallowed by the final drain (never leak past `execute_persist_restore_workers`).
pub(super) fn spawn_reordering_restore_worker() -> SingleRestoreWorker {
    let (cmd_tx, cmd_rx) = std_mpsc::channel::<WorkerCmd>();
    let (done_tx, done_rx) = std_mpsc::channel::<anyhow::Result<WorkerResult>>();
    let handle = thread::spawn(move || {
        let mut sink = FakeSink {
            log: Arc::new(Mutex::new(SinkLog::default())),
            delay_first_gpu_write: None,
        };
        let mut parked: Option<Arc<PersistRestoreJob>> = None;
        let mut flushed = false;
        while let Ok(cmd) = cmd_rx.recv() {
            match cmd {
                WorkerCmd::PersistRestore(job) => {
                    if parked.is_none() && !flushed {
                        parked = Some(job);
                        continue;
                    }
                    let mut stale_done: Vec<(u64, u64)> = Vec::new();
                    if let Some(first) = parked.take() {
                        let (done, skipped) = run_rank_restore(&first, 0, &mut sink);
                        stale_done = done.clone();
                        flushed = true;
                        if done_tx
                            .send(Ok(WorkerResult::PersistRestored { done, skipped }))
                            .is_err()
                        {
                            break;
                        }
                    }
                    let (done, skipped) = run_rank_restore(&job, 0, &mut sink);
                    if done_tx
                        .send(Ok(WorkerResult::PersistRestored { done, skipped }))
                        .is_err()
                    {
                        break;
                    }
                    if !stale_done.is_empty()
                        && done_tx
                            .send(Ok(WorkerResult::PersistRestored {
                                done: stale_done,
                                skipped: Vec::new(),
                            }))
                            .is_err()
                    {
                        break;
                    }
                }
                WorkerCmd::Shutdown => break,
                other => {
                    drop(other);
                    let _ = done_tx.send(Err(anyhow::anyhow!(
                        "fake restore worker got unexpected command"
                    )));
                    break;
                }
            }
        }
    });
    (cmd_tx, done_rx, handle)
}
