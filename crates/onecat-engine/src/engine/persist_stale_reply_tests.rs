// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Cross-command persist reply isolation tests: a late RESTOREALL reply
// left in a rank channel after a startup timeout must not poison a later SAVEALL.

use std::fs;
use std::sync::mpsc as std_mpsc;
use std::thread;
use std::time::Duration;

use super::super::single_node_persist::execute_persist_save_workers;
use super::super::types::{WorkerCmd, WorkerResult};
use super::persist_harness::*;
use super::{MIN_FREE_DISK_BYTES, MIN_FREE_RAM_BYTES, run_rank_save};

#[test]
fn save_discards_stale_restore_worker_reply() {
    let dir = test_persist_dir("save-stale-restore");
    let snapshot = handcrafted_snapshot();
    let request = request_for(&dir, Duration::from_secs(10));
    let mut txs = Vec::new();
    let mut rxs = Vec::new();
    let mut handles = Vec::new();
    for rank in 0..2usize {
        let (cmd_tx, cmd_rx) = std_mpsc::channel::<WorkerCmd>();
        let (done_tx, done_rx) = std_mpsc::channel::<anyhow::Result<WorkerResult>>();
        txs.push(cmd_tx);
        rxs.push(done_rx);
        handles.push(thread::spawn(move || {
            let mut source = FakeSource::new(std::iter::empty::<i32>());
            while let Ok(cmd) = cmd_rx.recv() {
                match cmd {
                    WorkerCmd::PersistSave(job) => {
                        // A timed-out startup restore may finish after serving begins and leave
                        // this reply queued ahead of the next save's real reply.
                        if done_tx
                            .send(Ok(WorkerResult::PersistRestored {
                                done: Vec::new(),
                                skipped: Vec::new(),
                            }))
                            .is_err()
                        {
                            break;
                        }
                        let res = run_rank_save(&job, rank as u32, &mut source)
                            .map(|(written, skipped)| fake_saved(written, skipped));
                        if done_tx.send(res).is_err() {
                            break;
                        }
                    }
                    WorkerCmd::Shutdown => break,
                    other => {
                        drop(other);
                        let _ = done_tx.send(Err(anyhow::anyhow!(
                            "fake stale-reply save worker got unexpected command"
                        )));
                        break;
                    }
                }
            }
        }));
    }

    let report = execute_persist_save_workers(
        &txs,
        &rxs,
        &snapshot,
        &request,
        &FixedProbe {
            disk: Some(MIN_FREE_DISK_BYTES * 16),
            ram: Some(MIN_FREE_RAM_BYTES * 16),
        },
    )
    .expect("stale restore reply must be discarded before the save reply");
    shutdown_save_workers(&txs, handles);

    assert_eq!(report.entries, 2);
    assert!(report.skipped.is_empty());
    let _ = fs::remove_dir_all(&dir);
}
