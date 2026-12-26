// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — RESTOREALL extra-flow tests: adaptive-counter application, chains-sidecar
// degradation at the call site (missing or unparseable `chains.bin` both skip every L1 entry
// as `Missing` while L2/adaptive stay unaffected), and the task 11 late-release guarantee
// (a timed-out entry's block reservations are only released after the closing drain).
// Core flows live in `persist_restore_tests.rs`; fixtures in `persist_restore_fixtures_tests.rs`.

use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex, mpsc as std_mpsc};
use std::thread;
use std::time::Duration;

use onecat_kv::persist::format::{checksum, entry_file_name, entry_name};
use onecat_kv::persist::plan::SkipReason;
use onecat_kv::persist::{Tier, read_index};

use super::super::persist_restore::{
    PersistRestoreJob, RankRestoreSink, execute_persist_restore_workers, run_rank_restore,
};
use super::super::types::{SchedulerRebuildConfig, WorkerCmd, WorkerResult};
use super::AdaptiveCounters;
use super::persist_harness::*;
use super::restore_fakes::*;
use super::restore_fixtures::*;

// ---------------------------------------------------------------------------
// Adaptive counters (spec §7).
// ---------------------------------------------------------------------------

fn non_default_counters() -> AdaptiveCounters {
    AdaptiveCounters {
        overrides: 7,
        samples: [1, 2, 3, 4, 5, 6, 7],
        cells: vec![(
            crate::scheduler::AdaptiveShape {
                rows: 1,
                context_log2: 12,
                logits: false,
            },
            std::array::from_fn(|k| crate::scheduler::AdaptivePrice {
                seconds: 0.01 * (k as f64 + 1.0),
                samples: k,
            }),
        )],
    }
}

#[test]
fn restore_applies_adaptive_counters() {
    let dir = test_persist_dir("restore-adaptive");
    let counters = non_default_counters();
    save_to_dir(&dir, &snapshot_l2_only(counters.clone(), false));

    let mut sched = restore_sched();
    let (txs, rxs, handles, _logs) = spawn_restore_workers(vec![Duration::ZERO, Duration::ZERO]);
    let report = execute_persist_restore_workers(
        &mut sched,
        &txs,
        &rxs,
        &restore_request_for(&dir, Duration::from_secs(5)),
    )
    .expect("restore with adaptive counters");
    shutdown_restore_workers(&txs, handles);

    assert_eq!(report.restored, 1);
    assert_eq!(
        sched.persist_snapshot().adaptive,
        counters,
        "RoundCosts must match the saved counters field by field"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn restore_missing_adaptive_is_not_fatal() {
    let dir = test_persist_dir("restore-adaptive-missing");
    save_to_dir(&dir, &snapshot_l2_only(non_default_counters(), false));
    fs::remove_file(dir.join("adaptive.bin")).expect("adaptive.bin exists");

    let mut sched = restore_sched();
    let (txs, rxs, handles, _logs) = spawn_restore_workers(vec![Duration::ZERO, Duration::ZERO]);
    let report = execute_persist_restore_workers(
        &mut sched,
        &txs,
        &rxs,
        &restore_request_for(&dir, Duration::from_secs(5)),
    )
    .expect("a missing adaptive.bin must not fail the restore");
    shutdown_restore_workers(&txs, handles);

    assert_eq!(report.restored, 1, "skipped: {:?}", report.skipped);
    assert_eq!(
        sched.persist_snapshot().adaptive,
        AdaptiveCounters::default(),
        "defaults must survive a missing sidecar"
    );
    let _ = fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// Chains-sidecar degradation at the call site (adjudication 1): `Ok(None)` and `Err`
// must collapse into the SAME behavior — every L1 entry `Missing`, L2 untouched.
// ---------------------------------------------------------------------------

fn assert_l1_skipped_missing_l2_survives(dir: &Path) {
    let mut sched = restore_sched();
    let (txs, rxs, handles, logs) = spawn_restore_workers(vec![Duration::ZERO, Duration::ZERO]);
    let report = execute_persist_restore_workers(
        &mut sched,
        &txs,
        &rxs,
        &restore_request_for(dir, Duration::from_secs(5)),
    )
    .expect("a chains failure must degrade, never fail the restore");
    shutdown_restore_workers(&txs, handles);

    assert_eq!(report.restored, 1, "skipped: {:?}", report.skipped);
    assert_eq!(
        report.skipped,
        vec![(entry_name(HASH_A2), SkipReason::Missing)]
    );
    assert!(
        sched.kv_pool.hicache().unwrap().contains(HASH_C),
        "L2 restore is unaffected by the chains table"
    );
    assert_eq!(
        h2d_count(&logs),
        0,
        "no L1 entry may reach a worker without keys"
    );
    assert!(
        dir.join(entry_file_name(HASH_A2, 0)).is_file(),
        "files kept"
    );
}

#[test]
fn restore_chains_missing_skips_l1_keeps_l2() {
    let dir = test_persist_dir("restore-chains-missing");
    save_to_dir(&dir, &handcrafted_snapshot());
    fs::remove_file(dir.join("chains.bin")).expect("chains.bin exists");
    assert_l1_skipped_missing_l2_survives(&dir);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn restore_chains_unparseable_degrades_like_missing() {
    // Checksummed but unparseable content (unknown tier byte) makes `read_chains` Err — the
    // call site must degrade it EXACTLY like the missing-table case, never a second semantic.
    let dir = test_persist_dir("restore-chains-err");
    save_to_dir(&dir, &handcrafted_snapshot());
    let mut bytes: Vec<u8> = Vec::new();
    bytes.extend_from_slice(b"ONECCHN1");
    bytes.extend_from_slice(&1u32.to_le_bytes());
    bytes.extend_from_slice(&TEST_FINGERPRINT.to_le_bytes());
    bytes.extend_from_slice(&1u32.to_le_bytes()); // entry_count
    bytes.extend_from_slice(&HASH_A2.to_le_bytes()); // terminal_hash
    bytes.extend_from_slice(&2u32.to_le_bytes()); // key_count
    bytes.extend_from_slice(&HASH_A1.to_le_bytes());
    bytes.extend_from_slice(&HASH_A2.to_le_bytes());
    bytes.extend_from_slice(&1u32.to_le_bytes()); // checkpoint_count
    bytes.extend_from_slice(&HASH_A1.to_le_bytes()); // block_hash
    bytes.extend_from_slice(&4u64.to_le_bytes()); // token_count
    bytes.push(7); // unknown tier byte => Err
    bytes.push(0); // is_fork
    bytes.extend_from_slice(&0u64.to_le_bytes()); // hit_count
    bytes.extend_from_slice(&0u64.to_le_bytes()); // last_tick
    let digest = checksum(&bytes);
    bytes.extend_from_slice(&digest.to_le_bytes());
    fs::write(dir.join("chains.bin"), &bytes).unwrap();
    assert_l1_skipped_missing_l2_survives(&dir);
    let _ = fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// Late-release contract (task 11 review): a coordinator-side per-entry timeout must NOT
// return that entry's block/GDN reservations to the pool while a rank reply is still
// outstanding — a rank worker still streaming H2D would otherwise overwrite blocks that a
// later entry re-reserved. The release is deferred until after the closing drain.
// ---------------------------------------------------------------------------

/// Restore sink recording every GPU write target (block/slot id) in dispatch order.
struct BlockLogSink {
    log: Arc<Mutex<SinkLog>>,
}

impl RankRestoreSink for BlockLogSink {
    fn write_l1_block(&mut self, block: i32, bytes: &[u8]) -> anyhow::Result<usize> {
        self.log.lock().unwrap().h2d.push((
            "kv-block".to_string(),
            i64::from(block),
            bytes.to_vec(),
        ));
        Ok(bytes.len())
    }
    fn write_l1_state(&mut self, gdn_slot: i32, bytes: &[u8]) -> anyhow::Result<usize> {
        self.log.lock().unwrap().h2d.push((
            "gdn-slot".to_string(),
            i64::from(gdn_slot),
            bytes.to_vec(),
        ));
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

type BlockWorker = (
    std_mpsc::Sender<WorkerCmd>,
    std_mpsc::Receiver<anyhow::Result<WorkerResult>>,
    thread::JoinHandle<()>,
    Arc<Mutex<SinkLog>>,
);

/// Same command-driven late-reply choreography as `spawn_reordering_restore_worker`, but
/// with a block-id-logging sink so the test can pin WHICH physical blocks each entry was
/// written into.
fn spawn_reordering_worker_logging_blocks() -> BlockWorker {
    let (cmd_tx, cmd_rx) = std_mpsc::channel::<WorkerCmd>();
    let (done_tx, done_rx) = std_mpsc::channel::<anyhow::Result<WorkerResult>>();
    let log = Arc::new(Mutex::new(SinkLog::default()));
    let worker_log = Arc::clone(&log);
    let handle = thread::spawn(move || {
        let mut sink = BlockLogSink { log: worker_log };
        let mut parked: Option<Arc<PersistRestoreJob>> = None;
        while let Ok(cmd) = cmd_rx.recv() {
            match cmd {
                WorkerCmd::PersistRestore(job) => {
                    if parked.is_none() {
                        parked = Some(job);
                        continue;
                    }
                    let mut stale_done: Vec<(u64, u64)> = Vec::new();
                    if let Some(first) = parked.take() {
                        let (done, skipped) = run_rank_restore(&first, 0, &mut sink);
                        stale_done = done.clone();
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
                        "block-logging fake worker got unexpected command"
                    )));
                    break;
                }
            }
        }
    });
    (cmd_tx, done_rx, handle, log)
}

#[test]
fn timed_out_entry_blocks_release_only_after_the_final_drain() {
    let dir = test_persist_dir("restore-late-release");
    save_to_dir_world(&dir, &snapshot_two_l1_paths(), 1);
    let (tx, rx, handle, log) = spawn_reordering_worker_logging_blocks();
    let (txs, rxs) = (vec![tx], vec![rx]);

    // 3-block pool: entry B (LRU-newest, 2 blocks) times out on the coordinator while its
    // reply is parked; entry A (2 blocks) can then only be reserved if B's blocks went back
    // to the pool BEFORE the closing drain — that is precisely the late-release bug.
    let cfg = SchedulerRebuildConfig {
        has_gdn: true,
        hicache_cpu_gb: 0.01,
        ..test_sched_cfg(false)
    };
    let mut sched = cfg.build(3, 8, 8, 8, 0, 0, KV_BYTES_PER_BLOCK, GDN_BYTES_PER_SLOT);
    let free_before = sched.kv_pool.free_blocks();
    assert_eq!(free_before, 3);

    let report = execute_persist_restore_workers(
        &mut sched,
        &txs,
        &rxs,
        &restore_request_for(&dir, Duration::from_millis(100)),
    )
    .expect("a parked reply must not fail the restore");

    assert_eq!(report.restored, 0, "skipped: {:?}", report.skipped);
    assert_eq!(
        report.skipped,
        vec![
            (entry_name(HASH_B2), SkipReason::Timeout),
            (entry_name(HASH_A2), SkipReason::Budget),
        ],
        "entry A must starve (Budget) while the timed-out entry B still holds its blocks"
    );
    // B was the only entry ever dispatched: its parked reply means its 2 blocks stayed
    // reserved through entry A's reservation attempt (never re-reservable while a late H2D
    // could still land), and the drain's bounded wait expired without a late reply.
    let written: Vec<i64> = log
        .lock()
        .unwrap()
        .h2d
        .iter()
        .map(|(_, id, _)| *id)
        .collect();
    assert!(
        written.is_empty(),
        "entry A must never be dispatched (and B's parked job triggered) while B's blocks \
         are still owed to the drain: {written:?}"
    );
    // After the closing drain the timed-out reservation is back in the pool (nothing was
    // adopted, so the full pool is free again).
    assert_eq!(
        sched.kv_pool.free_blocks(),
        free_before,
        "the timed-out entry's blocks must return to the pool after the final drain"
    );
    assert!(matches!(
        rxs[0].try_recv(),
        Err(std_mpsc::TryRecvError::Empty)
    ));

    let _ = txs[0].send(WorkerCmd::Shutdown);
    let _ = handle.join();
    let _ = fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// Index v2 heat/shard replay (task P2): SAVEALL commits `freq_estimate` + `dcp_shard` into
// index.bin and RESTOREALL replays both onto the live L2 entry.
// ---------------------------------------------------------------------------

#[test]
fn restore_replays_l2_freq_estimate_and_dcp_shard_from_index() {
    let dir = test_persist_dir("restore-freq-shard");
    // Fixture L2 entry: hit_count 3, dcp_shard 1 (see `snapshot_l2_only`).
    save_to_dir(&dir, &snapshot_l2_only(AdaptiveCounters::default(), false));

    let index = read_index(&dir).expect("committed index must exist after saveall");
    let record = index
        .iter()
        .find(|record| record.tier == Tier::L2)
        .expect("fixture has one L2 record");
    assert_eq!(
        record.freq_estimate, 3,
        "SAVEALL must commit the entry's live heat byte"
    );
    assert_eq!(
        record.dcp_shard, 1,
        "SAVEALL must commit the owning DCP shard"
    );

    let mut sched = restore_sched();
    let (txs, rxs, handles, _logs) = spawn_restore_workers(vec![Duration::ZERO, Duration::ZERO]);
    let report = execute_persist_restore_workers(
        &mut sched,
        &txs,
        &rxs,
        &restore_request_for(&dir, Duration::from_secs(5)),
    )
    .expect("restore with freq/shard replay");
    shutdown_restore_workers(&txs, handles);

    assert_eq!(report.restored, 1, "skipped: {:?}", report.skipped);
    let hicache = sched.kv_pool.hicache().expect("hicache enabled");
    assert!(hicache.contains(HASH_C));
    assert_eq!(
        hicache.dcp_shard_of(HASH_C),
        Some(1),
        "the saved DCP shard must be passed through onto the restored entry"
    );
    let (_, _, hits) = hicache
        .hot_entries()
        .into_iter()
        .find(|(hash, _, _)| *hash == HASH_C)
        .expect("restored entry is hot-listed");
    assert_eq!(
        hits, 3,
        "the restored entry must carry its saved heat, not cold-start at zero"
    );
    let _ = fs::remove_dir_all(&dir);
}
