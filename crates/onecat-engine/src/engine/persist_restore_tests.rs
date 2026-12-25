// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Prefix-cache persist RESTOREALL orchestration tests (task 10B): fake restore
// workers drive real save files back through `execute_persist_restore_workers` (coordinator-free,
// mirroring the SAVEALL flows in `persist_tests.rs`). Covers the brief's six restore flows, the
// adaptive-counter flows, and the chains-sidecar degradation matrix at the CALL SITE (missing or
// unparseable `chains.bin` both skip every L1 entry as `Missing` while L2/adaptive stay unaffected).

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex, mpsc as std_mpsc};
use std::thread;
use std::time::{Duration, Instant};

use onecat_kv::PrefixKey;
use onecat_kv::hicache::L2EntryRecord;
use onecat_kv::persist::build_save_manifest;
use onecat_kv::persist::format::{checksum, entry_file_name, entry_name};
use onecat_kv::persist::index::{read_index, write_index};
use onecat_kv::persist::plan::SkipReason;
use onecat_kv::prefix_state::{CheckpointRecord, CheckpointTier, HybridStateKind};
use onecat_kv::unified_radix::RadixPathRecord;

use super::super::persist_restore::{
    PersistRestoreRequest, RankRestoreSink, execute_persist_restore_workers, run_rank_restore,
};
use super::super::single_node_persist::execute_persist_save_workers;
use super::super::types::{SchedulerRebuildConfig, WorkerCmd, WorkerResult};
use super::AdaptiveCounters;
use super::persist_harness::*;
use crate::scheduler::{ContinuousScheduler, PersistSnapshot};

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

struct FakeSink {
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

type FakeRestoreWorkers = (
    Vec<std_mpsc::Sender<WorkerCmd>>,
    Vec<std_mpsc::Receiver<anyhow::Result<WorkerResult>>>,
    Vec<thread::JoinHandle<()>>,
    Vec<Arc<Mutex<SinkLog>>>,
);

/// Worker threads executing `WorkerCmd::PersistRestore` against a `FakeSink`.
/// `delay_first_gpu_write[rank]` makes that rank's first GPU write slow (per-entry limit flow).
fn spawn_restore_workers(delay_first_gpu_write: Vec<Duration>) -> FakeRestoreWorkers {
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

fn shutdown_restore_workers(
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

// ---------------------------------------------------------------------------
// Shared fixtures.
// ---------------------------------------------------------------------------

fn restore_request_for(dir: &Path, per_entry_limit: Duration) -> PersistRestoreRequest {
    PersistRestoreRequest {
        dir: dir.to_path_buf(),
        fingerprint: TEST_FINGERPRINT,
        block_size: 4,
        per_entry_limit,
        deadline: Instant::now() + Duration::from_secs(30),
    }
}

/// Scheduler with every restore target tier live: 32 free L1 blocks, 8 free hybrid GDN slots
/// (`[8..16)`) and a ~10 MiB L2 HiCache budget.
fn restore_sched() -> ContinuousScheduler {
    let cfg = SchedulerRebuildConfig {
        has_gdn: true,
        hicache_cpu_gb: 0.01,
        ..test_sched_cfg(false)
    };
    cfg.build(32, 8, 8, 8, 0, 0, KV_BYTES_PER_BLOCK, GDN_BYTES_PER_SLOT)
}

fn save_to_dir(dir: &Path, snapshot: &PersistSnapshot) {
    save_to_dir_world(dir, snapshot, 2);
}

fn save_to_dir_world(dir: &Path, snapshot: &PersistSnapshot, world: usize) {
    let request = request_for(dir, Duration::from_secs(10));
    let ranks = vec![HashSet::new(); world];
    let (txs, rxs, handles, _records) = spawn_save_workers(ranks);
    let report = execute_persist_save_workers(
        &txs,
        &rxs,
        snapshot,
        &request,
        &FixedProbe {
            disk: None,
            ram: None,
        },
    )
    .expect("save must succeed");
    assert!(
        report.skipped.is_empty(),
        "save skipped: {:?}",
        report.skipped
    );
    shutdown_save_workers(&txs, handles);
}

/// One L1 radix path whose 2-block hash chain is REAL (`PrefixKey::from_tokens`), so a restored
/// adopt is hit-testable by the same tokens, plus one checkpoint mounted on the first key.
fn snapshot_real_chain_with_checkpoint() -> PersistSnapshot {
    let tokens: Vec<i32> = (1..=9).collect();
    let keys = PrefixKey::from_tokens(&tokens[..8], 4).block_hashes;
    let paths = vec![RadixPathRecord {
        keys: keys.clone(),
        blocks: vec![0, 1],
        last_tick: 10,
    }];
    let checkpoints = vec![CheckpointRecord {
        block_hash: keys[0],
        token_count: 4,
        tier: CheckpointTier::Endpoint,
        is_fork: false,
        hit_count: 2,
        last_tick: 8,
    }];
    let mut gdn_slots = HashMap::new();
    gdn_slots.insert(keys[0], 3i32);
    PersistSnapshot {
        manifest: build_save_manifest(
            &paths,
            &checkpoints,
            &[],
            4,
            KV_BYTES_PER_BLOCK as u64,
            GDN_BYTES_PER_SLOT as u64,
        ),
        checkpoints,
        adaptive: AdaptiveCounters::default(),
        kv_bytes_per_block: KV_BYTES_PER_BLOCK as u64,
        state_bytes_per_slot: GDN_BYTES_PER_SLOT as u64,
        gdn_slots,
    }
}

fn snapshot_two_l1_paths() -> PersistSnapshot {
    let paths = vec![
        RadixPathRecord {
            keys: vec![HASH_A1, HASH_A2],
            blocks: vec![0, 1],
            last_tick: 10,
        },
        RadixPathRecord {
            keys: vec![HASH_B1, HASH_B2],
            blocks: vec![2, 3],
            last_tick: 15,
        },
    ];
    PersistSnapshot {
        manifest: build_save_manifest(&paths, &[], &[], 4, KV_BYTES_PER_BLOCK as u64, 0),
        checkpoints: Vec::new(),
        adaptive: AdaptiveCounters::default(),
        kv_bytes_per_block: KV_BYTES_PER_BLOCK as u64,
        state_bytes_per_slot: 0,
        gdn_slots: HashMap::new(),
    }
}

fn snapshot_l2_only(adaptive: AdaptiveCounters, with_gdn: bool) -> PersistSnapshot {
    let l2 = vec![L2EntryRecord {
        block_hash: HASH_C,
        slot_id: 5,
        last_tick: 20,
        hit_count: 3,
        has_gdn: with_gdn,
    }];
    // A checkpoint mounted on the L2 hash is what makes the save emit the GDN host segment.
    let checkpoints: Vec<CheckpointRecord> = if with_gdn {
        vec![CheckpointRecord {
            block_hash: HASH_C,
            token_count: 4,
            tier: CheckpointTier::Endpoint,
            is_fork: false,
            hit_count: 1,
            last_tick: 18,
        }]
    } else {
        Vec::new()
    };
    PersistSnapshot {
        manifest: build_save_manifest(
            &[],
            &checkpoints,
            &l2,
            4,
            KV_BYTES_PER_BLOCK as u64,
            if with_gdn {
                GDN_BYTES_PER_SLOT as u64
            } else {
                0
            },
        ),
        checkpoints,
        adaptive,
        kv_bytes_per_block: KV_BYTES_PER_BLOCK as u64,
        state_bytes_per_slot: if with_gdn {
            GDN_BYTES_PER_SLOT as u64
        } else {
            0
        },
        gdn_slots: HashMap::new(),
    }
}

fn h2d_count(logs: &[Arc<Mutex<SinkLog>>]) -> usize {
    logs.iter().map(|log| log.lock().unwrap().h2d.len()).sum()
}

// ---------------------------------------------------------------------------
// Brief flows (task 10 step 1, names verbatim).
// ---------------------------------------------------------------------------

#[test]
fn restore_missing_dir_is_cold_start_no_error() {
    let dir = test_persist_dir("restore-cold");
    let mut sched = restore_sched();
    let (txs, rxs, handles, logs) = spawn_restore_workers(vec![Duration::ZERO, Duration::ZERO]);

    let report = execute_persist_restore_workers(
        &mut sched,
        &txs,
        &rxs,
        &restore_request_for(&dir, Duration::from_secs(5)),
    )
    .expect("a missing persist dir is a cold start, not an error");

    assert_eq!(report.restored, 0);
    assert!(
        report.skipped.is_empty(),
        "unexpected skips: {:?}",
        report.skipped
    );
    assert_eq!(report.tokens, 0);
    assert!(
        !dir.exists(),
        "restore must never create the persist directory"
    );
    assert_eq!(h2d_count(&logs), 0, "nothing may be dispatched");
    shutdown_restore_workers(&txs, handles);
}

#[test]
fn restore_corrupt_entry_skipped_others_loaded() {
    let dir = test_persist_dir("restore-corrupt");
    save_to_dir(&dir, &handcrafted_snapshot());
    let victim = dir.join(entry_file_name(HASH_A2, 0));
    let truncated = &fs::read(&victim).unwrap()[..40];
    fs::write(&victim, truncated).unwrap();

    let mut sched = restore_sched();
    let (txs, rxs, handles, logs) = spawn_restore_workers(vec![Duration::ZERO, Duration::ZERO]);
    let report = execute_persist_restore_workers(
        &mut sched,
        &txs,
        &rxs,
        &restore_request_for(&dir, Duration::from_secs(5)),
    )
    .expect("one corrupt entry keeps the restore Ok");

    assert_eq!(report.restored, 1, "skipped: {:?}", report.skipped);
    assert_eq!(
        report.skipped,
        vec![(entry_name(HASH_A2), SkipReason::Corrupt)]
    );
    let hicache = sched.kv_pool.hicache().expect("hicache enabled");
    assert!(hicache.contains(HASH_C), "L2 entry must still restore");
    assert_eq!(
        h2d_count(&logs),
        0,
        "the corrupt entry must never reach a worker"
    );
    shutdown_restore_workers(&txs, handles);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn restore_fingerprint_mismatch_skips_all() {
    let dir = test_persist_dir("restore-fp");
    save_to_dir(&dir, &handcrafted_snapshot());
    let mut records = read_index(&dir).expect("index readable");
    for record in &mut records {
        record.fingerprint ^= 1;
    }
    write_index(&dir, &records).expect("index rewritten");

    let mut sched = restore_sched();
    let (txs, rxs, handles, logs) = spawn_restore_workers(vec![Duration::ZERO, Duration::ZERO]);
    let report = execute_persist_restore_workers(
        &mut sched,
        &txs,
        &rxs,
        &restore_request_for(&dir, Duration::from_secs(5)),
    )
    .expect("a fingerprint mismatch is a skip, not an error");

    assert_eq!(report.restored, 0);
    assert_eq!(report.skipped.len(), 2);
    assert!(
        report
            .skipped
            .iter()
            .all(|(_, reason)| *reason == SkipReason::Config),
        "fingerprint mismatch must map to Config: {:?}",
        report.skipped
    );
    // Spec §4: mismatched archives are kept, never deleted or rewritten.
    assert!(dir.join(entry_file_name(HASH_A2, 0)).is_file());
    assert!(dir.join(entry_file_name(HASH_C, 1)).is_file());
    assert!(dir.join("index.bin").is_file());
    assert_eq!(h2d_count(&logs), 0);
    shutdown_restore_workers(&txs, handles);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn restore_l1_entry_adopts_into_radix_and_hits() {
    let dir = test_persist_dir("restore-l1");
    let snapshot = snapshot_real_chain_with_checkpoint();
    let saved_keys = snapshot.manifest.entries[0].keys.clone();
    save_to_dir(&dir, &snapshot);

    let mut sched = restore_sched();
    let (txs, rxs, handles, logs) = spawn_restore_workers(vec![Duration::ZERO, Duration::ZERO]);
    let report = execute_persist_restore_workers(
        &mut sched,
        &txs,
        &rxs,
        &restore_request_for(&dir, Duration::from_secs(5)),
    )
    .expect("L1 restore must succeed");
    shutdown_restore_workers(&txs, handles);

    assert_eq!(report.restored, 1, "skipped: {:?}", report.skipped);
    assert!(report.skipped.is_empty());
    assert_eq!(report.tokens, 8);

    // The restored chain is hit-testable by the SAME tokens that produced it.
    let tokens: Vec<i32> = (1..=9).collect();
    assert_eq!(
        sched.peek_prefix_hashes_for_persist(&tokens),
        saved_keys,
        "restored L1 entry must hit the saved root-to-leaf chain"
    );

    // The mounted checkpoint is registered on its claimed GDN slot.
    let hybrid = sched.hybrid_cache.as_ref().expect("hybrid cache live");
    let entry = hybrid
        .get(saved_keys[0])
        .expect("restored checkpoint registered");
    assert!(
        matches!(entry.state, HybridStateKind::GdnSlot(_)),
        "checkpoint must mount a GDN slot, got {:?}",
        entry.state
    );

    // H2D sequence: both KV blocks in path order with the saved bytes, then the GDN slot.
    let log = logs[0].lock().unwrap().clone();
    let blocks: Vec<Vec<u8>> = log
        .h2d
        .iter()
        .filter(|(kind, _, _)| kind == "kv-block")
        .map(|(_, _, bytes)| bytes.clone())
        .collect();
    assert_eq!(
        blocks,
        vec![fake_bytes(0), fake_bytes(1)],
        "KV bytes in path order"
    );
    let states: Vec<(i64, Vec<u8>)> = log
        .h2d
        .iter()
        .filter(|(kind, _, _)| kind == "gdn-slot")
        .map(|(_, id, bytes)| (*id, bytes.clone()))
        .collect();
    assert_eq!(states.len(), 1, "one restored checkpoint");
    assert_eq!(states[0].1, fake_bytes(3), "GDN bytes from the saved slot");
    assert!(log.l2_kv.is_empty() && log.l2_gdn.is_empty());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn restore_l2_entry_registers_without_gpu_touch() {
    let dir = test_persist_dir("restore-l2");
    save_to_dir(&dir, &snapshot_l2_only(AdaptiveCounters::default(), true));

    let mut sched = restore_sched();
    let (txs, rxs, handles, logs) = spawn_restore_workers(vec![Duration::ZERO, Duration::ZERO]);
    let report = execute_persist_restore_workers(
        &mut sched,
        &txs,
        &rxs,
        &restore_request_for(&dir, Duration::from_secs(5)),
    )
    .expect("L2 restore must succeed");
    shutdown_restore_workers(&txs, handles);

    assert_eq!(report.restored, 1, "skipped: {:?}", report.skipped);
    let hicache = sched.kv_pool.hicache().expect("hicache enabled");
    assert!(hicache.contains(HASH_C), "L2 entry must register");
    assert!(
        hicache.has_gdn_snapshot(HASH_C),
        "has_gdn must survive registration"
    );

    // Zero DMA: no H2D call at all, only host-slab memcpys into the reserved slot.
    assert_eq!(h2d_count(&logs), 0, "L2 restore must never touch the GPU");
    for log in &logs {
        let log = log.lock().unwrap();
        assert_eq!(log.l2_kv.len(), 1, "one KV memcpy per rank");
        let slot = *log.l2_kv.keys().next().unwrap();
        assert_eq!(
            log.l2_kv.get(&slot).unwrap(),
            &fake_bytes(5),
            "KV bytes land in the reserved slab slot"
        );
        assert_eq!(
            log.l2_gdn.get(&slot),
            Some(&fake_bytes(5)),
            "GDN bytes land in gdn_bufs under the SAME reserved slot key"
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn restore_respects_per_entry_limit() {
    let dir = test_persist_dir("restore-limit");
    // Single-rank archive: the one restore worker's slow first H2D must time out exactly
    // the first (LRU-newest) entry while the second still restores.
    save_to_dir_world(&dir, &snapshot_two_l1_paths(), 1);

    let mut sched = restore_sched();
    // Rank 0's first GPU write outlives the 200 ms per-entry limit: that entry must skip as
    // Timeout while the next one still restores.
    let (txs, rxs, handles, _logs) = spawn_restore_workers(vec![Duration::from_millis(350)]);
    let started = Instant::now();
    let report = execute_persist_restore_workers(
        &mut sched,
        &txs,
        &rxs,
        &restore_request_for(&dir, Duration::from_millis(200)),
    )
    .expect("a slow entry must not fail the whole restore");
    let elapsed = started.elapsed();
    shutdown_restore_workers(&txs, handles);

    // Plan order is last_tick desc: path B (tick 15) first, path A (tick 10) second.
    assert_eq!(report.restored, 1, "skipped: {:?}", report.skipped);
    assert_eq!(
        report.skipped,
        vec![(entry_name(HASH_B2), SkipReason::Timeout)]
    );
    assert!(
        elapsed < Duration::from_secs(10),
        "restore must keep moving: {elapsed:?}"
    );
    // Entry files are never deleted, whatever the outcome (adjudication 8).
    assert!(dir.join(entry_file_name(HASH_B2, 0)).is_file());
    let _ = fs::remove_dir_all(&dir);
}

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
