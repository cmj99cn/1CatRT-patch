// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Prefix-cache persist SAVEALL orchestration tests: coordinator-free budget,
// per-entry-failure and index-commit-order coverage (fake workers driving real files to disk;
// real GPU D2H coverage lands in the task 12 V100 acceptance run). Shared fake harness and the
// fake-engine driven flows live in `persist_harness_tests.rs` (fakes) and
// `persist_adaptive_tests.rs` (adaptive/fingerprint/probe).

use std::collections::{HashMap, HashSet};
use std::fs;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, mpsc as std_mpsc};
use std::thread;
use std::time::{Duration, Instant};

use onecat_kv::persist::Tier;
use onecat_kv::persist::build_save_manifest;
use onecat_kv::persist::format::{checksum, entry_file_name, entry_name, read_entry};
use onecat_kv::persist::index::read_index;
use onecat_kv::persist::plan::SkipReason;
use onecat_kv::prefix_state::{CheckpointRecord, CheckpointTier};
use onecat_kv::unified_radix::RadixPathRecord;

use super::super::single_node::coordinator_loop;
use super::super::single_node_persist::execute_persist_save_workers;
use super::super::types::{EngineStats, SharedState, WorkerCmd, WorkerResult};
use super::persist_harness::*;
use super::{
    AdaptiveCounters, ChainRecord, MIN_FREE_DISK_BYTES, MIN_FREE_RAM_BYTES, PersistSnapshot,
    plan_save_entries, read_adaptive, read_chains, run_rank_save, write_chains,
};

#[test]
fn save_manifest_serializes_to_entries_and_index() {
    let dir = test_persist_dir("manifest");
    let snapshot = handcrafted_snapshot();
    assert_eq!(snapshot.manifest.entries.len(), 2);
    let request = request_for(&dir, Duration::from_secs(10));
    let (txs, rxs, handles, records) = spawn_save_workers(vec![HashSet::new(), HashSet::new()]);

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
    .expect("saveall must succeed");

    assert_eq!(report.entries, 2);
    assert!(
        report.skipped.is_empty(),
        "unexpected skips: {:?}",
        report.skipped
    );
    assert_eq!(report.tokens, snapshot.manifest.total_tokens);
    assert!(report.bytes > 0);

    // Both ranks wrote one file per manifest entry; block IDs hit D2H in path order.
    for rank in 0..2u32 {
        for hash in [HASH_A2, HASH_C] {
            let path = dir.join(entry_file_name(hash, rank));
            assert!(path.is_file(), "missing entry file {}", path.display());
        }
    }
    assert_eq!(*records[0].lock().unwrap(), vec![0, 1]);
    assert_eq!(*records[1].lock().unwrap(), vec![0, 1]);

    // Entry files carry the authoritative header + fake D2H payload.
    let (header, payload, _crc) =
        read_entry(&dir.join(entry_file_name(HASH_A2, 0)), 0, 2).expect("valid L1 entry");
    assert_eq!(header.tier, Tier::L1);
    assert_eq!(header.block_count, 2);
    assert_eq!(header.state_slot_count, 0);
    assert_eq!(header.kv_bytes_per_block, KV_BYTES_PER_BLOCK as u64);
    assert_eq!(header.state_bytes_per_slot, 0);
    assert_eq!(header.block_size, 4);
    assert_eq!(header.world_size, 2);
    assert_eq!(header.token_count, 8);
    assert_eq!(header.fingerprint, TEST_FINGERPRINT);
    assert_eq!(payload.len(), 2 * KV_BYTES_PER_BLOCK);
    assert_eq!(&payload[..KV_BYTES_PER_BLOCK], &fake_bytes(0));
    assert_eq!(&payload[KV_BYTES_PER_BLOCK..], &fake_bytes(1));

    let (l2_header, l2_payload, _) =
        read_entry(&dir.join(entry_file_name(HASH_C, 1)), 1, 2).expect("valid L2 entry");
    assert_eq!(l2_header.tier, Tier::L2);
    assert_eq!(l2_header.block_count, 1);
    assert_eq!(l2_payload, fake_bytes(5));

    // index.bin exists, most-recent-first, names line up with entry files.
    let index = read_index(&dir).expect("valid index");
    assert_eq!(index.len(), 2);
    assert_eq!(
        index[0].name,
        entry_name(HASH_C),
        "L2 (tick 20) sorts first"
    );
    assert_eq!(index[0].tier, Tier::L2);
    assert_eq!(index[0].token_count, 4);
    assert_eq!(index[0].fingerprint, TEST_FINGERPRINT);
    assert!(index[0].bytes > 0);
    assert_eq!(index[1].name, entry_name(HASH_A2));
    assert_eq!(index[1].tier, Tier::L1);
    assert_eq!(index[1].token_count, 8);

    // rank0 wrote adaptive.bin and it round-trips the snapshot counters.
    let adaptive = read_adaptive(&dir)
        .expect("adaptive.bin readable")
        .expect("adaptive written");
    assert_eq!(adaptive, snapshot.adaptive);

    shutdown_save_workers(&txs, handles);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn save_skips_failing_entry_and_keeps_others() {
    let dir = test_persist_dir("skip-entry");
    let snapshot = snapshot_with_second_path();
    assert_eq!(snapshot.manifest.entries.len(), 3);

    let request = request_for(&dir, Duration::from_secs(10));
    // rank 0 fails D2H on block 2 (first block of path B); rank 1 succeeds everywhere.
    let (txs, rxs, handles, _records) =
        spawn_save_workers(vec![HashSet::from([2]), HashSet::new()]);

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
    .expect("single failing entry keeps the save Ok");

    assert_eq!(report.entries, 2);
    assert_eq!(report.skipped.len(), 1);
    assert_eq!(report.skipped[0].0, entry_name(HASH_B2));
    assert_ne!(report.skipped[0].1, SkipReason::Budget);

    let index = read_index(&dir).expect("valid index");
    assert_eq!(index.len(), 2, "index only holds the fully written entries");
    assert!(index.iter().all(|r| r.name != entry_name(HASH_B2)));

    // Surviving entry files are retained and readable.
    assert!(dir.join(entry_file_name(HASH_A2, 0)).is_file());
    assert!(dir.join(entry_file_name(HASH_C, 1)).is_file());
    assert!(read_entry(&dir.join(entry_file_name(HASH_A2, 0)), 0, 2).is_ok());
    assert!(read_adaptive(&dir).unwrap().is_some());

    shutdown_save_workers(&txs, handles);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn save_skips_entries_when_disk_or_ram_floor_not_met() {
    let dir = test_persist_dir("budget");
    fs::create_dir_all(&dir).unwrap();
    let snapshot = snapshot_with_second_path();

    // Seed an OLD index and an old file for an entry the disk probe will reject.
    let old_index_path = dir.join("index.bin");
    fs::write(&old_index_path, b"old-index-sentinel").unwrap();
    let old_entry_path = dir.join(entry_file_name(HASH_B2, 0));
    fs::write(&old_entry_path, b"old-entry-sentinel").unwrap();

    // Free disk fits the FIRST L1 entry (+ floor) only: later entries hit Budget.
    let request = request_for(&dir, Duration::from_secs(10));
    let (txs, rxs, handles, _records) = spawn_save_workers(vec![HashSet::new(), HashSet::new()]);
    let report = execute_persist_save_workers(
        &txs,
        &rxs,
        &snapshot,
        &request,
        &FixedProbe {
            disk: Some(MIN_FREE_DISK_BYTES + l1_entry_disk_bytes()),
            ram: Some(MIN_FREE_RAM_BYTES * 4),
        },
    )
    .expect("budget skips still return Ok");
    assert_eq!(report.entries, 1);
    let budget_skips: Vec<&String> = report
        .skipped
        .iter()
        .filter(|(_, reason)| *reason == SkipReason::Budget)
        .map(|(name, _)| name)
        .collect();
    assert_eq!(
        budget_skips.len(),
        2,
        "unexpected skips: {:?}",
        report.skipped
    );
    let index = read_index(&dir).expect("valid index");
    assert_eq!(index.len(), 1);
    assert_eq!(index[0].name, entry_name(HASH_A2));
    // Old file for the budget-skipped entry was never rewritten.
    assert_eq!(fs::read(&old_entry_path).unwrap(), b"old-entry-sentinel");
    shutdown_save_workers(&txs, handles);

    // RAM below the floor: nothing is dispatched and the OLD index stays byte-identical.
    let before = fs::read(&old_index_path).unwrap();
    let (txs, rxs, handles, _records) = spawn_save_workers(vec![HashSet::new(), HashSet::new()]);
    let report = execute_persist_save_workers(
        &txs,
        &rxs,
        &snapshot,
        &request,
        &FixedProbe {
            disk: Some(u64::MAX),
            ram: Some(MIN_FREE_RAM_BYTES - 1),
        },
    )
    .expect("ram floor skips still return Ok");
    assert_eq!(report.entries, 0);
    assert_eq!(report.skipped.len(), 3);
    assert!(
        report
            .skipped
            .iter()
            .all(|(_, reason)| *reason == SkipReason::Budget)
    );
    assert_eq!(
        fs::read(&old_index_path).unwrap(),
        before,
        "old index untouched"
    );
    shutdown_save_workers(&txs, handles);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn save_is_skipped_when_engine_not_alive() {
    let dir = test_persist_dir("not-alive");
    let shared = Arc::new(SharedState::new(EngineStats::default()));
    shared.coordinator_exited.store(true, Ordering::SeqCst);
    let engine = fake_engine(&dir, Arc::clone(&shared), 5);

    let err = engine
        .persist_save_all()
        .expect_err("a dead engine must refuse persist_save_all");
    assert!(
        err.to_string().contains("engine is unavailable"),
        "unexpected error: {err}"
    );
    assert!(!dir.exists(), "no persist directory may be created");
}

#[test]
fn save_respects_timeout() {
    let dir = test_persist_dir_durable("timeout");
    let model_dir = test_persist_dir("timeout-model");
    write_fake_model_files(&model_dir);
    let shared = Arc::new(SharedState::new(EngineStats::default()));

    // One fake worker that blocks far longer than the 1s save timeout.
    let (cmd_tx, cmd_rx) = std_mpsc::channel::<WorkerCmd>();
    let (done_tx, done_rx) = std_mpsc::channel::<anyhow::Result<WorkerResult>>();
    let worker = thread::spawn(move || {
        while let Ok(cmd) = cmd_rx.recv() {
            match cmd {
                WorkerCmd::PersistSave(job) => {
                    thread::sleep(Duration::from_millis(2_500));
                    let (written, skipped) =
                        run_rank_save(&job, 0, &mut FakeSource::new([])).unwrap_or_default();
                    let _ = done_tx.send(Ok(fake_saved(written, skipped)));
                }
                WorkerCmd::Shutdown => break,
                _ => {}
            }
        }
    });

    let sched_cfg = test_sched_cfg(false);
    let sched = sched_cfg.build(64, 32, 0, 33, 0, 0, 0, 0);
    let coord_shared = Arc::clone(&shared);
    let engine_cmd_tx = cmd_tx.clone();
    let coord = thread::spawn(move || {
        coordinator_loop(
            sched,
            sched_cfg,
            coord_shared,
            dummy_tokenizer(),
            vec![cmd_tx],
            vec![done_rx],
            vec![1, 2, 4],
            Vec::new(),
            0,
            128,
            None,
        );
    });

    let config = persist_engine_config(&dir, &model_dir, 1);
    let mut engine = fake_engine_with(
        config,
        Arc::clone(&shared),
        Some(coord),
        vec![worker],
        vec![engine_cmd_tx],
    );

    let started = Instant::now();
    let err = engine
        .persist_save_all()
        .expect_err("a stuck worker must trip the save timeout");
    let elapsed = started.elapsed();
    assert!(
        err.to_string().contains("timed out"),
        "unexpected error: {err}"
    );
    assert!(
        elapsed < Duration::from_secs(4),
        "timeout tripped too late: {elapsed:?}"
    );

    // The caller can still shut the engine down cleanly afterwards.
    engine.shutdown();
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&model_dir);
}

/// P4-FIX production-topology pin: the v2.1.0 e2e launch (`UnifiedActiveSparse` +
/// host-backed KV pool) budgets the scheduler L2 prefix tier at 0, so the rank never
/// allocates a `RankHiCacheHost` and every persist entry is `Tier::L1` with empty L2 slot
/// lists. The executor must not route such entries through the L2 read paths at all —
/// the real none-slab source rejects any L2 read, which used to fail the WHOLE saveall
/// with a misleading "save job contains L2 entries" error (GPU log 2026-12-26).
#[test]
fn save_writes_l1_entries_on_none_slab_tiered_rank() {
    let dir = test_persist_dir("none-slab-tiered");
    fs::create_dir_all(&dir).unwrap();
    let keys: Vec<u64> = (0..4u64).map(|i| 0xB000_0000_0000_000B + i).collect();
    let paths = vec![RadixPathRecord {
        keys: keys.clone(),
        blocks: (0..4i32).collect(),
        last_tick: 5,
    }];
    let checkpoints = vec![CheckpointRecord {
        block_hash: keys[3],
        token_count: 16,
        tier: CheckpointTier::Endpoint,
        is_fork: false,
        hit_count: 1,
        last_tick: 5,
    }];
    let snapshot = PersistSnapshot {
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
        gdn_slots: HashMap::from([(keys[3], 7i32)]),
    };
    let request = request_for(&dir, Duration::from_secs(10));
    let (job, skipped) = plan_save_entries(
        &snapshot,
        &request,
        1,
        &FixedProbe {
            disk: None,
            ram: None,
        },
    );
    assert!(
        skipped.is_empty(),
        "budget-disabled L2 topology must plan cleanly: {skipped:?}"
    );
    assert_eq!(job.entries.len(), 1);
    let entry = &job.entries[0];
    assert_eq!(entry.tier, Tier::L1);
    assert!(
        entry.l2_slots.is_empty() && entry.gdn_l2_slots.is_empty(),
        "no scheduler L2 exists without a host slab"
    );
    assert_eq!(entry.gdn_gpu_slots, vec![7]);

    let mut source = NoneSlabSource;
    let (written, skipped) = run_rank_save(&job, 0, &mut source).expect("rank save ok");
    assert!(
        skipped.is_empty(),
        "a none-slab rank must still save L1+GDN entries: {skipped:?}"
    );
    assert_eq!(written.len(), 1);
    assert!(written[0].1 > 0, "must write real bytes");

    let (header, payload, _crc) =
        read_entry(&dir.join(entry_file_name(written[0].0, 0)), 0, 1).expect("valid entry file");
    assert_eq!(header.tier, Tier::L1);
    assert_eq!(header.block_count, 4);
    assert_eq!(header.state_slot_count, 1);
    assert_eq!(payload.len(), 4 * KV_BYTES_PER_BLOCK + GDN_BYTES_PER_SLOT);
}

#[test]
fn save_streams_payload_chunks_to_tmp() {
    // Reviewer pin: the SAVE path must append every payload chunk straight to
    // `<name>.tmp` while the source is still producing chunks — never materialize the
    // whole entry payload — so peak save RAM stays independent of the entry size.
    let dir = test_persist_dir("stream");
    fs::create_dir_all(&dir).unwrap();
    // Long prefix path: 8 blocks => 8 separate per-block appends.
    let paths = vec![RadixPathRecord {
        keys: (0..8u64).map(|i| 0xA000_0000_0000_000A + i).collect(),
        blocks: (0..8i32).collect(),
        last_tick: 12,
    }];
    let snapshot = PersistSnapshot {
        manifest: build_save_manifest(&paths, &[], &[], 4, KV_BYTES_PER_BLOCK as u64, 0),
        checkpoints: Vec::new(),
        adaptive: AdaptiveCounters::default(),
        kv_bytes_per_block: KV_BYTES_PER_BLOCK as u64,
        state_bytes_per_slot: 0,
        gdn_slots: HashMap::new(),
    };
    let request = request_for(&dir, Duration::from_secs(10));
    let (job, skipped) = plan_save_entries(
        &snapshot,
        &request,
        1,
        &FixedProbe {
            disk: None,
            ram: None,
        },
    );
    assert!(
        skipped.is_empty(),
        "unmeasurable probe means unlimited: {skipped:?}"
    );
    assert_eq!(job.entries.len(), 1);
    let terminal = job.entries[0].terminal_hash;
    let final_path = dir.join(entry_file_name(terminal, 0));
    let tmp = dir.join(format!("{}.tmp", entry_file_name(terminal, 0)));

    let sizes: Arc<Mutex<Vec<u64>>> = Arc::new(Mutex::new(Vec::new()));
    let mut source = FakeSource::new([]).with_probe(tmp.clone(), Arc::clone(&sizes));
    let (written, skipped) = run_rank_save(&job, 0, &mut source).expect("rank save ok");
    assert!(skipped.is_empty());
    assert_eq!(written.len(), 1);

    let observed = sizes.lock().unwrap().clone();
    // One append per block: the writer sees a chunk stream, not one concatenated Vec.
    assert_eq!(observed.len(), 8, "expected one streamed chunk per block");
    // The tmp file grows on disk WHILE the source still produces chunks: after chunk i
    // it already holds header + i payloads (streaming, not whole-entry buffering).
    assert!(
        observed.windows(2).all(|w| w[1] > w[0]),
        "tmp file must grow per chunk: {observed:?}"
    );
    let per_chunk = KV_BYTES_PER_BLOCK as u64;
    assert_eq!(
        observed[7] - observed[0],
        7 * per_chunk,
        "each append must add exactly one payload chunk"
    );
    assert!(
        observed[0] >= per_chunk,
        "first append already on disk mid-entry"
    );

    // Commit semantics: tmp gone, final file = streamed bytes + crc trailer (finish()).
    assert!(!tmp.exists(), "tmp must be renamed away");
    let final_size = fs::metadata(&final_path).unwrap().len();
    assert_eq!(
        final_size,
        observed[7] + 8,
        "crc trailer appended at finish()"
    );
    let (header, payload, crc) =
        read_entry(&final_path, 0, 1).expect("streamed entry must pass full crc/framing checks");
    assert_eq!(header.block_count, 8);
    assert_eq!(header.payload_bytes, 8 * per_chunk);
    assert_eq!(crc, onecat_kv::persist::format::checksum(&payload));
    for (i, chunk) in payload.chunks(KV_BYTES_PER_BLOCK).enumerate() {
        assert_eq!(chunk, fake_bytes(i as u64), "chunk {i} content and order");
    }
    let _ = fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// chains.bin sidecar (task 10, spec §3): codec behavior matrix + save hook.
// ---------------------------------------------------------------------------

fn sample_chains() -> Vec<ChainRecord> {
    vec![
        ChainRecord {
            terminal_hash: HASH_A2,
            keys: vec![HASH_A1, HASH_A2],
            checkpoints: vec![
                CheckpointRecord {
                    block_hash: HASH_A1,
                    token_count: 4,
                    tier: CheckpointTier::Endpoint,
                    is_fork: true,
                    hit_count: 3,
                    last_tick: 7,
                },
                CheckpointRecord {
                    block_hash: HASH_A2,
                    token_count: 8,
                    tier: CheckpointTier::Superseded,
                    is_fork: false,
                    hit_count: 0,
                    last_tick: 9,
                },
            ],
        },
        ChainRecord {
            terminal_hash: HASH_C,
            keys: vec![HASH_C],
            checkpoints: Vec::new(),
        },
    ]
}

#[test]
fn chains_roundtrip_two_records_field_by_field() {
    let dir = test_persist_dir("chains-roundtrip");
    fs::create_dir_all(&dir).unwrap();
    let records = sample_chains();
    write_chains(&dir, TEST_FINGERPRINT, &records).expect("write chains.bin");
    let read = read_chains(&dir, TEST_FINGERPRINT)
        .expect("readable")
        .expect("present");
    assert_eq!(read.len(), 2);
    assert_eq!(read[&HASH_A2], records[0], "2-checkpoint record exact");
    assert_eq!(read[&HASH_C], records[1], "checkpoint-less record exact");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn chains_missing_file_reads_none() {
    let dir = test_persist_dir("chains-missing");
    assert_eq!(read_chains(&dir, TEST_FINGERPRINT).unwrap(), None);
}

#[test]
fn chains_corruption_or_fingerprint_mismatch_ignores_whole_table() {
    // Behavior matrix: bad magic / bad version / bad checksum / fingerprint mismatch all
    // ignore the ENTIRE table as Ok(None) (restore side then skips L1 entries as Missing).
    let corrupt = |label: &'static str, mutate: &dyn Fn(&mut Vec<u8>)| {
        let dir = test_persist_dir(label);
        fs::create_dir_all(&dir).unwrap();
        write_chains(&dir, TEST_FINGERPRINT, &sample_chains()).unwrap();
        let path = dir.join("chains.bin");
        let mut bytes = fs::read(&path).unwrap();
        mutate(&mut bytes);
        fs::write(&path, &bytes).unwrap();
        assert_eq!(
            read_chains(&dir, TEST_FINGERPRINT).unwrap(),
            None,
            "{label}: whole table must be ignored, not Err"
        );
        let _ = fs::remove_dir_all(&dir);
    };
    corrupt("chains-bad-magic", &|b| b[0] ^= 0xFF);
    corrupt("chains-bad-version", &|b| b[8] ^= 0xFF);
    corrupt("chains-bad-checksum", &|b| {
        let n = b.len();
        b[n - 1] ^= 0xFF;
    });
    corrupt("chains-body-flip", &|b| b[40] ^= 0x01);

    let dir = test_persist_dir("chains-fp-mismatch");
    fs::create_dir_all(&dir).unwrap();
    write_chains(&dir, TEST_FINGERPRINT, &sample_chains()).unwrap();
    assert_eq!(
        read_chains(&dir, TEST_FINGERPRINT ^ 0x1).unwrap(),
        None,
        "fingerprint mismatch ignores the whole table"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn chains_truncated_file_is_hard_error() {
    // Module-header promise: structurally unparseable content is Err, never a silent
    // whole-table ignore. A 20-byte truncation sits below the 36-byte prefix+checksum
    // floor and must surface as Err (regression lock for the task 10A review hand-off).
    let dir = test_persist_dir("chains-truncated");
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("chains.bin");
    write_chains(&dir, TEST_FINGERPRINT, &sample_chains()).unwrap();
    let bytes = fs::read(&path).unwrap();
    fs::write(&path, &bytes[..20]).unwrap();
    assert!(
        read_chains(&dir, TEST_FINGERPRINT).is_err(),
        "truncated chains.bin => Err (not Ok(None))"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn chains_empty_manifest_writes_empty_table() {
    let dir = test_persist_dir("chains-empty");
    fs::create_dir_all(&dir).unwrap();
    write_chains(&dir, TEST_FINGERPRINT, &[]).expect("empty table must write a file");
    let read = read_chains(&dir, TEST_FINGERPRINT)
        .unwrap()
        .expect("empty table is Some(empty map), distinct from missing");
    assert!(read.is_empty());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn chains_unknown_tier_byte_is_hard_error() {
    // A file that PASSES the checksum but carries an unknown tier byte is not "stale junk"
    // to ignore — it is unparseable data and must surface as Err (never silently default).
    let dir = test_persist_dir("chains-bad-tier");
    fs::create_dir_all(&dir).unwrap();
    let mut bytes: Vec<u8> = Vec::new();
    bytes.extend_from_slice(b"ONECCHN1");
    bytes.extend_from_slice(&1u32.to_le_bytes());
    bytes.extend_from_slice(&TEST_FINGERPRINT.to_le_bytes());
    bytes.extend_from_slice(&1u32.to_le_bytes()); // entry_count
    bytes.extend_from_slice(&HASH_A1.to_le_bytes()); // terminal_hash
    bytes.extend_from_slice(&1u32.to_le_bytes()); // key_count
    bytes.extend_from_slice(&HASH_A1.to_le_bytes()); // keys[0]
    bytes.extend_from_slice(&1u32.to_le_bytes()); // checkpoint_count
    bytes.extend_from_slice(&HASH_A1.to_le_bytes()); // block_hash
    bytes.extend_from_slice(&4u64.to_le_bytes()); // token_count
    bytes.push(7); // unknown tier byte
    bytes.push(0); // is_fork
    bytes.extend_from_slice(&0u64.to_le_bytes()); // hit_count
    bytes.extend_from_slice(&0u64.to_le_bytes()); // last_tick
    let crc = checksum(&bytes);
    bytes.extend_from_slice(&crc.to_le_bytes());
    fs::write(dir.join("chains.bin"), &bytes).unwrap();
    assert!(
        read_chains(&dir, TEST_FINGERPRINT).is_err(),
        "unknown tier => Err"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn chains_byte_layout_pinned() {
    // Byte-level pin against layout drift (spec §3 verbatim): magic+version prefix AND the
    // full little-endian encoding of one minimal record.
    let dir = test_persist_dir("chains-layout");
    fs::create_dir_all(&dir).unwrap();
    let records = vec![ChainRecord {
        terminal_hash: HASH_A1,
        keys: vec![HASH_A1],
        checkpoints: vec![CheckpointRecord {
            block_hash: HASH_A1,
            token_count: 4,
            tier: CheckpointTier::Periodic,
            is_fork: true,
            hit_count: 2,
            last_tick: 11,
        }],
    }];
    write_chains(&dir, TEST_FINGERPRINT, &records).unwrap();
    let bytes = fs::read(dir.join("chains.bin")).unwrap();
    assert_eq!(&bytes[..8], b"ONECCHN1", "magic");
    assert_eq!(&bytes[8..12], &1u32.to_le_bytes(), "version");

    let mut expected: Vec<u8> = Vec::new();
    expected.extend_from_slice(b"ONECCHN1");
    expected.extend_from_slice(&1u32.to_le_bytes());
    expected.extend_from_slice(&TEST_FINGERPRINT.to_le_bytes());
    expected.extend_from_slice(&1u32.to_le_bytes()); // entry_count
    expected.extend_from_slice(&HASH_A1.to_le_bytes()); // terminal_hash
    expected.extend_from_slice(&1u32.to_le_bytes()); // key_count
    expected.extend_from_slice(&HASH_A1.to_le_bytes()); // keys[0]
    expected.extend_from_slice(&1u32.to_le_bytes()); // checkpoint_count
    expected.extend_from_slice(&HASH_A1.to_le_bytes()); // block_hash
    expected.extend_from_slice(&4u64.to_le_bytes()); // token_count
    expected.push(1); // tier: Periodic
    expected.push(1); // is_fork: true
    expected.extend_from_slice(&2u64.to_le_bytes()); // hit_count
    expected.extend_from_slice(&11u64.to_le_bytes()); // last_tick
    let crc = checksum(&expected);
    expected.extend_from_slice(&crc.to_le_bytes());
    assert_eq!(bytes, expected, "full byte layout must match spec §3");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn saveall_writes_chains_matching_manifest_entries() {
    let dir = test_persist_dir("chains-save");
    let snapshot = snapshot_with_checkpoints();
    let request = request_for(&dir, Duration::from_secs(10));
    let (txs, rxs, handles, _records) = spawn_save_workers(vec![HashSet::new(), HashSet::new()]);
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
    .expect("saveall with a mounted checkpoint must succeed");
    assert_eq!(report.entries, 1);

    let chains = read_chains(&dir, TEST_FINGERPRINT)
        .expect("readable")
        .expect("chains.bin committed with the snapshot");
    assert_eq!(chains.len(), snapshot.manifest.entries.len());
    for entry in &snapshot.manifest.entries {
        let record = chains
            .get(&entry.terminal_hash)
            .expect("one chain record per manifest entry");
        assert_eq!(record.keys, entry.keys, "root-to-leaf chain");
        assert_eq!(record.checkpoints, entry.checkpoints, "checkpoint catalog");
    }
    let l1 = &chains[&HASH_A2];
    assert_eq!(
        l1.checkpoints[0].block_hash, HASH_A1,
        "mounted checkpoint kept"
    );
    assert_eq!(l1.checkpoints[0].tier, CheckpointTier::Endpoint);
    shutdown_save_workers(&txs, handles);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn saveall_empty_manifest_commits_empty_chains() {
    let dir = test_persist_dir("chains-save-empty");
    let snapshot = PersistSnapshot {
        manifest: build_save_manifest(&[], &[], &[], 4, KV_BYTES_PER_BLOCK as u64, 0),
        checkpoints: Vec::new(),
        adaptive: AdaptiveCounters::default(),
        kv_bytes_per_block: KV_BYTES_PER_BLOCK as u64,
        state_bytes_per_slot: 0,
        gdn_slots: HashMap::new(),
    };
    let request = request_for(&dir, Duration::from_secs(10));
    let (txs, rxs, handles, _records) = spawn_save_workers(vec![HashSet::new()]);
    execute_persist_save_workers(
        &txs,
        &rxs,
        &snapshot,
        &request,
        &FixedProbe {
            disk: None,
            ram: None,
        },
    )
    .expect("empty saveall commits");
    let chains = read_chains(&dir, TEST_FINGERPRINT)
        .unwrap()
        .expect("empty manifest still writes chains.bin");
    assert!(chains.is_empty());
    shutdown_save_workers(&txs, handles);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn saveall_fully_gated_keeps_previous_chains_untouched() {
    // Chains are part of the committed set: a fully budget-gated save must leave the OLD
    // chains.bin byte-identical, exactly like index.bin and the entry files.
    let dir = test_persist_dir("chains-save-gated");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("chains.bin"), b"old-chains-sentinel").unwrap();
    fs::write(dir.join("index.bin"), b"old-index-sentinel").unwrap();
    let snapshot = snapshot_with_second_path();
    let request = request_for(&dir, Duration::from_secs(10));
    let (txs, rxs, handles, _records) = spawn_save_workers(vec![HashSet::new(), HashSet::new()]);
    let report = execute_persist_save_workers(
        &txs,
        &rxs,
        &snapshot,
        &request,
        &FixedProbe {
            disk: Some(u64::MAX),
            ram: Some(MIN_FREE_RAM_BYTES - 1),
        },
    )
    .expect("ram floor skips still return Ok");
    assert_eq!(report.entries, 0);
    assert_eq!(
        fs::read(dir.join("chains.bin")).unwrap(),
        b"old-chains-sentinel",
        "gated save must not touch chains.bin"
    );
    assert_eq!(
        fs::read(dir.join("index.bin")).unwrap(),
        b"old-index-sentinel"
    );
    shutdown_save_workers(&txs, handles);
    let _ = fs::remove_dir_all(&dir);
}
