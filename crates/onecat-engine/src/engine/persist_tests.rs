// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Prefix-cache persist SAVEALL orchestration tests: coordinator-free budget,
// per-entry-failure and index-commit-order coverage (fake workers driving real files to disk;
// real GPU D2H coverage lands in the task 12 V100 acceptance run). Shared fake harness and the
// fake-engine driven flows live in `persist_flow_tests.rs`.

use std::collections::HashSet;
use std::fs;
use std::sync::atomic::Ordering;
use std::sync::{Arc, mpsc as std_mpsc};
use std::thread;
use std::time::{Duration, Instant};

use onecat_kv::persist::Tier;
use onecat_kv::persist::format::{entry_file_name, entry_name, read_entry};
use onecat_kv::persist::index::read_index;
use onecat_kv::persist::plan::SkipReason;

use super::super::single_node::coordinator_loop;
use super::super::single_node_persist::execute_persist_save_workers;
use super::super::types::{EngineStats, SharedState, WorkerCmd, WorkerResult};
use super::persist_harness::*;
use super::{MIN_FREE_DISK_BYTES, MIN_FREE_RAM_BYTES, read_adaptive, run_rank_save};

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
