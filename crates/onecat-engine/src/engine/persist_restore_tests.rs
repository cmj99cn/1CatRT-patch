// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Prefix-cache persist RESTOREALL core-flow tests (task 10B): fake restore
// workers drive real save files back through `execute_persist_restore_workers` (coordinator-free,
// mirroring the SAVEALL flows in `persist_tests.rs`). Covers the brief's six restore flows:
// cold start, corrupt entry, fingerprint mismatch, L1 adopt+hit, L2 register, per-entry limit
// and the overall deadline. Adaptive/chains/late-release flows are in
// `persist_restore_extra_tests.rs`; fixtures in `persist_restore_fixtures_tests.rs`.

use std::fs;
use std::time::{Duration, Instant};

use onecat_kv::persist::format::{entry_file_name, entry_name};
use onecat_kv::persist::index::{read_index, write_index};
use onecat_kv::persist::plan::SkipReason;
use onecat_kv::prefix_state::HybridStateKind;

use super::super::persist_restore::execute_persist_restore_workers;
use super::super::types::WorkerCmd;
use super::AdaptiveCounters;
use super::persist_harness::*;
use super::restore_fakes::*;
use super::restore_fixtures::*;

use std::sync::mpsc as std_mpsc;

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
fn restore_gdn_host_buf_cap_degrades_over_cap_entries_to_kv_only() {
    // Port P3 (ledger ①): restoring N+M GDN-carrying L2 entries with a host GDN buffer
    // cap of N must give GDN to the hottest N (plan order = `last_tick` descending) and
    // restore the rest KV-only — never fill the engine's `alloc_or_reuse_gdn_buf` pool
    // past its cap, where the LRU would reclaim a buffer the metadata still claims.
    let dir = test_persist_dir("restore-gdn-cap");
    save_to_dir(&dir, &snapshot_l2_gdn_many(5));

    let mut sched = restore_sched();
    sched.set_hicache_max_gdn_snapshots(2);
    let (txs, rxs, handles, logs) = spawn_restore_workers(vec![Duration::ZERO, Duration::ZERO]);
    let report = execute_persist_restore_workers(
        &mut sched,
        &txs,
        &rxs,
        &restore_request_for(&dir, Duration::from_secs(5)),
    )
    .expect("the cap gate must degrade entries, never fail the restore");
    shutdown_restore_workers(&txs, handles);

    assert_eq!(report.restored, 5, "skipped: {:?}", report.skipped);
    assert!(report.skipped.is_empty());
    assert_eq!(report.gdn_downgraded, 3, "3 entries sit over the cap of 2");

    let hicache = sched.kv_pool.hicache().expect("hicache enabled");
    assert_eq!(
        hicache.gdn_snapshot_count(),
        2,
        "the cap holds after restore"
    );
    // The two hottest entries (ticks 100, 99) keep GDN; ticks 98..96 land KV-only.
    assert!(hicache.has_gdn_snapshot(0xC000_0000_0000_0001));
    assert!(hicache.has_gdn_snapshot(0xC000_0000_0000_0002));
    for i in 3..=5u64 {
        assert!(
            !hicache.has_gdn_snapshot(0xC000_0000_0000_0000 + i),
            "over-cap entry {i} must restore KV-only"
        );
    }

    // Every entry still restores its KV bytes, but only the in-cap two ever touch a
    // host GDN buffer (the degraded ones skip the GDN memcpy on every rank).
    for log in &logs {
        let log = log.lock().unwrap();
        assert_eq!(log.l2_kv.len(), 5, "KV restore is not gated");
        assert_eq!(
            log.l2_gdn.len(),
            2,
            "only in-cap entries get a host GDN buffer write"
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

#[test]
fn restore_overall_deadline_bails_and_keeps_archive() {
    let dir = test_persist_dir("restore-bail");
    save_to_dir_world(&dir, &snapshot_two_l1_paths(), 1);
    // The worker provably cannot answer before the gate opens, so the coordinator's overall
    // deadline is the ONLY thing that can end this restore: the bail branch (Err, no rx
    // draining) fires deterministically.
    let (gate_tx, gate_rx) = std_mpsc::channel();
    let (tx, rx, handle) = spawn_gated_restore_worker(gate_rx);
    let mut sched = restore_sched();
    let free_before = sched.kv_pool.free_blocks();
    let mut request = restore_request_for(&dir, Duration::from_millis(200));
    request.deadline = Instant::now() + Duration::from_millis(150);
    let txs = vec![tx];
    let rxs = vec![rx];
    let err = execute_persist_restore_workers(&mut sched, &txs, &rxs, &request)
        .expect_err("the overall deadline must bail the whole restore");
    assert!(
        err.to_string().contains("deadline"),
        "unexpected bail reason: {err}"
    );

    // Adjudication 8: a bailed restore leaves the committed archive byte-identical.
    assert!(dir.join(entry_file_name(HASH_B2, 0)).is_file());
    assert!(dir.join(entry_file_name(HASH_A2, 0)).is_file());
    assert!(dir.join("index.bin").is_file());
    // The bail path releases the in-flight entry's block reservation.
    assert_eq!(
        sched.kv_pool.free_blocks(),
        free_before,
        "bail must release the reserved blocks"
    );

    let _ = gate_tx.send(());
    let _ = txs[0].send(WorkerCmd::Shutdown);
    let _ = handle.join();
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn restore_late_replies_are_discarded_then_absorbed() {
    let dir = test_persist_dir("restore-late");
    save_to_dir_world(&dir, &snapshot_two_l1_paths(), 1);
    let (tx, rx, handle) = spawn_reordering_restore_worker();
    let (txs, rxs) = (vec![tx], vec![rx]);
    let mut sched = restore_sched();
    let started = Instant::now();
    let report = execute_persist_restore_workers(
        &mut sched,
        &txs,
        &rxs,
        &restore_request_for(&dir, Duration::from_millis(100)),
    )
    .expect("late replies must never fail the restore");
    let elapsed = started.elapsed();

    // Entry B (LRU-newest) times out on the COORDINATOR side (the worker held its reply);
    // entry A still restores with the correct accounting.
    assert_eq!(report.restored, 1, "skipped: {:?}", report.skipped);
    assert_eq!(
        report.skipped,
        vec![(entry_name(HASH_B2), SkipReason::Timeout)]
    );
    assert_eq!(report.tokens, 8);
    assert!(
        elapsed < Duration::from_secs(10),
        "no hang waiting for late replies: {elapsed:?}"
    );

    // The stale entry-B reply was DISCARDED by hash mismatch during entry A's wait and the
    // duplicate late reply was ABSORBED by the final drain: the done channel must be empty
    // on return, so no stale `PersistRestored` can reach the next coordinator consumer.
    assert!(
        matches!(rxs[0].try_recv(), Err(std_mpsc::TryRecvError::Empty)),
        "a late reply leaked past the restore drain"
    );
    let _ = txs[0].send(WorkerCmd::Shutdown);
    let _ = handle.join();
    let _ = fs::remove_dir_all(&dir);
}
