// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Serve-lifecycle persist guarantees (task 11): the sleep/wake path writes
// NOTHING into the archive, a disabled config writes nothing and logs nothing, and the
// ControlCmd save -> fresh-engine restore roundtrip hits the radix with the ORIGINAL tokens.
// Mounts as `engine::persist::lifecycle_tests` (test-only).

use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant, SystemTime};

use onecat_plan::PrefixCachePersist;
use onecat_weights::LoadTimings;
use tokio::sync::mpsc as tokio_mpsc;
use tracing::field::{Field, Visit};
use tracing::span;
use tracing::{Event, Id, Metadata, Subscriber};

use super::super::persist_restore::{PersistRestoreRequest, RankRestoreSink, run_rank_restore};
use super::super::single_node::coordinator_loop;
use super::super::types::{
    ControlCmd, EngineStats, RankInitReport, SchedulerRebuildConfig, SharedState, WorkerCmd,
    WorkerResult,
};
use super::persist_harness::*;
use super::run_rank_save;
use crate::request::{CancellationToken, GenerateRequest, SamplingParams};

// ---------------------------------------------------------------------------
// Shared helpers.
// ---------------------------------------------------------------------------

/// (file name, mtime) ledger of the persist dir — any create/delete/write inside the archive
/// during sleep/wake changes this ledger.
fn dir_ledger(dir: &Path) -> Vec<(String, SystemTime)> {
    let mut ledger = Vec::new();
    for entry in fs::read_dir(dir).unwrap() {
        let entry = entry.unwrap();
        ledger.push((
            entry.file_name().to_string_lossy().into_owned(),
            entry.metadata().unwrap().modified().unwrap(),
        ));
    }
    ledger.sort();
    ledger
}

fn push_request(
    shared: &Arc<SharedState>,
    id: u64,
    prompt_tokens: Vec<i32>,
    max_tokens: usize,
) -> tokio_mpsc::UnboundedReceiver<crate::request::TokenOutput> {
    let (tx, rx) = tokio_mpsc::unbounded_channel();
    shared.incoming.lock().push(GenerateRequest {
        lora_adapter: None,
        id,
        prompt_tokens,
        vision_images: Vec::new(),
        mrope_positions: None,
        mrope_position_delta: 0,
        sampling: SamplingParams {
            temperature: 0.0,
            max_tokens,
            ..SamplingParams::default()
        },
        token_mask: None,
        prefix_leader_id: None,
        cancel: CancellationToken::new(),
        tx,
    });
    shared.has_incoming.store(true, Ordering::Release);
    shared.wake.notify_one();
    rx
}

fn shutdown_coordinator(
    shared: &Arc<SharedState>,
    coordinator: thread::JoinHandle<()>,
    worker_txs: &[std::sync::mpsc::Sender<WorkerCmd>],
    workers: Vec<thread::JoinHandle<()>>,
) {
    shared.shutdown.store(true, Ordering::SeqCst);
    shared.wake.notify_all();
    let _ = coordinator.join();
    for tx in worker_txs {
        let _ = tx.send(WorkerCmd::Shutdown);
    }
    for w in workers {
        let _ = w.join();
    }
}

/// Standard decode-step fake: rank 0 answers each `Step` with one fresh token per seq.
fn step_tokens(
    done_tx: &std::sync::mpsc::Sender<anyhow::Result<WorkerResult>>,
    rank: usize,
    step_num: &mut i32,
    num_seqs: usize,
) {
    *step_num += 1;
    let tokens = if rank == 0 {
        vec![10 + *step_num; num_seqs]
    } else {
        Vec::new()
    };
    let _ = done_tx.send(Ok(WorkerResult::Tokens {
        tokens,
        logprobs: None,
        lookahead_launched: false,
    }));
}

type WorkerChannels = (
    Vec<std::sync::mpsc::Sender<WorkerCmd>>,
    Vec<std::sync::mpsc::Receiver<anyhow::Result<WorkerResult>>>,
    Vec<thread::JoinHandle<()>>,
);

fn spawn_dual_fake_workers(count: usize) -> WorkerChannels {
    let mut txs = Vec::new();
    let mut rxs = Vec::new();
    let mut handles = Vec::new();
    for rank in 0..count {
        let (cmd_tx, cmd_rx) = std::sync::mpsc::channel::<WorkerCmd>();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<anyhow::Result<WorkerResult>>();
        txs.push(cmd_tx);
        rxs.push(done_rx);
        handles.push(thread::spawn(move || {
            let mut source = FakeSource::new([]);
            let mut sink = SilentSink;
            let mut step_num = 0i32;
            while let Ok(cmd) = cmd_rx.recv() {
                match cmd {
                    WorkerCmd::Shutdown => break,
                    WorkerCmd::Step(step) => {
                        let n = step.input.num_seqs as usize;
                        step_tokens(&done_tx, rank, &mut step_num, n);
                    }
                    WorkerCmd::ContinueLookahead { .. } => {
                        let _ = done_tx.send(Ok(WorkerResult::Tokens {
                            tokens: Vec::new(),
                            logprobs: None,
                            lookahead_launched: false,
                        }));
                    }
                    WorkerCmd::PersistSave(job) => {
                        let res = run_rank_save(&job, rank as u32, &mut source)
                            .map(|(written, skipped)| fake_saved(written, skipped));
                        if done_tx.send(res).is_err() {
                            break;
                        }
                    }
                    WorkerCmd::PersistRestore(job) => {
                        let (done, skipped) = run_rank_restore(&job, rank as u32, &mut sink);
                        let res = Ok(WorkerResult::PersistRestored { done, skipped });
                        if done_tx.send(res).is_err() {
                            break;
                        }
                    }
                    _ => {}
                }
            }
        }));
    }
    (txs, rxs, handles)
}

/// Restore sink that accepts every write (the e2e cares about radix state, not GPU bytes).
struct SilentSink;

impl RankRestoreSink for SilentSink {
    fn write_l1_block(&mut self, _block: i32, bytes: &[u8]) -> anyhow::Result<usize> {
        Ok(bytes.len())
    }
    fn write_l1_state(&mut self, _gdn_slot: i32, bytes: &[u8]) -> anyhow::Result<usize> {
        Ok(bytes.len())
    }
    fn write_l2_kv(&mut self, _l2_slot: usize, bytes: &[u8]) -> anyhow::Result<usize> {
        Ok(bytes.len())
    }
    fn write_l2_gdn(&mut self, _l2_slot: usize, bytes: &[u8]) -> anyhow::Result<usize> {
        Ok(bytes.len())
    }
}

/// Waits for the coordinator to publish a non-empty radix digest (metrics publish is
/// interval-gated, so the read must poll, never assume).
fn poll_radix_digest(shared: &Arc<SharedState>) -> HashSet<u64> {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let digest: HashSet<u64> = shared.radix_digest_hashes.read().iter().copied().collect();
        if !digest.is_empty() {
            return digest;
        }
        assert!(
            Instant::now() < deadline,
            "coordinator must publish the radix digest"
        );
        thread::sleep(Duration::from_millis(5));
    }
}

fn coordinator_with(
    shared: &Arc<SharedState>,
    worker_txs: Vec<std::sync::mpsc::Sender<WorkerCmd>>,
    worker_done_rxs: Vec<std::sync::mpsc::Receiver<anyhow::Result<WorkerResult>>>,
) -> thread::JoinHandle<()> {
    let sched_cfg = SchedulerRebuildConfig {
        tp_size: 2,
        has_gdn: true,
        ..test_sched_cfg(false)
    };
    let sched = sched_cfg.build(64, 8, 8, 8, 0, 0, KV_BYTES_PER_BLOCK, GDN_BYTES_PER_SLOT);
    let coord_shared = Arc::clone(shared);
    thread::spawn(move || {
        coordinator_loop(
            sched,
            sched_cfg,
            coord_shared,
            dummy_tokenizer(),
            worker_txs,
            worker_done_rxs,
            vec![1, 2, 4],
            Vec::new(),
            0,
            128,
            None,
        );
    })
}

// ---------------------------------------------------------------------------
// sleep/wake must never touch the on-disk archive (brief test #1).
// ---------------------------------------------------------------------------

/// Fake rank worker answering the sleep/wake handshake exactly like `single_node_tests`.
fn spawn_sleep_wake_workers(count: usize) -> WorkerChannels {
    fn wake_report(rank: usize) -> RankInitReport {
        RankInitReport {
            accel: None,
            rank,
            timings: LoadTimings::default(),
            graph_s: 0.01,
            captured_buckets: vec![1, 2, 4],
            lazy_buckets: vec![1, 2, 4, 8, 16, 32, 64],
            mtp_steps: 0,
            mtp_max_batch: 4,
            mtp_captured_buckets: Vec::new(),
            mtp_lazy_buckets: Vec::new(),
            captured_spec_ks: Vec::new(),
            free_after_capture: 1 << 30,
            usable_kv_blocks: 64,
            l1_hot_kv_blocks: 64,
            usable_gdn_slots: 0,
            num_gdn_prefix_slots: 0,
            gdn_prefix_slot_start: 0,
            graph_max_kv_len: 128,
            kv_host_bytes_per_block: 0,
            gdn_host_bytes_per_slot: 0,
            prefix_hicache_bytes_per_rank: 0,
            l2_state_slots: 0,
            max_rows_after_saved_state: None,
            supports_decode_frontier_checkpoints: false,
            supports_embeddings: true,
            has_vision_tower: false,
        }
    }
    let mut txs = Vec::new();
    let mut rxs = Vec::new();
    let mut handles = Vec::new();
    for rank in 0..count {
        let (cmd_tx, cmd_rx) = std::sync::mpsc::channel::<WorkerCmd>();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<anyhow::Result<WorkerResult>>();
        txs.push(cmd_tx);
        rxs.push(done_rx);
        handles.push(thread::spawn(move || {
            while let Ok(cmd) = cmd_rx.recv() {
                match cmd {
                    WorkerCmd::Shutdown => break,
                    WorkerCmd::Sleep => {
                        if done_tx
                            .send(Ok(WorkerResult::Slept {
                                freed_vram_bytes: 1024 * 1024,
                                remaining_vram_bytes: 64 * 1024,
                            }))
                            .is_err()
                        {
                            break;
                        }
                    }
                    WorkerCmd::Wake => {
                        if done_tx
                            .send(Ok(WorkerResult::Woken(Box::new(wake_report(rank)))))
                            .is_err()
                        {
                            break;
                        }
                    }
                    other => {
                        drop(other);
                        let _ = done_tx.send(Err(anyhow::anyhow!(
                            "sleep/wake fake worker got unexpected command"
                        )));
                        break;
                    }
                }
            }
        }));
    }
    (txs, rxs, handles)
}

#[test]
fn sleep_path_writes_nothing() {
    let dir = test_persist_dir("sleep-no-write");
    fs::create_dir_all(&dir).unwrap();
    // A committed archive shape: every sleep/wake cycle must leave this ledger byte-still.
    for name in [
        "index.bin",
        "chains.bin",
        "adaptive.bin",
        "entry-0000000000000001.bin",
    ] {
        fs::write(dir.join(name), b"committed-bytes").unwrap();
    }
    let before = dir_ledger(&dir);
    assert_eq!(before.len(), 4);

    let shared = Arc::new(SharedState::new(EngineStats::default()));
    let (worker_txs, worker_done_rxs, workers) = spawn_sleep_wake_workers(2);
    let coordinator = coordinator_with(&shared, worker_txs.clone(), worker_done_rxs);
    let config = persist_engine_config(&dir, Path::new("/nonexistent-1cat-sleep-model"), 5);
    let engine = fake_engine_with(
        config,
        shared.clone(),
        Some(coordinator),
        workers,
        worker_txs,
    );

    let slept = engine
        .sleep()
        .expect("fake workers must complete the sleep handshake");
    assert!(slept.sleeping);
    assert_eq!(
        dir_ledger(&dir),
        before,
        "sleep() must not create/delete/rewrite anything in the persist dir"
    );

    let woke = engine
        .wake()
        .expect("fake workers must complete the wake handshake");
    assert!(!woke.sleeping);
    assert_eq!(
        dir_ledger(&dir),
        before,
        "wake() must not create/delete/rewrite anything in the persist dir"
    );

    drop(engine); // shutdown via Drop joins the coordinator
    let _ = fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// Disabled config: no writes, no persist log lines (brief test #2).
// ---------------------------------------------------------------------------

/// Minimal test-only subscriber counting events whose message or target mentions "persist".
#[derive(Debug)]
struct CountingSubscriber(Arc<AtomicUsize>);

struct LineVisitor<'a> {
    hit: bool,
    counter: &'a AtomicUsize,
}

impl Visit for LineVisitor<'_> {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" && format!("{value:?}").contains("persist") {
            self.hit = true;
        }
    }
}

impl Subscriber for CountingSubscriber {
    fn enabled(&self, _metadata: &Metadata<'_>) -> bool {
        true
    }
    fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> Id {
        Id::from_u64(1)
    }
    fn record(&self, _span: &Id, _values: &span::Record<'_>) {}
    fn record_follows_from(&self, _span: &Id, _follows: &Id) {}
    fn event(&self, event: &Event<'_>) {
        let mut visitor = LineVisitor {
            hit: event.metadata().target().contains("persist"),
            counter: &self.0,
        };
        event.record(&mut visitor);
        if visitor.hit {
            visitor.counter.fetch_add(1, Ordering::SeqCst);
        }
    }
    fn enter(&self, _span: &Id) {}
    fn exit(&self, _span: &Id) {}
}

#[test]
fn disabled_flag_writes_nothing_and_logs_nothing() {
    // The witness path: a persist dir that a disabled config must NEVER create.
    let dir = test_persist_dir("disabled-silent");
    let shared = Arc::new(SharedState::new(EngineStats::default()));
    let mut config = persist_engine_config(&dir, Path::new("/nonexistent-1cat-disabled-model"), 5);
    config.persist = PrefixCachePersist::default(); // dir == None: flag not passed
    assert!(!config.persist.enabled());
    let engine = fake_engine_with(config, shared, None, Vec::new(), Vec::new());

    let counter = Arc::new(AtomicUsize::new(0));
    {
        let _guard = tracing::subscriber::set_default(CountingSubscriber(Arc::clone(&counter)));
        // Positive control: the counter really does observe "persist" log lines.
        tracing::warn!("persist: control line for the counter");
        assert_eq!(
            counter.load(Ordering::SeqCst),
            1,
            "counter must see persist lines"
        );
        counter.store(0, Ordering::SeqCst);

        let save = engine
            .persist_save_all()
            .expect("a disabled saveall is a no-op Ok");
        assert_eq!(save.entries, 0);
        let restore = engine
            .persist_restore_all()
            .expect("a disabled restoreall is a no-op Ok");
        assert_eq!(restore.restored, 0);
        assert_eq!(
            counter.load(Ordering::SeqCst),
            0,
            "disabled save/restore entry points must emit no persist log lines"
        );
    }
    assert!(
        !dir.exists(),
        "a disabled config must never create the persist directory"
    );
}

// ---------------------------------------------------------------------------
// Control-plane end-to-end (task 10B hand-off): save via `ControlCmd::PersistSave` on one
// engine, restore via `ControlCmd::PersistRestoreAll` on a FRESH engine (fresh scheduler,
// coordinator and workers), then the SAME prompt tokens must hit the restored radix.
// ---------------------------------------------------------------------------

#[test]
fn control_plane_save_then_fresh_engine_restore_hits_original_tokens() {
    let dir = test_persist_dir("control-e2e");
    let tokens: Vec<i32> = (1..=9).collect();

    // ---- engine A: complete a real request, then save through the control channel.
    let shared_a = Arc::new(SharedState::new(EngineStats::default()));
    let (txs_a, rxs_a, workers_a) = spawn_dual_fake_workers(2);
    let coord_a = coordinator_with(&shared_a, txs_a.clone(), rxs_a);
    let mut rx = push_request(&shared_a, 1, tokens.clone(), 6);
    let received = collect_tokens(&mut rx, 6);
    assert_eq!(received.len(), 6, "engine A request must complete");

    let (reply_tx, reply_rx) = std::sync::mpsc::channel();
    shared_a
        .push_control_cmd(ControlCmd::PersistSave {
            request: Box::new(request_for(&dir, Duration::from_secs(10))),
            reply_tx,
        })
        .expect("coordinator A accepts PersistSave");
    let save_report = reply_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("save reply")
        .expect("saveall Ok");
    assert!(
        save_report.entries >= 1,
        "completed request must leave an L1 path: {save_report:?}"
    );
    let a_digest = poll_radix_digest(&shared_a);
    shutdown_coordinator(&shared_a, coord_a, &txs_a, workers_a);

    // ---- engine B: fresh scheduler/coordinator/workers restore the SAME archive.
    let shared_b = Arc::new(SharedState::new(EngineStats::default()));
    let (txs_b, rxs_b, workers_b) = spawn_dual_fake_workers(2);
    let coord_b = coordinator_with(&shared_b, txs_b.clone(), rxs_b);
    let (reply_tx, reply_rx) = std::sync::mpsc::channel();
    shared_b
        .push_control_cmd(ControlCmd::PersistRestoreAll {
            request: Box::new(PersistRestoreRequest {
                dir: dir.clone(),
                fingerprint: TEST_FINGERPRINT,
                block_size: 4,
                per_entry_limit: Duration::from_secs(5),
                deadline: Instant::now() + Duration::from_secs(30),
            }),
            reply_tx,
        })
        .expect("coordinator B accepts PersistRestoreAll");
    let restore_report = reply_rx
        .recv_timeout(Duration::from_secs(30))
        .expect("restore reply")
        .expect("restoreall Ok");
    assert_eq!(
        restore_report.restored, 1,
        "skipped: {:?}",
        restore_report.skipped
    );
    assert!(restore_report.skipped.is_empty());
    assert!(
        restore_report.tokens >= 8,
        "the restored chain must carry the full-block prompt tokens: {:?}",
        restore_report.tokens
    );

    // The restored hashes are exactly the ones engine A saved.
    let b_digest = poll_radix_digest(&shared_b);
    assert!(
        a_digest.is_subset(&b_digest),
        "restored radix must contain engine A's chain hashes: A={a_digest:?} B={b_digest:?}"
    );

    // The ORIGINAL prompt tokens hit the restored prefix on the fresh engine.
    let mut rx_b = push_request(&shared_b, 1, tokens.clone(), 6);
    let received_b = collect_tokens(&mut rx_b, 6);
    assert_eq!(received_b.len(), 6, "engine B request must complete");
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let st = shared_b.snapshot_stats();
        if st.prefix_cache_hit_tokens >= 8 && st.prefix_cache_hits >= 1 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "the restored radix must hit the original tokens: {:?}",
            (st.prefix_cache_hit_tokens, st.prefix_cache_hits)
        );
        thread::sleep(Duration::from_millis(5));
    }
    shutdown_coordinator(&shared_b, coord_b, &txs_b, workers_b);
    let _ = fs::remove_dir_all(&dir);
}
