// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Fake persist workers/snapshots plus the fake-engine driven SAVEALL flows
// (adaptive counters, dead engine, coordinator timeout) and the adaptive/probe/fingerprint unit
// tests. Mounts as `engine::persist_harness` (test-only); budget/failure/index-order coverage
// lives in `persist_tests.rs`.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, mpsc as std_mpsc};
use std::thread;
use std::time::{Duration, Instant};

use onecat_kv::hicache::L2EntryRecord;
use onecat_kv::persist::fingerprint::config_fingerprint;
use onecat_kv::persist::plan::SkipReason;
use onecat_kv::persist::{FingerprintConfig, build_save_manifest};
use onecat_kv::prefix_state::{CheckpointRecord, CheckpointTier};
use onecat_kv::unified_radix::RadixPathRecord;
use onecat_ops::DeviceInfo;
use onecat_plan::{EngineConfig, ModelConfig, PdRole, PrefixCachePersist, SM70ExecutionPlan};
use tokenizers::Tokenizer;
use tokio::sync::mpsc as tokio_mpsc;

use super::super::single_node::coordinator_loop;
use super::super::types::{
    ControlCmd, EngineStats, SchedulerRebuildConfig, SharedState, WorkerCmd, WorkerResult,
};
use super::super::{OnecatEngine, StartupBreakdown};
use super::{
    AdaptiveCounters, AdaptivePrice, AdaptiveShape, PersistSaveRequest, RankPersistSource,
    SpaceProbe, SystemSpaceProbe, read_adaptive, run_rank_save, write_adaptive,
};
use crate::engine::lora;
use crate::engine::persist_fingerprint::fingerprint_config_from_plan;
use crate::pd_disagg;
use crate::request::{CancellationToken, GenerateRequest, SamplingParams, TokenOutput};
use crate::scheduler::PersistSnapshot;

pub(super) const KV_BYTES_PER_BLOCK: usize = 64;
pub(super) const GDN_BYTES_PER_SLOT: usize = KV_BYTES_PER_BLOCK;
pub(super) const HASH_A1: u64 = 0xAAAA_AAAA_AAAA_AAA1;
pub(super) const HASH_A2: u64 = 0xAAAA_AAAA_AAAA_AAA2;
pub(super) const HASH_B1: u64 = 0xBBBB_BBBB_BBBB_BBB1;
pub(super) const HASH_B2: u64 = 0xBBBB_BBBB_BBBB_BBB2;
pub(super) const HASH_C: u64 = 0xCCCC_CCCC_CCCC_CCCC;
pub(super) const TEST_FINGERPRINT: u128 = 0x0123_4567_89AB_CDEF_FEDC_BA98_7654_3210;
pub(super) const ENTRY_SLACK_BYTES: u64 = 105;

pub(super) fn dummy_tokenizer() -> Arc<Tokenizer> {
    let entries: Vec<String> = (0..64u32).map(|i| format!("\"t{i}\":{i}")).collect();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        entries.join(",")
    );
    Arc::new(Tokenizer::from_bytes(json.as_bytes()).unwrap())
}

pub(super) fn test_persist_dir(label: &str) -> PathBuf {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let id = SEQ.fetch_add(1, Ordering::SeqCst);
    let dir =
        std::env::temp_dir().join(format!("1cat-persist-{label}-{}-{id}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    dir
}

/// Non-temp-dir persist path (the engine-side `validate_persist_dir` iron law rejects `/tmp`).
pub(super) fn test_persist_dir_durable(label: &str) -> PathBuf {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let id = SEQ.fetch_add(1, Ordering::SeqCst);
    let dir =
        PathBuf::from("/dev/shm").join(format!("1cat-persist-{label}-{}-{id}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    dir
}

pub(super) fn test_sched_cfg(spec_dynamic: bool) -> SchedulerRebuildConfig {
    SchedulerRebuildConfig {
        block_size: 4,
        max_concurrency: 4,
        prefill_chunk: 32,
        max_context: 128,
        vocab_size: 64,
        hidden_size: 4,
        allow_prefix_reuse_base: true,
        has_gdn: false,
        model_family: onecat_plan::ModelFamily::Qwen35Dense,
        hicache_cpu_gb: 0.0,
        spec_dynamic,
        uses_ngram_drafter: false,
        tp_size: 2,
        dcp_size: 1,
        eos_token_ids: vec![63],
        prefill_lane: None,
        scheduler_policy: Default::default(),
    }
}

/// Deterministic fake D2H payload for one physical block/slot.
pub(super) fn fake_bytes(id: u64) -> Vec<u8> {
    (0..KV_BYTES_PER_BLOCK)
        .map(|i| (id ^ i as u64) as u8)
        .collect()
}

pub(super) struct FakeSource {
    fail_blocks: HashSet<i32>,
    requested: Arc<Mutex<Vec<i32>>>,
    // Streaming probe: (tmp path of the entry under test, tmp size after each emitted
    // chunk). Records what the file on disk looks like WHILE the source is still
    // producing chunks — the structural pin for streaming (no whole-entry buffering).
    probe: Option<(PathBuf, Arc<Mutex<Vec<u64>>>)>,
}

impl FakeSource {
    pub(super) fn new(fail_blocks: impl IntoIterator<Item = i32>) -> Self {
        Self {
            fail_blocks: fail_blocks.into_iter().collect(),
            requested: Arc::new(Mutex::new(Vec::new())),
            probe: None,
        }
    }

    pub(super) fn with_probe(mut self, tmp: PathBuf, sizes: Arc<Mutex<Vec<u64>>>) -> Self {
        self.probe = Some((tmp, sizes));
        self
    }

    fn emit_chunk(
        &mut self,
        chunk: &[u8],
        emit: &mut dyn FnMut(&[u8]) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        emit(chunk)?;
        if let Some((tmp, sizes)) = &self.probe {
            sizes
                .lock()
                .unwrap()
                .push(fs::metadata(tmp).map(|m| m.len()).unwrap_or(0));
        }
        Ok(())
    }
}

impl RankPersistSource for FakeSource {
    fn read_l1_blocks(
        &mut self,
        blocks: &[i32],
        emit: &mut dyn FnMut(&[u8]) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        for &block in blocks {
            if self.fail_blocks.contains(&block) {
                anyhow::bail!("fake D2H failure on block {block}");
            }
            self.requested.lock().unwrap().push(block);
            self.emit_chunk(&fake_bytes(u64::from(block as u32)), emit)?;
        }
        Ok(())
    }

    fn read_l1_states(
        &mut self,
        slots: &[i32],
        emit: &mut dyn FnMut(&[u8]) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        // GDN state bytes are only ever requested when the snapshot advertises
        // `state_bytes_per_slot > 0`; the byte-count guard in `write_rank_entry` stays the
        // tripwire for mismatched snapshots (zero-state snapshots cannot reach this loop).
        for &slot in slots {
            self.emit_chunk(&fake_bytes(u64::from(slot as u32)), emit)?;
        }
        Ok(())
    }

    fn read_l2_blocks(
        &mut self,
        slot_ids: &[usize],
        emit: &mut dyn FnMut(&[u8]) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        for &slot in slot_ids {
            self.emit_chunk(&fake_bytes(slot as u64), emit)?;
        }
        Ok(())
    }

    fn read_l2_states(
        &mut self,
        slot_ids: &[usize],
        emit: &mut dyn FnMut(&[u8]) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        // Host-slab GDN views (task 10B restore fixtures): the fake slab serves the same
        // deterministic bytes as the KV slab so a saved L2+GDN entry round-trips.
        for &slot in slot_ids {
            self.emit_chunk(&fake_bytes(slot as u64), emit)?;
        }
        Ok(())
    }
}

pub(super) fn fake_saved(
    written: Vec<(u64, u64)>,
    skipped: Vec<(u64, SkipReason)>,
) -> WorkerResult {
    WorkerResult::PersistSaved { written, skipped }
}

pub(super) type FakeSaveWorkers = (
    Vec<std_mpsc::Sender<WorkerCmd>>,
    Vec<std_mpsc::Receiver<anyhow::Result<WorkerResult>>>,
    Vec<thread::JoinHandle<()>>,
    Vec<Arc<Mutex<Vec<i32>>>>,
);

/// Minimal worker threads that execute `WorkerCmd::PersistSave` with a `FakeSource`
/// (coordinator-free orchestration tests).
pub(super) fn spawn_save_workers(fail_blocks_per_rank: Vec<HashSet<i32>>) -> FakeSaveWorkers {
    let mut txs = Vec::new();
    let mut rxs = Vec::new();
    let mut handles = Vec::new();
    let mut records = Vec::new();
    for (rank, fails) in fail_blocks_per_rank.iter().enumerate() {
        let (cmd_tx, cmd_rx) = std_mpsc::channel::<WorkerCmd>();
        let (done_tx, done_rx) = std_mpsc::channel::<anyhow::Result<WorkerResult>>();
        txs.push(cmd_tx);
        rxs.push(done_rx);
        let mut source = FakeSource::new(fails.clone());
        records.push(Arc::clone(&source.requested));
        handles.push(thread::spawn(move || {
            while let Ok(cmd) = cmd_rx.recv() {
                match cmd {
                    WorkerCmd::PersistSave(job) => {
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
                            "fake save worker got unexpected command"
                        )));
                        break;
                    }
                }
            }
        }));
    }
    (txs, rxs, handles, records)
}

pub(super) fn shutdown_save_workers(
    txs: &[std_mpsc::Sender<WorkerCmd>],
    handles: Vec<thread::JoinHandle<()>>,
) {
    for tx in txs {
        let _ = tx.send(WorkerCmd::Shutdown);
    }
    for h in handles {
        let _ = h.join();
    }
}

pub(super) fn handcrafted_snapshot() -> PersistSnapshot {
    // One L1 radix path (2 blocks) + one L2 host slot, no checkpoints, no GDN.
    let paths = vec![RadixPathRecord {
        keys: vec![HASH_A1, HASH_A2],
        blocks: vec![0, 1],
        last_tick: 10,
    }];
    let l2 = vec![L2EntryRecord {
        block_hash: HASH_C,
        slot_id: 5,
        last_tick: 20,
        hit_count: 3,
        has_gdn: false,
    }];
    let manifest = build_save_manifest(&paths, &[], &l2, 4, KV_BYTES_PER_BLOCK as u64, 0);
    PersistSnapshot {
        manifest,
        checkpoints: Vec::new(),
        adaptive: AdaptiveCounters::default(),
        kv_bytes_per_block: KV_BYTES_PER_BLOCK as u64,
        state_bytes_per_slot: 0,
        gdn_slots: HashMap::new(),
    }
}

/// L1 path with one mounted checkpoint + GDN GPU slot: exercises the per-entry checkpoint
/// catalog that `chains.bin` must carry (task 10 sidecar).
pub(super) fn snapshot_with_checkpoints() -> PersistSnapshot {
    let paths = vec![RadixPathRecord {
        keys: vec![HASH_A1, HASH_A2],
        blocks: vec![0, 1],
        last_tick: 10,
    }];
    let checkpoints = vec![CheckpointRecord {
        block_hash: HASH_A1,
        token_count: 4,
        tier: CheckpointTier::Endpoint,
        is_fork: false,
        hit_count: 2,
        last_tick: 8,
    }];
    let manifest = build_save_manifest(
        &paths,
        &checkpoints,
        &[],
        4,
        KV_BYTES_PER_BLOCK as u64,
        GDN_BYTES_PER_SLOT as u64,
    );
    PersistSnapshot {
        manifest,
        checkpoints,
        adaptive: AdaptiveCounters::default(),
        kv_bytes_per_block: KV_BYTES_PER_BLOCK as u64,
        state_bytes_per_slot: GDN_BYTES_PER_SLOT as u64,
        gdn_slots: HashMap::from([(HASH_A1, 3i32)]),
    }
}

pub(super) fn snapshot_with_second_path() -> PersistSnapshot {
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
    let l2 = vec![L2EntryRecord {
        block_hash: HASH_C,
        slot_id: 5,
        last_tick: 20,
        hit_count: 0,
        has_gdn: false,
    }];
    PersistSnapshot {
        manifest: build_save_manifest(&paths, &[], &l2, 4, KV_BYTES_PER_BLOCK as u64, 0),
        checkpoints: Vec::new(),
        adaptive: AdaptiveCounters::default(),
        kv_bytes_per_block: KV_BYTES_PER_BLOCK as u64,
        state_bytes_per_slot: 0,
        gdn_slots: HashMap::new(),
    }
}

pub(super) fn request_for(dir: &Path, timeout: Duration) -> PersistSaveRequest {
    PersistSaveRequest {
        dir: dir.to_path_buf(),
        fingerprint: TEST_FINGERPRINT,
        block_size: 4,
        deadline: Instant::now() + timeout,
    }
}

pub(super) struct FixedProbe {
    pub(super) disk: Option<u64>,
    pub(super) ram: Option<u64>,
}

impl SpaceProbe for FixedProbe {
    fn free_disk_bytes(&self, _dir: &Path) -> Option<u64> {
        self.disk
    }

    fn free_ram_bytes(&self) -> Option<u64> {
        self.ram
    }
}

pub(super) fn l1_entry_disk_bytes() -> u64 {
    2 * KV_BYTES_PER_BLOCK as u64 * 2 + 2 * ENTRY_SLACK_BYTES
}
#[test]
fn save_writes_adaptive_counters() {
    // 1) Pure round-trip: a non-default AdaptiveCounters survives write/read bit-for-bit.
    let dir = test_persist_dir("adaptive");
    fs::create_dir_all(&dir).unwrap();
    let counters = AdaptiveCounters {
        overrides: 7,
        samples: [1, 2, 3, 4, 5, 6, 7],
        cells: vec![
            (
                AdaptiveShape {
                    rows: 1,
                    context_log2: 12,
                    logits: false,
                },
                std::array::from_fn(|k| AdaptivePrice {
                    seconds: 0.01 * (k as f64 + 1.0),
                    samples: k,
                }),
            ),
            (
                AdaptiveShape {
                    rows: 4,
                    context_log2: 15,
                    logits: true,
                },
                std::array::from_fn(|k| AdaptivePrice {
                    seconds: 0.02 * (k as f64 + 1.0),
                    samples: k * 2,
                }),
            ),
        ],
    };
    write_adaptive(&dir, &counters).expect("adaptive write");
    let got = read_adaptive(&dir).unwrap().expect("adaptive exists");
    assert_eq!(got.overrides, 7);
    assert_eq!(got.samples, [1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(got.cells.len(), 2);
    assert_eq!(got, counters, "adaptive fields must be bit-stable");
    let _ = fs::remove_dir_all(&dir);

    // 2) End-to-end: run real speculative rounds (RoundCosts non-default), then save through
    //    the coordinator with fake workers; adaptive.bin must match the published scheduler
    //    stats field by field (spec §7).
    let dir = test_persist_dir("adaptive-e2e");
    let shared = Arc::new(SharedState::new(EngineStats::default()));
    let mut worker_txs = Vec::new();
    let mut worker_done_rxs = Vec::new();
    let mut workers = Vec::new();
    for rank in 0..2usize {
        let (cmd_tx, cmd_rx) = std_mpsc::channel::<WorkerCmd>();
        let (done_tx, done_rx) = std_mpsc::channel::<anyhow::Result<WorkerResult>>();
        worker_txs.push(cmd_tx);
        worker_done_rxs.push(done_rx);
        workers.push(thread::spawn(move || {
            let mut source = FakeSource::new([]);
            let mut step_num = 0i32;
            while let Ok(cmd) = cmd_rx.recv() {
                match cmd {
                    WorkerCmd::Shutdown => break,
                    WorkerCmd::Step(step) => {
                        step_num += 1;
                        let n = step.input.num_seqs as usize;
                        let out = if rank == 0 {
                            vec![10 + step_num; n]
                        } else {
                            Vec::new()
                        };
                        let _ = done_tx.send(Ok(WorkerResult::Tokens {
                            tokens: out,
                            logprobs: None,
                            lookahead_launched: false,
                        }));
                    }
                    WorkerCmd::ContinueLookahead { .. } => {
                        let _ = done_tx.send(Ok(WorkerResult::Tokens {
                            tokens: Vec::new(),
                            logprobs: None,
                            lookahead_launched: false,
                        }));
                    }
                    WorkerCmd::MtpRound(dispatch) => {
                        let b = dispatch.round.num_seqs as usize;
                        let (drafts, verify) = if rank == 0 {
                            (
                                (0..b).flat_map(|_| [20, 21]).collect(),
                                (0..b).flat_map(|_| [20, 21, 22]).collect(),
                            )
                        } else {
                            (Vec::new(), Vec::new())
                        };
                        let _ = done_tx.send(Ok(WorkerResult::MtpRound {
                            drafts,
                            verify,
                            accepted_counts: None,
                            logprobs: None,
                            gpu_timing: None,
                            sync_launched_in_round: false,
                        }));
                    }
                    WorkerCmd::MtpSync { .. } => {
                        let _ = done_tx.send(Ok(WorkerResult::Synced));
                    }
                    WorkerCmd::PersistSave(job) => {
                        let res = run_rank_save(&job, rank as u32, &mut source)
                            .map(|(written, skipped)| fake_saved(written, skipped));
                        if done_tx.send(res).is_err() {
                            break;
                        }
                    }
                    _ => {}
                }
            }
        }));
    }
    let sched_cfg = test_sched_cfg(true);
    let sched = sched_cfg.build(64, 32, 0, 33, 2, 4, KV_BYTES_PER_BLOCK, 0);
    let coord_shared = Arc::clone(&shared);
    let coord_txs = worker_txs.clone();
    let coord = thread::spawn(move || {
        coordinator_loop(
            sched,
            sched_cfg,
            coord_shared,
            dummy_tokenizer(),
            coord_txs,
            worker_done_rxs,
            vec![1, 2, 4],
            vec![1, 2, 4],
            2,
            128,
            None,
        );
    });

    // Drive one completed speculative request so `RoundCosts::observe` records samples.
    let (tok_tx, mut tok_rx) = tokio_mpsc::unbounded_channel();
    shared.incoming.lock().push(GenerateRequest {
        lora_adapter: None,
        id: 1,
        prompt_tokens: vec![1, 2, 3, 4, 5],
        vision_images: Vec::new(),
        mrope_positions: None,
        mrope_position_delta: 0,
        sampling: SamplingParams {
            temperature: 0.0,
            max_tokens: 6,
            ..SamplingParams::default()
        },
        token_mask: None,
        prefix_leader_id: None,
        cancel: CancellationToken::new(),
        tx: tok_tx,
    });
    shared.has_incoming.store(true, Ordering::Release);
    shared.wake.notify_one();
    let received = collect_tokens(&mut tok_rx, 6);
    assert_eq!(received.len(), 6, "speculative request must complete");

    // Wait until the scheduler published non-zero spec cost samples.
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let st = shared.snapshot_stats();
        if st.spec_cost_samples_by_k.iter().any(|&s| s > 0) {
            break;
        }
        assert!(Instant::now() < deadline, "spec rounds must record samples");
        thread::sleep(Duration::from_millis(5));
    }

    let (reply_tx, reply_rx) = std_mpsc::channel();
    shared
        .push_control_cmd(ControlCmd::PersistSave {
            request: Box::new(request_for(&dir, Duration::from_secs(10))),
            reply_tx,
        })
        .expect("coordinator accepts persist");
    let report = reply_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("reply")
        .expect("saveall Ok");
    assert!(
        report.entries >= 1,
        "completed request leaves an L1 path: {report:?}"
    );

    let adaptive = read_adaptive(&dir)
        .expect("adaptive readable")
        .expect("adaptive.bin exists");
    let st = shared.snapshot_stats();
    assert_eq!(adaptive.samples, st.spec_cost_samples_by_k);
    assert_eq!(adaptive.overrides, st.spec_cost_overrides);
    assert!(!adaptive.cells.is_empty(), "priced cells must persist");

    shared.shutdown.store(true, Ordering::SeqCst);
    shared.wake.notify_all();
    let _ = coord.join();
    for tx in &worker_txs {
        let _ = tx.send(WorkerCmd::Shutdown);
    }
    for w in workers {
        let _ = w.join();
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn adaptive_roundtrip_missing_and_corrupt() {
    let dir = test_persist_dir("adaptive-missing");
    assert!(
        read_adaptive(&dir).unwrap().is_none(),
        "missing file -> None"
    );
    fs::create_dir_all(&dir).unwrap();
    assert!(read_adaptive(&dir).unwrap().is_none());
    fs::write(
        dir.join("adaptive.bin"),
        b"ONECADP0garbage-not-a-valid-file-at-all",
    )
    .unwrap();
    assert!(
        read_adaptive(&dir)
            .unwrap_err()
            .to_string()
            .contains("adaptive")
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn fingerprint_config_is_populated_from_plan_not_raw_flags() {
    // DeepSeek-V4.1 has no host KV offload path: the plan downgrades the requested 8 GiB
    // HiCache budget to 0. The fingerprint must bind the EFFECTIVE plan value, not raw flags.
    let config = EngineConfig {
        tp_size: 4,
        hicache_cpu_gb: 8.0,
        ..EngineConfig::default()
    };
    let model = model_from_json(
        r#"{"architectures":["DeepseekV41ForCausalLM"],"model_type":"deepseek_v41",
        "quantization_config":{"quant_method":"mxfp4","scale_fmt":"ue8m0"},
        "vocab_size":4096,"hidden_size":512,"intermediate_size":1024,
        "num_hidden_layers":4,"num_attention_heads":8,"num_key_value_heads":8,
        "head_dim":64,"n_routed_experts":8,"num_experts_per_tok":2,
        "moe_intermediate_size":256,"shared_expert_intermediate_size":256}"#,
    );
    let plan = SM70ExecutionPlan::resolve(&config, &full_mesh_v100s(4), &model).unwrap();
    assert_eq!(
        plan.hicache_cpu_gb, 0.0,
        "precondition: family downgrades hicache"
    );
    assert_eq!(config.hicache_cpu_gb, 8.0);

    let fp = fingerprint_config_from_plan(&plan);
    assert_eq!(fp.hicache_cpu_gb, plan.hicache_cpu_gb);
    assert_eq!(fp.kv_codec, plan.kv_codec.as_str());
    assert_eq!(fp.max_context, plan.max_context);
    assert_eq!(fp.block_size, plan.block_size);
    assert_eq!(fp.tp_size, plan.tp_size);
    assert_eq!(fp.pp_size, plan.pp_size);
    assert_eq!(fp.mtp_steps, plan.mtp_steps);
    assert_eq!(fp.spec_dynamic, plan.spec_dynamic);
    assert_eq!(fp.enable_prefix_cache, plan.enable_prefix_cache);
    assert_eq!(fp.enable_cudagraph, plan.enable_cudagraph);
    assert_eq!(fp.schedule_policy, plan.scheduler.schedule_policy.as_str());
    assert_eq!(
        fp.radix_eviction_policy,
        plan.scheduler.radix_eviction_policy.as_str()
    );
    assert_eq!(
        fp.hybrid_checkpoints_level,
        plan.scheduler.hybrid_checkpoints_level.as_str()
    );

    // Hashing the raw CLI hicache value must produce a DIFFERENT fingerprint.
    let raw = FingerprintConfig {
        hicache_cpu_gb: config.hicache_cpu_gb,
        ..fp.clone()
    };
    assert_ne!(config_fingerprint(&fp), config_fingerprint(&raw));
}

#[test]
fn system_space_probe_reports_real_values() {
    let probe = SystemSpaceProbe;
    assert!(probe.free_disk_bytes(Path::new("/")).unwrap_or(0) > 0);
    assert!(probe.free_ram_bytes().unwrap_or(0) > 0);
}

// ---------------------------------------------------------------------------
// Shared fakes for the coordinator/engine-driven tests.
// ---------------------------------------------------------------------------

pub(super) fn collect_tokens(
    rx: &mut tokio_mpsc::UnboundedReceiver<TokenOutput>,
    expected: usize,
) -> Vec<(i32, Option<crate::request::FinishReason>)> {
    let mut received = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(5);
    while received.len() < expected && Instant::now() < deadline {
        if let Ok(tok_out) = rx.try_recv() {
            received.push((tok_out.token_id, tok_out.finish_reason));
        } else {
            thread::sleep(Duration::from_millis(1));
        }
    }
    received
}

pub(super) fn make_v100(id: i32, nvlink_mask: u32) -> DeviceInfo {
    DeviceInfo {
        device_id: id,
        sm_major: 7,
        sm_minor: 0,
        sm_count: 80,
        sm_clock_mhz: 1530,
        mem_clock_mhz: 877,
        total_vram_bytes: 32 * 1024 * 1024 * 1024,
        free_vram_bytes: 31 * 1024 * 1024 * 1024,
        nvlink_peers_mask: nvlink_mask,
        ecc_uncorrected: 0,
        name: "Tesla V100-SXM2-32GB".to_string(),
    }
}

pub(super) fn full_mesh_v100s(n: usize) -> Vec<DeviceInfo> {
    let all_bits = (1u32 << n) - 1;
    (0..n as i32)
        .map(|id| make_v100(id, all_bits & !(1u32 << id)))
        .collect()
}

pub(super) fn qwen35_config_json() -> String {
    r#"{"architectures":["Qwen3_5ForConditionalGeneration"],
        "quantization_config":{"quant_method":"compressed-tensors","format":"nvfp4-pack-quantized"},
        "text_config":{
            "model_type":"qwen3_5_text","vocab_size":4096,"hidden_size":1024,
            "intermediate_size":2048,"num_hidden_layers":4,"num_attention_heads":8,
            "num_key_value_heads":2,"head_dim":128,"full_attention_interval":4,
            "linear_num_key_heads":4,"linear_num_value_heads":8,
            "linear_key_head_dim":64,"linear_value_head_dim":64,
            "mtp_num_hidden_layers":1,"eos_token_id":[2,3]}}"#
        .to_string()
}

/// `ModelConfig::from_model_dir` over a throwaway directory (serde_json lives in onecat-plan).
pub(super) fn model_from_json(config_json: &str) -> ModelConfig {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let id = SEQ.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!("1cat-persist-model-{}-{id}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("config.json"), config_json).unwrap();
    let model = ModelConfig::from_model_dir(&dir).expect("parse model config");
    let _ = fs::remove_dir_all(&dir);
    model
}

pub(super) fn write_fake_model_files(model_dir: &Path) {
    fs::create_dir_all(model_dir).unwrap();
    fs::write(model_dir.join("config.json"), br#"{"model_type":"tiny"}"#).unwrap();
    fs::write(model_dir.join("tokenizer.json"), b"{}").unwrap();
    fs::write(
        model_dir.join("model-00001-of-00001.safetensors"),
        b"fake-safetensors-bytes",
    )
    .unwrap();
    let pack_dir = model_dir.join("pack");
    fs::create_dir_all(&pack_dir).unwrap();
    fs::write(pack_dir.join("rank0.1cw"), b"fake-1cw-bytes").unwrap();
}

pub(super) fn persist_engine_config(
    dir: &Path,
    model_dir: &Path,
    save_timeout_secs: u64,
) -> EngineConfig {
    EngineConfig {
        model_path: model_dir.to_path_buf(),
        pack_dir: model_dir.join("pack"),
        tp_size: 1,
        pp_size: 1,
        mtp_steps: 0,
        enable_prefix_cache: true,
        persist: PrefixCachePersist {
            dir: Some(dir.to_path_buf()),
            save_timeout_secs,
            restore_limit_secs: 5,
        },
        ..Default::default()
    }
}

pub(super) fn fake_engine(
    dir: &Path,
    shared: Arc<SharedState>,
    save_timeout_secs: u64,
) -> OnecatEngine {
    let model_dir = test_persist_dir("engine-model");
    write_fake_model_files(&model_dir);
    let config = persist_engine_config(dir, &model_dir, save_timeout_secs);
    fake_engine_with(config, shared, None, Vec::new(), Vec::new())
}

pub(super) fn fake_engine_with(
    config: EngineConfig,
    shared: Arc<SharedState>,
    coordinator: Option<thread::JoinHandle<()>>,
    workers: Vec<thread::JoinHandle<()>>,
    worker_txs: Vec<std_mpsc::Sender<WorkerCmd>>,
) -> OnecatEngine {
    let model_cfg = model_from_json(&qwen35_config_json());
    let plan = SM70ExecutionPlan::resolve(
        &EngineConfig {
            tp_size: 1,
            ..EngineConfig::default()
        },
        &full_mesh_v100s(1),
        &model_cfg,
    )
    .unwrap();
    let tokenizer = dummy_tokenizer();
    let pd_orchestrator = pd_disagg::PdOrchestrator::new(
        PdRole::Colocated,
        "test-model".to_string(),
        1,
        1,
        1,
        config.block_size,
        config.max_context,
        0,
        0,
        Vec::new(),
        Arc::clone(&tokenizer),
        Arc::clone(&shared),
        None,
    );
    OnecatEngine {
        loras: lora::Registry::default(),
        config,
        model_cfg,
        plan,
        startup: StartupBreakdown::default(),
        tokenizer,
        eos_token_ids: Vec::new(),
        shared,
        pd_orchestrator,
        coordinator,
        workers,
        worker_txs,
        has_vision_tower: false,
    }
}
