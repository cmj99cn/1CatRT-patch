// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Adaptive-counter save/round-trip, fingerprint-from-plan binding and
// the real SystemSpaceProbe tests. Mounts as `engine::persist::adaptive_tests` (test-only);
// shared fakes come from `persist_harness`.

use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::{Duration, Instant};

use onecat_kv::persist::FingerprintConfig;
use onecat_kv::persist::fingerprint::config_fingerprint;
use onecat_plan::{EngineConfig, SM70ExecutionPlan};
use tokio::sync::mpsc as tokio_mpsc;

use super::super::single_node::coordinator_loop;
use super::super::types::{ControlCmd, EngineStats, SharedState, WorkerCmd, WorkerResult};
use super::persist_harness::*;
use super::{
    AdaptiveCounters, AdaptivePrice, AdaptiveShape, SpaceProbe, SystemSpaceProbe, read_adaptive,
    run_rank_save, write_adaptive,
};
use crate::engine::persist_fingerprint::fingerprint_config_from_plan;
use crate::request::{CancellationToken, GenerateRequest, SamplingParams};
use std::sync::mpsc as std_mpsc;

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
fn fingerprint_fallback_follows_the_loader_candidate_order() {
    // Port P3 (P1 minor #3): the fingerprint fallback must hash the SAME library file the
    // runtime dlopen plugin loader would pick — the loader's full candidate order filtered
    // to `lib1cat_sm70.so` — not the shorter `onecat-plan` resolver dir list. The recorded
    // edge: no live mapping + an sm70 library hiding in the SM86 env dir.
    use crate::engine::persist_fingerprint::first_loader_backend_candidate;
    let dir = test_persist_dir("fp-loader-candidates");
    let sm86_dir = dir.join("sm86");
    let sm70_dir = dir.join("sm70");
    fs::create_dir_all(&sm86_dir).unwrap();
    fs::create_dir_all(&sm70_dir).unwrap();
    let decoy = sm86_dir.join("lib1cat_sm70.so");
    fs::write(&decoy, b"decoy").unwrap();
    let real = sm70_dir.join("lib1cat_sm70.so");
    fs::write(&real, b"real").unwrap();
    let sm86_lib = sm86_dir.join("lib1cat_sm86.so");
    fs::write(&sm86_lib, b"sm86").unwrap();

    // Loader-order candidate list (sm86-first variant): the decoy precedes the sm70 dir.
    let candidates = vec![sm86_lib.clone(), decoy.clone(), real.clone()];
    assert_eq!(
        first_loader_backend_candidate(&candidates).as_deref(),
        Some(decoy.as_path()),
        "the first real sm70 candidate in loader order wins, even inside the SM86 dir"
    );

    // Bare dynamic-linker fallback names never identify a hashable file, and only the
    // sm70 name matches.
    assert_eq!(
        first_loader_backend_candidate(&[std::path::PathBuf::from("lib1cat_sm70.so")]),
        None,
        "a bare ld.so fallback name must not fingerprint a file"
    );
    assert_eq!(
        first_loader_backend_candidate(&[sm86_lib, sm70_dir.join("missing.so")]),
        None,
        "foreign names and missing files are skipped"
    );

    // The exported loader list always carries the bare sm70 fallback last, so the
    // fingerprint door and the loader door share one candidate source.
    let loader_candidates = onecat_ops::backend_library_candidates();
    assert!(
        loader_candidates
            .iter()
            .any(|c| c == std::path::Path::new("lib1cat_sm70.so")),
        "loader candidates must include the bare sm70 linker fallback"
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
