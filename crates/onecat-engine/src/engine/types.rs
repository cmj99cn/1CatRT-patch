// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Engine telemetry, sleep/wake lifecycle types, worker dispatch & prompt helpers.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc as std_mpsc};
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use onecat_kv::{
    HiCacheEvictOp, HiCachePrefetchOp, HybridCacheTierMetrics, L2StateMetrics, StateL2DemoteOp,
    StateL2PromoteOp, UnitEvictionStats,
};
use onecat_models::blocks::PoolingStrategy;
use onecat_models::{MtpRoundInput, MtpSyncInput, PrefillLaneRunner, StepCancelGate, StepInput};
use onecat_ops::{Session, SmPartition};
use onecat_weights::LoadTimings;
use parking_lot::{Condvar, Mutex, RwLock};
use serde::{Deserialize, Serialize};

use onecat_kv::persist::SkipReason;

use crate::request::{GenerateRequest, SamplingParams, TokenLogprobInfo, TokenMaskProvider};
use crate::scheduler::{ContinuousScheduler, PenaltyHistoryCsr, SchedulerMetricsSnapshot};

pub(super) use super::host_kv_slab::SchedulerRebuildConfig;

use super::persist::{PersistSaveJob, PersistSaveReport, PersistSaveRequest};
use super::persist_restore::{PersistRestoreJob, PersistRestoreReport, PersistRestoreRequest};
pub(super) use super::rank_overlap::OverlapRankState;

use super::telemetry::{
    SpecGpuTimingSample, SpecRoundSample, SpecTelemetryStats, push_bounded_sample,
};

/// Sleep lifecycle state, reports, and engine runtime telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SleepState {
    Awake,
    Sleeping { freed_vram_bytes: u64 },
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SleepReport {
    pub sleeping: bool,
    pub freed_vram_mb: f64,
    pub remaining_vram_mb: f64,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WakeReport {
    pub sleeping: bool,
    pub wake_s: f64,
}

#[derive(Debug, Clone, Default)]
pub struct EngineStats {
    pub ready_secs: f64,
    pub running_reqs: usize,
    pub waiting_reqs: usize,
    pub kv_blocks_free: usize,
    pub kv_blocks_total: usize,
    pub kv_util: f64,
    pub total_prompt_tokens: u64,
    pub total_completion_tokens: u64,
    pub last_prefill_tps: f64,
    pub last_decode_tps: f64,
    pub last_queue_wait_ms: f64,
    pub avg_queue_wait_ms: f64,
    pub mtp_steps: usize,
    pub mtp_rounds: u64,
    pub spec_cost_samples_by_k: [u64; 7],
    pub spec_cost_overrides: u64,
    pub prefill_yields: u64,
    pub mtp_accepted_tokens: u64,
    pub avg_accept_len: f64,
    pub prefix_cache_hit_tokens: u64,
    pub prefix_cache_total_prompt_tokens: u64,
    pub prefix_cache_hits: u64,
    pub prefix_cache_lookups: u64,
    pub prefix_state_tiers: Option<HybridCacheTierMetrics>,
    pub prefix_state_l2: L2StateMetrics,
    pub prefix_unit_eviction: UnitEvictionStats,
    pub hicache_l2_blocks: usize,
    /// Per-rank L2 budget in use, including the amortized state charge.
    pub hicache_l2_bytes: usize,
    pub hicache_hits: u64,
    pub hicache_misses: u64,
    pub hicache_evictions: u64,
    pub hicache_prefetches: u64,
    pub prefill_lane_enabled: bool,
    pub prefill_lane_active_jobs: usize,
    pub prefill_lane_chunks_completed: u64,
    pub prefill_lane_tokens_prefilled: u64,
    /// Tokens in the currently executing Prefill Lane GPU chunk (`0` when lane is idle).
    pub prefill_lane_step_tokens: usize,
    pub gpu_step_in_flight: bool,
    pub gpu_step_tokens: usize,
    /// Per-tier monotonic speculative & regular-decode accounting counters (RSI-0049).
    pub spec: SpecTelemetryStats,
    /// SGLang-aligned scheduler phase, policy, preemption, queue-wait & ITL telemetry snapshot.
    pub scheduler: SchedulerMetricsSnapshot,
}

/// Lookahead metadata enabling GPU-resident Step `N+1` CUDA Graph chaining (`OverlapScheduler v2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct LookaheadPlan {
    pub(super) bucket: usize,
}

pub(super) struct StepDispatch {
    pub(super) input: StepInput,
    pub(super) next_tokens: Vec<i32>,
    pub(super) graph_bucket: Option<usize>,
    pub(super) lookahead: Option<LookaheadPlan>,
    pub(super) sampling: Vec<SamplingParams>,
    pub(super) penalty_csr: Option<Arc<PenaltyHistoryCsr>>,
    pub(super) all_pure_greedy: bool,
    pub(super) seeds: Vec<u64>,
    pub(super) restore_gdn_copies: Vec<(i32, i32)>,
    pub(super) save_gdn_copies: Vec<(i32, i32)>,
    pub(super) split_save: Option<(i32, i32, i32)>,
    pub(super) released_gdn_slots: Vec<i32>,
    pub(super) tail_saves: Vec<(i32, i32, i32)>,
    pub(super) hicache_evict_ops: Vec<HiCacheEvictOp>,
    pub(super) hicache_prefetch_ops: Vec<HiCachePrefetchOp>,
    pub(super) state_l2_demote_ops: Vec<StateL2DemoteOp>,
    pub(super) state_l2_promote_ops: Vec<StateL2PromoteOp>,
    pub(super) dirty_kv_generations: Vec<(i32, u64)>,
    pub(super) kv_overflow_active: bool,
    pub(super) ngram_prefix_seeds: Vec<(i32, Vec<i32>)>,
    pub(super) token_masks: Vec<Option<(Arc<dyn TokenMaskProvider>, String)>>,
    pub(super) use_restricted_stream: bool,
    pub(super) cancel_gate: Option<Arc<StepCancelGate>>,
}

pub(super) type BtRecyclePool = Arc<Mutex<Vec<Vec<i32>>>>;

pub(super) struct MtpRoundDispatch {
    pub(super) round: MtpRoundInput,
    pub(super) bucket: Option<usize>,
    pub(super) sampling: Vec<SamplingParams>,
    pub(super) penalty_csr: Option<Arc<PenaltyHistoryCsr>>,
    pub(super) token_masks: Vec<Option<(Arc<dyn TokenMaskProvider>, String)>>,
    pub(super) all_pure_greedy: bool,
    pub(super) seeds: Vec<u64>,
    pub(super) released_gdn_slots: Vec<i32>,
    pub(super) tail_saves: Vec<(i32, i32, i32)>,
    pub(super) hicache_evict_ops: Vec<HiCacheEvictOp>,
    pub(super) hicache_prefetch_ops: Vec<HiCachePrefetchOp>,
    pub(super) state_l2_demote_ops: Vec<StateL2DemoteOp>,
    pub(super) state_l2_promote_ops: Vec<StateL2PromoteOp>,
    pub(super) dirty_kv_generations: Vec<(i32, u64)>,
    pub(super) kv_overflow_active: bool,
    pub(super) use_restricted_stream: bool,
    pub(super) record_gpu_timing: bool,
    pub(super) prev_sync: Option<Arc<MtpSyncInput>>,
    pub(super) bt_recycle: Option<BtRecyclePool>,
}

pub(super) type CreateLaneReplyTx =
    std_mpsc::Sender<(Session, Result<Option<Box<dyn PrefillLaneRunner>>>)>;

pub(super) enum WorkerCmd {
    Adapter(super::lora::Update),
    CreatePrefillLane {
        lane_sess: Session,
        max_chunk_tokens: usize,
        reply_tx: CreateLaneReplyTx,
    },
    SetMainRestrictedPartition(Option<SmPartition>),
    /// Explicitly syncs every rank's whole-GPU `primary` stream before Mini-PD transitions into
    /// `Restricted`/`Full` lane execution so overlapped GPU work never violates SM disjointness.
    /// Apply queued releases before a lane can reset a recycled logical slot.
    DrainPrimary(Vec<i32>),
    /// Synchronizes `TieredKvShared` generations and overflow state across all ranks in TP lockstep
    /// before launching a Mini-PD Prefill Lane chunk on an overflow-capable tiered KV pool.
    SyncTieredKv {
        dirty_generations: Vec<(i32, u64)>,
        overflow_active: bool,
    },
    Step(Arc<StepDispatch>),
    /// Consumes the in-flight lookahead Step `N+1`, optionally chaining Step `N+2` before sync.
    ContinueLookahead {
        next_lookahead: Option<LookaheadPlan>,
        batch_size: i32,
    },
    MtpRound(Arc<MtpRoundDispatch>),
    MtpSync {
        input: Arc<MtpSyncInput>,
        use_restricted_stream: bool,
    },
    EmbedChunk {
        step: Arc<StepInput>,
        hicache_evict_ops: Vec<HiCacheEvictOp>,
    },
    Sleep,
    Wake,
    /// Saves the prefix-cache tiers to disk (L1/GDN via the existing D2H evict routines through
    /// one reusable pinned staging buffer; L2 via host memcpy), one entry file per rank.
    PersistSave(Arc<PersistSaveJob>),
    /// Restores ONE committed entry from disk (RESTOREALL dispatches one job per entry, LRU
    /// order): L1 via H2D into coordinator-reserved blocks/GDN slots, L2 via host memcpy.
    PersistRestore(Arc<PersistRestoreJob>),
    Shutdown,
}

pub(super) enum WorkerResult {
    Tokens {
        tokens: Vec<i32>,
        logprobs: Option<Vec<Option<TokenLogprobInfo>>>,
        lookahead_launched: bool,
    },
    /// All sequences in the dispatched prefill step were cancelled and aborted mid-layer cleanly.
    Aborted,
    MtpRound {
        drafts: Vec<i32>,
        verify: Vec<i32>,
        accepted_counts: Option<Vec<i32>>,
        logprobs: Option<Vec<Option<TokenLogprobInfo>>>,
        gpu_timing: Option<onecat_models::SpecGpuTiming>,
        sync_launched_in_round: bool,
    },
    EmbedHidden(Option<Vec<f32>>),
    Synced,
    Slept {
        freed_vram_bytes: u64,
        remaining_vram_bytes: u64,
    },
    Woken(Box<RankInitReport>),
    /// Per-rank SAVEALL outcome: `(terminal_hash, file_bytes)` written and per-entry skips.
    PersistSaved {
        written: Vec<(u64, u64)>,
        skipped: Vec<(u64, SkipReason)>,
    },
    /// Per-rank RESTOREALL outcome for the dispatched entry: `(terminal_hash, payload_bytes)`
    /// filled and per-entry skips (replies are matched by terminal hash; stale ones discarded).
    PersistRestored {
        done: Vec<(u64, u64)>,
        skipped: Vec<(u64, SkipReason)>,
    },
}

/// True for rank replies belonging to a persist command. Once a startup restore or a shutdown
/// save times out, the engine keeps serving (or tearing down) while a rank worker may still
/// finish the abandoned job and send this reply late; waiters for other commands must discard it.
pub(super) fn is_persist_worker_result(reply: &WorkerResult) -> bool {
    matches!(
        reply,
        WorkerResult::PersistSaved { .. } | WorkerResult::PersistRestored { .. }
    )
}

/// Blocking rank-reply receive that skips abandoned persist replies before returning the reply
/// to the next non-persist command.
pub(super) fn recv_worker_reply(
    rx: &std_mpsc::Receiver<Result<WorkerResult>>,
) -> std::result::Result<Result<WorkerResult>, std_mpsc::RecvError> {
    loop {
        let msg = rx.recv();
        if let Ok(Ok(ref reply)) = msg
            && is_persist_worker_result(reply)
        {
            tracing::warn!("discarding stale persist worker reply");
            continue;
        }
        return msg;
    }
}

pub(super) type EmbedReplyTx = std_mpsc::Sender<Result<Vec<(Vec<f32>, usize)>>>;

pub(crate) enum ControlCmd {
    Sleep {
        drain_timeout: Duration,
        reply_tx: std_mpsc::Sender<Result<SleepReport>>,
    },
    Wake {
        reply_tx: std_mpsc::Sender<Result<WakeReport>>,
    },
    /// Prefix-cache SAVEALL: drains in-flight work, then saves every rank's entry files and
    /// commits `index.bin` LAST before replying.
    PersistSave {
        request: Box<PersistSaveRequest>,
        reply_tx: std_mpsc::Sender<Result<PersistSaveReport>>,
    },
    /// Prefix-cache RESTOREALL: reads `index.bin` back into the radix tree / host HiCache
    /// before traffic starts (startup-only; the boot hook lands in task 11).
    PersistRestoreAll {
        request: Box<PersistRestoreRequest>,
        reply_tx: std_mpsc::Sender<Result<PersistRestoreReport>>,
    },
    Embed {
        token_seqs: Vec<Vec<i32>>,
        pooling: PoolingStrategy,
        dimensions: Option<usize>,
        reply_tx: EmbedReplyTx,
    },
    Adapter(super::lora::ControlAdapterReq),
    Pd(Box<crate::pd_wire::PdControlCmd>),
}

pub(super) struct RankInitReport {
    pub(super) accel: Option<onecat_plan::AccelerationProfile>,
    pub(super) rank: usize,
    pub(super) timings: LoadTimings,
    pub(super) graph_s: f64,
    pub(super) captured_buckets: Vec<usize>,
    pub(super) lazy_buckets: Vec<usize>,
    pub(super) mtp_steps: usize,
    pub(super) mtp_max_batch: usize,
    pub(super) mtp_captured_buckets: Vec<usize>,
    pub(super) mtp_lazy_buckets: Vec<usize>,
    pub(super) captured_spec_ks: Vec<(usize, Vec<usize>)>,
    pub(super) free_after_capture: u64,
    pub(super) usable_kv_blocks: usize,
    pub(super) l1_hot_kv_blocks: usize,
    pub(super) usable_gdn_slots: usize,
    pub(super) num_gdn_prefix_slots: usize,
    pub(super) gdn_prefix_slot_start: i32,
    pub(super) graph_max_kv_len: i32,
    pub(super) kv_host_bytes_per_block: usize,
    pub(super) gdn_host_bytes_per_slot: usize,
    pub(super) prefix_hicache_bytes_per_rank: usize,
    pub(super) l2_state_slots: usize,
    pub(super) max_rows_after_saved_state: Option<usize>,
    pub(super) supports_decode_frontier_checkpoints: bool,
    pub(super) supports_embeddings: bool,
    pub(super) has_vision_tower: bool,
}

pub(crate) struct SharedState {
    pub(super) incoming: Mutex<Vec<GenerateRequest>>,
    pub(super) has_incoming: AtomicBool,
    pub(super) incoming_reqs: AtomicUsize,
    pub(super) active_embeds: AtomicUsize,
    pub(super) gpu_step_tokens: AtomicUsize,
    pub(super) lane_step_tokens: AtomicUsize,
    pub(super) wake: Condvar,
    pub(crate) shutdown: AtomicBool,
    pub(super) coordinator_exited: AtomicBool,
    pub(super) sleeping: AtomicBool,
    pub(super) sleep_state: RwLock<SleepState>,
    pub(super) last_remaining_vram_bytes: AtomicU64,
    pub(super) control_cmd: Mutex<VecDeque<ControlCmd>>,
    pub(super) has_control: AtomicBool,
    pub(super) lifecycle_lock: Mutex<()>,
    pub(crate) next_req_id: AtomicU64,
    pub(crate) pd_held_prefills: AtomicUsize,
    pub(crate) pd_reserved_decodes: AtomicUsize,
    pub(super) stats: RwLock<EngineStats>,
    pub(super) spec_gpu_timing_enabled: AtomicBool,
    pub(super) spec_gpu_samples: Mutex<Vec<SpecGpuTimingSample>>,
    pub(super) spec_round_samples: Mutex<Vec<SpecRoundSample>>,
    #[allow(dead_code)]
    pub radix_digest_hashes: Arc<RwLock<Vec<u64>>>,
    pub(super) boot_instant: Instant,
    pub(super) step_counter: AtomicU64,
    pub(super) last_progress_ms: AtomicU64,
    pub(super) busy_since_ms: AtomicU64,
}

#[allow(dead_code)]
pub(crate) type EngineShared = SharedState;

impl SharedState {
    pub(super) fn new(stats: EngineStats) -> Self {
        Self {
            incoming: Mutex::new(Vec::new()),
            has_incoming: AtomicBool::new(false),
            incoming_reqs: AtomicUsize::new(0),
            active_embeds: AtomicUsize::new(0),
            gpu_step_tokens: AtomicUsize::new(0),
            lane_step_tokens: AtomicUsize::new(0),
            wake: Condvar::new(),
            shutdown: AtomicBool::new(false),
            coordinator_exited: AtomicBool::new(false),
            sleeping: AtomicBool::new(false),
            sleep_state: RwLock::new(SleepState::Awake),
            last_remaining_vram_bytes: AtomicU64::new(0),
            control_cmd: Mutex::new(VecDeque::new()),
            has_control: AtomicBool::new(false),
            lifecycle_lock: Mutex::new(()),
            next_req_id: AtomicU64::new(1),
            pd_held_prefills: AtomicUsize::new(0),
            pd_reserved_decodes: AtomicUsize::new(0),
            stats: RwLock::new(stats),
            spec_gpu_timing_enabled: AtomicBool::new(false),
            spec_gpu_samples: Mutex::new(Vec::new()),
            spec_round_samples: Mutex::new(Vec::new()),
            radix_digest_hashes: Arc::new(RwLock::new(Vec::new())),
            boot_instant: Instant::now(),
            step_counter: AtomicU64::new(0),
            last_progress_ms: AtomicU64::new(0),
            busy_since_ms: AtomicU64::new(0),
        }
    }

    /// Monotonic elapsed milliseconds since engine boot (`>= 1` once running).
    #[inline]
    pub(crate) fn elapsed_ms(&self) -> u64 {
        self.boot_instant.elapsed().as_millis() as u64
    }

    /// Records real GPU forward progress (Step / MTP round / Lane chunk / Embed chunk).
    #[inline]
    pub(crate) fn record_progress(&self, busy: bool) {
        let now = self.elapsed_ms();
        self.step_counter.fetch_add(1, Ordering::Release);
        self.last_progress_ms.store(now, Ordering::Release);
        self.update_busy_state(busy);
    }

    /// Updates busy/idle state WITHOUT bumping `step_counter` or `last_progress_ms` (`[R-P0-3]`).
    #[inline]
    pub(crate) fn update_busy_state(&self, busy: bool) {
        if !busy {
            self.busy_since_ms.store(0, Ordering::Release);
        } else {
            let now = self.elapsed_ms().max(1);
            let _ =
                self.busy_since_ms
                    .compare_exchange(0, now, Ordering::AcqRel, Ordering::Acquire);
        }
    }

    /// Marks the engine busy at arrival time if previously idle so stall timers start cleanly.
    #[inline]
    pub(crate) fn mark_busy_if_idle(&self) {
        self.update_busy_state(true);
    }

    /// Drops already-cancelled or closed requests still queued in `incoming` so timed-out
    /// clients never leave detached ghost entries inflating `waiting_reqs` (#2122).
    pub(crate) fn reap_cancelled_incoming(&self) {
        if !self.has_incoming.load(Ordering::Acquire) {
            return;
        }
        let mut q = self.incoming.lock();
        q.retain(|req| !req.cancel.is_cancelled() && !req.tx.is_closed());
        let len = q.len();
        self.incoming_reqs.store(len, Ordering::Release);
        if len == 0 {
            self.has_incoming.store(false, Ordering::Release);
        }
    }

    /// Returns `true` when work is pending/running, the engine is awake and alive, yet zero
    /// coordinator steps or chunks have completed for at least `max_stall`.
    pub(crate) fn is_stalled(&self, max_stall: Duration) -> bool {
        if self.coordinator_exited.load(Ordering::Acquire)
            || self.shutdown.load(Ordering::Acquire)
            || self.sleeping.load(Ordering::Acquire)
        {
            return false;
        }
        self.reap_cancelled_incoming();
        let busy_since = self.busy_since_ms.load(Ordering::Acquire);
        if busy_since == 0 {
            return false;
        }
        let st = self.stats.read();
        let active = st
            .running_reqs
            .saturating_add(st.waiting_reqs)
            .saturating_add(self.incoming_reqs.load(Ordering::Acquire))
            .saturating_add(self.active_embeds.load(Ordering::Acquire));
        drop(st);
        if active == 0 {
            self.busy_since_ms.store(0, Ordering::Release);
            return false;
        }
        let now = self.elapsed_ms();
        let last = self
            .last_progress_ms
            .load(Ordering::Acquire)
            .max(busy_since);
        now.saturating_sub(last) >= max_stall.as_millis() as u64
    }

    pub(super) fn push_spec_gpu_sample(&self, sample: SpecGpuTimingSample) {
        push_bounded_sample(&mut self.spec_gpu_samples.lock(), sample);
    }
    pub(super) fn push_spec_round_sample(&self, sample: SpecRoundSample) {
        push_bounded_sample(&mut self.spec_round_samples.lock(), sample);
    }

    pub(crate) fn snapshot_stats(&self) -> EngineStats {
        self.reap_cancelled_incoming();
        let mut st = self.stats.read().clone();
        st.waiting_reqs = st
            .waiting_reqs
            .saturating_add(self.incoming_reqs.load(Ordering::Acquire));
        let lane_toks = self.lane_step_tokens.load(Ordering::Acquire);
        st.prefill_lane_step_tokens = lane_toks;
        st.gpu_step_tokens = self
            .gpu_step_tokens
            .load(Ordering::Acquire)
            .saturating_add(lane_toks);
        st.gpu_step_in_flight = st.gpu_step_tokens > 0;
        st
    }

    pub(crate) fn push_control_cmd(&self, cmd: ControlCmd) -> Result<()> {
        {
            let mut q = self.control_cmd.lock();
            if self.coordinator_exited.load(Ordering::Acquire) {
                bail!("engine shut down");
            }
            q.push_back(cmd);
            self.has_control.store(true, Ordering::Release);
        }
        {
            let _inc = self.incoming.lock();
            self.wake.notify_all();
        }
        Ok(())
    }
}

pub(super) struct LoopMetrics {
    pub(super) total_prompt_tokens: u64,
    pub(super) total_completion_tokens: u64,
    pub(super) total_mtp_rounds: u64,
    pub(super) total_mtp_accepted: u64,
    pub(super) spec: SpecTelemetryStats,
    pub(super) last_prefill_tps: f64,
    pub(super) last_decode_tps: f64,
    pub(super) last_published_running: usize,
    pub(super) last_digest_key: (usize, usize, u64, u64),
    pub(super) dirty: bool,
    pub(super) last_publish: Instant,
}

impl LoopMetrics {
    pub(super) fn new() -> Self {
        Self {
            total_prompt_tokens: 0,
            total_completion_tokens: 0,
            total_mtp_rounds: 0,
            total_mtp_accepted: 0,
            spec: SpecTelemetryStats::default(),
            last_prefill_tps: 0.0,
            last_decode_tps: 0.0,
            last_published_running: 0,
            last_digest_key: (usize::MAX, usize::MAX, u64::MAX, u64::MAX),
            dirty: false,
            last_publish: Instant::now(),
        }
    }

    pub(super) fn publish(
        &mut self,
        shared: &Arc<SharedState>,
        scheduler: &ContinuousScheduler,
        mtp_steps: usize,
    ) {
        let digest_key = (
            scheduler.l1_cached_blocks(),
            scheduler.l2_cached_blocks(),
            scheduler.prefix_cache_hits(),
            scheduler.prefix_cache_lookups(),
        );
        let refresh = digest_key != self.last_digest_key;
        update_stats(
            shared,
            scheduler,
            self.total_prompt_tokens,
            self.total_completion_tokens,
            self.last_prefill_tps,
            self.last_decode_tps,
            mtp_steps,
            self.total_mtp_rounds,
            self.total_mtp_accepted,
            &self.spec,
            refresh,
        );
        if refresh {
            self.last_digest_key = digest_key;
        }
        self.last_published_running = scheduler
            .running_count()
            .saturating_add(scheduler.lane_active_jobs());
        self.dirty = false;
        self.last_publish = Instant::now();
    }
}

pub(super) use super::pd_api::intersect_captured_spec_ks;
pub(super) use super::submit::{drain_incoming_fast, reject_incoming_fast};

#[inline]
pub(super) fn take_control_cmd(shared: &SharedState) -> Option<ControlCmd> {
    if !shared.has_control.load(Ordering::Acquire) {
        return None;
    }
    let mut ctrl = shared.control_cmd.lock();
    let next = ctrl.pop_front();
    if ctrl.is_empty() {
        shared.has_control.store(false, Ordering::Release);
    }
    next
}

#[allow(clippy::too_many_arguments)]
pub(super) fn update_stats(
    shared: &Arc<SharedState>,
    scheduler: &ContinuousScheduler,
    total_prompt_tokens: u64,
    total_completion_tokens: u64,
    last_prefill_tps: f64,
    last_decode_tps: f64,
    mtp_steps: usize,
    total_mtp_rounds: u64,
    total_mtp_accepted: u64,
    spec: &SpecTelemetryStats,
    refresh_digest: bool,
) {
    let (lane_active, lane_chunks, lane_tokens, _) = scheduler.lane_metrics();
    let main_toks = shared.gpu_step_tokens.load(Ordering::Acquire);
    let lane_toks = shared.lane_step_tokens.load(Ordering::Acquire);
    let gpu_toks = main_toks.saturating_add(lane_toks);
    shared
        .pd_held_prefills
        .store(scheduler.pd_held_count(), Ordering::Release);
    shared
        .pd_reserved_decodes
        .store(scheduler.pd_reserved_count(), Ordering::Release);
    let mut st = shared.stats.write();
    st.running_reqs = scheduler.running_count().saturating_add(lane_active);
    st.waiting_reqs = scheduler.waiting_count();
    st.kv_blocks_free = scheduler.kv_blocks_free();
    st.kv_blocks_total = scheduler.kv_blocks_total();
    st.kv_util = scheduler.kv_utilization();
    st.total_prompt_tokens = total_prompt_tokens;
    st.total_completion_tokens = total_completion_tokens;
    st.last_prefill_tps = last_prefill_tps;
    st.last_decode_tps = last_decode_tps;
    st.last_queue_wait_ms = scheduler.last_queue_wait_ms();
    st.avg_queue_wait_ms = scheduler.avg_queue_wait_ms();
    st.mtp_steps = mtp_steps;
    st.mtp_rounds = total_mtp_rounds;
    (
        st.spec_cost_samples_by_k,
        st.spec_cost_overrides,
        st.prefill_yields,
    ) = scheduler.policy_counts();
    st.mtp_accepted_tokens = total_mtp_accepted;
    st.avg_accept_len = if total_mtp_rounds > 0 {
        total_mtp_accepted as f64 / total_mtp_rounds as f64
    } else {
        0.0
    };
    st.spec = spec.clone();
    st.prefix_cache_hit_tokens = scheduler.prefix_cache_hit_tokens();
    st.prefix_cache_total_prompt_tokens = scheduler.prefix_cache_total_prompt_tokens();
    st.prefix_cache_hits = scheduler.prefix_cache_hits();
    st.prefix_cache_lookups = scheduler.prefix_cache_lookups();
    st.prefix_state_tiers = scheduler.hybrid_cache_tier_metrics();
    st.prefix_state_l2 = scheduler.l2_state_metrics();
    st.prefix_unit_eviction = scheduler.unit_eviction_stats();
    let hm = scheduler.hicache_metrics();
    st.hicache_l2_blocks = hm.l2_blocks_stored;
    st.hicache_l2_bytes = hm.l2_bytes_used;
    st.hicache_hits = hm.l2_prefetch_hits;
    st.hicache_misses = hm.l2_prefetch_misses;
    st.hicache_evictions = hm.l2_evict_writes;
    st.hicache_prefetches = hm.l2_prefetch_hits;
    st.prefill_lane_enabled = scheduler.prefill_lane_enabled();
    st.prefill_lane_active_jobs = lane_active;
    st.prefill_lane_chunks_completed = lane_chunks;
    st.prefill_lane_tokens_prefilled = lane_tokens;
    st.prefill_lane_step_tokens = lane_toks;
    st.gpu_step_tokens = gpu_toks;
    st.gpu_step_in_flight = gpu_toks > 0;
    st.scheduler = scheduler.scheduler_telemetry();
    let busy = st.running_reqs > 0
        || st.waiting_reqs > 0
        || shared.active_embeds.load(Ordering::Acquire) > 0;
    drop(st);
    shared.update_busy_state(busy);
    if refresh_digest {
        *shared.radix_digest_hashes.write() = scheduler.radix_digest(512);
    }
}
