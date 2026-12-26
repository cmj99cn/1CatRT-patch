// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Prefix-cache persist RESTOREALL: coordinator-side read-back orchestration
// (spec §1/§6/§8, task 10): read `index.bin` → per-entry validate → `plan_restore` (LRU order,
// capacity-gated) → L1 entries H2D back into reserved blocks/GDN slots and adopt into the radix
// tree + register checkpoints; L2 entries memcpy back into the host slab + `register_restored`
// (zero DMA) → apply `adaptive.bin`. Startup-only, before traffic; the boot hook lands in task 11.
//
// Failure policy (spec §8): every per-entry anomaly is one skip line with a reason; a corrupt
// `index.bin` skips the whole directory (files kept); a missing index/directory is a cold start.
// Entry files are NEVER deleted by the restore side.
//
// Chains-sidecar behavior matrix (task 10 ruling B, adjudication 1): `read_chains` `Ok(None)`
// (missing / foreign magic / stale version / bad checksum / fingerprint mismatch) AND a hard
// `Err` (truncated or otherwise unparseable) collapse into the SAME degradation — one warn
// line, every L1 entry skipped as `Missing`, L2/adaptive unaffected. An entry whose terminal
// hash is absent from the table is `Missing` too. Keys and the checkpoint catalog come ONLY
// from this table, never from the entry name.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc as std_mpsc;
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use onecat_kv::persist::Tier;
use onecat_kv::persist::format::{entry_file_name, entry_name, read_entry};
use onecat_kv::persist::index::read_index;
use onecat_kv::persist::plan::{Capacity, Container, SkipReason, plan_restore};
use onecat_kv::prefix_state::HybridPrefixCache;
use tracing::{debug, error, info, warn};

use crate::scheduler::ContinuousScheduler;

use super::persist::{ChainRecord, read_adaptive, read_chains};
use super::persist_restore_validate::{
    blocks_are_clean_reservation, classify_entry_failure, parse_entry_name,
};
use super::types::{WorkerCmd, WorkerResult};
use persist_restore_gate::{GdnRestoreGate, container_label, finish_report};

#[path = "persist_restore_gate.rs"]
mod persist_restore_gate;

/// Extra coordinator wait on top of `per_entry_limit`: the rank worker self-limits every entry
/// (double insurance), so this longer timeout only trips when a worker is genuinely stuck.
const WORKER_REPLY_SLACK: Duration = Duration::from_secs(1);

/// JSON-compatible restore report returned by `OnecatEngine::persist_restore_all()`.
#[derive(Debug, Clone, Default)]
pub struct PersistRestoreReport {
    pub restored: usize,
    pub skipped: Vec<(String, SkipReason)>,
    pub tokens: u64,
    pub bytes: u64,
    /// L2 entries restored KV-only because the host GDN buffer cap was already spent at
    /// plan time (port P3): their KV bytes fully restored, only the GDN segment skipped.
    pub gdn_downgraded: usize,
    pub ms: u128,
}

/// Engine-side immutable part of one RESTOREALL (same fingerprint gate as the save side).
pub(crate) struct PersistRestoreRequest {
    pub(crate) dir: PathBuf,
    pub(crate) fingerprint: u128,
    pub(crate) block_size: u32,
    /// Per-entry wall budget (`persist.restore_limit_secs`, default 5s): slower entries skip.
    pub(crate) per_entry_limit: Duration,
    /// Overall wall bound scaled to the committed entry count; exceeding it bails the whole
    /// restore (the engine gives up on disk read; files stay untouched).
    pub(crate) deadline: Instant,
}

// ---------------------------------------------------------------------------
// Coordinator -> worker job types (one dispatch per entry, replies matched by hash).
// ---------------------------------------------------------------------------

/// One entry's restore geometry: the coordinator owns every reservation, the rank worker only
/// fills bytes into the listed destinations.
#[derive(Debug, Clone)]
pub(super) struct PersistEntryRestore {
    pub(super) terminal_hash: u64,
    pub(super) tier: Tier,
    /// L1: physical blocks reserved via `persist_reserve_blocks`, in path order.
    pub(super) blocks: Vec<i32>,
    /// L1: GDN checkpoint slots claimed via `alloc_checkpoint_slot`, aligned with the chain
    /// record's checkpoint catalog (task 10 Gap-2 ruling: alloc -> H2D -> restore_checkpoint).
    pub(super) gdn_gpu_slots: Vec<i32>,
    /// L2: host slab slot reserved via `reserve_slot_for_restore`.
    pub(super) l2_slot: Option<usize>,
    /// L2: the entry carries a host GDN segment (first state segment lands in `gdn_bufs[slot]`).
    pub(super) has_gdn: bool,
    /// L2: the entry file has a GDN segment but the restore planning gate degraded the
    /// entry to KV-only (port P3): the rank skips the GDN memcpy and `register_restored`
    /// registers it without GDN, so metadata and host buffers never diverge.
    pub(super) gdn_capped: bool,
}

#[derive(Debug, Clone)]
pub(super) struct PersistRestoreJob {
    pub(super) dir: PathBuf,
    pub(super) fingerprint: u128,
    pub(super) world_size: u32,
    pub(super) kv_bytes_per_block: u64,
    pub(super) state_bytes_per_slot: u64,
    pub(super) per_entry_limit: Duration,
    pub(super) entry: PersistEntryRestore,
}

// ---------------------------------------------------------------------------
// Per-rank restore body (real GPU worker and fake tests share this exact code path).
// ---------------------------------------------------------------------------

/// Host byte sink for one rank's restore payload segments. Implementations own the transport:
/// L1 writes DMA host bytes into GPU blocks/slots, L2 writes are pure host memcpys (zero DMA).
pub(super) trait RankRestoreSink {
    /// Copy one KV block payload into a reserved L1 GPU block (H2D).
    fn write_l1_block(&mut self, block: i32, bytes: &[u8]) -> Result<usize>;
    /// Copy one GDN checkpoint payload into a claimed checkpoint slot (H2D).
    fn write_l1_state(&mut self, gdn_slot: i32, bytes: &[u8]) -> Result<usize>;
    /// Copy one L2 KV payload into the reserved host slab slot (memcpy, zero DMA).
    fn write_l2_kv(&mut self, l2_slot: usize, bytes: &[u8]) -> Result<usize>;
    /// Copy one L2 GDN payload into `gdn_bufs[l2_slot]` (memcpy, zero DMA). The handoff
    /// contract on `register_restored` requires this buffer to exist before registration,
    /// otherwise the entry's first prefetch hit bails.
    fn write_l2_gdn(&mut self, l2_slot: usize, bytes: &[u8]) -> Result<usize>;
}

/// One payload segment at `index`, bounds-checked (no arithmetic panics on hostile headers).
fn segment(payload: &[u8], index: usize, unit: usize) -> Option<&[u8]> {
    let start = index.checked_mul(unit)?;
    let end = start.checked_add(unit)?;
    payload.get(start..end)
}

/// One rank's per-entry restore outcome: `(terminal_hash, payload_bytes)` filled + skips.
pub(super) type RankRestoreOutcome = (Vec<(u64, u64)>, Vec<(u64, SkipReason)>);

/// One rank's RESTOREALL entry body: read + validate its own rank file, then push every
/// payload segment into the sink. A per-entry failure (or the worker-side `per_entry_limit`
/// self-check) skips only this entry; the overall result is always `(done, skipped)`.
pub(super) fn run_rank_restore(
    job: &PersistRestoreJob,
    rank: u32,
    sink: &mut dyn RankRestoreSink,
) -> RankRestoreOutcome {
    let entry = &job.entry;
    let hash = entry.terminal_hash;
    let name = entry_name(hash);
    let outcome = restore_one_entry(job, rank, sink);
    match outcome {
        Ok(bytes) => (vec![(hash, bytes)], Vec::new()),
        Err(reason) => {
            warn!(entry = %name, rank, reason = ?reason, "persist: restore entry skipped on rank");
            (Vec::new(), vec![(hash, reason)])
        }
    }
}

fn restore_one_entry(
    job: &PersistRestoreJob,
    rank: u32,
    sink: &mut dyn RankRestoreSink,
) -> std::result::Result<u64, SkipReason> {
    let entry = &job.entry;
    let hash = entry.terminal_hash;
    let name = entry_name(hash);
    let t0 = Instant::now();
    let over_limit = |t0: Instant| -> std::result::Result<(), SkipReason> {
        if t0.elapsed() > job.per_entry_limit {
            Err(SkipReason::Timeout)
        } else {
            Ok(())
        }
    };
    let path = job.dir.join(entry_file_name(hash, rank));
    let (header, payload, _crc) = read_entry(&path, rank, job.world_size).map_err(|err| {
        warn!(entry = %name, rank, error = %err, "persist: restore entry unreadable");
        SkipReason::Corrupt
    })?;
    if header.fingerprint != job.fingerprint {
        warn!(
            entry = %name,
            rank,
            expected = %format!("{:032x}", job.fingerprint),
            actual = %format!("{:032x}", header.fingerprint),
            "persist: restore entry fingerprint mismatch"
        );
        return Err(SkipReason::Config);
    }
    let kv_unit = usize::try_from(job.kv_bytes_per_block).unwrap_or(usize::MAX);
    let state_unit = usize::try_from(job.state_bytes_per_slot).unwrap_or(usize::MAX);
    let (kv_units, state_units) = match entry.tier {
        Tier::L1 => {
            if header.tier != Tier::L1
                || usize::try_from(header.block_count)
                    .map(|n| n != entry.blocks.len())
                    .unwrap_or(true)
                || usize::try_from(header.state_slot_count)
                    .map(|n| n != entry.gdn_gpu_slots.len())
                    .unwrap_or(true)
            {
                warn!(entry = %name, rank, "persist: restore entry header disagrees with the job geometry");
                return Err(SkipReason::Corrupt);
            }
            (entry.blocks.len(), entry.gdn_gpu_slots.len())
        }
        Tier::L2 => {
            // Save-side note: an L2 entry with N mounted checkpoints stores the SAME host GDN
            // view N times; restore takes the first segment only (idempotent, harmless).
            if header.tier != Tier::L2
                || header.block_count != 1
                || (header.state_slot_count > 0) != entry.has_gdn
            {
                warn!(entry = %name, rank, "persist: restore L2 entry header disagrees with the job geometry");
                return Err(SkipReason::Corrupt);
            }
            (1, usize::from(entry.has_gdn))
        }
    };
    if (kv_units > 0 && kv_unit == 0) || (state_units > 0 && state_unit == 0) {
        warn!(entry = %name, rank, "persist: restore job advertises 0 host bytes for a non-empty segment");
        return Err(SkipReason::Corrupt);
    }
    let state_base = match kv_units.checked_mul(kv_unit) {
        Some(base) => base,
        None => return Err(SkipReason::Corrupt),
    };
    for (index, &block) in entry.blocks.iter().enumerate() {
        over_limit(t0)?;
        let chunk = segment(&payload, index, kv_unit).ok_or(SkipReason::Corrupt)?;
        let written = sink.write_l1_block(block, chunk).map_err(|err| {
            warn!(entry = %name, rank, block, error = %err, "persist: restore L1 KV H2D failed");
            SkipReason::Missing
        })?;
        if written != chunk.len() {
            return Err(SkipReason::Missing);
        }
    }
    for (index, &slot) in entry.gdn_gpu_slots.iter().enumerate() {
        over_limit(t0)?;
        let Some(state_stride) = index.checked_mul(state_unit) else {
            return Err(SkipReason::Corrupt);
        };
        let Some(offset) = state_base.checked_add(state_stride) else {
            return Err(SkipReason::Corrupt);
        };
        let Some(end) = offset.checked_add(state_unit) else {
            return Err(SkipReason::Corrupt);
        };
        let chunk = payload.get(offset..end).ok_or(SkipReason::Corrupt)?;
        let written = sink.write_l1_state(slot, chunk).map_err(|err| {
            warn!(entry = %name, rank, slot, error = %err, "persist: restore GDN H2D failed");
            SkipReason::Missing
        })?;
        if written != chunk.len() {
            return Err(SkipReason::Missing);
        }
    }
    if let Tier::L2 = entry.tier {
        let slot = entry.l2_slot.ok_or(SkipReason::Corrupt)?;
        over_limit(t0)?;
        let kv_chunk = segment(&payload, 0, kv_unit).ok_or(SkipReason::Corrupt)?;
        sink.write_l2_kv(slot, kv_chunk).map_err(|err| {
            warn!(entry = %name, rank, error = %err, "persist: restore L2 KV memcpy failed");
            SkipReason::Missing
        })?;
        if entry.has_gdn && !entry.gdn_capped {
            over_limit(t0)?;
            let Some(gdn_end) = state_base.checked_add(state_unit) else {
                return Err(SkipReason::Corrupt);
            };
            let gdn_chunk = payload
                .get(state_base..gdn_end)
                .ok_or(SkipReason::Corrupt)?;
            sink.write_l2_gdn(slot, gdn_chunk).map_err(|err| {
                warn!(entry = %name, rank, error = %err, "persist: restore L2 GDN memcpy failed");
                SkipReason::Missing
            })?;
        }
    }
    over_limit(t0)?;
    Ok(header.payload_bytes)
}

// ---------------------------------------------------------------------------
// Coordinator-side RESTOREALL driver.
// ---------------------------------------------------------------------------

fn release_reservations(scheduler: &mut ContinuousScheduler, entry: &PersistEntryRestore) {
    if !entry.blocks.is_empty() {
        scheduler.kv_pool.persist_release_blocks(&entry.blocks);
    }
    if let Some(hybrid) = scheduler.hybrid_cache.as_mut() {
        for &slot in &entry.gdn_gpu_slots {
            // Idempotent (task 10 Gap-2 ruling (a)): referenced slots are a no-op.
            hybrid.release_checkpoint_slot(slot);
        }
    }
    // L2: a reserved-but-never-registered slab slot leaks its reservation by design —
    // `reserve_slot_for_restore` bookkeeping is only consumed by `register_restored` (the
    // task 7 deferred-residual contract applies to this path too). Restore runs once per
    // process, so the budget impact stays bounded by the skipped entries.
}

fn note_skip(skipped: &mut Vec<(String, SkipReason)>, name: &str, reason: SkipReason) {
    warn!(entry = %name, reason = ?reason, "persist: restore skipped entry");
    skipped.push((name.to_string(), reason));
}

/// Full RESTOREALL driver (test-direct, mirrors `execute_persist_save_workers`): read the
/// index, gate by fingerprint/capacity through `plan_restore`, then per entry validate,
/// reserve, dispatch `WorkerCmd::PersistRestore`, and on all-rank success adopt (L1) or
/// register (L2). Finally apply `adaptive.bin` (missing = non-fatal, spec §7).
///
/// Late-release contract (task 11): an entry that timed out with an outstanding rank reply
/// keeps its block/GDN reservations until this driver returns — after the closing drain on
/// the Ok path, or on the bail path. A rank worker still streaming H2D into those blocks
/// must never have them re-reserved by a later entry and overwritten by the late reply.
pub(super) fn execute_persist_restore_workers(
    scheduler: &mut ContinuousScheduler,
    worker_txs: &[std_mpsc::Sender<WorkerCmd>],
    worker_done_rxs: &[std_mpsc::Receiver<Result<WorkerResult>>],
    request: &PersistRestoreRequest,
) -> Result<PersistRestoreReport> {
    let mut late_releases: Vec<PersistEntryRestore> = Vec::new();
    let res = restore_all_inner(
        scheduler,
        worker_txs,
        worker_done_rxs,
        request,
        &mut late_releases,
    );
    for entry in &late_releases {
        release_reservations(scheduler, entry);
    }
    res
}

fn restore_all_inner(
    scheduler: &mut ContinuousScheduler,
    worker_txs: &[std_mpsc::Sender<WorkerCmd>],
    worker_done_rxs: &[std_mpsc::Receiver<Result<WorkerResult>>],
    request: &PersistRestoreRequest,
    late_releases: &mut Vec<PersistEntryRestore>,
) -> Result<PersistRestoreReport> {
    info!("persist: restoreall begin");
    let t0 = Instant::now();
    let world_size = worker_txs.len().max(worker_done_rxs.len());
    if world_size == 0 {
        bail!("persist restoreall requires at least one rank worker");
    }
    let world = world_size as u32;
    let records = match read_index(&request.dir) {
        Ok(records) => records,
        Err(err) => {
            // Spec §8: a corrupt index skips the WHOLE directory as a cold start and the
            // files stay byte-identical (one error line, adjudication 9).
            error!(
                dir = %request.dir.display(),
                error = %err,
                "persist: restore skipped whole directory (index unreadable, files kept)"
            );
            return Ok(finish_report(&request.dir, 0, 0, 0, 0, 0, Vec::new(), t0));
        }
    };
    // Chains sidecar: `Ok(None)` and `Err` collapse into the SAME degradation (adjudication 1).
    let chains = match read_chains(&request.dir, request.fingerprint) {
        Ok(table) => table,
        Err(err) => {
            warn!(error = %err, "persist: chains sidecar unparseable, ignoring the whole table");
            None
        }
    };
    let mut chains_warned = false;
    let mut skipped: Vec<(String, SkipReason)> = Vec::new();
    // Adjudication 6: the planner sees the REAL free capacity of every target tier.
    let mut capacity = Capacity {
        l1_free_blocks: scheduler.kv_pool.free_blocks(),
        l1_free_gdn_slots: scheduler
            .hybrid_cache
            .as_ref()
            .map_or(0, HybridPrefixCache::free_gdn_slots),
        l2_free_bytes: scheduler
            .kv_pool
            .hicache()
            .map_or(0, |l2| l2.max_bytes().saturating_sub(l2.l2_bytes_used())),
    };
    let plan = plan_restore(&records, request.fingerprint, world, &mut capacity);
    // Host GDN buffer cap gate (port P3): plan order is hottest-first, so the first
    // `max_gdn_snapshots - gdn_snapshot_count` GDN entries keep their snapshot and the
    // rest degrade to KV-only instead of overflowing the engine's `alloc_or_reuse_gdn_buf`
    // pool (whose LRU would reclaim buffers the metadata still claims).
    let mut gdn_gate = scheduler.kv_pool.hicache().map_or_else(
        || GdnRestoreGate::new(0, 0),
        |l2| GdnRestoreGate::new(l2.max_gdn_snapshots(), l2.gdn_snapshot_count()),
    );
    for (record, reason) in &plan.skipped {
        // Spec §4/§8: an index-level fingerprint mismatch is Config and must log the exact
        // expected/actual hex pair (this plan gate runs BEFORE any entry header is read, so
        // the entry-level hex warns in `classify_entry_failure` never cover it).
        if *reason == SkipReason::Config {
            warn!(
                entry = %record.name,
                expected = %format!("{:032x}", request.fingerprint),
                actual = %format!("{:032x}", record.fingerprint),
                "persist: restore index fingerprint disagrees with the run fingerprint"
            );
        }
        note_skip(&mut skipped, &record.name, *reason);
    }

    let mut restored = 0usize;
    let mut tokens = 0u64;
    let mut bytes = 0u64;
    // Entries whose reply a rank never delivered inside its budget may still answer late;
    // hash-matched waits discard those, and the final drain absorbs whatever remains.
    let mut stale_pending = vec![0usize; worker_done_rxs.len()];

    for item in &plan.items {
        let name = item.record.name.as_str();
        let Some(terminal_hash) = parse_entry_name(name) else {
            note_skip(&mut skipped, name, SkipReason::Corrupt);
            continue;
        };
        let chain: Option<&ChainRecord> = if item.container == Container::L1 {
            match chains.as_ref().and_then(|table| table.get(&terminal_hash)) {
                Some(record) => Some(record),
                None => {
                    if chains.is_none() && !chains_warned {
                        warn!(
                            "persist: chains.bin missing or ignored; every L1 entry skipped as Missing"
                        );
                        chains_warned = true;
                    }
                    note_skip(&mut skipped, name, SkipReason::Missing);
                    continue;
                }
            }
        } else {
            None
        };

        let entry_t0 = Instant::now();
        // Rank-0 full read gates the reservation (kv has no header-only API; v1 accepts the
        // extra read and discards the payload — declared in the task 10 report).
        let rank0_path = request.dir.join(entry_file_name(terminal_hash, 0));
        let Ok((header, _payload, _crc)) = read_entry(&rank0_path, 0, world) else {
            let reason = classify_entry_failure(&rank0_path, world, request.fingerprint);
            note_skip(&mut skipped, name, reason);
            continue;
        };
        if header.fingerprint != request.fingerprint {
            warn!(
                entry = %name,
                expected = %format!("{:032x}", request.fingerprint),
                actual = %format!("{:032x}", header.fingerprint),
                "persist: restore entry fingerprint mismatch"
            );
            note_skip(&mut skipped, name, SkipReason::Config);
            continue;
        }
        if header.tier != item.record.tier
            || header.block_size != request.block_size
            || header.token_count != item.record.token_count
        {
            note_skip(&mut skipped, name, SkipReason::Corrupt);
            continue;
        }
        let has_gdn = header.state_slot_count > 0;
        if let Some(chain) = chain
            && (usize::try_from(header.block_count)
                .map(|n| n != chain.keys.len())
                .unwrap_or(true)
                || usize::try_from(header.state_slot_count)
                    .map(|n| n != chain.checkpoints.len())
                    .unwrap_or(true))
        {
            // keys/checkpoint catalog only from the chains table: a header that disagrees with
            // it is a torn committed set, never a license to derive keys from the name.
            note_skip(&mut skipped, name, SkipReason::Corrupt);
            continue;
        }

        let mut job_entry = PersistEntryRestore {
            terminal_hash,
            tier: item.record.tier,
            blocks: Vec::new(),
            gdn_gpu_slots: Vec::new(),
            l2_slot: None,
            has_gdn,
            gdn_capped: false,
        };
        match item.record.tier {
            Tier::L1 => {
                let Ok(block_count) = usize::try_from(header.block_count) else {
                    note_skip(&mut skipped, name, SkipReason::Corrupt);
                    continue;
                };
                if block_count > scheduler.kv_pool.free_blocks() {
                    note_skip(&mut skipped, name, SkipReason::Budget);
                    continue;
                }
                match scheduler.kv_pool.persist_reserve_blocks(block_count) {
                    Ok(blocks) => job_entry.blocks = blocks,
                    Err(err) => {
                        debug!(entry = %name, error = %err, "persist: restore block reservation failed");
                        note_skip(&mut skipped, name, SkipReason::Budget);
                        continue;
                    }
                }
                let checkpoint_count = chain.map_or(0, |chain| chain.checkpoints.len());
                if checkpoint_count > 0 {
                    let Some(hybrid) = scheduler.hybrid_cache.as_mut() else {
                        release_reservations(scheduler, &job_entry);
                        note_skip(&mut skipped, name, SkipReason::Budget);
                        continue;
                    };
                    let mut starved = false;
                    for _ in 0..checkpoint_count {
                        match hybrid.alloc_checkpoint_slot() {
                            Some(slot) => job_entry.gdn_gpu_slots.push(slot),
                            None => {
                                starved = true;
                                break;
                            }
                        }
                    }
                    if starved {
                        release_reservations(scheduler, &job_entry);
                        note_skip(&mut skipped, name, SkipReason::Budget);
                        continue;
                    }
                }
            }
            Tier::L2 => {
                let gdn_capped = gdn_gate.denies_gdn(has_gdn, name);
                job_entry.gdn_capped = gdn_capped;
                let extra = if has_gdn && !gdn_capped {
                    usize::try_from(header.state_bytes_per_slot).unwrap_or(usize::MAX)
                } else {
                    0
                };
                match scheduler
                    .kv_pool
                    .hicache_mut()
                    .and_then(|l2| l2.reserve_slot_for_restore(extra))
                {
                    Some(slot) => job_entry.l2_slot = Some(slot),
                    None => {
                        note_skip(&mut skipped, name, SkipReason::Budget);
                        continue;
                    }
                }
            }
        }

        let job = Arc::new(PersistRestoreJob {
            dir: request.dir.clone(),
            fingerprint: request.fingerprint,
            world_size: world,
            kv_bytes_per_block: header.kv_bytes_per_block,
            state_bytes_per_slot: header.state_bytes_per_slot,
            per_entry_limit: request.per_entry_limit,
            entry: job_entry.clone(),
        });
        for tx in worker_txs {
            if tx
                .send(WorkerCmd::PersistRestore(Arc::clone(&job)))
                .is_err()
            {
                release_reservations(scheduler, &job_entry);
                bail!("rank worker channel closed during PersistRestore");
            }
        }

        let mut entry_ok = true;
        let mut entry_reason = SkipReason::Missing;
        let mut entry_bytes = 0u64;
        // A rank that never answered inside its budget may still be H2D-writing this entry.
        let mut entry_worker_timeout = false;
        for (rank, rx) in worker_done_rxs.iter().enumerate() {
            loop {
                let remaining = request.deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    release_reservations(scheduler, &job_entry);
                    // Same contract as the save side: restore runs once at startup and a bail
                    // means the engine gives up on the archive, so late replies have no next
                    // round to be consumed in — the remaining rxs are deliberately NOT drained.
                    bail!(
                        "persist restoreall exceeded its deadline after {}s waiting for rank {rank}",
                        t0.elapsed().as_secs()
                    );
                }
                let budget = (request.per_entry_limit + WORKER_REPLY_SLACK).min(remaining);
                match rx.recv_timeout(budget) {
                    Ok(Ok(WorkerResult::PersistRestored {
                        done,
                        skipped: rank_skips,
                    })) => {
                        if let Some((_, written)) =
                            done.into_iter().find(|(hash, _)| *hash == terminal_hash)
                        {
                            entry_bytes = entry_bytes.saturating_add(written);
                            break;
                        }
                        if let Some((_, reason)) = rank_skips
                            .into_iter()
                            .find(|(hash, _)| *hash == terminal_hash)
                        {
                            entry_ok = false;
                            entry_reason = reason;
                            break;
                        }
                        warn!(entry = %name, rank, "persist: restore discarded stale worker reply");
                        continue;
                    }
                    Ok(Ok(_)) => {
                        release_reservations(scheduler, &job_entry);
                        bail!(
                            "unexpected WorkerResult variant from rank {rank} during PersistRestore"
                        );
                    }
                    Ok(Err(err)) => {
                        error!(rank, error = %err, "persist: restore rank failed this entry");
                        entry_ok = false;
                        entry_reason = SkipReason::Missing;
                        break;
                    }
                    Err(std_mpsc::RecvTimeoutError::Timeout) => {
                        if Instant::now() >= request.deadline {
                            release_reservations(scheduler, &job_entry);
                            // No-drain contract, see above.
                            bail!(
                                "persist restoreall exceeded its deadline after {}s waiting for rank {rank}",
                                t0.elapsed().as_secs()
                            );
                        }
                        warn!(entry = %name, rank, "persist: restore entry timed out waiting for rank");
                        entry_ok = false;
                        entry_reason = SkipReason::Timeout;
                        entry_worker_timeout = true;
                        stale_pending[rank] += 1;
                        break;
                    }
                    Err(std_mpsc::RecvTimeoutError::Disconnected) => {
                        release_reservations(scheduler, &job_entry);
                        bail!("rank {rank} worker channel closed during PersistRestore");
                    }
                }
            }
        }
        if !entry_ok {
            if entry_worker_timeout {
                // Late-release contract: hold the reservation until the driver returns
                // (after the closing drain, or on the bail path) — see the wrapper.
                late_releases.push(job_entry.clone());
            } else {
                release_reservations(scheduler, &job_entry);
            }
            note_skip(&mut skipped, name, entry_reason);
            continue;
        }
        if entry_t0.elapsed() > request.per_entry_limit {
            // Coordinator-side half of the double insurance (adjudication 8).
            release_reservations(scheduler, &job_entry);
            note_skip(&mut skipped, name, SkipReason::Timeout);
            continue;
        }

        match item.record.tier {
            Tier::L1 => {
                // L1 items without a chain record were already skipped as `Missing` above.
                let Some(chain) = chain else {
                    release_reservations(scheduler, &job_entry);
                    note_skip(&mut skipped, name, SkipReason::Missing);
                    continue;
                };
                if !blocks_are_clean_reservation(&job_entry.blocks, header.block_count) {
                    release_reservations(scheduler, &job_entry);
                    note_skip(&mut skipped, name, SkipReason::Corrupt);
                    continue;
                }
                if !chain.keys.is_empty()
                    && let Err(err) = scheduler
                        .kv_pool
                        .persist_adopt_l1(&chain.keys, &job_entry.blocks)
                {
                    warn!(entry = %name, error = %err, "persist: restore adopt failed");
                    release_reservations(scheduler, &job_entry);
                    note_skip(&mut skipped, name, SkipReason::Missing);
                    continue;
                }
                // From here on the adopted blocks belong to the radix tree: `persist_adopt_l1`
                // consumed the reservation, so nothing below may release them again.
                let Some(hybrid) = scheduler.hybrid_cache.as_mut() else {
                    continue; // checkpoints were gated to Budget earlier
                };
                for (checkpoint, &slot) in chain.checkpoints.iter().zip(&job_entry.gdn_gpu_slots) {
                    match hybrid.restore_checkpoint(checkpoint, slot) {
                        Ok(()) => {
                            if !scheduler.kv_pool.attach_state_anchor(checkpoint.block_hash) {
                                // Checkpoint-only entries may legitimately have no radix node.
                                debug!(
                                    entry = %name,
                                    hash = checkpoint.block_hash,
                                    "persist: restored checkpoint has no radix node to anchor"
                                );
                            }
                        }
                        Err(err) => {
                            warn!(entry = %name, hash = checkpoint.block_hash, error = %err,
                                "persist: restore checkpoint registration failed (slot returned)");
                            hybrid.release_checkpoint_slot(slot);
                        }
                    }
                }
            }
            Tier::L2 => {
                let slot = job_entry.l2_slot.unwrap_or(usize::MAX);
                if let Some(l2) = scheduler.kv_pool.hicache_mut() {
                    // Replay the persisted heat byte + DCP shard onto the entry (index v2) so a
                    // restored hot entry keeps ranking hot in `hot_entries`/`radix_digest`.
                    // A cap-gated entry registers KV-only: no host GDN buffer was filled for
                    // it, so metadata and the engine's buffer pool stay in lockstep (P3).
                    l2.register_restored(
                        terminal_hash,
                        slot,
                        has_gdn && !job_entry.gdn_capped,
                        item.record.last_tick,
                        item.record.freq_estimate,
                        item.record.dcp_shard,
                    );
                }
            }
        }
        restored += 1;
        tokens = tokens.saturating_add(item.record.token_count);
        bytes = bytes.saturating_add(entry_bytes);
        info!(
            "persist: restored {name} tokens={} bytes={entry_bytes} container={} ms={}",
            item.record.token_count,
            container_label(item.container),
            entry_t0.elapsed().as_millis()
        );
    }

    // Absorb late replies from ranks that were skipped on a timed-out entry so no stale
    // `PersistRestored` ever reaches the next coordinator consumer.
    for (rank, rx) in worker_done_rxs.iter().enumerate() {
        for _ in 0..stale_pending[rank] {
            match rx.recv_timeout(request.per_entry_limit + WORKER_REPLY_SLACK) {
                Ok(reply) => {
                    drop(reply);
                    debug!("persist: restore absorbed late reply after a per-entry timeout");
                }
                Err(_) => break,
            }
        }
    }

    // Spec §7: the adaptive-spec counters are the one cross-restart drift source; a missing
    // sidecar keeps defaults, a corrupt one is a non-fatal warn (spec §8).
    match read_adaptive(&request.dir) {
        Ok(Some(counters)) => {
            scheduler.restore_adaptive(&counters);
            info!("persist: restore applied adaptive spec counters");
        }
        Ok(None) => info!("persist: restore adaptive.bin missing; keeping default spec pricing"),
        Err(err) => warn!(
            error = %err,
            "persist: restore adaptive.bin unreadable; keeping default spec pricing"
        ),
    }

    Ok(finish_report(
        &request.dir,
        records.len(),
        restored,
        tokens,
        bytes,
        gdn_gate.downgraded(),
        skipped,
        t0,
    ))
}
