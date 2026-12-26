// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Prefix-cache persist SAVEALL: coordinator-side save orchestration, the
// per-rank entry-file writer driven by the existing D2H evict routines through one reusable
// pinned staging buffer, and the `adaptive.bin` spec-pricing sidecar (spec §5 + §7).
//
// Ordering contract (spec §5 + §3): entry files → `chains.bin` (rank 0) → `adaptive.bin`
// (rank 0) → `index.bin` LAST.
// A single failing entry skips only that entry; only budget skips and per-entry failures keep
// the overall save `Ok`, while a stuck worker trips the deadline into an `Err`.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc as std_mpsc;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use onecat_kv::persist::format::{
    EntryStreamWriter, cleanup_tmp, ensure_dir, entry_file_name, entry_name,
};
use onecat_kv::persist::index::{IndexRecord, write_index};
use onecat_kv::persist::plan::{EntryManifest, SkipReason};
use onecat_kv::persist::{EntryHeader, FORMAT_VERSION, STAGING_BYTES_PER_RANK, Tier};
use onecat_models::ModelRunner;
use onecat_ops::{Event, HostMutPtr, OnecatStream, PinnedBuf, Session, Stream};
use tracing::{error, info, warn};

pub use crate::scheduler::{AdaptiveCounters, AdaptivePrice, AdaptiveShape, PersistSnapshot};

use super::host_kv_slab::RankHiCacheHost;
use super::types::{WorkerCmd, WorkerResult};

#[path = "persist_adaptive.rs"]
mod persist_adaptive;
pub use persist_adaptive::{read_adaptive, write_adaptive};

#[path = "persist_chains.rs"]
mod persist_chains;
pub use persist_chains::{ChainRecord, chain_records, read_chains, write_chains};

/// Persisted-entry header (97) + payload CRC trailer (8) overhead per rank file.
const ENTRY_FILE_SLACK_BYTES: u64 = 105;
/// Minimum free disk that must remain on the persist filesystem besides the save itself.
pub const MIN_FREE_DISK_BYTES: u64 = 64 * 1024 * 1024;
/// Minimum host `MemAvailable` required before dispatching D2H staging saves (one
/// `STAGING_BYTES_PER_RANK` buffer per rank plus headroom for the page cache).
pub const MIN_FREE_RAM_BYTES: u64 = 2 * STAGING_BYTES_PER_RANK as u64;

/// JSON-compatible save report returned by `OnecatEngine::persist_save_all()`.
#[derive(Debug, Clone, Default)]
pub struct PersistSaveReport {
    pub entries: usize,
    pub tokens: u64,
    pub bytes: u64,
    pub ms: u128,
    pub skipped: Vec<(String, SkipReason)>,
}

/// Injectable free-space oracle so budget-skip behavior is unit-testable without filling a disk.
/// `None` means "not measurable" and is treated as unlimited (a probe never SKIPS on its own
/// measurement failure).
pub trait SpaceProbe: Send + Sync {
    fn free_disk_bytes(&self, dir: &Path) -> Option<u64>;
    fn free_ram_bytes(&self) -> Option<u64>;
}

/// Production probe: `statvfs(2)` free space + upstream container-aware host-RAM probe.
pub struct SystemSpaceProbe;

impl SpaceProbe for SystemSpaceProbe {
    fn free_disk_bytes(&self, dir: &Path) -> Option<u64> {
        // `statvfs(2)` unprivileged free space (`f_bavail * f_frsize`) via the ops OS-glue layer;
        // `std::fs` has no stable free-space API.
        onecat_ops::available_disk_bytes(dir)
    }

    fn free_ram_bytes(&self) -> Option<u64> {
        // Upstream `min(MemAvailable, cgroup_avail)` probe (onecat-ops owns the OS glue;
        // the v2.1.0 port replaced this module's private `/proc/meminfo` parser with it).
        onecat_ops::host::available_host_ram_bytes()
    }
}

// ---------------------------------------------------------------------------
// Coordinator -> worker job types.
// ---------------------------------------------------------------------------

/// Engine-side immutable part of one SAVEALL, built by `persist_save_all()` before the drain.
pub(crate) struct PersistSaveRequest {
    pub(crate) dir: PathBuf,
    pub(crate) fingerprint: u128,
    pub(crate) block_size: u32,
    pub(crate) deadline: Instant,
}

#[derive(Debug, Clone)]
pub(super) struct PersistEntryJob {
    pub(super) terminal_hash: u64,
    pub(super) tier: Tier,
    pub(super) token_count: u64,
    pub(super) last_tick: u64,
    /// L1 physical block ids (L1 tier payload KV segment, in path order).
    pub(super) blocks: Vec<i32>,
    /// L2 host slot ids (L2 tier payload KV segment, memcpy from the host slab, zero DMA).
    pub(super) l2_slots: Vec<usize>,
    /// GPU GDN checkpoint slots backing this entry's mounted checkpoints (L1 tier).
    pub(super) gdn_gpu_slots: Vec<i32>,
    /// L2 slots whose host GDN buffer backs this entry's mounted checkpoints (L2 tier).
    pub(super) gdn_l2_slots: Vec<usize>,
    /// L2 entry heat byte forwarded verbatim into `index.bin` (0 for L1 entries).
    pub(super) freq_estimate: u8,
    /// Owning DCP shard forwarded verbatim into `index.bin` (0 for L1 entries).
    pub(super) dcp_shard: u8,
}

#[derive(Debug, Clone)]
pub(super) struct PersistSaveJob {
    pub(super) dir: PathBuf,
    pub(super) fingerprint: u128,
    pub(super) world_size: u32,
    pub(super) block_size: u32,
    pub(super) kv_bytes_per_block: u64,
    pub(super) state_bytes_per_slot: u64,
    pub(super) entries: Vec<PersistEntryJob>,
    /// Rank-agnostic chain sidecar rows (spec §3 `chains.bin`), one per manifest entry.
    pub(super) chains: Vec<ChainRecord>,
    pub(super) adaptive: AdaptiveCounters,
}

fn entry_payload_bytes(entry: &PersistEntryJob, job: &PersistSaveJob) -> Result<u64> {
    let blocks = (entry.blocks.len() + entry.l2_slots.len()) as u64;
    let slots = (entry.gdn_gpu_slots.len() + entry.gdn_l2_slots.len()) as u64;
    let kv = job
        .kv_bytes_per_block
        .checked_mul(blocks)
        .ok_or_else(|| anyhow!("persist entry KV size overflow"))?;
    let state = job
        .state_bytes_per_slot
        .checked_mul(slots)
        .ok_or_else(|| anyhow!("persist entry state size overflow"))?;
    kv.checked_add(state)
        .ok_or_else(|| anyhow!("persist entry payload size overflow"))
}

// ---------------------------------------------------------------------------
// Budget probe gating + job construction.
// ---------------------------------------------------------------------------

/// Number of entry files one manifest entry needs, one `SLACK` overhead charge per file.
fn entry_disk_need(entry: &PersistEntryJob, job: &PersistSaveJob) -> Result<u64> {
    let payload = entry_payload_bytes(entry, job)?;
    let per_rank = payload
        .checked_add(ENTRY_FILE_SLACK_BYTES)
        .ok_or_else(|| anyhow!("persist entry file size overflow"))?;
    per_rank
        .checked_mul(u64::from(job.world_size))
        .ok_or_else(|| anyhow!("persist entry world size overflow"))
}

/// Maps one manifest entry into a worker job, resolving checkpoint states to byte sources.
fn entry_job(
    entry: &EntryManifest,
    snapshot: &PersistSnapshot,
) -> std::result::Result<PersistEntryJob, SkipReason> {
    let (blocks, l2_slots) = match entry.tier {
        Tier::L1 => (entry.l1_blocks.clone(), Vec::new()),
        Tier::L2 => (Vec::new(), entry.l2_slot_ids.clone()),
    };
    let mut gdn_gpu_slots = Vec::new();
    let mut gdn_l2_slots = Vec::new();
    if !entry.checkpoints.is_empty() {
        if snapshot.state_bytes_per_slot == 0 {
            // Hybrid checkpoints exist but this runner advertises no host state plane.
            return Err(SkipReason::Missing);
        }
        match entry.tier {
            Tier::L1 => {
                for checkpoint in &entry.checkpoints {
                    let slot = snapshot
                        .gdn_slots
                        .get(&checkpoint.block_hash)
                        .copied()
                        .ok_or(SkipReason::Missing)?;
                    gdn_gpu_slots.push(slot);
                }
            }
            Tier::L2 => {
                let slot = *entry.l2_slot_ids.first().ok_or(SkipReason::Missing)?;
                for _ in &entry.checkpoints {
                    gdn_l2_slots.push(slot);
                }
            }
        }
    }
    Ok(PersistEntryJob {
        terminal_hash: entry.terminal_hash,
        tier: entry.tier,
        token_count: entry.token_count,
        last_tick: entry.last_tick,
        blocks,
        l2_slots,
        gdn_gpu_slots,
        gdn_l2_slots,
        freq_estimate: entry.freq_estimate,
        dcp_shard: entry.dcp_shard,
    })
}

fn plan_save_entries(
    snapshot: &PersistSnapshot,
    request: &PersistSaveRequest,
    world_size: u32,
    probe: &dyn SpaceProbe,
) -> (PersistSaveJob, Vec<(String, SkipReason)>) {
    let mut job = PersistSaveJob {
        dir: request.dir.clone(),
        fingerprint: request.fingerprint,
        world_size,
        block_size: request.block_size,
        kv_bytes_per_block: snapshot.kv_bytes_per_block,
        state_bytes_per_slot: snapshot.state_bytes_per_slot,
        entries: Vec::new(),
        chains: chain_records(&snapshot.manifest.entries),
        adaptive: snapshot.adaptive.clone(),
    };
    let free_disk = probe.free_disk_bytes(&request.dir);
    let free_ram = probe.free_ram_bytes();
    // A RAM shortfall caps the whole save: staging cannot be allocated for ANY entry.
    let ram_ok = free_ram.is_none_or(|ram| ram >= MIN_FREE_RAM_BYTES);
    let mut skipped = Vec::new();
    let mut reserved_disk = 0u64;
    for entry in &snapshot.manifest.entries {
        let name = entry_name(entry.terminal_hash);
        let mapped = match entry_job(entry, snapshot) {
            Ok(mapped) => mapped,
            Err(reason) => {
                skipped.push((name, reason));
                continue;
            }
        };
        if !ram_ok {
            skipped.push((name, SkipReason::Budget));
            continue;
        }
        let need = match entry_disk_need(&mapped, &job) {
            Ok(need) => need,
            Err(err) => {
                error!(entry = %name, error = %err, "persist: saveall entry size computation failed");
                skipped.push((name, SkipReason::Missing));
                continue;
            }
        };
        let fits = free_disk.is_none_or(|free| {
            free.saturating_sub(reserved_disk) >= MIN_FREE_DISK_BYTES.saturating_add(need)
        });
        if !fits {
            skipped.push((name, SkipReason::Budget));
            continue;
        }
        reserved_disk = reserved_disk.saturating_add(need);
        job.entries.push(mapped);
    }
    (job, skipped)
}

// ---------------------------------------------------------------------------
// Per-rank save body (real GPU worker and fake tests share this exact code path).
// ---------------------------------------------------------------------------

/// Host byte source for one rank's persist payload segments. `emit` receives each payload
/// chunk in segment order (L1 blocks → L2 blocks → L1 states → L2 states) and appends it
/// straight to the tmp file, so no implementation may buffer its full payload: the save
/// path's peak RAM must stay independent of the entry size.
pub(super) trait RankPersistSource {
    /// Serialized bytes of the listed L1 blocks, in order (D2H via the pinned staging buffer).
    fn read_l1_blocks(
        &mut self,
        blocks: &[i32],
        emit: &mut dyn FnMut(&[u8]) -> Result<()>,
    ) -> Result<()>;
    /// Serialized GDN checkpoint slot bytes for GPU-resident checkpoints.
    fn read_l1_states(
        &mut self,
        slots: &[i32],
        emit: &mut dyn FnMut(&[u8]) -> Result<()>,
    ) -> Result<()>;
    /// Serialized KV bytes of the listed L2 host slots, one chunk per slot (slab view).
    fn read_l2_blocks(
        &mut self,
        slot_ids: &[usize],
        emit: &mut dyn FnMut(&[u8]) -> Result<()>,
    ) -> Result<()>;
    /// Host GDN snapshot bytes of the listed L2 slots, one chunk per slot (buffer view).
    fn read_l2_states(
        &mut self,
        slot_ids: &[usize],
        emit: &mut dyn FnMut(&[u8]) -> Result<()>,
    ) -> Result<()>;
}

fn write_rank_entry(
    job: &PersistSaveJob,
    rank: u32,
    entry: &PersistEntryJob,
    src: &mut dyn RankPersistSource,
) -> std::result::Result<u64, SkipReason> {
    let mut build = || -> Result<u64> {
        let payload_bytes = entry_payload_bytes(entry, job)?;
        let block_count = (entry.blocks.len() + entry.l2_slots.len()) as u64;
        let state_slot_count = (entry.gdn_gpu_slots.len() + entry.gdn_l2_slots.len()) as u64;
        let header = EntryHeader {
            version: FORMAT_VERSION,
            rank,
            world_size: job.world_size,
            block_size: job.block_size,
            tier: entry.tier,
            kv_bytes_per_block: job.kv_bytes_per_block,
            state_bytes_per_slot: job.state_bytes_per_slot,
            fingerprint: job.fingerprint,
            token_count: entry.token_count,
            block_count,
            state_slot_count,
            payload_bytes,
        };
        // Streaming commit: chunks append straight to `<name>.tmp` (incremental FNV in
        // the writer), so nothing here ever holds more than one chunk.
        let mut writer = EntryStreamWriter::begin(
            &job.dir.join(entry_file_name(entry.terminal_hash, rank)),
            &header,
        )?;
        let mut emitted = 0u64;
        {
            let mut emit = |chunk: &[u8]| -> Result<()> {
                writer.write_payload(chunk)?;
                emitted = emitted.saturating_add(chunk.len() as u64);
                Ok(())
            };
            src.read_l1_blocks(&entry.blocks, &mut emit)?;
            src.read_l2_blocks(&entry.l2_slots, &mut emit)?;
            src.read_l1_states(&entry.gdn_gpu_slots, &mut emit)?;
            src.read_l2_states(&entry.gdn_l2_slots, &mut emit)?;
        }
        if emitted != payload_bytes {
            bail!(
                "persist entry {} produced {} bytes, expected {payload_bytes}",
                entry_name(entry.terminal_hash),
                emitted
            );
        }
        writer.finish()
    };
    build().map_err(|err| {
        warn!(
            entry = %entry_name(entry.terminal_hash),
            rank,
            error = %err,
            "persist: saveall entry write failed"
        );
        SkipReason::Missing
    })
}

/// Per-rank SAVEALL outcome: `(terminal_hash, file_bytes)` written + `(hash, reason)` skipped.
pub(super) type RankSaveOutcome = (Vec<(u64, u64)>, Vec<(u64, SkipReason)>);

/// One rank's SAVEALL body: write every entry file, then (rank 0) `adaptive.bin`.
/// A per-entry failure skips only that entry.
pub(super) fn run_rank_save(
    job: &PersistSaveJob,
    rank: u32,
    src: &mut dyn RankPersistSource,
) -> Result<RankSaveOutcome> {
    let mut written = Vec::new();
    let mut skipped = Vec::new();
    for entry in &job.entries {
        match write_rank_entry(job, rank, entry, src) {
            Ok(bytes) => written.push((entry.terminal_hash, bytes)),
            Err(reason) => skipped.push((entry.terminal_hash, reason)),
        }
    }
    if rank == 0 {
        // Spec §3 ordering iron law: entry files → chains.bin → adaptive.bin → index.bin last.
        write_chains(&job.dir, job.fingerprint, &job.chains)
            .context("rank 0 failed to write chains.bin")?;
        write_adaptive(&job.dir, &job.adaptive).context("rank 0 failed to write adaptive.bin")?;
    }
    Ok((written, skipped))
}

// ---------------------------------------------------------------------------
// Real rank source: existing D2H evict routines through one reusable pinned staging buffer.
// ---------------------------------------------------------------------------

/// GPU/hybrid rank source: L1 blocks + GPU GDN slots DMA through a single circular
/// `STAGING_BYTES_PER_RANK` pinned buffer; L2 bytes memcpy straight out of the host slab.
pub(super) struct GpuRankPersistSource<'a> {
    runner: &'a dyn ModelRunner,
    host: Option<&'a RankHiCacheHost>,
    staging: PinnedBuf<u8>,
    dma: Stream,
    done: Event,
    kv_bytes_per_block: usize,
    state_bytes_per_slot: usize,
}

impl<'a> GpuRankPersistSource<'a> {
    pub(super) fn new(
        sess: &Session,
        runner: &'a dyn ModelRunner,
        host: Option<&'a RankHiCacheHost>,
        kv_bytes_per_block: usize,
        state_bytes_per_slot: usize,
    ) -> Result<Self> {
        let runner_kv = runner.kv_host_bytes_per_block();
        if runner_kv != kv_bytes_per_block {
            bail!(
                "runner advertises {runner_kv} host KV bytes per block, save job expects {kv_bytes_per_block}"
            );
        }
        let runner_gdn = runner.gdn_host_bytes_per_slot();
        if runner_gdn != state_bytes_per_slot {
            bail!(
                "runner advertises {runner_gdn} host GDN bytes per slot, save job expects {state_bytes_per_slot}"
            );
        }
        Ok(Self {
            runner,
            host,
            staging: PinnedBuf::zeroed(STAGING_BYTES_PER_RANK)?,
            dma: Stream::new(sess, false)?,
            done: Event::new(sess, false)?,
            kv_bytes_per_block,
            state_bytes_per_slot,
        })
    }

    fn flush(&mut self, used: usize, emit: &mut dyn FnMut(&[u8]) -> Result<()>) -> Result<()> {
        if used == 0 {
            return Ok(());
        }
        self.dma.sync()?;
        emit(&self.staging.as_slice()[..used])
    }

    fn unit_guard(unit: usize, units: usize, what: &str) -> Result<()> {
        if units == 0 {
            return Ok(());
        }
        if unit == 0 {
            bail!("runner advertises 0 host bytes per {what} but the save job needs {units}");
        }
        if unit > STAGING_BYTES_PER_RANK {
            bail!(
                "single {what} ({unit} bytes) exceeds the {} byte persist staging buffer",
                STAGING_BYTES_PER_RANK
            );
        }
        Ok(())
    }

    fn pump<F>(
        &mut self,
        units: usize,
        unit: usize,
        emit: &mut dyn FnMut(&[u8]) -> Result<()>,
        mut issue: F,
    ) -> Result<()>
    where
        F: FnMut(HostMutPtr, OnecatStream, &Event) -> Result<usize>,
    {
        let mut used = 0usize;
        for index in 0..units {
            if used + unit > STAGING_BYTES_PER_RANK {
                self.flush(used, emit)?;
                used = 0;
            }
            let dst = self.staging.as_host_mut_ptr().byte_add(used);
            let written = issue(dst, self.dma.raw(), &self.done)
                .with_context(|| format!("D2H unit {index} failed"))?;
            if written != unit {
                bail!("D2H unit {index} wrote {written} bytes, expected {unit}");
            }
            used += unit;
        }
        self.flush(used, emit)
    }
}

impl RankPersistSource for GpuRankPersistSource<'_> {
    fn read_l1_blocks(
        &mut self,
        blocks: &[i32],
        emit: &mut dyn FnMut(&[u8]) -> Result<()>,
    ) -> Result<()> {
        Self::unit_guard(self.kv_bytes_per_block, blocks.len(), "KV block")?;
        let runner = self.runner;
        let mut offset = 0usize;
        self.pump(
            blocks.len(),
            self.kv_bytes_per_block,
            emit,
            |dst, stream, ev| {
                let block = blocks[offset];
                offset += 1;
                runner.evict_kv_block_to_host_async(block as usize, dst, stream, ev)
            },
        )
    }

    fn read_l1_states(
        &mut self,
        slots: &[i32],
        emit: &mut dyn FnMut(&[u8]) -> Result<()>,
    ) -> Result<()> {
        Self::unit_guard(self.state_bytes_per_slot, slots.len(), "GDN slot")?;
        let runner = self.runner;
        let mut offset = 0usize;
        self.pump(
            slots.len(),
            self.state_bytes_per_slot,
            emit,
            |dst, stream, ev| {
                let slot = slots[offset];
                offset += 1;
                runner.evict_gdn_slot_to_host_async(slot as usize, dst, stream, ev)
            },
        )
    }

    fn read_l2_blocks(
        &mut self,
        slot_ids: &[usize],
        emit: &mut dyn FnMut(&[u8]) -> Result<()>,
    ) -> Result<()> {
        let host = self.host.ok_or_else(|| {
            anyhow!(
                "save job contains L2 entries but this rank never allocated a host HiCache slab"
            )
        })?;
        for &slot in slot_ids {
            emit(host.persist_l2_kv_view(slot)?)?;
        }
        Ok(())
    }

    fn read_l2_states(
        &mut self,
        slot_ids: &[usize],
        emit: &mut dyn FnMut(&[u8]) -> Result<()>,
    ) -> Result<()> {
        let host = self.host.ok_or_else(|| {
            anyhow!("save job contains L2 GDN states but this rank never allocated a host slab")
        })?;
        for &slot in slot_ids {
            emit(host.persist_l2_gdn_view(slot)?)?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Coordinator-side SAVEALL driver.
// ---------------------------------------------------------------------------

fn commit_index(
    dir: &Path,
    job: &PersistSaveJob,
    ok_hashes: &HashSet<u64>,
    bytes_by_hash: &HashMap<u64, u64>,
) -> Result<()> {
    let mut records = Vec::new();
    for entry in &job.entries {
        if !ok_hashes.contains(&entry.terminal_hash) {
            continue;
        }
        records.push(IndexRecord {
            name: entry_name(entry.terminal_hash),
            token_count: entry.token_count,
            bytes: bytes_by_hash
                .get(&entry.terminal_hash)
                .copied()
                .unwrap_or(0),
            last_tick: entry.last_tick,
            tier: entry.tier,
            fingerprint: job.fingerprint,
            freq_estimate: entry.freq_estimate,
            dcp_shard: entry.dcp_shard,
        });
    }
    write_index(dir, &records)
}

/// Full SAVEALL driver: budget-gate the manifest, dispatch `WorkerCmd::PersistSave` to every
/// rank, merge per-rank outcomes, then write `index.bin` LAST (spec §5 ordering iron law).
pub(super) fn save_all_from_snapshot(
    snapshot: &PersistSnapshot,
    request: &PersistSaveRequest,
    worker_txs: &[std_mpsc::Sender<WorkerCmd>],
    worker_done_rxs: &[std_mpsc::Receiver<Result<WorkerResult>>],
    probe: &dyn SpaceProbe,
) -> Result<PersistSaveReport> {
    info!("persist: saveall begin");
    let t0 = Instant::now();
    let world_size = worker_txs.len().max(worker_done_rxs.len());
    if world_size == 0 {
        bail!("persist saveall requires at least one rank worker");
    }
    ensure_dir(&request.dir)?;
    cleanup_tmp(&request.dir)?;
    let (job, mut skipped) = plan_save_entries(snapshot, request, world_size as u32, probe);
    for (name, reason) in &skipped {
        warn!(entry = %name, reason = ?reason, "persist: saveall skipped entry");
    }
    let manifest_entries = snapshot.manifest.entries.len();
    if job.entries.is_empty() && !snapshot.manifest.entries.is_empty() {
        // Everything was gated (budget / unmappable state): keep the previous snapshot intact
        // and commit nothing — old index and old entry files stay byte-identical.
        return Ok(finish_report(0, 0, 0, manifest_entries, t0, skipped));
    }
    let job = Arc::new(job);
    for tx in worker_txs {
        if tx.send(WorkerCmd::PersistSave(Arc::clone(&job))).is_err() {
            bail!("rank worker channel closed during PersistSave");
        }
    }

    let mut per_rank: Vec<HashSet<u64>> = Vec::with_capacity(world_size);
    let mut bytes_by_hash: HashMap<u64, u64> = HashMap::new();
    let mut first_reason: HashMap<u64, SkipReason> = HashMap::new();
    for (rank, rx) in worker_done_rxs.iter().enumerate() {
        let remaining = request.deadline.saturating_duration_since(Instant::now());
        match rx.recv_timeout(remaining) {
            Ok(Ok(WorkerResult::PersistSaved {
                written,
                skipped: rank_skips,
            })) => {
                let mut ok = HashSet::new();
                for (hash, bytes) in written {
                    ok.insert(hash);
                    *bytes_by_hash.entry(hash).or_insert(0) += bytes;
                }
                for (hash, reason) in rank_skips {
                    first_reason.entry(hash).or_insert(reason);
                }
                per_rank.push(ok);
            }
            Ok(Ok(_)) => {
                bail!("unexpected WorkerResult variant from rank {rank} during PersistSave")
            }
            Ok(Err(err)) => {
                // Whole-rank failure (e.g. staging allocation): every dispatched entry fails.
                error!(rank, error = %err, "persist: saveall rank failed, skipping all its entries");
                per_rank.push(HashSet::new());
            }
            Err(_) => bail!(
                "persist saveall timed out after {}s waiting for rank {rank}",
                t0.elapsed().as_secs()
            ),
        }
    }

    let mut ok_hashes: Option<HashSet<u64>> = None;
    for ok in per_rank {
        ok_hashes = Some(match ok_hashes {
            Some(prev) => prev.intersection(&ok).copied().collect(),
            None => ok,
        });
    }
    let ok_hashes = ok_hashes.unwrap_or_default();

    let mut entries_written = 0usize;
    let mut tokens = 0u64;
    for entry in &job.entries {
        if ok_hashes.contains(&entry.terminal_hash) {
            entries_written += 1;
            tokens = tokens.saturating_add(entry.token_count);
        } else {
            first_reason
                .entry(entry.terminal_hash)
                .or_insert(SkipReason::Missing);
        }
    }
    let bytes: u64 = ok_hashes
        .iter()
        .filter_map(|hash| bytes_by_hash.get(hash).copied())
        .fold(0u64, u64::saturating_add);

    if entries_written > 0 || snapshot.manifest.entries.is_empty() {
        // `index.bin` is written LAST so a crash can never expose a half-written snapshot.
        commit_index(&request.dir, &job, &ok_hashes, &bytes_by_hash)?;
    } else {
        warn!("persist: saveall committed nothing; keeping the previous index.bin");
    }

    skipped.extend(
        first_reason
            .iter()
            .map(|(hash, reason)| (entry_name(*hash), *reason)),
    );
    Ok(finish_report(
        entries_written,
        tokens,
        bytes,
        manifest_entries,
        t0,
        skipped,
    ))
}

fn finish_report(
    entries: usize,
    tokens: u64,
    bytes: u64,
    manifest_entries: usize,
    t0: Instant,
    skipped: Vec<(String, SkipReason)>,
) -> PersistSaveReport {
    let ms = t0.elapsed().as_millis();
    info!(
        "persist: saveall wrote {} of {} entries, {} tokens, {} bytes in {} ms",
        entries, manifest_entries, tokens, bytes, ms
    );
    PersistSaveReport {
        entries,
        tokens,
        bytes,
        ms,
        skipped,
    }
}

/// Persist-side views into the pinned L2 slab (zero copy, zero DMA — the bytes already live
/// in host memory), so `run_rank_save` can append L2 chunks straight to the tmp file.
impl RankHiCacheHost {
    /// Host KV bytes of one L2 slot as a slab view for prefix-cache persist.
    pub(super) fn persist_l2_kv_view(&self, slot_id: usize) -> Result<&[u8]> {
        let len = self.kv_block_bytes;
        let start = slot_id
            .checked_mul(len)
            .ok_or_else(|| anyhow!("persist L2 slot {slot_id} offset overflow"))?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| anyhow!("persist L2 slot {slot_id} range overflow"))?;
        self.kv_slab
            .as_slice()
            .get(start..end)
            .ok_or_else(|| anyhow!("persist L2 slot {slot_id} exceeds the host slab"))
    }

    /// Host GDN snapshot bytes of one L2 slot as a buffer view for prefix-cache persist.
    pub(super) fn persist_l2_gdn_view(&self, slot_id: usize) -> Result<&[u8]> {
        let buf = self
            .gdn_bufs
            .get(&slot_id)
            .ok_or_else(|| anyhow!("persist L2 slot {slot_id} has no host GDN snapshot"))?;
        Ok(buf.as_slice())
    }
}

#[cfg(test)]
#[path = "persist_harness_tests.rs"]
mod persist_harness;

// Adaptive-counter save/round-trip, fingerprint-from-plan and space-probe tests (test-only
// mount; split from the old `persist_flow_tests.rs` for the LOC cap).
#[cfg(test)]
#[path = "persist_adaptive_tests.rs"]
mod adaptive_tests;

#[cfg(test)]
#[path = "persist_tests.rs"]
mod tests;

// Restore-side (RESTOREALL) orchestration tests; test-only mount, the orchestration itself
// lives in `persist_restore.rs` (persist.rs stays save-only per the task 10B file budget rule).
#[cfg(test)]
#[path = "persist_restore_fixtures_tests.rs"]
mod restore_fixtures;

#[cfg(test)]
#[path = "persist_restore_tests.rs"]
mod restore_tests;

// Adaptive application, chains degradation and the task 11 late-release guarantee tests.
#[cfg(test)]
#[path = "persist_restore_extra_tests.rs"]
mod restore_extra_tests;

// Fake RESTOREALL rank workers shared by the restore flows (test-only; split for the LOC cap).
#[cfg(test)]
#[path = "persist_restore_fakes_tests.rs"]
mod restore_fakes;

// Serve-lifecycle guarantees (task 11): sleep/wake write nothing, a disabled config stays
// silent, and the ControlCmd save -> fresh-engine restore roundtrip hits the original tokens.
#[cfg(test)]
#[path = "persist_lifecycle_tests.rs"]
mod lifecycle_tests;
