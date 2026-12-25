// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.1.0 — L2 Pinned CPU RAM HiCache (SGLang HiCache architecture, pure safe Rust).
//
// Extends L1 GPU VRAM RadixCache capacity 5x-10x into bounded host RAM (zero VRAM overhead),
// preserving both evicted KV blocks and matching hybrid GDN boundary snapshot payloads with
// exact O(1) amortized LRU eviction and clean async DMA transfer plan descriptors.

use std::collections::{HashMap, VecDeque};

/// Default L2 CPU host HiCache memory budget (4 GiB).
pub const DEFAULT_HICACHE_MAX_BYTES: usize = 4 * 1024 * 1024 * 1024;

/// Sentinel `l1_block_id` on [`HiCacheEvictOp`] indicating that KV bytes are already resident
/// in L2 and only the attached GDN snapshot slot needs D2H offload.
pub const HICACHE_SKIP_KV_EVICT_L1_BLOCK: usize = usize::MAX;

/// DMA transfer plan for offloading one evicted L1 GPU KV block (+ optional GDN snapshot) to L2.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HiCacheEvictOp {
    pub block_hash: u64,
    pub l1_block_id: usize,
    pub l2_slot_id: usize,
    pub gdn_snapshot_slot: Option<usize>,
}

/// DMA transfer plan for restoring one warm L2 CPU KV block (+ optional GDN snapshot) into L1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HiCachePrefetchOp {
    pub block_hash: u64,
    pub l2_slot_id: usize,
    pub dst_l1_block_id: usize,
    pub dst_gdn_snapshot_slot: Option<usize>,
}

/// Snapshot of [`L2HostHiCache`] residency, byte usage, and DMA hit/eviction telemetry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HiCacheMetrics {
    pub l2_blocks_stored: usize,
    pub l2_bytes_used: usize,
    pub l2_max_bytes: usize,
    pub l2_evict_writes: u64,
    pub l2_prefetch_hits: u64,
    pub l2_prefetch_misses: u64,
    pub l2_evictions: u64,
}

impl HiCacheMetrics {
    pub fn hit_rate(&self) -> f64 {
        let total = self.l2_prefetch_hits + self.l2_prefetch_misses;
        if total == 0 {
            0.0
        } else {
            self.l2_prefetch_hits as f64 / total as f64
        }
    }
}

/// Read-only two-tier prefix lookup result spanning L1 GPU RadixCache + L2 CPU HiCache.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PrefixL2Match {
    /// Contiguous prefix blocks currently resident in L1 GPU VRAM.
    pub l1_blocks: usize,
    /// Additional contiguous prefix blocks resident in L2 CPU RAM immediately following L1.
    pub l2_blocks: usize,
    /// Chained Radix block hashes for all `l1_blocks + l2_blocks` matched prefix blocks.
    pub hashes: Vec<u64>,
}

impl PrefixL2Match {
    #[inline]
    pub fn total_blocks(&self) -> usize {
        self.l1_blocks + self.l2_blocks
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.l1_blocks == 0 && self.l2_blocks == 0
    }
}

/// Metadata record for one L2-resident block, used to persist and restore L2 host cache residency.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct L2EntryRecord {
    pub block_hash: u64,
    pub slot_id: usize,
    pub last_tick: u64,
    pub hit_count: u64,
    pub has_gdn: bool,
}

#[derive(Debug, Clone)]
struct L2BlockEntry {
    slot_id: usize,
    kv_bytes: usize,
    gdn_snapshot_slot: Option<usize>,
    gdn_payload: Option<Vec<u8>>,
    restored_gdn: bool,
    restored_extra_bytes: usize,
    generation: u64,
    last_tick: u64,
    hit_count: u64,
    in_flight_pins: u32,
}

impl L2BlockEntry {
    #[inline]
    fn total_bytes(&self) -> usize {
        self.kv_bytes + self.gdn_payload.as_ref().map_or(0, Vec::len) + self.restored_extra_bytes
    }

    #[inline]
    fn has_live_gdn_slot(&self) -> bool {
        self.gdn_snapshot_slot.is_some() || self.gdn_payload.is_some()
    }

    #[inline]
    fn has_gdn(&self) -> bool {
        self.has_live_gdn_slot() || self.restored_gdn
    }
}

/// Bounded CPU host-memory L2 KV + hybrid GDN snapshot cache with O(1) generation-tracked LRU.
#[derive(Debug)]
pub struct L2HostHiCache {
    max_bytes: usize,
    bytes_per_block: usize,
    max_slots: usize,
    next_slot_id: usize,
    free_slots: VecDeque<usize>,
    entries: HashMap<u64, L2BlockEntry>,
    /// Optional CPU-side KV payload store populated when host byte copies are materialized.
    kv_payloads: HashMap<usize, Vec<u8>>,
    /// Extra bytes declared per reserved restore slot until `register_restored` accounts for them.
    restore_extra_bytes: HashMap<usize, usize>,
    /// Lazy-generation FIFO queue for exact O(1) amortized LRU eviction.
    lru_queue: VecDeque<(u64, u64)>,
    next_gen: u64,
    tick: u64,
    l2_bytes_used: usize,
    l2_evict_writes: u64,
    l2_prefetch_hits: u64,
    l2_prefetch_misses: u64,
    l2_evictions: u64,
}

impl L2HostHiCache {
    /// Creates a bounded L2 host HiCache with `max_bytes` total CPU RAM capacity and
    /// `bytes_per_block` bytes per offloaded KV block.
    pub fn new(max_bytes: usize, bytes_per_block: usize) -> Self {
        let bpb = bytes_per_block.max(1);
        let max_slots = max_bytes / bpb;
        Self {
            max_bytes,
            bytes_per_block: bpb,
            max_slots,
            next_slot_id: 0,
            free_slots: VecDeque::new(),
            entries: HashMap::new(),
            kv_payloads: HashMap::new(),
            restore_extra_bytes: HashMap::new(),
            lru_queue: VecDeque::new(),
            next_gen: 0,
            tick: 0,
            l2_bytes_used: 0,
            l2_evict_writes: 0,
            l2_prefetch_hits: 0,
            l2_prefetch_misses: 0,
            l2_evictions: 0,
        }
    }

    /// Creates an L2 host HiCache using the default 4 GiB CPU RAM budget.
    pub fn with_default_budget(bytes_per_block: usize) -> Self {
        Self::new(DEFAULT_HICACHE_MAX_BYTES, bytes_per_block)
    }

    #[inline]
    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    #[inline]
    pub fn bytes_per_block(&self) -> usize {
        self.bytes_per_block
    }

    #[inline]
    pub fn max_slots(&self) -> usize {
        self.max_slots
    }

    #[inline]
    pub fn l2_blocks_stored(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn l2_bytes_used(&self) -> usize {
        self.l2_bytes_used
    }

    #[inline]
    pub fn l2_evict_writes(&self) -> u64 {
        self.l2_evict_writes
    }

    #[inline]
    pub fn l2_prefetch_hits(&self) -> u64 {
        self.l2_prefetch_hits
    }

    #[inline]
    pub fn l2_prefetch_misses(&self) -> u64 {
        self.l2_prefetch_misses
    }

    #[inline]
    pub fn metrics(&self) -> HiCacheMetrics {
        HiCacheMetrics {
            l2_blocks_stored: self.entries.len(),
            l2_bytes_used: self.l2_bytes_used,
            l2_max_bytes: self.max_bytes,
            l2_evict_writes: self.l2_evict_writes,
            l2_prefetch_hits: self.l2_prefetch_hits,
            l2_prefetch_misses: self.l2_prefetch_misses,
            l2_evictions: self.l2_evictions,
        }
    }

    #[inline]
    pub fn contains(&self, block_hash: u64) -> bool {
        self.entries.contains_key(&block_hash)
    }

    #[inline]
    pub fn slot_of(&self, block_hash: u64) -> Option<usize> {
        self.entries.get(&block_hash).map(|e| e.slot_id)
    }

    #[inline]
    pub fn has_gdn_snapshot(&self, block_hash: u64) -> bool {
        self.entries
            .get(&block_hash)
            .is_some_and(L2BlockEntry::has_gdn)
    }

    /// Returns whether `block_hash` carries a live GDN snapshot slot or materialized payload in
    /// L2 (excluding metadata-only restored GDN entries whose host buffer is filled by the engine).
    #[inline]
    pub fn has_live_gdn_slot(&self, block_hash: u64) -> bool {
        self.entries
            .get(&block_hash)
            .is_some_and(L2BlockEntry::has_live_gdn_slot)
    }

    #[inline]
    pub fn gdn_snapshot_slot(&self, block_hash: u64) -> Option<usize> {
        self.entries
            .get(&block_hash)
            .and_then(|e| e.gdn_snapshot_slot)
    }

    #[inline]
    pub fn gdn_payload(&self, block_hash: u64) -> Option<&[u8]> {
        self.entries
            .get(&block_hash)
            .and_then(|e| e.gdn_payload.as_deref())
    }

    #[inline]
    pub fn kv_payload(&self, slot_id: usize) -> Option<&[u8]> {
        self.kv_payloads.get(&slot_id).map(Vec::as_slice)
    }

    #[inline]
    pub fn in_flight_pins(&self, block_hash: u64) -> u32 {
        self.entries
            .get(&block_hash)
            .map_or(0, |e| e.in_flight_pins)
    }

    /// Stores materialized host KV bytes for `slot_id` (CPU-side test / fallback backing).
    pub fn write_kv_payload(&mut self, slot_id: usize, payload: Vec<u8>) {
        self.kv_payloads.insert(slot_id, payload);
    }

    /// Promotes an evicted L1 KV block (and optional hybrid GDN snapshot) into L2 CPU RAM,
    /// evicting LRU L2 blocks in O(1) amortized time when `max_bytes` is reached.
    pub fn record_evict(
        &mut self,
        block_hash: u64,
        l1_block_id: usize,
        gdn_snapshot_slot: Option<usize>,
        gdn_payload: Option<Vec<u8>>,
    ) -> Option<HiCacheEvictOp> {
        let gdn_bytes = gdn_payload.as_ref().map_or(0, Vec::len);
        let needed_bytes = self.bytes_per_block.saturating_add(gdn_bytes);
        if self.max_slots == 0 || needed_bytes > self.max_bytes {
            return None;
        }

        if let Some((old_bytes, old_payload_bytes, old_restored_extra, had_gdn_slot)) =
            self.entries.get(&block_hash).map(|e| {
                (
                    e.total_bytes(),
                    e.gdn_payload.as_ref().map_or(0, Vec::len),
                    e.restored_extra_bytes,
                    e.gdn_snapshot_slot.is_some(),
                )
            })
        {
            // Content-addressed KV blocks are immutable: if this hash is already resident in L2
            // without a new GDN snapshot or payload to attach, just refresh LRU and skip
            // emitting a redundant overwrite DMA op.
            let needs_gdn_dma = gdn_snapshot_slot.is_some() && !had_gdn_slot;
            if !needs_gdn_dma && gdn_payload.is_none() {
                self.touch(block_hash);
                return None;
            }
            let mounts_payload = gdn_payload.is_some();
            let payload_bytes = if mounts_payload {
                gdn_bytes
            } else {
                old_payload_bytes
            };
            // Materializing a payload supersedes the bytes reserved at restore time for that
            // same GDN snapshot, so it must not be counted twice.
            let projected_bytes = self
                .bytes_per_block
                .saturating_add(payload_bytes)
                .saturating_add(if mounts_payload {
                    0
                } else {
                    old_restored_extra
                });
            let extra = projected_bytes.saturating_sub(old_bytes);
            if !self.ensure_byte_budget(extra, Some(block_hash)) {
                return None;
            }
            let gen_id = self.bump_gen();
            let tick = self.bump_tick();
            let slot_id = {
                let entry = self.entries.get_mut(&block_hash)?;
                entry.generation = gen_id;
                entry.last_tick = tick;
                if needs_gdn_dma {
                    entry.gdn_snapshot_slot = gdn_snapshot_slot;
                }
                if gdn_payload.is_some() {
                    entry.gdn_payload = gdn_payload;
                    entry.restored_extra_bytes = 0;
                }
                entry.slot_id
            };
            let updated_bytes = self
                .entries
                .get(&block_hash)
                .map_or(old_bytes, L2BlockEntry::total_bytes);
            self.l2_bytes_used = self.l2_bytes_used.saturating_sub(old_bytes) + updated_bytes;
            self.lru_queue.push_back((block_hash, gen_id));
            self.maybe_compact_lru();
            if needs_gdn_dma {
                self.l2_evict_writes += 1;
                return Some(HiCacheEvictOp {
                    block_hash,
                    l1_block_id,
                    l2_slot_id: slot_id,
                    gdn_snapshot_slot,
                });
            }
            return None;
        }

        if !self.ensure_byte_budget(needed_bytes, None) {
            return None;
        }
        let slot_id = self.alloc_slot()?;
        let gen_id = self.bump_gen();
        let tick = self.bump_tick();
        self.entries.insert(
            block_hash,
            L2BlockEntry {
                slot_id,
                kv_bytes: self.bytes_per_block,
                gdn_snapshot_slot,
                gdn_payload,
                restored_gdn: false,
                restored_extra_bytes: 0,
                generation: gen_id,
                last_tick: tick,
                hit_count: 0,
                in_flight_pins: 0,
            },
        );
        self.l2_bytes_used += needed_bytes;
        self.l2_evict_writes += 1;
        self.lru_queue.push_back((block_hash, gen_id));
        self.maybe_compact_lru();
        Some(HiCacheEvictOp {
            block_hash,
            l1_block_id,
            l2_slot_id: slot_id,
            gdn_snapshot_slot,
        })
    }

    /// Returns metadata for every live L2 entry sorted by `block_hash` for persistence.
    pub fn snapshot_l2(&self) -> Vec<L2EntryRecord> {
        let mut records: Vec<L2EntryRecord> = self
            .entries
            .iter()
            .map(|(&block_hash, entry)| L2EntryRecord {
                block_hash,
                slot_id: entry.slot_id,
                last_tick: entry.last_tick,
                hit_count: entry.hit_count,
                has_gdn: entry.has_gdn(),
            })
            .collect();
        records.sort_unstable_by_key(|record| record.block_hash);
        records
    }

    /// Reserves a slot for a restored L2 entry without writing the reserved slot into the LRU
    /// queue or emitting any DMA plan. `extra_bytes` is recorded with the reservation and charged
    /// to `l2_bytes_used` when `register_restored` succeeds. Returns `None` when capacity/budget
    /// is exhausted.
    pub fn reserve_slot_for_restore(&mut self, extra_bytes: usize) -> Option<usize> {
        let needed_bytes = self.bytes_per_block.saturating_add(extra_bytes);
        if self.max_slots == 0 || needed_bytes > self.max_bytes {
            return None;
        }
        if !self.ensure_byte_budget(needed_bytes, None) {
            return None;
        }
        let slot_id = self.alloc_slot()?;
        self.restore_extra_bytes.insert(slot_id, extra_bytes);
        Some(slot_id)
    }

    /// Registers a restored host-slab slot as the L2 entry for `block_hash` using metadata-only
    /// bookkeeping: no LRU queue churn beyond ordering by `last_tick`, and no DMA ops.
    /// Duplicate `block_hash` registration is idempotent and keeps the existing entry.
    ///
    /// Handoff contract: `has_gdn=true` only registers metadata; the caller (engine restore
    /// orchestration) must fill the host GDN buffer keyed by `l2_slot_id`, otherwise the first
    /// prefetch hit on this entry will bail (`has_gdn=true` 仅注册元数据；调用方（引擎恢复编排）
    /// 必须按 `l2_slot_id` 填充 host GDN buffer，否则该条目首次命中时 prefetch 会 bail).
    pub fn register_restored(
        &mut self,
        block_hash: u64,
        slot_id: usize,
        has_gdn: bool,
        last_tick: u64,
    ) {
        let extra_bytes = self.restore_extra_bytes.remove(&slot_id).unwrap_or(0);
        if let Some(existing) = self.entries.get(&block_hash) {
            let existing_slot = existing.slot_id;
            if slot_id != existing_slot {
                self.release_unregistered_slot(slot_id);
            }
            return;
        }
        if self.max_slots == 0 || slot_id >= self.max_slots {
            return;
        }
        if self.entries.values().any(|entry| entry.slot_id == slot_id) {
            return;
        }
        let total_bytes = self.bytes_per_block.saturating_add(extra_bytes);
        if total_bytes > self.max_bytes || !self.ensure_byte_budget(total_bytes, None) {
            self.release_unregistered_slot(slot_id);
            return;
        }
        if slot_id < self.next_slot_id {
            self.free_slots.retain(|&slot| slot != slot_id);
        } else {
            self.next_slot_id = slot_id + 1;
        }
        let gen_id = self.bump_gen();
        self.tick = self.tick.max(last_tick);
        self.entries.insert(
            block_hash,
            L2BlockEntry {
                slot_id,
                kv_bytes: self.bytes_per_block,
                gdn_snapshot_slot: None,
                gdn_payload: None,
                restored_gdn: has_gdn,
                restored_extra_bytes: extra_bytes,
                generation: gen_id,
                last_tick,
                hit_count: 0,
                in_flight_pins: 0,
            },
        );
        self.l2_bytes_used = self.l2_bytes_used.saturating_add(total_bytes);
        self.rebuild_lru_by_last_tick();
    }

    /// Attaches or updates hybrid GDN snapshot metadata/payload on an existing L2 entry.
    pub fn attach_gdn_snapshot(
        &mut self,
        block_hash: u64,
        gdn_snapshot_slot: usize,
        gdn_payload: Option<Vec<u8>>,
    ) -> bool {
        let Some((old_bytes, kv_bytes)) = self
            .entries
            .get(&block_hash)
            .map(|e| (e.total_bytes(), e.kv_bytes))
        else {
            return false;
        };
        // Mounting a payload supersedes the bytes reserved at restore time for that same GDN
        // snapshot, so replace that reservation instead of counting both.
        let projected_bytes = match gdn_payload.as_ref() {
            Some(payload) => kv_bytes.saturating_add(payload.len()),
            None => old_bytes,
        };
        let extra = projected_bytes.saturating_sub(old_bytes);
        if !self.ensure_byte_budget(extra, Some(block_hash)) {
            return false;
        }
        let Some(entry) = self.entries.get_mut(&block_hash) else {
            return false;
        };
        entry.gdn_snapshot_slot = Some(gdn_snapshot_slot);
        if gdn_payload.is_some() {
            entry.gdn_payload = gdn_payload;
            entry.restored_extra_bytes = 0;
        }
        let new_bytes = entry.total_bytes();
        self.l2_bytes_used = self
            .l2_bytes_used
            .saturating_sub(old_bytes)
            .saturating_add(new_bytes);
        true
    }

    /// Refreshes LRU recency of `block_hash` in O(1) without modifying hit/miss counters.
    pub fn touch(&mut self, block_hash: u64) -> bool {
        if !self.entries.contains_key(&block_hash) {
            return false;
        }
        let gen_id = self.bump_gen();
        let tick = self.bump_tick();
        if let Some(entry) = self.entries.get_mut(&block_hash) {
            entry.generation = gen_id;
            entry.last_tick = tick;
            self.lru_queue.push_back((block_hash, gen_id));
            self.maybe_compact_lru();
            true
        } else {
            false
        }
    }

    /// Looks up `block_hash` in L2 and emits a [`HiCachePrefetchOp`] on hit (updating LRU
    /// recency, hit/miss counters, and pinning the L2 entry against LRU eviction until
    /// [`Self::unpin_prefetch_ops`] is called).
    pub fn plan_prefetch(
        &mut self,
        block_hash: u64,
        dst_l1_block_id: usize,
        dst_gdn_snapshot_slot: Option<usize>,
    ) -> Option<HiCachePrefetchOp> {
        if !self.entries.contains_key(&block_hash) {
            self.l2_prefetch_misses += 1;
            return None;
        }
        let gen_id = self.bump_gen();
        let tick = self.bump_tick();
        let l2_slot_id = {
            let entry = self.entries.get_mut(&block_hash)?;
            entry.generation = gen_id;
            entry.last_tick = tick;
            entry.hit_count += 1;
            entry.in_flight_pins = entry.in_flight_pins.saturating_add(1);
            entry.slot_id
        };
        self.l2_prefetch_hits += 1;
        self.lru_queue.push_back((block_hash, gen_id));
        self.maybe_compact_lru();
        Some(HiCachePrefetchOp {
            block_hash,
            l2_slot_id,
            dst_l1_block_id,
            dst_gdn_snapshot_slot,
        })
    }

    /// Releases in-flight L2 prefetch pins acquired by [`Self::plan_prefetch`] once the GPU step
    /// carrying `ops` has executed.
    pub fn unpin_prefetch_ops(&mut self, ops: &[HiCachePrefetchOp]) {
        for op in ops {
            if let Some(entry) = self.entries.get_mut(&op.block_hash) {
                entry.in_flight_pins = entry.in_flight_pins.saturating_sub(1);
            }
        }
    }

    /// Explicitly removes `block_hash` from L2, freeing its slot and byte budget.
    pub fn remove(&mut self, block_hash: u64) -> Option<usize> {
        let removed = self.entries.remove(&block_hash)?;
        self.l2_bytes_used = self.l2_bytes_used.saturating_sub(removed.total_bytes());
        self.kv_payloads.remove(&removed.slot_id);
        self.free_slots.push_back(removed.slot_id);
        Some(removed.slot_id)
    }

    /// Returns `(block_hash, last_tick, hit_count)` for all L2-resident blocks sorted hottest-first.
    pub fn hot_entries(&self) -> Vec<(u64, u64, u64)> {
        let mut out: Vec<(u64, u64, u64)> = self
            .entries
            .iter()
            .map(|(&h, e)| (h, e.last_tick, e.hit_count))
            .collect();
        out.sort_unstable_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| b.2.cmp(&a.2))
                .then_with(|| a.0.cmp(&b.0))
        });
        out
    }

    /// Returns up to `max_hashes` hottest L2-resident prefix block hashes ordered by recency/hits.
    pub fn hot_hashes(&self, max_hashes: usize) -> Vec<u64> {
        if max_hashes == 0 || self.entries.is_empty() {
            return Vec::new();
        }
        self.hot_entries()
            .into_iter()
            .take(max_hashes)
            .map(|(h, _, _)| h)
            .collect()
    }

    fn release_unregistered_slot(&mut self, slot_id: usize) {
        if slot_id < self.max_slots
            && self.entries.values().all(|entry| entry.slot_id != slot_id)
            && !self.free_slots.contains(&slot_id)
        {
            self.free_slots.push_back(slot_id);
        }
    }

    /// Restores LRU eviction order from saved `last_tick` values (oldest at the queue front).
    fn rebuild_lru_by_last_tick(&mut self) {
        let mut pairs: Vec<(u64, u64, u64)> = self
            .entries
            .iter()
            .map(|(&hash, entry)| (entry.last_tick, entry.generation, hash))
            .collect();
        pairs.sort_unstable();
        self.lru_queue = pairs
            .into_iter()
            .map(|(_, generation, hash)| (hash, generation))
            .collect();
    }

    fn alloc_slot(&mut self) -> Option<usize> {
        if let Some(slot) = self.free_slots.pop_front() {
            return Some(slot);
        }
        if self.next_slot_id < self.max_slots {
            let slot = self.next_slot_id;
            self.next_slot_id += 1;
            return Some(slot);
        }
        if self.evict_one_lru(None) {
            return self.free_slots.pop_front();
        }
        None
    }

    fn ensure_byte_budget(&mut self, additional_bytes: usize, protect_hash: Option<u64>) -> bool {
        if additional_bytes == 0 {
            return true;
        }
        if self.l2_bytes_used.saturating_add(additional_bytes) <= self.max_bytes {
            return true;
        }
        while self.l2_bytes_used.saturating_add(additional_bytes) > self.max_bytes {
            if !self.evict_one_lru(protect_hash) {
                return false;
            }
        }
        true
    }

    fn evict_one_lru(&mut self, protect_hash: Option<u64>) -> bool {
        let max_pops = self.lru_queue.len();
        for _ in 0..max_pops {
            let Some((hash, gen_id)) = self.lru_queue.pop_front() else {
                break;
            };
            let Some(entry) = self.entries.get(&hash) else {
                continue;
            };
            if entry.generation != gen_id {
                continue;
            }
            if protect_hash == Some(hash) || entry.in_flight_pins > 0 {
                self.lru_queue.push_back((hash, gen_id));
                continue;
            }
            if let Some(removed) = self.entries.remove(&hash) {
                self.l2_bytes_used = self.l2_bytes_used.saturating_sub(removed.total_bytes());
                self.kv_payloads.remove(&removed.slot_id);
                self.free_slots.push_back(removed.slot_id);
                self.l2_evictions += 1;
                return true;
            }
        }
        false
    }

    fn maybe_compact_lru(&mut self) {
        let threshold = self.entries.len().max(16).saturating_mul(4);
        if self.lru_queue.len() <= threshold {
            return;
        }
        self.lru_queue
            .retain(|(h, g)| self.entries.get(h).is_some_and(|e| e.generation == *g));
    }

    #[inline]
    fn bump_gen(&mut self) -> u64 {
        self.next_gen = self.next_gen.wrapping_add(1);
        self.next_gen
    }

    #[inline]
    fn bump_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }
}

#[cfg(test)]
#[path = "hicache_tests.rs"]
mod tests;
