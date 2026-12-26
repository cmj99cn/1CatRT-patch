// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3 — prefix-cache persistence sidecar for `L2HostHiCache` (task P1 port).
// Child module of `hicache`: same-module privacy lets these impls touch private fields;
// split out to keep `hicache.rs` inside the V2 LOC governance cap.

use super::*;

/// Metadata record for one L2-resident block, used to persist and restore L2 host cache residency.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct L2EntryRecord {
    pub block_hash: u64,
    pub slot_id: usize,
    pub last_tick: u64,
    /// Prefetch hit count: the per-entry heat counter of this L2 entry (the frequency source
    /// persisted into `index.bin` as `freq_estimate` and replayed by `register_restored`).
    pub hit_count: u64,
    pub has_gdn: bool,
    /// DCP shard owning this block (`0` when the pool runs with `dcp_size == 1`).
    pub dcp_shard: u8,
}

impl L2HostHiCache {
    /// Returns whether `block_hash` carries a live GDN snapshot slot or materialized payload in
    /// L2 (excluding metadata-only restored GDN entries whose host buffer is filled by the engine).
    #[inline]
    pub fn has_live_gdn_slot(&self, block_hash: u64) -> bool {
        self.entries
            .get(&block_hash)
            .is_some_and(L2BlockEntry::has_live_gdn_slot)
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
                dcp_shard: entry.dcp_shard,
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
    /// Duplicate `block_hash` registration is idempotent and keeps the existing entry, replaying
    /// `freq_estimate` as a max write onto its live hit counter.
    ///
    /// `freq_estimate` is the persisted per-entry heat (index v2 `freq_estimate` byte) and
    /// `dcp_shard` the owning DCP shard, both passed through onto the entry so a restored hot
    /// entry keeps ranking hot in `hot_entries`/`radix_digest` (router affinity) instead of
    /// restarting at zero like a cold one.
    ///
    /// Handoff contract: `has_gdn=true` only registers metadata; the caller (engine restore
    /// orchestration) must fill the host GDN buffer keyed by `l2_slot_id`, otherwise the first
    /// prefetch hit on this entry will bail (`has_gdn=true` 仅注册元数据；调用方（引擎恢复编排）
    /// 必须按 `l2_slot_id` 填充 host GDN buffer，否则该条目首次命中时 prefetch 会 bail).
    ///
    /// Cap contract (port P3): a `has_gdn=true` registration counts toward
    /// [`Self::max_gdn_snapshots`] exactly like a live snapshot, so the `remove`/eviction
    /// decrements stay balanced and the engine's `alloc_or_reuse_gdn_buf` LRU never reclaims
    /// a host buffer still claimed by this metadata. The restore planner is expected to
    /// gate the plan against the cap first (KV-only degradation for over-cap entries);
    /// a direct over-cap registration self-heals by stripping the oldest GDN claim and
    /// emitting its drop directive, mirroring the engine LRU.
    pub fn register_restored(
        &mut self,
        block_hash: u64,
        slot_id: usize,
        has_gdn: bool,
        last_tick: u64,
        freq_estimate: u8,
        dcp_shard: u8,
    ) {
        let extra_bytes = self.restore_extra_bytes.remove(&slot_id).unwrap_or(0);
        let duplicate_slot = self.entries.get_mut(&block_hash).map(|existing| {
            existing.hit_count = existing.hit_count.max(u64::from(freq_estimate));
            existing.slot_id
        });
        if let Some(existing_slot) = duplicate_slot {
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
                // The index (v2) carries the saved shard through verbatim; restoring it keeps
                // `dcp_shard_of` honest for prefetch's DCP block placement. On duplicate
                // registration the LIVE shard wins (port P3 review D): `dcp_shard` is a
                // placement identity under the archive fingerprint (same content hash ⇒ same
                // owning shard), unlike `freq_estimate` heat which merges by max.
                dcp_shard,
                kv_bytes: self.bytes_per_block,
                gdn_snapshot_slot: None,
                gdn_payload: None,
                restored_gdn: has_gdn,
                restored_extra_bytes: extra_bytes,
                generation: gen_id,
                last_tick,
                hit_count: u64::from(freq_estimate),
                in_flight_pins: 0,
            },
        );
        self.l2_bytes_used = self.l2_bytes_used.saturating_add(total_bytes);
        if has_gdn {
            self.record_new_gdn_snapshot(block_hash);
        }
        self.rebuild_lru_by_last_tick();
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
}
