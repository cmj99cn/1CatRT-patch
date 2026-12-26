// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3 — prefix-cache persistence sidecar for prefix_state.
// Child module of `prefix_state`: same-module privacy lets these `impl` blocks touch private
// fields; split out to keep the host file inside the V2 LOC governance cap.

use anyhow::{Result, bail};

use super::*;

/// Snapshot of one resident hybrid checkpoint for prefix-cache persistence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckpointRecord {
    pub block_hash: u64,
    pub token_count: usize,
    pub tier: CheckpointTier,
    pub is_fork: bool,
    pub hit_count: u64,
    pub last_tick: u64,
}

impl HybridPrefixCache {
    /// Exports all resident hybrid checkpoints as records sorted by `block_hash`.
    pub fn snapshot_checkpoints(&self) -> Vec<CheckpointRecord> {
        let mut records: Vec<CheckpointRecord> = self
            .entries
            .iter()
            .map(|(&block_hash, entry)| CheckpointRecord {
                block_hash,
                token_count: entry.token_count,
                tier: entry.tier,
                is_fork: entry.is_fork,
                hit_count: u64::from(entry.hit_count),
                last_tick: entry.lru_tick,
            })
            .collect();
        records.sort_by_key(|record| record.block_hash);
        records
    }

    /// Restores a checkpoint record onto a caller-allocated GDN slot that is free in this cache.
    /// Task 10 ruling (a): a slot already claimed via `alloc_checkpoint_slot` (popped from the
    /// free queue, still unreferenced) is also accepted, so the restore orchestration can chain
    /// alloc -> H2D -> restore without leaking or double-assigning the slot.
    pub fn restore_checkpoint(&mut self, rec: &CheckpointRecord, gdn_slot: i32) -> Result<()> {
        let claimed = self.in_gdn_range(gdn_slot)
            && !self.free_gdn_slots.contains(&gdn_slot)
            && !self.slot_referenced(gdn_slot);
        if !self.free_gdn_slots.contains(&gdn_slot) && !claimed {
            bail!(
                "gdn slot {gdn_slot} is not available for checkpoint restore (block_hash={})",
                rec.block_hash
            );
        }
        let state = HybridStateKind::GdnSlot(gdn_slot);
        let _evicted = self.insert_checkpoint_with_meta(
            rec.block_hash,
            rec.token_count,
            state,
            rec.tier,
            rec.is_fork,
            rec.token_count,
        );
        let Some(entry) = self.entries.get_mut(&rec.block_hash) else {
            bail!(
                "failed to register restored checkpoint block_hash={} slot={gdn_slot}",
                rec.block_hash
            );
        };
        if entry.state != HybridStateKind::GdnSlot(gdn_slot) {
            bail!(
                "restored checkpoint block_hash={} did not attach to slot {gdn_slot}",
                rec.block_hash
            );
        }
        entry.lru_tick = rec.last_tick;
        entry.hit_count = u32::try_from(rec.hit_count).unwrap_or(u32::MAX);
        // A restored tick larger than the live clock must lift it, or every post-restart
        // insert starts at tick 1..N and `evict_one_by_cost` (smallest tick first) would
        // evict fresh entries while restored ones turn immortal -- an LRU inversion.
        self.tick = self.tick.max(rec.last_tick);
        // Recompute the FlashStates rank from the restored metadata: the insert-time value
        // was built with `hit_count = 1`, which would rank a restored hot fork as cold
        // under `state_cost`. Mirrors the replace-branch formula above.
        let clock = self.aging_clock;
        entry.cost_priority = if entry.tier == CheckpointTier::Superseded {
            clock
        } else {
            clock + prefill_cost_units(entry.rebuild_tokens, entry.is_fork, entry.hit_count)
        };
        Ok(())
    }

    fn in_gdn_range(&self, slot: i32) -> bool {
        slot.checked_sub(self.gdn_slot_start)
            .and_then(|offset| usize::try_from(offset).ok())
            .is_some_and(|offset| offset < self.gdn_slot_capacity)
    }

    fn slot_referenced(&self, slot: i32) -> bool {
        self.entries
            .values()
            .any(|entry| entry.state == HybridStateKind::GdnSlot(slot))
    }

    /// Returns a claimed-but-unmounted checkpoint slot (e.g. reserved for a restore that then
    /// failed) to the free queue; idempotent like `push_free_gdn_slot`, and a no-op for junk
    /// ids or slots still referenced by a mounted checkpoint (task 10 ruling (a)).
    pub fn release_checkpoint_slot(&mut self, slot: i32) {
        if self.in_gdn_range(slot) && !self.slot_referenced(slot) {
            self.push_free_gdn_slot(slot);
        }
    }
}
