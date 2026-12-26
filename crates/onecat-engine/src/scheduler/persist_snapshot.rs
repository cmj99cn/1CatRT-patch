// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Prefix-cache persist snapshot types shared by the scheduler and engine save path.

use std::collections::HashMap;

use onecat_kv::CheckpointRecord;
use onecat_kv::HybridStateKind;
use onecat_kv::persist::SaveManifest;
use onecat_kv::persist::build_save_manifest;

use super::ContinuousScheduler;
use super::spec_cost::MAX_K;

/// Serializable `(rows, context_log2, logits)` cell key mirroring `RoundCosts::Shape`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct AdaptiveShape {
    pub rows: usize,
    pub context_log2: usize,
    pub logits: bool,
}

/// Serializable price cell mirroring `RoundCosts::Price`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptivePrice {
    pub seconds: f64,
    pub samples: usize,
}

/// Full serializable snapshot of the scheduler's adaptive-spec `RoundCosts` (spec §7).
#[derive(Debug, Clone, PartialEq)]
pub struct AdaptiveCounters {
    pub overrides: u64,
    pub samples: [u64; MAX_K],
    pub cells: Vec<(AdaptiveShape, [AdaptivePrice; MAX_K + 1])>,
}

impl Default for AdaptiveCounters {
    fn default() -> Self {
        Self {
            overrides: 0,
            samples: [0; MAX_K],
            cells: Vec::new(),
        }
    }
}

/// Metadata captured from the four cache tiers for one save, plus the host byte sizes needed to
/// lay out entry payloads and the `block_hash -> GDN slot` mapping for GPU-resident checkpoints.
#[derive(Debug, Clone)]
pub struct PersistSnapshot {
    pub manifest: SaveManifest,
    pub checkpoints: Vec<CheckpointRecord>,
    pub adaptive: AdaptiveCounters,
    pub kv_bytes_per_block: u64,
    pub state_bytes_per_slot: u64,
    /// `block_hash -> GDN slot` for GPU-resident hybrid checkpoints (L1 save staging).
    pub gdn_slots: HashMap<u64, i32>,
}

impl ContinuousScheduler {
    /// Whether the scheduler's L2 host prefix tier (`L2HostHiCache`) is active. The same
    /// `effective_prefix_hicache_bytes` budget predicate gates the engine's `RankHiCacheHost`
    /// slab allocation, so persist treats this as the single source of truth for L2 bytes.
    pub fn prefix_l2_enabled(&self) -> bool {
        self.kv_pool.hicache().is_some()
    }

    /// Aggregates the four cache tiers into per-save metadata (pure CPU, never touches the GPU).
    pub fn persist_snapshot(&self) -> PersistSnapshot {
        let paths = self.kv_pool.persist_snapshot_l1();
        let checkpoints = self
            .hybrid_cache
            .as_ref()
            .map_or_else(Vec::new, |cache| cache.snapshot_checkpoints());
        let l2 = self
            .kv_pool
            .hicache()
            .map_or_else(Vec::new, |l2| l2.snapshot_l2());
        let mut gdn_slots = HashMap::new();
        if let Some(cache) = self.hybrid_cache.as_ref() {
            for record in &checkpoints {
                if let Some(&HybridStateKind::GdnSlot(slot)) =
                    cache.get(record.block_hash).map(|entry| &entry.state)
                {
                    gdn_slots.insert(record.block_hash, slot);
                }
            }
        }
        let manifest = build_save_manifest(
            &paths,
            &checkpoints,
            &l2,
            self.kv_pool.block_size() as u32,
            self.kv_host_bytes_per_block as u64,
            self.gdn_host_bytes_per_slot as u64,
        );
        PersistSnapshot {
            manifest,
            checkpoints,
            adaptive: self.adaptive_spec.costs.snapshot(),
            kv_bytes_per_block: self.kv_host_bytes_per_block as u64,
            state_bytes_per_slot: self.gdn_host_bytes_per_slot as u64,
            gdn_slots,
        }
    }

    /// Overwrites the adaptive-spec `RoundCosts` from a persisted snapshot (spec §7: the one
    /// cross-restart drift source; restoring it is what keeps token-exact replays possible
    /// without freezing `--no-spec-dynamic`).
    pub fn restore_adaptive(&mut self, counters: &AdaptiveCounters) {
        self.adaptive_spec.costs.restore(counters);
    }

    /// Thin persist-side view of the resident RadixCache hash chain for a text prompt
    /// (`peek_resident_hashes` is scheduler-private; the restore hit-assertion needs a
    /// crate-visible door, nothing more).
    #[cfg(test)]
    pub(crate) fn peek_prefix_hashes_for_persist(&self, prompt_tokens: &[i32]) -> Vec<u64> {
        self.peek_resident_hashes(prompt_tokens, &[], 0)
    }
}
