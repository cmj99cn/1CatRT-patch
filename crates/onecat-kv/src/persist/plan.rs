// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM — Prefix-cache save manifest aggregation and restore planning (pure functions).

use std::cmp::Reverse;

use crate::hicache::L2EntryRecord;
use crate::prefix_state::CheckpointRecord;
use crate::unified_radix::RadixPathRecord;

use super::Tier;
use super::index::IndexRecord;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntryManifest {
    pub terminal_hash: u64,
    pub tier: Tier,
    pub keys: Vec<u64>,
    pub l1_blocks: Vec<i32>,
    pub l2_slot_ids: Vec<usize>,
    pub checkpoints: Vec<CheckpointRecord>,
    pub token_count: u64,
    pub last_tick: u64,
    /// L2 entry heat (hit count saturated to u8) forwarded to `IndexRecord::freq_estimate`;
    /// 0 for L1 entries (checkpoint heat travels through `chains.bin`).
    pub freq_estimate: u8,
    /// Owning DCP shard of the L2 block, forwarded to `IndexRecord::dcp_shard`; 0 for L1.
    pub dcp_shard: u8,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SaveManifest {
    pub entries: Vec<EntryManifest>,
    pub total_tokens: u64,
    pub total_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkipReason {
    Version,
    Build,
    Weights,
    Config,
    Topology,
    Missing,
    Corrupt,
    Timeout,
    Budget,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Container {
    L1,
    L2,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RestorePlanItem {
    pub record: IndexRecord,
    pub container: Container,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RestorePlan {
    pub items: Vec<RestorePlanItem>,
    pub skipped: Vec<(IndexRecord, SkipReason)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Capacity {
    pub l1_free_blocks: usize,
    pub l1_free_gdn_slots: usize,
    pub l2_free_bytes: usize,
}

/// Aggregate the three cache tiers into a deterministic save manifest.
///
/// Each radix path becomes one L1 entry, each L2 host record becomes one L2 entry, and each
/// checkpoint is mounted on the matching entry whose key chain contains its block hash. When
/// several entries match, the one with the numerically smallest `terminal_hash` wins so the
/// placement does not depend on iteration order. A checkpoint that matches no key chain becomes
/// its own keyless L1 entry.
///
/// `total_bytes` counts `kv_bytes_per_block` per L1 physical block and one KV block per L2 entry
/// (`L2EntryRecord` carries no byte count); L2 GDN snapshot bytes are accounted by the task 9
/// staging side. Every mounted checkpoint contributes one `state_bytes_per_slot`.
pub fn build_save_manifest(
    paths: &[RadixPathRecord],
    checkpoints: &[CheckpointRecord],
    l2: &[L2EntryRecord],
    block_size: u32,
    kv_bytes_per_block: u64,
    state_bytes_per_slot: u64,
) -> SaveManifest {
    let block_tokens = u64::from(block_size);
    let mut entries: Vec<EntryManifest> = Vec::with_capacity(paths.len() + l2.len());

    for path in paths {
        let Some(&terminal_hash) = path.keys.last() else {
            // An empty key chain has no terminal hash to address, so there is nothing to save.
            continue;
        };
        entries.push(EntryManifest {
            terminal_hash,
            tier: Tier::L1,
            keys: path.keys.clone(),
            l1_blocks: path.blocks.clone(),
            l2_slot_ids: Vec::new(),
            checkpoints: Vec::new(),
            token_count: (path.keys.len() as u64).saturating_mul(block_tokens),
            last_tick: path.last_tick,
            // L1 heat needs no index byte: KV eviction there is orphan-first LRU and the
            // checkpoint hit counts ride along in `chains.bin` (restore recomputes StateCost).
            freq_estimate: 0,
            dcp_shard: 0,
        });
    }

    for record in l2 {
        entries.push(EntryManifest {
            terminal_hash: record.block_hash,
            tier: Tier::L2,
            keys: vec![record.block_hash],
            l1_blocks: Vec::new(),
            l2_slot_ids: vec![record.slot_id],
            checkpoints: Vec::new(),
            token_count: block_tokens,
            last_tick: record.last_tick,
            freq_estimate: u8::try_from(record.hit_count).unwrap_or(u8::MAX),
            dcp_shard: record.dcp_shard,
        });
    }

    for checkpoint in checkpoints {
        let matched_index = entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| entry.keys.contains(&checkpoint.block_hash))
            .min_by_key(|(_, entry)| entry.terminal_hash)
            .map(|(index, _)| index);
        if let Some(index) = matched_index {
            if let Some(entry) = entries.get_mut(index) {
                entry.checkpoints.push(checkpoint.clone());
            }
        } else {
            entries.push(EntryManifest {
                terminal_hash: checkpoint.block_hash,
                tier: Tier::L1,
                keys: Vec::new(),
                l1_blocks: Vec::new(),
                l2_slot_ids: Vec::new(),
                checkpoints: vec![checkpoint.clone()],
                token_count: u64::try_from(checkpoint.token_count).unwrap_or(u64::MAX),
                last_tick: checkpoint.last_tick,
                freq_estimate: 0,
                dcp_shard: 0,
            });
        }
    }

    let mut total_tokens = 0u64;
    let mut total_bytes = 0u64;
    for entry in &entries {
        total_tokens = total_tokens.saturating_add(entry.token_count);
        let kv_blocks = match entry.tier {
            Tier::L1 => entry.l1_blocks.len() as u64,
            // L2EntryRecord has no bytes field; charge one KV block per L2 entry, with GDN
            // bytes added by the staging side during save orchestration (task 9).
            Tier::L2 => 1,
        };
        let kv_bytes = kv_bytes_per_block.saturating_mul(kv_blocks);
        let state_bytes = state_bytes_per_slot.saturating_mul(entry.checkpoints.len() as u64);
        total_bytes = total_bytes
            .saturating_add(kv_bytes)
            .saturating_add(state_bytes);
    }

    SaveManifest {
        entries,
        total_tokens,
        total_bytes,
    }
}

/// Pure restore planner: orders index records by `last_tick` descending, rejects fingerprint
/// mismatches and entries that do not fit in the remaining capacity, and decrements `cap` as
/// entries are accepted.
///
/// `IndexRecord` carries no `world_size` field, so topology validation happens in the caller
/// against each entry header (`world_size` is kept on the signature for the documented API).
/// `IndexRecord` also does not persist per-entry block or checkpoint counts; the planner reserves
/// a minimum of one L1 block and one GDN slot per L1 record and the caller re-validates the exact
/// counts from `EntryHeader` before reserving GPU resources.
pub fn plan_restore(
    records: &[IndexRecord],
    fingerprint: u128,
    world_size: u32,
    cap: &mut Capacity,
) -> RestorePlan {
    let _ = world_size;

    let mut ordered: Vec<&IndexRecord> = records.iter().collect();
    ordered.sort_by_key(|record| Reverse(record.last_tick));

    let mut items = Vec::new();
    let mut skipped = Vec::new();
    for record in ordered {
        if record.fingerprint != fingerprint {
            skipped.push((record.clone(), SkipReason::Config));
            continue;
        }
        match record.tier {
            Tier::L1 => {
                if cap.l1_free_blocks == 0 || cap.l1_free_gdn_slots == 0 {
                    skipped.push((record.clone(), SkipReason::Budget));
                    continue;
                }
                cap.l1_free_blocks -= 1;
                cap.l1_free_gdn_slots -= 1;
                items.push(RestorePlanItem {
                    record: record.clone(),
                    container: Container::L1,
                });
            }
            Tier::L2 => {
                let needed = usize::try_from(record.bytes).unwrap_or(usize::MAX);
                if needed > cap.l2_free_bytes {
                    skipped.push((record.clone(), SkipReason::Budget));
                    continue;
                }
                cap.l2_free_bytes -= needed;
                items.push(RestorePlanItem {
                    record: record.clone(),
                    container: Container::L2,
                });
            }
        }
    }

    RestorePlan { items, skipped }
}
