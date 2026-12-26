// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM — Unit tests for the prefix-cache persist save manifest and restore plan
// (`persist::plan`): manifest entry construction, checkpoint mounting and the
// capacity/fingerprint gating of `plan_restore`.

use super::testutil::sample_index_record;
use super::*;

use crate::hicache::L2EntryRecord;
use crate::prefix_state::{CheckpointRecord, CheckpointTier};

fn sample_checkpoint_record(
    block_hash: u64,
    token_count: usize,
    last_tick: u64,
) -> CheckpointRecord {
    CheckpointRecord {
        block_hash,
        token_count,
        tier: CheckpointTier::Endpoint,
        is_fork: false,
        hit_count: 1,
        last_tick,
    }
}

#[test]
fn save_manifest_empty_when_cache_empty_and_creates_nothing() {
    let manifest = build_save_manifest(&[], &[], &[], 16, 1024, 4096);
    assert!(
        manifest.entries.is_empty(),
        "empty cache must produce an empty save manifest"
    );
    assert_eq!(manifest.total_tokens, 0);
    assert_eq!(manifest.total_bytes, 0);
}

#[test]
fn save_manifest_lists_l1_blocks_with_token_chain_and_l2_entries() {
    let paths = vec![crate::unified_radix::RadixPathRecord {
        keys: vec![0x10, 0x20],
        blocks: vec![3, 5],
        last_tick: 7,
    }];
    let l2 = vec![L2EntryRecord {
        block_hash: 0x30,
        slot_id: 2,
        last_tick: 9,
        hit_count: 300,
        has_gdn: false,
        dcp_shard: 2,
    }];

    let manifest = build_save_manifest(&paths, &[], &l2, 16, 100, 50);
    assert_eq!(manifest.entries.len(), 2);

    let l1 = &manifest.entries[0];
    assert_eq!(l1.tier, Tier::L1);
    assert_eq!(l1.terminal_hash, 0x20);
    assert_eq!(l1.keys, vec![0x10, 0x20]);
    assert_eq!(l1.l1_blocks, vec![3, 5]);
    assert!(l1.l2_slot_ids.is_empty());
    assert!(l1.checkpoints.is_empty());
    assert_eq!(l1.token_count, 32);
    assert_eq!(l1.last_tick, 7);
    assert_eq!(
        l1.freq_estimate, 0,
        "L1 heat rides chains.bin, not the index"
    );
    assert_eq!(l1.dcp_shard, 0);

    let l2_entry = &manifest.entries[1];
    assert_eq!(l2_entry.tier, Tier::L2);
    assert_eq!(l2_entry.terminal_hash, 0x30);
    assert_eq!(l2_entry.keys, vec![0x30]);
    assert!(l2_entry.l1_blocks.is_empty());
    assert_eq!(l2_entry.l2_slot_ids, vec![2]);
    assert!(l2_entry.checkpoints.is_empty());
    assert_eq!(l2_entry.token_count, 16);
    assert_eq!(l2_entry.last_tick, 9);
    assert_eq!(
        l2_entry.freq_estimate, 255,
        "hit_count must saturate into the u8 freq_estimate"
    );
    assert_eq!(l2_entry.dcp_shard, 2);

    assert_eq!(manifest.total_tokens, 48);
    assert_eq!(manifest.total_bytes, 300);
}

#[test]
fn save_manifest_mounts_checkpoints_and_keeps_orphans_standalone() {
    let paths = vec![
        crate::unified_radix::RadixPathRecord {
            keys: vec![0x10, 0x20, 0x50],
            blocks: vec![1, 2, 3],
            last_tick: 5,
        },
        crate::unified_radix::RadixPathRecord {
            keys: vec![0x10, 0x20],
            blocks: vec![1, 2],
            last_tick: 4,
        },
    ];
    let l2 = vec![L2EntryRecord {
        block_hash: 0x30,
        slot_id: 4,
        last_tick: 6,
        hit_count: 0,
        has_gdn: true,
        dcp_shard: 0,
    }];
    let shared = sample_checkpoint_record(0x20, 32, 7);
    let orphan = sample_checkpoint_record(0x40, 64, 8);
    let l2_checkpoint = sample_checkpoint_record(0x30, 16, 9);
    let checkpoints = vec![shared.clone(), orphan.clone(), l2_checkpoint.clone()];

    let manifest = build_save_manifest(&paths, &checkpoints, &l2, 16, 100, 50);
    assert_eq!(manifest.entries.len(), 4);

    // The shared checkpoint matches both L1 paths; the smaller terminal hash (0x20) wins.
    assert!(manifest.entries[0].checkpoints.is_empty());
    assert_eq!(manifest.entries[1].terminal_hash, 0x20);
    assert_eq!(manifest.entries[1].checkpoints, vec![shared]);
    assert_eq!(manifest.entries[2].terminal_hash, 0x30);
    assert_eq!(manifest.entries[2].tier, Tier::L2);
    assert_eq!(manifest.entries[2].checkpoints, vec![l2_checkpoint]);

    let orphan_entry = &manifest.entries[3];
    assert_eq!(orphan_entry.terminal_hash, 0x40);
    assert_eq!(orphan_entry.tier, Tier::L1);
    assert!(orphan_entry.keys.is_empty());
    assert!(orphan_entry.l1_blocks.is_empty());
    assert!(orphan_entry.l2_slot_ids.is_empty());
    assert_eq!(orphan_entry.checkpoints, vec![orphan]);
    assert_eq!(orphan_entry.token_count, 64);
    assert_eq!(orphan_entry.last_tick, 8);

    assert_eq!(manifest.total_tokens, 48 + 32 + 16 + 64);
    assert_eq!(manifest.total_bytes, (3 + 2 + 1) * 100 + 3 * 50);
}

#[test]
fn restore_plan_orders_by_last_tick_desc() {
    let fp = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210;
    let records = vec![
        sample_index_record(0x1111, 1, Tier::L1),
        sample_index_record(0x3333, 3, Tier::L2),
        sample_index_record(0x2222, 2, Tier::L2),
    ];
    let mut cap = Capacity {
        l1_free_blocks: 10,
        l1_free_gdn_slots: 10,
        l2_free_bytes: 1_000_000,
    };

    let plan = plan_restore(&records, fp, 2, &mut cap);
    assert!(plan.skipped.is_empty());
    let ticks: Vec<u64> = plan
        .items
        .iter()
        .map(|item| item.record.last_tick)
        .collect();
    assert_eq!(ticks, vec![3, 2, 1]);
}

#[test]
fn restore_plan_skips_oversized_entry_but_keeps_smaller_ones() {
    let fp = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210;
    let mut oversized = sample_index_record(0xAAAA, 30, Tier::L2);
    oversized.bytes = 1000;
    let mut medium = sample_index_record(0xBBBB, 20, Tier::L2);
    medium.bytes = 100;
    let mut small = sample_index_record(0xCCCC, 10, Tier::L2);
    small.bytes = 50;

    let mut cap = Capacity {
        l1_free_blocks: 0,
        l1_free_gdn_slots: 0,
        l2_free_bytes: 160,
    };

    let plan = plan_restore(&[oversized, medium, small], fp, 1, &mut cap);
    assert_eq!(plan.skipped.len(), 1);
    assert_eq!(plan.skipped[0].0.last_tick, 30);
    assert_eq!(plan.skipped[0].1, SkipReason::Budget);
    assert_eq!(plan.items.len(), 2);
    let ticks: Vec<u64> = plan
        .items
        .iter()
        .map(|item| item.record.last_tick)
        .collect();
    assert_eq!(ticks, vec![20, 10]);
    assert_eq!(cap.l2_free_bytes, 10);
}

#[test]
fn restore_plan_checks_l1_capacity_and_continues() {
    let fp = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210;
    let newer = sample_index_record(0xAAAA, 20, Tier::L1);
    let older = sample_index_record(0xBBBB, 10, Tier::L1);
    let mut cap = Capacity {
        l1_free_blocks: 1,
        l1_free_gdn_slots: 4,
        l2_free_bytes: 0,
    };

    let plan = plan_restore(&[older, newer], fp, 2, &mut cap);
    assert_eq!(plan.items.len(), 1);
    assert_eq!(plan.items[0].record.last_tick, 20);
    assert_eq!(plan.items[0].container, Container::L1);
    assert_eq!(plan.skipped.len(), 1);
    assert_eq!(plan.skipped[0].0.last_tick, 10);
    assert_eq!(plan.skipped[0].1, SkipReason::Budget);
    assert_eq!(cap.l1_free_blocks, 0);
    assert_eq!(cap.l1_free_gdn_slots, 3);
}

#[test]
fn restore_plan_skips_fingerprint_mismatch_with_reason() {
    let fp = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210;
    let good = sample_index_record(0x1111, 1, Tier::L2);
    let good_bytes = usize::try_from(good.bytes).unwrap();
    let mut stale = sample_index_record(0x2222, 2, Tier::L2);
    stale.fingerprint = fp ^ 1;
    let mut cap = Capacity {
        l1_free_blocks: 10,
        l1_free_gdn_slots: 10,
        l2_free_bytes: 1_000_000,
    };

    let plan = plan_restore(&[good, stale], fp, 2, &mut cap);
    assert_eq!(plan.items.len(), 1);
    assert_eq!(plan.items[0].record.last_tick, 1);
    assert_eq!(plan.skipped.len(), 1);
    assert_eq!(plan.skipped[0].0.last_tick, 2);
    assert_eq!(plan.skipped[0].1, SkipReason::Config);
    let reason = format!("{:?}", plan.skipped[0].1);
    assert!(
        reason.contains("Config"),
        "skip reason must stringify for logs, got {reason:?}"
    );
    assert_eq!(
        cap.l2_free_bytes,
        1_000_000 - good_bytes,
        "only the accepted entry may consume capacity"
    );
}

#[test]
fn restore_plan_assigns_tier_from_record() {
    let fp = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210;
    let l1 = sample_index_record(0x1111, 10, Tier::L1);
    let l2 = sample_index_record(0x2222, 20, Tier::L2);
    let l2_bytes = usize::try_from(l2.bytes).unwrap();
    let mut cap = Capacity {
        l1_free_blocks: 1,
        l1_free_gdn_slots: 1,
        l2_free_bytes: l2_bytes,
    };

    let plan = plan_restore(&[l1, l2], fp, 2, &mut cap);
    assert!(plan.skipped.is_empty());
    assert_eq!(plan.items.len(), 2);
    assert_eq!(plan.items[0].record.tier, Tier::L2);
    assert_eq!(plan.items[0].container, Container::L2);
    assert_eq!(plan.items[1].record.tier, Tier::L1);
    assert_eq!(plan.items[1].container, Container::L1);
    assert_eq!(cap.l1_free_blocks, 0);
    assert_eq!(cap.l1_free_gdn_slots, 0);
    assert_eq!(cap.l2_free_bytes, 0);
}
