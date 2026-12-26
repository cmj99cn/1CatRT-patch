// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM — Persist-path unit tests over the L1 tier: `PagedKvPool` snapshot/adopt/reserve
// APIs, `UnifiedRadixCache::snapshot_for_persist`/`adopt_for_persist` and the
// `HybridPrefixCache` checkpoint restore/claim/release contract.

use crate::block_pool::PagedKvPool;
use crate::prefix_state::{
    CheckpointRecord, CheckpointTier, HybridPrefixCache, HybridStateKind, RadixEvictionPolicy,
};
use crate::unified_radix::{PrefixKey, UnifiedRadixCache};

#[test]
fn snapshot_lists_resident_paths_with_blocks_and_ticks() {
    let mut pool = PagedKvPool::new(8, 4, true);
    let tokens: Vec<i32> = (1..=12).collect();
    let expected_keys = pool.compute_block_hashes(&tokens);
    assert_eq!(expected_keys.len(), 3);

    pool.register_sequence(1, &tokens, true).unwrap();
    pool.append_slots(1, tokens.len()).unwrap();
    let expected_blocks = pool.block_table(1).unwrap()[..3].to_vec();
    pool.commit_prefix_blocks(1, &tokens);
    pool.free_sequence(1);
    pool.radix.assert_invariants();

    let hot = pool.radix.hot_entries();
    assert_eq!(hot.len(), 3);
    assert!(
        hot.iter().all(|&(_, lock_ref, _, _)| lock_ref == 0),
        "released prefix path must have lock_ref == 0"
    );

    let records = pool.persist_snapshot_l1();
    assert_eq!(records.len(), 1, "one root-to-leaf prefix path");
    let record = &records[0];
    assert_eq!(record.keys, expected_keys);
    assert_eq!(record.blocks, expected_blocks);
    assert_eq!(record.blocks.len(), 3);
    assert_eq!(record.last_tick, hot[0].2);
    assert!(record.last_tick > 0);
}

#[test]
fn adopt_for_persist_rebuilds_matching_prefix() {
    let mut pool = PagedKvPool::new(6, 4, true);
    let tokens: Vec<i32> = (1..=12).collect();
    let keys = PrefixKey::from_tokens(&tokens, 4);
    let blocks = pool.persist_reserve_blocks(3).unwrap();
    assert_eq!(blocks.len(), 3);
    assert!(
        blocks.iter().all(|&id| !pool.blocks[id as usize].in_radix),
        "reserved blocks start outside the radix tree"
    );

    pool.persist_adopt_l1(keys.as_slice(), &blocks).unwrap();
    pool.radix.assert_invariants();

    assert_eq!(pool.match_prefix_len(keys.as_slice()), 3);
    for &id in &blocks {
        let blk = &pool.blocks[id as usize];
        assert!(blk.in_radix, "adopted block {id} must be marked in_radix");
        assert_eq!(
            blk.ref_count, 0,
            "restore reservation is released after adopt"
        );
    }
    let records = pool.persist_snapshot_l1();
    assert_eq!(records.len(), 1);
    assert_eq!(records[0].keys, keys.as_slice());
    assert_eq!(records[0].blocks, blocks);

    // Repeating the same adopt must not attach duplicate blocks.
    pool.persist_adopt_l1(keys.as_slice(), &blocks).unwrap();
    pool.radix.assert_invariants();
    assert_eq!(pool.match_prefix_len(keys.as_slice()), 3);
    assert_eq!(pool.radix_cached_blocks(), 3);
    assert_eq!(pool.persist_snapshot_l1()[0].blocks, blocks);
}

#[test]
fn snapshot_skips_locked_paths() {
    let mut tree = UnifiedRadixCache::new();
    let path_a = PrefixKey::from_tokens(&(1..=8).collect::<Vec<_>>(), 4);
    let path_b = PrefixKey::from_tokens(&(101..=112).collect::<Vec<_>>(), 4);
    let (leaf_a, _) = tree.insert_from(None, path_a.as_slice(), &[0, 1], false);
    tree.insert_from(None, path_b.as_slice(), &[2, 3, 4], false);
    tree.assert_invariants();

    let all = tree.snapshot_for_persist();
    assert_eq!(all.len(), 2, "two independent unpinned leaf paths");

    tree.inc_lock_ref(leaf_a.unwrap());
    tree.assert_invariants();
    let unlocked = tree.snapshot_for_persist();
    assert_eq!(unlocked.len(), 1, "locked path must be skipped");
    assert_eq!(unlocked[0].keys, path_b.as_slice());
    assert_eq!(unlocked[0].blocks, vec![2, 3, 4]);

    tree.dec_lock_ref(leaf_a.unwrap());
    assert_eq!(tree.snapshot_for_persist().len(), 2);
}

#[test]
fn adopt_for_persist_handles_partial_overlap_and_duplicate_adopt() {
    let mut tree = UnifiedRadixCache::new();
    let full = PrefixKey::from_tokens(&(1..=12).collect::<Vec<_>>(), 4);
    let keys = full.as_slice();
    assert_eq!(keys.len(), 3);

    tree.insert_from(None, &keys[..2], &[10, 11], false);
    assert_eq!(tree.match_prefix_len(keys), 2);

    let end = tree.adopt_for_persist(keys, &[20, 21, 22]);
    assert!(end.is_some());
    tree.assert_invariants();
    assert_eq!(tree.match_prefix_len(keys), 3);
    assert_eq!(tree.total_cached_blocks(), 3);

    let after_partial = tree.snapshot_for_persist();
    assert_eq!(after_partial.len(), 1);
    assert_eq!(after_partial[0].keys, keys);
    assert_eq!(
        after_partial[0].blocks,
        vec![10, 11, 22],
        "existing prefix blocks stay canonical and only the suffix is adopted"
    );

    // Duplicate adopt of the same keys must be idempotent.
    let repeat = tree.adopt_for_persist(keys, &[30, 31, 32]);
    assert!(repeat.is_some());
    tree.assert_invariants();
    assert_eq!(tree.match_prefix_len(keys), 3);
    assert_eq!(tree.total_cached_blocks(), 3);
    let after_repeat = tree.snapshot_for_persist();
    assert_eq!(after_repeat.len(), 1);
    assert_eq!(after_repeat[0].blocks, vec![10, 11, 22]);

    assert_eq!(tree.adopt_for_persist(&[], &[]), None);
    assert_eq!(tree.adopt_for_persist(keys, &[1, 2]), None);
}

#[test]
fn persist_reserve_blocks_failure_releases_partial_allocation() {
    let mut pool = PagedKvPool::new(3, 4, true);
    let first = pool.persist_reserve_blocks(2).unwrap();
    assert_eq!(first.len(), 2);
    assert_eq!(pool.free_blocks(), 1);

    // Only 1 unreserved block remains, so reserving 2 must fail and return the partial allocation.
    let err = pool.persist_reserve_blocks(2).unwrap_err().to_string();
    assert!(err.contains("exhausted"), "unexpected error: {err}");
    assert_eq!(pool.free_blocks(), 1, "failed reserve must not leak blocks");
    assert!(
        first
            .iter()
            .all(|&id| pool.blocks[id as usize].ref_count == 1),
        "previously reserved blocks stay reserved"
    );
    for (idx, blk) in pool.blocks.iter().enumerate() {
        if !first.contains(&(idx as i32)) {
            assert_eq!(
                blk.ref_count, 0,
                "block {idx} returned after failed reserve"
            );
        }
    }

    pool.persist_release_blocks(&first);
    assert_eq!(pool.free_blocks(), 3);
    assert!(pool.blocks.iter().all(|blk| blk.ref_count == 0));
}

#[test]
fn checkpoint_snapshot_roundtrip_restores_longest_prefix_hit() {
    let empty = HybridPrefixCache::new_gdn(0, 2);
    assert!(empty.snapshot_checkpoints().is_empty());

    let mut src = HybridPrefixCache::new_gdn(0, 4);
    let slot = src.alloc_checkpoint_slot().unwrap();
    let hash = 0xC0FF_EE01;
    src.insert_checkpoint(hash, 512, HybridStateKind::GdnSlot(slot));
    let snapshot = src.snapshot_checkpoints();
    assert_eq!(snapshot.len(), 1);
    assert_eq!(snapshot[0].block_hash, hash);
    assert_eq!(snapshot[0].token_count, 512);

    let mut dst = HybridPrefixCache::new_gdn(10, 2);
    dst.restore_checkpoint(&snapshot[0], 11).unwrap();
    assert_eq!(dst.free_gdn_slots(), 1);
    let (matched, entry) = dst
        .lookup_longest_prefix(&[hash])
        .expect("restored checkpoint must be found");
    assert_eq!(matched, 1);
    assert_eq!(entry.token_count, 512);
    assert_eq!(entry.state, HybridStateKind::GdnSlot(11));
}

#[test]
fn restore_checkpoint_skips_when_no_slot_available() {
    let mut cache = HybridPrefixCache::new_gdn(0, 1);
    let slot = cache.alloc_checkpoint_slot().unwrap();
    assert_eq!(slot, 0);
    cache.insert_checkpoint(0xA1, 128, HybridStateKind::GdnSlot(slot));
    assert_eq!(cache.free_gdn_slots(), 0);

    let rec = CheckpointRecord {
        block_hash: 0xB2,
        token_count: 256,
        tier: CheckpointTier::Endpoint,
        is_fork: false,
        hit_count: 1,
        last_tick: 7,
    };
    assert!(cache.restore_checkpoint(&rec, 0).is_err());
    assert!(cache.restore_checkpoint(&rec, 1).is_err());
    assert_eq!(cache.free_gdn_slots(), 0);
    assert_eq!(cache.len(), 1);
    assert!(!cache.contains(rec.block_hash));
    assert!(cache.lookup_longest_prefix(&[rec.block_hash]).is_none());
}

// Task 10 ruling (chains.bin/GAP-2): `alloc_checkpoint_slot` pops the slot from the free
// queue, so the restore orchestration (alloc -> H2D -> restore) must be able to hand that
// claimed slot straight to `restore_checkpoint`, and a failed restore must be able to
// return an unreferenced slot with `release_checkpoint_slot`.
#[test]
fn restore_checkpoint_accepts_claimed_slot_after_alloc() {
    let mut cache = HybridPrefixCache::new_gdn(10, 2);
    let slot = cache.alloc_checkpoint_slot().unwrap();
    assert_eq!(cache.free_gdn_slots(), 1, "alloc claims the slot");

    let rec = CheckpointRecord {
        block_hash: 0xD07,
        token_count: 512,
        tier: CheckpointTier::Endpoint,
        is_fork: false,
        hit_count: 3,
        last_tick: 9,
    };
    // Pre-ruling this path always bailed ("not available for checkpoint restore").
    cache.restore_checkpoint(&rec, slot).unwrap();
    assert_eq!(cache.free_gdn_slots(), 1, "claimed slot stays claimed");
    let entry = cache
        .get(rec.block_hash)
        .expect("restored checkpoint mounts");
    assert_eq!(entry.state, HybridStateKind::GdnSlot(slot));

    // A slot already referenced by an entry must never be freed or double-restored.
    assert!(
        cache.restore_checkpoint(&rec, slot).is_err(),
        "slot now referenced"
    );
    cache.release_checkpoint_slot(slot);
    assert_eq!(
        cache.free_gdn_slots(),
        1,
        "releasing a referenced slot is a no-op"
    );
}

#[test]
fn release_checkpoint_slot_returns_slot_for_realloc() {
    let mut cache = HybridPrefixCache::new_gdn(10, 2);
    let slot = cache.alloc_checkpoint_slot().unwrap();
    cache.release_checkpoint_slot(slot);
    cache.release_checkpoint_slot(slot);
    assert_eq!(cache.free_gdn_slots(), 2, "release is idempotent");
    let mut reallocs = [
        cache.alloc_checkpoint_slot().unwrap(),
        cache.alloc_checkpoint_slot().unwrap(),
    ];
    reallocs.sort_unstable();
    assert_eq!(reallocs, [10, 11], "released slot is allocatable again");

    // Out-of-range junk never pollutes the free queue.
    cache.release_checkpoint_slot(999);
    cache.release_checkpoint_slot(-1);
    assert_eq!(cache.free_gdn_slots(), 0);
}

#[test]
fn failed_restore_releases_claimed_slot_for_realloc() {
    // `max_entries == 0` makes `insert_checkpoint_with_meta` reject every checkpoint and hand
    // the slot back to the free queue, so `restore_checkpoint` fails after the slot was already
    // claimed — exactly the alloc -> H2D -> restore failure the release path exists for.
    let mut cache = HybridPrefixCache::new(10, 2, 0, 0);
    let slot = cache.alloc_checkpoint_slot().unwrap();
    let rec = CheckpointRecord {
        block_hash: 0xF11,
        token_count: 512,
        tier: CheckpointTier::Endpoint,
        is_fork: false,
        hit_count: 0,
        last_tick: 4,
    };
    assert!(
        cache.restore_checkpoint(&rec, slot).is_err(),
        "registration failure surfaces as Err"
    );
    assert_eq!(
        cache.free_gdn_slots(),
        2,
        "failed insert recycles the claimed slot"
    );
    cache.release_checkpoint_slot(slot);
    assert_eq!(
        cache.free_gdn_slots(),
        2,
        "release on an already-free slot is a no-op"
    );
    let mut reallocs = [
        cache.alloc_checkpoint_slot().unwrap(),
        cache.alloc_checkpoint_slot().unwrap(),
    ];
    reallocs.sort_unstable();
    assert_eq!(reallocs, [10, 11], "failed restore leaks no slot");
}

#[test]
fn checkpoint_snapshot_keeps_tier_and_tick() {
    let mut src = HybridPrefixCache::new_gdn(0, 4);
    let s0 = src
        .alloc_checkpoint_slot_with_tier(CheckpointTier::Endpoint)
        .unwrap();
    let s1 = src
        .alloc_checkpoint_slot_with_tier(CheckpointTier::Periodic)
        .unwrap();
    src.insert_checkpoint_with_tier(
        0x20,
        256,
        HybridStateKind::GdnSlot(s0),
        CheckpointTier::Endpoint,
    );
    src.insert_checkpoint_with_meta(
        0x10,
        512,
        HybridStateKind::GdnSlot(s1),
        CheckpointTier::Periodic,
        false,
        128,
    );

    let snapshot = src.snapshot_checkpoints();
    assert_eq!(
        snapshot.iter().map(|r| r.block_hash).collect::<Vec<_>>(),
        vec![0x10, 0x20],
        "snapshot must be sorted by block_hash"
    );
    let periodic = snapshot.iter().find(|r| r.block_hash == 0x10).unwrap();
    let endpoint = snapshot.iter().find(|r| r.block_hash == 0x20).unwrap();
    assert_eq!(periodic.tier, CheckpointTier::Periodic);
    assert_eq!(endpoint.tier, CheckpointTier::Endpoint);
    assert_eq!(periodic.last_tick, src.get(0x10).unwrap().lru_tick);
    assert_eq!(endpoint.last_tick, src.get(0x20).unwrap().lru_tick);
    assert_ne!(periodic.last_tick, endpoint.last_tick);

    let mut dst = HybridPrefixCache::new_gdn(10, 4);
    dst.restore_checkpoint(periodic, 10).unwrap();
    dst.restore_checkpoint(endpoint, 11).unwrap();
    assert_eq!(dst.snapshot_checkpoints(), snapshot);
    let restored_periodic = dst.get(0x10).unwrap();
    assert_eq!(restored_periodic.tier, CheckpointTier::Periodic);
    assert_eq!(restored_periodic.lru_tick, periodic.last_tick);
}

// Final-review blocker: `restore_checkpoint` backfilled `entry.lru_tick = rec.last_tick`
// without advancing the live `self.tick`, so after a restart every fresh checkpoint started
// at tick 1..N while restored entries carried ticks from the old process (tens of
// thousands). `evict_one_by_cost` picks the *smallest* tick, so fresh entries were evicted
// first and restored entries became effectively immortal -- an exact inversion of LRU.
#[test]
fn restore_checkpoint_advances_tick_so_restored_entries_evict_first() {
    // 3 GDN slots but max_entries=2: after restore + one insert, the next insert must evict.
    let mut cache = HybridPrefixCache::new(10, 3, 2, 0);
    let restored = CheckpointRecord {
        block_hash: 0xF00D_0001,
        token_count: 2048,
        tier: CheckpointTier::Endpoint,
        is_fork: false,
        hit_count: 4,
        last_tick: 50_000, // long-lived entry from the previous process lifetime
    };
    cache.restore_checkpoint(&restored, 10).unwrap();
    assert_eq!(cache.get(restored.block_hash).unwrap().lru_tick, 50_000);

    let fresh_slot = cache.alloc_checkpoint_slot().unwrap();
    cache.insert_checkpoint(0xA1, 2048, HybridStateKind::GdnSlot(fresh_slot));
    let fresh_tick = cache.get(0xA1).unwrap().lru_tick;
    assert!(
        fresh_tick > 50_000,
        "post-restore inserts must out-tick restored entries, got fresh_tick={fresh_tick}"
    );

    // Eviction order under `lru`: the restored entry is the *oldest* and must die first.
    cache.set_eviction_policy(RadixEvictionPolicy::Lru);
    let newer_slot = cache.alloc_checkpoint_slot().unwrap();
    let evicted = cache.insert_checkpoint(0xB2, 2048, HybridStateKind::GdnSlot(newer_slot));
    assert_eq!(
        evicted,
        vec![HybridStateKind::GdnSlot(10)],
        "restored (oldest) entry must be the eviction victim, not the fresh one"
    );
    assert!(!cache.contains(restored.block_hash));
    assert!(cache.contains(0xA1) && cache.contains(0xB2));
}

// Same-batch item (final-review finding 7): `hit_count` backfill after restore left
// `cost_priority` at the insert-time value computed with `hit_count = 1`, so restored hot
// forks were ranked as cold under the default `state_cost` policy. Recompute it from the
// restored metadata at the backfill site.
#[test]
fn restore_checkpoint_recomputes_cost_priority_from_restored_meta() {
    use crate::prefix_policy::prefill_cost_units;

    let mut cache = HybridPrefixCache::new_gdn(10, 2);
    let hot_fork = CheckpointRecord {
        block_hash: 0xF00D_0002,
        token_count: 2048,
        tier: CheckpointTier::Endpoint,
        is_fork: true,
        hit_count: 8,
        last_tick: 60_000,
    };
    cache.restore_checkpoint(&hot_fork, 10).unwrap();
    let entry = cache.get(hot_fork.block_hash).unwrap();
    assert_eq!(entry.hit_count, 8);
    assert_eq!(
        entry.cost_priority,
        prefill_cost_units(2048, true, 8),
        "cost_priority must be recomputed with the restored hit_count, not insert-time 1"
    );
}
