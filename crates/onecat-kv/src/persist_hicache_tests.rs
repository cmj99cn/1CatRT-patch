// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM — Persist-path unit tests over the L2 tier: `L2HostHiCache` snapshot,
// reservation/registration and budget accounting, plus the `PagedKvPool` hicache
// restore plumbing (no DMA emission on restore, GDN slot attach D2H).

use super::build_save_manifest;
use super::index::{IndexRecord, read_index, write_index};
use super::testutil::TestDir;
use crate::block_pool::PagedKvPool;
use crate::hicache::{
    HICACHE_SKIP_KV_EVICT_L1_BLOCK, HiCachePrefetchOp, L2EntryRecord, L2HostHiCache,
};

#[test]
fn l2_snapshot_lists_used_slots() {
    let bpb = 1024usize;
    let mut l2 = L2HostHiCache::new(4 * bpb, bpb);
    assert!(
        l2.snapshot_l2().is_empty(),
        "empty L2 cache must snapshot to an empty Vec"
    );

    let op_a = l2.record_evict(0xBEEF, 0, None, None).unwrap();
    let op_b = l2
        .record_evict(0xCAFE, 1, Some(9), Some(vec![0x5A; 24]))
        .unwrap();
    let prefetched = l2.plan_prefetch(0xBEEF, 2, None).unwrap();
    assert_eq!(prefetched.l2_slot_id, op_a.l2_slot_id);

    let ticks: std::collections::HashMap<u64, (u64, u64)> = l2
        .hot_entries()
        .into_iter()
        .map(|(hash, tick, hits)| (hash, (tick, hits)))
        .collect();

    let snapshot = l2.snapshot_l2();
    assert_eq!(snapshot.len(), 2);
    assert_eq!(
        snapshot.iter().map(|r| r.block_hash).collect::<Vec<_>>(),
        vec![0xBEEF, 0xCAFE],
        "snapshot must be sorted by block_hash"
    );

    let a = snapshot[0];
    assert_eq!(
        a,
        L2EntryRecord {
            block_hash: 0xBEEF,
            slot_id: op_a.l2_slot_id,
            last_tick: ticks[&0xBEEF].0,
            hit_count: ticks[&0xBEEF].1,
            has_gdn: false,
            dcp_shard: 0,
        }
    );
    assert_eq!(a.hit_count, 1, "prefetch increments hit_count");

    let b = snapshot[1];
    assert_eq!(
        b,
        L2EntryRecord {
            block_hash: 0xCAFE,
            slot_id: op_b.l2_slot_id,
            last_tick: ticks[&0xCAFE].0,
            hit_count: 0,
            has_gdn: true,
            dcp_shard: 0,
        }
    );
    assert_eq!(b.slot_id, 1);
    assert!(
        a.last_tick > b.last_tick,
        "last_tick must preserve recency ordering"
    );
}

#[test]
fn register_restored_makes_prefetch_plannable() {
    let bpb = 512usize;
    let mut l2 = L2HostHiCache::new(4 * bpb, bpb);
    let hash = 0xABCDu64;
    let slot = l2.reserve_slot_for_restore(0).unwrap();
    l2.register_restored(hash, slot, true, 42, 7, 2);

    assert!(l2.contains(hash));
    assert_eq!(l2.slot_of(hash), Some(slot));
    assert!(l2.has_gdn_snapshot(hash));
    assert_eq!(
        l2.dcp_shard_of(hash),
        Some(2),
        "the persisted DCP shard must be passed through onto the entry"
    );
    let op = l2
        .plan_prefetch(hash, 7, Some(3))
        .expect("restored L2 entry must be prefetch-plannable");
    assert_eq!(
        op,
        HiCachePrefetchOp {
            block_hash: hash,
            l2_slot_id: slot,
            dst_l1_block_id: 7,
            dst_gdn_snapshot_slot: Some(3),
        }
    );

    let snapshot = l2.snapshot_l2();
    assert_eq!(snapshot.len(), 1);
    assert_eq!(snapshot[0].slot_id, slot);
    assert!(snapshot[0].has_gdn);
    assert_eq!(
        snapshot[0].last_tick, 43,
        "restored last_tick seeds the clock and prefetch advances it"
    );
    assert_eq!(
        snapshot[0].hit_count, 8,
        "restored freq_estimate seeds hit_count (7) and prefetch adds one"
    );

    // Duplicate registration is idempotent: the existing entry wins and the extra reserved
    // slot is recycled instead of leaking. A lower replayed heat (1 < 8) never lowers it.
    let duplicate_slot = l2.reserve_slot_for_restore(0).unwrap();
    l2.register_restored(hash, duplicate_slot, false, 99, 1, 0);
    assert_eq!(l2.l2_blocks_stored(), 1);
    let after_dup = l2.snapshot_l2();
    assert_eq!(after_dup.len(), 1);
    assert_eq!(after_dup[0].slot_id, slot);
    assert_eq!(after_dup[0].last_tick, 43);
    assert!(after_dup[0].has_gdn);
    assert_eq!(
        after_dup[0].hit_count, 8,
        "a lower replayed freq_estimate must not lower the live counter"
    );
    assert_eq!(
        l2.reserve_slot_for_restore(0),
        Some(duplicate_slot),
        "recycled duplicate slot must be reusable"
    );
    l2.register_restored(hash, slot, false, 99, 20, 0);
    assert_eq!(
        l2.snapshot_l2()[0].hit_count,
        20,
        "a higher replayed freq_estimate must raise the live counter (max write)"
    );

    // Saved ticks drive LRU order after restore: the older restored entry is evicted first.
    let mut ordered = L2HostHiCache::new(2 * bpb, bpb);
    let newer_slot = ordered.reserve_slot_for_restore(0).unwrap();
    ordered.register_restored(0x20, newer_slot, false, 50, 0, 0);
    let older_slot = ordered.reserve_slot_for_restore(0).unwrap();
    ordered.register_restored(0x10, older_slot, false, 10, 0, 0);
    assert_eq!(
        ordered
            .snapshot_l2()
            .iter()
            .map(|r| r.last_tick)
            .collect::<Vec<_>>(),
        vec![10, 50],
        "snapshot keeps per-entry saved ticks"
    );
    let replacement = ordered.reserve_slot_for_restore(0).unwrap();
    assert_eq!(replacement, older_slot);
    assert!(!ordered.contains(0x10), "older restored entry is LRU");
    assert!(ordered.contains(0x20));
}

#[test]
fn register_restored_respects_byte_budget() {
    let bpb = 1024usize;
    let mut l2 = L2HostHiCache::new(bpb, bpb);
    assert_eq!(
        l2.reserve_slot_for_restore(1),
        None,
        "reserved bytes plus extra bytes must fit in max_bytes"
    );
    assert_eq!(l2.reserve_slot_for_restore(0), Some(0));
    assert_eq!(
        l2.reserve_slot_for_restore(0),
        None,
        "an unregistered reservation consumes the only slot"
    );
    l2.register_restored(0x51, 0, false, 1, 0, 0);

    assert_eq!(
        l2.reserve_slot_for_restore(bpb),
        None,
        "extra bytes beyond capacity must fail the reservation"
    );
    assert!(
        l2.contains(0x51),
        "a failed reservation must not evict live entries"
    );
    assert_eq!(l2.l2_bytes_used(), bpb);

    let mut zero_budget = L2HostHiCache::new(0, bpb);
    assert_eq!(zero_budget.max_slots(), 0);
    assert_eq!(zero_budget.reserve_slot_for_restore(0), None);

    // Under budget pressure, a valid reservation evicts the LRU entry without emitting DMA.
    let mut full = L2HostHiCache::new(2 * bpb, bpb);
    full.record_evict(0x1, 0, None, None).unwrap();
    full.record_evict(0x2, 1, None, None).unwrap();
    assert_eq!(full.l2_blocks_stored(), 2);
    let recycled = full.reserve_slot_for_restore(0).unwrap();
    assert_eq!(full.l2_blocks_stored(), 1);
    assert!(
        !full.contains(0x1),
        "LRU entry must be evicted to make room"
    );
    assert!(full.contains(0x2));
    full.register_restored(0x3, recycled, false, 10, 0, 0);
    assert_eq!(full.l2_blocks_stored(), 2);
    assert_eq!(full.l2_bytes_used(), 2 * bpb);

    // extra_bytes declared at reservation time is charged to l2_bytes_used after registration.
    let mut tracked = L2HostHiCache::new(3 * bpb, bpb);
    let tracked_slot = tracked.reserve_slot_for_restore(bpb).unwrap();
    tracked.register_restored(0x77, tracked_slot, true, 10, 0, 0);
    assert_eq!(
        tracked.l2_bytes_used(),
        2 * bpb,
        "registration must charge bytes_per_block + extra_bytes"
    );
    let pin = tracked.plan_prefetch(0x77, 0, None).unwrap();
    assert_eq!(
        tracked.reserve_slot_for_restore(bpb),
        None,
        "charged extra_bytes must constrain later reservations"
    );
    assert!(tracked.contains(0x77));
    assert_eq!(tracked.l2_bytes_used(), 2 * bpb);
    tracked.unpin_prefetch_ops(&[pin]);

    // Eviction uses the charged total (bpb + extra), so pressure from the extra bytes evicts
    // the restored entry even though two KV blocks alone would have fit.
    let mut evicting = L2HostHiCache::new(3 * bpb, bpb);
    let restored_slot = evicting.reserve_slot_for_restore(bpb).unwrap();
    evicting.register_restored(0x77, restored_slot, true, 10, 0, 0);
    evicting.record_evict(0xAA, 0, None, None).unwrap();
    assert_eq!(evicting.l2_bytes_used(), 3 * bpb);
    assert_eq!(
        evicting.reserve_slot_for_restore(0),
        Some(restored_slot),
        "oldest restored entry is evicted to satisfy budget"
    );
    assert!(!evicting.contains(0x77));
    assert!(evicting.contains(0xAA));
    assert_eq!(evicting.l2_bytes_used(), bpb);
}

#[test]
fn register_restored_does_not_emit_dma_ops() {
    let bpb = 1024usize;
    let mut pool = PagedKvPool::new(4, 4, true);
    pool.enable_hicache(8 * bpb, bpb);
    let hash = 0xDEAD_BEEFu64;

    let slot = {
        let l2 = pool
            .hicache_mut()
            .expect("hicache must be enabled on the pool");
        let slot = l2.reserve_slot_for_restore(0).unwrap();
        l2.register_restored(hash, slot, true, 77, 0, 0);
        slot
    };

    assert!(
        pool.take_evict_ops().is_empty(),
        "restore registration must not queue L1->L2 DMA eviction ops"
    );
    assert!(
        pool.take_prefetch_ops().is_empty(),
        "restore registration must not queue L2->L1 DMA prefetch ops"
    );
    assert!(pool.hicache().unwrap().contains(hash));

    // The restored entry is plannable, but planning returns the op directly and still queues
    // no DMA onto the pool's pending vectors.
    let op = pool
        .hicache_mut()
        .unwrap()
        .plan_prefetch(hash, 2, Some(5))
        .expect("restored hash must be prefetch-plannable");
    assert_eq!(op.l2_slot_id, slot);
    assert!(pool.take_prefetch_ops().is_empty());
    assert!(pool.take_evict_ops().is_empty());
}

#[test]
fn record_evict_after_restore_replaces_reserved_extra_bytes() {
    let bpb = 1024usize;
    let mut l2 = L2HostHiCache::new(2 * bpb, bpb);
    let slot = l2.reserve_slot_for_restore(bpb).unwrap();
    l2.register_restored(0x99, slot, true, 1, 0, 0);
    assert_eq!(l2.l2_bytes_used(), 2 * bpb);

    let payload = vec![0xCD; bpb];
    let op = l2
        .record_evict(0x99, 3, Some(11), Some(payload.clone()))
        .expect("existing restored entry update must emit the GDN evict op");
    assert_eq!(op.block_hash, 0x99);
    assert_eq!(op.l2_slot_id, slot);
    assert_eq!(op.gdn_snapshot_slot, Some(11));
    assert_eq!(
        l2.l2_bytes_used(),
        2 * bpb,
        "reserved extra bytes must be replaced, not stacked on the payload"
    );
    assert!(l2.l2_bytes_used() <= l2.max_bytes());
    assert_eq!(l2.gdn_payload(0x99), Some(payload.as_slice()));
    assert_eq!(l2.gdn_snapshot_slot(0x99), Some(11));
    assert_eq!(l2.remove(0x99), Some(slot));
    assert_eq!(l2.l2_bytes_used(), 0);
}

#[test]
fn attach_gdn_payload_after_restore_does_not_double_count() {
    let bpb = 1024usize;
    let mut l2 = L2HostHiCache::new(2 * bpb, bpb);
    let slot = l2.reserve_slot_for_restore(bpb).unwrap();
    l2.register_restored(0x88, slot, true, 1, 0, 0);
    assert_eq!(l2.l2_bytes_used(), 2 * bpb);

    let payload = vec![0xAB; bpb];
    assert!(
        l2.attach_gdn_snapshot(0x88, 9, Some(payload.clone())),
        "mounting a payload replaces the reserved extra bytes without eviction"
    );
    assert_eq!(l2.gdn_payload(0x88), Some(payload.as_slice()));
    assert_eq!(l2.gdn_snapshot_slot(0x88), Some(9));
    assert_eq!(
        l2.l2_bytes_used(),
        2 * bpb,
        "total_bytes must count the GDN payload once"
    );
    assert_eq!(l2.remove(0x88), Some(slot));
    assert_eq!(l2.l2_bytes_used(), 0);
}

#[test]
fn restored_gdn_entry_emits_d2h_op_when_gdn_slot_arrives() {
    let bpb = 1024usize;
    let mut pool = PagedKvPool::new(4, 4, true);
    pool.enable_hicache(8 * bpb, bpb);
    let hash = 0x1234u64;

    let slot = {
        let l2 = pool.hicache_mut().unwrap();
        let slot = l2.reserve_slot_for_restore(0).unwrap();
        l2.register_restored(hash, slot, true, 5, 0, 0);
        assert!(l2.has_gdn_snapshot(hash));
        assert!(
            !l2.has_live_gdn_slot(hash),
            "metadata-only restored GDN entry has no live host slot yet"
        );
        slot
    };
    assert!(pool.take_evict_ops().is_empty());

    assert!(pool.attach_evicted_gdn_snapshot(hash, 7, None));
    let ops = pool.take_evict_ops();
    assert_eq!(
        ops.len(),
        1,
        "attaching a new GPU GDN slot to a restored entry must emit a GDN-only D2H op"
    );
    assert_eq!(ops[0].block_hash, hash);
    assert_eq!(ops[0].l1_block_id, HICACHE_SKIP_KV_EVICT_L1_BLOCK);
    assert_eq!(ops[0].l2_slot_id, slot);
    assert_eq!(ops[0].gdn_snapshot_slot, Some(7));
    assert_eq!(pool.hicache().unwrap().gdn_snapshot_slot(hash), Some(7));
    assert!(pool.hicache().unwrap().has_live_gdn_slot(hash));
    assert!(pool.take_prefetch_ops().is_empty());
}

#[test]
fn l2_heat_roundtrips_through_the_persist_index_value_by_value() {
    let bpb = 1024usize;
    let dir = TestDir::new("l2-heat-index-roundtrip");
    let mut l2 = L2HostHiCache::new(4 * bpb, bpb);
    l2.record_evict(0xA001, 0, None, None).unwrap();
    l2.record_evict(0xB001, 1, None, None).unwrap();
    // Real heat: three prefetch hits on the hot entry, none on the cold one.
    for dst in 0..3usize {
        let op = l2.plan_prefetch(0xA001, dst, None).unwrap();
        l2.unpin_prefetch_ops(&[op]);
    }

    let manifest = build_save_manifest(&[], &[], &l2.snapshot_l2(), 16, bpb as u64, 0);
    let records: Vec<IndexRecord> = manifest
        .entries
        .iter()
        .map(|entry| IndexRecord {
            name: format!("{:016x}", entry.terminal_hash),
            token_count: entry.token_count,
            bytes: bpb as u64,
            last_tick: entry.last_tick,
            tier: entry.tier,
            fingerprint: 0,
            freq_estimate: entry.freq_estimate,
            dcp_shard: entry.dcp_shard,
        })
        .collect();
    write_index(dir.path(), &records).unwrap();

    let got = read_index(dir.path()).unwrap();
    let hot = got.iter().find(|r| r.name == "000000000000a001").unwrap();
    let cold = got.iter().find(|r| r.name == "000000000000b001").unwrap();
    assert_eq!(
        hot.freq_estimate, 3,
        "hot entry heat must round-trip exactly"
    );
    assert_eq!(cold.freq_estimate, 0, "cold entry must stay cold");

    // Replaying the index into a fresh pool restores the entry heat (no re-warming needed).
    let mut revived = L2HostHiCache::new(4 * bpb, bpb);
    for record in &got {
        let slot = revived.reserve_slot_for_restore(0).unwrap();
        revived.register_restored(
            u64::from_str_radix(&record.name, 16).unwrap(),
            slot,
            false,
            record.last_tick,
            record.freq_estimate,
            record.dcp_shard,
        );
    }
    let hits: std::collections::HashMap<u64, u64> = revived
        .hot_entries()
        .into_iter()
        .map(|(hash, _, hits)| (hash, hits))
        .collect();
    assert_eq!(hits[&0xA001], 3);
    assert_eq!(hits[&0xB001], 0);
}

#[test]
fn restored_hot_entry_outlives_cold_entry_under_real_eviction() {
    let bpb = 1024usize;
    let mut l2 = L2HostHiCache::new(3 * bpb, bpb);
    // Restore a hot entry (saved heat 9, recent tick 90) and a cold one (heat 0, tick 5),
    // then fill the pool so the next eviction runs the real `evict_one_lru` path.
    let hot_slot = l2.reserve_slot_for_restore(0).unwrap();
    l2.register_restored(0xE071, hot_slot, false, 90, 9, 0);
    let cold_slot = l2.reserve_slot_for_restore(0).unwrap();
    l2.register_restored(0xC01D, cold_slot, false, 5, 0, 0);
    l2.record_evict(0xF1E1, 7, None, None).unwrap();
    assert_eq!(l2.l2_blocks_stored(), 3);

    let op = l2
        .record_evict(0xF2E2, 8, None, None)
        .expect("pool pressure must evict, not refuse");
    assert_eq!(op.block_hash, 0xF2E2);
    assert!(
        l2.contains(0xE071),
        "restored hot entry must not be the first victim"
    );
    assert!(
        !l2.contains(0xC01D),
        "restored cold entry (oldest saved tick) must be evicted first"
    );
    assert_eq!(l2.metrics().l2_evictions, 1);

    // Next pressure takes the older restored hot entry before the freshly evicted blocks.
    l2.record_evict(0xF3E3, 9, None, None).unwrap();
    assert!(!l2.contains(0xE071));
    assert!(l2.contains(0xF1E1));
    assert!(l2.contains(0xF2E2));
}

#[test]
fn restored_gdn_entries_count_toward_the_cap_and_balance_on_removal() {
    let bpb = 1024usize;
    let mut l2 = L2HostHiCache::new(8 * bpb, bpb);
    l2.set_max_gdn_snapshots(4);

    // Port P3 (ledger ①): a restored GDN entry claims one host GDN buffer, so it must
    // count toward `gdn_snapshot_count` exactly like a live snapshot, keeping the
    // `remove`/`evict_one_lru` decrements balanced against the engine's
    // `alloc_or_reuse_gdn_buf` cap.
    let mut slots = Vec::new();
    for (i, hash) in [0xA1u64, 0xA2, 0xA3, 0xA4].into_iter().enumerate() {
        let slot = l2.reserve_slot_for_restore(bpb).unwrap();
        l2.register_restored(hash, slot, true, 10 + i as u64, 0, 0);
        slots.push(slot);
    }
    assert_eq!(
        l2.gdn_snapshot_count(),
        4,
        "restored GDN entries must count toward the host snapshot cap"
    );

    // Duplicate registration never double-counts the restored GDN claim.
    let dup_slot = l2.reserve_slot_for_restore(bpb).unwrap();
    l2.register_restored(0xA1, dup_slot, true, 99, 0, 0);
    assert_eq!(
        l2.gdn_snapshot_count(),
        4,
        "duplicate registration is idempotent"
    );

    // Ledger balance: removing every GDN entry lands the count exactly on zero.
    for hash in [0xA1u64, 0xA2, 0xA3, 0xA4] {
        l2.remove(hash);
    }
    assert_eq!(
        l2.gdn_snapshot_count(),
        0,
        "registrations (+) and removals (-) must balance to zero"
    );
}

#[test]
fn over_cap_restored_gdn_registrations_strip_oldest_with_drop_op_and_free_extra_bytes() {
    let bpb = 1024usize;
    let mut l2 = L2HostHiCache::new(8 * bpb, bpb);
    l2.set_max_gdn_snapshots(2);

    let mut slots = Vec::new();
    for (i, hash) in [0xB1u64, 0xB2, 0xB3].into_iter().enumerate() {
        let slot = l2.reserve_slot_for_restore(bpb).unwrap();
        l2.register_restored(hash, slot, true, 10 + i as u64, 0, 0);
        slots.push(slot);
    }

    // The third restored GDN claim trips the cap: the oldest (0xB1) is stripped to
    // KV-only, mirroring what the engine LRU does to its host buffer.
    assert_eq!(l2.gdn_snapshot_count(), 2, "cap must hold at 2");
    assert!(
        !l2.has_gdn_snapshot(0xB1),
        "oldest restored GDN must be stripped"
    );
    assert!(l2.has_gdn_snapshot(0xB2));
    assert!(l2.has_gdn_snapshot(0xB3));

    let drops = l2.take_pending_gdn_drops();
    assert_eq!(drops.len(), 1, "exactly one explicit drop directive");
    assert_eq!(drops[0].block_hash, 0xB1);
    assert_eq!(drops[0].l2_slot_id, slots[0]);
    assert_eq!(
        drops[0].l1_block_id,
        crate::hicache::HICACHE_DROP_GDN_ONLY_L1_BLOCK,
    );

    // Stripping a restored entry must also release its reserved GDN extra bytes.
    assert_eq!(
        l2.l2_bytes_used(),
        5 * bpb,
        "stripped entry keeps only its KV bytes (bpb + 2 * 2bpb)"
    );

    // Ledger balance after a strip: the stripped entry no longer decrements on removal.
    l2.remove(0xB1);
    assert_eq!(
        l2.gdn_snapshot_count(),
        2,
        "stripped entry must not double-decrement"
    );
    l2.remove(0xB2);
    l2.remove(0xB3);
    assert_eq!(l2.gdn_snapshot_count(), 0);
    assert_eq!(l2.l2_bytes_used(), 0);
}

#[test]
fn restored_gdn_lockstep_keeps_every_counted_entry_backed_by_a_host_buffer() {
    // The engine-side failure mode (port P3 ledger ①): the metadata cap and the engine's
    // `alloc_or_reuse_gdn_buf` LRU are the SAME cap on the SAME FIFO order, so whenever
    // the engine reclaims the oldest host buffer, the metadata must strip exactly that
    // entry in the same step — otherwise a later prefetch hit (dst_gdn_snapshot_slot
    // `Some`) would hit the "missing host GDN snapshot" bail.
    let bpb = 1024usize;
    let cap = 2usize;
    let mut l2 = L2HostHiCache::new(8 * bpb, bpb);
    l2.set_max_gdn_snapshots(cap);

    let mut engine_bufs: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let mut engine_order: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
    let mut engine_fill = |slot: usize| -> Option<usize> {
        engine_bufs.insert(slot);
        engine_order.push_back(slot);
        if engine_order.len() > cap {
            let reclaimed = engine_order.pop_front()?;
            engine_bufs.remove(&reclaimed);
            return Some(reclaimed);
        }
        None
    };

    for (i, hash) in [0xC1u64, 0xC2, 0xC3].into_iter().enumerate() {
        let slot = l2.reserve_slot_for_restore(bpb).unwrap();
        l2.register_restored(hash, slot, true, 10 + i as u64, 0, 0);
        let reclaimed_last = engine_fill(slot);
        // The metadata drop directive must name exactly the buffer the engine reclaimed.
        let drops = l2.take_pending_gdn_drops();
        assert_eq!(
            drops.iter().map(|op| op.l2_slot_id).collect::<Vec<_>>(),
            reclaimed_last.into_iter().collect::<Vec<_>>(),
            "metadata drop and engine LRU reclaim must stay in lockstep (step {i})"
        );
    }

    // Prefetch-reachability invariant: every entry the metadata still advertises as
    // GDN-carrying must have a live engine-side host buffer.
    for record in l2.snapshot_l2() {
        if record.has_gdn {
            assert!(
                engine_bufs.contains(&record.slot_id),
                "hash {:#x} claims GDN but its host buffer {:#?} was reclaimed",
                record.block_hash,
                record.slot_id
            );
        }
    }
    assert_eq!(l2.gdn_snapshot_count(), 2);
}

#[test]
fn duplicate_restore_registration_keeps_the_live_dcp_shard() {
    // Port P3 review D: `freq_estimate` is monotone heat, so the duplicate path max-writes
    // it; `dcp_shard` is a placement IDENTITY (same content hash under the same fingerprint
    // ⇒ same owning shard), so the live registration wins deterministically — a differing
    // replayed shard signals archive corruption and must never silently re-shard a live
    // entry whose bytes the engine already placed elsewhere.
    let bpb = 1024usize;
    let mut l2 = L2HostHiCache::new(4 * bpb, bpb);
    let slot = l2.reserve_slot_for_restore(0).unwrap();
    l2.register_restored(0xD1, slot, false, 10, 3, 1);
    let dup_slot = l2.reserve_slot_for_restore(0).unwrap();
    l2.register_restored(0xD1, dup_slot, false, 99, 1, 2);

    let snapshot = l2.snapshot_l2();
    assert_eq!(snapshot.len(), 1);
    assert_eq!(
        snapshot[0].dcp_shard, 1,
        "the live (first) dcp_shard must win on duplicate registration"
    );
    assert_eq!(snapshot[0].hit_count, 3, "heat still merges by max");
    assert_eq!(l2.dcp_shard_of(0xD1), Some(1));
}

#[test]
fn restored_freq_ranks_hot_above_cold_in_digest() {
    let bpb = 512usize;
    let mut pool = PagedKvPool::new(4, 4, true);
    pool.enable_hicache(4 * bpb, bpb);
    // Same saved tick, different saved heat: the replayed freq alone decides the order that
    // `radix_digest` publishes to the router affinity table.
    let cold_slot = pool
        .hicache_mut()
        .unwrap()
        .reserve_slot_for_restore(0)
        .unwrap();
    pool.hicache_mut()
        .unwrap()
        .register_restored(0xAAAA, cold_slot, false, 50, 0, 0);
    let hot_slot = pool
        .hicache_mut()
        .unwrap()
        .reserve_slot_for_restore(0)
        .unwrap();
    pool.hicache_mut()
        .unwrap()
        .register_restored(0xBBBB, hot_slot, false, 50, 9, 0);

    assert_eq!(
        pool.hicache().unwrap().hot_hashes(2),
        vec![0xBBBB, 0xAAAA],
        "restored freq_estimate must rank the hot entry first at equal recency"
    );
    assert_eq!(
        pool.radix_digest(2),
        vec![0xBBBB, 0xAAAA],
        "the router-facing digest must lead with the restored hot entry"
    );
}
