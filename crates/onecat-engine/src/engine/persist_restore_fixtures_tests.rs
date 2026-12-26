// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Shared fixtures for the RESTOREALL orchestration test files: save-to-dir
// helpers, snapshot builders and the restore request/scheduler factories. Mounted as
// `engine::persist::restore_fixtures` (test-only); the flows live in `persist_restore_tests.rs`
// and `persist_restore_extra_tests.rs`.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use onecat_kv::PrefixKey;
use onecat_kv::hicache::L2EntryRecord;
use onecat_kv::persist::build_save_manifest;
use onecat_kv::prefix_state::{CheckpointRecord, CheckpointTier};
use onecat_kv::unified_radix::RadixPathRecord;

use super::super::persist_restore::PersistRestoreRequest;
use super::super::single_node_persist::execute_persist_save_workers;
use super::super::types::SchedulerRebuildConfig;
use super::AdaptiveCounters;
use super::persist_harness::*;
use super::restore_fakes::*;
use crate::scheduler::{ContinuousScheduler, PersistSnapshot};
use std::sync::Mutex;

// ---------------------------------------------------------------------------
// Shared fixtures.
// ---------------------------------------------------------------------------

pub(super) fn restore_request_for(dir: &Path, per_entry_limit: Duration) -> PersistRestoreRequest {
    PersistRestoreRequest {
        dir: dir.to_path_buf(),
        fingerprint: TEST_FINGERPRINT,
        block_size: 4,
        per_entry_limit,
        deadline: Instant::now() + Duration::from_secs(30),
    }
}

/// Scheduler with every restore target tier live: 32 free L1 blocks, 8 free hybrid GDN slots
/// (`[8..16)`) and a ~10 MiB L2 HiCache budget.
pub(super) fn restore_sched() -> ContinuousScheduler {
    let cfg = SchedulerRebuildConfig {
        has_gdn: true,
        hicache_cpu_gb: 0.01,
        ..test_sched_cfg(false)
    };
    cfg.build(32, 8, 8, 8, 0, 0, KV_BYTES_PER_BLOCK, GDN_BYTES_PER_SLOT)
}

pub(super) fn save_to_dir(dir: &Path, snapshot: &PersistSnapshot) {
    save_to_dir_world(dir, snapshot, 2);
}

pub(super) fn save_to_dir_world(dir: &Path, snapshot: &PersistSnapshot, world: usize) {
    let request = request_for(dir, Duration::from_secs(10));
    let ranks = vec![HashSet::new(); world];
    let (txs, rxs, handles, _records) = spawn_save_workers(ranks);
    let report = execute_persist_save_workers(
        &txs,
        &rxs,
        snapshot,
        &request,
        &FixedProbe {
            disk: None,
            ram: None,
        },
    )
    .expect("save must succeed");
    assert!(
        report.skipped.is_empty(),
        "save skipped: {:?}",
        report.skipped
    );
    shutdown_save_workers(&txs, handles);
}

/// One L1 radix path whose 2-block hash chain is REAL (`PrefixKey::from_tokens`), so a restored
/// adopt is hit-testable by the same tokens, plus one checkpoint mounted on the first key.
pub(super) fn snapshot_real_chain_with_checkpoint() -> PersistSnapshot {
    let tokens: Vec<i32> = (1..=9).collect();
    let keys = PrefixKey::from_tokens(&tokens[..8], 4).block_hashes;
    let paths = vec![RadixPathRecord {
        keys: keys.clone(),
        blocks: vec![0, 1],
        last_tick: 10,
    }];
    let checkpoints = vec![CheckpointRecord {
        block_hash: keys[0],
        token_count: 4,
        tier: CheckpointTier::Endpoint,
        is_fork: false,
        hit_count: 2,
        last_tick: 8,
    }];
    let mut gdn_slots = HashMap::new();
    gdn_slots.insert(keys[0], 3i32);
    PersistSnapshot {
        manifest: build_save_manifest(
            &paths,
            &checkpoints,
            &[],
            4,
            KV_BYTES_PER_BLOCK as u64,
            GDN_BYTES_PER_SLOT as u64,
        ),
        checkpoints,
        adaptive: AdaptiveCounters::default(),
        kv_bytes_per_block: KV_BYTES_PER_BLOCK as u64,
        state_bytes_per_slot: GDN_BYTES_PER_SLOT as u64,
        gdn_slots,
    }
}

pub(super) fn snapshot_two_l1_paths() -> PersistSnapshot {
    let paths = vec![
        RadixPathRecord {
            keys: vec![HASH_A1, HASH_A2],
            blocks: vec![0, 1],
            last_tick: 10,
        },
        RadixPathRecord {
            keys: vec![HASH_B1, HASH_B2],
            blocks: vec![2, 3],
            last_tick: 15,
        },
    ];
    PersistSnapshot {
        manifest: build_save_manifest(&paths, &[], &[], 4, KV_BYTES_PER_BLOCK as u64, 0),
        checkpoints: Vec::new(),
        adaptive: AdaptiveCounters::default(),
        kv_bytes_per_block: KV_BYTES_PER_BLOCK as u64,
        state_bytes_per_slot: 0,
        gdn_slots: HashMap::new(),
    }
}

pub(super) fn snapshot_l2_only(adaptive: AdaptiveCounters, with_gdn: bool) -> PersistSnapshot {
    let l2 = vec![L2EntryRecord {
        block_hash: HASH_C,
        slot_id: 5,
        last_tick: 20,
        hit_count: 3,
        has_gdn: with_gdn,
        // Non-zero shard: restore tests pin the index v2 `dcp_shard` pass-through end to end.
        dcp_shard: 1,
    }];
    // A checkpoint mounted on the L2 hash is what makes the save emit the GDN host segment.
    let checkpoints: Vec<CheckpointRecord> = if with_gdn {
        vec![CheckpointRecord {
            block_hash: HASH_C,
            token_count: 4,
            tier: CheckpointTier::Endpoint,
            is_fork: false,
            hit_count: 1,
            last_tick: 18,
        }]
    } else {
        Vec::new()
    };
    PersistSnapshot {
        manifest: build_save_manifest(
            &[],
            &checkpoints,
            &l2,
            4,
            KV_BYTES_PER_BLOCK as u64,
            if with_gdn {
                GDN_BYTES_PER_SLOT as u64
            } else {
                0
            },
        ),
        checkpoints,
        adaptive,
        kv_bytes_per_block: KV_BYTES_PER_BLOCK as u64,
        state_bytes_per_slot: if with_gdn {
            GDN_BYTES_PER_SLOT as u64
        } else {
            0
        },
        gdn_slots: HashMap::new(),
    }
}

pub(super) fn h2d_count(logs: &[Arc<Mutex<SinkLog>>]) -> usize {
    logs.iter().map(|log| log.lock().unwrap().h2d.len()).sum()
}

/// `count` GDN-carrying L2 entries with distinct, strictly descending `last_tick`s
/// (hottest = `0xC000_0000_0000_0001`, tick 100) so the restore plan order is fully
/// deterministic for the host GDN buffer cap-gate test (port P3).
pub(super) fn snapshot_l2_gdn_many(count: usize) -> PersistSnapshot {
    let mut l2 = Vec::new();
    let mut checkpoints = Vec::new();
    for i in 0..count {
        let block_hash = 0xC000_0000_0000_0001u64 + i as u64;
        let last_tick = (100 - i) as u64;
        l2.push(L2EntryRecord {
            block_hash,
            slot_id: i,
            last_tick,
            hit_count: 0,
            has_gdn: true,
            dcp_shard: 0,
        });
        // A checkpoint mounted on the L2 hash is what makes the save emit the GDN segment.
        checkpoints.push(CheckpointRecord {
            block_hash,
            token_count: 4,
            tier: CheckpointTier::Endpoint,
            is_fork: false,
            hit_count: 0,
            last_tick,
        });
    }
    PersistSnapshot {
        manifest: build_save_manifest(
            &[],
            &checkpoints,
            &l2,
            4,
            KV_BYTES_PER_BLOCK as u64,
            GDN_BYTES_PER_SLOT as u64,
        ),
        checkpoints,
        adaptive: AdaptiveCounters::default(),
        kv_bytes_per_block: KV_BYTES_PER_BLOCK as u64,
        state_bytes_per_slot: GDN_BYTES_PER_SLOT as u64,
        gdn_slots: HashMap::new(),
    }
}
