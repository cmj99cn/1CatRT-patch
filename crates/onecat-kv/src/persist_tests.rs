// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM — Unit tests for prefix-cache persistence (format, index, fingerprint, plan).

use super::*;

use crate::block_pool::PagedKvPool;
use crate::hicache::{
    HICACHE_SKIP_KV_EVICT_L1_BLOCK, HiCachePrefetchOp, L2EntryRecord, L2HostHiCache,
};
use crate::prefix_state::{CheckpointRecord, CheckpointTier, HybridPrefixCache, HybridStateKind};
use crate::unified_radix::{PrefixKey, UnifiedRadixCache};

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

struct TestDir {
    path: PathBuf,
}

impl TestDir {
    fn new(tag: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "onecat-persist-test-{}-{}-{}-{}",
            tag,
            std::process::id(),
            seq,
            nanos
        ));
        fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::set_permissions(&self.path, fs::Permissions::from_mode(0o700));
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn sample_header(payload_len: u64) -> EntryHeader {
    EntryHeader {
        version: FORMAT_VERSION,
        rank: 1,
        world_size: 2,
        block_size: 16,
        tier: Tier::L2,
        kv_bytes_per_block: 16,
        state_bytes_per_slot: 8,
        fingerprint: 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210,
        token_count: 48,
        block_count: 3,
        state_slot_count: 1,
        payload_bytes: payload_len,
    }
}

fn sample_payload() -> Vec<u8> {
    let header = sample_header(0);
    let len = (header.block_count * header.kv_bytes_per_block
        + header.state_slot_count * header.state_bytes_per_slot) as usize;
    (0..len)
        .map(|i| (i as u8).wrapping_mul(3).wrapping_add(7))
        .collect()
}

fn assert_header_eq(got: &EntryHeader, want: &EntryHeader) {
    assert_eq!(got.version, want.version);
    assert_eq!(got.rank, want.rank);
    assert_eq!(got.world_size, want.world_size);
    assert_eq!(got.block_size, want.block_size);
    assert_eq!(got.tier, want.tier);
    assert_eq!(got.kv_bytes_per_block, want.kv_bytes_per_block);
    assert_eq!(got.state_bytes_per_slot, want.state_bytes_per_slot);
    assert_eq!(got.fingerprint, want.fingerprint);
    assert_eq!(got.token_count, want.token_count);
    assert_eq!(got.block_count, want.block_count);
    assert_eq!(got.state_slot_count, want.state_slot_count);
    assert_eq!(got.payload_bytes, want.payload_bytes);
}

#[test]
fn entry_roundtrip_preserves_header_and_payload() {
    let dir = TestDir::new("roundtrip");
    let path = dir.path().join("entry.bin");
    let payload = sample_payload();
    let header = sample_header(payload.len() as u64);

    let written = write_entry(&path, &header, &payload).unwrap();
    assert_eq!(
        written,
        (97 + payload.len() + 8) as u64,
        "write_entry returns total encoded byte count"
    );

    let raw = fs::read(&path).unwrap();
    assert_eq!(
        raw[8..12],
        FORMAT_VERSION.to_le_bytes(),
        "version directly follows the 8-byte magic"
    );
    assert_eq!(
        raw[20..24],
        header.block_size.to_le_bytes(),
        "block_size precedes tier"
    );
    assert_eq!(raw[24], 1, "tier(u8) directly follows block_size");

    let (got_header, got_payload, got_checksum) =
        read_entry(&path, header.rank, header.world_size).unwrap();
    assert_header_eq(&got_header, &header);
    assert_eq!(got_payload, payload);
    assert_eq!(got_checksum, checksum(&payload));
}

#[test]
fn entry_rejects_wrong_magic_and_version() {
    let dir = TestDir::new("magic-version");
    let payload = sample_payload();
    let header = sample_header(payload.len() as u64);
    let good_path = dir.path().join("good.bin");
    write_entry(&good_path, &header, &payload).unwrap();
    let bytes = fs::read(&good_path).unwrap();

    let mut bad_magic = bytes.clone();
    bad_magic[0] ^= 0xff;
    let magic_path = dir.path().join("magic.bin");
    fs::write(&magic_path, &bad_magic).unwrap();
    let err = read_entry(&magic_path, header.rank, header.world_size)
        .unwrap_err()
        .to_string();
    assert!(
        err.to_lowercase().contains("magic"),
        "unexpected error: {err}"
    );

    let mut bad_version = bytes;
    bad_version[8..12].copy_from_slice(&2u32.to_le_bytes());
    let version_path = dir.path().join("version.bin");
    fs::write(&version_path, &bad_version).unwrap();
    let err = read_entry(&version_path, header.rank, header.world_size)
        .unwrap_err()
        .to_string();
    assert!(
        err.to_lowercase().contains("version"),
        "unexpected error: {err}"
    );
}

#[test]
fn entry_rejects_truncated_payload_and_bad_checksum() {
    let dir = TestDir::new("truncated");
    let payload = sample_payload();
    let header = sample_header(payload.len() as u64);
    let good_path = dir.path().join("good.bin");
    write_entry(&good_path, &header, &payload).unwrap();
    let bytes = fs::read(&good_path).unwrap();

    let truncated_path = dir.path().join("truncated.bin");
    fs::write(&truncated_path, &bytes[..bytes.len() - 1]).unwrap();
    let err = read_entry(&truncated_path, header.rank, header.world_size)
        .unwrap_err()
        .to_string();
    assert!(
        err.to_lowercase().contains("checksum"),
        "unexpected error: {err}"
    );

    let mut corrupted = bytes;
    let payload_offset = 97;
    corrupted[payload_offset + 3] ^= 0x01;
    let bad_crc_path = dir.path().join("bad-crc.bin");
    fs::write(&bad_crc_path, &corrupted).unwrap();
    let err = read_entry(&bad_crc_path, header.rank, header.world_size)
        .unwrap_err()
        .to_string();
    assert!(
        err.to_lowercase().contains("checksum"),
        "unexpected error: {err}"
    );
}

#[test]
fn entry_name_is_hash_derived_and_path_safe() {
    assert_eq!(entry_name(0x534204491df96188), "534204491df96188");
    assert_eq!(
        entry_file_name(0x534204491df96188, 3),
        "534204491df96188.r3.bin"
    );
    assert!(!entry_file_name(0x534204491df96188, 0).contains('/'));
    assert!(!entry_file_name(0x534204491df96188, 0).contains(".."));

    let err = validate_persist_dir(Path::new("/tmp/pfx"))
        .unwrap_err()
        .to_string();
    assert!(err.contains("存档目录必须持久"), "unexpected error: {err}");
    assert!(
        err.contains("~/1catrt-prefix-cache"),
        "unexpected error: {err}"
    );
    assert!(validate_persist_dir(Path::new("/var/tmp/pfx")).is_err());
    assert!(validate_persist_dir(Path::new("/onecatrt-persist-ok")).is_ok());
}

#[test]
fn write_atomic_leaves_no_tmp_and_sets_0600() {
    let dir = TestDir::new("atomic");
    let path = dir.path().join("file.bin");
    write_atomic(&path, b"hello atomic").unwrap();

    assert_eq!(fs::read(&path).unwrap(), b"hello atomic");
    let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o600);
    let tmp_files: Vec<_> = fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .filter(|name| name.to_string_lossy().ends_with(".tmp"))
        .collect();
    assert!(tmp_files.is_empty(), "leftover tmp files: {tmp_files:?}");

    let subdir = dir.path().join("sub");
    ensure_dir(&subdir).unwrap();
    let dir_mode = fs::metadata(&subdir).unwrap().permissions().mode() & 0o777;
    assert_eq!(dir_mode, 0o700);

    let stale = dir.path().join("stale.tmp");
    fs::write(&stale, b"stale").unwrap();
    assert_eq!(cleanup_tmp(dir.path()).unwrap(), 1);
    assert!(!stale.exists());
    assert_eq!(cleanup_tmp(dir.path()).unwrap(), 0);
}

#[test]
fn write_atomic_keeps_old_file_on_write_failure() {
    let dir = TestDir::new("atomic-fail");
    let target = dir.path().join("keep.bin");
    fs::write(&target, b"old content").unwrap();
    fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o500)).unwrap();

    let result = write_atomic(&target, b"new content");
    assert!(result.is_err(), "write into read-only dir must fail");
    assert_eq!(fs::read(&target).unwrap(), b"old content");

    let tmp_files: Vec<_> = fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .filter(|name| name.to_string_lossy().ends_with(".tmp"))
        .collect();
    assert!(tmp_files.is_empty(), "leftover tmp files: {tmp_files:?}");
    fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o700)).unwrap();
}

fn sample_index_record(name_hash: u64, last_tick: u64, tier: Tier) -> IndexRecord {
    IndexRecord {
        name: entry_file_name(name_hash, 0),
        token_count: 32 + last_tick,
        bytes: 1024 + last_tick * 16,
        last_tick,
        tier,
        fingerprint: 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210,
    }
}

#[test]
fn index_missing_means_empty_cold_start() {
    let dir = TestDir::new("index-missing");
    assert_eq!(
        read_index(dir.path()).unwrap(),
        Vec::<IndexRecord>::new(),
        "missing index.bin must read as an empty cold-start index"
    );
    assert_eq!(index_path(dir.path()), dir.path().join("index.bin"));
}

#[test]
fn index_empty_roundtrip_writes_file() {
    let dir = TestDir::new("index-empty");
    write_index(dir.path(), &[]).unwrap();
    assert!(
        index_path(dir.path()).exists(),
        "writing an empty index must still create index.bin"
    );
    assert_eq!(read_index(dir.path()).unwrap(), Vec::<IndexRecord>::new());
}

#[test]
fn index_roundtrip_sorted_by_last_tick_desc() {
    let dir = TestDir::new("index-roundtrip");
    let mut records = vec![
        sample_index_record(0x1111, 10, Tier::L1),
        sample_index_record(0x3333, 30, Tier::L2),
        sample_index_record(0x2222, 20, Tier::L1),
    ];
    records[1].fingerprint = 0xffff_ffff_ffff_ffff_0000_0000_0000_0001;

    write_index(dir.path(), &records).unwrap();

    let got = read_index(dir.path()).unwrap();
    assert_eq!(got.len(), 3);
    let ticks: Vec<u64> = got.iter().map(|record| record.last_tick).collect();
    assert_eq!(ticks, vec![30, 20, 10], "index is stored most recent first");

    let mut expected = records;
    expected.sort_by_key(|record| std::cmp::Reverse(record.last_tick));
    assert_eq!(got, expected, "all record fields must round-trip");
}

#[test]
fn index_corruption_detected() {
    let dir = TestDir::new("index-corrupt");
    let records = vec![
        sample_index_record(0xaaaa, 5, Tier::L1),
        sample_index_record(0xbbbb, 7, Tier::L2),
    ];
    write_index(dir.path(), &records).unwrap();

    let path = index_path(dir.path());
    let mut bytes = fs::read(&path).unwrap();
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0x01;
    fs::write(&path, &bytes).unwrap();

    let err = read_index(dir.path()).unwrap_err().to_string();
    assert!(
        err.to_lowercase().contains("checksum"),
        "unexpected error: {err}"
    );
}

#[test]
fn index_rejects_unsupported_magic() {
    let dir = TestDir::new("index-magic");
    write_index(dir.path(), &[sample_index_record(0xcccc, 1, Tier::L1)]).unwrap();

    let path = index_path(dir.path());
    let mut bytes = fs::read(&path).unwrap();
    bytes[0] ^= 0xff;
    fs::write(&path, &bytes).unwrap();

    let err = read_index(dir.path()).unwrap_err().to_string();
    assert!(
        err.to_lowercase().contains("magic"),
        "unexpected error: {err}"
    );
}

#[test]
fn index_rejects_unsupported_version() {
    let dir = TestDir::new("index-version");
    write_index(dir.path(), &[sample_index_record(0xdddd, 2, Tier::L2)]).unwrap();

    let path = index_path(dir.path());
    let mut bytes = fs::read(&path).unwrap();
    bytes[8..12].copy_from_slice(&(FORMAT_VERSION + 1).to_le_bytes());
    fs::write(&path, &bytes).unwrap();

    let err = read_index(dir.path()).unwrap_err().to_string();
    assert!(
        err.to_lowercase().contains("version"),
        "unexpected error: {err}"
    );
}

#[test]
fn index_atomic_replace_keeps_previous_on_failure() {
    let dir = TestDir::new("index-atomic-fail");
    let old_records = vec![
        sample_index_record(0xeeee, 4, Tier::L1),
        sample_index_record(0xffff, 9, Tier::L2),
    ];
    write_index(dir.path(), &old_records).unwrap();
    let old_bytes = fs::read(index_path(dir.path())).unwrap();

    fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o500)).unwrap();
    let new_records = vec![sample_index_record(0x1234, 99, Tier::L2)];
    let result = write_index(dir.path(), &new_records);
    assert!(result.is_err(), "write into read-only dir must fail");

    assert_eq!(fs::read(index_path(dir.path())).unwrap(), old_bytes);
    let mut expected = old_records;
    expected.sort_by_key(|record| std::cmp::Reverse(record.last_tick));
    assert_eq!(read_index(dir.path()).unwrap(), expected);

    let tmp_files: Vec<_> = fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .filter(|name| name.to_string_lossy().ends_with(".tmp"))
        .collect();
    assert!(tmp_files.is_empty(), "leftover tmp files: {tmp_files:?}");
    fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o700)).unwrap();
}

fn sample_fingerprint_config() -> FingerprintConfig {
    FingerprintConfig {
        kv_codec: "fp16".to_string(),
        max_context: 32_768,
        block_size: 16,
        tp_size: 4,
        pp_size: 1,
        mtp_steps: 4,
        spec_dynamic: true,
        hicache_cpu_gb: 0.0,
        enable_prefix_cache: true,
        schedule_policy: "lpm".to_string(),
        radix_eviction_policy: "state_cost".to_string(),
        hybrid_checkpoints_level: "fork_endpoint".to_string(),
        enable_cudagraph: true,
    }
}

#[test]
fn weights_fingerprint_detects_same_size_content_swap() {
    let dir = TestDir::new("fingerprint-swap");
    let size = 4 * 1024 * 1024;
    let mut bytes = vec![0u8; size];
    for (index, byte) in bytes.iter_mut().enumerate() {
        *byte = (index % 251) as u8;
    }
    // Rewrite the same path so path identity cannot carry the difference.
    let path = dir.path().join("weights.bin");
    fs::write(&path, &bytes).unwrap();
    let before_fp = weights_fingerprint(&[(Role::MainWeights, &path)]).unwrap();
    let before_len = fs::metadata(&path).unwrap().len();

    // Middle sample point, outside both the first and last 1 MiB windows.
    let middle_swap_offset = 1024 * 1024 + (2 * 1024 * 1024) / 8 + 128;
    assert!(middle_swap_offset > 1024 * 1024);
    assert!(middle_swap_offset < size - 1024 * 1024);
    bytes[middle_swap_offset] ^= 0xff;
    fs::write(&path, &bytes).unwrap();

    let after_fp = weights_fingerprint(&[(Role::MainWeights, &path)]).unwrap();
    assert_eq!(
        before_len,
        fs::metadata(&path).unwrap().len(),
        "the swapped file must have identical size"
    );
    assert_ne!(
        before_fp, after_fp,
        "same-size content swap at a middle sample point must change the fingerprint"
    );
}

#[test]
fn weights_fingerprint_stable_across_calls() {
    let dir = TestDir::new("fingerprint-stable");
    let small = dir.path().join("tokenizer.json");
    let large = dir.path().join("model.safetensors");
    fs::write(&small, b"tiny tokenizer payload").unwrap();
    fs::write(&large, vec![7u8; 3 * 1024 * 1024]).unwrap();
    let files = [
        (Role::MainWeights, large.as_path()),
        (Role::Tokenizer, small.as_path()),
    ];

    let first = weights_fingerprint(&files).unwrap();
    let second = weights_fingerprint(&files).unwrap();
    assert_eq!(first, second, "fingerprint must be stable across calls");
}

#[test]
fn config_fingerprint_covers_kv_codec_and_topology() {
    let base = sample_fingerprint_config();
    let base_fp = config_fingerprint(&base);

    let mut codec = base.clone();
    codec.kv_codec = "int8".to_string();
    let codec_fp = config_fingerprint(&codec);

    let mut tp = base.clone();
    tp.tp_size = 8;
    let tp_fp = config_fingerprint(&tp);

    let mut context = base.clone();
    context.max_context = 65_536;
    let context_fp = config_fingerprint(&context);

    let fingerprints = [base_fp, codec_fp, tp_fp, context_fp];
    for i in 0..fingerprints.len() {
        for j in (i + 1)..fingerprints.len() {
            assert_ne!(
                fingerprints[i], fingerprints[j],
                "config fingerprints {i} and {j} must differ"
            );
        }
    }
}

#[test]
fn build_fingerprint_differs_for_different_backend_bytes() {
    let dir = TestDir::new("fingerprint-build");
    let exe = dir.path().join("onecat-test-exe");
    // Rewrite the same .so path (same size) so only content bytes can differ.
    let lib = dir.path().join("lib.so");
    fs::write(&exe, b"fake executable bytes").unwrap();
    fs::write(&lib, b"backend bytes version A").unwrap();
    let fp_a = build_fingerprint(&lib, &exe).unwrap();

    fs::write(&lib, b"backend bytes version B").unwrap();
    assert_eq!(
        fs::metadata(&lib).unwrap().len(),
        b"backend bytes version A".len() as u64,
        "the swapped backend library must have identical size"
    );
    let fp_b = build_fingerprint(&lib, &exe).unwrap();
    assert_ne!(
        fp_a, fp_b,
        "different backend library bytes must produce different build fingerprints"
    );
}

#[test]
fn combined_fingerprint_changes_when_any_part_changes() {
    let w = 0x1111_2222_3333_4444_5555_6666_7777_8888;
    let c = 0x9999_aaaa_bbbb_cccc_dddd_eeee_ffff_0001;
    let b = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210;

    let base = combine(w, c, b);
    assert_eq!(base, combine(w, c, b), "combine must be deterministic");
    assert_ne!(base, combine(w ^ 1, c, b), "weights part must matter");
    assert_ne!(base, combine(w, c ^ 1, b), "config part must matter");
    assert_ne!(base, combine(w, c, b ^ 1), "build part must matter");
}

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
    l2.register_restored(hash, slot, true, 42);

    assert!(l2.contains(hash));
    assert_eq!(l2.slot_of(hash), Some(slot));
    assert!(l2.has_gdn_snapshot(hash));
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

    // Duplicate registration is idempotent: the existing entry wins and the extra reserved
    // slot is recycled instead of leaking.
    let duplicate_slot = l2.reserve_slot_for_restore(0).unwrap();
    l2.register_restored(hash, duplicate_slot, false, 99);
    assert_eq!(l2.l2_blocks_stored(), 1);
    let after_dup = l2.snapshot_l2();
    assert_eq!(after_dup.len(), 1);
    assert_eq!(after_dup[0].slot_id, slot);
    assert_eq!(after_dup[0].last_tick, 43);
    assert!(after_dup[0].has_gdn);
    assert_eq!(
        l2.reserve_slot_for_restore(0),
        Some(duplicate_slot),
        "recycled duplicate slot must be reusable"
    );

    // Saved ticks drive LRU order after restore: the older restored entry is evicted first.
    let mut ordered = L2HostHiCache::new(2 * bpb, bpb);
    let newer_slot = ordered.reserve_slot_for_restore(0).unwrap();
    ordered.register_restored(0x20, newer_slot, false, 50);
    let older_slot = ordered.reserve_slot_for_restore(0).unwrap();
    ordered.register_restored(0x10, older_slot, false, 10);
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
    l2.register_restored(0x51, 0, false, 1);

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
    full.register_restored(0x3, recycled, false, 10);
    assert_eq!(full.l2_blocks_stored(), 2);
    assert_eq!(full.l2_bytes_used(), 2 * bpb);

    // extra_bytes declared at reservation time is charged to l2_bytes_used after registration.
    let mut tracked = L2HostHiCache::new(3 * bpb, bpb);
    let tracked_slot = tracked.reserve_slot_for_restore(bpb).unwrap();
    tracked.register_restored(0x77, tracked_slot, true, 10);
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
    evicting.register_restored(0x77, restored_slot, true, 10);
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
        l2.register_restored(hash, slot, true, 77);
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
    l2.register_restored(0x99, slot, true, 1);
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
    l2.register_restored(0x88, slot, true, 1);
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
        l2.register_restored(hash, slot, true, 5);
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
        hit_count: 1,
        has_gdn: false,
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

    let l2_entry = &manifest.entries[1];
    assert_eq!(l2_entry.tier, Tier::L2);
    assert_eq!(l2_entry.terminal_hash, 0x30);
    assert_eq!(l2_entry.keys, vec![0x30]);
    assert!(l2_entry.l1_blocks.is_empty());
    assert_eq!(l2_entry.l2_slot_ids, vec![2]);
    assert!(l2_entry.checkpoints.is_empty());
    assert_eq!(l2_entry.token_count, 16);
    assert_eq!(l2_entry.last_tick, 9);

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
