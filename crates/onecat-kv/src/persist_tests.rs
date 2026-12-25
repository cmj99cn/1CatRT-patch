// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM — Unit tests for prefix-cache persistence (format, index, fingerprint, plan).

use super::*;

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
