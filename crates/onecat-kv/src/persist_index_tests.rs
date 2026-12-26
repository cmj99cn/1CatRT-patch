// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM — Unit tests for the prefix-cache persist index (`persist::index`).

use super::testutil::{TestDir, sample_index_record};
use super::*;

use std::fs;
use std::os::unix::fs::PermissionsExt;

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
    bytes[8..12].copy_from_slice(&(INDEX_VERSION + 1).to_le_bytes());
    fs::write(&path, &bytes).unwrap();

    let err = read_index(dir.path()).unwrap_err().to_string();
    assert!(
        err.to_lowercase().contains("version"),
        "unexpected error: {err}"
    );
}

#[test]
fn index_rejects_pre_v2_freq_layout() {
    // The task-P2 bump: a pre-v2 index (version 1, no freq_estimate/dcp_shard bytes) must be
    // rejected with a version error, never decoded with defaulted fields.
    let dir = TestDir::new("index-version-v1");
    write_index(dir.path(), &[sample_index_record(0xd1e1, 2, Tier::L2)]).unwrap();

    let path = index_path(dir.path());
    let mut bytes = fs::read(&path).unwrap();
    bytes[8..12].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
    fs::write(&path, &bytes).unwrap();

    let err = read_index(dir.path()).unwrap_err().to_string();
    assert!(
        err.to_lowercase().contains("version"),
        "pre-v2 index version must be refused, got: {err}"
    );
}

#[test]
fn index_v2_appends_freq_and_shard_bytes_per_record() {
    // Byte-level pin of the two appended v2 fields: they sit right after each record's
    // fingerprint, immediately before the trailing index checksum.
    let dir = TestDir::new("index-v2-bytes");
    let mut record = sample_index_record(0x5f5f, 6, Tier::L2);
    record.freq_estimate = 0xAB;
    record.dcp_shard = 0x02;
    write_index(dir.path(), &[record]).unwrap();

    let bytes = fs::read(index_path(dir.path())).unwrap();
    let tail = bytes.len() - 8 - 2; // before the trailing u64 index checksum
    assert_eq!(&bytes[tail..tail + 2], &[0xAB, 0x02]);

    let got = read_index(dir.path()).unwrap();
    assert_eq!(got[0].freq_estimate, 0xAB);
    assert_eq!(got[0].dcp_shard, 0x02);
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
