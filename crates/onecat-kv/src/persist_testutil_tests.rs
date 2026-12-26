// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM — Shared fixtures for the per-module prefix-cache persist test files
// (testutil mount of `persist`; the tests themselves live in `persist_*_tests.rs`).

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use super::Tier;
use super::format::entry_file_name;
use super::index::IndexRecord;

pub(super) struct TestDir {
    path: PathBuf,
}

impl TestDir {
    pub(super) fn new(tag: &str) -> Self {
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

    pub(super) fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::set_permissions(&self.path, fs::Permissions::from_mode(0o700));
        let _ = fs::remove_dir_all(&self.path);
    }
}

pub(super) fn sample_index_record(name_hash: u64, last_tick: u64, tier: Tier) -> IndexRecord {
    IndexRecord {
        name: entry_file_name(name_hash, 0),
        token_count: 32 + last_tick,
        bytes: 1024 + last_tick * 16,
        last_tick,
        tier,
        fingerprint: 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210,
        // Deterministic non-zero v2 fields so index round-trips pin the appended bytes.
        freq_estimate: (name_hash & 0xff) as u8,
        dcp_shard: ((name_hash >> 8) & 3) as u8,
    }
}
