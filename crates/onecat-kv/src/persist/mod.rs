// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM — Prefix-cache persistence: on-disk entry format, index, fingerprint and restore plan.

use std::time::Duration;

pub mod fingerprint;
pub mod format;
pub mod index;
pub mod plan;

pub use fingerprint::{
    FingerprintConfig, Fnv1a128, Role, build_fingerprint, combine, config_fingerprint, sample_file,
    weights_fingerprint,
};
pub use format::{
    checksum, cleanup_tmp, ensure_dir, entry_file_name, entry_name, read_entry,
    validate_persist_dir, write_atomic, write_entry,
};
pub use index::{IndexRecord, index_path, read_index, write_index};
pub use plan::{
    Capacity, Container, EntryManifest, RestorePlan, RestorePlanItem, SaveManifest, SkipReason,
    build_save_manifest, plan_restore,
};

pub const ENTRY_MAGIC: u64 = u64::from_le_bytes(*b"ONECPFX1");
pub const INDEX_MAGIC: u64 = u64::from_le_bytes(*b"ONECIDX1");
pub const FORMAT_VERSION: u32 = 1;
/// `index.bin` format version (task P2): v2 appends `freq_estimate(u8) | dcp_shard(u8)` per
/// record. Entry files keep `FORMAT_VERSION` (their byte layout is unchanged); old archives are
/// rejected by the build fingerprint anyway, so there is zero compatibility shim.
pub const INDEX_VERSION: u32 = 2;
pub const SAVE_TIMEOUT: Duration = Duration::from_secs(60);
pub const PER_ENTRY_RESTORE_LIMIT: Duration = Duration::from_secs(5);
pub const STAGING_BYTES_PER_RANK: usize = 256 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier {
    L1,
    L2,
}

#[derive(Debug, Clone)]
pub struct EntryHeader {
    pub version: u32,
    pub rank: u32,
    pub world_size: u32,
    pub block_size: u32,
    pub tier: Tier,
    pub kv_bytes_per_block: u64,
    pub state_bytes_per_slot: u64,
    pub fingerprint: u128,
    pub token_count: u64,
    pub block_count: u64,
    pub state_slot_count: u64,
    pub payload_bytes: u64,
}

#[cfg(test)]
#[path = "../persist_fingerprint_tests.rs"]
mod fingerprint_tests;
#[cfg(test)]
#[path = "../persist_format_tests.rs"]
mod format_tests;
#[cfg(test)]
#[path = "../persist_hicache_tests.rs"]
mod hicache_tests;
#[cfg(test)]
#[path = "../persist_index_tests.rs"]
mod index_tests;
#[cfg(test)]
#[path = "../persist_plan_tests.rs"]
mod plan_tests;
#[cfg(test)]
#[path = "../persist_radix_tests.rs"]
mod radix_tests;
#[cfg(test)]
#[path = "../persist_testutil_tests.rs"]
mod testutil;
