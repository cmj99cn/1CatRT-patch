// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Pure validation helpers for the RESTOREALL coordinator (split out of
// `persist_restore.rs` under the 800-line tier cap): index-name path-injection guard, precise
// SkipReason classification of a rank-0 `read_entry` failure, and the pre-adopt block
// reservation guard. No state; the only I/O is the one header read in `classify_entry_failure`.

use std::path::Path;

use onecat_kv::persist::ENTRY_MAGIC;
use onecat_kv::persist::format::checksum;
use onecat_kv::persist::plan::SkipReason;
use tracing::warn;

/// `entry_name` round-trip guard: only the exact 16-hex form names the file system is allowed
/// to touch (path-injection guard for index-supplied names).
pub(super) fn parse_entry_name(name: &str) -> Option<u64> {
    if name.len() != 16 {
        return None;
    }
    u64::from_str_radix(name, 16).ok()
}

/// Classify a rank-0 `read_entry` failure: a header whose magic + header CRC are intact still
/// carries the authoritative `world_size` (offset 16) and `fingerprint` (offset 41..57) fields
/// (format.rs layout), so topology and config mismatches are reported precisely (adjudication
/// 7); everything else is `Corrupt`.
pub(super) fn classify_entry_failure(
    path: &Path,
    expect_world_size: u32,
    expect_fingerprint: u128,
) -> SkipReason {
    let Ok(bytes) = std::fs::read(path) else {
        return SkipReason::Corrupt;
    };
    if bytes.len() < 97
        || u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]) != ENTRY_MAGIC
    {
        return SkipReason::Corrupt;
    }
    let Ok(header_crc) = <[u8; 8]>::try_from(&bytes[89..97]) else {
        return SkipReason::Corrupt;
    };
    if u64::from_le_bytes(header_crc) != checksum(&bytes[..89]) {
        return SkipReason::Corrupt;
    }
    let mut world = [0u8; 4];
    world.copy_from_slice(&bytes[16..20]);
    if u32::from_le_bytes(world) != expect_world_size {
        return SkipReason::Topology;
    }
    let mut fingerprint = [0u8; 16];
    fingerprint.copy_from_slice(&bytes[41..57]);
    if u128::from_le_bytes(fingerprint) != expect_fingerprint {
        warn!(
            expected = %format!("{expect_fingerprint:032x}"),
            actual = %format!("{:032x}", u128::from_le_bytes(fingerprint)),
            "persist: restore entry fingerprint disagrees with the run fingerprint"
        );
        return SkipReason::Config;
    }
    SkipReason::Corrupt
}

/// Adjudication 4: the most destructive corruption path — never hand the radix tree blocks
/// that are not exactly this entry's own reservation (no duplicate ids, exact header count).
pub(super) fn blocks_are_clean_reservation(blocks: &[i32], expected: u64) -> bool {
    let Ok(expected) = usize::try_from(expected) else {
        return false;
    };
    if blocks.len() != expected {
        return false;
    }
    let mut sorted = blocks.to_vec();
    sorted.sort_unstable();
    sorted.windows(2).all(|pair| pair[0] != pair[1])
}
