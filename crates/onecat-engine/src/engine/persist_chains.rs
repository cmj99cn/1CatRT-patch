// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — `chains.bin` (ONECCHN1) sidecar codec (spec §3, task 10 ruling B):
// rank-INDEPENDENT path metadata — the root-to-leaf hash chain plus the per-entry checkpoint
// catalog — so restored multi-block L1 entries can be adopted back into the radix tree.
//
// Layout (all integers little-endian, unpadded, verbatim spec §3):
//   magic: u64 ("ONECCHN1") | version: u32 | fingerprint: u128 | entry_count: u32
//   records × {
//     terminal_hash: u64 | key_count: u32 | keys: u64×key_count
//     | checkpoint_count: u32
//       × { block_hash: u64 | token_count: u64 | tier: u8 | is_fork: u8
//           | hit_count: u64 | last_tick: u64 }
//   }
//   chains_checksum: u64 (FNV-1a 64 over all preceding bytes)
//
// Read-side policy (behavior matrix): a missing file, a foreign magic, an unsupported version,
// a checksum mismatch or a fingerprint mismatch all IGNORE THE WHOLE TABLE as `Ok(None)` —
// the restore side then skips L1 entries as Missing while L2/adaptive stay unaffected. Only
// structurally unparseable-but-checksummed content (unknown tier byte, truncation, trailing
// bytes) surfaces as a hard `Err`, never a silently defaulted field.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use onecat_kv::persist::format::{checksum, write_atomic};
use onecat_kv::persist::plan::EntryManifest;
use onecat_kv::prefix_state::{CheckpointRecord, CheckpointTier};

/// `chains.bin` magic ("ONECCHN1") for the rank-agnostic chain sidecar.
const CHAINS_MAGIC: u64 = u64::from_le_bytes(*b"ONECCHN1");
const CHAINS_VERSION: u32 = 1;
const PREFIX_LEN: usize = 8 + 4 + 16 + 4;
const CHECKSUM_LEN: usize = 8;

/// One entry's path metadata: terminal hash, full root-to-leaf key chain and checkpoint catalog.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChainRecord {
    pub terminal_hash: u64,
    pub keys: Vec<u64>,
    pub checkpoints: Vec<CheckpointRecord>,
}

/// Maps save-manifest entries to chain records (the save-side orchestration lives here so
/// `persist.rs` only adds one call). Duplicate `terminal_hash` values (two orphan checkpoints
/// on the same hash, a documented `build_save_manifest` outcome) keep manifest order; the
/// read side lets the last occurrence win in the map.
pub fn chain_records(entries: &[EntryManifest]) -> Vec<ChainRecord> {
    entries
        .iter()
        .map(|entry| ChainRecord {
            terminal_hash: entry.terminal_hash,
            keys: entry.keys.clone(),
            checkpoints: entry.checkpoints.clone(),
        })
        .collect()
}

pub fn chains_path(dir: &Path) -> PathBuf {
    dir.join("chains.bin")
}

/// Atomically writes `chains.bin` (mode 0600 via `write_atomic`), binding every record to the
/// snapshot fingerprint.
pub fn write_chains(dir: &Path, fingerprint: u128, records: &[ChainRecord]) -> Result<()> {
    let bytes = encode_chains(fingerprint, records)?;
    write_atomic(&chains_path(dir), &bytes)
}

/// Reads `chains.bin` keyed by `terminal_hash`. Missing file or whole-table-ignoring
/// corruption (see module header) yields `Ok(None)`.
pub fn read_chains(
    dir: &Path,
    expect_fingerprint: u128,
) -> Result<Option<HashMap<u64, ChainRecord>>> {
    let path = chains_path(dir);
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(anyhow::Error::new(err)
                .context(format!("failed to read chains sidecar {}", path.display())));
        }
    };
    let Some(records) = decode_chains(&bytes, expect_fingerprint)
        .with_context(|| format!("corrupt chains sidecar {}", path.display()))?
    else {
        return Ok(None);
    };
    Ok(Some(
        records
            .into_iter()
            .map(|record| (record.terminal_hash, record))
            .collect(),
    ))
}

fn tier_to_byte(tier: CheckpointTier) -> u8 {
    match tier {
        CheckpointTier::Endpoint => 0,
        CheckpointTier::Periodic => 1,
        CheckpointTier::Superseded => 2,
    }
}

fn tier_from_byte(byte: u8) -> Result<CheckpointTier> {
    match byte {
        0 => Ok(CheckpointTier::Endpoint),
        1 => Ok(CheckpointTier::Periodic),
        2 => Ok(CheckpointTier::Superseded),
        other => bail!("unknown chains.bin checkpoint tier byte {other}"),
    }
}

fn encode_chains(fingerprint: u128, records: &[ChainRecord]) -> Result<Vec<u8>> {
    let entry_count =
        u32::try_from(records.len()).map_err(|_| anyhow!("chains.bin record count exceeds u32"))?;
    let mut encoded = Vec::new();
    encoded.extend_from_slice(&CHAINS_MAGIC.to_le_bytes());
    encoded.extend_from_slice(&CHAINS_VERSION.to_le_bytes());
    encoded.extend_from_slice(&fingerprint.to_le_bytes());
    encoded.extend_from_slice(&entry_count.to_le_bytes());
    for record in records {
        let key_count =
            u32::try_from(record.keys.len()).map_err(|_| anyhow!("chains.bin key count > u32"))?;
        encoded.extend_from_slice(&record.terminal_hash.to_le_bytes());
        encoded.extend_from_slice(&key_count.to_le_bytes());
        for &key in &record.keys {
            encoded.extend_from_slice(&key.to_le_bytes());
        }
        let checkpoint_count = u32::try_from(record.checkpoints.len())
            .map_err(|_| anyhow!("chains.bin checkpoint count exceeds u32"))?;
        encoded.extend_from_slice(&checkpoint_count.to_le_bytes());
        for checkpoint in &record.checkpoints {
            encoded.extend_from_slice(&checkpoint.block_hash.to_le_bytes());
            encoded.extend_from_slice(
                &u64::try_from(checkpoint.token_count)
                    .unwrap_or(u64::MAX)
                    .to_le_bytes(),
            );
            encoded.push(tier_to_byte(checkpoint.tier));
            encoded.push(u8::from(checkpoint.is_fork));
            encoded.extend_from_slice(&checkpoint.hit_count.to_le_bytes());
            encoded.extend_from_slice(&checkpoint.last_tick.to_le_bytes());
        }
    }
    let digest = checksum(&encoded);
    encoded.extend_from_slice(&digest.to_le_bytes());
    Ok(encoded)
}

/// `Ok(None)` = ignore the whole table (foreign magic / stale version / bad checksum /
/// fingerprint mismatch); `Ok(Some)` = usable records; `Err` = checksummed but unparseable.
fn decode_chains(bytes: &[u8], expect_fingerprint: u128) -> Result<Option<Vec<ChainRecord>>> {
    if bytes.len() < PREFIX_LEN + CHECKSUM_LEN {
        bail!(
            "truncated chains sidecar: expected at least {} bytes, got {}",
            PREFIX_LEN + CHECKSUM_LEN,
            bytes.len()
        );
    }
    if u64::from_le_bytes(read_fixed::<8>(bytes, 0, "magic")?) != CHAINS_MAGIC {
        return Ok(None);
    }
    if u32::from_le_bytes(read_fixed::<4>(bytes, 8, "version")?) != CHAINS_VERSION {
        return Ok(None);
    }
    let body_end = bytes.len() - CHECKSUM_LEN;
    let body = &bytes[..body_end];
    let stored_checksum = u64::from_le_bytes(read_fixed::<8>(bytes, body_end, "checksum")?);
    if stored_checksum != checksum(body) {
        return Ok(None);
    }
    if u128::from_le_bytes(read_fixed::<16>(bytes, 12, "fingerprint")?) != expect_fingerprint {
        return Ok(None);
    }

    let entry_count = u32::from_le_bytes(read_fixed::<4>(bytes, 28, "entry_count")?);
    let mut cursor = PREFIX_LEN;
    let mut records = Vec::new();
    for _ in 0..entry_count {
        let terminal_hash = u64::from_le_bytes(read_fixed::<8>(body, cursor, "terminal_hash")?);
        cursor += 8;
        let key_count = usize::try_from(u32::from_le_bytes(read_fixed::<4>(
            body,
            cursor,
            "key_count",
        )?))
        .map_err(|_| anyhow!("chains.bin key count exceeds usize"))?;
        cursor += 4;
        let mut keys = Vec::with_capacity(key_count.min(1024));
        for _ in 0..key_count {
            keys.push(u64::from_le_bytes(read_fixed::<8>(body, cursor, "key")?));
            cursor += 8;
        }
        let checkpoint_count = usize::try_from(u32::from_le_bytes(read_fixed::<4>(
            body,
            cursor,
            "checkpoint_count",
        )?))
        .map_err(|_| anyhow!("chains.bin checkpoint count exceeds usize"))?;
        cursor += 4;
        let mut checkpoints = Vec::with_capacity(checkpoint_count.min(1024));
        for _ in 0..checkpoint_count {
            let block_hash = u64::from_le_bytes(read_fixed::<8>(body, cursor, "block_hash")?);
            cursor += 8;
            let token_count = u64::from_le_bytes(read_fixed::<8>(body, cursor, "token_count")?);
            cursor += 8;
            let token_count = usize::try_from(token_count).unwrap_or(usize::MAX);
            let tier = tier_from_byte(
                *body
                    .get(cursor)
                    .ok_or_else(|| anyhow!("truncated chains sidecar while reading tier"))?,
            )?;
            cursor += 1;
            let is_fork = *body
                .get(cursor)
                .ok_or_else(|| anyhow!("truncated chains sidecar while reading is_fork"))?
                != 0;
            cursor += 1;
            let hit_count = u64::from_le_bytes(read_fixed::<8>(body, cursor, "hit_count")?);
            cursor += 8;
            let last_tick = u64::from_le_bytes(read_fixed::<8>(body, cursor, "last_tick")?);
            cursor += 8;
            checkpoints.push(CheckpointRecord {
                block_hash,
                token_count,
                tier,
                is_fork,
                hit_count,
                last_tick,
            });
        }
        records.push(ChainRecord {
            terminal_hash,
            keys,
            checkpoints,
        });
    }
    if cursor != body.len() {
        bail!(
            "chains sidecar has {} trailing bytes after {} records",
            body.len() - cursor,
            entry_count
        );
    }
    Ok(Some(records))
}

fn read_fixed<const N: usize>(bytes: &[u8], offset: usize, what: &str) -> Result<[u8; N]> {
    let end = offset
        .checked_add(N)
        .ok_or_else(|| anyhow!("chains sidecar offset overflow while reading {what}"))?;
    let slice = bytes
        .get(offset..end)
        .ok_or_else(|| anyhow!("truncated chains sidecar while reading {what}"))?;
    <[u8; N]>::try_from(slice).map_err(|_| anyhow!("truncated chains sidecar while reading {what}"))
}
