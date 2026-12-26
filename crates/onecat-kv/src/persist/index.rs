// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM — Prefix-cache persist index file (last writer, single source of truth).
//
// Index layout (all integers little-endian, unpadded):
//   magic: u64 ("ONECIDX1") | version: u32 | entry_count: u32
//   records × {
//     name_len: u16 | name bytes
//     | token_count: u64 | bytes: u64 | last_tick: u64
//     | tier: u8 (0 = L1, 1 = L2) | fingerprint: u128
//     | freq_estimate: u8 (v2; L2 entry hit count saturated, 0 for L1)
//     | dcp_shard: u8 (v2; DCP shard owning the L2 block, 0 when dcp_size == 1)
//   }
//   index_checksum: u64 (FNV-1a 64 over all preceding bytes)
//
// Records are serialized most-recently-used first (last_tick descending).

use std::cmp::Reverse;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};

use super::format::{checksum, write_atomic};
use super::{INDEX_MAGIC, INDEX_VERSION, Tier};

const PREFIX_LEN: usize = 8 + 4 + 4;
const CHECKSUM_LEN: usize = 8;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexRecord {
    pub name: String,
    pub token_count: u64,
    pub bytes: u64,
    pub last_tick: u64,
    pub tier: Tier,
    pub fingerprint: u128,
    /// L2 entry heat (prefetch hit count saturated to u8); 0 for L1 records, whose checkpoint
    /// heat is persisted through `chains.bin` and replayed by `restore_checkpoint`.
    pub freq_estimate: u8,
    /// DCP shard owning the L2 block (0 when `dcp_size == 1`); restore passes it through to
    /// `register_restored`. Cross-restart semantics (port P3 review D): the fingerprint binds
    /// the topology, so a replayed shard always agrees with the live entry; on duplicate
    /// registration the live shard wins (placement identity, see `register_restored`).
    pub dcp_shard: u8,
}

pub fn index_path(dir: &Path) -> PathBuf {
    dir.join("index.bin")
}

pub fn read_index(dir: &Path) -> Result<Vec<IndexRecord>> {
    let path = index_path(dir);
    let bytes = match fs::read(&path) {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => {
            return Err(anyhow::Error::new(err)
                .context(format!("failed to read persist index {}", path.display())));
        }
    };
    decode_index(&bytes)
}

pub fn write_index(dir: &Path, records: &[IndexRecord]) -> Result<()> {
    let bytes = encode_index(records)?;
    write_atomic(&index_path(dir), &bytes)
}

fn tier_to_byte(tier: Tier) -> u8 {
    match tier {
        Tier::L1 => 0,
        Tier::L2 => 1,
    }
}

fn tier_from_byte(byte: u8) -> Result<Tier> {
    match byte {
        0 => Ok(Tier::L1),
        1 => Ok(Tier::L2),
        other => bail!("invalid persist index tier byte {other}"),
    }
}

fn encode_index(records: &[IndexRecord]) -> Result<Vec<u8>> {
    let mut ordered: Vec<&IndexRecord> = records.iter().collect();
    ordered.sort_by_key(|record| Reverse(record.last_tick));
    let entry_count = u32::try_from(ordered.len())
        .map_err(|_| anyhow!("persist index record count exceeds u32"))?;

    let mut encoded = Vec::new();
    encoded.extend_from_slice(&INDEX_MAGIC.to_le_bytes());
    encoded.extend_from_slice(&INDEX_VERSION.to_le_bytes());
    encoded.extend_from_slice(&entry_count.to_le_bytes());
    for record in ordered {
        let name_len = u16::try_from(record.name.len())
            .map_err(|_| anyhow!("persist index entry name exceeds u16 length"))?;
        encoded.extend_from_slice(&name_len.to_le_bytes());
        encoded.extend_from_slice(record.name.as_bytes());
        encoded.extend_from_slice(&record.token_count.to_le_bytes());
        encoded.extend_from_slice(&record.bytes.to_le_bytes());
        encoded.extend_from_slice(&record.last_tick.to_le_bytes());
        encoded.push(tier_to_byte(record.tier));
        encoded.extend_from_slice(&record.fingerprint.to_le_bytes());
        encoded.push(record.freq_estimate);
        encoded.push(record.dcp_shard);
    }
    let index_checksum = checksum(&encoded);
    encoded.extend_from_slice(&index_checksum.to_le_bytes());
    Ok(encoded)
}

fn decode_index(bytes: &[u8]) -> Result<Vec<IndexRecord>> {
    let min_len = PREFIX_LEN + CHECKSUM_LEN;
    if bytes.len() < min_len {
        bail!(
            "truncated persist index: expected at least {min_len} bytes, got {}",
            bytes.len()
        );
    }
    let magic = u64::from_le_bytes(read_fixed::<8>(bytes, 0, "magic")?);
    if magic != INDEX_MAGIC {
        bail!("invalid persist index magic: expected {INDEX_MAGIC:#018x}, got {magic:#018x}");
    }
    let version = u32::from_le_bytes(read_fixed::<4>(bytes, 8, "version")?);
    if version != INDEX_VERSION {
        bail!("unsupported persist index version: expected {INDEX_VERSION}, got {version}");
    }

    let body_end = bytes.len() - CHECKSUM_LEN;
    let body = bytes
        .get(..body_end)
        .ok_or_else(|| anyhow!("truncated persist index body"))?;
    let stored_checksum = u64::from_le_bytes(read_fixed::<8>(bytes, body_end, "checksum")?);
    let computed_checksum = checksum(body);
    if stored_checksum != computed_checksum {
        bail!(
            "persist index checksum mismatch: stored {stored_checksum:#018x}, computed {computed_checksum:#018x}"
        );
    }

    let entry_count = u32::from_le_bytes(read_fixed::<4>(bytes, 12, "entry_count")?);
    let mut cursor = PREFIX_LEN;
    let mut records = Vec::new();
    for _ in 0..entry_count {
        let name_len = usize::from(u16::from_le_bytes(read_fixed::<2>(
            body, cursor, "name_len",
        )?));
        cursor += 2;
        let name_end = cursor
            .checked_add(name_len)
            .ok_or_else(|| anyhow!("persist index name length overflow"))?;
        let name_bytes = body
            .get(cursor..name_end)
            .ok_or_else(|| anyhow!("truncated persist index while reading name"))?;
        let name = String::from_utf8(name_bytes.to_vec())
            .with_context(|| "persist index entry name is not valid UTF-8")?;
        cursor = name_end;

        let token_count = u64::from_le_bytes(read_fixed::<8>(body, cursor, "token_count")?);
        cursor += 8;
        let entry_bytes = u64::from_le_bytes(read_fixed::<8>(body, cursor, "bytes")?);
        cursor += 8;
        let last_tick = u64::from_le_bytes(read_fixed::<8>(body, cursor, "last_tick")?);
        cursor += 8;
        let tier_byte = *body
            .get(cursor)
            .ok_or_else(|| anyhow!("truncated persist index while reading tier"))?;
        cursor += 1;
        let fingerprint = u128::from_le_bytes(read_fixed::<16>(body, cursor, "fingerprint")?);
        cursor += 16;
        let freq_estimate = *body
            .get(cursor)
            .ok_or_else(|| anyhow!("truncated persist index while reading freq_estimate"))?;
        cursor += 1;
        let dcp_shard = *body
            .get(cursor)
            .ok_or_else(|| anyhow!("truncated persist index while reading dcp_shard"))?;
        cursor += 1;

        records.push(IndexRecord {
            name,
            token_count,
            bytes: entry_bytes,
            last_tick,
            tier: tier_from_byte(tier_byte)?,
            fingerprint,
            freq_estimate,
            dcp_shard,
        });
    }
    if cursor != body.len() {
        bail!(
            "persist index has {} trailing bytes after {} records",
            body.len() - cursor,
            entry_count
        );
    }
    Ok(records)
}

fn read_fixed<const N: usize>(bytes: &[u8], offset: usize, what: &str) -> Result<[u8; N]> {
    let end = offset
        .checked_add(N)
        .ok_or_else(|| anyhow!("persist index offset overflow while reading {what}"))?;
    let slice = bytes
        .get(offset..end)
        .ok_or_else(|| anyhow!("truncated persist index while reading {what}"))?;
    <[u8; N]>::try_from(slice).map_err(|_| anyhow!("truncated persist index while reading {what}"))
}
