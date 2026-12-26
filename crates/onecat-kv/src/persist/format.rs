// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM — Prefix-cache persist on-disk entry format and atomic file writes.
//
// Entry layout (all integers little-endian, unpadded; header body is 89 bytes):
//   magic: u64 ("ONECPFX1") [offset 0..8]
//   version: u32 | rank: u32 | world_size: u32 | block_size: u32 | tier: u8 (0 = L1, 1 = L2)
//   kv_bytes_per_block: u64 | state_bytes_per_slot: u64
//   fingerprint: u128 | token_count: u64 | block_count: u64
//   state_slot_count: u64 | payload_bytes: u64
//   header_crc: u64 (FNV-1a 64 over the preceding 89 header bytes) [offset 89..97]
//   payload: payload_bytes bytes (KV segment followed by state segment) [starts at offset 97]
//   payload_crc: u64 (FNV-1a 64 over payload)
//
// Field offsets inside the header body (after the 8-byte magic): version 0, rank 4,
// world_size 8, block_size 12, tier 16 (1 byte), kv_bytes_per_block 17,
// state_bytes_per_slot 25, fingerprint 33, token_count 49, block_count 57,
// state_slot_count 65, payload_bytes 73, header_crc 81 (file offsets 8..97).
//
// FNV-1a 64 is implemented locally to keep onecat-kv dependency-free (std + anyhow only).

use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Component, Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};

use super::{ENTRY_MAGIC, EntryHeader, FORMAT_VERSION, Tier};

const HEADER_BODY_LEN: usize = 89;
const HEADER_LEN: usize = HEADER_BODY_LEN + 8;
const TRAILER_LEN: usize = 8;
const FNV_OFFSET_BASIS: u64 = 14_695_981_039_346_656_037;
const FNV_PRIME: u64 = 1_099_511_628_211;

/// Self-implemented FNV-1a 64 checksum (no external crc dependency).
pub fn checksum(bytes: &[u8]) -> u64 {
    let mut hash = FNV_OFFSET_BASIS;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// Canonical entry name derived from the terminal prefix hash (`{:016x}`).
pub fn entry_name(terminal_hash: u64) -> String {
    format!("{terminal_hash:016x}")
}

/// Per-rank entry file name derived from the terminal prefix hash.
pub fn entry_file_name(terminal_hash: u64, rank: u32) -> String {
    format!("{terminal_hash:016x}.r{rank}.bin")
}

/// Rejects persist directories under `/tmp`, `/var/tmp`, or `$TMPDIR`.
///
/// Paths that do not exist yet are resolved by canonicalizing their nearest existing ancestor
/// and re-appending the remaining components, so lexical traversal does not bypass the check.
pub fn validate_persist_dir(path: &Path) -> Result<()> {
    let normalized = normalize_path(path)?;
    for root in temp_roots()? {
        if normalized.starts_with(&root) {
            bail!(
                "存档目录 {} 位于临时目录 {} 之下：存档目录必须持久，/tmp 重启即清空，请改用如 ~/1catrt-prefix-cache",
                path.display(),
                root.display()
            );
        }
    }
    Ok(())
}

fn temp_roots() -> Result<Vec<PathBuf>> {
    let mut roots = Vec::new();
    roots.push(normalize_path(Path::new("/tmp"))?);
    roots.push(normalize_path(Path::new("/var/tmp"))?);
    if let Ok(tmpdir) = std::env::var("TMPDIR")
        && !tmpdir.trim().is_empty()
    {
        roots.push(normalize_path(Path::new(&tmpdir))?);
    }
    Ok(roots)
}

fn normalize_path(path: &Path) -> Result<PathBuf> {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        let cwd = std::env::current_dir().context("failed to resolve current directory")?;
        cwd.join(path)
    };
    let lexical = lexical_normalize(&absolute);
    let mut current: &Path = &lexical;
    let mut missing: Vec<OsString> = Vec::new();
    loop {
        if current.exists()
            && let Ok(canonical) = current.canonicalize()
        {
            let mut resolved = canonical;
            for part in missing.iter().rev() {
                resolved.push(part);
            }
            return Ok(resolved);
        }
        match (current.parent(), current.file_name()) {
            (Some(parent), Some(name)) => {
                missing.push(name.to_os_string());
                current = parent;
            }
            _ => return Ok(lexical),
        }
    }
}

fn lexical_normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Prefix(prefix) => out.push(prefix.as_os_str()),
            Component::RootDir => out.push(component.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                let _ = out.pop();
            }
            Component::Normal(part) => out.push(part),
        }
    }
    out
}

/// Creates `path` (and parents) and enforces directory permissions `0700`.
pub fn ensure_dir(path: &Path) -> Result<()> {
    fs::create_dir_all(path)
        .with_context(|| format!("failed to create persist directory {}", path.display()))?;
    fs::set_permissions(path, fs::Permissions::from_mode(0o700))
        .with_context(|| format!("failed to set permissions on {}", path.display()))
}

/// Atomically writes `bytes` to `path` via `<path>.tmp` in the same directory,
/// `fsync`, and `rename`, with file mode `0600`.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let tmp_path = tmp_sibling_path(path)?;
    let result = write_tmp_and_rename(&tmp_path, path, bytes);
    if result.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    result
}

fn tmp_sibling_path(path: &Path) -> Result<PathBuf> {
    let file_name = path.file_name().ok_or_else(|| {
        anyhow!(
            "cannot build temp sibling for path without file name: {}",
            path.display()
        )
    })?;
    let mut tmp_name = OsString::from(file_name);
    tmp_name.push(".tmp");
    Ok(path.with_file_name(tmp_name))
}

fn write_tmp_and_rename(tmp_path: &Path, path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(tmp_path)
        .with_context(|| format!("failed to create temp file {}", tmp_path.display()))?;
    file.set_permissions(fs::Permissions::from_mode(0o600))
        .with_context(|| format!("failed to set permissions on {}", tmp_path.display()))?;
    file.write_all(bytes)
        .with_context(|| format!("failed to write temp file {}", tmp_path.display()))?;
    file.sync_all()
        .with_context(|| format!("failed to fsync temp file {}", tmp_path.display()))?;
    drop(file);
    fs::rename(tmp_path, path).with_context(|| {
        format!(
            "failed to rename {} to {}",
            tmp_path.display(),
            path.display()
        )
    })
}

/// Removes stale `*.tmp` files from `dir`, returning how many were removed.
pub fn cleanup_tmp(dir: &Path) -> Result<usize> {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(err) => {
            return Err(anyhow::Error::new(err).context(format!(
                "failed to read persist directory {}",
                dir.display()
            )));
        }
    };
    let mut removed = 0usize;
    for entry in entries {
        let entry = entry.with_context(|| format!("failed to read entry in {}", dir.display()))?;
        let name = entry.file_name();
        if !name.to_string_lossy().ends_with(".tmp") {
            continue;
        }
        let path = entry.path();
        let file_type = entry
            .file_type()
            .with_context(|| format!("failed to inspect {}", path.display()))?;
        let result = if file_type.is_dir() {
            fs::remove_dir_all(&path)
        } else {
            fs::remove_file(&path)
        };
        match result {
            Ok(()) => removed += 1,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => {
                return Err(anyhow::Error::new(err).context(format!(
                    "failed to remove stale tmp file {}",
                    path.display()
                )));
            }
        }
    }
    Ok(removed)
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
        other => bail!("invalid entry tier byte {other}"),
    }
}

fn read_fixed<const N: usize>(bytes: &[u8], offset: usize, what: &str) -> Result<[u8; N]> {
    let end = offset
        .checked_add(N)
        .ok_or_else(|| anyhow!("entry header offset overflow while reading {what}"))?;
    let slice = bytes
        .get(offset..end)
        .ok_or_else(|| anyhow!("truncated entry header while reading {what}"))?;
    <[u8; N]>::try_from(slice).map_err(|_| anyhow!("truncated entry header while reading {what}"))
}

fn read_u32(bytes: &[u8], offset: usize, what: &str) -> Result<u32> {
    Ok(u32::from_le_bytes(read_fixed::<4>(bytes, offset, what)?))
}

fn read_u64(bytes: &[u8], offset: usize, what: &str) -> Result<u64> {
    Ok(u64::from_le_bytes(read_fixed::<8>(bytes, offset, what)?))
}

fn encode_header(header: &EntryHeader) -> Result<Vec<u8>> {
    let mut encoded = Vec::with_capacity(HEADER_LEN);
    encoded.extend_from_slice(&ENTRY_MAGIC.to_le_bytes());
    encoded.extend_from_slice(&header.version.to_le_bytes());
    encoded.extend_from_slice(&header.rank.to_le_bytes());
    encoded.extend_from_slice(&header.world_size.to_le_bytes());
    encoded.extend_from_slice(&header.block_size.to_le_bytes());
    encoded.push(tier_to_byte(header.tier));
    encoded.extend_from_slice(&header.kv_bytes_per_block.to_le_bytes());
    encoded.extend_from_slice(&header.state_bytes_per_slot.to_le_bytes());
    encoded.extend_from_slice(&header.fingerprint.to_le_bytes());
    encoded.extend_from_slice(&header.token_count.to_le_bytes());
    encoded.extend_from_slice(&header.block_count.to_le_bytes());
    encoded.extend_from_slice(&header.state_slot_count.to_le_bytes());
    encoded.extend_from_slice(&header.payload_bytes.to_le_bytes());
    let header_crc = checksum(&encoded);
    encoded.extend_from_slice(&header_crc.to_le_bytes());
    Ok(encoded)
}

fn expected_payload_bytes(header: &EntryHeader) -> Result<u64> {
    let kv_total = header
        .block_count
        .checked_mul(header.kv_bytes_per_block)
        .ok_or_else(|| anyhow!("entry header KV segment size overflow"))?;
    let state_total = header
        .state_slot_count
        .checked_mul(header.state_bytes_per_slot)
        .ok_or_else(|| anyhow!("entry header state segment size overflow"))?;
    kv_total
        .checked_add(state_total)
        .ok_or_else(|| anyhow!("entry header payload size overflow"))
}

/// Reads a persist entry, validating magic, version, header checksum, rank/world_size,
/// payload length, and payload checksum.
///
/// Returns `(header, payload, payload_checksum)`.
pub fn read_entry(
    path: &Path,
    expect_rank: u32,
    expect_world_size: u32,
) -> Result<(EntryHeader, Vec<u8>, u64)> {
    let bytes = fs::read(path)
        .with_context(|| format!("failed to read persist entry {}", path.display()))?;
    if bytes.len() < HEADER_LEN {
        bail!(
            "truncated entry header: expected at least {} bytes, got {}",
            HEADER_LEN,
            bytes.len()
        );
    }
    let magic = read_u64(&bytes, 0, "magic")?;
    if magic != ENTRY_MAGIC {
        bail!("invalid entry magic: expected {ENTRY_MAGIC:#018x}, got {magic:#018x}");
    }
    let version = read_u32(&bytes, 8, "version")?;
    if version != FORMAT_VERSION {
        bail!("unsupported entry version: expected {FORMAT_VERSION}, got {version}");
    }
    let header_body = bytes
        .get(..HEADER_BODY_LEN)
        .ok_or_else(|| anyhow!("truncated entry header"))?;
    let stored_header_crc = read_u64(&bytes, HEADER_BODY_LEN, "header checksum")?;
    let computed_header_crc = checksum(header_body);
    if stored_header_crc != computed_header_crc {
        bail!(
            "entry header checksum mismatch: stored {stored_header_crc:#018x}, computed {computed_header_crc:#018x}"
        );
    }

    let tier_byte = *bytes
        .get(24)
        .ok_or_else(|| anyhow!("truncated entry header while reading tier"))?;
    let header = EntryHeader {
        version,
        rank: read_u32(&bytes, 12, "rank")?,
        world_size: read_u32(&bytes, 16, "world_size")?,
        block_size: read_u32(&bytes, 20, "block_size")?,
        tier: tier_from_byte(tier_byte)?,
        kv_bytes_per_block: read_u64(&bytes, 25, "kv_bytes_per_block")?,
        state_bytes_per_slot: read_u64(&bytes, 33, "state_bytes_per_slot")?,
        fingerprint: u128::from_le_bytes(read_fixed::<16>(&bytes, 41, "fingerprint")?),
        token_count: read_u64(&bytes, 57, "token_count")?,
        block_count: read_u64(&bytes, 65, "block_count")?,
        state_slot_count: read_u64(&bytes, 73, "state_slot_count")?,
        payload_bytes: read_u64(&bytes, 81, "payload_bytes")?,
    };

    if header.rank != expect_rank {
        bail!(
            "entry rank mismatch: expected {expect_rank}, got {}",
            header.rank
        );
    }
    if header.world_size != expect_world_size {
        bail!(
            "entry world_size mismatch: expected {expect_world_size}, got {}",
            header.world_size
        );
    }
    let segment_total = expected_payload_bytes(&header)?;
    if segment_total != header.payload_bytes {
        bail!(
            "entry header payload size mismatch: segments total {segment_total} bytes, header declares {} bytes",
            header.payload_bytes
        );
    }

    let payload_len = usize::try_from(header.payload_bytes).map_err(|_| {
        anyhow!(
            "entry payload size {} exceeds platform limit",
            header.payload_bytes
        )
    })?;
    let expected_total = HEADER_LEN
        .checked_add(payload_len)
        .and_then(|value| value.checked_add(TRAILER_LEN))
        .ok_or_else(|| anyhow!("entry total size overflow"))?;
    if bytes.len() != expected_total {
        bail!(
            "entry payload checksum length mismatch: expected {expected_total} total bytes for {} payload bytes, got {} bytes",
            header.payload_bytes,
            bytes.len()
        );
    }
    let payload_end = HEADER_LEN + payload_len;
    let payload = bytes
        .get(HEADER_LEN..payload_end)
        .ok_or_else(|| anyhow!("truncated entry payload"))?;
    let stored_payload_crc = read_u64(&bytes, payload_end, "payload checksum")?;
    let computed_payload_crc = checksum(payload);
    if stored_payload_crc != computed_payload_crc {
        bail!(
            "entry payload checksum mismatch: stored {stored_payload_crc:#018x}, computed {computed_payload_crc:#018x}"
        );
    }
    Ok((header, payload.to_vec(), stored_payload_crc))
}

/// Encodes and atomically writes one persist entry. Returns total bytes written.
pub fn write_entry(path: &Path, header: &EntryHeader, payload: &[u8]) -> Result<u64> {
    if header.version != FORMAT_VERSION {
        bail!(
            "unsupported entry version: expected {FORMAT_VERSION}, got {}",
            header.version
        );
    }
    let payload_len =
        u64::try_from(payload.len()).map_err(|_| anyhow!("entry payload length exceeds u64"))?;
    if header.payload_bytes != payload_len {
        bail!(
            "entry header payload_bytes {} does not match payload length {payload_len}",
            header.payload_bytes
        );
    }
    let segment_total = expected_payload_bytes(header)?;
    if segment_total != payload_len {
        bail!(
            "entry payload length {payload_len} does not match header segments total {segment_total} bytes"
        );
    }
    let header_bytes = encode_header(header)?;
    let payload_crc = checksum(payload);
    let total_len = HEADER_LEN
        .checked_add(payload.len())
        .and_then(|value| value.checked_add(TRAILER_LEN))
        .ok_or_else(|| anyhow!("entry total size overflow"))?;
    let mut bytes = Vec::with_capacity(total_len);
    bytes.extend_from_slice(&header_bytes);
    bytes.extend_from_slice(payload);
    bytes.extend_from_slice(&payload_crc.to_le_bytes());
    write_atomic(path, &bytes)?;
    Ok(bytes.len() as u64)
}

/// Streaming counterpart of [`write_entry`] for payloads too large to materialize:
/// chunks append directly to `<path>.tmp` (FNV-1a folds incrementally, so the running
/// state is exact), and `finish` appends the crc trailer, fsyncs, and renames — files
/// are byte-identical to [`write_entry`] with the same tmp+rename atomicity and the
/// same `0600` mode. Dropping an unfinished writer removes its `.tmp`, so a failed
/// entry never leaves a partial file (mirrors `write_atomic` failure cleanup).
/// Process-side memory stays O(chunk): nothing scales with the payload size.
pub struct EntryStreamWriter {
    tmp_path: PathBuf,
    final_path: PathBuf,
    file: Option<File>,
    header: EntryHeader,
    payload_len: u64,
    crc: u64,
}

impl EntryStreamWriter {
    /// Validates the header exactly like [`write_entry`] and opens the tmp sibling with
    /// the encoded header already written.
    pub fn begin(path: &Path, header: &EntryHeader) -> Result<Self> {
        if header.version != FORMAT_VERSION {
            bail!(
                "unsupported entry version: expected {FORMAT_VERSION}, got {}",
                header.version
            );
        }
        let tmp_path = tmp_sibling_path(path)?;
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&tmp_path)
            .with_context(|| format!("failed to create temp file {}", tmp_path.display()))?;
        file.set_permissions(fs::Permissions::from_mode(0o600))
            .with_context(|| format!("failed to set permissions on {}", tmp_path.display()))?;
        file.write_all(&encode_header(header)?)
            .with_context(|| format!("failed to write temp file {}", tmp_path.display()))?;
        Ok(Self {
            tmp_path,
            final_path: path.to_path_buf(),
            file: Some(file),
            header: header.clone(),
            payload_len: 0,
            crc: FNV_OFFSET_BASIS,
        })
    }

    /// Appends one payload chunk to the tmp file, folding it into the running FNV-1a
    /// checksum. Composition: folding chunks in order reproduces `checksum` of the
    /// concatenated payload exactly.
    pub fn write_payload(&mut self, chunk: &[u8]) -> Result<()> {
        let file = self
            .file
            .as_mut()
            .ok_or_else(|| anyhow!("entry writer already finished"))?;
        for &byte in chunk {
            self.crc ^= u64::from(byte);
            self.crc = self.crc.wrapping_mul(FNV_PRIME);
        }
        self.payload_len = self
            .payload_len
            .checked_add(chunk.len() as u64)
            .ok_or_else(|| anyhow!("entry payload length exceeds u64"))?;
        file.write_all(chunk)
            .with_context(|| format!("failed to write temp file {}", self.tmp_path.display()))
    }

    /// Verifies the emitted length against the header, appends the crc trailer, fsyncs,
    /// and renames tmp onto the final path. Returns the total bytes of the committed file.
    pub fn finish(mut self) -> Result<u64> {
        let outcome = self.finish_inner();
        if outcome.is_err() {
            let _ = fs::remove_file(&self.tmp_path);
        }
        outcome
    }

    fn finish_inner(&mut self) -> Result<u64> {
        if self.header.payload_bytes != self.payload_len {
            bail!(
                "entry header payload_bytes {} does not match payload length {}",
                self.header.payload_bytes,
                self.payload_len
            );
        }
        let segment_total = expected_payload_bytes(&self.header)?;
        if segment_total != self.payload_len {
            bail!(
                "entry payload length {} does not match header segments total {segment_total} bytes",
                self.payload_len
            );
        }
        let crc = self.crc;
        let file = self
            .file
            .as_mut()
            .ok_or_else(|| anyhow!("entry writer already finished"))?;
        file.write_all(&crc.to_le_bytes())
            .with_context(|| format!("failed to write temp file {}", self.tmp_path.display()))?;
        file.sync_all()
            .with_context(|| format!("failed to fsync temp file {}", self.tmp_path.display()))?;
        drop(self.file.take());
        fs::rename(&self.tmp_path, &self.final_path).with_context(|| {
            format!(
                "failed to rename {} to {}",
                self.tmp_path.display(),
                self.final_path.display()
            )
        })?;
        HEADER_LEN
            .checked_add(usize::try_from(self.payload_len).unwrap_or(usize::MAX))
            .and_then(|value| value.checked_add(TRAILER_LEN))
            .map(|value| value as u64)
            .ok_or_else(|| anyhow!("entry total size overflow"))
    }
}

impl Drop for EntryStreamWriter {
    fn drop(&mut self) {
        // Abandoned (errored) entry: never leave a partial `.tmp` behind.
        if self.file.take().is_some() {
            let _ = fs::remove_file(&self.tmp_path);
        }
    }
}
