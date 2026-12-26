// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM — Prefix-cache persist fingerprint: one u128 binding weights, config, and build.
//
// Weight files are sampled deterministically as: role label + path + size + first 1 MiB +
// last 1 MiB + 8 evenly-spaced 64 KiB windows from the middle span. Windows never overlap:
// small files are covered by the first/last windows only, and middle windows are clipped to
// their bucket, always hashing the bytes actually read.

use std::fs::File;
use std::io::{ErrorKind, Read, Seek, SeekFrom};
use std::path::Path;

use anyhow::{Context, Result, bail};

// Algorithm mirrored from `onecat-weights/src/cache.rs:16-33` (Fnv1a128); kept local because
// onecat-kv must stay free of a onecat-weights dependency.
const FNV1A_128_OFFSET: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;
const FNV1A_128_PRIME: u128 = 0x0000_0000_0100_0000_0000_0000_0000_013b;

const FIRST_WINDOW_BYTES: u64 = 1024 * 1024;
const LAST_WINDOW_BYTES: u64 = 1024 * 1024;
const MIDDLE_SAMPLE_COUNT: u64 = 8;
const MIDDLE_WINDOW_BYTES: u64 = 64 * 1024;
const IO_CHUNK_BYTES: usize = 64 * 1024;

/// Backend C ABI version; mirrors `ONECAT_ABI_VERSION` in the sys crate's `src/ffi.rs`
/// (onecat-kv has no dependency on that crate, per the strict crate DAG gate).
const BACKEND_ABI_VERSION: u32 = 20400;

/// Self-contained 128-bit FNV-1a hasher.
pub struct Fnv1a128(u128);

impl Fnv1a128 {
    pub fn new() -> Self {
        Self(FNV1A_128_OFFSET)
    }

    pub fn update(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0 ^ u128::from(byte)).wrapping_mul(FNV1A_128_PRIME);
        }
    }

    /// Feeds a little-endian length prefix followed by `bytes`.
    pub fn update_lp(&mut self, bytes: &[u8]) {
        self.update(&(bytes.len() as u64).to_le_bytes());
        self.update(bytes);
    }

    pub fn finish(&self) -> u128 {
        self.0
    }
}

impl Default for Fnv1a128 {
    fn default() -> Self {
        Self::new()
    }
}

/// Role tag separating files that could otherwise hash to the same byte sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Role {
    MainWeights,
    Tokenizer,
    DraftWeights,
    VisionProjector,
}

impl Role {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::MainWeights => "main_weights",
            Self::Tokenizer => "tokenizer",
            Self::DraftWeights => "draft_weights",
            Self::VisionProjector => "vision_projector",
        }
    }
}

/// Critical run configuration bound into the persist fingerprint.
#[derive(Debug, Clone, PartialEq)]
pub struct FingerprintConfig {
    pub kv_codec: String,
    pub max_context: usize,
    pub block_size: usize,
    pub tp_size: usize,
    pub pp_size: usize,
    pub mtp_steps: usize,
    pub spec_dynamic: bool,
    pub hicache_cpu_gb: f32,
    pub enable_prefix_cache: bool,
    pub schedule_policy: String,
    pub radix_eviction_policy: String,
    pub hybrid_checkpoints_level: String,
    pub enable_cudagraph: bool,
}

/// Hashes role-independent file identity: path + size + sampled content windows.
pub fn sample_file(path: &Path, h: &mut Fnv1a128) -> Result<()> {
    let mut file =
        File::open(path).with_context(|| format!("failed to open '{}'", path.display()))?;
    let metadata = file
        .metadata()
        .with_context(|| format!("failed to stat '{}'", path.display()))?;
    if !metadata.is_file() {
        bail!("cannot fingerprint non-regular file '{}'", path.display());
    }
    let size = metadata.len();

    h.update_lp(path.as_os_str().as_encoded_bytes());
    h.update(&size.to_le_bytes());

    let first_len = size.min(FIRST_WINDOW_BYTES);
    hash_range(&mut file, path, 0, first_len, h)?;

    let remaining_after_first = size - first_len;
    let tail_len = remaining_after_first.min(LAST_WINDOW_BYTES);
    let tail_start = size - tail_len;
    if tail_len > 0 {
        hash_range(&mut file, path, tail_start, tail_len, h)?;
    }

    let middle_start = first_len;
    let middle_end = tail_start;
    let middle_span = middle_end - middle_start;
    if middle_span > 0 {
        let span = u128::from(middle_span);
        let count = u128::from(MIDDLE_SAMPLE_COUNT);
        for index in 0..MIDDLE_SAMPLE_COUNT {
            let start_offset =
                u64::try_from(span * u128::from(index) / count).unwrap_or(middle_span);
            let end_offset =
                u64::try_from(span * u128::from(index + 1) / count).unwrap_or(middle_span);
            let bucket_len = end_offset - start_offset;
            let want = bucket_len.min(MIDDLE_WINDOW_BYTES);
            if want > 0 {
                hash_range(&mut file, path, middle_start + start_offset, want, h)?;
            }
        }
    }
    Ok(())
}

fn hash_range(file: &mut File, path: &Path, start: u64, len: u64, h: &mut Fnv1a128) -> Result<()> {
    if len == 0 {
        return Ok(());
    }
    file.seek(SeekFrom::Start(start))
        .with_context(|| format!("failed to seek '{}' to offset {start}", path.display()))?;
    let mut remaining = len;
    let mut buffer = vec![0u8; IO_CHUNK_BYTES];
    while remaining > 0 {
        let want = usize::try_from(remaining.min(buffer.len() as u64)).unwrap_or(buffer.len());
        let read = loop {
            match file.read(&mut buffer[..want]) {
                Ok(read) => break read,
                Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                Err(err) => {
                    return Err(anyhow::Error::new(err).context(format!(
                        "failed to read '{}' at offset {}",
                        path.display(),
                        start + (len - remaining)
                    )));
                }
            }
        };
        if read == 0 {
            break;
        }
        h.update(&buffer[..read]);
        remaining -= read as u64;
    }
    Ok(())
}

/// Fingerprints the loaded weight/tokenizer/draft files. Input order is normalized so the
/// same set of roles and files always yields the same digest.
pub fn weights_fingerprint(files: &[(Role, &Path)]) -> Result<u128> {
    let mut h = Fnv1a128::new();
    h.update(b"1cat-prefix-persist-weights-v1\0");
    let mut ordered = files.to_vec();
    ordered.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.as_os_str().cmp(b.1.as_os_str()))
    });
    h.update(&(ordered.len() as u64).to_le_bytes());
    for (role, path) in ordered {
        h.update_lp(role.as_str().as_bytes());
        sample_file(path, &mut h)?;
    }
    Ok(h.finish())
}

fn hash_usize(h: &mut Fnv1a128, value: usize) {
    h.update(&u64::try_from(value).unwrap_or(u64::MAX).to_le_bytes());
}

/// Fingerprints the critical configuration fields; `hicache_cpu_gb` is hashed via `f32::to_bits`.
pub fn config_fingerprint(cfg: &FingerprintConfig) -> u128 {
    let mut h = Fnv1a128::new();
    h.update(b"1cat-prefix-persist-config-v1\0");
    h.update_lp(cfg.kv_codec.as_bytes());
    hash_usize(&mut h, cfg.max_context);
    hash_usize(&mut h, cfg.block_size);
    hash_usize(&mut h, cfg.tp_size);
    hash_usize(&mut h, cfg.pp_size);
    hash_usize(&mut h, cfg.mtp_steps);
    h.update(&[u8::from(cfg.spec_dynamic)]);
    h.update(&cfg.hicache_cpu_gb.to_bits().to_le_bytes());
    h.update(&[u8::from(cfg.enable_prefix_cache)]);
    h.update_lp(cfg.schedule_policy.as_bytes());
    h.update_lp(cfg.radix_eviction_policy.as_bytes());
    h.update_lp(cfg.hybrid_checkpoints_level.as_bytes());
    h.update(&[u8::from(cfg.enable_cudagraph)]);
    h.finish()
}

/// Fingerprints engine version + backend ABI + backend library and executable file digests.
pub fn build_fingerprint(backend_lib: &Path, exe: &Path) -> Result<u128> {
    let mut h = Fnv1a128::new();
    h.update(b"1cat-prefix-persist-build-v1\0");
    h.update_lp(env!("CARGO_PKG_VERSION").as_bytes());
    h.update(&BACKEND_ABI_VERSION.to_le_bytes());
    sample_file(backend_lib, &mut h)?;
    sample_file(exe, &mut h)?;
    Ok(h.finish())
}

/// Combines the three independent fingerprints into the single persisted `u128`.
pub fn combine(weights: u128, config: u128, build: u128) -> u128 {
    let mut h = Fnv1a128::new();
    h.update(b"1cat-prefix-persist-combined-v1\0");
    h.update(&weights.to_le_bytes());
    h.update(&config.to_le_bytes());
    h.update(&build.to_le_bytes());
    h.finish()
}
