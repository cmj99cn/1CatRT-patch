// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — `adaptive.bin` (ONECADP1) sidecar codec: explicit little-endian encoding,
// FNV checksum trailer and atomic write, so a graceful-shutdown save survives any crash.

use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};
use onecat_kv::persist::format::{checksum, write_atomic};

use crate::scheduler::{AdaptiveCounters, AdaptivePrice, AdaptiveShape, MAX_K};

/// `adaptive.bin` magic ("ONECADP1") for the serialized spec-pricing counters.
const ADAPTIVE_MAGIC: u64 = u64::from_le_bytes(*b"ONECADP1");
const ADAPTIVE_VERSION: u32 = 1;

/// Serializes `AdaptiveCounters` (all fields `Copy`, deterministic cell order) atomically.
pub fn write_adaptive(dir: &Path, counters: &AdaptiveCounters) -> Result<()> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&ADAPTIVE_MAGIC.to_le_bytes());
    bytes.extend_from_slice(&ADAPTIVE_VERSION.to_le_bytes());
    bytes.extend_from_slice(&counters.overrides.to_le_bytes());
    for &sample in &counters.samples {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    let cell_count = u32::try_from(counters.cells.len())
        .map_err(|_| anyhow!("adaptive cell count exceeds u32"))?;
    bytes.extend_from_slice(&cell_count.to_le_bytes());
    for (shape, prices) in &counters.cells {
        bytes.extend_from_slice(&u64::try_from(shape.rows).unwrap_or(u64::MAX).to_le_bytes());
        bytes.extend_from_slice(
            &u64::try_from(shape.context_log2)
                .unwrap_or(u64::MAX)
                .to_le_bytes(),
        );
        bytes.push(u8::from(shape.logits));
        for price in prices {
            bytes.extend_from_slice(&price.seconds.to_bits().to_le_bytes());
            bytes.extend_from_slice(
                &u64::try_from(price.samples)
                    .unwrap_or(u64::MAX)
                    .to_le_bytes(),
            );
        }
    }
    let digest = checksum(&bytes);
    bytes.extend_from_slice(&digest.to_le_bytes());
    write_atomic(&dir.join("adaptive.bin"), &bytes)
}

/// Reads `adaptive.bin`; a missing file yields `Ok(None)`, corruption is a hard error.
pub fn read_adaptive(dir: &Path) -> Result<Option<AdaptiveCounters>> {
    let path = dir.join("adaptive.bin");
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(anyhow::Error::new(err).context(format!(
                "failed to read adaptive counters {}",
                path.display()
            )));
        }
    };
    let counters = decode_adaptive(&bytes)
        .with_context(|| format!("corrupt adaptive counters {}", path.display()))?;
    Ok(Some(counters))
}

struct AdaptiveCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl AdaptiveCursor<'_> {
    fn take(&mut self, len: usize, what: &str) -> Result<&[u8]> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| anyhow!("adaptive persist offset overflow while reading {what}"))?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| anyhow!("truncated adaptive persist file while reading {what}"))?;
        self.pos = end;
        Ok(slice)
    }

    fn u64le(&mut self, what: &str) -> Result<u64> {
        let slice = self.take(8, what)?;
        let raw: [u8; 8] = slice
            .try_into()
            .map_err(|_| anyhow!("truncated adaptive persist file while reading {what}"))?;
        Ok(u64::from_le_bytes(raw))
    }

    fn u32le(&mut self, what: &str) -> Result<u32> {
        let slice = self.take(4, what)?;
        let raw: [u8; 4] = slice
            .try_into()
            .map_err(|_| anyhow!("truncated adaptive persist file while reading {what}"))?;
        Ok(u32::from_le_bytes(raw))
    }
}

fn decode_adaptive(bytes: &[u8]) -> Result<AdaptiveCounters> {
    const TRAILER: usize = 8;
    if bytes.len() < TRAILER {
        bail!("truncated adaptive persist file");
    }
    let body = &bytes[..bytes.len() - TRAILER];
    let trailer: [u8; TRAILER] = bytes[bytes.len() - TRAILER..]
        .try_into()
        .map_err(|_| anyhow!("truncated adaptive persist trailer"))?;
    let stored = u64::from_le_bytes(trailer);
    let computed = checksum(body);
    if stored != computed {
        bail!("adaptive persist checksum mismatch (stale partial write?)");
    }
    let mut cur = AdaptiveCursor {
        bytes: body,
        pos: 0,
    };
    if cur.u64le("magic")? != ADAPTIVE_MAGIC {
        bail!("invalid adaptive persist magic (expected ONECADP1)");
    }
    if cur.u32le("version")? != ADAPTIVE_VERSION {
        bail!("unsupported adaptive persist version");
    }
    let overrides = cur.u64le("overrides")?;
    let mut samples = Vec::with_capacity(MAX_K);
    for _ in 0..MAX_K {
        samples.push(cur.u64le("sample count")?);
    }
    let samples: [u64; MAX_K] = samples
        .try_into()
        .map_err(|_| anyhow!("adaptive sample vector length mismatch"))?;
    let cell_count = cur.u32le("cell count")?;
    let mut cells = Vec::new();
    for _ in 0..cell_count {
        let rows = usize::try_from(cur.u64le("cell rows")?).unwrap_or(usize::MAX);
        let context_log2 = usize::try_from(cur.u64le("cell context")?).unwrap_or(usize::MAX);
        let logits_byte = *cur
            .take(1, "cell logits")?
            .first()
            .ok_or_else(|| anyhow!("truncated adaptive persist file while reading logits"))?;
        let shape = AdaptiveShape {
            rows,
            context_log2,
            logits: logits_byte != 0,
        };
        let mut prices = Vec::with_capacity(MAX_K + 1);
        for _ in 0..MAX_K + 1 {
            let seconds = f64::from_bits(cur.u64le("price seconds")?);
            let price_samples = usize::try_from(cur.u64le("price samples")?).unwrap_or(usize::MAX);
            prices.push(AdaptivePrice {
                seconds,
                samples: price_samples,
            });
        }
        let prices: [AdaptivePrice; MAX_K + 1] = prices
            .try_into()
            .map_err(|_| anyhow!("adaptive price row length mismatch"))?;
        cells.push((shape, prices));
    }
    if cur.pos != body.len() {
        bail!(
            "adaptive persist file has {} trailing bytes",
            body.len() - cur.pos
        );
    }
    Ok(AdaptiveCounters {
        overrides,
        samples,
        cells,
    })
}
