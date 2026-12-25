// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Real GPU/hybrid implementation of the RESTOREALL rank sink (task 10):
// the exact reverse of `GpuRankPersistSource` — L1 blocks & claimed GDN slots DMA in through
// one reusable pinned staging buffer, L2 bytes land in the pinned host slab / per-slot host
// GDN buffers via plain memcpys (zero DMA, spec §1). Split out of `persist_restore.rs` to
// keep that orchestration file under the 800-line tier cap.

use anyhow::{Result, anyhow, bail};
use onecat_models::ModelRunner;
use onecat_ops::{Event, PinnedBuf, Session, Stream};

use super::persist_restore::RankRestoreSink;
use super::rank_worker_init::RankHiCacheHost;

// ---------------------------------------------------------------------------
// Real rank sink: H2D through one reusable pinned staging buffer; L2 via host memcpys.
// ---------------------------------------------------------------------------

/// GPU/hybrid rank sink: L1 blocks + claimed GDN slots DMA from a single pinned staging buffer
/// (the exact reverse of `GpuRankPersistSource`); L2 bytes memcpy into the pinned host slab and
/// the per-slot host GDN buffers, zero DMA (spec §1).
pub(super) struct GpuRankRestoreSink<'a> {
    runner: &'a dyn ModelRunner,
    host: Option<&'a mut RankHiCacheHost>,
    staging: PinnedBuf<u8>,
    dma: Stream,
    done: Event,
    kv_bytes_per_block: usize,
    state_bytes_per_slot: usize,
}

impl<'a> GpuRankRestoreSink<'a> {
    pub(super) fn new(
        sess: &Session,
        runner: &'a dyn ModelRunner,
        host: Option<&'a mut RankHiCacheHost>,
        kv_bytes_per_block: usize,
        state_bytes_per_slot: usize,
    ) -> Result<Self> {
        let runner_kv = runner.kv_host_bytes_per_block();
        if runner_kv != kv_bytes_per_block {
            bail!(
                "runner advertises {runner_kv} host KV bytes per block, restore job expects {kv_bytes_per_block}"
            );
        }
        let runner_gdn = runner.gdn_host_bytes_per_slot();
        if runner_gdn != state_bytes_per_slot {
            bail!(
                "runner advertises {runner_gdn} host GDN bytes per slot, restore job expects {state_bytes_per_slot}"
            );
        }
        Ok(Self {
            runner,
            host,
            staging: PinnedBuf::zeroed(kv_bytes_per_block.max(state_bytes_per_slot).max(1))?,
            dma: Stream::new(sess, false)?,
            done: Event::new(sess, false)?,
            kv_bytes_per_block,
            state_bytes_per_slot,
        })
    }

    fn staging_copy(&mut self, bytes: &[u8]) -> Result<()> {
        if bytes.len() > self.staging.len() {
            bail!(
                "restore unit ({} bytes) exceeds the {} byte staging buffer",
                bytes.len(),
                self.staging.len()
            );
        }
        // The previous unit's H2D must have finished reading the staging buffer before it is
        // overwritten (one unit in flight at a time).
        self.dma.sync()?;
        self.staging.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
        Ok(())
    }

    fn host_mut(&mut self) -> Result<&mut RankHiCacheHost> {
        self.host.as_deref_mut().ok_or_else(|| {
            anyhow!(
                "restore job contains L2 entries but this rank never allocated a host HiCache slab"
            )
        })
    }
}

impl RankRestoreSink for GpuRankRestoreSink<'_> {
    fn write_l1_block(&mut self, block: i32, bytes: &[u8]) -> Result<usize> {
        if self.kv_bytes_per_block == 0 || bytes.len() != self.kv_bytes_per_block {
            bail!("L1 KV unit mismatch: {} bytes", bytes.len());
        }
        self.staging_copy(bytes)?;
        let written = self.runner.prefetch_kv_block_from_host_async(
            self.staging.as_host_ptr(),
            block as usize,
            self.dma.raw(),
            &self.done,
        )?;
        self.done.sync()?;
        if written != bytes.len() {
            bail!("L1 KV H2D wrote {written} bytes, expected {}", bytes.len());
        }
        Ok(written)
    }

    fn write_l1_state(&mut self, gdn_slot: i32, bytes: &[u8]) -> Result<usize> {
        if self.state_bytes_per_slot == 0 || bytes.len() != self.state_bytes_per_slot {
            bail!("GDN unit mismatch: {} bytes", bytes.len());
        }
        self.staging_copy(bytes)?;
        let written = self.runner.prefetch_gdn_slot_from_host_async(
            self.staging.as_host_ptr(),
            gdn_slot as usize,
            self.dma.raw(),
            &self.done,
        )?;
        self.done.sync()?;
        if written != bytes.len() {
            bail!("GDN H2D wrote {written} bytes, expected {}", bytes.len());
        }
        Ok(written)
    }

    fn write_l2_kv(&mut self, l2_slot: usize, bytes: &[u8]) -> Result<usize> {
        let unit = self.kv_bytes_per_block;
        if unit == 0 || bytes.len() != unit {
            bail!("L2 KV unit mismatch: {} bytes", bytes.len());
        }
        let host = self.host_mut()?;
        let start = l2_slot
            .checked_mul(unit)
            .ok_or_else(|| anyhow!("persist L2 slot {l2_slot} offset overflow"))?;
        let end = start
            .checked_add(unit)
            .ok_or_else(|| anyhow!("persist L2 slot {l2_slot} range overflow"))?;
        let dst = host
            .kv_slab
            .as_mut_slice()
            .get_mut(start..end)
            .ok_or_else(|| anyhow!("persist L2 slot {l2_slot} exceeds the host slab"))?;
        dst.copy_from_slice(bytes);
        Ok(unit)
    }

    fn write_l2_gdn(&mut self, l2_slot: usize, bytes: &[u8]) -> Result<usize> {
        let unit = self.state_bytes_per_slot;
        if unit == 0 || bytes.len() != unit {
            bail!("L2 GDN unit mismatch: {} bytes", bytes.len());
        }
        let host = self.host_mut()?;
        let buf = match host.gdn_bufs.entry(l2_slot) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            // Restore-time buffers are freshly pinned at the runner's GDN slot size (the same
            // size the normal evict path recycles); no recycle pool borrow across modules.
            std::collections::hash_map::Entry::Vacant(vacancy) => {
                vacancy.insert(PinnedBuf::zeroed(unit)?)
            }
        };
        if buf.len() != unit {
            bail!(
                "host GDN buffer for L2 slot {l2_slot} holds {} bytes, expected {unit}",
                buf.len()
            );
        }
        buf.as_mut_slice().copy_from_slice(bytes);
        Ok(unit)
    }
}
