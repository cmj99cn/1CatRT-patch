// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3 — real-rank persist source (task P4-FIX split from `persist.rs` to stay
// inside the V2 LOC governance cap; behaviour unchanged except the none-slab error text).
//
// Existing D2H evict routines through one reusable pinned staging buffer; L2 bytes memcpy
// straight out of the host slab.

use anyhow::{Context, Result, anyhow, bail};
use onecat_kv::persist::STAGING_BYTES_PER_RANK;
use onecat_models::ModelRunner;
use onecat_ops::{Event, HostMutPtr, OnecatStream, PinnedBuf, Session, Stream};

use super::super::host_kv_slab::RankHiCacheHost;
use super::RankPersistSource;

/// GPU/hybrid rank source: L1 blocks + GPU GDN slots DMA through a single circular
/// `STAGING_BYTES_PER_RANK` pinned buffer; L2 bytes memcpy straight out of the host slab.
pub struct GpuRankPersistSource<'a> {
    runner: &'a dyn ModelRunner,
    host: Option<&'a RankHiCacheHost>,
    staging: PinnedBuf<u8>,
    dma: Stream,
    done: Event,
    kv_bytes_per_block: usize,
    state_bytes_per_slot: usize,
}

impl<'a> GpuRankPersistSource<'a> {
    pub fn new(
        sess: &Session,
        runner: &'a dyn ModelRunner,
        host: Option<&'a RankHiCacheHost>,
        kv_bytes_per_block: usize,
        state_bytes_per_slot: usize,
    ) -> Result<Self> {
        let runner_kv = runner.kv_host_bytes_per_block();
        if runner_kv != kv_bytes_per_block {
            bail!(
                "runner advertises {runner_kv} host KV bytes per block, save job expects {kv_bytes_per_block}"
            );
        }
        let runner_gdn = runner.gdn_host_bytes_per_slot();
        if runner_gdn != state_bytes_per_slot {
            bail!(
                "runner advertises {runner_gdn} host GDN bytes per slot, save job expects {state_bytes_per_slot}"
            );
        }
        Ok(Self {
            runner,
            host,
            staging: PinnedBuf::zeroed(STAGING_BYTES_PER_RANK)?,
            dma: Stream::new(sess, false)?,
            done: Event::new(sess, false)?,
            kv_bytes_per_block,
            state_bytes_per_slot,
        })
    }

    fn flush(&mut self, used: usize, emit: &mut dyn FnMut(&[u8]) -> Result<()>) -> Result<()> {
        if used == 0 {
            return Ok(());
        }
        self.dma.sync()?;
        emit(&self.staging.as_slice()[..used])
    }

    fn unit_guard(unit: usize, units: usize, what: &str) -> Result<()> {
        if units == 0 {
            return Ok(());
        }
        if unit == 0 {
            bail!("runner advertises 0 host bytes per {what} but the save job needs {units}");
        }
        if unit > STAGING_BYTES_PER_RANK {
            bail!(
                "single {what} ({unit} bytes) exceeds the {} byte persist staging buffer",
                STAGING_BYTES_PER_RANK
            );
        }
        Ok(())
    }

    fn pump<F>(
        &mut self,
        units: usize,
        unit: usize,
        emit: &mut dyn FnMut(&[u8]) -> Result<()>,
        mut issue: F,
    ) -> Result<()>
    where
        F: FnMut(HostMutPtr, OnecatStream, &Event) -> Result<usize>,
    {
        let mut used = 0usize;
        for index in 0..units {
            if used + unit > STAGING_BYTES_PER_RANK {
                self.flush(used, emit)?;
                used = 0;
            }
            let dst = self.staging.as_host_mut_ptr().byte_add(used);
            let written = issue(dst, self.dma.raw(), &self.done)
                .with_context(|| format!("D2H unit {index} failed"))?;
            if written != unit {
                bail!("D2H unit {index} wrote {written} bytes, expected {unit}");
            }
            used += unit;
        }
        self.flush(used, emit)
    }
}

impl RankPersistSource for GpuRankPersistSource<'_> {
    fn read_l1_blocks(
        &mut self,
        blocks: &[i32],
        emit: &mut dyn FnMut(&[u8]) -> Result<()>,
    ) -> Result<()> {
        Self::unit_guard(self.kv_bytes_per_block, blocks.len(), "KV block")?;
        let runner = self.runner;
        let mut offset = 0usize;
        self.pump(
            blocks.len(),
            self.kv_bytes_per_block,
            emit,
            |dst, stream, ev| {
                let block = blocks[offset];
                offset += 1;
                runner.evict_kv_block_to_host_async(block as usize, dst, stream, ev)
            },
        )
    }

    fn read_l1_states(
        &mut self,
        slots: &[i32],
        emit: &mut dyn FnMut(&[u8]) -> Result<()>,
    ) -> Result<()> {
        Self::unit_guard(self.state_bytes_per_slot, slots.len(), "GDN slot")?;
        let runner = self.runner;
        let mut offset = 0usize;
        self.pump(
            slots.len(),
            self.state_bytes_per_slot,
            emit,
            |dst, stream, ev| {
                let slot = slots[offset];
                offset += 1;
                runner.evict_gdn_slot_to_host_async(slot as usize, dst, stream, ev)
            },
        )
    }

    fn read_l2_blocks(
        &mut self,
        slot_ids: &[usize],
        emit: &mut dyn FnMut(&[u8]) -> Result<()>,
    ) -> Result<()> {
        let host = self.host.ok_or_else(|| {
            anyhow!(
                "save job requests {} L2 KV slots but this rank has no host HiCache slab \
                 (prefix L2 tier is budget-disabled by HostKvPlan; a slot-bearing entry \
                 means the persist snapshot and the rank buffer topology disagree)",
                slot_ids.len()
            )
        })?;
        for &slot in slot_ids {
            emit(host.persist_l2_kv_view(slot)?)?;
        }
        Ok(())
    }

    fn read_l2_states(
        &mut self,
        slot_ids: &[usize],
        emit: &mut dyn FnMut(&[u8]) -> Result<()>,
    ) -> Result<()> {
        let host = self.host.ok_or_else(|| {
            anyhow!(
                "save job requests {} L2 GDN slots but this rank has no host HiCache slab \
                 (prefix L2 tier is budget-disabled by HostKvPlan; a slot-bearing entry \
                 means the persist snapshot and the rank buffer topology disagree)",
                slot_ids.len()
            )
        })?;
        for &slot in slot_ids {
            emit(host.persist_l2_gdn_view(slot)?)?;
        }
        Ok(())
    }
}
