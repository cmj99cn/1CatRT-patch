// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Per-rank `OverlapScheduler v2` async D2H state (split out of `types.rs`
// under the 800-line tier cap): the D2H stream, hardware events, ping-pong token ring and the
// Mini-PD lookahead launch/continue helpers. Re-exported from `types` so every existing
// `types::OverlapRankState` path keeps compiling.

use anyhow::{Result, bail};
use onecat_models::ModelRunner;
use onecat_models::blocks::step_io;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, Event, GraphCache, OnecatStream, PinnedBuf,
    Session, Stream, comm as ops_comm, mem as ops_mem, stream_sync,
};
use onecat_plan::ModelFamily;

use super::types::{LookaheadPlan, WorkerResult};
use std::collections::HashSet;

/// Per-rank async D2H stream, hardware events & ping-pong token ring for `OverlapScheduler v2`.
pub(super) struct OverlapRankState {
    pub(super) d2h_stream: Stream,
    pub(super) step_done_event: Event,
    pub(super) d2h_done_events: [Event; 2],
    pub(super) cancel_events: [Event; 2],
    pub(super) d_out_ring: [DeviceBuffer; 2],
    pub(super) h_out_ring: [PinnedBuf<i32>; 2],
    pub(super) active_slot: usize,
    pub(super) in_flight_slot: Option<usize>,
    pub(super) in_flight_batch: i32,
}

impl OverlapRankState {
    pub(super) fn alloc(sess: &Session, max_batch: usize, stream: OnecatStream) -> Result<Self> {
        let cap = max_batch.max(1);
        Ok(Self {
            d2h_stream: Stream::new(sess, false)?,
            step_done_event: Event::new(sess, false)?,
            d2h_done_events: [Event::new(sess, false)?, Event::new(sess, false)?],
            cancel_events: [Event::new(sess, false)?, Event::new(sess, false)?],
            d_out_ring: [
                sess.alloc_zeroed(cap * 4, stream)?,
                sess.alloc_zeroed(cap * 4, stream)?,
            ],
            h_out_ring: [PinnedBuf::zeroed(cap)?, PinnedBuf::zeroed(cap)?],
            active_slot: 0,
            in_flight_slot: None,
            in_flight_batch: 0,
        })
    }

    pub(super) fn kick_async_d2h(
        &mut self,
        slot: usize,
        b: usize,
        rank: usize,
        compute_stream: OnecatStream,
    ) -> Result<()> {
        if rank != 0 || b == 0 {
            return Ok(());
        }
        ops_mem::event_record(&self.step_done_event, compute_stream)?;
        ops_mem::stream_wait_event(self.d2h_stream.raw(), &self.step_done_event)?;
        ops_mem::memcpy_d2h_slice_async(
            &mut self.h_out_ring[slot][..b],
            DevicePtr::from_buf(&self.d_out_ring[slot]),
            self.d2h_stream.raw(),
        )?;
        ops_mem::event_record(&self.d2h_done_events[slot], self.d2h_stream.raw())
    }

    pub(super) fn wait_and_read(&self, slot: usize, b: usize, rank: usize) -> Result<Vec<i32>> {
        if rank != 0 {
            return Ok(Vec::new());
        }
        if b > 0 {
            self.d2h_done_events[slot].sync()?;
        }
        Ok(self.h_out_ring[slot][..b].to_vec())
    }

    pub(super) fn drain_streams(&mut self, compute_stream: OnecatStream) -> Result<()> {
        self.in_flight_slot = None;
        self.in_flight_batch = 0;
        stream_sync(compute_stream)?;
        self.d2h_stream.sync()?;
        Ok(())
    }

    pub(super) fn can_lookahead(
        family: ModelFamily,
        graph_cache: &GraphCache,
        captured_decode_buckets: &HashSet<usize>,
        plan: Option<LookaheadPlan>,
    ) -> Option<LookaheadPlan> {
        plan.filter(|la| {
            family.supports_decode_lookahead()
                && captured_decode_buckets.contains(&la.bucket)
                && graph_cache.has(la.bucket as u64)
                && step_io::has_active_decode_ring()
        })
    }

    pub(super) fn broadcast_if_replicated(
        world_size: usize,
        comm: Option<&Comm>,
        runner: &dyn ModelRunner,
        buf: &DeviceBuffer,
        b: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if !runner.lm_head_is_sharded() && world_size > 1 {
            let c = comm.ok_or_else(|| anyhow::anyhow!("TP > 1 requires Comm"))?;
            ops_comm::broadcast(c, DeviceMutPtr::from_buf(buf), (b as usize) * 4, 0, stream)?;
        }
        Ok(())
    }

    pub(super) fn launch_lookahead(
        &mut self,
        meta: (usize, usize, i32, LookaheadPlan),
        comm: Option<&Comm>,
        runner: &mut dyn ModelRunner,
        graph_cache: &GraphCache,
        slots: (usize, usize),
        stream: OnecatStream,
    ) -> Result<()> {
        let (rank, world_size, b, la) = meta;
        let (prev_slot, next_slot) = slots;
        let prev_ptr = DevicePtr::from_buf(&self.d_out_ring[prev_slot]);
        if !step_io::advance_active_decode_ring(prev_ptr, b, stream)? {
            bail!("active decode ring unavailable during lookahead");
        }
        graph_cache.launch(la.bucket as u64, stream)?;
        let dst = self.d_out_ring[next_slot].as_mut_ptr() as *mut i32;
        runner.greedy_argmax_prepared(comm, b, dst, stream)?;
        let out_buf = &self.d_out_ring[next_slot];
        Self::broadcast_if_replicated(world_size, comm, runner, out_buf, b, stream)?;
        self.kick_async_d2h(next_slot, b as usize, rank, stream)?;
        self.in_flight_slot = Some(next_slot);
        self.in_flight_batch = b;
        self.active_slot = next_slot;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn continue_lookahead(
        &mut self,
        meta: (usize, usize, ModelFamily, i32),
        comm: Option<&Comm>,
        runner: &mut dyn ModelRunner,
        graph_cache: &GraphCache,
        captured_decode_buckets: &HashSet<usize>,
        next_lookahead: Option<LookaheadPlan>,
        stream: OnecatStream,
    ) -> Result<WorkerResult> {
        let (rank, world_size, family, batch_size) = meta;
        let cur_slot = self
            .in_flight_slot
            .take()
            .ok_or_else(|| anyhow::anyhow!("ContinueLookahead without in-flight slot"))?;
        let cur_b = self.in_flight_batch.max(batch_size);
        if let Some(la) =
            Self::can_lookahead(family, graph_cache, captured_decode_buckets, next_lookahead)
        {
            let (m, slots) = ((rank, world_size, cur_b, la), (cur_slot, cur_slot ^ 1));
            self.launch_lookahead(m, comm, runner, graph_cache, slots, stream)?;
            let tokens = self.wait_and_read(cur_slot, cur_b as usize, rank)?;
            return Ok(WorkerResult::Tokens {
                tokens,
                logprobs: None,
                lookahead_launched: true,
            });
        }
        let tokens = self.wait_and_read(cur_slot, cur_b as usize, rank)?;
        self.drain_streams(stream)?;
        Ok(WorkerResult::Tokens {
            tokens,
            logprobs: None,
            lookahead_launched: false,
        })
    }
}

impl Drop for OverlapRankState {
    fn drop(&mut self) {
        let _ = self.d2h_stream.sync();
    }
}
