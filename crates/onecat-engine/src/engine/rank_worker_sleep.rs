// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Rank worker `WorkerCmd::Sleep` sidecar impl (mechanical split from `rank_worker` to stay
// inside the V2 LOC governance cap; behaviour is unchanged).

use anyhow::Result;
use onecat_models::blocks::step_io;
use onecat_ops::{OnecatStream, SmPartition};
use tracing::info;

use super::super::rank_worker_init::{ActiveRankState, RankCtx, query_used_vram};
use super::super::types::WorkerResult;

/// Drains and releases all rank GPU state (weights, KV cache, CUDA graphs) for a sleep
/// request, returning the freed/remaining VRAM accounting reported to the coordinator.
pub(super) fn run_sleep_cmd(
    ctx: &RankCtx,
    active: &mut Option<ActiveRankState>,
    main_restricted: &mut Option<SmPartition>,
    stream: OnecatStream,
) -> Result<WorkerResult> {
    let before_used = query_used_vram(ctx.sess.device_id());
    step_io::clear_active_decode_ring();
    if let Some(st) = active.as_mut() {
        let _ = st.overlap.drain_streams(stream);
        if let Some(ref hc) = st.hicache_host {
            let _ = hc.sync_stream();
        }
    }
    if let Some(p) = main_restricted {
        let _ = p.sync();
    }
    let _ = ctx.sess.sync();
    *active = None;
    if ctx.rank == 0 {
        ctx.shared_host_kv.clear();
    }
    let _ = ctx.sess.sync();
    ctx.graph_barrier.wait();
    let remaining_vram_bytes = query_used_vram(ctx.sess.device_id());
    let freed_vram_bytes = before_used.saturating_sub(remaining_vram_bytes);
    info!(
        rank = ctx.rank,
        freed_mb = format_args!("{:.1}", freed_vram_bytes as f64 / (1024.0 * 1024.0)),
        remaining_mb = format_args!("{:.1}", remaining_vram_bytes as f64 / (1024.0 * 1024.0)),
        "rank worker entered sleep (GPU weights, KV cache & CUDA graphs released)"
    );
    Ok(WorkerResult::Slept {
        freed_vram_bytes,
        remaining_vram_bytes,
    })
}
