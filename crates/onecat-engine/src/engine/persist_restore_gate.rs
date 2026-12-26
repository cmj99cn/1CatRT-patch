// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.1.0 — RESTOREALL planning gate and report tail (port P3): the host GDN
// buffer cap gate for restored L2 entries, plus the `finish_report`/`container_label`
// helpers split out of `persist_restore.rs` to keep that orchestration file inside the
// 800-line tier cap. Child module of `persist_restore`.

use std::path::Path;
use std::time::Instant;

use onecat_kv::persist::plan::{Container, SkipReason};
use tracing::{info, warn};

use super::PersistRestoreReport;

pub(super) fn container_label(container: Container) -> &'static str {
    match container {
        Container::L1 => "L1",
        Container::L2 => "L2",
    }
}

/// Host GDN buffer cap gate for the restore plan (port P3, ledger ①).
///
/// Every restored L2 entry with GDN claims exactly one pinned host GDN buffer, and the
/// engine's `RankHiCacheHost::alloc_or_reuse_gdn_buf` enforces the SAME cap
/// (`L2HostHiCache::max_gdn_snapshots` mirrors `max_gdn_host_bufs`) by LRU-reclaiming the
/// oldest buffer. Filling that pool past the cap during restore would reclaim buffers of
/// just-restored entries while the metadata still marks them GDN-carrying — exactly the
/// "HiCache prefetch missing host GDN snapshot" bail. The gate consumes budget in plan
/// order (hottest-first, `last_tick` descending), so over-cap entries degrade to KV-only
/// instead (spec §6 degradation matrix). `max_gdn_snapshots == 0` means unbounded.
pub(super) struct GdnRestoreGate {
    budget: Option<usize>,
    downgraded: usize,
}

impl GdnRestoreGate {
    pub(super) fn new(max_gdn_snapshots: usize, live_gdn_snapshots: usize) -> Self {
        Self {
            budget: (max_gdn_snapshots > 0)
                .then(|| max_gdn_snapshots.saturating_sub(live_gdn_snapshots)),
            downgraded: 0,
        }
    }

    /// Returns `true` when a GDN-carrying entry must degrade to KV-only (budget spent).
    /// Entries without GDN never consume budget and are never denied.
    pub(super) fn denies_gdn(&mut self, has_gdn: bool, entry: &str) -> bool {
        if !has_gdn {
            return false;
        }
        match &mut self.budget {
            None => false,
            Some(0) => {
                self.downgraded += 1;
                warn!(
                    entry = %entry,
                    "persist: restore degrades L2 entry to KV-only (host GDN buffer cap reached)"
                );
                true
            }
            Some(budget) => {
                *budget -= 1;
                false
            }
        }
    }

    /// Number of entries the gate degraded to KV-only.
    pub(super) fn downgraded(&self) -> usize {
        self.downgraded
    }
}

#[allow(clippy::too_many_arguments)] // report tail: one parameter per report field (P3 split)
pub(super) fn finish_report(
    dir: &Path,
    index_len: usize,
    restored: usize,
    tokens: u64,
    bytes: u64,
    gdn_downgraded: usize,
    skipped: Vec<(String, SkipReason)>,
    t0: Instant,
) -> PersistRestoreReport {
    let ms = t0.elapsed().as_millis();
    info!(
        "persist: enabled dir={} index={} restored={restored} skipped={} gdn_downgraded={gdn_downgraded}",
        dir.display(),
        index_len,
        skipped.len()
    );
    PersistRestoreReport {
        restored,
        skipped,
        tokens,
        bytes,
        gdn_downgraded,
        ms,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unbounded_gate_never_denies() {
        // `max_gdn_snapshots == 0` is the engine's unbounded sentinel: no entry degrades.
        let mut gate = GdnRestoreGate::new(0, 0);
        for i in 0..64 {
            assert!(
                !gate.denies_gdn(true, "entry"),
                "step {i} must stay unbounded"
            );
        }
        assert_eq!(gate.downgraded(), 0);
    }

    #[test]
    fn bounded_gate_spends_budget_then_degrades_and_counts() {
        let mut gate = GdnRestoreGate::new(2, 0);
        assert!(!gate.denies_gdn(true, "hot"));
        // Non-GDN entries never touch the budget.
        assert!(!gate.denies_gdn(false, "kv-only"));
        assert!(!gate.denies_gdn(true, "warm"));
        assert!(
            gate.denies_gdn(true, "cold"),
            "third GDN entry is over the cap"
        );
        assert!(gate.denies_gdn(true, "coldest"));
        assert!(!gate.denies_gdn(false, "kv-only-again"));
        assert_eq!(gate.downgraded(), 2);
    }

    #[test]
    fn live_snapshots_reduce_the_budget_and_overflow_saturates() {
        let mut gate = GdnRestoreGate::new(3, 2);
        assert!(!gate.denies_gdn(true, "fits-one"));
        assert!(gate.denies_gdn(true, "over-cap"));
        // A live count already above the cap leaves zero budget (saturating).
        let mut starved = GdnRestoreGate::new(1, 5);
        assert!(starved.denies_gdn(true, "any"));
    }
}
