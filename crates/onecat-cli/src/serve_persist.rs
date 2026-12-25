// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Serve-lifecycle persist hooks (task 11): restore before accepting
// traffic, save after the server drained, engine shutdown always. The two entry points are
// generic over the engine calls so the lifecycle tests can inject a recorder; main.rs wires
// the real `OnecatEngine` methods and a no-op recorder.

use tracing::warn;

/// One observed step of the serve persist lifecycle (test-visible ordering).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ServeLifecycleStep {
    Restore,
    RestoreFailed,
    Save,
    SaveFailed,
    Shutdown,
}

/// Restores the prefix cache BEFORE the server accepts traffic (task 11 boot hook).
/// A disabled config (`--prefix-cache-persist` not passed) skips the call entirely — no
/// directory, no control command, no persist log line. A failed restore only warns: a
/// broken archive degrades to a cold start and never blocks startup.
pub(crate) fn restore_prefix_cache_before_serve(
    persist_enabled: bool,
    restore: impl FnOnce() -> anyhow::Result<()>,
    record: &mut dyn FnMut(ServeLifecycleStep),
) {
    if !persist_enabled {
        return;
    }
    match restore() {
        Ok(()) => record(ServeLifecycleStep::Restore),
        Err(err) => {
            warn!(
                error = %err,
                "persist: startup restore failed; serving cold (archive files kept)"
            );
            record(ServeLifecycleStep::RestoreFailed);
        }
    }
}

/// Graceful-exit sequence after `serve_with_ops(...)` returned: save the prefix cache
/// (internally bounded by `save_timeout_secs`), then shut the engine down. A failed save
/// is one warn line — the shutdown call and the process exit code never depend on the
/// save outcome. A disabled config skips the save call entirely but still shuts down.
pub(crate) fn finish_serve_with_persist(
    persist_enabled: bool,
    save: impl FnOnce() -> anyhow::Result<()>,
    shutdown: impl FnOnce(),
    record: &mut dyn FnMut(ServeLifecycleStep),
) {
    if persist_enabled {
        match save() {
            Ok(()) => record(ServeLifecycleStep::Save),
            Err(err) => {
                warn!(
                    error = %err,
                    "persist: shutdown save failed; shutting down anyway"
                );
                record(ServeLifecycleStep::SaveFailed);
            }
        }
    }
    shutdown();
    record(ServeLifecycleStep::Shutdown);
}

#[cfg(test)]
#[path = "serve_persist_tests.rs"]
mod tests;
