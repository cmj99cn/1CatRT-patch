// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Recorder-driven lifecycle tests for the serve persist hooks
// (task 11, brief test names verbatim). The recorder proves the call ORDER
// persist_save_all -> engine.shutdown(), and that a save failure never skips the
// shutdown nor changes the exit path.

use std::cell::RefCell;
use std::rc::Rc;

use super::{ServeLifecycleStep, finish_serve_with_persist, restore_prefix_cache_before_serve};

#[test]
fn shutdown_sequence_calls_save_before_shutdown() {
    let trace: Rc<RefCell<Vec<&'static str>>> = Rc::new(RefCell::new(Vec::new()));
    let save_trace = Rc::clone(&trace);
    let shutdown_trace = Rc::clone(&trace);
    let mut steps: Vec<ServeLifecycleStep> = Vec::new();
    finish_serve_with_persist(
        true,
        move || {
            save_trace.borrow_mut().push("persist_save_all");
            Ok(())
        },
        move || {
            shutdown_trace.borrow_mut().push("engine.shutdown");
        },
        &mut |step| steps.push(step),
    );
    assert_eq!(
        *trace.borrow(),
        vec!["persist_save_all", "engine.shutdown"],
        "the graceful-exit sequence must save first, then shut down"
    );
    assert_eq!(
        steps,
        vec![ServeLifecycleStep::Save, ServeLifecycleStep::Shutdown]
    );
}

#[test]
fn save_failure_still_shuts_down_cleanly() {
    let trace: Rc<RefCell<Vec<&'static str>>> = Rc::new(RefCell::new(Vec::new()));
    let save_trace = Rc::clone(&trace);
    let shutdown_trace = Rc::clone(&trace);
    let mut steps: Vec<ServeLifecycleStep> = Vec::new();
    // The helper returns unit: the serve exit code comes from `serve_with_ops`, never from
    // a failed save. Reaching the asserts at all is the "exit code unchanged" proof.
    finish_serve_with_persist(
        true,
        move || {
            save_trace.borrow_mut().push("persist_save_all");
            Err(anyhow::anyhow!("simulated saveall timeout"))
        },
        move || {
            shutdown_trace.borrow_mut().push("engine.shutdown");
        },
        &mut |step| steps.push(step),
    );
    assert_eq!(
        *trace.borrow(),
        vec!["persist_save_all", "engine.shutdown"],
        "a failed save must still run engine.shutdown()"
    );
    assert_eq!(
        steps,
        vec![ServeLifecycleStep::SaveFailed, ServeLifecycleStep::Shutdown]
    );
}

#[test]
fn disabled_lifecycle_skips_save_and_restore_entirely() {
    // `--prefix-cache-persist` not passed: neither engine call may happen at all.
    let mut steps: Vec<ServeLifecycleStep> = Vec::new();
    let mut restore_called = false;
    restore_prefix_cache_before_serve(
        false,
        || {
            restore_called = true;
            Ok(())
        },
        &mut |step| steps.push(step),
    );
    assert!(
        !restore_called && steps.is_empty(),
        "disabled config must skip the restore call entirely"
    );

    let mut save_called = false;
    let mut shutdown_called = false;
    finish_serve_with_persist(
        false,
        || {
            save_called = true;
            Ok(())
        },
        || shutdown_called = true,
        &mut |step| steps.push(step),
    );
    assert!(
        !save_called,
        "disabled config must skip the save call entirely"
    );
    assert!(shutdown_called, "shutdown must always run");
    assert_eq!(steps, vec![ServeLifecycleStep::Shutdown]);
}

#[test]
fn restore_failure_warns_and_never_blocks_startup() {
    let mut steps: Vec<ServeLifecycleStep> = Vec::new();
    restore_prefix_cache_before_serve(
        true,
        || Err(anyhow::anyhow!("simulated corrupt index")),
        &mut |step| steps.push(step),
    );
    assert_eq!(steps, vec![ServeLifecycleStep::RestoreFailed]);
}
