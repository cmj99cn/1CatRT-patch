// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Persist fingerprint builders: weights / effective config / build identity
// (spec §6). The weights fingerprint hashes every file the running engine ACTUALLY loads:
// `config.json` + `*.safetensors` + the resolved tokenizer from the model directory plus the
// `.1cw` shards from the pack directory. Draft (MTP/DFlash2/DSpark) weights have no separate
// runtime load path — they are baked into the `.1cw` shards at pack time — so hashing the
// shards fingerprints the real draft bytes with zero silent gaps (no CLI draft dir exists to
// hash on V2; see `pack_meta.json`, which records only `has_mtp`/`has_dflash2` flags).

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use onecat_kv::persist::fingerprint::{
    FingerprintConfig, Role, build_fingerprint, combine, config_fingerprint, weights_fingerprint,
};
use onecat_plan::{EngineConfig, SM70ExecutionPlan};

use super::persist::PersistSaveRequest;
use super::persist_restore::PersistRestoreRequest;

const BACKEND_LIB_NAME: &str = "lib1cat_sm70.so";

/// Critical run configuration from the RESOLVED plan, never from raw CLI flags: `SM70ExecutionPlan`
/// already carries the effective KV codec and the family-downgraded HiCache budget.
pub(crate) fn fingerprint_config_from_plan(plan: &SM70ExecutionPlan) -> FingerprintConfig {
    FingerprintConfig {
        kv_codec: plan.kv_codec.as_str().to_string(),
        max_context: plan.max_context,
        block_size: plan.block_size,
        tp_size: plan.tp_size,
        pp_size: plan.pp_size,
        mtp_steps: plan.mtp_steps,
        spec_dynamic: plan.spec_dynamic,
        hicache_cpu_gb: plan.hicache_cpu_gb,
        enable_prefix_cache: plan.enable_prefix_cache,
        schedule_policy: plan.scheduler.schedule_policy.as_str().to_string(),
        radix_eviction_policy: plan.scheduler.radix_eviction_policy.as_str().to_string(),
        hybrid_checkpoints_level: plan.scheduler.hybrid_checkpoints_level.as_str().to_string(),
        enable_cudagraph: plan.enable_cudagraph,
    }
}

/// Lists the files the engine actually loaded, with stable (sorted) ordering so the fingerprint
/// round-trips identically on the restore side (task 10).
fn weight_files(config: &EngineConfig) -> Result<Vec<(Role, PathBuf)>> {
    let mut files: Vec<(Role, PathBuf)> = Vec::new();
    let config_json = config.model_path.join("config.json");
    if config_json.is_file() {
        files.push((Role::MainWeights, config_json));
    }
    push_matching(
        &config.model_path,
        &["safetensors"],
        Role::MainWeights,
        &mut files,
    );
    // The `.1cw` shards are the authoritative runtime weight bytes (main + draft + vision).
    push_matching(&config.pack_dir, &["1cw"], Role::MainWeights, &mut files);
    // Tokenizer resolution mirrors engine boot: model dir first, then the pack dir.
    for dir in [&config.model_path, &config.pack_dir] {
        let tokenizer = dir.join("tokenizer.json");
        if tokenizer.is_file() {
            files.push((Role::Tokenizer, tokenizer));
            break;
        }
    }
    if files.is_empty() {
        bail!(
            "no loaded model files to fingerprint under '{}' / '{}' (expected config.json, \
             *.safetensors, *.1cw or tokenizer.json): point --model/--pack at the loaded model \
             before enabling --prefix-cache-persist",
            config.model_path.display(),
            config.pack_dir.display()
        );
    }
    files.sort_by(|a, b| a.1.cmp(&b.1));
    Ok(files)
}

fn push_matching(dir: &Path, extensions: &[&str], role: Role, out: &mut Vec<(Role, PathBuf)>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut found = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let is_file = entry
            .file_type()
            .map(|file_type| file_type.is_file())
            .unwrap_or(false);
        let matched = path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| extensions.contains(&ext));
        if is_file && matched {
            found.push(path);
        }
    }
    found.sort();
    out.extend(found.into_iter().map(|path| (role, path)));
}

/// Unique live `lib1cat_sm70.so` mapping of this process via `/proc/self/maps`; `None` when
/// absent or ambiguous.
fn mapped_backend_library_path() -> Option<PathBuf> {
    let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
    let mut paths = maps.lines().filter_map(|line| {
        let start = line.find('/')?;
        let path = Path::new(&line[start..]);
        (path.file_name()?.to_str()? == BACKEND_LIB_NAME).then(|| path.to_path_buf())
    });
    let first = paths.next()?;
    paths.all(|path| path == first).then_some(first)
}

/// The backend library file to fingerprint: the live mapping when the plugin is loaded (the
/// production serve path), else the SAME candidate order the runtime dlopen plugin loader
/// uses (`onecat_ops::backend_library_candidates`), filtered to this distribution's
/// `lib1cat_sm70.so` (port P3: the old `onecat-plan` resolver fallback skipped the
/// `ONECAT_SM86_LIB_DIR`/`exe/../lib`/dev-build dirs, so a same-named library the loader
/// would pick first could fingerprint a different file). v2.1.0 dropped the link-time
/// `lib1cat_sm70.so` dep, so GPU-less unit tests and pre-load saves have no mapping;
/// `build_fingerprint` hashes file BYTES only, so both doors yield the same fingerprint for
/// the same library file.
fn backend_library_path() -> Option<PathBuf> {
    mapped_backend_library_path()
        .or_else(|| first_loader_backend_candidate(&onecat_ops::backend_library_candidates()))
}

/// Pure filter over the loader's candidate list: the first REAL (directory-qualified and
/// existing) candidate named `lib1cat_sm70.so`; bare dynamic-linker fallback names never
/// fingerprint a concrete file.
pub(crate) fn first_loader_backend_candidate(candidates: &[PathBuf]) -> Option<PathBuf> {
    candidates
        .iter()
        .find(|path| {
            // A bare name (`Path::new("lib1cat_sm70.so")`) has an empty parent and represents
            // the ld.so search, not a hashable file identity.
            path.parent()
                .is_some_and(|parent| !parent.as_os_str().is_empty())
                && path
                    .file_name()
                    .is_some_and(|name| name == BACKEND_LIB_NAME)
                && path.is_file()
        })
        .cloned()
}

/// Builds the immutable save request: combined weights+config+build fingerprint, the plan's
/// effective block size and the absolute deadline for the whole SAVEALL.
pub(crate) fn build_persist_save_request(
    config: &EngineConfig,
    plan: &SM70ExecutionPlan,
    timeout: Duration,
) -> Result<PersistSaveRequest> {
    let dir = config
        .persist
        .dir
        .clone()
        .ok_or_else(|| anyhow!("prefix-cache persistence is disabled"))?;
    Ok(PersistSaveRequest {
        dir,
        fingerprint: run_fingerprint(config, plan)?,
        block_size: plan.block_size as u32,
        deadline: Instant::now() + timeout,
    })
}

/// Builds the immutable restore request (RESTOREALL): the SAME fingerprint gate as the save
/// side; the overall deadline scales with the committed entry count (`per_entry_limit` per
/// entry plus one final drain round and a fixed slack), so a slow disk degrades entry-by-entry
/// instead of aborting the whole startup restore.
pub(crate) fn build_persist_restore_request(
    config: &EngineConfig,
    plan: &SM70ExecutionPlan,
    per_entry_limit: Duration,
    index_len: usize,
) -> Result<PersistRestoreRequest> {
    let dir = config
        .persist
        .dir
        .clone()
        .ok_or_else(|| anyhow!("prefix-cache persistence is disabled"))?;
    let budget = per_entry_limit
        .saturating_mul(index_len.saturating_add(1).try_into().unwrap_or(u32::MAX))
        .saturating_add(Duration::from_secs(2));
    Ok(PersistRestoreRequest {
        dir,
        fingerprint: run_fingerprint(config, plan)?,
        block_size: plan.block_size as u32,
        per_entry_limit,
        deadline: Instant::now() + budget,
    })
}

/// The weights+config+build identity both persist directions must agree on (spec §6).
fn run_fingerprint(config: &EngineConfig, plan: &SM70ExecutionPlan) -> Result<u128> {
    let owned = weight_files(config)?;
    let refs: Vec<(Role, &Path)> = owned
        .iter()
        .map(|(role, path)| (*role, path.as_path()))
        .collect();
    let weights = weights_fingerprint(&refs).context("failed to fingerprint loaded model files")?;
    let config_fp = config_fingerprint(&fingerprint_config_from_plan(plan));
    let backend_lib = backend_library_path().ok_or_else(|| {
        anyhow!(
            "cannot locate {BACKEND_LIB_NAME} (no unique /proc/self/maps mapping and no hit in \
             the loader candidate list: ONECAT_BACKEND_LIB/ONECAT_BACKEND_LIB_DIR/\
             ONECAT_SM70_LIB_DIR/ONECAT_SM86_LIB_DIR/exe-dir): run the engine with the AOT \
             sm_70 backend plugin installed next to the binary (same build)"
        )
    })?;
    let exe = std::env::current_exe()
        .context("failed to resolve the current executable (/proc/self/exe)")?;
    let build = build_fingerprint(&backend_lib, &exe)
        .context("failed to fingerprint the backend library / executable")?;
    Ok(combine(weights, config_fp, build))
}
