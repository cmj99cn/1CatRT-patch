// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Strongly-typed EngineConfig (strictly <= 25 fields, zero env-var zoo).

use std::path::{Component, Path, PathBuf};

use anyhow::{Result, bail};
use onecat_ops::OnecatKvCodec;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvCodecKind {
    Fp16,
    Int8PerTokenHead,
    Fp8E4m3,
    Nvfp4Planar,
    Tq4Nc,
}

impl KvCodecKind {
    pub fn to_ffi(self) -> OnecatKvCodec {
        match self {
            Self::Fp16 => OnecatKvCodec::ONECAT_KV_FP16,
            Self::Int8PerTokenHead => OnecatKvCodec::ONECAT_KV_INT8_PER_TOKEN_HEAD,
            Self::Fp8E4m3 => OnecatKvCodec::ONECAT_KV_FP8_E4M3,
            Self::Nvfp4Planar => OnecatKvCodec::ONECAT_KV_NVFP4_PLANAR,
            Self::Tq4Nc => OnecatKvCodec::ONECAT_KV_TQ4_NC,
        }
    }

    pub fn bytes_per_elem_x2(self) -> usize {
        // Numerator over 2 (so FP16 = 4/2 = 2B, INT8/FP8 = 2/2 = 1B, NVFP4/TQ4 = 1/2 = 0.5B).
        match self {
            Self::Fp16 => 4,
            Self::Int8PerTokenHead | Self::Fp8E4m3 => 2,
            Self::Nvfp4Planar | Self::Tq4Nc => 1,
        }
    }

    pub fn has_scales(self) -> bool {
        matches!(
            self,
            Self::Int8PerTokenHead | Self::Fp8E4m3 | Self::Nvfp4Planar | Self::Tq4Nc
        )
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Int8PerTokenHead => "int8_per_token_head",
            Self::Fp8E4m3 => "fp8_e4m3",
            Self::Nvfp4Planar => "nvfp4_planar",
            Self::Tq4Nc => "tq4_nc",
        }
    }

    pub fn parse_str(s: &str) -> anyhow::Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "fp16" | "f16" => Ok(Self::Fp16),
            "int8" | "int8_per_token_head" | "i8" => Ok(Self::Int8PerTokenHead),
            "fp8" | "fp8_e4m3" | "e4m3" => Ok(Self::Fp8E4m3),
            "nvfp4" | "nvfp4_planar" | "fp4" => Ok(Self::Nvfp4Planar),
            "tq4" | "tq4_nc" | "turboquant_4bit_nc" => Ok(Self::Tq4Nc),
            other => {
                anyhow::bail!(
                    "unsupported kv_codec '{other}' (expected fp16, int8, fp8, nvfp4, tq4_nc)"
                )
            }
        }
    }
}

fn default_true() -> bool {
    true
}

fn default_persist_save_timeout_secs() -> u64 {
    60
}

fn default_persist_restore_limit_secs() -> u64 {
    5
}

/// Opt-in prefix-cache persistence to a durable local directory.
///
/// Disabled by default (`dir == None`, no runtime behavior change). When enabled, the engine
/// writes one snapshot on graceful shutdown and restores one snapshot at startup.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefixCachePersist {
    /// Durable directory for prefix-cache snapshots (`None` disables persistence).
    #[serde(default)]
    pub dir: Option<PathBuf>,
    /// Graceful-shutdown save timeout in seconds (default: 60).
    #[serde(default = "default_persist_save_timeout_secs")]
    pub save_timeout_secs: u64,
    /// Startup restore time limit in seconds (default: 5).
    #[serde(default = "default_persist_restore_limit_secs")]
    pub restore_limit_secs: u64,
}

impl Default for PrefixCachePersist {
    fn default() -> Self {
        Self {
            dir: None,
            save_timeout_secs: default_persist_save_timeout_secs(),
            restore_limit_secs: default_persist_restore_limit_secs(),
        }
    }
}

impl PrefixCachePersist {
    /// Returns whether on-disk persistence is enabled (`dir` is set).
    pub fn enabled(&self) -> bool {
        self.dir.is_some()
    }

    /// Validates this persistence configuration against prefix-cache enablement and temp dirs.
    ///
    /// Performs a lexical check rejecting `/tmp`, `/var/tmp`, and `$TMPDIR` descendants. Because
    /// `onecat-plan` sits below `onecat-kv` in the dependency stack it cannot call
    /// `onecat_kv::persist::format::validate_persist_dir`; that canonicalize-based authoritative
    /// check is re-run by the engine side. The small overlap is a deliberate layering cost.
    pub fn validate(&self, enable_prefix_cache: bool) -> Result<()> {
        let Some(dir) = self.dir.as_ref() else {
            return Ok(());
        };
        if !enable_prefix_cache {
            bail!(
                "prefix cache 持久化目录 {} 已配置，但 prefix cache 未启用：请启用 prefix cache 或移除 --prefix-cache-persist",
                dir.display()
            );
        }
        let normalized = normalize_lexical(dir);
        for root in temp_roots() {
            if normalized.starts_with(&root) {
                bail!(
                    "prefix cache 持久化目录 {} 位于临时目录 {} 之下：目录必须持久（/tmp 重启即清空），请改用如 ~/1catrt-prefix-cache",
                    dir.display(),
                    root.display()
                );
            }
        }
        Ok(())
    }
}

fn temp_roots() -> Vec<PathBuf> {
    let mut roots = vec![
        normalize_lexical(Path::new("/tmp")),
        normalize_lexical(Path::new("/var/tmp")),
    ];
    if let Some(tmpdir) = std::env::var_os("TMPDIR") {
        let path = PathBuf::from(tmpdir);
        if !path.as_os_str().is_empty() {
            roots.push(normalize_lexical(&path));
        }
    }
    roots
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        match std::env::current_dir() {
            Ok(cwd) => cwd.join(path),
            Err(_) => path.to_path_buf(),
        }
    };
    let mut out = PathBuf::new();
    for component in absolute.components() {
        match component {
            Component::Prefix(prefix) => out.push(prefix.as_os_str()),
            Component::RootDir => out.push(component.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                let _ = out.pop();
            }
            Component::Normal(part) => out.push(part),
        }
    }
    out
}

/// HTTP listen endpoint retained on `EngineConfig` (host + port).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ListenConfig {
    pub host: String,
    pub port: u16,
}

impl Default for ListenConfig {
    fn default() -> Self {
        Self {
            host: "0.0.0.0".to_string(),
            port: 18000,
        }
    }
}

/// Strongly-typed 1Cat 2.0 Engine Configuration (25 fields; strictly <= 25).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineConfig {
    pub model_path: PathBuf,
    pub pack_dir: PathBuf,
    pub served_name: Option<String>,
    pub tp_size: usize,
    pub pp_size: usize,
    pub pp_stage: usize,
    pub pp_master: Option<String>,
    pub devices: Vec<i32>,
    pub max_context: usize,
    pub max_concurrency: usize,
    pub prefill_chunk: usize,
    pub block_size: usize,
    pub kv_codec: KvCodecKind,
    pub gpu_memory_util: f32,
    pub strict_plan: bool,
    pub enable_cudagraph: bool,
    pub enable_prefix_cache: bool,
    pub min_sm_clock_mhz: i32,
    pub listen: ListenConfig,
    pub loader_threads: usize,
    pub repack_qpn2_on_load: bool,
    /// Speculative draft steps (0 disables; 1..=7 supports MTP4, DSpark5, DFlash2-7).
    pub mtp_steps: usize,
    /// L2 pinned CPU RAM HiCache capacity in GiB (`0.0` disables L2 offload).
    #[serde(default)]
    pub hicache_cpu_gb: f32,
    /// Adaptive Speculative Decoding (dynamically adjusts active draft width `k` in `2..=mtp_steps`;
    /// `false` forces fixed `mtp_steps` for historical regression benchmarks).
    #[serde(default = "default_true")]
    pub spec_dynamic: bool,
    /// Prefix-cache persistence settings (disabled by default; `dir == None`).
    #[serde(default)]
    pub persist: PrefixCachePersist,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            model_path: PathBuf::new(),
            pack_dir: PathBuf::new(),
            served_name: None,
            tp_size: 4,
            pp_size: 1,
            pp_stage: 0,
            pp_master: None,
            devices: Vec::new(),
            max_context: 32768,
            max_concurrency: 64,
            prefill_chunk: 4096,
            block_size: 16,
            kv_codec: KvCodecKind::Fp16,
            gpu_memory_util: 0.90,
            strict_plan: true,
            enable_cudagraph: true,
            enable_prefix_cache: true,
            min_sm_clock_mhz: 1200,
            listen: ListenConfig::default(),
            loader_threads: 2,
            repack_qpn2_on_load: true,
            mtp_steps: 4,
            hicache_cpu_gb: 0.0,
            spec_dynamic: true,
            persist: PrefixCachePersist::default(),
        }
    }
}

impl EngineConfig {
    pub fn world_size(&self) -> usize {
        self.tp_size * self.pp_size
    }

    pub fn resolved_devices(&self) -> Vec<i32> {
        if self.devices.is_empty() {
            // Each pipeline stage node owns `tp_size` local GPUs (multi-node PPxTP).
            (0..self.tp_size as i32).collect()
        } else {
            self.devices.clone()
        }
    }

    pub fn effective_served_name(&self) -> String {
        if let Some(ref name) = self.served_name {
            return name.clone();
        }
        self.model_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("1cat-model")
            .to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_codec_parsing_and_geometry_invariants() {
        assert_eq!(KvCodecKind::parse_str("fp16").unwrap(), KvCodecKind::Fp16);
        assert_eq!(KvCodecKind::parse_str("F16").unwrap(), KvCodecKind::Fp16);
        assert_eq!(
            KvCodecKind::parse_str("int8").unwrap(),
            KvCodecKind::Int8PerTokenHead
        );
        assert_eq!(
            KvCodecKind::parse_str("int8_per_token_head").unwrap(),
            KvCodecKind::Int8PerTokenHead
        );
        assert_eq!(KvCodecKind::parse_str("fp8").unwrap(), KvCodecKind::Fp8E4m3);
        assert_eq!(
            KvCodecKind::parse_str("nvfp4").unwrap(),
            KvCodecKind::Nvfp4Planar
        );
        assert_eq!(
            KvCodecKind::parse_str("fp4").unwrap(),
            KvCodecKind::Nvfp4Planar
        );
        assert!(KvCodecKind::parse_str("int2").is_err());

        assert_eq!(KvCodecKind::Fp16.bytes_per_elem_x2(), 4);
        assert!(!KvCodecKind::Fp16.has_scales());
        assert_eq!(KvCodecKind::Int8PerTokenHead.bytes_per_elem_x2(), 2);
        assert!(KvCodecKind::Int8PerTokenHead.has_scales());
        assert_eq!(KvCodecKind::Fp8E4m3.bytes_per_elem_x2(), 2);
        assert!(KvCodecKind::Fp8E4m3.has_scales());
        assert_eq!(KvCodecKind::Nvfp4Planar.bytes_per_elem_x2(), 1);
        assert!(KvCodecKind::Nvfp4Planar.has_scales());
        assert_eq!(
            KvCodecKind::parse_str("tq4_nc").unwrap(),
            KvCodecKind::Tq4Nc
        );
        assert_eq!(KvCodecKind::parse_str("tq4").unwrap(), KvCodecKind::Tq4Nc);
        assert_eq!(KvCodecKind::Tq4Nc.bytes_per_elem_x2(), 1);
        assert!(KvCodecKind::Tq4Nc.has_scales());
        assert_eq!(KvCodecKind::Tq4Nc.to_ffi(), OnecatKvCodec::ONECAT_KV_TQ4_NC);

        assert_eq!(KvCodecKind::Fp16.to_ffi(), OnecatKvCodec::ONECAT_KV_FP16);
        assert_eq!(
            KvCodecKind::Int8PerTokenHead.to_ffi(),
            OnecatKvCodec::ONECAT_KV_INT8_PER_TOKEN_HEAD
        );
        assert_eq!(
            KvCodecKind::Fp8E4m3.to_ffi(),
            OnecatKvCodec::ONECAT_KV_FP8_E4M3
        );
        assert_eq!(
            KvCodecKind::Nvfp4Planar.to_ffi(),
            OnecatKvCodec::ONECAT_KV_NVFP4_PLANAR
        );
    }

    #[test]
    fn engine_config_defaults_and_topology_helpers() {
        let mut cfg = EngineConfig::default();
        assert_eq!(cfg.tp_size, 4);
        assert_eq!(cfg.pp_size, 1);
        assert_eq!(cfg.prefill_chunk, 4096);
        assert!(cfg.enable_prefix_cache);
        assert_eq!(cfg.hicache_cpu_gb, 0.0);
        assert!(cfg.spec_dynamic);
        assert_eq!(cfg.world_size(), 4);
        assert_eq!(cfg.resolved_devices(), vec![0, 1, 2, 3]);
        assert_eq!(cfg.effective_served_name(), "1cat-model");

        cfg.pp_size = 4;
        assert_eq!(cfg.world_size(), 16);
        assert_eq!(cfg.resolved_devices(), vec![0, 1, 2, 3]);

        cfg.devices = vec![2, 3];
        assert_eq!(cfg.resolved_devices(), vec![2, 3]);

        cfg.model_path = PathBuf::from("/mnt/models/Qwen4-35B-A3B-FP8");
        assert_eq!(cfg.effective_served_name(), "Qwen4-35B-A3B-FP8");
        cfg.served_name = Some("custom-qwen4".to_string());
        assert_eq!(cfg.effective_served_name(), "custom-qwen4");
    }

    #[test]
    fn persist_defaults_to_disabled() {
        let cfg = EngineConfig::default();
        assert_eq!(cfg.persist.dir, None);
        assert_eq!(cfg.persist.save_timeout_secs, 60);
        assert_eq!(cfg.persist.restore_limit_secs, 5);
        assert!(!cfg.persist.enabled());

        let defaults = PrefixCachePersist::default();
        assert_eq!(defaults.dir, None);
        assert_eq!(defaults.save_timeout_secs, 60);
        assert_eq!(defaults.restore_limit_secs, 5);
        assert!(!defaults.enabled());
    }

    #[test]
    fn validate_rejects_tmp_dir() {
        for dir in ["/tmp/persist-cache", "/var/tmp/persist-cache"] {
            let persist = PrefixCachePersist {
                dir: Some(PathBuf::from(dir)),
                ..PrefixCachePersist::default()
            };
            let err = persist
                .validate(true)
                .expect_err("temp directory must be rejected");
            let msg = err.to_string();
            assert!(msg.contains("持久"), "unexpected message: {msg}");
            assert!(msg.contains("1catrt-prefix-cache"));
        }

        let persistent = PrefixCachePersist {
            dir: Some(PathBuf::from("/var/lib/1cat/persist-cache")),
            ..PrefixCachePersist::default()
        };
        persistent
            .validate(true)
            .expect("persistent directory must be accepted");
        PrefixCachePersist::default()
            .validate(false)
            .expect("disabled persistence is always valid");
    }

    #[test]
    fn validate_rejects_persist_without_prefix_cache() {
        let persist = PrefixCachePersist {
            dir: Some(PathBuf::from("/var/lib/1cat/persist-cache")),
            ..PrefixCachePersist::default()
        };
        let err = persist
            .validate(false)
            .expect_err("persist requires prefix cache");
        let msg = err.to_string();
        assert!(msg.contains("prefix cache"), "unexpected message: {msg}");
        persist
            .validate(true)
            .expect("persist valid when prefix cache enabled");
    }
}
