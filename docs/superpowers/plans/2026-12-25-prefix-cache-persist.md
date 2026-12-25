# 前缀缓存存盘与读盘（prefix-cache-persist）实现计划

> **面向 AI 代理的工作者：** 必需子技能：使用 subagent-driven-development（推荐）或 executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** 优雅关闭时把前缀缓存（L1 显存 + L2 host RAM 两层）存盘一次，启动时读回一次，使重启后的请求像进程未重启：命中缓存、不报错、续写逐 token 一致。

**架构：** 元数据（radix 拓扑、hybrid checkpoint 目录、L2 索引、指纹）由 coordinator 线程用纯 Rust 读写；字节（KV 块、GDN/循环状态槽、L2 slab）由各 rank worker 用**已有** D2H/H2D 例程经可循环复用的 pinned staging 读写。恢复时条目按存盘时记录的 tier 回到原层。不写新 CUDA kernel，不新增第三方依赖。

**技术栈：** Rust 2024（`crates/` 工作区，`onecat-kv` / `onecat-engine` / `onecat-plan` / `onecat-cli`）、`std::fs` + `anyhow`、手写二进制格式 + FNV-1a 128 位摘要 + 自实现 CRC。

**规格：** `docs/superpowers/specs/2026-12-25-prefix-cache-persist-design.md`（执行者必须先读，全部取值以它为准）

## 全局约束

- 上层 crate（`onecat-kv`/`onecat-engine`/`onecat-plan`/`onecat-cli`）**零 `unsafe`**；生产代码路径**零 `unwrap()` / 零 `expect()`**，错误一律 `anyhow::Result`。
- **不新增第三方依赖**：`crates/onecat-kv/Cargo.toml` 目前只依赖 `anyhow`，本功能只用 `std` + `anyhow`（校验和与序列化自己实现）。
- 单个生产文件默认 **≤800 行**（超出需 `// onecat-loc-exempt:` 注释并说明内聚理由）。
- `EngineConfig` 字段总数 **≤25**（现为 24，本功能只加 1 个 `persist` 字段）。
- 每个文件首行保留 `// SPDX-License-Identifier: Apache-2.0`。
- commit 必须 `git commit -s`，并带 trailer：`Co-authored-by: <AI Tool Name>`。
- 每个任务收尾必须全绿：
  `cargo fmt --manifest-path crates/Cargo.toml --all`、
  `cargo clippy --manifest-path crates/Cargo.toml --workspace --locked --all-targets -- -D warnings`、
  `cargo test --manifest-path crates/Cargo.toml --workspace --locked`。
- 存档目录硬约束：路径落在 `/tmp`、`/var/tmp` 或 `$TMPDIR` 之下 → 启动即拒绝；原子写的中间文件只写在目标目录内（`<name>.tmp` → `fsync` → `rename`），**不使用系统临时目录**。
- 默认关闭：不传 `--prefix-cache-persist` 时不得创建目录、不得发控制命令、不得写任何文件。
- **端口硬约束（Owner 指令 2026-12-25）**：任何测试/部署**不得使用 9000、9001、9002、9003 端口**
  （Strata 服务链占用：9000 代理、9001 模型后端、9002 CPU 备援）。部署与 e2e 一律用 `--port 9011`。
- **GPU 验收授权（Owner 指令 2026-12-25，覆盖路线 B 延后条款）**：开发完成后直接停掉 Strata
  跑 GPU 端到端实测（任务 12 步骤 3/4）；停服/测试/恢复必须做成单条链式命令（不依赖会话存活），
  测完自动重启 Strata。

## 审查重点（Review Focus）

1. 存档目录指向 `/tmp` / `/var/tmp` / `$TMPDIR`，或不可写 → 启动即报错退出并给出可执行提示，绝不静默改用别处。
2. 索引引用了被删除或截断的条目文件 → 只跳过该条 + 一行日志，其余条目照常恢复，引擎正常服务，原文件不删。
3. 权重被替换（路径与大小不变、内容不同）或 `--kv-codec`/`--tp`/`--max-context` 变化 → 全部条目拒绝并保留文件，不得静默用旧状态续写。
4. 保存中途磁盘满 / 目录被改成只读 → 旧条目与旧索引原样保留、`.tmp` 被清理、索引不引用失败条目、进程仍正常退出。
5. 收到 SIGTERM 时仍有在途请求、或引擎已停止/正在 sleep → 保存必须跳过或尽力而为，超时（60s）后继续退出，绝不卡死关闭流程。

---

## 文件结构

| 文件 | 职责 |
|---|---|
| 创建 `crates/onecat-kv/src/persist/mod.rs` | 模块声明 + 公共类型（`Tier`、`PersistError`、常量、`ENTRY_MAGIC`/`INDEX_MAGIC`） |
| 创建 `crates/onecat-kv/src/persist/format.rs` | 条目头/段布局、读写、CRC、原子写与路径安全、目录权限 |
| 创建 `crates/onecat-kv/src/persist/index.rs` | `index.bin` 读写、校验、原子替换、`.tmp` 清理 |
| 创建 `crates/onecat-kv/src/persist/fingerprint.rs` | 权重/配置/构建三类输入合成单个 `u128` 指纹 |
| 创建 `crates/onecat-kv/src/persist/plan.rs` | 保存清单与恢复计划（LRU、容量/预算、跳过原因） |
| 创建 `crates/onecat-kv/src/persist_tests.rs` | 上述四个文件的全部单测（`#[path]` 挂载，沿用 `unified_radix_tests.rs` 模式） |
| 修改 `crates/onecat-kv/src/lib.rs` | `pub mod persist;` + re-export |
| 修改 `crates/onecat-kv/src/unified_radix.rs` | 新增 `snapshot_for_persist()` / `adopt_for_persist()` |
| 修改 `crates/onecat-kv/src/block_pool.rs` | 新增 `persist_snapshot_l1()` / `persist_alloc_for_restore()` / `persist_adopt_l1()` |
| 修改 `crates/onecat-kv/src/prefix_state.rs` | 新增 `snapshot_checkpoints()` / `restore_checkpoint()` |
| 修改 `crates/onecat-kv/src/hicache.rs` | 新增 `snapshot_l2()` / `reserve_slot_for_restore()` / `register_restored()` |
| 创建 `crates/onecat-engine/src/engine/persist.rs` | rank 侧 staged D2H/H2D 与文件读写、`ControlCmd`/`WorkerCmd` 编排、引擎公开 API、`adaptive.bin` |
| 修改 `crates/onecat-engine/src/scheduler/mod.rs` | `ContinuousScheduler::persist_snapshot()` / `restore_adaptive()`（聚合元数据与自适应计数器） |
| 修改 `crates/onecat-engine/src/engine/mod.rs` | `mod persist;`、`OnecatEngine::persist_save_all/persist_restore_all` |
| 修改 `crates/onecat-engine/src/engine/types.rs` | `ControlCmd::PersistSave/PersistRestore`、`WorkerCmd::PersistSave/PersistRestore`、`WorkerResult::PersistSaved/PersistRestored` |
| 修改 `crates/onecat-engine/src/engine/single_node_control.rs` | `execute_persist_save_workers()` / `execute_persist_restore_workers()` |
| 修改 `crates/onecat-engine/src/engine/rank_worker.rs` | 两个 `WorkerCmd` 分支实现 |
| 修改 `crates/onecat-plan/src/config.rs` | `PrefixCachePersist` struct + `EngineConfig.persist` 字段 |
| 修改 `crates/onecat-cli/src/cli_args.rs`、`crates/onecat-cli/src/main.rs` | flag、4 处 `EngineConfig` 构造点、生命周期接线 |
| 创建 `tools/v2/prefix_cache_persist_e2e.sh` | GPU 端到端一致性脚本（任务 12） |

---

### 任务 1：条目格式与原子写（`persist/format.rs`）

**文件：**
- 创建：`crates/onecat-kv/src/persist/mod.rs`
- 创建：`crates/onecat-kv/src/persist/format.rs`
- 测试：`crates/onecat-kv/src/persist_tests.rs`

- [ ] **步骤 1：写 `mod.rs` 的公共类型（此步无测试）**

```rust
pub const ENTRY_MAGIC: u64 = u64::from_le_bytes(*b"ONECPFX1");
pub const INDEX_MAGIC: u64 = u64::from_le_bytes(*b"ONECIDX1");
pub const FORMAT_VERSION: u32 = 1;
pub const SAVE_TIMEOUT: Duration = Duration::from_secs(60);
pub const PER_ENTRY_RESTORE_LIMIT: Duration = Duration::from_secs(5);
pub const STAGING_BYTES_PER_RANK: usize = 256 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier { L1, L2 }

#[derive(Debug, Clone)]
pub struct EntryHeader {
    pub version: u32, pub rank: u32, pub world_size: u32, pub block_size: u32,
    pub tier: Tier,
    pub kv_bytes_per_block: u64, pub state_bytes_per_slot: u64,
    pub fingerprint: u128, pub token_count: u64, pub block_count: u64,
    pub state_slot_count: u64, pub payload_bytes: u64,
}

/// 自实现 FNV-1a 64 校验和（不引入 crc 依赖）。
pub fn checksum(bytes: &[u8]) -> u64;

pub fn entry_name(terminal_hash: u64) -> String;              // "{:016x}"
pub fn entry_file_name(terminal_hash: u64, rank: u32) -> String; // "{:016x}.r{rank}.bin"
pub fn validate_persist_dir(path: &Path) -> Result<()>;       // 拒绝 /tmp、/var/tmp、$TMPDIR 之下
pub fn ensure_dir(path: &Path) -> Result<()>;                 // create_dir_all + set_permissions(0o700)
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()>; // 同目录 .tmp + sync_all + rename + 0600
pub fn cleanup_tmp(dir: &Path) -> Result<usize>;              // 删除残留 *.tmp，返回删除数
```

- [ ] **步骤 2：编写失败的测试**（`persist_tests.rs`，并在 `mod.rs` 末尾挂 `#[cfg(test)] #[path = "../persist_tests.rs"] mod tests;`）

```rust
#[test]
fn entry_roundtrip_preserves_header_and_payload() { /* 写 EntryHeader + 3 块 payload → read_entry 逐字段相等 */ }

#[test]
fn entry_rejects_wrong_magic_and_version() { /* 改魔数 → Err 含 "magic"；version=2 → Err 含 "version" */ }

#[test]
fn entry_rejects_truncated_payload_and_bad_checksum() { /* 截断尾字节 → Err 含 "checksum" */ }

#[test]
fn entry_name_is_hash_derived_and_path_safe() {
    assert_eq!(entry_name(0x534204491df96188), "534204491df96188");
    assert!(validate_persist_dir(Path::new("/tmp/pfx")).is_err());
    assert!(validate_persist_dir(Path::new("/var/tmp/pfx")).is_err());
}

#[test]
fn write_atomic_leaves_no_tmp_and_sets_0600() { /* 写后目录内无 *.tmp，mode & 0o777 == 0o600 */ }

#[test]
fn write_atomic_keeps_old_file_on_write_failure() { /* 目标目录 chmod 0o500 → Err，旧文件内容不变，无 .tmp 残留 */ }
```

- [ ] **步骤 3：运行测试验证失败**

运行：`cargo test --manifest-path crates/Cargo.toml -p onecat-kv persist -- --nocapture`
预期：编译失败或 FAIL（`format` 函数未定义）

- [ ] **步骤 4：实现 `format.rs`**

`read_entry(path, expect_rank, expect_world_size) -> Result<(EntryHeader, Vec<u8>, u64)>`（返回 payload 与 checksum）；`write_entry(path, &EntryHeader, &[u8]) -> Result<u64>`（返回写入字节）。头部按规格 §3 顺序小端编码，`header_crc` 覆盖头部字节，`payload_crc` 覆盖两段 payload。`validate_persist_dir` 用 `std::env::var("TMPDIR")` + `canonicalize` 后的前缀比较，报错文案含"存档目录必须持久，/tmp 重启即清空，请改用如 ~/1catrt-prefix-cache"。

- [ ] **步骤 5：运行测试验证通过**

运行：`cargo test --manifest-path crates/Cargo.toml -p onecat-kv persist`
预期：任务 1 的 6 个测试 PASS

- [ ] **步骤 6：fmt/clippy/commit**

```bash
cargo fmt --manifest-path crates/Cargo.toml --all
cargo clippy --manifest-path crates/Cargo.toml -p onecat-kv --all-targets -- -D warnings
git add crates/onecat-kv/src/persist crates/onecat-kv/src/lib.rs
git commit -s -m "feat(kv): add prefix-cache persist entry format with atomic writes

Co-authored-by: <AI Tool Name>"
```

---

### 任务 2：索引文件（`persist/index.rs`）

**文件：**
- 创建：`crates/onecat-kv/src/persist/index.rs`
- 测试：`crates/onecat-kv/src/persist_tests.rs`（追加）

- [ ] **步骤 1：编写失败的测试**

```rust
#[test]
fn index_missing_means_empty_cold_start() { /* 空目录 → read_index() == Ok(vec![]) */ }

#[test]
fn index_roundtrip_sorted_by_last_tick_desc() { /* 写 3 条 → 读回按 last_tick 倒序 */ }

#[test]
fn index_corruption_detected() { /* 改中间一字节 → Err 含 "checksum" */ }

#[test]
fn index_rejects_unsupported_magic() { /* 魔数错 → Err 含 "magic"，调用方按整目录跳过处理 */ }

#[test]
fn index_atomic_replace_keeps_previous_on_failure() { /* 目录只读时写新索引 → Err，旧索引仍可读回原内容 */ }
```

- [ ] **步骤 2：运行验证失败**

运行：`cargo test --manifest-path crates/Cargo.toml -p onecat-kv persist`
预期：FAIL（`read_index` 未定义）

- [ ] **步骤 3：实现**

```rust
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexRecord {
    pub name: String,      // entry_file_name(...)
    pub token_count: u64,
    pub bytes: u64,
    pub last_tick: u64,
    pub tier: Tier,
    pub fingerprint: u128,
}
pub fn index_path(dir: &Path) -> PathBuf;                       // dir/index.bin
pub fn read_index(dir: &Path) -> Result<Vec<IndexRecord>>;      // 不存在 → Ok(vec![])
pub fn write_index(dir: &Path, records: &[IndexRecord]) -> Result<()>; // 按 last_tick 倒序 + write_atomic
```

- [ ] **步骤 4：运行验证通过** → `cargo test --manifest-path crates/Cargo.toml -p onecat-kv persist`

- [ ] **步骤 5：Commit**（`feat(kv): add prefix-cache persist index`，`-s` + trailer）

---

### 任务 3：指纹（`persist/fingerprint.rs`）

**文件：**
- 创建：`crates/onecat-kv/src/persist/fingerprint.rs`
- 测试：`crates/onecat-kv/src/persist_tests.rs`（追加）

- [ ] **步骤 1：编写失败的测试**

```rust
#[test]
fn weights_fingerprint_detects_same_size_content_swap() {
    // 两个大小相同、中间采样点内容不同的文件 → 指纹不同（FR-4.3 核心断言）
}

#[test]
fn weights_fingerprint_stable_across_calls() { /* 同一组文件两次相等 */ }

#[test]
fn config_fingerprint_covers_kv_codec_and_topology() {
    // 只改 kv_codec / 只改 tp_size / 只改 max_context → 三次指纹互不相同
}

#[test]
fn build_fingerprint_differs_for_different_backend_bytes() { /* 两个临时 .so 内容不同 → 不同 */ }

#[test]
fn combined_fingerprint_changes_when_any_part_changes() { /* combine(w,c,b) 对三部分各自敏感 */ }
```

- [ ] **步骤 2：运行验证失败** → 预期 FAIL（`fnv128` 未定义）

- [ ] **步骤 3：实现**

```rust
pub struct Fnv1a128(/* 复用 onecat-weights/src/cache.rs:20-33 的算法，本 crate 内自带一份 */);
pub fn sample_file(path: &Path, h: &mut Fnv1a128) -> Result<()>;   // 路径+大小+首 1MiB+尾 1MiB+中间 8×64KiB
pub fn weights_fingerprint(files: &[(Role, &Path)]) -> Result<u128>;
pub fn config_fingerprint(cfg: &FingerprintConfig) -> u128;         // 见规格 §4 字段清单
pub fn build_fingerprint(backend_lib: &Path, exe: &Path) -> Result<u128>; // 版本+ABI+两文件字节摘要
pub fn combine(w: u128, c: u128, b: u128) -> u128;
```

`FingerprintConfig` 字段（`#[derive(Debug, Clone, PartialEq)]`，定义在 `fingerprint.rs`）：`kv_codec`、`max_context`、`block_size`、`tp_size`、`pp_size`、`mtp_steps`、`spec_dynamic`、`hicache_cpu_gb`、`enable_prefix_cache`、`schedule_policy`、`radix_eviction_policy`、`hybrid_checkpoints_level`、`enable_cudagraph`。`hicache_cpu_gb` 按 `f32::to_bits` 参与哈希。

- [ ] **步骤 4：运行验证通过** → `cargo test --manifest-path crates/Cargo.toml -p onecat-kv persist`

- [ ] **步骤 5：Commit**（`feat(kv): add prefix-cache persist fingerprints`）

---

### 任务 4：保存清单与恢复计划（`persist/plan.rs`）

**文件：**
- 创建：`crates/onecat-kv/src/persist/plan.rs`
- 测试：`crates/onecat-kv/src/persist_tests.rs`（追加）

- [ ] **步骤 1：编写失败的测试**

```rust
#[test]
fn save_manifest_empty_when_cache_empty_and_creates_nothing() { /* 空 pool → manifest.blocks.is_empty() && manifest.l2.is_empty() */ }

#[test]
fn save_manifest_lists_l1_blocks_with_token_chain_and_l2_entries() { /* 2 块 L1 + 1 条 L2 → 断言 tier 归属与 hash 顺序 */ }

#[test]
fn restore_plan_orders_by_last_tick_desc() { /* 3 条 last_tick=1,3,2 → 顺序 [3,2,1] */ }

#[test]
fn restore_plan_skips_oversized_entry_but_keeps_smaller_ones() {
    // 容量只够第 2、3 条 → 第 1 条 SkipReason::Budget，后两条继续
}

#[test]
fn restore_plan_skips_fingerprint_mismatch_with_reason() { /* SkipReason::Fingerprint，且原因串进日志 */ }

#[test]
fn restore_plan_assigns_tier_from_record() { /* Tier::L1 → Container::L1；Tier::L2 → Container::L2 */ }
```

- [ ] **步骤 2：运行验证失败** → 预期 FAIL

- [ ] **步骤 3：实现**

```rust
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntryManifest {
    pub terminal_hash: u64,
    pub tier: Tier,
    pub keys: Vec<u64>,                 // 完整 hash 链（根→叶）
    pub l1_blocks: Vec<i32>,            // tier == L1 时的物理块号；L2 条目为空
    pub l2_slot_ids: Vec<usize>,        // tier == L2 时的 host slot；L1 条目为空
    pub checkpoints: Vec<CheckpointRecord>,
    pub token_count: u64,
    pub last_tick: u64,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SaveManifest { pub entries: Vec<EntryManifest>, pub total_tokens: u64, pub total_bytes: u64 }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkipReason { Version, Build, Weights, Config, Topology, Missing, Corrupt, Timeout, Budget }
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Container { L1, L2 }
pub struct RestorePlanItem { pub record: IndexRecord, pub container: Container }
pub struct RestorePlan { pub items: Vec<RestorePlanItem>, pub skipped: Vec<(IndexRecord, SkipReason)> }
pub struct Capacity { pub l1_free_blocks: usize, pub l1_free_gdn_slots: usize, pub l2_free_bytes: usize }

pub fn build_save_manifest(
    paths: &[RadixPathRecord],           // 任务 5
    checkpoints: &[CheckpointRecord],    // 任务 6
    l2: &[L2EntryRecord],                // 任务 7
    kv_bytes_per_block: u64,
    state_bytes_per_slot: u64,
) -> SaveManifest;

pub fn plan_restore(records: &[IndexRecord], fingerprint: u128, world_size: u32,
                    cap: &mut Capacity) -> RestorePlan;
```

`plan_restore` 是**纯函数**（不碰文件系统与 GPU）：按 `last_tick` 倒序逐条判定
`world_size` → `Topology`、指纹 → `Build`/`Weights`/`Config`（按 `IndexRecord` 内字段无法区分时统一记 `Config`，
真正的三指纹细分在任务 10 读条目时给出）、容量不足 → `Budget` 并**继续尝试后续较小条目**
（递减 `cap`）。`SkipReason::Timeout` 不在纯计划器里产生，由任务 10 在实际读条目时按
`PER_ENTRY_RESTORE_LIMIT` 判定。

- [ ] **步骤 4：运行验证通过** → `cargo test --manifest-path crates/Cargo.toml -p onecat-kv persist`

- [ ] **步骤 5：Commit**（`feat(kv): add prefix-cache save manifest and restore planner`）

---

### 任务 5：radix 快照与 adopt 接口

**文件：**
- 修改：`crates/onecat-kv/src/unified_radix.rs`（新增两个 `pub fn`，勿改既有逻辑）
- 修改：`crates/onecat-kv/src/block_pool.rs`
- 测试：`crates/onecat-kv/src/persist_tests.rs`（追加）

- [ ] **步骤 1：编写失败的测试**

```rust
#[test]
fn snapshot_lists_resident_paths_with_blocks_and_ticks() {
    // 造 3 块前缀 → snapshot_for_persist() 返回 1 条路径、3 个 hash、3 个 phys block id、lock_ref 全 0
}

#[test]
fn adopt_for_persist_rebuilds_matching_prefix() {
    // 空树 adopt 同一组 (keys, blocks) → match_prefix_len(keys) == 3，且 blocks 的 in_radix == true
}

#[test]
fn snapshot_skips_locked_paths() { /* inc_lock_ref 后该路径不出现在快照里 */ }
```

- [ ] **步骤 2：运行验证失败** → 预期 FAIL（`snapshot_for_persist` 未定义）

- [ ] **步骤 3：实现**

```rust
pub struct RadixPathRecord { pub keys: Vec<u64>, pub blocks: Vec<i32>, pub last_tick: u64, pub hit_count: u64 }
impl UnifiedRadixCache {
    pub fn snapshot_for_persist(&self) -> Vec<RadixPathRecord>;         // 遍历 nodes，跳过 lock_ref != 0
    pub fn adopt_for_persist(&mut self, keys: &[u64], blocks: &[i32]) -> Option<NodeId>; // 内部走 insert_from_canonical(lock_for_caller=false)
}
impl PagedKvPool {
    pub fn persist_snapshot_l1(&self) -> Vec<RadixPathRecord>;
    pub fn persist_reserve_blocks(&mut self, n: usize) -> Result<Vec<i32>>;  // 循环 alloc_block_for_logical，不足即 Err
    pub fn persist_release_blocks(&mut self, blocks: &[i32]);
    pub fn persist_adopt_l1(&mut self, keys: &[u64], blocks: &[i32]) -> Result<()>; // adopt + 置 in_radix
}
```

- [ ] **步骤 4：运行验证通过** → `cargo test --manifest-path crates/Cargo.toml -p onecat-kv persist`

- [ ] **步骤 5：Commit**（`feat(kv): expose radix snapshot/adopt for prefix-cache persistence`）

---

### 任务 6：hybrid checkpoint 快照与恢复接口

**文件：**
- 修改：`crates/onecat-kv/src/prefix_state.rs`
- 测试：`crates/onecat-kv/src/persist_tests.rs`（追加）

- [ ] **步骤 1：编写失败的测试**

```rust
#[test]
fn checkpoint_snapshot_roundtrip_restores_longest_prefix_hit() {
    // insert_checkpoint(hash, 512, GdnSlot(s)) → snapshot_checkpoints() → restore_checkpoint() 到新 slot
    // → lookup_longest_prefix(&[hash]) 命中同一 hash 且 token_count == 512
}

#[test]
fn restore_checkpoint_skips_when_no_slot_available() { /* free_gdn_slots 耗尽 → 返回 Err，调用方降级为 Budget */ }

#[test]
fn checkpoint_snapshot_keeps_tier_and_tick() { /* Endpoint/Periodic 与 last_tick 往返一致 */ }
```

- [ ] **步骤 2：运行验证失败** → 预期 FAIL

- [ ] **步骤 3：实现**

```rust
pub struct CheckpointRecord { pub block_hash: u64, pub token_count: usize, pub tier: CheckpointTier,
                              pub is_fork: bool, pub hit_count: u64, pub last_tick: u64,
                              pub state_kind: StateKindTag }
impl HybridPrefixCache {
    pub fn snapshot_checkpoints(&self) -> Vec<CheckpointRecord>;
    pub fn restore_checkpoint(&mut self, rec: &CheckpointRecord, gdn_slot: i32) -> Result<()>;
        // 内部 alloc/占用指定 slot 后 insert_checkpoint_with_tier(rec.block_hash, rec.token_count, GdnSlot(gdn_slot), rec.tier)
}
```

- [ ] **步骤 4：运行验证通过** → `cargo test --manifest-path crates/Cargo.toml -p onecat-kv persist`

- [ ] **步骤 5：Commit**（`feat(kv): expose hybrid checkpoint snapshot/restore`）

---

### 任务 7：L2 host 缓存快照与恢复注册

**文件：**
- 修改：`crates/onecat-kv/src/hicache.rs`
- 测试：`crates/onecat-kv/src/persist_tests.rs`（追加）

- [ ] **步骤 1：编写失败的测试**

```rust
#[test]
fn l2_snapshot_lists_used_slots() { /* record_evict 两条 → snapshot_l2() 两条，slot_id 与 last_tick 正确 */ }

#[test]
fn register_restored_makes_prefetch_plannable() {
    // reserve_slot_for_restore → register_restored(hash, slot, has_gdn, last_tick)
    // → contains(hash) == true、plan_prefetch(hash, dst, dst_gdn) == Some(op)
}

#[test]
fn register_restored_respects_byte_budget() { /* 预算不足 → reserve_slot_for_restore 返回 None，调用方 SkipReason::Budget */ }

#[test]
fn register_restored_does_not_emit_dma_ops() { /* 注册后 take_pending_ops 为空（恢复不发 DMA） */ }
```

- [ ] **步骤 2：运行验证失败** → 预期 FAIL

- [ ] **步骤 3：实现**

```rust
pub struct L2EntryRecord { pub block_hash: u64, pub slot_id: usize, pub last_tick: u64,
                           pub hit_count: u64, pub has_gdn: bool }
impl L2HostHiCache {
    pub fn snapshot_l2(&self) -> Vec<L2EntryRecord>;
    pub fn reserve_slot_for_restore(&mut self, extra_bytes: usize) -> Option<usize>; // 走 ensure_byte_budget + alloc_slot，不写 lru_queue
    pub fn register_restored(&mut self, block_hash: u64, slot_id: usize, has_gdn: bool, last_tick: u64);
}
```

- [ ] **步骤 4：运行验证通过** → `cargo test --manifest-path crates/Cargo.toml -p onecat-kv persist`

- [ ] **步骤 5：Commit**（`feat(kv): expose L2 HiCache snapshot/restore registration`）

---

### 任务 8：配置与 CLI flag

**文件：**
- 修改：`crates/onecat-plan/src/config.rs`（`PrefixCachePersist` + `EngineConfig.persist`）
- 修改：`crates/onecat-cli/src/cli_args.rs`（`Serve`/`Plan` 子命令 flag）
- 修改：`crates/onecat-cli/src/main.rs`（4 处 `EngineConfig` 构造点：约 219/307/343/460 行）
- 测试：`crates/onecat-plan/src/` 内既有 config 测试文件追加

- [ ] **步骤 1：编写失败的测试**

```rust
#[test]
fn persist_defaults_to_disabled() {
    // EngineConfig::default() 的 persist.dir == None 且 save_timeout_secs == 60、restore_limit_secs == 5
}

#[test]
fn validate_rejects_tmp_dir() { /* PrefixCachePersist{dir: Some("/tmp/x")}.validate(true) → Err 含 "持久" */ }

#[test]
fn validate_rejects_persist_without_prefix_cache() { /* enable_prefix_cache=false → Err 含 "prefix cache" */ }

#[test]
fn fingerprint_config_is_populated_from_plan_not_raw_flags() {
    // 用 SM70ExecutionPlan（含 hicache_cpu_gb 被家族下调后的有效值）构造 FingerprintConfig，
    // 断言取的是 plan 里的有效 kv_codec / hicache 预算，而不是 CLI 原始值
}
```

- [ ] **步骤 2：运行验证失败** → 运行：`cargo test --manifest-path crates/Cargo.toml -p onecat-plan`；预期 FAIL

- [ ] **步骤 3：实现**

```rust
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixCachePersist {
    pub dir: Option<PathBuf>,
    pub save_timeout_secs: u64,            // 默认 60
    pub restore_limit_secs: u64,           // 默认 5
}
impl Default for PrefixCachePersist { /* dir: None, 60, 5 */ }
impl PrefixCachePersist {
    pub fn enabled(&self) -> bool;
    pub fn validate(&self, enable_prefix_cache: bool) -> Result<()>;
}
```

CLI：`--prefix-cache-persist <DIR>`、`--prefix-cache-persist-timeout-secs <N>`（默认 60）、
`--prefix-cache-persist-restore-limit-secs <N>`（默认 5）；`--help` 文案写明"默认关闭；优雅关闭时写一次、启动时读一次；目录必须持久（拒绝 /tmp）"。

- [ ] **步骤 4：运行验证通过** → `cargo test --manifest-path crates/Cargo.toml -p onecat-plan -p onecat-cli`

- [ ] **步骤 5：Commit**（`feat(cli): add --prefix-cache-persist opt-in flag`）

---

### 任务 9：引擎侧存盘编排

**文件：**
- 创建：`crates/onecat-engine/src/engine/persist.rs`
- 修改：`crates/onecat-engine/src/engine/types.rs`（`ControlCmd::PersistSave`、`WorkerCmd::PersistSave`、`WorkerResult::PersistSaved`）
- 修改：`crates/onecat-engine/src/engine/single_node_control.rs`（`execute_persist_save_workers`，仿 `execute_sleep_workers`，`single_node_control.rs:260-286`）
- 修改：`crates/onecat-engine/src/engine/rank_worker.rs`（新分支，仿 `WorkerCmd::Sleep`，`rank_worker.rs:178-211`）
- 修改：`crates/onecat-engine/src/engine/mod.rs`（`OnecatEngine::persist_save_all`，仿 `sleep_with_timeout`，`mod.rs:630-676`）
- 修改：`crates/onecat-engine/src/scheduler/mod.rs`（`ContinuousScheduler::persist_snapshot()`，聚合 kv_pool / hybrid_cache / L2 / 自适应计数器）
- 测试：`crates/onecat-engine/src/engine/persist_tests.rs`（新建，`#[cfg(test)] #[path]` 挂载；假 worker 模式仿 `single_node_tests.rs:144`）

- [ ] **步骤 1：编写失败的测试**

```rust
#[test]
fn save_manifest_serializes_to_entries_and_index() {
    // 用 fake runner（记录被请求 D2H 的 block_id 列表）跑一遍 save 编排
    // → 目录内条目数 == manifest.entries.len() * world_size，index.bin 存在且条目名对得上
}

#[test]
fn save_skips_failing_entry_and_keeps_others() { /* fake runner 对第 2 块返回 Err → 索引只含 2 条，其余文件保留 */ }

#[test]
fn save_is_skipped_when_engine_not_alive() { /* shutdown 后 persist_save_all → Err("engine is unavailable")，不写文件 */ }

#[test]
fn save_respects_timeout() { /* fake runner 阻塞 > save_timeout → 返回 Err 且调用方可继续 shutdown */ }

#[test]
fn save_writes_adaptive_counters() {
    // 先跑若干轮让 RoundCosts 非默认 → persist_save_all → 断言 adaptive.bin 存在，
    // 且 read_adaptive() 回来的字段与内存里的 RoundCosts 逐字段相等（规格 §7）
}

#[test]
fn save_skips_entries_when_disk_or_ram_floor_not_met() {
    // 注入 fake space probe（可用空间 < 预估字节 或 MemAvailable < floor）
    // → 该条 SkipReason::Budget、索引不引用它、旧索引与旧条目未被改动、仍返回 Ok
}
```

- [ ] **步骤 2：运行验证失败** → `cargo test --manifest-path crates/Cargo.toml -p onecat-engine persist`；预期 FAIL

- [ ] **步骤 3：实现**

```rust
pub struct PersistSaveReport { pub entries: usize, pub tokens: u64, pub bytes: u64, pub ms: u128,
                               pub skipped: Vec<(String, SkipReason)> }
impl OnecatEngine { pub fn persist_save_all(&self) -> Result<PersistSaveReport>; }

impl ContinuousScheduler {
    /// 聚合四层状态为一次存盘的元数据（纯 CPU，不碰 GPU）。
    pub fn persist_snapshot(&self) -> PersistSnapshot;
}
pub struct PersistSnapshot {
    pub manifest: SaveManifest,               // 任务 4 build_save_manifest 的结果
    pub checkpoints: Vec<CheckpointRecord>,   // 任务 6
    pub adaptive: AdaptiveCounters,           // RoundCosts 等，字段全部 Copy + 显式小端编码
    pub kv_bytes_per_block: u64,
    pub state_bytes_per_slot: u64,
}
pub fn write_adaptive(dir: &Path, a: &AdaptiveCounters) -> Result<()>;   // ONECADP1 魔数 + write_atomic
pub fn read_adaptive(dir: &Path) -> Result<Option<AdaptiveCounters>>;    // 缺失 → None
```

编排顺序（严格按规格 §5）：drain 已完成 → `scheduler.persist_snapshot()` 取元数据 →
检查磁盘剩余空间与 RAM floor（`statvfs` 风格用 `std::fs` + `/proc/meminfo`，抽成可注入的
`SpaceProbe` trait 以便单测）→ `execute_persist_save_workers(worker_txs, worker_done_rxs, plan)` →
各 rank 用 `STAGING_BYTES_PER_RANK` 的 `PinnedBuf` 循环：`evict_kv_block_to_host_async` /
`evict_gdn_slot_to_host_async`（L1 块与 GPU 存活 GDN slot）→ `sync_stream` → 追加写自己的
`<hash>.r<rank>.bin`；L2 条目直接从 `RankHiCacheHost.kv_slab`/`gdn_bufs` memcpy，**不做 DMA** →
rank0 写 `adaptive.bin`，**最后**写 `index.bin`。日志：
`persist: saveall wrote N of K entries, T tokens, B bytes in X ms`。

- [ ] **步骤 4：运行验证通过** → `cargo test --manifest-path crates/Cargo.toml -p onecat-engine persist`

- [ ] **步骤 5：Commit**（`feat(engine): save prefix cache to disk on graceful shutdown`）

---

### 任务 10：引擎侧读盘编排

**文件：**
- 修改：`crates/onecat-engine/src/engine/persist.rs`（新增 restore 半边）
- 修改：`crates/onecat-engine/src/engine/types.rs`（`ControlCmd::PersistRestore`、`WorkerCmd::PersistRestore`、`WorkerResult::PersistRestored`）
- 修改：`crates/onecat-engine/src/engine/single_node_control.rs`（`execute_persist_restore_workers`）
- 修改：`crates/onecat-engine/src/engine/rank_worker.rs`
- 测试：`crates/onecat-engine/src/engine/persist_tests.rs`（追加）

- [ ] **步骤 1：编写失败的测试**

```rust
#[test]
fn restore_missing_dir_is_cold_start_no_error() { /* 目录不存在 → Ok(report with restored=0)，无日志错误级别 */ }

#[test]
fn restore_corrupt_entry_skipped_others_loaded() { /* 手工截断第 1 条 → restored=1, skipped=[Corrupt] */ }

#[test]
fn restore_fingerprint_mismatch_skips_all() { /* 指纹不符 → restored=0, skipped 全是 Fingerprint，文件仍在 */ }

#[test]
fn restore_l1_entry_adopts_into_radix_and_hits() {
    // restore 后 scheduler.peek_resident_hashes(同样 token) == 存盘时的 hash 链（命中）
}

#[test]
fn restore_l2_entry_registers_without_gpu_touch() { /* fake runner 断言 H2D 调用次数 == 0，且 hicache().contains(hash) */ }

#[test]
fn restore_respects_per_entry_limit() { /* fake runner 单条耗时 > PER_ENTRY_RESTORE_LIMIT → 该条 SkipReason::Timeout，下一条继续 */ }

#[test]
fn restore_applies_adaptive_counters() {
    // 写 adaptive.bin → persist_restore_all → 断言 scheduler 的 RoundCosts 与存盘前逐字段相等
    // （规格 §7：这是不冻结 spec_dynamic 仍能逐 token 一致的前提）
}

#[test]
fn restore_missing_adaptive_is_not_fatal() { /* 无 adaptive.bin → 用默认值继续，restored 正常 */ }
```

- [ ] **步骤 2：运行验证失败** → `cargo test --manifest-path crates/Cargo.toml -p onecat-engine persist`；预期 FAIL

- [ ] **步骤 3：实现**

```rust
pub struct PersistRestoreReport { pub restored: usize, pub skipped: Vec<(String, SkipReason)>,
                                  pub tokens: u64, pub bytes: u64, pub ms: u128 }
impl OnecatEngine { pub fn persist_restore_all(&self) -> Result<PersistRestoreReport>; }
```

coordinator 侧：`read_index` → 逐条 `read_entry` + 指纹/`world_size` 校验（细分 `SkipReason::Build`/
`Weights`/`Config`）→ `plan_restore` →
L1 条目 `persist_reserve_blocks` + 分配 GDN slot → `execute_persist_restore_workers`（rank 侧
`prefetch_kv_block_from_host_async` / `prefetch_gdn_slot_from_host_async`，L2 条目 memcpy 进 slab）→
成功后 `persist_adopt_l1` + `restore_checkpoint` + `attach_state_anchor`；L2 条目走
`reserve_slot_for_restore` + `register_restored`。最后 `read_adaptive(dir)?` 拿到
`AdaptiveCounters` 后 `scheduler.restore_adaptive(&counters)`（缺失则保持默认并 `info!` 一行）。日志逐条
`persist: restored <name> tokens=… bytes=… container=L1|L2 ms=…` 与跳过原因逐条。

- [ ] **步骤 4：运行验证通过** → `cargo test --manifest-path crates/Cargo.toml -p onecat-engine persist`

- [ ] **步骤 5：Commit**（`feat(engine): restore prefix cache at startup`）

---

### 任务 11：serve 生命周期接线与"不触发"保证

**文件：**
- 修改：`crates/onecat-cli/src/main.rs`（`serve_with_ops(...)` 前后：约 562 行）
- 测试：`crates/onecat-serve/src/` 或 `crates/onecat-cli` 内新增生命周期测试；`crates/onecat-engine/src/engine/persist_tests.rs` 追加 sleep 断言

- [ ] **步骤 1：编写失败的测试**

```rust
#[test]
fn sleep_path_writes_nothing() {
    // 开启 persist 的引擎 → sleep() → wake() → 断言存档目录内文件集合与 mtime 均未变化
}

#[test]
fn disabled_flag_writes_nothing_and_logs_nothing() {
    // persist.dir = None → 走一遍 save/restore 入口 → 目录不存在、无 persist 日志行
}

#[test]
fn shutdown_sequence_calls_save_before_shutdown() {
    // 用可注入的 recorder 断言调用顺序：persist_save_all → engine.shutdown()
}

#[test]
fn save_failure_still_shuts_down_cleanly() { /* persist_save_all 返回 Err → shutdown 仍被调用，退出码 0 */ }
```

- [ ] **步骤 2：运行验证失败** → `cargo test --manifest-path crates/Cargo.toml -p onecat-cli -p onecat-engine persist`；预期 FAIL

- [ ] **步骤 3：实现**

在 `main.rs` 的 serve 分支：引擎 start 成功后、`serve_with_ops` 之前调用
`engine.persist_restore_all()`（失败只 `warn!`，不阻断启动）；`serve_with_ops(...).await` 返回后，
若 `persist.enabled()` 则 `let _ = engine.persist_save_all();`（内部已受 `save_timeout` 约束），
再 `engine.shutdown()`。`--prefix-cache-persist` 未开启时两个调用点整体跳过（零行为差异）。

- [ ] **步骤 4：运行验证通过** → `cargo test --manifest-path crates/Cargo.toml --workspace --locked`

- [ ] **步骤 5：全量门禁 + Commit**

```bash
bash tools/v2/check_v2_hygiene.sh --all --strict-fmt . build/cpp
LD_LIBRARY_PATH="$PWD/build/cpp:${LD_LIBRARY_PATH:-}" crates/target/release/onecat audit-ptx build/cpp/lib1cat_sm70.so --strict
git add -A && git commit -s -m "feat(serve): wire prefix-cache persist into serve lifecycle

Co-authored-by: <AI Tool Name>"
```

---

### 任务 12：GPU 端到端脚本与实测记录（显存空出后执行）

**文件：**
- 创建：`tools/v2/prefix_cache_persist_e2e.sh`
- 创建：`docs/design/prefix-cache-persist-measured-results.md`

- [ ] **步骤 1：写脚本（不含实现，只含验收动作）**

脚本按规格 §9 GPU 段执行：`onecat plan --tp 2 --kv-codec int8 --max-context 1048576 --json` →
起服务（规格 §11 参数）→ 同一会话连续 N=6 轮续写并落盘每轮 `content` + `reasoning` →
`kill -TERM` 并断言存档目录生成了条目与 `index.bin` → 重启并断言首条请求前出现 `persist: restored` →
同样 6 轮 → `diff` 两轮输出**逐 token 必须完全一致** → 重复 2 遍。

- [ ] **步骤 2：shellcheck 通过**

运行：`shellcheck -s bash --severity=error tools/v2/*.sh`
预期：无输出

- [ ] **步骤 3：在 V100 上执行（需先停掉占用显存的进程）**

预期：`diff` 无差异；记录启动时间差、TTFT、保存耗时与目录体积。

- [ ] **步骤 4：把实测数字写入 `docs/design/prefix-cache-persist-measured-results.md`**

必须写明：机器、GPU、模型与参数量、`--kv-codec`、上下文长度、条目数与体积、保存/恢复耗时、
未测项（含"权重采样指纹无法检出采样点外的同尺寸改动"这一已知局限）。

- [ ] **步骤 5：Commit**（`test: add prefix-cache persist GPU e2e script and measured results`）
