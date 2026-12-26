# 移植计划：prefix-cache-persist → 上游 v2.1.0

> 基线：tag `v2.1.0`（8617620e8e 线，164 commits / 1042 文件 vs v2.0.0）。
> 源：`feat/prefix-cache-persist`（HEAD 033955c，30 commits，基于 v2.0.0）。
> 策略：**从 v2.1.0 开新分支一次性 merge**（干跑实测 9 个真冲突文件），语义适配随后。
> 全程本地，不 push。Owner 已确认：升级后重存盘可接受（旧档由 build 指纹自然拒绝）。

## 全局约束

- 分支：`feat/prefix-cache-persist-v2.1`（自 tag v2.1.0）；旧分支原样保留不动。
- 先重建 C++/CUDA 库：`cmake -S csrc/sm70 -B build/cpp ...`（上游 csrc 已动，ABI 20302→20400）。
- 门禁同 AGENTS.md §2；`cargo --manifest-path crates/Cargo.toml`；`git commit -s` + `Co-authored-by: Claude Code`。
- 端口铁律：9000-9003 禁用，测试用 9011；GPU 任务需停服窗口（链式命令，测完自动恢复 Strata）。

## 任务

### 任务 P1：合并 + 9 文件文本冲突 + ABI 对齐 + SpaceProbe 换用上游原语

- `git checkout -b feat/prefix-cache-persist-v2.1 v2.1.0 && git merge feat/prefix-cache-persist`
- 解冲突原则：**上游重写赢结构，我们的增量钩子重挂**；枚举变体并存（我们的 PersistSave/
  PersistRestore/SyncTieredKv 三方共存，穷尽 match 编译器逐个报）；
  `ops/host.rs`：SystemSpaceProbe 的 RAM 探测换用上游 `available_host_ram_bytes/
  available_bound_ram_bytes`（trait/fake 保留），删除我们的 /proc/meminfo 重复实现
- fingerprint.rs 镜像常量 20302→`ONECAT_ABI_VERSION=20400`（注释锚点更新到 ffi.rs:9；
  kv 不依赖 sys 是 DAG 铁律，镜像字面量保留）
- 重建 build/cpp → cargo 编译绿 → 全量测试绿（语义缺口允许以 RED 挂账，不许注释掉）
- 报告：逐冲突文件"上游结构/我们重挂了什么"

### 任务 P2：TinyLFU 频率存盘（Owner 拍板方案 A）

- 上游 `dp_radix.rs` TinyLfuSketch 加只读 `estimate(hash) -> u8`（4-bit min-estimate，≤5 行 kv 增）
- IndexRecord 加 `freq_estimate(u8)` 字段（FORMAT/INDEX 版本 bump——旧档反正被指纹拒，零兼容负担）
- 保存：每 L2 条目读 estimate 入 index；恢复：逐条 increment 回放（≤15 次/条）
- 测试：热条目恢复后立即驱逐测试中不得先于冷条目被逐出；频率往返逐值一致

### 任务 P3：语义复核包

- decode-frontier prefix checkpoints（#2186）↔ chains.bin checkpoint 目录 tier/is_fork 映射对表
- RoundCosts/adaptive_spec 钩子在 lockstep DPxEP 重写后的重挂点
- Multi-DP prefix directory（#2158）下 TP2 跨 rank 聚合假设复核
- **L3 NVMe 三层交互**：恢复的 L2 条目会不会被立刻 demote；L3 spill 目录声明为运行时状态
  （存盘不管、恢复不假设其存在），spec 补一句
- ControlCmd/WorkerCmd 穷尽性在 SyncTieredKv 加入后重跑编译器全枚举

### 任务 P4：GPU 复验 + 文档

- 停服链式窗口：e2e 脚本（应直接可跑）+ bench 脚本（含 S2b）各一遍
- measured-results 追加 v2.1.0 行；spec 若有格式 bump（P2）同步 §3
- 升级说明：旧档拒绝是特性，写进 measured-results 备注

### 任务 P5：终审 + 收尾

- 全分支 review（v2.1.0..HEAD），账本 deferred minors 甄别
- 选项菜单交 Owner
