# 1CatRT 二开总结（Secondary Development Summary）

> **仓库** `cmj99cn/1CatRT-patch` · **分支** `feat/prefix-cache-persist-v2.1` · **基线** `v2.1.0`（`6a24bfa2`）
> **规模** 52 commits / 81 files / +15,188 −385（另有 2026-12-28 生产故障修复 1 commit）
> **提交构成** feat×14 · fix×13 · docs×13 · test×9 · chore×1（修复提交另计）
> **改动重心** `onecat-kv`(21) · `onecat-engine`(11) · `tools/v2`(6) · `onecat-cli`(5) · `onecat-serve`(4)

---

## 1. 概述

本仓库是在 1Cat-vLLM（纯 Rust 2024 + AOT SM70 CUDA 12.8，SM70 = V100）**v2.1.0** 基线上的一组二开，两条主线：

1. **prefix-cache-persist 移植** —— 把"前缀缓存持久化"从旧分支完整移植到 v2.1.0：服务在 `SIGTERM` 优雅退出时把已算好的前缀 KV 落盘，重启后恢复，使重启后首请求直接命中前缀、TTFT 大幅下降。
2. **`--model-alias`** —— 给 `onecat serve` 增加可重复的模型别名 flag，让同一服务既能以官方名、又能以 `local-model` 别名对外提供，兼容既有客户端。

另附双 V100 生产环境的部署实践（9001 切换、95B 可行性评估、8 卡 PD 分离研究）作为决策背景（§7）。

---

## 2. 目标

- **持久化移植**：在 v2.1.0 上复现旧分支的 prefix-cache-persist 能力，且**不引入任何 Python / libtorch 依赖**，通过仓库全部质量门禁（zero-unsafe、单文件 ≤800 LOC、PTX `lmem=0B`、hygiene gate）。
- **别名能力**：`--served-name <官方名>` 与 `--model-alias local-model` 并存；`/v1/models` 同时列出两者；chat/completions、responses、messages 用别名均可路由。
- **生产落地**：9001 端口从 Strata 切到 1Cat，复用既有 API key，外网客户端无感迁移。

---

## 3. 关键决策记录（如何决策）

| 决策点 | 裁决 | 理由 |
|---|---|---|
| 持久化验收口径 | 硬不变量改为「重启后 == TERM 前同请求体在**活进程重放**的 warm-hit 基线」逐字节一致；原「冷跑 vs 重启后」降为观测指标 | v2.1.0 运行时 mid-entry 命中 + 尾带重放与冷跑全量 prefill **非位结合**（GDN 分块扫描舍入）。判别实验 exit 41：`restored==warm:1 / warm==cold:0`（`tools/v2/prefix_cache_persist_bug2_discriminate.sh`） |
| warm 基线边界 | 硬断言条件于**相同 `cached_tokens`**；边界不同记为 `boundary_drift`（观测，不 FAIL） | 终态存档含更深前缀，恢复命中可能更深（如 q2：warm 17904 vs restored 17920），尾带/pass 形状本就允许不等，属预期观测而非存盘失真 |
| split-save 分歧 | 作为**独立引擎 follow-up** 记录（measured-results §5），不在本次移植内修 | 属 mid-entry 重放根因，非持久化存盘失真 |
| 分支去向 | `feat/prefix-cache-persist-v2.1` **保留本地、不合并、不推送上游** | Owner 裁决；上游 PR 需人类 submitter 逐行担责（仓库 fail-closed 规则） |
| 模型命名 | 只给官方名 + `local-model` 别名，**不加**旧别名 `Qwen3.8-27B` / `QWen` | Owner 裁决，避免混淆 |
| 95B 部署 | **不下、不部署** | 2×V100 显存不足（§7.2） |
| PD 分离 | **不做** | Qwen4 / NemoChonk 无 PP，进不了 PD 路径（§7.3） |

---

## 4. 技术方案

### 4.1 prefix-cache-persist（移植主体）

核心新增文件（`crates/onecat-engine/src/engine/` 与 `crates/onecat-cli/src/`）：

| 文件 | 职责 |
|---|---|
| `persist.rs` | 持久化编排入口 |
| `persist_restore.rs` / `persist_restore_gate.rs` | 重启恢复 + 恢复门禁（权重指纹校验） |
| `persist_chains.rs` | 前缀链（chains.bin）编解码 |
| `persist_fingerprint.rs` | 权重采样指纹（防错档恢复） |
| `persist_adaptive.rs` | 自适应条目/超时策略 |
| `persist_gpu_source.rs` | GPU 侧 KV 源落盘 |
| `serve_persist.rs`（cli） | `--prefix-cache-persist <DIR>` flag 接线 |

机制：`SIGTERM` 优雅关闭路径上 `saveall` 把前缀 KV 条目写入存档目录（条目文件 + `chains.bin` + `adaptive.bin` + `index.bin`，全部 0600）；重启时按 `index.bin` 逐条 `restored`，接流量前完成。

### 4.2 `--model-alias`（TDD RED→GREEN）

改动文件：`onecat-cli/src/cli_args.rs`（可重复 flag）、`onecat-cli/src/main.rs`、`onecat-serve/src/lib.rs`（`ServeOpsConfig.model_aliases` / `ServeState.model_aliases`）、`onecat-serve/src/lora_api.rs`（`is_served_model_or_alias` 接入 `resolve_requested_lora`）、`onecat-serve/src/ops_middleware.rs`（`served_model_cards`）、测试 `model_alias_tests.rs` / `cli_args_tests.rs` / `lora_api.rs`。

行为：别名在 `/v1/models` 中作为独立 `data[].id` 列出；`model: "local-model"` 在 chat/completions、responses、messages 上均可路由到同一服务。

### 4.3 部署脚本（仓库外，`/home/cmj/`）

`serve_qwen4_9001.sh`（start/stop/status/rollback）、`serve_nemochonk_9003.sh`。按仓库纪律，绑定 9000–9003 的运维脚本**不入库**，落在 `$HOME`。

---

## 5. 测试记录

### 5.1 质量门禁（全绿）

| 门禁 | 结果 |
|---|---|
| `cargo test --workspace --locked` | 1433/1433 通过 |
| `ctest`（C++/CUDA） | 47/47 通过 |
| `cargo fmt --check` / `clippy -D warnings` / release build | 通过 |
| hygiene gate `--all --strict-fmt` / `--check-elf` | 通过 |
| `audit-ptx --strict` | 2668 kernels，`lmem=0B` |
| `shellcheck --severity=error` | 通过 |

### 5.2 GPU 端到端验收（`prefix_cache_persist_e2e.sh`，PASS）

- **token 级一致性（生死线）**：2 迭代 × 6 轮，`content` 与 `reasoning` 共 24 个 diff 文件全 0 字节（逐字节一致）。
- 存档/恢复断言通过：`index.bin` 非零、条目文件非零；暖启动接流量前出现 `persist: enabled … restored=1`。

### 5.3 实测数字（measured-results §2，2026-12-25）

| 项 | 数值 |
|---|---|
| TTFT 冷 → 重启后命中 | 0.083 s → 0.043 s（**≈ −47%**） |
| 保存耗时 | 1037 ms（848 tokens / 411 MiB） |
| 恢复耗时 | 1476 ms |
| 冷/暖启动时间差 | ≤0.55 s（被权重加载掩盖，可忽略） |

### 5.4 bench 实跑（`prefix-cache-persist-bench-20261226-193601`）

- 18 条目 / 5.39 GB；`hard_gate` 5/6 + 1 `boundary_drift`（观测项，非 FAIL）。
- prefill 6984–7393 tok/s；命中率 81.8%。

---

## 6. 踩过的坑

1. **split-save mid-entry 重放分歧（最隐蔽）**：v2.1.0 运行时 mid-entry 命中 + 尾带重放与冷跑全量 prefill **非位结合**（GDN 分块扫描舍入），导致"冷跑 vs 重启后"不逐字节一致。判别实验坐实 `restored==warm / warm≠cold`，据此把验收口径重定基线为 warm-hit，而非硬凑冷跑一致。
2. **boundary_drift**：终态存档含更深前缀，恢复命中可能比中途采的 warm 基线更深，尾带形状不同。条件化于相同 `cached_tokens` 后属预期观测，非存盘失真。
3. **`/tmp/opencode` 被重启清空**：曾因此丢掉一条 GPU 链。运维脚本/日志/结果一律落 `$HOME`，不用临时目录。
4. **GPU 争用**：多会话抢卡导致 plan/实跑误判；实测前须确认两卡空闲。
5. **`gh` token 失效**：对 cmj99cn 的 gh token 无效，但 SSH 密钥有效——推送走 SSH，不依赖 gh。
6. **推送 `did not receive expected object`**：完整历史直推在 GitHub 端 index-pack 失败，本地 fsck 却健康；改用"干净克隆 + thin bundle 套用"绕开（§8.3）。

---

## 7. 部署研究背景

### 7.1 9001 切换（Strata → 1Cat）

- Strata 停服，1Cat `onecat` 接管 9001，服务 Qwen4-35B-A3B（TP2 SM70、int8 KV、154,866 blocks、max_context 1,048,576）。
- 复用 Strata 配置里的 API key（无 key → 401），外网经 9000 proxy 无感。
- `local-model` 别名经 9000 proxy 与直连均验证可用；persist 恢复验证（1 条目 / 16 tokens / 70 MB）。
- crontab `@reboot` 切到 `serve_qwen4_9001.sh start`（备份 `cron-backup-*.txt`）。

### 7.2 95B（NemoChonk-Nano-95B-A7B）可行性 → 否

- 官方仓库 `mistralai/NemoChonk-Nano-95B-A7B-Preview`（safetensors + params.json + tekken.json）。
- 官方硬件要求 1×H100/H200；权重实测 58.9 GiB（官方 MXFP4 专家 + FP8 稠密混合）/ 61 GiB（社区 NVFP4）。
- 本机 2×V100 仅 64 GiB，1Cat **无权重卸载**（权重必须全驻显存）；KV 放内存救不了权重。
- 结论：不下、不部署；已清理下载与打包缓存。

### 7.3 8 卡 PD 分离研究 → 不做

- 目标机 8×V100（32G/卡），4 卡一组 NVLink、两组间不互联。
- 1Cat 的 PD 分离（`--pd-role prefill|decode`）**挂在 PP 引擎路径上**，而 PP 仅 `DeepseekV41` 支持；Qwen4Moe / Mistral5 无 PP，进不了 PD 路径。
- 给这两个模型加 PD = 先月级补 PP + 各写一套 PD KV 视图 / stage worker，且不对症（不解决吞吐/命中/均衡）。
- 替代：同卡 Mini-PD lane（`--compact-prefill-lane`）、双岛 DP + router、TP8 单实例。最终倾向零改动方案实测对比。

---

## 8. 9001 生产故障复盘与修复（2026-12-28）

### 8.1 故障现象

Qwen4-35B-A3B 9001 服务在 2026-12-28 多次自行退出（本地时间 11:09 / 11:57 / 12:01 / 12:10 / 13:23）。每次崩溃都紧跟在一条 `POST /v1/chat/completions` 200 响应之后，日志顺序固定为：

```text
persist: startup restore failed; serving cold (archive files kept) error=persist restoreall timed out after 32s ...
persist: restoreall aborted (archive files kept) error=persist restoreall exceeded its deadline ...
...
rank 0 worker channel closed or unexpected variant rank=0
inference coordinator exited unexpectedly; draining for supervisor restart
Error: inference coordinator exited unexpectedly
```

进程无 SIGTERM，日志与 dmesg 无 CUDA / OOM / Xid / panic 记录。

### 8.2 根因

- 启动恢复（RESTOREALL）在整体 deadline 中止时，按设计不 drain 各 rank worker 尚未返回的迟到回复；但 worker 仍会继续完成已排队的 `WorkerCmd::PersistRestore`，稍后把 `WorkerResult::PersistRestored` 写回 rank 的 `done_rx`。
- 服务已经 `serving cold` 后，第一条长 prompt（`num_tokens >= 512`）进入 cancel-gate prefill 等待路径 `recv_rank0_tokens_with_adoption`，从 rank 0 的 `done_rx` 读到排队的 `PersistRestored`，落入 `Ok(Ok(_))` 分支，被当作异常 variant 致命退出 coordinator。
- 同一类迟到 `PersistRestored` 还会在优雅关闭的 SAVEALL 路径被当成 `unexpected WorkerResult variant from rank 0 during PersistSave`，导致 shutdown save 失败（12-26 日志已出现）。

### 8.3 修正办法

修复提交：`8dbc7bdc52 fix(engine): discard stale persist worker replies`

- 在所有非 persist 命令的 rank 回复接收点过滤遗留的 persist 回复（`PersistRestored` / `PersistSaved`）：新增 `types::is_persist_worker_result` / `types::recv_worker_reply`，覆盖 `single_node_acks`（token/ack）、`single_node_control`（sleep/wake/embed）、`single_node_dispatch`（cancel-gate prefill 与 MTP round）、`lane_boot`（DrainPrimary / SyncTieredKv）。
- SAVEALL 回复循环跳过迟到的 `PersistRestored`，避免旧恢复回复污染后续保存；不阻塞等待恢复，不删除存档文件。
- 回归测试：`single_node_dispatch_tests.rs` 覆盖 cancel-gate prefill 等待与 rank0 token 接收，`persist_stale_reply_tests.rs` 覆盖 SAVEALL 前残留恢复回复。

### 8.4 验证与运维处置

- `cargo test --workspace --locked`：1440 passed / 0 failed（新增 3 个回归测试）；`clippy -D warnings`、`fmt --check`、hygiene `--all --strict-fmt` / `--check-elf`、`shellcheck`、`audit-ptx --strict` 全部通过；release 重建成功。
- 9001 重新启动后验证普通 chat、SSE 流式与 3515-token 长 prefill 请求均返回 200，`/health` 正常，无新的 `unexpected variant` / coordinator 退出。
- 注意：persist fingerprint 包含可执行文件与 backend 库字节，重新编译后旧存档条目会因 `Config` 指纹不匹配被跳过；本次已删除旧 `/home/cmj/1catrt-qwen4-prod-cache` 的 31 个失效缓存文件，释放约 43 GiB。服务当前冷启动运行，下次优雅停止时按新指纹重新写入有效缓存。

---

## 9. 附录

### 9.1 提交统计

- 52 commits over `v2.1.0`：feat×14 / fix×13 / docs×13 / test×9 / chore×1。
- 81 files changed，+15,188 / −385。
- 2026-12-28 追加生产故障修复 1 commit：`8dbc7bdc52 fix(engine): discard stale persist worker replies`（详见 §8）。

### 9.2 关键产物（仓库内）

- 规格：`docs/superpowers/specs/2026-12-25-prefix-cache-persist-design.md`
- 实测记录：`docs/design/prefix-cache-persist-measured-results.md`
- 验收脚本：`tools/v2/prefix_cache_persist_e2e.sh`、`prefix_cache_persist_bug2_*.sh`、`prefix_cache_persist_bug2_tail_sweep.sh`

### 9.3 附注：推送绕开方案

完整历史直推在 GitHub 端报 `did not receive expected object`（本地 fsck 健康、该对象本地不存在，疑为基线 pack 与远端协商问题）。改用：从 origin 干净克隆基线 → `git bundle` 套用 52 提交（thin bundle 317 KB，校验通过）→ 从干净副本推送。

---

*文档生成于二开收尾阶段；数字以仓库内 measured-results 与验收脚本产物为准。*