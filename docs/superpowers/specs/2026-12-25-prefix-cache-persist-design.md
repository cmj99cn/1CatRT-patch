# 1CatRT 前缀缓存存盘与读盘 —— 设计文档（精简版）

- 日期：2026-12-25
- 状态：**待评审**
- 需求来源：`~/1CatRT/REQUIREMENTS.md`
- 心智模型：**游戏存档**。优雅关闭 = 存盘一次；启动 = 读盘一次。存的是 KV 缓存和续写必需的状态。

## 1. 范围（只做这些）

**存盘（只在优雅关闭，一次）**：退出前内存里全部前缀状态，**L1 显存与 L2 host RAM 两层都存**

1. **L1（HBM）**：所有常驻前缀的 KV 块字节（含 int8 scale、QSA `k_idx`）+ 循环状态槽字节
   （GDN conv/ssm + QSA ring + PLE + draft window），经现成 D2H 例程落到 host 再写文件
2. **L2（pinned host RAM）**：`RankHiCacheHost.kv_slab` 各已用 slot 的 KV 字节 + `gdn_bufs` 状态字节；
   若某 L2 条目的 GDN 快照仍以 GPU slot 形式存活（`L2BlockEntry.gdn_snapshot_slot`），保存时对该
   GPU slot 做一次 D2H 取字节
3. 前缀 hash 链 + radix 树形 + LRU 时间戳 + hybrid checkpoint 目录 + **每条自带来源 tier（L1/L2）**
4. 少量全局自适应计数器（`RoundCosts`）
5. 一个指纹（权重 + 关键配置 + 构建产物，合成单个 `u128`）

**读盘（只在启动，一次，接流量之前）**：读索引 → 逐条校验 → **按条目自带的 tier 回到原层**：
L1 条目 H2D 到新分配物理块/slot 并 adopt 进 radix 树 + 注册 checkpoint；L2 条目写回 host slab slot +
`gdn_bufs` 并在 `L2HostHiCache` 注册（无 DMA）。装不下的（显存块/slot 不足或 L2 字节预算不足）按最近
使用优先跳过并记一行日志。带 GDN 的 L2 条目按恢复规划序（last_tick 热先）受 host GDN buffer 帽
（与引擎 `max_gdn_host_bufs` 同值）数量门：超帽条目降级为 **KV-only 恢复**（只回填 KV 字节，
不占 GDN buffer；warn 日志 + 报告 `gdn_downgraded` 计数如实标注），保证元数据与引擎
`alloc_or_reuse_gdn_buf` 池永不脱钩。

> 为什么要存 L2：目标是"恢复退出前的状态"。开了 `--hicache-gb` 时，L2 里确实存着退出前可用的前缀；
> 只存 L1 会让这部分状态在重启后变成冷 prefill。L2 部分**不产生任何磁盘 IO 之外的新机制** ——
> 它本来就是 host 字节，存/读都是纯文件读写 + slot 注册。

**一个开关**：`--prefix-cache-persist DIR`，默认关闭。不传时行为与现在完全一致。

## 2. 明确不做（相比初版设计砍掉的）

| 砍掉 | 原因 |
|---|---|
| token ledger / 条目内保存完整 token 序列 | 引擎**今天的运行时匹配本来就只信 64-bit hash 链**（跨请求复用前缀就是这个机制，`unified_radix.rs:319` 节点只存 hash），存 token 不增加任何正确性。⚠️ 这是对需求 FR-2.3 的有意偏离，见 §6 |
| 会话命名空间 / 多会话隔离机制 | hash 链天然隔离：共享 system prompt 命中同一批块（安全，KV 只由 token 前缀决定），分叉后 hash 不同永不互串 |
| L1/L2 双恢复容器 | 只恢复到显存（读盘就是"把档读进内存"）。装不下就按 LRU 跳过。`--hicache-gb` 作为运行时功能独立存在，与持久化解耦 |
| deep-hash 开关、多个超时/预算 CLI flag | 超时和单条上限写成常量（保存 60s、单条读盘 5s），需要时再提升为 flag |
| 三类独立指纹与角色化文件清单 | 合成 1 个 `u128`，比较一次 |
| 兼容既有落盘格式 | 代码库不存在磁盘格式（`save_prefix_states` 只是 GPU 内 D2D 槽位拷贝，`gdn_pool.rs:510`），直接从 v1 起 |
| L3 NVMe 层（`L3NvmeKvCache` / idle offload） | **L3 是纯运行时状态**：存盘不管、恢复不假设其存在。恢复的 L2 条目不会被立刻 demote 到 L3（demote 只发生在 DP lockstep 调度器的空闲窗口 `plan_idle_offload`，persist 路径所在的 `ContinuousScheduler` 根本不挂 L3），重启后 L3 由运行时自然重新填 |
| decode-frontier twin 检查点（v2.1.0 #2186） | 提交前私有、不进 `snapshot_checkpoints`，故不跨重启持久化；提交后即普通 Endpoint，由正常链覆盖；按 §7 的命中边界条件化口径，这属软降级而非恢复失真 |

**保留不砍的两件事**（各约 30 行，砍了会毁掉存档本身）：

1. **一个指纹**：换了权重/关键配置还"读盘成功"= 读错档，比不读更糟。必须拒绝并留原文件。
2. **原子写**：`写 .tmp → fsync → rename`，条目全部成功后**最后**写 `index.bin`。否则一次写坏 = 整个存档目录报废。

## 3. 磁盘格式 v1

```
魔数/版本：条目 "ONECPFX1"，索引 "ONECIDX1"
条目头（严格按此顺序，纯小端字节打包，无对齐填充）：
          version(u32) | rank(u32) | world_size(u32) | block_size(u32)
          | tier(u8: 0=L1, 1=L2)
          | kv_bytes_per_block(u64) | state_bytes_per_slot(u64)
          | fingerprint(u128) | token_count(u64) | block_count(u64)
          | state_slot_count(u64) | payload_bytes(u64)
          | header_checksum(u64, 自实现 FNV-1a 64，覆盖此前所有头部字节)
KV 段：   block_count × kv_bytes_per_block（与 L2 host slab 同布局，复用现成 D2H/H2D 例程）
状态段：   state_slot_count × state_bytes_per_slot（纯字节，无内嵌目录；checkpoint 目录只存链侧车 chains.bin，见下）
尾部：    payload_checksum(u64, FNV-1a 64，覆盖 KV 段+状态段全部字节)
索引：    entry_count(u32) × { name[20] | token_count(u64) | bytes(u64) | last_tick(u64)
          | tier(u8) | fingerprint(u128) | freq_estimate(u8) | dcp_shard(u8) } + index_checksum(u64)
          （索引版本 2 追加：freq_estimate = L2 条目热度（prefetch 命中数饱和到 255），
           dcp_shard = 所属 DCP 分片；L1 条目两者恒为 0，其检查点热度走 chains.bin）
链侧车：  "ONECCHN1" | version(u32) | fingerprint(u128) | entry_count(u32)
          × { terminal_hash(u64) | key_count(u32) | keys(u64×) | checkpoint_count(u32)
              × { block_hash(u64) | token_count(u64) | tier(u8) | is_fork(u8)
                  | hit_count(u64) | last_tick(u64) } } + chains_checksum(u64)
          （rank 无关的路径级元数据：根→叶 hash 链 + 每条目的 checkpoint 目录；
           缺失/指纹不符/校验和坏 → 仅 L1 条目按 Missing 跳过，L2/adaptive 不受影响）
```

> 写入顺序铁律：条目文件 → `chains.bin` → `adaptive.bin` → **`index.bin` 最后**。

> 校验和为自实现 FNV-1a 64（零新依赖裁决，见计划全局约束），不使用 crc32fast。

- 字节布局直接复用 `Qwen4KvBlockHostLayout` / `Qwen4RecurrentHostLayout`（`qwen4_moe/hicache.rs:216/297/459/557`），
  不新发明布局、不写新 kernel。
- 目录 `0700`，文件 `0600`，条目名 = 末端 hash 的 16 位十六进制，无用户输入。

### 3.1 目录与临时文件规则（硬性）

- **存档目录必须是持久路径**：`--prefix-cache-persist DIR` 由用户显式给出，**不提供 `/tmp` 类默认值**；
  若解析后的绝对路径落在 `/tmp`、`/var/tmp` 或 `$TMPDIR` 之下 → **启动即拒绝**并提示改用持久目录
  （`/tmp` 重启即清空，等于必然读不到档，属于"看起来能用其实不能用"的配置）。
- **原子写的中间文件就写在目标目录内**：`<name>.tmp` → `fsync` → `rename`。同目录保证同一文件系统，
  rename 才原子；**不使用系统临时目录，不做跨设备 rename**。
- 崩溃/被杀残留的 `.tmp` 在下次保存开始时清理；`.tmp` 永远不被索引引用，因此永远不会被当成条目读回。
- 保存期间的 D2H staging 是内存里的 pinned buffer（默认 256 MiB/rank，循环复用），
  **全程不产生任何中间文件**。

## 4. 指纹（一次比较）

`Fnv1a128`（复用 `onecat-weights/src/cache.rs`，零新依赖）哈希：

- 每个实际加载的文件：路径 + 大小 + 首 1 MiB + 尾 1 MiB + 中间 8 个 64 KiB 采样点
  （主权重分片、tokenizer、DFlash2 草稿权重）
- `kv_codec` / `max_context` / `block_size` / `tp_size` / `mtp_steps` / `spec_dynamic` /
  `hicache_cpu_gb` / `enable_prefix_cache` / 调度与逐出策略 / rope 解析结果
- `CARGO_PKG_VERSION` + 后端 ABI + `lib1cat_sm70.so` 与 `/proc/self/exe` 字节摘要

不符 → 跳过该条 + 一行日志 + **保留原文件**。已知局限：改动落在采样点之外且大小不变时检不出。

## 5. 生命周期

```
启动：plan → start（权重加载 + graph capture）→ 【读盘】→ serve 接流量
关闭：SIGTERM/Ctrl+C → drain → serve 返回 → 【存盘】(≤60s) → engine.shutdown()
```

- 钩子：`onecat-cli/src/main.rs:562` 之后；读盘在 `serve_with_ops` 之前（天然满足"就绪前完成"）。
- 存盘失败/超时只记日志，**绝不阻塞退出**。
- `/v1/sleep` 与 idle unload 路径不碰持久化代码，日志上可区分。
- TP/PP 拓扑变化 → 全部条目拒绝（`world_size` 字段），提示用相同 `--tp` 或清空目录。
- 存盘用**可循环复用的小块 pinned staging**（默认 256 MiB/rank），逐块 D2H → 写文件 → 复用，
  RAM 峰值固定，不随缓存大小增长。

## 6. 对需求的有意偏离（需你签字）

**FR-2.3 要求条目保存完整 token 序列**，本设计不保存，只存 hash 链。

理由：引擎现在跨请求复用前缀靠的就是这条 64-bit hash 链（radix 节点里没有 token），也就是说
**运行时已经把这个哈希当身份在用了**。存档多存一份 token 只多一个校验，不改变任何命中或隔离行为。

代价：64-bit 哈希碰撞会导致误命中。生日界估算约 10⁵ 个块时 5×10⁻¹⁰ —— 与今天运行时的既有风险同级。

如果验收时你要求严格按文档执行，我补 token ledger（约 120 行 + 恢复时对账），不影响其他部分。

## 7. 确定性

- RNG 不需要存：`derive_seq_seed(base_seed, generated_tokens.len())`（`sampler/mod.rs:46`），每个请求是新序列、step 从 0 起，重启前后天然一致。
- `AdaptiveSpec` 的 `seq_states` 按 seq_id 存、每请求重置，也不是分歧源；唯一跨重启会漂移的是全局
  `RoundCosts`（`adaptive_spec.rs:44-52`）→ 存进条目，**因此不必冻结 `--no-spec-dynamic`，速度零损失**。
- **验收断言基线（裁决 P4-BUG2）**：硬不变量为 **恢复 == 活体命中**（与 TERM 前同请求体在活进程重放的
  warm-hit 基线逐字节一致）；`恢复 == 冷跑` 降为观测指标——v2.1.0 运行时 mid-entry 命中 + 尾带重放与冷跑
  全量 prefill 非位结合（GDN 分块扫描舍入），判别矩阵实测 `restored==warm:1 / warm==cold:0`
  （`tools/v2/prefix_cache_persist_bug2_discriminate.sh` exit 41，`/home/cmj/gpu_bug2_chain.log`）。
  硬断言条件于**命中边界相同**（warm 基线与恢复后 `cached_tokens` 相等）；边界漂移（终态存档含全部
  问题的更深前缀、基线采于中途 → 恢复命中更深）属预期观测，计入 `boundary_drift` 观测行不 FAIL。

## 8. 失败处理（只有一条原则：任何异常都只是"这一条没读出来"）

| 情况 | 行为 |
|---|---|
| 目录/索引不存在 | 正常冷启动，不报错 |
| 索引魔数/版本/CRC 坏 | 跳过整个目录，冷启动，保留文件 |
| 单条缺失/截断/CRC 坏/指纹不符/读盘超 5s/装不下 | 跳过该条 + 一行日志（带原因），其余照常 |
| 存盘时磁盘满、目录只读、单条写失败 | 旧条目与旧索引原样保留，`.tmp` 清理，索引不引用失败条目，照常退出 |
| `kill -9` / 断电 | 不产生新文件、不破坏旧文件（下次仍按旧档读盘） |

## 9. 测试（够用即可，不铺矩阵）

- **CPU 单测**：格式往返与版本拒绝；指纹不符被拒；索引原子覆盖不破坏旧索引、缺失=空、损坏可识别；
  条目名安全（拒绝 `../`、绝对路径）；恢复计划按 LRU + 装不下跳过；空缓存存盘清单为空且不建文件；
  只读目录/写失败时旧文件保留、`.tmp` 清理。
- **生命周期**：开启时关闭序列含"存盘 → shutdown"；`/v1/sleep` 与 idle 时目录零变化；不开 flag 时零差异。
- **GPU 端到端（生死线，等显存空出来）**：基线 N 轮续写 → 优雅关闭（断言目录生成）→ 重启（断言首请求前
  读盘完成）→ 同样 N 轮 → **逐 token 比对 `content` 与 `reasoning`**（基线按 §7 裁决 P4-BUG2：与
  TERM 前 warm-hit 重放逐字节比对；vs 冷跑仅观测，v2.1.0 mid-entry 命中与冷跑非位结合）；
  断言命中日志与 TTFT 接近热请求；
  重复 ≥2 轮。附带记录：开/关功能启动时间差、保存耗时与目录体积、int8 相对 fp16 的质量对照。

## 10. 交付拆解（仓库规范：默认 ≤800 行/文件）

| 模块 | 内容 | 预估 |
|---|---|---|
| `onecat-kv/src/persist.rs` | 格式读写 + 索引 + 原子写 + 指纹 + 恢复计划 | ~700 |
| `onecat-engine/src/engine/persist.rs` | `ControlCmd`/`WorkerCmd` 编排、staged D2H/H2D、adopt 进 radix + `insert_checkpoint` | ~500 |
| `onecat-cli` / `onecat-plan` | 1 个 flag、`EngineConfig.persist`（占最后 1 个字段位，24→25）、启动检查与日志 | ~150 |
| 测试 | 上表 CPU 组 + 生命周期 | ~500 |

复用不改动的既有件：`Qwen4KvBlockHostLayout`/`Qwen4RecurrentHostLayout` 布局、四条 D2H/H2D 例程、
`radix.insert_from()`（`unified_radix.rs:828`）、`HybridPrefixCache::insert_checkpoint()`（`prefix_state.rs:633`）、
`Fnv1a128`、`crc32fast`。

## 11. 部署参数（待 `onecat plan` 实测复核）

```bash
onecat serve \
  --model ~/models/Qwen4-35B-A3B-NVFP4 \
  --dflash2-dir ~/models/Qwen4-35B-A3B-DFlash2 \
  --tp 2 --kv-codec int8 \
  --max-context 1048576 \
  --max-concurrency 1 \
  --prefix-state-vram-ratio 0.15 \
  --gpu-memory-util 0.92 \
  --mtp-steps 7 --prefill-chunk 8192 \
  --hicache-gb 32 \
  --schedule-policy lpm \
  --prefix-cache-persist ~/1catrt-prefix-cache \
  --host 0.0.0.0 --port 9011
```

> 1M 上下文与 `--hicache-gb` 属于部署配置，与本功能解耦：持久化只负责存/读，不参与上下文容量。

## 12. 待 GPU 实测（B 路线下延后）

1. `onecat plan --tp 2 --kv-codec int8 --max-context 1048576 --json` → 实测本机 KV arena 上限；
   1M 放不下就直接报告物理上限，不假装；
2. §9 的逐 token 一致性（基线口径按 §7 裁决 P4-BUG2：restored vs warm-hit）；
3. 保存/恢复耗时与目录体积实测，替换文档中所有估算。
