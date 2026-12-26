# 前缀缓存持久化（prefix-cache-persist）GPU 端到端实测记录

> **规格**：[`docs/superpowers/specs/2026-12-25-prefix-cache-persist-design.md`](../superpowers/specs/2026-12-25-prefix-cache-persist-design.md) §9（GPU 端到端）/ §11（部署参数）。
> **验收脚本**：[`tools/v2/prefix_cache_persist_e2e.sh`](../../tools/v2/prefix_cache_persist_e2e.sh)。
> **执行状态：已执行，PASS（2026-12-25，Owner 授权停 Strata 后执行；`E2E_EXIT=0`）。**
> 产物目录：`tools/v2/results/prefix-cache-persist-e2e-20261225-231720/`（plan.json、每轮 content/reasoning、
> 24 个 diff 文件全 0 字节、summary.txt、两轮 serve 日志）；存档目录为持久路径 `~/1catrt-prefix-cache`（非 /tmp）。
>
> 复现命令（执行前需两张 V100 空闲；部署端口固定 9011，9000-9003 为保留端口禁用，脚本内 `ss` 预检）：
>
> ```bash
> bash tools/v2/prefix_cache_persist_e2e.sh
> ```

---

## 1. 验收内容（脚本断言，循环 2 遍，全部通过）

1. `onecat plan --json` 先行，存档到结果目录；
2. 按规格 §11 参数起服务（`--prefix-cache-persist ~/1catrt-prefix-cache --port 9011`）；
3. 同一会话 N=6 轮续写，逐轮落盘 `content` 与 `reasoning`，并从 `/metrics` 记录每轮 TTFT 与前缀命中增量；
4. `kill -TERM` 优雅退出后断言：日志出现 `persist: saveall wrote ...` 总计行、存档目录存在非零长 `index.bin` 与条目文件；
5. 同参数重启，断言接流量前日志出现 `persist: restored` / `persist: enabled dir=` 总计行；
6. 再 6 轮，逐轮 `diff` 重启前后输出——`content` 与 `reasoning` 分别**逐 token 必须完全一致**。

> **2026-12-26 断言重定基线（裁决 P4-BUG2）**：上述第 6 条硬断言改为「重启后 == TERM 前同请求体在活进程
> 重放的 warm-hit 基线」逐字节一致；原「重启前（冷跑）vs 重启后」对比降为观测指标（summary 报一致数，
> 不 FAIL）。根因：v2.1.0 运行时 mid-entry 命中 + 尾带重放与冷跑全量 prefill 非位结合（GDN 分块扫描
> 舍入），判别实验 exit 41（矩阵 `restored==warm:1 / warm==cold:0`，
> `tools/v2/prefix_cache_persist_bug2_discriminate.sh`，`/home/cmj/gpu_bug2_chain.log`）。
> 上方 2026-12-25 数字产生于旧断言口径，保留作历史记录。
>
> **2026-12-26 边界条件化（bench 实跑 `prefix-cache-persist-bench-20261226-193601`）**：warm 基线硬断言
> 条件于相同 `cached_tokens`——终态存档包含全部 6 问生成的更深前缀，S3w 基线采于中途，恢复命中可能
> 更深（如 q2：warm 17904 vs restored 17920）；边界不同则尾带/pass 形状不同，按已定因机制本就允许
> 不等，属预期观测（`boundary_drift: N/6` 行），非存盘失真。相同边界下仍为最强硬门。

## 2. 实测数字（2026-12-25，`prefix-cache-persist-e2e-20261225-231720`）

| 项目 | 数值 | 备注 |
|---|---|---|
| 机器 / 主机名 | 本机双卡 V100 主机 | 主机名按仓库纪律不落公开文档 |
| GPU | 2× Tesla V100-SXM2-32GB（SM70） | `plan.json`：NVLink full-mesh，观测最低 SM 时钟 1530 MHz；总 VRAM 34,072,559,616 B，可用 31,346,755,415 B |
| 模型与参数量 | `Qwen4-35B-A3B-NVFP4`：`qwen4_moe`（`Qwen4MoeForConditionalGeneration`），MoE 总参 ~35B / 激活 ~3B，NVFP4；实测权重 13,252,818,371 B（≈12.34 GiB） | 草稿 `Qwen4-35B-A3B-DFlash2`，`--mtp-steps 7`，TP2/PP1 |
| `--kv-codec` | 部署值 `int8`，引擎解析为 `int8_per_token_head`，`block_size=16` | int8 相对 fp16 的质量对照未测（见 §4） |
| 上下文长度 | 请求 `--max-context 1048576` **获批准** | KV 容量 2,354,160 tokens（15,349,227,520 B / 147,136 blocks，≈14.29 GiB）；GDN state 718,172,160 B（≈0.67 GiB） |
| 存档条目数与体积 | 1 条目（848 tokens）：2 个 rank 文件 × 215,539,657 B = 431,079,314 B（≈411 MiB） | 目录 du 412 MiB：条目 + `chains.bin` 684 B + `adaptive.bin` 233 B + `index.bin` 83 B；条目/索引全部 0600 |
| 保存耗时 | **1037 ms**（iter1）/ **2461 ms**（iter2） | 日志 `persist: saveall wrote 1 of 1 entries, 848 tokens, 431079314 bytes in ... ms` |
| 恢复耗时 | 逐条 **1476 ms / 1500 ms**（`container=L1`，848 tokens，431,079,104 B） | 总计行 `persist: enabled dir=... index=1 restored=1 skipped=0`（两遍一致） |
| TTFT（重启前 / 重启后命中） | 首请求冷 **0.0832 / 0.0851 s** → 重启后首请求 **0.0434 / 0.0472 s**（**≈ −47%**，恢复前缀命中 `cached_tokens+48`）；稳态轮冷 ~0.072 s vs 暖 ~0.022 s | 脚本每轮记录 `ttft_s=` 与 `prefix_hits+`/`cached_tokens+`；TTFT 为记录值、非脚本断言（§4 第 7 条） |
| 冷 / 暖启动时间差 | 冷 `ready_secs` 6.95 / 6.12 s vs 暖 6.41 / 6.20 s → 差 ≤0.55 s 且方向有噪声 | 恢复 ~1.5 s 开销被权重加载掩盖，启动时间差可忽略 |

**验收结论**：

- **token 级一致性（生死线）达成**：2 迭代 × 6 轮，`content` 与 `reasoning` 共 24 个 diff 文件全部 0 字节（逐字节一致）；
- 存档断言通过：`index.bin` 83 B 非零，条目文件 `6e801e4cb916ca3b.r{0,1}.bin` 各 215,539,657 B 非零；
- 恢复断言通过：暖启动接流量前出现 `persist: enabled dir=/home/cmj/1catrt-prefix-cache index=1 restored=1 skipped=0` 与 1 条 `persist: restored` 逐条行；
- 重启后首个请求 TTFT 低于冷启动首请求约 47%，命中恢复前缀（`prefix_hits+1 cached_tokens+48`），符合"TTFT 接近热请求"预期。

## 3. 已知局限（如实声明）

1. **权重采样指纹的盲区**：持久化条目携带的权重指纹按采样点校验，**无法检出采样点之外的同尺寸权重改动**
   （例如仅改动未被采样到的张量且字节数不变时，指纹仍相符、条目会被照常恢复）。
2. **只保证优雅退出，无掉电/崩溃恢复保证**：存盘只发生在 `SIGTERM` 优雅关闭路径；`kill -9`、掉电、进程崩溃
   不产生新文件也不破坏旧文件，但**最后一次优雅退出之后的缓存变化会丢失**（下次按旧档冷读）。
3. **`chains.bin` 与 `index.bin` 之间的崩溃降级语义**：两者非同一原子事务——若进程恰在写完 `chains.bin`、
   尚未提交 `index.bin` 之间被杀，则下次恢复以旧 `index.bin` 为准，表现为**少恢复最近一轮**的降级
   （丢最新一轮条目，其余条目照常恢复，不报错、不阻塞启动）。
4. **HostStateSlab 已 demote 的 GDN 边界不随存盘**：驻留在 HostStateSlab 中的线性注意力
   边界需要模型侧新导出接口才能持久化；元数据自洽（按 KV-only 存），属缓存质量级限制，
   非正确性缺陷。

## 4. 未测项（逐条）

1. 权重指纹为采样式——无法检出采样点外的同尺寸改动（已知局限，详见 §3 第 1 条，保留）；
2. 无掉电/崩溃恢复保证——只保证优雅退出（详见 §3 第 2 条，保留）；
3. `chains.bin` 与 `index.bin` 之间崩溃 → L1 少恢复一轮的安全降级（详见 §3 第 3 条，保留，未做故障注入实测）；
4. 本次工作集全落 **L1**（`container=L1`）：L2 host-RAM 条目的 GPU 落盘/恢复路径未被 e2e 触达（单测已覆盖）；
5. 本次为单末端短前缀存档（1 条目 / 848 tokens）：**多条目 LRU 裁剪、per-entry 5 s 超时跳条、1M 长前缀
   （数百 MB/条）流式保存**的 GPU 实测未覆盖；
6. `pp>1` 拒绝、sleep/wake 期间零写入仅单测覆盖，未做 GPU 实测；
7. TTFT 为脚本记录值、非断言项（脚本只记不断言）；重启后 TTFT 更低是观测结果，回归阈值需另立基线；
8. int8 KV 相对 fp16 的质量对照（需同 prompt 集双 codec 各跑一遍）；
9. **恢复期 replica-group（`kv_replica_group_size>1`）共享 slab 双写路径未做 GPU 实测**：
   5 份实跑 `plan.json` 全部 `group=1`，`persist_restore_gpu.rs:138` 的同值 memcpy 幂等假设
   仅在单测面核对；多卡复制组场景随 Multi-DP 复核。

## 5. 引擎改进项（移植 v2.1.0 期间发现，与存盘功能无关，单独立项）

**行为**：v2.1.0 上 mid-entry 前缀命中 + 尾带重放与冷跑全量预填充**逐字节不等**（贪心 temp=0；
分叉形态为平票 token 翻盘，语义等价）。v2.0.0 同参数逐位一致（bench S4 三轮 6/6）。

**机制**（判据链摘要见本节；完整本地调研笔记不随仓库分发）：
上游 #2129 split-save（4261e97973）使冷跑尾带（≤16 token）融合进大 pass 计算
（`prefix.rs:1158` 不再在 checkpoint 目标切 pass，`split_save.rs:24-38` 只切递归步），而命中
重放是独立小 pass；GEMM/attention/MoE 按 batch 形状选 tiling → ULP 级差被贪心放大。
checkpoint 捕获为原样 fp16 slot memcpy（`gdn_pool.rs:458`），无罪。v2.0.0 无条件在 checkpoint
切 pass（v2.0.0 `prefix.rs:1081`）故冷热同形。

**质量影响**：数值噪声被贪心放大类（冷/热非复现性），无 checkpoint 过期/KV 错配/未提交
frontier 等系统性劣化路径；存盘恢复与活体命中路径逐字节一致，跨重启完全可复现。

**修法与代价**（若要逐位复现不变量）：
1. 条件化 split-save：checkpoint 目标落 pass 中间且尾带 ≤16 token（即会成为命中边界）时恢复
   切 pass，大尾带保留融合收益——代码小时级（`prefix.rs:1158` 条件 + 可选 flag）+ 半天 GPU
   基准量化受影响场景；
2. 应急开关直接禁用 split-save 回退 v2.0.0 语义——近零代码，代价为全部长预填充损失 #2129
   收益（幅度未量）；
3. 内核级跨 batch 形状逐位稳定——周级、动热路径、大概率性能回退，不建议。

**建议第一步**：先跑"split-save 开关前后"预填充吞吐对比（半天窗口），量出 #2129 收益幅度再
选 1 或 2。证伪实验脚本 `tools/v2/prefix_cache_persist_bug2_falsify.sh`（B2+A 双臂）用来辅助
验证机制归因。

**证伪实验实况（2026-12-26）**：首轮 `bug2_falsify`（tier-1 填充语料）B2/A 双臂均
`identical=1`，但语料与复现分叉的判别实验不同、属低功效未定案。随后同源语料尾带扫描
`bug2_tail_sweep`（照抄判别实验 tier-2 真实语料+同问题，固定 boundary=17952，扫尾带
10/12/14/16）：**四臂全部 identical=0**，含正对照 tail=14（复现判别实验）——与 split-save
融合尾带路径（尾带 ≤16 均在大 pass 内算，与独立尾带 pass 形状不同）一致，**机制归因获支持**。
严格口径：端点公式 floor((L-1)/16)*16 使该边界尾带恒 ≤16，无法构造 >16 的非融合臂做消融，
故为"与代码判据链一致的支持性证据"而非受控消融；分叉呈 prompt/近似平票依赖（填充语料上
未翻转 argmax）。

## 6. v2.1.0 移植复验（2026-12-26，分支 `feat/prefix-cache-persist-v2.1`）

- **门禁**：cmake 238 targets；cargo test 1433/1433；fmt / clippy -D / release --locked /
  hygiene `--all --strict-fmt` / `--check-elf` / `audit-ptx --strict`（全 kernel local=0B）/
  shellcheck `--severity=error` / **ctest 47/47** 全绿。
- **升级语义**：旧存档由 build 指纹自然拒绝（`ONECAT_ABI_VERSION` 20302→20400），升级后
  须重存盘一次——设计行为。index v2 追加 `freq_estimate(u8)` + `dcp_shard(u8)`。
- **e2e**（`prefix-cache-persist-e2e-20261226-200154`）：saveall 1/1 条目 / 848 tokens /
  431 MB / ~1.3 s；warm `restored=1 skipped=0 gdn_downgraded=0`；**2 iterations × 6 rounds
  逐字节一致于活体 warm-hit 基线 PASS**；cold_vs_restored 0/6 观测。
- **bench**（`prefix-cache-persist-bench-20261226-200442`）：
  - 预填充（round2 冷跑 4k/17.5k/43k）：**7393 / 6984 / 7035 tok/s**
  - 解码（思考开 8192 预算）：349 / 535 / 551 tok/s；关思考 `enable_thinking=false`：
    508 / 431 / 698 tok/s（3 任务均在 2048 内完成且 rustfmt 全过）
  - TTFT 冷 0.77 / 2.57 / 6.31 s → 命中 **0.18 s（14.1×）**；命中率 **81.8%**
  - S4：18 条目 / 244880 tokens / 5.39 GB / 16.4 s，重启 restored=18、首问命中；
    **hard_gate 5/6 逐字节一致（命中边界相同下）** + 1/6 boundary_drift 观测（q2 终态存档
    比中途 warm 基线深 16 token）+ cold_vs_restored 2/6 观测；syntax_ok 4/5（content=4
    fallback=1 no-code=13，gate=rustfmt-2024）
- **验收口径**：硬不变量=restored == 活体 warm-hit（条件于相同 cached_tokens），
  restored/cold 差异按 §5 的 split-save 机制仅作观测，详见 spec §7/§9。
