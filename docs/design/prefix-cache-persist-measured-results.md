# 前缀缓存持久化（prefix-cache-persist）GPU 端到端实测记录

> **规格**：[`docs/superpowers/specs/2026-12-25-prefix-cache-persist-design.md`](../superpowers/specs/2026-12-25-prefix-cache-persist-design.md) §9（GPU 端到端）/ §11（部署参数）。
> **验收脚本**：[`tools/v2/prefix_cache_persist_e2e.sh`](../../tools/v2/prefix_cache_persist_e2e.sh)。
> **执行状态：待 GPU 空出。** 本机两张 Tesla V100 当前被 Strata 服务链（自带模型后端，部署期前不许停止）占满显存，
> GPU 端到端验收属于部署期动作。脚本已写成随时可跑的成品，显存空出后在 V100 主机上执行：
>
> ```bash
> # 前置：nvidia-smi 两张卡空闲；9011 端口空闲（脚本内 ss 预检，9001/9002/9003 为保留端口，禁用）
> bash tools/v2/prefix_cache_persist_e2e.sh
> ```
>
> 产物落盘 `tools/v2/results/prefix-cache-persist-e2e-<时间戳>/`（plan.json、每轮 content/reasoning、
> TTFT/命中指标、两轮 serve 日志、diff 结果）；存档目录为持久路径 `~/1catrt-prefix-cache`（persist 按设计拒绝 /tmp）。

---

## 1. 验收内容（脚本断言，循环 2 遍）

1. `onecat plan --json` 先行，存档到结果目录；
2. 按规格 §11 参数起服务（`--prefix-cache-persist ~/1catrt-prefix-cache --port 9011`）；
3. 同一会话 N=6 轮续写，逐轮落盘 `content` 与 `reasoning`，并从 `/metrics` 记录每轮 TTFT 与前缀命中增量；
4. `kill -TERM` 优雅退出后断言：日志出现 `persist: saveall wrote ...` 总计行、存档目录存在非零长 `index.bin` 与条目文件；
5. 同参数重启，断言接流量前日志出现 `persist: restored` / `persist: enabled dir=` 总计行；
6. 再 6 轮，逐轮 `diff` 重启前后输出——`content` 与 `reasoning` 分别**逐 token 必须完全一致**。

## 2. 实测数字（全部待实测，执行后逐项填写）

| 项目 | 数值 | 备注 |
|---|---|---|
| 机器 / 主机名 | 待实测 | V100 双卡主机 |
| GPU | 待实测 | 2× Tesla V100 32GB（SXM2/PCIe 与 SM 时钟待记录） |
| 模型与参数量 | 待实测 | `~/models/Qwen4-35B-A3B-NVFP4`（MoE，总参 ~35B / 激活 ~3B，NVFP4 权重）+ 草稿 `~/models/Qwen4-35B-A3B-DFlash2`（`--mtp-steps 7`） |
| `--kv-codec` | 待实测 | 部署值 `int8`；int8 相对 fp16 的质量对照另附 |
| 上下文长度 | 待实测 | 请求 `--max-context 1048576`；以 `plan.json` 实测物理上限为准，放不下就报实际上限 |
| 存档条目数与体积 | 待实测 | 脚本记录 `entries=`、`index.bin bytes=`、`du -sh` |
| 保存耗时 | 待实测 | 冷停日志 `persist: saveall wrote ... in ... ms` |
| 恢复耗时 | 待实测 | 暖启日志 `persist: restored ... ms=` 逐条与 `persist: enabled dir=` 总计行 |
| TTFT（重启前 / 重启后命中） | 待实测 | 脚本每轮记录 `ttft_s=` 与 `prefix_hits+`/`cached_tokens+`，断言重启后 TTFT 接近热请求 |
| 冷 / 暖启动时间差 | 待实测 | `/health` 的 `ready_secs` 两次之差（summary.txt） |

## 3. 已知局限（如实声明）

1. **权重采样指纹的盲区**：持久化条目携带的权重指纹按采样点校验，**无法检出采样点之外的同尺寸权重改动**
   （例如仅改动未被采样到的张量且字节数不变时，指纹仍相符、条目会被照常恢复）。
2. **只保证优雅退出，无掉电/崩溃恢复保证**：存盘只发生在 `SIGTERM` 优雅关闭路径；`kill -9`、掉电、进程崩溃
   不产生新文件也不破坏旧文件，但**最后一次优雅退出之后的缓存变化会丢失**（下次按旧档冷读）。
3. **`chains.bin` 与 `index.bin` 之间的崩溃降级语义**：两者非同一原子事务——若进程恰在写完 `chains.bin`、
   尚未提交 `index.bin` 之间被杀，则下次恢复以旧 `index.bin` 为准，表现为**少恢复最近一轮**的降级
   （丢最新一轮条目，其余条目照常恢复，不报错、不阻塞启动）。

## 4. 未测项

- 上表全部数字（GPU 占用，属部署期动作）；
- int8 KV 相对 fp16 的质量对照（需同 prompt 集双 codec 各跑一遍）；
- 1M 上下文在 2×V100-32GB 上的物理可行性结论（以 `plan.json` 为准）。
