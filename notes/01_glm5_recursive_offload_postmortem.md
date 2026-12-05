# 实验复盘 01：真实 GLM-5 线上排障 —— 递归卸载套娃定位与 4x3 消融调优

> 交互式可视化复盘页（本地浏览器双击打开）：[../docs/recursive_offload_postmortem.html](../docs/recursive_offload_postmortem.html)  
> 消融实验脚本与原始数据：[../benchmarks/exp_offload_ablation.py](../benchmarks/exp_offload_ablation.py) ｜ [../benchmarks/results/offload_ablation.json](../benchmarks/results/offload_ablation.json)

---

## 1. 实验背景与异常发现

在完成 11 项离线单元测试与 20 题离线故障注入基准（100% 通过）后，首次接入真实在线 `GLM-5` 执行代码库探索任务：

> *“请列出 `glm_harness` 目录下的文件，阅读 `loop_guard.py`（153 行 / 6.2KB），并总结它能拦截哪三类死循环。”*

尽管终端返回 `Status: COMPLETED`，复盘 JSONL Trace 与 Session 快照时发现极其反常的运行特征：
- **执行步数**：`14 / 15 步`（险些撞上限失败）
- **Prompt Tokens**：`39,615`（总 Tokens `40,862`），端到端耗时 **`41.2 秒`**
- **Stage-1 卸载次数**：`13 次`；**Stage-2 压缩次数**：`2 次`；**LoopGuard 干预次数**：`0 次`
- **输出质量缺陷**：漏列 `glm_harness` 目录文件；将规则 1 的 `L71-72` 误写为 `73-74`；凭空编造了不存在的“工作区文件哈希”机制；漏掉规则 3 中 `record_outcome` 的连续报错条件。

---

## 2. Trace 现场取证与三大根因

检查 `.harness_state/offload/` 下相邻两轮落盘文件，直接观测到 **递归套娃卸载（Offload-of-Offload Trap）**——模型按卸载指针读取第一次落盘文件后，输出因为附加了新的行号前缀从 ~7,100 字符膨胀到 **7,837 字符**，触发了二次落盘，甚至出现了 **`L2: L1:` 双重行号**：

```text
[.harness_state/offload/tool-df92d2c2...txt] lines 1-154 of 154
L1: [glm_harness/loop_guard.py] lines 1-153 of 153
L2: L1: """Progress-aware dead-loop and oscillation detector for agent steps."""
```

完整事故链由 3 个系统级缺陷共同触发：
1. **阈值与硬编码分页提示自相矛盾**：旧默认 `max_tool_output_chars = 1600`（仅够 ~30 行代码），但指针提示却写死 `start_line=1, end_line=120`。模型遵照提示读取 offload 文件必然再次超限落盘，陷入连绕 13 圈的套娃。
2. **截断盲区诱发事实幻觉**：每次落盘仅保留 `head[:600]` + `tail[-400:]`，导致 `loop_guard.py` 中间的 `L20-L74`（签名函数 + 规则 1）和 `L92-L146`（连续报错检测）模型始终未能看到，被迫补全猜测从而产生幻觉。
3. **动态 UUID 绕过精确哈希防环**：每次套娃都会生成全新随机 UUID 文件名，导致每步 `step_sig` 哈希都不相同，`ProgressLoopGuard` 误判为“首次新只读探索”，`_stall_streak` 步步清零。

---

## 3. 方案权衡与 4 组 x 3 场景消融实验

提出两种不同维度的改法，并在 `HarnessConfig` 中做成可独立开关的消融项进行定量对比：
- **改法 1（容量调优）**：将 Live 默认 `max_tool_output_chars` 调至 `8000` 并暴露 `--max-tool-output-chars`，使常规 150~200 行源码单步完整通过，大日志仍触发落盘。
- **改法 2（机制不变量加固）**：
  1. 按文本实际平均行宽与 `read_file` 行号开销（`+8` 字符/行）动态计算安全建议分页行数（留 70% 余量，钳制在 `[3, 120]` 行）；
  2. 在 `harness.py` 中用 `is_relative_to(offload_dir)` 识别已在读取 offload 目录的 `read_file`，在 `context.py` 禁止二次落盘，改为**原地硬截断在阈值内并指回同一原路径**（磁盘 0 套娃、上下文不爆、不生成新 UUID 绕过防环器）。

在 3 类代表性压力场景下进行 4 组消融实测（[offload_ablation.json](../benchmarks/results/offload_ablation.json)）：

| 压力场景 | 0. Baseline (`1600`, 固定120行) | 1. 仅改法 1 (`8000`, 固定120行) | 2. 仅改法 2 (`1600`, 动态+禁套娃) | 3. 改法 1+2 组合 (`8000`, 动态+禁套娃) |
| :--- | :--- | :--- | :--- | :--- |
| **W1. 中等源码精读** (`loop_guard.py`, 6.2KB) | FAIL (15步 / 42,866 tok / 14套娃) | **PASS (2步 / 2,202 tok / 0套娃)** | PASS (8步 / 12,836 tok / 0套娃) | **PASS (2步 / 2,202 tok / 0套娃)** |
| **W2. 34KB 大日志排查** (450行, 线索在 L310) | FAIL (15步 / 47,772 tok / 14套娃) | **FAIL (15步 / 47,757 tok / 14套娃)** | FAIL (15步 / 0套娃, 每页13行翻不到) | **PASS (7步 / 34,258 tok / 0套娃)** |
| **W3. 44KB 宽行日志 + 固执模型** | FAIL (12步 / 11套娃 / LoopGuard=0) | FAIL (12步 / 11套娃 / LoopGuard=0) | **PASS (5步 / 3,574 tok / LoopGuard=1)** | **PASS (5步 / 7,143 tok / LoopGuard=1)** |
| **总通过率** | **0/3 (0%)** | **1/3 (33.3%)** | **2/3 (66.7%)** | **3/3 (100.0%)** |

**消融结论**：仅改法 1 治标不治本（大日志与宽行场景照样套娃）；仅改法 2 治本但紧阈值导致常规源码分页碎片化；**改法 1 + 改法 2 组合达到帕累托最优**。

---

## 4. 真实 `GLM-5` 复测验收与工程收获

新增回归单测 `test_12_no_recursive_offload_and_dynamic_chunk_hint` 并验证 20 题原基准零回归后，重跑完全相同的真实 `GLM-5` 命令：

| 指标 | 修复前 | 修复后 | 变化 |
| :--- | :---: | :---: | :--- |
| 执行步数 (Steps) | 14 | **3** | **-78.6%** |
| Prompt Tokens | 39,615 | **4,562** | **-88.5%** |
| 端到端耗时 | 41.2s | **14.8s** | **2.79x 提速 (-64.1%)** |
| Stage-1 套娃卸载 / Stage-2 压缩 | 13 / 2 | **0 / 0** | 消除套娃，保持前缀单调追加 |
| 准确度与幻觉 | 漏目录、错行号、编造文件哈希 | 9 文件全列、行号 100% 精准、0 幻觉 | 彻底消除截断盲区幻觉 |

### 核心工程收获
1. **Prompt 提示必须与运行时配置自洽**：阈值可配置而建议行数写死，必然在边界组合下产生矛盾。
2. **上下文变换操作必须满足幂等性**：`offload(offload(x))` 不应继续产生状态膨胀与新路径。
3. **离线 Mock 无法替代真实 Trace 复盘**：离线脚本天生带“上帝视角”，只有把真实在线 Badcase 沉淀成新的回归单测和消融脚本，才构成完整工程闭环。
4. **不要草率把所有错误归咎于模型幻觉**：排查原始 Trace 往往能发现是底座上下文截断喂给了模型残缺信息。
