# GLM-Harness: 轻量级高鲁棒大模型 Agent 执行引擎

面向 **智谱 GLM-5** 及 OpenAI 兼容推理接口（如 vLLM 部署的 `GLM-4-9B`）打造的轻量级自主代码与通用智能体运行时底座（Agent Harness）。项目围绕生产级 Agent 最核心的 **ReAct 主循环调度、工具沙箱容错、双阶段 Context 压缩、AST 代码骨架导航、冲突感知 Memory 与防“假推进”死循环** 六大系统问题构建，支持全离线确定性故障注入评测与真实在线 `GLM-5` 端到端实测对照。

## 目录

- [1. 核心架构与数据流](#1-核心架构与数据流)
- [2. 模块说明](#2-模块说明)
- [3. 快速上手与验证命令](#3-快速上手与验证命令)
- [4. 离线 20 用例确定性基准实测结果](#4-离线-20-用例确定性基准实测结果)
- [5. 真实在线 GLM-5 实测调优与 A/B 对比战报](#5-真实在线-glm-5-实测调优与-ab-对比战报)
- [6. 实验过程、工程收获与核心设计复盘 (`notes/`)](#6-实验过程工程收获与核心设计复盘-notes)

---

## 1. 核心架构与数据流

![GLM-Harness Architecture](docs/glm_harness_dataflow.png)

> 交互式离线可视化文档（克隆仓库后直接用浏览器双击打开，零外部依赖）：
> - 架构数据流交互推演器：[docs/glm_harness_explorer.html](docs/glm_harness_explorer.html)
> - 真实 `GLM-5` 递归卸载排障交互复盘页：[docs/recursive_offload_postmortem.html](docs/recursive_offload_postmortem.html)

---

## 2. 模块说明

| 文件路径 | 核心职责 |
| :--- | :--- |
| [glm_harness/config.py](glm_harness/config.py) | `HarnessConfig` 运行时、供应商、Token 预算、Stage-1 阈值、重试与安全护栏消融开关配置 |
| [glm_harness/tools.py](glm_harness/tools.py) | `@tool` 装饰器、Pydantic v2 `extra="forbid"` 严格 Schema 校验、7 个沙箱内建工具（`read_file` / `write_file` / `edit_file` / `list_dir` / `search_text` / `run_shell` / AST 代码大纲 `get_py_outline`）及三级异常体系 |
| [glm_harness/executor.py](glm_harness/executor.py) | `ToolExecutor` 三级分流执行器：瞬态超时指数退避静默重试、Schema 报错结构化回填自愈、高危操作零重试拦截挂起 |
| [glm_harness/loop_guard.py](glm_harness/loop_guard.py) | `ProgressLoopGuard`：基于规范化 JSON + SHA-256 签名识别连续重复、`ABAB` 乒乓振荡及 `>=4` 步零推进空转，先 `INTERVENE` 干预重规划、再 `ABORT` 安全熔断 |
| [glm_harness/context.py](glm_harness/context.py) | `ContextManager`：Stage-1 大输出落盘（含行宽自适应安全分页提示与禁止 offload 二次套娃原地硬截断）+ Stage-2 原子 `[assistant, tool...]` 块滑动摘要 |
| [glm_harness/memory.py](glm_harness/memory.py) | `LongTermMemory`：支持同 `slot_key` 软覆盖消解冲突（`superseded_by`）与 30 天半衰期指数时间衰减排序 |
| [glm_harness/providers.py](glm_harness/providers.py) | `OpenAICompatibleProvider`（兼容智谱 `GLM-5` 与 vLLM，内置 `<tool_call>` XML 文本兜底解析）及离线确定性 `ScriptedScenarioProvider` |
| [glm_harness/harness.py](glm_harness/harness.py) | `AgentHarness` 主循环引擎，支持高危中断剩余 `tool_calls` 协议占位补齐、JSONL Trace 审计与 `--resume` 检查点恢复 |
| [cli.py](cli.py) | 命令行入口：支持离线 `--demo`、真实 `GLM-5` / `vLLM` 运行、`--max-tool-output-chars` 与 `--disable-py-outline` A/B 开关 |
| [tests/test_harness.py](tests/test_harness.py) | 13 项 `unittest` 自动化单测，覆盖沙箱越权、退避重试、Schema 自愈、防递归套娃卸载、AST 大纲、原子压缩、ABAB 防环与断点恢复 |
| [benchmarks/run_eval.py](benchmarks/run_eval.py) | 5 大类共 20 项故障注入对比评测（Naive ReAct Baseline vs Enhanced GLM-Harness） |
| [benchmarks/exp_offload_ablation.py](benchmarks/exp_offload_ablation.py) | 4 组方案 x 3 类场景的 Stage-1 递归卸载消融实验脚本 |
| [benchmarks/exp_ast_outline_ab.py](benchmarks/exp_ast_outline_ab.py) | 真实仓库大源码文件 `get_py_outline` AST 导航 A/B 对比实验脚本 |

---

## 3. 快速上手与验证命令

安装依赖（Python 3.10+）：

```bash
pip install -r requirements.txt
```

### 3.1 离线端到端故障恢复 Demo（零 API 费用）

自动创建含 Bug 的测试仓库与 2.8KB 冗余日志，演示 **Stage-1 落盘读取 + Stage-2 上下文压缩 + 瞬态 503 重试 + Schema 报错自愈 + 冲突记忆消解**：

```bash
python cli.py --demo
```

### 3.2 运行 13 项自动化单元测试

```bash
python -m unittest discover -s tests -v
```

### 3.3 运行离线对照基准与专题消融实验

```bash
# 20 题 Naive Baseline vs GLM-Harness 对比评测
python benchmarks/run_eval.py

# Stage-1 递归卸载 4x3 消融实验
python benchmarks/exp_offload_ablation.py

# AST get_py_outline 大源码 A/B 实验
python benchmarks/exp_ast_outline_ab.py
```

### 3.4 接入真实 `GLM-5` 或 OpenAI 兼容服务端运行

```bash
# Linux / macOS
export ZHIPU_API_KEY="your-api-key"
# Windows PowerShell
# $env:ZHIPU_API_KEY = "your-api-key"

python cli.py \
  --provider zhipu \
  --model glm-5 \
  --base-url "https://open.bigmodel.cn/api/paas/v4" \
  --workspace . \
  --task "列出 glm_harness 目录文件，分析 loop_guard.py 的三类防死循环机制"
```

---

## 4. 离线 20 用例确定性基准实测结果

在单次预算 `token_budget=4500`、步数上限 `max_steps=15` 条件下对 5 类共 20 个真实文件与故障注入任务进行确定性对照测试（使用 `ScriptedScenarioProvider` 控制模型策略变量，底座执行 100% 真实运行，完整数据见 [eval_summary.json](benchmarks/results/eval_summary.json)）：

| 任务类别（每类 4 题） | Naive Baseline 通过率 | GLM-Harness 通过率 | Baseline 平均 Prompt Tokens | Enhanced 平均 Prompt Tokens | 关键收益说明 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| A. 常规代码检索与 Bug 修复 | 4/4 (100.0%) | 4/4 (100.0%) | 1520.2 | 1530.2 | 常规任务开销与基线持平 |
| B. Schema 幻觉与瞬态超时恢复 | 0/4 (0.0%) | **4/4 (100.0%)** | 127.2 | 510.8 | 触发 3 次退避重试 + 2 次 Schema 自愈 |
| C. 25KB+ 长日志与多轮上下文溢出 | 0/4 (0.0%) | **4/4 (100.0%)** | 3885.5 | 13120.5 | 基线全部 `CONTEXT_OVERFLOW`；增强版通过 Stage-1 卸载省 **29,417 tok** + Stage-2 摘要省 **4,758 tok** |
| D. 死循环与 ABAB 振荡陷阱 | 0/4 (0.0%) | **4/4 (100.0%)** | 9690.5 | **2046.2** | Loop Prompt Token 消耗直降 **78.88%** |
| E. 记忆冲突消解与高危操作拦截 | 1/4 (25.0%) | **4/4 (100.0%)** | 295.2 | 569.2 | 过期高相似记忆被覆盖过滤；高危命令挂起并支持断点恢复 |
| **总计（20 项任务）** | **5/20 (25.0%)** | **20/20 (100.0%)** | 3103.8 | 3555.4 | **总通过率 +75.0 个百分点** |

---

## 5. 真实在线 `GLM-5` 实测调优与 A/B 对比战报

### 5.1 线上排障案例：根治「递归卸载套娃（Offload-of-Offload）」与截断盲区幻觉

接入真实 `GLM-5` 执行代码库阅读任务（阅读 153 行 `loop_guard.py`）时，通过 JSONL Trace 定位出离线 Mock 未暴露的系统 Bug：旧版 `1600` 字符阈值与写死的 `end_line=120` 分页提示自相矛盾，引发对 `.harness_state/offload/` 的连续 13 次递归落盘（出现 `L2: L1:` 双重行号），且截断盲区诱发了事实幻觉。

经 4 组方案 x 3 类场景消融实验验证（[offload_ablation.json](benchmarks/results/offload_ablation.json)：Baseline `0/3` -> 仅调阈值 `1/3` -> 仅防套娃 `2/3` -> 组合方案 **`3/3 100%`**），落地「阈值调优 (`8000`) + 行宽自适应安全分页行数 + 禁止对 offload 路径二次落盘原地硬截断」组合修复后，重跑同一真实 `GLM-5` 任务实测对比如下：

| 真实 `GLM-5` 观测指标 | 修复前 | 修复后 | 实测收益 |
| :--- | :---: | :---: | :--- |
| 执行步数 (Steps) | `14 步` | **`3 步`** | **-78.6%** |
| Prompt Tokens | `39,615` | **`4,562`** | **-88.5%** |
| 端到端真实耗时 | `41.2 秒` | **`14.8 秒`** | **提速 2.79x (-64.1%)** |
| Stage-1 套娃卸载 / Stage-2 压缩 | `13 次` / `2 次` | **`0 次` / `0 次`** | 消除套娃并吃满 Prefix KV Cache |
| 输出准确性 | 漏列目录、猜错行号、编造文件哈希 | 9 个文件与精准行号全对、0 幻觉 | 彻底根除盲区诱发的幻觉 |

### 5.2 真实 `GLM-5` 在线 A/B 对照：AST 代码大纲 (`get_py_outline`)

在 824 行真实源码 [benchmarks/run_eval.py](benchmarks/run_eval.py) 上执行相同任务（列出所有顶层类/函数的精确起止行号并分析 `main()` 输出文件），对比关闭与开启 `get_py_outline` 的真实 `GLM-5` 表现：

| 真实 `GLM-5` A/B 指标 | 无 AST (`--disable-py-outline`) | 开启 AST (`get_py_outline`) | 实测收益 |
| :--- | :---: | :---: | :--- |
| 执行步数 (Steps) | `6 步` | **`3 步`** | **-50.0%** |
| 工具调用总次数 | `15 次`（正则无结束行，被迫补发 10 次切片读） | **`2 次`**（1 次 AST `6.33ms` + 1 次精读） | **-86.7%** |
| Prompt Tokens | `21,807` | **`4,644`** | **-78.7%** |
| 总 Tokens | `23,889` | **`5,796`** | **-75.7%** |
| 端到端真实耗时 | `29.5 秒` | **`17.4 秒`** | **提速 1.70x (-41.0%)** |
| Stage-1 落盘 / Stage-2 压缩 | `4 次` / `2 次` | **`0 次` / `0 次`** | 零无效落盘与压缩 |

### 5.3 其他真实 `GLM-5` 端到端实测验证

- **30KB 生产日志定位**：第 1 步触发新版 Stage-1 落盘（单次立省 `3,577` Tokens，0 套娃），第 2 步依据新提示切 `search_text` `1.34 ms` 命中第 321 行错误码，总计 5 步 / `13.7s` / `6,987` Prompt Tokens 完成。
- **高危命令挂起与跨进程 `--resume` 恢复**：执行 `rm -rf` 指令在第 1 步精准挂起 `PAUSED_FOR_APPROVAL` 并闭合 `tool_call_id` 落盘检查点，人工介入后通过 `--session-id ... --resume` 零 400 报错续跑至 `COMPLETED`。

---

## 6. 实验过程、工程收获与核心设计复盘 (`notes/`)

为了沉淀完整研发思考、排障取证与消融对比过程，本项目在 `notes/` 与 `docs/` 目录下单独维护了工程复盘专栏：

| 文档 / 交互工具 | 核心内容 |
| :--- | :--- |
| [notes/01_glm5_recursive_offload_postmortem.md](notes/01_glm5_recursive_offload_postmortem.md) | 真实 `GLM-5` 线上「递归卸载套娃 Bug」排障全过程、4x3 消融论证与工程收获总结 |
| [notes/02_ast_outline_and_agent_design_faq.md](notes/02_ast_outline_and_agent_design_faq.md) | AST 代码大纲在线 A/B 对比、真实 Trace 观察、Session/Memory/RAG 边界与 6 大核心设计 Q&A |
| [docs/glm_harness_explorer.html](docs/glm_harness_explorer.html) | 零外部依赖离线交互式架构图推演器（5 大故障场景逐步动画 + 节点源码行号详解） |
| [docs/recursive_offload_postmortem.html](docs/recursive_offload_postmortem.html) | 递归卸载套娃事故交互式复盘页（真实 `L2: L1:` 样本 + 代码截断盲区 X 光透视图） |
