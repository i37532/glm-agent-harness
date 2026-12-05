# 实验复盘 02：AST 代码大纲在线 A/B 实测与 Agent 引擎核心设计 Q&A

> 交互式架构推演器：[../docs/glm_harness_explorer.html](../docs/glm_harness_explorer.html)  
> 离线大源码 A/B 实验数据：[../benchmarks/results/ast_outline_ab.json](../benchmarks/results/ast_outline_ab.json)

---

## 1. AST 代码大纲 (`get_py_outline`) 设计动机与 A/B 实测

### 1.1 为什么已有 `search_text` 正则，仍需新增 AST 大纲工具？
- `search_text` 将源码视为**一维平铺字符串行**：
  - 无法感知缩进与语法块作用域，拿不到函数/类的精确结束行号（`end_lineno`）；
  - 对跨多行参数签名会截断，且易误匹配注释、多行字符串或嵌套局部函数。
- `get_py_outline` 基于 Python 标准库 `ast.parse()`（纯静态语法树分析，**不执行任何目标代码**），直接提取顶层类、类内方法、同步/异步函数、完整参数名及精确起止行号（`lineno` ~ `end_lineno`），在 824 行文件上耗时仅 `6.33 ms`。

### 1.2 离线控制变量 A/B 结果（3 个真实仓库大文件）
对比无 AST（150 行线性 `read_file` 扫描）与开启 `get_py_outline` + 目标切片精读：
- `glm_harness/tools.py`（433 行，定位 `_resolve_sandbox_path`）：Prompt Tokens `5,780 -> 1,389`（**-76.0%**）
- `glm_harness/harness.py`（480 行，定位 `AgentHarness.run`）：Prompt Tokens `5,688 -> 2,412`（**-57.6%**）
- `benchmarks/run_eval.py`（824 行，定位末尾 `main()`）：Steps `7 -> 3`，Prompt Tokens `23,219 -> 2,287`（**-90.2%**），Stage-1 卸载 `3 -> 0`，Stage-2 压缩 `1 -> 0`

### 1.3 真实在线 `GLM-5` 严格 A/B 实测（824 行 `benchmarks/run_eval.py`）
任务：*“列出 `benchmarks/run_eval.py` 所有顶层类和函数的精确起止行号，并读取 `main()` 说明最终写出的两个结果文件。”*

| 观测指标 | 对照组 A（`--disable-py-outline`） | 实验组 B（开启 `get_py_outline`） | 实测收益 |
| :--- | :---: | :---: | :--- |
| 执行步数 (Steps) | 6 | **3** | **-50.0%** |
| 工具调用总次数 | 15（14 次 `read_file` + 1 次 `search_text`） | **2**（1 次 `get_py_outline` + 1 次 `read_file`） | **-86.7%** |
| Prompt Tokens | 21,807 | **4,644** | **-78.7%** |
| Total Tokens | 23,889 | **5,796** | **-75.7%** |
| 端到端耗时 | 29.5s | **17.4s** | **1.70x 提速 (-41.0%)** |
| Stage-1 落盘 / Stage-2 压缩 | 4 / 2 | **0 / 0** | 零无效落盘，吃满前缀 KV Cache |

**真实行为亮点**：无 AST 时真实 `GLM-5` 临场改用 `search_text` 正则找出了 12 个起始行，但因为拿不到 `end_lineno`，被迫在 2 轮里补发 **10 次并发 `read_file` 切片**人肉查结尾；开启 AST 后 1 步拿到完整坐标，第 2 步直读 `L737-L820`，精准收敛。

---

## 2. 其他真实 `GLM-5` 实战观察与收获

1. **ReAct 自我修正与防环零误杀实证（`stats.py` 真实修 Bug 任务）**：
   - 修复业务公式后，子进程调用宿主机旧版 Python 触发 `TypeError: 'type' object is not subscriptable`（`list[float]`），且文件含 UTF-8 BOM。
   - `GLM-5` 自主经历了“误诊 BOM 重写 -> 再次测试证伪 -> 切换假设改 `typing.List` -> 测试通过”的完整 ReAct 闭环；期间连续交替执行 `run_shell -> write_file(方案1) -> run_shell -> write_file(方案2) -> run_shell`，`ProgressLoopGuard` 精准识别两次写入哈希不同且写成功清零空转计数，实现 **0 误杀**。
2. **30KB 生产日志与高危审批恢复**：
   - 30KB 日志任务中，第 1 步触发新版 Stage-1 落盘（单次立省 `3,577` Tokens，0 套娃），模型随即按提示切 `search_text` `1.34 ms` 命中第 321 行错误码。
   - 高危 `rm -rf` 指令在第 1 步精准挂起 `PAUSED_FOR_APPROVAL`，`--resume` 跨进程恢复零 400 报错完成新指令。

---

## 3. 核心架构设计 Q&A（工程取舍与深挖复盘）

### Q1：为什么并发工具调用中途触发 `PAUSED_FOR_APPROVAL` 或 `INTERVENE` 时，必须补齐剩余 `role: "tool"` 占位？
- 模型返回并发调用 `[call_1, call_2, call_3]` 时，`harness.py` 已立即将包含 3 个 `tool_call_id` 的 `assistant` 消息写入 `state.messages`。
- 若 `call_2` 触发高危拦截直接 `break`，缺失 `call_3` 的 `role: "tool"` 回复会导致下次 `--resume` 调用 GLM-5 / OpenAI API 直接报 **`HTTP 400 Bad Request: orphan tool_call_id`**。
- 因此执行前 `INTERVENE` 补全量 `resp.tool_calls` 警告占位，执行中途拦截精准只补切片 `resp.tool_calls[idx + 1 :]`（因为第 `idx` 个已在上方写入报错回复，从 `idx` 补会造成 ID 重复），确保检查点永远协议闭合。

### Q2：为什么 Pydantic 校验必须开启 `ConfigDict(extra="forbid")`？
- Pydantic v2 默认 `extra="ignore"` 会静默丢弃模型幻觉出来的多余参数（例如把 `start_line` 错写成 `line_start` 时静默退回默认第 1 行），引发难以察觉的**静默语义漂移**。开启 `extra="forbid"` 后立即抛出校验错并回填紧凑签名 `compact_schema_hint()`，引导模型下轮自愈。

### Q3：沙箱路径校验为什么用 `Path.resolve().is_relative_to()` 而不是 `startswith()` 或检查 `".."`？
- 只查 `".."` 会被绝对路径（`root / "/etc/passwd"` 直接丢弃 `root`）和符号链接绕过；
- `str(candidate).startswith(str(root))` 存在**前缀碰撞漏洞**（`D:\work\proj_secret` 以 `D:\work\proj` 开头会被误放行）；
- `resolve().is_relative_to()` 先解析物理规范路径，再按目录分量逐段比对，且仅对 `read_file` 开放 `offload_dir` 只读白名单，写工具禁止修改框架状态目录。

### Q4：双阶段上下文压缩如何与底层推理引擎的 Prefix KV Cache 协同？
- Stage-1（入队前）负责单步空间维度止血，Stage-2（发包前）负责多轮时间维度总控且永远锁定 `prefix`（`system + 首条 user`）不动、按 `[assistant, tool...]` 原子块折叠并跨轮继承 `[offload]` 指针。
- 未超 `token_budget` 时保持消息单调追加以吃满底层 Prefix KV Cache；触发 Stage-2 折叠时 `prefix` 字节级不变保住头部缓存，而新摘要之后需重算 KV，因此采用高水位批量压缩而非每步压缩。

### Q5：Session、Memory 与 RAG 的架构边界是什么？为什么本项目没有强行接入传统向量库 RAG？

| 概念 | 生命周期 | 存放内容 | 本项目实现与边界 |
| :--- | :--- | :--- | :--- |
| **Session** | 单次任务级 | 当前 `messages`、工具输出、Stage-2 摘要、挂起断点 | `harness.py` + `context.py` |
| **Memory** | 跨会话持久化 | 提炼后的项目规范与用户偏好 | `memory.py`（`slot_key` 软覆盖 + 30 天半衰期指数衰减） |
| **RAG** | 独立外部知识库 | 海量文档、Wiki、超大规模代码切片 | 中小代码库变动快且需精确符号/错误码定位，采用 **Agentic Search**（`get_py_outline` + `search_text` + `read_file`）避免索引过期与切片碎裂；面向海量文档或百万行仓语义检索时应引入混合检索 + Rerank 作为互补 Tool |

### Q6：当前系统的已知边界与生产演进方向
1. **多语言 AST**：当前基于 Python 标准库 `ast`（要求语法合法）；多语言生产环境可切换 **Tree-sitter**，同时获得多语言支持与语法错误容错解析能力。
2. **安全隔离下沉**：正则黑名单仅挡常见误操作；执行不可信代码需下沉至 Docker / gVisor / Firecracker microVM + 非 root 只读隔离。
3. **重试幂等性与抖动**：指数退避可补充 Random Jitter 防多 Agent 惊群，并按工具 `idempotent` 元数据限制非幂等写操作自动重试。
4. **运行环境对齐**：`run_shell` 子进程可优先注入当前虚拟环境 `Path(sys.executable).parent` 到 `PATH` 头部，避免宿主机旧 Python 错位。
