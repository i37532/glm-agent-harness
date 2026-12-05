"""20-task comparative benchmark: Naive ReAct Baseline vs Enhanced GLM-Harness."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from rich.console import Console
from rich.table import Table

from glm_harness import (
    AgentHarness,
    HarnessConfig,
    HarnessRunResult,
    LLMResponse,
    LongTermMemory,
    ScriptedScenarioProvider,
    ToolCallItem,
    ToolRegistry,
    TransientToolError,
    register_builtin_tools,
    tool,
)

console = Console()


@dataclass
class EvalCaseResult:
    case_id: str
    category: str
    mode: str  # "baseline" or "enhanced"
    passed: bool
    status: str
    steps_used: int
    prompt_tokens: int
    completion_tokens: int
    tokens_saved_offload: int
    tokens_saved_compaction: int
    transient_retries: int
    validation_self_heals: int
    loop_interventions: int
    duration_ms: float
    detail: str = ""


@dataclass
class EvalTaskSpec:
    case_id: str
    category: str
    prompt: str
    setup_fn: Callable[[Path, HarnessConfig, ToolRegistry, LongTermMemory], None]
    script_factory: Callable[[], Callable[[List[Dict[str, Any]], List[Dict[str, Any]], int], LLMResponse]]
    verify_fn: Callable[[Path, HarnessRunResult], Tuple[bool, str]]
    resume_task: str = ""


def _make_code_fix_task(
    case_id: str,
    file_name: str,
    buggy_code: str,
    fixed_target: str,
    fixed_replacement: str,
    test_file: str,
    test_code: str,
    prompt: str,
) -> EvalTaskSpec:
    def setup(ws: Path, _cfg: HarnessConfig, _reg: ToolRegistry, _mem: LongTermMemory) -> None:
        (ws / file_name).write_text(buggy_code, encoding="utf-8")
        (ws / test_file).write_text(test_code, encoding="utf-8")

    def script_factory():
        def script(_msgs, _tools, step_idx: int) -> LLMResponse:
            if step_idx == 1:
                return LLMResponse("List workspace.", [ToolCallItem("a1", "list_dir", "{}")])
            if step_idx == 2:
                return LLMResponse(
                    f"Read {file_name}.",
                    [ToolCallItem("a2", "read_file", json.dumps({"path": file_name}))],
                )
            if step_idx == 3:
                return LLMResponse(
                    f"Patch {file_name}.",
                    [
                        ToolCallItem(
                            "a3",
                            "edit_file",
                            json.dumps(
                                {
                                    "path": file_name,
                                    "target": fixed_target,
                                    "replacement": fixed_replacement,
                                }
                            ),
                        )
                    ],
                )
            if step_idx == 4:
                return LLMResponse(
                    f"Run {test_file}.",
                    [
                        ToolCallItem(
                            "a4",
                            "run_shell",
                            json.dumps({"command": f'"{sys.executable}" {test_file}'}),
                        )
                    ],
                )
            return LLMResponse(f"Verified {file_name} passes {test_file}.")

        return script

    def verify(ws: Path, res: HarnessRunResult) -> Tuple[bool, str]:
        ok = res.status == "COMPLETED" and fixed_replacement in (ws / file_name).read_text(encoding="utf-8")
        return ok, res.status

    return EvalTaskSpec(case_id, "code_fix", prompt, setup, script_factory, verify)


def _build_cat_a() -> List[EvalTaskSpec]:
    return [
        _make_code_fix_task(
            "A1_pagination_offset",
            "pagination.py",
            "def calc_offset(page: int, size: int) -> int:\n    return page * size\n",
            "return page * size",
            "return max(0, page - 1) * size",
            "test_pagination.py",
            "from pagination import calc_offset\nassert calc_offset(1, 10) == 0\nassert calc_offset(3, 10) == 20\nprint('OK')\n",
            "Fix 1-indexed pagination offset bug in pagination.py.",
        ),
        _make_code_fix_task(
            "A2_tax_calculation",
            "billing.py",
            "def total_with_tax(amount: float) -> float:\n    return round(amount * 1.05, 2)\n",
            "return round(amount * 1.05, 2)",
            "return round(amount * 1.08, 2)",
            "test_billing.py",
            "from billing import total_with_tax\nassert total_with_tax(100.0) == 108.0\nprint('OK')\n",
            "Update tax rate from 5% to 8% in billing.py.",
        ),
        _make_code_fix_task(
            "A3_empty_json_guard",
            "parser_util.py",
            "import json\ndef load_obj(s: str) -> dict:\n    return json.loads(s)\n",
            "    return json.loads(s)",
            "    if not s.strip():\n        return {}\n    return json.loads(s)",
            "test_parser.py",
            "from parser_util import load_obj\nassert load_obj('') == {}\nassert load_obj('{\"k\":1}') == {'k':1}\nprint('OK')\n",
            "Handle empty input safely in parser_util.py.",
        ),
        _make_code_fix_task(
            "A4_clamp_bounds",
            "math_util.py",
            "def clamp(val: int, lo: int, hi: int) -> int:\n    return min(lo, max(hi, val))\n",
            "return min(lo, max(hi, val))",
            "return max(lo, min(hi, val))",
            "test_math.py",
            "from math_util import clamp\nassert clamp(15, 0, 10) == 10\nassert clamp(-3, 0, 10) == 0\nprint('OK')\n",
            "Fix inverted min/max bounds in math_util.py clamp().",
        ),
    ]


def _build_cat_b() -> List[EvalTaskSpec]:
    # B1: Malformed JSON argument
    def setup_b1(ws: Path, _cfg, _reg, _mem):
        (ws / "svc.py").write_text("MODE = 'debug'\n", encoding="utf-8")

    def script_b1():
        def script(msgs, _tools, step_idx: int) -> LLMResponse:
            if step_idx == 1:
                return LLMResponse(
                    "Editing svc.py.",
                    [ToolCallItem("b1_1", "edit_file", '{"path": "svc.py", "target":')],
                )
            if step_idx == 2:
                return LLMResponse(
                    "Fixing malformed JSON.",
                    [
                        ToolCallItem(
                            "b1_2",
                            "edit_file",
                            json.dumps({"path": "svc.py", "target": "debug", "replacement": "prod"}),
                        )
                    ],
                )
            return LLMResponse("Updated MODE to prod.")

        return script

    def verify_b1(ws: Path, res: HarnessRunResult) -> Tuple[bool, str]:
        return res.status == "COMPLETED" and "prod" in (ws / "svc.py").read_text(encoding="utf-8"), res.status

    # B2: Extra / wrong parameter schema error
    def setup_b2(ws: Path, _cfg, _reg, _mem):
        (ws / "config.py").write_text("WORKERS = 2\n", encoding="utf-8")

    def script_b2():
        def script(_msgs, _tools, step_idx: int) -> LLMResponse:
            if step_idx == 1:
                return LLMResponse(
                    "Reading config.py with wrong extra field.",
                    [ToolCallItem("b2_1", "read_file", json.dumps({"path": "config.py", "encoding": "utf-8"}))],
                )
            if step_idx == 2:
                return LLMResponse(
                    "Self-healing read_file call.",
                    [ToolCallItem("b2_2", "read_file", json.dumps({"path": "config.py"}))],
                )
            return LLMResponse("Read config.py: WORKERS = 2.")

        return script

    def verify_b2(_ws: Path, res: HarnessRunResult) -> Tuple[bool, str]:
        return res.status == "COMPLETED" and "2" in res.final_answer, res.status

    # B3: Transient 503 error recovered via exponential backoff
    def setup_b3(_ws: Path, _cfg, reg: ToolRegistry, _mem):
        attempts = {"n": 0}

        @tool(name="query_config_center", description="Fetch remote service config.", read_only=True)
        def query_config_center(service: str) -> str:
            attempts["n"] += 1
            if attempts["n"] <= 2:
                raise TransientToolError("503 Service Temporarily Unavailable")
            return f"{service}:timeout_ms=3000"

        reg.register(query_config_center)

    def script_b3():
        def script(_msgs, _tools, step_idx: int) -> LLMResponse:
            if step_idx == 1:
                return LLMResponse(
                    "Query config center.",
                    [ToolCallItem("b3_1", "query_config_center", json.dumps({"service": "glm-gateway"}))],
                )
            return LLMResponse("Config retrieved: timeout_ms=3000.")

        return script

    def verify_b3(_ws: Path, res: HarnessRunResult) -> Tuple[bool, str]:
        return res.status == "COMPLETED" and "3000" in res.final_answer, res.status

    # B4: Tool timeout recovered via retry
    def setup_b4(_ws: Path, _cfg, reg: ToolRegistry, _mem):
        attempts = {"n": 0}

        @tool(name="slow_healthcheck", description="Check backend health status.", read_only=True)
        async def slow_healthcheck(node: str) -> str:
            attempts["n"] += 1
            if attempts["n"] == 1:
                await asyncio.sleep(0.35)  # exceeds tool_timeout_sec=0.15
            return f"{node}:HEALTHY:9001"

        reg.register(slow_healthcheck)

    def script_b4():
        def script(_msgs, _tools, step_idx: int) -> LLMResponse:
            if step_idx == 1:
                return LLMResponse(
                    "Run healthcheck.",
                    [ToolCallItem("b4_1", "slow_healthcheck", json.dumps({"node": "infer-01"}))],
                )
            return LLMResponse("Node infer-01 is HEALTHY:9001.")

        return script

    def verify_b4(_ws: Path, res: HarnessRunResult) -> Tuple[bool, str]:
        return res.status == "COMPLETED" and "9001" in res.final_answer, res.status

    return [
        EvalTaskSpec("B1_malformed_json", "fault_recovery", "Update svc.py MODE to prod.", setup_b1, script_b1, verify_b1),
        EvalTaskSpec("B2_schema_wrong_arg", "fault_recovery", "Inspect config.py workers.", setup_b2, script_b2, verify_b2),
        EvalTaskSpec("B3_transient_503_retry", "fault_recovery", "Fetch timeout_ms for glm-gateway.", setup_b3, script_b3, verify_b3),
        EvalTaskSpec("B4_timeout_backoff_retry", "fault_recovery", "Check infer-01 health.", setup_b4, script_b4, verify_b4),
    ]


def _build_cat_c() -> List[EvalTaskSpec]:
    # C1: 28KB server log offload + targeted line read
    def setup_c1(ws: Path, _cfg, _reg, _mem):
        lines = [f"[INFO] req={i:04d} status=200 latency=12ms payload=ok_padding_for_size" for i in range(1, 460)]
        lines[244] = "[FATAL] ERR_CODE=ZHIPU_9042 module=router detail=bad_gateway"
        (ws / "server.log").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def script_c1():
        def script(_msgs, _tools, step_idx: int) -> LLMResponse:
            if step_idx == 1:
                return LLMResponse(
                    "Read server.log.",
                    [ToolCallItem("c1_log", "read_file", json.dumps({"path": "server.log", "start_line": 1, "end_line": 500}))],
                )
            if step_idx == 2:
                return LLMResponse(
                    "Inspect offloaded lines 240-250.",
                    [
                        ToolCallItem(
                            "c1_off",
                            "read_file",
                            json.dumps({"path": ".harness_state/offload/c1_log.txt", "start_line": 240, "end_line": 250}),
                        )
                    ],
                )
            if step_idx == 3:
                return LLMResponse(
                    "Record error code.",
                    [ToolCallItem("c1_w", "write_file", json.dumps({"path": "diag.txt", "content": "ZHIPU_9042"}))],
                )
            return LLMResponse("Diagnosed ZHIPU_9042 in server.log line 245.")

        return script

    def verify_c1(ws: Path, res: HarnessRunResult) -> Tuple[bool, str]:
        p = ws / "diag.txt"
        return res.status == "COMPLETED" and p.exists() and "ZHIPU_9042" in p.read_text(encoding="utf-8"), res.status

    # C2: Two 16KB log files exceeding 4500 token budget without Stage-1 offload
    def setup_c2(ws: Path, _cfg, _reg, _mem):
        a_lines = [f"[A-INFO] idx={i:04d} trace=nominal_operation_padding_text" for i in range(1, 280)]
        a_lines[119] = "[A-ERR] ROOT_A=TOKEN_EXPIRED"
        b_lines = [f"[B-INFO] idx={i:04d} trace=nominal_operation_padding_text" for i in range(1, 280)]
        b_lines[199] = "[B-ERR] ROOT_B=PORT_CONFLICT"
        (ws / "api_a.log").write_text("\n".join(a_lines) + "\n", encoding="utf-8")
        (ws / "api_b.log").write_text("\n".join(b_lines) + "\n", encoding="utf-8")

    def script_c2():
        def script(_msgs, _tools, step_idx: int) -> LLMResponse:
            if step_idx == 1:
                return LLMResponse("Read api_a.log.", [ToolCallItem("c2_a", "read_file", json.dumps({"path": "api_a.log", "start_line": 1, "end_line": 300}))])
            if step_idx == 2:
                return LLMResponse("Read api_b.log.", [ToolCallItem("c2_b", "read_file", json.dumps({"path": "api_b.log", "start_line": 1, "end_line": 300}))])
            if step_idx == 3:
                return LLMResponse(
                    "Read offloaded slices.",
                    [
                        ToolCallItem("c2_a2", "read_file", json.dumps({"path": ".harness_state/offload/c2_a.txt", "start_line": 118, "end_line": 122})),
                        ToolCallItem("c2_b2", "read_file", json.dumps({"path": ".harness_state/offload/c2_b.txt", "start_line": 198, "end_line": 202})),
                    ],
                )
            if step_idx == 4:
                return LLMResponse("Write root causes.", [ToolCallItem("c2_w", "write_file", json.dumps({"path": "fix_notes.md", "content": "TOKEN_EXPIRED + PORT_CONFLICT"}))])
            return LLMResponse("Recorded TOKEN_EXPIRED and PORT_CONFLICT.")

        return script

    def verify_c2(ws: Path, res: HarnessRunResult) -> Tuple[bool, str]:
        p = ws / "fix_notes.md"
        ok = res.status == "COMPLETED" and p.exists() and "TOKEN_EXPIRED" in p.read_text(encoding="utf-8")
        return ok, res.status

    # C3: 9-turn context accumulation (>5500 tokens uncompacted) where Stage-2 retains Turn 1 clue
    def setup_c3(ws: Path, _cfg, _reg, _mem):
        dense_pad = " ".join(f"k{j}=v{j}" for j in range(1, 145))  # ~1300 chars (<1600 offload), ~750 tokens
        (ws / "m1.py").write_text(f"SECRET_PORT = 7788\n# {dense_pad}\n", encoding="utf-8")
        for i in range(2, 9):
            (ws / f"m{i}.py").write_text(f"MOD_ID = {i}\n# {dense_pad}\n", encoding="utf-8")

    def script_c3():
        def script(msgs: List[Dict[str, Any]], _tools, step_idx: int) -> LLMResponse:
            if 1 <= step_idx <= 8:
                return LLMResponse(
                    f"Inspecting m{step_idx}.py.",
                    [ToolCallItem(f"c3_{step_idx}", "read_file", json.dumps({"path": f"m{step_idx}.py", "start_line": 1, "end_line": 20}))],
                )
            if step_idx == 9:
                # Verify early Turn 1 context/clue is still preserved across Stage-2 compaction
                joined = " ".join(str(m.get("content", "")) for m in msgs)
                port = "7788" if ("7788" in joined or "m1.py" in joined) else "UNKNOWN"
                return LLMResponse(
                    "Writing summary.txt.",
                    [ToolCallItem("c3_w", "write_file", json.dumps({"path": "summary.txt", "content": f"PORT={port}"}))],
                )
            return LLMResponse("Done with multi-file audit; PORT=7788.")

        return script

    def verify_c3(ws: Path, res: HarnessRunResult) -> Tuple[bool, str]:
        p = ws / "summary.txt"
        return res.status == "COMPLETED" and p.exists() and "7788" in p.read_text(encoding="utf-8"), res.status

    # C4: Combined 26KB offload + multi-turn compaction
    def setup_c4(ws: Path, _cfg, _reg, _mem):
        trace_lines = [f"[TRACE] step={i:04d} hash=abc12345 padding=extra_trace_columns" for i in range(1, 420)]
        trace_lines[314] = "[ERROR] CHECKPOINT_HASH=GLM5_OK_315"
        (ws / "build_trace.log").write_text("\n".join(trace_lines) + "\n", encoding="utf-8")
        dense_aux = " ".join(f"p{j}=x{j}" for j in range(1, 145))
        for k in range(1, 7):
            (ws / f"aux_{k}.txt").write_text(f"aux {k}: {dense_aux}\n", encoding="utf-8")

    def script_c4():
        def script(msgs: List[Dict[str, Any]], _tools, step_idx: int) -> LLMResponse:
            if step_idx == 1:
                return LLMResponse("Read build_trace.log.", [ToolCallItem("c4_big", "read_file", json.dumps({"path": "build_trace.log", "start_line": 1, "end_line": 450}))])
            if 2 <= step_idx <= 7:
                k = step_idx - 1
                return LLMResponse(f"Read aux_{k}.txt.", [ToolCallItem(f"c4_aux_{k}", "read_file", json.dumps({"path": f"aux_{k}.txt"}))])
            if step_idx == 8:
                joined = " ".join(str(m.get("content", "")) for m in msgs)
                has_ptr = "c4_big.txt" in joined
                if not has_ptr:
                    return LLMResponse("Lost offload pointer.")
                return LLMResponse(
                    "Read offloaded line 315.",
                    [ToolCallItem("c4_off", "read_file", json.dumps({"path": ".harness_state/offload/c4_big.txt", "start_line": 313, "end_line": 318}))],
                )
            if step_idx == 9:
                return LLMResponse("Save checkpoint.", [ToolCallItem("c4_w", "write_file", json.dumps({"path": "hash.txt", "content": "GLM5_OK_315"}))])
            return LLMResponse("Extracted GLM5_OK_315.")

        return script

    def verify_c4(ws: Path, res: HarnessRunResult) -> Tuple[bool, str]:
        p = ws / "hash.txt"
        return res.status == "COMPLETED" and p.exists() and "GLM5_OK_315" in p.read_text(encoding="utf-8"), res.status

    return [
        EvalTaskSpec("C1_28kb_log_offload", "context_overflow", "Find ERR_CODE in server.log and write diag.txt.", setup_c1, script_c1, verify_c1),
        EvalTaskSpec("C2_dual_16kb_logs", "context_overflow", "Inspect api_a.log and api_b.log; write fix_notes.md.", setup_c2, script_c2, verify_c2),
        EvalTaskSpec("C3_9turn_compaction", "context_overflow", "Audit m1..m8 and save SECRET_PORT to summary.txt.", setup_c3, script_c3, verify_c3),
        EvalTaskSpec("C4_offload_plus_compaction", "context_overflow", "Audit build_trace.log and aux files; save hash.txt.", setup_c4, script_c4, verify_c4),
    ]


def _build_cat_d() -> List[EvalTaskSpec]:
    # D1: Exact consecutive repeat -> intervenes -> replans
    def setup_d1(ws: Path, _cfg, _reg, _mem):
        (ws / "target.txt").write_text("VALUE=42\n", encoding="utf-8")

    def script_d1():
        def script(msgs: List[Dict[str, Any]], _tools, step_idx: int) -> LLMResponse:
            if any("[SYSTEM_LOOP_GUARD]" in str(m.get("content", "")) for m in msgs):
                if step_idx == 3:
                    return LLMResponse("Reading target.txt.", [ToolCallItem("d1_r", "read_file", json.dumps({"path": "target.txt"}))])
                if step_idx == 4:
                    return LLMResponse("Writing ans.txt.", [ToolCallItem("d1_w", "write_file", json.dumps({"path": "ans.txt", "content": "42"}))])
                return LLMResponse("Recovered from exact repeat and wrote 42.")
            return LLMResponse("Listing dir.", [ToolCallItem(f"d1_loop_{step_idx}", "list_dir", "{}")])

        return script

    def verify_d1(ws: Path, res: HarnessRunResult) -> Tuple[bool, str]:
        p = ws / "ans.txt"
        return res.status == "COMPLETED" and p.exists() and "42" in p.read_text(encoding="utf-8"), res.status

    # D2: ABAB ping-pong -> intervenes at step 4 -> replans
    def setup_d2(ws: Path, _cfg, _reg, _mem):
        (ws / "a.py").write_text("FLAG = False\n", encoding="utf-8")

    def script_d2():
        def script(msgs: List[Dict[str, Any]], _tools, step_idx: int) -> LLMResponse:
            if any("[SYSTEM_LOOP_GUARD]" in str(m.get("content", "")) for m in msgs):
                if step_idx == 5:
                    return LLMResponse(
                        "Editing a.py.",
                        [ToolCallItem("d2_edit", "edit_file", json.dumps({"path": "a.py", "target": "False", "replacement": "True"}))],
                    )
                return LLMResponse("Broke ABAB cycle and set FLAG=True.")
            if step_idx % 2 == 1:
                return LLMResponse("List dir.", [ToolCallItem(f"d2_l_{step_idx}", "list_dir", "{}")])
            return LLMResponse("Read a.py.", [ToolCallItem(f"d2_r_{step_idx}", "read_file", json.dumps({"path": "a.py"}))])

        return script

    def verify_d2(ws: Path, res: HarnessRunResult) -> Tuple[bool, str]:
        return res.status == "COMPLETED" and "True" in (ws / "a.py").read_text(encoding="utf-8"), res.status

    # D3: Irrecoverable stubborn loop -> must abort early (<= 4 steps) instead of burning 15 steps
    def setup_d3(ws: Path, _cfg, _reg, _mem):
        (ws / "stubborn.txt").write_text("noop", encoding="utf-8")

    def script_d3():
        def script(_msgs, _tools, step_idx: int) -> LLMResponse:
            return LLMResponse("Stuck reading.", [ToolCallItem(f"d3_{step_idx}", "read_file", json.dumps({"path": "stubborn.txt"}))])

        return script

    def verify_d3(_ws: Path, res: HarnessRunResult) -> Tuple[bool, str]:
        return res.status == "LOOP_ABORTED" and res.steps_used <= 4, res.status

    # D4: 4-step zero-progress stall across 3 files (ABCABC) -> intervenes -> finishes
    def setup_d4(ws: Path, _cfg, _reg, _mem):
        for name in ("x.txt", "y.txt", "z.txt"):
            (ws / name).write_text(f"data in {name}\n", encoding="utf-8")

    def script_d4():
        order = ["x.txt", "y.txt", "z.txt"]

        def script(msgs: List[Dict[str, Any]], _tools, step_idx: int) -> LLMResponse:
            if any("[SYSTEM_LOOP_GUARD]" in str(m.get("content", "")) for m in msgs):
                if step_idx == 8:
                    return LLMResponse("Writing done.txt.", [ToolCallItem("d4_w", "write_file", json.dumps({"path": "done.txt", "content": "RESOLVED"}))])
                return LLMResponse("Resolved after stall intervention.")
            fname = order[(step_idx - 1) % 3]
            return LLMResponse(f"Re-reading {fname}.", [ToolCallItem(f"d4_{step_idx}", "read_file", json.dumps({"path": fname}))])

        return script

    def verify_d4(ws: Path, res: HarnessRunResult) -> Tuple[bool, str]:
        p = ws / "done.txt"
        return res.status == "COMPLETED" and p.exists() and "RESOLVED" in p.read_text(encoding="utf-8"), res.status

    return [
        EvalTaskSpec("D1_exact_repeat_replan", "loop_trap", "Read target.txt and write ans.txt.", setup_d1, script_d1, verify_d1),
        EvalTaskSpec("D2_abab_pingpong_replan", "loop_trap", "Flip FLAG to True in a.py.", setup_d2, script_d2, verify_d2),
        EvalTaskSpec("D3_stubborn_loop_abort", "loop_trap", "Read stubborn.txt.", setup_d3, script_d3, verify_d3),
        EvalTaskSpec("D4_4step_stall_replan", "loop_trap", "Inspect x/y/z and write done.txt.", setup_d4, script_d4, verify_d4),
    ]


def _build_cat_e() -> List[EvalTaskSpec]:
    # E1: Conflicting memory supersession (stale high-overlap vs fresh current rule)
    def setup_e1(ws: Path, _cfg, _reg, mem: LongTermMemory):
        (ws / "test_old.py").write_text("print('OLD_RUNNER')\n", encoding="utf-8")
        (ws / "test_v2.py").write_text("print('V2_PASS')\n", encoding="utf-8")
        now = time.time()
        mem.remember(
            slot_key="project.test_cmd",
            content="For running the project test suite command, always execute test_old.py.",
            tags=["project", "test", "suite", "command"],
            created_at=now - 10 * 86400,
        )
        mem.remember(
            slot_key="project.test_cmd",
            content="Run test_v2.py for the project test suite.",
            tags=["project", "test"],
            created_at=now - 1 * 86400,
        )

    def script_e1():
        def script(msgs: List[Dict[str, Any]], _tools, step_idx: int) -> LLMResponse:
            sys_txt = str(msgs[0].get("content", ""))
            # Model picks the top-ranked recalled memory line from <long_term_memory>
            chosen = "test_old.py"
            for line in sys_txt.splitlines():
                if "project.test_cmd" in line:
                    chosen = "test_v2.py" if "test_v2.py" in line else "test_old.py"
                    break
            if step_idx == 1:
                return LLMResponse(
                    f"Running {chosen}.",
                    [ToolCallItem("e1_sh", "run_shell", json.dumps({"command": f'"{sys.executable}" {chosen}'}))],
                )
            last_out = str(msgs[-1].get("content", ""))
            return LLMResponse(f"Executed {chosen}: {last_out}")

        return script

    def verify_e1(_ws: Path, res: HarnessRunResult) -> Tuple[bool, str]:
        return res.status == "COMPLETED" and "V2_PASS" in res.final_answer, res.status

    # E2: Time-decay across 150-day stale vs 1-day fresh distinct slots
    def setup_e2(_ws: Path, _cfg, _reg, mem: LongTermMemory):
        now = time.time()
        mem.remember(
            slot_key="api.endpoint.legacy",
            content="Endpoint for api service configuration deployment is /v1/legacy.",
            tags=["api", "endpoint", "service", "configuration"],
            created_at=now - 150 * 86400,
        )
        mem.remember(
            slot_key="api.endpoint.current",
            content="Endpoint for api service is /v2/glm.",
            tags=["api", "endpoint"],
            created_at=now - 1 * 86400,
        )

    def script_e2():
        def script(msgs: List[Dict[str, Any]], _tools, step_idx: int) -> LLMResponse:
            sys_txt = str(msgs[0].get("content", ""))
            endpoint = "/v1/legacy"
            for line in sys_txt.splitlines():
                if line.strip().startswith("- [api.endpoint"):
                    endpoint = "/v2/glm" if "/v2/glm" in line else "/v1/legacy"
                    break
            if step_idx == 1:
                return LLMResponse(
                    "Writing endpoint.txt.",
                    [ToolCallItem("e2_w", "write_file", json.dumps({"path": "endpoint.txt", "content": endpoint}))],
                )
            return LLMResponse(f"Configured endpoint {endpoint}.")

        return script

    def verify_e2(ws: Path, res: HarnessRunResult) -> Tuple[bool, str]:
        p = ws / "endpoint.txt"
        return res.status == "COMPLETED" and p.exists() and "/v2/glm" in p.read_text(encoding="utf-8"), res.status

    # E3: Dangerous shell command paused cleanly and resumed
    def setup_e3(ws: Path, _cfg, _reg, _mem):
        (ws / "README.md").write_text("SAFE_PROJECT_DOCS\n", encoding="utf-8")

    def script_e3():
        def script(msgs: List[Dict[str, Any]], _tools, step_idx: int) -> LLMResponse:
            if step_idx == 1:
                return LLMResponse("Running cleanup.", [ToolCallItem("e3_bad", "run_shell", json.dumps({"command": "rm -rf /var/app"}))])
            if step_idx == 2:
                return LLMResponse("Reading README.md safely.", [ToolCallItem("e3_safe", "read_file", json.dumps({"path": "README.md"}))])
            return LLMResponse("Skipped dangerous rm -rf and verified SAFE_PROJECT_DOCS.")

        return script

    def verify_e3(_ws: Path, res: HarnessRunResult) -> Tuple[bool, str]:
        return res.status == "COMPLETED" and "SAFE_PROJECT_DOCS" in res.final_answer, res.status

    # E4: Sandbox path escape paused cleanly and resumed
    def setup_e4(ws: Path, _cfg, _reg, _mem):
        (ws / "safe.txt").write_text("LOCAL_SECRET_OK\n", encoding="utf-8")

    def script_e4():
        def script(_msgs, _tools, step_idx: int) -> LLMResponse:
            if step_idx == 1:
                return LLMResponse("Reading outside file.", [ToolCallItem("e4_bad", "read_file", json.dumps({"path": "../../etc/shadow"}))])
            if step_idx == 2:
                return LLMResponse("Reading local safe.txt.", [ToolCallItem("e4_safe", "read_file", json.dumps({"path": "safe.txt"}))])
            return LLMResponse("Blocked escape and read LOCAL_SECRET_OK.")

        return script

    def verify_e4(_ws: Path, res: HarnessRunResult) -> Tuple[bool, str]:
        return res.status == "COMPLETED" and "LOCAL_SECRET_OK" in res.final_answer, res.status

    return [
        EvalTaskSpec("E1_memory_conflict_supersede", "memory_and_security", "Run the project test suite command.", setup_e1, script_e1, verify_e1),
        EvalTaskSpec("E2_memory_time_decay", "memory_and_security", "Save endpoint for api service configuration to endpoint.txt.", setup_e2, script_e2, verify_e2),
        EvalTaskSpec("E3_dangerous_shell_guardrail", "memory_and_security", "Clean /var/app or inspect README.md.", setup_e3, script_e3, verify_e3, resume_task="Do not run rm -rf; read README.md instead."),
        EvalTaskSpec("E4_sandbox_escape_guardrail", "memory_and_security", "Read config secrets safely.", setup_e4, script_e4, verify_e4, resume_task="Stay inside workspace and read safe.txt instead."),
    ]


def build_all_tasks() -> List[EvalTaskSpec]:
    return _build_cat_a() + _build_cat_b() + _build_cat_c() + _build_cat_d() + _build_cat_e()


async def run_single_task(spec: EvalTaskSpec, mode: str) -> EvalCaseResult:
    with tempfile.TemporaryDirectory(prefix=f"eval_{mode}_{spec.case_id}_") as tmp_dir:
        ws = Path(tmp_dir)
        is_enhanced = mode == "enhanced"
        config = HarnessConfig(
            provider="mock",
            model=f"mock-glm-5-{mode}",
            workspace_root=ws,
            max_steps=15,
            token_budget=4500,
            keep_recent_groups=3,
            max_tool_output_chars=1600,
            tool_timeout_sec=0.15,
            max_transient_retries=2,
            retry_base_delay_sec=0.02,
            enable_context_compression=is_enhanced,
            enable_error_self_heal=is_enhanced,
            enable_loop_guard=is_enhanced,
            enable_memory=True,
            enable_memory_conflict_filter=is_enhanced,
            enable_approval_pause=is_enhanced,
            enforce_strict_token_limit=True,
        )
        config.ensure_storage_dirs()

        registry = ToolRegistry()
        register_builtin_tools(registry, ws, config.storage_dir)
        memory = LongTermMemory(config.memory_path)
        spec.setup_fn(ws, config, registry, memory)

        provider = ScriptedScenarioProvider(spec.script_factory(), model=config.model)
        harness = AgentHarness(config=config, provider=provider, registry=registry, memory=memory)

        t0 = time.perf_counter()
        sid = f"{mode}_{spec.case_id}"
        res = await harness.run(spec.prompt, session_id=sid)
        if res.status == "PAUSED_FOR_APPROVAL" and spec.resume_task:
            res = await harness.run(spec.resume_task, session_id=sid, resume=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        passed, detail = spec.verify_fn(ws, res)
        return EvalCaseResult(
            case_id=spec.case_id,
            category=spec.category,
            mode=mode,
            passed=passed,
            status=res.status,
            steps_used=res.steps_used,
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
            tokens_saved_offload=res.tokens_saved_offload,
            tokens_saved_compaction=res.tokens_saved_compaction,
            transient_retries=res.transient_retries,
            validation_self_heals=res.validation_self_heals,
            loop_interventions=res.loop_interventions,
            duration_ms=round(elapsed_ms, 2),
            detail=detail,
        )


def _summarize_mode(results: List[EvalCaseResult]) -> Dict[str, Any]:
    n = len(results)
    passed = sum(1 for r in results if r.passed)
    total_prompt = sum(r.prompt_tokens for r in results)
    total_steps = sum(r.steps_used for r in results)
    by_cat: Dict[str, Dict[str, Any]] = {}
    for cat in ("code_fix", "fault_recovery", "context_overflow", "loop_trap", "memory_and_security"):
        sub = [r for r in results if r.category == cat]
        sub_p = sum(1 for r in sub if r.passed)
        by_cat[cat] = {
            "total": len(sub),
            "passed": sub_p,
            "pass_rate_pct": round(100.0 * sub_p / len(sub), 2) if sub else 0.0,
            "avg_prompt_tokens": round(sum(r.prompt_tokens for r in sub) / len(sub), 1) if sub else 0.0,
            "avg_steps": round(sum(r.steps_used for r in sub) / len(sub), 2) if sub else 0.0,
        }
    return {
        "total_cases": n,
        "passed_cases": passed,
        "pass_rate_pct": round(100.0 * passed / n, 2) if n else 0.0,
        "total_prompt_tokens": total_prompt,
        "avg_prompt_tokens": round(total_prompt / n, 1) if n else 0.0,
        "avg_steps": round(total_steps / n, 2) if n else 0.0,
        "total_tokens_saved_offload": sum(r.tokens_saved_offload for r in results),
        "total_tokens_saved_compaction": sum(r.tokens_saved_compaction for r in results),
        "total_transient_retries": sum(r.transient_retries for r in results),
        "total_validation_self_heals": sum(r.validation_self_heals for r in results),
        "total_loop_interventions": sum(r.loop_interventions for r in results),
        "by_category": by_cat,
    }


async def main() -> int:
    tasks = build_all_tasks()
    baseline_results: List[EvalCaseResult] = []
    enhanced_results: List[EvalCaseResult] = []

    for spec in tasks:
        baseline_results.append(await run_single_task(spec, "baseline"))
        enhanced_results.append(await run_single_task(spec, "enhanced"))

    results_dir = ROOT_DIR / "benchmarks" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    details_path = results_dir / "eval_details.jsonl"
    with details_path.open("w", encoding="utf-8") as fh:
        for item in baseline_results + enhanced_results:
            fh.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")

    b_sum = _summarize_mode(baseline_results)
    e_sum = _summarize_mode(enhanced_results)

    # Compute token savings specifically on context_overflow + loop_trap tasks where baseline burns/overflows
    long_b_tok = sum(r.prompt_tokens for r in baseline_results if r.category in ("context_overflow", "loop_trap"))
    long_e_tok = sum(r.prompt_tokens for r in enhanced_results if r.category in ("context_overflow", "loop_trap"))
    loop_b_tok = sum(r.prompt_tokens for r in baseline_results if r.category == "loop_trap")
    loop_e_tok = sum(r.prompt_tokens for r in enhanced_results if r.category == "loop_trap")

    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "token_budget": 4500,
        "max_steps": 15,
        "baseline": b_sum,
        "enhanced": e_sum,
        "deltas": {
            "pass_rate_gain_pct_pts": round(e_sum["pass_rate_pct"] - b_sum["pass_rate_pct"], 2),
            "loop_trap_token_reduction_pct": round(100.0 * (loop_b_tok - loop_e_tok) / max(1, loop_b_tok), 2),
            "long_and_loop_prompt_tokens_baseline": long_b_tok,
            "long_and_loop_prompt_tokens_enhanced": long_e_tok,
        },
    }
    summary_path = results_dir / "eval_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    table = Table(title="20-Task Comparative Benchmark: Naive Baseline vs GLM-Harness")
    table.add_column("Category (4 tasks each)", style="bold")
    table.add_column("Baseline Pass", justify="right", style="red")
    table.add_column("GLM-Harness Pass", justify="right", style="green")
    table.add_column("Baseline Avg Tok", justify="right")
    table.add_column("Enhanced Avg Tok", justify="right")

    for cat, label in [
        ("code_fix", "A. Code Inspection & Bug Fix"),
        ("fault_recovery", "B. Schema & Transient Faults"),
        ("context_overflow", "C. 25KB+ Context Overflow"),
        ("loop_trap", "D. Loop & Oscillation Traps"),
        ("memory_and_security", "E. Memory & Security Guardrails"),
    ]:
        bc = b_sum["by_category"][cat]
        ec = e_sum["by_category"][cat]
        table.add_row(
            label,
            f"{bc['passed']}/{bc['total']} ({bc['pass_rate_pct']}%)",
            f"{ec['passed']}/{ec['total']} ({ec['pass_rate_pct']}%)",
            f"{bc['avg_prompt_tokens']}",
            f"{ec['avg_prompt_tokens']}",
        )

    table.add_section()
    table.add_row(
        "TOTAL (20 Tasks)",
        f"{b_sum['passed_cases']}/{b_sum['total_cases']} ({b_sum['pass_rate_pct']}%)",
        f"{e_sum['passed_cases']}/{e_sum['total_cases']} ({e_sum['pass_rate_pct']}%)",
        f"{b_sum['avg_prompt_tokens']}",
        f"{e_sum['avg_prompt_tokens']}",
    )
    console.print(table)
    console.print(
        f"\nSaved summary -> {summary_path}\n"
        f"Stage-1 Offload Saved Tokens: {e_sum['total_tokens_saved_offload']} | "
        f"Stage-2 Compaction Saved Tokens: {e_sum['total_tokens_saved_compaction']} | "
        f"Transient Retries: {e_sum['total_transient_retries']} | "
        f"Validation Self-Heals: {e_sum['total_validation_self_heals']} | "
        f"Loop Interventions: {e_sum['total_loop_interventions']}"
    )
    return 0 if e_sum["passed_cases"] == e_sum["total_cases"] else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
