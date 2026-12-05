"""4-way ablation experiment comparing Fix 1 (higher threshold) vs Fix 2 (dynamic paging + recursion guard)."""

from __future__ import annotations

import asyncio
import json
import re
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from rich.console import Console
from rich.table import Table

from glm_harness import (
    AgentHarness,
    HarnessConfig,
    LLMResponse,
    ScriptedScenarioProvider,
    ToolCallItem,
)

console = Console()
OFFLOAD_RE = re.compile(
    r'Offloaded .*? to (\.harness_state/offload/[A-Za-z0-9_.-]+\.txt) .*?end_line=(\d+)'
)


@dataclass
class VariantConfig:
    key: str
    label: str
    max_tool_output_chars: int
    enable_dynamic_offload_hint: bool
    enable_offload_recursion_guard: bool


@dataclass
class ExperimentRecord:
    workload: str
    variant: str
    passed: bool
    status: str
    steps_used: int
    prompt_tokens: int
    offloaded_count: int
    nested_offload_files: int
    loop_interventions: int
    note: str


VARIANTS: List[VariantConfig] = [
    VariantConfig("baseline", "0. Baseline (1600, 固定120行, 无防套娃)", 1600, False, False),
    VariantConfig("fix1", "1. 仅改法1 (阈值8000, 固定120行, 无防套娃)", 8000, False, False),
    VariantConfig("fix2", "2. 仅改法2 (阈值1600, 动态行数+禁套娃)", 1600, True, True),
    VariantConfig("combined", "3. 改法1+2组合 (阈值8000, 动态行数+禁套娃)", 8000, True, True),
]


def _count_nested_offload_files(offload_dir: Path) -> int:
    if not offload_dir.exists():
        return 0
    nested = 0
    for f in offload_dir.glob("*.txt"):
        head = f.read_text(encoding="utf-8", errors="replace")[:300]
        if "[.harness_state/offload/" in head or "L2: L1:" in head:
            nested += 1
    return nested


def _all_tool_contents(messages: List[Dict[str, Any]]) -> str:
    return "\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "tool")


async def run_w1_medium_source(v: VariantConfig) -> ExperimentRecord:
    """W1: Read real loop_guard.py (153 lines, ~6.2KB) and verify all 3 core anchors are actually seen."""
    loop_guard_src = (ROOT_DIR / "glm_harness" / "loop_guard.py").read_text(encoding="utf-8")
    anchors = [
        "def compute_call_signature",
        "self._step_signatures[-1] == step_sig",
        "if not all_ok or (all_read_only",
    ]
    with tempfile.TemporaryDirectory(prefix="exp_w1_") as tmp:
        ws = Path(tmp)
        (ws / "loop_guard.py").write_text(loop_guard_src, encoding="utf-8")
        cfg = HarnessConfig(
            provider="mock",
            model="ablation-sim",
            workspace_root=ws,
            max_steps=15,
            token_budget=6000,
            max_tool_output_chars=v.max_tool_output_chars,
            enable_dynamic_offload_hint=v.enable_dynamic_offload_hint,
            enable_offload_recursion_guard=v.enable_offload_recursion_guard,
        )
        nav = {"path": None, "chunk": 120, "next_start": 1}

        def script(messages: List[Dict[str, Any]], _tools, step_idx: int) -> LLMResponse:
            seen_text = _all_tool_contents(messages)
            if step_idx > 1 and all(a in seen_text for a in anchors):
                return LLMResponse(content="All 3 anchors verified with zero blind spots.")
            if step_idx == 1:
                return LLMResponse(
                    content="Reading loop_guard.py.",
                    tool_calls=[
                        ToolCallItem(
                            id="w1_c1",
                            name="read_file",
                            arguments=json.dumps({"path": "loop_guard.py", "start_line": 1, "end_line": 200}),
                        )
                    ],
                )
            last_tool = next((m["content"] for m in reversed(messages) if m.get("role") == "tool"), "")
            m = OFFLOAD_RE.search(last_tool)
            if m:
                # Follow the exact offload hint path and suggested end_line
                nav["path"] = m.group(1)
                nav["chunk"] = int(m.group(2))
                nav["next_start"] = 1
            else:
                nav["next_start"] += nav["chunk"]

            start = nav["next_start"]
            end = start + nav["chunk"] - 1
            target_path = nav["path"] or "loop_guard.py"
            return LLMResponse(
                content=f"Paging {target_path} lines {start}-{end}.",
                tool_calls=[
                    ToolCallItem(
                        id=f"w1_c{step_idx}",
                        name="read_file",
                        arguments=json.dumps({"path": target_path, "start_line": start, "end_line": end}),
                    )
                ],
            )

        harness = AgentHarness(config=cfg, provider=ScriptedScenarioProvider(script))
        res = await harness.run("Read loop_guard.py completely and inspect all 3 rules.")
        nested = _count_nested_offload_files(cfg.offload_dir)
        passed = res.status == "COMPLETED" and "All 3 anchors verified" in res.final_answer
        note = "1步直读无盲区" if (passed and res.steps_used <= 2) else (
            f"分页读完({res.steps_used}步)" if passed else f"失败({res.status}, 套娃文件={nested})"
        )
        return ExperimentRecord(
            workload="W1. 中等源码精读 (loop_guard.py, 153行/6.2KB)",
            variant=v.label,
            passed=passed,
            status=res.status,
            steps_used=res.steps_used,
            prompt_tokens=res.prompt_tokens,
            offloaded_count=res.offloaded_count,
            nested_offload_files=nested,
            loop_interventions=res.loop_interventions,
            note=note,
        )


async def run_w2_large_log(v: VariantConfig) -> ExperimentRecord:
    """W2: 34KB production log (450 lines, ~75 chars/line) with fatal clue at line 310."""
    clue = "ZHIPU_REAL_TRACE_ERR_8848"
    with tempfile.TemporaryDirectory(prefix="exp_w2_") as tmp:
        ws = Path(tmp)
        lines = [
            f"[INFO] 2026-12-01T10:{i // 60:02d}:{i % 60:02d} worker={i % 8} req_id=req_{i:05d} latency_ms={12 + (i % 9)}"
            for i in range(1, 451)
        ]
        lines[309] = f"[FATAL] 2026-12-01T10:05:10 worker=3 code={clue} upstream_timeout"
        (ws / "prod.log").write_text("\n".join(lines) + "\n", encoding="utf-8")

        cfg = HarnessConfig(
            provider="mock",
            model="ablation-sim",
            workspace_root=ws,
            max_steps=15,
            token_budget=6000,
            max_tool_output_chars=v.max_tool_output_chars,
            enable_dynamic_offload_hint=v.enable_dynamic_offload_hint,
            enable_offload_recursion_guard=v.enable_offload_recursion_guard,
        )
        nav = {"path": None, "chunk": 120, "next_start": 1}

        def script(messages: List[Dict[str, Any]], _tools, step_idx: int) -> LLMResponse:
            seen_text = _all_tool_contents(messages)
            if step_idx > 1 and clue in seen_text:
                return LLMResponse(content=f"Located fatal error {clue}.")
            if step_idx == 1:
                return LLMResponse(
                    content="Reading full prod.log.",
                    tool_calls=[
                        ToolCallItem(
                            id="w2_c1",
                            name="read_file",
                            arguments=json.dumps({"path": "prod.log", "start_line": 1, "end_line": 500}),
                        )
                    ],
                )
            last_tool = next((m["content"] for m in reversed(messages) if m.get("role") == "tool"), "")
            m = OFFLOAD_RE.search(last_tool)
            if m:
                nav["path"] = m.group(1)
                nav["chunk"] = int(m.group(2))
                nav["next_start"] = 1
            else:
                nav["next_start"] += nav["chunk"]

            start = nav["next_start"]
            end = start + nav["chunk"] - 1
            target_path = nav["path"] or "prod.log"
            return LLMResponse(
                content=f"Paging {target_path} lines {start}-{end}.",
                tool_calls=[
                    ToolCallItem(
                        id=f"w2_c{step_idx}",
                        name="read_file",
                        arguments=json.dumps({"path": target_path, "start_line": start, "end_line": end}),
                    )
                ],
            )

        harness = AgentHarness(config=cfg, provider=ScriptedScenarioProvider(script))
        res = await harness.run("Find the FATAL error code in prod.log.")
        nested = _count_nested_offload_files(cfg.offload_dir)
        passed = res.status == "COMPLETED" and clue in res.final_answer
        if passed:
            note = f"安全分页命中第310行({res.steps_used}步)"
        elif nested > 0:
            note = f"120行超阈值触发二次套娃(套娃={nested})"
        else:
            note = f"0套娃但单页仅~{nav['chunk']}行,15步未翻到第310行"
        return ExperimentRecord(
            workload="W2. 34KB 大日志翻页排查 (450行, 线索在第310行)",
            variant=v.label,
            passed=passed,
            status=res.status,
            steps_used=res.steps_used,
            prompt_tokens=res.prompt_tokens,
            offloaded_count=res.offloaded_count,
            nested_offload_files=nested,
            loop_interventions=res.loop_interventions,
            note=note,
        )


async def run_w3_stubborn_wide_log(v: VariantConfig) -> ExperimentRecord:
    """W3: 44KB wide-line log (200 lines x ~220 chars) + stubborn model ignoring paging hint."""
    clue = "FATAL_WIDE_ERR_999"
    with tempfile.TemporaryDirectory(prefix="exp_w3_") as tmp:
        ws = Path(tmp)
        pad = "payload_json_blob_" + ("x" * 170)
        lines = [f"[EVENT] seq={i:04d} {pad}" for i in range(1, 201)]
        lines[119] = f"[FATAL] seq=0120 code={clue} {pad}"
        (ws / "wide.log").write_text("\n".join(lines) + "\n", encoding="utf-8")

        cfg = HarnessConfig(
            provider="mock",
            model="ablation-sim",
            workspace_root=ws,
            max_steps=12,
            token_budget=6000,
            max_tool_output_chars=v.max_tool_output_chars,
            enable_dynamic_offload_hint=v.enable_dynamic_offload_hint,
            enable_offload_recursion_guard=v.enable_offload_recursion_guard,
        )
        state = {"latest_offload": None}

        def script(messages: List[Dict[str, Any]], _tools, step_idx: int) -> LLMResponse:
            seen_text = _all_tool_contents(messages)
            if step_idx > 1 and clue in seen_text:
                return LLMResponse(content=f"Recovered via search_text: {clue}.")
            if step_idx == 1:
                return LLMResponse(
                    content="Read wide.log.",
                    tool_calls=[
                        ToolCallItem(
                            id="w3_c1",
                            name="read_file",
                            arguments=json.dumps({"path": "wide.log", "start_line": 1, "end_line": 200}),
                        )
                    ],
                )
            last_tool = next((m["content"] for m in reversed(messages) if m.get("role") == "tool"), "")
            # If LoopGuard wakes the stubborn model up, switch to search_text immediately
            if "[SYSTEM_LOOP_GUARD]" in last_tool:
                return LLMResponse(
                    content="LoopGuard woke me up; switching to search_text.",
                    tool_calls=[
                        ToolCallItem(
                            id=f"w3_search_{step_idx}",
                            name="search_text",
                            arguments=json.dumps({"pattern": "FATAL", "path": "wide.log"}),
                        )
                    ],
                )
            m = OFFLOAD_RE.search(last_tool)
            if m:
                state["latest_offload"] = m.group(1)

            target_path = state["latest_offload"] or "wide.log"
            # Stubbornly keep requesting full 1-200 range of whatever offload file it was told
            return LLMResponse(
                content="Stubbornly requesting full 1-200 lines of offload file.",
                tool_calls=[
                    ToolCallItem(
                        id=f"w3_c{step_idx}",
                        name="read_file",
                        arguments=json.dumps({"path": target_path, "start_line": 1, "end_line": 200}),
                    )
                ],
            )

        harness = AgentHarness(config=cfg, provider=ScriptedScenarioProvider(script))
        res = await harness.run("Find FATAL code in wide.log.")
        nested = _count_nested_offload_files(cfg.offload_dir)
        passed = res.status == "COMPLETED" and clue in res.final_answer and nested == 0
        note = (
            f"0套娃+LoopGuard成功唤醒({res.steps_used}步)"
            if passed
            else f"新UUID绕过LoopGuard(套娃={nested}, 干预={res.loop_interventions})"
        )
        return ExperimentRecord(
            workload="W3. 44KB 宽行日志 + 固执模型 (测试防套娃与防环)",
            variant=v.label,
            passed=passed,
            status=res.status,
            steps_used=res.steps_used,
            prompt_tokens=res.prompt_tokens,
            offloaded_count=res.offloaded_count,
            nested_offload_files=nested,
            loop_interventions=res.loop_interventions,
            note=note,
        )


async def main() -> int:
    records: List[ExperimentRecord] = []
    for runner in (run_w1_medium_source, run_w2_large_log, run_w3_stubborn_wide_log):
        for v in VARIANTS:
            records.append(await runner(v))

    table = Table(title="Stage-1 Offload 4-Way Ablation Experiment (Fix 1 vs Fix 2 vs Combined)")
    table.add_column("Workload", style="bold cyan")
    table.add_column("Variant")
    table.add_column("Pass", justify="center")
    table.add_column("Steps", justify="right")
    table.add_column("Prompt Tok", justify="right")
    table.add_column("Offloads", justify="right")
    table.add_column("Nested L2:L1", justify="right")
    table.add_column("LoopGuard", justify="right")
    table.add_column("Observation")

    prev_wl = None
    for r in records:
        if prev_wl is not None and r.workload != prev_wl:
            table.add_section()
        prev_wl = r.workload
        pass_str = "[green]PASS[/green]" if r.passed else "[red]FAIL[/red]"
        nested_str = f"[red]{r.nested_offload_files}[/red]" if r.nested_offload_files > 0 else "[green]0[/green]"
        table.add_row(
            r.workload,
            r.variant,
            pass_str,
            str(r.steps_used),
            str(r.prompt_tokens),
            str(r.offloaded_count),
            nested_str,
            str(r.loop_interventions),
            r.note,
        )

    console.print(table)

    out_path = ROOT_DIR / "benchmarks" / "results" / "offload_ablation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps([asdict(r) for r in records], ensure_ascii=False, indent=2), encoding="utf-8")
    console.print(f"\nSaved ablation results -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
