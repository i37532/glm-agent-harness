"""Controlled A/B experiment: read_file-only linear scan vs AST get_py_outline + targeted read_file."""

from __future__ import annotations

import asyncio
import json
import re
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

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


@dataclass
class AstAbRecord:
    target_file: str
    total_lines: int
    target_symbol: str
    mode: str
    steps_used: int
    prompt_tokens: int
    offloaded_count: int
    compactions_count: int
    passed: bool


def _parse_symbol_range(outline_text: str, symbol_name: str) -> Tuple[int, int]:
    pat = re.compile(rf"\b{re.escape(symbol_name)}\b.*?\(L(\d+)-L(\d+)\)")
    m = pat.search(outline_text)
    if not m:
        raise ValueError(f"Symbol {symbol_name} not found in outline:\n{outline_text}")
    return int(m.group(1)), int(m.group(2))


async def _run_case(rel_file: str, symbol: str, anchor: str, enable_ast: bool) -> AstAbRecord:
    src_path = ROOT_DIR / rel_file
    src_text = src_path.read_text(encoding="utf-8")
    total_lines = len(src_text.splitlines())

    with tempfile.TemporaryDirectory(prefix="exp_ast_") as tmp:
        ws = Path(tmp)
        target_in_ws = ws / Path(rel_file).name
        target_in_ws.write_text(src_text, encoding="utf-8")
        fname = target_in_ws.name

        cfg = HarnessConfig(
            provider="mock",
            model="ablation-sim",
            workspace_root=ws,
            max_steps=12,
            token_budget=6000,
            max_tool_output_chars=8000,
            enable_py_outline=enable_ast,
        )

        nav = {"next_start": 1, "page_size": 150}

        def script(messages: List[Dict[str, Any]], _tools, step_idx: int) -> LLMResponse:
            all_tool = "\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "tool")
            if step_idx > 1 and anchor in all_tool:
                return LLMResponse(content=f"Located {symbol} and verified anchor.")

            if enable_ast:
                if step_idx == 1:
                    return LLMResponse(
                        content=f"Inspecting AST outline of {fname}.",
                        tool_calls=[
                            ToolCallItem(
                                id="ast_c1",
                                name="get_py_outline",
                                arguments=json.dumps({"path": fname}),
                            )
                        ],
                    )
                outline_out = next(m["content"] for m in reversed(messages) if m.get("role") == "tool")
                s_ln, e_ln = _parse_symbol_range(outline_out, symbol)
                # Read targeted slice (cap to 120 lines if giant method)
                read_end = min(e_ln, s_ln + 120)
                return LLMResponse(
                    content=f"Reading exact slice L{s_ln}-L{read_end} of {symbol}.",
                    tool_calls=[
                        ToolCallItem(
                            id="ast_c2",
                            name="read_file",
                            arguments=json.dumps({"path": fname, "start_line": s_ln, "end_line": read_end}),
                        )
                    ],
                )
            else:
                # Control: linear read_file paging without AST outline
                start = nav["next_start"]
                end = min(total_lines, start + nav["page_size"] - 1)
                nav["next_start"] = end + 1
                return LLMResponse(
                    content=f"Scanning {fname} lines {start}-{end}.",
                    tool_calls=[
                        ToolCallItem(
                            id=f"lin_c{step_idx}",
                            name="read_file",
                            arguments=json.dumps({"path": fname, "start_line": start, "end_line": end}),
                        )
                    ],
                )

        harness = AgentHarness(config=cfg, provider=ScriptedScenarioProvider(script))
        res = await harness.run(f"Locate {symbol} in {fname} and inspect its implementation.")
        passed = res.status == "COMPLETED" and f"Located {symbol}" in res.final_answer
        return AstAbRecord(
            target_file=rel_file,
            total_lines=total_lines,
            target_symbol=symbol,
            mode="With AST (get_py_outline)" if enable_ast else "No AST (read_file scan)",
            steps_used=res.steps_used,
            prompt_tokens=res.prompt_tokens,
            offloaded_count=res.offloaded_count,
            compactions_count=res.compactions_count,
            passed=passed,
        )


async def main() -> int:
    cases = [
        ("glm_harness/tools.py", "_resolve_sandbox_path", "candidate.is_relative_to"),
        ("glm_harness/harness.py", "run", "compact_context(state.messages)"),
        ("benchmarks/run_eval.py", "main", "Saved summary ->"),
    ]

    records: List[AstAbRecord] = []
    for rel_file, sym, anchor in cases:
        records.append(await _run_case(rel_file, sym, anchor, enable_ast=False))
        records.append(await _run_case(rel_file, sym, anchor, enable_ast=True))

    table = Table(title="A/B Experiment: No AST (read_file scan) vs With AST (get_py_outline)")
    table.add_column("File (Lines)", style="bold cyan")
    table.add_column("Target Symbol")
    table.add_column("Mode")
    table.add_column("Steps", justify="right")
    table.add_column("Prompt Tok", justify="right")
    table.add_column("Offloads", justify="right")
    table.add_column("Compactions", justify="right")
    table.add_column("Token Delta", justify="right")

    for i in range(0, len(records), 2):
        base, ast_rec = records[i], records[i + 1]
        pct = (1.0 - ast_rec.prompt_tokens / max(1, base.prompt_tokens)) * 100.0
        table.add_row(
            f"{base.target_file} ({base.total_lines}L)",
            base.target_symbol,
            base.mode,
            str(base.steps_used),
            str(base.prompt_tokens),
            str(base.offloaded_count),
            str(base.compactions_count),
            "-",
        )
        table.add_row(
            "",
            "",
            f"[green]{ast_rec.mode}[/green]",
            f"[green]{ast_rec.steps_used}[/green]",
            f"[green]{ast_rec.prompt_tokens}[/green]",
            str(ast_rec.offloaded_count),
            str(ast_rec.compactions_count),
            f"[bold green]-{pct:.1f}%[/bold green]",
        )
        if i + 2 < len(records):
            table.add_section()

    console.print(table)
    out = ROOT_DIR / "benchmarks" / "results" / "ast_outline_ab.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps([asdict(r) for r in records], ensure_ascii=False, indent=2), encoding="utf-8")
    console.print(f"\nSaved AST A/B results -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
