"""CLI entrypoint for GLM-Harness: offline fault-recovery demo and live GLM-5 / vLLM runs."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from glm_harness import (
    AgentHarness,
    HarnessConfig,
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


async def _run_demo() -> int:
    with tempfile.TemporaryDirectory(prefix="glm_harness_demo_") as tmp_dir:
        ws = Path(tmp_dir)
        (ws / "calculator.py").write_text(
            "def compound_interest(principal: float, rate: float, years: int) -> float:\n"
            "    # BUG: uses simple interest instead of compound interest\n"
            "    return round(principal * (1.0 + rate * years), 2)\n",
            encoding="utf-8",
        )
        (ws / "test_calculator.py").write_text(
            "from calculator import compound_interest\n\n"
            "assert compound_interest(1000.0, 0.1, 2) == 1210.0, 'Expected 1210.0'\n"
            "print('ALL_TESTS_PASSED')\n",
            encoding="utf-8",
        )
        # Generate a 2,800+ char noisy log file with the clue near line 48
        log_lines = [f"[INFO] worker={i % 4} heartbeat ok latency_ms={10 + (i % 7)}" for i in range(1, 46)]
        log_lines.append("[ERROR] AssertionError in calculator.compound_interest: expected 1210.0, got 1200.0")
        log_lines.extend(f"[DEBUG] trace frame #{j}" for j in range(1, 20))
        (ws / "app.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

        config = HarnessConfig(
            provider="mock",
            model="glm-5-demo",
            workspace_root=ws,
            max_steps=12,
            token_budget=1050,
            keep_recent_groups=2,
            max_tool_output_chars=900,
            retry_base_delay_sec=0.05,
        )
        config.ensure_storage_dirs()

        # Pre-seed conflicting memories to demonstrate slot supersession
        mem = LongTermMemory(config.memory_path)
        now = time.time()
        mem.remember(
            slot_key="project.interest_formula",
            content="Legacy note: use simple interest principal * (1 + rate * years).",
            tags=["calculator", "interest"],
            created_at=now - 20 * 86400,
        )
        mem.remember(
            slot_key="project.interest_formula",
            content="Compound interest must use principal * ((1.0 + rate) ** years) and pass test_calculator.py.",
            tags=["calculator", "compound_interest"],
            created_at=now - 1 * 86400,
        )

        registry = ToolRegistry()
        register_builtin_tools(registry, ws, config.storage_dir)

        flaky_attempts = {"count": 0}

        @tool(name="fetch_ci_hint", description="Fetch remote CI hint (simulates transient network blip).", read_only=True)
        def fetch_ci_hint(build_id: str) -> str:
            flaky_attempts["count"] += 1
            if flaky_attempts["count"] == 1:
                raise TransientToolError("Simulated 503 Service Unavailable from CI gateway")
            return f"CI build {build_id}: run `{sys.executable} test_calculator.py` to verify fix."

        registry.register(fetch_ci_hint)

        def demo_script(messages: List[Dict[str, Any]], _tools: List[Dict[str, Any]], step_idx: int) -> LLMResponse:
            if step_idx == 1:
                return LLMResponse(
                    content="Let me inspect the workspace and read app.log.",
                    tool_calls=[
                        ToolCallItem(id="demo_c1", name="list_dir", arguments="{}"),
                        ToolCallItem(id="demo_c2", name="read_file", arguments=json.dumps({"path": "app.log", "start_line": 1, "end_line": 100})),
                    ],
                )
            if step_idx == 2:
                # Inspect offloaded file around line 40-50 and also trigger a transient error on fetch_ci_hint
                return LLMResponse(
                    content="app.log was offloaded; reading lines 44-50 of the offload pointer and checking CI hint.",
                    tool_calls=[
                        ToolCallItem(
                            id="demo_c3",
                            name="read_file",
                            arguments=json.dumps({"path": ".harness_state/offload/demo_c2.txt", "start_line": 44, "end_line": 50}),
                        ),
                        ToolCallItem(id="demo_c4", name="fetch_ci_hint", arguments=json.dumps({"build_id": "ci-2026"})),
                    ],
                )
            if step_idx == 3:
                # Deliberately emit wrong field name `old_text` instead of `target` to showcase validation self-heal
                return LLMResponse(
                    content="Reading calculator.py and attempting edit.",
                    tool_calls=[
                        ToolCallItem(id="demo_c5", name="read_file", arguments=json.dumps({"path": "calculator.py"})),
                        ToolCallItem(
                            id="demo_c6",
                            name="edit_file",
                            arguments=json.dumps({"path": "calculator.py", "old_text": "bad", "replacement": "good"}),
                        ),
                    ],
                )
            if step_idx == 4:
                # Self-heal schema error using exact `target` field
                return LLMResponse(
                    content="Fixing edit_file schema arguments after validation feedback.",
                    tool_calls=[
                        ToolCallItem(
                            id="demo_c7",
                            name="edit_file",
                            arguments=json.dumps(
                                {
                                    "path": "calculator.py",
                                    "target": "    return round(principal * (1.0 + rate * years), 2)",
                                    "replacement": "    return round(principal * ((1.0 + rate) ** years), 2)",
                                }
                            ),
                        )
                    ],
                )
            if step_idx == 5:
                return LLMResponse(
                    content="Running test_calculator.py to verify the fix.",
                    tool_calls=[
                        ToolCallItem(
                            id="demo_c8",
                            name="run_shell",
                            arguments=json.dumps({"command": f'"{sys.executable}" test_calculator.py'}),
                        )
                    ],
                )
            return LLMResponse(
                content=(
                    "Fixed the compound_interest bug in calculator.py (replaced `1.0 + rate * years` with "
                    "`(1.0 + rate) ** years`), inspected offloaded app.log lines 44-50, recovered from 1 transient "
                    "CI timeout and 1 schema validation error, and verified `ALL_TESTS_PASSED`."
                )
            )

        harness = AgentHarness(
            config=config,
            provider=ScriptedScenarioProvider(demo_script, model="glm-5-demo"),
            registry=registry,
            memory=mem,
        )

        console.print(Panel.fit("[bold cyan]GLM-Harness Demo[/bold cyan]\nOffline End-to-End Fault-Recovery & Context Compression Showcase"))
        result = await harness.run("Investigate the test failure in app.log and fix calculator.py compound_interest.")

        table = Table(title="GLM-Harness Run Telemetry")
        table.add_column("Metric", style="bold")
        table.add_column("Value", style="green")
        table.add_row("Status", result.status)
        table.add_row("Steps Used", str(result.steps_used))
        table.add_row("Prompt / Completion Tokens", f"{result.prompt_tokens} / {result.completion_tokens}")
        table.add_row("Stage-1 Disk Offloads", f"{result.offloaded_count} (saved ~{result.tokens_saved_offload} tok)")
        table.add_row("Stage-2 Compactions", f"{result.compactions_count} (saved ~{result.tokens_saved_compaction} tok)")
        table.add_row("Transient Retries Recovered", str(result.transient_retries))
        table.add_row("Validation Self-Heals", str(result.validation_self_heals))
        table.add_row("Recalled Memory", "; ".join(result.recalled_memories) or "<none>")
        console.print(table)
        console.print(Panel(result.final_answer, title="Final Answer", border_style="green"))
        return 0 if result.status == "COMPLETED" else 1


async def _run_live(args: argparse.Namespace) -> int:
    config = HarnessConfig(
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        workspace_root=Path(args.workspace),
        max_steps=args.max_steps,
        token_budget=args.token_budget,
        max_tool_output_chars=args.max_tool_output_chars,
        enable_py_outline=not args.disable_py_outline,
    )
    if config.provider in ("zhipu", "openai_compat") and not config.api_key:
        console.print(
            Panel(
                "[yellow]Missing API Key[/yellow]\n"
                "Set ZHIPU_API_KEY (or OPENAI_API_KEY) before running live tasks:\n"
                "  $env:ZHIPU_API_KEY = 'your-bigmodel-key'\n\n"
                "Or run the offline fault-recovery demo right away:\n"
                "  python cli.py --demo",
                title="GLM-Harness",
            )
        )
        return 1

    harness = AgentHarness(config=config)
    result = await harness.run(args.task, session_id=args.session_id, resume=args.resume)
    console.print(Panel(f"Status: {result.status}\nSteps: {result.steps_used}\nTrace: {result.trace_path}", title="Execution Summary"))
    console.print(result.final_answer or result.error_detail or "")
    return 0 if result.status == "COMPLETED" else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="GLM-Harness Agent Execution CLI")
    parser.add_argument("--demo", action="store_true", help="Run offline end-to-end fault-recovery demo")
    parser.add_argument("--task", type=str, default="", help="User objective for live model execution")
    parser.add_argument("--provider", type=str, default="zhipu", choices=["zhipu", "openai_compat"], help="Model provider")
    parser.add_argument("--model", type=str, default="glm-5", help="Model name (e.g. glm-5, THUDM/glm-4-9b-chat)")
    parser.add_argument("--base-url", type=str, default="https://open.bigmodel.cn/api/paas/v4", help="OpenAI-compatible base URL")
    parser.add_argument("--workspace", type=str, default=".", help="Sandbox workspace root")
    parser.add_argument("--max-steps", type=int, default=15, help="Maximum ReAct loop steps")
    parser.add_argument("--token-budget", type=int, default=4000, help="Token budget triggering rolling compaction")
    parser.add_argument(
        "--max-tool-output-chars",
        type=int,
        default=8000,
        help="Character threshold triggering Stage-1 disk offload",
    )
    parser.add_argument(
        "--disable-py-outline",
        action="store_true",
        help="Disable AST get_py_outline tool (for A/B ablation against read_file-only navigation)",
    )
    parser.add_argument("--session-id", type=str, default=None, help="Session ID for persistence/resume")
    parser.add_argument("--resume", action="store_true", help="Resume an existing session_id")

    args = parser.parse_args()
    if args.demo:
        return asyncio.run(_run_demo())
    if not args.task:
        parser.print_help()
        return 1
    return asyncio.run(_run_live(args))


if __name__ == "__main__":
    raise SystemExit(main())
