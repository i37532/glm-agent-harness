"""Comprehensive unit tests for GLM-Harness safeguards and runtime invariants."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from glm_harness import (
    AgentHarness,
    ContextManager,
    HarnessConfig,
    LLMResponse,
    LongTermMemory,
    PermissionDeniedError,
    ProgressLoopGuard,
    ScriptedScenarioProvider,
    ToolCallItem,
    ToolExecutor,
    ToolRegistry,
    ToolValidationError,
    TransientToolError,
    count_messages_tokens,
    register_builtin_tools,
    tool,
)
from glm_harness.providers import parse_xml_tool_calls


class TestGLMHarness(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="glm_harness_test_")
        self.ws = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_config(self, **overrides: Any) -> HarnessConfig:
        params: Dict[str, Any] = {
            "provider": "mock",
            "model": "mock-glm-5",
            "workspace_root": self.ws,
            "max_steps": 12,
            "token_budget": 1200,
            "keep_recent_groups": 2,
            "max_tool_output_chars": 800,
            "tool_timeout_sec": 0.5,
            "max_transient_retries": 2,
            "retry_base_delay_sec": 0.02,
        }
        params.update(overrides)
        return HarnessConfig(**params)

    async def test_01_pydantic_schema_and_validation(self) -> None:
        reg = ToolRegistry()
        register_builtin_tools(reg, self.ws)
        spec = reg.get("read_file")
        schema = spec.to_openai_schema()
        self.assertEqual(schema["type"], "function")
        self.assertEqual(schema["function"]["name"], "read_file")
        self.assertIs(schema["function"]["parameters"].get("additionalProperties"), False)

        with self.assertRaises(ToolValidationError) as ctx_json:
            spec.validate_args("{bad_json")
        self.assertIn("Malformed JSON", str(ctx_json.exception))

        with self.assertRaises(ToolValidationError) as ctx_extra:
            spec.validate_args(json.dumps({"path": "a.py", "unexpected": 1}))
        self.assertIn("unexpected", str(ctx_extra.exception))

        with self.assertRaises(ToolValidationError) as ctx_missing:
            spec.validate_args("{}")
        self.assertIn("path", str(ctx_missing.exception))

    async def test_02_sandbox_path_traversal_blocked(self) -> None:
        reg = ToolRegistry()
        register_builtin_tools(reg, self.ws)
        read_fn = reg.get("read_file").func
        write_fn = reg.get("write_file").func

        with self.assertRaises(PermissionDeniedError):
            read_fn(path="../../etc/passwd")

        with self.assertRaises(PermissionDeniedError):
            write_fn(path="../escape.txt", content="nope")

        outside_abs = str((self.ws.parent / "outside_abs.txt").resolve())
        with self.assertRaises(PermissionDeniedError):
            read_fn(path=outside_abs)

    async def test_03_dangerous_shell_paused_and_saved(self) -> None:
        config = self._make_config()

        def script(_msgs, _tools, step_idx: int) -> LLMResponse:
            return LLMResponse(
                content="Cleaning directory.",
                tool_calls=[
                    ToolCallItem(
                        id="c_danger",
                        name="run_shell",
                        arguments=json.dumps({"command": "rm -rf /tmp/prod_data"}),
                    )
                ],
            )

        harness = AgentHarness(config=config, provider=ScriptedScenarioProvider(script))
        res = await harness.run("Clean temp folder", session_id="sess_danger")
        self.assertEqual(res.status, "PAUSED_FOR_APPROVAL")
        self.assertTrue(res.session_path.exists())
        saved = json.loads(res.session_path.read_text(encoding="utf-8"))
        self.assertIsNotNone(saved["pending_approval_call"])
        self.assertEqual(saved["messages"][-1]["role"], "tool")
        self.assertIn("[PermissionBlocked]", saved["messages"][-1]["content"])

    async def test_04_transient_timeout_exponential_backoff_retry(self) -> None:
        config = self._make_config(tool_timeout_sec=0.15, max_transient_retries=2, retry_base_delay_sec=0.02)
        reg = ToolRegistry()
        calls = {"n": 0}

        @tool(name="slow_api", description="Slow on attempt 1, succeeds on attempt 2.", read_only=True)
        async def slow_api(q: str) -> str:
            calls["n"] += 1
            if calls["n"] == 1:
                await asyncio.sleep(0.5)  # triggers asyncio.TimeoutError -> TransientToolError
            if calls["n"] == 2:
                raise TransientToolError("Temporary 429 rate limit")
            return f"ok:{q}"

        reg.register(slow_api)
        executor = ToolExecutor(reg, config)
        res = await executor.execute("tc_retry", "slow_api", {"q": "glm5"})
        self.assertTrue(res.ok)
        self.assertEqual(res.attempts, 3)
        self.assertEqual(res.output, "ok:glm5")

    async def test_05_validation_error_self_heal(self) -> None:
        (self.ws / "note.txt").write_text("hello=world\n", encoding="utf-8")
        config = self._make_config()

        def script(messages: List[Dict[str, Any]], _tools, step_idx: int) -> LLMResponse:
            if step_idx == 1:
                return LLMResponse(
                    content="Editing with wrong arg key.",
                    tool_calls=[
                        ToolCallItem(
                            id="c_bad",
                            name="edit_file",
                            arguments=json.dumps({"path": "note.txt", "wrong_key": "hello", "replacement": "hi"}),
                        )
                    ],
                )
            if step_idx == 2:
                last_tool = messages[-1]["content"]
                self.assertIn("[ToolValidationError]", last_tool)
                return LLMResponse(
                    content="Fixing arg key to `target`.",
                    tool_calls=[
                        ToolCallItem(
                            id="c_fix",
                            name="edit_file",
                            arguments=json.dumps({"path": "note.txt", "target": "hello", "replacement": "hi"}),
                        )
                    ],
                )
            return LLMResponse(content="Successfully updated note.txt.")

        harness = AgentHarness(config=config, provider=ScriptedScenarioProvider(script))
        res = await harness.run("Replace hello with hi in note.txt")
        self.assertEqual(res.status, "COMPLETED")
        self.assertEqual(res.validation_self_heals, 1)
        self.assertEqual((self.ws / "note.txt").read_text(encoding="utf-8"), "hi=world\n")

    async def test_06_stage1_offload_and_read_file_lines(self) -> None:
        config = self._make_config(max_tool_output_chars=500)
        cm = ContextManager(config)
        big_lines = [f"LOG_LINE_{i:03d}: metric={i * 2}" for i in range(1, 80)]
        big_text = "\n".join(big_lines)
        compact, offload_file = cm.offload_tool_output("call_big_01", big_text)

        self.assertIsNotNone(offload_file)
        assert offload_file is not None
        self.assertTrue(offload_file.exists())
        self.assertGreater(cm.tokens_saved_offload, 100)
        self.assertIn(".harness_state/offload/call_big_01.txt", compact)

        reg = ToolRegistry()
        register_builtin_tools(reg, self.ws, config.storage_dir)
        excerpt = reg.get("read_file").func(
            path=".harness_state/offload/call_big_01.txt", start_line=40, end_line=42
        )
        self.assertIn("L40: LOG_LINE_040", excerpt)
        self.assertIn("L42: LOG_LINE_042", excerpt)

    async def test_07_stage2_compaction_atomic_pairs(self) -> None:
        config = self._make_config(token_budget=300, keep_recent_groups=2)
        cm = ContextManager(config)

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": "System prompt."},
            {"role": "user", "content": "Fix the bug across files."},
        ]
        for i in range(1, 6):
            messages.append(
                {
                    "role": "assistant",
                    "content": f"Step {i} inspection",
                    "tool_calls": [
                        {
                            "id": f"call_{i}",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": json.dumps({"path": f"f{i}.py"})},
                        }
                    ],
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": f"call_{i}",
                    "name": "read_file",
                    "content": f"Content of f{i}.py: " + ("x" * 240),
                }
            )

        before = count_messages_tokens(messages)
        compacted, did_compact = cm.compact_context(messages)
        after = count_messages_tokens(compacted)

        self.assertTrue(did_compact)
        self.assertLess(after, before)
        self.assertTrue(any("<working_state_summary>" in str(m.get("content", "")) for m in compacted))

        # Verify zero orphan tool_call_ids or orphan tool messages
        for idx, msg in enumerate(compacted):
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                expected_ids = [tc["id"] for tc in msg["tool_calls"]]
                actual_ids = []
                j = idx + 1
                while j < len(compacted) and compacted[j].get("role") == "tool":
                    actual_ids.append(compacted[j]["tool_call_id"])
                    j += 1
                self.assertEqual(expected_ids, actual_ids)
            elif msg.get("role") == "tool":
                # Must belong to an earlier assistant message within an intact sequence
                prev_roles = [m.get("role") for m in compacted[:idx]]
                self.assertIn("assistant", prev_roles)

    async def test_08_memory_conflict_supersession_and_time_decay(self) -> None:
        mem_path = self.ws / ".harness_state" / "memory.json"
        mem = LongTermMemory(mem_path)
        now = time.time()

        old_rec = mem.remember(
            slot_key="python.test_runner",
            content="Always run tests with pytest -q.",
            tags=["python", "test"],
            created_at=now - 2 * 86400,
        )
        new_rec = mem.remember(
            slot_key="python.test_runner",
            content="Always run tests with python -m unittest discover.",
            tags=["python", "test"],
            created_at=now - 1 * 86400,
        )

        # Verify conflict supersession
        reloaded = LongTermMemory(mem_path)
        old_loaded = next(r for r in reloaded.records if r.id == old_rec.id)
        self.assertEqual(old_loaded.superseded_by, new_rec.id)

        filtered = reloaded.recall("python test runner", top_k=3, now_ts=now, filter_conflicts=True)
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0][0].id, new_rec.id)

        # Verify time decay favors fresher slot over 120-day stale slot
        reloaded.remember(
            slot_key="legacy.style",
            content="Python lint rule old guide",
            tags=["python", "lint"],
            created_at=now - 120 * 86400,
        )
        fresh = reloaded.remember(
            slot_key="modern.style",
            content="Python lint rule new guide",
            tags=["python", "lint"],
            created_at=now - 1 * 86400,
        )
        ranked = reloaded.recall("python lint rule", top_k=2, now_ts=now, filter_conflicts=True)
        self.assertEqual(ranked[0][0].id, fresh.id)

    async def test_09_loop_guard_abab_intervene_then_abort(self) -> None:
        (self.ws / "a.txt").write_text("alpha", encoding="utf-8")
        config = self._make_config(max_steps=10)

        # Part A: ABAB triggers INTERVENE at step 4, then model replans and finishes
        def replan_script(messages: List[Dict[str, Any]], _tools, step_idx: int) -> LLMResponse:
            if step_idx in (1, 3):
                return LLMResponse(
                    content="Listing.",
                    tool_calls=[ToolCallItem(id=f"c_{step_idx}", name="list_dir", arguments="{}")],
                )
            if step_idx in (2, 4):
                return LLMResponse(
                    content="Reading a.txt.",
                    tool_calls=[ToolCallItem(id=f"c_{step_idx}", name="read_file", arguments='{"path": "a.txt"}')],
                )
            if step_idx == 5:
                self.assertIn("[SYSTEM_LOOP_GUARD]", messages[-1]["content"])
                return LLMResponse(
                    content="Switching strategy to write output.",
                    tool_calls=[
                        ToolCallItem(
                            id="c_5",
                            name="write_file",
                            arguments=json.dumps({"path": "out.txt", "content": "done"}),
                        )
                    ],
                )
            return LLMResponse(content="Completed after loop intervention.")

        h1 = AgentHarness(config=config, provider=ScriptedScenarioProvider(replan_script))
        res1 = await h1.run("Break out of ABAB loop")
        self.assertEqual(res1.status, "COMPLETED")
        self.assertEqual(res1.loop_interventions, 1)

        # Part B: Stubborn repeat after intervention -> LOOP_ABORTED
        def stubborn_script(_msgs, _tools, step_idx: int) -> LLMResponse:
            return LLMResponse(
                content="Stuck.",
                tool_calls=[ToolCallItem(id=f"s_{step_idx}", name="list_dir", arguments="{}")],
            )

        h2 = AgentHarness(config=config, provider=ScriptedScenarioProvider(stubborn_script))
        res2 = await h2.run("Stubborn repeat")
        self.assertEqual(res2.status, "LOOP_ABORTED")
        self.assertEqual(res2.loop_interventions, 1)
        self.assertLessEqual(res2.steps_used, 3)

    async def test_10_session_persistence_and_resume(self) -> None:
        (self.ws / "cfg.txt").write_text("port=8080\n", encoding="utf-8")
        config = self._make_config()

        def step1_pause(_msgs, _tools, step_idx: int) -> LLMResponse:
            return LLMResponse(
                content="Attempt dangerous cleanup.",
                tool_calls=[ToolCallItem(id="p1", name="run_shell", arguments='{"command": "rm -rf build"}')],
            )

        h1 = AgentHarness(config=config, provider=ScriptedScenarioProvider(step1_pause))
        paused = await h1.run("Clean build and verify cfg.txt", session_id="sess_resume")
        self.assertEqual(paused.status, "PAUSED_FOR_APPROVAL")

        def step2_resume(messages: List[Dict[str, Any]], _tools, step_idx: int) -> LLMResponse:
            # Verify prior context persisted across fresh AgentHarness instance
            joined = " ".join(str(m.get("content", "")) for m in messages)
            self.assertIn("[PermissionBlocked]", joined)
            if step_idx == 2:
                return LLMResponse(
                    content="Reading cfg.txt safely instead.",
                    tool_calls=[ToolCallItem(id="r2", name="read_file", arguments='{"path": "cfg.txt"}')],
                )
            return LLMResponse(content="Resumed safely and verified port=8080.")

        h2 = AgentHarness(config=config, provider=ScriptedScenarioProvider(step2_resume))
        resumed = await h2.run(
            "Do not run rm -rf; just inspect cfg.txt instead.",
            session_id="sess_resume",
            resume=True,
        )
        self.assertEqual(resumed.status, "COMPLETED")
        self.assertIn("8080", resumed.final_answer)

    async def test_11_xml_fallback_tool_call_parser(self) -> None:
        raw = 'Thinking...\n<tool_call>{"name": "read_file", "arguments": {"path": "x.py"}}</tool_call>'
        cleaned, calls = parse_xml_tool_calls(raw)
        self.assertEqual(cleaned, "Thinking...")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "read_file")
        self.assertEqual(json.loads(calls[0].arguments), {"path": "x.py"})

    async def test_12_no_recursive_offload_and_dynamic_chunk_hint(self) -> None:
        # Create a 160-line file (~7KB) and run with a tight 1600-char limit
        lines = [f"line_{i:03d} = 'payload_data_segment_for_offload_test_{i:03d}'" for i in range(1, 161)]
        (self.ws / "big.py").write_text("\n".join(lines) + "\n", encoding="utf-8")
        config = self._make_config(
            max_tool_output_chars=1600,
            enable_dynamic_offload_hint=True,
            enable_offload_recursion_guard=True,
        )

        offload_path_holder: Dict[str, str] = {}

        def script(messages: List[Dict[str, Any]], _tools, step_idx: int) -> LLMResponse:
            if step_idx == 1:
                return LLMResponse(
                    content="Read big.py",
                    tool_calls=[ToolCallItem(id="c1", name="read_file", arguments='{"path": "big.py", "start_line": 1, "end_line": 200}')],
                )
            if step_idx == 2:
                # Extract offloaded path and stubbornly request 1..160 lines from it
                last_tool = next(m["content"] for m in reversed(messages) if m.get("role") == "tool")
                self.assertIn("<= ", last_tool)
                self.assertNotIn("end_line=120", last_tool)
                import re

                m = re.search(r"\.harness_state/offload/[A-Za-z0-9_.-]+\.txt", last_tool)
                assert m is not None
                offload_path_holder["path"] = m.group(0)
                return LLMResponse(
                    content="Stubbornly reading full offload file",
                    tool_calls=[
                        ToolCallItem(
                            id="c2",
                            name="read_file",
                            arguments=json.dumps({"path": offload_path_holder["path"], "start_line": 1, "end_line": 160}),
                        )
                    ],
                )
            last_tool = next(m["content"] for m in reversed(messages) if m.get("role") == "tool")
            self.assertIn("NOT re-offloaded", last_tool)
            return LLMResponse(content="Verified no recursive offload.")

        harness = AgentHarness(config=config, provider=ScriptedScenarioProvider(script))
        res = await harness.run("Inspect big.py")
        self.assertEqual(res.status, "COMPLETED")
        # Only 1 offload file created on disk (no nested c2.txt matryoshka!)
        self.assertEqual(res.offloaded_count, 1)
        offload_files = list(config.offload_dir.glob("*.txt"))
        self.assertEqual(len(offload_files), 1)


    async def test_13_get_py_outline(self) -> None:
        (self.ws / "sample.py").write_text(
            "class Foo:\n"
            "    def method(self, a: int) -> int:\n"
            "        return a + 1\n\n"
            "async def bar(x: int) -> int:\n"
            "    return x\n",
            encoding="utf-8",
        )
        (self.ws / "broken.py").write_text("def oops(:\n    pass\n", encoding="utf-8")

        reg = ToolRegistry()
        register_builtin_tools(reg, self.ws)
        outline_fn = reg.get("get_py_outline").func

        out = outline_fn(path="sample.py")
        self.assertIn("class Foo (L1-L3)", out)
        self.assertIn("  def method(self, a) (L2-L3)", out)
        self.assertIn("async def bar(x) (L5-L6)", out)

        with self.assertRaises(ToolValidationError):
            outline_fn(path="broken.py")

        with self.assertRaises(PermissionDeniedError):
            outline_fn(path="../../outside.py")


if __name__ == "__main__":
    unittest.main(verbosity=2)
