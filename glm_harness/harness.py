"""Core AgentHarness execution loop with persistence, compaction, recovery, and tracing."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .config import HarnessConfig
from .context import ContextManager, count_messages_tokens
from .executor import ToolExecResult, ToolExecutor
from .loop_guard import ProgressLoopGuard
from .memory import LongTermMemory, MemoryRecord
from .providers import LLMProvider, OpenAICompatibleProvider
from .tools import ToolRegistry, register_builtin_tools


@dataclass
class SessionState:
    """Serializable session state for checkpointing and resume."""

    session_id: str
    task: str
    status: str
    messages: List[Dict[str, Any]]
    steps_used: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    transient_retries: int = 0
    validation_self_heals: int = 0
    loop_interventions: int = 0
    offloaded_count: int = 0
    compactions_count: int = 0
    tokens_saved_offload: int = 0
    tokens_saved_compaction: int = 0
    recalled_memories: List[str] = field(default_factory=list)
    pending_approval_call: Optional[Dict[str, Any]] = None
    error_detail: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)


@dataclass
class HarnessRunResult:
    """Final execution report returned by AgentHarness.run()."""

    session_id: str
    status: str
    final_answer: str
    steps_used: int
    prompt_tokens: int
    completion_tokens: int
    tokens_saved_offload: int
    tokens_saved_compaction: int
    offloaded_count: int
    compactions_count: int
    transient_retries: int
    validation_self_heals: int
    loop_interventions: int
    recalled_memories: List[str]
    trace_path: Path
    session_path: Path
    error_detail: Optional[str] = None


class AgentHarness:
    """Production-oriented ReAct Agent loop with context, memory, tool, and loop guardrails."""

    def __init__(
        self,
        config: HarnessConfig,
        provider: Optional[LLMProvider] = None,
        registry: Optional[ToolRegistry] = None,
        memory: Optional[LongTermMemory] = None,
    ) -> None:
        self.config = config
        self.config.ensure_storage_dirs()

        if registry is None:
            registry = ToolRegistry()
            register_builtin_tools(
                registry,
                config.workspace_root,
                config.storage_dir,
                include_py_outline=config.enable_py_outline,
            )
        self.registry = registry

        self.memory = memory or LongTermMemory(config.memory_path)
        self.executor = ToolExecutor(self.registry, config)
        self.context_manager = ContextManager(config)

        if provider is None:
            if config.provider in ("zhipu", "openai_compat"):
                self.provider: LLMProvider = OpenAICompatibleProvider(
                    api_key=config.api_key or "",
                    base_url=config.base_url,
                    model=config.model,
                )
            else:
                raise ValueError(
                    f"Provider '{config.provider}' requires passing a custom LLMProvider instance."
                )
        else:
            self.provider = provider

    def _build_system_prompt(self, recalled: List[Tuple[MemoryRecord, float]]) -> str:
        lines = [
            "You are GLM-Harness, a disciplined coding and general-purpose autonomous agent.",
            f"Workspace sandbox root: {self.config.workspace_root}",
            "Rules:",
            "1. Inspect files before editing; prefer targeted edits and verify changes with tests or read_file.",
            "2. If a tool output is offloaded to .harness_state/offload/, use read_file with line ranges to inspect details.",
            "3. Fix schema/validation errors carefully when reported; never repeat failing identical calls.",
        ]
        if self.registry.has("get_py_outline"):
            lines.append(
                "4. For large Python files (>150 lines), call get_py_outline first to locate target class/method line ranges, then use read_file on only those needed lines."
            )
        if recalled:
            lines.append("\n<long_term_memory>")
            for rec, score in recalled:
                lines.append(f"- [{rec.slot_key}] (score={score:.2f}): {rec.content}")
            lines.append("</long_term_memory>")
        return "\n".join(lines)

    def _session_path(self, session_id: str) -> Path:
        return self.config.sessions_dir / f"{session_id}.json"

    def _trace_path(self, session_id: str) -> Path:
        return self.config.traces_dir / f"{session_id}.jsonl"

    def _save_session(self, state: SessionState) -> None:
        state.updated_at = time.time()
        self._session_path(state.session_id).write_text(
            json.dumps(asdict(state), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _load_session(self, session_id: str) -> SessionState:
        raw = json.loads(self._session_path(session_id).read_text(encoding="utf-8"))
        return SessionState(**raw)

    def _append_trace(self, session_id: str, record: Dict[str, Any]) -> None:
        path = self._trace_path(session_id)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _sync_context_metrics(self, state: SessionState) -> None:
        state.offloaded_count = self.context_manager.offloaded_count
        state.compactions_count = self.context_manager.compactions_count
        state.tokens_saved_offload = self.context_manager.tokens_saved_offload
        state.tokens_saved_compaction = self.context_manager.tokens_saved_compaction

    def _to_result(self, state: SessionState, final_answer: str) -> HarnessRunResult:
        return HarnessRunResult(
            session_id=state.session_id,
            status=state.status,
            final_answer=final_answer,
            steps_used=state.steps_used,
            prompt_tokens=state.prompt_tokens,
            completion_tokens=state.completion_tokens,
            tokens_saved_offload=state.tokens_saved_offload,
            tokens_saved_compaction=state.tokens_saved_compaction,
            offloaded_count=state.offloaded_count,
            compactions_count=state.compactions_count,
            transient_retries=state.transient_retries,
            validation_self_heals=state.validation_self_heals,
            loop_interventions=state.loop_interventions,
            recalled_memories=list(state.recalled_memories),
            trace_path=self._trace_path(state.session_id),
            session_path=self._session_path(state.session_id),
            error_detail=state.error_detail,
        )

    async def run(
        self,
        task: str,
        session_id: Optional[str] = None,
        resume: bool = False,
        now_ts: Optional[float] = None,
    ) -> HarnessRunResult:
        """Execute or resume a task loop until completion, safety pause, or step limit."""
        sid = session_id or f"sess_{uuid.uuid4().hex[:10]}"
        self.context_manager = ContextManager(self.config)

        if resume and self._session_path(sid).exists():
            state = self._load_session(sid)
            self.context_manager.offloaded_count = state.offloaded_count
            self.context_manager.compactions_count = state.compactions_count
            self.context_manager.tokens_saved_offload = state.tokens_saved_offload
            self.context_manager.tokens_saved_compaction = state.tokens_saved_compaction
            state.status = "RUNNING"
            state.pending_approval_call = None
            state.error_detail = None
            if task:
                state.messages.append({"role": "user", "content": task})
        else:
            recalled: List[Tuple[MemoryRecord, float]] = []
            if self.config.enable_memory:
                recalled = self.memory.recall(
                    task,
                    top_k=3,
                    now_ts=now_ts,
                    filter_conflicts=self.config.enable_memory_conflict_filter,
                )
            sys_prompt = self._build_system_prompt(recalled)
            state = SessionState(
                session_id=sid,
                task=task,
                status="RUNNING",
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": task},
                ],
                recalled_memories=[f"{rec.slot_key}: {rec.content}" for rec, _ in recalled],
            )

        loop_guard = ProgressLoopGuard(enabled=self.config.enable_loop_guard)
        tool_schemas = self.registry.schemas()
        final_answer = ""

        for _ in range(max(1, self.config.max_steps)):
            step_num = state.steps_used + 1

            # Stage-2 rolling context compaction before model invocation
            state.messages, did_compact = self.context_manager.compact_context(state.messages)
            self._sync_context_metrics(state)

            cur_prompt_tokens = count_messages_tokens(state.messages)
            if self.config.enforce_strict_token_limit and cur_prompt_tokens > self.config.token_budget:
                state.status = "CONTEXT_OVERFLOW"
                state.error_detail = (
                    f"Prompt tokens ({cur_prompt_tokens}) exceeded token_budget ({self.config.token_budget})."
                )
                self._append_trace(
                    sid,
                    {
                        "step": step_num,
                        "status": state.status,
                        "prompt_tokens_est": cur_prompt_tokens,
                        "error_detail": state.error_detail,
                    },
                )
                self._save_session(state)
                return self._to_result(state, final_answer)

            resp = await self.provider.generate(state.messages, tool_schemas, step_idx=step_num)
            state.prompt_tokens += resp.prompt_tokens
            state.completion_tokens += resp.completion_tokens
            state.steps_used = step_num

            assistant_msg: Dict[str, Any] = {
                "role": "assistant",
                "content": resp.content or "",
            }
            if resp.tool_calls:
                assistant_msg["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": tc.arguments},
                    }
                    for tc in resp.tool_calls
                ]
            state.messages.append(assistant_msg)

            if not resp.tool_calls:
                state.status = "COMPLETED"
                final_answer = resp.content
                self._append_trace(
                    sid,
                    {
                        "step": step_num,
                        "status": "COMPLETED",
                        "compacted": did_compact,
                        "prompt_tokens": resp.prompt_tokens,
                        "completion_tokens": resp.completion_tokens,
                    },
                )
                self._save_session(state)
                return self._to_result(state, final_answer)

            tc_dicts = [{"name": tc.name, "arguments": tc.arguments} for tc in resp.tool_calls]
            seen_ro_before = loop_guard.is_seen_read_only(tc_dicts, self.registry)
            pre_decision = loop_guard.check_step(tc_dicts, self.registry)

            if pre_decision.action == "ABORT":
                for tc in resp.tool_calls:
                    state.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": f"[SYSTEM_LOOP_ABORT] {pre_decision.reason}",
                        }
                    )
                state.status = "LOOP_ABORTED"
                state.error_detail = pre_decision.reason
                self._append_trace(
                    sid,
                    {
                        "step": step_num,
                        "status": "LOOP_ABORTED",
                        "reason": pre_decision.reason,
                        "tools": [tc.name for tc in resp.tool_calls],
                    },
                )
                self._save_session(state)
                return self._to_result(state, final_answer)

            if pre_decision.action == "INTERVENE":
                state.loop_interventions += 1
                for tc in resp.tool_calls:
                    state.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": pre_decision.injection_prompt or "[SYSTEM_LOOP_GUARD] Change strategy.",
                        }
                    )
                self._append_trace(
                    sid,
                    {
                        "step": step_num,
                        "status": "LOOP_INTERVENE",
                        "reason": pre_decision.reason,
                        "tools": [tc.name for tc in resp.tool_calls],
                    },
                )
                self._save_session(state)
                continue

            step_results: List[ToolExecResult] = []
            blocked_call: Optional[ToolExecResult] = None
            fatal_call: Optional[ToolExecResult] = None

            for idx, tc in enumerate(resp.tool_calls):
                res = await self.executor.execute(tc.id, tc.name, tc.arguments)
                step_results.append(res)
                state.transient_retries += max(0, res.attempts - 1)
                if res.error_category == "VALIDATION":
                    state.validation_self_heals += 1

                source_offload_path: Optional[str] = None
                if tc.name == "read_file" and res.canonical_args and isinstance(res.canonical_args.get("path"), str):
                    raw_path = res.canonical_args["path"]
                    try:
                        candidate = (self.config.workspace_root / raw_path).resolve()
                        if candidate.is_relative_to(self.config.offload_dir.resolve()):
                            source_offload_path = raw_path
                    except OSError:
                        pass

                compact_out, _ = self.context_manager.offload_tool_output(
                    tc.id,
                    res.output,
                    source_offload_path=source_offload_path,
                )
                self._sync_context_metrics(state)
                state.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": compact_out,
                    }
                )

                if res.blocked_for_approval and self.config.enable_approval_pause:
                    blocked_call = res
                    for rem_tc in resp.tool_calls[idx + 1 :]:
                        state.messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": rem_tc.id,
                                "name": rem_tc.name,
                                "content": "[Skipped due to prior PermissionBlocked pause]",
                            }
                        )
                    break

                if res.fatal or (res.blocked_for_approval and not self.config.enable_approval_pause):
                    fatal_call = res
                    for rem_tc in resp.tool_calls[idx + 1 :]:
                        state.messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": rem_tc.id,
                                "name": rem_tc.name,
                                "content": "[Skipped due to fatal tool error]",
                            }
                        )
                    break

            if blocked_call is not None:
                state.status = "PAUSED_FOR_APPROVAL"
                state.pending_approval_call = {
                    "id": blocked_call.call_id,
                    "name": blocked_call.tool_name,
                    "arguments": blocked_call.canonical_args,
                }
                state.error_detail = blocked_call.output
                self._append_trace(
                    sid,
                    {
                        "step": step_num,
                        "status": "PAUSED_FOR_APPROVAL",
                        "tool": blocked_call.tool_name,
                        "error_category": blocked_call.error_category,
                    },
                )
                self._save_session(state)
                return self._to_result(state, final_answer)

            if fatal_call is not None:
                state.status = "FAILED_TOOL_ERROR"
                state.error_detail = fatal_call.output
                self._append_trace(
                    sid,
                    {
                        "step": step_num,
                        "status": "FAILED_TOOL_ERROR",
                        "tool": fatal_call.tool_name,
                        "error_category": fatal_call.error_category,
                    },
                )
                self._save_session(state)
                return self._to_result(state, final_answer)

            post_decision = loop_guard.record_outcome(
                tc_dicts,
                self.registry,
                all_ok=all(r.ok for r in step_results),
                had_already_seen_read_only=seen_ro_before,
            )
            if post_decision.action == "ABORT":
                state.status = "LOOP_ABORTED"
                state.error_detail = post_decision.reason
                self._append_trace(
                    sid,
                    {"step": step_num, "status": "LOOP_ABORTED", "reason": post_decision.reason},
                )
                self._save_session(state)
                return self._to_result(state, final_answer)

            if post_decision.action == "INTERVENE" and post_decision.injection_prompt:
                state.loop_interventions += 1
                state.messages.append({"role": "system", "content": post_decision.injection_prompt})

            self._append_trace(
                sid,
                {
                    "step": step_num,
                    "status": "TOOL_EXECUTED",
                    "compacted": did_compact,
                    "prompt_tokens": resp.prompt_tokens,
                    "completion_tokens": resp.completion_tokens,
                    "tools": [
                        {
                            "name": r.tool_name,
                            "ok": r.ok,
                            "error_category": r.error_category,
                            "attempts": r.attempts,
                            "latency_ms": round(r.latency_ms, 2),
                        }
                        for r in step_results
                    ],
                },
            )
            self._save_session(state)

        state.status = "MAX_STEPS_EXCEEDED"
        state.error_detail = f"Exceeded max_steps={self.config.max_steps}."
        self._save_session(state)
        return self._to_result(state, final_answer)
