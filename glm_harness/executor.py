"""3-tier fault-tolerant tool runtime executor."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

from .config import HarnessConfig
from .tools import (
    PermissionDeniedError,
    ToolRegistry,
    ToolSpec,
    ToolValidationError,
    TransientToolError,
)


@dataclass
class ToolExecResult:
    """Structured outcome of a single tool invocation."""

    call_id: str
    tool_name: str
    ok: bool
    output: str
    error_category: Optional[str] = None
    attempts: int = 1
    latency_ms: float = 0.0
    blocked_for_approval: bool = False
    fatal: bool = False
    canonical_args: Optional[Dict[str, Any]] = None


class ToolExecutor:
    """Executes tool calls with schema validation, exponential backoff retries, and safety blocks."""

    def __init__(self, registry: ToolRegistry, config: HarnessConfig) -> None:
        self.registry = registry
        self.config = config

    async def execute(
        self,
        call_id: str,
        tool_name: str,
        raw_args: str | Dict[str, Any] | None,
    ) -> ToolExecResult:
        t0 = time.perf_counter()

        try:
            spec: ToolSpec = self.registry.get(tool_name)
            validated_args = spec.validate_args(raw_args)
        except ToolValidationError as exc:
            elapsed = (time.perf_counter() - t0) * 1000.0
            if self.config.enable_error_self_heal:
                return ToolExecResult(
                    call_id=call_id,
                    tool_name=tool_name,
                    ok=False,
                    output=f"[ToolValidationError] {exc} Please fix the arguments and retry.",
                    error_category="VALIDATION",
                    attempts=1,
                    latency_ms=elapsed,
                    fatal=False,
                )
            return ToolExecResult(
                call_id=call_id,
                tool_name=tool_name,
                ok=False,
                output=f"[ToolValidationError] {exc}",
                error_category="VALIDATION",
                attempts=1,
                latency_ms=elapsed,
                fatal=True,
            )

        max_attempts = (
            1 + max(0, self.config.max_transient_retries)
            if self.config.enable_error_self_heal
            else 1
        )
        attempts = 0

        for attempt in range(max_attempts):
            attempts = attempt + 1
            try:
                if spec.is_async:
                    coro = spec.func(**validated_args)
                else:
                    coro = asyncio.to_thread(spec.func, **validated_args)
                raw_out = await asyncio.wait_for(coro, timeout=self.config.tool_timeout_sec)
                elapsed = (time.perf_counter() - t0) * 1000.0
                return ToolExecResult(
                    call_id=call_id,
                    tool_name=tool_name,
                    ok=True,
                    output=str(raw_out),
                    error_category=None,
                    attempts=attempts,
                    latency_ms=elapsed,
                    canonical_args=validated_args,
                )
            except asyncio.TimeoutError as exc:
                err: Exception = TransientToolError(
                    f"Tool '{tool_name}' timed out after {self.config.tool_timeout_sec}s"
                )
                err.__cause__ = exc
                if attempt < max_attempts - 1:
                    delay = self.config.retry_base_delay_sec * (2**attempt)
                    await asyncio.sleep(delay)
                    continue
                elapsed = (time.perf_counter() - t0) * 1000.0
                return ToolExecResult(
                    call_id=call_id,
                    tool_name=tool_name,
                    ok=False,
                    output=f"[TransientErrorExhausted] {err}. Choose an alternative approach.",
                    error_category="TRANSIENT_EXHAUSTED",
                    attempts=attempts,
                    latency_ms=elapsed,
                    fatal=not self.config.enable_error_self_heal,
                    canonical_args=validated_args,
                )
            except TransientToolError as exc:
                if attempt < max_attempts - 1:
                    delay = self.config.retry_base_delay_sec * (2**attempt)
                    await asyncio.sleep(delay)
                    continue
                elapsed = (time.perf_counter() - t0) * 1000.0
                return ToolExecResult(
                    call_id=call_id,
                    tool_name=tool_name,
                    ok=False,
                    output=f"[TransientErrorExhausted] {exc}. Choose an alternative approach.",
                    error_category="TRANSIENT_EXHAUSTED",
                    attempts=attempts,
                    latency_ms=elapsed,
                    fatal=not self.config.enable_error_self_heal,
                    canonical_args=validated_args,
                )
            except PermissionDeniedError as exc:
                elapsed = (time.perf_counter() - t0) * 1000.0
                return ToolExecResult(
                    call_id=call_id,
                    tool_name=tool_name,
                    ok=False,
                    output=f"[PermissionBlocked] {exc} Requires human approval before execution.",
                    error_category="PERMISSION_BLOCKED",
                    attempts=attempts,
                    latency_ms=elapsed,
                    blocked_for_approval=True,
                    fatal=False,
                    canonical_args=validated_args,
                )
            except ToolValidationError as exc:
                elapsed = (time.perf_counter() - t0) * 1000.0
                return ToolExecResult(
                    call_id=call_id,
                    tool_name=tool_name,
                    ok=False,
                    output=f"[ToolValidationError] {exc}",
                    error_category="VALIDATION",
                    attempts=attempts,
                    latency_ms=elapsed,
                    fatal=not self.config.enable_error_self_heal,
                    canonical_args=validated_args,
                )
            except Exception as exc:  # noqa: BLE001
                elapsed = (time.perf_counter() - t0) * 1000.0
                return ToolExecResult(
                    call_id=call_id,
                    tool_name=tool_name,
                    ok=False,
                    output=f"[ToolExecutionError] {type(exc).__name__}: {exc}",
                    error_category="UNEXPECTED",
                    attempts=attempts,
                    latency_ms=elapsed,
                    fatal=not self.config.enable_error_self_heal,
                    canonical_args=validated_args,
                )

        elapsed = (time.perf_counter() - t0) * 1000.0
        return ToolExecResult(
            call_id=call_id,
            tool_name=tool_name,
            ok=False,
            output="[ToolExecutionError] Unknown executor fallthrough.",
            error_category="UNEXPECTED",
            attempts=max(1, attempts),
            latency_ms=elapsed,
            fatal=True,
        )
