"""Progress-aware dead-loop and oscillation detector for agent steps."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set

from .tools import ToolRegistry


@dataclass
class LoopDecision:
    """Decision returned by ProgressLoopGuard for the current step's tool calls."""

    action: str  # "ALLOW", "INTERVENE", "ABORT"
    reason: Optional[str] = None
    injection_prompt: Optional[str] = None


def _canonicalize_args(raw_args: Any) -> str:
    if isinstance(raw_args, dict):
        return json.dumps(raw_args, sort_keys=True, ensure_ascii=False)
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                return json.dumps(parsed, sort_keys=True, ensure_ascii=False)
        except json.JSONDecodeError:
            pass
        return raw_args.strip()
    return str(raw_args)


def compute_call_signature(tool_name: str, raw_args: Any) -> str:
    """Return a stable short SHA-256 signature for (tool_name, canonical_args)."""
    payload = f"{tool_name}::{_canonicalize_args(raw_args)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class ProgressLoopGuard:
    """Detects exact repeats, ABAB ping-pong cycles, and zero-progress stalls."""

    def __init__(self, enabled: bool = True, stall_threshold: int = 4) -> None:
        self.enabled = enabled
        self.stall_threshold = stall_threshold
        self._step_signatures: List[str] = []
        self._seen_read_only_sigs: Set[str] = set()
        self._stall_streak: int = 0
        self.interventions: int = 0

    def check_step(self, tool_calls: Sequence[Dict[str, Any]], registry: ToolRegistry) -> LoopDecision:
        """Evaluate candidate tool calls before execution."""
        if not self.enabled or not tool_calls:
            return LoopDecision(action="ALLOW")

        call_sigs = [
            compute_call_signature(tc.get("name", ""), tc.get("arguments", ""))
            for tc in tool_calls
        ]
        step_sig = "|".join(call_sigs)
        all_read_only = all(
            registry.has(tc.get("name", "")) and registry.get(tc.get("name", "")).read_only
            for tc in tool_calls
        )

        trigger_reason: Optional[str] = None

        # 1. Exact consecutive repeat (>= 2 times)
        if self._step_signatures and self._step_signatures[-1] == step_sig:
            trigger_reason = f"Exact repeated tool signature ({step_sig[:12]}) across consecutive steps"

        # 2. Ping-pong cycle (ABAB over last 4 steps)
        elif len(self._step_signatures) >= 3:
            window = self._step_signatures[-3:] + [step_sig]
            if window[0] == window[2] and window[1] == window[3] and window[0] != window[1]:
                trigger_reason = (
                    f"ABAB ping-pong oscillation ({window[0][:8]} <-> {window[1][:8]})"
                )

        # 3. Zero-progress stall (>= 4 consecutive failed or already-seen read-only steps)
        if trigger_reason is None and all_read_only and step_sig in self._seen_read_only_sigs:
            if self._stall_streak + 1 >= self.stall_threshold:
                trigger_reason = (
                    f"Zero-progress stall across {self._stall_streak + 1} consecutive non-mutating steps"
                )

        self._step_signatures.append(step_sig)
        if all_read_only:
            self._seen_read_only_sigs.add(step_sig)

        if trigger_reason is None:
            return LoopDecision(action="ALLOW")

        return self._trigger(trigger_reason)

    def record_outcome(
        self,
        tool_calls: Sequence[Dict[str, Any]],
        registry: ToolRegistry,
        all_ok: bool,
        had_already_seen_read_only: bool = False,
    ) -> LoopDecision:
        """Update stall streak after tool execution and check for consecutive error stalls."""
        if not self.enabled or not tool_calls:
            return LoopDecision(action="ALLOW")

        all_read_only = all(
            registry.has(tc.get("name", "")) and registry.get(tc.get("name", "")).read_only
            for tc in tool_calls
        )
        if not all_ok or (all_read_only and had_already_seen_read_only):
            self._stall_streak += 1
        else:
            # Successful mutating step or novel read-only inspection counts as progress
            self._stall_streak = 0

        if self._stall_streak >= self.stall_threshold:
            reason = f"Zero-progress stall ({self._stall_streak} consecutive failed/redundant steps)"
            return self._trigger(reason)
        return LoopDecision(action="ALLOW")

    def is_seen_read_only(self, tool_calls: Sequence[Dict[str, Any]], registry: ToolRegistry) -> bool:
        """Check whether step calls are all read-only and already recorded prior to this step."""
        if not tool_calls:
            return False
        all_read_only = all(
            registry.has(tc.get("name", "")) and registry.get(tc.get("name", "")).read_only
            for tc in tool_calls
        )
        if not all_read_only:
            return False
        step_sig = "|".join(
            compute_call_signature(tc.get("name", ""), tc.get("arguments", ""))
            for tc in tool_calls
        )
        return step_sig in self._seen_read_only_sigs

    def _trigger(self, reason: str) -> LoopDecision:
        if self.interventions == 0:
            self.interventions += 1
            self._stall_streak = 0
            prompt = (
                f"[SYSTEM_LOOP_GUARD] Detected non-progressing loop: {reason}. "
                "Do NOT repeat identical tool calls. Change your strategy, examine previous "
                "tool errors or offloaded files carefully, or summarize your current findings."
            )
            return LoopDecision(action="INTERVENE", reason=reason, injection_prompt=prompt)
        return LoopDecision(
            action="ABORT",
            reason=f"Loop persisted after intervention: {reason}",
        )
