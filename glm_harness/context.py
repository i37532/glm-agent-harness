"""Two-stage context compression: disk offload + atomic turn-group compaction."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .config import HarnessConfig

_ENCODING = None
_ENCODING_PROBED = False
_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9_]+|[^\sA-Za-z0-9_\u4e00-\u9fff]")


def _get_tiktoken_encoding():
    global _ENCODING, _ENCODING_PROBED
    if _ENCODING_PROBED:
        return _ENCODING
    _ENCODING_PROBED = True
    try:
        import tiktoken  # type: ignore

        _ENCODING = tiktoken.get_encoding("cl100k_base")
    except Exception:  # noqa: BLE001
        _ENCODING = None
    return _ENCODING


def count_tokens(text: str) -> int:
    """Count tokens using cached cl100k_base with deterministic offline fallback."""
    if not text:
        return 0
    enc = _get_tiktoken_encoding()
    if enc is not None:
        try:
            return len(enc.encode(text, disallowed_special=()))
        except Exception:  # noqa: BLE001
            pass
    # Deterministic fallback when tiktoken cache is unavailable
    tokens = _TOKEN_RE.findall(text)
    return max(1, int(len(tokens) * 1.15))


def count_message_tokens(msg: Dict[str, Any]) -> int:
    """Estimate token count for a single OpenAI/GLM message dict."""
    total = 4
    total += count_tokens(str(msg.get("role", "")))
    content = msg.get("content")
    if content:
        total += count_tokens(str(content))
    if msg.get("tool_calls"):
        total += count_tokens(json.dumps(msg["tool_calls"], ensure_ascii=False))
    if msg.get("tool_call_id"):
        total += count_tokens(str(msg["tool_call_id"]))
    return total


def count_messages_tokens(messages: List[Dict[str, Any]]) -> int:
    """Estimate total tokens across a message list."""
    return sum(count_message_tokens(m) for m in messages)


def _split_atomic_groups(messages: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[str], List[List[Dict[str, Any]]]]:
    """Split messages into fixed prefix, prior summary bodies, and atomic turn groups.

    An assistant message containing `tool_calls` is always kept together with all
    immediately following `role == "tool"` responses so compaction never creates
    orphan `tool_call_id` references.
    """
    first_user_idx = next((i for i, m in enumerate(messages) if m.get("role") == "user"), 0)
    prefix_end = min(len(messages), first_user_idx + 1)
    prefix = [dict(m) for m in messages[:prefix_end]]
    rest = messages[prefix_end:]

    prior_summaries: List[str] = []
    groups: List[List[Dict[str, Any]]] = []
    idx = 0
    while idx < len(rest):
        msg = rest[idx]
        role = msg.get("role")
        content_str = str(msg.get("content") or "")
        if role == "system" and content_str.startswith("<working_state_summary>"):
            prior_summaries.append(content_str)
            idx += 1
            continue

        if role == "assistant" and msg.get("tool_calls"):
            grp = [dict(msg)]
            idx += 1
            while idx < len(rest) and rest[idx].get("role") == "tool":
                grp.append(dict(rest[idx]))
                idx += 1
            groups.append(grp)
        else:
            groups.append([dict(msg)])
            idx += 1

    return prefix, prior_summaries, groups


def _summarize_older_groups(
    prior_summaries: List[str],
    older_groups: List[List[Dict[str, Any]]],
) -> str:
    """Build a compact structured working-state summary from older turn groups."""
    actions: List[str] = []
    errors: List[str] = []
    offload_refs: List[str] = []
    findings: List[str] = []

    for prior in prior_summaries:
        for line in prior.splitlines():
            clean = line.strip()
            if clean.startswith("- "):
                if "[offload]" in clean and clean not in offload_refs:
                    offload_refs.append(clean)
                elif clean not in findings and len(findings) < 6:
                    findings.append(clean)

    offload_re = re.compile(r"\.harness_state/offload/[A-Za-z0-9_.-]+\.txt")

    for grp in older_groups:
        for msg in grp:
            role = msg.get("role")
            content = str(msg.get("content") or "").strip()
            if role == "assistant":
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function", {})
                    name = fn.get("name", "unknown")
                    raw_args = str(fn.get("arguments", ""))
                    short_args = raw_args.replace("\n", " ")[:90]
                    entry = f"- {name}({short_args})"
                    if entry not in actions:
                        actions.append(entry)
                if content and not msg.get("tool_calls"):
                    note = f"- assistant: {content.splitlines()[0][:110]}"
                    if note not in findings:
                        findings.append(note)
            elif role == "tool":
                for ref in offload_re.findall(content):
                    ref_line = f"- [offload] {ref}"
                    if ref_line not in offload_refs:
                        offload_refs.append(ref_line)
                if any(
                    tag in content
                    for tag in (
                        "[ToolValidationError]",
                        "[TransientErrorExhausted]",
                        "[PermissionBlocked]",
                        "[SYSTEM_LOOP_GUARD]",
                        "Error",
                        "Traceback",
                    )
                ):
                    err_line = f"- {content.splitlines()[0][:120]}"
                    if err_line not in errors:
                        errors.append(err_line)
                elif content:
                    obs_line = f"- tool_obs: {content.splitlines()[0][:100]}"
                    if obs_line not in findings:
                        findings.append(obs_line)

    sections = ["<working_state_summary>", "Compacted earlier turn history:"]
    if actions:
        sections.append("Executed Actions:\n" + "\n".join(actions[-8:]))
    if errors:
        sections.append("Errors / Guardrails Encountered:\n" + "\n".join(errors[-5:]))
    if offload_refs:
        sections.append("Offloaded Outputs (use read_file if needed):\n" + "\n".join(offload_refs[-6:]))
    if findings:
        sections.append("Key Notes:\n" + "\n".join(findings[-6:]))
    sections.append("</working_state_summary>")
    return "\n".join(sections)


class ContextManager:
    """Manages Stage-1 disk offloading and Stage-2 rolling atomic compaction."""

    def __init__(self, config: HarnessConfig) -> None:
        self.config = config
        self.tokens_saved_offload: int = 0
        self.tokens_saved_compaction: int = 0
        self.offloaded_count: int = 0
        self.compactions_count: int = 0

    def offload_tool_output(
        self,
        call_id: str,
        output: str,
        source_offload_path: Optional[str] = None,
    ) -> Tuple[str, Optional[Path]]:
        """Stage 1: Persist oversized tool output to disk and inject a compact pointer."""
        if not self.config.enable_context_compression:
            return output, None
        if len(output) <= self.config.max_tool_output_chars:
            return output, None

        total_chars = len(output)
        lines = output.splitlines()
        total_lines = max(1, len(lines))

        if self.config.enable_dynamic_offload_hint:
            # Reserve ~8 chars/line for read_file's "L123: " prefix and stay within 70% of limit
            avg_line_chars = max(20.0, total_chars / total_lines) + 8.0
            safe_chunk_lines = int((self.config.max_tool_output_chars * 0.7) / avg_line_chars)
            safe_chunk_lines = max(3, min(120, safe_chunk_lines, total_lines))
        else:
            safe_chunk_lines = 120

        # Guard against recursive offload-of-offload when reading an already offloaded file
        if source_offload_path and self.config.enable_offload_recursion_guard:
            notice = (
                f"\n...[Already reading offloaded file '{source_offload_path}': requested slice returned "
                f"{total_chars} chars ({total_lines} lines) > limit {self.config.max_tool_output_chars}. "
                f"NOT re-offloaded to prevent recursion. Request <= {safe_chunk_lines} lines per read_file call "
                f"or use search_text]...\n"
            )
            rem_budget = max(120, self.config.max_tool_output_chars - len(notice))
            head_len = int(rem_budget * 0.6)
            tail_len = rem_budget - head_len
            truncated = f"{output[:head_len]}{notice}{output[-tail_len:]}"
            saved = max(0, count_tokens(output) - count_tokens(truncated))
            self.tokens_saved_offload += saved
            return truncated, None

        self.config.ensure_storage_dirs()
        safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", call_id or "tool_out")[:48]
        out_file = self.config.offload_dir / f"{safe_id}.txt"
        out_file.write_text(output, encoding="utf-8")

        try:
            hint_path = out_file.relative_to(self.config.workspace_root).as_posix()
        except ValueError:
            hint_path = f".harness_state/offload/{safe_id}.txt"

        head = output[:600]
        tail = output[-400:]
        if self.config.enable_dynamic_offload_hint:
            hint_clause = (
                f"call read_file(path=\"{hint_path}\", start_line=1, end_line={safe_chunk_lines}) "
                f"(<= {safe_chunk_lines} lines/call) or search_text for details"
            )
        else:
            hint_clause = f"call read_file(path=\"{hint_path}\", start_line=1, end_line=120) for details"
        compact = (
            f"{head}\n"
            f"...[Offloaded {total_chars} chars ({total_lines} lines) to {hint_path} "
            f"— {hint_clause}]...\n"
            f"{tail}"
        )

        saved = max(0, count_tokens(output) - count_tokens(compact))
        self.tokens_saved_offload += saved
        self.offloaded_count += 1
        return compact, out_file

    def compact_context(
        self,
        messages: List[Dict[str, Any]],
        token_budget: Optional[int] = None,
    ) -> Tuple[List[Dict[str, Any]], bool]:
        """Stage 2: Compact older atomic turn groups while keeping recent groups intact."""
        if not self.config.enable_context_compression:
            return messages, False

        budget = token_budget if token_budget is not None else self.config.token_budget
        before_tokens = count_messages_tokens(messages)
        if before_tokens <= budget:
            return messages, False

        prefix, prior_summaries, groups = _split_atomic_groups(messages)
        keep_n = max(1, self.config.keep_recent_groups)
        if len(groups) <= keep_n:
            return messages, False

        older_groups = groups[:-keep_n]
        recent_groups = groups[-keep_n:]
        summary_text = _summarize_older_groups(prior_summaries, older_groups)

        compacted: List[Dict[str, Any]] = list(prefix)
        compacted.append({"role": "system", "content": summary_text})
        for grp in recent_groups:
            compacted.extend(grp)

        after_tokens = count_messages_tokens(compacted)
        self.tokens_saved_compaction += max(0, before_tokens - after_tokens)
        self.compactions_count += 1
        return compacted, True
