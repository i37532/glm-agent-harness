"""Model provider abstractions: Zhipu GLM-5 / OpenAI-compatible and scripted simulator."""

from __future__ import annotations

import inspect
import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

from .context import count_messages_tokens, count_tokens

_XML_TOOL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


@dataclass
class ToolCallItem:
    """Normalized tool call emitted by an LLM."""

    id: str
    name: str
    arguments: str


@dataclass
class LLMResponse:
    """Normalized LLM generation response."""

    content: str
    tool_calls: List[ToolCallItem] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    raw_model: str = ""


class LLMProvider(Protocol):
    """Protocol implemented by all model providers."""

    async def generate(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        step_idx: int = 1,
    ) -> LLMResponse:
        ...


def parse_xml_tool_calls(content: str) -> Tuple[str, List[ToolCallItem]]:
    """Fallback parser for <tool_call>{...}</tool_call> tags emitted in plain text."""
    if not content or "<tool_call>" not in content:
        return content, []

    calls: List[ToolCallItem] = []
    for idx, match in enumerate(_XML_TOOL_RE.finditer(content)):
        raw_json = match.group(1)
        try:
            obj = json.loads(raw_json)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        if "function" in obj and isinstance(obj["function"], dict):
            name = str(obj["function"].get("name", ""))
            args = obj["function"].get("arguments", {})
        else:
            name = str(obj.get("name", ""))
            args = obj.get("arguments", {})
        if not name:
            continue
        args_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
        calls.append(ToolCallItem(id=f"xml_call_{idx}_{uuid.uuid4().hex[:6]}", name=name, arguments=args_str))

    if not calls:
        return content, []
    cleaned = _XML_TOOL_RE.sub("", content).strip()
    return cleaned, calls


class OpenAICompatibleProvider:
    """Async OpenAI-compatible client targeting Zhipu BigModel (GLM-5) or vLLM."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://open.bigmodel.cn/api/paas/v4",
        model: str = "glm-5",
        temperature: float = 0.2,
    ) -> None:
        if not api_key:
            raise ValueError(
                "Missing API key. Set ZHIPU_API_KEY (or OPENAI_API_KEY) before calling live models."
            )
        from openai import AsyncOpenAI

        self.model = model
        self.temperature = temperature
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url)

    async def generate(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        step_idx: int = 1,
    ) -> LLMResponse:
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        resp = await self.client.chat.completions.create(**kwargs)
        choice = resp.choices[0]
        msg = choice.message
        content = msg.content or ""

        parsed_calls: List[ToolCallItem] = []
        if getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                parsed_calls.append(
                    ToolCallItem(
                        id=tc.id or f"call_{uuid.uuid4().hex[:8]}",
                        name=tc.function.name,
                        arguments=tc.function.arguments or "{}",
                    )
                )
        else:
            content, parsed_calls = parse_xml_tool_calls(content)

        usage = getattr(resp, "usage", None)
        p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        if p_tok == 0:
            p_tok = count_messages_tokens(messages)
        if c_tok == 0:
            c_tok = count_tokens(content) + sum(count_tokens(c.arguments) for c in parsed_calls)

        return LLMResponse(
            content=content,
            tool_calls=parsed_calls,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            raw_model=getattr(resp, "model", self.model) or self.model,
        )


ScenarioFn = Callable[
    [List[Dict[str, Any]], List[Dict[str, Any]], int],
    LLMResponse | Awaitable[LLMResponse],
]


class ScriptedScenarioProvider:
    """Deterministic scripted provider for reproducible tests and offline fault benchmarks."""

    def __init__(self, handler: ScenarioFn | Sequence[LLMResponse], model: str = "mock-glm-5") -> None:
        self.model = model
        self._handler = handler

    async def generate(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        step_idx: int = 1,
    ) -> LLMResponse:
        if callable(self._handler):
            out = self._handler(messages, tools, step_idx)
            if inspect.isawaitable(out):
                resp = await out
            else:
                resp = out
        else:
            idx = min(max(0, step_idx - 1), len(self._handler) - 1)
            resp = self._handler[idx]

        p_tok = resp.prompt_tokens or count_messages_tokens(messages)
        c_tok = resp.completion_tokens or (
            count_tokens(resp.content)
            + sum(count_tokens(tc.name) + count_tokens(tc.arguments) + 8 for tc in resp.tool_calls)
        )
        return LLMResponse(
            content=resp.content,
            tool_calls=list(resp.tool_calls),
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            raw_model=resp.raw_model or self.model,
        )
