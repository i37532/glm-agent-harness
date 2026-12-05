"""GLM-Harness: Lightweight, fault-tolerant Agent Execution Engine for Zhipu GLM-5."""

from .config import HarnessConfig
from .context import ContextManager, count_message_tokens, count_messages_tokens, count_tokens
from .executor import ToolExecResult, ToolExecutor
from .harness import AgentHarness, HarnessRunResult, SessionState
from .loop_guard import LoopDecision, ProgressLoopGuard
from .memory import LongTermMemory, MemoryRecord
from .providers import LLMResponse, OpenAICompatibleProvider, ScriptedScenarioProvider, ToolCallItem
from .tools import (
    PermissionDeniedError,
    ToolRegistry,
    ToolSpec,
    ToolValidationError,
    TransientToolError,
    register_builtin_tools,
    tool,
)

__version__ = "0.1.0"

__all__ = [
    "AgentHarness",
    "ContextManager",
    "HarnessConfig",
    "HarnessRunResult",
    "LLMResponse",
    "LongTermMemory",
    "LoopDecision",
    "MemoryRecord",
    "OpenAICompatibleProvider",
    "PermissionDeniedError",
    "ProgressLoopGuard",
    "ScriptedScenarioProvider",
    "SessionState",
    "ToolCallItem",
    "ToolExecResult",
    "ToolExecutor",
    "ToolRegistry",
    "ToolSpec",
    "ToolValidationError",
    "TransientToolError",
    "count_message_tokens",
    "count_messages_tokens",
    "count_tokens",
    "register_builtin_tools",
    "tool",
]
