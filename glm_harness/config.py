"""Configuration dataclasses for GLM-Harness."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class HarnessConfig:
    """Runtime, provider, context, and safety guardrail settings."""

    provider: str = "zhipu"  # "zhipu", "openai_compat", or "mock"
    model: str = "glm-5"
    base_url: str = "https://open.bigmodel.cn/api/paas/v4"
    api_key: Optional[str] = None

    workspace_root: Path = field(default_factory=lambda: Path.cwd())
    storage_dir: Optional[Path] = None

    max_steps: int = 15
    token_budget: int = 4000
    keep_recent_groups: int = 3
    max_tool_output_chars: int = 8000
    enable_dynamic_offload_hint: bool = True
    enable_offload_recursion_guard: bool = True
    enable_py_outline: bool = True

    tool_timeout_sec: float = 10.0
    max_transient_retries: int = 2
    retry_base_delay_sec: float = 0.2

    enable_context_compression: bool = True
    enable_error_self_heal: bool = True
    enable_loop_guard: bool = True
    enable_memory: bool = True
    enable_memory_conflict_filter: bool = True
    enable_approval_pause: bool = True
    enforce_strict_token_limit: bool = False

    def __post_init__(self) -> None:
        self.workspace_root = Path(self.workspace_root).resolve()
        if self.storage_dir is None:
            self.storage_dir = self.workspace_root / ".harness_state"
        else:
            self.storage_dir = Path(self.storage_dir).resolve()

        if self.api_key is None:
            self.api_key = os.getenv("ZHIPU_API_KEY") or os.getenv("OPENAI_API_KEY")

    @property
    def sessions_dir(self) -> Path:
        assert self.storage_dir is not None
        return self.storage_dir / "sessions"

    @property
    def traces_dir(self) -> Path:
        assert self.storage_dir is not None
        return self.storage_dir / "traces"

    @property
    def offload_dir(self) -> Path:
        assert self.storage_dir is not None
        return self.storage_dir / "offload"

    @property
    def memory_path(self) -> Path:
        assert self.storage_dir is not None
        return self.storage_dir / "memory.json"

    def ensure_storage_dirs(self) -> None:
        """Create session, trace, and offload directories if absent."""
        assert self.storage_dir is not None
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        self.offload_dir.mkdir(parents=True, exist_ok=True)
