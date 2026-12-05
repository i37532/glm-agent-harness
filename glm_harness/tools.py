"""Sandboxed tool schema generation, strict validation, and built-in workspace tools."""

from __future__ import annotations

import asyncio
import inspect
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Type, get_type_hints

from pydantic import BaseModel, ConfigDict, ValidationError, create_model


class TransientToolError(Exception):
    """Retryable transient failure (network glitch, timeout, rate limit)."""


class ToolValidationError(Exception):
    """Non-retryable schema/argument error fed back to the model for self-healing."""


class PermissionDeniedError(Exception):
    """Security guardrail violation requiring human approval or blocking."""


_DANGEROUS_SHELL_PATTERNS = [
    re.compile(r"\brm\s+-[a-z]*[rf][a-z]*\b", re.IGNORECASE),
    re.compile(r"\bdel\s+/[sqf]\b", re.IGNORECASE),
    re.compile(r"\b(rd|rmdir)\s+/s\b", re.IGNORECASE),
    re.compile(r"\bformat\s+[a-z]:", re.IGNORECASE),
    re.compile(r"\b(shutdown|reboot|mkfs)\b", re.IGNORECASE),
    re.compile(r":\(\)\s*\{"),
    re.compile(r"\bgit\s+reset\s+--hard\b", re.IGNORECASE),
    re.compile(r"\bdrop\s+(table|database)\b", re.IGNORECASE),
]


def tool(
    name: Optional[str] = None,
    description: Optional[str] = None,
    read_only: bool = False,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Attach tool registration metadata to a Python function."""

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        setattr(
            func,
            "_tool_meta",
            {
                "name": name or func.__name__,
                "description": (description or inspect.getdoc(func) or func.__name__).strip(),
                "read_only": read_only,
            },
        )
        return func

    return decorator


@dataclass
class ToolSpec:
    """Registered tool specification with Pydantic schema and validator."""

    name: str
    description: str
    read_only: bool
    func: Callable[..., Any]
    args_model: Type[BaseModel]
    is_async: bool

    @classmethod
    def from_callable(
        cls,
        func: Callable[..., Any],
        name: Optional[str] = None,
        description: Optional[str] = None,
        read_only: Optional[bool] = None,
    ) -> "ToolSpec":
        meta = getattr(func, "_tool_meta", {})
        resolved_name = name or meta.get("name") or func.__name__
        resolved_desc = (description or meta.get("description") or inspect.getdoc(func) or resolved_name).strip()
        resolved_ro = meta.get("read_only", False) if read_only is None else read_only

        sig = inspect.signature(func)
        try:
            hints = get_type_hints(func)
        except Exception:
            hints = {}

        fields: Dict[str, Any] = {}
        for param_name, param in sig.parameters.items():
            if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                raise TypeError(f"Tool '{resolved_name}' cannot use *args or **kwargs.")
            annotation = hints.get(param_name, param.annotation)
            if annotation is inspect.Parameter.empty:
                annotation = Any
            default = ... if param.default is inspect.Parameter.empty else param.default
            fields[param_name] = (annotation, default)

        args_model = create_model(
            f"{resolved_name}_Args",
            __config__=ConfigDict(extra="forbid"),
            **fields,
        )
        return cls(
            name=resolved_name,
            description=resolved_desc,
            read_only=bool(resolved_ro),
            func=func,
            args_model=args_model,
            is_async=inspect.iscoroutinefunction(func),
        )

    def to_openai_schema(self) -> Dict[str, Any]:
        """Export OpenAI/GLM-compatible function schema."""
        schema = self.args_model.model_json_schema()
        schema.pop("title", None)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": schema,
            },
        }

    def compact_schema_hint(self) -> str:
        """Return a concise parameter hint for model self-healing messages."""
        props = self.args_model.model_json_schema().get("properties", {})
        required = set(self.args_model.model_json_schema().get("required", []))
        parts = []
        for k, v in props.items():
            typ = v.get("type", "any")
            mark = "*" if k in required else ""
            parts.append(f"{k}{mark}:{typ}")
        return f"{self.name}({', '.join(parts)})"

    def validate_args(self, raw_args: str | Dict[str, Any] | None) -> Dict[str, Any]:
        """Parse raw JSON/dict arguments and validate strictly against Pydantic schema."""
        if raw_args is None or raw_args == "":
            parsed: Any = {}
        elif isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args)
            except json.JSONDecodeError as exc:
                raise ToolValidationError(
                    f"Malformed JSON arguments for '{self.name}': {exc}. "
                    f"Expected schema: {self.compact_schema_hint()}"
                ) from exc
        elif isinstance(raw_args, dict):
            parsed = raw_args
        else:
            raise ToolValidationError(
                f"Arguments for '{self.name}' must be a JSON object or dict, got {type(raw_args).__name__}."
            )

        if not isinstance(parsed, dict):
            raise ToolValidationError(
                f"Arguments for '{self.name}' must decode to a JSON object, got {type(parsed).__name__}. "
                f"Expected schema: {self.compact_schema_hint()}"
            )

        try:
            validated = self.args_model.model_validate(parsed)
        except ValidationError as exc:
            details = "; ".join(
                f"{'.'.join(str(p) for p in err['loc']) or '<root>'}: {err['msg']}"
                for err in exc.errors()
            )
            raise ToolValidationError(
                f"Argument validation failed for '{self.name}': {details}. "
                f"Expected schema: {self.compact_schema_hint()}"
            ) from exc

        return validated.model_dump()


class ToolRegistry:
    """Registry storing validated ToolSpec definitions."""

    def __init__(self) -> None:
        self._tools: Dict[str, ToolSpec] = {}

    def register(
        self,
        func: Callable[..., Any],
        name: Optional[str] = None,
        description: Optional[str] = None,
        read_only: Optional[bool] = None,
    ) -> ToolSpec:
        spec = ToolSpec.from_callable(func, name=name, description=description, read_only=read_only)
        self._tools[spec.name] = spec
        return spec

    def get(self, name: str) -> ToolSpec:
        if name not in self._tools:
            available = ", ".join(sorted(self._tools)) or "<none>"
            raise ToolValidationError(f"Unknown tool '{name}'. Available tools: {available}")
        return self._tools[name]

    def has(self, name: str) -> bool:
        return name in self._tools

    def schemas(self) -> List[Dict[str, Any]]:
        return [spec.to_openai_schema() for spec in self._tools.values()]

    def list_names(self) -> List[str]:
        return list(self._tools.keys())


def _resolve_sandbox_path(
    workspace_root: Path,
    raw_path: str,
    extra_allowed_roots: Optional[List[Path]] = None,
) -> Path:
    root = workspace_root.resolve()
    candidate = (root / raw_path).resolve()
    allowed_roots = [root]
    if extra_allowed_roots:
        allowed_roots.extend(p.resolve() for p in extra_allowed_roots)

    if any(candidate.is_relative_to(allowed) for allowed in allowed_roots):
        return candidate
    raise PermissionDeniedError(
        f"Sandbox escape blocked: path '{raw_path}' resolves to '{candidate}', outside workspace '{root}'."
    )


def register_builtin_tools(
    registry: ToolRegistry,
    workspace_root: Path,
    storage_dir: Optional[Path] = None,
    include_py_outline: bool = True,
) -> None:
    """Register the 7 sandboxed filesystem, AST outline, search, and shell tools."""
    root = Path(workspace_root).resolve()
    offload_root = (Path(storage_dir).resolve() / "offload") if storage_dir else (root / ".harness_state" / "offload")
    extra_roots = [offload_root]

    @tool(
        name="read_file",
        description="Read lines [start_line, end_line] from a file inside the workspace (including .harness_state/offload/).",
        read_only=True,
    )
    def read_file(path: str, start_line: int = 1, end_line: int = 200) -> str:
        if start_line < 1 or end_line < start_line:
            raise ToolValidationError("start_line must be >= 1 and end_line must be >= start_line.")
        target = _resolve_sandbox_path(root, path, extra_allowed_roots=extra_roots)
        if not target.exists():
            raise ToolValidationError(f"File not found: '{path}'. Use list_dir to inspect available files.")
        if target.is_dir():
            raise ToolValidationError(f"Path '{path}' is a directory, not a file. Use list_dir instead.")

        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(lines)
        if total == 0:
            return f"[{path}] (empty file, 0 lines)"
        slice_start = min(start_line - 1, total)
        slice_end = min(end_line, total)
        numbered = [f"L{idx}: {lines[idx - 1]}" for idx in range(slice_start + 1, slice_end + 1)]
        header = f"[{path}] lines {slice_start + 1}-{slice_end} of {total}"
        return header + "\n" + "\n".join(numbered)

    @tool(
        name="write_file",
        description="Create or overwrite a UTF-8 text file inside the workspace.",
        read_only=False,
    )
    def write_file(path: str, content: str) -> str:
        target = _resolve_sandbox_path(root, path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        line_count = len(content.splitlines())
        return f"Wrote {len(content)} chars ({line_count} lines) to '{path}'."

    @tool(
        name="edit_file",
        description="Replace an exact target text block with replacement in an existing workspace file.",
        read_only=False,
    )
    def edit_file(path: str, target: str, replacement: str) -> str:
        file_path = _resolve_sandbox_path(root, path)
        if not file_path.exists() or file_path.is_dir():
            raise ToolValidationError(f"Cannot edit missing file: '{path}'.")
        text = file_path.read_text(encoding="utf-8", errors="replace")
        if target not in text:
            raise ToolValidationError(
                f"Target snippet not found in '{path}'. Call read_file first to copy the exact substring."
            )
        count = text.count(target)
        updated = text.replace(target, replacement)
        file_path.write_text(updated, encoding="utf-8")
        return f"Replaced {count} occurrence(s) in '{path}'."

    @tool(
        name="list_dir",
        description="List files and subdirectories inside a workspace directory.",
        read_only=True,
    )
    def list_dir(path: str = ".") -> str:
        target = _resolve_sandbox_path(root, path)
        if not target.exists():
            raise ToolValidationError(f"Directory not found: '{path}'.")
        if not target.is_dir():
            raise ToolValidationError(f"Path '{path}' is a file, not a directory.")

        entries = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        lines: List[str] = []
        for entry in entries:
            if entry.name in {".git", "__pycache__"}:
                continue
            if entry.is_dir():
                lines.append(f"[DIR]  {entry.name}/")
            else:
                lines.append(f"[FILE] {entry.name} ({entry.stat().st_size}B)")
        return "\n".join(lines) if lines else "(empty directory)"

    @tool(
        name="search_text",
        description="Search for a regex or substring pattern across files in a workspace directory.",
        read_only=True,
    )
    def search_text(pattern: str, path: str = ".") -> str:
        if not pattern:
            raise ToolValidationError("Search pattern cannot be empty.")
        target = _resolve_sandbox_path(root, path)
        if not target.exists():
            raise ToolValidationError(f"Search path not found: '{path}'.")

        try:
            compiled = re.compile(pattern)
        except re.error:
            compiled = re.compile(re.escape(pattern))

        files = [target] if target.is_file() else sorted(p for p in target.rglob("*") if p.is_file())
        matches: List[str] = []
        for file_path in files:
            rel = file_path.relative_to(root).as_posix()
            if any(part in {".git", "__pycache__", ".harness_state"} for part in file_path.parts):
                continue
            try:
                content = file_path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            for line_no, line in enumerate(content.splitlines(), start=1):
                if compiled.search(line):
                    matches.append(f"{rel}:{line_no}: {line.strip()[:160]}")
                    if len(matches) >= 80:
                        matches.append("... (truncated at 80 matches)")
                        return "\n".join(matches)
        return "\n".join(matches) if matches else f"No matches for '{pattern}' in '{path}'."

    @tool(
        name="run_shell",
        description="Execute a shell command inside the workspace sandbox (high-risk destructive commands are blocked).",
        read_only=False,
    )
    async def run_shell(command: str) -> str:
        for pat in _DANGEROUS_SHELL_PATTERNS:
            if pat.search(command):
                raise PermissionDeniedError(
                    f"Blocked high-risk shell command matching '{pat.pattern}': {command}"
                )

        proc = await asyncio.create_subprocess_shell(
            command,
            cwd=str(root),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_b, stderr_b = await proc.communicate()
        except asyncio.CancelledError:
            proc.kill()
            await proc.wait()
            raise

        stdout = stdout_b.decode("utf-8", errors="replace").strip()
        stderr = stderr_b.decode("utf-8", errors="replace").strip()
        parts = [f"exit_code={proc.returncode}"]
        if stdout:
            parts.append(f"stdout:\n{stdout}")
        if stderr:
            parts.append(f"stderr:\n{stderr}")
        return "\n".join(parts)

    @tool(
        name="get_py_outline",
        description="Extract classes, class methods, top-level functions, parameter names, and line ranges from a Python file using AST.",
        read_only=True,
    )
    def get_py_outline(path: str) -> str:
        import ast

        target = _resolve_sandbox_path(root, path)
        if not target.exists() or target.is_dir():
            raise ToolValidationError(f"Python file not found: '{path}'.")
        source = target.read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            raise ToolValidationError(f"SyntaxError parsing '{path}': {exc}") from exc

        def _fmt_sig(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
            kind = "async def" if isinstance(fn_node, ast.AsyncFunctionDef) else "def"
            args = [a.arg for a in fn_node.args.posonlyargs] + [a.arg for a in fn_node.args.args]
            if fn_node.args.vararg:
                args.append(f"*{fn_node.args.vararg.arg}")
            args.extend(a.arg for a in fn_node.args.kwonlyargs)
            if fn_node.args.kwarg:
                args.append(f"**{fn_node.args.kwarg.arg}")
            end_ln = getattr(fn_node, "end_lineno", fn_node.lineno)
            return f"{kind} {fn_node.name}({', '.join(args)}) (L{fn_node.lineno}-L{end_ln})"

        items: List[str] = []
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                end_ln = getattr(node, "end_lineno", node.lineno)
                items.append(f"class {node.name} (L{node.lineno}-L{end_ln})")
                for child in node.body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        items.append(f"  {_fmt_sig(child)}")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                items.append(_fmt_sig(node))
        return "\n".join(items) if items else f"No top-level symbols in '{path}'."

    builtin_fns = [read_file, write_file, edit_file, list_dir, search_text, run_shell]
    if include_py_outline:
        builtin_fns.append(get_py_outline)
    for fn in builtin_fns:
        registry.register(fn)
