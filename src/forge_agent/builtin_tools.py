"""Built-in workspace tools confined to a project root.

Every tool is confined to a :class:`Workspace` root: paths are resolved
(symlinks included) and anything escaping the root is rejected before any
filesystem access.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from forge_agent.tools import (
    FunctionTool,
    Tool,
    ToolError,
    ToolRegistry,
)

MAX_LIST_ENTRIES = 200
MAX_READ_CHARS = 32_000
MAX_READ_BYTES = 256_000
MAX_SEARCH_RESULTS = 100
MAX_SEARCH_FILE_BYTES = 256_000
MAX_LINE_CHARS = 500

_SKIP_DIRS = frozenset(
    {".git", ".hg", ".pytest_cache", ".venv", "__pycache__", "node_modules"}
)


class Workspace:
    """A directory root that tool paths cannot escape."""

    def __init__(self, root: str | Path) -> None:
        resolved = Path(root).expanduser().resolve()
        if not resolved.is_dir():
            raise ToolError(
                f"workspace does not exist or is not a directory: {resolved}"
            )
        self.root = resolved

    def resolve(self, path: str) -> Path:
        candidate = Path(path).expanduser()
        if not candidate.is_absolute():
            candidate = self.root / candidate
        resolved = candidate.resolve()
        if resolved != self.root and self.root not in resolved.parents:
            raise ToolError(f"path escapes the workspace: {path}")
        return resolved

    def relative(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix() or "."

    def read_text(self, path: Path) -> str:
        data = path.read_bytes()
        if len(data) > MAX_READ_BYTES:
            raise ToolError(
                f"file is too large to read ({len(data)} bytes): {self.relative(path)}"
            )
        if b"\x00" in data:
            raise ToolError(f"file appears to be binary: {self.relative(path)}")
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ToolError(
                f"file is not valid UTF-8 text: {self.relative(path)}"
            ) from exc


def _object_schema(
    properties: dict[str, Any], required: Iterable[str] = ()
) -> dict[str, Any]:
    schema: dict[str, Any] = {"type": "object", "properties": properties}
    required_list = list(required)
    if required_list:
        schema["required"] = required_list
    return schema


def list_files_tool(workspace: Workspace) -> FunctionTool:
    """List entries in a workspace directory."""

    def run(arguments: Mapping[str, Any]) -> str:
        target = workspace.resolve(str(arguments.get("path") or "."))
        if not target.exists():
            raise ToolError(f"no such path: {arguments.get('path')}")
        if target.is_file():
            return f"{workspace.relative(target)} ({target.stat().st_size} bytes)"
        recursive = bool(arguments.get("recursive", False))
        lines: list[str] = []
        truncated = False

        def record(entry: Path) -> bool:
            if len(lines) >= MAX_LIST_ENTRIES:
                return False
            suffix = "/" if entry.is_dir() else f" ({entry.stat().st_size} bytes)"
            lines.append(f"{workspace.relative(entry)}{suffix}")
            return True

        if recursive:
            for dirpath, dirnames, filenames in os.walk(target):
                dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
                for name in dirnames:
                    if not record(Path(dirpath) / name):
                        truncated = True
                        break
                if truncated:
                    break
                for name in sorted(filenames):
                    if not record(Path(dirpath) / name):
                        truncated = True
                        break
                if truncated:
                    break
        else:
            for entry in sorted(target.iterdir(), key=lambda p: p.name):
                if entry.name in _SKIP_DIRS and entry.is_dir():
                    continue
                if not record(entry):
                    truncated = True
                    break

        if not lines:
            return "(empty directory)"
        if truncated:
            lines.append(f"… (truncated at {MAX_LIST_ENTRIES} entries)")
        return "\n".join(lines)

    return FunctionTool(
        "list_files",
        run,
        description="List files and directories in the workspace, optionally recursively.",
        parameters=_object_schema(
            {
                "path": {
                    "type": "string",
                    "description": "Directory to list (default '.').",
                },
                "recursive": {
                    "type": "boolean",
                    "description": "List subdirectories too (default false).",
                },
            }
        ),
    )


def read_file_tool(workspace: Workspace) -> FunctionTool:
    """Read a text file from the workspace, with optional line range."""

    def run(arguments: Mapping[str, Any]) -> str:
        target = workspace.resolve(str(arguments["path"]))
        if not target.is_file():
            raise ToolError(f"no such file: {arguments['path']}")
        lines = workspace.read_text(target).splitlines()
        start = int(arguments.get("start_line") or 1)
        end = int(arguments.get("end_line") or len(lines))
        start = max(1, start)
        end = min(len(lines), end)
        if start > end:
            return f"(no lines {start}-{end} in {workspace.relative(target)}; file has {len(lines)} lines)"
        selected = lines[start - 1 : end]
        output_lines: list[str] = []
        total = 0
        truncated = False
        for offset, line in enumerate(selected):
            text = line[:MAX_LINE_CHARS]
            rendered = f"{start + offset}: {text}"
            if total + len(rendered) + 1 > MAX_READ_CHARS:
                truncated = True
                break
            output_lines.append(rendered)
            total += len(rendered) + 1
        result = "\n".join(output_lines) if output_lines else "(empty file)"
        if truncated:
            result += f"\n… (truncated at {MAX_READ_CHARS} characters)"
        return result

    return FunctionTool(
        "read_file",
        run,
        description="Read a UTF-8 text file from the workspace, with line numbers.",
        parameters=_object_schema(
            {
                "path": {
                    "type": "string",
                    "description": "File to read, relative to the workspace.",
                },
                "start_line": {"type": "integer", "minimum": 1},
                "end_line": {"type": "integer", "minimum": 1},
            },
            required=["path"],
        ),
    )


def search_text_tool(workspace: Workspace) -> FunctionTool:
    """Search workspace text files for a literal string."""

    def run(arguments: Mapping[str, Any]) -> str:
        query = str(arguments["query"])
        target = workspace.resolve(str(arguments.get("path") or "."))
        if not target.exists():
            raise ToolError(f"no such path: {arguments.get('path')}")
        case_sensitive = bool(arguments.get("case_sensitive", False))
        needle = query if case_sensitive else query.lower()

        candidates: list[Path] = []
        if target.is_file():
            candidates.append(target)
        else:
            for dirpath, dirnames, filenames in os.walk(target):
                dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
                candidates.extend(Path(dirpath) / name for name in sorted(filenames))

        matches: list[str] = []
        truncated = False
        for candidate in candidates:
            if len(matches) >= MAX_SEARCH_RESULTS:
                truncated = True
                break
            try:
                if candidate.stat().st_size > MAX_SEARCH_FILE_BYTES:
                    continue
                text = candidate.read_bytes().decode("utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            for number, line in enumerate(text.splitlines(), start=1):
                haystack = line if case_sensitive else line.lower()
                if needle in haystack:
                    excerpt = " ".join(line.split())[:200]
                    matches.append(
                        f"{workspace.relative(candidate)}:{number}: {excerpt}"
                    )
                    if len(matches) >= MAX_SEARCH_RESULTS:
                        truncated = True
                        break
            if truncated:
                break

        if not matches:
            return f"No matches for {query!r}."
        result = "\n".join(matches)
        if truncated:
            result += f"\n… (truncated at {MAX_SEARCH_RESULTS} matches)"
        return result

    return FunctionTool(
        "search_text",
        run,
        description="Search workspace files for a literal text string.",
        parameters=_object_schema(
            {
                "query": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Literal text to find.",
                },
                "path": {
                    "type": "string",
                    "description": "File or directory to search (default '.').",
                },
                "case_sensitive": {
                    "type": "boolean",
                    "description": "Match case exactly (default false).",
                },
            },
            required=["query"],
        ),
    )


def _atomic_write(path: Path, content: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex}")
    try:
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def edit_file_tool(workspace: Workspace) -> FunctionTool:
    """Replace one exact occurrence of text in a workspace file."""

    def run(arguments: Mapping[str, Any]) -> str:
        target = workspace.resolve(str(arguments["path"]))
        if not target.is_file():
            raise ToolError(f"no such file: {arguments['path']}")
        old_text = str(arguments["old_text"])
        new_text = str(arguments["new_text"])
        content = workspace.read_text(target)
        occurrences = content.count(old_text)
        if occurrences == 0:
            raise ToolError(
                f"old_text not found in {workspace.relative(target)}; file unchanged"
            )
        if occurrences > 1:
            raise ToolError(
                f"old_text occurs {occurrences} times in "
                f"{workspace.relative(target)}; include more context to pick "
                "one occurrence; file unchanged"
            )
        _atomic_write(target, content.replace(old_text, new_text, 1))
        return f"Updated {workspace.relative(target)}."

    return FunctionTool(
        "edit_file",
        run,
        description="Replace one exact occurrence of old_text with new_text in a file.",
        parameters=_object_schema(
            {
                "path": {"type": "string"},
                "old_text": {"type": "string", "minLength": 1},
                "new_text": {"type": "string"},
            },
            required=["path", "old_text", "new_text"],
        ),
    )


def write_file_tool(workspace: Workspace) -> FunctionTool:
    """Create or overwrite a workspace text file."""

    def run(arguments: Mapping[str, Any]) -> str:
        target = workspace.resolve(str(arguments["path"]))
        content = str(arguments["content"])
        target.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write(target, content)
        return (
            f"Wrote {workspace.relative(target)} "
            f"({len(content.encode('utf-8'))} bytes)."
        )

    return FunctionTool(
        "write_file",
        run,
        description="Create or overwrite a text file in the workspace.",
        parameters=_object_schema(
            {"path": {"type": "string"}, "content": {"type": "string"}},
            required=["path", "content"],
        ),
    )


def default_tool_registry(
    workspace: Workspace | str | Path | None = None,
    *,
    include_edit: bool = False,
) -> ToolRegistry:
    """The built-in tool set for a workspace.

    Read-only tools are always included; editing tools are registered
    only when ``include_edit`` is set.
    """
    ws = (
        workspace
        if isinstance(workspace, Workspace)
        else Workspace(workspace or Path.cwd())
    )
    tools: list[Tool] = [
        list_files_tool(ws),
        read_file_tool(ws),
        search_text_tool(ws),
    ]
    if include_edit:
        tools.extend([edit_file_tool(ws), write_file_tool(ws)])
    return ToolRegistry(tools)


__all__ = [
    "Workspace",
    "default_tool_registry",
    "edit_file_tool",
    "list_files_tool",
    "read_file_tool",
    "search_text_tool",
    "write_file_tool",
]
