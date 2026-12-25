from __future__ import annotations

from pathlib import Path

import pytest

from forge_agent.builtin_tools import (
    Workspace,
    default_tool_registry,
    edit_file_tool,
    list_files_tool,
    read_file_tool,
    run_command_tool,
    search_text_tool,
    write_file_tool,
)
from forge_agent.messages import ToolCall
from forge_agent.tools import ToolCancelledError, ToolContext, ToolError


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text(
        "def main():\n    return 'hello marker'\n", encoding="utf-8"
    )
    (tmp_path / "notes.txt").write_text("first line\nsecond line\n", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("secret-marker", encoding="utf-8")
    return Workspace(tmp_path)


def execute(registry: object, name: str, arguments: str) -> object:
    return registry.execute(  # type: ignore[attr-defined]
        ToolCall(id="call-1", name=name, arguments=arguments)
    )


def test_default_registry_is_read_only(workspace: Workspace) -> None:
    names = [d.name for d in default_tool_registry(workspace).definitions()]

    assert names == ["list_files", "read_file", "search_text"]


def test_workspace_rejects_missing_root(tmp_path: Path) -> None:
    with pytest.raises(ToolError, match="does not exist"):
        Workspace(tmp_path / "missing")


def test_list_files_non_recursive_and_recursive(workspace: Workspace) -> None:
    registry = default_tool_registry(workspace)

    flat = execute(registry, "list_files", "{}")
    nested = execute(registry, "list_files", '{"recursive": true}')

    assert flat.ok  # type: ignore[attr-defined]
    assert "notes.txt" in flat.content  # type: ignore[attr-defined]
    assert "app.py" not in flat.content  # type: ignore[attr-defined]
    assert ".git" not in flat.content  # type: ignore[attr-defined]
    assert "src/app.py" in nested.content  # type: ignore[attr-defined]
    assert "secret-marker" not in nested.content  # type: ignore[attr-defined]


def test_read_file_with_line_numbers_and_range(workspace: Workspace) -> None:
    registry = default_tool_registry(workspace)

    result = execute(registry, "read_file", '{"path": "notes.txt", "start_line": 2}')

    assert result.ok  # type: ignore[attr-defined]
    assert result.content == "2: second line"  # type: ignore[attr-defined]


def test_read_missing_and_binary_and_escape(
    workspace: Workspace, tmp_path: Path
) -> None:
    (tmp_path / "blob.bin").write_bytes(b"\x00\x01\x02")
    registry = default_tool_registry(workspace)

    missing = execute(registry, "read_file", '{"path": "nope.txt"}')
    binary = execute(registry, "read_file", '{"path": "blob.bin"}')
    escape = execute(registry, "read_file", '{"path": "../outside.txt"}')

    for result in (missing, binary, escape):
        assert result.is_error  # type: ignore[attr-defined]
    assert "escapes the workspace" in escape.error  # type: ignore[attr-defined]


def test_search_text_finds_and_misses(workspace: Workspace) -> None:
    registry = default_tool_registry(workspace)

    found = execute(registry, "search_text", '{"query": "MARKER"}')
    missing = execute(registry, "search_text", '{"query": "absent"}')

    assert "src/app.py:2" in found.content  # type: ignore[attr-defined]
    assert "secret-marker" not in found.content  # type: ignore[attr-defined]
    assert missing.content == "No matches for 'absent'."  # type: ignore[attr-defined]


def test_tools_reject_schema_violations(workspace: Workspace) -> None:
    registry = default_tool_registry(workspace)

    result = execute(registry, "read_file", '{"path": 42}')

    assert result.is_error  # type: ignore[attr-defined]
    assert "must be of type string" in result.error  # type: ignore[attr-defined]


def test_individual_tool_factories(workspace: Workspace) -> None:
    assert list_files_tool(workspace).definition.name == "list_files"
    assert read_file_tool(workspace).definition.name == "read_file"
    assert search_text_tool(workspace).definition.name == "search_text"
    assert edit_file_tool(workspace).definition.name == "edit_file"
    assert write_file_tool(workspace).definition.name == "write_file"


def test_edit_tools_only_registered_when_requested(workspace: Workspace) -> None:
    default_names = [d.name for d in default_tool_registry(workspace).definitions()]
    editing_names = [
        d.name
        for d in default_tool_registry(workspace, include_edit=True).definitions()
    ]

    assert "edit_file" not in default_names
    assert editing_names[-2:] == ["edit_file", "write_file"]


def test_edit_file_replaces_one_occurrence(
    workspace: Workspace, tmp_path: Path
) -> None:
    registry = default_tool_registry(workspace, include_edit=True)

    result = execute(
        registry,
        "edit_file",
        '{"path": "notes.txt", "old_text": "first line", "new_text": "changed line"}',
    )

    assert result.ok  # type: ignore[attr-defined]
    assert (tmp_path / "notes.txt").read_text() == "changed line\nsecond line\n"
    assert not list(tmp_path.glob(".*.tmp-*"))


def test_edit_file_missing_or_ambiguous_anchorLeaves_file_unchanged(
    workspace: Workspace, tmp_path: Path
) -> None:
    target = tmp_path / "src" / "app.py"
    original = target.read_text()
    registry = default_tool_registry(workspace, include_edit=True)

    missing = execute(
        registry,
        "edit_file",
        '{"path": "src/app.py", "old_text": "absent", "new_text": "x"}',
    )
    ambiguous = execute(
        registry,
        "edit_file",
        '{"path": "notes.txt", "old_text": "line", "new_text": "x"}',
    )

    assert missing.is_error  # type: ignore[attr-defined]
    assert "not found" in missing.error  # type: ignore[attr-defined]
    assert ambiguous.is_error  # type: ignore[attr-defined]
    assert "occurs 2 times" in ambiguous.error  # type: ignore[attr-defined]
    assert target.read_text() == original


def test_write_file_creates_and_overwrites(
    workspace: Workspace, tmp_path: Path
) -> None:
    registry = default_tool_registry(workspace, include_edit=True)

    created = execute(
        registry,
        "write_file",
        '{"path": "new/dir/file.txt", "content": "hello"}',
    )
    overwritten = execute(
        registry, "write_file", '{"path": "notes.txt", "content": "replaced"}'
    )
    escape = execute(registry, "write_file", '{"path": "../evil.txt", "content": "x"}')

    assert created.ok  # type: ignore[attr-defined]
    assert (tmp_path / "new" / "dir" / "file.txt").read_text() == "hello"
    assert overwritten.ok  # type: ignore[attr-defined]
    assert (tmp_path / "notes.txt").read_text() == "replaced"
    assert escape.is_error  # type: ignore[attr-defined]
    assert not (tmp_path.parent / "evil.txt").exists()


def test_run_tools_only_registered_when_requested(workspace: Workspace) -> None:
    names = [
        d.name for d in default_tool_registry(workspace, include_run=True).definitions()
    ]

    assert names[-1] == "run_command"
    assert run_command_tool(workspace).definition.name == "run_command"


def run_registry(workspace: Workspace) -> object:
    return default_tool_registry(workspace, include_run=True)


def test_run_command_reports_output_and_exit_code(
    workspace: Workspace, tmp_path: Path
) -> None:
    registry = run_registry(workspace)

    ok = execute(registry, "run_command", '{"command": "pwd; echo hello-marker"}')
    failed = execute(registry, "run_command", '{"command": "echo oops; exit 3"}')

    assert ok.ok  # type: ignore[attr-defined]
    assert "exit_code: 0" in ok.content  # type: ignore[attr-defined]
    assert "hello-marker" in ok.content  # type: ignore[attr-defined]
    assert str(tmp_path) in ok.content  # type: ignore[attr-defined]
    assert failed.ok  # type: ignore[attr-defined]
    assert "exit_code: 3" in failed.content  # type: ignore[attr-defined]
    assert "oops" in failed.content  # type: ignore[attr-defined]


def test_run_command_scrubs_secret_env(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FORGE_API_KEY", "super-secret-key")
    monkeypatch.setenv("MY_SECRET_VALUE", "hidden-value")
    registry = run_registry(workspace)

    result = execute(
        registry,
        "run_command",
        '{"command": "echo key=[$FORGE_API_KEY] secret=[$MY_SECRET_VALUE]"}',
    )

    assert "super-secret-key" not in result.content  # type: ignore[attr-defined]
    assert "hidden-value" not in result.content  # type: ignore[attr-defined]


def test_run_command_times_out_and_kills(workspace: Workspace) -> None:
    registry = run_registry(workspace)

    result = execute(
        registry,
        "run_command",
        '{"command": "echo start; sleep 30", "timeout_seconds": 1}',
    )

    assert "timed_out_after: 1s" in result.content  # type: ignore[attr-defined]
    assert "start" in result.content  # type: ignore[attr-defined]


def test_run_command_output_is_capped(workspace: Workspace) -> None:
    registry = run_registry(workspace)

    result = execute(
        registry,
        "run_command",
        '{"command": "python3 -c \\"print(\'x\' * 40000)\\""}',
    )

    assert "characters omitted" in result.content  # type: ignore[attr-defined]
    assert len(result.content) < 20_000  # type: ignore[attr-defined]


def test_run_command_cancelled_context_raises(workspace: Workspace) -> None:
    import threading

    tool = run_command_tool(workspace)
    event = threading.Event()
    event.set()

    with pytest.raises(ToolCancelledError):
        tool.execute({"command": "echo never"}, context=ToolContext(cancel_event=event))
