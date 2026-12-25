"""End-to-end coding task demo, runnable offline.

A scripted fake provider plays the model: it lists the workspace, tries to
read a file that does not exist (a tool error the runtime feeds back), reads
the real file, fixes it with ``edit_file``, runs it with ``run_command``,
and answers. The edit/run tools are registered here because the demo opts
in, exactly like ``forge chat --enable-edit --enable-run``.

Run it with:  uv run python examples/coding_task.py
"""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

from forge_agent.builtin_tools import Workspace, default_tool_registry
from forge_agent.messages import ToolCall
from forge_agent.providers.fake import FakeProvider, text_response, tool_call_response
from forge_agent.runtime import AgentRuntime, SessionState, StopReason, TurnResult


def scripted_provider() -> FakeProvider:
    return FakeProvider(
        [
            tool_call_response(
                [ToolCall(id="call-1", name="list_files", arguments="{}")]
            ),
            tool_call_response(
                [
                    ToolCall(
                        id="call-2",
                        name="read_file",
                        arguments='{"path": "missing.py"}',
                    )
                ]
            ),
            tool_call_response(
                [
                    ToolCall(
                        id="call-3",
                        name="read_file",
                        arguments='{"path": "app.py"}',
                    )
                ]
            ),
            tool_call_response(
                [
                    ToolCall(
                        id="call-4",
                        name="edit_file",
                        arguments=(
                            '{"path": "app.py", "old_text": "return \\"HELLO\\"",'
                            ' "new_text": "return \\"hello\\""}'
                        ),
                    )
                ]
            ),
            tool_call_response(
                [
                    ToolCall(
                        id="call-5",
                        name="run_command",
                        arguments='{"command": "python3 app.py"}',
                    )
                ]
            ),
            text_response("Fixed the greeting; the program now prints hello."),
        ]
    )


def run_demo(root: Path) -> tuple[TurnResult, SessionState]:
    root.mkdir(parents=True, exist_ok=True)
    (root / "app.py").write_text(
        'def greeting():\n    return "HELLO"\n\n\nprint(greeting())\n',
        encoding="utf-8",
    )
    workspace = Workspace(root)
    runtime = AgentRuntime(
        scripted_provider(),
        "demo-model",
        system_prompt="You are a coding agent.",
        tools=default_tool_registry(workspace, include_edit=True, include_run=True),
        max_steps=10,
    )
    state = runtime.start_session()
    result = runtime.run_turn(state, "Fix app.py so it prints hello")
    return result, state


def main() -> None:
    with TemporaryDirectory(prefix="forge-demo-") as tmp:
        result, state = run_demo(Path(tmp))
        assert result.stop_reason is StopReason.COMPLETED, result.stop_reason
        for message in state.messages:
            if message.role == "tool":
                print(f"[tool:{message.name}] {message.content}")
        print(f"[assistant] {result.content}")
        print(f"[app.py] {(Path(tmp) / 'app.py').read_text().strip()}")
        print("demo OK")


if __name__ == "__main__":
    main()
