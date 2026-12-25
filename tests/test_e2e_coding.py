from __future__ import annotations

import importlib.util
from pathlib import Path

from forge_agent.runtime import StopReason
from forge_agent.tools import ToolResultStatus


def load_example() -> object:
    path = Path(__file__).resolve().parent.parent / "examples" / "coding_task.py"
    spec = importlib.util.spec_from_file_location("coding_task_example", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_coding_task_recovers_from_tool_error(tmp_path: Path) -> None:
    example = load_example()

    result, state = example.run_demo(tmp_path)  # type: ignore[attr-defined]

    assert result.stop_reason is StopReason.COMPLETED
    assert result.content == "Fixed the greeting; the program now prints hello."
    # The deliberate read of a missing file became an error tool result...
    statuses = [r.status for r in result.tool_results]
    assert ToolResultStatus.ERROR in statuses
    # ...followed by successful recovery steps.
    assert statuses[-1] is ToolResultStatus.SUCCESS
    assert "exit_code: 0" in result.tool_results[-1].content
    assert "hello" in result.tool_results[-1].content
    assert (tmp_path / "app.py").read_text() == (
        'def greeting():\n    return "hello"\n\n\nprint(greeting())\n'
    )
    roles = [message.role for message in state.messages]
    assert roles[-1] == "assistant"
