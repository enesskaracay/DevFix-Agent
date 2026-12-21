from pathlib import Path

import pytest

from devfix_agent.tools import ToolError, ToolManager, redact


def test_project_root_scope(tmp_path):
    tools = ToolManager(tmp_path)
    outside = tmp_path.parent / "outside.txt"
    outside.write_text("no", encoding="utf-8")
    with pytest.raises(ToolError):
        tools.read_text("../outside.txt")


def test_disallowed_command(tmp_path):
    tools = ToolManager(tmp_path)
    with pytest.raises(ToolError):
        tools.run("rm -rf /")


def test_redact_secrets():
    text = "API_KEY=abc123 password: hunter2 --token xyz"
    redacted = redact(text)
    assert "abc123" not in redacted
    assert "hunter2" not in redacted
    assert "<redacted>" in redacted
