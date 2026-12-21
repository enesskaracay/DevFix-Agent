import json
from pathlib import Path

from devfix_agent.cli import main


def test_cli_json_missing_dependency(tmp_path, capsys):
    (tmp_path / "requirements.txt").write_text("pytest\n", encoding="utf-8")
    code = main([
        str(tmp_path),
        "--error",
        "ModuleNotFoundError: No module named 'yaml'",
        "--json",
    ])
    payload = json.loads(capsys.readouterr().out)
    assert code == 1
    assert payload["project"] == str(tmp_path.resolve())
    assert payload["findings"]


def test_cli_fix_mode(tmp_path):
    (tmp_path / "requirements.txt").write_text("pytest\n", encoding="utf-8")
    code = main([
        str(tmp_path),
        "--error",
        "No module named 'yaml'",
        "--fix",
        "--attempts",
        "1",
        "--json",
    ])
    assert "yaml" in (tmp_path / "requirements.txt").read_text(encoding="utf-8")
