import os
from pathlib import Path

import pytest

from devfix_agent.patching import PatchManager
from devfix_agent.tools import ToolError, ToolManager


def prepare(manager, path, old="value = 1", new="value = 2"):
    manager.mark_inspected(path)
    return manager.prepare(path, old, new, "Correct the observed value.")


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_patch_applies_with_existing_line_endings_and_builds_unified_diff(tmp_path, newline):
    target = tmp_path / "app.py"
    target.write_bytes(f"value = 1{newline}".encode())
    manager = PatchManager(tmp_path)
    patch = prepare(manager, "app.py")

    results = manager.apply()

    assert target.read_bytes() == f"value = 2{newline}".encode()
    assert patch.status == "applied"
    assert "a/app.py" in patch.diff and "b/app.py" in patch.diff
    assert "-value = 1" in patch.diff and "+value = 2" in patch.diff
    assert results[0].status == "applied"
    assert (tmp_path / ".devfix-agent" / "undo.json").is_file()
    tools = ToolManager(tmp_path)
    assert ".devfix-agent/undo.json" not in tools.list_files()
    with pytest.raises(ToolError, match="undo journal"):
        tools.read_text(".devfix-agent/undo.json")


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_lf_patch_context_matches_and_preserves_file_newlines(tmp_path, newline):
    target = tmp_path / "app.py"
    original = f"def calculate(a, b):{newline}    return a - b{newline}"
    target.write_bytes(original.encode("utf-8"))
    manager = PatchManager(tmp_path)
    manager.mark_inspected("app.py")

    patch = manager.prepare(
        "app.py",
        "def calculate(a, b):\n    return a - b",
        "def calculate(a, b):\n    return a + b",
        "Use addition, as required by the observed test.",
    )

    assert patch.updated.decode("utf-8") == original.replace("a - b", "a + b")
    assert ("\r\n" in patch.updated.decode("utf-8")) is (newline == "\r\n")


def test_line_ending_normalization_does_not_allow_ambiguous_patch_context(tmp_path):
    target = tmp_path / "app.py"
    target.write_bytes(b"value = 1\r\nvalue = 1\r\n")
    manager = PatchManager(tmp_path)
    manager.mark_inspected("app.py")

    with pytest.raises(ToolError, match="match exactly once"):
        manager.prepare("app.py", "value = 1\n", "value = 2\n", "Change a duplicated value.")

    assert target.read_bytes() == b"value = 1\r\nvalue = 1\r\n"


def test_patch_requires_target_to_be_read_first(tmp_path):
    (tmp_path / "app.py").write_text("value = 1\n", encoding="utf-8")
    manager = PatchManager(tmp_path)

    with pytest.raises(ToolError, match="Read the target file"):
        manager.prepare("app.py", "value = 1", "value = 2", "Change it.")


@pytest.mark.parametrize(
    ("path", "old_text", "new_text", "message"),
    [
        ("../outside.py", "x", "y", "project-relative"),
        (r"C:\outside.py", "x", "y", "project-relative"),
        (r"\\server\share\outside.py", "x", "y", "project-relative"),
        ("REQUIREMENTS.md", "x", "y", "protected"),
        ("config.env", "x", "y", "allowed source"),
        (".git/hooks/config.py", "x", "y", "internal metadata"),
        (".venv/lib/site-packages/package.py", "x", "y", "internal metadata"),
        (".devfix-agent/undo.py", "x", "y", "internal metadata"),
        ("app.py", "not present", "value", "match exactly once"),
        ("app.py", "value = 1", "value = <redacted>", "redaction marker"),
    ],
)
def test_invalid_patch_is_rejected_without_writing(tmp_path, path, old_text, new_text, message):
    (tmp_path / "app.py").write_text("value = 1\n", encoding="utf-8")
    manager = PatchManager(tmp_path)
    manager.mark_inspected("app.py")

    with pytest.raises(ToolError, match=message):
        manager.prepare(path, old_text, new_text, "Do not apply unsafe content.")

    assert (tmp_path / "app.py").read_text(encoding="utf-8") == "value = 1\n"


def test_patch_rejects_file_changed_after_preview(tmp_path):
    target = tmp_path / "app.py"
    target.write_text("value = 1\n", encoding="utf-8")
    manager = PatchManager(tmp_path)
    prepare(manager, "app.py")
    target.write_text("value = 3\n", encoding="utf-8")

    result = manager.apply()

    assert target.read_text(encoding="utf-8") == "value = 3\n"
    assert result[0].status == "rejected"
    assert "changed after" in result[0].message


def test_patch_rejects_symlink_target(tmp_path):
    outside = tmp_path.parent / f"{tmp_path.name}-outside.py"
    outside.write_text("value = 1\n", encoding="utf-8")
    link = tmp_path / "linked.py"
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("Symlink creation is unavailable on this platform")
    manager = PatchManager(tmp_path)

    with pytest.raises(ToolError, match="Symlink"):
        manager.prepare("linked.py", "value = 1", "value = 2", "Patch symlink.")

    assert outside.read_text(encoding="utf-8") == "value = 1\n"


def test_patch_refuses_redacted_old_text_and_redacts_secret_in_diff(tmp_path):
    target = tmp_path / "settings.py"
    target.write_text('API_KEY = "secret-value"\nvalue = 1\n', encoding="utf-8")
    manager = PatchManager(tmp_path)
    manager.mark_inspected("settings.py")

    with pytest.raises(ToolError, match="redaction marker"):
        manager.prepare("settings.py", "API_KEY = '<redacted>'", "API_KEY = 'x'", "Bad patch.")

    patch = manager.prepare("settings.py", "value = 1", "value = 2", "Update a value.")
    assert "secret-value" not in patch.diff


def test_multifile_preflight_failure_writes_none_of_the_batch(tmp_path):
    first = tmp_path / "first.py"
    second = tmp_path / "second.py"
    first.write_text("value = 1\n", encoding="utf-8")
    second.write_text("value = 1\n", encoding="utf-8")
    manager = PatchManager(tmp_path)
    prepare(manager, "first.py")
    prepare(manager, "second.py")
    second.write_text("user edit\n", encoding="utf-8")

    results = manager.apply()

    assert first.read_text(encoding="utf-8") == "value = 1\n"
    assert second.read_text(encoding="utf-8") == "user edit\n"
    assert all(item.status == "rejected" for item in results)
    assert not (tmp_path / ".devfix-agent" / "undo.json").exists()


def test_multifile_staging_failure_writes_none_of_the_batch(tmp_path, monkeypatch):
    first = tmp_path / "first.py"
    second = tmp_path / "second.py"
    first.write_text("value = 1\n", encoding="utf-8")
    second.write_text("value = 1\n", encoding="utf-8")
    manager = PatchManager(tmp_path)
    prepare(manager, "first.py")
    prepare(manager, "second.py")
    stage = manager._stage_file

    def fail_on_second(target, data, mode):
        if target.name == "second.py":
            raise OSError("simulated staging failure")
        return stage(target, data, mode)

    monkeypatch.setattr(manager, "_stage_file", fail_on_second)
    results = manager.apply()

    assert first.read_text(encoding="utf-8") == "value = 1\n"
    assert second.read_text(encoding="utf-8") == "value = 1\n"
    assert all(item.status == "rejected" for item in results)


def test_multifile_replace_failure_restores_already_replaced_files(tmp_path, monkeypatch):
    first = tmp_path / "first.py"
    second = tmp_path / "second.py"
    first.write_text("value = 1\n", encoding="utf-8")
    second.write_text("value = 1\n", encoding="utf-8")
    manager = PatchManager(tmp_path)
    prepare(manager, "first.py")
    prepare(manager, "second.py")
    real_replace = os.replace
    failed = False

    def fail_second_replacement(source, destination):
        nonlocal failed
        if Path(destination) == second and Path(source).name.startswith(".devfix-") and not failed:
            failed = True
            raise OSError("simulated atomic replace failure")
        return real_replace(source, destination)

    monkeypatch.setattr("devfix_agent.patching.os.replace", fail_second_replacement)
    results = manager.apply()

    assert first.read_text(encoding="utf-8") == "value = 1\n"
    assert second.read_text(encoding="utf-8") == "value = 1\n"
    assert all(item.status == "rejected" for item in results)
    journal = (tmp_path / ".devfix-agent" / "undo.json").read_text(encoding="utf-8")
    assert '"batches": []' in journal


def test_undo_restores_only_devfix_changes(tmp_path):
    target = tmp_path / "app.py"
    original = b"value = 1\r\n"
    target.write_bytes(original)
    manager = PatchManager(tmp_path)
    prepare(manager, "app.py")
    manager.apply()

    results = manager.undo_latest()

    assert target.read_bytes() == original
    assert results[0].status == "rolled_back"


def test_undo_refuses_to_overwrite_user_change(tmp_path):
    target = tmp_path / "app.py"
    target.write_text("value = 1\n", encoding="utf-8")
    manager = PatchManager(tmp_path)
    prepare(manager, "app.py")
    manager.apply()
    target.write_text("user edit after DevFix\n", encoding="utf-8")

    result = manager.undo_latest()

    assert target.read_text(encoding="utf-8") == "user edit after DevFix\n"
    assert result[0].status == "rollback_conflict"


def test_undo_preflights_all_files_before_restoring_any(tmp_path):
    first = tmp_path / "first.py"
    second = tmp_path / "second.py"
    first.write_text("value = 1\n", encoding="utf-8")
    second.write_text("value = 1\n", encoding="utf-8")
    manager = PatchManager(tmp_path)
    prepare(manager, "first.py")
    prepare(manager, "second.py")
    manager.apply()
    second.write_text("user edit\n", encoding="utf-8")

    result = manager.undo_latest()

    assert first.read_text(encoding="utf-8") == "value = 2\n"
    assert second.read_text(encoding="utf-8") == "user edit\n"
    assert result[0].status == "rollback_conflict"


def test_undo_journal_symlink_is_rejected(tmp_path):
    directory = tmp_path / ".devfix-agent"
    outside = tmp_path.parent / f"{tmp_path.name}-journal"
    outside.mkdir()
    try:
        directory.symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Symlink creation is unavailable on this platform")
    manager = PatchManager(tmp_path)

    result = manager.undo_latest()

    assert result[0].status == "rollback_conflict"
    assert not list(outside.iterdir())
