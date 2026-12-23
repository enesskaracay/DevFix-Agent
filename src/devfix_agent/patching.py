from __future__ import annotations

import base64
import difflib
import hashlib
import json
import os
import re
import stat
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from .tools import ToolError, redact

_MAX_FILE_BYTES = 1_000_000
_MAX_PATCH_CHARS = 30_000
_REDACTED_MARKER = re.compile(r"<\s*redacted\s*>", re.IGNORECASE)
_REQUIREMENTS_NAME = re.compile(r"requirements(?:[-_.][^/\\]+)?\.txt", re.IGNORECASE)
_ALLOWED_SUFFIXES = {".py", ".toml", ".cfg", ".ini", ".yaml", ".yml", ".in", ".lock"}
_ALLOWED_NAMES = {"setup.py", "setup.cfg", "pyproject.toml", "pipfile", "dockerfile"}


@dataclass
class PreparedPatch:
    file_path: str
    rationale: str
    original: bytes
    updated: bytes
    original_sha256: str
    updated_sha256: str
    mode: int
    diff: str
    status: str = "proposed"
    message: str = "Preview only; no file was changed."


@dataclass(frozen=True)
class PatchResult:
    file_path: str
    status: str
    message: str


class PatchManager:
    def __init__(self, project_root: Path):
        self.project_root = project_root.resolve()
        self.prepared: list[PreparedPatch] = []
        self.rejections: list[PatchResult] = []
        self.last_batch_id: str | None = None
        self.inspected_files: set[str] = set()

    def record_rejection(self, file_path: Any, reason: str) -> None:
        safe_path = file_path if isinstance(file_path, str) else "(invalid path)"
        self.rejections.append(PatchResult(safe_path[:500], "rejected", redact(reason)))

    def mark_inspected(self, file_path: str) -> None:
        try:
            target = self._target(file_path)
        except ToolError:
            return
        if target.is_file() and not target.is_symlink():
            self.inspected_files.add(target.relative_to(self.project_root).as_posix())

    def prepare(
        self,
        file_path: str,
        old_text: str,
        new_text: str,
        rationale: str,
    ) -> PreparedPatch:
        target = self._target(file_path)
        if target.is_symlink() or not target.is_file():
            raise ToolError("Patch target must be an existing regular file, not a symlink")
        relative = target.relative_to(self.project_root).as_posix()
        if relative not in self.inspected_files:
            raise ToolError("Read the target file with read_file before preparing a patch")
        metadata = target.stat()
        if metadata.st_nlink > 1:
            raise ToolError("Refusing to patch a file with multiple hard links")
        original = target.read_bytes()
        if len(original) > _MAX_FILE_BYTES or b"\0" in original:
            raise ToolError("Patch target is too large or is not a supported text file")
        try:
            content = original.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ToolError("Patch target must be valid UTF-8 text") from exc

        if (
            not isinstance(old_text, str)
            or not old_text
            or len(old_text) > _MAX_PATCH_CHARS
            or not isinstance(new_text, str)
            or len(new_text) > _MAX_PATCH_CHARS
            or not isinstance(rationale, str)
            or not rationale.strip()
            or len(rationale) > 1_000
        ):
            raise ToolError("Patch context, replacement, or rationale is empty or exceeds its size limit")
        if _REDACTED_MARKER.search(old_text) or _REDACTED_MARKER.search(new_text):
            raise ToolError("Patch contains a redaction marker; redacted values must never be written")
        normalized_content, source_offsets = _normalize_newlines_with_offsets(content)
        normalized_old = _normalize_newlines(old_text)
        if normalized_content.count(normalized_old) != 1:
            raise ToolError("Patch context must match exactly once in the current file")

        newline = "\r\n" if "\r\n" in content else "\n"
        normalized_new = new_text.replace("\r\n", "\n").replace("\r", "\n")
        if newline == "\r\n":
            normalized_new = normalized_new.replace("\n", "\r\n")
        match_start = normalized_content.index(normalized_old)
        match_end = match_start + len(normalized_old)
        source_start = source_offsets[match_start]
        source_end = source_offsets[match_end]
        updated_text = content[:source_start] + normalized_new + content[source_end:]
        if updated_text == content:
            raise ToolError("Patch does not change the file")
        updated = updated_text.encode("utf-8")
        if len(updated) > _MAX_FILE_BYTES:
            raise ToolError("Updated file exceeds the maximum supported size")

        if any(item.file_path == relative and item.status == "proposed" for item in self.prepared):
            raise ToolError("Only one AI patch per file can be prepared in a run")
        diff = redact("".join(difflib.unified_diff(
            content.splitlines(keepends=True),
            updated_text.splitlines(keepends=True),
            fromfile=f"a/{relative}",
            tofile=f"b/{relative}",
        )))
        if len(diff) > 10_000:
            diff = diff[:10_000] + "\n...[diff truncated]"
        patch = PreparedPatch(
            file_path=relative,
            rationale=redact(rationale.strip()),
            original=original,
            updated=updated,
            original_sha256=_sha256(original),
            updated_sha256=_sha256(updated),
            mode=stat.S_IMODE(metadata.st_mode),
            diff=diff,
        )
        self.prepared.append(patch)
        return patch

    def apply(self) -> list[PatchResult]:
        pending = [item for item in self.prepared if item.status == "proposed"]
        if not pending:
            return []
        try:
            targets = [(item, self._target(item.file_path)) for item in pending]
            if len({str(target) for _item, target in targets}) != len(targets):
                raise ToolError("A patch batch contains duplicate file targets")
            for item, target in targets:
                self._assert_unchanged(item, target)
            journal_path = self._journal_path(create_parent=True)
            previous_journal = journal_path.read_bytes() if journal_path.exists() else None
            journal = self._read_journal(journal_path)
            if journal.get("owner") != "DevFix Agent":
                raise ToolError("Existing undo journal is not owned by DevFix; refusing to overwrite")
            batch_id = str(uuid.uuid4())
            self.last_batch_id = batch_id
            batch = {
                "id": batch_id,
                "entries": [
                    {
                        "file_path": item.file_path,
                        "original": base64.b64encode(item.original).decode("ascii"),
                        "original_sha256": item.original_sha256,
                        "updated_sha256": item.updated_sha256,
                        "mode": item.mode,
                    }
                    for item in pending
                ],
            }
            journal["batches"].append(batch)
            self._write_journal(journal_path, journal, expected=previous_journal)
        except (OSError, ValueError, ToolError) as exc:
            return self._mark_rejected(pending, redact(str(exc)))

        staged: list[tuple[PreparedPatch, Path]] = []
        replaced: list[PreparedPatch] = []
        try:
            for item, target in targets:
                staged.append((item, self._stage_file(target, item.updated, item.mode)))
            for item, target in targets:
                temp_path = next(path for staged_item, path in staged if staged_item is item)
                self._assert_unchanged(item, target)
                os.replace(temp_path, target)
                replaced.append(item)
        except (OSError, ToolError) as exc:
            rollback_errors = self._restore_after_partial_apply(replaced)
            message = f"Patch batch could not be applied: {redact(str(exc))}"
            if rollback_errors:
                message += "; partial rollback failed: " + "; ".join(rollback_errors)
                return self._mark_failed_partial(pending, message)
            self._remove_journal_batch(journal_path, batch_id)
            return self._mark_rejected(pending, message)
        finally:
            for _item, temp_path in staged:
                try:
                    temp_path.unlink(missing_ok=True)
                except OSError:
                    pass

        results = []
        for item in pending:
            item.status = "applied"
            item.message = "Applied; rollback data was saved in the local DevFix undo journal."
            results.append(PatchResult(item.file_path, item.status, item.message))
        return results

    def undo_latest(self, expected_batch_id: str | None = None) -> list[PatchResult]:
        staged = []
        try:
            journal_path = self._journal_path(create_parent=False)
            if not journal_path.exists():
                return [PatchResult("", "not_found", "No DevFix undo journal was found.")]
            previous_journal = journal_path.read_bytes()
            journal = self._read_journal(journal_path)
            batches = journal["batches"]
            if not batches:
                return [PatchResult("", "not_found", "No DevFix changes are available to undo.")]
            batch = batches[-1]
            if expected_batch_id is not None and batch.get("id") != expected_batch_id:
                return [PatchResult(
                    "",
                    "rollback_conflict",
                    "The latest undo batch no longer belongs to this DevFix run; left unchanged.",
                )]
            targets = []
            for entry in batch["entries"]:
                target = self._target(entry["file_path"])
                current = target.read_bytes()
                if _sha256(current) != entry["updated_sha256"]:
                    return [PatchResult(
                        entry["file_path"],
                        "rollback_conflict",
                        "Current file differs from DevFix's applied version; left unchanged.",
                    )]
                original = base64.b64decode(entry["original"], validate=True)
                if _sha256(original) != entry["original_sha256"]:
                    raise ToolError("Undo journal integrity check failed")
                targets.append((entry, target, current, original))
            staged = []
            for entry, target, current, original in targets:
                staged.append((
                    entry,
                    target,
                    current,
                    original,
                    self._stage_file(target, original, int(entry["mode"])),
                ))
        except (OSError, ValueError, KeyError, TypeError, ToolError) as exc:
            for _entry, _target, _current, _original, temp_path in staged:
                try:
                    temp_path.unlink(missing_ok=True)
                except OSError:
                    pass
            return [PatchResult("", "rollback_conflict", f"Undo was not applied: {redact(str(exc))}")]

        restored = []
        try:
            for entry, target, current, original, temp_path in staged:
                if _sha256(target.read_bytes()) != _sha256(current):
                    raise OSError(f"{entry['file_path']} changed while undo was being prepared")
                os.replace(temp_path, target)
                restored.append((entry, target, current, original))
        except OSError as exc:
            errors = self._restore_partial_undo(restored)
            message = f"Undo could not be completed: {redact(str(exc))}"
            if errors:
                message += "; rollback conflict: " + "; ".join(errors)
            return [PatchResult("", "rollback_conflict", message)]
        finally:
            for _entry, _target, _current, _original, temp_path in staged:
                try:
                    temp_path.unlink(missing_ok=True)
                except OSError:
                    pass

        journal["batches"].pop()
        try:
            self._write_journal(journal_path, journal, expected=previous_journal)
        except OSError as exc:
            return [PatchResult(
                entry["file_path"],
                "undone_journal_error",
                f"Files were restored, but the undo journal could not be updated: {redact(str(exc))}",
            ) for entry, _target, _current, _original, _temp in staged]
        return [
            PatchResult(entry["file_path"], "rolled_back", "Restored the original file content.")
            for entry, _target, _current, _original, _temp in staged
        ]

    def _target(self, relative_path: str) -> Path:
        if (
            not isinstance(relative_path, str)
            or not relative_path
            or len(relative_path) > 500
            or "\\" in relative_path
            or PurePosixPath(relative_path).is_absolute()
            or PureWindowsPath(relative_path).is_absolute()
            or PureWindowsPath(relative_path).drive
            or ".." in PurePosixPath(relative_path).parts
        ):
            raise ToolError("Patch path must be a project-relative path without traversal")
        parts = PurePosixPath(relative_path).parts
        protected_directories = {
            ".devfix-agent",
            ".git",
            ".tox",
            ".venv",
            "__pycache__",
            "env",
            "node_modules",
            "site-packages",
            "venv",
        }
        if any(part.casefold() in protected_directories for part in parts):
            raise ToolError("Virtual environments and internal metadata cannot be AI patch targets")
        path = self.project_root / relative_path
        current = self.project_root
        for part in parts:
            current = current / part
            if current.is_symlink():
                raise ToolError("Symlink patch targets are not allowed")
        resolved = path.resolve()
        if resolved == self.project_root or self.project_root not in resolved.parents:
            raise ToolError("Patch path escapes the selected project root")
        if PurePosixPath(relative_path).name.casefold() == "requirements.md":
            raise ToolError("REQUIREMENTS.md is protected from AI changes")
        basename = PurePosixPath(relative_path).name
        if not (
            basename.casefold() in _ALLOWED_NAMES
            or _REQUIREMENTS_NAME.fullmatch(basename)
            or Path(basename).suffix.casefold() in _ALLOWED_SUFFIXES
        ):
            raise ToolError("Patch target is not an allowed source, manifest, or Compose file")
        if basename.casefold().endswith((".log", ".env", ".env.example")):
            raise ToolError("Logs and environment/secret files cannot be AI patch targets")
        return resolved

    def _journal_path(self, create_parent: bool) -> Path:
        directory = self.project_root / ".devfix-agent"
        if directory.is_symlink():
            raise ToolError("DevFix undo journal directory cannot be a symlink")
        if create_parent:
            directory.mkdir(mode=0o700, exist_ok=True)
        path = directory / "undo.json"
        if path.is_symlink():
            raise ToolError("DevFix undo journal cannot be a symlink")
        return path

    def _read_journal(self, path: Path) -> dict[str, Any]:
        if not path.exists():
            return {"owner": "DevFix Agent", "version": 1, "batches": []}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeError) as exc:
            raise ToolError("DevFix undo journal is invalid; refusing to overwrite it") from exc
        if (
            not isinstance(data, dict)
            or data.get("owner") != "DevFix Agent"
            or data.get("version") != 1
            or not isinstance(data.get("batches"), list)
        ):
            raise ToolError("DevFix undo journal has an unsupported format")
        return data

    def _write_journal(
        self,
        path: Path,
        data: dict[str, Any],
        expected: bytes | None = None,
    ) -> None:
        current = path.read_bytes() if path.exists() else None
        if current != expected:
            raise ToolError("DevFix undo journal changed during the operation; left unchanged")
        encoded = json.dumps(data, ensure_ascii=True, indent=2).encode("utf-8")
        temp = self._stage_file(path, encoded, 0o600)
        try:
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)

    def _stage_file(self, target: Path, data: bytes, mode: int) -> Path:
        descriptor, name = tempfile.mkstemp(prefix=".devfix-", dir=target.parent)
        path = Path(name)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            path.chmod(mode)
            return path
        except OSError:
            path.unlink(missing_ok=True)
            raise

    def _assert_unchanged(self, patch: PreparedPatch, target: Path) -> None:
        current = target.read_bytes()
        if _sha256(current) != patch.original_sha256 or current != patch.original:
            raise ToolError(f"{patch.file_path} changed after the AI patch was prepared")

    def _restore_after_partial_apply(self, patches: list[PreparedPatch]) -> list[str]:
        errors = []
        for patch in reversed(patches):
            try:
                target = self._target(patch.file_path)
                if _sha256(target.read_bytes()) != patch.updated_sha256:
                    errors.append(f"{patch.file_path} changed during rollback")
                    continue
                temp = self._stage_file(target, patch.original, patch.mode)
                try:
                    os.replace(temp, target)
                finally:
                    temp.unlink(missing_ok=True)
            except (OSError, ToolError) as exc:
                errors.append(f"{patch.file_path}: {redact(str(exc))}")
        return errors

    def _restore_partial_undo(
        self,
        restored: list[tuple[dict[str, Any], Path, bytes, bytes]],
    ) -> list[str]:
        errors = []
        for entry, target, applied, original in reversed(restored):
            try:
                if _sha256(target.read_bytes()) != _sha256(original):
                    errors.append(f"{entry['file_path']} changed during undo")
                    continue
                temp = self._stage_file(target, applied, int(entry["mode"]))
                try:
                    os.replace(temp, target)
                finally:
                    temp.unlink(missing_ok=True)
            except (OSError, ValueError) as exc:
                errors.append(f"{entry['file_path']}: {redact(str(exc))}")
        return errors

    def _remove_journal_batch(self, path: Path, batch_id: str) -> None:
        try:
            previous = path.read_bytes()
            journal = self._read_journal(path)
            journal["batches"] = [batch for batch in journal["batches"] if batch["id"] != batch_id]
            self._write_journal(path, journal, expected=previous)
        except (OSError, ValueError, ToolError):
            pass

    @staticmethod
    def _mark_rejected(patches: list[PreparedPatch], message: str) -> list[PatchResult]:
        results = []
        for item in patches:
            item.status = "rejected"
            item.message = message
            results.append(PatchResult(item.file_path, item.status, message))
        return results

    @staticmethod
    def _mark_failed_partial(patches: list[PreparedPatch], message: str) -> list[PatchResult]:
        results = []
        for item in patches:
            item.status = "partial_failure"
            item.message = message
            results.append(PatchResult(item.file_path, item.status, message))
        return results


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _normalize_newlines_with_offsets(text: str) -> tuple[str, list[int]]:
    normalized = []
    offsets = [0]
    index = 0
    while index < len(text):
        if text[index] == "\r":
            if index + 1 < len(text) and text[index + 1] == "\n":
                index += 2
            else:
                index += 1
            normalized.append("\n")
        else:
            normalized.append(text[index])
            index += 1
        offsets.append(index)
    return "".join(normalized), offsets
