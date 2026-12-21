from __future__ import annotations

import shlex
import subprocess
from pathlib import Path

SECRET_MARKERS = ("api_key", "password", "secret", "token", "authorization")
ALLOWED_EXECUTABLES = {
    "python", "python3", "pytest", "pip", "pip3",
    "docker", "docker-compose", "compose",
}


class ToolError(RuntimeError):
    pass


def redact(text: str) -> str:
    import re
    text = re.sub(r"(?i)(api[_-]?key|password|secret|token|authorization)\s*[:=]\s*[^\s,;]+", r"\1=<redacted>", text)
    text = re.sub(r"(?i)(--api[-_]key(?:=|\s+))\S+", r"\1<redacted>", text)
    return text


class ToolManager:
    def __init__(self, project_root: str | Path, timeout: int = 60):
        self.project_root = Path(project_root).expanduser().resolve()
        if not self.project_root.is_dir():
            raise ToolError(f"Project root is not a directory: {self.project_root}")
        self.timeout = timeout

    def resolve(self, relative_path: str) -> Path:
        candidate = (self.project_root / relative_path).resolve()
        if candidate != self.project_root and self.project_root not in candidate.parents:
            raise ToolError(f"Path escapes project root: {relative_path}")
        return candidate

    def read_text(self, relative_path: str, max_bytes: int = 1_000_000) -> str:
        path = self.resolve(relative_path)
        if not path.is_file():
            raise ToolError(f"File not found: {relative_path}")
        data = path.read_bytes()[:max_bytes]
        return redact(data.decode("utf-8", errors="replace"))

    def list_files(self, max_files: int = 500) -> list[str]:
        ignored = {".git", ".venv", "venv", "__pycache__", "node_modules", ".tox"}
        result = []
        for path in sorted(self.project_root.rglob("*")):
            if any(part in ignored for part in path.parts):
                continue
            if path.is_file():
                result.append(path.relative_to(self.project_root).as_posix())
                if len(result) >= max_files:
                    break
        return result

    def run(self, command: str) -> tuple[int, str, str]:
        parts = shlex.split(command, posix=True)
        if not parts:
            raise ToolError("Empty command")
        executable = parts[0].replace("\\", "/").rsplit("/", 1)[-1]
        if executable not in ALLOWED_EXECUTABLES:
            raise ToolError(
                f"Executable '{executable}' is not allowed. "
                f"Allowed: {', '.join(sorted(ALLOWED_EXECUTABLES))}"
            )
        try:
            process = subprocess.run(
                parts,
                cwd=self.project_root,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                check=False,
                shell=False,
            )
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return 124, redact(stdout), redact(stderr + "\nCommand timed out")
        return process.returncode, redact(process.stdout), redact(process.stderr)

    def apply_text_patch(self, relative_path: str, old: str | None, new: str) -> str:
        path = self.resolve(relative_path)
        if path.exists():
            current = path.read_text(encoding="utf-8")
            if old is not None:
                if old not in current:
                    raise ToolError(f"Patch target is missing in {relative_path}")
                updated = current.replace(old, new, 1)
            else:
                updated = new
            if updated == current:
                raise ToolError(f"No change needed in {relative_path}")
        else:
            if old is not None:
                raise ToolError(f"Cannot apply patch because {relative_path} does not exist")
            updated = new
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(updated, encoding="utf-8")
        return relative_path
