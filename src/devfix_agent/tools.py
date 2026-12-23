from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path

ALLOWED_EXECUTABLES = {
    "python", "python3", "pytest", "pip", "pip3",
    "docker", "docker-compose", "compose",
}


class ToolError(RuntimeError):
    pass


def redact(text: str) -> str:
    import re
    text = re.sub(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+", "Bearer <redacted>", text)
    text = re.sub(
        r"""(?i)(["']?(?:api[_-]?key|access[_-]?key|password|client[_-]?secret|private[_-]?key|secret|token|authorization|credential)["']?\s*[:=]\s*)("[^"]*"|'[^']*'|[^\s,;]+)""",
        r"\1<redacted>",
        text,
    )
    text = re.sub(r"(?i)(https?://)[^/@\s:]+:[^/@\s]+@", r"\1<redacted>@", text)
    text = re.sub(r"(?i)([?&](?:token|api[_-]?key|password|secret)=)[^&\s]+", r"\1<redacted>", text)
    text = re.sub(r"(?i)(--(?:api[-_]?key|access[-_]?key|password|secret|token)(?:=|\s+))\S+", r"\1<redacted>", text)
    text = re.sub(r"\bAKIA[0-9A-Z]{16}\b", "<redacted>", text)
    text = re.sub(r"\bgh[pousr]_[A-Za-z0-9_]{30,}\b", "<redacted>", text)
    text = re.sub(r"\bsk-[A-Za-z0-9_-]{20,}\b", "<redacted>", text)
    text = re.sub(r"\bAIza[0-9A-Za-z_-]{35}\b", "<redacted>", text)
    return text


class ToolManager:
    def __init__(
        self,
        project_root: str | Path,
        timeout: int = 60,
        python_executable: str | Path | None = None,
    ):
        self.project_root = Path(project_root).expanduser().resolve()
        if not self.project_root.is_dir():
            raise ToolError(f"Project root is not a directory: {self.project_root}")
        self.timeout = timeout
        interpreter = Path(
            sys.executable if python_executable is None else python_executable
        ).expanduser()
        if not interpreter.is_absolute():
            interpreter = self.project_root / interpreter
        self.python_executable = Path(os.path.abspath(interpreter))
        if not self.python_executable.is_file():
            raise ToolError(f"Python interpreter was not found: {self.python_executable}")

    def resolve(self, relative_path: str) -> Path:
        candidate = (self.project_root / relative_path).resolve()
        if candidate != self.project_root and self.project_root not in candidate.parents:
            raise ToolError(f"Path escapes project root: {relative_path}")
        return candidate

    def read_text(self, relative_path: str, max_bytes: int = 1_000_000) -> str:
        if ".devfix-agent" in Path(relative_path).parts:
            raise ToolError("DevFix's local undo journal is not available to project tools")
        path = self.resolve(relative_path)
        if not path.is_file():
            raise ToolError(f"File not found: {relative_path}")
        data = path.read_bytes()[:max_bytes]
        return redact(data.decode("utf-8", errors="replace"))

    def list_files(self, relative_path: str = ".", max_files: int = 500) -> list[str]:
        search_root = self.resolve(relative_path)
        if not search_root.is_dir():
            raise ToolError(f"Directory not found: {relative_path}")
        ignored = {".git", ".venv", "venv", "__pycache__", "node_modules", ".tox", ".devfix-agent"}
        result = []
        for path in sorted(search_root.rglob("*")):
            if any(part in ignored for part in path.parts):
                continue
            try:
                resolved = path.resolve()
                if resolved != self.project_root and self.project_root not in resolved.parents:
                    continue
            except OSError:
                continue
            if path.is_file():
                result.append(path.relative_to(self.project_root).as_posix())
                if len(result) >= max_files:
                    break
        return result

    def run(self, command: str) -> tuple[int, str, str]:
        parts = self._split_command(command, windows=os.name == "nt")
        if not parts:
            raise ToolError("Empty command")
        executable = parts[0].replace("\\", "/").rsplit("/", 1)[-1]
        normalized_executable = executable.lower()
        if os.name == "nt":
            normalized_executable = normalized_executable.removesuffix(".exe")
        if normalized_executable not in ALLOWED_EXECUTABLES or "/" in parts[0] or "\\" in parts[0]:
            raise ToolError(
                f"Executable '{executable}' is not allowed. "
                f"Allowed: {', '.join(sorted(ALLOWED_EXECUTABLES))}"
            )
        self._validate_command(normalized_executable, parts[1:])
        if normalized_executable in {"python", "python3"}:
            process_parts = [str(self.python_executable), *parts[1:]]
        elif normalized_executable == "pytest":
            process_parts = [str(self.python_executable), "-m", "pytest", *parts[1:]]
        elif normalized_executable in {"pip", "pip3"}:
            process_parts = [str(self.python_executable), "-m", "pip", *parts[1:]]
        else:
            process_parts = parts
        try:
            process = subprocess.run(
                process_parts,
                cwd=self.project_root,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                check=False,
                shell=False,
            )
        except FileNotFoundError as exc:
            raise ToolError(f"Allowed executable '{executable}' is not installed or not on PATH") from exc
        except PermissionError as exc:
            raise ToolError(f"Permission denied while starting allowed executable '{executable}'") from exc
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return 124, redact(stdout), redact(stderr + "\nCommand timed out")
        return process.returncode, redact(process.stdout), redact(process.stderr)

    @staticmethod
    def _split_command(command: str, windows: bool = False) -> list[str]:
        parts = shlex.split(command, posix=not windows)
        if windows:
            parts = [
                part[1:-1]
                if len(part) >= 2 and part[0] == part[-1] and part[0] in {"'", '"'}
                else part
                for part in parts
            ]
        return parts

    def _validate_command(self, executable: str, arguments: list[str]) -> None:
        """Permit diagnostic/test forms only; never shell snippets or mutating commands."""
        if executable in {"python", "python3"}:
            if len(arguments) < 2 or arguments[0] != "-m":
                raise ToolError("Python commands must use an approved -m module, not scripts or inline code")
            module = arguments[1]
            if module not in {"pytest", "unittest", "pip"}:
                raise ToolError(f"Python module '{module}' is not allowed")
            if module == "pytest":
                self._validate_pytest_arguments(arguments[2:])
            if module == "unittest" and arguments[2:]:
                raise ToolError("Only 'python -m unittest' discovery from the project root is allowed")
            if module == "pip" and arguments[2:] != ["check"]:
                raise ToolError("Only 'python -m pip check' is allowed")
            return
        if executable in {"pytest"}:
            self._validate_pytest_arguments(arguments)
            return
        if executable in {"pip", "pip3"}:
            if arguments != ["check"]:
                raise ToolError("Only 'pip check' is allowed")
            return
        if executable in {"docker", "docker-compose", "compose"}:
            normalized = arguments
            if executable == "docker":
                if not normalized or normalized[0] != "compose":
                    raise ToolError("Only Docker Compose diagnostic commands are allowed")
                normalized = normalized[1:]
            if executable in {"docker-compose", "compose"} and normalized and normalized[0] == "compose":
                normalized = normalized[1:]
            if not normalized or normalized[0] not in {"config", "ps", "logs"}:
                raise ToolError("Only Docker Compose config, ps, and logs commands are allowed")
            if normalized[0] == "config" and any(arg not in {"--quiet", "-q"} for arg in normalized[1:]):
                raise ToolError("Only read-only Docker Compose config options are allowed")
            if normalized[0] == "ps":
                allowed = {"-a", "--all", "--services", "--no-trunc", "--orphans"}
                if any(arg.startswith("-") and arg not in allowed for arg in normalized[1:]):
                    raise ToolError("Unsupported Docker Compose ps option")
            if normalized[0] == "logs":
                allowed_prefixes = ("--tail=", "--since=", "--until=")
                allowed = {"--timestamps", "--no-color"}
                if any(
                    arg.startswith("-")
                    and arg not in allowed
                    and not arg.startswith(allowed_prefixes)
                    for arg in normalized[1:]
                ):
                    raise ToolError("Unsupported Docker Compose logs option")

    def _validate_pytest_arguments(self, arguments: list[str]) -> None:
        allowed_options = {"-q", "-v", "-x", "--tb=short", "--disable-warnings"}
        if any(arg.startswith("-") and arg not in allowed_options for arg in arguments):
            raise ToolError("Unsupported pytest option")
        self._validate_project_paths(
            [arg for arg in arguments if not arg.startswith("-")]
        )

    def _validate_project_paths(self, paths: list[str]) -> None:
        for path in paths:
            if path.startswith("-"):
                continue
            self.resolve(path)

    def apply_text_patch(self, relative_path: str, old: str | None, new: str) -> str:
        path = self.resolve(relative_path)
        if path.exists():
            if old is None:
                raise ToolError(f"Refusing to overwrite existing file: {relative_path}")
            current = path.read_text(encoding="utf-8")
            if old not in current:
                raise ToolError(f"Patch target is missing in {relative_path}")
            updated = current.replace(old, new, 1)
            if updated == current:
                raise ToolError(f"No change needed in {relative_path}")
        else:
            if old is not None:
                raise ToolError(f"Cannot apply patch because {relative_path} does not exist")
            updated = new
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(updated, encoding="utf-8")
        return relative_path
