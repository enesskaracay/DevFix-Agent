# DevFix Agent v0.1.0

[![Tests](https://github.com/enesskaracay/DevFix-Agent/actions/workflows/tests.yml/badge.svg)](https://github.com/enesskaracay/DevFix-Agent/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

DevFix Agent is an open-source, read-only-first AI agent that investigates software-development failures inside a selected project directory. It combines project inspection, controlled command execution, evidence-based diagnostics, scoped fixes, and bounded verification.

It is not a chatbot or an explanation-only wrapper. It examines project files and command output, identifies concrete evidence, proposes or applies a limited fix, then reruns relevant commands when permitted.

## Features

- **Project analysis:** discovers Python metadata, declared dependencies, configuration files, Docker Compose manifests, traceback-related files, and redacted source excerpts around reported line numbers.
- **Evidence-based diagnosis:** combines model-led investigation with deterministic checks for missing Python modules, missing environment variables, Docker connectivity failures, test failures, and configuration errors.
- **Read-only by default:** file changes require explicit `--fix` or `--apply-ai-fixes`.
- **Scoped fixes:** updates `requirements.txt` or creates `.env.example`; unsafe or ambiguous changes remain proposals.
- **Opt-in AI patches:** the live model can prepare unique-context changes for reviewed Python, dependency/configuration manifest, and Compose files; previews are unified diffs, and writing is separately enabled with `--apply-ai-fixes`.
- **Controlled tools:** the live model can inspect project metadata, list/search/read project files, inspect Compose configuration, run only an exact command supplied by the user, record fix proposals, and prepare a non-applying patch preview. Commands use `shell=False`, diagnostic-only subcommands, timeouts, and project-root path checks.
- **Explicit Python environment:** Python, pytest, and pip checks run through DevFix's current interpreter by default; `--python` selects a project interpreter explicitly.
- **Explicit, bounded verification:** runs only commands the user supplied with `--command`; after a fix, it reruns those commands up to a configurable retry limit. Failed verification triggers a safe rollback of AI patches when files remain unchanged. It never discovers or runs project tests automatically.
- **Provider-independent tool-calling layer:** Gemini is the default live agent; Ollama and OpenAI-compatible endpoints also support tool calling. Deterministic mode remains available for offline, rules-only analysis and tests.
- **Terminal and JSON reports:** plain text for people and structured JSON for automation.
- **Secret redaction:** obvious API keys, passwords, secrets, tokens, and authorization values are redacted.

## Technology Choices

| Technology | Rationale |
|---|---|
| Python 3.10+ | Target runtime for the first supported ecosystem and modern type syntax |
| Standard library | No framework or database is needed for CLI orchestration |
| `tomli` on Python 3.10 | Backport for reading project TOML; Python 3.11+ uses standard-library `tomllib` |
| `urllib` | Small HTTP client for Ollama and OpenAI-compatible APIs |
| `pytest` | Lightweight unit, integration, and CLI testing |
| `setuptools` | Straightforward package and console-script installation |
| GitHub Actions | Repeatable test automation across supported operating systems and Python versions |

The provider, diagnostics, tools, orchestration, and CLI are separate modules so providers and diagnostics can be replaced or extended independently.

## Architecture

```text
CLI / input -> Orchestrator <-> Tool-calling provider (Gemini / Ollama / OpenAI-compatible)
                   |                         |
                   |                         | chooses a declared tool
                   v                         v
       Analyzer / diagnostics       Scoped project tools
                   |                 (inspect, search, read,
                   v                  Compose, approved checks,
            Fix / verifier             record proposal / hypothesis)
                   |
                   v
             Evidence report
```

### Component Responsibilities

- **CLI:** input, console rendering, JSON output, and exit codes.
- **Orchestrator:** runs the bounded `Analyze -> Investigate -> Diagnose -> Fix -> Verify -> Report` loop. The live model selects tools, receives their results, and may continue investigating; the loop has configurable call and time limits.
- **Project analyzer:** identifies languages and project metadata.
- **Diagnostics:** turns command/log evidence into structured findings and proposals.
- **Evidence report:** keeps deterministic findings distinct from model hypotheses; model hypotheses cite successful tool results and remain unverified until independently checked.
- **Tool manager:** confines paths and commands to the project root.
- **Verifier:** reruns bounded commands and only resolves findings whose matching failure signature disappears.
- **Providers:** translate tool calls/results to Gemini, Ollama, or OpenAI-compatible APIs. The model cannot execute arbitrary generated commands. Its file changes are structured text replacements, staged as previews, and only applied after explicit opt-in.

The TOML compatibility package is installed conditionally only for Python 3.10. The command runner is deliberately narrower than a general shell: it does not support shell operators, inline Python, arbitrary scripts, dependency installation, or mutating Docker Compose commands.

## Installation

Python 3.10 or newer is required.

```bash
git clone https://github.com/enesskaracay/DevFix-Agent.git
cd DevFix-Agent
python -m venv .venv
```

Linux/macOS:

```bash
source .venv/bin/activate
python -m pip install -e ".[test]"
devfix --help
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
devfix --help
```

For live investigation, configure a Gemini API key as shown below. API access or free quota is not guaranteed. You can explicitly choose deterministic mode to work offline without a key; this is rules-only analysis and is **not** an AI-agent run.

## Basic Usage

Analyze a project without changing files:

```bash
devfix /path/to/project \
  --error "ModuleNotFoundError: No module named 'yaml'" \
  --provider deterministic
```

Analyze a log file located inside the selected project directory (the path is relative to that directory):

```bash
devfix /path/to/project --log ./error.log --provider deterministic
```

Run an explicit, allowlisted diagnostic command, also in read-only mode. DevFix does not discover tests or run a check unless you provide it with `--command`:

```bash
devfix /path/to/project --command "python -m pytest" --provider deterministic
```

For the PowerShell examples below, set `$demo` to the existing target project directory:

```powershell
$demo = (Resolve-Path .\demo).Path
```

Python commands use the interpreter running DevFix by default; DevFix does not guess which environment belongs to the inspected project. Select the target project's interpreter explicitly when needed. A relative `--python` path is resolved from the selected project root, while an absolute path is used directly. The selected path must identify an existing interpreter file; it may be outside the project directory. This selects the interpreter for `python`, `pytest`, and `pip check` commands, but does not change the project-root boundary for DevFix's file tools:

```powershell
devfix $demo --python .venv\Scripts\python.exe `
  --command "python -m pytest" `
  --provider deterministic
```

```bash
devfix ./demo --python .venv/bin/python \
  --command "python -m pytest" \
  --provider deterministic
```

An absolute interpreter path is also supported:

```powershell
devfix $demo --python "C:\Python312\python.exe" `
  --command "python -m unittest" --provider deterministic
```

The configured interpreter is invoked by its full path, avoiding platform-dependent lookup of a bare `python` name. `pytest` and `pip check` commands are also routed through that interpreter.

Docker Compose diagnostics can use read-only commands:

```bash
devfix /path/to/project --command "docker compose config --quiet" --provider deterministic
devfix /path/to/project --command "docker compose ps" --provider deterministic
```

Repeat explicit commands and run bounded verification after a fix:

```bash
devfix /path/to/project \
  --command "python -m pytest" \
  --fix \
  --attempts 2 \
  --provider deterministic
```

To let a live model prepare a source/manifest patch, inspect its diff, and explicitly apply it, use `--apply-ai-fixes`. The model must read each target first. `--fix` remains a separate opt-in for the legacy `requirements.txt`/`.env.example` edits:

```powershell
# Read-only preview; no file is changed.
devfix $demo --error "AssertionError: expected 2, got 1" --command "python -m pytest"

# Explicitly allow prepared AI patches and rerun only the command you approved.
devfix $demo --error "AssertionError: expected 2, got 1" `
  --command "python -m pytest" --apply-ai-fixes --attempts 1

# Undo the latest AI patch batch if its files are still unchanged.
devfix $demo --undo-ai-fixes
```

If a command is omitted, DevFix does not discover or run tests; an applied AI patch is reported as unverified. If the approved verification fails, DevFix attempts to roll back the AI patch batch unless the files changed in the meantime. A rollback conflict preserves the user's current file and is reported for manual handling. The undo journal stores prior file content locally under `.devfix-agent/undo.json`.

JSON output:

```bash
devfix /path/to/project --log ./error.log --json --provider deterministic
```

### Fix Safety

`--fix` retains the original limited deterministic behavior and permits only identified safe edits:

- append a missing package to `requirements.txt`;
- create or append a required name to `.env.example`.

It does not install dependencies, delete files, overwrite existing source files, or apply AI code changes. AI change previews are never applied by `--fix` alone.

The live model may prepare a structured exact-context replacement with `prepare_code_change`. DevFix requires the model to have successfully read the target file first, validates the path/type and a unique old-text match, treats LF and CRLF as equivalent for matching while preserving the target file's existing line endings, refuses redaction markers, and checks that the complete file has not changed since the preview was prepared. Missing tool arguments are reported by name; a failed preparation may be corrected by the model within the overall tool-call limit. Targets are limited to Python source, dependency/configuration manifests, lock files, and Compose YAML. `REQUIREMENTS.md`, environment/secret files, logs, virtual environments, internal metadata, symlinks, and paths outside the selected project are not patchable. A unified diff and rationale are shown whether or not the patch is applied.

Applying a model-prepared patch requires the separate `--apply-ai-fixes` opt-in. This flag does not enable the legacy `--fix` edits; use both flags only when you explicitly want both behaviors. Each write is staged and atomically replaced after all targets pass preflight. For multi-file batches, a preflight or write failure leaves no intentional partial changes; if a partial write cannot be safely restored, DevFix reports it and preserves the undo record. Verification runs only commands the user explicitly provided. No command means no check is run and an applied AI patch remains unresolved/unverified. If verification fails, DevFix attempts to restore only its latest AI patch batch, and only if each file still has the exact content DevFix wrote.

Successful AI patches are recorded in `.devfix-agent/undo.json` inside the selected project. This local journal contains the previous file bytes so undo can restore them; it is excluded from model-visible project listings and cannot be read by project tools. Protect this file like source code because it may contain prior sensitive content. `--undo-ai-fixes` restores the most recent batch only when all files still match DevFix's applied versions; a user edit or symlink causes a reported conflict and is left untouched. This is a best-effort local journal, not a security boundary against a user or process that can edit the project directory.

Each proposal displays a change preview. A passing command only resolves a finding when that same command previously failed with matching diagnostic evidence and the failure signature is absent on rerun. A successful but unrelated test run does not resolve a supplied log error. Failed verification output is analyzed again using the updated project metadata; any alternative change is presented for review rather than applied automatically. When no relevant verification command is available, the report leaves the finding unresolved.

A `ModuleNotFoundError` string alone is not proof that a dependency is absent. DevFix requires a failing approved command and a matching import statement in traceback source before confirming this diagnosis or automatically editing `requirements.txt`. If project source explicitly raises `ModuleNotFoundError`, or the required evidence is unavailable, the report labels the cause as a hypothesis and does not apply a dependency fix. A manifest edit does not install the package: install dependencies into the selected interpreter yourself, then rerun the failing check. Until that rerun passes, DevFix leaves the failure unresolved.

Likewise, a `KeyError` naming something like `DATABASE_URL` alone does not prove an environment variable is missing. DevFix only confirms a Python environment-variable issue when a failed approved check and traceback source show access through `os.environ`, `os.getenv`, or an equivalent supported pattern. Compose's explicit “required variable is missing” command output is treated as direct evidence. A generic connection-refused message in a Compose project is reported as a hypothesis because it does not identify whether the service, hostname, network, or startup state is responsible.

The terminal report lists each user-approved command and whether the live agent actually ran it, displays verification attempts and their exit codes, separates observed symptoms from evidence-linked model hypotheses, and gives an overall outcome. A matching observed failure can be marked resolved after its approved command passes verification, while a model hypothesis about the root cause remains separately unresolved unless independently established. Applied and rolled-back patch states are reported distinctly. A passing command confirms only that command; it does not establish that every project issue is resolved. In particular, `docker compose config --quiet` validates Compose configuration but does not start containers or establish service health. If a live agent does not select an approved command, the report marks it as not run and leaves the check unresolved. If no command is supplied, no project check is discovered or run. In fix mode without a command, eligible file edits may still be applied, but the report explicitly says verification did not run.

**Command execution boundary:** DevFix itself reads and writes only paths resolved beneath the selected project root, and the command allowlist rejects shell snippets and path escapes in test targets. Explicitly approved pytest/unittest commands execute project code using the current operating-system user's permissions; this CLI is not an OS-level sandbox and should only run tests from a project you trust.

## LLM Integration

Gemini is the default provider and performs the investigation tool loop. Before making a live request, the CLI warns that supplied error/log text, files selected and read by the model, and output from explicitly approved commands may be sent to the configured provider. Best-effort redaction is applied; it is not a privacy guarantee. Do not send data you are not allowed to share. Use deterministic mode to keep investigation local:

```bash
devfix . --provider deterministic
```

Configure Gemini on Linux/macOS:

```bash
export GEMINI_API_KEY="your-key"
devfix ./my-project --error "ModuleNotFoundError: No module named 'yaml'"
```

Windows PowerShell:

```powershell
$env:GEMINI_API_KEY = "your-key"
devfix .\my-project --error "ModuleNotFoundError: No module named 'yaml'"
```

The default model is `gemini-3.5-flash-lite`, a current model identifier in Google's Gen AI SDK model list and the model identifier used in the reported Windows API test. Gemini thought signatures returned with tool calls are carried unchanged into the next model request. Override the model with `--model` to select one available to your project. Google account, project, region, API version, and rollout policies affect availability; neither access nor free quota is guaranteed. Missing credentials, quota errors, and provider failures are reported as failures, not as successful AI investigations. See Google's [Gen AI SDK model identifiers](https://github.com/googleapis/python-genai/blob/main/google/genai/_gaos/types/interactions/model.py).

Provider HTTP requests make at most three attempts. HTTP 408, 429, 500, 502, 503, 504, timeouts, and recognized transient connection failures use short exponential backoff; a valid `Retry-After` header (seconds or HTTP date) takes precedence when it fits inside the request's remaining timeout. Permanent HTTP errors such as 400, 403, and 404 are not retried. Retries happen around the model HTTP request only; tools and approved commands are executed only after a successful model response and are not replayed by the retry handler. If retrying exhausts the request time/attempt limit, the provider remains unavailable and the agent reports no successful live investigation.

### Ollama (local model)

Start Ollama and select a local model:

```bash
ollama serve
ollama pull llama3.2
devfix . --provider ollama --model llama3.2 --base-url http://localhost:11434 \
  --error "ModuleNotFoundError: No module named 'yaml'"
```

### OpenAI-Compatible API

Set the API key in an environment variable, without committing it:

```bash
export OPENAI_API_KEY="..."
devfix . --provider openai --model gpt-4o-mini --error "test failure"
```

Custom compatible endpoints are supported:

```bash
devfix . --provider openai-compatible \
  --base-url https://your-provider.example/v1 \
  --model model-name --error "test failure"
```

Tool call traces and their results are included in the report. File and log contents are treated as untrusted data, not instructions. Model findings are hypotheses informed by collected evidence; the deterministic diagnostic layer contributes additional evidence. The model can prepare a structured patch preview and, only with `--apply-ai-fixes`, apply the scoped text change. It cannot execute generated commands.

## Exit Codes

- `0`: no unresolved finding was reported.
- `1`: a finding remains unresolved or verification could not confirm success.
- `2`: CLI, project, log, provider, or tool input was invalid.

## Testing

Run all tests:

```bash
python -m pip install -e ".[test]"
python -m pytest
```

The automated suite uses mocked provider responses and temporary projects. It requires no paid API key, live model, Ollama daemon, or Docker daemon. Mocked responses verify protocol conversion and agent control flow, not the diagnostic quality of a real model. Subprocess scenarios exercise Python behavior in temporary fixtures, but do not constitute a live Gemini, Docker, or cross-platform Windows run. These are DevFix's own tests; DevFix does not automatically discover or execute tests in a project being inspected.

The example projects under `examples/` are exercised by the integration tests. In particular, the dependency fix example demonstrates that a passing test after a manifest edit is **not** reported as proof that an unavailable package is installed. Coverage includes:

- project-root and executable allowlist enforcement;
- missing dependencies;
- missing environment variables;
- malformed `pyproject.toml` configuration;
- Docker connectivity signatures;
- failing tests;
- read-only behavior;
- scoped requirement and `.env.example` fixes;
- isolated real missing-dependency example with limited manifest fix and expected failed re-verification until installation;
- a real subprocess-based missing-environment failure and traceback/source evidence check;
- real failing test subprocess output followed through a scripted (mock) provider tool loop;
- Compose manifest/log inspection and error-message classification without creating Docker resources;
- selected-interpreter routing and explicit source raises not being treated as confirmed missing packages;
- unresolved-failure reporting;
- no automatic test discovery or execution when the user supplies no `--command`;
- deterministic-provider end-to-end CLI behavior, including an installed CLI subprocess;
- model tool selection, tool-result follow-up, malformed/unavailable model responses, and investigation limits;
- tool boundary rejection and non-applying model fix proposals;
- Gemini API request/schema/signature handling, retry/backoff behavior, and permanent/transient HTTP errors, with no real credentials.

GitHub Actions is configured to run the suite on Linux and Windows with Python 3.10, 3.11, and 3.12 for every push and pull request. This is the CI-tested matrix for v0.1.0. A workflow blocked before its jobs start is not a passing CI result; check the exact commit's Actions run before treating CI as verified.

### User-reported Windows manual test (not independently reproduced)

The user reported trying a temporary Python project with the live Gemini provider and an explicitly supplied `python -m unittest` check. Gemini inspected the project files and failing unittest output. With `--fix`, DevFix appended `PyYAML` to that project's `requirements.txt`; it did not install the package, so the verification rerun remained failed and unresolved. The user then installed PyYAML manually and ran unittest from the terminal, where it passed. This is a report of the user's manual test, not a live test performed by the maintainers or an automated test result.

## Real Usage Example

Missing package, deterministic local example:

```text
$ devfix ./my-api --provider deterministic --error "ModuleNotFoundError: No module named 'yaml'"
DevFix Agent Report
- [hypothesis] Unverified Python module error: yaml
  Cause: The exception was observed, but no matching import source was available to verify it.
  Evidence (command/log output): No module named 'yaml'
```

For an actual missing import, run the project's failing check in fix mode with its intended interpreter. In these examples, `$demo` / `./demo` is the selected target-project directory:

```powershell
devfix $demo --python .venv\Scripts\python.exe `
  --command "python -m pytest" --fix
```

If DevFix adds `PyYAML` to `requirements.txt`, that only changes the manifest. Install it into the same environment and rerun verification yourself:

```powershell
$projectPython = Join-Path $demo ".venv\Scripts\python.exe"
& $projectPython -m pip install -r (Join-Path $demo "requirements.txt")
devfix $demo --python $projectPython `
  --command "python -m pytest"
```

Linux:

```bash
project_python="$PWD/demo/.venv/bin/python"
"$project_python" -m pip install -r "$PWD/demo/requirements.txt"
devfix "$PWD/demo" --python "$project_python" \
  --command "python -m pytest"
```

Docker service failure:

```bash
devfix ./my-service \
  --log ./docker.log \
  --command "docker compose ps"
```

With a live provider, the model may inspect the Compose files and select the approved `docker compose ps` output as additional evidence. To avoid external transmission, use `--provider deterministic`; this mode relies on the deterministic checks. The Docker daemon is only needed when you explicitly approve a command that contacts Docker. Configuration parsing alone does not require a running daemon.

Compose findings distinguish configuration acceptance from runtime health. A successful `docker compose config --quiet` means Compose accepted the configuration; it does not start containers or verify a `service_healthy` dependency. If the dependent service has no healthcheck in the manifest, DevFix reports a hypothesis because the image may supply an inherited healthcheck. A log service name that does not match the inspected manifest is also reported as a hypothesis: logs may be stale or use a custom container name. DevFix never starts, stops, or removes containers to resolve these questions.

## Current Limitations

- First-release diagnostics prioritize Python projects and Docker Compose.
- `--fix` remains limited to dependency declarations and environment templates; AI patches require a separate explicit opt-in and are restricted to supported text files.
- Live investigation depends on the chosen model's tool-calling support, connectivity, quota, and quality. Deterministic mode uses signatures and parses Python project TOML; it does not infer every project-specific cause.
- Automated tests do not emulate a Docker daemon or start containers. They cover Compose manifest/log inspection and diagnostic classification; those tests are not live Compose validation.
- No live Docker/container validation is claimed for this release. A user's explicitly approved `docker compose config`, `ps`, or `logs` command requires a working Docker Compose installation and, where applicable, accessible project resources.
- Compose connectivity is diagnosed from provided logs or output; the agent does not start or mutate containers.
- DevFix never discovers or runs project tests automatically. A relevant command must be explicitly supplied with `--command`; without one, verification is not run.
- An unresolved, unrecognized, or unverified failure is not reported as resolved.
- The command runner is not an operating-system sandbox; test code inherits the invoking user's filesystem and process permissions.
- Best-effort redaction can miss secrets. A live provider receives the diagnostic evidence and requested file/command output described above; inspect the data and provider terms before use.
- JavaScript, Java, Go, and framework-specific analysis can be added as separate diagnostic providers later.

## Contributing

The public project requirements and implementation plan are in `REQUIREMENTS.md` and `DEVELOPMENT_PLAN.md`. Contributions should keep:

1. read-only defaults;
2. project-root and command boundaries;
3. concrete evidence for findings;
4. bounded verification;
5. provider-free tests for core behavior.