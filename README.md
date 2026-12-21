# DevFix Agent

[![Tests](https://github.com/enesskaracay/DevFix-Agent/actions/workflows/tests.yml/badge.svg)](https://github.com/enesskaracay/DevFix-Agent/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

DevFix Agent is an open-source, read-only-first AI agent that investigates software-development failures inside a selected project directory. It combines project inspection, controlled command execution, evidence-based diagnostics, scoped fixes, and bounded verification.

It is not a chatbot or an explanation-only wrapper. It examines project files and command output, identifies concrete evidence, proposes or applies a limited fix, then reruns relevant commands when permitted.

## Features

- **Project analysis:** discovers Python metadata, dependencies, test configuration, Docker files, and relevant project files.
- **Evidence-based diagnosis:** recognizes missing Python modules, missing environment variables, Docker connectivity failures, test failures, and configuration errors.
- **Read-only by default:** file changes require explicit `--fix`.
- **Scoped fixes:** updates `requirements.txt` or creates `.env.example`; unsafe or ambiguous changes remain proposals.
- **Controlled tools:** commands use `shell=False`, an allowlist of executables, a timeout, and a project-root boundary.
- **Bounded verification:** reruns supplied commands or pytest and stops after a configurable retry limit.
- **Provider-independent LLM layer:** deterministic offline provider, Ollama, and OpenAI-compatible HTTP APIs.
- **Terminal and JSON reports:** plain text for people and structured JSON for automation.
- **Secret redaction:** obvious API keys, passwords, secrets, tokens, and authorization values are redacted.

## Technology Choices

| Technology | Rationale |
|---|---|
| Python 3.10+ | Target runtime for the first supported ecosystem and modern type syntax |
| Standard library | No framework or database is needed for CLI orchestration |
| `urllib` | Small HTTP client for Ollama and OpenAI-compatible APIs |
| `pytest` | Lightweight unit, integration, and CLI testing |
| `setuptools` | Straightforward package and console-script installation |
| GitHub Actions | Free, repeatable test automation for Linux/Python |

The provider, diagnostics, tools, orchestration, and CLI are separate modules so providers and diagnostics can be replaced or extended independently.

## Architecture

```text
                +-------------------+
CLI arguments   |  devfix.cli       |
log / command ->|  argument/report  |
                +---------+---------+
                          |
                          v
                +---------+---------+
                |  Agent            |
                |  orchestration    |
                | Analyze ->        |
                | Investigate ->    |
                | Diagnose ->       |
                | Fix -> Verify ->  |
                | Report            |
                +----+----+----+----+
                     |    |    |
          project     |    |    |  LLM summary
          metadata    v    v    v
                +------+ +------+ +----------------+
                |Tools | |Diag  | |LLM providers   |
                |scope | |engine| |Deterministic   |
                |exec  | |rules | |Ollama / OpenAI |
                +------+ +------+ +----------------+
```

### Component Responsibilities

- **CLI:** input, console rendering, JSON output, and exit codes.
- **Orchestrator:** runs the `Analyze -> Investigate -> Diagnose -> Fix -> Verify -> Report` loop.
- **Project analyzer:** identifies languages and project metadata.
- **Diagnostics:** turns command/log evidence into structured findings and proposals.
- **Tool manager:** confines paths and commands to the project root.
- **Providers:** produce optional narratives from collected evidence; they never generate or execute commands.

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
.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
devfix --help
```

Paid API credentials are never required. The default deterministic provider works offline.

## Basic Usage

Analyze a project without changing files:

```bash
devfix /path/to/project \
  --error "ModuleNotFoundError: No module named 'yaml'"
```

Analyze a log file:

```bash
devfix /path/to/project --log ./error.log
```

Run an explicit diagnostic command, also in read-only mode:

```bash
devfix /path/to/project --command "python -m pytest"
```

Repeat commands and run bounded verification after a fix:

```bash
devfix /path/to/project \
  --command "python -m pytest" \
  --fix \
  --attempts 2
```

JSON output:

```bash
devfix /path/to/project --log ./error.log --json
```

### Fix Safety

`--fix` permits only identified safe patches:

- append a missing package to `requirements.txt`;
- create or append a required name to `.env.example`.

It does not install dependencies, delete files, overwrite existing source files, or apply pyproject changes. Those changes remain proposals for manual review.

## LLM Integration

The default provider is deterministic and offline:

```bash
devfix . --provider deterministic
```

### Ollama

Start Ollama and select a local model:

```bash
ollama serve
ollama pull llama3.2
devfix . --provider ollama --model llama3.2 --base-url http://localhost:11434
```

### OpenAI-Compatible API

Set the API key in an environment variable, without committing it:

```bash
export OPENAI_API_KEY="..."
devfix . --provider openai --model gpt-4o-mini
```

Custom compatible endpoints are supported:

```bash
devfix . --provider openai-compatible \
  --base-url https://your-provider.example/v1 \
  --model model-name
```

LLM output is narrative only. It is not treated as evidence or used to generate executable commands.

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

The suite uses a deterministic provider and temporary projects. It requires no paid API key or external service.

Current test categories include:

- project-root and executable allowlist enforcement;
- secret redaction;
- missing dependencies;
- missing environment variables;
- Docker connectivity signatures;
- failing tests;
- read-only behavior;
- scoped requirement fixes;
- unresolved-failure reporting;
- JSON CLI behavior.

GitHub Actions runs the suite on Python 3.10, 3.11, and 3.12 for every push and pull request.

## Real Usage Example

Missing package:

```text
$ devfix ./my-api --error "ModuleNotFoundError: No module named 'yaml'"
DevFix Agent Report
- [confirmed] Missing Python module: yaml
  Cause: The 'yaml' package is not installed or is not declared for the project.
  Evidence (command/log output): No module named 'yaml'
- Proposed fix: Declare yaml in requirements.txt
```

Docker service failure:

```bash
devfix ./my-service \
  --log ./docker.log \
  --command "docker compose ps"
```

The agent will report Docker as the category and include the relevant connection, hostname, or unhealthy-service evidence.

## Current Limitations

- First-release diagnostics prioritize Python projects and Docker Compose.
- Fixes are intentionally limited to low-risk dependency declarations and environment templates.
- The built-in engine uses signatures; it does not infer every project-specific cause.
- Docker daemon availability and containers are not emulated by tests.
- The agent cannot verify a fix unless a relevant allowed command is supplied or pytest is discoverable.
- An unresolved, unrecognized, or unverified failure is not reported as resolved.
- JavaScript, Java, Go, and framework-specific analysis can be added as separate diagnostic providers later.

## Contributing

The public project requirements and implementation plan are in `REQUIREMENTS.md` and `DEVELOPMENT_PLAN.md`. Contributions should keep:

1. read-only defaults;
2. project-root and command boundaries;
3. concrete evidence for findings;
4. bounded verification;
5. provider-free tests for core behavior.