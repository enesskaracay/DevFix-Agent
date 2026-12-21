# Development Plan

## 1. Foundation
- Create the Python package, CLI entry point, configuration model, and project documentation.
- Keep runtime dependencies minimal; use the `tomli` backport only on Python 3.10 for TOML metadata analysis.
- Establish a branch and focused test suite before feature expansion.

## 2. Core Architecture
- Add provider-independent LLM interfaces with deterministic local and OpenAI-compatible implementations.
- Add a controlled tool layer that can only inspect files and execute an explicit allowlist of commands inside the selected project root.
- Add diagnostics for Python dependencies, configuration, Docker Compose, and pytest failures.
- Add orchestration for `Analyze -> Investigate -> Diagnose -> Fix -> Verify -> Report`.

## 3. Safety and CLI
- Default to read-only mode.
- Require `--fix` for file changes.
- Scope every path and command to the selected project root.
- Never overwrite a file that contains uncommitted or user-supplied changes without a targeted patch workflow.
- Support plain-text log input, log files, explicit commands, provider configuration, and JSON output.

## 4. Verification
- Unit test providers, tools, diagnostics, orchestration, and CLI behavior.
- Add integration fixtures for missing dependencies, malformed configuration, Docker service failures, and failing tests.
- Add end-to-end CLI tests with fake provider responses.
- Run all tests locally and through GitHub Actions without paid API credentials.

## 5. Documentation and Delivery
- Replace the placeholder README with installation, architecture, usage, and limitations.
- Run tests, inspect the diff, create commits, and open a pull request if repository permissions allow.
