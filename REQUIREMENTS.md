# DevFix Agent Requirements

## Functional Requirements

1. The agent shall analyze a user-selected project directory.
2. The agent shall identify Python project metadata, dependencies, configuration files, and relevant source files.
3. The agent shall accept direct error text or a log file and combine it with command output.
4. The agent shall diagnose missing dependencies, invalid configuration, Docker Compose failures, and test failures.
5. The agent shall distinguish confirmed findings from hypotheses.
6. Each finding shall include concrete evidence.
7. The agent shall propose a scoped fix and describe affected files before applying it.
8. The agent shall default to read-only mode.
9. The agent shall apply changes only when the user explicitly enables fix mode.
10. The agent shall run only explicitly allowed commands and shall not execute model-generated shell commands.
11. The agent shall verify fixes by rerunning a relevant command.
12. The agent shall stop after a bounded number of verification attempts.
13. The agent shall never report an unverified issue as resolved.
14. The agent shall keep file and command access within the selected project root.
15. The agent shall redact obvious secrets from reports and logs.

## Provider Requirements

1. Ollama shall be supported through its local HTTP API.
2. OpenAI-compatible APIs shall be supported through an HTTP interface.
3. A deterministic provider shall be available for offline tests.
4. No provider shall require paid API credentials for the test suite.

## Quality Requirements

1. The implementation shall use a modular Python architecture.
2. Unit and integration tests shall not require Docker or network access.
3. End-to-end tests shall exercise the CLI using the deterministic provider.
4. GitHub Actions shall run tests on supported Python versions.
5. Public APIs shall expose types and structured results.
