# AGENTS

## Project setup
- Use UV for dependency management and local runs: `uv sync --extra tests`.
- Prefer `uv run ...` for commands so the project environment stays consistent.

## Coding style
- Keep changes small and focused.
- Follow the existing Python style in this repo: Ruff-friendly formatting, 88-character lines, and clean imports.
- Avoid unrelated refactors; if you touch behavior, preserve the current logic unless the task explicitly asks for a change.

## Testing expectations
- Add or update tests for any implementation change.
- For refactors, include tests that confirm behavior is unchanged.
- Use `uv run pytest` (or the relevant test subset) before finishing.

## Common project notes
- Update `pyproject.toml` if a new runtime or test dependency is needed.
- Do not commit generated or cache artifacts.
