---
name: validate
description: Run the Python validation gate (ruff check, ruff format --check, pytest) and report the results without fixing anything. Use when asked to validate, lint, verify, or run tests.
---

# Validate (Python)

Run the repository's Python validation gate and report results. Do not edit files unless asked.

```bash
uv run ruff check app tests scripts
uv run ruff format --check app tests scripts
uv run pytest
```

If `uv` is unavailable, run the matching executables from the active virtual environment.

Report:

1. **Lint (`ruff check`)** — pass/fail with each finding (`file:line`, rule, message).
2. **Format (`ruff format --check`)** — pass/fail with files needing formatting.
3. **Tests (`pytest`)** — pass/fail/skip counts and full assertion output for any failure.

Notes:

- Default tests need no GPU, no network, and no model download (use fake `Decoder` and `Phonemizer` doubles).
- If `app/` or `tests/` does not exist yet (mid-rebuild), report explicitly which paths are missing instead of claiming a silent pass.
