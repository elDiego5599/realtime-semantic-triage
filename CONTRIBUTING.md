# Contributing

1. Work on a descriptive branch rather than directly on `main`.
2. Verify code and formatting changes locally before opening a pull request:
   - `uv run pytest`
   - `uv run --group retrieval pytest`
   - `uv run ruff check .`
   - `uv run ruff format --check .`
3. Include reproducible evidence in the pull request description:
   - Exact commands executed and observed pass counts.
   - Before/after metrics or sample output for dataset, deduplication, or retrieval changes.
4. Keep raw datasets, model caches, local environment files, and private notes out of commits.
