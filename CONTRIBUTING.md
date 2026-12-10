# Contributing

## Setup

```powershell
uv sync --extra dev            # Python 3.11+, installs dev tools
cd web; npm ci; cd ..          # dashboard dependencies
pre-commit install             # optional: lint and format on every commit
```

## Before opening a pull request

```powershell
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy src/
uv run pytest -q
cd web; npm run build
```

CI runs the same checks on Python 3.11, 3.12 and 3.13, builds the dashboard and builds and smoke-tests
the Docker image.

## Conventions

* Branches: `feature/<topic>`, `fix/<topic>`. Pull requests target `main`.
* Commits: imperative mood, one logical change each ("Add rate limits to LLM endpoints").
* **Results are evidence.** If a change can move a reported number, re-run `uv run jev-lab --rerun`
  (and `uv run jev-lab-ask-eval` for Ask JEV) and say in the pull request which numbers changed.
  Never edit files under `artifacts/` by hand.
* New endpoints need a Pydantic request model, a test, and an entry in `docs/API.md`.
* Keep the Ask JEV knowledge bases factual and sourced; every reference question needs `key_facts`
  that a correct answer must contain.
