#!/usr/bin/env bash
set -euo pipefail

# Run the project's CI checks in fix mode.
#
# This script is safe to run locally: ruff will auto-fix issues it can and
# re-format files, then tests and type checking run. It fails fast on the
# first error.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_ROOT}"

echo "==> Running ruff check --fix"
uv run ruff check . --fix

echo "==> Running ruff format"
uv run ruff format .

echo "==> Re-running ruff check after format"
uv run ruff check .

echo "==> Running tests"
uv run pytest tests/unit tests/integration tests/cli

echo "==> Running pyright"
uv run pyright

echo "==> All checks passed"
