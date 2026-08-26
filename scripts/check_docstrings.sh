#!/usr/bin/env bash
# Docstring style gate: Google-style docstrings via ruff pydocstyle rules.
# Standalone ON PURPOSE - not wired into ci.sh yet.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
exec uv run ruff check src --select D
