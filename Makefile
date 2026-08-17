# Convenience wrappers around the uv workflow. uv must be on PATH.
#
# NOTE: uv cannot default `uv sync` to an extra (no such mechanism), and torch
# is only installable via the cpu/gpu_nvidia/gpu_amd extras — so plain
# `uv sync` produces a torch-less environment. These targets always pass the
# extra explicitly; prefer them over bare `uv sync`.

UV ?= uv
EXTRA ?= cpu

.PHONY: sync test test-gpu test-all lint format-check typecheck

## Sync the venv with the default (CPU) torch build. GPU machines:
## `make sync EXTRA=gpu_amd` or `make sync EXTRA=gpu_nvidia`
sync:
	$(UV) sync --extra $(EXTRA)

## Run the default test suite (GPU tests deselected)
test:
	$(UV) run pytest

## Run the GPU calibration suite too (requires a CUDA/ROCm GPU)
test-gpu:
	$(UV) run pytest --gpu

## Run everything
test-all: test test-gpu

## Lint
lint:
	$(UV) run ruff check .

## Format check
format-check:
	$(UV) run ruff format --check .

## Type check
typecheck:
	$(UV) run pyright
