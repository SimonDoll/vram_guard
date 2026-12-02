# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.0.0] - 2026-12-02

### Added

- `SECURITY.md` with vulnerability reporting instructions.

### Changed

- **Packaging and PyTorch requirement:** Cleaned up package metadata, bumped package version to `1.0.0`, and raised the minimum supported PyTorch version to `>= 2.1`.
- **CI hardening:** Hardened GitHub Actions workflows for public repository execution.
- **Docker and devcontainer cleanup:** Removed Bun, OpenCode CLI, and `~/.netrc` auth bootstrapping from the dev image and devcontainer setup, and restored executable permissions on `ci.sh`, `.githooks/pre-commit`, and `docker/build_docker.sh`.
- **Documentation and examples alignment:** Updated `README.md` and `AGENTS.md` installation instructions for `1.0.0` prebuilt wheels (`--torch-backend` vs. existing PyTorch environments) and PyTorch `2.1+`, refreshed `README.md` example output tables, documented `buffers` in `docs/vram-computation.md`, updated `docs/docker.md` with numeric `video`/`render` GIDs and cleaned-up devcontainer instructions, and re-executed all example notebooks in `examples/`.

### Fixed

- **Mixed-precision stored mode:** Fixed input and parameter dtype handling in stored mixed-precision mode (and preserved input dtype in `examples/model_detr_style.py` positional embeddings).
- **Standalone `input_sample`:** Fixed profiling with an in-memory `ProfileConfig.input_sample` without requiring `input_path`.
- **`world_size` validation:** Added validation for `world_size` (`>= 1`).
- **Quantization-aware FSDP wrap unit sizing:** Accounted for quantized parameter storage sizes when computing FSDP transient wrap-unit overhead.
- **ATen `_SAFE_OPS` cleanup:** Cleaned up the forward liveness tracker's `_SAFE_OPS` op table.
- **Model factory import errors:** Fixed missing dotted module `ImportError` handling and clarified import/install diagnostics in `builder.py`.
- **CLI `--help` and validation:** Fixed CLI `--help` descriptions and option/argument validation edge cases.

## [0.3.1] - 2026-08-26

Docstring overhaul plus new GPU comparison examples and release-based install
docs, and a set of VRAM memory-accounting fixes. Every docstring in the
package now follows Google style with a CI gate, the example suite gains
real-device estimate-vs-measured notebooks that run on both NVIDIA CUDA and
AMD ROCm, and the static memory math is corrected for quantized parameters,
model buffers, and FSDP wrapping units.

### Added

- Self-contained DETR-style and ViT-style example models
  (`examples/model_detr_style.py`, `examples/model_vit_style.py`) with no
  external model dependencies and meta-device-safe factories.
- GPU estimate-vs-measured example notebooks (`examples/profile_gpu_detr.ipynb`,
  `examples/profile_gpu_vit.ipynb`) that profile a model offline, run a real
  training step on a CUDA or ROCm GPU, and compare the estimated peak against
  the measured peak. They raise with setup instructions when no GPU is present.
- A CLI example notebook (`examples/profile_cli.ipynb`) and a cross-vendor GPU
  measurement helper (`examples/_gpu_measure.py`).
- Unit tests locking the example-model factory contracts
  (`tests/unit/test_example_models.py`).
- Docstring style gate in CI: `uv run ruff check src --select D` (ruff
  pydocstyle rules with the Google convention) runs in `ci.sh`, the GitHub
  Actions CI workflow, the release workflow, and the pre-commit hooks.
- **Buffer memory accounting.** `MemoryBreakdown` gains a `buffers` field
  covering model buffers (BatchNorm running statistics, RoPE frequency
  tables, position embeddings registered via `register_buffer`), included in
  `total` and `peak_estimate` and exposed in the report and JSON output.
  Buffers are per-rank and never sharded by any distributed strategy
  ([#67]).

### Changed

- README rewritten: TLDR summary up front, installation from the GitHub release
  wheel (vram_guard is not on PyPI), an overhead-free example output table that
  also shows a real-world DETR-style model, and an index of all example
  notebooks.
- CONTRIBUTING expanded with notebook development, the full check suite, and
  the pull-request and release flow.
- AGENTS.md and the example schema now install or profile with platform
  overhead disabled where appropriate; the examples set
  `platform_overhead_bytes: 0`.
- All docstrings unified to Google style: remaining reST-style docstrings
  converted, missing public API docstrings created, and public dataclass field
  comments folded into `Attributes:` sections. Sphinx cross-reference roles are
  preserved.
- `[tool.ruff.lint.pydocstyle] convention = "google"` added to `pyproject.toml`,
  used by the CI docstring gate.
- Version bumped to 0.3.1.

### Fixed

- **4-bit bitsandbytes parameter detection.** `is_packed_4bit` now checks
  the parameter type instead of the owning module (bnb `Params4bit` is a
  `torch.nn.Parameter` subclass), so packed 4-bit weights are counted at
  their true size instead of 2x too small ([#67]).
- **bnb int8 misclassification.** A "bnb"-named parameter with an int8
  dtype is reported as int8, not int4 ([#67]).
- **FSDP transient overhead.** `_max_layer_parameter_bytes` returns the
  largest non-root module's recursive parameter bytes (the FSDP wrapping
  unit) instead of the largest leaf, with a root fallback for single-unit
  models ([#67]).
- **float8 dtype sizes.** `_dtype_bytes` uses `dtype.itemsize` instead of
  `finfo`/`iinfo` bit arithmetic, and `_parse_dtype` accepts `torch.dtype`
  instances ([#67]).
- **bnb uint8 8-bit detection.** A "bnb"-named parameter with a uint8
  dtype is reported as int8 (bnb `Int8Params` may store `uint8`), not
  halved as int4 ([#69]).
- **FSDP wrapping-unit overestimate.** `_max_layer_parameter_bytes` counts
  each candidate unit at depth 2 (own direct parameters plus each direct
  child's direct parameters), so a container such as a `ModuleList` of
  transformer blocks no longer sums all sibling blocks into one wrapping
  unit ([#69]).

## [0.3.0] - 2026-08-25
**Clean-break rewrite of activation liveness with fused-kernel-aware forward
accounting.** Replaces the FX consumer graph and `ActivationTracker` with a
lean `TraceLivenessTracker` — a
`torch.utils._python_dispatch.TorchDispatchMode` that records every dispatched
ATen op and computes exact last-use storage liveness, including intra-module
frees. This removes the FX dynamic-fallback upper bound and materially tightens
the forward-activation estimate on real models. On attention-heavy models, the
SDPA math decomposition's phantom `[B,H,N,N]` intermediates are pseudo-fused
into the real kernel's footprint, closing a +16% forward-peak over-prediction
gap on DETR-scale configs.

### Added

- **Dispatch-level activation tracking** — every ATen op is a liveness event,
  so residual adds, views, `cat`/`split`, matmuls, and activations free storage
  at true last use, not module/consumer boundaries.
- **Conservative uncertainty policy** — uncertain dispatch, aliasing,
  mutation, or custom ops never silently lower the estimate; affected storages
  are retained conservatively and the report notes it (no `used_fallback`
  dynamic-fallback note).
- **SDPA forward pseudo-fusion** — the `_safe_softmax` window (score chain,
  softmax, attn@V matmul) collapses into ONE synthetic record whose live
  footprint is the q/k/v projections plus attn_output, matching what a fused
  flash / mem-efficient kernel actually allocates. Any unexpected shape, order,
  or scope change aborts the window and flushes suppressed records back
  verbatim, so the tracker can never under-predict because of this feature.
- **Rectangular attention windows** — fusion keys on `(q, k)` pairs, so decoder
  cross-attention (`Nq ≠ Nk`) fuses exactly like self-attention.
- **Fused-kernel policy end-to-end** — the existing `--no-flash-attn` flag is
  the whole policy surface and now also drives cpu-mode saved-tensor estimation
  (the meta-only validator restriction was removed). Under the default
  fused-kernel assumption the recompute marker excludes the attention matrix
  and its dropout artifacts (real kernels keep only RNG state); manual,
  non-SDPA dropout stays counted.

- **GPU devcontainer variants** — `.devcontainer/gpu-nvidia/devcontainer.json`
  (`--gpus=all`, `uv sync --extra gpu_nvidia`) and
  `.devcontainer/gpu-amd/devcontainer.json` (`/dev/kfd` + `/dev/dri` with
  `video`/`render` groups, `uv sync --extra gpu_amd`), alongside the CPU
  variant at `.devcontainer/cpu/devcontainer.json`.
- **Tag-driven release pipeline** — `.github/workflows/release.yml` cuts a
  GitHub release on every `v*` tag push: it re-runs the full CI gate suite,
  builds the wheel and sdist via uv, extracts the matching Keep-a-Changelog
  section as the release body (failing when the entry is missing), and
  attaches both artifacts so the package installs straight from a release
  URL. The newest published release is GitHub's auto-flagged "Latest".

### Removed

- `src/vram_guard/core/dag.py`, FX consumer-graph tracing, and all
  `ActivationTracker` compatibility shims. The tree is cleanly deleted; there
  is no compatibility alias.

### Changed

- `docs/vram-computation.md` documents the dispatch-level liveness model;
  `core/trace_liveness.py` and `core/sdpa.py` docstrings document the forward
  SDPA pseudo-fusion and cpu-mode fused-kernel policy.
- Version bumped to 0.3.0 (clean break).

- **Per-backend image tags** — `build_docker.sh` now tags each backend as
  `vram_guard:{base,dev}-{cpu|nvidia|amd}` so backends can coexist locally;
  the untagged `vram_guard:{base,dev}` tags remain as aliases pointing at the
  last-built backend. `docker/dev.Dockerfile` accepts the base image via the
  `BASE_IMAGE` build arg.
- **Id-based UID/GID eviction in base image** — the pre-existing account at
  uid/gid 1000 is now looked up by id instead of by the hard-coded name
  `ubuntu`, so any future base image with a different default account still
  builds.

### Fixed

- **Forward-peak over-prediction on attention-heavy models** — the realistic
  peak for a DETR-scale fp32 config (batch 8 @ 800²) lands within ~2.6% of the
  measured GPU peak (was +16.0%), with `--no-flash-attn` restoring byte-identical
  pre-change accounting as an escape hatch.
- **Dropout-bearing SDPA windows** close instead of aborting to conservative
  per-op counting; dropout artifacts are excluded from saved-tensor estimates.

## [0.2.0] - 2026-08-20

First release after the MVP. Adds a wide range of profiling features and
fixes to VRAM memory accounting, plus tooling for CI integration, GPU
validation, and agent-friendly usage.

### Added

- **Distributed strategies** — DeepSpeed ZeRO-1/2/3 and PyTorch FSDP per-GPU
  memory estimation (`--distributed-strategy`, `--world-size`) ([#4], [#5]).
- **Tensor Parallelism (TP) and Pipeline Parallelism (PP)** sharding models,
  with per-strategy sharding of measured activation terms and backward peak
  ([#14], [#47]).
- **Gradient checkpointing simulation** ([#6]), including automatic detection
  when the model calls `torch.utils.checkpoint`, with a
  `--no-checkpoint-detection` override to compare ([#33]). The checkpoint
  monkey-patch is scoped to its context lifetime with `try/finally` restore
  ([#23]).
- **Quantization memory math** for Int8, Int4, and FP8 ([#12]), with quantized
  parameter memory accounting unified into a single module ([#22]).
- **Optimizer states** — common optimizer state memory estimates ([#3]) and a
  LION optimizer state + intermediate memory model ([#11]).
- **Backward saved-tensor memory** estimation for meta/cpu modes ([#10]).
- **Mixed precision / AMP** support ([#2]) and corrected AMP semantics ([#19]).
- **Per-layer activation memory** surfaced via CLI flag, report section, and
  JSON ([#27]).
- **`create_batch_schema` utility** and the CLI `--shape` flag ([#17]).
- **Profiler configuration from YAML** via OmegaConf interpolation ([#7]).
- **CI budget gate** — `--max-peak` agent-friendly integration and GitHub
  Actions workflow with PR checks ([#34], [#18]).
- **Option to include the model input in the forward activation peak** ([#50]).
- Packaging: Apache-2.0 license, `py.typed` marker, version export, clean
  dependencies ([#8]).

### Changed

- **Single-pass forward run** measuring activations and FLOPs together ([#24]).
- Test suite cleaned up and legacy behavior tests removed ([#16]).
- README: VRAM-pain intro, feature list, and examples/docs pointers ([#20]).

### Fixed

- **Tensor lifetime fixes** — live-set backward peak, storage dedup, and a
  conservative fallback in the DAG ([#32]).
- **Activation liveness** for checkpoint fan-out and multi-output modules ([#46]).
- **fp8 storage size** and stored-precision gradient dtype ([#48]); fp32
  gradients of trainable quantized params ([#49]).
- **VRAM memory accounting and AMP semantics** ([#19]).
- **Checkpoint scoping** — monkey-patch restored via `try/finally` ([#23]).
- **CLI** — surface silent input-parsing drops and improve factory errors ([#36]).
- **Non-meta and meta-incompatible models** now warn instead of erroring ([#37]).
- Correct the **FLOPs/accounting** for forward and backward phases ([#47]).
- Correct **activation accounting** in checkpoint fan-out and multi-output
  modules ([#46]).

### Removed

- "What's not in MVP" section from the README ([#9]).

### Development & Tooling

- GitHub Actions workflow enforcing PR checks ([#18]).
- GPU tests validating offline VRAM estimates against real CUDA/ROCm devices
  ([#29]).
- Devcontainer: netrc-based gh auth, fixed hooks, plugin cleanup ([#31]).
- Trimmed redundant tests; moved `.codegraph` exclusion to the root
  `.gitignore` ([#35]).

[Unreleased]: https://github.com/SimonDoll/vram_guard/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/SimonDoll/vram_guard/releases/tag/v1.0.0
[0.3.1]: https://github.com/SimonDoll/vram_guard/releases/tag/v0.3.1
[0.2.0]: https://github.com/SimonDoll/vram_guard/releases/tag/v0.2.0
[0.3.0]: https://github.com/SimonDoll/vram_guard/releases/tag/v0.3.0
[#67]: https://github.com/SimonDoll/vram_guard/pull/67
[#69]: https://github.com/SimonDoll/vram_guard/pull/69
[#50]: https://github.com/SimonDoll/vram_guard/pull/50
[#49]: https://github.com/SimonDoll/vram_guard/pull/49
[#48]: https://github.com/SimonDoll/vram_guard/pull/48
[#47]: https://github.com/SimonDoll/vram_guard/pull/47
[#46]: https://github.com/SimonDoll/vram_guard/pull/46
[#37]: https://github.com/SimonDoll/vram_guard/pull/37
[#36]: https://github.com/SimonDoll/vram_guard/pull/36
[#35]: https://github.com/SimonDoll/vram_guard/pull/35
[#34]: https://github.com/SimonDoll/vram_guard/pull/34
[#33]: https://github.com/SimonDoll/vram_guard/pull/33
[#32]: https://github.com/SimonDoll/vram_guard/pull/32
[#31]: https://github.com/SimonDoll/vram_guard/pull/31
[#29]: https://github.com/SimonDoll/vram_guard/pull/29
[#27]: https://github.com/SimonDoll/vram_guard/pull/27
[#24]: https://github.com/SimonDoll/vram_guard/pull/24
[#23]: https://github.com/SimonDoll/vram_guard/pull/23
[#22]: https://github.com/SimonDoll/vram_guard/pull/22
[#20]: https://github.com/SimonDoll/vram_guard/pull/20
[#19]: https://github.com/SimonDoll/vram_guard/pull/19
[#18]: https://github.com/SimonDoll/vram_guard/pull/18
[#17]: https://github.com/SimonDoll/vram_guard/pull/17
[#16]: https://github.com/SimonDoll/vram_guard/pull/16
[#14]: https://github.com/SimonDoll/vram_guard/pull/14
[#12]: https://github.com/SimonDoll/vram_guard/pull/12
[#11]: https://github.com/SimonDoll/vram_guard/pull/11
[#10]: https://github.com/SimonDoll/vram_guard/pull/10
[#9]: https://github.com/SimonDoll/vram_guard/pull/9
[#8]: https://github.com/SimonDoll/vram_guard/pull/8
[#7]: https://github.com/SimonDoll/vram_guard/pull/7
[#6]: https://github.com/SimonDoll/vram_guard/pull/6
[#5]: https://github.com/SimonDoll/vram_guard/pull/5
[#4]: https://github.com/SimonDoll/vram_guard/pull/4
[#3]: https://github.com/SimonDoll/vram_guard/pull/3
[#2]: https://github.com/SimonDoll/vram_guard/pull/2
