# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.1] - 2026-08-21

Corrects the realistic-peak model for training memory. Two demo models exposed
opposing biases (measured on an RX 9070 XT, torch 2.13.0+rocm7.1, AdamW, fp32,
batch 1): ViT under-predicted by ~23% (unsafe for a `--max-peak` gate) while
DETR over-predicted by ~75%. This release reworks the optimizer-step and
backward/forward phase accounting so `peak_estimate` lands closer to the real
measured peak.

### Fixed

- **AdamW/Adam optimizer-step transient memory** — `optimizer_intermediate_memory`
  now models the Adam-family update step as 2x the gradient size (8 bytes per
  trainable element) instead of 1x, matching the transient update/denominator/
  bias-correction/step-size buffers a real fused/foreach AdamW step materializes
  on top of the resident gradient. This closes the ViT under-prediction (from
  ~23% to ~7%). LION keeps a lighter 1x transient; SGD/Adafactor stay at 0.
- **Backward peak simulated over deduplicated saved-tensor residency** — the
  backward-phase peak is now simulated over the per-layer *saved-tensor
  residency* (the tensors autograd actually holds and frees layer-by-layer)
  instead of the tracker's live-at-forward-peak set, which only held a small
  slice of layers on deep transformers. This removes the DETR over-prediction
  (~75%); the resident set lands near the real measured peak and always keeps
  `peak ≤ total`.
- **Saved-tensor estimates deduplicate by storage identity** on both modes.
  `estimate_saved_tensors_meta` now dedups aliased views of the same storage
  (previously impossible on meta tensors), and the CPU path dedups by
  `id(t.untyped_storage())` instead of the transient `id(tensor)` wrapper —
  whose ids are recycled mid-forward, silently dropping real storages (~45%
  under-count). Both estimators now agree on the same model.
- **Forward activation peak includes autograd-pinned saved tensors** — the
  profiler pins each tensor autograd saves for the backward pass into the
  tracker's live set (`saved_tensors_context`), so activation-heavy models
  (e.g. a ResNet backbone) are no longer under-counted by the whole saved set.
  Gradient-checkpointing segments install their own inner hooks and remain
  correctly scoped.
- **Parameter/buffer storages excluded from saved-tensor estimates** — autograd
  saves weights and running statistics, but they are always-resident static
  memory already counted by `parameters`/`optimizer_states`, so they are no
  longer double-counted in the backward phase.
- **`peak_estimate` includes the forward phase** in the three-phase maximum —
  forward-bound models are no longer under-predicted by the whole forward
  allocation. When the backward simulation is unavailable, the fallback is now
  `activations_forward + gradients` (the forward allocation already contains
  every saved tensor) instead of the old double-counting sum.
- **External input always counted in the backward peak** — autograd retains the
  model's external input for the first layer's backward, so it is resident in
  the backward simulation regardless of `include_input_in_peak`, which now
  affects only `activations_forward`.

### Changed

- **Packaging: PEP 639 license table** — replaced the deprecated list-form
  `license-files = ["LICENSE"]` (rejected by hatchling >= 1.29) with the
  `[project.license-files]` table, and fixed TOML ordering so `requires-python`
  and `dependencies` stay under `[project]` (a dotted subtable header would
  otherwise capture every subsequent key).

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

[0.2.0]: https://github.com/SimonDoll/vram_guard/releases/tag/v0.2.0
[0.2.1]: https://github.com/SimonDoll/vram_guard/releases/tag/v0.2.1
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
