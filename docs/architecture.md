# Architecture

How `vram_guard` is put together: what it consumes from user code, which
public API parts are responsible for what, and how the internal modules
cooperate to turn a model factory into a VRAM estimate.

## Pipeline overview

The profiler is a pipeline. User code supplies three things: a **model
factory**, an **input specification**, and a **profile configuration**. The
public API validates and orchestrates those inputs, the engine internals run
the estimation phases, and the CLI (or the Python API) renders the result and
enforces the budget gate.

```mermaid
flowchart LR
    subgraph USER["User code"]
        direction LR
        F["Model factory<br/><code>MODULE:ATTR</code><br/>e.g. <code>train.model:build_model</code>"]
        S["Batch schema<br/>JSON file or<br/><code>create_batch_schema()</code>"]
        X["Sample input<br/>pickle for<br/>exotic inputs"]
        C["Profile config<br/><code>ProfileConfig</code><br/>or YAML + CLI flags"]
        F ~~~ S ~~~ X ~~~ C
    end

    subgraph API["Public API (vram_guard)"]
        direction LR
        B["build_model()<br/>dynamic import +<br/>factory invocation"]
        CS["create_batch_schema()<br/>capture / load / save<br/>schema + sample helpers"]
        PR["profile(config)<br/>orchestrates the<br/>whole run"]
        FR["format_report()<br/>Markdown / JSON /<br/>HTML rendering"]
        B ~~~ CS ~~~ PR ~~~ FR
    end

    subgraph CLI["Command line"]
        direction LR
        C1["cli.py<br/>vguard profile<br/>--max-peak budget gate"]
        OUT["exit 0: fits<br/>exit 1: over budget"]
        C1 ~~~ OUT
    end

    subgraph ENG["Engine internals"]
        direction TB
        DEV["core/devices.py<br/>init_meta_weights()<br/>builds the model on meta"]
        TR["core/trace_liveness.py<br/>ATen dispatch trace<br/>+ storage-liveness replay<br/>forward peak, per-layer"]
        BW["core/backward.py<br/>saved-tensor estimate<br/>+ backward peak simulation"]
        EN["core/engine.py<br/>params, grads, optimizer state,<br/>quantization, sharding"]
        SD["core/sdpa.py<br/>SDPA recompute policy<br/>+ pseudo-fusion"]
        CK["core/checkpointing.py<br/>gradient-checkpoint<br/>scope tracking"]
        DEV -->|"meta model"| TR
        TR -->|"forward trace"| BW
        PR -->|"runs"| DEV
        PR -->|"static components"| EN
        SD -.->|"recompute policy"| TR
        SD -.->|"recompute policy"| BW
        CK -.->|"scope brackets"| TR
    end

    F -->|"imported and invoked"| B
    S --> CS
    X --> CS
    C -->|"drives"| PR
    B -->|"model instance"| PR
    CS -->|"input spec"| PR
    FR -->|"rendered report"| C1
    C1 -->|"budget gate"| OUT
```

The pipeline reads left to right; the engine internals sit on the right:

- **User code**: the only parts of a training project `vram_guard` ever
  touches. Everything else runs on reconstructed shapes, never on real
  tensors.
- **Public API**: the symbols exported from the `vram_guard` package (and the
  `vguard` console script). Each entry point owns one responsibility: resolve
  the factory, describe the input, orchestrate the run, render the report.
- **Command line**: `vguard profile` drives the same pipeline from a terminal
  and enforces the `--max-peak` budget gate.
- **Engine internals**: the estimation machinery, reached only through
  `profile()`. Cross-cutting concerns (SDPA kernel policy, gradient
  checkpointing) are dashed because they feed the forward and backward
  phases rather than forming a pipeline stage of their own.

## What vram_guard consumes from user code

| Input | Form | Used by |
|---|---|---|
| Model factory | Dotted `MODULE:ATTR` string pointing at a `build_model(config_path=None) -> nn.Module` callable | `build_model()` imports the module and calls the factory |
| Batch schema | JSON file (`--input`), a Python dict, or `create_batch_schema(...)` | Reconstructed into meta-device tensors for the simulated forward |
| Sample input | Pickle file (`--mode sample`) for non-tensor / exotic inputs | Loaded and moved to the meta device |
| Profile config | `ProfileConfig` in Python, or a YAML file (`--profile-config`) overridable by CLI flags | Validated into a `ProfileConfig` that drives the run |

The model factory is the one piece of user code that is actually *executed*.
The forward pass must therefore stay meta-device-safe: no real compute, no
`.item()` / `.cpu()`, no branching on tensor values. Shape introspection is
fine.

## Public API responsibilities

Everything below is importable directly from `vram_guard` (see
`src/vram_guard/__init__.py`).

| Public API | Responsibility | Backing module |
|---|---|---|
| `build_model()` | Resolve `MODULE:ATTR`, call the factory, return the `nn.Module` | `builder.py` |
| `create_batch_schema()` | Build a schema dict from `shape`/`dtype` or named tensor specs | `capture.py` |
| `capture_batch_schema()` | Inspect a real batch and derive its schema | `capture.py` |
| `load_batch_schema()` / `save_batch_schema()` | Read / write schema JSON files | `capture.py` |
| `load_sample_input()` / `save_sample_input()` | Read / write pickled sample inputs | `capture.py` |
| `profile(config)` | Orchestrate the whole estimation run and return a `Report` | `core/profiler.py` |
| `format_report()` | Render a report as Markdown, JSON, or HTML | `report.py` |
| `ProfileConfig` | Immutable, validated configuration for a run | `_types.py` |
| `MemoryBreakdown`, `Report`, `BatchSchema` | Result and input data types | `_types.py` |

## Engine internals

| Module | Role |
|---|---|
| `core/devices.py` | `init_meta_weights()` context that forces every allocation onto the meta device; `ensure_model_on_meta()` relocation with a warning |
| `core/trace_liveness.py` | `TraceLivenessTracker`: a `TorchDispatchMode` that records every ATen op and replays the trace to compute exact last-use storage liveness (forward activation peak, per-layer attribution) |
| `core/backward.py` | `estimate_saved_tensors()` in `meta` (heuristic) or `cpu` (real forward + backward) mode; `compute_backward_peak()` reverse-pass simulation |
| `core/engine.py` | `memory_breakdown()`: parameters, buffers, gradients, optimizer states and intermediates, master weights; delegates to `core/optimizers.py`, `core/quantization.py`, and `core/distributed.py` |
| `core/sdpa.py` | SDPA kernel-recompute accounting policy shared by the forward tracker and the backward estimator |
| `core/checkpointing.py` | `GradientCheckpointingContext`: brackets `torch.utils.checkpoint` segments so transient internals are released and only boundaries are retained |
| `core/config.py` / `core/config_loader.py` | `ProfileConfig` validation and YAML config loading |
| `report.py` | Markdown / JSON / HTML renderers shared by the Python API and the CLI |

## End-to-end flow

1. **Validate and resolve inputs**: `profile()` validates the config, then
   reconstructs the batch schema as meta tensors (or loads a pickled sample).
2. **Build on meta**: inside `init_meta_weights()`, `build_model()` imports
   the factory and constructs the model with near-zero real memory.
3. **Track the forward pass**: `TraceLivenessTracker` wraps the model, runs
   the simulated forward under `FlopCounterMode`, gradient-checkpoint
   bracketing, and autograd saved-tensor hooks. This yields the forward
   activation peak, the per-layer breakdown, and FLOPs.
4. **Estimate the backward phase**: `estimate_saved_tensors()` measures what
   autograd keeps for backward, then `compute_backward_peak()` simulates the
   layer-by-layer reverse pass against the per-layer gradient bytes.
5. **Compute static components**: `memory_breakdown()` sizes parameters,
   gradients, optimizer state, and intermediates, applying quantization and
   distributed-sharding rules.
6. **Assemble and render**: the phases are combined into the phase-based
   `peak_estimate` (see [vram-computation.md](vram-computation.md)), and
   `format_report()` renders the result.
7. **Gate (CLI only)**: `vguard profile --max-peak` exits 1 when
   `peak_estimate` exceeds the budget, so CI can block a training launch.
