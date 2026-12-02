# Security Policy

## Reporting a Vulnerability

Please report suspected security vulnerabilities privately rather than opening a
public GitHub issue:

- Open a private report via [GitHub Security Advisories](https://github.com/SimonDoll/vram_guard/security/advisories/new)
  (or go to the repository's **Security** tab and click **Report a vulnerability**).
- Include the affected `vram_guard` version, how you ran it (CLI flags or Python
  API call), and a minimal reproduction if available.

## Trust Boundaries

`vram_guard` is a local developer and CI tool intended to profile trusted model
code and configuration files. Several inputs trigger code execution or local
file loading by design:

- **`--mode sample` (`load_sample_input`)**: Deserializes a Python `pickle`
  file via `pickle.loads`. Unpickling untrusted `.pkl` files can execute
  arbitrary Python code. Prefer `--mode schema` (JSON batch schemas) whenever
  possible, and only use `--mode sample` with files you created or fully trust.
- **`--factory` / `model_factory` (and `--model-config` / `config_path`)**:
  Dynamically imports the specified Python module (`importlib.import_module`),
  invokes the factory function (passing `config_path` when accepted), and runs
  the model's `forward()` on meta tensors. Only run `vram_guard` against
  trusted Python modules and repositories (and gate CI runs on untrusted fork
  PRs appropriately).
- **`--profile-config` (`load_profile_config`)**: Loads a local YAML file via
  OmegaConf (`OmegaConf.load`), resolves `${...}` interpolations, and supplies
  settings such as `model_factory`, `config_path`, `input_mode`, and
  `input_path`. Only load profiler config files from trusted sources.
