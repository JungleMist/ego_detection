# Reproduction environments

The root `.venv` remains the locked MMDetection / YOLO CUDA environment.
Keep installed auxiliary environments in `.venvs/`, which Git ignores.
`outputs/` contains experiment artifacts, never the authoritative environment
definition.

| Role | Installed location | Version evidence |
| --- | --- | --- |
| Offline WBF and COCO analysis | `.venvs/analysis` | `analysis/requirements.lock` on Linux; `analysis-macos/requirements.lock` on macOS |
| RF-DETR training and inference | `.venvs/rfdetr` | `rfdetr/requirements.lock` and `rfdetr/overlay.lock` |
| RF-DETR fusion and search | `.venvs/rfdetr-analysis` | `rfdetr-analysis/requirements.lock` and `rfdetr-analysis/overlay.lock` |
| Legacy macOS plotting | consolidated into `.venvs/analysis` | `analysis-legacy-macos/requirements.lock` |
| Earlier independent cu128 project | unchanged | `cu128/pyproject.toml` and `cu128/uv.lock` |

The October 24 locks record versions resolved by each actual interpreter,
including inherited distributions. They are runtime version freezes, without
wheel hashes. In particular, Linux WBF used NumPy 2.2.6 / Numba 0.68.0,
whereas the RF-DETR analysis overlay used NumPy 1.26.4 / Numba 0.61.2.
These distinct environments are intentional. The earlier deployment freeze
did not always match the interpreter's import precedence; the new capture
uses `importlib.metadata.version()`.

Recreate environments, in order:

```bash
uv sync --locked                         # macOS development
# Linux: provision the existing CUDA root with scripts/setup_cuda_root.sh
bash scripts/setup_reproduction_env.sh analysis
bash scripts/setup_reproduction_env.sh rfdetr
bash scripts/setup_reproduction_env.sh rfdetr-analysis
```

RF-DETR reuses the base CUDA packages through an explicit `.pth` file;
its analysis overlay reuses `.venvs/rfdetr`. Setup installs the pinned
overlay with `--no-deps`, then verifies the complete resolved version list.
This keeps the CUDA base intact. Do not run `uv sync` inside these auxiliary
environments. A base environment with different versions will fail verification.

The existing server environments were moved without reinstalling packages,
and their Python entry points and package imports were verified after moving.
Compatibility links at the old output-local paths support historical commands.
The two equivalent macOS analysis environments share one installed environment;
all packages required by the retired environment were checked first.

RF-DETR+ package and weight usage retain their existing PML-1.0 requirements.
Environment setup does not download weights or start training.
