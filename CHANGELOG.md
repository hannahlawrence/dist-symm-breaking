# Changelog

## [0.1.0] - 2025-01-20

### Added
- Package structure under `src/dsb/` for pip installation
- `pyproject.toml` with dependencies
- MIT LICENSE
- `scripts/main.py` as CLI entry point
- Explicit error handling for DATA_DIR environment variable
- Warning when CUDA profiler unavailable (instead of crash)

### Changed
- Core library files moved from `materials/` to `src/dsb/`
- Imports updated to use relative imports within package
- Hydra configs moved to `src/dsb/configs/`

### Removed
- `materials/old_datasets.py` (unused legacy code)
- `materials/old_main.py` (unused legacy code)
- `materials/old_qm9_atomic_dataset.py` (unused legacy code)
- Unused `from tkinter.constants import TRUE` import

### Migration Guide
The original `materials/` directory is preserved. To use the new package:

1. Install: `pip install -e .`
2. Run experiments: `cd scripts && python main.py --config-name=...`
3. Import in code: `from dsb.datasets import DATASET_REGISTRY`
