"""Safe dynamic loader for numbered top-level experiment scripts."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

DEFAULT_ROOT = Path(__file__).resolve().parents[1]


def load_script_module(stem: str, root: Path = DEFAULT_ROOT, prefix: str = "gpu_lab_mod") -> ModuleType:
    """Load a numbered Python script (e.g. `01_kalmannet_radar_tracker`) safely."""
    path = root / f"{stem}.py"
    spec = importlib.util.spec_from_file_location(f"{prefix}_{stem}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module spec from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
