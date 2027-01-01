"""An optional application data root for local and packaged runs."""

from __future__ import annotations

import os
from pathlib import Path


def data_root() -> Path:
    configured=os.environ.get("EVOWORLD_DATA_DIR")
    if not configured:
        return Path(__file__).resolve().parents[1] / "data"
    path=Path(configured).expanduser()
    if not path.is_absolute():
        raise ValueError("EVOWORLD_DATA_DIR must be an absolute directory")
    return path.resolve()
