"""Self-contained deployed v5.0.11 portfolio backtesting package."""

from __future__ import annotations

import sys
from pathlib import Path

_PKG_ROOT = str(Path(__file__).resolve().parent)
if sys.path[:1] != [_PKG_ROOT]:
    if _PKG_ROOT in sys.path:
        sys.path.remove(_PKG_ROOT)
    sys.path.insert(0, _PKG_ROOT)

__version__ = "5.0.11"
__all__ = ["__version__"]
