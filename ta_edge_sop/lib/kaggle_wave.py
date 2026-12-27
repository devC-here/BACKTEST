"""Kaggle multi-account code sync and wave-script helpers."""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Sequence

from ta_edge_sop.kaggle_accounts import (
    CODE_SYNC_SLUG,
    get_10yr_datasets,
    get_instance_info,
    run_kaggle_cli,
)

__all__ = [
    "CODE_SYNC_SLUG",
    "get_instance_info",
    "get_10yr_datasets",
    "run_kaggle_cli",
    "sync_all_accounts",
    "validate_wave_script_ast",
    "make_strategy_meta",
]

_ROOT_DIR = Path(__file__).resolve().parent.parent.parent


def sync_all_accounts(instances: Sequence[int] = (1, 2, 3, 4, 5, 6)) -> int:
    """Syncs local codebase to the specified Kaggle instances via `scripts/sync_kaggle_code.py --sync`."""
    inst_arg = ",".join(str(int(i)) for i in instances)
    script_path = _ROOT_DIR / "scripts" / "sync_kaggle_code.py"
    proc = subprocess.run(
        [sys.executable, str(script_path), "--instances", inst_arg, "--sync"],
        check=False,
    )
    return int(proc.returncode)


def validate_wave_script_ast(code: str) -> bool:
    """Returns True iff `code` is a non-empty, syntactically valid Python module."""
    if not isinstance(code, str) or not code.strip():
        return False
    try:
        ast.parse(code)
    except SyntaxError:
        return False
    return True


def make_strategy_meta(
    family_id: str,
    tf: int,
    params: Dict[str, Any],
    target_risk_usd: float = 0.0,
    enable_trail: bool = False,
) -> Dict[str, Any]:
    """Builds a normalized strategy metadata dictionary for Kaggle wave dispatch."""
    return {
        "family": str(family_id).upper(),
        "tf": int(tf),
        "params": dict(params),
        "target_risk_usd": float(target_risk_usd),
        "enable_trail": bool(enable_trail),
    }
