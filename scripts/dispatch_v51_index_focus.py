#!/usr/bin/env python3
"""
v5.1 Equity Index Focus K2/K6/K1 Dispatcher & Harvester (`scripts/dispatch_v51_index_focus.py`)
===============================================================================================
Dedicated 7-stage Kaggle dispatcher and harvester for the 4 active equity index symbols:
  `INDEX_4_SYMBOLS = ("SPXUSD", "UKXGBP", "FRXEUR", "HKXHKD")`

Stages:
  - Stage 1 (`--stage 1`): `12` kernels = `4` symbols x `3` discovery/holdout modes:
      `("ix_pit_trend", "ix_mr_vol", "ix_classic_asym")`
    Default accounts `"2,6,1"` provide `11` CPU slots (`K2=5`, `K6=5`, `K1=1`) plus `1`
    GPU overflow slot (`--allow-gpu`, default `True`, routed to `K2`/`K6` keeping
    `K1 <= 1`) so all `12` kernels launch in a single parallel burst without stalling.
  - Stage 2 (`--stage 2`): `4` kernels = `4` symbols x `ix_super_comp`
    Pools harvested Stage 1 `<sym>_*_disc_components.json` into `/tmp/stage1_components/`.
  - Stage 3 (`--stage 3`): `12` kernels = `4` symbols x `3` Wave 3/HTF modes:
      `("ix_htf_proven_asym", "ix_htf_struct_asym", "ix_swing_cal_11_15")`
  - Stage 4 (`--stage 4`): `12` kernels = `4` symbols x `3` Wave 4 + Stage 4 modes:
      `("ix_regime_16_20", "ix_m180_ix01_10", "ix_super_comp")`
    Stage 4 `ix_super_comp` pools `stage1_components` + `stage3_components`.
  - Stage 5 (`--stage 5`): `4` mega-composite kernels = `4` symbols x `ix_super_comp`
    Stage 5 `ix_super_comp` pools `stage1_components` + `stage3_components` + `stage4_components`.
  - Stage 6 (`--stage 6`): `4` kernels = `4` symbols x `ix_htf_quant_21_25` (Wave 5 HTF quant `IX_21..IX_25`).
  - Stage 7 (`--stage 7`): `4` mega-composite kernels = `4` symbols x `ix_super_comp`
    Stage 7 `ix_super_comp` pools `stage1_components` + `stage3_components` + `stage4_components` + `stage6_components`.

  All `ix_super_comp` stages package components into `/tmp/stage1_components/` via
  clean zlib+base64 `PAYLOAD_FILES_B64` archives (bypassing `sync_kaggle_code.py`'s
  `/scratch/` exclusion while avoiding all `PROTECTED_TOKENS`) and pass `--comp-dirs`
  to `ta_edge_sop.four_frontiers.index_specialist_miner`.

Guardrails:
  - Strictly excludes `USDJPY`, `USATECHIDXUSD`, and `NSXUSD` from symbols, datasets,
    payloads, and generated kernel scripts.
  - Enforces `"is_private": true`, `"enable_internet": false`, `"enable_tpu": false`,
    `rglob(...)` discovery under `/kaggle/input`, and exact title/slug parity.
  - Enforces ZERO `$` characters and ZERO `usd`/`dollar` keys in dispatcher summary
    and staging metadata JSON outputs.
  - Harvests reports to `v5.1/wave_reports/`, component pools to
    `scratch/v51_index_focus/stage{1..7}_components/`, and syntax+overlap-screened
    certified `.py` strategies to `v5.1/strategies/<SYM>/` (quarantining overlap-rejected
    or broken files cleanly without touching `v5.0/`).
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import ast
import base64
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import py_compile
import sys
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zlib

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.build_v51_portfolio_report import (  # noqa: E402
    _load_ts_cache,
    _pair_max_overlap_pct,
    normalize_strategy_record,
)
from scripts.sync_kaggle_code import PROTECTED_TOKENS  # noqa: E402
from ta_edge_sop.kaggle_accounts import (  # noqa: E402
    CODE_SYNC_SLUG,
    get_instance_info,
    run_kaggle_cli,
)
from ta_edge_sop.lib.kaggle_wave import sync_all_accounts  # noqa: E402
from ta_edge_sop.ta_core import CERTIFIED_TIERS  # noqa: E402

INDEX_4_SYMBOLS: Tuple[str, ...] = ("SPXUSD", "UKXGBP", "FRXEUR", "HKXHKD")
EXCLUDED_SYMBOLS: Tuple[str, ...] = ("USDJPY", "USATECHIDXUSD", "NSXUSD")

VALID_STAGES: Tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7)

STAGE1_MODES: Tuple[str, ...] = ("ix_pit_trend", "ix_mr_vol", "ix_classic_asym")
STAGE2_MODES: Tuple[str, ...] = ("ix_super_comp",)
STAGE3_MODES: Tuple[str, ...] = ("ix_htf_proven_asym", "ix_htf_struct_asym", "ix_swing_cal_11_15")
STAGE4_MODES: Tuple[str, ...] = ("ix_regime_16_20", "ix_m180_ix01_10", "ix_super_comp")
STAGE5_MODES: Tuple[str, ...] = ("ix_super_comp",)
STAGE6_MODES: Tuple[str, ...] = ("ix_htf_quant_21_25",)
STAGE7_MODES: Tuple[str, ...] = ("ix_super_comp",)
VALID_MODES: Tuple[str, ...] = tuple(
    dict.fromkeys(
        STAGE1_MODES + STAGE2_MODES + STAGE3_MODES + STAGE4_MODES
        + STAGE5_MODES + STAGE6_MODES + STAGE7_MODES
    )
)
STAGE_MODES: Dict[int, Tuple[str, ...]] = {
    1: STAGE1_MODES,
    2: STAGE2_MODES,
    3: STAGE3_MODES,
    4: STAGE4_MODES,
    5: STAGE5_MODES,
    6: STAGE6_MODES,
    7: STAGE7_MODES,
}
STAGE_SUPER_COMP_SOURCES: Dict[int, Tuple[int, ...]] = {
    2: (1,),
    4: (1, 3),
    5: (1, 3, 4),
    7: (1, 3, 4, 6),
}

DEFAULT_ACCOUNTS: Tuple[int, ...] = (2, 6, 1)
VALID_ACCOUNTS: Tuple[int, ...] = (1, 2, 3, 4, 5, 6)
VALID_ACCELS: Tuple[str, ...] = ("cpu", "gpu")
ACCOUNT_CPU_CAPACITY: Dict[int, int] = {1: 1, 2: 5, 3: 5, 4: 5, 5: 5, 6: 5}
ACCOUNT_GPU_CAPACITY: Dict[int, int] = {1: 1, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1}

MACRO_HUB_USER: str = "devchaudharyyy2"

V51_DIR: Path = ROOT_DIR / "v5.1"
V51_WAVE_REPORTS_DIR: Path = V51_DIR / "wave_reports"
V51_STRATEGIES_DIR: Path = V51_DIR / "strategies"
V51_REJECTED_OVERLAP_DIR: Path = V51_DIR / "rejected_overlap"
V51_MANIFEST_PATH: Path = V51_DIR / "FLEET_MANIFEST.json"

WORK_ROOT: Path = ROOT_DIR / "scratch" / "v51_index_focus"
STAGE_COMPONENTS_DIRS: Dict[int, Path] = {
    s_id: WORK_ROOT / f"stage{s_id}_components" for s_id in VALID_STAGES
}
STAGE1_COMPONENTS_DIR: Path = STAGE_COMPONENTS_DIRS[1]
STAGE2_COMPONENTS_DIR: Path = STAGE_COMPONENTS_DIRS[2]
STAGE3_COMPONENTS_DIR: Path = STAGE_COMPONENTS_DIRS[3]
STAGE4_COMPONENTS_DIR: Path = STAGE_COMPONENTS_DIRS[4]
STAGE5_COMPONENTS_DIR: Path = STAGE_COMPONENTS_DIRS[5]
STAGE6_COMPONENTS_DIR: Path = STAGE_COMPONENTS_DIRS[6]
STAGE7_COMPONENTS_DIR: Path = STAGE_COMPONENTS_DIRS[7]
HARVEST_DL_DIR: Path = WORK_ROOT / "harvest"


INDEX_KERNEL_TEMPLATE = '''#!/usr/bin/env python3
"""v5.1 Equity Index Specialist Miner Stage __STAGE__ (__MODE__): __SYMBOL__ (K__IID__ __ACCEL__)"""
import base64
import json
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import shutil
import subprocess
import sys
import zlib
from pathlib import Path

SYMBOL = "__SYMBOL__"
STAGE = __STAGE__
MODE = "__MODE__"
PAYLOAD_FILES_B64 = __PAYLOAD_FILES_B64__


def _locate_code_sync(k_in: Path) -> Path:
    for p in sorted(k_in.rglob("index_specialist_miner.py")):
        if p.is_file() and p.parent.name == "four_frontiers" and p.parent.parent.name == "ta_edge_sop":
            return p.parent.parent.parent
    for p in sorted(k_in.rglob("ta_edge_sop")):
        if p.is_dir() and (p / "four_frontiers" / "index_specialist_miner.py").is_file():
            return p.parent
    raise FileNotFoundError("Could not locate trd-10yr-code-sync (ta_edge_sop/four_frontiers/index_specialist_miner.py) under /kaggle/input")


def _discover_comp_dirs(k_in: Path, work_repo: Path, local_stage1_dir: Path) -> list[str]:
    dirs: list[str] = [str(local_stage1_dir)]
    seen = {str(local_stage1_dir)}
    for root in (work_repo, k_in):
        if not root.exists():
            continue
        for p in sorted(root.rglob(f"{SYMBOL.lower()}_*_disc_components.json")):
            if p.is_file():
                parent_str = str(p.parent)
                if parent_str not in seen:
                    seen.add(parent_str)
                    dirs.append(parent_str)
    return dirs


def main() -> None:
    k_in = Path("/kaggle/input")
    code_src = _locate_code_sync(k_in)

    work_repo = Path("/tmp/repo")
    if work_repo.exists():
        shutil.rmtree(work_repo, ignore_errors=True)
    shutil.copytree(code_src, work_repo)

    local_stage1_dir = Path("/tmp/stage1_components")
    local_stage1_dir.mkdir(parents=True, exist_ok=True)
    strat_dir = Path("/tmp/existing_strategies")
    (strat_dir / SYMBOL).mkdir(parents=True, exist_ok=True)

    for fname, b64_txt in PAYLOAD_FILES_B64.items():
        raw = zlib.decompress(base64.b64decode(b64_txt.encode("ascii")))
        out_fp = Path(fname)
        out_fp.parent.mkdir(parents=True, exist_ok=True)
        out_fp.write_bytes(raw)

    os.chdir(work_repo)
    sys.path.insert(0, str(work_repo))
    env = os.environ.copy()
    env["PYTHONPATH"] = str(work_repo)
    env["PYTHONUNBUFFERED"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"

    cmd = [
        sys.executable, "-u", "-m", "ta_edge_sop.four_frontiers.index_specialist_miner",
        __CLI_ARGS__
    ]
    if MODE == "ix_super_comp":
        comp_dirs = _discover_comp_dirs(k_in, work_repo, local_stage1_dir)
        if "--comp-dirs" in cmd:
            idx = cmd.index("--comp-dirs")
            cmd[idx + 1] = ",".join(comp_dirs)
        else:
            cmd.extend(["--comp-dirs", ",".join(comp_dirs)])
    subprocess.run(cmd, check=True, env=env)


if __name__ == "__main__":
    main()
'''


# ---------------------------------------------------------------------------
# Zero-Dollar Sanitization & Safe Atomic File Helpers
# ---------------------------------------------------------------------------
def _is_forbidden_key(key: Any) -> bool:
    kl = str(key).strip().lower()
    return ("$" in kl) or ("usd" in kl) or ("dollar" in kl)


def sanitize_report_obj(obj: Any) -> Any:
    """Recursively strips `$`, normalizes floats, and rejects `usd`/`dollar`/`$` keys."""
    if isinstance(obj, Mapping):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            if _is_forbidden_key(k):
                raise AssertionError(f"Forbidden key containing dollar/usd in output: {k!r}")
            out[str(k)] = sanitize_report_obj(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [sanitize_report_obj(v) for v in obj]
    if isinstance(obj, str):
        return obj.replace("$", "") if "$" in obj else obj
    if isinstance(obj, float):
        if math.isinf(obj):
            return 99.99 if obj > 0 else -99.99
        return round(obj, 6) if math.isfinite(obj) else 0.0
    if isinstance(obj, Path):
        return str(obj).replace("$", "")
    return obj


def _assert_zero_dollars_text(text: str, label: str = "output") -> None:
    if "$" in text:
        raise AssertionError(f"Forbidden '$' character detected in {label}")


def _atomic_write_text(path: Path, text: str, check_zero_dollar: bool = False) -> None:
    if check_zero_dollar:
        _assert_zero_dollars_text(text, str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: Any, check_zero_dollar: bool = False) -> None:
    clean = sanitize_report_obj(payload) if check_zero_dollar else payload
    text = json.dumps(clean, indent=2)
    _atomic_write_text(path, text, check_zero_dollar=check_zero_dollar)


def _assert_no_excluded_symbols(text: str, context: str = "") -> None:
    low = text.lower()
    for ex in EXCLUDED_SYMBOLS:
        if ex.lower() in low:
            raise AssertionError(f"Excluded symbol {ex!r} detected in {context or 'payload'}")


def _assert_safe_filename(name: str) -> None:
    low = Path(name).name.lower()
    for tok in PROTECTED_TOKENS:
        if tok in low:
            raise AssertionError(f"Filename {name!r} contains protected token {tok!r}")


def _read_json_safe(path: Path, default: Any = None) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _encode_bytes_b64(raw: bytes) -> str:
    return base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")


# ---------------------------------------------------------------------------
# Argument Parsers & Slot Allocation
# ---------------------------------------------------------------------------
def parse_stage(stage: int) -> int:
    s = int(stage)
    if s not in VALID_STAGES:
        raise ValueError(f"Unsupported stage={stage!r}; expected one of {VALID_STAGES}")
    return s


def parse_symbols(symbols_arg: str = "") -> List[str]:
    if not str(symbols_arg or "").strip():
        return list(INDEX_4_SYMBOLS)
    out: List[str] = []
    for tok in str(symbols_arg).split(","):
        sym = tok.strip().upper()
        if not sym:
            continue
        if sym in EXCLUDED_SYMBOLS:
            raise ValueError(f"Symbol {sym!r} is permanently excluded.")
        if sym not in INDEX_4_SYMBOLS:
            raise ValueError(f"Unsupported index focus symbol {sym!r}; expected subset of {INDEX_4_SYMBOLS}")
        if sym not in out:
            out.append(sym)
    if not out:
        raise ValueError("No valid symbols provided.")
    return out


def parse_modes(stage: int, modes_arg: str = "") -> List[str]:
    s = parse_stage(stage)
    allowed = STAGE_MODES[s]
    if not str(modes_arg or "").strip():
        return list(allowed)
    out: List[str] = []
    for tok in str(modes_arg).split(","):
        m = tok.strip().lower()
        if not m:
            continue
        if m not in allowed:
            raise ValueError(f"Unsupported mode {m!r} for stage {s}; expected subset of {allowed}")
        if m not in out:
            out.append(m)
    if not out:
        raise ValueError("No valid modes provided.")
    return out


def parse_accounts(accounts_arg: str = "") -> List[int]:
    if not str(accounts_arg or "").strip():
        return list(DEFAULT_ACCOUNTS)
    out: List[int] = []
    for tok in str(accounts_arg).split(","):
        s = tok.strip().upper().lstrip("K")
        if not s:
            continue
        iid = int(s)
        if iid not in VALID_ACCOUNTS:
            raise ValueError(f"Unsupported account K{iid}; expected subset of K1..K6")
        if iid not in out:
            out.append(iid)
    if not out:
        raise ValueError("No valid accounts provided.")
    return out


def _manifest_path_for_stage(stage: int, work_root: Path = WORK_ROOT) -> Path:
    return work_root / f"dispatch_stage{parse_stage(stage)}_manifest.json"


def _summary_path_for_stage(stage: int, reports_dir: Path = V51_WAVE_REPORTS_DIR) -> Path:
    return reports_dir / f"v51_ix_stage{parse_stage(stage)}_summary.json"


def build_index_wave_plan(
    stage: int,
    symbols: Sequence[str] = INDEX_4_SYMBOLS,
    modes: Optional[Sequence[str]] = None,
    accounts: Sequence[int] = DEFAULT_ACCOUNTS,
    allow_gpu: bool = True,
) -> List[Dict[str, Any]]:
    """
    Plans Stage 1 (`12` kernels = 4 symbols x 3 modes) or Stage 2 (`4` kernels = 4 symbols
    x `ix_super_comp`) across `accounts` (default `K2, K6, K1`).

    Uses CPU slots first (`K2=5`, `K6=5`, `K1=1` = `11` CPUs). When tasks exceed available
    CPU slots (e.g. the 12th Stage 1 kernel) and `allow_gpu=True`, assigns overflow onto
    available GPU slots (`K2`, `K6`, excluding `K1` once `K1` reaches 1 active session unless
    no other account has GPU capacity) so all `12` Stage 1 kernels fit in 1 parallel burst.
    """
    s = parse_stage(stage)
    eff_symbols = parse_symbols(",".join(symbols))
    eff_modes = parse_modes(s, ",".join(modes) if modes is not None else "")
    acct_list = [int(a) for a in accounts]
    if not acct_list:
        raise ValueError("accounts cannot be empty")
    for a in acct_list:
        if a not in VALID_ACCOUNTS:
            raise ValueError(f"Invalid account K{a}; expected K1..K6")

    cpu_used: Dict[int, int] = {a: 0 for a in acct_list}
    gpu_used: Dict[int, int] = {a: 0 for a in acct_list}
    targets: List[Dict[str, Any]] = []

    for mode in eff_modes:
        for sym in eff_symbols:
            cpu_avail = [a for a in acct_list if cpu_used[a] < ACCOUNT_CPU_CAPACITY[a]]
            if cpu_avail:
                best_iid = min(
                    cpu_avail,
                    key=lambda a: (cpu_used[a] / ACCOUNT_CPU_CAPACITY[a], acct_list.index(a)),
                )
                cpu_used[best_iid] += 1
                chosen_accel = "cpu"
            elif allow_gpu:
                gpu_avail = [
                    a for a in acct_list
                    if gpu_used[a] < ACCOUNT_GPU_CAPACITY[a]
                    and not (a == 1 and (cpu_used[1] + gpu_used[1]) >= 1)
                ]
                if not gpu_avail:
                    gpu_avail = [a for a in acct_list if gpu_used[a] < ACCOUNT_GPU_CAPACITY[a]]
                if gpu_avail:
                    best_iid = min(
                        gpu_avail,
                        key=lambda a: (
                            cpu_used[a] + gpu_used[a],
                            gpu_used[a] / ACCOUNT_GPU_CAPACITY[a],
                            acct_list.index(a),
                        ),
                    )
                    gpu_used[best_iid] += 1
                    chosen_accel = "gpu"
                else:
                    best_iid = min(
                        acct_list,
                        key=lambda a: (cpu_used[a] / ACCOUNT_CPU_CAPACITY[a], acct_list.index(a)),
                    )
                    cpu_used[best_iid] += 1
                    chosen_accel = "cpu"
            else:
                best_iid = min(
                    acct_list,
                    key=lambda a: (cpu_used[a] / ACCOUNT_CPU_CAPACITY[a], acct_list.index(a)),
                )
                cpu_used[best_iid] += 1
                chosen_accel = "cpu"

            targets.append({
                "stage": s,
                "iid": best_iid,
                "symbol": sym,
                "mode": mode,
                "accel": chosen_accel,
            })
    return targets


# ---------------------------------------------------------------------------
# Payload Packaging & Kernel Bundle Construction
# ---------------------------------------------------------------------------
def collect_existing_strategies_payload(
    sym: str,
    strategies_dir: Path = V51_STRATEGIES_DIR,
) -> Tuple[Dict[str, str], List[str]]:
    """Packages existing certified `.py` strategies for `sym` so `--strat-dir` screens overlap."""
    sym_u = str(sym).strip().upper()
    sym_dir = strategies_dir / sym_u
    payload: Dict[str, str] = {}
    names: List[str] = []
    if not sym_dir.is_dir():
        return payload, names
    for py_p in sorted(sym_dir.glob("*.py")):
        if not py_p.is_file() or py_p.name == "__init__.py":
            continue
        _assert_safe_filename(py_p.name)
        raw = py_p.read_bytes()
        _assert_no_excluded_symbols(raw.decode("utf-8", errors="ignore"), str(py_p))
        payload[f"/tmp/existing_strategies/{sym_u}/{py_p.name}"] = _encode_bytes_b64(raw)
        names.append(py_p.name)
    return payload, names


def _resolve_stage_components_dirs(
    work_root: Path = WORK_ROOT,
    stage1_components_dir: Optional[Path] = None,
    stage2_components_dir: Optional[Path] = None,
    stage_components_dirs: Optional[Mapping[int, Path]] = None,
) -> Dict[int, Path]:
    resolved: Dict[int, Path] = (
        dict(STAGE_COMPONENTS_DIRS)
        if work_root == WORK_ROOT
        else {s_id: work_root / f"stage{s_id}_components" for s_id in VALID_STAGES}
    )
    if stage1_components_dir is not None and (
        stage1_components_dir != STAGE1_COMPONENTS_DIR or work_root == WORK_ROOT
    ):
        resolved[1] = Path(stage1_components_dir)
    if stage2_components_dir is not None and (
        stage2_components_dir != STAGE2_COMPONENTS_DIR or work_root == WORK_ROOT
    ):
        resolved[2] = Path(stage2_components_dir)
    if stage_components_dirs:
        for st, p in stage_components_dirs.items():
            resolved[int(st)] = Path(p)
    return resolved


def collect_stage_components_payload(
    sym: str,
    *,
    stage: int = 2,
    stage_components_dirs: Optional[Mapping[int, Path]] = None,
    wave_reports_dir: Path = V51_WAVE_REPORTS_DIR,
    include_existing_components: bool = False,
    existing_components_dir: Path = ROOT_DIR / "scratch" / "macro_ta_waves" / "components_rn",
) -> Tuple[Dict[str, str], List[str]]:
    """
    Collects harvested `<sym>_*_disc_components.json` files across upstream stages
    for `ix_super_comp`:
      - Stage 2: `stage1_components`
      - Stage 4: `stage1_components` + `stage3_components`
      - Stage 5: `stage1_components` + `stage3_components` + `stage4_components`
      - Stage 7: `stage1_components` + `stage3_components` + `stage4_components` + `stage6_components`
    Packages them (plus optional `components_rn/<SYM>.json`) as a clean zlib+base64
    archive targeting `/tmp/stage1_components/` with collision-free paths.
    """
    s = parse_stage(stage)
    sym_u = str(sym).strip().upper()
    sym_l = sym_u.lower()
    dirs_map = stage_components_dirs if stage_components_dirs is not None else STAGE_COMPONENTS_DIRS
    src_stages = STAGE_SUPER_COMP_SOURCES.get(s, (1,))

    payload: Dict[str, str] = {}
    names: List[str] = []
    seen_realpaths: set[Path] = set()
    used_dsts: set[str] = set()

    def _add_file(fp: Path, src_stage: int) -> None:
        rp = fp.resolve()
        if not fp.is_file() or rp in seen_realpaths:
            return
        fname_l = fp.name.lower()
        if "ix_super_comp" in fname_l:
            return
        _assert_safe_filename(fp.name)
        raw = fp.read_bytes()
        _assert_no_excluded_symbols(raw.decode("utf-8", errors="ignore"), str(fp))
        seen_realpaths.add(rp)
        rel_name = fp.name if fp.name not in used_dsts else f"s{src_stage}/{fp.name}"
        while rel_name in used_dsts:
            rel_name = f"s{src_stage}_{len(used_dsts)}/{fp.name}"
        used_dsts.add(rel_name)
        payload[f"/tmp/stage1_components/{rel_name}"] = _encode_bytes_b64(raw)
        names.append(rel_name)

    for src_s in src_stages:
        base_d = dirs_map.get(src_s)
        if base_d is not None:
            for root in (Path(base_d), Path(base_d) / sym_u):
                if root.is_dir():
                    for fp in sorted(root.glob(f"{sym_l}_*_disc_components.json")):
                        _add_file(fp, src_s)
        if src_s == 1 and wave_reports_dir.is_dir():
            for fp in sorted(wave_reports_dir.glob(f"{sym_l}_*_disc_components.json")):
                _add_file(fp, src_s)

    if include_existing_components:
        ex_fp = existing_components_dir / f"{sym_u}.json"
        if ex_fp.is_file() and ex_fp.name not in used_dsts:
            _assert_safe_filename(ex_fp.name)
            raw = ex_fp.read_bytes()
            _assert_no_excluded_symbols(raw.decode("utf-8", errors="ignore"), str(ex_fp))
            used_dsts.add(ex_fp.name)
            payload[f"/tmp/stage1_components/{ex_fp.name}"] = _encode_bytes_b64(raw)
            names.append(ex_fp.name)
    return payload, names


def collect_stage1_components_payload(
    sym: str,
    stage1_components_dir: Path = STAGE1_COMPONENTS_DIR,
    wave_reports_dir: Path = V51_WAVE_REPORTS_DIR,
    include_existing_components: bool = False,
    existing_components_dir: Path = ROOT_DIR / "scratch" / "macro_ta_waves" / "components_rn",
) -> Tuple[Dict[str, str], List[str]]:
    """Backward-compatible Stage 2 wrapper around `collect_stage_components_payload`."""
    return collect_stage_components_payload(
        sym,
        stage=2,
        stage_components_dirs={1: stage1_components_dir},
        wave_reports_dir=wave_reports_dir,
        include_existing_components=include_existing_components,
        existing_components_dir=existing_components_dir,
    )


def _kernel_slug(username: str, stage: int, sym: str, mode: str) -> str:
    mode_tok = mode.replace("_", "-")
    return f"{username}/trd-v51-ix-s{stage}-{mode_tok}-{sym.lower()}"


def _kernel_title(stage: int, sym: str, mode: str) -> str:
    mode_tok = mode.replace("_", " ").upper()
    return f"TRD V51 IX S{stage} {mode_tok} {sym.upper()}"


def build_kernel_bundle(
    stage: int,
    iid: int,
    sym: str,
    mode: str,
    accel: str,
    *,
    workers: int = 4,
    max_overlap: float = 0.35,
    n_finalists: int = 12,
    include_existing_components: bool = False,
    work_root: Path = WORK_ROOT,
    strategies_dir: Path = V51_STRATEGIES_DIR,
    stage1_components_dir: Path = STAGE1_COMPONENTS_DIR,
    stage_components_dirs: Optional[Mapping[int, Path]] = None,
    wave_reports_dir: Path = V51_WAVE_REPORTS_DIR,
) -> Dict[str, Any]:
    s = parse_stage(stage)
    iid_i = int(iid)
    if iid_i not in VALID_ACCOUNTS:
        raise ValueError(f"Invalid account iid={iid_i}; expected K1..K6")
    sym_u = str(sym).strip().upper()
    if sym_u in EXCLUDED_SYMBOLS or sym_u not in INDEX_4_SYMBOLS:
        raise ValueError(f"Invalid or excluded index symbol: {sym_u!r}")
    mode_l = str(mode).strip().lower()
    if mode_l not in STAGE_MODES[s]:
        raise ValueError(f"Invalid mode {mode_l!r} for stage {s}")
    accel_l = str(accel).strip().lower()
    if accel_l not in VALID_ACCELS:
        raise ValueError(f"Invalid accel {accel_l!r}; expected {VALID_ACCELS}")

    info = get_instance_info(iid_i)
    user = str(info["username"]).strip()
    slug = _kernel_slug(user, s, sym_u, mode_l)
    title = _kernel_title(s, sym_u, mode_l)

    eff_comp_dirs = _resolve_stage_components_dirs(
        work_root=work_root,
        stage1_components_dir=stage1_components_dir,
        stage_components_dirs=stage_components_dirs,
    )
    payload_b64, packaged_strats = collect_existing_strategies_payload(sym_u, strategies_dir=strategies_dir)
    packaged_comps: List[str] = []
    if mode_l == "ix_super_comp":
        comp_payload, packaged_comps = collect_stage_components_payload(
            sym_u,
            stage=s,
            stage_components_dirs=eff_comp_dirs,
            wave_reports_dir=wave_reports_dir,
            include_existing_components=include_existing_components,
        )
        payload_b64.update(comp_payload)

    kdir = work_root / f"k_s{s}_{mode_l}_{sym_u.lower()}_k{iid_i}_{accel_l}"
    kdir.mkdir(parents=True, exist_ok=True)
    py_name = f"v51_ix_s{s}_{mode_l}_{sym_u.lower()}.py"
    _assert_safe_filename(py_name)

    cli_args = [
        "--symbol", sym_u,
        "--mode", mode_l,
        "--input-root", "/kaggle/input",
        "--out-dir", "/kaggle/working",
        "--strat-dir", "/tmp/existing_strategies",
        "--workers", str(int(workers)),
        "--max-overlap", f"{float(max_overlap):.4f}",
        "--n-finalists", str(int(n_finalists)),
    ]
    if mode_l == "ix_super_comp":
        cli_args.extend(["--comp-dirs", "/tmp/stage1_components"])
    cli_args_literal = ",\n        ".join(repr(a) for a in cli_args)

    code = (
        INDEX_KERNEL_TEMPLATE
        .replace("__STAGE__", str(s))
        .replace("__MODE__", mode_l)
        .replace("__SYMBOL__", sym_u)
        .replace("__IID__", str(iid_i))
        .replace("__ACCEL__", accel_l.upper())
        .replace("__PAYLOAD_FILES_B64__", repr(payload_b64))
        .replace("__CLI_ARGS__", cli_args_literal)
    )

    ast.parse(code)
    py_file = kdir / py_name
    _atomic_write_text(py_file, code)
    py_compile.compile(str(py_file), doraise=True)

    dataset_sources = [
        f"{MACRO_HUB_USER}/trd-10yr-macro-{sym_u.lower()}",
        f"{user}/{CODE_SYNC_SLUG}",
    ]
    for ds in dataset_sources:
        _assert_no_excluded_symbols(ds, "dataset_sources")

    meta: Dict[str, Any] = {
        "id": slug,
        "title": title,
        "code_file": py_name,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": accel_l == "gpu",
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": dataset_sources,
        "competition_sources": [],
        "kernel_sources": [],
    }
    if accel_l == "gpu":
        meta["machine_shape"] = "NvidiaTeslaT4"

    _atomic_write_json(kdir / "kernel-metadata.json", meta)
    bundle = {
        "stage": s,
        "iid": iid_i,
        "username": user,
        "symbol": sym_u,
        "mode": mode_l,
        "accel": accel_l,
        "workers": int(workers),
        "max_overlap": float(max_overlap),
        "n_finalists": int(n_finalists),
        "slug": slug,
        "title": title,
        "kdir": str(kdir),
        "py_file": str(py_file),
        "packaged_strategies": packaged_strats,
        "packaged_components": packaged_comps,
        "meta": meta,
    }
    validate_kernel_bundle(bundle)
    return bundle


def validate_kernel_bundle(bundle: Dict[str, Any]) -> None:
    meta = bundle["meta"]
    py_path = Path(bundle["py_file"])
    code = py_path.read_text(encoding="utf-8")
    ast.parse(code)
    py_compile.compile(str(py_path), doraise=True)

    assert meta["is_private"] is True, "is_private must be True"
    assert meta["enable_internet"] is False, "enable_internet must be False"
    assert meta["enable_tpu"] is False, "enable_tpu must be False"
    assert "rglob(" in code, "Kernel script must use rglob on /kaggle/input"
    assert "ta_edge_sop.four_frontiers.index_specialist_miner" in code
    assert "v5.0" not in code, "v5.1 index kernel must never reference v5.0"

    full_blob = json.dumps(meta) + "\n" + code
    _assert_no_excluded_symbols(full_blob, f"bundle {bundle.get('slug', '')}")

    accel = str(bundle["accel"]).lower()
    if accel == "gpu":
        assert meta["enable_gpu"] is True
        assert meta.get("machine_shape") == "NvidiaTeslaT4"
    else:
        assert meta["enable_gpu"] is False

    expected_slug = meta["id"].split("/", 1)[1]
    expected_from_title = "-".join(meta["title"].lower().split())
    assert expected_slug == expected_from_title, f"Title/slug mismatch: {expected_slug} vs {expected_from_title}"
    assert len(expected_slug) <= 50, f"Kernel slug exceeds 50 chars: {expected_slug}"

    if str(bundle["mode"]).lower() == "ix_super_comp":
        assert "--comp-dirs" in code, "ix_super_comp kernel must pass --comp-dirs"


def _write_staging_metadata(
    stage: int,
    bundles: Sequence[Dict[str, Any]],
    work_root: Path = WORK_ROOT,
) -> Path:
    meta_path = work_root / f"stage{stage}_staging_metadata.json"
    rows = [
        {
            "stage": int(b["stage"]),
            "iid": int(b["iid"]),
            "account_label": f"K{int(b['iid'])}",
            "symbol": str(b["symbol"]),
            "mode": str(b["mode"]),
            "accel": str(b["accel"]),
            "workers": int(b["workers"]),
            "max_overlap": float(b["max_overlap"]),
            "slug": str(b["slug"]),
            "kdir": str(b["kdir"]).replace("\\", "/"),
            "py_file": str(b["py_file"]).replace("\\", "/"),
            "packaged_strategies_count": len(b.get("packaged_strategies") or []),
            "packaged_components_count": len(b.get("packaged_components") or []),
            "packaged_components": list(b.get("packaged_components") or []),
        }
        for b in bundles
    ]
    payload = {
        "pipeline": "V51_INDEX_FOCUS",
        "stage": int(stage),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "kernel_count": len(rows),
        "cpu_slots": sum(1 for r in rows if r["accel"] == "cpu"),
        "gpu_slots": sum(1 for r in rows if r["accel"] == "gpu"),
        "kernels": rows,
    }
    _atomic_write_json(meta_path, payload, check_zero_dollar=True)
    return meta_path


def dry_run_wave(
    stage: int,
    targets: Sequence[Dict[str, Any]],
    *,
    workers: int = 4,
    max_overlap: float = 0.35,
    n_finalists: int = 12,
    include_existing_components: bool = False,
    work_root: Path = WORK_ROOT,
    strategies_dir: Path = V51_STRATEGIES_DIR,
    stage1_components_dir: Path = STAGE1_COMPONENTS_DIR,
    stage_components_dirs: Optional[Mapping[int, Path]] = None,
    wave_reports_dir: Path = V51_WAVE_REPORTS_DIR,
) -> List[Dict[str, Any]]:
    bundles: List[Dict[str, Any]] = []
    for t in targets:
        b = build_kernel_bundle(
            stage,
            t["iid"],
            t["symbol"],
            t["mode"],
            t["accel"],
            workers=workers,
            max_overlap=max_overlap,
            n_finalists=n_finalists,
            include_existing_components=include_existing_components,
            work_root=work_root,
            strategies_dir=strategies_dir,
            stage1_components_dir=stage1_components_dir,
            stage_components_dirs=stage_components_dirs,
            wave_reports_dir=wave_reports_dir,
        )
        bundles.append(b)
        print(
            f"[DRY-RUN S{stage} K{b['iid']} {b['accel'].upper():<3} {b['symbol']:<7} {b['mode']:<15}] "
            f"slug={b['slug']} comps={len(b['packaged_components'])} strats={len(b['packaged_strategies'])}",
            flush=True,
        )
    _write_staging_metadata(stage, bundles, work_root=work_root)
    return bundles


def push_wave(
    stage: int,
    targets: Sequence[Dict[str, Any]],
    *,
    skip_sync: bool = False,
    workers: int = 4,
    max_overlap: float = 0.35,
    n_finalists: int = 12,
    include_existing_components: bool = False,
    work_root: Path = WORK_ROOT,
    manifest_path: Optional[Path] = None,
    strategies_dir: Path = V51_STRATEGIES_DIR,
    stage1_components_dir: Path = STAGE1_COMPONENTS_DIR,
    stage_components_dirs: Optional[Mapping[int, Path]] = None,
    wave_reports_dir: Path = V51_WAVE_REPORTS_DIR,
) -> List[Dict[str, Any]]:
    s = parse_stage(stage)
    eff_manifest = manifest_path if manifest_path is not None else _manifest_path_for_stage(s, work_root=work_root)
    if not skip_sync:
        insts = sorted({int(t["iid"]) for t in targets})
        rc = sync_all_accounts(insts)
        if rc != 0:
            raise RuntimeError(f"Code sync failed with exit code {rc}")

    by_iid: Dict[int, List[Dict[str, Any]]] = {}
    for t in targets:
        by_iid.setdefault(int(t["iid"]), []).append(t)

    built_bundles: List[Dict[str, Any]] = []
    built_lock = threading.Lock()

    def _push_one(t: Dict[str, Any]) -> Dict[str, Any]:
        iid = int(t["iid"])
        b = build_kernel_bundle(
            s,
            iid,
            t["symbol"],
            t["mode"],
            t["accel"],
            workers=workers,
            max_overlap=max_overlap,
            n_finalists=n_finalists,
            include_existing_components=include_existing_components,
            work_root=work_root,
            strategies_dir=strategies_dir,
            stage1_components_dir=stage1_components_dir,
            stage_components_dirs=stage_components_dirs,
            wave_reports_dir=wave_reports_dir,
        )
        if t["mode"] == "ix_super_comp" and not b["packaged_components"]:
            print(
                f"[WARN S{s} K{iid} {t['symbol']:<7}] 0 upstream *_disc_components.json packaged; "
                "kernel will check /kaggle/input via rglob.",
                flush=True,
            )
        res = run_kaggle_cli(iid, ["kernels", "push", "-p", b["kdir"]], check=False, capture_output=True)
        out = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
        ok = (res.returncode == 0) and ("kernel push error" not in out.lower()) and ("error:" not in out.lower())
        used_accel = t["accel"]
        final_bundle = b
        if not ok and t["accel"] == "gpu":
            b_cpu = build_kernel_bundle(
                s,
                iid,
                t["symbol"],
                t["mode"],
                "cpu",
                workers=workers,
                max_overlap=max_overlap,
                n_finalists=n_finalists,
                include_existing_components=include_existing_components,
                work_root=work_root,
                strategies_dir=strategies_dir,
                stage1_components_dir=stage1_components_dir,
                stage_components_dirs=stage_components_dirs,
                wave_reports_dir=wave_reports_dir,
            )
            res2 = run_kaggle_cli(iid, ["kernels", "push", "-p", b_cpu["kdir"]], check=False, capture_output=True)
            out2 = ((res2.stdout or "") + "\n" + (res2.stderr or "")).strip()
            ok = (res2.returncode == 0) and ("kernel push error" not in out2.lower()) and ("error:" not in out2.lower())
            used_accel, out = "cpu", out2
            final_bundle = b_cpu
        with built_lock:
            built_bundles.append(final_bundle)
        print(f"[PUSH S{s} K{iid} {used_accel.upper():<3} {t['symbol']:<7} {t['mode']:<15}] ok={ok} | {out}", flush=True)
        return {
            "stage": s,
            "iid": iid,
            "symbol": t["symbol"],
            "mode": t["mode"],
            "accel": used_accel,
            "slug": final_bundle["slug"],
            "ok": ok,
            "message": out.replace("$", ""),
            "packaged_components": list(final_bundle.get("packaged_components") or []),
        }

    def _push_account(acct_targets: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        acct_targets_sorted = sorted(acct_targets, key=lambda x: 0 if x["accel"] == "gpu" else 1)
        return [_push_one(t) for t in acct_targets_sorted]

    dispatched: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, len(by_iid))) as pool:
        futs = [pool.submit(_push_account, by_iid[iid]) for iid in sorted(by_iid)]
        for fut in futs:
            dispatched.extend(fut.result())

    _write_staging_metadata(s, built_bundles, work_root=work_root)
    payload = {
        "pipeline": "V51_INDEX_FOCUS",
        "stage": s,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "kernel_count": len(dispatched),
        "dispatched": dispatched,
    }
    _atomic_write_json(eff_manifest, payload, check_zero_dollar=True)
    print(f"[IX STAGE {s} MANIFEST SAVED] {len(dispatched)} kernels -> {eff_manifest}", flush=True)
    return dispatched


def _load_manifest(manifest_path: Path) -> List[Dict[str, Any]]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing index focus dispatch manifest: {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return list(data.get("dispatched", []))


def status_wave(
    stage: int,
    *,
    symbols: Optional[Sequence[str]] = None,
    modes: Optional[Sequence[str]] = None,
    work_root: Path = WORK_ROOT,
    manifest_path: Optional[Path] = None,
) -> Dict[str, str]:
    s = parse_stage(stage)
    eff_manifest = manifest_path if manifest_path is not None else _manifest_path_for_stage(s, work_root=work_root)
    items = _load_manifest(eff_manifest)
    if symbols:
        sym_set = {x.upper() for x in symbols}
        items = [it for it in items if str(it.get("symbol", "")).upper() in sym_set]
    if modes:
        mode_set = {m.lower() for m in modes}
        items = [it for it in items if str(it.get("mode", "")).lower() in mode_set]

    def _one(it: Dict[str, Any]) -> Tuple[int, str, str, str, str]:
        iid = int(it["iid"])
        sym = str(it["symbol"]).upper()
        mode = str(it["mode"]).lower()
        accel = str(it.get("accel", "cpu"))
        slug = str(it["slug"])
        res = run_kaggle_cli(iid, ["kernels", "status", slug], check=False, capture_output=True)
        msg = (res.stdout or res.stderr or "").strip()
        return iid, sym, mode, accel, msg

    states: Dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=min(12, max(1, len(items)))) as pool:
        for iid, sym, mode, accel, msg in pool.map(_one, items):
            states[f"{sym}:{mode}"] = msg
            print(f"[STATUS S{s} K{iid} {accel.upper():<3} {sym:<7} {mode:<15}] {msg}", flush=True)
    return states


# ---------------------------------------------------------------------------
# Harvest, Component Collection, Syntax & Overlap Screening
# ---------------------------------------------------------------------------
def _find_harvest_report_path(fdir: Path, sym: str, mode: str) -> Optional[Path]:
    sym_l = sym.lower()
    mode_l = mode.lower()
    cand_names = [f"{sym_l}_{mode_l}_report.json"]
    for fname in cand_names:
        direct = fdir / fname
        if direct.is_file():
            return direct
    for fname in cand_names:
        match = next(fdir.rglob(fname), None)
        if match is not None and match.is_file():
            return match
    return next(fdir.rglob(f"{sym_l}_*_report.json"), None)


def _find_harvest_component_paths(fdir: Path, sym: str, mode: str) -> List[Path]:
    sym_l = sym.lower()
    mode_l = mode.lower()
    exact_name = f"{sym_l}_{mode_l}_disc_components.json"
    found: List[Path] = []
    seen: set[Path] = set()
    for pat in (exact_name, f"{sym_l}_*_disc_components.json"):
        for p in sorted(fdir.rglob(pat)):
            rp = p.resolve()
            if p.is_file() and rp not in seen:
                seen.add(rp)
                found.append(p)
    return found


def _load_existing_manifest_peers(
    fleet_manifest_path: Path,
    symbols: Sequence[str],
) -> Tuple[Dict[str, List[Dict[str, Any]]], set[str]]:
    peers_by_sym: Dict[str, List[Dict[str, Any]]] = {s.upper(): [] for s in symbols}
    existing_ids: set[str] = set()
    data = _read_json_safe(fleet_manifest_path, default={})
    if not isinstance(data, dict):
        return peers_by_sym, existing_ids
    for raw in data.get("strategies") or []:
        if not isinstance(raw, dict):
            continue
        norm, _ = normalize_strategy_record(raw)
        sym = str(norm.get("symbol") or "").upper()
        sid = str(norm.get("strategy_id") or norm.get("candidate_id") or "").strip()
        if sid:
            existing_ids.add(sid)
        if sym in peers_by_sym:
            peers_by_sym[sym].append(norm)
    return peers_by_sym, existing_ids


def _validate_strategy_syntax(code_str: str, target_path: Path) -> Tuple[bool, str]:
    if not isinstance(code_str, str) or not code_str.strip():
        return False, "empty code_str"
    try:
        ast.parse(code_str)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"
    tmp_check = target_path.with_name(f".check_{target_path.name}.{os.getpid()}.{threading.get_ident()}.py")
    try:
        tmp_check.parent.mkdir(parents=True, exist_ok=True)
        tmp_check.write_text(code_str, encoding="utf-8")
        py_compile.compile(str(tmp_check), doraise=True)
        return True, ""
    except Exception as exc:
        return False, f"PyCompileError: {exc}"
    finally:
        if tmp_check.exists():
            tmp_check.unlink(missing_ok=True)


def harvest_wave(
    stage: int,
    *,
    symbols: Optional[Sequence[str]] = None,
    modes: Optional[Sequence[str]] = None,
    max_overlap: float = 0.35,
    work_root: Path = WORK_ROOT,
    manifest_path: Optional[Path] = None,
    dl_dir: Path = HARVEST_DL_DIR,
    reports_dir: Path = V51_WAVE_REPORTS_DIR,
    strategies_dir: Path = V51_STRATEGIES_DIR,
    rejected_dir: Path = V51_REJECTED_OVERLAP_DIR,
    fleet_manifest_path: Path = V51_MANIFEST_PATH,
    stage1_components_dir: Path = STAGE1_COMPONENTS_DIR,
    stage2_components_dir: Path = STAGE2_COMPONENTS_DIR,
    stage_components_dirs: Optional[Mapping[int, Path]] = None,
    ts_cache: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Concurrently downloads Kaggle outputs for Stages 1..5, archives reports to
    `v5.1/wave_reports/`, stages `<sym>_*_disc_components.json` into
    `scratch/v51_index_focus/stage{1..5}_components/`, screens newly certified `.py`
    strategies for syntax + same-symbol overlap (`< max_overlap * 100`), saves passing
    `.py` files to `v5.1/strategies/<SYM>/`, and writes `v51_ix_stage{1..5}_summary.json`.
    """
    s = parse_stage(stage)
    eff_manifest = manifest_path if manifest_path is not None else _manifest_path_for_stage(s, work_root=work_root)
    items = _load_manifest(eff_manifest)
    if symbols:
        sym_set = {x.upper() for x in symbols}
        items = [it for it in items if str(it.get("symbol", "")).upper() in sym_set]
    if modes:
        mode_set = {m.lower() for m in modes}
        items = [it for it in items if str(it.get("mode", "")).lower() in mode_set]

    dl_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    strategies_dir.mkdir(parents=True, exist_ok=True)
    eff_comp_dirs = _resolve_stage_components_dirs(
        work_root=work_root,
        stage1_components_dir=stage1_components_dir,
        stage2_components_dir=stage2_components_dir,
        stage_components_dirs=stage_components_dirs,
    )
    comp_out_dir = eff_comp_dirs[s]
    comp_out_dir.mkdir(parents=True, exist_ok=True)

    max_ov_pct = float(max_overlap) * 100.0 if float(max_overlap) <= 1.0 else float(max_overlap)
    eff_ts_cache = ts_cache if ts_cache is not None else _load_ts_cache(ROOT_DIR)
    peers_by_sym, existing_ids = _load_existing_manifest_peers(fleet_manifest_path, INDEX_4_SYMBOLS)

    def _fetch(it: Dict[str, Any]) -> Tuple[Dict[str, Any], Path, int, str]:
        iid = int(it["iid"])
        sym = str(it["symbol"]).upper()
        mode = str(it["mode"]).lower()
        slug = str(it["slug"])
        fdir = dl_dir / f"s{s}_{mode}_{sym.lower()}"
        fdir.mkdir(parents=True, exist_ok=True)
        res = run_kaggle_cli(iid, ["kernels", "output", slug, "-p", str(fdir)], check=False, capture_output=True)
        msg = (res.stdout or res.stderr or "").strip()
        return it, fdir, res.returncode, msg

    with ThreadPoolExecutor(max_workers=min(12, max(1, len(items)))) as pool:
        fetched = list(pool.map(_fetch, items))

    rows: List[Dict[str, Any]] = []
    rejected_overlap_records: List[Dict[str, Any]] = []
    rejected_syntax_records: List[Dict[str, Any]] = []
    harvested_component_files: List[str] = []

    for it, fdir, rc, msg in fetched:
        sym = str(it["symbol"]).upper()
        if sym in EXCLUDED_SYMBOLS or sym not in INDEX_4_SYMBOLS:
            raise ValueError(f"Refusing excluded/unsupported symbol in harvest: {sym!r}")
        mode = str(it["mode"]).lower()

        comp_paths = _find_harvest_component_paths(fdir, sym, mode)
        saved_comp_names: List[str] = []
        for cp in comp_paths:
            _assert_safe_filename(cp.name)
            comp_raw = cp.read_text(encoding="utf-8")
            _assert_no_excluded_symbols(comp_raw, str(cp))
            dst_cp = comp_out_dir / cp.name
            _atomic_write_text(dst_cp, comp_raw)
            saved_comp_names.append(cp.name)
            harvested_component_files.append(str(dst_cp).replace("\\", "/"))

        rep_p = _find_harvest_report_path(fdir, sym, mode)
        if rep_p is None or not rep_p.is_file():
            print(f"[HARVEST MISS S{s} {sym:<7} {mode:<15}] rc={rc} | {msg}", flush=True)
            continue

        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        rep_fname = f"{sym.lower()}_s{s}_{mode}_report.json" if (mode == "ix_super_comp" and s > 2) else f"{sym.lower()}_{mode}_report.json"
        out_rep_p = reports_dir / rep_fname
        _atomic_write_json(out_rep_p, rep)

        out_sym_dir = strategies_dir / sym
        out_sym_dir.mkdir(parents=True, exist_ok=True)

        certified_fins: List[Dict[str, Any]] = [
            dict(f)
            for f in (rep.get("finalists") or [])
            if isinstance(f, dict) and f.get("holdout_tier") in CERTIFIED_TIERS
        ]
        certified_fins.sort(
            key=lambda x: float((x.get("holdout_viability") or {}).get("comb_ann_return_pct", 0.0) or 0.0),
            reverse=True,
        )

        cert_saved = 0
        cert_rej_ov = 0
        cert_rej_syn = 0
        for fin in certified_fins:
            cid = str(fin.get("candidate_id") or fin.get("strategy_id") or "").strip()
            if not cid:
                continue
            _assert_safe_filename(f"{cid}.py")
            _assert_no_excluded_symbols(cid, "candidate_id")

            code_str = fin.get("code_str")
            if not code_str:
                dl_py = fdir / f"{cid}.py"
                if not dl_py.is_file():
                    dl_py = next(fdir.rglob(f"{cid}.py"), dl_py)
                if dl_py.is_file():
                    code_str = dl_py.read_text(encoding="utf-8")

            target_py = out_sym_dir / f"{cid}.py"
            if not code_str:
                cert_rej_syn += 1
                rejected_syntax_records.append({
                    "symbol": sym,
                    "mode": mode,
                    "candidate_id": cid,
                    "reason": "missing_code",
                })
                continue

            _assert_no_excluded_symbols(code_str, f"strategy {cid}")
            syn_ok, syn_err = _validate_strategy_syntax(code_str, target_py)
            if not syn_ok:
                cert_rej_syn += 1
                rejected_syntax_records.append({
                    "symbol": sym,
                    "mode": mode,
                    "candidate_id": cid,
                    "reason": syn_err,
                })
                continue

            norm_fin, _ = normalize_strategy_record({**fin, "symbol": sym})
            if cid not in existing_ids:
                max_ov = 0.0
                matched_peer = ""
                for peer in peers_by_sym.get(sym, []):
                    if str(peer.get("strategy_id") or peer.get("candidate_id") or "") == cid:
                        continue
                    ov = _pair_max_overlap_pct(norm_fin, peer, ts_cache=eff_ts_cache)
                    if ov > max_ov:
                        max_ov = ov
                        matched_peer = str(peer.get("strategy_id") or peer.get("candidate_id") or "")
                    if max_ov >= max_ov_pct:
                        break
                if max_ov >= max_ov_pct:
                    cert_rej_ov += 1
                    q_path = rejected_dir / sym / f"{cid}.py"
                    _atomic_write_text(q_path, code_str)
                    rejected_overlap_records.append({
                        "symbol": sym,
                        "mode": mode,
                        "candidate_id": cid,
                        "max_overlap_pct": round(max_ov, 2),
                        "limit_pct": round(max_ov_pct, 2),
                        "matched_peer_id": matched_peer,
                        "quarantined_to": str(q_path).replace("\\", "/"),
                    })
                    continue

            _atomic_write_text(target_py, code_str)
            py_compile.compile(str(target_py), doraise=True)
            cert_saved += 1
            if cid not in existing_ids:
                existing_ids.add(cid)
                peers_by_sym.setdefault(sym, []).append(norm_fin)

        certified_count = max(int(rep.get("certified_count", 0) or 0), len(certified_fins))
        rows.append({
            "stage": s,
            "symbol": sym,
            "mode": mode,
            "iid": int(it["iid"]),
            "tested_configs": int(rep.get("tested_configs", 0) or 0),
            "disc_survivors": int(rep.get("disc_survivors_count", 0) or 0),
            "holdout_finalists": int(rep.get("holdout_finalists_count", 0) or 0),
            "certified_count": certified_count,
            "strategies_saved": cert_saved,
            "rejected_overlap_count": cert_rej_ov,
            "rejected_syntax_count": cert_rej_syn,
            "components_saved": saved_comp_names,
            "elapsed_s": float(rep.get("elapsed_s", 0.0) or 0.0),
            "report_path": str(out_rep_p).replace("\\", "/"),
        })
        print(
            f"[HARVEST OK S{s} {sym:<7} {mode:<15}] certified={certified_count}/{rep.get('holdout_finalists_count', 0)} "
            f"| saved={cert_saved} rej_ov={cert_rej_ov} rej_syn={cert_rej_syn} comps={len(saved_comp_names)}",
            flush=True,
        )

    summary = {
        "pipeline": "V51_INDEX_FOCUS",
        "stage": s,
        "harvested_utc": datetime.now(timezone.utc).isoformat(),
        "max_overlap": float(max_overlap),
        "max_overlap_pct": round(max_ov_pct, 2),
        "total_reports": len(rows),
        "total_certified": sum(r["certified_count"] for r in rows),
        "total_saved": sum(r["strategies_saved"] for r in rows),
        "total_rejected_overlap": len(rejected_overlap_records),
        "total_rejected_syntax": len(rejected_syntax_records),
        "harvested_component_files": sorted(set(harvested_component_files)),
        "rejected_overlap": rejected_overlap_records,
        "rejected_syntax": rejected_syntax_records,
        "results": sorted(rows, key=lambda r: (r["mode"], r["symbol"])),
    }
    summary_path = _summary_path_for_stage(s, reports_dir=reports_dir)
    _atomic_write_json(summary_path, summary, check_zero_dollar=True)

    local_meta = {
        "pipeline": "V51_INDEX_FOCUS",
        "stage": s,
        "harvested_utc": summary["harvested_utc"],
        "summary_path": str(summary_path).replace("\\", "/"),
        "components_dir": str(comp_out_dir).replace("\\", "/"),
        "harvested_component_files": summary["harvested_component_files"],
        "total_reports": summary["total_reports"],
        "total_saved": summary["total_saved"],
    }
    _atomic_write_json(work_root / f"stage{s}_harvest_metadata.json", local_meta, check_zero_dollar=True)
    print(
        f"[IX STAGE {s} HARVEST DONE] reports={len(rows)} | certified={summary['total_certified']} "
        f"| saved={summary['total_saved']} -> {summary_path}",
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="v5.1 Equity Index Focus K2/K6/K1 Dispatcher & Harvester")
    parser.add_argument("--stage", type=int, choices=VALID_STAGES, default=1, help="Wave stage: 1..7 (1/3/4=12 kernels; 2/5/6/7=4 kernels)")
    parser.add_argument("--symbols", default="", help="Optional comma-separated subset of SPXUSD,UKXGBP,FRXEUR,HKXHKD")
    parser.add_argument("--modes", default="", help="Optional comma-separated mode subset for the selected stage")
    parser.add_argument("--accounts", default="2,6,1", help="Comma-separated Kaggle account IDs (default: 2,6,1)")
    parser.add_argument(
        "--allow-gpu",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Allow GPU overflow beyond 11 CPU slots on K2/K6/K1 (default: True)",
    )
    parser.add_argument("--workers", type=int, default=4, help="Worker count inside Kaggle container (default: 4)")
    parser.add_argument("--max-overlap", type=float, default=0.35, help="Max same-symbol overlap fraction (default: 0.35)")
    parser.add_argument("--n-finalists", type=int, default=12, help="Max Holdout finalists per mode/symbol (default: 12)")
    parser.add_argument(
        "--include-existing-components",
        action="store_true",
        help="Also bundle scratch/macro_ta_waves/components_rn/<SYM>.json for Stage 2",
    )
    parser.add_argument("--skip-sync", action="store_true", help="Skip syncing trd-10yr-code-sync before pushing")
    parser.add_argument("--dry-run", action="store_true", help="Build and validate kernel bundles without pushing")
    parser.add_argument("--push", action="store_true", help="Push Stage 1 or Stage 2 kernels concurrently")
    parser.add_argument("--status", action="store_true", help="Check Kaggle kernel status for the selected stage")
    parser.add_argument("--harvest", action="store_true", help="Harvest completed reports, components, and certified strategies")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    stage = parse_stage(args.stage)
    symbols = parse_symbols(args.symbols)
    modes = parse_modes(stage, args.modes)
    accounts = parse_accounts(args.accounts)

    if args.dry_run:
        targets = build_index_wave_plan(
            stage,
            symbols=symbols,
            modes=modes,
            accounts=accounts,
            allow_gpu=bool(args.allow_gpu),
        )
        dry_run_wave(
            stage,
            targets,
            workers=int(args.workers),
            max_overlap=float(args.max_overlap),
            n_finalists=int(args.n_finalists),
            include_existing_components=bool(args.include_existing_components),
        )
    elif args.push:
        targets = build_index_wave_plan(
            stage,
            symbols=symbols,
            modes=modes,
            accounts=accounts,
            allow_gpu=bool(args.allow_gpu),
        )
        push_wave(
            stage,
            targets,
            skip_sync=bool(args.skip_sync),
            workers=int(args.workers),
            max_overlap=float(args.max_overlap),
            n_finalists=int(args.n_finalists),
            include_existing_components=bool(args.include_existing_components),
        )
    elif args.status:
        status_wave(stage, symbols=symbols, modes=modes)
    elif args.harvest:
        harvest_wave(stage, symbols=symbols, modes=modes, max_overlap=float(args.max_overlap))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
