#!/usr/bin/env python3
"""
v5.1 Multi-Asset K1..K6 Wave Dispatcher & Harvester (`scripts/dispatch_v51_multiasset_wave.py`)
=============================================================================================
High-parallelism Kaggle K1..K6 dispatcher for `v5.1` Metals (`XAUUSD`, `XAGUSD`),
Indices (`SPXUSD`, `UKXGBP`, `FRXEUR`, `HKXHKD`), and Stocks (`AAPL`, `MSFT`, `NVDA`, `TSLA`).

Supports seven mining modes:
  - `macro28`    : `ta_edge_sop.four_frontiers.dukascopy_macro_miner --mode macro28`
  - `micro12`    : `ta_edge_sop.four_frontiers.dukascopy_macro_miner --mode micro12`
  - `ma_swarm_b` : `ta_edge_sop.symbol_miner_10yr --family MA_SWARM_B`
  - `compose_c1` : `ta_edge_sop.symbol_miner_10yr --family MA_C1 --compose`
  - `compose_nt` : `ta_edge_sop.symbol_miner_10yr --family MA_NT2 --compose --exclude-comp-keys-file`
  - `compose_v2` : `ta_edge_sop.symbol_miner_10yr --family MA_C1_V2 --compose-v2`
  - `rn_surgical`: `ta_edge_sop.symbol_miner_10yr --family MA_RN1 --surgical-seeds-file`

Guardrails:
  - Strictly `is_private: true`, `enable_internet: false`, and `enable_tpu: false`
    unless explicitly requested (`--accel tpu`).
  - Uses `rglob` on `/kaggle/input` to locate `trd-10yr-code-sync` and `trd-10yr-macro-<sym>`.
  - Harvests reports to `v5.1/wave_reports/` and certified `.py` strategies to
    `v5.1/strategies/<SYMBOL>/` (NEVER touches `v5.0/`, `USDJPY`, or `USATECHIDXUSD`).
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import ast
import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import sys
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ta_edge_sop.intraday_families_10yr import FAMILY_NAMES  # noqa: E402
from ta_edge_sop.kaggle_accounts import (  # noqa: E402
    CODE_SYNC_SLUG,
    get_instance_info,
    run_kaggle_cli,
)
from ta_edge_sop.lib.kaggle_wave import sync_all_accounts  # noqa: E402
from ta_edge_sop.ta_core import CERTIFIED_TIERS  # noqa: E402

V51_DIR = ROOT_DIR / "v5.1"
V51_WAVE_REPORTS_DIR = V51_DIR / "wave_reports"
V51_STRATEGIES_DIR = V51_DIR / "strategies"
MACRO_TA_WAVES_DIR = ROOT_DIR / "scratch" / "macro_ta_waves"
COMPONENTS_RN_DIR = MACRO_TA_WAVES_DIR / "components_rn"
SEEN_COMP_KEYS_DIR = MACRO_TA_WAVES_DIR / "seen_comp_keys"
WORK_ROOT = ROOT_DIR / "scratch" / "v51_multiasset_waves"
MANIFEST_PATH = WORK_ROOT / "dispatch_v51_manifest.json"
HARVEST_DL_DIR = WORK_ROOT / "harvest"

MACRO_HUB_USER = "devchaudharyyy2"
EXCLUDED_SYMBOLS: Tuple[str, ...] = ("USDJPY", "USATECHIDXUSD")

V51_METALS: Tuple[str, ...] = ("XAUUSD", "XAGUSD")
V51_INDICES: Tuple[str, ...] = ("SPXUSD", "UKXGBP", "FRXEUR", "HKXHKD")
V51_STOCKS: Tuple[str, ...] = ("AAPL", "MSFT", "NVDA", "TSLA")
V51_SYMBOLS: Tuple[str, ...] = V51_METALS + V51_INDICES + V51_STOCKS

VALID_MODES: Tuple[str, ...] = (
    "macro28",
    "micro12",
    "ma_swarm_b",
    "compose_c1",
    "compose_nt",
    "compose_v2",
    "rn_surgical",
)
VALID_ACCELS: Tuple[str, ...] = ("cpu", "gpu", "tpu")
VALID_ACCOUNTS: Tuple[int, ...] = (1, 2, 3, 4, 5, 6)

MA_SWARM_B_FAMILIES = (
    "OX_01,OX_02,OX_03,FX_01,FX_02,FX_03,RX_01,RX_02,RX_03,"
    "KX_01,KX_02,KX_03,QX_01,QX_02,QX_03,VX_01,VX_02,VX_03"
)

_RN_SWARM_PREFIXES: Tuple[str, ...] = (
    "KX_", "QX_", "VX_", "OX_", "FX_", "RX_", "AX_", "EX_", "HX_", "MX_", "CX_", "SX_", "SW_", "MR_",
)
_NON_COMPOSITE_SKIP_TOKENS: Tuple[str, ...] = (
    "compose", "c01", "notrail", "macro28", "micro12", "rn_surgical",
)
MODE_REPORT_KEYS: Dict[str, str] = {
    "macro28": "macro28",
    "micro12": "micro12",
    "ma_swarm_b": "ma_swarm_b",
    "compose_c1": "c01",
    "compose_nt": "c01_notrail",
    "compose_v2": "compose_v2",
    "rn_surgical": "ma_rn1",
}
SYMBOL_MINER_MODE_SPECS: Dict[str, Dict[str, Any]] = {
    "ma_swarm_b": {
        "family": "MA_SWARM_B",
        "extra_args": ("--families", MA_SWARM_B_FAMILIES),
    },
    "compose_c1": {
        "family": "MA_C1",
        "extra_args": ("--compose", "--components-file", "/tmp/components.json", "--report-key", "c01"),
    },
    "compose_nt": {
        "family": "MA_NT2",
        "extra_args": (
            "--compose",
            "--components-file", "/tmp/components.json",
            "--report-key", "c01_notrail",
            "--exclude-comp-keys-file", "/tmp/exclude_keys.json",
        ),
    },
    "compose_v2": {
        "family": "MA_C1_V2",
        "extra_args": ("--compose-v2", "--components-file", "/tmp/components.json", "--report-key", "compose_v2"),
    },
    "rn_surgical": {
        "family": "MA_RN1",
        "extra_args": ("--surgical-seeds-file", "/tmp/seeds.json"),
    },
}

DEFAULT_MACRO_TIMEFRAMES = "60,120,180,240"
DEFAULT_STOCK_TIMEFRAMES = "30,60,120,180,240"

# Account priority order for balanced K1..K6 saturation (K2..K6 have 5 CPU slots each; K1 has 1 CPU + 1 GPU)
ACCOUNT_ALLOCATION_ORDER: Tuple[int, ...] = (2, 3, 4, 5, 6, 1)
ACCOUNT_CPU_CAPACITY: Dict[int, int] = {1: 1, 2: 5, 3: 5, 4: 5, 5: 5, 6: 5}
ACCOUNT_GPU_CAPACITY: Dict[int, int] = {1: 1, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1}


DUKA_KERNEL_TEMPLATE = '''#!/usr/bin/env python3
"""v5.1 Dukascopy Macro/Micro Miner: __SYMBOL__ __MODE__ (K__IID__ __ACCEL__)"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import shutil
import subprocess
import sys
from pathlib import Path

SYMBOL = "__SYMBOL__"


def _locate_code_sync(k_in: Path) -> Path:
    for p in sorted(k_in.rglob("dukascopy_macro_miner.py")):
        if p.is_file() and p.parent.name == "four_frontiers" and p.parent.parent.name == "ta_edge_sop":
            return p.parent.parent.parent
    for p in sorted(k_in.rglob("ta_edge_sop")):
        if p.is_dir() and (p / "four_frontiers" / "dukascopy_macro_miner.py").is_file():
            return p.parent
    raise FileNotFoundError("Could not locate trd-10yr-code-sync (ta_edge_sop/four_frontiers) under /kaggle/input")


def main() -> None:
    k_in = Path("/kaggle/input")
    code_src = _locate_code_sync(k_in)

    work_repo = Path("/tmp/repo")
    if work_repo.exists():
        shutil.rmtree(work_repo, ignore_errors=True)
    shutil.copytree(code_src, work_repo)

    os.chdir(work_repo)
    sys.path.insert(0, str(work_repo))
    env = os.environ.copy()
    env["PYTHONPATH"] = str(work_repo)
    env["PYTHONUNBUFFERED"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"

    cmd = [
        sys.executable, "-u", "-m", "ta_edge_sop.four_frontiers.dukascopy_macro_miner",
        "--symbol", "__SYMBOL__",
        "--mode", "__MODE__",
        "--input-root", "/kaggle/input",
        "--work-dir", "/tmp/duka_macro_cache",
        "--out-dir", "/kaggle/working",
        "--timeframes", "__TIMEFRAMES__",
        "--workers", "__WORKERS__",
    ]
    subprocess.run(cmd, check=True, env=env)


if __name__ == "__main__":
    main()
'''


SYMBOL_MINER_PAYLOAD_KERNEL_TEMPLATE = '''#!/usr/bin/env python3
"""v5.1 Symbol Miner (__MODE__): __SYMBOL__ (K__IID__ __ACCEL__)"""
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
PAYLOAD_FILES_B64 = __PAYLOAD_FILES_B64__


def _locate_code_sync(k_in: Path) -> Path:
    for p in sorted(k_in.rglob("dukascopy_macro_miner.py")):
        if p.is_file() and p.parent.name == "four_frontiers" and p.parent.parent.name == "ta_edge_sop":
            return p.parent.parent.parent
    for p in sorted(k_in.rglob("ta_edge_sop")):
        if p.is_dir() and (p / "symbol_miner_10yr.py").is_file():
            return p.parent
    raise FileNotFoundError("Could not locate trd-10yr-code-sync under /kaggle/input")


def _locate_macro_symbol_dir(k_in: Path, sym: str) -> Path:
    ds_name = f"trd-10yr-macro-{sym.lower()}"
    for sp in sorted(k_in.rglob("split_10yr_100_100.json")):
        try:
            data = json.loads(sp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if str(data.get("symbol", "")).strip().upper() == sym or ds_name in str(sp).lower():
            return sp.parent
    for ap in sorted(k_in.rglob(f"audit_{sym}.json")):
        if ap.is_file():
            return ap.parent
    raise FileNotFoundError(f"Could not locate {ds_name} under /kaggle/input via rglob")


def main() -> None:
    k_in = Path("/kaggle/input")
    code_src = _locate_code_sync(k_in)

    work_repo = Path("/tmp/repo")
    if work_repo.exists():
        shutil.rmtree(work_repo, ignore_errors=True)
    shutil.copytree(code_src, work_repo)

    ticks_root = Path("/tmp/ticks_10yr")
    ticks_root.mkdir(parents=True, exist_ok=True)
    sym_src = _locate_macro_symbol_dir(k_in, SYMBOL)
    link_p = ticks_root / SYMBOL
    if link_p.is_symlink() or link_p.exists():
        if link_p.is_symlink() or link_p.is_file():
            link_p.unlink()
        else:
            shutil.rmtree(link_p, ignore_errors=True)
    link_p.symlink_to(sym_src, target_is_directory=True)

    for fname, b64_txt in PAYLOAD_FILES_B64.items():
        raw = zlib.decompress(base64.b64decode(b64_txt.encode("ascii")))
        out_fp = Path(fname)
        out_fp.parent.mkdir(parents=True, exist_ok=True)
        out_fp.write_bytes(raw)

    os.chdir(work_repo)
    sys.path.insert(0, str(work_repo))
    env = os.environ.copy()
    env["TRD_10YR_VAULT_DIR"] = str(ticks_root)
    env["PYTHONPATH"] = str(work_repo)
    env["PYTHONUNBUFFERED"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"

    cmd = [
        sys.executable, "-u", "-m", "ta_edge_sop.symbol_miner_10yr",
        __CLI_ARGS__
    ]
    subprocess.run(cmd, check=True, env=env)


if __name__ == "__main__":
    main()
'''


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2))


def parse_symbols(symbols_arg: str = "") -> List[str]:
    if not str(symbols_arg or "").strip():
        return list(V51_SYMBOLS)
    out: List[str] = []
    for tok in symbols_arg.split(","):
        sym = tok.strip().upper()
        if not sym:
            continue
        if sym in EXCLUDED_SYMBOLS:
            raise ValueError(f"Symbol {sym!r} is permanently excluded.")
        if sym not in V51_SYMBOLS:
            raise ValueError(f"Unsupported v5.1 symbol {sym!r}; expected subset of {V51_SYMBOLS}")
        if sym not in out:
            out.append(sym)
    if not out:
        raise ValueError("No valid symbols provided.")
    return out


def parse_modes(modes_arg: str = "") -> List[str]:
    if not str(modes_arg or "").strip():
        return list(VALID_MODES)
    out: List[str] = []
    for tok in modes_arg.split(","):
        m = tok.strip().lower()
        if not m:
            continue
        if m not in VALID_MODES:
            raise ValueError(f"Unsupported mode {m!r}; expected subset of {VALID_MODES}")
        if m not in out:
            out.append(m)
    if not out:
        raise ValueError("No valid modes provided.")
    return out


def parse_accounts(accounts_arg: str = "") -> List[int]:
    if not str(accounts_arg or "").strip():
        return list(ACCOUNT_ALLOCATION_ORDER)
    out: List[int] = []
    for tok in accounts_arg.split(","):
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


def default_timeframes_for_symbol(sym: str, override: str = "") -> str:
    if str(override or "").strip():
        return str(override).strip()
    return DEFAULT_STOCK_TIMEFRAMES if sym in V51_STOCKS else DEFAULT_MACRO_TIMEFRAMES


def build_wave_plan(
    symbols: Sequence[str],
    modes: Sequence[str],
    accounts: Sequence[int] = ACCOUNT_ALLOCATION_ORDER,
    accel: str = "auto",
) -> List[Dict[str, Any]]:
    """
    Assigns `(symbol, mode)` tasks across `K1..K6` balancing load across accounts.
    In `accel='auto'`, uses `cpu` by default (respecting `enable_tpu=False`) so all
    26 CPU batch slots across K1..K6 can run cleanly without TPU/GPU quota collisions;
    explicit `gpu` / `tpu` / `cpu` forces that accelerator.
    """
    acct_list = [int(a) for a in accounts]
    if not acct_list:
        raise ValueError("accounts cannot be empty")
    accel_l = str(accel).strip().lower()
    if accel_l not in ("auto", *VALID_ACCELS):
        raise ValueError(f"Unsupported accel={accel!r}; expected auto, cpu, gpu, or tpu")

    used_slots: Dict[int, int] = {a: 0 for a in acct_list}
    targets: List[Dict[str, Any]] = []

    for mode in modes:
        for sym in symbols:
            # Pick account with lowest (used / capacity) ratio, tie-broken by acct_list order
            best_iid = min(
                acct_list,
                key=lambda a: (used_slots[a] / max(1, ACCOUNT_CPU_CAPACITY.get(a, 5)), acct_list.index(a)),
            )
            used_slots[best_iid] += 1
            chosen_accel = "cpu" if accel_l == "auto" else accel_l
            targets.append({
                "iid": best_iid,
                "symbol": sym,
                "mode": mode,
                "accel": chosen_accel,
            })
    return targets


def _manifest_for_wave(wave_tag: str = "") -> Path:
    wt = str(wave_tag or "").strip().lower()
    return (WORK_ROOT / f"dispatch_v51_{wt}_manifest.json") if wt else MANIFEST_PATH


def _encode_payload_b64(data: Any) -> str:
    raw = json.dumps(data, separators=(",", ":")).encode("utf-8")
    return base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")


def _read_json_safe(path: Path, default: Any = None) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _iter_non_composite_reports(sym: str, reports_dir: Path) -> List[Dict[str, Any]]:
    """Loads non-composite wave reports for `sym`, skipping composite/macro/micro/surgical waves."""
    if not reports_dir.is_dir():
        return []
    out: List[Dict[str, Any]] = []
    for rep_p in sorted(reports_dir.glob(f"{sym.lower()}_*_report.json")):
        rname = rep_p.name.lower()
        if any(tok in rname for tok in _NON_COMPOSITE_SKIP_TOKENS):
            continue
        rep = _read_json_safe(rep_p)
        if not isinstance(rep, dict):
            continue
        if str(rep.get("family", "")).upper() in ("C01", "C01_V2") or "COMPOSITE" in str(rep.get("family_name", "")).upper():
            continue
        out.append(rep)
    return out


def _load_compose_components(
    sym: str,
    *,
    components_dir: Optional[Path] = None,
    reports_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Collects `FAMILY_NAMES`-validated Discovery components deduplicated by `candidate_id` (highest `disc_score`)."""
    eff_comp_dir = components_dir if components_dir is not None else COMPONENTS_RN_DIR
    eff_rep_dir = reports_dir if reports_dir is not None else V51_WAVE_REPORTS_DIR
    by_cid: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []

    def _consider(item: Any) -> None:
        if not isinstance(item, dict):
            return
        if item.get("family") not in FAMILY_NAMES or "disc_ts" not in item:
            return
        cid = str(item.get("candidate_id") or "").strip()
        if not cid:
            return
        if cid not in by_cid:
            order.append(cid)
            by_cid[cid] = item
        elif float(item.get("disc_score") or 0.0) > float(by_cid[cid].get("disc_score") or 0.0):
            by_cid[cid] = item

    crn_data = _read_json_safe(eff_comp_dir / f"{sym.upper()}.json", default=[])
    if isinstance(crn_data, list):
        for item in crn_data:
            _consider(item)

    for rep in _iter_non_composite_reports(sym, eff_rep_dir):
        for key in ("disc_survivors", "top_positive_components"):
            for item in rep.get(key, []) or []:
                _consider(item)

    return [by_cid[cid] for cid in order]


def _load_seen_comp_keys(
    sym: str,
    *,
    seen_dir: Optional[Path] = None,
    reports_dir: Optional[Path] = None,
) -> List[str]:
    """Loads previously evaluated composite candidate IDs and sorted component-set keys for `sym`."""
    eff_seen_dir = seen_dir if seen_dir is not None else SEEN_COMP_KEYS_DIR
    eff_rep_dir = reports_dir if reports_dir is not None else V51_WAVE_REPORTS_DIR
    keys: set[str] = set()

    loaded = _read_json_safe(eff_seen_dir / f"{sym.upper()}.json", default=[])
    if isinstance(loaded, list):
        keys.update(str(x) for x in loaded if x)

    if eff_rep_dir.is_dir():
        report_paths = sorted(
            set(eff_rep_dir.glob(f"{sym.lower()}_*compose*_report.json"))
            | set(eff_rep_dir.glob(f"{sym.lower()}_*c01*_report.json"))
        )
        for rep_p in report_paths:
            rep = _read_json_safe(rep_p)
            if not isinstance(rep, dict):
                continue
            for src in list(rep.get("finalists", []) or []) + list(rep.get("top_disc_diagnostic", []) or []):
                if not isinstance(src, dict):
                    continue
                cid = str(src.get("candidate_id") or "").strip()
                if cid:
                    keys.add(cid)
                comps = src.get("components") or []
                if isinstance(comps, list) and comps:
                    ck = "|".join(sorted(str(x.get("candidate_id", "")) for x in comps if isinstance(x, dict)))
                    if ck.strip("|"):
                        keys.add(ck)

    return sorted(keys)


def _rn_seed_mode_key(seed: Dict[str, Any]) -> Tuple[str, int, str]:
    params = seed.get("params") or {}
    return (
        str(seed.get("family", "")).upper(),
        int(seed.get("tf", 0) or 0),
        str(params.get("mode") or params.get("pa_mode") or params.get("osc") or ""),
    )


def _build_v51_rn_seeds(
    sym: str,
    *,
    components_dir: Optional[Path] = None,
    reports_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """
    Collects Discovery-only surgical refinement seeds for `sym` from `components_rn/<SYM>.json`
    and non-composite `v5.1/wave_reports/<sym>_ma_swarm_b_report.json`.
    STRICT HOLDOUT QUARANTINE: reads ONLY Discovery fields (never finalist or holdout blocks).
    """
    eff_comp_dir = components_dir if components_dir is not None else COMPONENTS_RN_DIR
    eff_rep_dir = reports_dir if reports_dir is not None else V51_WAVE_REPORTS_DIR
    sym_u = sym.strip().upper()
    min_tf = 30 if sym_u in V51_STOCKS else 45

    swarm_seeds: List[Tuple[float, Dict[str, Any]]] = []
    se_ta_seeds: List[Tuple[float, Dict[str, Any]]] = []

    def _append_seed(entry: Any, bonus: float) -> None:
        if not isinstance(entry, dict):
            return
        fam = str(entry.get("family", "")).upper()
        tf_min = int(entry.get("tf", 0) or 0)
        params = entry.get("params")
        if tf_min < min_tf or fam not in FAMILY_NAMES or not isinstance(params, dict):
            return
        item = (
            float(entry.get("diag_score", 0.0) or 0.0) + bonus,
            {"family": fam, "tf": tf_min, "params": dict(params)},
        )
        if fam.startswith(_RN_SWARM_PREFIXES):
            swarm_seeds.append(item)
        elif fam.startswith(("SE_", "TA_")):
            se_ta_seeds.append(item)

    crn_data = _read_json_safe(eff_comp_dir / f"{sym_u}.json", default=[])
    if isinstance(crn_data, list):
        for comp in crn_data:
            _append_seed(comp, 2.0)

    for rep in _iter_non_composite_reports(sym_u, eff_rep_dir):
        for comp in list(rep.get("top_positive_components", []) or []) + list(rep.get("disc_survivors", []) or []):
            _append_seed(comp, 2.0)
        for diag in rep.get("top_disc_diagnostic", []) or []:
            if not isinstance(diag, dict):
                continue
            d15 = diag.get("disc_15_19") or {}
            d21 = diag.get("disc_21_26") or {}
            if (
                float(d15.get("ann_return_pct", 0.0) or 0.0) > 0.35
                and float(d21.get("ann_return_pct", 0.0) or 0.0) > 0.35
                and float(d15.get("pf", 0.0) or 0.0) >= 1.05
                and float(d21.get("pf", 0.0) or 0.0) >= 1.05
            ):
                _append_seed(diag, 0.0)

    swarm_seeds.sort(key=lambda x: x[0], reverse=True)
    se_ta_seeds.sort(key=lambda x: x[0], reverse=True)
    selected: List[Dict[str, Any]] = []
    seen_keys: set[Tuple[str, int, str]] = set()
    for bucket, cap in ((swarm_seeds, 10), (se_ta_seeds, 8)):
        added = 0
        for _, seed in bucket:
            sk = _rn_seed_mode_key(seed)
            if sk in seen_keys:
                continue
            seen_keys.add(sk)
            selected.append(seed)
            added += 1
            if added >= cap or len(selected) >= 18:
                break
    return selected


def _kernel_slug(username: str, sym: str, mode: str, wave_tag: str = "") -> str:
    mode_tok = mode.replace("_", "-")
    wt = str(wave_tag or "").strip().lower()
    prefix = f"trd-v51-{wt}" if wt else "trd-v51"
    return f"{username}/{prefix}-{mode_tok}-{sym.lower()}"


def _kernel_title(sym: str, mode: str, wave_tag: str = "") -> str:
    mode_tok = mode.replace("_", " ").upper()
    wt = str(wave_tag or "").strip().upper()
    prefix = f"TRD V51 {wt}" if wt else "TRD V51"
    return f"{prefix} {mode_tok} {sym.upper()}"


def build_kernel_bundle(
    iid: int,
    sym: str,
    mode: str,
    accel: str,
    *,
    timeframes: str = "",
    workers: Optional[int] = None,
    work_root: Path = WORK_ROOT,
    wave_tag: str = "",
) -> Optional[Dict[str, Any]]:
    iid_i = int(iid)
    if iid_i not in VALID_ACCOUNTS:
        raise ValueError(f"Invalid account iid={iid_i}; expected K1..K6")
    sym_u = str(sym).strip().upper()
    if sym_u in EXCLUDED_SYMBOLS or sym_u not in V51_SYMBOLS:
        raise ValueError(f"Invalid or excluded symbol: {sym_u!r}")
    mode_l = str(mode).strip().lower()
    if mode_l not in VALID_MODES:
        raise ValueError(f"Invalid mode: {mode_l!r}")
    accel_l = str(accel).strip().lower()
    if accel_l not in VALID_ACCELS:
        raise ValueError(f"Invalid accel: {accel_l!r}")

    info = get_instance_info(iid_i)
    user = str(info["username"]).strip()
    wt = str(wave_tag or "").strip().lower()
    slug = _kernel_slug(user, sym_u, mode_l, wave_tag=wt)
    title = _kernel_title(sym_u, mode_l, wave_tag=wt)
    tfs = default_timeframes_for_symbol(sym_u, timeframes)

    if workers is None:
        eff_workers = 16 if mode_l in SYMBOL_MINER_MODE_SPECS else 2
    else:
        eff_workers = int(workers)

    payload_b64: Dict[str, str] = {}
    if mode_l in ("compose_c1", "compose_nt", "compose_v2"):
        comps = _load_compose_components(sym_u)
        if len(comps) < 2:
            print(f"[SKIP K{iid_i} {sym_u:<7} {mode_l:<11}] only {len(comps)} valid components (< 2)", flush=True)
            return None
        payload_b64["/tmp/components.json"] = _encode_payload_b64(comps)
        if mode_l == "compose_nt":
            payload_b64["/tmp/exclude_keys.json"] = _encode_payload_b64(_load_seen_comp_keys(sym_u))
    elif mode_l == "rn_surgical":
        seeds = _build_v51_rn_seeds(sym_u)
        if not seeds:
            print(f"[SKIP K{iid_i} {sym_u:<7} {mode_l:<11}] 0 surgical seeds", flush=True)
            return None
        payload_b64["/tmp/seeds.json"] = _encode_payload_b64(seeds)

    dir_prefix = f"k_{wt}_{mode_l}" if wt else f"k_{mode_l}"
    kdir = work_root / f"{dir_prefix}_{sym_u.lower()}_k{iid_i}_{accel_l}"
    kdir.mkdir(parents=True, exist_ok=True)
    py_name = f"v51_{wt}_{mode_l}_{sym_u.lower()}.py" if wt else f"v51_{mode_l}_{sym_u.lower()}.py"

    if mode_l in SYMBOL_MINER_MODE_SPECS:
        spec = SYMBOL_MINER_MODE_SPECS[mode_l]
        cli_args = [
            "--symbol", sym_u,
            "--family", str(spec["family"]),
            *spec["extra_args"],
            "--timeframes", tfs,
            "--max-holdout-finalists", "14",
            "--target-risk-usd", "75.0",
            "--workers", str(eff_workers),
            "--out-dir", "/kaggle/working",
        ]
        cli_args_literal = ",\n        ".join(repr(a) for a in cli_args)
        code = (
            SYMBOL_MINER_PAYLOAD_KERNEL_TEMPLATE
            .replace("__MODE__", mode_l.upper())
            .replace("__SYMBOL__", sym_u)
            .replace("__IID__", str(iid_i))
            .replace("__ACCEL__", accel_l.upper())
            .replace("__PAYLOAD_FILES_B64__", repr(payload_b64))
            .replace("__CLI_ARGS__", cli_args_literal)
        )
    else:
        code = (
            DUKA_KERNEL_TEMPLATE
            .replace("__SYMBOL__", sym_u)
            .replace("__MODE__", mode_l)
            .replace("__IID__", str(iid_i))
            .replace("__ACCEL__", accel_l.upper())
            .replace("__TIMEFRAMES__", tfs)
            .replace("__WORKERS__", str(eff_workers))
        )

    ast.parse(code)
    _atomic_write_text(kdir / py_name, code)

    dataset_sources = [
        f"{MACRO_HUB_USER}/trd-10yr-macro-{sym_u.lower()}",
        f"{user}/{CODE_SYNC_SLUG}",
    ]
    for ds in dataset_sources:
        if any(ex.lower() in ds.lower() for ex in EXCLUDED_SYMBOLS):
            raise AssertionError(f"Excluded asset reference in dataset_sources: {ds}")

    meta: Dict[str, Any] = {
        "id": slug,
        "title": title,
        "code_file": py_name,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": accel_l == "gpu",
        "enable_tpu": accel_l == "tpu",
        "enable_internet": False,
        "dataset_sources": dataset_sources,
        "competition_sources": [],
        "kernel_sources": [],
    }
    if accel_l == "gpu":
        meta["machine_shape"] = "NvidiaTeslaT4"
    elif accel_l == "tpu":
        meta["machine_shape"] = "TpuV5E8"

    _atomic_write_json(kdir / "kernel-metadata.json", meta)
    bundle = {
        "iid": iid_i,
        "username": user,
        "symbol": sym_u,
        "mode": mode_l,
        "accel": accel_l,
        "timeframes": tfs,
        "slug": slug,
        "title": title,
        "kdir": str(kdir),
        "py_file": str(kdir / py_name),
        "meta": meta,
    }
    validate_kernel_bundle(bundle)
    return bundle


def validate_kernel_bundle(bundle: Dict[str, Any]) -> None:
    meta = bundle["meta"]
    code = Path(bundle["py_file"]).read_text(encoding="utf-8")
    ast.parse(code)

    assert meta["is_private"] is True, "is_private must be True"
    assert meta["enable_internet"] is False, "enable_internet must be False"
    assert "rglob(" in code, "Kernel script must use rglob on /kaggle/input"
    assert "v5.0" not in code, "v5.1 kernel must never reference v5.0"
    full_blob = (json.dumps(meta) + "\n" + code).lower()
    for ex in EXCLUDED_SYMBOLS:
        assert ex.lower() not in full_blob, f"Excluded symbol {ex} leaked into bundle"

    accel = str(bundle["accel"]).lower()
    if accel == "gpu":
        assert meta["enable_gpu"] is True
        assert meta["enable_tpu"] is False
        assert meta.get("machine_shape") == "NvidiaTeslaT4"
    elif accel == "tpu":
        assert meta["enable_tpu"] is True
        assert meta["enable_gpu"] is False
        assert meta.get("machine_shape") == "TpuV5E8"
    else:
        assert meta["enable_gpu"] is False
        assert meta["enable_tpu"] is False

    expected_slug = meta["id"].split("/", 1)[1]
    expected_from_title = "-".join(meta["title"].lower().split())
    assert expected_slug == expected_from_title, f"Title/slug mismatch: {expected_slug} vs {expected_from_title}"


def dry_run_wave(
    targets: Sequence[Dict[str, Any]],
    *,
    timeframes: str = "",
    workers: Optional[int] = None,
    work_root: Path = WORK_ROOT,
    wave_tag: str = "",
) -> List[Dict[str, Any]]:
    bundles: List[Dict[str, Any]] = []
    for t in targets:
        b = build_kernel_bundle(
            t["iid"],
            t["symbol"],
            t["mode"],
            t["accel"],
            timeframes=timeframes,
            workers=workers,
            work_root=work_root,
            wave_tag=wave_tag,
        )
        if b is None:
            continue
        bundles.append(b)
        print(
            f"[DRY-RUN K{b['iid']} {b['accel'].upper():<3} {b['symbol']:<7} {b['mode']:<11}] "
            f"slug={b['slug']} tfs={b['timeframes']}",
            flush=True,
        )
    return bundles


def push_wave(
    targets: Sequence[Dict[str, Any]],
    *,
    do_sync: bool = False,
    timeframes: str = "",
    workers: Optional[int] = None,
    work_root: Path = WORK_ROOT,
    manifest_path: Optional[Path] = None,
    wave_tag: str = "",
) -> List[Dict[str, Any]]:
    eff_manifest = manifest_path if manifest_path is not None else _manifest_for_wave(wave_tag)
    if do_sync:
        insts = sorted({int(t["iid"]) for t in targets})
        rc = sync_all_accounts(insts)
        if rc != 0:
            raise RuntimeError(f"Code sync failed with exit code {rc}")

    by_iid: Dict[int, List[Dict[str, Any]]] = {}
    for t in targets:
        by_iid.setdefault(int(t["iid"]), []).append(t)

    def _push_one(t: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        iid = int(t["iid"])
        b = build_kernel_bundle(
            iid,
            t["symbol"],
            t["mode"],
            t["accel"],
            timeframes=timeframes,
            workers=workers,
            work_root=work_root,
            wave_tag=wave_tag,
        )
        if b is None:
            return None
        res = run_kaggle_cli(iid, ["kernels", "push", "-p", b["kdir"]], check=False, capture_output=True)
        out = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
        ok = (res.returncode == 0) and ("kernel push error" not in out.lower()) and ("error:" not in out.lower())
        used_accel = t["accel"]
        if not ok and t["accel"] == "gpu":
            b_cpu = build_kernel_bundle(
                iid,
                t["symbol"],
                t["mode"],
                "cpu",
                timeframes=timeframes,
                workers=workers,
                work_root=work_root,
                wave_tag=wave_tag,
            )
            if b_cpu is not None:
                res2 = run_kaggle_cli(iid, ["kernels", "push", "-p", b_cpu["kdir"]], check=False, capture_output=True)
                out2 = ((res2.stdout or "") + "\n" + (res2.stderr or "")).strip()
                ok = (res2.returncode == 0) and ("kernel push error" not in out2.lower()) and ("error:" not in out2.lower())
                used_accel, out = "cpu", out2
        print(f"[PUSH K{iid} {used_accel.upper():<3} {t['symbol']:<7} {t['mode']:<11}] ok={ok} | {out}", flush=True)
        return {
            "iid": iid,
            "symbol": t["symbol"],
            "mode": t["mode"],
            "accel": used_accel,
            "slug": b["slug"],
            "ok": ok,
            "message": out,
        }

    def _push_account(acct_targets: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        acct_targets_sorted = sorted(acct_targets, key=lambda x: 0 if x["accel"] == "gpu" else 1)
        out_recs: List[Dict[str, Any]] = []
        for t in acct_targets_sorted:
            rec = _push_one(t)
            if rec is not None:
                out_recs.append(rec)
        return out_recs

    dispatched: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, len(by_iid))) as pool:
        futs = [pool.submit(_push_account, by_iid[iid]) for iid in sorted(by_iid)]
        for fut in futs:
            dispatched.extend(fut.result())

    payload = {
        "pipeline": "V51_MULTIASSET_WAVE",
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "dispatched": dispatched,
    }
    _atomic_write_json(eff_manifest, payload)
    print(f"[V51 MANIFEST SAVED] {len(dispatched)} kernels -> {eff_manifest}", flush=True)
    return dispatched


def _load_manifest(manifest_path: Path = MANIFEST_PATH) -> List[Dict[str, Any]]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing v5.1 dispatch manifest: {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return list(data.get("dispatched", []))


def status_wave(
    *,
    symbols: Optional[Sequence[str]] = None,
    modes: Optional[Sequence[str]] = None,
    manifest_path: Optional[Path] = None,
    wave_tag: str = "",
) -> Dict[str, str]:
    items = _load_manifest(manifest_path if manifest_path is not None else _manifest_for_wave(wave_tag))
    if symbols:
        sym_set = {s.upper() for s in symbols}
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
            print(f"[STATUS K{iid} {accel.upper():<3} {sym:<7} {mode:<10}] {msg}", flush=True)
    return states


def _find_harvest_report_path(fdir: Path, sym: str, mode: str) -> Optional[Path]:
    sym_l = sym.lower()
    mode_l = mode.lower()
    cand_keys = [
        MODE_REPORT_KEYS.get(mode_l, mode_l),
        mode_l,
        "c01",
        "c01_notrail",
        "compose_v2",
        "ma_rn1",
    ]
    seen: set[str] = set()
    cand_names: List[str] = []
    for k in cand_keys:
        fname = f"{sym_l}_{k}_report.json"
        if fname not in seen:
            seen.add(fname)
            cand_names.append(fname)

    for fname in cand_names:
        direct = fdir / fname
        if direct.is_file():
            return direct
    for fname in cand_names:
        match = next(fdir.rglob(fname), None)
        if match is not None and match.is_file():
            return match
    return next(fdir.rglob(f"{sym_l}_*_report.json"), None)


def harvest_wave(
    *,
    symbols: Optional[Sequence[str]] = None,
    modes: Optional[Sequence[str]] = None,
    manifest_path: Optional[Path] = None,
    dl_dir: Path = HARVEST_DL_DIR,
    reports_dir: Path = V51_WAVE_REPORTS_DIR,
    strategies_dir: Path = V51_STRATEGIES_DIR,
    wave_tag: str = "",
) -> Dict[str, Any]:
    """
    Downloads Kaggle outputs concurrently and writes reports to `v5.1/wave_reports/`
    and certified `.py` strategies to `v5.1/strategies/<SYMBOL>/` (never touching `v5.0/`).
    """
    wt = str(wave_tag or "").strip().lower()
    items = _load_manifest(manifest_path if manifest_path is not None else _manifest_for_wave(wt))
    if symbols:
        sym_set = {s.upper() for s in symbols}
        items = [it for it in items if str(it.get("symbol", "")).upper() in sym_set]
    if modes:
        mode_set = {m.lower() for m in modes}
        items = [it for it in items if str(it.get("mode", "")).lower() in mode_set]

    dl_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    strategies_dir.mkdir(parents=True, exist_ok=True)

    def _fetch(it: Dict[str, Any]) -> Tuple[Dict[str, Any], Path, int, str]:
        iid = int(it["iid"])
        sym = str(it["symbol"]).upper()
        mode = str(it["mode"]).lower()
        slug = str(it["slug"])
        fdir = dl_dir / (f"{wt}_{mode}_{sym.lower()}" if wt else f"{mode}_{sym.lower()}")
        fdir.mkdir(parents=True, exist_ok=True)
        res = run_kaggle_cli(iid, ["kernels", "output", slug, "-p", str(fdir)], check=False, capture_output=True)
        msg = (res.stdout or res.stderr or "").strip()
        return it, fdir, res.returncode, msg

    with ThreadPoolExecutor(max_workers=min(12, max(1, len(items)))) as pool:
        fetched = list(pool.map(_fetch, items))

    rows: List[Dict[str, Any]] = []
    for it, fdir, rc, msg in fetched:
        sym = str(it["symbol"]).upper()
        mode = str(it["mode"]).lower()
        rep_p = _find_harvest_report_path(fdir, sym, mode)
        if rep_p is None or not rep_p.is_file():
            print(f"[HARVEST MISS {sym:<7} {mode:<11}] rc={rc} | {msg}", flush=True)
            continue

        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        out_name = f"{sym.lower()}_{wt}_{mode}_report.json" if wt else f"{sym.lower()}_{mode}_report.json"
        out_rep_p = reports_dir / out_name
        _atomic_write_json(out_rep_p, rep)

        out_sym_dir = strategies_dir / sym
        out_sym_dir.mkdir(parents=True, exist_ok=True)

        cert_saved = 0
        for f in rep.get("finalists", []) or []:
            if f.get("holdout_tier") not in CERTIFIED_TIERS:
                continue
            cid = str(f["candidate_id"])
            code_str = f.get("code_str")
            if not code_str:
                dl_py = fdir / f"{cid}.py"
                if not dl_py.is_file():
                    dl_py = next(fdir.rglob(f"{cid}.py"), dl_py)
                if dl_py.is_file():
                    code_str = dl_py.read_text(encoding="utf-8")
            if code_str:
                _atomic_write_text(out_sym_dir / f"{cid}.py", code_str)
                cert_saved += 1

        certified_count = max(int(rep.get("certified_count", 0)), cert_saved)
        rows.append({
            "symbol": sym,
            "mode": mode,
            "iid": int(it["iid"]),
            "tested_configs": int(rep.get("tested_configs", 0)),
            "disc_survivors": int(rep.get("disc_survivors_count", 0)),
            "holdout_finalists": int(rep.get("holdout_finalists_count", 0)),
            "certified_count": certified_count,
            "strategies_saved": cert_saved,
            "elapsed_s": float(rep.get("elapsed_s", 0.0)),
            "report_path": str(out_rep_p),
        })
        print(
            f"[HARVEST OK {sym:<7} {mode:<10}] certified={certified_count}/{rep.get('holdout_finalists_count', 0)} "
            f"| saved={cert_saved} -> {out_sym_dir}",
            flush=True,
        )

    summary = {
        "pipeline": "V51_MULTIASSET_WAVE",
        "harvested_utc": datetime.now(timezone.utc).isoformat(),
        "total_reports": len(rows),
        "total_certified": sum(r["certified_count"] for r in rows),
        "results": sorted(rows, key=lambda r: (r["mode"], r["symbol"])),
    }
    summary_name = f"v51_{wt}_wave_summary.json" if wt else "v51_wave_summary.json"
    summary_path = reports_dir / summary_name
    _atomic_write_json(summary_path, summary)
    print(
        f"[V51 HARVEST DONE] reports={len(rows)} | total_certified={summary['total_certified']} -> {summary_path}",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="v5.1 Multi-Asset K1..K6 Wave Dispatcher & Harvester")
    parser.add_argument("--symbols", default="", help="Comma-separated v5.1 symbols (default: all 10)")
    parser.add_argument(
        "--modes",
        default="",
        help="Comma-separated modes: macro28,micro12,ma_swarm_b,compose_c1,compose_nt,compose_v2,rn_surgical (default: all)",
    )
    parser.add_argument("--accounts", default="", help="Comma-separated Kaggle account IDs (default: 2,3,4,5,6,1)")
    parser.add_argument("--accel", default="auto", choices=("auto", "cpu", "gpu", "tpu"), help="Accelerator mode")
    parser.add_argument("--timeframes", default="", help="Override comma-separated timeframes")
    parser.add_argument("--workers", type=int, default=None, help="Override worker count inside Kaggle kernel")
    parser.add_argument("--wave-tag", default="", help="Optional wave tag (e.g. w3) for isolated slugs/manifests/reports")
    parser.add_argument("--sync", action="store_true", help="Sync trd-10yr-code-sync before pushing")
    parser.add_argument("--dry-run", action="store_true", help="Build and validate kernel bundles without pushing")
    parser.add_argument("--push", action="store_true", help="Push kernels concurrently across K1..K6")
    parser.add_argument("--status", action="store_true", help="Check status of dispatched v5.1 kernels")
    parser.add_argument("--harvest", action="store_true", help="Harvest completed reports & certified strategies to v5.1/")
    args = parser.parse_args()

    symbols = parse_symbols(args.symbols)
    modes = parse_modes(args.modes)
    accounts = parse_accounts(args.accounts)

    if args.sync and not args.push:
        rc = sync_all_accounts(accounts)
        if rc != 0:
            raise SystemExit(rc)

    if args.dry_run:
        targets = build_wave_plan(symbols, modes, accounts=accounts, accel=args.accel)
        dry_run_wave(targets, timeframes=args.timeframes, workers=args.workers, wave_tag=args.wave_tag)
    elif args.push:
        targets = build_wave_plan(symbols, modes, accounts=accounts, accel=args.accel)
        push_wave(targets, do_sync=args.sync, timeframes=args.timeframes, workers=args.workers, wave_tag=args.wave_tag)
    elif args.status:
        status_wave(symbols=symbols, modes=modes, wave_tag=args.wave_tag)
    elif args.harvest:
        harvest_wave(symbols=symbols, modes=modes, wave_tag=args.wave_tag)
    elif not args.sync:
        parser.print_help()


if __name__ == "__main__":
    main()
