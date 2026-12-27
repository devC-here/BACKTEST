#!/usr/bin/env python3
"""
Dukascopy Macro & Equity Kaggle Dispatcher & Harvester (`scripts/dispatch_dukascopy_macro_mining.py`)
====================================================================================================
Dispatches concurrent private, internet-off (`is_private: true`, `enable_internet: false`) Kaggle
mining kernels running `ta_edge_sop.four_frontiers.dukascopy_macro_miner`.

Wave Presets:
1) Default Ready4 Wave (`--wave ready4`, 8 concurrent kernels across `K2, K3, K4`):
  - K3 GPU : XAUUSD macro28 (`roboloxo/trd-duka-macro28-xauusd`)
  - K4 GPU : XAUUSD micro12 (`rohankumarrrrr01/trd-duka-micro12-xauusd`)
  - K2 GPU : XAGUSD macro28 (`devchaudharyyy2/trd-duka-macro28-xagusd`)
  - K2 CPU : XAGUSD micro12, FRXEUR macro28/micro12, HKXHKD macro28/micro12

2) K1-Only All-10 Batch Wave (`--wave k1_all10 --k1-only`, strictly `iid == 1` `devchaudharyyyy`):
  - K1 GPU : `devchaudharyyyy/trd-k1-duka-macro28-all10`
             `--mode macro28 --symbols BCOUSD,WTIUSD,NGASUSD,UKXGBP,SPXUSD,AAPL,FRXEUR,HKXHKD,XAGUSD,XAUUSD`
  - K1 CPU : `devchaudharyyyy/trd-k1-duka-micro12-new6`
             `--mode micro12 --symbols BCOUSD,WTIUSD,NGASUSD,UKXGBP,SPXUSD,AAPL`
  - K1 TPU : `devchaudharyyyy/trd-k1-duka-micro12-rem4` (`enable_tpu: true, enable_gpu: false`)
             `--mode micro12 --symbols FRXEUR,HKXHKD,XAGUSD,XAUUSD`

Usage (PowerShell 5.1, OPENBLAS_NUM_THREADS=1):
  .venv\\Scripts\\python.exe -u scripts/dispatch_dukascopy_macro_mining.py --dry-run
  .venv\\Scripts\\python.exe -u scripts/dispatch_dukascopy_macro_mining.py --wave k1_all10 --k1-only --dry-run
  .venv\\Scripts\\python.exe -u scripts/dispatch_dukascopy_macro_mining.py --wave k1_all10 --k1-only --push --sync
  .venv\\Scripts\\python.exe -u scripts/dispatch_dukascopy_macro_mining.py --wave k1_all10 --k1-only --status
  .venv\\Scripts\\python.exe -u scripts/dispatch_dukascopy_macro_mining.py --wave k1_all10 --k1-only --harvest
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ta_edge_sop.four_frontiers.dukascopy_macro_miner import (  # noqa: E402
    EXCLUDED_ASSETS,
    get_macro_asset_spec,
)
from ta_edge_sop.kaggle_accounts import (  # noqa: E402
    CODE_SYNC_SLUG,
    get_instance_info,
    run_kaggle_cli,
)
from ta_edge_sop.lib.kaggle_wave import sync_all_accounts  # noqa: E402
from ta_edge_sop.ta_core import CERTIFIED_TIERS  # noqa: E402

VALID_MODES: Tuple[str, ...] = ("macro28", "micro12")
VALID_ACCELS: Tuple[str, ...] = ("cpu", "gpu", "tpu")

K1_IID: int = 1
K1_USERNAME: str = "devchaudharyyyy"
MACRO_HUB_IID: int = 2
MACRO_HUB_USER: str = "devchaudharyyy2"

# Exact 8-kernel ready4 wave across K2, K3, K4: (iid, symbol, mode, accel)
READY4_TARGETS: List[Tuple[int, str, str, str]] = [
    (3, "XAUUSD", "macro28", "gpu"),
    (4, "XAUUSD", "micro12", "gpu"),
    (2, "XAGUSD", "macro28", "gpu"),
    (2, "XAGUSD", "micro12", "cpu"),
    (2, "FRXEUR", "macro28", "cpu"),
    (2, "FRXEUR", "micro12", "cpu"),
    (2, "HKXHKD", "macro28", "cpu"),
    (2, "HKXHKD", "micro12", "cpu"),
]

# Exact 3-slot K1-only wave covering all 10 available Dukascopy macro symbols
K1_ALL10_TARGETS: List[Dict[str, Any]] = [
    {
        "iid": K1_IID,
        "slot": "all10",
        "slug": f"{K1_USERNAME}/trd-k1-duka-macro28-all10",
        "title": "TRD K1 Duka Macro28 All10",
        "mode": "macro28",
        "accel": "gpu",
        "symbols": [
            "BCOUSD", "WTIUSD", "NGASUSD", "UKXGBP", "SPXUSD",
            "AAPL", "FRXEUR", "HKXHKD", "XAGUSD", "XAUUSD",
        ],
    },
    {
        "iid": K1_IID,
        "slot": "new6",
        "slug": f"{K1_USERNAME}/trd-k1-duka-micro12-new6",
        "title": "TRD K1 Duka Micro12 New6",
        "mode": "micro12",
        "accel": "cpu",
        "symbols": ["BCOUSD", "WTIUSD", "NGASUSD", "UKXGBP", "SPXUSD", "AAPL"],
    },
    {
        "iid": K1_IID,
        "slot": "rem4",
        "slug": f"{K1_USERNAME}/trd-k1-duka-micro12-rem4",
        "title": "TRD K1 Duka Micro12 Rem4",
        "mode": "micro12",
        "accel": "tpu",
        "symbols": ["FRXEUR", "HKXHKD", "XAGUSD", "XAUUSD"],
    },
]

# Fallback account assignment for remaining Dukascopy macro symbols if targeted explicitly
FALLBACK_SYMBOL_IID: Dict[str, int] = {
    "XAUUSD": 3,
    "XAGUSD": 2,
    "FRXEUR": 2,
    "HKXHKD": 2,
    "BCOUSD": 2,
    "WTIUSD": 3,
    "NGASUSD": 4,
    "UKXGBP": 3,
    "SPXUSD": 4,
    "AAPL": 5,
    "MSFT": 5,
    "NVDA": 5,
    "TSLA": 4,
}

HARVEST_ROOT = ROOT_DIR / "v5.0" / "four_frontiers" / "dukascopy_macro"
KERNEL_WORK_ROOT = ROOT_DIR / "scratch" / "dukascopy_macro_kernels"
MANIFEST_PATH = KERNEL_WORK_ROOT / "dispatch_duka_macro.json"

K1_ALL10_WORK_ROOT = ROOT_DIR / "scratch" / "dukascopy_macro_k1_all10"
K1_ALL10_MANIFEST_PATH = K1_ALL10_WORK_ROOT / "dispatch_duka_macro_k1_all10.json"
K1_ALL10_WARNINGS_PATH = K1_ALL10_WORK_ROOT / "dispatch_duka_macro_k1_all10_warnings.json"

FULL_BLITZ_WORK_ROOT = ROOT_DIR / "scratch" / "dukascopy_macro_full_blitz"
FULL_BLITZ_MANIFEST_PATH = FULL_BLITZ_WORK_ROOT / "dispatch_duka_macro_full_blitz.json"
FULL_BLITZ_WARNINGS_PATH = FULL_BLITZ_WORK_ROOT / "dispatch_duka_macro_full_blitz_warnings.json"

FULL_BLITZ_DEFAULT_ASSETS: List[str] = [
    "BCOUSD", "WTIUSD", "NGASUSD", "UKXGBP", "SPXUSD",
    "AAPL", "MSFT", "FRXEUR", "HKXHKD", "XAGUSD", "XAUUSD",
]

# 20 targets across K2..K5 (18 base across 11 published symbols + 2 stk2 slots when NVDA/TSLA selected)
FULL_BLITZ_TARGETS: List[Dict[str, Any]] = [
    # K2 (iid=2, devchaudharyyy2, 3 base + 2 stk2 when NVDA/TSLA selected)
    {"iid": 2, "slot": "xagusd", "slug": "devchaudharyyy2/trd-fb-macro28-xagusd", "title": "TRD FB Macro28 XAGUSD", "mode": "macro28", "accel": "gpu", "symbols": ["XAGUSD"], "is_batch": False, "use_hub_datasets": True},
    {"iid": 2, "slot": "xagusd", "slug": "devchaudharyyy2/trd-fb-micro12-xagusd", "title": "TRD FB Micro12 XAGUSD", "mode": "micro12", "accel": "cpu", "symbols": ["XAGUSD"], "is_batch": False, "use_hub_datasets": True},
    {"iid": 2, "slot": "euasia2", "slug": "devchaudharyyy2/trd-fb-macro28-euasia2", "title": "TRD FB Macro28 EUASIA2", "mode": "macro28", "accel": "cpu", "symbols": ["FRXEUR", "HKXHKD"], "is_batch": True, "use_hub_datasets": True},
    {"iid": 2, "slot": "stk2", "slug": "devchaudharyyy2/trd-fb-macro28-stk2", "title": "TRD FB Macro28 STK2", "mode": "macro28", "accel": "cpu", "symbols": ["NVDA", "TSLA"], "is_batch": True, "use_hub_datasets": True},
    {"iid": 2, "slot": "stk2", "slug": "devchaudharyyy2/trd-fb-micro12-stk2", "title": "TRD FB Micro12 STK2", "mode": "micro12", "accel": "cpu", "symbols": ["NVDA", "TSLA"], "is_batch": True, "use_hub_datasets": True},
    # K3 (iid=3, roboloxo, 5 slots: 1 GPU + 4 CPU)
    {"iid": 3, "slot": "xauusd", "slug": "roboloxo/trd-fb-macro28-xauusd", "title": "TRD FB Macro28 XAUUSD", "mode": "macro28", "accel": "gpu", "symbols": ["XAUUSD"], "is_batch": False, "use_hub_datasets": True},
    {"iid": 3, "slot": "ukxgbp", "slug": "roboloxo/trd-fb-macro28-ukxgbp", "title": "TRD FB Macro28 UKXGBP", "mode": "macro28", "accel": "cpu", "symbols": ["UKXGBP"], "is_batch": False, "use_hub_datasets": True},
    {"iid": 3, "slot": "ukxgbp", "slug": "roboloxo/trd-fb-micro12-ukxgbp", "title": "TRD FB Micro12 UKXGBP", "mode": "micro12", "accel": "cpu", "symbols": ["UKXGBP"], "is_batch": False, "use_hub_datasets": True},
    {"iid": 3, "slot": "wtiusd", "slug": "roboloxo/trd-fb-macro28-wtiusd", "title": "TRD FB Macro28 WTIUSD", "mode": "macro28", "accel": "cpu", "symbols": ["WTIUSD"], "is_batch": False, "use_hub_datasets": True},
    {"iid": 3, "slot": "frxeur", "slug": "roboloxo/trd-fb-micro12-frxeur", "title": "TRD FB Micro12 FRXEUR", "mode": "micro12", "accel": "cpu", "symbols": ["FRXEUR"], "is_batch": False, "use_hub_datasets": True},
    # K4 (iid=4, rohankumarrrrr01, 5 slots: 1 GPU + 4 CPU)
    {"iid": 4, "slot": "xauusd", "slug": "rohankumarrrrr01/trd-fb-micro12-xauusd", "title": "TRD FB Micro12 XAUUSD", "mode": "micro12", "accel": "gpu", "symbols": ["XAUUSD"], "is_batch": False, "use_hub_datasets": True},
    {"iid": 4, "slot": "spxusd", "slug": "rohankumarrrrr01/trd-fb-macro28-spxusd", "title": "TRD FB Macro28 SPXUSD", "mode": "macro28", "accel": "cpu", "symbols": ["SPXUSD"], "is_batch": False, "use_hub_datasets": True},
    {"iid": 4, "slot": "spxusd", "slug": "rohankumarrrrr01/trd-fb-micro12-spxusd", "title": "TRD FB Micro12 SPXUSD", "mode": "micro12", "accel": "cpu", "symbols": ["SPXUSD"], "is_batch": False, "use_hub_datasets": True},
    {"iid": 4, "slot": "oil2", "slug": "rohankumarrrrr01/trd-fb-macro28-oil2", "title": "TRD FB Macro28 OIL2", "mode": "macro28", "accel": "cpu", "symbols": ["BCOUSD", "NGASUSD"], "is_batch": True, "use_hub_datasets": True},
    {"iid": 4, "slot": "hkxhkd", "slug": "rohankumarrrrr01/trd-fb-micro12-hkxhkd", "title": "TRD FB Micro12 HKXHKD", "mode": "micro12", "accel": "cpu", "symbols": ["HKXHKD"], "is_batch": False, "use_hub_datasets": True},
    # K5 (iid=5, hritiknautiyal, 5 slots: 1 GPU + 4 CPU)
    {"iid": 5, "slot": "msft", "slug": "hritiknautiyal/trd-fb-micro12-msft", "title": "TRD FB Micro12 MSFT", "mode": "micro12", "accel": "gpu", "symbols": ["MSFT"], "is_batch": False, "use_hub_datasets": True},
    {"iid": 5, "slot": "msft", "slug": "hritiknautiyal/trd-fb-macro28-msft", "title": "TRD FB Macro28 MSFT", "mode": "macro28", "accel": "cpu", "symbols": ["MSFT"], "is_batch": False, "use_hub_datasets": True},
    {"iid": 5, "slot": "aapl", "slug": "hritiknautiyal/trd-fb-macro28-aapl", "title": "TRD FB Macro28 AAPL", "mode": "macro28", "accel": "cpu", "symbols": ["AAPL"], "is_batch": False, "use_hub_datasets": True},
    {"iid": 5, "slot": "aapl", "slug": "hritiknautiyal/trd-fb-micro12-aapl", "title": "TRD FB Micro12 AAPL", "mode": "micro12", "accel": "cpu", "symbols": ["AAPL"], "is_batch": False, "use_hub_datasets": True},
    {"iid": 5, "slot": "oil3", "slug": "hritiknautiyal/trd-fb-micro12-oil3", "title": "TRD FB Micro12 OIL3", "mode": "micro12", "accel": "cpu", "symbols": ["WTIUSD", "BCOUSD", "NGASUSD"], "is_batch": True, "use_hub_datasets": True},
]

KERNEL_TEMPLATE = '''#!/usr/bin/env python3
"""Dukascopy Macro & Equity Miner Kernel: __LABEL__ __MODE__ (K__IID__ __ACCEL__)"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import shutil
import subprocess
import sys
from pathlib import Path


def main() -> None:
    k_in = Path("/kaggle/input")
    code_src = None
    for p in k_in.iterdir():
        if "trd-10yr-code-sync" in p.name or (p / "ta_edge_sop").exists():
            code_src = p
            break
    if code_src is None:
        for p in k_in.rglob("ta_edge_sop"):
            if p.is_dir():
                code_src = p.parent
                break
    if code_src is None:
        raise FileNotFoundError("Could not locate trd-10yr-code-sync under /kaggle/input")

    work_repo = Path("/tmp/repo")
    if work_repo.exists():
        shutil.rmtree(work_repo, ignore_errors=True)
    shutil.copytree(code_src, work_repo)

    os.chdir(work_repo)
    sys.path.insert(0, str(work_repo))
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"

    cmd = [
        sys.executable, "-u", "-m", "ta_edge_sop.four_frontiers.dukascopy_macro_miner",
        __SYMBOL_ARGS__,
        "--mode", "__MODE__",
        "--input-root", "/kaggle/input",
        "--work-dir", "/tmp/duka_macro_cache",
        "--out-dir", "/kaggle/working",
        "--timeframes", "__TIMEFRAMES__",
        "--workers", "2",
    ]
    subprocess.run(cmd, check=True, env=env)


if __name__ == "__main__":
    main()
'''

TargetSpec = Union[Tuple[int, str, str, str], Dict[str, Any]]


def _assert_k1_only_iid(iid: int, context: str = "") -> None:
    """Strictly enforces K1-only execution (`iid == 1`, `devchaudharyyyy`)."""
    if int(iid) != K1_IID:
        raise AssertionError(
            f"--k1-only violation{f' ({context})' if context else ''}: "
            f"expected iid=={K1_IID}, got iid={iid}"
        )
    info = get_instance_info(K1_IID)
    username = str(info.get("username", "")).strip()
    if username != K1_USERNAME:
        raise AssertionError(
            f"--k1-only violation{f' ({context})' if context else ''}: "
            f"expected username={K1_USERNAME!r}, got {username!r}"
        )


def _guarded_sync_accounts(insts: Sequence[int], k1_only: bool) -> int:
    inst_list = sorted({int(i) for i in insts})
    if not inst_list:
        raise ValueError("Cannot sync empty instance list.")
    if k1_only:
        for iid in inst_list:
            _assert_k1_only_iid(iid, "sync_all_accounts")
        if inst_list != [K1_IID]:
            raise AssertionError(f"--k1-only sync_all_accounts must be [{K1_IID}], got {inst_list}")
    return sync_all_accounts(inst_list)


def _guarded_kaggle_push(iid: int, kdir: Union[str, Path], k1_only: bool) -> subprocess.CompletedProcess:
    if k1_only:
        _assert_k1_only_iid(iid, "kaggle kernels push")
        meta_path = Path(kdir) / "kernel-metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        slug = str(meta.get("id", ""))
        if not slug.startswith(f"{K1_USERNAME}/"):
            raise AssertionError(
                f"--k1-only slug violation before push: {slug!r} does not start with {K1_USERNAME + '/'!r}"
            )
    return run_kaggle_cli(iid, ["kernels", "push", "-p", str(kdir)], check=False, capture_output=True)


def _work_root_for_wave(wave: str) -> Path:
    if wave == "k1_all10":
        return K1_ALL10_WORK_ROOT
    if wave == "full_blitz":
        return FULL_BLITZ_WORK_ROOT
    return KERNEL_WORK_ROOT


def _manifest_path_for_wave(wave: str) -> Path:
    if wave == "k1_all10":
        return K1_ALL10_MANIFEST_PATH
    if wave == "full_blitz":
        return FULL_BLITZ_MANIFEST_PATH
    return MANIFEST_PATH


def _warnings_path_for_wave(wave: str) -> Path:
    if wave == "k1_all10":
        return K1_ALL10_WARNINGS_PATH
    if wave == "full_blitz":
        return FULL_BLITZ_WARNINGS_PATH
    return KERNEL_WORK_ROOT / "dispatch_duka_macro_warnings.json"


def _parse_modes(modes_arg: str) -> List[str]:
    if not modes_arg.strip():
        return list(VALID_MODES)
    out: List[str] = []
    seen = set()
    for tok in modes_arg.split(","):
        m = tok.strip().lower()
        if not m:
            continue
        if m not in VALID_MODES:
            raise ValueError(f"Invalid mode {m!r}; expected subset of {VALID_MODES}")
        if m not in seen:
            seen.add(m)
            out.append(m)
    if not out:
        raise ValueError("No valid modes specified.")
    return out


def _parse_assets(assets_arg: str, default_assets: List[str]) -> List[str]:
    if not assets_arg.strip():
        return list(default_assets)
    out: List[str] = []
    seen = set()
    for tok in assets_arg.split(","):
        sym = tok.strip().upper()
        if not sym:
            continue
        get_macro_asset_spec(sym)  # validates against EXCLUDED_ASSETS and MACRO_MINER_SPECS
        if sym not in seen:
            seen.add(sym)
            out.append(sym)
    if not out:
        raise ValueError("No valid assets specified.")
    return out


def _kernel_slug(user: str, sym: str, mode: str) -> str:
    return f"{user}/trd-duka-{mode.lower()}-{sym.lower()}"


def _kernel_title(sym: str, mode: str) -> str:
    mode_lbl = "Macro28" if mode.lower() == "macro28" else "Micro12"
    return f"TRD Duka {mode_lbl} {sym.upper()}"


def _normalize_target(item: TargetSpec) -> Dict[str, Any]:
    if isinstance(item, tuple):
        iid, sym, mode, accel = item
        sym_u = str(sym).strip().upper()
        mode_l = str(mode).strip().lower()
        accel_l = str(accel).strip().lower()
        user = str(get_instance_info(int(iid))["username"])
        return {
            "iid": int(iid),
            "slot": sym_u.lower(),
            "symbol": sym_u,
            "symbols": [sym_u],
            "mode": mode_l,
            "accel": accel_l,
            "slug": _kernel_slug(user, sym_u, mode_l),
            "title": _kernel_title(sym_u, mode_l),
            "is_batch": False,
            "use_hub_datasets": False,
        }

    iid = int(item["iid"])
    mode_l = str(item["mode"]).strip().lower()
    accel_l = str(item["accel"]).strip().lower()
    raw_syms = item.get("symbols")
    if raw_syms:
        symbols = [str(s).strip().upper() for s in raw_syms if str(s).strip()]
    else:
        symbols = [str(item["symbol"]).strip().upper()]
    slot = str(item.get("slot") or (symbols[0].lower() if len(symbols) == 1 else "batch")).strip().lower()
    is_batch = bool(item.get("is_batch", len(symbols) > 1 or slot in ("all10", "new6", "rem4")))
    user = str(get_instance_info(iid)["username"])
    slug = str(item.get("slug") or _kernel_slug(user, symbols[0], mode_l))
    title = str(item.get("title") or _kernel_title(symbols[0], mode_l))
    return {
        "iid": iid,
        "slot": slot,
        "symbol": symbols[0] if len(symbols) == 1 else slot.upper(),
        "symbols": symbols,
        "mode": mode_l,
        "accel": accel_l,
        "slug": slug,
        "title": title,
        "is_batch": is_batch,
        "use_hub_datasets": bool(item.get("use_hub_datasets", is_batch or iid == K1_IID)),
    }


def _resolve_targets(
    wave: str,
    assets_arg: str,
    modes_arg: str,
    cpu_only: bool = False,
    k1_only: bool = False,
) -> List[Dict[str, Any]]:
    modes = _parse_modes(modes_arg)
    mode_set = set(modes)
    effective_k1_only = bool(k1_only or wave == "k1_all10")

    if wave == "k1_all10":
        parsed_assets = _parse_assets(assets_arg, []) if assets_arg.strip() else None
        wanted_assets = set(parsed_assets) if parsed_assets is not None else None
        raw_matching = [r for r in K1_ALL10_TARGETS if str(r["mode"]).lower() in mode_set]
        targets: List[Dict[str, Any]] = []
        for raw in raw_matching:
            t = _normalize_target(dict(raw, is_batch=True, use_hub_datasets=True))
            if parsed_assets is not None:
                if len(raw_matching) == 1:
                    t["symbols"] = list(parsed_assets)
                else:
                    filtered = [s for s in t["symbols"] if s in wanted_assets]
                    if not filtered:
                        continue
                    t["symbols"] = filtered
            if cpu_only:
                t["accel"] = "cpu"
            _assert_k1_only_iid(t["iid"], "resolve k1_all10")
            targets.append(t)
        if not targets:
            raise ValueError(f"No k1_all10 targets matched assets={assets_arg!r}, modes={modes_arg!r}")
        return targets

    if wave == "full_blitz":
        wanted_assets = set(_parse_assets(assets_arg, FULL_BLITZ_DEFAULT_ASSETS))
        targets = []
        for raw in FULL_BLITZ_TARGETS:
            if str(raw["mode"]).lower() not in mode_set:
                continue
            filtered = [str(s).strip().upper() for s in raw["symbols"] if str(s).strip().upper() in wanted_assets]
            if not filtered:
                continue
            item = dict(raw)
            item["symbols"] = filtered
            item["is_batch"] = bool(raw.get("is_batch", False))
            item["use_hub_datasets"] = bool(raw.get("use_hub_datasets", True))
            t = _normalize_target(item)
            t["is_batch"] = bool(raw.get("is_batch", False))
            t["use_hub_datasets"] = bool(raw.get("use_hub_datasets", True))
            if cpu_only:
                t["accel"] = "cpu"
            if effective_k1_only:
                _assert_k1_only_iid(t["iid"], "resolve full_blitz")
            targets.append(t)
        if not targets:
            raise ValueError(f"No full_blitz targets matched assets={assets_arg!r}, modes={modes_arg!r}")
        return targets

    if wave == "ready4" and not assets_arg.strip():
        targets = [
            _normalize_target((iid, sym, mode, "cpu" if cpu_only else accel))
            for iid, sym, mode, accel in READY4_TARGETS
            if mode in mode_set
        ]
    else:
        ready4_map: Dict[Tuple[str, str], Tuple[int, str]] = {
            (sym, mode): (iid, accel) for iid, sym, mode, accel in READY4_TARGETS
        }
        default_assets = (
            ["XAUUSD", "XAGUSD", "FRXEUR", "HKXHKD"]
            if wave == "ready4"
            else list(FALLBACK_SYMBOL_IID.keys())
        )
        assets = _parse_assets(assets_arg, default_assets)
        targets = []
        for sym in assets:
            for mode in modes:
                if (sym, mode) in ready4_map:
                    iid, accel = ready4_map[(sym, mode)]
                else:
                    iid = FALLBACK_SYMBOL_IID.get(sym, 2)
                    accel = "cpu"
                targets.append(_normalize_target((iid, sym, mode, "cpu" if cpu_only else accel)))

    if effective_k1_only:
        for t in targets:
            _assert_k1_only_iid(t["iid"], f"resolve wave={wave}")
    return targets


def build_kernel_bundle(
    iid: int,
    sym: str,
    mode: str,
    accel: str,
    timeframes: str = "60,120,180,240",
    work_root: Optional[Path] = None,
    *,
    symbols: Optional[Sequence[str]] = None,
    slug: Optional[str] = None,
    title: Optional[str] = None,
    slot: Optional[str] = None,
    use_hub_datasets: bool = False,
    k1_only: bool = False,
) -> Dict[str, Any]:
    iid_i = int(iid)
    if k1_only:
        _assert_k1_only_iid(iid_i, "build_kernel_bundle")

    accel_l = str(accel).strip().lower()
    if accel_l not in VALID_ACCELS:
        raise ValueError(f"Unsupported accel={accel!r}; expected one of {VALID_ACCELS}")
    mode_l = str(mode).strip().lower()
    if mode_l not in VALID_MODES:
        raise ValueError(f"Unsupported mode={mode!r}; expected one of {VALID_MODES}")

    sym_list = [str(s).strip().upper() for s in (symbols if symbols is not None else [sym]) if str(s).strip()]
    if not sym_list:
        raise ValueError("build_kernel_bundle requires at least one symbol")
    for s in sym_list:
        get_macro_asset_spec(s)

    is_batch = bool((symbols is not None and (len(sym_list) > 1 or bool(slot))) or (slot is not None))
    wroot = work_root if work_root is not None else (K1_ALL10_WORK_ROOT if is_batch else KERNEL_WORK_ROOT)
    info = get_instance_info(iid_i)
    user = str(info["username"])

    slot_tag = (slot or (sym_list[0] if len(sym_list) == 1 else "batch")).lower()
    target_slug = slug or _kernel_slug(user, sym_list[0], mode_l)
    target_title = title or _kernel_title(sym_list[0], mode_l)
    py_name = f"duka_{mode_l}_{slot_tag}.py"
    dir_tag = slot_tag if is_batch else sym_list[0].lower()
    kdir = wroot / f"k_{mode_l}_{dir_tag}_k{iid_i}_{accel_l}"
    kdir.mkdir(parents=True, exist_ok=True)

    if is_batch:
        sym_args_str = f'"--symbols", "{",".join(sym_list)}"'
        label = f"{slot_tag.upper()} ({len(sym_list)} syms)"
    else:
        sym_args_str = f'"--symbol", "{sym_list[0]}"'
        label = sym_list[0]

    code = (
        KERNEL_TEMPLATE
        .replace("__LABEL__", label)
        .replace("__SYMBOL_ARGS__", sym_args_str)
        .replace("__MODE__", mode_l)
        .replace("__IID__", str(iid_i))
        .replace("__ACCEL__", accel_l.upper())
        .replace("__TIMEFRAMES__", timeframes)
    )
    ast.parse(code)
    (kdir / py_name).write_text(code, encoding="utf-8")

    ds_owner = MACRO_HUB_USER if (use_hub_datasets or is_batch) else user
    dataset_sources = [f"{ds_owner}/trd-10yr-macro-{s.lower()}" for s in sym_list] + [f"{user}/{CODE_SYNC_SLUG}"]
    for ds in dataset_sources:
        low_ds = ds.lower()
        if any(ex.lower() in low_ds for ex in EXCLUDED_ASSETS):
            raise AssertionError(f"Excluded asset reference in dataset_sources: {ds}")

    meta: Dict[str, Any] = {
        "id": target_slug,
        "title": target_title,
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

    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {
        "iid": iid_i,
        "username": user,
        "slot": slot_tag,
        "symbol": sym_list[0] if len(sym_list) == 1 else slot_tag.upper(),
        "symbols": sym_list,
        "is_batch": is_batch,
        "use_hub_datasets": bool(use_hub_datasets or is_batch),
        "mode": mode_l,
        "accel": accel_l,
        "slug": target_slug,
        "kdir": str(kdir),
        "py_file": str(kdir / py_name),
        "meta": meta,
    }


def validate_kernel_bundle(bundle: Dict[str, Any], k1_only: bool = False) -> None:
    meta = bundle["meta"]
    code = Path(bundle["py_file"]).read_text(encoding="utf-8")
    ast.parse(code)

    assert meta["is_private"] is True, "is_private must be True"
    assert meta["enable_internet"] is False, "enable_internet must be False"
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

    user = str(bundle["username"])
    sym_list = [str(s).upper() for s in bundle.get("symbols") or [bundle["symbol"]]]
    ds_owner = MACRO_HUB_USER if (bundle.get("use_hub_datasets") or bundle.get("is_batch")) else user
    expected_ds = [f"{ds_owner}/trd-10yr-macro-{s.lower()}" for s in sym_list] + [f"{user}/{CODE_SYNC_SLUG}"]
    assert meta["dataset_sources"] == expected_ds, f"Unexpected dataset_sources: {meta['dataset_sources']}"
    assert all(ex.lower() not in json.dumps(meta).lower() for ex in EXCLUDED_ASSETS)

    if k1_only:
        _assert_k1_only_iid(int(bundle["iid"]), "validate_kernel_bundle")
        assert user == K1_USERNAME
        assert str(meta["id"]).startswith(f"{K1_USERNAME}/")
        assert f"{K1_USERNAME}/{CODE_SYNC_SLUG}" in meta["dataset_sources"]


def _entry_key(entry: Dict[str, Any]) -> Tuple[str, str, str]:
    slug = str(entry.get("slug", "")).lower()
    slot = str(entry.get("slot") or entry.get("symbol") or "").lower()
    mode = str(entry.get("mode", "")).lower()
    return (slug, slot, mode)


def _save_manifest(entries: List[Dict[str, Any]], partial: bool, wave: str = "ready4") -> Path:
    mpath = _manifest_path_for_wave(wave)
    mpath.parent.mkdir(parents=True, exist_ok=True)
    if wave == "k1_all10":
        order = {(str(t["slug"]).lower(), str(t["mode"]).lower()): idx for idx, t in enumerate(K1_ALL10_TARGETS)}
    elif wave == "full_blitz":
        order = {(str(t["slug"]).lower(), str(t["mode"]).lower()): idx for idx, t in enumerate(FULL_BLITZ_TARGETS)}
    else:
        order = {
            (_kernel_slug(str(get_instance_info(iid)["username"]), sym, mode).lower(), mode.lower()): idx
            for idx, (iid, sym, mode, _) in enumerate(READY4_TARGETS)
        }

    def _sort_key(r: Dict[str, Any]) -> int:
        return order.get((str(r.get("slug", "")).lower(), str(r.get("mode", "")).lower()), 999)

    if partial and mpath.exists():
        try:
            existing = json.loads(mpath.read_text(encoding="utf-8"))
        except Exception:
            existing = []
        by_key = {
            (str(e.get("slug", "")).lower(), str(e.get("mode", "")).lower()): e
            for e in existing
            if isinstance(e, dict) and e.get("slug") and e.get("mode")
        }
        for e in entries:
            by_key[(str(e["slug"]).lower(), str(e["mode"]).lower())] = e
        merged = sorted(by_key.values(), key=_sort_key)
    else:
        merged = sorted(entries, key=_sort_key)
    mpath.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    return mpath


def _save_warnings(warnings: List[Dict[str, Any]], wave: str = "ready4") -> Optional[Path]:
    wpath = _warnings_path_for_wave(wave)
    if not warnings:
        if wpath.exists():
            wpath.unlink()
        return None
    wpath.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "wave": wave,
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "warnings": warnings,
    }
    wpath.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return wpath


def _load_manifest(targets: Sequence[TargetSpec], wave: str = "ready4") -> List[Dict[str, Any]]:
    norm_targets = [_normalize_target(t) for t in targets]
    want_slugs = {t["slug"].lower() for t in norm_targets}
    want_sym_modes = {(t["symbol"].upper(), t["mode"].lower()) for t in norm_targets}
    mpath = _manifest_path_for_wave(wave)
    if mpath.exists():
        items = json.loads(mpath.read_text(encoding="utf-8"))
        matched = [
            it for it in items
            if str(it.get("slug", "")).lower() in want_slugs
            or (str(it.get("symbol", "")).upper(), str(it.get("mode", "")).lower()) in want_sym_modes
        ]
        if matched:
            return matched

    return [
        {
            "iid": t["iid"],
            "slot": t["slot"],
            "symbol": t["symbol"],
            "symbols": list(t["symbols"]),
            "is_batch": t["is_batch"],
            "mode": t["mode"],
            "accel": t["accel"],
            "slug": t["slug"],
        }
        for t in norm_targets
    ]


def dry_run_dispatch(
    targets: Sequence[TargetSpec],
    timeframes: str,
    work_root: Optional[Path] = None,
    *,
    wave: str = "ready4",
    k1_only: bool = False,
) -> List[Dict[str, Any]]:
    effective_k1_only = bool(k1_only or wave == "k1_all10")
    wroot = work_root if work_root is not None else _work_root_for_wave(wave)
    bundles: List[Dict[str, Any]] = []
    for raw in targets:
        t = _normalize_target(raw)
        if effective_k1_only:
            _assert_k1_only_iid(t["iid"], "dry_run_dispatch")
        b = build_kernel_bundle(
            t["iid"],
            t["symbol"],
            t["mode"],
            t["accel"],
            timeframes=timeframes,
            work_root=wroot,
            symbols=t["symbols"] if t["is_batch"] else None,
            slug=t["slug"],
            title=t["title"],
            slot=t["slot"] if t["is_batch"] else None,
            use_hub_datasets=t["use_hub_datasets"],
            k1_only=effective_k1_only,
        )
        validate_kernel_bundle(b, k1_only=effective_k1_only)
        bundles.append(b)
        sym_lbl = f"{t['slot']}({len(t['symbols'])})" if t["is_batch"] else t["symbol"]
        print(
            f"[DRY-RUN OK] K{t['iid']} {t['accel'].upper():<3} {sym_lbl:<12} {t['mode']:<7} | "
            f"slug={b['slug']} | tfs={timeframes} | datasets={len(b['meta']['dataset_sources'])} {b['meta']['dataset_sources']}",
            flush=True,
        )
    return bundles


def push_dispatch(
    targets: Sequence[TargetSpec],
    timeframes: str,
    do_sync: bool,
    is_partial: bool,
    *,
    wave: str = "ready4",
    k1_only: bool = False,
) -> Dict[str, Any]:
    norm_targets = [_normalize_target(t) for t in targets]
    effective_k1_only = bool(k1_only or wave == "k1_all10")
    wroot = _work_root_for_wave(wave)

    if effective_k1_only:
        for t in norm_targets:
            _assert_k1_only_iid(t["iid"], "push_dispatch preflight")

    if do_sync:
        insts = sorted({int(t["iid"]) for t in norm_targets})
        rc = _guarded_sync_accounts(insts, k1_only=effective_k1_only)
        if rc != 0:
            raise RuntimeError(f"Code sync failed with exit code {rc}")

    def _push_one(t: Dict[str, Any]) -> Dict[str, Any]:
        iid = int(t["iid"])
        if effective_k1_only:
            _assert_k1_only_iid(iid, "_push_one")
        b = build_kernel_bundle(
            iid,
            t["symbol"],
            t["mode"],
            t["accel"],
            timeframes=timeframes,
            work_root=wroot,
            symbols=t["symbols"] if t["is_batch"] else None,
            slug=t["slug"],
            title=t["title"],
            slot=t["slot"] if t["is_batch"] else None,
            use_hub_datasets=t["use_hub_datasets"],
            k1_only=effective_k1_only,
        )
        validate_kernel_bundle(b, k1_only=effective_k1_only)
        res = _guarded_kaggle_push(iid, b["kdir"], k1_only=effective_k1_only)
        out = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
        ok = (res.returncode == 0) and ("kernel push error" not in out.lower()) and ("error:" not in out.lower())
        used_accel, used_slug = t["accel"], b["slug"]
        sym_lbl = f"{t['slot']}({len(t['symbols'])})" if t["is_batch"] else t["symbol"]
        print(f"[PUSH K{iid} {t['accel'].upper():<3} {sym_lbl:<12} {t['mode']:<7}] ok={ok} | {out}", flush=True)

        if not ok and t["accel"] == "gpu":
            print(f"  [FALLBACK CPU] Retrying {sym_lbl} {t['mode']} on K{iid} CPU...", flush=True)
            b_cpu = build_kernel_bundle(
                iid,
                t["symbol"],
                t["mode"],
                "cpu",
                timeframes=timeframes,
                work_root=wroot,
                symbols=t["symbols"] if t["is_batch"] else None,
                slug=t["slug"],
                title=t["title"],
                slot=t["slot"] if t["is_batch"] else None,
                use_hub_datasets=t["use_hub_datasets"],
                k1_only=effective_k1_only,
            )
            validate_kernel_bundle(b_cpu, k1_only=effective_k1_only)
            res2 = _guarded_kaggle_push(iid, b_cpu["kdir"], k1_only=effective_k1_only)
            out2 = ((res2.stdout or "") + "\n" + (res2.stderr or "")).strip()
            ok = (res2.returncode == 0) and ("kernel push error" not in out2.lower()) and ("error:" not in out2.lower())
            used_accel, used_slug, out = "cpu", b_cpu["slug"], out2
            print(f"  [FALLBACK K{iid} CPU {sym_lbl:<12} {t['mode']:<7}] ok={ok} | {out}", flush=True)

        if not ok:
            raise RuntimeError(f"Push failed for {sym_lbl} {t['mode']} (K{iid}): {out}")
        return {
            "iid": iid,
            "slot": t["slot"],
            "symbol": t["symbol"],
            "symbols": list(t["symbols"]),
            "is_batch": t["is_batch"],
            "mode": t["mode"],
            "accel": used_accel,
            "slug": used_slug,
            "status": "active",
        }

    def _is_kaggle_batch_cap_error(msg: str) -> bool:
        low = msg.lower()
        return (
            "maximum batch cpu session count" in low
            or "maximum concurrent batch" in low
            or ("maximum" in low and "session" in low and ("batch" in low or "cpu" in low or "gpu" in low or "tpu" in low))
            or ("concurrent" in low and "session" in low)
        )

    # Push non-TPU slots first (1 worker thread per account, GPU before CPU) so GPU+CPU land cleanly
    primary_targets = [t for t in norm_targets if t["accel"] != "tpu"]
    tpu_targets = [t for t in norm_targets if t["accel"] == "tpu"]

    dispatched: List[Dict[str, Any]] = []
    primary_raw_errors: List[Tuple[str, Dict[str, Any], Exception]] = []
    if primary_targets:
        by_iid: Dict[int, List[Dict[str, Any]]] = {}
        for t in primary_targets:
            by_iid.setdefault(int(t["iid"]), []).append(t)
        for iid_key in by_iid:
            by_iid[iid_key].sort(key=lambda x: 0 if x["accel"] == "gpu" else 1)

        def _push_account(acct_targets: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Tuple[str, Dict[str, Any], Exception]]]:
            ok_list: List[Dict[str, Any]] = []
            err_list: List[Tuple[str, Dict[str, Any], Exception]] = []
            for t in acct_targets:
                key = f"{t['slot']}:{t['mode']}"
                try:
                    ok_list.append(_push_one(t))
                except Exception as exc:
                    err_list.append((key, t, exc))
            return ok_list, err_list

        with ThreadPoolExecutor(max_workers=len(by_iid)) as pool:
            futs = [pool.submit(_push_account, by_iid[iid_key]) for iid_key in sorted(by_iid)]
            for fut in futs:
                ok_list, err_list = fut.result()
                dispatched.extend(ok_list)
                primary_raw_errors.extend(err_list)

    primary_errors: List[Tuple[str, Exception]] = []
    tpu_errors: List[Tuple[str, Exception]] = []
    warnings: List[Dict[str, Any]] = []

    for key, t, exc in primary_raw_errors:
        if wave == "full_blitz" and len(dispatched) >= 12 and _is_kaggle_batch_cap_error(str(exc)):
            warn_rec = {
                "iid": int(t["iid"]),
                "slot": t["slot"],
                "slug": t["slug"],
                "mode": t["mode"],
                "accel": t["accel"],
                "symbols": list(t["symbols"]),
                "warning": str(exc),
            }
            warnings.append(warn_rec)
            print(
                f"[WARN FULL_BLITZ SLOT SKIPPED] K{t['iid']} {t['slug']} ({t['mode']} {len(t['symbols'])} syms) "
                f"hit batch-cap while {len(dispatched)} slots succeeded: {exc}",
                flush=True,
            )
        else:
            primary_errors.append((key, exc))

    if tpu_targets:
        for t in tpu_targets:
            key = f"{t['slot']}:{t['mode']}"
            try:
                dispatched.append(_push_one(t))
            except Exception as exc:
                # If K1 GPU + K1 CPU (or >= 2 primary slots) succeeded, record TPU batch-cap warning cleanly
                if not primary_errors and len(dispatched) >= 2 and int(t["iid"]) == K1_IID:
                    warn_rec = {
                        "iid": int(t["iid"]),
                        "slot": t["slot"],
                        "slug": t["slug"],
                        "mode": t["mode"],
                        "accel": t["accel"],
                        "symbols": list(t["symbols"]),
                        "warning": str(exc),
                    }
                    warnings.append(warn_rec)
                    print(
                        f"[WARN K1 TPU SKIPPED] {t['slug']} ({t['mode']} {len(t['symbols'])} syms) "
                        f"rejected while {len(dispatched)} primary slots succeeded: {exc}",
                        flush=True,
                    )
                else:
                    tpu_errors.append((key, exc))

    manifest_saved: Optional[Path] = None
    if dispatched:
        manifest_saved = _save_manifest(dispatched, partial=is_partial, wave=wave)
        print(
            f"[DUKA MACRO DISPATCH SAVED] {len(dispatched)}/{len(norm_targets)} active -> {manifest_saved}",
            flush=True,
        )

    warn_saved = _save_warnings(warnings, wave=wave)
    if warn_saved is not None:
        print(f"[DUKA MACRO WARNINGS SAVED] {len(warnings)} -> {warn_saved}", flush=True)

    all_fatal = primary_errors + tpu_errors
    if all_fatal:
        raise RuntimeError("; ".join(f"{k}: {e}" for k, e in all_fatal))

    return {
        "dispatched": dispatched,
        "warnings": warnings,
        "manifest_path": str(manifest_saved) if manifest_saved else "",
        "warnings_path": str(warn_saved) if warn_saved else "",
    }


def status_dispatch(
    targets: Sequence[TargetSpec],
    *,
    wave: str = "ready4",
    k1_only: bool = False,
) -> Dict[str, str]:
    effective_k1_only = bool(k1_only or wave == "k1_all10")
    items = _load_manifest(targets, wave=wave)
    states: Dict[str, str] = {}

    def _one(it: Dict[str, Any]) -> Tuple[int, str, str, str, str, int]:
        iid = int(it["iid"])
        if effective_k1_only:
            _assert_k1_only_iid(iid, "status_dispatch")
        sym = str(it.get("symbol", "")).upper()
        slot = str(it.get("slot") or sym.lower())
        syms = it.get("symbols") or ([sym] if sym else [])
        mode = str(it["mode"]).lower()
        accel = str(it["accel"])
        slug = str(it["slug"])
        res = run_kaggle_cli(iid, ["kernels", "status", slug], check=False, capture_output=True)
        label = slot if it.get("is_batch") or len(syms) > 1 else sym
        return iid, label, mode, accel, (res.stdout or res.stderr or "").strip(), len(syms)

    with ThreadPoolExecutor(max_workers=min(8, max(1, len(items)))) as pool:
        for iid, label, mode, accel, msg, n_syms in pool.map(_one, items):
            states[f"{label}:{mode}"] = msg
            sym_info = f"{label}({n_syms})" if n_syms > 1 else label
            print(f"[STATUS K{iid} {accel.upper():<3} {sym_info:<12} {mode:<7}] {msg}", flush=True)
    return states


def _discover_batch_reports(fdir: Path, mode: str, expected_symbols: Sequence[str]) -> List[Tuple[str, Path]]:
    found: List[Tuple[str, Path]] = []
    seen_syms = set()
    for sym in expected_symbols:
        sym_u = str(sym).upper()
        direct = fdir / f"{sym_u.lower()}_{mode}_report.json"
        rep_p = direct if direct.is_file() else next(fdir.rglob(f"{sym_u.lower()}_{mode}_report.json"), None)
        if rep_p is not None and rep_p.is_file():
            found.append((sym_u, rep_p))
            seen_syms.add(sym_u)

    suffix = f"_{mode}_report.json"
    for rep_p in sorted(fdir.rglob(f"*{suffix}")):
        stem_sym = rep_p.name[: -len(suffix)].upper()
        if stem_sym and stem_sym not in seen_syms:
            found.append((stem_sym, rep_p))
            seen_syms.add(stem_sym)
    return found


def _merge_summary_rows(existing_path: Path, new_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    merged_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if existing_path.is_file():
        try:
            prev = json.loads(existing_path.read_text(encoding="utf-8"))
            for row in prev.get("results", []):
                if isinstance(row, dict) and row.get("symbol") and row.get("mode"):
                    merged_map[(str(row["symbol"]).upper(), str(row["mode"]).lower())] = row
        except Exception:
            pass
    for row in new_rows:
        merged_map[(str(row["symbol"]).upper(), str(row["mode"]).lower())] = row
    rows = sorted(merged_map.values(), key=lambda r: (str(r["mode"]), str(r["symbol"])))
    return {
        "pipeline": "DUKASCOPY_MACRO_MINING",
        "results": rows,
        "total_certified": sum(int(r.get("certified_count", 0)) for r in rows),
    }


def harvest_dispatch(
    targets: Sequence[TargetSpec],
    *,
    wave: str = "ready4",
    k1_only: bool = False,
) -> Dict[str, Any]:
    """
    Downloads Kaggle kernel outputs and stores all `<sym>_<mode>_report.json` and
    certified `.py` strategies under `v5.0/four_frontiers/dukascopy_macro/{mode}/`
    without modifying `v5.0/FLEET_MANIFEST.json`.
    """
    effective_k1_only = bool(k1_only or wave == "k1_all10")
    items = _load_manifest(targets, wave=wave)
    wroot = _work_root_for_wave(wave)
    dl_root = wroot / "harvest"
    dl_root.mkdir(parents=True, exist_ok=True)
    HARVEST_ROOT.mkdir(parents=True, exist_ok=True)

    def _fetch(it: Dict[str, Any]) -> Tuple[Dict[str, Any], Path, int, str]:
        iid = int(it["iid"])
        if effective_k1_only:
            _assert_k1_only_iid(iid, "harvest_dispatch")
        sym = str(it.get("symbol", "")).upper()
        slot = str(it.get("slot") or sym.lower())
        mode = str(it["mode"]).lower()
        slug = str(it["slug"])
        tag = slot if it.get("is_batch") or len(it.get("symbols") or []) > 1 else sym
        fdir = dl_root / f"{mode}_{tag}"
        fdir.mkdir(parents=True, exist_ok=True)
        res = run_kaggle_cli(iid, ["kernels", "output", slug, "-p", str(fdir)], check=False, capture_output=True)
        return it, fdir, res.returncode, (res.stdout or res.stderr or "").strip()

    with ThreadPoolExecutor(max_workers=min(8, max(1, len(items)))) as pool:
        fetched = list(pool.map(_fetch, items))

    summary_rows: List[Dict[str, Any]] = []
    for it, fdir, rc, msg in fetched:
        mode = str(it["mode"]).lower()
        raw_syms = [str(s).upper() for s in it.get("symbols", []) if str(s).strip()]
        if not raw_syms and it.get("symbol"):
            raw_syms = [str(it["symbol"]).upper()]

        discovered = _discover_batch_reports(fdir, mode, raw_syms)
        if not discovered:
            print(f"[HARVEST MISS {it.get('slot', it.get('symbol'))} {mode}] rc={rc} | {msg}", flush=True)
            continue

        for sym, rep_p in discovered:
            rep = json.loads(rep_p.read_text(encoding="utf-8"))
            mode_dir = HARVEST_ROOT / mode
            out_sym_dir = mode_dir / "strategies" / sym
            out_sym_dir.mkdir(parents=True, exist_ok=True)
            out_rep_p = mode_dir / f"{sym.lower()}_{mode}_report.json"
            out_rep_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")

            cert_saved = 0
            for f in rep.get("finalists", []):
                if f.get("holdout_tier") in CERTIFIED_TIERS:
                    cid = str(f["candidate_id"])
                    code_str = f.get("code_str")
                    if not code_str:
                        dl_py = fdir / f"{cid}.py"
                        if not dl_py.is_file():
                            dl_py = next(fdir.rglob(f"{cid}.py"), dl_py)
                        if dl_py.is_file():
                            code_str = dl_py.read_text(encoding="utf-8")
                    if code_str:
                        (out_sym_dir / f"{cid}.py").write_text(code_str, encoding="utf-8")
                        cert_saved += 1

            certified_count = max(int(rep.get("certified_count", 0)), len(list(out_sym_dir.glob("*.py"))))
            summary_rows.append({
                "symbol": sym,
                "mode": mode,
                "accelerator": rep.get("accelerator"),
                "eras": rep.get("eras", []),
                "tested_configs": rep.get("tested_configs", 0),
                "disc_survivors": rep.get("disc_survivors_count", 0),
                "comp_survivors": rep.get("comp_survivors_count", 0),
                "holdout_finalists": rep.get("holdout_finalists_count", 0),
                "certified_count": certified_count,
                "strategies_saved": cert_saved,
                "elapsed_s": rep.get("elapsed_s", 0.0),
            })
            print(
                f"[HARVEST OK {sym:<6} {mode:<7}] certified={certified_count}/{rep.get('holdout_finalists_count', 0)} | "
                f"saved={cert_saved} -> {out_rep_p}",
                flush=True,
            )

    summary_path = HARVEST_ROOT / "DUKA_MACRO_SUMMARY.json"
    summary = _merge_summary_rows(summary_path, summary_rows)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DUKA MACRO HARVEST DONE] total_certified={summary['total_certified']} -> {summary_path}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Dispatch & harvest Dukascopy macro/equity mining kernels.")
    parser.add_argument(
        "--wave",
        choices=["ready4", "all", "k1_all10", "full_blitz"],
        default="ready4",
        help="Wave preset (default: ready4; k1_all10 runs 3 K1-only batch slots; full_blitz runs K2..K5 across all symbols).",
    )
    parser.add_argument(
        "--k1-only",
        action="store_true",
        help="Strictly assert iid==1 (devchaudharyyyy) on every sync_all_accounts and kaggle push/status/harvest call.",
    )
    parser.add_argument("--assets", default="", help="Comma-separated symbols (defaults to wave preset).")
    parser.add_argument("--modes", default="macro28,micro12", help="Comma-separated modes: macro28,micro12.")
    parser.add_argument("--timeframes", default="60,120,180,240", help="Comma-separated timeframes in minutes.")
    parser.add_argument("--cpu-only", action="store_true", help="Force CPU execution instead of GPU/TPU.")
    parser.add_argument("--sync", action="store_true", help="Sync local repo to Kaggle code-sync before push.")
    parser.add_argument("--dry-run", action="store_true", help="Build & validate kernel scripts/metadata without pushing.")
    parser.add_argument("--push", action="store_true", help="Push kernels to Kaggle.")
    parser.add_argument("--status", action="store_true", help="Check Kaggle kernel status.")
    parser.add_argument("--harvest", action="store_true", help="Download reports & certified strategies.")
    args = parser.parse_args()

    effective_k1_only = bool(args.k1_only or args.wave == "k1_all10")
    targets = _resolve_targets(
        wave=args.wave,
        assets_arg=args.assets,
        modes_arg=args.modes,
        cpu_only=bool(args.cpu_only),
        k1_only=effective_k1_only,
    )
    tfs = args.timeframes.strip() or "60,120,180,240"
    if args.wave == "k1_all10":
        is_partial = len(targets) < len(K1_ALL10_TARGETS) or bool(args.assets.strip())
    elif args.wave == "full_blitz":
        is_partial = len(targets) < len(FULL_BLITZ_TARGETS) or bool(args.assets.strip())
    else:
        is_partial = len(targets) < len(READY4_TARGETS)

    if args.dry_run:
        dry_run_dispatch(targets, timeframes=tfs, wave=args.wave, k1_only=effective_k1_only)
        return
    if args.push:
        push_dispatch(
            targets,
            timeframes=tfs,
            do_sync=bool(args.sync),
            is_partial=is_partial,
            wave=args.wave,
            k1_only=effective_k1_only,
        )
    if args.status:
        status_dispatch(targets, wave=args.wave, k1_only=effective_k1_only)
    if args.harvest:
        harvest_dispatch(targets, wave=args.wave, k1_only=effective_k1_only)
    if not (args.dry_run or args.push or args.status or args.harvest):
        status_dispatch(targets, wave=args.wave, k1_only=effective_k1_only)


if __name__ == "__main__":
    main()
