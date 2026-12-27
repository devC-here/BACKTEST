#!/usr/bin/env python3
"""
13-Symbol Dukascopy Macro & Equity Parallel TA/PA Wave Dispatcher & Harvester
(`scripts/dispatch_macro_ta_wave_10yr.py`)
=============================================================================
Ports the `v5.0` wave dispatcher (`scripts/dispatch_ta_wave_10yr.py`) to ALL 13
Dukascopy macro & stock symbols under workspace `scratch/macro_ta_waves/`, saving
certified strategies to `v5.0/macro_strategies/<SYM>/` and atomically updating
`v5.0/MACRO_FLEET_MANIFEST.json` (`v5.0/FLEET_MANIFEST.json` is NEVER modified,
and `USDJPY` / `USATECHIDXUSD` are NEVER touched).

Account Map (TPU-first `TpuV5E8` primaries across `K2..K5`, overflow across `K1..K5` including `K1` via `cpu`/`gpu`):
  - K2 (3): XAUUSD, XAGUSD, FRXEUR
  - K3 (3): HKXHKD, UKXGBP, WTIUSD
  - K4 (4): SPXUSD, BCOUSD, NGASUSD, AAPL
  - K5 (3): MSFT, NVDA, TSLA

Wave Presets (`MACRO_WAVE_PRESETS`):
  - MA_CORE    : 13 TA core families
  - MA_SESWMR  : 15 Session / Swing / Mean-Reversion families
  - MA_SWARM_A : 18 Modular Swarm families (MX/CX/SX/AX/EX/HX)
  - MA_SWARM_B : 18 Modular Swarm families (OX/FX/RX/KX/QX/VX)

Smart Timeframes:
  - Stocks (`AAPL`, `MSFT`, `NVDA`, `TSLA`): `30,60,120,180,240`
  - Macro / Commodity / Index (9 symbols): `60,120,180,240`
  - Overridable via `--timeframes`.

Usage (PowerShell 5.1, OPENBLAS_NUM_THREADS=1):
  .venv\\Scripts\\python.exe -u scripts/dispatch_macro_ta_wave_10yr.py --ta-id MA_CORE --dry-run
  .venv\\Scripts\\python.exe -u scripts/dispatch_macro_ta_wave_10yr.py --ta-id MA_CORE --push
  .venv\\Scripts\\python.exe -u scripts/dispatch_macro_ta_wave_10yr.py --ta-id MA_CORE --status
  .venv\\Scripts\\python.exe -u scripts/dispatch_macro_ta_wave_10yr.py --ta-id MA_CORE --harvest
  .venv\\Scripts\\python.exe -u scripts/dispatch_macro_ta_wave_10yr.py --build-rn-seeds --fresh-only
  .venv\\Scripts\\python.exe -u scripts/dispatch_macro_ta_wave_10yr.py --push-rn-surgical
  .venv\\Scripts\\python.exe -u scripts/dispatch_macro_ta_wave_10yr.py --build-w1-direct --fresh-only
  .venv\\Scripts\\python.exe -u scripts/dispatch_macro_ta_wave_10yr.py --push-w1-direct
  .venv\\Scripts\\python.exe -u scripts/dispatch_macro_ta_wave_10yr.py --compose-rn
  .venv\\Scripts\\python.exe -u scripts/dispatch_macro_ta_wave_10yr.py --compose-rn --notrail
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
import re
import sys
import threading
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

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

WORKSPACE_DIR = ROOT_DIR / "scratch" / "macro_ta_waves"
MACRO_V5_DIR = ROOT_DIR / "v5.0"
MACRO_STRATEGIES_DIR = MACRO_V5_DIR / "macro_strategies"
MACRO_MANIFEST_PATH = MACRO_V5_DIR / "MACRO_FLEET_MANIFEST.json"
MACRO_WAVE_REPORTS_DIR = MACRO_V5_DIR / "macro_wave_reports"

MACRO_HUB_USER = "devchaudharyyy2"
VALID_ACCOUNT_IIDS: Tuple[int, ...] = (2, 3, 4, 5, 6, 1)
VALID_ACCELS: Tuple[str, ...] = ("tpu", "cpu", "gpu")
EXCLUDED_SYMBOLS: Tuple[str, ...] = ("USDJPY", "USATECHIDXUSD")

STOCK_SYMBOLS = {"AAPL", "MSFT", "NVDA", "TSLA"}
DEFAULT_STOCK_TIMEFRAMES = "30,60,120,180,240"
DEFAULT_MACRO_TIMEFRAMES = "60,120,180,240"
DEFAULT_TARGET_RISK_USD = 75.0
DEFAULT_MAX_HOLDOUT_FINALISTS = 14
DEFAULT_WORKERS = 16

MACRO_ACCOUNT_MAP: List[Tuple[int, str, str]] = [
    # K2 (3)
    (2, "XAUUSD", "tpu"),
    (2, "XAGUSD", "tpu"),
    (2, "FRXEUR", "tpu"),
    # K3 (3)
    (3, "HKXHKD", "tpu"),
    (3, "UKXGBP", "tpu"),
    (3, "WTIUSD", "tpu"),
    # K4 (4)
    (4, "SPXUSD", "tpu"),
    (4, "BCOUSD", "tpu"),
    (4, "NGASUSD", "tpu"),
    (4, "AAPL", "tpu"),
    # K5 (3)
    (5, "MSFT", "tpu"),
    (5, "NVDA", "tpu"),
    (5, "TSLA", "tpu"),
]

MACRO_WAVE_PRESETS: Dict[str, str] = {
    "MA_CORE": "TA_01,TA_02,TA_03,TA_09,TA_10,TA_12,TA_13,TA_14,TA_15,TA_17,TA_19,TA_22,TA_23",
    "MA_SESWMR": "SE_01,SE_02,SE_08,SE_10,SE_11,SE_12,SW_01,SW_03,SW_04,SW_05,SW_06,MR_01,MR_02,MR_03,MR_04",
    "MA_SWARM_A": "MX_01,MX_02,MX_03,CX_01,CX_02,CX_03,SX_01,SX_02,SX_03,AX_01,AX_02,AX_03,EX_01,EX_02,EX_03,HX_01,HX_02,HX_03",
    "MA_SWARM_B": "OX_01,OX_02,OX_03,FX_01,FX_02,FX_03,RX_01,RX_02,RX_03,KX_01,KX_02,KX_03,QX_01,QX_02,QX_03,VX_01,VX_02,VX_03",
}

_RN_SWARM_PREFIXES = (
    "KX_", "QX_", "VX_", "OX_", "FX_", "RX_", "AX_", "EX_", "HX_", "MX_", "CX_", "SX_", "SW_", "MR_",
)

MACRO_WAVE_KERNEL_TEMPLATE = '''#!/usr/bin/env python3
"""TRD Macro TA Wave: __SYMBOL__ __TA_ID__ (K__IID__ __ACCEL__)"""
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
    candidates = [p for p in sorted(k_in.iterdir()) if p.is_dir()]
    ds_root = k_in / "datasets"
    if ds_root.exists():
        candidates.extend([p for p in sorted(ds_root.glob("*/*")) if p.is_dir()])
    for p in candidates:
        if "trd-10yr-code-sync" in p.name.lower() or (p / "ta_edge_sop").is_dir():
            return p
    for p in sorted(k_in.rglob("ta_edge_sop")):
        if p.is_dir():
            return p.parent
    raise FileNotFoundError("Could not find trd-10yr-code-sync under /kaggle/input")


def _locate_macro_symbol_dir(k_in: Path, sym: str) -> Path:
    ds_name = f"trd-10yr-macro-{sym.lower()}"
    candidates = [p for p in sorted(k_in.iterdir()) if p.is_dir()]
    hub_dir = k_in / "datasets" / "devchaudharyyy2"
    if hub_dir.exists():
        candidates.extend([p for p in sorted(hub_dir.iterdir()) if p.is_dir()])
    ds_root = k_in / "datasets"
    if ds_root.exists():
        candidates.extend([p for p in sorted(ds_root.glob("*/*")) if p.is_dir()])

    for ds_dir in candidates:
        if ds_name not in ds_dir.name.lower():
            continue
        sub = ds_dir / sym
        if (sub / "split_10yr_100_100.json").is_file() or (sub.is_dir() and len(list(sub.glob("era_*"))) >= 2):
            return sub
        if (ds_dir / "split_10yr_100_100.json").is_file() or len(list(ds_dir.glob("era_*"))) >= 2:
            return ds_dir

    for sp in sorted(k_in.rglob("split_10yr_100_100.json")):
        try:
            data = json.loads(sp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if str(data.get("symbol", "")).strip().upper() == sym:
            return sp.parent

    for ap in sorted(k_in.rglob(f"audit_{sym}.json")):
        if ap.is_file():
            return ap.parent

    raise FileNotFoundError(f"Could not find {ds_name} (split_10yr_100_100.json) under /kaggle/input")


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
    """Atomically writes text to `path` via a PID-scoped temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    tmp_p.write_text(text, encoding="utf-8")
    os.replace(tmp_p, path)


def _atomic_write_json(path: Path, payload: Any, indent: int = 2) -> None:
    """Atomically writes JSON to `path`."""
    _atomic_write_text(path, json.dumps(payload, indent=indent))


def _encode_payload_b64(data: Any) -> str:
    raw = json.dumps(data, separators=(",", ":")).encode("utf-8")
    return base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")


def _assert_valid_account_iid(iid: int, context: str = "") -> None:
    """Enforces that only K1..K5 are used."""
    iid_i = int(iid)
    if iid_i not in VALID_ACCOUNT_IIDS:
        raise AssertionError(
            f"Macro TA wave must run on K1..K5 ({VALID_ACCOUNT_IIDS}); got iid={iid_i}"
            + (f" [{context}]" if context else "")
        )


def _assert_allowed_symbol(sym: str) -> str:
    sym_u = str(sym).strip().upper()
    if sym_u in EXCLUDED_SYMBOLS:
        raise ValueError(f"Symbol {sym_u!r} is permanently excluded.")
    known = {s for _, s, _ in MACRO_ACCOUNT_MAP}
    if sym_u not in known:
        raise ValueError(f"Symbol {sym_u!r} is not in MACRO_ACCOUNT_MAP ({sorted(known)}).")
    return sym_u


def _sanitize_ta_id_tokens(ta_id: str) -> Tuple[str, str]:
    """
    Returns `(ta_id_upper, ta_id_slug)` with alphanumeric tokens only so
    `"-".join(title.lower().split()) == slug.split("/", 1)[1]` always holds.
    """
    clean = re.sub(r"[^A-Z0-9]+", "", str(ta_id).strip().upper())
    if not clean:
        raise ValueError(f"Invalid empty ta_id={ta_id!r}")
    return clean, clean.lower()


def _wave_slug(user: str, ta_id: str, sym: str) -> str:
    _, ta_slug = _sanitize_ta_id_tokens(ta_id)
    return f"{user}/trd-macro-{ta_slug}-{sym.strip().lower()}"


def _wave_title(ta_id: str, sym: str) -> str:
    ta_upper, _ = _sanitize_ta_id_tokens(ta_id)
    return f"TRD Macro {ta_upper} {sym.strip().upper()}"


def get_default_timeframes(sym: str, explicit_timeframes: str = "") -> str:
    """Returns `30,60,120,180,240` for stocks and `60,120,180,240` for macro symbols unless overridden."""
    if explicit_timeframes and explicit_timeframes.strip():
        return explicit_timeframes.strip()
    return DEFAULT_STOCK_TIMEFRAMES if sym.strip().upper() in STOCK_SYMBOLS else DEFAULT_MACRO_TIMEFRAMES


def _manifest_path(ta_id: str) -> Path:
    return WORKSPACE_DIR / f"dispatch_{ta_id.strip().lower()}.json"


def _parse_symbols(symbols: str = "") -> List[str]:
    if not symbols:
        return []
    seen = set()
    out: List[str] = []
    for tok in str(symbols).split(","):
        sym = tok.strip().upper()
        if not sym:
            continue
        if sym in EXCLUDED_SYMBOLS:
            raise ValueError(f"Excluded symbol cannot be targeted: {sym}")
        if sym not in seen:
            seen.add(sym)
            out.append(sym)
    return out


def _parse_accounts(accounts: str = "") -> Tuple[int, ...]:
    """Parses comma-separated K1..K5 account iids, validating and deduplicating in order."""
    if not accounts or not str(accounts).strip():
        return VALID_ACCOUNT_IIDS
    seen = set()
    out: List[int] = []
    for tok in str(accounts).split(","):
        raw = tok.strip()
        if not raw:
            continue
        iid = int(raw)
        _assert_valid_account_iid(iid, "_parse_accounts")
        if iid not in seen:
            seen.add(iid)
            out.append(iid)
    return tuple(out) if out else VALID_ACCOUNT_IIDS


def _filter_account_map(symbols: str = "", accounts: str = "") -> List[Tuple[int, str, str]]:
    want = set(_parse_symbols(symbols))
    if not want:
        matched = list(MACRO_ACCOUNT_MAP)
    else:
        unknown = sorted(want - {sym for _, sym, _ in MACRO_ACCOUNT_MAP})
        if unknown:
            raise ValueError(f"Unknown symbols not in MACRO_ACCOUNT_MAP: {unknown}")
        matched = [item for item in MACRO_ACCOUNT_MAP if item[1] in want]
    if accounts and any(tok.strip() for tok in str(accounts).split(",")):
        allowed = _parse_accounts(accounts)
        return [(allowed[idx % len(allowed)], sym, accel) for idx, (_, sym, accel) in enumerate(matched)]
    return matched


def _resolve_families(ta_id: str, explicit_families: str = "") -> str:
    if explicit_families and explicit_families.strip():
        return ",".join(f.strip().upper() for f in explicit_families.split(",") if f.strip())
    return MACRO_WAVE_PRESETS.get(ta_id.strip().upper(), "")


def _compose_report_key(ta_id: str, notrail: bool = False) -> str:
    tid_u = ta_id.strip().upper()
    if notrail or "NT" in tid_u or "NOTRAIL" in tid_u:
        base = tid_u.lower()
        return base if "notrail" in base else f"{base}_notrail"
    return tid_u.lower()


def _is_compose_ta_id(ta_id: str, rep: Optional[Dict[str, Any]] = None) -> bool:
    if rep is not None:
        rep_fam = str(rep.get("family", "")).upper()
        if rep_fam in ("C01", "C01_V2") or "COMPOSITE" in str(rep.get("family_name", "")).upper():
            return True
    tid_u = ta_id.strip().upper()
    if tid_u in MACRO_WAVE_PRESETS:
        return False
    return bool(re.search(r"(?:^|_)(?:C\d+|NT\d*|COMP\d*|NOTRAIL)(?:_|$)", tid_u))


def _save_dispatch_manifest(ta_id: str, dispatched: List[Dict[str, Any]], symbols: str = "") -> Path:
    ta_u = ta_id.strip().upper()
    p = _manifest_path(ta_u)
    want = _parse_symbols(symbols)
    sym_order = {sym: idx for idx, (_, sym, _) in enumerate(MACRO_ACCOUNT_MAP)}
    if want and p.exists():
        try:
            existing = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            existing = []
        if isinstance(existing, list):
            by_sym: Dict[str, Dict[str, Any]] = {
                str(r["symbol"]).upper(): r
                for r in existing
                if isinstance(r, dict) and r.get("symbol") and str(r.get("ta_id", "")).upper() == ta_u
            }
            for r in dispatched:
                by_sym[str(r["symbol"]).upper()] = r
            merged = sorted(
                by_sym.values(),
                key=lambda r: (sym_order.get(str(r.get("symbol", "")).upper(), 999), str(r.get("symbol", ""))),
            )
            _atomic_write_json(p, merged)
            return p
    ordered = sorted(
        dispatched,
        key=lambda r: (sym_order.get(str(r.get("symbol", "")).upper(), 999), str(r.get("symbol", ""))),
    )
    _atomic_write_json(p, ordered)
    return p


def _load_dispatch(ta_id: str, symbols: str = "") -> List[Dict[str, Any]]:
    ta_u = ta_id.strip().upper()
    p = _manifest_path(ta_u)
    if p.exists():
        out = json.loads(p.read_text(encoding="utf-8"))
    else:
        out = []
        for iid, sym, accel in MACRO_ACCOUNT_MAP:
            user = str(get_instance_info(iid)["username"])
            out.append({
                "iid": iid,
                "symbol": sym,
                "ta_id": ta_u,
                "accel": accel,
                "slug": _wave_slug(user, ta_u, sym),
            })
    want = set(_parse_symbols(symbols))
    if want:
        out = [it for it in out if str(it.get("symbol", "")).upper() in want]
    return out


def _sym_overlap(ts_a: Sequence[int], ts_b: Sequence[int], tol_ms: int = 15 * 60_000) -> float:
    if not ts_a or not ts_b:
        return 0.0
    a = np.sort(np.asarray(ts_a, dtype=np.int64))
    b = np.sort(np.asarray(ts_b, dtype=np.int64))
    small, large = (a, b) if len(a) <= len(b) else (b, a)
    idx = np.searchsorted(large, small)
    matched = 0
    for i, pos in enumerate(idx):
        best_diff = tol_ms + 1
        if pos < len(large):
            best_diff = min(best_diff, abs(int(large[pos]) - int(small[i])))
        if pos > 0:
            best_diff = min(best_diff, abs(int(large[pos - 1]) - int(small[i])))
        if best_diff <= tol_ms:
            matched += 1
    return 100.0 * float(matched) / float(len(small))


def build_macro_kernel_bundle(
    iid: int,
    sym: str,
    ta_id: str,
    accel: str,
    *,
    mode: str = "wave",
    families: str = "",
    timeframes: str = "",
    target_risk_usd: float = DEFAULT_TARGET_RISK_USD,
    max_holdout_finalists: int = DEFAULT_MAX_HOLDOUT_FINALISTS,
    workers: int = DEFAULT_WORKERS,
    payload_files: Optional[Dict[str, Any]] = None,
    report_key: str = "",
    notrail: bool = False,
    compose_v2: bool = False,
    extra_datasets: Optional[Sequence[str]] = None,
    work_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Builds and validates one Kaggle kernel bundle (`script` + `kernel-metadata.json`)."""
    iid_i = int(iid)
    _assert_valid_account_iid(iid_i, f"build_macro_kernel_bundle {ta_id} {sym}")
    sym_u = _assert_allowed_symbol(sym)
    accel_l = str(accel).strip().lower()
    if accel_l not in VALID_ACCELS:
        raise ValueError(f"Unsupported accel={accel!r}; expected one of {VALID_ACCELS}")
    ta_u = str(ta_id).strip().upper()
    _, ta_slug = _sanitize_ta_id_tokens(ta_u)

    info = get_instance_info(iid_i)
    user = str(info["username"]).strip()
    slug = _wave_slug(user, ta_u, sym_u)
    title = _wave_title(ta_u, sym_u)
    tfs = get_default_timeframes(sym_u, timeframes)

    cli_args: List[str] = [
        "--symbol", sym_u,
        "--family", ta_u,
    ]
    payload_b64: Dict[str, str] = {}
    pfiles = dict(payload_files or {})

    if mode == "wave":
        fams_str = _resolve_families(ta_u, families)
        if fams_str:
            cli_args.extend(["--families", fams_str])
    elif mode == "surgical":
        seeds = pfiles.get("seeds", [])
        payload_b64["/tmp/seeds.json"] = _encode_payload_b64(seeds)
        cli_args.extend(["--surgical-seeds-file", "/tmp/seeds.json"])
    elif mode == "direct":
        cands = pfiles.get("cands", [])
        payload_b64["/tmp/direct_cands.json"] = _encode_payload_b64(cands)
        cli_args.extend(["--direct-candidates-file", "/tmp/direct_cands.json"])
    elif mode == "compose":
        comps = pfiles.get("components", [])
        excl_keys = pfiles.get("exclude_keys", [])
        rkey = report_key or _compose_report_key(ta_u, notrail=notrail)
        payload_b64["/tmp/components.json"] = _encode_payload_b64(comps)
        cli_args.append("--compose-v2" if compose_v2 else "--compose")
        cli_args.extend(["--components-file", "/tmp/components.json"])
        cli_args.extend(["--report-key", rkey])
        if excl_keys:
            payload_b64["/tmp/excl_comp_keys.json"] = _encode_payload_b64(excl_keys)
            cli_args.extend(["--exclude-comp-keys-file", "/tmp/excl_comp_keys.json"])
    else:
        raise ValueError(f"Unsupported kernel mode={mode!r}")

    cli_args.extend([
        "--timeframes", tfs,
        "--max-holdout-finalists", str(int(max_holdout_finalists)),
        "--target-risk-usd", str(float(target_risk_usd)),
        "--workers", str(int(workers)),
        "--out-dir", "/kaggle/working",
    ])
    cli_args_literal = ",\n        ".join(repr(a) for a in cli_args)

    wroot = work_dir if work_dir is not None else WORKSPACE_DIR
    kdir = wroot / f"k_{ta_slug}_{sym_u.lower()}_k{iid_i}_{accel_l}"
    kdir.mkdir(parents=True, exist_ok=True)
    py_name = f"macro_{ta_slug}_{sym_u.lower()}.py"

    code = (
        MACRO_WAVE_KERNEL_TEMPLATE
        .replace("__SYMBOL__", sym_u)
        .replace("__TA_ID__", ta_u)
        .replace("__IID__", str(iid_i))
        .replace("__ACCEL__", accel_l.upper())
        .replace("__PAYLOAD_FILES_B64__", repr(payload_b64))
        .replace("__CLI_ARGS__", cli_args_literal)
    )
    ast.parse(code)
    _atomic_write_text(kdir / py_name, code)

    dataset_sources: List[str] = [
        f"{MACRO_HUB_USER}/trd-10yr-macro-{sym_u.lower()}",
        f"{user}/{CODE_SYNC_SLUG}",
    ]
    for extra in (extra_datasets or []):
        ex_s = str(extra).strip()
        if ex_s and ex_s not in dataset_sources:
            dataset_sources.append(ex_s)

    for ds in dataset_sources:
        low_ds = ds.lower()
        if any(ex.lower() in low_ds for ex in EXCLUDED_SYMBOLS):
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
        "ta_id": ta_u,
        "mode": mode,
        "accel": accel_l,
        "timeframes": tfs,
        "slug": slug,
        "title": title,
        "kdir": str(kdir),
        "py_file": str(kdir / py_name),
        "meta": meta,
    }
    validate_macro_kernel_bundle(bundle)
    return bundle


def validate_macro_kernel_bundle(bundle: Dict[str, Any]) -> None:
    """Validates privacy, internet-off, title/slug match, datasets, AST, and excluded assets."""
    meta = bundle["meta"]
    iid_i = int(bundle["iid"])
    _assert_valid_account_iid(iid_i, "validate_macro_kernel_bundle")
    sym_u = _assert_allowed_symbol(str(bundle["symbol"]))

    code = Path(bundle["py_file"]).read_text(encoding="utf-8")
    ast.parse(code)

    assert meta.get("is_private") is True, "is_private must be True"
    assert meta.get("enable_internet") is False, "enable_internet must be False"

    accel = str(bundle["accel"]).lower()
    if accel == "tpu":
        assert meta.get("enable_tpu") is True
        assert meta.get("enable_gpu") is False
        assert meta.get("machine_shape") == "TpuV5E8"
    elif accel == "gpu":
        assert meta.get("enable_gpu") is True
        assert meta.get("enable_tpu") is False
        assert meta.get("machine_shape") == "NvidiaTeslaT4"
    else:
        assert meta.get("enable_gpu") is False
        assert meta.get("enable_tpu") is False

    slug_tail = str(meta["id"]).split("/", 1)[1]
    title_slug = "-".join(str(meta["title"]).lower().split())
    assert title_slug == slug_tail, f"Title/slug mismatch: {title_slug!r} vs {slug_tail!r}"

    user = str(bundle["username"])
    ds = list(meta.get("dataset_sources", []))
    assert f"{MACRO_HUB_USER}/trd-10yr-macro-{sym_u.lower()}" in ds, f"Missing macro dataset in {ds}"
    assert f"{user}/{CODE_SYNC_SLUG}" in ds, f"Missing code-sync dataset in {ds}"

    full_blob = (json.dumps(meta) + "\n" + code).lower()
    for ex in EXCLUDED_SYMBOLS:
        assert ex.lower() not in full_blob, f"Excluded symbol {ex} leaked into bundle"


def _run_kaggle_push(iid: int, kdir: Path) -> Tuple[bool, str]:
    _assert_valid_account_iid(iid, "_run_kaggle_push")
    res = run_kaggle_cli(iid, ["kernels", "push", "-p", str(kdir)], check=False, capture_output=True)
    combined = "\n".join(s.strip() for s in (res.stdout, res.stderr) if s and s.strip())
    out = (res.stdout or res.stderr or "").strip()
    low = combined.lower()
    ok = (res.returncode == 0) and ("kernel push error" not in low) and ("error:" not in low)
    return ok, (out if ok else (combined or out))


def _sync_wave_accounts(accounts: str = "") -> None:
    """Syncs local codebase to the resolved K1..K5 account set."""
    insts = sorted(_parse_accounts(accounts))
    for i in insts:
        _assert_valid_account_iid(i, "sync_all_accounts")
    rc = sync_all_accounts(insts)
    if rc != 0:
        raise RuntimeError(f"sync_all_accounts({insts}) failed with rc={rc}")


def _push_grouped_with_fallback(
    items: List[Tuple[int, str, str]],
    build_for: Any,
    *,
    ta_id: str,
    cpu_only: bool = False,
    fallback_iids: Optional[Sequence[int]] = None,
) -> Tuple[List[Dict[str, Any]], List[Tuple[str, Exception]]]:
    """
    Phase 1: Groups items by `iid` (one worker thread per account across K1..K5)
             so zero intra-account token contention occurs on primary push.
    Phase 2: Any primary failures retry fallback `("tpu", "cpu", "gpu")` across
             `fb_iids` (default `VALID_ACCOUNT_IIDS`, or `("cpu",)` when `cpu_only=True`),
             serialized per target `iid` via per-account locks.
    """
    fb_iids: Tuple[int, ...] = tuple(int(x) for x in fallback_iids) if fallback_iids else VALID_ACCOUNT_IIDS
    for fb_iid in fb_iids:
        _assert_valid_account_iid(fb_iid, "fallback_iids")
    fb_iids = tuple(dict.fromkeys(fb_iids))

    by_iid: Dict[int, List[Tuple[int, str, str]]] = {}
    for item in items:
        iid, sym, accel = int(item[0]), item[1], ("cpu" if cpu_only else item[2])
        _assert_valid_account_iid(iid, f"push {sym}")
        by_iid.setdefault(iid, []).append((iid, sym, accel))
    acct_locks = {iid: threading.Lock() for iid in (set(fb_iids) | set(by_iid.keys()))}

    dispatched: List[Dict[str, Any]] = []
    needs_fallback: List[Tuple[int, str, str, str]] = []

    def _run_acct_primary(acct_items: List[Tuple[int, str, str]]) -> Tuple[List[Dict[str, Any]], List[Tuple[int, str, str, str]]]:
        ok_list: List[Dict[str, Any]] = []
        fail_list: List[Tuple[int, str, str, str]] = []
        for iid, sym, accel in acct_items:
            bundle = build_for(iid, sym, accel)
            if bundle is None:
                continue
            with acct_locks[iid]:
                ok, out = _run_kaggle_push(iid, Path(bundle["kdir"]))
            print(f"[PUSH K{iid} {accel.upper():<3} {ta_id} {sym}] ok={ok} | {out}", flush=True)
            if ok:
                ok_list.append({
                    "iid": iid,
                    "symbol": sym,
                    "ta_id": ta_id,
                    "accel": accel,
                    "slug": bundle["slug"],
                    "timeframes": bundle["timeframes"],
                })
            else:
                fail_list.append((iid, sym, accel, out))
        return ok_list, fail_list

    if by_iid:
        with ThreadPoolExecutor(max_workers=len(by_iid)) as pool:
            futs = [pool.submit(_run_acct_primary, by_iid[k]) for k in sorted(by_iid)]
            for fut in futs:
                ok_l, fail_l = fut.result()
                dispatched.extend(ok_l)
                needs_fallback.extend(fail_l)

    errors: List[Tuple[str, Exception]] = []
    if needs_fallback:
        fb_accels: Tuple[str, ...] = ("cpu",) if cpu_only else ("tpu", "cpu", "gpu")
        for orig_iid, sym, orig_accel, last_out in needs_fallback:
            succeeded = False
            for fb_accel in fb_accels:
                for fb_iid in fb_iids:
                    if (fb_iid, fb_accel) == (orig_iid, orig_accel):
                        continue
                    bundle = build_for(fb_iid, sym, fb_accel)
                    if bundle is None:
                        continue
                    with acct_locks[fb_iid]:
                        ok, out = _run_kaggle_push(fb_iid, Path(bundle["kdir"]))
                    last_out = out
                    print(f"  [FALLBACK K{fb_iid} {fb_accel.upper():<3} {ta_id} {sym}] ok={ok} | {out}", flush=True)
                    if ok:
                        dispatched.append({
                            "iid": fb_iid,
                            "symbol": sym,
                            "ta_id": ta_id,
                            "accel": fb_accel,
                            "slug": bundle["slug"],
                            "timeframes": bundle["timeframes"],
                        })
                        succeeded = True
                        break
                if succeeded:
                    break
            if not succeeded:
                errors.append((sym, RuntimeError(f"Push failed for {ta_id} {sym}: {last_out}")))

    return dispatched, errors


def _make_wave_builder(
    *,
    ta_id: str,
    mode: str = "wave",
    families: str = "",
    timeframes: str = "",
    target_risk_usd: float = DEFAULT_TARGET_RISK_USD,
    max_holdout_finalists: int = DEFAULT_MAX_HOLDOUT_FINALISTS,
    workers: int = DEFAULT_WORKERS,
    payload_by_sym: Optional[Dict[str, Dict[str, Any]]] = None,
    report_key: str = "",
    notrail: bool = False,
    compose_v2: bool = False,
    extra_datasets: Optional[Sequence[str]] = None,
):
    def _build(iid: int, sym: str, accel: str) -> Optional[Dict[str, Any]]:
        pfiles = (payload_by_sym or {}).get(sym)
        if payload_by_sym is not None and pfiles is None:
            return None
        return build_macro_kernel_bundle(
            iid, sym, ta_id, accel,
            mode=mode,
            families=families,
            timeframes=timeframes,
            target_risk_usd=target_risk_usd,
            max_holdout_finalists=max_holdout_finalists,
            workers=workers,
            payload_files=pfiles,
            report_key=report_key,
            notrail=notrail,
            compose_v2=compose_v2,
            extra_datasets=extra_datasets,
        )
    return _build


def dry_run_wave(
    ta_id: str,
    *,
    mode: str = "wave",
    families: str = "",
    timeframes: str = "",
    target_risk_usd: float = DEFAULT_TARGET_RISK_USD,
    cpu_only: bool = False,
    symbols: str = "",
    accounts: str = "",
    payload_by_sym: Optional[Dict[str, Dict[str, Any]]] = None,
    report_key: str = "",
    notrail: bool = False,
    compose_v2: bool = False,
    extra_datasets: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    ta_u = ta_id.strip().upper()
    account_map = _filter_account_map(symbols, accounts=accounts)
    builder = _make_wave_builder(
        ta_id=ta_u,
        mode=mode,
        families=families,
        timeframes=timeframes,
        target_risk_usd=target_risk_usd,
        payload_by_sym=payload_by_sym,
        report_key=report_key,
        notrail=notrail,
        compose_v2=compose_v2,
        extra_datasets=extra_datasets,
    )
    bundles: List[Dict[str, Any]] = []
    for iid, sym, accel in account_map:
        eff_accel = "cpu" if cpu_only else accel
        b = builder(iid, sym, eff_accel)
        if b is None:
            print(f"[DRY-RUN SKIP] K{iid} {ta_u} {sym} (no payload)", flush=True)
            continue
        bundles.append(b)
        print(
            f"[DRY-RUN OK] K{iid} {eff_accel.upper():<3} {sym:<8} {ta_u:<10} | "
            f"slug={b['slug']} | tfs={b['timeframes']} | datasets={b['meta']['dataset_sources']}",
            flush=True,
        )
    return bundles


def push_wave(
    ta_id: str,
    *,
    target_risk_usd: float = DEFAULT_TARGET_RISK_USD,
    families: str = "",
    timeframes: str = "",
    cpu_only: bool = False,
    symbols: str = "",
    accounts: str = "",
    do_sync: bool = False,
    extra_datasets: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    ta_u = ta_id.strip().upper()
    account_map = _filter_account_map(symbols, accounts=accounts)
    if not account_map:
        raise ValueError(f"No valid symbols matched --symbols={symbols!r}")
    fb_iids = _parse_accounts(accounts)

    if do_sync:
        _sync_wave_accounts(accounts)

    builder = _make_wave_builder(
        ta_id=ta_u,
        mode="wave",
        families=families,
        timeframes=timeframes,
        target_risk_usd=target_risk_usd,
        extra_datasets=extra_datasets,
    )
    dispatched, errors = _push_grouped_with_fallback(
        account_map,
        builder,
        ta_id=ta_u,
        cpu_only=cpu_only,
        fallback_iids=fb_iids,
    )
    if dispatched or (not errors and not _parse_symbols(symbols)):
        p = _save_dispatch_manifest(ta_u, dispatched, symbols=symbols)
        print(f"[MACRO WAVE DISPATCHED] {ta_u} | {len(dispatched)} symbols -> {p}", flush=True)
    if errors:
        raise RuntimeError("; ".join(f"{sym}: {exc}" for sym, exc in errors))
    return dispatched


def status_wave(ta_id: str, symbols: str = "") -> Dict[str, str]:
    ta_u = ta_id.strip().upper()
    items = _load_dispatch(ta_u, symbols=symbols)
    states: Dict[str, str] = {}

    def _one(it: Dict[str, Any]) -> Tuple[int, str, str, str]:
        iid = int(it["iid"])
        _assert_valid_account_iid(iid, "status_wave")
        sym, accel, slug = str(it["symbol"]), str(it["accel"]), str(it["slug"])
        res = run_kaggle_cli(iid, ["kernels", "status", slug], check=False, capture_output=True)
        return iid, sym, accel, (res.stdout or res.stderr or "").strip()

    with ThreadPoolExecutor(max_workers=min(8, max(1, len(items)))) as pool:
        for iid, sym, accel, msg in pool.map(_one, items):
            states[sym] = msg
            print(f"[STATUS K{iid} {accel.upper():<3} {ta_u} {sym}] {msg}", flush=True)
    return states


def _find_report_path(fdir: Path, sym: str, ta_id: str) -> Optional[Path]:
    keys = []
    ck = _compose_report_key(ta_id)
    if ck not in keys:
        keys.append(ck)
    tk = ta_id.strip().lower()
    if tk not in keys:
        keys.append(tk)
    if _is_compose_ta_id(ta_id) and "c01" not in keys:
        keys.append("c01")

    for k in keys:
        direct = fdir / f"{sym.lower()}_{k}_report.json"
        if direct.is_file():
            return direct
    for k in keys:
        match = next(fdir.rglob(f"{sym.lower()}_{k}_report.json"), None)
        if match is not None and match.is_file():
            return match
    return next(fdir.rglob(f"{sym.lower()}_*_report.json"), None)


def _merge_components_rn(comp_rn_dir: Path, sym: str, ta_id: str, candidates: Sequence[Dict[str, Any]]) -> Path:
    """Deduplicates standalone Discovery components by `candidate_id` into `components_rn/<SYM>.json`."""
    cp = comp_rn_dir / f"{sym}.json"
    existing: List[Dict[str, Any]] = []
    if cp.is_file():
        try:
            loaded = json.loads(cp.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                existing = [c for c in loaded if isinstance(c, dict)]
        except Exception:
            existing = []

    by_cid: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    for c in existing:
        cid = str(c.get("candidate_id") or "").strip()
        if not cid:
            continue
        by_cid[cid] = c
        order.append(cid)

    for raw in candidates:
        if not isinstance(raw, dict):
            continue
        fam = str(raw.get("family") or "").upper()
        if fam not in FAMILY_NAMES:
            continue
        cid = str(raw.get("candidate_id") or "").strip()
        if not cid:
            continue
        item = dict(raw)
        item["source_wave"] = ta_id
        if cid not in by_cid:
            order.append(cid)
            by_cid[cid] = item
        else:
            prev = by_cid[cid]
            if ("disc_ts" in item and "disc_ts" not in prev) or float(item.get("disc_score", 0.0)) >= float(prev.get("disc_score", 0.0)):
                by_cid[cid] = item

    merged = [by_cid[cid] for cid in order]
    _atomic_write_json(cp, merged)
    return cp


def _record_seen_comp_keys(seen_dir: Path, sym: str, rep: Dict[str, Any]) -> None:
    """Persists evaluated composite candidate IDs & sorted component-set keys in `seen_comp_keys/<SYM>.json`."""
    sp = seen_dir / f"{sym}.json"
    keys: set = set()
    if sp.is_file():
        try:
            loaded = json.loads(sp.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                keys.update(str(x) for x in loaded if x)
        except Exception:
            pass
    for src in list(rep.get("finalists", []) or []) + list(rep.get("top_disc_diagnostic", []) or []):
        if not isinstance(src, dict):
            continue
        cid = str(src.get("candidate_id") or "").strip()
        if cid:
            keys.add(cid)
        comps = src.get("components") or []
        if isinstance(comps, list) and comps:
            ck = "|".join(sorted(str(c.get("candidate_id", "")) for c in comps if isinstance(c, dict)))
            if ck.strip("|"):
                keys.add(ck)
    if keys:
        _atomic_write_json(sp, sorted(keys))


def _load_seen_comp_keys(sym: str) -> List[str]:
    keys: set = set()
    sp = WORKSPACE_DIR / "seen_comp_keys" / f"{sym}.json"
    if sp.is_file():
        try:
            loaded = json.loads(sp.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                keys.update(str(x) for x in loaded if x)
        except Exception:
            pass
    if WORKSPACE_DIR.exists():
        for hdir in sorted(WORKSPACE_DIR.glob("harvest_*")):
            sym_dir = hdir / sym
            if not sym_dir.is_dir():
                continue
            for rp in sorted(sym_dir.glob("*_report.json")):
                try:
                    rep = json.loads(rp.read_text(encoding="utf-8"))
                except Exception:
                    continue
                for f in rep.get("finalists", []) or []:
                    if not isinstance(f, dict):
                        continue
                    cid = str(f.get("candidate_id") or "").strip()
                    if cid:
                        keys.add(cid)
                    f_comps = f.get("components") or []
                    if isinstance(f_comps, list) and f_comps:
                        ck = "|".join(sorted(str(c.get("candidate_id", "")) for c in f_comps if isinstance(c, dict)))
                        if ck.strip("|"):
                            keys.add(ck)
    return sorted(keys)


def harvest_wave(ta_id: str, symbols: str = "") -> Dict[str, Any]:
    """
    Downloads kernel outputs, updates `components_rn/<SYM>.json`, saves certified
    strategies to `v5.0/macro_strategies/<SYM>/`, and atomically updates
    `v5.0/MACRO_FLEET_MANIFEST.json` (`v5.0/FLEET_MANIFEST.json` is NEVER modified).
    """
    ta_u = ta_id.strip().upper()
    items = _load_dispatch(ta_u, symbols=symbols)
    if not items:
        print(f"[HARVEST SKIP {ta_u}] no matching manifest entries for symbols={symbols!r}", flush=True)
        return {"ta_id": ta_u, "symbols": [], "new_certified_count": 0, "new_certified": []}

    dl_root = WORKSPACE_DIR / f"harvest_{ta_u.lower()}"
    dl_root.mkdir(parents=True, exist_ok=True)
    comp_rn_dir = WORKSPACE_DIR / "components_rn"
    comp_rn_dir.mkdir(parents=True, exist_ok=True)
    seen_comp_dir = WORKSPACE_DIR / "seen_comp_keys"
    seen_comp_dir.mkdir(parents=True, exist_ok=True)

    def _fetch(it: Dict[str, Any]) -> Tuple[Dict[str, Any], Path, int, str]:
        iid = int(it["iid"])
        _assert_valid_account_iid(iid, "harvest_wave")
        sym, slug = str(it["symbol"]).upper(), str(it["slug"])
        fdir = dl_root / sym
        fdir.mkdir(parents=True, exist_ok=True)
        res = run_kaggle_cli(iid, ["kernels", "output", slug, "-p", str(fdir)], check=False, capture_output=True)
        return it, fdir, res.returncode, (res.stdout or res.stderr or "").strip()

    with ThreadPoolExecutor(max_workers=min(8, max(1, len(items)))) as pool:
        fetched = list(pool.map(_fetch, items))

    if MACRO_MANIFEST_PATH.exists():
        macro_mf = json.loads(MACRO_MANIFEST_PATH.read_text(encoding="utf-8"))
    else:
        macro_mf = {
            "schema": "trd_v5_0_macro_deployable",
            "fleet_version": "5.0-macro",
            "account_basis_usd": 10000.0,
            "symbols_pool": [sym for _, sym, _ in MACRO_ACCOUNT_MAP],
            "strategies": [],
        }

    ts_cache_path = WORKSPACE_DIR / "certified_ts_cache.json"
    ts_cache: Dict[str, Dict[str, List[int]]] = (
        json.loads(ts_cache_path.read_text(encoding="utf-8")) if ts_cache_path.exists() else {}
    )

    wave_rows: List[Dict[str, Any]] = []
    new_certified: List[Dict[str, Any]] = []
    hope_diags: List[Dict[str, Any]] = []

    for it, fdir, rc, msg in fetched:
        sym = str(it["symbol"]).upper()
        rep_p = _find_report_path(fdir, sym, ta_u)
        if rep_p is None or not rep_p.is_file():
            print(f"[HARVEST MISS {ta_u} {sym}] rc={rc} | {msg}", flush=True)
            continue

        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        wave_rows.append({
            "symbol": sym,
            "tested": rep.get("tested_configs", 0),
            "hope_seeds": rep.get("hope_seeds_count", 0),
            "refined_surv": rep.get("refined_survivors_count", 0),
            "disc_surv": rep.get("disc_survivors_count", 0),
            "finalists": rep.get("holdout_finalists_count", 0),
            "certified": rep.get("certified_count", 0),
            "elapsed_s": rep.get("elapsed_s", 0.0),
        })
        top_d = rep.get("top_disc_diagnostic", [])
        if top_d:
            hope_diags.append(top_d[0])

        is_comp = _is_compose_ta_id(ta_u, rep)
        if is_comp:
            _record_seen_comp_keys(seen_comp_dir, sym, rep)
        else:
            pool_cands: List[Dict[str, Any]] = []
            pool_cands.extend(rep.get("top_positive_components", []) or [])
            pool_cands.extend(rep.get("disc_survivors", []) or [])
            for f in rep.get("finalists", []) or []:
                if isinstance(f, dict) and f.get("disc_tier", "REJECTED") != "REJECTED" and "disc_ts" in f:
                    pool_cands.append(f)
            if pool_cands:
                _merge_components_rn(comp_rn_dir, sym, ta_u, pool_cands)

        bf_map = rep.get("backfill_fleet_tr", {})
        if bf_map:
            for ms in macro_mf.get("strategies", []):
                sid = ms.get("strategy_id")
                if sid in bf_map:
                    ms.update(bf_map[sid])

        strat_dir = MACRO_STRATEGIES_DIR / sym
        strat_dir.mkdir(parents=True, exist_ok=True)
        sym_ts_list = ts_cache.setdefault(sym, {})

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
            if not code_str:
                continue

            h15_ts = f.get("holdout_15_19_ts", [])
            h21_ts = f.get("holdout_21_26_ts", [])
            ov_lim = 45.0 if f.get("holdout_tier") == "PORTFOLIO_COMPONENT" else 85.0
            dup = False
            for k_id, k_ts in sym_ts_list.items():
                if k_id == cid:
                    continue
                if max(_sym_overlap(h15_ts, k_ts.get("h15", [])), _sym_overlap(h21_ts, k_ts.get("h21", []))) >= ov_lim:
                    dup = True
                    break
            if dup:
                continue

            _atomic_write_text(strat_dir / f"{cid}.py", code_str)
            sym_ts_list[cid] = {"h15": h15_ts, "h21": h21_ts}

            rec: Dict[str, Any] = {
                "strategy_id": cid,
                "symbol": sym,
                "ta_id": ta_u,
                "family": f.get("family", ta_u),
                "family_name": f.get("family_name", FAMILY_NAMES.get(str(f.get("family", "")), ta_u)),
                "tf": int(f.get("tf", 15)),
                "tier": f["holdout_tier"],
                "sizing_mode": f.get("sizing_mode", "atr_norm" if float(f.get("target_risk_usd", 0.0)) > 0 else "fixed_lot"),
                "target_risk_usd": float(f.get("target_risk_usd", 0.0)),
                "file": f"v5.0/macro_strategies/{sym}/{cid}.py",
                "params": f.get("params", f.get("components", [])),
                "holdout_viability": f.get("holdout_viability", {}),
                "holdout_15_19": f.get("holdout_15_19", {}),
                "holdout_21_26": f.get("holdout_21_26", {}),
                "holdout_15_19_stress": f.get("holdout_15_19_stress", {}),
                "holdout_21_26_stress": f.get("holdout_21_26_stress", {}),
                "holdout_15_19_tr": f.get("holdout_15_19_tr", []),
                "holdout_21_26_tr": f.get("holdout_21_26_tr", []),
                "holdout_15_19_stress_tr": f.get("holdout_15_19_stress_tr", []),
                "holdout_21_26_stress_tr": f.get("holdout_21_26_stress_tr", []),
            }
            if f.get("era_names"):
                rec["era_names"] = list(f["era_names"])
            macro_mf["strategies"] = [s for s in macro_mf.get("strategies", []) if s.get("strategy_id") != cid]
            macro_mf["strategies"].append(rec)
            new_certified.append(rec)

    macro_mf["updated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    _atomic_write_json(MACRO_MANIFEST_PATH, macro_mf)
    _atomic_write_json(ts_cache_path, ts_cache)

    MACRO_WAVE_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    sum_p = MACRO_WAVE_REPORTS_DIR / f"{ta_u}_summary.json"
    merged_rows, merged_cert, merged_diags = wave_rows, new_certified, hope_diags
    if _parse_symbols(symbols) and sum_p.exists():
        try:
            prev_s = json.loads(sum_p.read_text(encoding="utf-8"))
        except Exception:
            prev_s = {}
        if isinstance(prev_s, dict) and str(prev_s.get("ta_id", "")).upper() == ta_u:
            sym_order = {sym: idx for idx, (_, sym, _) in enumerate(MACRO_ACCOUNT_MAP)}
            row_by_sym = {r["symbol"]: r for r in prev_s.get("symbols", []) if isinstance(r, dict) and r.get("symbol")}
            for r in wave_rows:
                row_by_sym[r["symbol"]] = r
            merged_rows = sorted(row_by_sym.values(), key=lambda r: sym_order.get(r["symbol"], 999))
            cert_by_id = {c["strategy_id"]: c for c in prev_s.get("new_certified", []) if isinstance(c, dict) and c.get("strategy_id")}
            for c in new_certified:
                cert_by_id[c["strategy_id"]] = c
            merged_cert = list(cert_by_id.values())
            fetched_syms = {r["symbol"] for r in wave_rows}
            merged_diags = [
                d for d in prev_s.get("top_diagnostics", [])
                if isinstance(d, dict) and str(d.get("symbol", "")).upper() not in fetched_syms
            ] + hope_diags

    summary = {
        "ta_id": ta_u,
        "family_name": FAMILY_NAMES.get(ta_u, ta_u),
        "symbols": merged_rows,
        "new_certified_count": len(merged_cert),
        "new_certified": merged_cert,
        "top_diagnostics": merged_diags,
    }
    _atomic_write_json(sum_p, summary)

    print(f"\n=== MACRO WAVE HARVEST: {ta_u} ===", flush=True)
    for r in wave_rows:
        print(
            f"  {r['symbol']}: tested={r['tested']} hope={r['hope_seeds']} ref_surv={r['refined_surv']} "
            f"disc={r['disc_surv']} holdout={r['finalists']} cert={r['certified']} ({r['elapsed_s']}s)",
            flush=True,
        )
    print(f"New Certified in {ta_u}: {len(new_certified)} | Total Macro Fleet: {len(macro_mf['strategies'])}", flush=True)
    return summary


def _rn_seed_mode_key(seed: Dict[str, Any]) -> Tuple[str, int, str]:
    params = seed.get("params") or {}
    return (
        str(seed.get("family", "")).upper(),
        int(seed.get("tf", 0) or 0),
        str(params.get("mode") or params.get("pa_mode") or params.get("osc") or ""),
    )


def _collect_rn_symbol_seeds(
    sym: str,
    waves_dir: Path,
    comp_rn_dir: Path,
) -> Tuple[List[Tuple[float, Dict[str, Any]]], List[Tuple[float, Dict[str, Any]]]]:
    """Collects Discovery-only seed candidates from `components_rn/<SYM>.json` and non-composite reports."""
    swarm_seeds: List[Tuple[float, Dict[str, Any]]] = []
    se_ta_seeds: List[Tuple[float, Dict[str, Any]]] = []
    min_tf = 30 if sym.upper() in STOCK_SYMBOLS else 45

    def _append_seed(entry: Dict[str, Any], bonus: float) -> None:
        fam = str(entry.get("family", "")).upper()
        tf_min = int(entry.get("tf", 0) or 0)
        params = entry.get("params")
        if tf_min < min_tf or fam not in FAMILY_NAMES or not isinstance(params, dict):
            return
        item = (float(entry.get("diag_score", 0.0)) + bonus, {"family": fam, "tf": tf_min, "params": dict(params)})
        if fam.startswith(_RN_SWARM_PREFIXES):
            swarm_seeds.append(item)
        elif fam.startswith(("SE_", "TA_")):
            se_ta_seeds.append(item)

    comp_p = comp_rn_dir / f"{sym}.json"
    if comp_p.is_file():
        try:
            comps = json.loads(comp_p.read_text(encoding="utf-8"))
        except Exception:
            comps = []
        if isinstance(comps, list):
            for c in comps:
                if isinstance(c, dict):
                    _append_seed(c, 2.0)

    if waves_dir.exists():
        for hdir in sorted(waves_dir.glob("harvest_*")):
            if not hdir.is_dir() or "compose" in hdir.name.lower():
                continue
            sym_dir = hdir / sym
            if not sym_dir.is_dir():
                continue
            for rp in sorted(sym_dir.glob("*_report.json")):
                rname = rp.name.lower()
                if "c01" in rname or "compose" in rname or "notrail" in rname or "ma_c" in rname or "ma_nt" in rname:
                    continue
                try:
                    rep = json.loads(rp.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if not isinstance(rep, dict) or _is_compose_ta_id("", rep):
                    continue
                # STRICT HOLDOUT QUARANTINE: read ONLY Discovery fields — NEVER finalists or holdout_*.
                for c in list(rep.get("top_positive_components", []) or []) + list(rep.get("disc_survivors", []) or []):
                    if isinstance(c, dict):
                        _append_seed(c, 2.0)
                for d in rep.get("top_disc_diagnostic", []) or []:
                    if not isinstance(d, dict):
                        continue
                    d15 = d.get("disc_15_19") or {}
                    d21 = d.get("disc_21_26") or {}
                    if (
                        float(d15.get("ann_return_pct", 0.0)) > 0.35
                        and float(d21.get("ann_return_pct", 0.0)) > 0.35
                        and float(d15.get("pf", 0.0)) >= 1.05
                        and float(d21.get("pf", 0.0)) >= 1.05
                    ):
                        _append_seed(d, 0.0)

    swarm_seeds.sort(key=lambda x: x[0], reverse=True)
    se_ta_seeds.sort(key=lambda x: x[0], reverse=True)
    return swarm_seeds, se_ta_seeds


def build_rn_seeds(symbols: str = "", fresh_only: bool = False) -> None:
    """Builds Discovery-only seed lists from `components_rn/<SYM>.json` + `rn_surgical_seen.json`."""
    account_map = _filter_account_map(symbols)
    seed_dir = WORKSPACE_DIR / "rn1_seeds"
    seed_dir.mkdir(parents=True, exist_ok=True)
    comp_rn_dir = WORKSPACE_DIR / "components_rn"
    seen_path = WORKSPACE_DIR / "rn_surgical_seen.json"
    seen_by_sym: Dict[str, List[str]] = json.loads(seen_path.read_text(encoding="utf-8")) if seen_path.exists() else {}

    for _, sym, _ in account_map:
        cur_seen = set(seen_by_sym.get(sym, []))
        if fresh_only:
            prev_sp = seed_dir / f"{sym}_seeds.json"
            if prev_sp.is_file():
                try:
                    prev_seeds = json.loads(prev_sp.read_text(encoding="utf-8"))
                except Exception:
                    prev_seeds = []
                if isinstance(prev_seeds, list):
                    for s in prev_seeds:
                        if isinstance(s, dict) and s.get("family") and "tf" in s:
                            sk = _rn_seed_mode_key(s)
                            cur_seen.add(f"{sk[0]}|{sk[1]}|{sk[2]}")
        prev_seen = set(cur_seen) if fresh_only else set()

        swarm_seeds, se_ta_seeds = _collect_rn_symbol_seeds(sym, WORKSPACE_DIR, comp_rn_dir)
        selected: List[Dict[str, Any]] = []
        seen_keys = set()
        for bucket, cap in ((swarm_seeds, 10), (se_ta_seeds, 8)):
            added = 0
            for _, s in bucket:
                sk = _rn_seed_mode_key(s)
                sk_str = f"{sk[0]}|{sk[1]}|{sk[2]}"
                if sk in seen_keys or (fresh_only and sk_str in prev_seen):
                    continue
                seen_keys.add(sk)
                selected.append(s)
                cur_seen.add(sk_str)
                added += 1
                if added >= cap or len(selected) >= 18:
                    break

        seen_by_sym[sym] = sorted(cur_seen)
        out_p = seed_dir / f"{sym}_seeds.json"
        _atomic_write_json(out_p, selected)
        print(f"[MACRO RN SEEDS {sym}] selected={len(selected)} fresh_only={fresh_only} -> {out_p.name}", flush=True)

    _atomic_write_json(seen_path, seen_by_sym)


def push_rn_surgical(
    ta_id: str = "MA_RN1",
    *,
    target_risk_usd: float = DEFAULT_TARGET_RISK_USD,
    timeframes: str = "",
    cpu_only: bool = False,
    symbols: str = "",
    accounts: str = "",
    dry_run: bool = False,
    do_sync: bool = False,
    extra_datasets: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    ta_u = ta_id.strip().upper()
    seed_dir = WORKSPACE_DIR / "rn1_seeds"
    account_map = _filter_account_map(symbols, accounts=accounts)
    fb_iids = _parse_accounts(accounts)
    payload_by_sym: Dict[str, Dict[str, Any]] = {}
    for _, sym, _ in account_map:
        sp = seed_dir / f"{sym}_seeds.json"
        seeds = json.loads(sp.read_text(encoding="utf-8")) if sp.is_file() else []
        if seeds:
            payload_by_sym[sym] = {"seeds": seeds}
        else:
            print(f"[{ta_u} SKIP {sym}] 0 seeds", flush=True)

    if dry_run:
        return dry_run_wave(
            ta_u,
            mode="surgical",
            timeframes=timeframes,
            target_risk_usd=target_risk_usd,
            cpu_only=cpu_only,
            symbols=symbols,
            accounts=accounts,
            payload_by_sym=payload_by_sym,
            extra_datasets=extra_datasets,
        )

    if do_sync and payload_by_sym:
        _sync_wave_accounts(accounts)

    builder = _make_wave_builder(
        ta_id=ta_u,
        mode="surgical",
        timeframes=timeframes,
        target_risk_usd=target_risk_usd,
        payload_by_sym=payload_by_sym,
        extra_datasets=extra_datasets,
    )
    dispatched, errors = _push_grouped_with_fallback(
        account_map,
        builder,
        ta_id=ta_u,
        cpu_only=cpu_only,
        fallback_iids=fb_iids,
    )
    if dispatched or (not errors and not _parse_symbols(symbols)):
        _save_dispatch_manifest(ta_u, dispatched, symbols=symbols)
    if errors:
        raise RuntimeError("; ".join(f"{sym}: {exc}" for sym, exc in errors))
    return dispatched


def build_w1_direct(symbols: str = "", fresh_only: bool = False) -> None:
    """Builds Discovery-only direct candidate lists across macro symbols."""
    out_dir = WORKSPACE_DIR / "w1_direct"
    out_dir.mkdir(parents=True, exist_ok=True)
    seen_file = WORKSPACE_DIR / "w1_direct_seen.json"
    seen_by_sym: Dict[str, List[str]] = json.loads(seen_file.read_text(encoding="utf-8")) if seen_file.is_file() else {}
    account_map = _filter_account_map(symbols)

    if fresh_only:
        for _, sym, _ in account_map:
            prev_p = out_dir / f"{sym}_cands.json"
            if prev_p.is_file():
                prev_c = json.loads(prev_p.read_text(encoding="utf-8"))
                cur = set(seen_by_sym.get(sym, []))
                for c in prev_c:
                    if "family" in c and "tf" in c and "params" in c:
                        cur.add(f"{c['family']}|{int(c['tf'])}|{repr(sorted(dict(c['params']).items()))}")
                seen_by_sym[sym] = sorted(cur)
        _atomic_write_json(seen_file, seen_by_sym)

    comp_rn_dir = WORKSPACE_DIR / "components_rn"
    for _, sym, _ in account_map:
        cands_scored: List[Tuple[float, Dict[str, Any]]] = []
        seen_exact = set()
        prev_seen = set(seen_by_sym.get(sym, []))

        def _consider(src: Dict[str, Any]) -> None:
            fam = str(src.get("family") or "").upper()
            if fam not in FAMILY_NAMES or "tf" not in src or not isinstance(src.get("params"), dict):
                return
            d15, d21 = src.get("disc_15_19") or {}, src.get("disc_21_26") or {}
            if float(d15.get("net", 0.0)) <= 0.0 or float(d21.get("net", 0.0)) <= 0.0:
                return
            if min(float(d15.get("pf", 0.0)), float(d21.get("pf", 0.0))) < 1.05:
                return
            key = (fam, int(src["tf"]), repr(sorted(dict(src["params"]).items())))
            key_str = f"{key[0]}|{key[1]}|{key[2]}"
            if key in seen_exact or key_str in prev_seen:
                return
            seen_exact.add(key)
            item_dict: Dict[str, Any] = {"family": fam, "tf": int(src["tf"]), "params": dict(src["params"])}
            if float(src.get("target_risk_usd", 0.0)) > 0.0:
                item_dict["target_risk_usd"] = float(src["target_risk_usd"])
            cands_scored.append((float(src.get("diag_score", 0.0)), item_dict))

        cp = comp_rn_dir / f"{sym}.json"
        if cp.is_file():
            for src in json.loads(cp.read_text(encoding="utf-8")):
                if isinstance(src, dict):
                    _consider(src)

        if WORKSPACE_DIR.exists():
            for hdir in sorted(WORKSPACE_DIR.glob("harvest_*")):
                sym_dir = hdir / sym
                if not sym_dir.is_dir():
                    continue
                for rp in sorted(sym_dir.glob("*_report.json")):
                    try:
                        rep = json.loads(rp.read_text(encoding="utf-8"))
                    except Exception:
                        continue
                    if not isinstance(rep, dict) or _is_compose_ta_id("", rep):
                        continue
                    # STRICT HOLDOUT QUARANTINE: read ONLY Discovery fields
                    for src in (
                        list(rep.get("top_positive_components", []) or [])
                        + list(rep.get("disc_survivors", []) or [])
                        + list(rep.get("top_disc_diagnostic", []) or [])
                    ):
                        if isinstance(src, dict):
                            _consider(src)

        cands_scored.sort(key=lambda x: x[0], reverse=True)
        picked = [x[1] for x in cands_scored[:55]]
        _atomic_write_json(out_dir / f"{sym}_cands.json", picked)
        print(f"[MACRO W1 DIRECT {sym}] selected={len(picked)} (pool={len(cands_scored)})", flush=True)


def push_w1_direct(
    ta_id: str = "MA_W1_DIR",
    *,
    target_risk_usd: float = DEFAULT_TARGET_RISK_USD,
    timeframes: str = "",
    cpu_only: bool = False,
    symbols: str = "",
    accounts: str = "",
    dry_run: bool = False,
    do_sync: bool = False,
    extra_datasets: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    ta_u = ta_id.strip().upper()
    cand_dir = WORKSPACE_DIR / "w1_direct"
    account_map = _filter_account_map(symbols, accounts=accounts)
    fb_iids = _parse_accounts(accounts)
    payload_by_sym: Dict[str, Dict[str, Any]] = {}
    for _, sym, _ in account_map:
        cp = cand_dir / f"{sym}_cands.json"
        cands = json.loads(cp.read_text(encoding="utf-8")) if cp.is_file() else []
        if cands:
            payload_by_sym[sym] = {"cands": cands}
        else:
            print(f"[{ta_u} SKIP {sym}] 0 fresh candidates", flush=True)

    if dry_run:
        return dry_run_wave(
            ta_u,
            mode="direct",
            timeframes=timeframes,
            target_risk_usd=target_risk_usd,
            cpu_only=cpu_only,
            symbols=symbols,
            accounts=accounts,
            payload_by_sym=payload_by_sym,
            extra_datasets=extra_datasets,
        )

    if do_sync and payload_by_sym:
        _sync_wave_accounts(accounts)

    builder = _make_wave_builder(
        ta_id=ta_u,
        mode="direct",
        timeframes=timeframes,
        target_risk_usd=target_risk_usd,
        payload_by_sym=payload_by_sym,
        extra_datasets=extra_datasets,
    )
    dispatched, errors = _push_grouped_with_fallback(
        account_map,
        builder,
        ta_id=ta_u,
        cpu_only=cpu_only,
        fallback_iids=fb_iids,
    )
    if dispatched or (not errors and not _parse_symbols(symbols)):
        _save_dispatch_manifest(ta_u, dispatched, symbols=symbols)
    if errors:
        raise RuntimeError("; ".join(f"{sym}: {exc}" for sym, exc in errors))
    return dispatched


def push_compose_rn(
    ta_id: str = "",
    *,
    notrail: bool = False,
    target_risk_usd: float = DEFAULT_TARGET_RISK_USD,
    timeframes: str = "",
    cpu_only: bool = False,
    symbols: str = "",
    accounts: str = "",
    dry_run: bool = False,
    do_sync: bool = False,
    compose_v2: bool = False,
    extra_datasets: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Dispatches composite wave over `components_rn/<SYM>.json`, supporting trailing (`MA_C1`)
    and `--notrail` (`MA_NT1`, passing `notrail` in `--report-key`) with `seen_comp_keys/<SYM>.json` exclusion.
    """
    eff_ta_id = (ta_id.strip().upper() if ta_id.strip() else ("MA_NT1" if notrail else "MA_C1"))
    rkey = _compose_report_key(eff_ta_id, notrail=notrail)
    comp_rn_dir = WORKSPACE_DIR / "components_rn"
    account_map = _filter_account_map(symbols, accounts=accounts)
    fb_iids = _parse_accounts(accounts)

    payload_by_sym: Dict[str, Dict[str, Any]] = {}
    for _, sym, _ in account_map:
        cp = comp_rn_dir / f"{sym}.json"
        raw_comps = json.loads(cp.read_text(encoding="utf-8")) if cp.is_file() else []
        comps = [
            c for c in raw_comps
            if isinstance(c, dict) and c.get("family") in FAMILY_NAMES and "disc_ts" in c
        ]
        if len(comps) < 2:
            print(f"[{eff_ta_id} SKIP {sym}] only {len(comps)} valid components in {cp.name}", flush=True)
            continue
        payload_by_sym[sym] = {
            "components": comps,
            "exclude_keys": _load_seen_comp_keys(sym),
        }

    if dry_run:
        return dry_run_wave(
            eff_ta_id,
            mode="compose",
            timeframes=timeframes,
            target_risk_usd=target_risk_usd,
            cpu_only=cpu_only,
            symbols=symbols,
            accounts=accounts,
            payload_by_sym=payload_by_sym,
            report_key=rkey,
            notrail=notrail,
            compose_v2=compose_v2,
            extra_datasets=extra_datasets,
        )

    if do_sync and payload_by_sym:
        _sync_wave_accounts(accounts)

    builder = _make_wave_builder(
        ta_id=eff_ta_id,
        mode="compose",
        timeframes=timeframes,
        target_risk_usd=target_risk_usd,
        payload_by_sym=payload_by_sym,
        report_key=rkey,
        notrail=notrail,
        compose_v2=compose_v2,
        extra_datasets=extra_datasets,
    )
    dispatched, errors = _push_grouped_with_fallback(
        account_map,
        builder,
        ta_id=eff_ta_id,
        cpu_only=cpu_only,
        fallback_iids=fb_iids,
    )
    if dispatched or (not errors and not _parse_symbols(symbols)):
        _save_dispatch_manifest(eff_ta_id, dispatched, symbols=symbols)
    if errors:
        raise RuntimeError("; ".join(f"{sym}: {exc}" for sym, exc in errors))
    return dispatched


def main() -> None:
    parser = argparse.ArgumentParser(description="13-Symbol Dukascopy Macro & Equity Parallel TA/PA Wave Dispatcher.")
    parser.add_argument("--ta-id", default="MA_CORE", help="Wave ID (MA_CORE, MA_SESWMR, MA_SWARM_A, MA_SWARM_B, MA_C1, MA_NT1, or family ID).")
    parser.add_argument("--families", default="", help="Optional comma-separated family IDs overriding MACRO_WAVE_PRESETS.")
    parser.add_argument("--timeframes", default="", help="Optional timeframe override (default: 30,60,120,180,240 for stocks; 60,120,180,240 for macro).")
    parser.add_argument("--symbols", default="", help="Optional comma-separated symbol subset from the 13 macro/stock symbols.")
    parser.add_argument("--accounts", default="", help="Optional comma-separated K1..K5 account iids to target and restrict fallback (e.g. 2,1).")
    parser.add_argument("--target-risk-usd", type=float, default=DEFAULT_TARGET_RISK_USD, help="ATR-norm risk per trade in USD (default: 75.0).")
    parser.add_argument("--extra-datasets", default="", help="Optional comma-separated extra Kaggle dataset slugs.")
    parser.add_argument("--cpu-only", action="store_true", help="Force CPU execution instead of TPU-first.")
    parser.add_argument("--sync", action="store_true", help="Sync code to K1..K5 before push.")
    parser.add_argument("--dry-run", action="store_true", help="Build & validate kernel bundles without pushing.")
    parser.add_argument("--push", action="store_true", help="Push wave kernels to K1..K5 (K2..K5 primaries, K1 overflow via cpu/gpu).")
    parser.add_argument("--status", action="store_true", help="Check Kaggle kernel status.")
    parser.add_argument("--harvest", action="store_true", help="Harvest reports, components_rn, macro_strategies, and MACRO_FLEET_MANIFEST.json.")
    parser.add_argument("--build-rn-seeds", action="store_true", help="Build Discovery-only surgical refinement seeds.")
    parser.add_argument("--push-rn-surgical", action="store_true", help="Push surgical refinement wave.")
    parser.add_argument("--build-w1-direct", action="store_true", help="Build Discovery-only direct candidates.")
    parser.add_argument("--push-w1-direct", action="store_true", help="Push direct candidates wave.")
    parser.add_argument("--compose-rn", action="store_true", help="Push composite wave over components_rn/<SYM>.json.")
    parser.add_argument("--notrail", action="store_true", help="Disable trailing in composite wave (defaults --ta-id to MA_NT1).")
    parser.add_argument("--compose-v2", action="store_true", help="Use compose-v2 in --compose-rn mode.")
    parser.add_argument("--fresh-only", action="store_true", help="Exclude previously seen seeds/candidates.")
    args = parser.parse_args()

    extra_ds = [x.strip() for x in args.extra_datasets.split(",") if x.strip()]
    syms = args.symbols.strip()
    accts = args.accounts.strip()
    tfs = args.timeframes.strip()

    if args.build_rn_seeds:
        build_rn_seeds(symbols=syms, fresh_only=bool(args.fresh_only))
        return
    if args.build_w1_direct:
        build_w1_direct(symbols=syms, fresh_only=bool(args.fresh_only))
        return
    if args.push_rn_surgical:
        tid = args.ta_id.strip().upper() if args.ta_id.strip().upper() != "MA_CORE" else "MA_RN1"
        push_rn_surgical(
            tid,
            target_risk_usd=float(args.target_risk_usd),
            timeframes=tfs,
            cpu_only=bool(args.cpu_only),
            symbols=syms,
            accounts=accts,
            dry_run=bool(args.dry_run),
            do_sync=bool(args.sync),
            extra_datasets=extra_ds,
        )
        return
    if args.push_w1_direct:
        tid = args.ta_id.strip().upper() if args.ta_id.strip().upper() != "MA_CORE" else "MA_W1_DIR"
        push_w1_direct(
            tid,
            target_risk_usd=float(args.target_risk_usd),
            timeframes=tfs,
            cpu_only=bool(args.cpu_only),
            symbols=syms,
            accounts=accts,
            dry_run=bool(args.dry_run),
            do_sync=bool(args.sync),
            extra_datasets=extra_ds,
        )
        return
    if args.compose_rn:
        tid = args.ta_id.strip().upper() if args.ta_id.strip().upper() != "MA_CORE" else ""
        push_compose_rn(
            tid,
            notrail=bool(args.notrail),
            target_risk_usd=float(args.target_risk_usd),
            timeframes=tfs,
            cpu_only=bool(args.cpu_only),
            symbols=syms,
            accounts=accts,
            dry_run=bool(args.dry_run),
            do_sync=bool(args.sync),
            compose_v2=bool(args.compose_v2),
            extra_datasets=extra_ds,
        )
        return

    if args.dry_run:
        dry_run_wave(
            args.ta_id,
            families=args.families.strip(),
            timeframes=tfs,
            target_risk_usd=float(args.target_risk_usd),
            cpu_only=bool(args.cpu_only),
            symbols=syms,
            accounts=accts,
            extra_datasets=extra_ds,
        )
        return
    if args.push:
        push_wave(
            args.ta_id,
            target_risk_usd=float(args.target_risk_usd),
            families=args.families.strip(),
            timeframes=tfs,
            cpu_only=bool(args.cpu_only),
            symbols=syms,
            accounts=accts,
            do_sync=bool(args.sync),
            extra_datasets=extra_ds,
        )
    if args.status:
        status_wave(args.ta_id, symbols=syms)
    if args.harvest:
        harvest_wave(args.ta_id, symbols=syms)
    if not (args.dry_run or args.push or args.status or args.harvest):
        status_wave(args.ta_id, symbols=syms)


if __name__ == "__main__":
    main()
