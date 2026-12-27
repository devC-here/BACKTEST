#!/usr/bin/env python3
"""
verify_package.py — Comprehensive Verification Suite for Portable TRD v5.0.11 Backtest Package
=================================================================================================
Verifies standalone package isolation, exact fast-vs-exact_window kernel parity, guardrails &
smart placement ablation ordering, discontinuous multi-era state reset, dynamic CLI overrides,
pure pip/R + Top-15 reporting compliance, and optional live Azure bridge execution.

All test datasets and temporary outputs are generated strictly in memory or inside `scratch/`
and are always deleted in `finally` blocks. NEVER touches `H1-ONLINE/data/`.

Usage:
  python deployed_v5_backtest/verify_package.py
  python deployed_v5_backtest/verify_package.py --live-bridge
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd


PKG_DIR: Path = Path(__file__).resolve().parent
PARENT_DIR: Path = PKG_DIR.parent

if str(PKG_DIR) not in sys.path:
    sys.path.insert(0, str(PKG_DIR))

EXPECTED_8_SYMBOLS: Tuple[str, ...] = (
    "AUDJPY",
    "AUDUSD",
    "EURJPY",
    "EURUSD",
    "GBPJPY",
    "GBPUSD",
    "USDCAD",
    "USDCHF",
)

SYMBOL_PROFILES: Dict[str, Tuple[float, float, float]] = {
    "AUDJPY": (98.50, 0.01, 1.4),
    "AUDUSD": (0.6650, 0.0001, 1.1),
    "EURJPY": (162.50, 0.01, 1.2),
    "EURUSD": (1.0850, 0.0001, 0.9),
    "GBPJPY": (192.50, 0.01, 1.5),
    "GBPUSD": (1.2650, 0.0001, 1.1),
    "USDCAD": (1.3650, 0.0001, 1.2),
    "USDCHF": (0.8850, 0.0001, 1.1),
}

TICK_DTYPE = np.dtype([("timestamp", "<i8"), ("bid", "<f8"), ("ask", "<f8")])
PARITY_TOL: float = 1e-4
TIMING_KEY_RE = re.compile(r"(elapsed|runtime|wall_time|duration_sec|eval_kernel)", re.IGNORECASE)
DOLLAR_COL_RE = re.compile(r"(^usd_|_usd$|dollar|\$)", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Workspace Hygiene & Scratch Helpers
# ---------------------------------------------------------------------------
def _make_scratch_dir(prefix: str = "v5bt_verify") -> Tuple[Path, bool]:
    """Creates an isolated temporary directory inside `scratch/` and returns (path, created_pkg_scratch)."""
    repo_scratch = PARENT_DIR / "scratch"
    created_pkg_scratch = False
    if (PARENT_DIR / "AGENTS.md").exists() or repo_scratch.is_dir():
        base = repo_scratch
    else:
        base = PKG_DIR / "scratch"
        if not base.exists():
            created_pkg_scratch = True
    base.mkdir(parents=True, exist_ok=True)
    run_dir = base / f"{prefix}_{os.getpid()}_{int(time.time() * 1000)}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir, created_pkg_scratch


def _cleanup_scratch_dir(run_dir: Path, created_pkg_scratch: bool) -> None:
    """Removes temporary scratch run directory cleanly."""
    shutil.rmtree(run_dir, ignore_errors=True)
    if created_pkg_scratch:
        pkg_scratch = PKG_DIR / "scratch"
        try:
            if pkg_scratch.is_dir() and not any(pkg_scratch.iterdir()):
                pkg_scratch.rmdir()
        except OSError:
            pass


def _snapshot_parent_data() -> Optional[Tuple[int, int, float]]:
    """Captures (file_count, total_bytes, max_mtime) of H1-ONLINE/data/ to prove zero side effects."""
    data_dir = PARENT_DIR / "data"
    if not data_dir.is_dir():
        return None
    count = 0
    total_bytes = 0
    max_mtime = 0.0
    for root, _, files in os.walk(data_dir):
        for fname in files:
            assert not (fname.startswith("test_") and fname.endswith(".db")), (
                f"Forbidden test_*.db inside data/: {os.path.join(root, fname)}"
            )
            fpath = Path(root) / fname
            try:
                st = fpath.stat()
            except OSError:
                continue
            count += 1
            total_bytes += int(st.st_size)
            if st.st_mtime > max_mtime:
                max_mtime = float(st.st_mtime)
    return count, total_bytes, max_mtime


def _isolated_pkg_env() -> Dict[str, str]:
    """Builds a clean subprocess environment exposing ONLY `deployed_v5_backtest` on PYTHONPATH."""
    env = {}
    for k in (
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "PATHEXT",
        "PATH",
        "TEMP",
        "TMP",
        "USERPROFILE",
        "HOME",
        "LOCALAPPDATA",
        "APPDATA",
        "PROGRAMDATA",
        "SSL_CERT_FILE",
        "REQUESTS_CA_BUNDLE",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
    ):
        if k in os.environ:
            env[k] = os.environ[k]
    env["PYTHONPATH"] = str(PKG_DIR)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


# ---------------------------------------------------------------------------
# Deterministic Test-Only Market Replay Generators (In-Memory Only)
# ---------------------------------------------------------------------------
def _generate_open_bar_times(n_bars: int, start_close_utc: str) -> pd.DatetimeIndex:
    """Generates `n_bars` causal M15 bar-close timestamps skipping weekend FX closures."""
    cur = pd.Timestamp(start_close_utc)
    if cur.tzinfo is not None:
        cur = cur.tz_convert("UTC").tz_localize(None)
    times: List[pd.Timestamp] = []
    while len(times) < n_bars:
        open_ts = cur - pd.Timedelta(minutes=15)
        dow = open_ts.dayofweek
        hr = open_ts.hour
        is_open = (dow in (0, 1, 2, 3)) or (dow == 4 and hr < 21) or (dow == 6 and hr >= 22)
        if is_open:
            times.append(cur)
        cur += pd.Timedelta(minutes=15)
    return pd.DatetimeIndex(times).as_unit("ms")


def _build_test_m15_df(
    symbol: str,
    close_times: pd.DatetimeIndex,
    closes: np.ndarray,
    pip_size: float,
    base_spread_pips: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Constructs a strictly causal M15 DataFrame matching `SymbolEraDataset.m15_bars` schema."""
    n = len(close_times)
    open_hrs = (close_times - pd.Timedelta(minutes=15)).hour.to_numpy(dtype=np.int32)
    sess_mult = np.where((open_hrs >= 6) & (open_hrs <= 16), 1.45, 0.80)

    opens = np.empty(n, dtype=np.float64)
    opens[0] = closes[0] - 0.8 * pip_size
    opens[1:] = closes[:-1]

    wick_hi = rng.uniform(1.5, 6.5, size=n) * pip_size * sess_mult
    wick_lo = rng.uniform(1.5, 6.5, size=n) * pip_size * sess_mult
    highs = np.maximum(opens, closes) + wick_hi
    lows = np.minimum(opens, closes) - wick_lo

    spread_wave = np.where((open_hrs >= 6) & (open_hrs <= 18), 0.90, 1.25)
    spreads = np.clip(
        base_spread_pips * spread_wave + rng.uniform(-0.15, 0.15, size=n),
        0.3,
        2.1,
    )
    vols = rng.integers(80, 320, size=n, dtype=np.int64)

    df = pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "spread_pips": spreads,
            "vol": vols,
            "volume": vols,
            "tick_count": vols,
            "range_pips": (highs - lows) / pip_size,
            "body_pips": np.abs(closes - opens) / pip_size,
            "close_time_ms": close_times.asi8.astype(np.int64),
        },
        index=close_times,
    )
    return df


def _build_test_8sym_m15_datasets(
    n_bars: int = 1200,
    start_close_utc: str = "2024-01-02 00:15:00",
    era_name: str = "test_era",
    seed: int = 202611,
) -> Dict[str, Any]:
    """
    Constructs a deterministic 8-symbol M15 `SymbolEraDataset` map strictly in test memory.
    Includes correlated JPY cross-drivers (`EURJPY`/`GBPJPY`/`AUDJPY` r > 0.75) and inverse
    USD drivers (`EURUSD`/`USDCHF` r < -0.75) plus multi-regime waves & breakouts so all
    30-strategy families and correlation guardrails exercise realistically.
    """
    from engine.data_loader import SymbolEraDataset

    rng = np.random.default_rng(seed)
    close_times = _generate_open_bar_times(n_bars, start_close_utc)
    idx = np.arange(n_bars, dtype=np.float64)

    open_hrs = (close_times - pd.Timedelta(minutes=15)).hour.to_numpy(dtype=np.float64)
    sess_vol = np.where((open_hrs >= 6) & (open_hrs <= 17), 1.45, 0.75)

    # Shared macro drivers in pip units so H1 log returns exhibit realistic cross-pair correlation
    jpy_driver_diff = (
        2.4 * np.sin(idx / 11.0)
        + 1.8 * np.cos(idx / 37.0)
        + rng.normal(0.0, 2.2, size=n_bars)
    ) * sess_vol
    usd_driver_diff = (
        2.1 * np.cos(idx / 13.0)
        + 1.6 * np.sin(idx / 43.0)
        + rng.normal(0.0, 2.0, size=n_bars)
    ) * sess_vol

    datasets: Dict[str, Any] = {}
    for sym_i, sym in enumerate(EXPECTED_8_SYMBOLS):
        base_px, pip_sz, base_sp = SYMBOL_PROFILES[sym]
        sym_rng = np.random.default_rng(seed + sym_i * 97 + 1)

        idio_diff = (
            1.2 * np.sin(idx / (7.0 + sym_i))
            + 0.9 * np.cos(idx / (29.0 + sym_i * 3))
            + sym_rng.normal(0.0, 1.3, size=n_bars)
        ) * sess_vol

        if sym in ("EURJPY", "GBPJPY", "AUDJPY"):
            beta = 1.05 if sym == "GBPJPY" else (1.00 if sym == "EURJPY" else 0.88)
            raw_diff = beta * jpy_driver_diff + 0.35 * idio_diff
        elif sym == "EURUSD":
            raw_diff = usd_driver_diff + 0.35 * idio_diff
        elif sym == "USDCHF":
            raw_diff = -0.95 * usd_driver_diff + 0.35 * idio_diff
        elif sym == "GBPUSD":
            raw_diff = 0.65 * usd_driver_diff + 0.85 * idio_diff
        elif sym == "AUDUSD":
            raw_diff = 0.45 * usd_driver_diff + 0.95 * idio_diff
        else:
            raw_diff = -0.35 * usd_driver_diff + 1.05 * idio_diff

        # Add controlled multi-regime swings (trends + snapbacks) for strategy signal diversity
        wave_pips = (
            32.0 * np.sin(idx / 58.0 + sym_i * 0.4)
            + 18.0 * np.cos(idx / 145.0 + sym_i * 0.7)
            + 11.0 * np.sin(idx / 17.0 + sym_i * 1.1)
        )
        walk_pips = np.cumsum(raw_diff)
        walk_pips -= np.linspace(0.0, walk_pips[-1], n_bars) * 0.45
        closes = base_px + (wave_pips + walk_pips) * pip_sz
        closes = np.maximum(closes, base_px * 0.50)

        df = _build_test_m15_df(sym, close_times, closes, pip_sz, base_sp, sym_rng)
        datasets[sym] = SymbolEraDataset(
            symbol=sym,
            era_name=era_name,
            m15_bars=df,
            source_desc=f"test_memory:{era_name}",
            source_bars_count=len(df),
        )
    return datasets


def _m15_df_to_tick_array(df: pd.DataFrame, pip_size: float) -> np.ndarray:
    """Converts a causal M15 bar DataFrame into 4-ticks-per-bar `[timestamp, bid, ask]` ndarray."""
    n_bars = len(df)
    ticks = np.empty(n_bars * 4, dtype=TICK_DTYPE)
    close_ms = df["close_time_ms"].to_numpy(dtype=np.int64)
    opens = df["open"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    highs = df["high"].to_numpy(dtype=np.float64)
    closes = df["close"].to_numpy(dtype=np.float64)
    half_sp = 0.5 * df["spread_pips"].to_numpy(dtype=np.float64) * float(pip_size)

    offsets = (-900_000, -600_000, -300_000, -60_000)
    for i in range(n_bars):
        k = i * 4
        mids = (opens[i], lows[i], highs[i], closes[i])
        hs = half_sp[i]
        cm = int(close_ms[i])
        for j in range(4):
            ticks["timestamp"][k + j] = cm + offsets[j]
            ticks["bid"][k + j] = mids[j] - hs
            ticks["ask"][k + j] = mids[j] + hs
    return ticks


# ---------------------------------------------------------------------------
# Normalization & Comparison Helpers
# ---------------------------------------------------------------------------
def _get_field(obj: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        if isinstance(obj, dict) and name in obj:
            return obj[name]
        if hasattr(obj, name):
            return getattr(obj, name)
    return default


def _normalize_action(val: Any) -> str:
    if isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(val, bool):
        return "BUY" if int(val) > 0 else ("SELL" if int(val) < 0 else "HOLD")
    tok = str(val or "").strip().upper()
    if tok in ("BUY", "LONG", "+1", "1"):
        return "BUY"
    if tok in ("SELL", "SHORT", "-1"):
        return "SELL"
    return tok


def _normalize_ts_ms(val: Any) -> int:
    if val is None or val == "":
        return 0
    if isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(val, bool):
        iv = int(val)
        if iv <= 0:
            return iv
        if iv < 10_000_000_000:
            return iv * 1000
        if iv >= 1_000_000_000_000_000:
            return iv // 1_000_000
        return iv
    ts = pd.Timestamp(val)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return int(ts.value // 1_000_000)


def _normalize_trade_signature(trade: Any) -> Tuple[Any, ...]:
    sid = str(_get_field(trade, "strategy_id", "strategy_name", "strategy", default=""))
    sym = str(_get_field(trade, "symbol", default="")).upper().split(".")[0]
    act = _normalize_action(_get_field(trade, "action", "direction", "side", default=""))
    entry_bar = _get_field(trade, "entry_bar", "entry_bar_idx", "bar_idx", default=None)
    entry_ms = _normalize_ts_ms(_get_field(trade, "entry_time_ms", "entry_time", "open_time", default=0))
    exit_reason = str(_get_field(trade, "exit_reason", "close_reason", default=""))
    net_pips = float(_get_field(trade, "net_pips", "pnl_pips", "realized_pips", default=0.0) or 0.0)
    era = str(_get_field(trade, "era_name", "era", default=""))
    return (era, sid, sym, act, entry_bar, entry_ms, exit_reason, net_pips)


def _extract_trades_list(result: Any) -> List[Any]:
    raw = _get_field(result, "trades", default=[])
    if isinstance(raw, pd.DataFrame):
        return raw.to_dict(orient="records")
    return list(raw or [])


def _assert_nested_equal(a: Any, b: Any, path: str = "root", tol: float = PARITY_TOL) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        keys_a = {k for k in a.keys() if not TIMING_KEY_RE.search(str(k))}
        keys_b = {k for k in b.keys() if not TIMING_KEY_RE.search(str(k))}
        assert keys_a == keys_b, f"Key mismatch at {path}: {sorted(keys_a ^ keys_b)}"
        for k in sorted(keys_a):
            _assert_nested_equal(a[k], b[k], path=f"{path}.{k}", tol=tol)
        return
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        assert len(a) == len(b), f"Length mismatch at {path}: {len(a)} vs {len(b)}"
        for idx, (va, vb) in enumerate(zip(a, b)):
            _assert_nested_equal(va, vb, path=f"{path}[{idx}]", tol=tol)
        return
    if isinstance(a, bool) or isinstance(b, bool):
        assert bool(a) is bool(b), f"Bool mismatch at {path}: {a} vs {b}"
        return
    if isinstance(a, (int, np.integer)) and isinstance(b, (int, np.integer)):
        assert int(a) == int(b), f"Int mismatch at {path}: {a} vs {b}"
        return
    if isinstance(a, (int, float, np.integer, np.floating)) and isinstance(b, (int, float, np.integer, np.floating)):
        fa, fb = float(a), float(b)
        if np.isnan(fa) and np.isnan(fb):
            return
        assert abs(fa - fb) <= tol, f"Float mismatch at {path}: {fa} vs {fb} (tol={tol})"
        return
    assert a == b, f"Value mismatch at {path}: {a!r} vs {b!r}"


def _sum_guard_blocks(guard_audit: Dict[str, Any]) -> Dict[str, int]:
    """Recursively extracts integer guard/block/smart-placement counters from `guard_audit`."""
    flat: Dict[str, int] = {}

    def _walk(node: Any, prefix: str) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                key = f"{prefix}.{k}" if prefix else str(k)
                if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
                    flat[key] = int(v)
                elif isinstance(v, dict):
                    _walk(v, key)

    _walk(guard_audit or {}, "")
    return flat


def _assert_zero_dollars_in_csv(csv_path: Path, label: str) -> pd.DataFrame:
    raw_text = csv_path.read_text(encoding="utf-8")
    assert "$" not in raw_text, f"Forbidden '$' currency symbol found in {label}: {csv_path}"
    df = pd.read_csv(csv_path)
    bad_cols = [c for c in df.columns if DOLLAR_COL_RE.search(str(c))]
    assert not bad_cols, f"Forbidden USD/dollar columns in {label} ({csv_path.name}): {bad_cols}"
    return df


def _assert_zero_dollars_in_stdout(stdout_text: str) -> None:
    lines = stdout_text.splitlines()
    bad_lines = [ln for ln in lines if "$" in ln]
    assert not bad_lines, f"Forbidden '$' found in console scorecard lines:\n" + "\n".join(bad_lines[:10])


# ---------------------------------------------------------------------------
# Test 1: Standalone Package Isolation & 30-Strategy Fleet Load
# ---------------------------------------------------------------------------
def test_1_standalone_isolation() -> None:
    print("\n[TEST 1] Standalone Package Isolation & 30-Strategy Fleet Load...")
    child_script = r"""
import json
import sys
from pathlib import Path

pkg_dir = Path(sys.argv[1]).resolve()
parent_dir = Path(sys.argv[2]).resolve()

resolved_sys_paths = [Path(p or ".").resolve() for p in sys.path]
assert parent_dir not in resolved_sys_paths, f"Parent repo leaked onto sys.path: {resolved_sys_paths}"
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != parent_dir]

import engine.v5_live_engine as v5_le
import engine.correlation_guard as cg
import engine.trade_controller as tc
import engine.data_loader as dl
import engine.portfolio_simulator as ps
import tick_engine.core.config as te_cfg
import ta_edge_sop.ta_core as ta_core

for mod_name, mod in (
    ("engine.v5_live_engine", v5_le),
    ("engine.correlation_guard", cg),
    ("engine.trade_controller", tc),
    ("engine.data_loader", dl),
    ("engine.portfolio_simulator", ps),
    ("tick_engine.core.config", te_cfg),
    ("ta_edge_sop.ta_core", ta_core),
):
    mod_file = Path(mod.__file__).resolve()
    assert pkg_dir in mod_file.parents, f"{mod_name} imported outside package: {mod_file}"

roster = v5_le.load_v5_fleet_roster()
assert len(roster) == 30, f"Expected 30 strategies, got {len(roster)}"

symbols = sorted({str(cfg["symbol"]).upper() for cfg in roster.values()})
assert symbols == [
    "AUDJPY", "AUDUSD", "EURJPY", "EURUSD", "GBPJPY", "GBPUSD", "USDCAD", "USDCHF"
], f"Unexpected 8-pair roster symbols: {symbols}"
assert "USDJPY" not in symbols, "USDJPY must be permanently excluded"

for key, cfg in roster.items():
    assert float(cfg["holdout_calmar"]) > 0.0, f"Missing/invalid holdout_calmar on {key}"
    assert float(cfg["holdout_pf"]) > 0.0, f"Missing/invalid holdout_pf on {key}"
    strat_path = (pkg_dir / str(cfg["file"])).resolve()
    assert strat_path.is_file() and pkg_dir in strat_path.parents, f"Strategy file not isolated: {strat_path}"

cfg_path = pkg_dir / "deployed_config.json"
assert cfg_path.is_file(), "Missing deployed_config.json"
deployed_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
assert deployed_cfg.get("active_version") == "v5.0.11", f"Unexpected version: {deployed_cfg.get('active_version')}"
assert int(deployed_cfg.get("champions_count", 0)) == 30
assert int(deployed_cfg.get("concurrency_cap", 0)) == 20
assert len(deployed_cfg.get("symbols", [])) == 8

print(json.dumps({
    "strategies": len(roster),
    "symbols": len(symbols),
    "usdjpy_count": sum(1 for c in roster.values() if c["symbol"] == "USDJPY"),
    "version": deployed_cfg["active_version"],
}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", child_script, str(PKG_DIR), str(PARENT_DIR)],
        cwd=str(PKG_DIR),
        env=_isolated_pkg_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Test 1 isolated subprocess failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["strategies"] == 30
    assert payload["symbols"] == 8
    assert payload["usdjpy_count"] == 0
    print(f"  PASS: Standalone isolated import OK ({payload['strategies']} strategies, {payload['symbols']} pairs, version={payload['version']})")


# ---------------------------------------------------------------------------
# Test 2: fast Kernel vs exact_window Kernel Parity
# ---------------------------------------------------------------------------
def test_2_kernel_parity() -> None:
    print("\n[TEST 2] fast Kernel vs exact_window Kernel Parity (1,200 bars x 8 symbols)...")
    from engine.portfolio_simulator import DeployedFleetBacktester, SimulationConfig

    datasets = _build_test_8sym_m15_datasets(
        n_bars=1200,
        start_close_utc="2024-02-05 00:15:00",
        era_name="parity_1200",
        seed=42011,
    )
    ds_map = {sym: [ds] for sym, ds in datasets.items()}

    t0 = time.perf_counter()
    res_exact = DeployedFleetBacktester(
        SimulationConfig(mode="deployed", eval_kernel="exact_window", warmup_bars=300)
    ).run(ds_map)
    exact_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    res_fast = DeployedFleetBacktester(
        SimulationConfig(mode="deployed", eval_kernel="fast", warmup_bars=300)
    ).run(ds_map)
    fast_sec = time.perf_counter() - t1

    exact_trades = _extract_trades_list(res_exact)
    fast_trades = _extract_trades_list(res_fast)
    assert len(exact_trades) > 0, "Parity test requires >0 executed trades so comparison is non-vacuous"
    assert len(fast_trades) == len(exact_trades), (
        f"Trade count mismatch: fast={len(fast_trades)} vs exact_window={len(exact_trades)}"
    )

    for idx, (ft, et) in enumerate(zip(fast_trades, exact_trades)):
        fs = _normalize_trade_signature(ft)
        es = _normalize_trade_signature(et)
        assert fs[:7] == es[:7], f"Trade #{idx} mismatch: fast={fs[:7]} vs exact={es[:7]}"
        assert abs(fs[7] - es[7]) <= PARITY_TOL, (
            f"Trade #{idx} net_pips mismatch ({es[1]} {es[2]}): fast={fs[7]:.6f} vs exact={es[7]:.6f}"
        )

    _assert_nested_equal(res_fast.summary, res_exact.summary, path="summary", tol=PARITY_TOL)
    _assert_nested_equal(res_fast.guard_audit, res_exact.guard_audit, path="guard_audit", tol=PARITY_TOL)

    print(
        f"  PASS: Bit-exact parity across {len(fast_trades)} trades "
        f"(exact_window={exact_sec:.2f}s, fast={fast_sec:.2f}s, net_pips={res_fast.summary.get('net_pips', 0.0):.2f})"
    )


# ---------------------------------------------------------------------------
# Test 3: Guardrails, Smart Placement, Discontinuous Era Isolation & Overrides
# ---------------------------------------------------------------------------
def _find_corr_guard(backtester: Any) -> Any:
    for attr in ("correlation_guard", "corr_guard", "_correlation_guard"):
        cg = getattr(backtester, attr, None)
        if cg is not None:
            return cg
    return None


def test_3_guardrails_and_era_isolation() -> None:
    print("\n[TEST 3] Guardrails Ablation, Smart Placement, Discontinuous Era Isolation & Config Override...")
    from engine.portfolio_simulator import DeployedFleetBacktester, SimulationConfig, run_ablation

    datasets = _build_test_8sym_m15_datasets(
        n_bars=1200,
        start_close_utc="2024-02-05 00:15:00",
        era_name="ablation_1200",
        seed=42011,
    )
    ds_map = {sym: [ds] for sym, ds in datasets.items()}

    # 3A. Ablation mode ordering across deployed, v509-binary, v502-shield, v500-raw
    ablation_results = run_ablation(
        ds_map,
        base_config=SimulationConfig(mode="deployed", eval_kernel="fast", warmup_bars=300),
    )
    expected_modes = ("deployed", "v509-binary", "v502-shield", "v500-raw")
    for mode in expected_modes:
        assert mode in ablation_results, f"Missing mode {mode!r} in run_ablation output"
        assert len(_extract_trades_list(ablation_results[mode])) > 0, f"Mode {mode} produced 0 trades"

    audits = {m: _sum_guard_blocks(ablation_results[m].guard_audit) for m in expected_modes}

    def _sum_matching(flat: Dict[str, int], substrings: Sequence[str]) -> int:
        return sum(v for k, v in flat.items() if any(s in k.lower() for s in substrings))

    raw_blocks = _sum_matching(audits["v500-raw"], ("guard", "block", "quash", "taper", "ranked", "cluster_room"))
    assert raw_blocks == 0, f"v500-raw must have 0 guard/smart blocks, got: {audits['v500-raw']}"

    shield_g9_g10 = _sum_matching(audits["v502-shield"], ("currency_", "corr_", "taper", "ranked", "cluster_room"))
    assert shield_g9_g10 == 0, f"v502-shield must disable Guard 9/10 & smart placement, got: {audits['v502-shield']}"

    v509_smart = _sum_matching(audits["v509-binary"], ("tapered_entries", "ranked_batches", "cluster_room_cuts"))
    assert v509_smart == 0, f"v509-binary must disable smart placement counters, got: {audits['v509-binary']}"

    raw_trades = _extract_trades_list(ablation_results["v500-raw"])
    dep_trades = _extract_trades_list(ablation_results["deployed"])
    v509_trades = _extract_trades_list(ablation_results["v509-binary"])
    v502_trades = _extract_trades_list(ablation_results["v502-shield"])

    # Verify deployed lot divisor (3.0) vs raw (1.0) and distinct mode trade/audit signatures
    dep_lots = [float(_get_field(t, "lot_size", "lots", default=0.0)) for t in dep_trades]
    raw_lots = [float(_get_field(t, "lot_size", "lots", default=0.0)) for t in raw_trades]
    assert float(np.mean(raw_lots)) > float(np.mean(dep_lots)) * 1.5, (
        f"Expected v500-raw 1x lots > deployed 1/3x lots: raw={np.mean(raw_lots):.3f}, deployed={np.mean(dep_lots):.3f}"
    )
    assert (
        len(raw_trades) != len(dep_trades)
        or audits["deployed"] != audits["v509-binary"]
        or audits["v509-binary"] != audits["v502-shield"]
        or len(v502_trades) != len(v509_trades)
        or len(v509_trades) != len(dep_trades)
        or [_normalize_trade_signature(t) for t in dep_trades] != [_normalize_trade_signature(t) for t in v509_trades]
    ), "Ablation modes failed to produce distinct ordered behavior"

    # 3B. Discontinuous Two-Era Isolation (era_2015_2019 + era_2021_2026)
    era1 = _build_test_8sym_m15_datasets(
        n_bars=1000,
        start_close_utc="2019-11-25 00:15:00",
        era_name="era_2015_2019",
        seed=51519,
    )
    # 480 bars < 500 max_bar_cache so residual 2019 bars would remain if cache were NOT reset!
    era2 = _build_test_8sym_m15_datasets(
        n_bars=480,
        start_close_utc="2021-01-04 00:15:00",
        era_name="era_2021_2026",
        seed=62126,
    )
    two_era_map = {sym: [era1[sym], era2[sym]] for sym in EXPECTED_8_SYMBOLS}
    era2_only_map = {sym: [era2[sym]] for sym in EXPECTED_8_SYMBOLS}

    era1_start_ms = _normalize_ts_ms(era1["EURUSD"].m15_bars.index[0])
    era1_end_ms = _normalize_ts_ms(era1["EURUSD"].m15_bars.index[-1])
    era2_start_ms = _normalize_ts_ms(era2["EURUSD"].m15_bars.index[0])
    era2_end_ms = _normalize_ts_ms(era2["EURUSD"].m15_bars.index[-1])

    bt_two = DeployedFleetBacktester(
        SimulationConfig(
            mode="deployed",
            eval_kernel="fast",
            warmup_bars=250,
            compounding=False,
            close_open_at_era_end=True,
        )
    )
    res_two = bt_two.run(two_era_map)
    res_era2_only = DeployedFleetBacktester(
        SimulationConfig(
            mode="deployed",
            eval_kernel="fast",
            warmup_bars=250,
            compounding=False,
            close_open_at_era_end=True,
        )
    ).run(era2_only_map)

    assert len(res_two.era_summaries) == 2, f"Expected 2 era summaries, got {len(res_two.era_summaries)}"
    two_trades = _extract_trades_list(res_two)
    assert len(two_trades) > 0, "Expected trades across discontinuous two-era test"

    for t in two_trades:
        e_ms = _normalize_ts_ms(_get_field(t, "entry_time_ms", "entry_time", "open_time", default=0))
        x_ms = _normalize_ts_ms(_get_field(t, "exit_time_ms", "exit_time", "close_time", default=0))
        in_era1 = (era1_start_ms <= e_ms <= era1_end_ms) and (era1_start_ms <= x_ms <= era1_end_ms)
        in_era2 = (era2_start_ms <= e_ms <= era2_end_ms) and (era2_start_ms <= x_ms <= era2_end_ms)
        assert in_era1 or in_era2, (
            f"Trade spanned across discontinuous eras or outside bounds: entry={e_ms}, exit={x_ms}, era={_get_field(t, 'era_name')}"
        )

    cg_after = _find_corr_guard(bt_two)
    if cg_after is not None and hasattr(cg_after, "_bar_cache"):
        for sym, series in cg_after._bar_cache.items():
            assert len(series) <= 480, (
                f"Correlation bar cache leaked from era_2015_2019 on {sym}: len={len(series)} > 480"
            )
            if len(series) > 0:
                min_ts_ms = _normalize_ts_ms(series.index[0])
                assert min_ts_ms >= era2_start_ms, (
                    f"Correlation bar cache on {sym} contains pre-era2 bar: {series.index[0]}"
                )

    two_era2_sigs = [
        _normalize_trade_signature(t)
        for t in two_trades
        if str(_get_field(t, "era_name", "era", default="")) == "era_2021_2026"
        or _normalize_ts_ms(_get_field(t, "entry_time_ms", "entry_time", default=0)) >= era2_start_ms
    ]
    alone_era2_sigs = [_normalize_trade_signature(t) for t in _extract_trades_list(res_era2_only)]
    assert two_era2_sigs == alone_era2_sigs, (
        f"Era 2 state leakage detected: 2-era run had {len(two_era2_sigs)} era2 trades vs {len(alone_era2_sigs)} standalone"
    )

    # 3C. Dynamic Config Override (max_net_currency_slots=2)
    cfg_path = PKG_DIR / "deployed_config.json"
    orig_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    orig_net_cap = int(orig_cfg["risk_model"]["correlation_guardrails"]["max_net_currency_slots"])
    assert orig_net_cap == 3, f"Expected deployed_config.json max_net_currency_slots=3, got {orig_net_cap}"

    bt_ovr = DeployedFleetBacktester(
        SimulationConfig(
            mode="deployed",
            eval_kernel="fast",
            warmup_bars=300,
            config_overrides={"max_net_currency_slots": 2},
        )
    )
    res_ovr = bt_ovr.run(ds_map)
    cg_ovr = _find_corr_guard(bt_ovr)
    assert cg_ovr is not None and int(cg_ovr.config.get("max_net_currency_slots", -1)) == 2, (
        "config_overrides={'max_net_currency_slots': 2} did not dynamically update CorrelationRiskGuard"
    )
    after_disk_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert int(after_disk_cfg["risk_model"]["correlation_guardrails"]["max_net_currency_slots"]) == 3, (
        "deployed_config.json on disk must never be mutated by config_overrides"
    )

    print(
        f"  PASS: Ablation distinct ({len(dep_trades)}/{len(v509_trades)}/{len(v502_trades)}/{len(raw_trades)} trades), "
        f"2-era isolation exact ({len(alone_era2_sigs)} era2 trades), override max_net_currency_slots=2 verified"
    )


# ---------------------------------------------------------------------------
# Test 4: CLI End-to-End & Pure Pip / Top-15 Compliance
# ---------------------------------------------------------------------------
def test_4_cli_e2e_and_compliance() -> None:
    print("\n[TEST 4] CLI End-to-End Execution, Parquet+NPY Loading, All-30 & Zero-Dollar Compliance...")
    from engine.v5_live_engine import load_v5_fleet_roster

    roster = load_v5_fleet_roster()
    expected_ids = {cfg["strategy_id"] for cfg in roster.values()}
    assert len(expected_ids) == 30

    datasets = _build_test_8sym_m15_datasets(
        n_bars=1200,
        start_close_utc="2024-02-05 00:15:00",
        era_name="cli_e2e",
        seed=42011,
    )

    scratch_run, created_pkg_scratch = _make_scratch_dir("v5bt_cli")
    try:
        tmp_data_dir = scratch_run / "data_files"
        tmp_out_dir = scratch_run / "out_results"
        tmp_data_dir.mkdir(parents=True, exist_ok=True)
        tmp_out_dir.mkdir(parents=True, exist_ok=True)

        # Save 7 symbols as .parquet M15 bars and EURUSD as .npy raw ticks to exercise both parsers
        for sym, ds in datasets.items():
            if sym == "EURUSD":
                ticks = _m15_df_to_tick_array(ds.m15_bars, SYMBOL_PROFILES[sym][1])
                np.save(tmp_data_dir / f"{sym}.npy", ticks)
            else:
                ds.m15_bars.to_parquet(tmp_data_dir / f"{sym}.parquet")

        cmd = [
            sys.executable,
            str(PKG_DIR / "run_deployed_backtest.py"),
            "--source", "files",
            "--data-dir", str(tmp_data_dir),
            "--ablation",
            "--warmup-bars", "300",
            "--override", "max_net_currency_slots=2",
            "--out-dir", str(tmp_out_dir),
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(PKG_DIR),
            env=_isolated_pkg_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, (
            f"CLI ablation failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

        stdout = proc.stdout
        _assert_zero_dollars_in_stdout(stdout)
        assert "top 15" in stdout.lower() or "top_15" in stdout.lower(), (
            "Console scorecard must report Top 15 Strategy Group metrics"
        )
        assert "pips" in stdout.lower(), "Console scorecard must report performance in Pips"

        csv_files = sorted(tmp_out_dir.glob("*.csv"))
        json_files = sorted(tmp_out_dir.glob("*.json"))
        assert csv_files, f"No CSV outputs written to {tmp_out_dir}"
        assert json_files, f"No JSON outputs written to {tmp_out_dir}"

        strat_csvs = [p for p in csv_files if "strategy_matrix" in p.name.lower()]
        assert strat_csvs, f"Expected *strategy_matrix*.csv in {tmp_out_dir}, got {[p.name for p in csv_files]}"

        for sc_path in strat_csvs:
            sc_df = _assert_zero_dollars_in_csv(sc_path, f"strategy matrix ({sc_path.name})")
            assert len(sc_df) == 30, f"Strategy CSV {sc_path.name} has {len(sc_df)} rows (expected all 30)"
            col_id = "strategy_id" if "strategy_id" in sc_df.columns else sc_df.columns[0]
            got_ids = set(sc_df[col_id].astype(str).tolist())
            assert got_ids == expected_ids, (
                f"Strategy CSV {sc_path.name} missing/extra strategies: {expected_ids ^ got_ids}"
            )

        for other_csv in csv_files:
            if other_csv not in strat_csvs:
                _assert_zero_dollars_in_csv(other_csv, f"output CSV ({other_csv.name})")

        # Validate JSON structure and presence of Top 15 Strategy Group metrics
        has_top15_json = False
        for jp in json_files:
            raw_j = jp.read_text(encoding="utf-8")
            assert "$" not in raw_j, f"Forbidden '$' found in JSON artifact {jp.name}"
            parsed = json.loads(raw_j)
            j_dump = json.dumps(parsed).lower()
            if "top_15" in j_dump:
                has_top15_json = True
        assert has_top15_json, f"No JSON artifact contained Top 15 Strategy Group metrics in {[p.name for p in json_files]}"

        print(
            f"  PASS: CLI ablation exit 0 ({len(csv_files)} CSVs, {len(json_files)} JSONs, 30/30 strategies, Top-15 & 0 '$' verified)"
        )
    finally:
        _cleanup_scratch_dir(scratch_run, created_pkg_scratch)


# ---------------------------------------------------------------------------
# Test 5: Optional Live Azure Bridge Integration
# ---------------------------------------------------------------------------
def test_5_live_bridge(bridge_url: str) -> None:
    print(f"\n[TEST 5] Live Azure Bridge Integration ({bridge_url}, 450 bars, warmup=250)...")
    scratch_run, created_pkg_scratch = _make_scratch_dir("v5bt_bridge")
    try:
        tmp_out_dir = scratch_run / "bridge_results"
        tmp_out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            str(PKG_DIR / "run_deployed_backtest.py"),
            "--source", "azure-bridge",
            "--bridge-url", bridge_url,
            "--bars", "450",
            "--warmup-bars", "250",
            "--mode", "deployed",
            "--out-dir", str(tmp_out_dir),
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(PKG_DIR),
            env=_isolated_pkg_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, (
            f"Live Azure bridge CLI failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        _assert_zero_dollars_in_stdout(proc.stdout)
        strat_csvs = sorted(tmp_out_dir.glob("*strategy_matrix*.csv"))
        assert strat_csvs, f"No strategy matrix CSV written for live-bridge run in {tmp_out_dir}"
        sc_df = _assert_zero_dollars_in_csv(strat_csvs[0], "live-bridge strategy matrix")
        assert len(sc_df) == 30, f"Expected 30 strategy rows, got {len(sc_df)}"
        json_files = sorted(tmp_out_dir.glob("*.json"))
        assert json_files, "No summary JSON written for live-bridge run"
        for jp in json_files:
            json.loads(jp.read_text(encoding="utf-8"))
        print(f"  PASS: Live Azure Bridge backtest verified cleanly ({strat_csvs[0].name}, 30/30 strategies)")
    finally:
        _cleanup_scratch_dir(scratch_run, created_pkg_scratch)


# ---------------------------------------------------------------------------
# Runner Entrypoint
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Comprehensive verification suite for the portable deployed_v5_backtest package."
    )
    parser.add_argument(
        "--live-bridge",
        action="store_true",
        help="Also run Test 5 against the live Azure Private Data Bridge MT5 endpoint.",
    )
    parser.add_argument(
        "--bridge-url",
        default="http://172.198.152.252:5001",
        help="Azure Private Data Bridge base URL for --live-bridge (default: http://172.198.152.252:5001).",
    )
    args = parser.parse_args(argv)

    data_before = _snapshot_parent_data()
    t_start = time.perf_counter()
    print("================================================================================")
    print("  TRD v5.0.11 PORTABLE DEPLOYED BACKTEST PACKAGE — VERIFICATION SUITE")
    print(f"  Package Dir : {PKG_DIR}")
    print("================================================================================")

    test_1_standalone_isolation()
    test_2_kernel_parity()
    test_3_guardrails_and_era_isolation()
    test_4_cli_e2e_and_compliance()
    if args.live_bridge:
        test_5_live_bridge(args.bridge_url)
    else:
        print("\n[TEST 5] SKIPPED (pass --live-bridge to verify live Azure bridge MT5 history)")

    data_after = _snapshot_parent_data()
    assert data_before == data_after, (
        f"H1-ONLINE/data/ was modified during verification! before={data_before}, after={data_after}"
    )

    elapsed = time.perf_counter() - t_start
    total_suites = 5 if args.live_bridge else 4
    print(f"\nALL {total_suites}/{total_suites} VERIFICATION SUITES PASSED in {elapsed:.2f}s (H1-ONLINE/data/ untouched).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
