#!/usr/bin/env python3
"""
Authentic Multi-Source Market Data Loader (`deployed_v5_backtest/engine/data_loader.py`)
==========================================================================================
Strictly authentic historical and live market data loader for the portable TRD v5.0.11
backtest package.

Supports:
  1. `"files"`: Local Parquet, NumPy (.npy), and CSV files containing either raw Bid/Ask
     ticks (auto-aggregated causally via `build_causal_time_bars`) or pre-built OHLC bars
     (M1/M5 sub-M15 causally resampled or M15 causal/MT5 Bid rates normalized via
     `mt5_rates_to_causal_m15`). Preserves strict isolation between discontinuous eras
     (e.g., `era_2015_2019` vs `era_2021_2026`).
  2. `"azure-bridge"`: Live closed M15 bars streamed from the Azure Private Data Bridge
     (`/bridge/v1/market/rates`), dropping the forming bar `rates[:-1]`.
  3. `"local-mt5"`: Direct local MetaTrader 5 terminal M15 history (`copy_rates_from_pos`),
     dropping the forming bar `rates[:-1]`.

Zero synthetic/mock price generation is permitted. If authentic market data cannot be
located at a requested path or endpoint, a descriptive `FileNotFoundError` or
`RuntimeError` is raised.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

try:
    import requests as _requests
except ImportError:
    _requests = None  # type: ignore[assignment]


_PACKAGE_ROOT: Path = Path(__file__).resolve().parent.parent
if str(_PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_ROOT))

if __package__ and __package__.startswith("deployed_v5_backtest"):
    from deployed_v5_backtest.tick_engine.core.causal_bars import (
        build_causal_time_bars,
        resample_causal_bars,
    )
    from deployed_v5_backtest.tick_engine.core.config import PIP_SIZES
else:
    from tick_engine.core.causal_bars import (
        build_causal_time_bars,
        resample_causal_bars,
    )
    from tick_engine.core.config import PIP_SIZES


TICK_DTYPE = np.dtype([("timestamp", np.int64), ("bid", np.float64), ("ask", np.float64)])

REQUIRED_M15_COLUMNS: Tuple[str, ...] = (
    "open",
    "high",
    "low",
    "close",
    "spread_pips",
    "vol",
    "volume",
    "tick_count",
    "range_pips",
    "body_pips",
    "close_time_ms",
)

SUPPORTED_EXTENSIONS: Tuple[str, ...] = (".parquet", ".npy", ".csv")

DEFAULT_8_SYMBOLS: Tuple[str, ...] = (
    "AUDJPY",
    "AUDUSD",
    "EURJPY",
    "EURUSD",
    "GBPJPY",
    "GBPUSD",
    "USDCAD",
    "USDCHF",
)

_HEADER_HINT_TOKENS: Set[str] = {
    "timestamp", "time", "datetime", "date_time", "gmt_time", "local_time",
    "date", "open", "high", "low", "close", "bid", "ask", "bidprice",
    "askprice", "bid_price", "ask_price", "close_time", "close_time_ms",
    "spread", "spread_pips", "tick_volume", "volume", "vol",
}

_WEEK_FILENAME_RE = re.compile(r"^week[_-]?(\d+)(?:[._-]|$)", re.IGNORECASE)
_DAYFIRST_DATE_RE = re.compile(r"^\d{2}\.\d{2}\.\d{4}(?:\s|$)")
_ISO_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass
class SymbolEraDataset:
    """Contiguous single-era M15 dataset for one FX symbol."""

    symbol: str
    era_name: str
    m15_bars: pd.DataFrame
    source_desc: str
    source_bars_count: int


def _clean_symbol(symbol: str) -> str:
    return str(symbol or "").split(".")[0].strip().upper()


def _resolve_pip_size(symbol: str, explicit_pip_size: Optional[float] = None) -> float:
    if explicit_pip_size is not None and float(explicit_pip_size) > 0.0:
        return float(explicit_pip_size)
    clean = _clean_symbol(symbol)
    if clean in PIP_SIZES:
        return float(PIP_SIZES[clean])
    return 0.01 if "JPY" in clean else 0.0001


def _load_default_symbols() -> List[str]:
    cfg_path = _PACKAGE_ROOT / "deployed_config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            syms = [_clean_symbol(s) for s in cfg.get("symbols", []) if _clean_symbol(s)]
            if syms:
                return syms
        except Exception:
            pass
    return list(DEFAULT_8_SYMBOLS)


def _get_mt5_converter():
    """Resolves `mt5_rates_to_causal_m15` from `engine.v5_live_engine` with safe fallback."""
    try:
        if __package__ and __package__.startswith("deployed_v5_backtest"):
            from deployed_v5_backtest.engine.v5_live_engine import mt5_rates_to_causal_m15
        else:
            from engine.v5_live_engine import mt5_rates_to_causal_m15
        return mt5_rates_to_causal_m15
    except ImportError:
        return _fallback_mt5_rates_to_causal_m15


def _fallback_mt5_rates_to_causal_m15(
    completed_rates: Any,
    pip_size: float,
    point: float = 0.0,
) -> pd.DataFrame:
    """Equivalent fallback matching `v5_live_engine.mt5_rates_to_causal_m15`."""
    if completed_rates is None or len(completed_rates) == 0:
        return pd.DataFrame()

    df = completed_rates.copy() if isinstance(completed_rates, pd.DataFrame) else pd.DataFrame(completed_rates)
    if df.empty:
        return pd.DataFrame()

    if "time" in df.columns:
        t_col = df["time"]
        if pd.api.types.is_numeric_dtype(t_col):
            t_open = pd.to_datetime(t_col.to_numpy(dtype=np.int64), unit="s")
        else:
            t_open = pd.to_datetime(t_col)
    elif isinstance(df.index, pd.DatetimeIndex):
        t_open = df.index
    else:
        raise ValueError("completed_rates must expose a 'time' column or DatetimeIndex")

    idx_open = pd.DatetimeIndex(t_open)
    if idx_open.tz is not None:
        idx_open = idx_open.tz_convert("UTC").tz_localize(None)
    close_idx = (idx_open + pd.Timedelta(minutes=15)).as_unit("ms")

    ps = float(pip_size)
    pt = float(point) if (point is not None and float(point) > 0.0) else (0.1 * ps)

    if "spread" in df.columns:
        spread_pts = np.nan_to_num(df["spread"].to_numpy(dtype=np.float64), nan=0.0)
        sp = np.maximum(spread_pts * pt / ps, 0.1)
    elif "spread_pips" in df.columns:
        sp = np.maximum(np.nan_to_num(df["spread_pips"].to_numpy(dtype=np.float64), nan=0.1), 0.1)
    else:
        sp = np.full(len(df), 0.1, dtype=np.float64)

    half_sp_px = 0.5 * sp * ps
    bid_o = df["open"].to_numpy(dtype=np.float64)
    bid_h = df["high"].to_numpy(dtype=np.float64)
    bid_l = df["low"].to_numpy(dtype=np.float64)
    bid_c = df["close"].to_numpy(dtype=np.float64)

    if "tick_volume" in df.columns:
        vol_raw = df["tick_volume"].to_numpy(dtype=np.float64)
    elif "vol" in df.columns:
        vol_raw = df["vol"].to_numpy(dtype=np.float64)
    elif "volume" in df.columns:
        vol_raw = df["volume"].to_numpy(dtype=np.float64)
    else:
        vol_raw = np.ones(len(df), dtype=np.float64)
    vol = np.where(np.isfinite(vol_raw) & (vol_raw > 0.0), vol_raw, 1.0)

    mid_o = bid_o + half_sp_px
    mid_h = bid_h + half_sp_px
    mid_l = bid_l + half_sp_px
    mid_c = bid_c + half_sp_px

    out = pd.DataFrame(
        {
            "open": mid_o,
            "high": mid_h,
            "low": mid_l,
            "close": mid_c,
            "spread_pips": sp,
            "vol": vol,
            "volume": vol,
            "tick_count": vol,
            "range_pips": (mid_h - mid_l) / ps,
            "body_pips": np.abs(mid_c - mid_o) / ps,
            "close_time_ms": close_idx.asi8.astype(np.int64),
        },
        index=close_idx,
    )
    out = out.sort_index()
    if not out.index.is_unique:
        out = out[~out.index.duplicated(keep="last")]
    return out


def parse_weeks_spec(weeks_str: Optional[str]) -> Optional[Set[int]]:
    """
    Parses week selection strings such as `"1-52"`, `"81-180"`, `"1,2,3"`, or `"81-100,105"`
    into a set of integer week numbers. Returns `None` when unset or `"all"`.
    """
    if weeks_str is None:
        return None
    cleaned = str(weeks_str).strip()
    if not cleaned or cleaned.lower() == "all":
        return None

    weeks: Set[int] = set()
    for raw_tok in cleaned.split(","):
        tok = raw_tok.strip()
        if not tok:
            continue
        if "-" in tok:
            parts = [p.strip() for p in tok.split("-")]
            if len(parts) != 2 or not parts[0] or not parts[1]:
                raise ValueError(f"Invalid week range token {tok!r} in {weeks_str!r}")
            try:
                start_w = int(parts[0])
                end_w = int(parts[1])
            except ValueError as exc:
                raise ValueError(f"Non-integer week range token {tok!r} in {weeks_str!r}") from exc
            if start_w < 0 or end_w < start_w:
                raise ValueError(f"Invalid week bounds {start_w}-{end_w} in {weeks_str!r}")
            weeks.update(range(start_w, end_w + 1))
        else:
            try:
                wk = int(tok)
            except ValueError as exc:
                raise ValueError(f"Non-integer week token {tok!r} in {weeks_str!r}") from exc
            if wk < 0:
                raise ValueError(f"Negative week number {wk} in {weeks_str!r}")
            weeks.add(wk)

    if not weeks:
        raise ValueError(f"No valid weeks parsed from {weeks_str!r}")
    return weeks


def _canonical_col_name(col: Any) -> str:
    s = str(col).strip().strip("<>").lower()
    s = re.sub(r"[\s\-]+", "_", s)
    return s


def _scale_numeric_epoch_to_ms(arr: np.ndarray) -> np.ndarray:
    """Converts numeric epoch timestamps in seconds (<1e11), ms, or ns (>1e15) to int64 ms."""
    raw = np.asarray(arr)
    if np.issubdtype(raw.dtype, np.integer):
        out = np.full(len(raw), -1, dtype=np.int64)
        valid_mask = raw >= 0
        v = raw[valid_mask].astype(np.int64)
        scaled = np.empty(v.shape, dtype=np.int64)
        sec_mask = v < 100_000_000_000
        ns_mask = v > 1_000_000_000_000_000
        ms_mask = ~(sec_mask | ns_mask)
        scaled[sec_mask] = v[sec_mask] * 1000
        scaled[ns_mask] = v[ns_mask] // 1_000_000
        scaled[ms_mask] = v[ms_mask]
        out[valid_mask] = scaled
        return out

    vals = np.asarray(raw, dtype=np.float64)
    out = np.full(len(vals), -1, dtype=np.int64)
    valid_mask = np.isfinite(vals) & (vals >= 0)
    if not np.any(valid_mask):
        return out

    v_valid = vals[valid_mask]
    scaled = np.empty(v_valid.shape, dtype=np.int64)
    sec_mask = v_valid < 1e11
    ns_mask = v_valid > 1e15
    ms_mask = ~(sec_mask | ns_mask)

    scaled[sec_mask] = np.rint(v_valid[sec_mask] * 1000.0).astype(np.int64)
    scaled[ns_mask] = np.rint(v_valid[ns_mask] / 1_000_000.0).astype(np.int64)
    scaled[ms_mask] = np.rint(v_valid[ms_mask]).astype(np.int64)
    out[valid_mask] = scaled
    return out


def _epoch_array_to_ms(values: Any) -> np.ndarray:
    """Normalizes DatetimeIndex, datetime64, ISO/Dukascopy strings, or numeric epochs to int64 UTC ms."""
    if isinstance(values, pd.DatetimeIndex):
        idx = values
        if idx.tz is not None:
            idx = idx.tz_convert("UTC").tz_localize(None)
        idx = idx.as_unit("ms")
        out = idx.asi8.astype(np.int64).copy()
        out[idx.isna()] = -1
        return out

    if isinstance(values, pd.Series):
        ser = values
    else:
        ser = pd.Series(values)

    if ser.empty:
        return np.empty(0, dtype=np.int64)

    if isinstance(ser.dtype, pd.DatetimeTZDtype) or pd.api.types.is_datetime64_any_dtype(ser.dtype):
        idx = pd.DatetimeIndex(ser)
        if idx.tz is not None:
            idx = idx.tz_convert("UTC").tz_localize(None)
        idx = idx.as_unit("ms")
        out = idx.asi8.astype(np.int64).copy()
        out[idx.isna()] = -1
        return out

    if pd.api.types.is_numeric_dtype(ser.dtype):
        return _scale_numeric_epoch_to_ms(ser.to_numpy())

    # String / object column: check if numeric epochs stored as strings first.
    non_null = ser.dropna()
    if non_null.empty:
        return np.full(len(ser), -1, dtype=np.int64)

    num_attempt = pd.to_numeric(non_null, errors="coerce")
    if not num_attempt.isna().any():
        full_num = pd.to_numeric(ser, errors="coerce").to_numpy(dtype=np.float64)
        return _scale_numeric_epoch_to_ms(full_num)

    sample = str(non_null.iloc[0]).strip()
    dayfirst = bool(_DAYFIRST_DATE_RE.match(sample))
    parsed = pd.to_datetime(ser, utc=True, format="mixed", dayfirst=dayfirst, errors="coerce")
    idx = pd.DatetimeIndex(parsed)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    idx = idx.as_unit("ms")
    out = idx.asi8.astype(np.int64).copy()
    out[idx.isna()] = -1
    return out


def _empty_m15_frame() -> pd.DataFrame:
    return pd.DataFrame(
        columns=list(REQUIRED_M15_COLUMNS),
        index=pd.DatetimeIndex([], dtype="datetime64[ms]"),
    )


def _finalize_m15_bars(df: pd.DataFrame, pip_size: float) -> pd.DataFrame:
    """
    Normalizes an M15 bar DataFrame into the canonical `SymbolEraDataset.m15_bars` schema:
    naive UTC `DatetimeIndex` (`datetime64[ms]`), ascending, unique, exact 11 columns.
    """
    if df is None or df.empty:
        return _empty_m15_frame()

    ps = float(pip_size)
    out = df.copy()

    if isinstance(out.index, pd.DatetimeIndex):
        idx = out.index
        if idx.tz is not None:
            idx = idx.tz_convert("UTC").tz_localize(None)
        idx = idx.as_unit("ms")
    elif "close_time_ms" in out.columns:
        ts_ms = _epoch_array_to_ms(out["close_time_ms"])
        idx = pd.to_datetime(ts_ms, unit="ms", errors="coerce").as_unit("ms")
    else:
        idx = pd.DatetimeIndex(pd.to_datetime(out.index, utc=True, errors="coerce"))
        if idx.tz is not None:
            idx = idx.tz_convert("UTC").tz_localize(None)
        idx = idx.as_unit("ms")

    out.index = idx
    out.index.name = None

    o = pd.to_numeric(out["open"], errors="coerce").to_numpy(dtype=np.float64)
    h = pd.to_numeric(out["high"], errors="coerce").to_numpy(dtype=np.float64)
    l = pd.to_numeric(out["low"], errors="coerce").to_numpy(dtype=np.float64)
    c = pd.to_numeric(out["close"], errors="coerce").to_numpy(dtype=np.float64)

    valid = (~out.index.isna()) & np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c)
    if not np.any(valid):
        return _empty_m15_frame()

    out = out.iloc[valid].copy()
    o = o[valid]
    h = h[valid]
    l = l[valid]
    c = c[valid]

    out["open"] = o
    out["high"] = h
    out["low"] = l
    out["close"] = c

    if "spread_pips" in out.columns:
        sp = pd.to_numeric(out["spread_pips"], errors="coerce").to_numpy(dtype=np.float64)
        sp = np.where(np.isfinite(sp) & (sp >= 0.0), sp, 0.1)
    else:
        sp = np.full(len(out), 0.1, dtype=np.float64)
    out["spread_pips"] = sp

    vol_col = next((col for col in ("vol", "volume", "tick_count", "tick_volume") if col in out.columns), None)
    if vol_col is not None:
        v_raw = pd.to_numeric(out[vol_col], errors="coerce").to_numpy(dtype=np.float64)
        v_clean = np.where(np.isfinite(v_raw) & (v_raw >= 0.0), v_raw, 0.0)
        if np.all(v_clean == np.floor(v_clean)):
            vol_vals: Any = v_clean.astype(np.int64)
        else:
            vol_vals = v_clean
    else:
        vol_vals = np.ones(len(out), dtype=np.int64)

    def _clean_vol_col(name: str, fallback: Any) -> Any:
        if name not in out.columns:
            return fallback
        raw_v = pd.to_numeric(out[name], errors="coerce").to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(raw_v) & (raw_v >= 0.0)):
            return fallback
        return raw_v.astype(np.int64) if np.all(raw_v == np.floor(raw_v)) else raw_v

    out["vol"] = _clean_vol_col("vol", vol_vals)
    out["volume"] = _clean_vol_col("volume", vol_vals)
    out["tick_count"] = _clean_vol_col("tick_count", vol_vals)

    if "range_pips" in out.columns:
        rp = pd.to_numeric(out["range_pips"], errors="coerce").to_numpy(dtype=np.float64)
        out["range_pips"] = np.where(np.isfinite(rp), rp, (h - l) / ps)
    else:
        out["range_pips"] = (h - l) / ps

    if "body_pips" in out.columns:
        bp = pd.to_numeric(out["body_pips"], errors="coerce").to_numpy(dtype=np.float64)
        out["body_pips"] = np.where(np.isfinite(bp), bp, np.abs(c - o) / ps)
    else:
        out["body_pips"] = np.abs(c - o) / ps

    out = out.sort_index(kind="mergesort")
    if not out.index.is_unique:
        out = out[~out.index.duplicated(keep="last")]

    out["close_time_ms"] = out.index.asi8.astype(np.int64)
    return out[list(REQUIRED_M15_COLUMNS)]


def _ticks_arrays_to_m15(
    ts_ms: np.ndarray,
    bid: np.ndarray,
    ask: np.ndarray,
    pip_size: float,
) -> pd.DataFrame:
    """Packs raw tick arrays into `TICK_DTYPE` and builds causal M15 bars."""
    ts_arr = np.asarray(ts_ms, dtype=np.int64)
    bid_arr = np.asarray(bid, dtype=np.float64)
    ask_arr = np.asarray(ask, dtype=np.float64)

    valid = (ts_arr >= 0) & np.isfinite(bid_arr) & np.isfinite(ask_arr) & (bid_arr > 0.0) & (ask_arr > 0.0)
    if not np.any(valid):
        return _empty_m15_frame()

    ts_arr = ts_arr[valid]
    bid_arr = bid_arr[valid]
    ask_arr = ask_arr[valid]

    if len(ts_arr) > 1 and np.any(ts_arr[1:] < ts_arr[:-1]):
        order = np.argsort(ts_arr, kind="mergesort")
        ts_arr = ts_arr[order]
        bid_arr = bid_arr[order]
        ask_arr = ask_arr[order]

    ticks = np.empty(len(ts_arr), dtype=TICK_DTYPE)
    ticks["timestamp"] = ts_arr
    ticks["bid"] = bid_arr
    ticks["ask"] = ask_arr

    bars = build_causal_time_bars(ticks, timeframe_min=15, pip_size=float(pip_size))
    return _finalize_m15_bars(bars, pip_size=float(pip_size))


def _infer_bar_interval_sec(ts_ms: np.ndarray) -> float:
    if len(ts_ms) < 2:
        return 900.0
    sorted_ts = np.sort(ts_ms)
    diffs = np.diff(sorted_ts)
    pos = diffs[diffs > 0]
    if pos.size == 0:
        return 900.0
    return float(np.median(pos)) / 1000.0


def _resolve_timestamp_column(
    df: pd.DataFrame,
    col_map: Dict[str, str],
    candidates: Sequence[str],
) -> Optional[np.ndarray]:
    if "date" in col_map and "time" in col_map:
        combined = df[col_map["date"]].astype(str).str.strip() + " " + df[col_map["time"]].astype(str).str.strip()
        return _epoch_array_to_ms(combined)
    for cand in candidates:
        if cand in col_map:
            return _epoch_array_to_ms(df[col_map[cand]])
    if "unnamed:_0" in col_map:
        return _epoch_array_to_ms(df[col_map["unnamed:_0"]])
    if isinstance(df.index, pd.DatetimeIndex):
        return _epoch_array_to_ms(df.index)
    return None


def _df_ohlc_to_m15(
    df: pd.DataFrame,
    col_map: Dict[str, str],
    pip_size: float,
    path_label: str,
) -> pd.DataFrame:
    """Normalizes pre-built OHLC bars (causal M15, MT5 Bid M15, Dukascopy Bid+Ask, or sub-M15 LTF)."""
    ps = float(pip_size)

    # Case 1: Pre-built causal bars carrying `close_time_ms` / `close_time` or close-named index.
    close_col = next((c for c in ("close_time_ms", "close_time", "closetime") if c in col_map), None)
    idx_is_close = (
        isinstance(df.index, pd.DatetimeIndex)
        and str(df.index.name or "").strip().lower() in ("close_time", "close_time_ms", "closetime")
    )
    has_bid_ask_ohlc = all(k in col_map for k in ("bid_open", "bid_high", "bid_low", "bid_close", "ask_open", "ask_high", "ask_low", "ask_close"))

    if has_bid_ask_ohlc:
        bo = pd.to_numeric(df[col_map["bid_open"]], errors="coerce").to_numpy(dtype=np.float64)
        bh = pd.to_numeric(df[col_map["bid_high"]], errors="coerce").to_numpy(dtype=np.float64)
        bl = pd.to_numeric(df[col_map["bid_low"]], errors="coerce").to_numpy(dtype=np.float64)
        bc = pd.to_numeric(df[col_map["bid_close"]], errors="coerce").to_numpy(dtype=np.float64)
        ao = pd.to_numeric(df[col_map["ask_open"]], errors="coerce").to_numpy(dtype=np.float64)
        ah = pd.to_numeric(df[col_map["ask_high"]], errors="coerce").to_numpy(dtype=np.float64)
        al = pd.to_numeric(df[col_map["ask_low"]], errors="coerce").to_numpy(dtype=np.float64)
        ac = pd.to_numeric(df[col_map["ask_close"]], errors="coerce").to_numpy(dtype=np.float64)
        mid_o = 0.5 * (bo + ao)
        mid_h = 0.5 * (bh + ah)
        mid_l = 0.5 * (bl + al)
        mid_c = 0.5 * (bc + ac)
        sp = np.maximum((ac - bc) / ps, 0.0)
    else:
        mid_o = pd.to_numeric(df[col_map["open"]], errors="coerce").to_numpy(dtype=np.float64)
        mid_h = pd.to_numeric(df[col_map["high"]], errors="coerce").to_numpy(dtype=np.float64)
        mid_l = pd.to_numeric(df[col_map["low"]], errors="coerce").to_numpy(dtype=np.float64)
        mid_c = pd.to_numeric(df[col_map["close"]], errors="coerce").to_numpy(dtype=np.float64)
        sp = None

    vol_col = next((c for c in ("vol", "volume", "tick_volume", "tick_count", "real_volume") if c in col_map), None)
    vol_arr = (
        pd.to_numeric(df[col_map[vol_col]], errors="coerce").to_numpy(dtype=np.float64)
        if vol_col is not None
        else np.ones(len(df), dtype=np.float64)
    )
    vol_arr = np.where(np.isfinite(vol_arr) & (vol_arr > 0.0), vol_arr, 1.0)

    if close_col is not None or idx_is_close:
        ts_ms = _epoch_array_to_ms(df[col_map[close_col]]) if close_col is not None else _epoch_array_to_ms(df.index)
        if np.all(ts_ms < 0) and isinstance(df.index, pd.DatetimeIndex):
            ts_ms = _epoch_array_to_ms(df.index)
        valid = ts_ms >= 0
        if not np.any(valid):
            return _empty_m15_frame()
        ts_ms = ts_ms[valid]
        dt_sec = _infer_bar_interval_sec(ts_ms)
        if dt_sec > 960.0 and len(ts_ms) >= 2:
            raise ValueError(
                f"Unsupported OHLC timeframe (~{dt_sec / 60.0:.1f}m) in {path_label}; "
                "expected raw ticks or <=15m bars (M1/M5/M15)."
            )

        if sp is None:
            if "spread_pips" in col_map:
                sp_arr = np.maximum(
                    np.nan_to_num(
                        pd.to_numeric(df[col_map["spread_pips"]], errors="coerce").to_numpy(dtype=np.float64)[valid],
                        nan=0.1,
                    ),
                    0.0,
                )
            elif "spread" in col_map:
                sp_pts = np.nan_to_num(
                    pd.to_numeric(df[col_map["spread"]], errors="coerce").to_numpy(dtype=np.float64)[valid],
                    nan=1.0,
                )
                sp_arr = np.maximum(sp_pts * 0.1, 0.1)
            else:
                sp_arr = np.full(len(ts_ms), 0.1, dtype=np.float64)
        else:
            sp_arr = sp[valid]

        close_idx = pd.to_datetime(ts_ms, unit="ms").as_unit("ms")
        base_df = pd.DataFrame(
            {
                "open": mid_o[valid],
                "high": mid_h[valid],
                "low": mid_l[valid],
                "close": mid_c[valid],
                "spread_pips": sp_arr,
                "vol": vol_arr[valid],
            },
            index=close_idx,
        )
        for passthrough in ("volume", "tick_count", "range_pips", "body_pips"):
            if passthrough in col_map:
                base_df[passthrough] = pd.to_numeric(df[col_map[passthrough]], errors="coerce").to_numpy()[valid]

        base_df = base_df.sort_index(kind="mergesort")
        if not base_df.index.is_unique:
            base_df = base_df[~base_df.index.duplicated(keep="last")]

        if len(base_df) >= 2 and dt_sec < 890.0:
            m15_df = resample_causal_bars(base_df, timeframe_min=15, pip_size=ps)
            return _finalize_m15_bars(m15_df, pip_size=ps)
        return _finalize_m15_bars(base_df, pip_size=ps)

    # Case 2: Open-time (or generic time-indexed) OHLC bars.
    ts_open_ms = _resolve_timestamp_column(
        df,
        col_map,
        ("open_time", "open_time_ms", "time", "timestamp", "datetime", "date_time", "gmt_time", "local_time"),
    )
    if ts_open_ms is None:
        raise ValueError(f"OHLC file {path_label} has no recognizable time/timestamp column or DatetimeIndex.")

    valid = ts_open_ms >= 0
    if not np.any(valid):
        return _empty_m15_frame()

    ts_open_ms = ts_open_ms[valid]
    order = np.argsort(ts_open_ms, kind="mergesort")
    ts_open_ms = ts_open_ms[order]
    dt_sec = _infer_bar_interval_sec(ts_open_ms)

    if len(ts_open_ms) >= 2 and dt_sec > 960.0:
        raise ValueError(
            f"Unsupported OHLC timeframe (~{dt_sec / 60.0:.1f}m) in {path_label}; "
            "expected raw ticks or <=15m bars (M1/M5/M15)."
        )

    is_mt5_bid = (
        ("spread" in col_map and "spread_pips" not in col_map)
        or (("tick_volume" in col_map or "real_volume" in col_map) and "spread_pips" not in col_map)
    )

    if len(ts_open_ms) >= 2 and dt_sec < 890.0:
        ltf_min = max(1, int(round(dt_sec / 60.0)))
        if 15 % ltf_min != 0:
            for cand_min in (1, 3, 5):
                if abs(dt_sec - cand_min * 60.0) <= 5.0:
                    ltf_min = cand_min
                    break
            else:
                raise ValueError(
                    f"Sub-M15 timeframe ~{ltf_min}m in {path_label} cannot be resampled cleanly to M15."
                )

        o_v = mid_o[valid][order]
        h_v = mid_h[valid][order]
        l_v = mid_l[valid][order]
        c_v = mid_c[valid][order]
        v_v = vol_arr[valid][order]

        if sp is not None:
            sp_v = sp[valid][order]
        elif "spread" in col_map:
            sp_pts = np.nan_to_num(
                pd.to_numeric(df[col_map["spread"]], errors="coerce").to_numpy(dtype=np.float64)[valid][order],
                nan=0.0,
            )
            sp_v = np.maximum(sp_pts * 0.1, 0.1)
            half_sp_px = 0.5 * sp_v * ps
            o_v = o_v + half_sp_px
            h_v = h_v + half_sp_px
            l_v = l_v + half_sp_px
            c_v = c_v + half_sp_px
        elif "spread_pips" in col_map:
            sp_v = np.maximum(
                np.nan_to_num(
                    pd.to_numeric(df[col_map["spread_pips"]], errors="coerce").to_numpy(dtype=np.float64)[valid][order],
                    nan=0.1,
                ),
                0.1,
            )
        else:
            sp_v = np.full(len(ts_open_ms), 0.1, dtype=np.float64)

        close_idx = (pd.to_datetime(ts_open_ms, unit="ms") + pd.Timedelta(minutes=ltf_min)).as_unit("ms")
        ltf_df = pd.DataFrame(
            {"open": o_v, "high": h_v, "low": l_v, "close": c_v, "spread_pips": sp_v, "vol": v_v},
            index=close_idx,
        )
        if not ltf_df.index.is_unique:
            ltf_df = ltf_df[~ltf_df.index.duplicated(keep="last")]
        m15_df = resample_causal_bars(ltf_df, timeframe_min=15, pip_size=ps)
        return _finalize_m15_bars(m15_df, pip_size=ps)

    # M15 open-time bars
    if not has_bid_ask_ohlc and is_mt5_bid:
        rates_payload: Dict[str, Any] = {
            "time": (ts_open_ms // 1000).astype(np.int64),
            "open": mid_o[valid][order],
            "high": mid_h[valid][order],
            "low": mid_l[valid][order],
            "close": mid_c[valid][order],
            "tick_volume": vol_arr[valid][order],
        }
        if "spread" in col_map:
            rates_payload["spread"] = pd.to_numeric(df[col_map["spread"]], errors="coerce").to_numpy(dtype=np.float64)[valid][order]
        elif "spread_pips" in col_map:
            rates_payload["spread_pips"] = pd.to_numeric(df[col_map["spread_pips"]], errors="coerce").to_numpy(dtype=np.float64)[valid][order]

        converter = _get_mt5_converter()
        m15_df = converter(pd.DataFrame(rates_payload), pip_size=ps)
        return _finalize_m15_bars(m15_df, pip_size=ps)

    sp_v = (
        sp[valid][order]
        if sp is not None
        else (
            np.maximum(
                np.nan_to_num(
                    pd.to_numeric(df[col_map["spread_pips"]], errors="coerce").to_numpy(dtype=np.float64)[valid][order],
                    nan=0.1,
                ),
                0.0,
            )
            if "spread_pips" in col_map
            else np.full(len(ts_open_ms), 0.1, dtype=np.float64)
        )
    )
    close_idx = (pd.to_datetime(ts_open_ms, unit="ms") + pd.Timedelta(minutes=15)).as_unit("ms")
    out_df = pd.DataFrame(
        {
            "open": mid_o[valid][order],
            "high": mid_h[valid][order],
            "low": mid_l[valid][order],
            "close": mid_c[valid][order],
            "spread_pips": sp_v,
            "vol": vol_arr[valid][order],
        },
        index=close_idx,
    )
    return _finalize_m15_bars(out_df, pip_size=ps)


def _is_2d_ohlc_matrix(arr: np.ndarray) -> bool:
    """Distinguishes 2D `[ts, O, H, L, C, ...]` bar matrices from `[ts, ask, bid, ...]` tick matrices."""
    if arr.ndim != 2 or arr.shape[1] < 5 or arr.shape[0] == 0:
        return False
    col1 = arr[:, 1].astype(np.float64)
    col2 = arr[:, 2].astype(np.float64)
    col3 = arr[:, 3].astype(np.float64)
    col4 = arr[:, 4].astype(np.float64)
    valid = np.isfinite(col1) & np.isfinite(col2) & np.isfinite(col3) & np.isfinite(col4) & (col3 > 0) & (col2 > 0)
    if not np.any(valid):
        return False
    ohlc_ok = (col2[valid] >= col1[valid]) & (col2[valid] >= col4[valid]) & (col3[valid] <= col1[valid]) & (col3[valid] <= col4[valid])
    price_ratio_ok = float(np.median(col3[valid] / np.maximum(col2[valid], 1e-12))) > 0.5
    if float(np.mean(ohlc_ok)) < 0.98 or not price_ratio_ok:
        return False
    ts_ms = _scale_numeric_epoch_to_ms(arr[:, 0])
    return _infer_bar_interval_sec(ts_ms) >= 59.0


def _ndarray_2d_to_m15(arr: np.ndarray, pip_size: float, path_label: str) -> pd.DataFrame:
    if arr.ndim != 2 or arr.shape[1] < 3:
        raise ValueError(f"2D array in {path_label} must have shape (N, >=3), got {arr.shape}")
    if arr.shape[0] == 0:
        return _empty_m15_frame()

    if _is_2d_ohlc_matrix(arr):
        data: Dict[str, Any] = {
            "time": arr[:, 0],
            "open": arr[:, 1],
            "high": arr[:, 2],
            "low": arr[:, 3],
            "close": arr[:, 4],
        }
        if arr.shape[1] >= 6:
            data["vol"] = arr[:, 5]
        if arr.shape[1] >= 7:
            data["spread"] = arr[:, 6]
        df = pd.DataFrame(data)
        col_map = {k: k for k in df.columns}
        return _df_ohlc_to_m15(df, col_map, pip_size=pip_size, path_label=path_label)

    if arr.shape[1] > 5:
        raise ValueError(
            f"Unrecognized 2D array shape {arr.shape} in {path_label}: "
            "expected [timestamp, bid, ask(, ...)] ticks or [timestamp, open, high, low, close(, vol, spread)] OHLC."
        )

    ts_ms = _scale_numeric_epoch_to_ms(arr[:, 0])
    c1 = arr[:, 1].astype(np.float64)
    c2 = arr[:, 2].astype(np.float64)
    valid = np.isfinite(c1) & np.isfinite(c2) & (c1 > 0.0) & (c2 > 0.0)
    if not np.any(valid):
        return _empty_m15_frame()
    # Dukascopy ordering puts ask before bid when median(c2 - c1) < 0.
    if float(np.nanmedian(c2[valid] - c1[valid])) >= 0.0:
        bid, ask = c1, c2
    else:
        ask, bid = c1, c2
    return _ticks_arrays_to_m15(ts_ms, bid, ask, pip_size=pip_size)


def _read_csv_flexible(path: Path) -> Union[pd.DataFrame, np.ndarray]:
    with open(path, "r", encoding="utf-8-sig", errors="replace") as fh:
        first_line = fh.readline().strip()
    if not first_line:
        return pd.DataFrame()

    if "\t" in first_line:
        sep = "\t"
    elif ";" in first_line and "," not in first_line:
        sep = ";"
    else:
        sep = ","

    tokens = [t.strip().strip('"').strip("'") for t in first_line.split(sep)]
    canon_tokens = {_canonical_col_name(t) for t in tokens if t}
    has_header = bool(canon_tokens & _HEADER_HINT_TOKENS)

    if has_header:
        return pd.read_csv(path, sep=sep)

    # Headerless CSV (e.g., Dukascopy [ts, ask, bid, ...] or MT5 headerless OHLC)
    df_raw = pd.read_csv(path, sep=sep, header=None)
    if df_raw.empty:
        return df_raw
    ncols = df_raw.shape[1]
    if ncols >= 3 and all(pd.api.types.is_numeric_dtype(df_raw.iloc[:, i]) for i in range(min(ncols, 5))):
        return df_raw.to_numpy(dtype=np.float64)
    if ncols in (3, 4, 5):
        ts_ms = _epoch_array_to_ms(df_raw.iloc[:, 0])
        num_cols = [pd.to_numeric(df_raw.iloc[:, i], errors="coerce").to_numpy(dtype=np.float64) for i in range(1, ncols)]
        return np.column_stack([ts_ms] + num_cols)
    if ncols >= 6:
        # Attempt [date, time, O, H, L, C, ...] MT5 headerless format
        df_raw.columns = [f"col_{i}" for i in range(ncols)]
        if not pd.api.types.is_numeric_dtype(df_raw["col_0"]) and not pd.api.types.is_numeric_dtype(df_raw["col_1"]):
            renamed = {"col_0": "date", "col_1": "time", "col_2": "open", "col_3": "high", "col_4": "low", "col_5": "close"}
            if ncols >= 7:
                renamed["col_6"] = "tick_volume"
            if ncols >= 8:
                renamed["col_7"] = "vol"
            if ncols >= 9:
                renamed["col_8"] = "spread"
            return df_raw.rename(columns=renamed)
        renamed = {"col_0": "time", "col_1": "open", "col_2": "high", "col_3": "low", "col_4": "close"}
        if ncols >= 6:
            renamed["col_5"] = "vol"
        if ncols >= 7:
            renamed["col_6"] = "spread"
        return df_raw.rename(columns=renamed)
    raise ValueError(f"Unsupported headerless CSV column count ({ncols}) in {path}")


def _dataframe_to_m15(df: pd.DataFrame, pip_size: float, path_label: str) -> pd.DataFrame:
    if df is None or df.empty:
        return _empty_m15_frame()

    col_map: Dict[str, str] = {}
    for col in df.columns:
        canon = _canonical_col_name(col)
        if canon and canon not in col_map:
            col_map[canon] = col

    has_ohlc = all(k in col_map for k in ("open", "high", "low", "close")) or all(
        k in col_map for k in ("bid_open", "bid_high", "bid_low", "bid_close", "ask_open", "ask_high", "ask_low", "ask_close")
    )
    if has_ohlc:
        return _df_ohlc_to_m15(df, col_map, pip_size=pip_size, path_label=path_label)

    bid_key = next((k for k in ("bid", "bidprice", "bid_price", "bid_close") if k in col_map), None)
    ask_key = next((k for k in ("ask", "askprice", "ask_price", "ask_close") if k in col_map), None)
    if bid_key is not None and ask_key is not None:
        ts_ms = _resolve_timestamp_column(
            df,
            col_map,
            ("timestamp", "time", "datetime", "date_time", "gmt_time", "local_time", "ts", "epoch_ms", "epoch"),
        )
        if ts_ms is None:
            raise ValueError(f"Tick table {path_label} has bid/ask columns but no recognizable timestamp column.")
        bid = pd.to_numeric(df[col_map[bid_key]], errors="coerce").to_numpy(dtype=np.float64)
        ask = pd.to_numeric(df[col_map[ask_key]], errors="coerce").to_numpy(dtype=np.float64)
        return _ticks_arrays_to_m15(ts_ms, bid, ask, pip_size=pip_size)

    raise ValueError(
        f"Unrecognized schema in {path_label} (columns={list(df.columns)}). "
        "Supported schemas: raw ticks [timestamp, bid, ask] or OHLC bars [time/close_time_ms, open, high, low, close]."
    )


def _load_parquet_to_m15(file_path: Path, pip_size: float) -> pd.DataFrame:
    """Loads delta-compressed tick parquets (`dt`, `b`, `sp` + `ts0`/`scale` metadata) or standard parquet tables."""
    try:
        import pyarrow.parquet as pq
    except ImportError:
        df = pd.read_parquet(file_path)
        return _dataframe_to_m15(df, pip_size=pip_size, path_label=str(file_path))

    table = pq.read_table(str(file_path))
    col_names = set(table.column_names)
    if {"dt", "b", "sp"}.issubset(col_names):
        if len(table) == 0:
            return _empty_m15_frame()

        meta = table.schema.metadata or {}
        if b"ts0" not in meta or b"scale" not in meta:
            missing = [k.decode("ascii") for k in (b"ts0", b"scale") if k not in meta]
            raise ValueError(
                f"Delta-compressed tick parquet {file_path} is missing required schema metadata: {missing}"
            )
        try:
            ts0 = int(meta[b"ts0"].decode("ascii"))
            scale = float(meta[b"scale"].decode("ascii"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ValueError(
                f"Invalid metadata in delta-compressed tick parquet {file_path}: "
                f"ts0={meta[b'ts0']!r}, scale={meta[b'scale']!r}"
            ) from exc
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError(
                f"Invalid scale={scale!r} in delta-compressed tick parquet {file_path}; expected positive finite value."
            )

        dt_arr = table["dt"].to_numpy().astype(np.int64)
        ts_ms = ts0 + np.cumsum(dt_arr)
        b_i = table["b"].to_numpy().astype(np.int64)
        sp_i = table["sp"].to_numpy().astype(np.int64)
        bid = b_i.astype(np.float64) / scale
        ask = (b_i + sp_i).astype(np.float64) / scale
        return _ticks_arrays_to_m15(ts_ms, bid, ask, pip_size=pip_size)

    df = table.to_pandas()
    return _dataframe_to_m15(df, pip_size=pip_size, path_label=str(file_path))


def load_m15_bars_from_file(path: Union[str, Path], symbol: str, pip_size: float) -> pd.DataFrame:
    """
    Loads a `.parquet`, `.npy`, or `.csv` market data file containing either raw ticks or
    pre-built OHLC bars (M1/M5/M15) and returns a strictly causal naive-UTC M15 DataFrame
    indexed by `datetime64[ms]` bar-close timestamps.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Market data file not found: {file_path}")

    ps = _resolve_pip_size(symbol, pip_size)
    ext = file_path.suffix.lower()

    if ext == ".npy":
        arr = np.load(file_path, allow_pickle=False)
        if arr.dtype.names is not None:
            names = list(arr.dtype.names)
            canon_names = {_canonical_col_name(n): n for n in names}
            has_ohlc = all(k in canon_names for k in ("open", "high", "low", "close"))
            bid_key = next((k for k in ("bid", "bidprice", "bid_price") if k in canon_names), None)
            ask_key = next((k for k in ("ask", "askprice", "ask_price") if k in canon_names), None)
            ts_key = next(
                (k for k in ("timestamp", "time", "datetime", "ts", "epoch_ms", "epoch") if k in canon_names),
                None,
            )
            if not has_ohlc and bid_key and ask_key and ts_key:
                ts_ms = _epoch_array_to_ms(arr[canon_names[ts_key]])
                return _ticks_arrays_to_m15(
                    ts_ms,
                    arr[canon_names[bid_key]],
                    arr[canon_names[ask_key]],
                    pip_size=ps,
                )
            return _dataframe_to_m15(pd.DataFrame.from_records(arr), pip_size=ps, path_label=str(file_path))
        return _ndarray_2d_to_m15(arr, pip_size=ps, path_label=str(file_path))

    if ext == ".parquet":
        return _load_parquet_to_m15(file_path, pip_size=ps)

    if ext == ".csv":
        loaded = _read_csv_flexible(file_path)
        if isinstance(loaded, np.ndarray):
            return _ndarray_2d_to_m15(loaded, pip_size=ps, path_label=str(file_path))
        return _dataframe_to_m15(loaded, pip_size=ps, path_label=str(file_path))

    raise ValueError(
        f"Unsupported market data file extension {ext!r} for {file_path}. "
        f"Supported formats: {', '.join(SUPPORTED_EXTENSIONS)}"
    )


def _extract_week_number(path: Path) -> Optional[int]:
    m = _WEEK_FILENAME_RE.match(path.stem)
    return int(m.group(1)) if m else None


def _sort_data_files(paths: Iterable[Path]) -> List[Path]:
    def _key(p: Path) -> Tuple[int, int, str]:
        wk = _extract_week_number(p)
        if wk is not None:
            return (0, wk, p.name.lower())
        return (1, 0, p.name.lower())

    return sorted(paths, key=_key)


def _era_matches(era_label: str, era_filter: str) -> bool:
    filt = (era_filter or "all").strip().lower()
    if filt in ("", "all"):
        return True
    label_low = era_label.strip().lower()
    label_stripped = label_low[4:] if label_low.startswith("era_") else label_low
    wanted = {tok.strip().lower() for tok in filt.split(",") if tok.strip()}
    for w in wanted:
        w_stripped = w[4:] if w.startswith("era_") else w
        if w == label_low or w_stripped == label_stripped:
            return True
    return False


def _find_child_dir_ci(parent: Path, target_upper: str) -> Optional[Path]:
    exact = parent / target_upper
    if exact.is_dir():
        return exact
    if not parent.is_dir():
        return None
    for child in sorted(parent.iterdir(), key=lambda p: p.name.lower()):
        if child.is_dir() and _clean_symbol(child.name) == target_upper:
            return child
    return None


def _discover_symbol_sources_in_dir(
    base_dir: Path,
    symbol: str,
    era_filter: str,
    week_set: Optional[Set[int]],
) -> List[Tuple[str, List[Path]]]:
    """
    Discovers Pattern A (`era_*` subdirectories) or Pattern B (flat symbol files/dir)
    for `symbol` under `base_dir`, keeping discontinuous eras strictly separated.
    """
    era_dirs: List[Path] = []
    seen_resolved: Set[Path] = set()

    # Pattern A1: <data_dir>/<SYM>/era_*
    sym_dir = _find_child_dir_ci(base_dir, symbol)
    if sym_dir is not None:
        for child in sorted(sym_dir.iterdir(), key=lambda p: p.name.lower()):
            if child.is_dir() and child.name.lower().startswith("era_"):
                r = child.resolve()
                if r not in seen_resolved:
                    seen_resolved.add(r)
                    era_dirs.append(child)

    # Pattern A2: <data_dir>/era_*/<SYM>
    for child in sorted(base_dir.iterdir(), key=lambda p: p.name.lower()):
        if child.is_dir() and child.name.lower().startswith("era_"):
            sub_sym = _find_child_dir_ci(child, symbol)
            if sub_sym is not None:
                r = sub_sym.resolve()
                if r not in seen_resolved:
                    seen_resolved.add(r)
                    era_dirs.append(sub_sym)

    if era_dirs:
        groups: List[Tuple[str, List[Path]]] = []
        for ed in era_dirs:
            era_label = ed.name if ed.name.lower().startswith("era_") else ed.parent.name
            if not _era_matches(era_label, era_filter):
                continue
            files = [p for p in ed.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS]
            if week_set is not None:
                files = [p for p in files if (_extract_week_number(p) in week_set)]
            files = _sort_data_files(files)
            if files:
                groups.append((era_label, files))
        return groups

    # Pattern B: Flat files <data_dir>/<SYM>.{parquet,npy,csv} or <data_dir>/<SYM>/*.{parquet,npy,csv}
    if not _era_matches("custom", era_filter):
        return []

    flat_files: List[Path] = []
    for prefix in (symbol, f"{symbol}_m15_live", f"{symbol}_m15"):
        for ext in SUPPORTED_EXTENSIONS:
            cand = base_dir / f"{prefix}{ext}"
            if cand.is_file():
                flat_files.append(cand)
                break
        if flat_files:
            break

    if not flat_files:
        for item in sorted(base_dir.iterdir(), key=lambda p: p.name.lower()):
            if item.is_file() and item.suffix.lower() in SUPPORTED_EXTENSIONS and _clean_symbol(item.stem) == symbol:
                flat_files.append(item)
                break

    if not flat_files and sym_dir is not None:
        sub_files = [p for p in sym_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS]
        if week_set is not None:
            sub_files = [p for p in sub_files if (_extract_week_number(p) in week_set)]
        flat_files = _sort_data_files(sub_files)

    if flat_files:
        return [("custom", flat_files)]
    return []


def _apply_date_filters(
    df: pd.DataFrame,
    start_date: Optional[str],
    end_date: Optional[str],
) -> pd.DataFrame:
    if df.empty:
        return df
    out = df
    if start_date:
        s_ts = pd.Timestamp(start_date)
        if s_ts.tzinfo is not None:
            s_ts = s_ts.tz_convert("UTC").tz_localize(None)
        out = out[out.index >= s_ts.as_unit("ms")]
    if end_date and not out.empty:
        end_str = str(end_date).strip()
        e_ts = pd.Timestamp(end_str)
        if e_ts.tzinfo is not None:
            e_ts = e_ts.tz_convert("UTC").tz_localize(None)
        if _ISO_DATE_ONLY_RE.match(end_str):
            out = out[out.index < (e_ts + pd.Timedelta(days=1)).as_unit("ms")]
        else:
            out = out[out.index <= e_ts.as_unit("ms")]
    return out


def _maybe_save_cache(df: pd.DataFrame, save_cache_dir: Optional[str], filename: str) -> None:
    if not save_cache_dir or df.empty:
        return
    cache_dir = Path(save_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_dir / f"{filename}.tmp"
    final_path = cache_dir / filename
    df.to_parquet(tmp_path)
    tmp_path.replace(final_path)


def _format_supported_paths_hint(base_dir: Path) -> str:
    return (
        f"Searched directory: {base_dir}\n"
        "Supported layouts:\n"
        "  Pattern A (era-isolated): <data_dir>/<SYM>/era_2015_2019/week_*.{parquet,npy,csv}\n"
        "                            <data_dir>/<SYM>/era_2021_2026/week_*.{parquet,npy,csv}\n"
        "                            (or <data_dir>/era_*/<SYM>/week_*.{parquet,npy,csv})\n"
        "  Pattern B (flat files)  : <data_dir>/<SYM>.{parquet,npy,csv}\n"
        "                            <data_dir>/<SYM>/*.{parquet,npy,csv}\n"
        "Supported schemas: raw ticks ([timestamp, bid, ask]) or OHLC bars ([time/close_time_ms, open, high, low, close])."
    )


def _load_from_files(
    symbols: List[str],
    data_dir: Optional[str],
    era: str,
    weeks: Optional[str],
    start_date: Optional[str],
    end_date: Optional[str],
    save_cache_dir: Optional[str],
) -> Dict[str, List[SymbolEraDataset]]:
    base_dir = Path(data_dir).expanduser().resolve() if data_dir else (_PACKAGE_ROOT / "data").resolve()
    if not base_dir.is_dir():
        raise FileNotFoundError(
            f"Authentic market data directory does not exist: {base_dir}\n"
            + _format_supported_paths_hint(base_dir)
        )

    week_set = parse_weeks_spec(weeks)
    results: Dict[str, List[SymbolEraDataset]] = {}

    for sym in symbols:
        ps = _resolve_pip_size(sym)
        era_groups = _discover_symbol_sources_in_dir(base_dir, sym, era_filter=era, week_set=week_set)
        if not era_groups:
            raise FileNotFoundError(
                f"No authentic market data found for symbol {sym} (era={era!r}, weeks={weeks!r}).\n"
                + _format_supported_paths_hint(base_dir)
            )

        sym_datasets: List[SymbolEraDataset] = []
        for era_label, file_list in era_groups:
            frames: List[pd.DataFrame] = []
            for fp in file_list:
                part = load_m15_bars_from_file(fp, sym, ps)
                if not part.empty:
                    frames.append(part)
            if not frames:
                continue

            combined = frames[0] if len(frames) == 1 else _finalize_m15_bars(pd.concat(frames), pip_size=ps)
            filtered = _apply_date_filters(combined, start_date=start_date, end_date=end_date)
            if filtered.empty:
                continue

            _maybe_save_cache(filtered, save_cache_dir, f"{sym}_{era_label}_m15.parquet")
            desc = (
                f"file:{file_list[0]}"
                if len(file_list) == 1
                else f"files:{file_list[0].parent} ({len(file_list)} files)"
            )
            sym_datasets.append(
                SymbolEraDataset(
                    symbol=sym,
                    era_name=era_label,
                    m15_bars=filtered,
                    source_desc=desc,
                    source_bars_count=len(filtered),
                )
            )

        if not sym_datasets:
            raise RuntimeError(
                f"Market data files were found for {sym} under {base_dir}, but 0 M15 bars remained "
                f"after applying era={era!r}, weeks={weeks!r}, start_date={start_date!r}, end_date={end_date!r}."
            )
        results[sym] = sym_datasets

    return results


def _http_get_json(url: str, headers: Dict[str, str], timeout: float = 20.0) -> Dict[str, Any]:
    """Fetches JSON honoring env proxies first and retrying direct (`ProxyHandler({})`) if proxy fails."""
    req = urllib.request.Request(url, headers=headers, method="GET")
    parsed_host = (urllib.parse.urlparse(url).hostname or "").lower()
    active_proxies = urllib.request.getproxies()

    if active_proxies and parsed_host not in ("127.0.0.1", "localhost", "::1"):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            # Retry bypassing proxy in case bridge host requires NO_PROXY direct routing.
            pass
    elif not active_proxies:
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError:
            raise
        except Exception as first_exc:
            if _requests is not None:
                try:
                    r = _requests.get(url, headers=headers, timeout=timeout)
                    r.raise_for_status()
                    return r.json()
                except Exception as req_exc:
                    raise RuntimeError(f"Bridge HTTP request failed for {url}: {req_exc}") from req_exc
            raise RuntimeError(f"Bridge HTTP request failed for {url}: {first_exc}") from first_exc

    direct_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with direct_opener.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError:
        raise
    except Exception as direct_exc:
        if _requests is not None:
            try:
                r = _requests.get(
                    url,
                    headers=headers,
                    timeout=timeout,
                    proxies={"http": None, "https": None},
                )
                r.raise_for_status()
                return r.json()
            except Exception as req_exc:
                raise RuntimeError(f"Bridge HTTP request failed for {url}: {req_exc}") from req_exc
        raise RuntimeError(f"Bridge HTTP request failed for {url}: {direct_exc}") from direct_exc


def _fetch_azure_bridge_rates(
    bridge_url: str,
    symbol: str,
    count: int,
) -> Tuple[str, List[Dict[str, Any]]]:
    base_url = bridge_url.rstrip("/")
    api_key = os.environ.get("BRIDGE_API_KEY", "h1-azure-bridge-secret-key-2026")
    headers = {
        "X-Bridge-Key": api_key,
        "Accept": "application/json",
        "User-Agent": "deployed-v5-backtest/1.0",
    }

    errors: List[str] = []
    for broker_sym in (f"{symbol}.0", symbol):
        q_sym = urllib.parse.quote(broker_sym, safe="")
        url = f"{base_url}/bridge/v1/market/rates?symbol={q_sym}&tf=M15&count={count}"
        try:
            payload = _http_get_json(url, headers=headers, timeout=20.0)
            rates = payload.get("rates") if isinstance(payload, dict) else None
            if isinstance(rates, list) and len(rates) >= 2:
                return broker_sym, rates
            errors.append(f"{broker_sym}: returned {0 if not rates else len(rates)} bars")
        except Exception as exc:
            errors.append(f"{broker_sym}: {exc}")

    raise RuntimeError(
        f"Failed to fetch authentic MT5 M15 rates for {symbol} from Azure bridge {base_url}. "
        f"Attempts: {'; '.join(errors)}"
    )


def _load_from_azure_bridge(
    symbols: List[str],
    bridge_url: str,
    bars: int,
    era: str,
    start_date: Optional[str],
    end_date: Optional[str],
    save_cache_dir: Optional[str],
) -> Dict[str, List[SymbolEraDataset]]:
    if not _era_matches("live_bridge_m15", era):
        raise ValueError(f"Era filter {era!r} excludes 'live_bridge_m15' for source='azure-bridge'.")

    count = min(500, max(30, int(bars)))
    converter = _get_mt5_converter()
    results: Dict[str, List[SymbolEraDataset]] = {}

    for sym in symbols:
        ps = _resolve_pip_size(sym)
        broker_sym, rates = _fetch_azure_bridge_rates(bridge_url, sym, count)
        df_rates = pd.DataFrame(rates)
        if "time" in df_rates.columns:
            t_ms = _epoch_array_to_ms(df_rates["time"])
            df_rates = df_rates.iloc[np.argsort(t_ms, kind="mergesort")].reset_index(drop=True)
        # Always drop the forming last M15 bar to preserve strict causality.
        closed_df = df_rates.iloc[:-1].copy()
        if "time" in closed_df.columns and pd.api.types.is_numeric_dtype(closed_df["time"]):
            closed_df["time"] = (_epoch_array_to_ms(closed_df["time"]) // 1000).astype(np.int64)

        m15_bars = _finalize_m15_bars(converter(closed_df, pip_size=ps), pip_size=ps)
        m15_bars = _apply_date_filters(m15_bars, start_date=start_date, end_date=end_date)
        if m15_bars.empty:
            raise RuntimeError(
                f"Azure bridge returned rates for {broker_sym}, but 0 closed bars remained after date filtering."
            )

        _maybe_save_cache(m15_bars, save_cache_dir, f"{sym}_m15_live.parquet")
        results[sym] = [
            SymbolEraDataset(
                symbol=sym,
                era_name="live_bridge_m15",
                m15_bars=m15_bars,
                source_desc=f"azure-bridge:{broker_sym}@{bridge_url.rstrip('/')}",
                source_bars_count=len(m15_bars),
            )
        ]

    return results


def _resolve_local_mt5_symbol(mt5_mod: Any, base_sym: str, available_names: List[str]) -> str:
    for cand in (base_sym, f"{base_sym}.0", f"{base_sym}m", f"{base_sym}_i", f"{base_sym}pro"):
        if cand in available_names:
            return cand
    for name in available_names:
        if name.upper().startswith(base_sym):
            return name
    return f"{base_sym}.0" if available_names else base_sym


def _load_from_local_mt5(
    symbols: List[str],
    bars: int,
    era: str,
    start_date: Optional[str],
    end_date: Optional[str],
    save_cache_dir: Optional[str],
) -> Dict[str, List[SymbolEraDataset]]:
    if not _era_matches("local_mt5_m15", era):
        raise ValueError(f"Era filter {era!r} excludes 'local_mt5_m15' for source='local-mt5'.")

    try:
        import MetaTrader5 as mt5  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "MetaTrader5 Python package is not installed; use --source files or --source azure-bridge."
        ) from exc

    if not mt5.initialize():
        raise RuntimeError(f"Failed to initialize local MetaTrader5 terminal: {mt5.last_error()}")

    converter = _get_mt5_converter()
    count = max(2, int(bars))
    results: Dict[str, List[SymbolEraDataset]] = {}

    try:
        all_syms = mt5.symbols_get()
        names = [s.name for s in all_syms] if all_syms else []

        for sym in symbols:
            ps = _resolve_pip_size(sym)
            candidates = [_resolve_local_mt5_symbol(mt5, sym, names)]
            if sym not in candidates:
                candidates.append(sym)
            if f"{sym}.0" not in candidates:
                candidates.append(f"{sym}.0")

            rates = None
            resolved_broker = candidates[0]
            for cand in candidates:
                mt5.symbol_select(cand, True)
                r = mt5.copy_rates_from_pos(cand, mt5.TIMEFRAME_M15, 0, count)
                if r is not None and len(r) >= 2:
                    rates = r
                    resolved_broker = cand
                    break

            if rates is None or len(rates) < 2:
                raise RuntimeError(
                    f"Local MetaTrader 5 terminal returned insufficient M15 bars for {sym} "
                    f"(tried: {', '.join(candidates)}; last_error={mt5.last_error()})."
                )

            s_info = mt5.symbol_info(resolved_broker)
            point = float(getattr(s_info, "point", 0.0) or 0.0) if s_info is not None else 0.0
            # Drop the currently forming bar rates[:-1] for strict causality.
            m15_bars = _finalize_m15_bars(converter(rates[:-1], pip_size=ps, point=point), pip_size=ps)
            m15_bars = _apply_date_filters(m15_bars, start_date=start_date, end_date=end_date)
            if m15_bars.empty:
                raise RuntimeError(
                    f"Local MT5 returned rates for {resolved_broker}, but 0 closed bars remained after date filtering."
                )

            _maybe_save_cache(m15_bars, save_cache_dir, f"{sym}_m15_live.parquet")
            results[sym] = [
                SymbolEraDataset(
                    symbol=sym,
                    era_name="local_mt5_m15",
                    m15_bars=m15_bars,
                    source_desc=f"local-mt5:{resolved_broker}",
                    source_bars_count=len(m15_bars),
                )
            ]
    finally:
        mt5.shutdown()

    return results


def load_market_data(
    symbols: List[str],
    source: str = "files",
    data_dir: Optional[str] = None,
    era: str = "all",
    weeks: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    bridge_url: str = "http://172.198.152.252:5001",
    bars: int = 500,
    save_cache_dir: Optional[str] = None,
) -> Dict[str, List[SymbolEraDataset]]:
    """
    Loads authentic M15 market data across requested symbols from local tick/bar files,
    the live Azure Private Data Bridge, or a local MetaTrader 5 terminal.
    Discontinuous eras are always returned as separate `SymbolEraDataset` entries.
    """
    raw_syms = symbols if symbols else _load_default_symbols()
    cleaned_syms: List[str] = []
    seen_syms: Set[str] = set()
    for s in raw_syms:
        cs = _clean_symbol(s)
        if cs and cs not in seen_syms:
            seen_syms.add(cs)
            cleaned_syms.append(cs)

    if not cleaned_syms:
        raise ValueError("At least one valid FX symbol must be supplied to load_market_data().")

    src = (source or "files").strip().lower()
    if src == "files":
        return _load_from_files(
            symbols=cleaned_syms,
            data_dir=data_dir,
            era=era,
            weeks=weeks,
            start_date=start_date,
            end_date=end_date,
            save_cache_dir=save_cache_dir,
        )
    if src == "azure-bridge":
        return _load_from_azure_bridge(
            symbols=cleaned_syms,
            bridge_url=bridge_url,
            bars=bars,
            era=era,
            start_date=start_date,
            end_date=end_date,
            save_cache_dir=save_cache_dir,
        )
    if src == "local-mt5":
        return _load_from_local_mt5(
            symbols=cleaned_syms,
            bars=bars,
            era=era,
            start_date=start_date,
            end_date=end_date,
            save_cache_dir=save_cache_dir,
        )

    raise ValueError(f"Unsupported data source {source!r}; expected 'files', 'azure-bridge', or 'local-mt5'.")
