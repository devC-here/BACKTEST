#!/usr/bin/env python3
"""
================================================================================
  TRD V5.0.10 CORRELATION, CURRENCY EXPOSURE & SMART PLACEMENT RISK ENGINE
================================================================================
Provides causal, thread-safe real-time risk guardrails and smart execution
intelligence across multi-pair FX trading fleets using strictly authentic
closed broker market bars:
  - Rolling pairwise Pearson correlation matrix of log returns (`H1` primary
    with `M15` fallback during warmup).
  - Real-time per-currency net & gross slot/risk exposure decomposition.
  - Active correlated open-pair conflict detection (aligned vs hedged).
  - GUARD 9: Same-currency net & gross exposure caps (with hedge exemption).
  - GUARD 10: Adverse correlation drawdown block, entry cooldown, and cluster cap.
  - SMART PLACEMENT (v5.0.10): Same-bar conviction ranking, correlation/currency
    lot tapering, and cluster-aware 50%-loss room-making selection.
================================================================================
"""

from __future__ import annotations

import copy
import datetime
import json
import threading
from collections import deque
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


DEFAULT_CORRELATION_CONFIG: Dict[str, Any] = {
    "enabled": True,
    "corr_timeframe_minutes": 60,
    "corr_lookback_bars": 72,
    "min_overlap_bars": 24,
    "max_bar_cache": 500,
    "max_net_currency_slots": 3,
    "max_gross_currency_slots": 5,
    "corr_timing_threshold": 0.70,
    "corr_timing_cooldown_minutes": 30,
    "corr_adverse_threshold": 0.65,
    "corr_adverse_loss_pct": 25.0,
    "corr_cluster_threshold": 0.75,
    "max_correlated_cluster_slots": 2,
    "conflict_alert_threshold": 0.65,
    "enable_signal_ranking": True,
    "enable_lot_tapering": True,
    "corr_taper_start": 0.45,
    "corr_taper_full": 0.75,
    "corr_taper_min_scale": 0.50,
    "ccy_cap_edge_scale": 0.75,
    "enable_cluster_room_making": True,
}


def clean_fx_symbol(symbol: Any) -> str:
    """Normalizes a broker symbol string (strips suffixes like `.0`, uppercases)."""
    if symbol is None:
        return ""
    raw = str(symbol).strip().upper()
    if not raw:
        return ""
    return raw.split(".", 1)[0].strip()


def decompose_fx_symbol(symbol: Any) -> Optional[Tuple[str, str]]:
    """Decomposes a 6-character alphabetic FX pair into `(base, quote)` currencies."""
    cleaned = clean_fx_symbol(symbol)
    if len(cleaned) == 6 and cleaned.isalpha():
        return cleaned[:3], cleaned[3:]
    return None


def direction_to_sign(direction: Any) -> int:
    """Maps BUY/1 -> +1, SELL/-1 -> -1, or 0 for invalid values."""
    if direction is None or isinstance(direction, bool):
        return 0
    if isinstance(direction, (int, float, np.integer, np.floating)):
        try:
            val = float(direction)
        except (TypeError, ValueError):
            return 0
        if not np.isfinite(val):
            return 0
        if val == 1.0:
            return 1
        if val == -1.0:
            return -1
        return 0
    if isinstance(direction, str):
        token = direction.strip().upper()
        if token in ("BUY", "LONG", "+1", "1"):
            return 1
        if token in ("SELL", "SHORT", "-1"):
            return -1
    return 0


def _safe_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    return fval if np.isfinite(fval) else None


def compute_signal_conviction_score(
    strat_cfg: Dict[str, Any],
    live_spread_pips: float = 1.0,
    sl_pips: float = 25.0,
    tp_pips: float = 50.0,
) -> float:
    """Computes out-of-sample conviction & execution-quality score for signal ranking."""
    cfg = strat_cfg if isinstance(strat_cfg, dict) else {}

    holdout_calmar = _safe_float(cfg.get("holdout_calmar"))
    if holdout_calmar is None:
        holdout_calmar = 1.2
    calmar_pts = 25.0 * min(max(holdout_calmar, 0.0), 4.0)

    holdout_pf = _safe_float(cfg.get("holdout_pf"))
    if holdout_pf is None:
        holdout_pf = 1.25
    pf_pts = 20.0 * min(max(holdout_pf, 0.0), 3.0)

    holdout_ann_ret_pct = _safe_float(cfg.get("holdout_ann_ret_pct"))
    if holdout_ann_ret_pct is None:
        holdout_ann_ret_pct = 10.0
    ret_pts = 0.8 * min(max(holdout_ann_ret_pct, 0.0), 30.0)

    div_pts = (
        (12.0 if bool(cfg.get("in_diversified_8")) else 0.0)
        + (6.0 if bool(cfg.get("in_non_overlapping")) else 0.0)
    )

    max_sp = _safe_float(cfg.get("max_spread")) or _safe_float(cfg.get("spread_limit")) or 2.5
    live_sp = _safe_float(live_spread_pips)
    if live_sp is None:
        live_sp = 1.0
    spread_eff = max(
        0.0,
        min(1.0, 1.0 - (max(0.0, float(live_sp)) / max(float(max_sp), 0.1))),
    )
    sp_pts = 8.0 * spread_eff

    sl_val = _safe_float(sl_pips)
    if sl_val is None:
        sl_val = 25.0
    tp_val = _safe_float(tp_pips)
    if tp_val is None:
        tp_val = 50.0
    rr_pts = 3.0 * min(max(float(tp_val) / max(float(sl_val), 1.0), 0.5), 4.0)

    return round(calmar_pts + pf_pts + ret_pts + div_pts + sp_pts + rr_pts, 3)


def _parse_trade_meta(trade: Dict[str, Any]) -> Dict[str, Any]:
    raw = trade.get("metadata_json")
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return {}


def _extract_trade_symbol(trade: Dict[str, Any], meta: Dict[str, Any]) -> str:
    raw = trade.get("symbol") or meta.get("symbol_base") or meta.get("symbol") or ""
    return clean_fx_symbol(raw)


def _extract_trade_risk_usd(trade: Dict[str, Any], meta: Dict[str, Any]) -> float:
    for cand in (
        trade.get("risk_usd"),
        meta.get("risk_usd"),
        meta.get("effective_target_risk_usd"),
        meta.get("target_risk_usd"),
    ):
        val = _safe_float(cand)
        if val is not None and val > 0.0:
            return float(val)
    return 25.0


def _extract_trade_pnl_usd(trade: Dict[str, Any], meta: Dict[str, Any]) -> float:
    for cand in (
        trade.get("pnl_usd"),
        trade.get("unrealized_usd"),
        trade.get("unrealized_pnl_usd"),
        meta.get("pnl_usd"),
    ):
        val = _safe_float(cand)
        if val is not None:
            return float(val)
    return 0.0


def _extract_loss_depth_pct(trade: Dict[str, Any], open_sym: str, meta: Dict[str, Any]) -> float:
    """Computes SL drawdown depth percentage (`>= 0.0`) from trade fields or prices."""
    direct_pct = _safe_float(trade.get("loss_depth_pct"))
    if direct_pct is not None and direct_pct > 0.0:
        return direct_pct

    ratio = _safe_float(trade.get("loss_depth_ratio"))
    if ratio is not None and ratio > 0.0:
        return ratio * 100.0

    pnl_pips = _safe_float(trade.get("pnl_pips"))
    if pnl_pips is None:
        pnl_pips = _safe_float(trade.get("unrealized_pips"))

    if pnl_pips is not None and pnl_pips < 0.0:
        sl_pips = _safe_float(trade.get("sl_pips"))
        if sl_pips is None or sl_pips <= 0.0:
            sl_pips = _safe_float(meta.get("v5_sl_pips"))
        if sl_pips is None or sl_pips <= 0.0:
            entry_p = _safe_float(trade.get("entry_price")) or _safe_float(meta.get("entry_price"))
            sl_p = _safe_float(trade.get("sl_price")) or _safe_float(meta.get("sl_price"))
            if entry_p is not None and sl_p is not None and entry_p > 0.0 and sl_p > 0.0:
                pip_size = 0.01 if "JPY" in open_sym else 0.0001
                sl_pips = abs(entry_p - sl_p) / pip_size
        if sl_pips is not None and sl_pips > 0.0:
            return (abs(pnl_pips) / sl_pips) * 100.0

    return 0.0


def _parse_utc_datetime(val: Any) -> Optional[datetime.datetime]:
    """Parses naive/aware ISO string, datetime, or timestamp into UTC-aware datetime."""
    if val is None or val == "":
        return None
    if isinstance(val, pd.Timestamp):
        if pd.isna(val):
            return None
        dt = val.to_pydatetime()
        return dt.replace(tzinfo=datetime.timezone.utc) if dt.tzinfo is None else dt.astimezone(datetime.timezone.utc)
    if isinstance(val, datetime.datetime):
        return val.replace(tzinfo=datetime.timezone.utc) if val.tzinfo is None else val.astimezone(datetime.timezone.utc)
    if isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(val, bool):
        fval = float(val)
        if not np.isfinite(fval):
            return None
        if fval > 1e12:
            fval /= 1000.0
        try:
            return datetime.datetime.fromtimestamp(fval, tz=datetime.timezone.utc)
        except Exception:
            return None
    if isinstance(val, str):
        text = val.strip()
        if not text:
            return None
        if text.endswith(" UTC"):
            text = text[:-4].strip()
        if text.endswith("Z") or text.endswith("z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.datetime.fromisoformat(text)
            return dt.replace(tzinfo=datetime.timezone.utc) if dt.tzinfo is None else dt.astimezone(datetime.timezone.utc)
        except Exception:
            pass
        try:
            ts = pd.to_datetime(val, utc=True, errors="coerce")
            if ts is not None and not pd.isna(ts):
                return ts.to_pydatetime()
        except Exception:
            return None
    return None


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_close_ts_ns(close_ts: Any) -> Optional[Tuple[int, int]]:
    """Parses a timestamp into `(utc_nanoseconds, utc_minute)` cleanly."""
    if close_ts is None or isinstance(close_ts, bool):
        return None
    if isinstance(close_ts, pd.Timestamp):
        if pd.isna(close_ts):
            return None
        ts_utc = close_ts.tz_convert("UTC") if close_ts.tzinfo is not None else close_ts
        return int(ts_utc.value), int(ts_utc.minute)
    if isinstance(close_ts, (int, np.integer)):
        ival = int(close_ts)
        abs_v = abs(ival)
        if abs_v > 10**14:
            ts_ns = ival
        elif abs_v > 10**11:
            ts_ns = ival * 1_000_000
        else:
            ts_ns = ival * 1_000_000_000
        return ts_ns, int((ts_ns // 60_000_000_000) % 60)
    if isinstance(close_ts, (float, np.floating)):
        fval = float(close_ts)
        if not np.isfinite(fval):
            return None
        abs_v = abs(fval)
        if abs_v > 1e14:
            ts_ns = int(round(fval))
        elif abs_v > 1e11:
            ts_ns = int(round(fval * 1_000_000.0))
        else:
            ts_ns = int(round(fval * 1_000_000_000.0))
        return ts_ns, int((ts_ns // 60_000_000_000) % 60)
    if isinstance(close_ts, datetime.datetime):
        dt = (
            close_ts.replace(tzinfo=datetime.timezone.utc)
            if close_ts.tzinfo is None
            else close_ts.astimezone(datetime.timezone.utc)
        )
        ts_utc = pd.Timestamp(dt)
        return int(ts_utc.value), int(dt.minute)
    if isinstance(close_ts, np.datetime64):
        ts_utc = pd.Timestamp(close_ts)
        if pd.isna(ts_utc):
            return None
        return int(ts_utc.value), int(ts_utc.minute)
    ts_utc = pd.to_datetime(close_ts, utc=True, errors="coerce")
    if ts_utc is None or pd.isna(ts_utc):
        return None
    return int(ts_utc.value), int(ts_utc.minute)


def _compute_log_return_corr(
    series_a: pd.Series,
    series_b: pd.Series,
    lookback_bars: int,
    min_overlap_bars: int,
) -> Tuple[Optional[float], int]:
    """Inner-aligns two close series and computes Pearson correlation on log returns."""
    if series_a is None or series_b is None or series_a.empty or series_b.empty:
        return None, 0

    try:
        aligned_a, aligned_b = series_a.align(series_b, join="inner")
    except Exception:
        return None, 0

    if aligned_a.empty or aligned_b.empty:
        return None, 0

    max_closes = max(lookback_bars, min_overlap_bars) + 1
    if len(aligned_a) > max_closes:
        aligned_a = aligned_a.iloc[-max_closes:]
        aligned_b = aligned_b.iloc[-max_closes:]

    va = aligned_a.to_numpy(dtype=np.float64)
    vb = aligned_b.to_numpy(dtype=np.float64)
    valid = np.isfinite(va) & np.isfinite(vb) & (va > 0.0) & (vb > 0.0)
    va = va[valid]
    vb = vb[valid]

    if len(va) < 2:
        return None, 0

    ret_a = np.diff(np.log(va))
    ret_b = np.diff(np.log(vb))
    ret_mask = np.isfinite(ret_a) & np.isfinite(ret_b)
    ret_a = ret_a[ret_mask]
    ret_b = ret_b[ret_mask]

    n_obs = int(len(ret_a))
    if n_obs < min_overlap_bars:
        return None, n_obs

    da = ret_a - np.mean(ret_a)
    db = ret_b - np.mean(ret_b)
    denom = float(np.sqrt(np.sum(da * da) * np.sum(db * db)))
    if not np.isfinite(denom) or denom <= 1e-15:
        return None, n_obs

    corr = float(np.sum(da * db) / denom)
    if not np.isfinite(corr):
        return None, n_obs

    corr = round(max(-1.0, min(1.0, corr)), 4)
    return corr, n_obs


class CorrelationRiskGuard:
    """Thread-safe causal rolling correlation & currency exposure risk guard."""

    def __init__(
        self,
        symbols: Optional[List[str]] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._lock = threading.RLock()
        self.config: Dict[str, Any] = dict(DEFAULT_CORRELATION_CONFIG)
        if isinstance(config, dict):
            for k, v in config.items():
                if v is not None:
                    self.config[k] = v

        self._registered_symbols: set[str] = set()
        if symbols:
            for sym in symbols:
                cs = clean_fx_symbol(sym)
                if cs:
                    self._registered_symbols.add(cs)

        self._bar_cache: Dict[str, pd.Series] = {}
        self._bar_ts: Dict[str, deque] = {}
        self._bar_px: Dict[str, deque] = {}
        self._series_dirty: set[str] = set()
        self._matrix_dirty: bool = True
        self._cached_matrix: Optional[Dict[str, Any]] = None

        self.recent_blocks: deque = deque(maxlen=50)
        self.block_counts: Dict[str, int] = {}
        self.recent_smart_actions: deque = deque(maxlen=50)
        self.smart_stats: Dict[str, int] = {
            "ranked_batches": 0,
            "tapered_entries": 0,
            "cluster_room_cuts": 0,
        }

    def reset_bars(self) -> None:
        """Clears cached symbol bars and correlation matrix (e.g. between discontinuous eras)."""
        with self._lock:
            self._bar_cache.clear()
            self._bar_ts.clear()
            self._bar_px.clear()
            self._series_dirty.clear()
            self._matrix_dirty = True
            self._cached_matrix = None

    def _sync_symbol_cache_unlocked(self, clean_sym: str) -> None:
        """Materializes `self._bar_cache[clean_sym]` from incremental ring buffers."""
        if clean_sym not in self._series_dirty:
            return
        ts_buf = self._bar_ts.get(clean_sym)
        px_buf = self._bar_px.get(clean_sym)
        if not ts_buf or not px_buf:
            self._bar_cache.pop(clean_sym, None)
        else:
            n = len(ts_buf)
            idx = pd.to_datetime(
                np.fromiter(ts_buf, dtype=np.int64, count=n),
                unit="ns",
                utc=True,
            )
            arr = np.fromiter(px_buf, dtype=np.float64, count=n)
            self._bar_cache[clean_sym] = pd.Series(arr, index=idx, dtype=np.float64)
        self._series_dirty.discard(clean_sym)

    def _sync_bar_cache_unlocked(self) -> None:
        """Materializes all dirty incremental symbol buffers into `self._bar_cache`."""
        if not self._series_dirty:
            return
        for sym in list(self._series_dirty):
            self._sync_symbol_cache_unlocked(sym)

    def append_closed_bar(self, symbol: str, close_ts: Any, close_price: float) -> None:
        """
        Incrementally appends a causal closed bar to an internal ring buffer without
        rebuilding/sorting a full `pd.Series` on every M15 bar. Invalidates the cached
        correlation matrix only when an H1 bar closes (`minute == 0`) or during warmup
        (`len(buf) < min_overlap_bars * 4 + 12`), matching `update_symbol_bars` bit-for-bit.
        """
        clean_sym = clean_fx_symbol(symbol)
        if not clean_sym:
            return

        if isinstance(close_price, (float, int, np.floating, np.integer)) and not isinstance(close_price, bool):
            px = float(close_price)
        else:
            px_opt = _safe_float(close_price)
            if px_opt is None:
                return
            px = float(px_opt)
        if not np.isfinite(px) or px <= 0.0:
            return

        parsed = _parse_close_ts_ns(close_ts)
        if parsed is None:
            return
        ts_ns, minute_val = parsed

        with self._lock:
            self._registered_symbols.add(clean_sym)
            max_cache = max(10, int(self.config.get("max_bar_cache", 500)))

            if (
                clean_sym in self._bar_ts
                and clean_sym not in self._series_dirty
                and clean_sym not in self._bar_cache
            ):
                self._bar_ts.pop(clean_sym, None)
                self._bar_px.pop(clean_sym, None)

            ts_buf = self._bar_ts.get(clean_sym)
            px_buf = self._bar_px.get(clean_sym)
            if ts_buf is None or px_buf is None:
                existing = self._bar_cache.get(clean_sym)
                if existing is not None and not existing.empty and isinstance(existing.index, pd.DatetimeIndex):
                    ts_buf = deque(existing.index.as_unit("ns").asi8.tolist(), maxlen=max_cache)
                    px_buf = deque(existing.to_numpy(dtype=np.float64).tolist(), maxlen=max_cache)
                else:
                    ts_buf = deque(maxlen=max_cache)
                    px_buf = deque(maxlen=max_cache)
                self._bar_ts[clean_sym] = ts_buf
                self._bar_px[clean_sym] = px_buf
            elif ts_buf.maxlen != max_cache:
                ts_buf = deque(ts_buf, maxlen=max_cache)
                px_buf = deque(px_buf, maxlen=max_cache)
                self._bar_ts[clean_sym] = ts_buf
                self._bar_px[clean_sym] = px_buf

            tf_minutes = max(15, int(self.config.get("corr_timeframe_minutes", 60)))
            warmup_bars = int(self.config.get("min_overlap_bars", 24)) * 4 + 12
            is_htf_close = (minute_val == 0) if tf_minutes >= 60 else ((minute_val % tf_minutes) == 0)

            if len(ts_buf) == 0 or ts_ns > ts_buf[-1]:
                ts_buf.append(ts_ns)
                px_buf.append(px)
                self._series_dirty.add(clean_sym)
                if is_htf_close or len(ts_buf) < warmup_bars:
                    self._matrix_dirty = True
            elif ts_ns == ts_buf[-1]:
                px_buf[-1] = px
                self._series_dirty.add(clean_sym)
                if is_htf_close or len(ts_buf) < warmup_bars:
                    self._matrix_dirty = True
            else:
                if len(ts_buf) >= max_cache and ts_ns < ts_buf[0]:
                    return
                self._sync_symbol_cache_unlocked(clean_sym)
                cur = self._bar_cache.get(clean_sym)
                add_idx = pd.DatetimeIndex([pd.Timestamp(ts_ns, unit="ns", tz="UTC")])
                add_s = pd.Series([px], index=add_idx, dtype=np.float64)
                merged = pd.concat([cur, add_s]) if cur is not None and not cur.empty else add_s
                self.update_symbol_bars(clean_sym, merged)

    def update_symbol_bars(self, symbol: str, close_series: pd.Series) -> None:
        """Stores cleaned, causal closed-bar close series for a symbol and marks cache dirty."""
        clean_sym = clean_fx_symbol(symbol)
        if not clean_sym:
            return

        with self._lock:
            self._registered_symbols.add(clean_sym)
            if close_series is None:
                return
            if not isinstance(close_series, pd.Series):
                close_series = pd.Series(close_series)
            if close_series.empty:
                self._bar_cache.pop(clean_sym, None)
                self._bar_ts.pop(clean_sym, None)
                self._bar_px.pop(clean_sym, None)
                self._series_dirty.discard(clean_sym)
                self._matrix_dirty = True
                return

            s = pd.to_numeric(close_series, errors="coerce").astype(np.float64)
            arr = s.to_numpy(dtype=np.float64)
            valid_mask = np.isfinite(arr) & (arr > 0.0)
            s = s.iloc[valid_mask]
            if s.empty:
                self._bar_cache.pop(clean_sym, None)
                self._bar_ts.pop(clean_sym, None)
                self._bar_px.pop(clean_sym, None)
                self._series_dirty.discard(clean_sym)
                self._matrix_dirty = True
                return

            if isinstance(s.index, pd.DatetimeIndex):
                non_nat = ~s.index.isna()
                s = s.iloc[non_nat]
                if not s.empty:
                    if s.index.tz is None:
                        s.index = s.index.tz_localize("UTC")
                    else:
                        s.index = s.index.tz_convert("UTC")
                    s = s.sort_index(kind="mergesort")
                    s = s[~s.index.duplicated(keep="last")]
            else:
                non_na = ~pd.isna(s.index)
                s = s.iloc[non_na]
                if not s.empty:
                    try:
                        s = s.sort_index(kind="mergesort")
                    except TypeError:
                        pass
                    s = s[~s.index.duplicated(keep="last")]

            max_cache = max(10, int(self.config.get("max_bar_cache", 500)))
            if len(s) > max_cache:
                s = s.iloc[-max_cache:]

            if s.empty:
                self._bar_cache.pop(clean_sym, None)
                self._bar_ts.pop(clean_sym, None)
                self._bar_px.pop(clean_sym, None)
            else:
                self._bar_cache[clean_sym] = s
                if isinstance(s.index, pd.DatetimeIndex):
                    self._bar_ts[clean_sym] = deque(s.index.as_unit("ns").asi8.tolist(), maxlen=max_cache)
                    self._bar_px[clean_sym] = deque(s.to_numpy(dtype=np.float64).tolist(), maxlen=max_cache)
                else:
                    self._bar_ts.pop(clean_sym, None)
                    self._bar_px.pop(clean_sym, None)
            self._series_dirty.discard(clean_sym)
            self._matrix_dirty = True

    def update_symbol_from_mt5_rates(
        self, symbol: str, rates: Any, exclude_last: bool = True
    ) -> None:
        """Converts MT5 rates array/sequence into UTC close Series (excluding forming bar)."""
        clean_sym = clean_fx_symbol(symbol)
        if not clean_sym or rates is None:
            return

        try:
            total_len = len(rates)
        except TypeError:
            rates = list(rates)
            total_len = len(rates)

        if total_len == 0:
            return
        if exclude_last:
            if total_len <= 1:
                return
            rates = rates.iloc[:-1] if isinstance(rates, pd.DataFrame) else rates[:-1]

        raw_times: Any
        closes: np.ndarray

        if isinstance(rates, pd.DataFrame):
            if "close" not in rates.columns:
                return
            closes = pd.to_numeric(rates["close"], errors="coerce").to_numpy(dtype=np.float64)
            if "time" in rates.columns:
                raw_times = rates["time"].to_numpy()
            elif isinstance(rates.index, pd.DatetimeIndex):
                raw_times = rates.index
            else:
                return
        elif isinstance(rates, np.ndarray) and rates.dtype.names:
            if "time" not in rates.dtype.names or "close" not in rates.dtype.names:
                return
            raw_times = rates["time"]
            closes = np.asarray(rates["close"], dtype=np.float64)
        else:
            times_list: List[Any] = []
            closes_list: List[Any] = []
            for rec in rates:
                if isinstance(rec, dict):
                    t_val = rec.get("time")
                    c_val = rec.get("close")
                elif hasattr(rec, "time") and hasattr(rec, "close"):
                    t_val = getattr(rec, "time")
                    c_val = getattr(rec, "close")
                else:
                    try:
                        t_val = rec["time"]
                        c_val = rec["close"]
                    except Exception:
                        continue
                times_list.append(t_val)
                closes_list.append(c_val)
            if not times_list:
                return
            raw_times = np.asarray(times_list)
            closes = pd.to_numeric(pd.Series(closes_list), errors="coerce").to_numpy(dtype=np.float64)

        if isinstance(raw_times, pd.DatetimeIndex):
            idx = raw_times.tz_localize("UTC") if raw_times.tz is None else raw_times.tz_convert("UTC")
        else:
            raw_arr = np.asarray(raw_times)
            if np.issubdtype(raw_arr.dtype, np.integer):
                idx = pd.to_datetime(raw_arr, unit="s", utc=True, errors="coerce")
            elif np.issubdtype(raw_arr.dtype, np.floating):
                idx = pd.to_datetime(raw_arr, unit="s", utc=True, errors="coerce")
            else:
                idx = pd.to_datetime(raw_times, utc=True, errors="coerce")

        series = pd.Series(closes, index=idx, dtype=np.float64)
        self.update_symbol_bars(clean_sym, series)

    def get_correlation_matrix(self, force_recompute: bool = False) -> Dict[str, Any]:
        """Computes or returns cached pairwise Pearson log-return correlation matrix."""
        with self._lock:
            if (
                not force_recompute
                and not self._matrix_dirty
                and self._cached_matrix is not None
            ):
                return copy.deepcopy(self._cached_matrix)

            self._sync_bar_cache_unlocked()
            all_symbols = sorted(self._registered_symbols | set(self._bar_cache.keys()))
            lookback_bars = max(2, int(self.config.get("corr_lookback_bars", 72)))
            min_overlap = max(2, int(self.config.get("min_overlap_bars", 24)))
            tf_minutes = max(15, int(self.config.get("corr_timeframe_minutes", 60)))
            conflict_thr = float(self.config.get("conflict_alert_threshold", 0.65))

            bars_cached = {
                sym: int(len(self._bar_cache[sym])) if sym in self._bar_cache else 0
                for sym in all_symbols
            }
            active_syms = [sym for sym in all_symbols if bars_cached[sym] >= 2]

            # Attempt primary timeframe resampling (H1 by default)
            use_primary = tf_minutes > 15
            primary_cache: Dict[str, pd.Series] = {}
            if use_primary and active_syms:
                resample_rule = "1h" if tf_minutes == 60 else f"{tf_minutes}min"
                for sym in active_syms:
                    raw_s = self._bar_cache[sym]
                    if not isinstance(raw_s.index, pd.DatetimeIndex):
                        use_primary = False
                        break
                    htf_s = raw_s.resample(resample_rule, label="right", closed="right").last().dropna()
                    if len(htf_s) < min_overlap + 1:
                        use_primary = False
                        break
                    primary_cache[sym] = htf_s

            if use_primary and len(active_syms) >= 2:
                for i in range(len(active_syms)):
                    for j in range(i + 1, len(active_syms)):
                        sa = primary_cache[active_syms[i]]
                        sb = primary_cache[active_syms[j]]
                        aligned_a, _ = sa.align(sb, join="inner")
                        if len(aligned_a) < min_overlap + 1:
                            use_primary = False
                            break
                    if not use_primary:
                        break

            if use_primary:
                timeframe_label = "H1" if tf_minutes == 60 else f"M{tf_minutes}"
                eff_lookback = lookback_bars
                mode_series = primary_cache
            else:
                timeframe_label = "M15"
                eff_lookback = max(lookback_bars, 96)
                mode_series = {sym: self._bar_cache[sym] for sym in active_syms}

            matrix: Dict[str, Dict[str, Optional[float]]] = {
                a: {b: (1.0 if a == b else None) for b in all_symbols}
                for a in all_symbols
            }
            sample_counts: Dict[str, Dict[str, int]] = {
                a: {b: 0 for b in all_symbols}
                for a in all_symbols
            }

            has_valid_pair = False
            high_corr_pairs: List[Dict[str, Any]] = []

            for i, sym_a in enumerate(all_symbols):
                sa = mode_series.get(sym_a)
                sample_counts[sym_a][sym_a] = (
                    min(eff_lookback, max(0, len(sa) - 1)) if sa is not None else 0
                )
                for j in range(i + 1, len(all_symbols)):
                    sym_b = all_symbols[j]
                    sb = mode_series.get(sym_b)
                    if sa is None or sb is None:
                        continue
                    corr, n_obs = _compute_log_return_corr(
                        sa, sb, lookback_bars=eff_lookback, min_overlap_bars=min_overlap
                    )
                    matrix[sym_a][sym_b] = corr
                    matrix[sym_b][sym_a] = corr
                    sample_counts[sym_a][sym_b] = n_obs
                    sample_counts[sym_b][sym_a] = n_obs

                    if corr is not None:
                        has_valid_pair = True
                        if abs(corr) >= conflict_thr:
                            high_corr_pairs.append({
                                "pair_a": sym_a,
                                "pair_b": sym_b,
                                "corr": corr,
                                "abs_corr": round(abs(corr), 4),
                                "sample_size": n_obs,
                            })

            high_corr_pairs.sort(key=lambda x: (-x["abs_corr"], x["pair_a"], x["pair_b"]))

            payload: Dict[str, Any] = {
                "status": "LIVE" if has_valid_pair else "WARMING_UP",
                "timeframe": timeframe_label,
                "lookback_bars": eff_lookback,
                "min_overlap_bars": min_overlap,
                "symbols": list(all_symbols),
                "matrix": matrix,
                "sample_counts": sample_counts,
                "bars_cached": bars_cached,
                "high_corr_pairs": high_corr_pairs,
                "updated_utc": _utc_now_iso(),
            }
            self._cached_matrix = payload
            self._matrix_dirty = False
            return copy.deepcopy(payload)

    def compute_currency_exposure(
        self,
        open_trades: List[Dict[str, Any]],
        symbols: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Decomposes open trades into per-currency long/short/net/gross slot and USD risk exposure."""
        with self._lock:
            max_net_cap = max(1, int(self.config.get("max_net_currency_slots", 3)))
            max_gross_cap = max(1, int(self.config.get("max_gross_currency_slots", 5)))

            exposure_map: Dict[str, Dict[str, Any]] = {}

            def _ensure_ccy(ccy: str) -> Dict[str, Any]:
                if ccy not in exposure_map:
                    exposure_map[ccy] = {
                        "currency": ccy,
                        "long_slots": 0,
                        "short_slots": 0,
                        "net_slots": 0,
                        "gross_slots": 0,
                        "net_risk_usd": 0.0,
                        "gross_risk_usd": 0.0,
                        "open_pnl_usd": 0.0,
                        "max_net_cap": max_net_cap,
                        "max_gross_cap": max_gross_cap,
                        "net_utilization_pct": 0.0,
                        "gross_utilization_pct": 0.0,
                        "status": "OK",
                        "positions": [],
                    }
                return exposure_map[ccy]

            seed_symbols: Iterable[str] = (
                list(symbols) if symbols is not None else sorted(self._registered_symbols)
            )
            for sym in seed_symbols:
                pair = decompose_fx_symbol(sym)
                if pair is not None:
                    _ensure_ccy(pair[0])
                    _ensure_ccy(pair[1])
            for sym in self._registered_symbols:
                pair = decompose_fx_symbol(sym)
                if pair is not None:
                    _ensure_ccy(pair[0])
                    _ensure_ccy(pair[1])

            for trade in open_trades or []:
                meta = _parse_trade_meta(trade)
                sym = _extract_trade_symbol(trade, meta)
                pair = decompose_fx_symbol(sym)
                sign = direction_to_sign(trade.get("direction"))
                if pair is None or sign == 0:
                    continue

                base, quote = pair
                dir_str = "BUY" if sign > 0 else "SELL"
                risk_usd = _extract_trade_risk_usd(trade, meta)
                pnl_usd = _extract_trade_pnl_usd(trade, meta)
                strat_name = str(trade.get("strategy_name") or meta.get("strategy_id") or "")

                for ccy, effect in ((base, sign), (quote, -sign)):
                    rec = _ensure_ccy(ccy)
                    if effect > 0:
                        rec["long_slots"] += 1
                    else:
                        rec["short_slots"] += 1
                    rec["net_slots"] += effect
                    rec["gross_slots"] += 1
                    rec["net_risk_usd"] += risk_usd * effect
                    rec["gross_risk_usd"] += risk_usd
                    rec["open_pnl_usd"] += pnl_usd
                    rec["positions"].append({
                        "symbol": sym,
                        "direction": dir_str,
                        "effect": effect,
                        "strategy_name": strat_name,
                        "pnl_usd": round(pnl_usd, 2),
                    })

            rows: List[Dict[str, Any]] = []
            for rec in exposure_map.values():
                abs_net = abs(rec["net_slots"])
                gross = rec["gross_slots"]
                rec["net_risk_usd"] = round(rec["net_risk_usd"], 2)
                rec["gross_risk_usd"] = round(rec["gross_risk_usd"], 2)
                rec["open_pnl_usd"] = round(rec["open_pnl_usd"], 2)
                rec["net_utilization_pct"] = round((abs_net / max_net_cap) * 100.0, 1)
                rec["gross_utilization_pct"] = round((gross / max_gross_cap) * 100.0, 1)

                if abs_net >= max_net_cap or gross >= max_gross_cap:
                    rec["status"] = "AT_CAP"
                elif abs_net >= max_net_cap - 1 or gross >= max_gross_cap - 1:
                    rec["status"] = "WARN"
                else:
                    rec["status"] = "OK"
                rows.append(rec)

            rows.sort(key=lambda r: (-abs(r["net_slots"]), -r["gross_slots"], r["currency"]))
            return rows

    def compute_active_conflicts(
        self, open_trades: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Finds open-trade pairs on distinct symbols with high effective return correlation."""
        with self._lock:
            trades = list(open_trades or [])
            if len(trades) < 2:
                return []

            corr_payload = self.get_correlation_matrix()
            matrix = corr_payload.get("matrix", {})
            conflict_thr = float(self.config.get("conflict_alert_threshold", 0.65))

            parsed: List[Dict[str, Any]] = []
            for t in trades:
                meta = _parse_trade_meta(t)
                sym = _extract_trade_symbol(t, meta)
                sign = direction_to_sign(t.get("direction"))
                if not sym or sign == 0:
                    continue
                parsed.append({
                    "sym": sym,
                    "sign": sign,
                    "dir": "BUY" if sign > 0 else "SELL",
                    "strategy": str(t.get("strategy_name") or meta.get("strategy_id") or ""),
                    "pnl_usd": _extract_trade_pnl_usd(t, meta),
                })

            conflicts: List[Dict[str, Any]] = []
            for i in range(len(parsed)):
                a = parsed[i]
                row_a = matrix.get(a["sym"], {})
                for j in range(i + 1, len(parsed)):
                    b = parsed[j]
                    if a["sym"] == b["sym"]:
                        continue
                    raw_corr = row_a.get(b["sym"])
                    if raw_corr is None:
                        continue
                    raw_f = float(raw_corr)
                    eff_corr = round(raw_f * a["sign"] * b["sign"], 4)
                    if abs(eff_corr) < conflict_thr:
                        continue
                    conflicts.append({
                        "sym_a": a["sym"],
                        "dir_a": a["dir"],
                        "strategy_a": a["strategy"],
                        "sym_b": b["sym"],
                        "dir_b": b["dir"],
                        "strategy_b": b["strategy"],
                        "raw_corr": round(raw_f, 4),
                        "effective_corr": eff_corr,
                        "relation": "ALIGNED_RISK" if eff_corr > 0 else "HEDGED",
                        "severity": "HIGH" if abs(eff_corr) >= 0.75 else "MODERATE",
                        "combined_pnl_usd": round(a["pnl_usd"] + b["pnl_usd"], 2),
                    })

            conflicts.sort(key=lambda c: (-abs(c["effective_corr"]), c["sym_a"], c["sym_b"]))
            return conflicts

    def _record_block_event(
        self,
        now_utc: datetime.datetime,
        symbol: str,
        action: str,
        strategy_name: str,
        rule_code: str,
        reason: str,
        details: Dict[str, Any],
    ) -> None:
        event = {
            "timestamp_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "symbol": symbol,
            "action": action,
            "strategy_name": strategy_name,
            "rule_code": rule_code,
            "reason": reason,
            "details": dict(details),
        }
        self.recent_blocks.append(event)
        self.block_counts[rule_code] = self.block_counts.get(rule_code, 0) + 1

    def evaluate_entry(
        self,
        symbol: str,
        action: str,
        open_trades: List[Dict[str, Any]],
        now_utc: Optional[datetime.datetime] = None,
        strategy_name: str = "",
        record_block: bool = True,
    ) -> Tuple[bool, str, str, Dict[str, Any]]:
        """Evaluates GUARD 9 (same-currency caps) & GUARD 10 (adverse correlation timing)."""
        with self._lock:
            if not bool(self.config.get("enabled", True)):
                return True, "OK", "", {}

            if now_utc is None:
                now_utc_dt = datetime.datetime.now(datetime.timezone.utc)
            elif now_utc.tzinfo is None:
                now_utc_dt = now_utc.replace(tzinfo=datetime.timezone.utc)
            else:
                now_utc_dt = now_utc.astimezone(datetime.timezone.utc)

            clean_sym = clean_fx_symbol(symbol)
            cand_sign = direction_to_sign(action)
            if not clean_sym or cand_sign == 0:
                return True, "OK", "", {}
            action_str = "BUY" if cand_sign > 0 else "SELL"

            # ------------------------------------------------------------------
            # GUARD 9: SAME-CURRENCY NET & GROSS EXPOSURE CAPS (WITH HEDGE EXEMPTION)
            # ------------------------------------------------------------------
            cand_pair = decompose_fx_symbol(clean_sym)
            if cand_pair is not None:
                net_slots: Dict[str, int] = {}
                gross_slots: Dict[str, int] = {}
                for trade in open_trades or []:
                    meta = _parse_trade_meta(trade)
                    t_sym = _extract_trade_symbol(trade, meta)
                    t_pair = decompose_fx_symbol(t_sym)
                    t_sign = direction_to_sign(trade.get("direction"))
                    if t_pair is None or t_sign == 0:
                        continue
                    t_base, t_quote = t_pair
                    net_slots[t_base] = net_slots.get(t_base, 0) + t_sign
                    gross_slots[t_base] = gross_slots.get(t_base, 0) + 1
                    net_slots[t_quote] = net_slots.get(t_quote, 0) - t_sign
                    gross_slots[t_quote] = gross_slots.get(t_quote, 0) + 1

                max_net = max(1, int(self.config.get("max_net_currency_slots", 3)))
                max_gross = max(1, int(self.config.get("max_gross_currency_slots", 5)))
                effects = ((cand_pair[0], cand_sign), (cand_pair[1], -cand_sign))

                # Net exposure check (allows risk-reducing hedges where |new_net| < |cur_net|)
                for ccy, delta in effects:
                    cur_net = net_slots.get(ccy, 0)
                    new_net = cur_net + delta
                    if abs(new_net) > max_net and abs(new_net) > abs(cur_net):
                        cur_gross = gross_slots.get(ccy, 0)
                        details = {
                            "currency": ccy,
                            "cur_net": cur_net,
                            "new_net": new_net,
                            "max_net": max_net,
                            "cur_gross": cur_gross,
                            "new_gross": cur_gross + 1,
                            "max_gross": max_gross,
                        }
                        reason = (
                            f"{ccy} net exposure {cur_net:+d} -> {new_net:+d} "
                            f"exceeds ±{max_net} net slot cap"
                        )
                        if record_block:
                            self._record_block_event(
                                now_utc_dt, clean_sym, action_str, strategy_name,
                                "CURRENCY_NET_CAP", reason, details,
                            )
                        return False, "CURRENCY_NET_CAP", reason, details

                # Gross exposure check
                for ccy, delta in effects:
                    cur_gross = gross_slots.get(ccy, 0)
                    new_gross = cur_gross + 1
                    if new_gross > max_gross:
                        cur_net = net_slots.get(ccy, 0)
                        details = {
                            "currency": ccy,
                            "cur_net": cur_net,
                            "new_net": cur_net + delta,
                            "max_net": max_net,
                            "cur_gross": cur_gross,
                            "new_gross": new_gross,
                            "max_gross": max_gross,
                        }
                        reason = (
                            f"{ccy} gross exposure {cur_gross} -> {new_gross} "
                            f"exceeds {max_gross} gross slot cap"
                        )
                        if record_block:
                            self._record_block_event(
                                now_utc_dt, clean_sym, action_str, strategy_name,
                                "CURRENCY_GROSS_CAP", reason, details,
                            )
                        return False, "CURRENCY_GROSS_CAP", reason, details

            # ------------------------------------------------------------------
            # GUARD 10: ADVERSE CORRELATION TIMING, DRAWDOWN & CLUSTER GUARDRAILS
            # ------------------------------------------------------------------
            corr_data = self.get_correlation_matrix()
            matrix = corr_data.get("matrix", {})
            cand_row = matrix.get(clean_sym, {})
            if not cand_row:
                return True, "OK", "", {}

            adv_thr = float(self.config.get("corr_adverse_threshold", 0.65))
            adv_loss_pct = float(self.config.get("corr_adverse_loss_pct", 25.0))
            timing_thr = float(self.config.get("corr_timing_threshold", 0.70))
            cooldown_sec = float(self.config.get("corr_timing_cooldown_minutes", 30)) * 60.0
            cluster_thr = float(self.config.get("corr_cluster_threshold", 0.75))
            max_cluster_slots = max(1, int(self.config.get("max_correlated_cluster_slots", 2)))

            adverse_hit: Optional[Tuple[str, Dict[str, Any]]] = None
            timing_hit: Optional[Tuple[str, Dict[str, Any]]] = None
            cluster_matches: List[Dict[str, Any]] = []

            for trade in open_trades or []:
                meta = _parse_trade_meta(trade)
                open_sym = _extract_trade_symbol(trade, meta)
                open_sign = direction_to_sign(trade.get("direction"))
                if not open_sym or open_sym == clean_sym or open_sign == 0:
                    continue

                raw_r = cand_row.get(open_sym)
                if raw_r is None:
                    continue
                eff_corr = float(raw_r) * cand_sign * open_sign
                open_dir = "BUY" if open_sign > 0 else "SELL"

                # 1. CORR_ADVERSE_DRAWDOWN
                if adverse_hit is None and eff_corr >= adv_thr:
                    loss_pct = _extract_loss_depth_pct(trade, open_sym, meta)
                    if loss_pct >= adv_loss_pct:
                        details = {
                            "peer_symbol": open_sym,
                            "peer_direction": open_dir,
                            "peer_strategy": str(trade.get("strategy_name") or ""),
                            "raw_corr": round(float(raw_r), 4),
                            "effective_corr": round(eff_corr, 4),
                            "loss_depth_pct": round(loss_pct, 1),
                            "threshold_loss_pct": adv_loss_pct,
                        }
                        reason = (
                            f"Correlated peer {open_sym} {open_dir} (eff r={eff_corr:+.2f}) "
                            f"is in {loss_pct:.1f}% SL drawdown (>= {adv_loss_pct:.0f}%)"
                        )
                        adverse_hit = (reason, details)

                # 2. CORR_TIMING_COOLDOWN
                if timing_hit is None and eff_corr >= timing_thr:
                    open_dt = _parse_utc_datetime(trade.get("open_time"))
                    if open_dt is not None:
                        elapsed_sec = (now_utc_dt - open_dt).total_seconds()
                        if 0.0 <= elapsed_sec < cooldown_sec:
                            rem_min = max(1, int(np.ceil((cooldown_sec - elapsed_sec) / 60.0)))
                            details = {
                                "peer_symbol": open_sym,
                                "peer_direction": open_dir,
                                "peer_strategy": str(trade.get("strategy_name") or ""),
                                "raw_corr": round(float(raw_r), 4),
                                "effective_corr": round(eff_corr, 4),
                                "elapsed_minutes": round(elapsed_sec / 60.0, 1),
                                "cooldown_minutes": int(round(cooldown_sec / 60.0)),
                            }
                            reason = (
                                f"Correlated peer {open_sym} {open_dir} (eff r={eff_corr:+.2f}) "
                                f"opened {elapsed_sec / 60.0:.1f}m ago ({rem_min}m cooldown left)"
                            )
                            timing_hit = (reason, details)

                # 3. CORR_CLUSTER_CAP
                if eff_corr >= cluster_thr:
                    cluster_matches.append({
                        "symbol": open_sym,
                        "direction": open_dir,
                        "effective_corr": round(eff_corr, 4),
                    })

            if adverse_hit is not None:
                reason, details = adverse_hit
                if record_block:
                    self._record_block_event(
                        now_utc_dt, clean_sym, action_str, strategy_name,
                        "CORR_ADVERSE_DRAWDOWN", reason, details,
                    )
                return False, "CORR_ADVERSE_DRAWDOWN", reason, details

            if timing_hit is not None:
                reason, details = timing_hit
                if record_block:
                    self._record_block_event(
                        now_utc_dt, clean_sym, action_str, strategy_name,
                        "CORR_TIMING_COOLDOWN", reason, details,
                    )
                return False, "CORR_TIMING_COOLDOWN", reason, details

            if len(cluster_matches) >= max_cluster_slots:
                peers_desc = ", ".join(
                    f"{m['symbol']} {m['direction']} (r={m['effective_corr']:+.2f})"
                    for m in cluster_matches
                )
                details = {
                    "cluster_count": len(cluster_matches),
                    "max_correlated_cluster_slots": max_cluster_slots,
                    "cluster_threshold": cluster_thr,
                    "peers": cluster_matches,
                }
                reason = (
                    f"{len(cluster_matches)} aligned correlated trades already open "
                    f"(cap {max_cluster_slots}, eff r>={cluster_thr:.2f}): {peers_desc}"
                )
                if record_block:
                    self._record_block_event(
                        now_utc_dt, clean_sym, action_str, strategy_name,
                        "CORR_CLUSTER_CAP", reason, details,
                    )
                return False, "CORR_CLUSTER_CAP", reason, details

            return True, "OK", "", {}

    def rank_candidate_signals(
        self,
        candidates: List[Dict[str, Any]],
        record_event: bool = True,
    ) -> List[Dict[str, Any]]:
        """Scores simultaneous candidate signals and sorts highest conviction first."""
        if not candidates:
            return []

        with self._lock:
            scored: List[Dict[str, Any]] = []
            for item in candidates:
                scfg = item.get("strat_cfg") or {}
                live_sp = _safe_float(item.get("live_spread_pips"))
                sl_val = _safe_float(item.get("sl_pips"))
                tp_val = _safe_float(item.get("tp_pips"))
                score = compute_signal_conviction_score(
                    scfg,
                    live_spread_pips=1.0 if live_sp is None else live_sp,
                    sl_pips=25.0 if sl_val is None else sl_val,
                    tp_pips=50.0 if tp_val is None else tp_val,
                )
                item["conviction_score"] = score
                scored.append(item)

            if bool(self.config.get("enable_signal_ranking", True)) and len(scored) > 1:
                def _sort_key(it: Dict[str, Any]) -> Tuple[float, int, float, int]:
                    scfg = it.get("strat_cfg") or {}
                    cal = _safe_float(scfg.get("holdout_calmar"))
                    cal_val = 1.2 if cal is None else cal
                    raw_magic = it.get("magic")
                    if raw_magic is None:
                        raw_magic = scfg.get("magic")
                    try:
                        magic_int = int(raw_magic or 0)
                    except (TypeError, ValueError):
                        magic_int = 0
                    return (
                        float(it["conviction_score"]),
                        1 if scfg.get("in_diversified_8") else 0,
                        cal_val,
                        -magic_int,
                    )

                ranked = sorted(scored, key=_sort_key, reverse=True)
                if record_event:
                    self.smart_stats["ranked_batches"] += 1
                    top = ranked[0]
                    top_cfg = top.get("strat_cfg") or {}
                    top_sym = clean_fx_symbol(
                        top.get("symbol") or top_cfg.get("symbol") or top.get("broker_sym") or ""
                    )
                    top_action = str(top.get("action") or "").strip().upper() or "SIGNAL"
                    top_strat = str(
                        top.get("strategy_name")
                        or top_cfg.get("name")
                        or top_cfg.get("strategy_id")
                        or ""
                    )
                    top_score = float(top["conviction_score"])
                    self.recent_smart_actions.append({
                        "timestamp_utc": _utc_now_iso(),
                        "symbol": top_sym,
                        "action": top_action,
                        "strategy_name": top_strat,
                        "rule_code": "SIGNAL_RANK",
                        "reason": (
                            f"Ranked {len(ranked)} simultaneous signals; "
                            f"#1 {top_sym} {top_action} score={top_score:.1f}"
                        ),
                        "details": {
                            "batch_size": len(ranked),
                            "top_symbol": top_sym,
                            "top_action": top_action,
                            "top_strategy": top_strat,
                            "top_score": top_score,
                            "ranked_order": [
                                {
                                    "symbol": clean_fx_symbol(
                                        c.get("symbol")
                                        or (c.get("strat_cfg") or {}).get("symbol")
                                        or c.get("broker_sym")
                                        or ""
                                    ),
                                    "action": str(c.get("action") or "").strip().upper(),
                                    "strategy_name": str(
                                        c.get("strategy_name")
                                        or (c.get("strat_cfg") or {}).get("name")
                                        or (c.get("strat_cfg") or {}).get("strategy_id")
                                        or ""
                                    ),
                                    "conviction_score": float(c.get("conviction_score", 0.0)),
                                }
                                for c in ranked[:10]
                            ],
                        },
                    })
                return ranked

            return scored

    def compute_smart_lot_scale(
        self,
        symbol: str,
        action: str,
        open_trades: List[Dict[str, Any]],
        record_event: bool = True,
        strategy_name: str = "",
    ) -> Dict[str, Any]:
        """Computes dynamic correlation & currency-load lot scale factor in [min_scale, 1.0]."""
        with self._lock:
            if (
                not bool(self.config.get("enabled", True))
                or not bool(self.config.get("enable_lot_tapering", True))
            ):
                return {
                    "lot_scale": 1.0,
                    "corr_scale": 1.0,
                    "ccy_scale": 1.0,
                    "max_aligned_corr": 0.0,
                    "peer_symbol": "",
                    "tapered": False,
                    "reason": "Tapering disabled",
                }

            clean_sym = clean_fx_symbol(symbol)
            cand_sign = direction_to_sign(action)
            if not clean_sym or cand_sign == 0:
                return {
                    "lot_scale": 1.0,
                    "corr_scale": 1.0,
                    "ccy_scale": 1.0,
                    "max_aligned_corr": 0.0,
                    "peer_symbol": "",
                    "tapered": False,
                    "reason": "No taper required",
                }

            action_str = "BUY" if cand_sign > 0 else "SELL"

            # 1. Correlation taper across distinct-symbol open trades
            corr_data = self.get_correlation_matrix()
            matrix = corr_data.get("matrix", {})
            cand_row = matrix.get(clean_sym, {})

            max_aligned_corr = 0.0
            best_peer = ""
            for trade in open_trades or []:
                meta = _parse_trade_meta(trade)
                open_sym = _extract_trade_symbol(trade, meta)
                open_sign = direction_to_sign(trade.get("direction"))
                if not open_sym or open_sym == clean_sym or open_sign == 0:
                    continue
                raw_r = cand_row.get(open_sym)
                if raw_r is None:
                    continue
                eff_corr = float(raw_r) * cand_sign * open_sign
                if eff_corr > max_aligned_corr:
                    max_aligned_corr = eff_corr
                    best_peer = open_sym

            start = float(self.config.get("corr_taper_start", 0.45))
            full = max(start + 1e-4, float(self.config.get("corr_taper_full", 0.75)))
            min_s = max(0.10, min(1.0, float(self.config.get("corr_taper_min_scale", 0.50))))

            if max_aligned_corr <= start:
                corr_scale = 1.0
            elif max_aligned_corr >= full:
                corr_scale = min_s
            else:
                corr_scale = 1.0 - ((max_aligned_corr - start) / (full - start)) * (1.0 - min_s)

            # 2. Currency net-cap edge taper (exempts risk-reducing hedges)
            cand_pair = decompose_fx_symbol(clean_sym)
            net_slots: Dict[str, int] = {}
            for trade in open_trades or []:
                meta = _parse_trade_meta(trade)
                t_sym = _extract_trade_symbol(trade, meta)
                t_pair = decompose_fx_symbol(t_sym)
                t_sign = direction_to_sign(trade.get("direction"))
                if t_pair is None or t_sign == 0:
                    continue
                t_base, t_quote = t_pair
                net_slots[t_base] = net_slots.get(t_base, 0) + t_sign
                net_slots[t_quote] = net_slots.get(t_quote, 0) - t_sign

            max_net = max(1, int(self.config.get("max_net_currency_slots", 3)))
            edge_s = max(0.10, min(1.0, float(self.config.get("ccy_cap_edge_scale", 0.75))))
            ccy_scale = 1.0
            ccy_reasons: List[str] = []
            if cand_pair is not None:
                for ccy, delta in ((cand_pair[0], cand_sign), (cand_pair[1], -cand_sign)):
                    cur_net = net_slots.get(ccy, 0)
                    new_net = cur_net + delta
                    if abs(new_net) >= max_net and abs(new_net) > abs(cur_net):
                        ccy_scale = edge_s
                        ccy_reasons.append(f"{ccy}={new_net:+d}/{max_net}")

            lot_scale = round(max(min_s, min(corr_scale, ccy_scale)), 4)
            tapered = bool(lot_scale < 0.999)

            if tapered:
                reason_parts: List[str] = []
                if corr_scale < 0.999 and best_peer:
                    reason_parts.append(f"eff r={max_aligned_corr:+.2f} vs {best_peer}")
                if ccy_reasons:
                    reason_parts.extend(ccy_reasons)
                reason = "; ".join(reason_parts) if reason_parts else f"Smart taper {lot_scale:.2f}x"
            else:
                if best_peer:
                    reason = f"Full 1.00x (eff r={max_aligned_corr:+.2f} vs {best_peer})"
                else:
                    reason = "Full 1.00x (uncorrelated / under cap)"

            if tapered and record_event:
                self.smart_stats["tapered_entries"] += 1
                self.recent_smart_actions.append({
                    "timestamp_utc": _utc_now_iso(),
                    "symbol": clean_sym,
                    "action": action_str,
                    "strategy_name": strategy_name,
                    "rule_code": "LOT_TAPER",
                    "reason": f"Scaled lot {lot_scale:.2f}x ({reason})",
                    "details": {
                        "lot_scale": lot_scale,
                        "corr_scale": round(corr_scale, 4),
                        "ccy_scale": round(ccy_scale, 4),
                        "max_aligned_corr": round(max_aligned_corr, 4),
                        "peer_symbol": best_peer,
                        "ccy_pressure": ccy_reasons,
                    },
                })

            return {
                "lot_scale": lot_scale,
                "corr_scale": round(corr_scale, 4),
                "ccy_scale": round(ccy_scale, 4),
                "max_aligned_corr": round(max_aligned_corr, 4),
                "peer_symbol": best_peer,
                "tapered": tapered,
                "reason": reason,
            }

    @staticmethod
    def _extract_candidate_fields(cand: Any) -> Dict[str, Any]:
        """Extracts normalized fields from a Trade dataclass or dictionary candidate."""
        is_dict = isinstance(cand, dict)

        def _get(attr: str, default: Any = None) -> Any:
            val = cand.get(attr, default) if is_dict else getattr(cand, attr, default)
            return default if val is None else val

        meta = _parse_trade_meta(cand) if is_dict else {}
        sym_raw = _get("symbol", "")
        if not sym_raw and is_dict:
            sym_raw = _extract_trade_symbol(cand, meta)
        c_sym = clean_fx_symbol(sym_raw)
        c_sign = direction_to_sign(_get("direction", 0))

        pips = _safe_float(_get("unrealized_pips"))
        if pips is None and is_dict:
            pips = _safe_float(cand.get("pnl_pips"))
        if pips is None:
            pips = 0.0

        ratio = _safe_float(_get("loss_depth_ratio"))
        if ratio is None and is_dict:
            pct = _extract_loss_depth_pct(cand, c_sym, meta)
            ratio = pct / 100.0
        if ratio is None:
            ratio = 0.0

        return {
            "symbol": c_sym,
            "sign": c_sign,
            "strategy_name": str(_get("strategy_name", "")),
            "trade_id": str(_get("trade_id", "")),
            "unrealized_pips": float(pips),
            "loss_depth_ratio": float(ratio),
        }

    def select_cluster_room_making_candidate(
        self,
        loss_50_candidates: List[Any],
        open_trades: List[Dict[str, Any]],
        incoming_symbol: str = "",
        incoming_action: str = "",
        record_event: bool = True,
    ) -> Any:
        """Selects the best >=50%-SL-loss candidate to cut, prioritizing overloaded cluster losers."""
        if not loss_50_candidates:
            return None

        if len(loss_50_candidates) == 1 or not bool(self.config.get("enable_cluster_room_making", True)):
            best_idx = min(
                range(len(loss_50_candidates)),
                key=lambda idx: (
                    self._extract_candidate_fields(loss_50_candidates[idx])["unrealized_pips"],
                    -self._extract_candidate_fields(loss_50_candidates[idx])["loss_depth_ratio"],
                    idx,
                ),
            )
            return loss_50_candidates[best_idx]

        with self._lock:
            exposure_rows = self.compute_currency_exposure(open_trades)
            ccy_map = {row["currency"]: row for row in exposure_rows}
            conflicts = self.compute_active_conflicts(open_trades)
            aligned_conflicts = [c for c in conflicts if c.get("relation") == "ALIGNED_RISK"]
            corr_data = self.get_correlation_matrix()
            matrix = corr_data.get("matrix", {})

            max_net = max(1, int(self.config.get("max_net_currency_slots", 3)))
            max_gross = max(1, int(self.config.get("max_gross_currency_slots", 5)))

            inc_sym = clean_fx_symbol(incoming_symbol)
            inc_sign = direction_to_sign(incoming_action)
            inc_pair = decompose_fx_symbol(inc_sym) if inc_sym else None
            inc_legs = (
                ((inc_pair[0], inc_sign), (inc_pair[1], -inc_sign))
                if (inc_pair is not None and inc_sign != 0)
                else ()
            )
            inc_matrix_row = matrix.get(inc_sym, {}) if inc_sym else {}

            scored_meta: List[Dict[str, Any]] = []
            best_idx = 0
            best_key: Optional[Tuple[int, int, float, float, int]] = None

            for idx, cand in enumerate(loss_50_candidates):
                info = self._extract_candidate_fields(cand)
                c_sym = info["symbol"]
                c_sign = info["sign"]
                c_dir = "BUY" if c_sign > 0 else ("SELL" if c_sign < 0 else "")
                c_pair = decompose_fx_symbol(c_sym) if c_sym else None
                c_legs = (
                    ((c_pair[0], c_sign), (c_pair[1], -c_sign))
                    if (c_pair is not None and c_sign != 0)
                    else ()
                )

                cluster_tier = 0
                triggers: List[str] = []

                for ccy, effect in c_legs:
                    row = ccy_map.get(ccy)
                    if not row:
                        continue
                    status = str(row.get("status", "OK"))
                    net = int(row.get("net_slots", 0))
                    gross = int(row.get("gross_slots", 0))
                    if status == "AT_CAP" and (
                        (net * effect > 0 and (abs(net) >= max_net or gross >= max_gross))
                        or (gross >= max_gross and net == 0)
                    ):
                        cluster_tier = max(cluster_tier, 2)
                        triggers.append(f"{ccy} AT_CAP ({net:+d}/{max_net})")
                    elif status == "WARN" and (
                        net * effect > 0 or (gross >= max_gross - 1 and net == 0)
                    ):
                        cluster_tier = max(cluster_tier, 1)
                        triggers.append(f"{ccy} WARN ({net:+d}/{max_net})")

                for cf in aligned_conflicts:
                    eff_c = float(cf.get("effective_corr", 0.0))
                    peer_lbl = ""
                    if cf.get("sym_a") == c_sym and cf.get("dir_a") == c_dir:
                        peer_lbl = f"{cf.get('sym_b')} {cf.get('dir_b')}"
                    elif cf.get("sym_b") == c_sym and cf.get("dir_b") == c_dir:
                        peer_lbl = f"{cf.get('sym_a')} {cf.get('dir_a')}"
                    if not peer_lbl:
                        continue
                    if eff_c >= 0.75:
                        cluster_tier = max(cluster_tier, 2)
                        triggers.append(f"HIGH r={eff_c:+.2f} vs {peer_lbl}")
                    elif eff_c >= 0.65:
                        cluster_tier = max(cluster_tier, 1)
                        triggers.append(f"MOD r={eff_c:+.2f} vs {peer_lbl}")

                helps_incoming = 0
                if inc_legs and c_legs:
                    c_leg_set = set(c_legs)
                    for inc_ccy, inc_eff in inc_legs:
                        row = ccy_map.get(inc_ccy)
                        if row and row.get("status") in ("WARN", "AT_CAP"):
                            if (inc_ccy, inc_eff) in c_leg_set:
                                helps_incoming = 1
                                break
                if helps_incoming == 0 and inc_sym and inc_sign != 0 and c_sym and c_sign != 0:
                    if c_sym == inc_sym and c_sign == inc_sign:
                        helps_incoming = 1
                    else:
                        raw_inc = inc_matrix_row.get(c_sym)
                        if raw_inc is not None and (float(raw_inc) * c_sign * inc_sign) >= 0.65:
                            helps_incoming = 1

                sort_key = (
                    cluster_tier,
                    helps_incoming,
                    round(info["loss_depth_ratio"], 6),
                    -info["unrealized_pips"],
                    -idx,
                )
                scored_meta.append({
                    **info,
                    "dir": c_dir,
                    "cluster_tier": cluster_tier,
                    "helps_incoming": helps_incoming,
                    "triggers": triggers,
                })
                if best_key is None or sort_key > best_key:
                    best_key = sort_key
                    best_idx = idx

            best_meta = scored_meta[best_idx]
            if best_meta["cluster_tier"] > 0 and record_event:
                self.smart_stats["cluster_room_cuts"] += 1
                inc_action_clean = "BUY" if inc_sign > 0 else ("SELL" if inc_sign < 0 else "")
                triggers_txt = ", ".join(best_meta["triggers"][:3])
                self.recent_smart_actions.append({
                    "timestamp_utc": _utc_now_iso(),
                    "symbol": best_meta["symbol"],
                    "action": best_meta["dir"],
                    "strategy_name": best_meta["strategy_name"],
                    "rule_code": "CLUSTER_ROOM_CUT",
                    "reason": (
                        f"Cut clustered loser {best_meta['symbol']} {best_meta['dir']} "
                        f"(tier={best_meta['cluster_tier']}, depth={best_meta['loss_depth_ratio'] * 100.0:.1f}% SL, "
                        f"{best_meta['unrealized_pips']:+.1f}p"
                        + (f", helps={inc_sym} {inc_action_clean}".rstrip() if best_meta["helps_incoming"] and inc_sym else "")
                        + (f"): {triggers_txt}" if triggers_txt else ")")
                    ),
                    "details": {
                        "trade_id": best_meta["trade_id"],
                        "cluster_tier": best_meta["cluster_tier"],
                        "helps_incoming": best_meta["helps_incoming"],
                        "loss_depth_pct": round(best_meta["loss_depth_ratio"] * 100.0, 1),
                        "unrealized_pips": round(best_meta["unrealized_pips"], 2),
                        "incoming_symbol": inc_sym,
                        "incoming_action": inc_action_clean,
                        "triggers": list(best_meta["triggers"]),
                    },
                })

            return loss_50_candidates[best_idx]

    def get_telemetry_snapshot(
        self,
        open_trades: List[Dict[str, Any]],
        symbols: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Returns complete live snapshot for bridge API and dashboard UI."""
        with self._lock:
            corr_matrix = self.get_correlation_matrix()
            exposure = self.compute_currency_exposure(open_trades, symbols=symbols)
            active_conflicts = self.compute_active_conflicts(open_trades)

            aligned_count = sum(
                1 for c in active_conflicts if c.get("relation") == "ALIGNED_RISK"
            )
            at_cap = [
                r["currency"] for r in exposure if r.get("status") == "AT_CAP"
            ]

            peak_currency: Optional[Dict[str, Any]] = None
            for r in exposure:
                if r.get("gross_slots", 0) > 0:
                    peak_currency = {
                        "currency": r["currency"],
                        "net_slots": r["net_slots"],
                        "gross_slots": r["gross_slots"],
                        "max_net_cap": r["max_net_cap"],
                        "status": r["status"],
                    }
                    break

            return {
                "correlation_matrix": corr_matrix,
                "currency_exposure": exposure,
                "correlation_guardrails": {
                    "enabled": bool(self.config.get("enabled", True)),
                    "config": dict(self.config),
                    "block_counts": dict(self.block_counts),
                    "total_blocks": int(sum(self.block_counts.values())),
                    "recent_blocks": [dict(b) for b in reversed(self.recent_blocks)],
                    "active_conflicts": active_conflicts,
                    "aligned_conflicts_count": aligned_count,
                    "at_cap_currencies": at_cap,
                    "peak_currency": peak_currency,
                    "smart_execution": {
                        "enabled": bool(
                            self.config.get("enabled", True)
                            and (
                                self.config.get("enable_signal_ranking", True)
                                or self.config.get("enable_lot_tapering", True)
                                or self.config.get("enable_cluster_room_making", True)
                            )
                        ),
                        "stats": dict(self.smart_stats),
                        "recent_actions": [
                            dict(a) for a in list(reversed(self.recent_smart_actions))[:25]
                        ],
                    },
                },
            }
