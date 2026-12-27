"""
Shared Strictly-Causal Indicator & Session Primitives (`ta_edge_sop/lib/indicators.py`).
======================================================================================
Consolidates core TA re-exports from `ta_edge_sop.ta_core` and causal primitives
used across `ta_edge_sop/swarm_families/` without lookahead.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda fn: fn

from ta_edge_sop.ta_core import (
    adx,
    atr,
    donchian_prev,
    ema,
    er as efficiency_ratio,
    rolling_std,
    rsi,
    sma,
)
from tick_engine.core.causal_bars import get_session_hours

HTF_REGIME_KEYS: Tuple[str, ...] = (
    "h4_bull",
    "h4_bear",
    "h4_not_strong_bear",
    "h4_not_strong_bull",
)

_SESSION_WINDOWS: Dict[str, Tuple[int, int]] = {
    "lon_ny": (6, 16),
    "london": (7, 15),
    "ny": (12, 20),
    "tokyo": (0, 8),
}


def bollinger(
    c: np.ndarray,
    p: int = 20,
    k: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Causal Bollinger Bands returning `(mid, upper, lower)`."""
    mid = sma(c, p)
    sd = rolling_std(c, p)
    return mid, mid + k * sd, mid - k * sd


def keltner(
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    ema_p: int = 20,
    atr_p: int = 14,
    mult: float = 1.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Causal Keltner Channel returning `(mid, upper, lower)`."""
    mid = ema(c, ema_p)
    a = atr(h, l, c, atr_p)
    return mid, mid + mult * a, mid - mult * a


def linreg_slope(x: np.ndarray, p: int = 20) -> np.ndarray:
    """Strictly causal rolling OLS slope over window `p` (`NaN` for `i < p - 1`)."""
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if p < 2 or n < p:
        return out
    t = np.arange(p, dtype=np.float64) - 0.5 * (p - 1.0)
    denom = float(np.sum(t * t))
    if denom <= 0.0:
        return out
    windows = np.lib.stride_tricks.sliding_window_view(arr, p)
    out[p - 1 :] = (windows @ t) / denom
    return out


def shift_past(x: np.ndarray, k: int = 1) -> np.ndarray:
    """Strictly causal lag shift (`out[i] = x[i - k]`, `NaN` for `i < k`)."""
    arr = np.asarray(x, dtype=np.float64)
    out = np.full(len(arr), np.nan, dtype=np.float64)
    if k == 0:
        out[:] = arr
    elif k > 0 and len(arr) > k:
        out[k:] = arr[:-k]
    return out


def zscore(series: np.ndarray, length: int) -> np.ndarray:
    """Causal rolling z-score `(series - sma) / std`."""
    arr = np.asarray(series, dtype=np.float64)
    if len(arr) == 0:
        return np.empty(0, dtype=np.float64)
    mu = sma(arr, length)
    sd = np.maximum(rolling_std(arr, length), 1e-12)
    return (arr - mu) / sd


def calc_ibs(h: np.ndarray, l: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Internal Bar Strength `(c - l) / max(h - l, 1e-12)`."""
    c_arr = np.asarray(c, dtype=np.float64)
    if len(c_arr) == 0:
        return np.empty(0, dtype=np.float64)
    h_arr = np.asarray(h, dtype=np.float64)
    l_arr = np.asarray(l, dtype=np.float64)
    return (c_arr - l_arr) / np.maximum(h_arr - l_arr, 1e-12)


def body_ratio(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
) -> np.ndarray:
    """Candle body-to-range ratio `|c - o| / max(h - l, 1e-12)`."""
    c_arr = np.asarray(c, dtype=np.float64)
    if len(c_arr) == 0:
        return np.empty(0, dtype=np.float64)
    o_arr = np.asarray(o, dtype=np.float64)
    h_arr = np.asarray(h, dtype=np.float64)
    l_arr = np.asarray(l, dtype=np.float64)
    return np.abs(c_arr - o_arr) / np.maximum(h_arr - l_arr, 1e-12)


@njit(cache=True)
def _kalman_1d_kernel(
    arr: np.ndarray,
    q_scale: float,
    r_arr: np.ndarray,
    has_r: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    n = len(arr)
    x_est = np.full(n, np.nan, dtype=np.float64)
    z_innov = np.full(n, np.nan, dtype=np.float64)

    initialized = False
    x = 0.0
    p_cov = -1.0
    last_r = 1e-12
    r_ewm = 0.0
    r_count = 0
    prev_y = 0.0
    qs = q_scale if q_scale > 0.0 else 0.0

    for t in range(n):
        y = arr[t]
        if not np.isfinite(y):
            continue

        if not initialized:
            if has_r:
                rv = r_arr[t]
                if not np.isfinite(rv):
                    continue
                r_cur = rv if rv > 1e-15 else 1e-15
                p_cov = r_cur
                last_r = r_cur
            else:
                p_cov = -1.0
            x = y
            prev_y = y
            x_est[t] = x
            z_innov[t] = 0.0
            initialized = True
            continue

        dy = 0.0
        if has_r:
            rv = r_arr[t]
            if np.isfinite(rv):
                r_cur = rv if rv > 1e-15 else 1e-15
            else:
                r_cur = last_r
            last_r = r_cur
        else:
            dy = y - prev_y
            dy2 = dy * dy
            if r_count == 0 or r_ewm <= 1e-30:
                r_cur = dy2 if dy2 > 1e-15 else 1e-15
            else:
                r_cur = r_ewm if r_ewm > 1e-15 else 1e-15
            if p_cov < 0.0:
                p_cov = r_cur

        # Prior prediction and innovation z-score BEFORE incorporating series[t]
        q_cur = qs * r_cur
        x_pred = x
        p_pred = p_cov + q_cur
        s_cur = p_pred + r_cur
        if s_cur < 1e-15:
            s_cur = 1e-15

        innov = y - x_pred
        z_innov[t] = innov / np.sqrt(s_cur)

        gain = p_pred / s_cur
        x = x_pred + gain * innov
        p_cov = (1.0 - gain) * p_pred
        x_est[t] = x
        prev_y = y

        if not has_r:
            r_count += 1
            alpha = 1.0 / float(r_count) if r_count < 20 else 0.05
            r_ewm = (1.0 - alpha) * r_ewm + alpha * (dy * dy)

    return x_est, z_innov


def kalman_1d(
    series: np.ndarray,
    q_scale: float = 0.005,
    r_var: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Strictly causal 1D random-walk Kalman filter returning `(x_est, z_innov)`.
    Computes `z_innov[t]` from `(x_{t-1}, P_{t-1})` before updating with `series[t]`,
    initializing on the first finite sample.
    """
    arr = np.ascontiguousarray(series, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    if r_var is not None:
        r_arr = np.ascontiguousarray(r_var, dtype=np.float64)
        if len(r_arr) != n:
            raise ValueError(f"r_var length {len(r_arr)} != series length {n}")
        return _kalman_1d_kernel(arr, float(q_scale), r_arr, True)
    return _kalman_1d_kernel(arr, float(q_scale), np.empty(0, dtype=np.float64), False)


def rolling_ou_halflife(
    series: np.ndarray,
    window: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Causal trailing Ornstein-Uhlenbeck OLS `(beta, halflife)` of
    `dy[t] = y[t] - y[t-1]` on `y[t-1]` over `window` pairs.
    """
    arr = np.asarray(series, dtype=np.float64)
    n = len(arr)
    w = int(window)
    beta = np.full(n, np.nan, dtype=np.float64)
    halflife = np.full(n, np.nan, dtype=np.float64)
    if n == 0 or w < 2 or n <= w:
        return beta, halflife

    y_lag = arr[:-1]
    dy = arr[1:] - arr[:-1]
    x_win = np.lib.stride_tricks.sliding_window_view(y_lag, w)
    d_win = np.lib.stride_tricks.sliding_window_view(dy, w)
    m = len(x_win)
    chunk = 8192

    with np.errstate(invalid="ignore", divide="ignore"):
        for start in range(0, m, chunk):
            end = min(start + chunk, m)
            xw = x_win[start:end]
            dw = d_win[start:end]
            valid_row = np.isfinite(xw).all(axis=1) & np.isfinite(dw).all(axis=1)
            xc = xw - xw.mean(axis=1, keepdims=True)
            dc = dw - dw.mean(axis=1, keepdims=True)
            sxx = np.einsum("ij,ij->i", xc, xc)
            sxd = np.einsum("ij,ij->i", xc, dc)
            ok = valid_row & (sxx > 1e-15)
            beta[w + start : w + end] = np.where(ok, sxd / np.where(ok, sxx, 1.0), np.nan)

    mr_mask = np.isfinite(beta) & (beta > -0.95) & (beta < -1e-4)
    safe_one_plus_beta = np.maximum(1.0 + np.where(mr_mask, beta, -0.5), 1e-4)
    halflife = np.where(mr_mask, -np.log(2.0) / np.log(safe_one_plus_beta), np.nan)
    return beta, halflife


def variance_ratio(
    c: np.ndarray,
    q: int = 4,
    window: int = 64,
) -> np.ndarray:
    """
    Causal Lo-MacKinlay variance ratio `Var(r_q, window) / max(q * Var(r_1, window), 1e-15)`
    using causal log returns `r_k[t] = ln(c[t] / c[t-k])`.
    """
    arr = np.asarray(c, dtype=np.float64)
    n = len(arr)
    q_int = int(q)
    w_int = int(window)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0 or q_int < 1 or w_int < 2:
        return out

    valid_c = np.isfinite(arr) & (arr > 0.0)
    log_c = np.full(n, np.nan, dtype=np.float64)
    log_c[valid_c] = np.log(arr[valid_c])

    r1 = np.full(n, np.nan, dtype=np.float64)
    if n > 1:
        r1[1:] = log_c[1:] - log_c[:-1]

    rq = np.full(n, np.nan, dtype=np.float64)
    if n > q_int:
        rq[q_int:] = log_c[q_int:] - log_c[:-q_int]

    var1 = pd.Series(r1, dtype=np.float64).rolling(w_int, min_periods=w_int).var(ddof=0).to_numpy(np.float64)
    varq = pd.Series(rq, dtype=np.float64).rolling(w_int, min_periods=w_int).var(ddof=0).to_numpy(np.float64)

    valid_vr = np.isfinite(var1) & np.isfinite(varq)
    out[valid_vr] = varq[valid_vr] / np.maximum(float(q_int) * var1[valid_vr], 1e-15)
    return out


def semivariance_ratio(
    c: np.ndarray,
    window: int = 32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Causal realized upside/downside semivariance `(up_sv, dn_sv, asym)` from
    trailing log returns `r`: `up_sv = mean(max(r, 0)^2)`, `dn_sv = mean(min(r, 0)^2)`,
    and `asym = (dn_sv - up_sv) / max(dn_sv + up_sv, 1e-15)`.
    """
    arr = np.asarray(c, dtype=np.float64)
    n = len(arr)
    w_int = int(window)
    if n == 0 or w_int < 1:
        return (
            np.full(n, np.nan, dtype=np.float64),
            np.full(n, np.nan, dtype=np.float64),
            np.full(n, np.nan, dtype=np.float64),
        )

    valid_c = np.isfinite(arr) & (arr > 0.0)
    log_c = np.full(n, np.nan, dtype=np.float64)
    log_c[valid_c] = np.log(arr[valid_c])

    r = np.full(n, np.nan, dtype=np.float64)
    if n > 1:
        r[1:] = log_c[1:] - log_c[:-1]

    valid_r = np.isfinite(r)
    pos2 = np.full(n, np.nan, dtype=np.float64)
    neg2 = np.full(n, np.nan, dtype=np.float64)
    pos2[valid_r] = np.maximum(r[valid_r], 0.0) ** 2
    neg2[valid_r] = np.minimum(r[valid_r], 0.0) ** 2

    up_sv = pd.Series(pos2, dtype=np.float64).rolling(w_int, min_periods=w_int).mean().to_numpy(np.float64)
    dn_sv = pd.Series(neg2, dtype=np.float64).rolling(w_int, min_periods=w_int).mean().to_numpy(np.float64)

    asym = np.full(n, np.nan, dtype=np.float64)
    valid_sv = np.isfinite(up_sv) & np.isfinite(dn_sv)
    asym[valid_sv] = (dn_sv[valid_sv] - up_sv[valid_sv]) / np.maximum(dn_sv[valid_sv] + up_sv[valid_sv], 1e-15)
    return up_sv, dn_sv, asym


def garman_klass_vol(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    window: int = 20,
) -> np.ndarray:
    """
    Causal rolling Garman-Klass range volatility: sqrt of trailing mean of
    `0.5 * ln(h/l)^2 - (2*ln(2) - 1) * ln(c/o)^2`, clamped `>= 0` before sqrt.
    """
    o_arr = np.asarray(o, dtype=np.float64)
    h_arr = np.asarray(h, dtype=np.float64)
    l_arr = np.asarray(l, dtype=np.float64)
    c_arr = np.asarray(c, dtype=np.float64)
    n = len(c_arr)
    w_int = int(window)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0 or w_int < 1:
        return out

    valid = (
        np.isfinite(o_arr) & np.isfinite(h_arr) & np.isfinite(l_arr) & np.isfinite(c_arr)
        & (o_arr > 0.0) & (h_arr > 0.0) & (l_arr > 0.0) & (c_arr > 0.0)
    )
    gk_var = np.full(n, np.nan, dtype=np.float64)
    if np.any(valid):
        ln_hl = np.log(h_arr[valid] / l_arr[valid])
        ln_co = np.log(c_arr[valid] / o_arr[valid])
        gk_var[valid] = 0.5 * (ln_hl ** 2) - (2.0 * np.log(2.0) - 1.0) * (ln_co ** 2)

    gk_mean = pd.Series(gk_var, dtype=np.float64).rolling(w_int, min_periods=w_int).mean().to_numpy(np.float64)
    valid_m = np.isfinite(gk_mean)
    out[valid_m] = np.sqrt(np.maximum(gk_mean[valid_m], 0.0))
    return out


def resolve_ts_ms(
    ctx: Dict[str, Any],
    ind: Dict[str, Any],
    n: int,
) -> Optional[np.ndarray]:
    """Resolves close timestamps in epoch milliseconds without lookahead."""
    for src in (ind, ctx):
        for key in ("cm", "close_time_ms"):
            val = src.get(key)
            if val is not None:
                arr = np.asarray(val, dtype=np.int64)
                if len(arr) == n:
                    return arr

    bars = ctx.get("bars")
    if bars is not None and len(bars) == n:
        if "close_time_ms" in bars:
            return bars["close_time_ms"].to_numpy(np.int64)
        if isinstance(bars.index, pd.DatetimeIndex):
            return bars.index.as_unit("ms").asi8.astype(np.int64)
    return None


def resolve_c_dow(
    ctx: Dict[str, Any],
    ind: Dict[str, Any],
    ts_ms: Optional[np.ndarray],
    n: int,
) -> np.ndarray:
    """Resolves bar-close day-of-week (`0=Mon..6=Sun`) causally."""
    for src in (ind, ctx):
        val = src.get("c_dow")
        if val is not None:
            arr = np.asarray(val, dtype=np.int8)
            if len(arr) == n:
                return arr

    bars = ctx.get("bars")
    if bars is not None and len(bars) == n and isinstance(bars.index, pd.DatetimeIndex):
        return bars.index.dayofweek.to_numpy(np.int8)
    if ts_ms is not None and len(ts_ms) == n:
        return pd.to_datetime(ts_ms, unit="ms").dayofweek.to_numpy(np.int8)
    return np.zeros(n, dtype=np.int8)


def resolve_dom(
    ctx: Dict[str, Any],
    ind: Dict[str, Any],
    ts_ms: Optional[np.ndarray],
    n: int,
) -> np.ndarray:
    """Resolves bar-close day-of-month (`1..31`, `int8`) causally."""
    if n <= 0:
        return np.empty(0, dtype=np.int8)

    for src in (ind, ctx):
        val = src.get("dom")
        if val is not None:
            arr = np.asarray(val, dtype=np.int8)
            if len(arr) == n:
                return arr

    bars = ctx.get("bars")
    if bars is not None and len(bars) == n and isinstance(bars.index, pd.DatetimeIndex):
        return bars.index.day.fillna(1).to_numpy(np.int8)

    ts_arr = ts_ms if (ts_ms is not None and len(ts_ms) == n) else resolve_ts_ms(ctx, ind, n)
    if ts_arr is not None and len(ts_arr) == n:
        return pd.to_datetime(ts_arr, unit="ms").day.fillna(1).to_numpy(np.int8)
    return np.ones(n, dtype=np.int8)


def resolve_session_hours(
    ctx: Dict[str, Any],
    ind: Dict[str, Any],
    ts_ms: Optional[np.ndarray],
    tf_min: int,
    n: int,
) -> np.ndarray:
    """Resolves bar-open UTC hour (`0..23`) causally."""
    for src in (ind, ctx):
        val = src.get("o_hr")
        if val is not None:
            arr = np.asarray(val, dtype=np.int8)
            if len(arr) == n:
                return arr

    bars = ctx.get("bars")
    if bars is not None and len(bars) == n and isinstance(bars.index, pd.DatetimeIndex):
        return get_session_hours(bars, tf_min).astype(np.int8)
    if ts_ms is not None and len(ts_ms) == n:
        open_dt = pd.to_datetime(ts_ms, unit="ms") - pd.Timedelta(minutes=tf_min)
        return open_dt.hour.to_numpy(np.int8)
    return np.zeros(n, dtype=np.int8)


def session_mask(o_hr: np.ndarray, sess: str) -> np.ndarray:
    """Returns bar-open-hour boolean mask for `lon_ny`, `london`, `ny`, `tokyo`, or `all_clean`."""
    hr = np.asarray(o_hr)
    bounds = _SESSION_WINDOWS.get(sess)
    if bounds is None:
        return np.ones(len(hr), dtype=bool)
    lo, hi = bounds
    return (hr >= lo) & (hr <= hi)


def weekly_open_series(
    o: np.ndarray,
    c_dow: np.ndarray,
    ts_ms: Optional[np.ndarray],
    two_days_ms: int = 2 * 86_400_000,
) -> np.ndarray:
    """
    Computes strictly causal weekly open price from bar opens `o` using
    bar-to-bar `dow < prev_dow | diff_ts > two_days_ms` boundary transitions.
    """
    o_arr = np.asarray(o, dtype=np.float64)
    n = len(o_arr)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    dow = np.asarray(c_dow, dtype=np.int8)
    new_wk = np.zeros(n, dtype=bool)
    new_wk[0] = True
    if n > 1:
        dow_drop = dow[1:] < dow[:-1]
        if ts_ms is not None and len(ts_ms) == n:
            ts_arr = np.asarray(ts_ms, dtype=np.int64)
            new_wk[1:] = dow_drop | ((ts_arr[1:] - ts_arr[:-1]) > two_days_ms)
        else:
            new_wk[1:] = dow_drop

    return (
        pd.Series(np.where(new_wk, o_arr, np.nan), dtype=np.float64)
        .ffill()
        .to_numpy(np.float64)
    )


def ensure_base_ind(
    ctx: Dict[str, Any],
    ind: Dict[str, Any],
    htf_keys: Tuple[str, ...] = HTF_REGIME_KEYS,
) -> None:
    """Populates missing base causal arrays onto `ind` from `ctx` safely (handles `n == 0`)."""
    bars = ctx.get("bars")
    for key, col in (("o", "open"), ("h", "high"), ("l", "low"), ("c", "close")):
        if key not in ind:
            src = ctx[key] if key in ctx else bars[col]
            ind[key] = np.asarray(src, dtype=np.float64)

    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    n = len(c)
    tf_min = int(ind.get("tf", ctx.get("tf", 120)))
    ind.setdefault("n", int(ctx.get("n", n)))
    ind.setdefault("tf", tf_min)

    if n == 0:
        empty_f = np.empty(0, dtype=np.float64)
        empty_b = np.zeros(0, dtype=bool)
        empty_i = np.empty(0, dtype=np.int8)
        ind.setdefault("atr14", empty_f)
        ind.setdefault("ibs", empty_f)
        ind.setdefault("vol", empty_f)
        ind.setdefault("o_hr", empty_i)
        ind.setdefault("c_dow", empty_i)
        ind.setdefault("dom", empty_i)
        ind.setdefault("h4_adx14", empty_f)
        for reg_key in htf_keys:
            ind.setdefault(reg_key, empty_b)
        return

    ts_ms = resolve_ts_ms(ctx, ind, n)
    if "c_dow" not in ind:
        ind["c_dow"] = resolve_c_dow(ctx, ind, ts_ms, n)
    if "dom" not in ind:
        ind["dom"] = resolve_dom(ctx, ind, ts_ms, n)
    if "o_hr" not in ind:
        ind["o_hr"] = resolve_session_hours(ctx, ind, ts_ms, tf_min, n)
    if "atr14" not in ind:
        ind["atr14"] = atr(h, l, c, 14)
    if "ibs" not in ind:
        ind["ibs"] = calc_ibs(h, l, c)
    if "vol" not in ind:
        ind["vol"] = resolve_vol(ctx, ind, n)
    if "h4_adx14" not in ind:
        ind["h4_adx14"] = np.asarray(
            ctx.get("h4_adx14", np.full(n, 20.0, dtype=np.float64)),
            dtype=np.float64,
        )

    for reg_key in htf_keys:
        if reg_key not in ind:
            ind[reg_key] = (
                np.asarray(ctx[reg_key], dtype=bool)
                if reg_key in ctx
                else np.ones(n, dtype=bool)
            )


def resolve_vol(
    ctx: Dict[str, Any],
    ind: Dict[str, Any],
    n: int,
) -> np.ndarray:
    """Resolves strictly causal bar volume (`ind['vol']`, `ctx['vol']`, or `bars`), falling back to ones."""
    if n <= 0:
        return np.empty(0, dtype=np.float64)

    for src in (ind, ctx):
        val = src.get("vol")
        if val is not None:
            arr = np.asarray(val, dtype=np.float64)
            if len(arr) == n:
                return arr

    bars = ctx.get("bars")
    if bars is not None and len(bars) == n:
        for col in ("vol", "volume", "tick_count"):
            if col in bars:
                val = bars[col]
                if val is not None:
                    arr = np.asarray(val, dtype=np.float64)
                    if len(arr) == n and np.any(np.isfinite(arr) & (arr > 0.0)):
                        return arr

    return np.ones(n, dtype=np.float64)


def wma(x: np.ndarray, p: int) -> np.ndarray:
    """Strictly causal Weighted Moving Average over window `p` (`NaN` before `p-1` or on non-finite window)."""
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    p_int = int(p)
    out = np.full(n, np.nan, dtype=np.float64)
    if p_int < 1 or n < p_int:
        return out
    if p_int == 1:
        return np.where(np.isfinite(arr), arr, np.nan)

    weights = np.arange(1, p_int + 1, dtype=np.float64)
    denom = float(p_int * (p_int + 1)) * 0.5
    windows = np.lib.stride_tricks.sliding_window_view(arr, p_int)
    m = len(windows)
    chunk = 8192
    for start in range(0, m, chunk):
        end = min(start + chunk, m)
        w = windows[start:end]
        fin = np.isfinite(w)
        valid = fin.all(axis=1)
        safe_w = np.where(fin, w, 0.0)
        vals = (safe_w @ weights) / denom
        out[p_int - 1 + start : p_int - 1 + end] = np.where(valid, vals, np.nan)
    return out


def hma(x: np.ndarray, p: int) -> np.ndarray:
    """Strictly causal Hull Moving Average."""
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    p_int = int(p)
    if p_int < 1:
        return np.full(n, np.nan, dtype=np.float64)
    half_p = max(2, p_int // 2)
    sqrt_p = max(2, int(round(np.sqrt(float(p_int)))))
    raw = 2.0 * wma(arr, half_p) - wma(arr, p_int)
    return wma(raw, sqrt_p)


@njit(cache=True)
def _kama_kernel(
    c: np.ndarray,
    er_p: int,
    fast_sc: float,
    slow_sc: float,
) -> np.ndarray:
    n = len(c)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0 or er_p < 1 or n < er_p:
        return out

    fin_cnt = 0
    prev_kama = 0.0
    has_prev = False
    sc_diff = fast_sc - slow_sc

    for i in range(n):
        v = c[i]
        if not np.isfinite(v):
            fin_cnt = 0
            has_prev = False
            continue

        fin_cnt += 1
        if fin_cnt < er_p:
            continue
        if not has_prev:
            prev_kama = v
            out[i] = prev_kama
            has_prev = True
            continue

        net = abs(v - c[i - er_p])
        path = 0.0
        for j in range(i - er_p + 1, i + 1):
            path += abs(c[j] - c[j - 1])
        eff = net / path if path > 1e-12 else 0.0
        sc = eff * sc_diff + slow_sc
        sc2 = sc * sc
        prev_kama = prev_kama + sc2 * (v - prev_kama)
        out[i] = prev_kama

    return out


def kama(
    c: np.ndarray,
    er_p: int = 10,
    fast: int = 2,
    slow: int = 30,
) -> np.ndarray:
    """Strictly causal Kaufman Adaptive Moving Average (`@njit(cache=True)`)."""
    arr = np.ascontiguousarray(c, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    er_int = int(er_p)
    fast_int = int(fast)
    slow_int = int(slow)
    if er_int < 1 or fast_int < 1 or slow_int < 1 or n < er_int:
        return np.full(n, np.nan, dtype=np.float64)
    fast_sc = 2.0 / float(fast_int + 1)
    slow_sc = 2.0 / float(slow_int + 1)
    return _kama_kernel(arr, er_int, fast_sc, slow_sc)


@njit(cache=True)
def _vidya_kernel(
    c: np.ndarray,
    alpha: float,
    cmo_p: int,
) -> np.ndarray:
    n = len(c)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0 or cmo_p < 1 or n < cmo_p:
        return out

    fin_cnt = 0
    prev_vidya = 0.0
    has_prev = False

    for i in range(n):
        v = c[i]
        if not np.isfinite(v):
            fin_cnt = 0
            has_prev = False
            continue

        fin_cnt += 1
        if fin_cnt < cmo_p:
            continue
        if not has_prev:
            prev_vidya = v
            out[i] = prev_vidya
            has_prev = True
            continue

        up_sum = 0.0
        dn_sum = 0.0
        for j in range(i - cmo_p + 1, i + 1):
            d = c[j] - c[j - 1]
            if d > 0.0:
                up_sum += d
            elif d < 0.0:
                dn_sum -= d
        denom = up_sum + dn_sum
        cmo_abs = abs(up_sum - dn_sum) / denom if denom > 1e-12 else 0.0
        sc = alpha * cmo_abs
        prev_vidya = sc * v + (1.0 - sc) * prev_vidya
        out[i] = prev_vidya

    return out


def vidya(
    c: np.ndarray,
    p: int = 14,
    cmo_p: int = 9,
) -> np.ndarray:
    """Strictly causal Variable Index Dynamic Average using CMO (`@njit(cache=True)`)."""
    arr = np.ascontiguousarray(c, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    p_int = int(p)
    cmo_int = int(cmo_p)
    if p_int < 1 or cmo_int < 1 or n < cmo_int:
        return np.full(n, np.nan, dtype=np.float64)
    alpha = 2.0 / float(p_int + 1)
    return _vidya_kernel(arr, alpha, cmo_int)


@njit(cache=True)
def _psar_kernel(
    h: np.ndarray,
    l: np.ndarray,
    af_start: float,
    af_step: float,
    af_max: float,
) -> Tuple[np.ndarray, np.ndarray]:
    n = len(h)
    sar_val = np.full(n, np.nan, dtype=np.float64)
    sar_dir = np.zeros(n, dtype=np.int8)
    if n == 0:
        return sar_val, sar_dir

    initialized = False
    cur_dir = np.int8(1)
    cur_sar = 0.0
    ep = 0.0
    af = af_start
    prev_h1 = 0.0
    prev_l1 = 0.0
    has_prev2 = False
    prev_h2 = 0.0
    prev_l2 = 0.0

    for i in range(n):
        hi = h[i]
        lo = l[i]
        if not (np.isfinite(hi) and np.isfinite(lo)):
            initialized = False
            has_prev2 = False
            continue

        if not initialized:
            cur_dir = np.int8(1)
            cur_sar = lo
            ep = hi
            af = af_start
            sar_val[i] = cur_sar
            sar_dir[i] = cur_dir
            prev_h1 = hi
            prev_l1 = lo
            has_prev2 = False
            initialized = True
            continue

        cand_sar = cur_sar + af * (ep - cur_sar)
        if cur_dir == 1:
            if cand_sar > prev_l1:
                cand_sar = prev_l1
            if has_prev2 and cand_sar > prev_l2:
                cand_sar = prev_l2
            if lo < cand_sar:
                cur_dir = np.int8(-1)
                cur_sar = ep if ep >= hi else hi
                ep = lo
                af = af_start
            else:
                cur_sar = cand_sar
                if hi > ep:
                    ep = hi
                    af = af + af_step
                    if af > af_max:
                        af = af_max
        else:
            if cand_sar < prev_h1:
                cand_sar = prev_h1
            if has_prev2 and cand_sar < prev_h2:
                cand_sar = prev_h2
            if hi > cand_sar:
                cur_dir = np.int8(1)
                cur_sar = ep if ep <= lo else lo
                ep = hi
                af = af_start
            else:
                cur_sar = cand_sar
                if lo < ep:
                    ep = lo
                    af = af + af_step
                    if af > af_max:
                        af = af_max

        sar_val[i] = cur_sar
        sar_dir[i] = cur_dir
        prev_h2 = prev_h1
        prev_l2 = prev_l1
        has_prev2 = True
        prev_h1 = hi
        prev_l1 = lo

    return sar_val, sar_dir


def psar(
    h: np.ndarray,
    l: np.ndarray,
    af_start: float = 0.02,
    af_step: float = 0.02,
    af_max: float = 0.20,
) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly causal bar-by-bar Parabolic SAR returning `(sar_val, sar_dir)` (`int8` `+1`/`-1`)."""
    h_arr = np.ascontiguousarray(h, dtype=np.float64)
    l_arr = np.ascontiguousarray(l, dtype=np.float64)
    n = len(h_arr)
    if len(l_arr) != n:
        raise ValueError(f"l length {len(l_arr)} != h length {n}")
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int8)
    return _psar_kernel(h_arr, l_arr, float(af_start), float(af_step), float(af_max))


@njit(cache=True)
def _aroon_kernel(
    h: np.ndarray,
    l: np.ndarray,
    p: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(h)
    up = np.full(n, np.nan, dtype=np.float64)
    dn = np.full(n, np.nan, dtype=np.float64)
    osc = np.full(n, np.nan, dtype=np.float64)
    if n == 0 or p < 1 or n <= p:
        return up, dn, osc

    p_f = float(p)
    for i in range(p, n):
        ok_h = True
        max_val = -np.inf
        max_idx = i - p
        ok_l = True
        min_val = np.inf
        min_idx = i - p
        for j in range(i - p, i + 1):
            hj = h[j]
            if not np.isfinite(hj):
                ok_h = False
            elif hj >= max_val:
                max_val = hj
                max_idx = j
            lj = l[j]
            if not np.isfinite(lj):
                ok_l = False
            elif lj <= min_val:
                min_val = lj
                min_idx = j

        if ok_h:
            up[i] = 100.0 * float(p - (i - max_idx)) / p_f
        if ok_l:
            dn[i] = 100.0 * float(p - (i - min_idx)) / p_f
        if ok_h and ok_l:
            osc[i] = up[i] - dn[i]

    return up, dn, osc


def aroon(
    h: np.ndarray,
    l: np.ndarray,
    p: int = 25,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal Aroon `(aroon_up, aroon_dn, aroon_osc)` over `[i-p .. i]` (`@njit(cache=True)`)."""
    h_arr = np.ascontiguousarray(h, dtype=np.float64)
    l_arr = np.ascontiguousarray(l, dtype=np.float64)
    n = len(h_arr)
    if len(l_arr) != n:
        raise ValueError(f"l length {len(l_arr)} != h length {n}")
    if n == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )
    p_int = int(p)
    if p_int < 1 or n <= p_int:
        return (
            np.full(n, np.nan, dtype=np.float64),
            np.full(n, np.nan, dtype=np.float64),
            np.full(n, np.nan, dtype=np.float64),
        )
    return _aroon_kernel(h_arr, l_arr, p_int)


def vortex(
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    p: int = 14,
) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly causal Vortex Indicator `(vi_plus, vi_minus)` over rolling window `p`."""
    h_arr = np.asarray(h, dtype=np.float64)
    l_arr = np.asarray(l, dtype=np.float64)
    c_arr = np.asarray(c, dtype=np.float64)
    n = len(c_arr)
    if len(h_arr) != n or len(l_arr) != n:
        raise ValueError("h, l, c arrays must have equal length")
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    p_int = int(p)
    if p_int < 1 or n <= p_int:
        return np.full(n, np.nan, dtype=np.float64), np.full(n, np.nan, dtype=np.float64)

    vm_plus = np.full(n, np.nan, dtype=np.float64)
    vm_minus = np.full(n, np.nan, dtype=np.float64)
    tr = np.full(n, np.nan, dtype=np.float64)

    fin_hlc = np.isfinite(h_arr) & np.isfinite(l_arr) & np.isfinite(c_arr)
    fin_pair = fin_hlc[1:] & fin_hlc[:-1]
    vmp_raw = np.abs(h_arr[1:] - l_arr[:-1])
    vmm_raw = np.abs(l_arr[1:] - h_arr[:-1])
    tr_raw = np.maximum(
        h_arr[1:] - l_arr[1:],
        np.maximum(np.abs(h_arr[1:] - c_arr[:-1]), np.abs(l_arr[1:] - c_arr[:-1])),
    )
    vm_plus[1:] = np.where(fin_pair, vmp_raw, np.nan)
    vm_minus[1:] = np.where(fin_pair, vmm_raw, np.nan)
    tr[1:] = np.where(fin_pair, tr_raw, np.nan)

    sum_vmp = pd.Series(vm_plus, dtype=np.float64).rolling(p_int, min_periods=p_int).sum().to_numpy(np.float64)
    sum_vmm = pd.Series(vm_minus, dtype=np.float64).rolling(p_int, min_periods=p_int).sum().to_numpy(np.float64)
    sum_tr = pd.Series(tr, dtype=np.float64).rolling(p_int, min_periods=p_int).sum().to_numpy(np.float64)

    vi_plus = np.full(n, np.nan, dtype=np.float64)
    vi_minus = np.full(n, np.nan, dtype=np.float64)
    valid_p = np.isfinite(sum_vmp) & np.isfinite(sum_tr)
    valid_m = np.isfinite(sum_vmm) & np.isfinite(sum_tr)
    vi_plus[valid_p] = sum_vmp[valid_p] / np.maximum(sum_tr[valid_p], 1e-12)
    vi_minus[valid_m] = sum_vmm[valid_m] / np.maximum(sum_tr[valid_m], 1e-12)
    return vi_plus, vi_minus


def choppiness_index(
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    p: int = 14,
) -> np.ndarray:
    """Strictly causal Choppiness Index `100 * log10(sum(TR, p) / max(hh - ll, 1e-12)) / log10(p)`."""
    h_arr = np.asarray(h, dtype=np.float64)
    l_arr = np.asarray(l, dtype=np.float64)
    c_arr = np.asarray(c, dtype=np.float64)
    n = len(c_arr)
    if len(h_arr) != n or len(l_arr) != n:
        raise ValueError("h, l, c arrays must have equal length")
    if n == 0:
        return np.empty(0, dtype=np.float64)
    p_int = int(p)
    out = np.full(n, np.nan, dtype=np.float64)
    if p_int < 2 or n < p_int:
        return out

    pc = np.empty(n, dtype=np.float64)
    pc[0] = c_arr[0]
    if n > 1:
        pc[1:] = c_arr[:-1]

    fin_tr = np.isfinite(h_arr) & np.isfinite(l_arr) & np.isfinite(pc)
    tr = np.full(n, np.nan, dtype=np.float64)
    if np.any(fin_tr):
        tr[fin_tr] = np.maximum(
            h_arr[fin_tr] - l_arr[fin_tr],
            np.maximum(np.abs(h_arr[fin_tr] - pc[fin_tr]), np.abs(l_arr[fin_tr] - pc[fin_tr])),
        )

    h_clean = np.where(np.isfinite(h_arr), h_arr, np.nan)
    l_clean = np.where(np.isfinite(l_arr), l_arr, np.nan)

    sum_tr = pd.Series(tr, dtype=np.float64).rolling(p_int, min_periods=p_int).sum().to_numpy(np.float64)
    hh = pd.Series(h_clean, dtype=np.float64).rolling(p_int, min_periods=p_int).max().to_numpy(np.float64)
    ll = pd.Series(l_clean, dtype=np.float64).rolling(p_int, min_periods=p_int).min().to_numpy(np.float64)

    valid = np.isfinite(sum_tr) & np.isfinite(hh) & np.isfinite(ll)
    if np.any(valid):
        ratio = np.maximum(sum_tr[valid], 1e-12) / np.maximum(hh[valid] - ll[valid], 1e-12)
        out[valid] = 100.0 * np.log10(ratio) / np.log10(float(p_int))
    return out


@njit(cache=True)
def _ehlers_supersmoother_kernel(
    x: np.ndarray,
    c1: float,
    c2: float,
    c3: float,
) -> np.ndarray:
    n = len(x)
    out = np.full(n, np.nan, dtype=np.float64)
    seen = 0
    x_prev = 0.0
    ss1 = 0.0
    ss2 = 0.0

    for i in range(n):
        v = x[i]
        if not np.isfinite(v):
            seen = 0
            continue

        seen += 1
        if seen == 1:
            out[i] = v
            x_prev = v
            ss1 = v
            ss2 = v
        else:
            ss_cur = c1 * 0.5 * (v + x_prev) + c2 * ss1 + c3 * ss2
            out[i] = ss_cur
            x_prev = v
            ss2 = ss1
            ss1 = ss_cur

    return out


def ehlers_supersmoother(x: np.ndarray, p: int = 10) -> np.ndarray:
    """Strictly causal 2-pole Butterworth Ehlers SuperSmoother filter (`@njit(cache=True)`)."""
    arr = np.ascontiguousarray(x, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    p_int = int(p)
    if p_int < 1:
        return np.full(n, np.nan, dtype=np.float64)

    arg = np.sqrt(2.0) * np.pi / float(p_int)
    a1 = float(np.exp(-arg))
    b1 = float(2.0 * a1 * np.cos(arg))
    c2 = b1
    c3 = -(a1 * a1)
    c1 = 1.0 - c2 - c3
    return _ehlers_supersmoother_kernel(arr, c1, c2, c3)


@njit(cache=True)
def _ehlers_fisher_kernel(
    h: np.ndarray,
    l: np.ndarray,
    p: int,
) -> Tuple[np.ndarray, np.ndarray]:
    n = len(h)
    fisher = np.full(n, np.nan, dtype=np.float64)
    fisher_sig = np.full(n, np.nan, dtype=np.float64)
    if n == 0 or p < 1 or n < p:
        return fisher, fisher_sig

    prev_val = 0.0
    prev_fish = 0.0

    for i in range(p - 1, n):
        ok = True
        hh = -np.inf
        ll = np.inf
        for j in range(i - p + 1, i + 1):
            hj = h[j]
            lj = l[j]
            if not (np.isfinite(hj) and np.isfinite(lj)):
                ok = False
                break
            if hj > hh:
                hh = hj
            if lj < ll:
                ll = lj

        if not ok:
            prev_val = 0.0
            prev_fish = 0.0
            continue

        hl2 = 0.5 * (h[i] + l[i])
        rng = hh - ll
        if rng < 1e-12:
            rng = 1e-12
        val = 0.33 * 2.0 * ((hl2 - ll) / rng - 0.5) + 0.67 * prev_val
        if val > 0.999:
            val = 0.999
        elif val < -0.999:
            val = -0.999

        fish = 0.5 * np.log((1.0 + val) / (1.0 - val)) + 0.5 * prev_fish
        fisher[i] = fish
        prev_val = val
        prev_fish = fish

    if n > 1:
        for i in range(1, n):
            fisher_sig[i] = fisher[i - 1]

    return fisher, fisher_sig


def ehlers_fisher(
    h: np.ndarray,
    l: np.ndarray,
    p: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly causal Ehlers Fisher Transform returning `(fisher, fisher_sig)` (`@njit(cache=True)`)."""
    h_arr = np.ascontiguousarray(h, dtype=np.float64)
    l_arr = np.ascontiguousarray(l, dtype=np.float64)
    n = len(h_arr)
    if len(l_arr) != n:
        raise ValueError(f"l length {len(l_arr)} != h length {n}")
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    p_int = int(p)
    if p_int < 1 or n < p_int:
        return np.full(n, np.nan, dtype=np.float64), np.full(n, np.nan, dtype=np.float64)
    return _ehlers_fisher_kernel(h_arr, l_arr, p_int)


def trix(
    c: np.ndarray,
    p: int = 15,
    sig_p: int = 9,
) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly causal TRIX `(trix_line, trix_sig)` (triple EMA 1-bar pct-change * 10000 + EMA signal)."""
    arr = np.asarray(c, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    p_int = int(p)
    sig_int = int(sig_p)
    if p_int < 1 or sig_int < 1:
        return np.full(n, np.nan, dtype=np.float64), np.full(n, np.nan, dtype=np.float64)

    e1 = ema(arr, p_int)
    e2 = ema(e1, p_int)
    e3 = ema(e2, p_int)
    prev_e3 = shift_past(e3, 1)

    trix_line = np.full(n, np.nan, dtype=np.float64)
    valid = np.isfinite(e3) & np.isfinite(prev_e3)
    if np.any(valid):
        pv = prev_e3[valid]
        denom = np.where(np.abs(pv) >= 1e-12, pv, np.where(pv < 0.0, -1e-12, 1e-12))
        trix_line[valid] = (e3[valid] - pv) / denom * 10000.0
    trix_sig = ema(trix_line, sig_int)
    return trix_line, trix_sig


def roc(c: np.ndarray, p: int = 12) -> np.ndarray:
    """Strictly causal Rate of Change `100 * (c - c[i-p]) / max(|c[i-p]|, 1e-12)`."""
    arr = np.asarray(c, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    p_int = int(p)
    out = np.full(n, np.nan, dtype=np.float64)
    if p_int < 1 or n <= p_int:
        return out
    prev = shift_past(arr, p_int)
    valid = np.isfinite(arr) & np.isfinite(prev)
    if np.any(valid):
        out[valid] = 100.0 * (arr[valid] - prev[valid]) / np.maximum(np.abs(prev[valid]), 1e-12)
    return out


def stoch_rsi(
    c: np.ndarray,
    rsi_p: int = 14,
    stoch_p: int = 14,
    smooth_k: int = 3,
    smooth_d: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly causal Stochastic RSI returning `(sk, sd)` in `[0, 100]`."""
    arr = np.asarray(c, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    rp = int(rsi_p)
    sp = int(stoch_p)
    sk_p = int(smooth_k)
    sd_p = int(smooth_d)
    if rp < 1 or sp < 1 or sk_p < 1 or sd_p < 1:
        return np.full(n, np.nan, dtype=np.float64), np.full(n, np.nan, dtype=np.float64)

    r = rsi(arr, rp)
    s_r = pd.Series(r, dtype=np.float64)
    hh = s_r.rolling(sp, min_periods=sp).max().to_numpy(np.float64)
    ll = s_r.rolling(sp, min_periods=sp).min().to_numpy(np.float64)

    raw = np.full(n, np.nan, dtype=np.float64)
    valid = np.isfinite(r) & np.isfinite(hh) & np.isfinite(ll)
    if np.any(valid):
        raw[valid] = np.clip(
            100.0 * (r[valid] - ll[valid]) / np.maximum(hh[valid] - ll[valid], 1e-12),
            0.0,
            100.0,
        )

    sk = pd.Series(raw, dtype=np.float64).rolling(sk_p, min_periods=sk_p).mean().to_numpy(np.float64)
    sd = pd.Series(sk, dtype=np.float64).rolling(sd_p, min_periods=sd_p).mean().to_numpy(np.float64)
    sk = np.where(np.isfinite(sk), np.clip(sk, 0.0, 100.0), np.nan)
    sd = np.where(np.isfinite(sd), np.clip(sd, 0.0, 100.0), np.nan)
    return sk, sd


def awesome_osc(h: np.ndarray, l: np.ndarray) -> np.ndarray:
    """Strictly causal Awesome Oscillator `sma(hl2, 5) - sma(hl2, 34)`."""
    h_arr = np.asarray(h, dtype=np.float64)
    l_arr = np.asarray(l, dtype=np.float64)
    n = len(h_arr)
    if len(l_arr) != n:
        raise ValueError(f"l length {len(l_arr)} != h length {n}")
    if n == 0:
        return np.empty(0, dtype=np.float64)
    hl2 = 0.5 * (h_arr + l_arr)
    return sma(hl2, 5) - sma(hl2, 34)


def alligator(
    h: np.ndarray,
    l: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Strictly causal Bill Williams Alligator `(jaw, teeth, lips)` using Wilder SMMA
    lagged strictly into the past (`shift_past` 8, 5, 3 — zero future shifts).
    """
    h_arr = np.asarray(h, dtype=np.float64)
    l_arr = np.asarray(l, dtype=np.float64)
    n = len(h_arr)
    if len(l_arr) != n:
        raise ValueError(f"l length {len(l_arr)} != h length {n}")
    if n == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )
    hl2 = pd.Series(0.5 * (h_arr + l_arr), dtype=np.float64)
    smma_13 = hl2.ewm(alpha=1.0 / 13.0, adjust=False, min_periods=13).mean().to_numpy(np.float64)
    smma_8 = hl2.ewm(alpha=1.0 / 8.0, adjust=False, min_periods=8).mean().to_numpy(np.float64)
    smma_5 = hl2.ewm(alpha=1.0 / 5.0, adjust=False, min_periods=5).mean().to_numpy(np.float64)
    return shift_past(smma_13, 8), shift_past(smma_8, 5), shift_past(smma_5, 3)


def linreg_channel(
    c: np.ndarray,
    p: int = 20,
    k: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Strictly causal rolling OLS linear regression channel `(mid, upper, lower, r2)`
    evaluated at endpoint `i`, residual std * `k` bands, and `r2` in `[0.0, 1.0]`.
    """
    arr = np.asarray(c, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )
    p_int = int(p)
    k_f = float(k)
    mid = np.full(n, np.nan, dtype=np.float64)
    upper = np.full(n, np.nan, dtype=np.float64)
    lower = np.full(n, np.nan, dtype=np.float64)
    r2 = np.full(n, np.nan, dtype=np.float64)
    if p_int < 2 or n < p_int:
        return mid, upper, lower, r2

    xc = np.arange(p_int, dtype=np.float64) - 0.5 * float(p_int - 1)
    sxx = float(np.sum(xc * xc))
    end_x = 0.5 * float(p_int - 1)
    windows = np.lib.stride_tricks.sliding_window_view(arr, p_int)
    m = len(windows)
    chunk = 8192

    with np.errstate(invalid="ignore", divide="ignore"):
        for start in range(0, m, chunk):
            end = min(start + chunk, m)
            yw = windows[start:end]
            fin = np.isfinite(yw)
            valid = fin.all(axis=1)
            safe_y = np.where(fin, yw, 0.0)
            y_mean = safe_y.mean(axis=1)
            yc = safe_y - y_mean[:, None]
            sxy = yc @ xc
            slope = sxy / sxx
            m_val = y_mean + slope * end_x
            resid = yc - slope[:, None] * xc[None, :]
            ss_res = np.einsum("ij,ij->i", resid, resid)
            ss_tot = np.einsum("ij,ij->i", yc, yc)
            res_sd = np.sqrt(np.maximum(ss_res, 0.0) / float(p_int))
            r2_val = np.where(
                ss_tot > 1e-15,
                np.clip(1.0 - ss_res / np.maximum(ss_tot, 1e-15), 0.0, 1.0),
                0.0,
            )

            sl_out = slice(p_int - 1 + start, p_int - 1 + end)
            mid[sl_out] = np.where(valid, m_val, np.nan)
            upper[sl_out] = np.where(valid, m_val + k_f * res_sd, np.nan)
            lower[sl_out] = np.where(valid, m_val - k_f * res_sd, np.nan)
            r2[sl_out] = np.where(valid, r2_val, np.nan)

    return mid, upper, lower, r2


def anchored_vwap_weekly(
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    vol: np.ndarray,
    c_dow: np.ndarray,
    ts_ms: Optional[np.ndarray] = None,
    two_days_ms: int = 2 * 86_400_000,
) -> np.ndarray:
    """
    Strictly causal weekly anchored VWAP `sum(tp*v)/sum(v)` resetting at each
    weekly boundary matching `weekly_open_series` (`dow < prev_dow | diff_ts > two_days_ms`).
    """
    h_arr = np.asarray(h, dtype=np.float64)
    l_arr = np.asarray(l, dtype=np.float64)
    c_arr = np.asarray(c, dtype=np.float64)
    v_arr = np.asarray(vol, dtype=np.float64)
    n = len(c_arr)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if len(h_arr) != n or len(l_arr) != n or len(v_arr) != n:
        raise ValueError("h, l, c, vol arrays must have equal length")

    dow = np.asarray(c_dow, dtype=np.int8)
    new_wk = np.zeros(n, dtype=bool)
    new_wk[0] = True
    if n > 1:
        dow_drop = dow[1:] < dow[:-1]
        if ts_ms is not None and len(ts_ms) == n:
            ts_arr = np.asarray(ts_ms, dtype=np.int64)
            new_wk[1:] = dow_drop | ((ts_arr[1:] - ts_arr[:-1]) > two_days_ms)
        else:
            new_wk[1:] = dow_drop

    tp = (h_arr + l_arr + c_arr) / 3.0
    out = np.full(n, np.nan, dtype=np.float64)
    cum_tpv = 0.0
    cum_v = 0.0
    for i in range(n):
        if new_wk[i]:
            cum_tpv = 0.0
            cum_v = 0.0
        tpi = tp[i]
        vi = v_arr[i]
        if np.isfinite(tpi) and np.isfinite(vi) and vi > 0.0:
            cum_tpv += tpi * vi
            cum_v += vi
        if cum_v > 0.0:
            out[i] = cum_tpv / cum_v
    return out


@njit(cache=True)
def _anchored_vwap_swing_kernel(
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    vol: np.ndarray,
    lb: int,
) -> Tuple[np.ndarray, np.ndarray]:
    n = len(c)
    avwap_hi = np.full(n, np.nan, dtype=np.float64)
    avwap_lo = np.full(n, np.nan, dtype=np.float64)
    if n == 0 or lb < 1 or n <= lb:
        return avwap_hi, avwap_lo

    hi_tpv = 0.0
    hi_v = 0.0
    lo_tpv = 0.0
    lo_v = 0.0

    for i in range(lb, n):
        hi_cur = h[i]
        lo_cur = l[i]
        ci = c[i]
        vi = vol[i]
        if not (np.isfinite(hi_cur) and np.isfinite(lo_cur) and np.isfinite(ci)):
            hi_tpv = 0.0
            hi_v = 0.0
            lo_tpv = 0.0
            lo_v = 0.0
            continue

        ok_h = True
        prior_hh = -np.inf
        ok_l = True
        prior_ll = np.inf
        for j in range(i - lb, i):
            hj = h[j]
            if not np.isfinite(hj):
                ok_h = False
            elif hj > prior_hh:
                prior_hh = hj
            lj = l[j]
            if not np.isfinite(lj):
                ok_l = False
            elif lj < prior_ll:
                prior_ll = lj

        tp = (hi_cur + lo_cur + ci) / 3.0
        v_pos = vi if (np.isfinite(vi) and vi > 0.0) else 0.0

        if ok_h:
            if hi_cur > prior_hh:
                hi_tpv = 0.0
                hi_v = 0.0
            if v_pos > 0.0:
                hi_tpv += tp * v_pos
                hi_v += v_pos
            if hi_v > 0.0:
                avwap_hi[i] = hi_tpv / hi_v
        else:
            hi_tpv = 0.0
            hi_v = 0.0

        if ok_l:
            if lo_cur < prior_ll:
                lo_tpv = 0.0
                lo_v = 0.0
            if v_pos > 0.0:
                lo_tpv += tp * v_pos
                lo_v += v_pos
            if lo_v > 0.0:
                avwap_lo[i] = lo_tpv / lo_v
        else:
            lo_tpv = 0.0
            lo_v = 0.0

    return avwap_hi, avwap_lo


def anchored_vwap_swing(
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    vol: np.ndarray,
    lb: int = 20,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Strictly causal swing-anchored VWAP `(avwap_hi, avwap_lo)` resetting on
    `h[i] > max(h[i-lb:i])` and `l[i] < min(l[i-lb:i])` (`@njit(cache=True)`).
    """
    h_arr = np.ascontiguousarray(h, dtype=np.float64)
    l_arr = np.ascontiguousarray(l, dtype=np.float64)
    c_arr = np.ascontiguousarray(c, dtype=np.float64)
    v_arr = np.ascontiguousarray(vol, dtype=np.float64)
    n = len(c_arr)
    if len(h_arr) != n or len(l_arr) != n or len(v_arr) != n:
        raise ValueError("h, l, c, vol arrays must have equal length")
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    lb_int = int(lb)
    if lb_int < 1 or n <= lb_int:
        return np.full(n, np.nan, dtype=np.float64), np.full(n, np.nan, dtype=np.float64)
    return _anchored_vwap_swing_kernel(h_arr, l_arr, c_arr, v_arr, lb_int)


@njit(cache=True)
def _obv_tick_kernel(c: np.ndarray, vol: np.ndarray) -> np.ndarray:
    n = len(c)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out

    initialized = False
    cur = 0.0
    prev_c = 0.0
    for i in range(n):
        ci = c[i]
        vi = vol[i]
        if not (np.isfinite(ci) and np.isfinite(vi)):
            continue
        if not initialized:
            cur = 0.0
            out[i] = cur
            prev_c = ci
            initialized = True
            continue
        v_pos = vi if vi > 0.0 else 0.0
        if ci > prev_c:
            cur += v_pos
        elif ci < prev_c:
            cur -= v_pos
        out[i] = cur
        prev_c = ci
    return out


def obv_tick(c: np.ndarray, vol: np.ndarray) -> np.ndarray:
    """Strictly causal tick-volume On-Balance Volume."""
    c_arr = np.ascontiguousarray(c, dtype=np.float64)
    v_arr = np.ascontiguousarray(vol, dtype=np.float64)
    n = len(c_arr)
    if len(v_arr) != n:
        raise ValueError(f"vol length {len(v_arr)} != c length {n}")
    if n == 0:
        return np.empty(0, dtype=np.float64)
    return _obv_tick_kernel(c_arr, v_arr)


def mfi_tick(
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    vol: np.ndarray,
    p: int = 14,
) -> np.ndarray:
    """Strictly causal tick-volume Money Flow Index (`0..100`)."""
    h_arr = np.asarray(h, dtype=np.float64)
    l_arr = np.asarray(l, dtype=np.float64)
    c_arr = np.asarray(c, dtype=np.float64)
    v_arr = np.asarray(vol, dtype=np.float64)
    n = len(c_arr)
    if len(h_arr) != n or len(l_arr) != n or len(v_arr) != n:
        raise ValueError("h, l, c, vol arrays must have equal length")
    if n == 0:
        return np.empty(0, dtype=np.float64)
    p_int = int(p)
    out = np.full(n, np.nan, dtype=np.float64)
    if p_int < 1 or n <= p_int:
        return out

    fin_bar = np.isfinite(h_arr) & np.isfinite(l_arr) & np.isfinite(c_arr) & np.isfinite(v_arr)
    tp = (h_arr + l_arr + c_arr) / 3.0
    v_pos = np.where(fin_bar, np.maximum(v_arr, 0.0), np.nan)
    rmf = tp * v_pos

    pos_mf = np.full(n, np.nan, dtype=np.float64)
    neg_mf = np.full(n, np.nan, dtype=np.float64)
    fin_pair = fin_bar[1:] & fin_bar[:-1]
    tp_up = tp[1:] > tp[:-1]
    tp_dn = tp[1:] < tp[:-1]
    pos_mf[1:] = np.where(fin_pair, np.where(tp_up, rmf[1:], 0.0), np.nan)
    neg_mf[1:] = np.where(fin_pair, np.where(tp_dn, rmf[1:], 0.0), np.nan)

    sum_pos = pd.Series(pos_mf, dtype=np.float64).rolling(p_int, min_periods=p_int).sum().to_numpy(np.float64)
    sum_neg = pd.Series(neg_mf, dtype=np.float64).rolling(p_int, min_periods=p_int).sum().to_numpy(np.float64)
    valid = np.isfinite(sum_pos) & np.isfinite(sum_neg)
    if np.any(valid):
        tot = sum_pos[valid] + sum_neg[valid]
        out[valid] = np.where(tot > 1e-12, 100.0 * sum_pos[valid] / np.maximum(tot, 1e-12), 50.0)
    return out


@njit(cache=True)
def _heikin_ashi_kernel(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(c)
    ha_o = np.full(n, np.nan, dtype=np.float64)
    ha_h = np.full(n, np.nan, dtype=np.float64)
    ha_l = np.full(n, np.nan, dtype=np.float64)
    ha_c = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return ha_o, ha_h, ha_l, ha_c

    initialized = False
    prev_hao = 0.0
    prev_hac = 0.0

    for i in range(n):
        oi = o[i]
        hi = h[i]
        li = l[i]
        ci = c[i]
        if not (np.isfinite(oi) and np.isfinite(hi) and np.isfinite(li) and np.isfinite(ci)):
            initialized = False
            continue

        hac = 0.25 * (oi + hi + li + ci)
        if not initialized:
            hao = 0.5 * (oi + ci)
            initialized = True
        else:
            hao = 0.5 * (prev_hao + prev_hac)

        hah = hi
        if hao > hah:
            hah = hao
        if hac > hah:
            hah = hac

        hal = li
        if hao < hal:
            hal = hao
        if hac < hal:
            hal = hac

        ha_o[i] = hao
        ha_h[i] = hah
        ha_l[i] = hal
        ha_c[i] = hac
        prev_hao = hao
        prev_hac = hac

    return ha_o, ha_h, ha_l, ha_c


def heikin_ashi_causal(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal Heikin-Ashi `(ha_o, ha_h, ha_l, ha_c)` (`@njit(cache=True)`)."""
    o_arr = np.ascontiguousarray(o, dtype=np.float64)
    h_arr = np.ascontiguousarray(h, dtype=np.float64)
    l_arr = np.ascontiguousarray(l, dtype=np.float64)
    c_arr = np.ascontiguousarray(c, dtype=np.float64)
    n = len(c_arr)
    if len(o_arr) != n or len(h_arr) != n or len(l_arr) != n:
        raise ValueError("o, h, l, c arrays must have equal length")
    if n == 0:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )
    return _heikin_ashi_kernel(o_arr, h_arr, l_arr, c_arr)


@njit(cache=True)
def _causal_atr_renko_kernel(
    c: np.ndarray,
    atr_arr: np.ndarray,
    brick_mult: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(c)
    renko_dir = np.zeros(n, dtype=np.int8)
    renko_streak = np.zeros(n, dtype=np.int32)
    renko_level = np.full(n, np.nan, dtype=np.float64)
    renko_flip = np.zeros(n, dtype=np.int8)
    if n == 0 or brick_mult <= 0.0:
        return renko_dir, renko_streak, renko_level, renko_flip

    initialized = False
    cur_dir = np.int8(0)
    cur_streak = np.int32(0)
    level = 0.0

    for i in range(1, n):
        ci = c[i]
        a_prev = atr_arr[i - 1]
        if not (np.isfinite(ci) and np.isfinite(a_prev) and a_prev > 0.0):
            if initialized:
                renko_dir[i] = cur_dir
                renko_streak[i] = cur_streak
                renko_level[i] = level
            continue

        brick = a_prev * brick_mult
        if brick <= 1e-12:
            if initialized:
                renko_dir[i] = cur_dir
                renko_streak[i] = cur_streak
                renko_level[i] = level
            continue

        if not initialized:
            anchor = c[i - 1]
            level = anchor if np.isfinite(anchor) else ci
            initialized = True

        flip = np.int8(0)
        if cur_dir == 0:
            if ci >= level + brick:
                steps = int((ci - level) / brick)
                if steps >= 1:
                    level += float(steps) * brick
                    cur_dir = np.int8(1)
                    cur_streak = np.int32(steps)
            elif ci <= level - brick:
                steps = int((level - ci) / brick)
                if steps >= 1:
                    level -= float(steps) * brick
                    cur_dir = np.int8(-1)
                    cur_streak = np.int32(-steps)
        elif cur_dir == 1:
            if ci >= level + brick:
                steps = int((ci - level) / brick)
                if steps >= 1:
                    level += float(steps) * brick
                    cur_streak += np.int32(steps)
            elif ci <= level - 2.0 * brick:
                steps = int(((level - brick) - ci) / brick)
                if steps >= 1:
                    level = (level - brick) - float(steps) * brick
                    cur_dir = np.int8(-1)
                    cur_streak = np.int32(-steps)
                    flip = np.int8(-1)
        else:
            if ci <= level - brick:
                steps = int((level - ci) / brick)
                if steps >= 1:
                    level -= float(steps) * brick
                    cur_streak -= np.int32(steps)
            elif ci >= level + 2.0 * brick:
                steps = int((ci - (level + brick)) / brick)
                if steps >= 1:
                    level = (level + brick) + float(steps) * brick
                    cur_dir = np.int8(1)
                    cur_streak = np.int32(steps)
                    flip = np.int8(1)

        renko_dir[i] = cur_dir
        renko_streak[i] = cur_streak
        renko_level[i] = level
        renko_flip[i] = flip

    return renko_dir, renko_streak, renko_level, renko_flip


def causal_atr_renko(
    c: np.ndarray,
    atr_arr: np.ndarray,
    brick_mult: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Strictly causal ATR Renko `(renko_dir, renko_streak, renko_level, renko_flip)`
    using strictly past `atr_arr[i-1] * brick_mult` (`@njit(cache=True)`).
    """
    c_arr = np.ascontiguousarray(c, dtype=np.float64)
    a_arr = np.ascontiguousarray(atr_arr, dtype=np.float64)
    n = len(c_arr)
    if len(a_arr) != n:
        raise ValueError(f"atr_arr length {len(a_arr)} != c length {n}")
    if n == 0:
        return (
            np.empty(0, dtype=np.int8),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int8),
        )
    return _causal_atr_renko_kernel(c_arr, a_arr, float(brick_mult))


@njit(cache=True)
def _causal_vol_clock_bars_kernel(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    atr_arr: np.ndarray,
    range_mult: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(c)
    vc_done = np.zeros(n, dtype=np.bool_)
    vc_open = np.full(n, np.nan, dtype=np.float64)
    vc_high = np.full(n, np.nan, dtype=np.float64)
    vc_low = np.full(n, np.nan, dtype=np.float64)
    vc_close = np.full(n, np.nan, dtype=np.float64)
    vc_ret_atr = np.full(n, np.nan, dtype=np.float64)
    if n == 0 or range_mult <= 0.0:
        return vc_done, vc_open, vc_high, vc_low, vc_close, vc_ret_atr

    in_bucket = False
    cum_rng = 0.0
    cur_o = 0.0
    cur_h = 0.0
    cur_l = 0.0
    cur_c = 0.0

    has_completed = False
    last_o = 0.0
    last_h = 0.0
    last_l = 0.0
    last_c = 0.0
    last_ret = 0.0

    for i in range(1, n):
        oi = o[i]
        hi = h[i]
        li = l[i]
        ci = c[i]
        a_prev = atr_arr[i - 1]
        if not (
            np.isfinite(oi)
            and np.isfinite(hi)
            and np.isfinite(li)
            and np.isfinite(ci)
            and np.isfinite(a_prev)
            and a_prev > 0.0
        ):
            in_bucket = False
            cum_rng = 0.0
            if has_completed:
                vc_open[i] = last_o
                vc_high[i] = last_h
                vc_low[i] = last_l
                vc_close[i] = last_c
                vc_ret_atr[i] = last_ret
            continue

        rng = hi - li
        if rng < 0.0:
            rng = 0.0

        if not in_bucket:
            cur_o = oi
            cur_h = hi
            cur_l = li
            cur_c = ci
            cum_rng = rng
            in_bucket = True
        else:
            if hi > cur_h:
                cur_h = hi
            if li < cur_l:
                cur_l = li
            cur_c = ci
            cum_rng += rng

        thresh = a_prev * range_mult
        if cum_rng >= thresh:
            vc_done[i] = True
            last_o = cur_o
            last_h = cur_h
            last_l = cur_l
            last_c = cur_c
            denom = a_prev if a_prev > 1e-12 else 1e-12
            last_ret = (cur_c - cur_o) / denom
            has_completed = True
            in_bucket = False
            cum_rng = 0.0

        if has_completed:
            vc_open[i] = last_o
            vc_high[i] = last_h
            vc_low[i] = last_l
            vc_close[i] = last_c
            vc_ret_atr[i] = last_ret

    return vc_done, vc_open, vc_high, vc_low, vc_close, vc_ret_atr


def causal_vol_clock_bars(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    atr_arr: np.ndarray,
    range_mult: float = 2.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Strictly causal synthetic volatility-clock bars returning
    `(vc_done, vc_open, vc_high, vc_low, vc_close, vc_ret_atr)` (`@njit(cache=True)`).
    """
    o_arr = np.ascontiguousarray(o, dtype=np.float64)
    h_arr = np.ascontiguousarray(h, dtype=np.float64)
    l_arr = np.ascontiguousarray(l, dtype=np.float64)
    c_arr = np.ascontiguousarray(c, dtype=np.float64)
    a_arr = np.ascontiguousarray(atr_arr, dtype=np.float64)
    n = len(c_arr)
    if len(o_arr) != n or len(h_arr) != n or len(l_arr) != n or len(a_arr) != n:
        raise ValueError("o, h, l, c, atr_arr arrays must have equal length")
    if n == 0:
        empty_f = np.empty(0, dtype=np.float64)
        return np.zeros(0, dtype=bool), empty_f, empty_f.copy(), empty_f.copy(), empty_f.copy(), empty_f.copy()
    return _causal_vol_clock_bars_kernel(o_arr, h_arr, l_arr, c_arr, a_arr, float(range_mult))


__all__ = [
    "HTF_REGIME_KEYS",
    "adx",
    "alligator",
    "anchored_vwap_swing",
    "anchored_vwap_weekly",
    "aroon",
    "atr",
    "awesome_osc",
    "body_ratio",
    "bollinger",
    "calc_ibs",
    "causal_atr_renko",
    "causal_vol_clock_bars",
    "choppiness_index",
    "donchian_prev",
    "efficiency_ratio",
    "ehlers_fisher",
    "ehlers_supersmoother",
    "ema",
    "ensure_base_ind",
    "garman_klass_vol",
    "heikin_ashi_causal",
    "hma",
    "kalman_1d",
    "kama",
    "keltner",
    "linreg_channel",
    "linreg_slope",
    "mfi_tick",
    "obv_tick",
    "psar",
    "resolve_c_dow",
    "resolve_dom",
    "resolve_session_hours",
    "resolve_ts_ms",
    "resolve_vol",
    "roc",
    "rolling_ou_halflife",
    "rolling_std",
    "rsi",
    "semivariance_ratio",
    "session_mask",
    "shift_past",
    "sma",
    "stoch_rsi",
    "trix",
    "variance_ratio",
    "vidya",
    "vortex",
    "weekly_open_series",
    "wma",
    "zscore",
]
