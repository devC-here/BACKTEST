#!/usr/bin/env python3
"""
Oceania & Commodity Crosses Strictly-Causal Wide-Swing Families (`OX_01..OX_03`)
=================================================================================
Engineered for high-spread crosses (`AUDNZD`, `NZDCAD`, `AUDCAD`, `EURNZD`) on
M120-M240 with `roll_flat = -1`, `atr_max = 1.80`, zero sub-spread clipping, and
zero premature midline `ind_exit` (all exits via wide `tp_time`, `chandelier_22`,
or `be_ratchet` with `sl_m` in `1.6..2.0` and `tp_m` in `3.6..5.2`):
  - `OX_01` (`OCEANIA_ZSCORE_WIDE_SWING`, 48 configs):
      Causal SMA z-score hook (`zl` in `(20, 36)`) with reversal candle, IBS, and
      `h4_adx14 <= adx_max` range-regime filter.
  - `OX_02` (`WEEKLY_OPEN_DISLOCATION_SWING`, 48 configs):
      Causal weekly-open (`dow < prev_dow | diff_ts > 2d`) ATR dislocation fade
      paired with RSI(9) oversold/overbought hook and `h4_not_strong_*` guard.
  - `OX_03` (`COMMODITY_VOL_COMPRESSION_BREAK_SWING`, 36 configs):
      Causal ATR compression (`atr14 / sma(atr14, 40) <= comp_th`) + shifted
      Donchian breakout (`don_p` in `(10, 18, 28)`) aligned with `h4_bull`/`h4_bear`.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np

from ta_edge_sop.lib import (
    HTF_REGIME_KEYS,
    atr,
    dispatch_family_signals,
    donchian_prev,
    ensure_base_ind,
    resolve_ts_ms,
    rsi,
    session_mask,
    shift_past,
    sma,
    weekly_open_series,
    zscore,
)

FAM_OCEANIA_NAMES: Dict[str, str] = {
    "OX_01": "OCEANIA_ZSCORE_WIDE_SWING",
    "OX_02": "WEEKLY_OPEN_DISLOCATION_SWING",
    "OX_03": "COMMODITY_VOL_COMPRESSION_BREAK_SWING",
}

_OX1_Z_LENS: Tuple[int, ...] = (20, 36)
_OX3_DON_PERIODS: Tuple[int, ...] = (10, 18, 28)


def build_fam_oceania_grid(fam: str) -> List[Dict[str, Any]]:
    """Builds wide-swing parameter grids for `OX_01` (48), `OX_02` (48), and `OX_03` (36)."""
    code = str(fam).upper()
    grid: List[Dict[str, Any]] = []

    if code == "OX_01":
        exits_1 = (
            ("tp_time", 1.6, 3.6, 30),
            ("tp_time", 2.0, 4.6, 44),
            ("chandelier_22", 1.8, 4.4, 40),
            ("be_ratchet", 1.7, 3.8, 34),
        )
        for zl in _OX1_Z_LENS:
            for z_th in (1.45, 1.75, 2.05):
                for adx_max in (30.0, 38.0):
                    for ex_m, sl_m, tp_m, mh in exits_1:
                        grid.append({
                            "z_len": zl,
                            "z_th": z_th,
                            "adx_max": adx_max,
                            "exit_mode": ex_m,
                            "sl_m": sl_m,
                            "tp_m": tp_m,
                            "max_hold": mh,
                            "atr_max": 1.80,
                            "roll_flat": -1,
                        })
    elif code == "OX_02":
        exits_2 = (
            ("tp_time", 1.6, 3.6, 32),
            ("tp_time", 2.0, 4.8, 48),
            ("chandelier_22", 1.8, 4.4, 42),
            ("be_ratchet", 1.7, 3.8, 36),
        )
        for ext_k in (2.0, 2.8, 3.6):
            for r_turn_th in (34.0, 42.0):
                for sess in ("all_clean", "lon_ny"):
                    for ex_m, sl_m, tp_m, mh in exits_2:
                        grid.append({
                            "ext_k": ext_k,
                            "r_turn_th": r_turn_th,
                            "sess": sess,
                            "exit_mode": ex_m,
                            "sl_m": sl_m,
                            "tp_m": tp_m,
                            "max_hold": mh,
                            "atr_max": 1.80,
                            "roll_flat": -1,
                        })
    elif code == "OX_03":
        exits_3 = (
            ("chandelier_22", 1.6, 4.0, 36),
            ("chandelier_22", 2.0, 5.2, 52),
            ("tp_time", 1.8, 4.4, 42),
        )
        for comp_th in (0.80, 0.92):
            for dp in _OX3_DON_PERIODS:
                for sess in ("all_clean", "lon_ny"):
                    for ex_m, sl_m, tp_m, mh in exits_3:
                        grid.append({
                            "comp_th": comp_th,
                            "don_p": dp,
                            "sess": sess,
                            "exit_mode": ex_m,
                            "sl_m": sl_m,
                            "tp_m": tp_m,
                            "max_hold": mh,
                            "atr_max": 1.80,
                            "roll_flat": -1,
                        })
    return grid


def _precompute_ox01(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    c = ind["c"]
    for zl in _OX1_Z_LENS:
        z = zscore(c, zl)
        ind[f"ox1_z_{zl}"] = z
        ind[f"ox1_pz_{zl}"] = shift_past(z, 1)


def _precompute_ox02(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    o, c = ind["o"], ind["c"]
    n = len(c)
    ts_ms = resolve_ts_ms(ctx, ind, n)
    dow = np.asarray(ind["c_dow"], dtype=np.int8)
    w_open = weekly_open_series(o, dow, ts_ms)
    atr_safe = np.maximum(ind["atr14"], 1e-12)
    r9 = rsi(c, 9)
    ind["ox2_w_open"] = w_open
    ind["ox2_pwdist"] = shift_past((c - w_open) / atr_safe, 1)
    ind["ox2_r9"] = r9
    ind["ox2_pr9"] = shift_past(r9, 1)


def _precompute_ox03(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    h, l, c = ind["h"], ind["l"], ind["c"]
    atr14 = ind["atr14"]
    atr14_sma40 = sma(atr14, 40)
    valid_sma = np.isfinite(atr14) & np.isfinite(atr14_sma40) & (atr14_sma40 > 0.0)
    ind["ox3_comp_ratio"] = np.where(
        valid_sma, atr14 / np.maximum(atr14_sma40, 1e-12), np.nan
    )
    ind["ox3_pc"] = shift_past(c, 1)
    for dp in _OX3_DON_PERIODS:
        dh, dl = donchian_prev(h, l, dp)
        ind[f"ox3_dh_{dp}"] = dh
        ind[f"ox3_dl_{dp}"] = dl


_PRECOMPUTE_MAP = {
    "OX_01": _precompute_ox01,
    "OX_02": _precompute_ox02,
    "OX_03": _precompute_ox03,
}


def precompute_fam_oceania_indicators(
    fam: str, ctx: Dict[str, Any], ind: Dict[str, Any]
) -> Dict[str, Any]:
    """Precomputes strictly causal `OX_01..OX_03` indicators onto `ind` and returns `ind`."""
    code = str(fam).upper()
    ensure_base_ind(ctx, ind, htf_keys=HTF_REGIME_KEYS)
    if int(ind["n"]) == 0:
        return ind
    fn = _PRECOMPUTE_MAP.get(code)
    if fn is not None:
        fn(ctx, ind)
    return ind


def _signals_ox01(
    ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    o, c = ind["o"], ind["c"]
    ibs = ind["ibs"]
    h4_adx14 = np.asarray(ind["h4_adx14"], dtype=np.float64)

    zl = int(params.get("z_len", params.get("zl", 20)))
    z_th = float(params["z_th"])
    adx_max = float(params["adx_max"])

    if f"ox1_pz_{zl}" in ind:
        z = np.asarray(ind[f"ox1_z_{zl}"], dtype=np.float64)
        pz = np.asarray(ind[f"ox1_pz_{zl}"], dtype=np.float64)
    else:
        z = zscore(c, zl)
        pz = shift_past(z, 1)

    valid = np.isfinite(pz) & np.isfinite(z) & np.isfinite(h4_adx14)
    adx_ok = h4_adx14 <= adx_max

    sig_l = base & valid & adx_ok & (pz <= -z_th) & (z > pz) & (c > o) & (ibs >= 0.54)
    sig_s = base & valid & adx_ok & (pz >= z_th) & (z < pz) & (c < o) & (ibs <= 0.46)
    return sig_l, sig_s


def _signals_ox02(
    ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    o, c = ind["o"], ind["c"]
    o_hr = np.asarray(ind["o_hr"], dtype=np.int8)
    ext_k = float(params["ext_k"])
    r_turn_th = float(params.get("r_turn_th", 36.0))
    sess_ok = session_mask(o_hr, str(params.get("sess", "all_clean")))

    pwdist = np.asarray(ind["ox2_pwdist"], dtype=np.float64)
    r9 = np.asarray(ind["ox2_r9"], dtype=np.float64)
    pr9 = np.asarray(ind["ox2_pr9"], dtype=np.float64)
    valid = np.isfinite(pwdist) & np.isfinite(r9) & np.isfinite(pr9)

    sig_l = (
        base
        & sess_ok
        & valid
        & (pwdist <= -ext_k)
        & (pr9 <= r_turn_th)
        & (r9 > pr9)
        & (c > o)
        & ind["h4_not_strong_bear"]
    )
    sig_s = (
        base
        & sess_ok
        & valid
        & (pwdist >= ext_k)
        & (pr9 >= (100.0 - r_turn_th))
        & (r9 < pr9)
        & (c < o)
        & ind["h4_not_strong_bull"]
    )
    return sig_l, sig_s


def _signals_ox03(
    ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    h, l, c = ind["h"], ind["l"], ind["c"]
    ibs = ind["ibs"]
    o_hr = np.asarray(ind["o_hr"], dtype=np.int8)

    comp_th = float(params["comp_th"])
    dp = int(params.get("don_p", params.get("dp", 18)))
    sess_ok = session_mask(o_hr, str(params.get("sess", "all_clean")))

    if "ox3_comp_ratio" in ind:
        comp_ratio = np.asarray(ind["ox3_comp_ratio"], dtype=np.float64)
    else:
        atr14 = np.asarray(ind["atr14"], dtype=np.float64) if "atr14" in ind else atr(h, l, c, 14)
        atr14_sma40 = sma(atr14, 40)
        valid_sma = np.isfinite(atr14) & np.isfinite(atr14_sma40) & (atr14_sma40 > 0.0)
        comp_ratio = np.where(valid_sma, atr14 / np.maximum(atr14_sma40, 1e-12), np.nan)

    comp = np.isfinite(comp_ratio) & (comp_ratio <= comp_th)
    pc = np.asarray(ind["ox3_pc"], dtype=np.float64) if "ox3_pc" in ind else shift_past(c, 1)

    if f"ox3_dh_{dp}" in ind:
        dh = np.asarray(ind[f"ox3_dh_{dp}"], dtype=np.float64)
        dl = np.asarray(ind[f"ox3_dl_{dp}"], dtype=np.float64)
    else:
        dh, dl = donchian_prev(h, l, dp)

    sig_l = (
        base
        & sess_ok
        & comp
        & np.isfinite(dh)
        & np.isfinite(pc)
        & (pc <= dh)
        & (c > dh)
        & (ibs >= 0.56)
        & ind["h4_bull"]
    )
    sig_s = (
        base
        & sess_ok
        & comp
        & np.isfinite(dl)
        & np.isfinite(pc)
        & (pc >= dl)
        & (c < dl)
        & (ibs <= 0.44)
        & ind["h4_bear"]
    )
    return sig_l, sig_s


_SIGNAL_MAP = {
    "OX_01": _signals_ox01,
    "OX_02": _signals_ox02,
    "OX_03": _signals_ox03,
}


def compute_fam_oceania_signals(
    fam: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base_ok: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Computes strictly causal `(sig_l, sig_s, el, ex_s)` for `OX_01..OX_03`."""
    return dispatch_family_signals(fam, ind, params, base_ok, _SIGNAL_MAP)
