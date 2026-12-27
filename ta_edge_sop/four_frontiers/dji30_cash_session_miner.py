#!/usr/bin/env python3
"""
DJI30 Lower-Timeframe US Cash-Session Clock & Asymmetric Microstructure Miner
(`ta_edge_sop/four_frontiers/dji30_cash_session_miner.py`)
=============================================================================
Strictly-causal `DJI30` Lower-Timeframe (`M15`, `M30`, `M45`) miner targeting
the US Cash-Session clock (`13:30-21:00 UTC`), overnight gap/range mechanics
(`20:00-13:30 UTC`), and asymmetric index microstructure across 8 new families:

  - `DJC_01`: US Cash Opening Range (`13:30-14:30 UTC`) Breakout & Retest (`14:00-19:30 UTC`)
  - `DJC_02`: Opening-Range / Prior-Cash-Day H/L Liquidity Sweep Fakeout Reversal (`13:45-17:30 UTC`)
  - `DJC_03`: Causal Cash-Session Anchored Midpoint / Running Mean-Std Snapback (`13:30 UTC` reset)
  - `DJC_04`: Prior Cash-Session (`20:00 UTC`) Close Gap & Overnight Range (`20:00-13:30 UTC`) Fill vs Extension
  - `DJC_05`: Asymmetric US Cash Dip-Buy vs Overbought Short (`long_only`/`short_only`/`both`)
  - `DJC_06`: Late-Day Power-Hour Institutional Drift (`18:00-20:30 UTC`) conditioned on return since `13:30 UTC`
  - `DJC_07`: Post-Lunch Volatility-Compression Squeeze Expansion (BB inside KC + HTF filter)
  - `DJC_08`: Intraday Kaufman-ER Regime-Adaptive Micro-Trend Pullback & IBS Exhaustion Fade
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import ast
import gc
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda fn: fn

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tick_engine.core.causal_bars import (  # noqa: E402
    align_htf_to_ltf,
    build_causal_time_bars,
    get_session_hours,
    resample_causal_bars,
)
from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD  # noqa: E402
from tick_engine.core.dataloader import load_ticks  # noqa: E402
from tick_engine.core.engine import TICK_DTYPE, run_matching_loop  # noqa: E402
from ta_edge_sop.ta_core import (  # noqa: E402
    CERTIFIED_TIERS,
    _sim_segment_bars_with_sl,
    adx,
    atr,
    build_dynamic_exit_signals_v3,
    compute_account_metrics,
    ema,
    er,
    grade_dual_era_viability,
    rsi,
    sma,
    smoke_test_rendered_strategy,
)
from ta_edge_sop.lib import (  # noqa: E402
    bollinger,
    calc_ibs,
    cartesian_grid,
    dispatch_family_signals,
    keltner,
    shift_past,
    zscore,
)
from ta_edge_sop.intraday_families_10yr import (  # noqa: E402
    _exit_flags_from_mode,
    _merge_composite_m15_kernel_v2,
    compute_family_signals,
    precompute_family_indicators,
)
from ta_edge_sop.four_frontiers.dukascopy_macro_miner import (  # noqa: E402
    _load_era_holdout_chunk_with_warmup,
    _resolve_week_parquet,
    build_discovery_m15_cache,
    get_macro_asset_spec,
    load_dual_era_split,
    register_macro_miner_specs,
)
from ta_edge_sop.four_frontiers.plan3_multiasset_miner import (  # noqa: E402
    PLAN3_FAMILY_NAMES,
    _build_multiasset_segment_context,
    _detect_accelerator,
    _sym_overlap_pct,
    _widen_spread,
    compute_multiasset_signals,
    compute_multiasset_week_end,
    evaluate_multiasset_candidate,
    get_asset_friction,
    precompute_multiasset_indicators,
)

# Register DJI30 and macro specs at module import
register_macro_miner_specs()

TARGET_SYMBOL = "DJI30"
FORBIDDEN_SYMBOLS: frozenset[str] = frozenset({
    "USDJPY",
    "USATECHIDXUSD",
    "NSXUSD",
    "AUDCAD",
    "EURNZD",
    "GBPCHF",
    "NZDCAD",
})
EXCLUDED_SYMBOLS: frozenset[str] = FORBIDDEN_SYMBOLS

DEFAULT_TIMEFRAMES: Tuple[int, ...] = (15, 30, 45)
VALID_EXIT_MODES: Tuple[str, ...] = (
    "tp_time",
    "be_ratchet",
    "chandelier_22",
    "ind_exit",
    "tp_stale",
)
DJC_FAMILIES: Tuple[str, ...] = (
    "DJC_01",
    "DJC_02",
    "DJC_03",
    "DJC_04",
    "DJC_05",
    "DJC_06",
    "DJC_07",
    "DJC_08",
)
DJC_FAMILY_NAMES: Dict[str, str] = {
    "DJC_01": "US_CASH_OPENING_RANGE_BREAKOUT_RETEST",
    "DJC_02": "OR_PRIOR_CASH_HL_LIQUIDITY_SWEEP_REVERSAL",
    "DJC_03": "CAUSAL_CASH_ANCHORED_MIDPOINT_Z_SNAPBACK",
    "DJC_04": "PRIOR_CASH_CLOSE_GAP_OVERNIGHT_FILL_EXT",
    "DJC_05": "ASYMMETRIC_CASH_DIP_BUY_OVERBOUGHT_SHORT",
    "DJC_06": "LATE_DAY_POWER_HOUR_INSTITUTIONAL_DRIFT",
    "DJC_07": "POST_LUNCH_VOL_COMPRESSION_SQUEEZE_EXP",
    "DJC_08": "INTRADAY_ER_ADAPTIVE_PULLBACK_IBS_FADE",
}

DAY_MS = 86_400_000
MIN_MS = 60_000
CASH_OPEN_MIN = 810   # 13:30 UTC
CASH_CLOSE20_MIN = 1200  # 20:00 UTC
CASH_CLOSE21_MIN = 1260  # 21:00 UTC
EXISTING_OVERLAP_MAX_PCT = 25.0
PEER_OVERLAP_MAX_PCT = 35.0


def validate_dji30_symbol(symbol: str) -> str:
    sym = str(symbol).strip().upper()
    if sym in FORBIDDEN_SYMBOLS:
        raise ValueError(f"Forbidden symbol {sym!r} is strictly excluded.")
    if sym != TARGET_SYMBOL:
        raise ValueError(f"Only {TARGET_SYMBOL!r} is supported by this miner, got {sym!r}.")
    register_macro_miner_specs()
    return sym


# ==============================================================================
# 1. Symlink-Safe Dual-Era Split & Corrupt-Parquet-Safe M15 Discovery Loader
# ==============================================================================
def _resolve_dji30_manifest_root(input_root: Path) -> Path:
    """
    Resolves symlinked directories (e.g. `/tmp/ticks_10yr/DJI30`) using
    `os.walk(..., followlinks=True)` so `load_dual_era_split("DJI30", ...)`
    always locates `split_10yr_100_100.json` or `audit_DJI30.json` cleanly.
    """
    root = Path(input_root)
    if not root.exists():
        return root

    direct_cands = [
        root / "split_10yr_100_100.json",
        root / TARGET_SYMBOL / "split_10yr_100_100.json",
        root / TARGET_SYMBOL.lower() / "split_10yr_100_100.json",
        root / f"trd-10yr-macro-{TARGET_SYMBOL.lower()}" / "split_10yr_100_100.json",
    ]
    for cand in direct_cands:
        if cand.is_file():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                if str(data.get("symbol", "")).upper() == TARGET_SYMBOL:
                    return cand.parent.resolve()
            except Exception:
                pass

    resolved_root = root.resolve()
    seen_dirs: set[str] = set()
    for scan_root in (root, resolved_root):
        if not scan_root.exists():
            continue
        for dirpath, _, filenames in os.walk(str(scan_root), followlinks=True):
            real_dir = os.path.realpath(dirpath)
            if real_dir in seen_dirs:
                continue
            seen_dirs.add(real_dir)
            if "split_10yr_100_100.json" in filenames:
                mp = Path(real_dir) / "split_10yr_100_100.json"
                try:
                    data = json.loads(mp.read_text(encoding="utf-8"))
                    if str(data.get("symbol", "")).upper() == TARGET_SYMBOL:
                        return Path(real_dir)
                except Exception:
                    continue
            if f"audit_{TARGET_SYMBOL}.json" in filenames:
                return Path(real_dir)

    for cand_dir in (root / TARGET_SYMBOL, root / f"trd-10yr-macro-{TARGET_SYMBOL.lower()}", root):
        if cand_dir.exists():
            real_c = cand_dir.resolve()
            if len(list(real_c.glob("era_*"))) >= 2:
                return real_c
    return resolved_root


def load_dji30_dual_era_split(input_root: Path) -> Dict[str, Any]:
    resolved_root = _resolve_dji30_manifest_root(Path(input_root))
    return load_dual_era_split(TARGET_SYMBOL, resolved_root)


def _build_disc_m15_cache_safe(
    split_info: Dict[str, Any],
    pip_size: float,
    cache_pq: Path,
) -> Path:
    """Fallback corrupt-parquet-safe Discovery M15 builder (used if a week file fails)."""
    hold_set = split_info["holdout_resolved"]
    parts: List[pd.DataFrame] = []
    for seg_id in (0, 1, 2, 3):
        era_id = 0 if seg_id < 2 else 1
        for p, wk in zip(split_info["seg_files"][seg_id], split_info["seg_weeks"][seg_id]):
            if p.resolve() in hold_set:
                raise AssertionError(f"Holdout leakage blocked in Discovery builder: {p}")
            try:
                ticks = load_ticks(str(p), mmap=True)
            except Exception as exc:
                warnings.warn(f"[DISC M15 SKIP CORRUPT] {p}: {exc}", RuntimeWarning)
                continue
            if len(ticks) == 0:
                continue
            bars = build_causal_time_bars(ticks, timeframe_min=15, pip_size=float(pip_size))
            if bars.empty:
                continue
            bars["seg_id"] = np.int8(seg_id)
            bars["era_id"] = np.int8(era_id)
            bars["week_num"] = np.int32(wk)
            parts.append(bars)
    if not parts:
        raise RuntimeError("No Discovery M15 bars built for DJI30 after corrupt-parquet guard.")
    full = pd.concat(parts).sort_index()
    cache_pq.parent.mkdir(parents=True, exist_ok=True)
    tmp_pq = cache_pq.with_suffix(".parquet.tmp")
    full.to_parquet(tmp_pq, compression="zstd")
    tmp_pq.replace(cache_pq)
    return cache_pq


def build_dji30_disc_m15_cache(
    split_info: Dict[str, Any],
    pip_size: float,
    cache_pq: Path,
    workers: int = 2,
) -> Path:
    try:
        return build_discovery_m15_cache(
            split_info,
            float(pip_size),
            mode="macro28",
            cache_pq=cache_pq,
            workers=workers,
        )
    except Exception as exc:
        warnings.warn(
            f"[DISC M15 FALLBACK] build_discovery_m15_cache failed ({exc}); using safe reader.",
            RuntimeWarning,
        )
        return _build_disc_m15_cache_safe(split_info, float(pip_size), cache_pq)


def load_dji30_tf_segments(
    disc_df: pd.DataFrame,
    split_info: Dict[str, Any],
    tf_min: int,
) -> List[Dict[str, Any]]:
    hold_wk_nums = {
        int(era["era_id"]) * 1000 + int(w)
        for era in split_info["eras"]
        for w in era["holdout_weeks"]
    }
    if "week_num" in disc_df.columns and hold_wk_nums:
        if bool(disc_df["week_num"].astype(np.int64).isin(hold_wk_nums).any()):
            raise AssertionError("Holdout week leakage detected in DJI30 Discovery M15 dataframe!")

    segments: List[Dict[str, Any]] = []
    for seg_id in (0, 1, 2, 3):
        era_id = 0 if seg_id < 2 else 1
        sub = disc_df[disc_df["seg_id"] == seg_id]
        if sub.empty:
            continue
        seg_yrs = max(float(len(split_info["seg_files"][seg_id])) / 52.0, 0.05)
        ctx = _build_multiasset_segment_context(
            sub,
            TARGET_SYMBOL,
            int(tf_min),
            int(seg_id),
            int(era_id),
            seg_yrs,
            base_tf=15,
        )
        segments.append(ctx)
    if len(segments) != 4:
        raise RuntimeError(f"Expected 4 Discovery segments for DJI30 M{tf_min}, got {len(segments)}")
    return segments


# ==============================================================================
# 2. Strictly-Causal US Cash-Session Clock & Feature Kernel
# ==============================================================================
@njit(cache=True)
def _compute_cash_session_features_kernel(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    cm: np.ndarray,
    atr14: np.ndarray,
    tf_min: int,
    ps: float,
) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
]:
    """
    Strictly-causal bar-by-bar US Cash-Session state tracker using ONLY bars `0..i`.
    Computes UTC minute-of-day directly from `cm` (`close_time_ms`):
      - Cash open anchor: `13:30 UTC` (`810` min)
      - Cash core close: `20:00 UTC` (`1200` min) / extended `21:00 UTC` (`1260` min)
      - Opening Range trackers for `or30` (`eff_end=max(840,810+tf)`) and `or60` (`eff_end=max(870,810+tf)`)
      - Prior completed cash-day H/L (`prev_cash_h`, `prev_cash_l`, `prev_cash_ok`)
      - Overnight (`20:00-13:30 UTC`) H/L + prior `20:00 UTC` cash close + opening gap at `13:30 UTC`
      - Daily `13:30 UTC`-reset causal anchored mean, std, midpoint, z-score, and return since open
    """
    n = len(c)
    tf_ms = np.int64(tf_min) * np.int64(MIN_MS)

    open_mod = np.zeros(n, dtype=np.int32)
    close_mod = np.zeros(n, dtype=np.int32)

    or30_h = np.full(n, np.nan, dtype=np.float64)
    or30_l = np.full(n, np.nan, dtype=np.float64)
    or30_ok = np.zeros(n, dtype=np.uint8)
    or30_brk_up_prior = np.zeros(n, dtype=np.uint8)
    or30_brk_dn_prior = np.zeros(n, dtype=np.uint8)

    or60_h = np.full(n, np.nan, dtype=np.float64)
    or60_l = np.full(n, np.nan, dtype=np.float64)
    or60_ok = np.zeros(n, dtype=np.uint8)
    or60_brk_up_prior = np.zeros(n, dtype=np.uint8)
    or60_brk_dn_prior = np.zeros(n, dtype=np.uint8)

    prev_cash_h = np.full(n, np.nan, dtype=np.float64)
    prev_cash_l = np.full(n, np.nan, dtype=np.float64)
    prev_cash_ok = np.zeros(n, dtype=np.uint8)

    cash_open_px = np.full(n, np.nan, dtype=np.float64)
    cash_bars = np.zeros(n, dtype=np.int32)
    cash_rmean = np.full(n, np.nan, dtype=np.float64)
    cash_rstd = np.full(n, np.nan, dtype=np.float64)
    cash_mid = np.full(n, np.nan, dtype=np.float64)
    cash_z = np.full(n, np.nan, dtype=np.float64)
    cash_drift_atr = np.full(n, np.nan, dtype=np.float64)

    day_prev20_close = np.full(n, np.nan, dtype=np.float64)
    day_on_h = np.full(n, np.nan, dtype=np.float64)
    day_on_l = np.full(n, np.nan, dtype=np.float64)
    day_on_ok = np.zeros(n, dtype=np.uint8)
    day_gap_atr = np.full(n, np.nan, dtype=np.float64)

    eff_or30_end = 840 if 840 > (810 + tf_min) else (810 + tf_min)
    eff_or60_end = 870 if 870 > (810 + tf_min) else (810 + tf_min)

    cur_day = np.int64(-1)
    # Completed previous cash day
    fin_cash_h = np.nan
    fin_cash_l = np.nan
    fin_cash_ok = False

    # Running today's cash session
    td_cash_h = -1e18
    td_cash_l = 1e18
    td_cash_cnt = 0
    td_cash_open = np.nan
    td_sum_tp = 0.0
    td_sum_tp2 = 0.0

    # OR trackers for today
    c_or30_h = -1e18
    c_or30_l = 1e18
    c_or30_cnt = 0
    b_or30_up = False
    b_or30_dn = False

    c_or60_h = -1e18
    c_or60_l = 1e18
    c_or60_cnt = 0
    b_or60_up = False
    b_or60_dn = False

    # Overnight (`20:00 -> 13:30 UTC`) causal state machine
    cur_cash20_close = np.nan
    frozen_cash20_close = np.nan
    in_overnight = False
    run_on_h = -1e18
    run_on_l = 1e18
    run_on_cnt = 0

    day_f_prev20 = np.nan
    day_f_on_h = np.nan
    day_f_on_l = np.nan
    day_f_on_ok = False
    day_f_gap_atr = np.nan
    day_gap_locked = False

    for i in range(n):
        c_ms = cm[i]
        o_ms = c_ms - tf_ms
        om = np.int32((o_ms // MIN_MS) % 1440)
        cm_raw = np.int32((c_ms // MIN_MS) % 1440)
        cm_eff = np.int32(1440) if cm_raw == 0 else cm_raw
        open_mod[i] = om
        close_mod[i] = cm_eff

        utc_d = (c_ms - 1) // DAY_MS
        if utc_d != cur_day:
            if cur_day >= 0 and td_cash_cnt >= 2:
                fin_cash_h = td_cash_h
                fin_cash_l = td_cash_l
                fin_cash_ok = True
            cur_day = utc_d

            td_cash_h = -1e18
            td_cash_l = 1e18
            td_cash_cnt = 0
            td_cash_open = np.nan
            td_sum_tp = 0.0
            td_sum_tp2 = 0.0

            c_or30_h = -1e18
            c_or30_l = 1e18
            c_or30_cnt = 0
            b_or30_up = False
            b_or30_dn = False

            c_or60_h = -1e18
            c_or60_l = 1e18
            c_or60_cnt = 0
            b_or60_up = False
            b_or60_dn = False

            day_gap_locked = False
            day_f_on_ok = False

        if fin_cash_ok:
            prev_cash_h[i] = fin_cash_h
            prev_cash_l[i] = fin_cash_l
            prev_cash_ok[i] = 1

        # Overnight window (`20:00..23:59` or `00:00..13:30` UTC)
        if om >= CASH_CLOSE20_MIN or om < CASH_OPEN_MIN:
            if not in_overnight:
                in_overnight = True
                frozen_cash20_close = cur_cash20_close
                run_on_h = h[i]
                run_on_l = l[i]
                run_on_cnt = 1
            else:
                if h[i] > run_on_h:
                    run_on_h = h[i]
                if l[i] < run_on_l:
                    run_on_l = l[i]
                run_on_cnt += 1

        # Core cash session (`13:30..20:00` UTC) freezes overnight range at `13:30 UTC`
        if CASH_OPEN_MIN <= om < CASH_CLOSE20_MIN:
            if not day_gap_locked:
                if in_overnight and run_on_cnt >= 3 and np.isfinite(frozen_cash20_close):
                    day_f_prev20 = frozen_cash20_close
                    day_f_on_h = run_on_h
                    day_f_on_l = run_on_l
                    day_f_on_ok = True
                    a_safe = atr14[i] if (np.isfinite(atr14[i]) and atr14[i] > ps) else ps
                    day_f_gap_atr = (o[i] - day_f_prev20) / a_safe
                elif np.isfinite(cur_cash20_close):
                    day_f_prev20 = cur_cash20_close
                    day_f_on_h = h[i]
                    day_f_on_l = l[i]
                    day_f_on_ok = False
                    a_safe = atr14[i] if (np.isfinite(atr14[i]) and atr14[i] > ps) else ps
                    day_f_gap_atr = (o[i] - day_f_prev20) / a_safe
                day_gap_locked = True
            in_overnight = False
            cur_cash20_close = c[i]

        if day_f_on_ok and om >= CASH_OPEN_MIN and cm_eff <= CASH_CLOSE21_MIN:
            day_prev20_close[i] = day_f_prev20
            day_on_h[i] = day_f_on_h
            day_on_l[i] = day_f_on_l
            day_on_ok[i] = 1
            day_gap_atr[i] = day_f_gap_atr

        # Full cash session (`13:30..21:00` UTC) anchored trackers
        if om >= CASH_OPEN_MIN and cm_eff <= CASH_CLOSE21_MIN:
            if td_cash_cnt == 0:
                td_cash_open = o[i]
            if h[i] > td_cash_h:
                td_cash_h = h[i]
            if l[i] < td_cash_l:
                td_cash_l = l[i]
            td_cash_cnt += 1

            tp_i = (h[i] + l[i] + c[i]) / 3.0
            td_sum_tp += tp_i
            td_sum_tp2 += tp_i * tp_i
            rm = td_sum_tp / float(td_cash_cnt)
            var_i = (td_sum_tp2 / float(td_cash_cnt)) - (rm * rm)
            rsd = np.sqrt(var_i if var_i > 0.0 else 0.0)
            mid_i = 0.5 * (td_cash_h + td_cash_l)

            a_val = atr14[i] if np.isfinite(atr14[i]) else ps * 20.0
            scale_sd = rsd if rsd > (0.35 * a_val) else (0.35 * a_val)
            if scale_sd < ps:
                scale_sd = ps

            cash_open_px[i] = td_cash_open
            cash_bars[i] = td_cash_cnt
            cash_rmean[i] = rm
            cash_rstd[i] = rsd
            cash_mid[i] = mid_i
            cash_z[i] = (c[i] - rm) / scale_sd
            a_drift = a_val if a_val > ps else ps
            cash_drift_atr[i] = (c[i] - td_cash_open) / a_drift

            # Opening Range 30m (or 45m on M45)
            if cm_eff <= eff_or30_end:
                if h[i] > c_or30_h:
                    c_or30_h = h[i]
                if l[i] < c_or30_l:
                    c_or30_l = l[i]
                c_or30_cnt += 1
            elif c_or30_cnt >= 1:
                or30_h[i] = c_or30_h
                or30_l[i] = c_or30_l
                or30_ok[i] = 1
                if b_or30_up:
                    or30_brk_up_prior[i] = 1
                if b_or30_dn:
                    or30_brk_dn_prior[i] = 1
                if c[i] > c_or30_h:
                    b_or30_up = True
                if c[i] < c_or30_l:
                    b_or30_dn = True

            # Opening Range 60m (`13:30-14:30 UTC`)
            if cm_eff <= eff_or60_end:
                if h[i] > c_or60_h:
                    c_or60_h = h[i]
                if l[i] < c_or60_l:
                    c_or60_l = l[i]
                c_or60_cnt += 1
            elif c_or60_cnt >= 1:
                or60_h[i] = c_or60_h
                or60_l[i] = c_or60_l
                or60_ok[i] = 1
                if b_or60_up:
                    or60_brk_up_prior[i] = 1
                if b_or60_dn:
                    or60_brk_dn_prior[i] = 1
                if c[i] > c_or60_h:
                    b_or60_up = True
                if c[i] < c_or60_l:
                    b_or60_dn = True

    return (
        open_mod, close_mod,
        or30_h, or30_l, or30_ok, or30_brk_up_prior, or30_brk_dn_prior,
        or60_h, or60_l, or60_ok, or60_brk_up_prior, or60_brk_dn_prior,
        prev_cash_h, prev_cash_l, prev_cash_ok,
        cash_open_px, cash_bars, cash_rmean, cash_rstd, cash_mid, cash_z, cash_drift_atr,
        day_prev20_close, day_on_h, day_on_l, day_on_ok, day_gap_atr,
    )


def precompute_djc_indicators(family: str, ctx: Dict[str, Any]) -> Dict[str, Any]:
    """Computes strictly-causal indicators for any `DJC_01..DJC_08` family."""
    fam = str(family).strip().upper()
    if fam not in DJC_FAMILY_NAMES:
        raise ValueError(f"Unsupported DJC family: {family!r}")

    ps = float(ctx["ps"])
    tf_min = int(ctx["tf"])
    o = np.asarray(ctx["o"], dtype=np.float64)
    h = np.asarray(ctx["h"], dtype=np.float64)
    l = np.asarray(ctx["l"], dtype=np.float64)
    c = np.asarray(ctx["c"], dtype=np.float64)
    cm = np.asarray(ctx["cm"], dtype=np.int64)
    sp = np.asarray(ctx["sp"], dtype=np.float64)
    n = int(ctx["n"])

    if "bo" in ctx and "ac" in ctx:
        bo, bh, bl, bc = ctx["bo"], ctx["bh"], ctx["bl"], ctx["bc"]
        ao, ah, al, ac = ctx["ao"], ctx["ah"], ctx["al"], ctx["ac"]
    else:
        half_sp = 0.5 * sp * ps
        wick_pad = 0.20 * sp * ps
        bo, bh, bl, bc = o - half_sp, h - half_sp, l - half_sp - wick_pad, c - half_sp
        ao, ah, al, ac = o + half_sp, h + half_sp + wick_pad, l + half_sp, c + half_sp

    atr14 = atr(h, l, c, 14)
    atr14_pips = atr14 / ps
    ibs = calc_ibs(h, l, c)

    (
        open_mod, close_mod,
        or30_h, or30_l, or30_ok, or30_brk_up_p, or30_brk_dn_p,
        or60_h, or60_l, or60_ok, or60_brk_up_p, or60_brk_dn_p,
        prev_cash_h, prev_cash_l, prev_cash_ok,
        cash_open_px, cash_bars, cash_rmean, cash_rstd, cash_mid, cash_z, cash_drift_atr,
        day_prev20_close, day_on_h, day_on_l, day_on_ok, day_gap_atr,
    ) = _compute_cash_session_features_kernel(o, h, l, c, cm, atr14, tf_min, ps)

    pc = shift_past(c, 1)
    tr_bar = np.maximum(h - l, np.maximum(np.abs(h - np.where(np.isfinite(pc), pc, c)), np.abs(l - np.where(np.isfinite(pc), pc, c))))

    ind: Dict[str, Any] = {
        "family": fam,
        "symbol": str(ctx["symbol"]).upper(),
        "n": n,
        "tf": tf_min,
        "ps": ps,
        "o": o, "h": h, "l": l, "c": c, "sp": sp, "cm": cm,
        "bo": bo, "bh": bh, "bl": bl, "bc": bc,
        "ao": ao, "ah": ah, "al": al, "ac": ac,
        "o_hr": ctx["o_hr"], "c_hr": ctx["c_hr"], "c_dow": ctx["c_dow"],
        "fri_close": ctx["fri_close"], "week_end": ctx["week_end"],
        "atr_rel": ctx["atr_rel"],
        "er20": ctx["er20"],
        "h4_adx14": ctx["h4_adx14"],
        "h4_bull": ctx["h4_bull"],
        "h4_bear": ctx["h4_bear"],
        "h4_not_strong_bear": ctx["h4_not_strong_bear"],
        "h4_not_strong_bull": ctx["h4_not_strong_bull"],
        "atr14": atr14,
        "atr14_pips": atr14_pips,
        "ibs": ibs,
        "prev_c": pc,
        "prev_h": shift_past(h, 1),
        "prev_l": shift_past(l, 1),
        "prev_ibs": shift_past(ibs, 1),
        "tr_atr": tr_bar / np.maximum(atr14, ps),
        "open_mod": open_mod,
        "close_mod": close_mod,
        "or30_h": or30_h, "or30_l": or30_l, "or30_ok": or30_ok > 0,
        "or30_brk_up_p": or30_brk_up_p > 0, "or30_brk_dn_p": or30_brk_dn_p > 0,
        "or60_h": or60_h, "or60_l": or60_l, "or60_ok": or60_ok > 0,
        "or60_brk_up_p": or60_brk_up_p > 0, "or60_brk_dn_p": or60_brk_dn_p > 0,
        "prev_cash_h": prev_cash_h, "prev_cash_l": prev_cash_l, "prev_cash_ok": prev_cash_ok > 0,
        "cash_open_px": cash_open_px,
        "cash_bars": cash_bars,
        "cash_rmean": cash_rmean,
        "cash_rstd": cash_rstd,
        "cash_mid": cash_mid,
        "cash_z": cash_z,
        "prev_cash_z": shift_past(cash_z, 1),
        "cash_drift_atr": cash_drift_atr,
        "day_prev20_close": day_prev20_close,
        "day_on_h": day_on_h,
        "day_on_l": day_on_l,
        "day_on_ok": day_on_ok > 0,
        "day_gap_atr": day_gap_atr,
    }

    if fam in ("DJC_02", "DJC_05", "DJC_08"):
        ind["ema10"] = ema(c, 10)
        ind["ema20"] = ema(c, 20)
        ind["ema28"] = ema(c, 28)
        ind["rsi4"] = rsi(c, 4)
        ind["z20"] = zscore(c, 20)
    elif fam == "DJC_07":
        bb_mid, bb_up, bb_dn = bollinger(c, 20, 2.0)
        ind["bb_mid"] = bb_mid
        ind["bb_up"] = bb_up
        ind["bb_dn"] = bb_dn
        for kc_m in (1.50, 1.85, 2.20):
            _, kc_up, kc_dn = keltner(h, l, c, 20, 14, kc_m)
            sq_prev = shift_past(((bb_up < kc_up) & (bb_dn > kc_dn)).astype(np.float64), 1)
            for sq_lb in (3, 6):
                rec_sq = (
                    pd.Series(sq_prev)
                    .rolling(sq_lb, min_periods=1)
                    .max()
                    .fillna(0.0)
                    .to_numpy(np.float64)
                    > 0.5
                )
                ind[f"sq_{kc_m:.2f}_{sq_lb}"] = rec_sq

    return ind


# ==============================================================================
# 3. Parameter Grids & Signal Generators (`DJC_01 .. DJC_08`)
# ==============================================================================
def build_djc_family_grid(family: str) -> List[Dict[str, Any]]:
    fam = str(family).strip().upper()
    if fam == "DJC_01":
        raw = cartesian_grid(
            or_mins=(30, 60),
            entry_type=("breakout", "retest"),
            buf_atr=(0.05, 0.20),
            htf_filt=("none", "h4_align"),
            exit_mode=("tp_time", "chandelier_22", "ind_exit"),
            sl_tp_mh=((1.5, 3.2, 16), (1.8, 3.8, 24)),
            roll_flat=(0, -1),
        )
    elif fam == "DJC_02":
        raw = cartesian_grid(
            ref_lvl=("or", "prev_day", "either"),
            sweep_atr=(0.05, 0.20),
            htf_filt=("none", "h4_not_strong"),
            exit_mode=("tp_time", "be_ratchet", "tp_stale", "ind_exit"),
            sl_tp_mh=((1.4, 2.8, 16), (1.7, 3.4, 22)),
            roll_flat=(0, -1),
        )
    elif fam == "DJC_03":
        raw = cartesian_grid(
            sub_mode=("midday_mr", "anchor_trend"),
            z_th=(1.20, 1.65, 2.05),
            htf_filt=("none", "h4_not_strong"),
            exit_mode=("ind_exit", "tp_stale", "be_ratchet"),
            sl_tp_mh=((1.4, 2.6, 14), (1.8, 3.6, 20)),
            roll_flat=(0, -1),
        )
    elif fam == "DJC_04":
        raw = cartesian_grid(
            gap_mode=("fill", "extension"),
            gap_min=(0.25, 0.60),
            htf_filt=("none", "h4_not_strong"),
            exit_mode=("ind_exit", "be_ratchet", "tp_stale", "tp_time"),
            sl_tp_mh=((1.5, 2.8, 16), (1.9, 3.8, 24)),
            roll_flat=(0, -1),
        )
    elif fam == "DJC_05":
        raw = cartesian_grid(
            dir_mode=("long_only", "short_only", "both"),
            rsi_lo=(22.0, 30.0),
            stretch_m=(0.65, 1.15),
            htf_filt=("h4_align", "h4_not_strong"),
            exit_mode=("be_ratchet", "tp_stale", "ind_exit"),
            sl_tp_mh=((1.5, 3.0, 16), (2.0, 4.0, 24)),
            roll_flat=(0, -1),
        )
    elif fam == "DJC_06":
        raw = cartesian_grid(
            drift_mode=("follow", "fade"),
            drift_th=(0.45, 0.90, 1.40),
            htf_filt=("none", "h4_not_strong"),
            exit_mode=("tp_time", "be_ratchet", "chandelier_22", "ind_exit"),
            sl_tp_mh=((1.5, 3.0, 14), (1.8, 3.8, 22)),
            roll_flat=(-1, 0),
        )
    elif fam == "DJC_07":
        raw = cartesian_grid(
            kc_m=(1.50, 1.85, 2.20),
            sq_lb=(3, 6),
            sess_win=("post_lunch", "cash_pm"),
            htf_filt=("h4_align", "h4_not_strong"),
            exit_mode=("chandelier_22", "be_ratchet", "ind_exit"),
            sl_tp_mh=((1.5, 3.4, 18), (1.8, 4.2, 26)),
            roll_flat=(0, -1),
        )
    elif fam == "DJC_08":
        raw = cartesian_grid(
            reg_mode=("adaptive", "pullback", "ibs_fade"),
            er_th=(0.26, 0.34),
            ibs_lo=(0.22, 0.30),
            htf_filt=("h4_not_strong", "none"),
            exit_mode=("be_ratchet", "tp_stale", "ind_exit", "chandelier_22"),
            sl_tp_mh=((1.5, 3.0, 16), (1.8, 3.8, 24)),
            roll_flat=(0, -1),
        )
    else:
        raise ValueError(f"Unsupported DJC family: {family!r}")

    out: List[Dict[str, Any]] = []
    seen_keys: set[Tuple[Tuple[str, Any], ...]] = set()
    for p in raw:
        sl_m, tp_m, mh = p.pop("sl_tp_mh")
        p["sl_m"] = float(sl_m)
        p["tp_m"] = float(tp_m)
        p["max_hold"] = int(mh)
        p["atr_max"] = 2.05
        if fam == "DJC_08" and p["reg_mode"] == "pullback":
            p["ibs_lo"] = 0.25
        key = tuple(sorted(p.items()))
        if key not in seen_keys:
            seen_keys.add(key)
            out.append(p)
    return out


def _htf_masks(ind: Dict[str, Any], htf_filt: str) -> Tuple[np.ndarray, np.ndarray]:
    n = int(ind["n"])
    if htf_filt == "h4_align":
        return ind["h4_bull"], ind["h4_bear"]
    if htf_filt == "h4_not_strong":
        return ind["h4_not_strong_bear"], ind["h4_not_strong_bull"]
    ones = np.ones(n, dtype=bool)
    return ones, ones


def _signals_djc01(ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray):
    or_mins = int(params.get("or_mins", 30))
    etype = str(params.get("entry_type", "breakout"))
    buf = float(params.get("buf_atr", 0.10))
    htf_l, htf_s = _htf_masks(ind, str(params.get("htf_filt", "none")))

    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    pc, ibs, atr14, ps = ind["prev_c"], ind["ibs"], ind["atr14"], float(ind["ps"])
    om, cm = ind["open_mod"], ind["close_mod"]

    if or_mins <= 30:
        or_h, or_l, or_ok = ind["or30_h"], ind["or30_l"], ind["or30_ok"]
        bu_p, bd_p = ind["or30_brk_up_p"], ind["or30_brk_dn_p"]
    else:
        or_h, or_l, or_ok = ind["or60_h"], ind["or60_l"], ind["or60_ok"]
        bu_p, bd_p = ind["or60_brk_up_p"], ind["or60_brk_dn_p"]

    a_safe = np.maximum(atr14, ps)
    or_rng_atr = (or_h - or_l) / a_safe
    win_ok = base & or_ok & (om >= 840) & (cm <= 1170) & np.isfinite(or_rng_atr) & (or_rng_atr >= 0.30) & (or_rng_atr <= 3.80)

    if etype == "retest":
        sig_l = win_ok & bu_p & (l <= or_h + 0.35 * a_safe) & (c > or_h) & (c > o) & (ibs >= 0.54) & htf_l
        sig_s = win_ok & bd_p & (h >= or_l - 0.35 * a_safe) & (c < or_l) & (c < o) & (ibs <= 0.46) & htf_s
    else:
        up_lv = or_h + buf * a_safe
        dn_lv = or_l - buf * a_safe
        sig_l = win_ok & (c > up_lv) & (pc <= up_lv) & (c > o) & (ibs >= 0.54) & htf_l
        sig_s = win_ok & (c < dn_lv) & (pc >= dn_lv) & (c < o) & (ibs <= 0.46) & htf_s

    el = (or_ok & (c < or_h - 0.25 * a_safe)).astype(np.uint8)
    exs = (or_ok & (c > or_l + 0.25 * a_safe)).astype(np.uint8)
    return sig_l, sig_s, el, exs


def _signals_djc02(ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray):
    ref_lvl = str(params.get("ref_lvl", "either"))
    sw_atr = float(params.get("sweep_atr", 0.10))
    htf_l, htf_s = _htf_masks(ind, str(params.get("htf_filt", "none")))

    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    ph, pl, pc, ibs = ind["prev_h"], ind["prev_l"], ind["prev_c"], ind["ibs"]
    a_safe = np.maximum(ind["atr14"], float(ind["ps"]))
    om, cm = ind["open_mod"], ind["close_mod"]

    win_ok = base & (om >= 825) & (cm <= 1050)

    def _sweep_pair(lvl_h: np.ndarray, lvl_l: np.ndarray, lvl_ok: np.ndarray):
        ok_m = win_ok & lvl_ok & np.isfinite(lvl_h) & np.isfinite(lvl_l)
        wick_dn = (l < lvl_l - sw_atr * a_safe) | ((pl < lvl_l - sw_atr * a_safe) & (pc <= lvl_l))
        wick_up = (h > lvl_h + sw_atr * a_safe) | ((ph > lvl_h + sw_atr * a_safe) & (pc >= lvl_h))
        sl = ok_m & wick_dn & (c > lvl_l) & (c > o) & (ibs >= 0.54)
        ss = ok_m & wick_up & (c < lvl_h) & (c < o) & (ibs <= 0.46)
        return sl, ss

    or_l_s, or_s_s = _sweep_pair(ind["or30_h"], ind["or30_l"], ind["or30_ok"])
    pd_l_s, pd_s_s = _sweep_pair(ind["prev_cash_h"], ind["prev_cash_l"], ind["prev_cash_ok"])

    if ref_lvl == "or":
        sig_l, sig_s = or_l_s, or_s_s
        ex_h, ex_l, ex_ok = ind["or30_h"], ind["or30_l"], ind["or30_ok"]
    elif ref_lvl == "prev_day":
        sig_l, sig_s = pd_l_s, pd_s_s
        ex_h, ex_l, ex_ok = ind["prev_cash_h"], ind["prev_cash_l"], ind["prev_cash_ok"]
    else:
        sig_l = or_l_s | pd_l_s
        sig_s = or_s_s | pd_s_s
        ex_h = np.where(ind["or30_ok"], ind["or30_h"], ind["prev_cash_h"])
        ex_l = np.where(ind["or30_ok"], ind["or30_l"], ind["prev_cash_l"])
        ex_ok = ind["or30_ok"] | ind["prev_cash_ok"]

    sig_l = sig_l & htf_l
    sig_s = sig_s & htf_s
    el = (ex_ok & ((c < ex_l - 0.25 * a_safe) | (ibs >= 0.85))).astype(np.uint8)
    exs = (ex_ok & ((c > ex_h + 0.25 * a_safe) | (ibs <= 0.15))).astype(np.uint8)
    return sig_l, sig_s, el, exs


def _signals_djc03(ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray):
    sub_mode = str(params.get("sub_mode", "midday_mr"))
    z_th = float(params.get("z_th", 1.65))
    htf_l, htf_s = _htf_masks(ind, str(params.get("htf_filt", "none")))

    o, c, ibs, er20 = ind["o"], ind["c"], ind["ibs"], ind["er20"]
    om, cm = ind["open_mod"], ind["close_mod"]
    rm, mid, cz, pcz = ind["cash_rmean"], ind["cash_mid"], ind["cash_z"], ind["prev_cash_z"]
    ok_base = base & (ind["cash_bars"] >= 3) & np.isfinite(cz) & np.isfinite(mid)

    if sub_mode == "anchor_trend":
        z_t = 0.65 * z_th
        win = ok_base & (om >= 855) & (cm <= 1140) & (er20 >= 0.20) & np.isfinite(pcz)
        sig_l = win & (cz >= z_t) & (pcz < z_t) & (c > mid) & (c > o) & (ibs >= 0.55) & htf_l
        sig_s = win & (cz <= -z_t) & (pcz > -z_t) & (c < mid) & (c < o) & (ibs <= 0.45) & htf_s
        el = (np.isfinite(mid) & (c < mid)).astype(np.uint8)
        exs = (np.isfinite(mid) & (c > mid)).astype(np.uint8)
    else:
        win = ok_base & (om >= 900) & (cm <= 1110) & (er20 <= 0.44)
        sig_l = win & (cz <= -z_th) & (c < mid) & (c > o) & (ibs >= 0.50) & htf_l
        sig_s = win & (cz >= z_th) & (c > mid) & (c < o) & (ibs <= 0.50) & htf_s
        el = (np.isfinite(rm) & ((c >= rm) | (c >= mid))).astype(np.uint8)
        exs = (np.isfinite(rm) & ((c <= rm) | (c <= mid))).astype(np.uint8)
    return sig_l, sig_s, el, exs


def _signals_djc04(ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray):
    gap_mode = str(params.get("gap_mode", "fill"))
    gap_min = float(params.get("gap_min", 0.30))
    htf_l, htf_s = _htf_masks(ind, str(params.get("htf_filt", "none")))

    o, h, l, c, pc, ibs = ind["o"], ind["h"], ind["l"], ind["c"], ind["prev_c"], ind["ibs"]
    a_safe = np.maximum(ind["atr14"], float(ind["ps"]))
    om, cm = ind["open_mod"], ind["close_mod"]

    on_ok = ind["day_on_ok"]
    p20 = ind["day_prev20_close"]
    on_h, on_l = ind["day_on_h"], ind["day_on_l"]
    g_atr = ind["day_gap_atr"]
    valid = base & on_ok & np.isfinite(p20) & np.isfinite(g_atr)

    if gap_mode == "extension":
        win = valid & (om >= 810) & (cm <= 1140)
        sig_l = win & (c > on_h + 0.05 * a_safe) & (pc <= on_h + 0.05 * a_safe) & (g_atr >= -0.35) & (np.abs(g_atr) >= 0.4 * gap_min) & (c > o) & (ibs >= 0.55) & htf_l
        sig_s = win & (c < on_l - 0.05 * a_safe) & (pc >= on_l - 0.05 * a_safe) & (g_atr <= 0.35) & (np.abs(g_atr) >= 0.4 * gap_min) & (c < o) & (ibs <= 0.45) & htf_s
        on_mid = 0.5 * (on_h + on_l)
        el = (on_ok & (c < on_mid)).astype(np.uint8)
        exs = (on_ok & (c > on_mid)).astype(np.uint8)
    else:
        win = valid & (om >= 810) & (cm <= 1020)
        sig_l = win & (g_atr <= -gap_min) & (c < p20 - 0.15 * a_safe) & (c > o) & (ibs >= 0.54) & ((l <= on_l + 0.40 * a_safe) | (c > pc)) & htf_l
        sig_s = win & (g_atr >= gap_min) & (c > p20 + 0.15 * a_safe) & (c < o) & (ibs <= 0.46) & ((h >= on_h - 0.40 * a_safe) | (c < pc)) & htf_s
        el = (on_ok & (c >= p20)).astype(np.uint8)
        exs = (on_ok & (c <= p20)).astype(np.uint8)
    return sig_l, sig_s, el, exs


def _signals_djc05(ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray):
    dir_mode = str(params.get("dir_mode", "both")).lower()
    rsi_lo = float(params.get("rsi_lo", 25.0))
    stretch_m = float(params.get("stretch_m", 0.80))
    htf_l, htf_s = _htf_masks(ind, str(params.get("htf_filt", "h4_not_strong")))

    c, ibs = ind["c"], ind["ibs"]
    ema20, rsi4, tr_atr = ind["ema20"], ind["rsi4"], ind["tr_atr"]
    a_safe = np.maximum(ind["atr14"], float(ind["ps"]))
    om, cm = ind["open_mod"], ind["close_mod"]

    win = base & (om >= 810) & (cm <= 1200) & np.isfinite(ema20) & np.isfinite(rsi4) & (tr_atr >= 0.65)
    dist_atr = (c - ema20) / a_safe

    n = int(ind["n"])
    sig_l = np.zeros(n, dtype=bool)
    sig_s = np.zeros(n, dtype=bool)
    if dir_mode in ("long_only", "both"):
        sig_l = win & htf_l & (rsi4 <= rsi_lo) & (dist_atr <= -stretch_m) & (ibs >= 0.40)
    if dir_mode in ("short_only", "both"):
        sig_s = win & htf_s & (rsi4 >= (100.0 - rsi_lo)) & (dist_atr >= stretch_m) & (ibs <= 0.60)

    el = (np.isfinite(ema20) & ((c >= ema20) | (rsi4 >= 74.0))).astype(np.uint8)
    exs = (np.isfinite(ema20) & ((c <= ema20) | (rsi4 <= 26.0))).astype(np.uint8)
    return sig_l, sig_s, el, exs


def _signals_djc06(ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray):
    drift_mode = str(params.get("drift_mode", "follow"))
    drift_th = float(params.get("drift_th", 0.70))
    htf_l, htf_s = _htf_masks(ind, str(params.get("htf_filt", "none")))

    o, c, ibs = ind["o"], ind["c"], ind["ibs"]
    mid, rm, d_atr = ind["cash_mid"], ind["cash_rmean"], ind["cash_drift_atr"]
    om, cm = ind["open_mod"], ind["close_mod"]

    win = base & (ind["cash_bars"] >= 4) & (om >= 1080) & (cm <= 1230) & np.isfinite(d_atr) & np.isfinite(mid)
    if drift_mode == "fade":
        f_th = drift_th + 0.50
        sig_l = win & (d_atr <= -f_th) & (c > o) & (ibs >= 0.55) & htf_l
        sig_s = win & (d_atr >= f_th) & (c < o) & (ibs <= 0.45) & htf_s
        el = (np.isfinite(rm) & (c >= rm)).astype(np.uint8)
        exs = (np.isfinite(rm) & (c <= rm)).astype(np.uint8)
    else:
        sig_l = win & (d_atr >= drift_th) & (c >= mid) & (c > o) & (ibs >= 0.54) & htf_l
        sig_s = win & (d_atr <= -drift_th) & (c <= mid) & (c < o) & (ibs <= 0.46) & htf_s
        el = (np.isfinite(mid) & (c < mid)).astype(np.uint8)
        exs = (np.isfinite(mid) & (c > mid)).astype(np.uint8)
    return sig_l, sig_s, el, exs


def _signals_djc07(ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray):
    kc_m = float(params.get("kc_m", 1.50))
    sq_lb = int(params.get("sq_lb", 4))
    sess_win = str(params.get("sess_win", "post_lunch"))
    htf_l, htf_s = _htf_masks(ind, str(params.get("htf_filt", "h4_not_strong")))

    o, c, pc, ibs = ind["o"], ind["c"], ind["prev_c"], ind["ibs"]
    bb_mid, bb_up, bb_dn = ind["bb_mid"], ind["bb_up"], ind["bb_dn"]
    om, cm = ind["open_mod"], ind["close_mod"]

    sq_key = f"sq_{kc_m:.2f}_{sq_lb}"
    if sq_key in ind:
        rec_sq = ind[sq_key]
    else:
        _, kc_up, kc_dn = keltner(ind["h"], ind["l"], c, 20, 14, kc_m)
        sq_prev = shift_past(((bb_up < kc_up) & (bb_dn > kc_dn)).astype(np.float64), 1)
        rec_sq = pd.Series(sq_prev).rolling(sq_lb, min_periods=1).max().fillna(0.0).to_numpy(np.float64) > 0.5

    start_m = 960 if sess_win == "post_lunch" else 900
    win = base & (om >= start_m) & (cm <= 1200) & rec_sq & np.isfinite(bb_up) & np.isfinite(pc)
    sig_l = win & (c > bb_up) & (pc <= bb_up) & (c > o) & (ibs >= 0.54) & htf_l
    sig_s = win & (c < bb_dn) & (pc >= bb_dn) & (c < o) & (ibs <= 0.46) & htf_s
    el = (np.isfinite(bb_mid) & (c < bb_mid)).astype(np.uint8)
    exs = (np.isfinite(bb_mid) & (c > bb_mid)).astype(np.uint8)
    return sig_l, sig_s, el, exs


def _signals_djc08(ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray):
    reg_mode = str(params.get("reg_mode", "adaptive"))
    er_th = float(params.get("er_th", 0.30))
    ibs_lo = float(params.get("ibs_lo", 0.25))
    htf_l, htf_s = _htf_masks(ind, str(params.get("htf_filt", "h4_not_strong")))

    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    ibs, pibs, er20 = ind["ibs"], ind["prev_ibs"], ind["er20"]
    e10, e28, z20 = ind["ema10"], ind["ema28"], ind["z20"]
    om, cm = ind["open_mod"], ind["close_mod"]

    win = base & (om >= 810) & (cm <= 1200) & np.isfinite(e28) & np.isfinite(z20)
    pb_l = win & (er20 >= er_th) & (e10 > e28) & ((l <= e10) | (pibs <= 0.38)) & (c > e10) & (c > o) & (ibs >= 0.54) & htf_l
    pb_s = win & (er20 >= er_th) & (e10 < e28) & ((h >= e10) | (pibs >= 0.62)) & (c < e10) & (c < o) & (ibs <= 0.46) & htf_s

    chop_th = er_th * 0.72
    fd_l = win & (er20 <= chop_th) & (ibs <= ibs_lo) & (z20 <= -0.95) & htf_l
    fd_s = win & (er20 <= chop_th) & (ibs >= 1.0 - ibs_lo) & (z20 >= 0.95) & htf_s

    if reg_mode == "pullback":
        sig_l, sig_s = pb_l, pb_s
    elif reg_mode == "ibs_fade":
        sig_l, sig_s = fd_l, fd_s
    else:
        sig_l = pb_l | fd_l
        sig_s = pb_s | fd_s

    el = (((er20 < chop_th) & (ibs >= 0.78)) | (np.isfinite(e28) & (c < e28))).astype(np.uint8)
    exs = (((er20 < chop_th) & (ibs <= 0.22)) | (np.isfinite(e28) & (c > e28))).astype(np.uint8)
    return sig_l, sig_s, el, exs


_DJC_SIGNAL_MAP = {
    "DJC_01": _signals_djc01,
    "DJC_02": _signals_djc02,
    "DJC_03": _signals_djc03,
    "DJC_04": _signals_djc04,
    "DJC_05": _signals_djc05,
    "DJC_06": _signals_djc06,
    "DJC_07": _signals_djc07,
    "DJC_08": _signals_djc08,
}


def compute_djc_raw_entries(
    family: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    max_sp: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    fam = str(family).strip().upper()
    sym = validate_dji30_symbol(str(ind.get("symbol", TARGET_SYMBOL)))
    spec = get_macro_asset_spec(sym)
    max_sl_p = float(spec["max_sl_pips"])

    n = int(ind["n"])
    atr14_p = ind["atr14_pips"]
    amax = float(params.get("atr_max", 2.05))
    sl_m_f = float(params.get("sl_m", 1.5))
    base_ok = (
        (np.arange(n) >= 25)
        & np.isfinite(atr14_p)
        & (ind["atr_rel"] <= amax)
        & (atr14_p * sl_m_f <= max_sl_p * 1.85)
        & (ind["sp"] <= float(max_sp))
    )
    sig_l, sig_s, el, ex_s = dispatch_family_signals(fam, ind, params, base_ok, _DJC_SIGNAL_MAP)
    es = np.zeros(n, dtype=np.int8)
    es[sig_l & ~sig_s] = 1
    es[sig_s & ~sig_l] = -1
    return es, el, ex_s, int(np.count_nonzero(es))


def compute_djc_signals(
    family: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    max_sp: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    sym = validate_dji30_symbol(str(ind.get("symbol", TARGET_SYMBOL)))
    spec = get_macro_asset_spec(sym)
    comm_p, base_slip, _ = get_asset_friction(sym)
    max_sl_p = float(spec["max_sl_pips"])

    es, el, ex_s, cnt = compute_djc_raw_entries(family, ind, params, max_sp)
    n = int(ind["n"])
    ex_mode = str(params.get("exit_mode", "tp_time"))
    if ex_mode not in VALID_EXIT_MODES:
        raise ValueError(f"Unsupported exit_mode {ex_mode!r}; valid: {VALID_EXIT_MODES}")

    el_use, ex_use, stale, ratchet, trail_m, be_trig = _exit_flags_from_mode(ex_mode, el, ex_s, n)
    min_sl = 7.0
    atr_safe = np.nan_to_num(ind["atr14_pips"], nan=25.0)
    sl_a = np.clip(atr_safe * float(params["sl_m"]), min_sl, max_sl_p)
    tp_a = np.clip(atr_safe * float(params["tp_m"]), min_sl * 1.5, max_sl_p * 3.2)

    roll_flat = int(params.get("roll_flat", 0))
    if roll_flat not in (0, -1):
        roll_flat = 0
    sigs = build_dynamic_exit_signals_v3(
        es, el_use, ex_use, sl_a, tp_a,
        max(5, int(params["max_hold"])),
        ind["fri_close"], ind["week_end"], ind["c_hr"],
        ind["bo"], ind["bh"], ind["bl"], ind["bc"],
        ind["ao"], ind["ah"], ind["al"], ind["ac"],
        ind["atr14"], float(ind["ps"]), float(comm_p), float(base_slip),
        stale, ratchet, roll_flat, trail_m, be_trig,
        int(params.get("loss_cd", 0)),
        float(params.get("adv_cut", 0.0)),
        int(params.get("prog_lock", 0)),
    )
    return sigs, sl_a, tp_a, cnt


# ==============================================================================
# 4. M15 Composite Engine (`2X`/`3X`, `trail=False` & `trail=True`, Near-Misses)
# ==============================================================================
def build_djc_m15_component_arrays(
    m15_ctx: Dict[str, Any],
    comp_spec: Dict[str, Any],
    max_sp: float,
    tf_ctx_cache: Optional[Dict[int, Dict[str, Any]]] = None,
    ind_cache: Optional[Dict[Tuple[str, int], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    tf_min = int(comp_spec["tf"])
    fam = str(comp_spec["family"]).upper()
    params = dict(comp_spec["params"])
    sym = validate_dji30_symbol(str(m15_ctx.get("symbol", TARGET_SYMBOL)))
    spec = get_macro_asset_spec(sym)
    ps = float(spec["pip_size"])
    sp_floor = float(spec["spread_floor_pips"])
    max_sl_p = float(spec["max_sl_pips"])

    m15_bars = m15_ctx["bars"]
    n15 = int(m15_ctx["n"])
    bms15 = m15_ctx["cm"]

    if tf_min == 15:
        ctx_k = m15_ctx
    elif tf_ctx_cache is not None and tf_min in tf_ctx_cache:
        ctx_k = tf_ctx_cache[tf_min]
    else:
        bars_k = resample_causal_bars(m15_bars, timeframe_min=tf_min, pip_size=ps)
        o_k = bars_k["open"].to_numpy(np.float64)
        h_k = bars_k["high"].to_numpy(np.float64)
        l_k = bars_k["low"].to_numpy(np.float64)
        c_k = bars_k["close"].to_numpy(np.float64)
        sp_k = np.maximum(bars_k["spread_pips"].to_numpy(np.float64), sp_floor)
        o_hr_k = get_session_hours(bars_k, tf_min).astype(np.int8)
        c_hr_k = bars_k.index.hour.to_numpy(np.int8)
        c_dow_k = bars_k.index.dayofweek.to_numpy(np.int8)
        bms_k = bars_k["close_time_ms"].to_numpy(np.int64)
        htf_df = pd.DataFrame(
            {
                "atr_rel": m15_ctx["atr_rel"],
                "h4_adx14": m15_ctx["h4_adx14"],
                "h4_bull": m15_ctx["h4_bull"].astype(np.float64),
                "h4_bear": m15_ctx["h4_bear"].astype(np.float64),
                "h4_nsb": m15_ctx["h4_not_strong_bear"].astype(np.float64),
                "h4_nsu": m15_ctx["h4_not_strong_bull"].astype(np.float64),
            },
            index=m15_bars.index,
        )
        htf_al = align_htf_to_ltf(bars_k, htf_df)
        ctx_k = {
            "symbol": sym,
            "n": len(bars_k),
            "tf": tf_min,
            "ps": ps,
            "bars": bars_k,
            "o": o_k, "h": h_k, "l": l_k, "c": c_k, "sp": sp_k,
            "o_hr": o_hr_k, "c_hr": c_hr_k, "c_dow": c_dow_k, "cm": bms_k,
            "fri_close": np.zeros(len(bars_k), dtype=np.uint8),
            "week_end": np.zeros(len(bars_k), dtype=np.uint8),
            "atr_rel": htf_al["atr_rel"].fillna(1.0).to_numpy(np.float64),
            "h4_adx14": htf_al["h4_adx14"].fillna(20.0).to_numpy(np.float64),
            "er20": er(c_k, 20),
            "h4_bull": htf_al["h4_bull"].fillna(0.0).to_numpy(np.float64) > 0.5,
            "h4_bear": htf_al["h4_bear"].fillna(0.0).to_numpy(np.float64) > 0.5,
            "h4_not_strong_bear": htf_al["h4_nsb"].fillna(1.0).to_numpy(np.float64) > 0.5,
            "h4_not_strong_bull": htf_al["h4_nsu"].fillna(1.0).to_numpy(np.float64) > 0.5,
        }
        if tf_ctx_cache is not None:
            tf_ctx_cache[tf_min] = ctx_k

    if ind_cache is not None and (fam, tf_min) in ind_cache:
        ind = ind_cache[(fam, tf_min)]
    else:
        ind = precompute_djc_indicators(fam, ctx_k)
        if ind_cache is not None:
            ind_cache[(fam, tf_min)] = ind

    es_k, el_k, exs_k, _ = compute_djc_raw_entries(fam, ind, params, max_sp)
    ex_mode = str(params.get("exit_mode", "tp_time"))
    if ex_mode not in VALID_EXIT_MODES:
        raise ValueError(f"Unsupported exit_mode {ex_mode!r}; valid: {VALID_EXIT_MODES}")
    el_use, ex_use, stale, ratchet, trail_m, be_trig = _exit_flags_from_mode(
        ex_mode, el_k, exs_k, int(ctx_k["n"])
    )
    atr_safe_p = np.nan_to_num(ind["atr14_pips"], nan=25.0)
    sl_k = np.clip(atr_safe_p * float(params["sl_m"]), 7.0, max_sl_p)
    tp_k = np.clip(atr_safe_p * float(params["tp_m"]), 10.5, max_sl_p * 3.2)
    atr_px_k = np.nan_to_num(ind["atr14"], nan=25.0 * ps)

    es15 = np.zeros(n15, dtype=np.int8)
    el15 = np.zeros(n15, dtype=np.uint8)
    exs15 = np.zeros(n15, dtype=np.uint8)
    sl15 = np.full(n15, 25.0, dtype=np.float64)
    tp15 = np.full(n15, 50.0, dtype=np.float64)
    atr15 = np.zeros(n15, dtype=np.float64)

    if tf_min == 15:
        es15, el15, exs15, sl15, tp15, atr15 = es_k, el_use, ex_use, sl_k, tp_k, atr_px_k
    else:
        bms_k = ctx_k["cm"]
        pos = np.searchsorted(bms15, bms_k)
        valid_m = (pos < n15) & (bms15[np.minimum(pos, max(n15 - 1, 0))] == bms_k)
        idx15 = pos[valid_m]
        es15[idx15] = es_k[valid_m]
        el15[idx15] = el_use[valid_m]
        exs15[idx15] = ex_use[valid_m]
        sl15[idx15] = sl_k[valid_m]
        tp15[idx15] = tp_k[valid_m]
        atr15[idx15] = atr_px_k[valid_m]

    scale = max(1, tf_min // 15)
    rf = int(params.get("roll_flat", 0))
    if rf not in (0, -1):
        rf = 0
    return {
        "es": es15, "el": el15, "exs": exs15,
        "sl": sl15, "tp": tp15, "atr": atr15,
        "mh": int(max(5, int(params["max_hold"])) * scale),
        "stale": int(stale * scale),
        "ratchet": int(ratchet),
        "roll_flat": rf,
        "trail": float(trail_m),
        "be_trig": float(be_trig),
        "adv_cut": float(params.get("adv_cut", 0.0)),
        "prog_lock": int(params.get("prog_lock", 0)),
    }


def compute_djc_composite_m15_signals(
    m15_ctx: Dict[str, Any],
    comp_specs: List[Dict[str, Any]],
    max_sp: float,
    precomp_list: Optional[List[Dict[str, Any]]] = None,
    comp_meta: Optional[Dict[str, Any]] = None,
    enable_trail: Optional[bool] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if precomp_list is None:
        tf_cache: Dict[int, Dict[str, Any]] = {}
        ind_cache: Dict[Tuple[str, int], Dict[str, Any]] = {}
        precomp_list = [
            build_djc_m15_component_arrays(m15_ctx, sp_c, max_sp, tf_cache, ind_cache)
            for sp_c in comp_specs
        ]
    es_mat = np.vstack([p["es"] for p in precomp_list]).astype(np.int8)
    el_mat = np.vstack([p["el"] for p in precomp_list]).astype(np.uint8)
    exs_mat = np.vstack([p["exs"] for p in precomp_list]).astype(np.uint8)
    sl_mat = np.vstack([p["sl"] for p in precomp_list]).astype(np.float64)
    tp_mat = np.vstack([p["tp"] for p in precomp_list]).astype(np.float64)
    atr_mat = np.vstack([p["atr"] for p in precomp_list]).astype(np.float64)
    mh_arr = np.asarray([p["mh"] for p in precomp_list], dtype=np.int32)
    stale_arr = np.asarray([p["stale"] for p in precomp_list], dtype=np.int32)
    ratch_arr = np.asarray([p["ratchet"] for p in precomp_list], dtype=np.int8)
    roll_arr = np.asarray([p.get("roll_flat", 0) for p in precomp_list], dtype=np.int8)

    eff_trail = enable_trail if enable_trail is not None else (comp_meta or {}).get("enable_trail")
    if eff_trail is True:
        trail_arr = np.asarray(
            [float(p.get("trail", 0.0)) if float(p.get("trail", 0.0)) > 0.0 else 2.2 for p in precomp_list],
            dtype=np.float64,
        )
    elif eff_trail is False:
        trail_arr = np.zeros(len(precomp_list), dtype=np.float64)
    else:
        trail_arr = np.asarray([p.get("trail", 0.0) for p in precomp_list], dtype=np.float64)

    be_trig_arr = np.asarray([p.get("be_trig", 1.25) for p in precomp_list], dtype=np.float64)
    adv_cut_arr = np.asarray([p.get("adv_cut", 0.0) for p in precomp_list], dtype=np.float64)
    prog_lock_arr = np.asarray([p.get("prog_lock", 0) for p in precomp_list], dtype=np.int8)

    sym = validate_dji30_symbol(str(m15_ctx.get("symbol", TARGET_SYMBOL)))
    spec = get_macro_asset_spec(sym)
    ps = float(spec["pip_size"])
    comm_p, base_slip, _ = get_asset_friction(sym)
    if "bo" in m15_ctx and "ac" in m15_ctx:
        bo15, bh15, bl15, bc15 = m15_ctx["bo"], m15_ctx["bh"], m15_ctx["bl"], m15_ctx["bc"]
        ao15, ah15, al15, ac15 = m15_ctx["ao"], m15_ctx["ah"], m15_ctx["al"], m15_ctx["ac"]
    else:
        sp15 = np.maximum(np.asarray(m15_ctx["sp"], dtype=np.float64), float(spec["spread_floor_pips"]))
        half_sp = 0.5 * sp15 * ps
        wick_pad = 0.20 * sp15 * ps
        o15, h15, l15, c15 = m15_ctx["o"], m15_ctx["h"], m15_ctx["l"], m15_ctx["c"]
        bo15, bh15, bl15, bc15 = o15 - half_sp, h15 - half_sp, l15 - half_sp - wick_pad, c15 - half_sp
        ao15, ah15, al15, ac15 = o15 + half_sp, h15 + half_sp + wick_pad, l15 + half_sp, c15 + half_sp

    fri_close = m15_ctx.get("fri_close", np.zeros(int(m15_ctx["n"]), dtype=np.uint8))
    c_dow15 = m15_ctx["c_dow"] if "c_dow" in m15_ctx else m15_ctx["bars"].index.dayofweek.to_numpy(np.int8)
    meta = comp_meta or {}
    return _merge_composite_m15_kernel_v2(
        es_mat, el_mat, exs_mat, sl_mat, tp_mat, atr_mat,
        mh_arr, stale_arr, ratch_arr, roll_arr,
        trail_arr, be_trig_arr, adv_cut_arr, prog_lock_arr,
        fri_close, m15_ctx["week_end"], m15_ctx["c_hr"], c_dow15,
        bo15, bh15, bl15, bc15, ao15, ah15, al15, ac15,
        ps, float(comm_p), float(base_slip),
        int(meta.get("loss_cd", 0)),
        float(meta.get("adv_cut", 0.0)),
        int(meta.get("prog_lock", 0)),
        int(meta.get("fri_cut", 0)),
    )


def _count_pos_halves(ev: Dict[str, Any]) -> int:
    return sum(
        1
        for sk in ("sub1", "sub2", "sub3", "sub4")
        if float(ev.get(sk, {}).get("net", 0.0)) > 0.0 and float(ev.get(sk, {}).get("pf", 0.0)) >= 1.00
    )


def _is_comp_pool_eligible(ev: Dict[str, Any], min_trades: int = 24) -> bool:
    """
    Collects BOTH net-positive balanced AND single-direction near-misses with
    `pos_halves >= 3` from `sub1..sub4` into the `2X`/`3X` composite pool.
    """
    if ev.get("tier", "REJECTED") != "REJECTED":
        return True
    pos_halves = _count_pos_halves(ev)
    if pos_halves < 3:
        return False
    seg_a = ev.get("seg_a", {})
    seg_b = ev.get("seg_b", {})
    st_a = ev.get("stress_era_a", {})
    st_b = ev.get("stress_era_b", {})
    comb = ev.get("combined", {})
    if float(seg_a.get("net", 0.0)) <= 0.0 or float(seg_b.get("net", 0.0)) <= 0.0:
        return False
    if float(st_a.get("net", 0.0)) <= 0.0 and float(st_b.get("net", 0.0)) <= 0.0 and float(ev.get("stress_13x", {}).get("net", 0.0)) <= 0.0:
        return False
    if int(comb.get("trades", 0)) < min_trades or float(comb.get("pf", 0.0)) < 1.05:
        return False
    if min(float(seg_a.get("pf", 0.0)), float(seg_b.get("pf", 0.0))) < 1.01:
        return False
    return True


def _cand_dir_caps(cand: Dict[str, Any]) -> Tuple[bool, bool]:
    dm = str(cand.get("params", {}).get("dir_mode", "both")).lower()
    if dm == "long_only":
        return True, False
    if dm == "short_only":
        return False, True
    return True, True


def run_djc_composite_search(
    m15_segments: List[Dict[str, Any]],
    comp_pool: List[Dict[str, Any]],
    *,
    target_risk_usd: float = 90.0,
    max_composites: int = 12,
    overlap_pct: float = 22.0,
    enable_trail: bool = False,
) -> List[Dict[str, Any]]:
    """Builds `2X` & `3X` M15 composites (`trail=False` or `trail=True`) over Discovery candidates."""
    spec = get_macro_asset_spec(TARGET_SYMBOL)
    max_sp = float(spec["max_spread"])
    min_lot = float(spec["min_lot"])
    max_lot = float(spec["max_lot"])
    t_risk = float(target_risk_usd)

    sorted_pool = sorted(
        comp_pool,
        key=lambda x: (
            1 if x.get("disc_tier", "REJECTED") != "REJECTED" else 0,
            int(x.get("pos_halves", 0)),
            float(x.get("disc_score", 0.0)),
            float(x.get("diag_score", 0.0)),
        ),
        reverse=True,
    )
    ov_lim = float(overlap_pct)
    comps: List[Dict[str, Any]] = []
    for c in sorted_pool:
        if not c.get("disc_ts"):
            continue
        if any(_sym_overlap_pct(c["disc_ts"], sel["disc_ts"]) >= ov_lim for sel in comps):
            continue
        comps.append(c)
        if len(comps) >= 24:
            break
    if len(comps) < 2:
        return []

    tf_caches: List[Dict[int, Dict[str, Any]]] = [{} for _ in m15_segments]
    ind_caches: List[Dict[Tuple[str, int], Dict[str, Any]]] = [{} for _ in m15_segments]
    comp_seg_arrays: List[List[Dict[str, Any]]] = [
        [
            build_djc_m15_component_arrays(seg_ctx, c, max_sp, tf_caches[si], ind_caches[si])
            for si, seg_ctx in enumerate(m15_segments)
        ]
        for c in comps
    ]

    def _tuple_has_both_dirs(idxs: Tuple[int, ...]) -> bool:
        has_l = False
        has_s = False
        for i in idxs:
            cl, cs = _cand_dir_caps(comps[i])
            has_l = has_l or cl
            has_s = has_s or cs
        return has_l and has_s

    def _eval_idx_tuple(idxs: Tuple[int, ...]) -> Dict[str, Any]:
        sub_specs = [comps[i] for i in idxs]
        comp_meta = {"enable_trail": bool(enable_trail)}
        seg_sigs = [
            compute_djc_composite_m15_signals(
                m15_segments[si],
                sub_specs,
                max_sp,
                precomp_list=[comp_seg_arrays[i][si] for i in idxs],
                comp_meta=comp_meta,
                enable_trail=bool(enable_trail),
            )
            for si in range(len(m15_segments))
        ]
        ev = evaluate_multiasset_candidate(
            m15_segments,
            seg_sigs,
            max_spread=max_sp,
            rollover_flat=-1,
            target_risk_usd=t_risk,
            min_lot=min_lot,
            max_lot=max_lot,
        )
        tr_tag = "TR" if enable_trail else "NT"
        fam_code = f"DJC_COMP_{tr_tag}"
        idx_tag = "_" + "".join(f"{i:02d}" for i in idxs)
        prefix = f"{TARGET_SYMBOL}_DJC_{tr_tag}_{len(idxs)}X_" + "_".join(
            f"{comps[i]['family']}M{comps[i]['tf']}" for i in idxs
        )
        cid = prefix[: 64 - len(idx_tag)] + idx_tag
        return {
            "candidate_id": cid,
            "symbol": TARGET_SYMBOL,
            "family": fam_code,
            "family_name": f"DJI30_CASH_COMPOSITE_{len(idxs)}X_{tr_tag}",
            "tf": 15,
            "enable_trail": bool(enable_trail),
            "comp_meta": comp_meta,
            "idxs": list(idxs),
            "components": [
                {
                    "candidate_id": comps[i]["candidate_id"],
                    "family": comps[i]["family"],
                    "tf": int(comps[i]["tf"]),
                    "params": dict(comps[i]["params"]),
                }
                for i in idxs
            ],
            "max_spread": max_sp,
            "sizing_mode": "atr_norm",
            "target_risk_usd": t_risk,
            "min_lot": min_lot,
            "max_lot": max_lot,
            "pos_halves": _count_pos_halves(ev),
            "disc_tier": ev["tier"],
            "disc_score": ev["score"],
            "diag_score": ev["diag_score"],
            "disc_viability": ev["viability"],
            "disc_era_a": ev["seg_a"],
            "disc_era_b": ev["seg_b"],
            "disc_combined": ev["combined"],
            "disc_ts": ev["trade_ts"],
        }

    n_c = len(comps)
    pair_ok = [[False] * n_c for _ in range(n_c)]
    for i in range(n_c):
        for j in range(i + 1, n_c):
            if _sym_overlap_pct(comps[i]["disc_ts"], comps[j]["disc_ts"]) < ov_lim:
                pair_ok[i][j] = pair_ok[j][i] = True

    evaluated: List[Dict[str, Any]] = []
    for i in range(n_c):
        for j in range(i + 1, n_c):
            if pair_ok[i][j] and _tuple_has_both_dirs((i, j)):
                evaluated.append(_eval_idx_tuple((i, j)))

    evaluated.sort(
        key=lambda x: (
            1 if x["disc_tier"] != "REJECTED" else 0,
            float(x["disc_score"]),
            float(x["diag_score"]),
        ),
        reverse=True,
    )
    top_2x = [tuple(e["idxs"]) for e in evaluated[:14]]
    seen_tups = set(top_2x)
    for a, b in top_2x:
        for k in range(n_c):
            if k in (a, b) or not (pair_ok[a][k] and pair_ok[b][k]):
                continue
            tup = tuple(sorted((a, b, k)))
            if tup not in seen_tups and _tuple_has_both_dirs(tup):
                seen_tups.add(tup)
                evaluated.append(_eval_idx_tuple(tup))

    evaluated.sort(
        key=lambda x: (
            2 if x["disc_tier"] in ("STRICT_DISC", "HIGH_FREQ_DISC") else (1 if x["disc_tier"] != "REJECTED" else 0),
            float(x["disc_score"]),
            float(x["diag_score"]),
        ),
        reverse=True,
    )
    out: List[Dict[str, Any]] = []
    for cand in evaluated:
        if cand["disc_tier"] == "REJECTED":
            continue
        if any(_sym_overlap_pct(cand["disc_ts"], sel["disc_ts"]) >= PEER_OVERLAP_MAX_PCT for sel in out):
            continue
        out.append(cand)
        if len(out) >= max_composites:
            break
    return out


# ==============================================================================
# 5. Existing `v5.2/strategies/DJI30/*.py` Overlap Screening (`< 25%`)
# ==============================================================================
def _load_existing_dji30_disc_ts(
    strat_dir: Optional[Path],
    disc_df: pd.DataFrame,
    split_info: Dict[str, Any],
    tf_segments: Optional[Dict[int, List[Dict[str, Any]]]] = None,
) -> List[Tuple[str, List[int]]]:
    """
    Loads existing `v5.2/strategies/DJI30/*.py` strategies (with
    `register_macro_miner_specs()` called first!) and computes their Discovery
    trade timestamps across `Seg 0..3` for `< 25%` overlap filtering.
    """
    register_macro_miner_specs()
    if strat_dir is None:
        return []
    base = Path(strat_dir)
    cand_dir = base / TARGET_SYMBOL if (base / TARGET_SYMBOL).is_dir() else base
    if not cand_dir.is_dir():
        return []

    py_files = sorted(cand_dir.glob("*.py"))
    if not py_files:
        return []

    spec = get_macro_asset_spec(TARGET_SYMBOL)
    ps = float(spec["pip_size"])
    pip_val = float(spec["pip_val_usd"])
    comm_p = round(float(spec["comm_usd"]) / max(pip_val, 1e-9), 4)
    base_slip = float(spec["base_slip"])
    seg_cache: Dict[int, List[Dict[str, Any]]] = tf_segments if tf_segments is not None else {}
    out: List[Tuple[str, List[int]]] = []

    for py_path in py_files:
        try:
            ns: Dict[str, Any] = {"__name__": f"djc_existing_{py_path.stem}", "__file__": str(py_path)}
            exec(compile(py_path.read_text(encoding="utf-8"), str(py_path), "exec"), ns)
            strat_cls = ns.get("Strategy")
            if strat_cls is None:
                continue
            ms = float(getattr(strat_cls, "max_spread", spec["max_spread"]))

            if "COMPONENTS" in ns:
                comps = list(ns["COMPONENTS"])
                if 15 not in seg_cache:
                    seg_cache[15] = load_dji30_tf_segments(disc_df, split_info, 15)
                m15_segs = seg_cache[15]
                comp_meta = dict(ns.get("COMP_META", {}))
                fams = {str(c.get("family", "")).upper() for c in comps}
                if all(f in DJC_FAMILY_NAMES for f in fams):
                    seg_sigs = [
                        compute_djc_composite_m15_signals(ctx, comps, ms, comp_meta=comp_meta)
                        for ctx in m15_segs
                    ]
                else:
                    from ta_edge_sop.four_frontiers.index_specialist_miner import compute_index_composite_m15_signals
                    seg_sigs = [
                        compute_index_composite_m15_signals(ctx, comps, ms, comp_meta=comp_meta)
                        for ctx in m15_segs
                    ]
                ts_list: List[int] = []
                for ctx, (sigs, sl_a, tp_a) in zip(m15_segs, seg_sigs):
                    _, _, _, b, _ = _sim_segment_bars_with_sl(
                        sigs, sl_a, tp_a,
                        ctx["bo"], ctx["bh"], ctx["bl"], ctx["bc"],
                        ctx["ao"], ctx["ah"], ctx["al"], ctx["ac"],
                        ctx["sp"], ctx["c_hr"], ctx["week_end"], ctx["wks"],
                        ps, comm_p, base_slip, ms, 1.0, -1,
                    )
                    if len(b) > 0:
                        ts_list.extend(int(x) for x in ctx["cm"][b])
                if ts_list:
                    out.append((py_path.stem, ts_list))
            elif "FAMILY" in ns and "PARAMS" in ns:
                fam = str(ns["FAMILY"]).strip().upper()
                tf_min = int(getattr(strat_cls, "tf_min", 60))
                params = dict(ns["PARAMS"])
                if tf_min not in seg_cache:
                    seg_cache[tf_min] = load_dji30_tf_segments(disc_df, split_info, tf_min)
                segs = seg_cache[tf_min]
                seg_sigs = []
                if fam in DJC_FAMILY_NAMES:
                    for ctx in segs:
                        ind = precompute_djc_indicators(fam, ctx)
                        s_a, sl_a, tp_a, _ = compute_djc_signals(fam, ind, params, ms)
                        seg_sigs.append((s_a, sl_a, tp_a))
                elif "ix_sess" in params or "dir_mode" in params or fam.startswith(("IX_", "WAVE")):
                    from ta_edge_sop.four_frontiers.index_specialist_miner import (
                        compute_index_signals,
                        precompute_index_indicators,
                    )
                    for ctx in segs:
                        ind = precompute_index_indicators(fam, ctx)
                        s_a, sl_a, tp_a, _ = compute_index_signals(fam, ind, params, ms)
                        seg_sigs.append((s_a, sl_a, tp_a))
                elif fam in PLAN3_FAMILY_NAMES:
                    for ctx in segs:
                        ind = precompute_multiasset_indicators(fam, ctx)
                        s_a, sl_a, tp_a, _ = compute_multiasset_signals(fam, ind, params, ms)
                        seg_sigs.append((s_a, sl_a, tp_a))
                else:
                    for ctx in segs:
                        ind = precompute_family_indicators(fam, ctx)
                        s_a, sl_a, tp_a, _ = compute_family_signals(fam, ind, params, ms)
                        seg_sigs.append((s_a, sl_a, tp_a))

                roll_flat = int(params.get("roll_flat", 0))
                ts_list = []
                for ctx, (sigs, sl_a, tp_a) in zip(segs, seg_sigs):
                    _, _, _, b, _ = _sim_segment_bars_with_sl(
                        sigs, sl_a, tp_a,
                        ctx["bo"], ctx["bh"], ctx["bl"], ctx["bc"],
                        ctx["ao"], ctx["ah"], ctx["al"], ctx["ac"],
                        ctx["sp"], ctx["c_hr"], ctx["week_end"], ctx["wks"],
                        ps, comm_p, base_slip, ms, 1.0, roll_flat,
                    )
                    if len(b) > 0:
                        ts_list.extend(int(x) for x in ctx["cm"][b])
                if ts_list:
                    out.append((py_path.stem, ts_list))
        except Exception as exc:
            print(f"  [EXISTING OVERLAP SKIP] {py_path.name}: {exc}", flush=True)
    return out


# ==============================================================================
# 6. Standalone & Composite Strategy Renderers + Gate-0 Truncation Audit
# ==============================================================================
def build_djc_live_context(
    ticks: np.ndarray,
    tf_min: int,
    symbol: str = TARGET_SYMBOL,
    pip_size: Optional[float] = None,
    spread_floor_pips: float = 1.0,
) -> Optional[Dict[str, Any]]:
    """
    Strictly-causal live tick-to-context builder matching `_build_multiasset_segment_context`
    across `M15`, `M30`, `M45` with zero lookahead.
    """
    sym = validate_dji30_symbol(symbol)
    register_macro_miner_specs()
    ps = float(pip_size if pip_size is not None else PIP_SIZES[sym])
    base_bars = build_causal_time_bars(ticks, timeframe_min=15, pip_size=ps)
    if base_bars.empty:
        return None
    base_bars["spread_pips"] = np.maximum(
        base_bars["spread_pips"].to_numpy(np.float64), float(spread_floor_pips)
    )
    bars = base_bars if int(tf_min) == 15 else resample_causal_bars(base_bars, timeframe_min=int(tf_min), pip_size=ps)
    if bars.empty:
        return None

    h1 = bars if int(tf_min) == 60 else resample_causal_bars(base_bars, timeframe_min=60, pip_size=ps)
    if h1.empty:
        return None
    h1_h, h1_l, h1_c = h1["high"].to_numpy(np.float64), h1["low"].to_numpy(np.float64), h1["close"].to_numpy(np.float64)
    h1_df = pd.DataFrame(
        {"atr_rel": atr(h1_h, h1_l, h1_c, 14) / np.maximum(atr(h1_h, h1_l, h1_c, 50), 1e-9)},
        index=h1.index,
    )
    atr_rel = (h1_df if int(tf_min) == 60 else align_htf_to_ltf(bars, h1_df))["atr_rel"].fillna(1.0).to_numpy(np.float64)

    h4 = bars if int(tf_min) == 240 else resample_causal_bars(base_bars, timeframe_min=240, pip_size=ps)
    if h4.empty:
        return None
    h4_h, h4_l_a, h4_c = h4["high"].to_numpy(np.float64), h4["low"].to_numpy(np.float64), h4["close"].to_numpy(np.float64)
    h4_df = pd.DataFrame(
        {
            "h4_e20": ema(h4_c, 20),
            "h4_e50": ema(h4_c, 50),
            "h4_e90": ema(h4_c, 90),
            "h4_adx14": adx(h4_h, h4_l_a, h4_c, 14),
            "h4_atr": np.maximum(atr(h4_h, h4_l_a, h4_c, 14) / ps, 3.0),
        },
        index=h4.index,
    )
    h4_al = h4_df if int(tf_min) == 240 else align_htf_to_ltf(bars, h4_df)

    o = bars["open"].to_numpy(np.float64)
    h = bars["high"].to_numpy(np.float64)
    l = bars["low"].to_numpy(np.float64)
    c = bars["close"].to_numpy(np.float64)
    sp = np.maximum(bars["spread_pips"].to_numpy(np.float64), float(spread_floor_pips))
    half_sp = 0.5 * sp * ps
    wick_pad = 0.20 * sp * ps
    bo, bh, bl, bc = o - half_sp, h - half_sp, l - half_sp - wick_pad, c - half_sp
    ao, ah, al, ac = o + half_sp, h + half_sp + wick_pad, l + half_sp, c + half_sp

    o_hr = get_session_hours(bars, int(tf_min)).astype(np.int8)
    c_hr = bars.index.hour.to_numpy(np.int8)
    c_dow = bars.index.dayofweek.to_numpy(np.int8)
    bms = bars["close_time_ms"].to_numpy(np.int64)
    fri_close, week_end = compute_multiasset_week_end(bms, c_dow, c_hr)

    h4_e20 = h4_al["h4_e20"].to_numpy(np.float64)
    h4_e50 = h4_al["h4_e50"].to_numpy(np.float64)
    h4_e90 = h4_al["h4_e90"].to_numpy(np.float64)
    h4_adx14 = h4_al["h4_adx14"].to_numpy(np.float64)
    h4_atr = h4_al["h4_atr"].to_numpy(np.float64)
    h4_slope = (h4_e20 - h4_e50) / np.maximum(h4_atr * ps, 1e-9)
    d1_slope = (h4_e20 - h4_e90) / np.maximum(h4_atr * ps, 1e-9)

    return {
        "symbol": sym,
        "n": len(bars),
        "tf": int(tf_min),
        "ps": ps,
        "bars": bars,
        "o": o, "h": h, "l": l, "c": c, "sp": sp, "cm": bms,
        "bo": bo, "bh": bh, "bl": bl, "bc": bc,
        "ao": ao, "ah": ah, "al": al, "ac": ac,
        "o_hr": o_hr, "c_hr": c_hr, "c_dow": c_dow,
        "fri_close": fri_close,
        "week_end": week_end,
        "atr_rel": atr_rel,
        "er20": er(c, 20),
        "h4_adx14": h4_adx14,
        "h4_ema20": h4_e20,
        "h4_ema50": h4_e50,
        "h4_ema90": h4_e90,
        "h4_atr14": h4_atr,
        "h4_bull": np.isfinite(h4_e50) & (h4_e20 > h4_e50),
        "h4_bear": np.isfinite(h4_e50) & (h4_e20 < h4_e50),
        "h4_not_strong_bear": np.isfinite(h4_slope) & (h4_slope >= -0.7),
        "h4_not_strong_bull": np.isfinite(h4_slope) & (h4_slope <= 0.7),
        "d1_bull": np.isfinite(h4_e90) & (h4_e20 > h4_e90),
        "d1_bear": np.isfinite(h4_e90) & (h4_e20 < h4_e90),
        "d1_not_runaway_bear": np.isfinite(d1_slope) & (d1_slope >= -1.1),
        "d1_not_runaway_bull": np.isfinite(d1_slope) & (d1_slope <= 1.1),
    }


def _map_bar_signals_to_ticks(
    ticks: np.ndarray,
    bms: np.ndarray,
    bar_sigs: np.ndarray,
    bar_sl: np.ndarray,
    bar_tp: np.ndarray,
    ps: float,
    max_spread: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_ticks = len(ticks)
    sigs = np.zeros(n_ticks, dtype=np.int8)
    sl_arr = np.zeros(n_ticks, dtype=np.float64)
    tp_arr = np.zeros(n_ticks, dtype=np.float64)
    tick_ts = ticks["timestamp"]
    t_bid = ticks["bid"]
    t_ask = ticks["ask"]
    for bi in np.where(bar_sigs != 0)[0]:
        ti = int(np.searchsorted(tick_ts, bms[bi], side="left"))
        if 0 <= ti < n_ticks:
            bs = bar_sigs[bi]
            if bs == 2 or ((t_ask[ti] - t_bid[ti]) / ps <= max_spread):
                sigs[ti] = bs
                sl_arr[ti] = bar_sl[bi]
                tp_arr[ti] = bar_tp[bi]
    return sigs, sl_arr, tp_arr


def render_djc_standalone_strategy(cand: Dict[str, Any]) -> str:
    sym = validate_dji30_symbol(str(cand.get("symbol", TARGET_SYMBOL)))
    spec = get_macro_asset_spec(sym)
    family = str(cand["family"]).upper()
    tf_min = int(cand["tf"])
    params = dict(cand["params"])
    fam_name = DJC_FAMILY_NAMES.get(family, family)
    max_sp = float(cand.get("max_spread", spec["max_spread"]))
    t_risk = float(cand.get("target_risk_usd", spec["target_risk_usd"]))
    min_lot = float(cand.get("min_lot", spec["min_lot"]))
    max_lot = float(cand.get("max_lot", spec["max_lot"]))
    sp_floor = float(spec["spread_floor_pips"])
    cid = str(cand.get("candidate_id", f"{sym}_{family}_M{tf_min}"))

    return f'''#!/usr/bin/env python3
"""DJI30 Cash-Session Standalone Strategy: {family} {fam_name} ({sym} M{tf_min})"""
from __future__ import annotations
from typing import Any, Dict, Optional, Tuple
import numpy as np
from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD
from ta_edge_sop.four_frontiers.dukascopy_macro_miner import register_macro_miner_specs
from ta_edge_sop.four_frontiers.dji30_cash_session_miner import (
    _map_bar_signals_to_ticks,
    build_djc_live_context,
    compute_djc_signals,
    precompute_djc_indicators,
)

register_macro_miner_specs()

FAMILY = {family!r}
PARAMS: Dict[str, Any] = {params!r}


class Dji30CashSessionStrategy:
    name = "{cid}"
    tf_min = {tf_min}
    max_spread = {max_sp}
    spread_floor_pips = {sp_floor}
    sizing_mode = "atr_norm"
    target_risk_usd = {t_risk}
    min_lot = {min_lot}
    max_lot = {max_lot}

    def __init__(self, symbol: str = "{sym}", asset: Optional[str] = None, pip_size: Optional[float] = None, **kwargs):
        register_macro_miner_specs()
        self.symbol = (asset or symbol or "{sym}").upper()
        self.pip_size = float(pip_size if pip_size is not None else PIP_SIZES[self.symbol])

    def compute_lots(self, sl_pips: float) -> float:
        pv = float(PIP_VALUES_USD[self.symbol])
        return float(np.round(np.clip(self.target_risk_usd / (max(float(sl_pips), 5.0) * pv), self.min_lot, self.max_lot), 2))

    def generate_signals(self, ticks: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_ticks = len(ticks)
        if n_ticks == 0:
            return np.zeros(0, dtype=np.int8), np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        ctx = build_djc_live_context(
            ticks, tf_min=self.tf_min, symbol=self.symbol,
            pip_size=self.pip_size, spread_floor_pips=self.spread_floor_pips,
        )
        if ctx is None:
            return np.zeros(n_ticks, dtype=np.int8), np.zeros(n_ticks, dtype=np.float64), np.zeros(n_ticks, dtype=np.float64)
        ind = precompute_djc_indicators(FAMILY, ctx)
        bar_sigs, bar_sl, bar_tp, _ = compute_djc_signals(FAMILY, ind, PARAMS, self.max_spread)
        return _map_bar_signals_to_ticks(ticks, ctx["cm"], bar_sigs, bar_sl, bar_tp, self.pip_size, self.max_spread)


Strategy = Dji30CashSessionStrategy
'''


def render_djc_composite_strategy(cand: Dict[str, Any]) -> str:
    sym = validate_dji30_symbol(str(cand.get("symbol", TARGET_SYMBOL)))
    spec = get_macro_asset_spec(sym)
    cid = str(cand["candidate_id"])
    specs = [{"family": c["family"], "tf": int(c["tf"]), "params": dict(c["params"])} for c in cand["components"]]
    comp_meta = dict(cand.get("comp_meta", {}))
    if "enable_trail" in cand and cand["enable_trail"] is not None and "enable_trail" not in comp_meta:
        comp_meta["enable_trail"] = bool(cand["enable_trail"])
    max_sp = float(cand.get("max_spread", spec["max_spread"]))
    t_risk = float(cand.get("target_risk_usd", spec["target_risk_usd"]))
    min_lot = float(cand.get("min_lot", spec["min_lot"]))
    max_lot = float(cand.get("max_lot", spec["max_lot"]))
    sp_floor = float(spec["spread_floor_pips"])

    return f'''#!/usr/bin/env python3
"""DJI30 Cash-Session Standalone Composite Strategy: {cid} ({sym})"""
from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD
from ta_edge_sop.four_frontiers.dukascopy_macro_miner import register_macro_miner_specs
from ta_edge_sop.four_frontiers.dji30_cash_session_miner import (
    _map_bar_signals_to_ticks,
    build_djc_live_context,
    compute_djc_composite_m15_signals,
)

register_macro_miner_specs()

COMPONENTS: List[Dict[str, Any]] = {specs!r}
COMP_META: Dict[str, Any] = {comp_meta!r}


class Dji30CashCompositeStrategy:
    name = "{cid}"
    tf_min = 15
    max_spread = {max_sp}
    spread_floor_pips = {sp_floor}
    sizing_mode = "atr_norm"
    target_risk_usd = {t_risk}
    min_lot = {min_lot}
    max_lot = {max_lot}

    def __init__(self, symbol: str = "{sym}", asset: Optional[str] = None, pip_size: Optional[float] = None, **kwargs):
        register_macro_miner_specs()
        self.symbol = (asset or symbol or "{sym}").upper()
        self.pip_size = float(pip_size if pip_size is not None else PIP_SIZES[self.symbol])

    def compute_lots(self, sl_pips: float) -> float:
        pv = float(PIP_VALUES_USD[self.symbol])
        return float(np.round(np.clip(self.target_risk_usd / (max(float(sl_pips), 5.0) * pv), self.min_lot, self.max_lot), 2))

    def generate_signals(self, ticks: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_ticks = len(ticks)
        if n_ticks == 0:
            return np.zeros(0, dtype=np.int8), np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        m15_ctx = build_djc_live_context(
            ticks, tf_min=15, symbol=self.symbol,
            pip_size=self.pip_size, spread_floor_pips=self.spread_floor_pips,
        )
        if m15_ctx is None:
            return np.zeros(n_ticks, dtype=np.int8), np.zeros(n_ticks, dtype=np.float64), np.zeros(n_ticks, dtype=np.float64)
        bar_sigs, bar_sl, bar_tp = compute_djc_composite_m15_signals(
            m15_ctx, COMPONENTS, self.max_spread, comp_meta=COMP_META
        )
        return _map_bar_signals_to_ticks(ticks, m15_ctx["cm"], bar_sigs, bar_sl, bar_tp, self.pip_size, self.max_spread)


Strategy = Dji30CashCompositeStrategy
'''


def render_djc_strategy(cand: Dict[str, Any]) -> str:
    if "components" in cand:
        return render_djc_composite_strategy(cand)
    return render_djc_standalone_strategy(cand)


def _check_ctx_prefix_truncation(
    ticks: np.ndarray,
    tf_min: int,
    family: str,
    params: Dict[str, Any],
    max_sp: float,
    ps: float,
) -> Tuple[int, int]:
    """Direct ctx-level prefix-truncation audit on precompute + signal calculation."""
    ctx_full = build_djc_live_context(ticks, tf_min=tf_min, symbol=TARGET_SYMBOL, pip_size=ps, spread_floor_pips=1.0)
    if ctx_full is None:
        return 0, 0
    ind_full = precompute_djc_indicators(family, ctx_full)
    sigs_full, sl_full, tp_full, _ = compute_djc_signals(family, ind_full, params, max_sp)
    nz_bars = np.where(sigs_full != 0)[0]
    if len(nz_bars) == 0:
        return 0, 0

    tick_ts = ticks["timestamp"]
    violations = 0
    tested = 0
    for bi in nz_bars[:3]:
        b_close_ms = int(ctx_full["cm"][bi])
        ti = int(np.searchsorted(tick_ts, b_close_ms, side="left"))
        if ti >= len(ticks):
            continue
        tested += 1
        ctx_sub = build_djc_live_context(
            ticks[: ti + 1].copy(), tf_min=tf_min, symbol=TARGET_SYMBOL, pip_size=ps, spread_floor_pips=1.0
        )
        if ctx_sub is None:
            violations += 1
            continue
        pos = int(np.searchsorted(ctx_sub["cm"], b_close_ms))
        if pos >= len(ctx_sub["cm"]) or int(ctx_sub["cm"][pos]) != b_close_ms:
            violations += 1
            continue
        ind_sub = precompute_djc_indicators(family, ctx_sub)
        sigs_sub, sl_sub, tp_sub, _ = compute_djc_signals(family, ind_sub, params, max_sp)
        if int(sigs_sub[pos]) != int(sigs_full[bi]):
            violations += 1
        if abs(float(sl_sub[pos]) - float(sl_full[bi])) > 1e-6:
            violations += 1
        if abs(float(tp_sub[pos]) - float(tp_full[bi])) > 1e-6:
            violations += 1
    return tested, violations


def verify_djc_strategy(
    code_str: str,
    symbol: str = TARGET_SYMBOL,
    test_ticks: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Gate-0 audit:
      1. `ast.parse` syntax check & forbidden-symbol scan.
      2. `smoke_test_rendered_strategy(code_str, symbol="DJI30")` (`0` violations).
      3. Valid `compute_lots` + realistic cash-session `DJI30` tick truncation check (`0` violations).
    """
    sym = validate_dji30_symbol(symbol)
    for bad in FORBIDDEN_SYMBOLS:
        if bad in code_str:
            raise AssertionError(f"Forbidden symbol {bad!r} leaked into rendered strategy!")

    ast.parse(code_str)
    smoke = smoke_test_rendered_strategy(code_str, symbol=sym)
    if not smoke.get("ok") or int(smoke.get("violations", 1)) != 0:
        return smoke

    spec = get_macro_asset_spec(sym)
    ps = float(spec["pip_size"])
    ns: Dict[str, Any] = {"__name__": "djc_gate0_verify", "__file__": str(ROOT_DIR / "v5.2" / "djc_gate0.py")}
    exec(compile(code_str, "<djc_gate0_verify>", "exec"), ns)
    inst = ns["Strategy"](symbol=sym, asset=sym, pip_size=ps)
    lot_val = float(inst.compute_lots(50.0))
    if not (float(spec["min_lot"]) <= lot_val <= float(spec["max_lot"])):
        return {
            "ok": False,
            "emitted_signals": int(smoke["emitted_signals"]),
            "tested_signals": int(smoke["tested_signals"]),
            "violations": int(smoke["violations"]) + 1,
            "error": f"Invalid compute_lots(50.0)={lot_val}",
        }

    ticks_chk = test_ticks if test_ticks is not None else synthesize_dji30_cash_test_ticks(n_days=28)
    sigs, sl_a, tp_a = inst.generate_signals(ticks_chk)
    nz = np.where(sigs != 0)[0]
    violations = int(smoke["violations"])
    tested = int(smoke["tested_signals"])
    for idx in nz[:3]:
        tested += 1
        tr_sigs, tr_sl, tr_tp = inst.generate_signals(ticks_chk[: idx + 1].copy())
        if int(tr_sigs[idx]) != int(sigs[idx]):
            violations += 1
        if abs(float(tr_sl[idx]) - float(sl_a[idx])) > 1e-6:
            violations += 1
        if abs(float(tr_tp[idx]) - float(tp_a[idx])) > 1e-6:
            violations += 1

    return {
        "ok": bool(smoke["ok"] and violations == 0),
        "emitted_signals": int(max(int(smoke["emitted_signals"]), len(nz))),
        "tested_signals": int(tested),
        "violations": int(violations),
    }


# ==============================================================================
# 7. Corrupt-Parquet-Safe Blind Dual-Era Raw-Tick Holdout (`workers=1`, `1.35x`)
# ==============================================================================
def _load_holdout_chunk_safe(era_dir: Path, chunk_weeks: List[int]) -> Tuple[np.ndarray, int]:
    """
    Loads Holdout chunk via `_load_era_holdout_chunk_with_warmup`, with a
    corrupt-parquet try/except guard that skips unreadable weekly files on fallback.
    """
    try:
        return _load_era_holdout_chunk_with_warmup(era_dir, chunk_weeks)
    except Exception as exc:
        warnings.warn(
            f"[HOLDOUT PARQUET GUARD] _load_era_holdout_chunk_with_warmup failed for {era_dir} weeks={chunk_weeks}: {exc}",
            RuntimeWarning,
        )
    if not chunk_weeks:
        return np.empty(0, dtype=TICK_DTYPE), 0
    first_w = int(chunk_weeks[0])
    parts: List[np.ndarray] = []
    warmup_cnt = 0
    for w in range(max(1, first_w - 4), first_w):
        wp = _resolve_week_parquet(era_dir, w)
        if wp is not None:
            try:
                arr = load_ticks(wp, mmap=True)
                if len(arr) > 0:
                    parts.append(arr)
                    warmup_cnt += len(arr)
            except Exception as exc_w:
                warnings.warn(f"[HOLDOUT SKIP CORRUPT WARMUP] {wp}: {exc_w}", RuntimeWarning)
    target_cnt = 0
    for w in chunk_weeks:
        tp = _resolve_week_parquet(era_dir, int(w))
        if tp is not None:
            try:
                arr = load_ticks(tp, mmap=True)
                if len(arr) > 0:
                    parts.append(arr)
                    target_cnt += len(arr)
            except Exception as exc_t:
                warnings.warn(f"[HOLDOUT SKIP CORRUPT TARGET] {tp}: {exc_t}", RuntimeWarning)
    if target_cnt == 0 or not parts:
        return np.empty(0, dtype=TICK_DTYPE), 0
    if len(parts) == 1:
        return parts[0], warmup_cnt
    return np.concatenate(parts), warmup_cnt


def evaluate_djc_holdout(
    split_info: Dict[str, Any],
    finalists: List[Dict[str, Any]],
) -> None:
    """
    Blind Dual-Era Raw-Tick Holdout evaluator (`workers=1` for OOM safety):
      - `1.0x` baseline (`base_slip=1.0`)
      - `1.35x` widened spread (`_widen_spread(ticks, 1.35)`, `inst.max_spread = orig_ms * 1.35`, `stress_slip=2.0`)
      - `run_matching_loop(..., enforce_subsequent_tick=True)`
      - Graded via `grade_dual_era_viability(..., stage="HOLDOUT")`
    """
    if not finalists:
        return
    register_macro_miner_specs()
    spec = get_macro_asset_spec(TARGET_SYMBOL)
    ps = float(spec["pip_size"])
    pip_val = float(spec["pip_val_usd"])
    min_lot = float(spec["min_lot"])
    max_lot = float(spec["max_lot"])
    comm_p = round(float(spec["comm_usd"]) / max(pip_val, 1e-9), 4)
    base_slip = float(spec["base_slip"])
    stress_slip = float(spec["stress_slip"])

    compiled: List[Tuple[Dict[str, Any], Any]] = []
    for f in finalists:
        cid = str(f["candidate_id"])
        ns: Dict[str, Any] = {"__name__": f"djc_ho_{cid}", "__file__": str(ROOT_DIR / "v5.2" / f"{cid}.py")}
        exec(compile(f["code_str"], f"<{cid}>", "exec"), ns)
        compiled.append((f, ns["Strategy"](symbol=TARGET_SYMBOL, asset=TARGET_SYMBOL, pip_size=ps)))

    for era_key, era_info in (("holdout_era_a", split_info["eras"][0]), ("holdout_era_b", split_info["eras"][1])):
        era_dir = Path(era_info["era_dir"])
        weeks = sorted(int(w) for w in era_info["holdout_weeks"])
        chunks = [weeks[i : i + 10] for i in range(0, len(weeks), 10)]
        agg: Dict[str, Dict[str, List[Any]]] = {
            f["candidate_id"]: {"p_base": [], "sl_base": [], "ts_base": [], "ex_base": [], "p_st": [], "sl_st": [], "ex_st": []}
            for f in finalists
        }

        for ch in chunks:
            ticks, w_cnt = _load_holdout_chunk_safe(era_dir, ch)
            if len(ticks) <= 500 or len(ticks) <= w_cnt:
                continue
            min_entry_ts = int(ticks["timestamp"][w_cnt]) if 0 < w_cnt < len(ticks) else 0

            for f, inst in compiled:
                cid = str(f["candidate_id"])
                sigs, sl_a, tp_a = inst.generate_signals(ticks)
                if np.any(sigs != 0):
                    tr = run_matching_loop(
                        ticks=ticks,
                        signals=sigs,
                        pip_size=ps,
                        sl_pips=sl_a,
                        tp_pips=tp_a,
                        use_slippage=True,
                        close_at_end=True,
                        commission_pips=comm_p,
                        entry_slippage_pips=base_slip,
                        min_entry_timestamp=min_entry_ts,
                        enforce_subsequent_tick=True,
                    )
                    if len(tr) > 0:
                        agg[cid]["p_base"].extend(tr["pips"].astype(np.float64).tolist())
                        agg[cid]["ts_base"].extend(tr["entry_time"].astype(np.int64).tolist())
                        agg[cid]["ex_base"].extend(tr["exit_time"].astype(np.int64).tolist())
                        sig_m = (sigs == 1) | (sigs == -1)
                        sl_map = dict(zip(ticks["timestamp"][sig_m].tolist(), sl_a[sig_m].tolist()))
                        agg[cid]["sl_base"].extend([float(sl_map.get(int(st), 30.0)) for st in tr["signal_time"]])

            ticks_st = _widen_spread(ticks, 1.35)
            del ticks
            gc.collect()

            for f, inst in compiled:
                cid = str(f["candidate_id"])
                orig_ms = float(getattr(inst, "max_spread", spec["max_spread"]))
                inst.max_spread = orig_ms * 1.35
                try:
                    sigs_st, sl_st, tp_st = inst.generate_signals(ticks_st)
                finally:
                    inst.max_spread = orig_ms
                if np.any(sigs_st != 0):
                    tr_st = run_matching_loop(
                        ticks=ticks_st,
                        signals=sigs_st,
                        pip_size=ps,
                        sl_pips=sl_st,
                        tp_pips=tp_st,
                        use_slippage=True,
                        close_at_end=True,
                        commission_pips=comm_p,
                        entry_slippage_pips=stress_slip,
                        min_entry_timestamp=min_entry_ts,
                        enforce_subsequent_tick=True,
                    )
                    if len(tr_st) > 0:
                        agg[cid]["p_st"].extend(tr_st["pips"].astype(np.float64).tolist())
                        agg[cid]["ex_st"].extend(tr_st["exit_time"].astype(np.int64).tolist())
                        sig_ms = (sigs_st == 1) | (sigs_st == -1)
                        sl_maps = dict(zip(ticks_st["timestamp"][sig_ms].tolist(), sl_st[sig_ms].tolist()))
                        agg[cid]["sl_st"].extend([float(sl_maps.get(int(st), 30.0)) for st in tr_st["signal_time"]])

            del ticks_st
            gc.collect()

        era_yrs = max(float(len(weeks)) / 52.0, 0.25)
        for f, inst in compiled:
            cid = str(f["candidate_id"])
            t_risk = float(getattr(inst, "target_risk_usd", f.get("target_risk_usd", spec["target_risk_usd"])))
            p_arr = np.asarray(agg[cid]["p_base"], dtype=np.float64)
            sl_arr = np.asarray(agg[cid]["sl_base"], dtype=np.float64)
            st_arr = np.asarray(agg[cid]["p_st"], dtype=np.float64)
            sl_s_arr = np.asarray(agg[cid]["sl_st"], dtype=np.float64)

            f[era_key] = compute_account_metrics(
                p_arr, TARGET_SYMBOL, era_yrs,
                entry_sl_pips=sl_arr, target_risk_usd=t_risk, min_lot=min_lot, max_lot=max_lot,
            )
            f[f"{era_key}_stress"] = compute_account_metrics(
                st_arr, TARGET_SYMBOL, era_yrs,
                entry_sl_pips=sl_s_arr, target_risk_usd=t_risk, min_lot=min_lot, max_lot=max_lot,
            )
            lots_b = (
                np.round(np.clip(t_risk / (np.maximum(sl_arr, 5.0) * pip_val), min_lot, max_lot), 2)
                if len(p_arr) > 0 else np.empty(0, dtype=np.float64)
            )
            lots_s = (
                np.round(np.clip(t_risk / (np.maximum(sl_s_arr, 5.0) * pip_val), min_lot, max_lot), 2)
                if len(st_arr) > 0 else np.empty(0, dtype=np.float64)
            )
            ret_pct = (p_arr * lots_b * pip_val) / 100.0 if len(p_arr) > 0 else np.empty(0, dtype=np.float64)
            st_ret_pct = (st_arr * lots_s * pip_val) / 100.0 if len(st_arr) > 0 else np.empty(0, dtype=np.float64)
            f[f"{era_key}_ts"] = sorted(int(x) for x in agg[cid]["ts_base"])
            f[f"{era_key}_tr"] = [[int(ts_x), round(float(r), 4)] for ts_x, r in sorted(zip(agg[cid]["ex_base"], ret_pct.tolist()))]
            f[f"{era_key}_stress_tr"] = [[int(ts_x), round(float(r), 4)] for ts_x, r in sorted(zip(agg[cid]["ex_st"], st_ret_pct.tolist()))]

    for f in finalists:
        h_tier, h_viab = grade_dual_era_viability(
            f["holdout_era_a"],
            f["holdout_era_b"],
            f["holdout_era_a_stress"],
            f["holdout_era_b_stress"],
            stage="HOLDOUT",
        )
        f["holdout_tier"] = h_tier
        f["holdout_viability"] = h_viab


# ==============================================================================
# 8. Synthetic Self-Test Generator & Full Verification Suite
# ==============================================================================
def synthesize_dji30_cash_test_ticks(n_days: int = 36) -> np.ndarray:
    """
    Deterministic multi-day synthetic `DJI30` `TICK_DTYPE` stream spanning
    overnight sessions, `13:30 UTC` gaps, Opening Range breakouts/retests/sweeps,
    midday mean-reversion/drift, afternoon squeeze expansions, power-hour drifts,
    and alternating Kaufman-ER regimes so ALL 8 `DJC_*` families + composites
    emit `>= 3` signals cleanly.
    """
    start_ts = int(pd.Timestamp("2024-02-05T00:00:00Z").timestamp() * 1000)
    step_ms = 5 * 60_000  # 5-min ticks -> 3 ticks per M15 bar
    rows_ts: List[int] = []
    rows_bid: List[float] = []
    rows_ask: List[float] = []

    price = 38500.0
    cur_day_ts = start_ts
    generated_days = 0
    cal_idx = 0
    while generated_days < n_days:
        dt = pd.Timestamp(cur_day_ts, unit="ms", tz="UTC")
        if dt.dayofweek >= 5:
            cur_day_ts += DAY_MS
            cal_idx += 1
            continue

        # Multi-day macro regime switch (alternating bull, bear, range across days)
        cyc = generated_days % 6
        macro_dir = 1.0 if cyc in (0, 1, 2) else -1.0
        half_sp = 2.0  # spread = 4.0 pips (<= 15.0)

        # Overnight gap jump at 13:30 UTC on alternating days (`DJC_04`)
        gap_sign = 1.0 if (generated_days % 2 == 0) else -1.0
        day_open_jump = gap_sign * 115.0

        for step in range(288):
            ts_ms = cur_day_ts + step * step_ms
            mod = step * 5

            # Compression-expansion days (`cyc in (1, 4)`): tight horizontal coil 12:00..17:30 -> breakout (`DJC_07`)
            if cyc in (1, 4):
                if mod < 720:
                    delta = 6.0 * np.sin(0.25 * step + generated_days * 0.7) + 1.2 * macro_dir
                elif 720 <= mod < 1050:
                    # Alternating tick oscillation inside M15 bar: creates healthy ATR wicks with near-zero close drift!
                    in_bar = step % 3
                    if in_bar == 0:
                        delta = 22.0
                    elif in_bar == 1:
                        delta = -44.0
                    else:
                        delta = 22.0 + 1.2 * np.sin(0.5 * step)
                elif 1050 <= mod < 1140:
                    delta = macro_dir * 45.0 if mod < 1095 else macro_dir * 8.0
                elif 1140 <= mod < 1230:
                    delta = macro_dir * 12.0 + 6.0 * np.sin(0.35 * step)
                else:
                    delta = 4.0 * np.sin(0.3 * step)
            # Overnight 00:00..13:30 UTC: gentle oscillation
            elif mod < 810:
                delta = 7.5 * np.sin(0.25 * step + generated_days * 0.7) + 1.5 * macro_dir
            # 13:30 UTC cash open auction & gap (`DJC_04`)
            elif mod == 810:
                delta = day_open_jump
            # 13:30..14:00 UTC OR window: tight quiet range (`DJC_01` / `DJC_02`)
            elif 810 < mod < 840:
                delta = 4.0 * np.sin(0.9 * step)
            # 14:00..15:00 UTC: breakout or liquidity sweep fakeout + retest (`DJC_01`, `DJC_02`, `DJC_04`)
            elif 840 <= mod < 900:
                if cyc in (0, 3):
                    # Sweep & reverse
                    phase = mod - 840
                    if phase < 20:
                        delta = -gap_sign * 42.0
                    elif phase < 40:
                        delta = gap_sign * 52.0
                    else:
                        delta = macro_dir * 12.0
                else:
                    # Directional breakout + pullback retest
                    phase = mod - 840
                    if phase < 25:
                        delta = macro_dir * 26.0
                    elif phase < 40:
                        delta = -macro_dir * 24.0
                    else:
                        delta = macro_dir * 22.0
            # 15:00..16:30 UTC: sharp stretch + midday snapback (`DJC_03`, `DJC_05`)
            elif 900 <= mod < 990:
                phase = mod - 900
                if phase < 35:
                    delta = -macro_dir * 38.0
                elif phase < 65:
                    delta = macro_dir * 42.0
                else:
                    delta = 3.0 * np.cos(0.7 * step)
            # 16:30..18:00 UTC: post-lunch compression -> expansion (`DJC_07`, `DJC_08`)
            elif 990 <= mod < 1080:
                phase = mod - 990
                if phase < 55:
                    delta = 1.8 * np.sin(1.1 * step)
                else:
                    delta = macro_dir * 45.0
            # 18:00..20:30 UTC: power-hour institutional drift (`DJC_06`, `DJC_08`)
            elif 1080 <= mod < 1230:
                if cyc in (2, 5):
                    delta = -macro_dir * 14.0 + 18.0 * np.sin(0.55 * step)
                else:
                    delta = macro_dir * 16.0 + 8.0 * np.sin(0.35 * step)
            else:
                delta = 5.0 * np.sin(0.3 * step)

            price = max(25000.0, price + float(delta))
            rows_ts.append(ts_ms)
            rows_bid.append(price - half_sp)
            rows_ask.append(price + half_sp)

        cur_day_ts += DAY_MS
        generated_days += 1
        cal_idx += 1

    ticks = np.zeros(len(rows_ts), dtype=TICK_DTYPE)
    ticks["timestamp"] = np.asarray(rows_ts, dtype=np.int64)
    ticks["bid"] = np.asarray(rows_bid, dtype=np.float64)
    ticks["ask"] = np.asarray(rows_ask, dtype=np.float64)
    return ticks


def run_self_test() -> Dict[str, Any]:
    """
    Runs end-to-end deterministic self-test:
      1. Generates deterministic multi-day `DJI30` ticks spanning UTC cash open,
         overnight gaps, midday, squeeze, and power-hour.
      2. Verifies `>= 3` signals on ALL `8/8` `DJC_01..DJC_08` families + `trail=False`/`trail=True`
         composites across `M15`/`M30`/`M45`.
      3. Runs direct `ctx` prefix-truncation check -> `0` violations.
      4. Renders standalone `.py` for all `8` families + both composites, runs `ast.parse`,
         and verifies `smoke_test_rendered_strategy(..., symbol="DJI30")` + synthetic stream
         prefix-truncation -> `0` violations.
    """
    register_macro_miner_specs()
    spec = get_macro_asset_spec(TARGET_SYMBOL)
    ps = float(spec["pip_size"])
    max_sp = float(spec["max_spread"])
    ticks = synthesize_dji30_cash_test_ticks(n_days=38)

    test_configs: Dict[str, Tuple[int, Dict[str, Any]]] = {
        "DJC_01": (15, {
            "or_mins": 30, "entry_type": "breakout", "buf_atr": 0.05, "htf_filt": "none",
            "exit_mode": "tp_time", "sl_m": 1.5, "tp_m": 3.0, "max_hold": 16, "roll_flat": 0, "atr_max": 3.0,
        }),
        "DJC_02": (15, {
            "ref_lvl": "either", "sweep_atr": 0.02, "htf_filt": "none",
            "exit_mode": "be_ratchet", "sl_m": 1.4, "tp_m": 2.8, "max_hold": 16, "roll_flat": 0, "atr_max": 3.0,
        }),
        "DJC_03": (15, {
            "sub_mode": "midday_mr", "z_th": 0.85, "htf_filt": "none",
            "exit_mode": "ind_exit", "sl_m": 1.5, "tp_m": 2.8, "max_hold": 14, "roll_flat": 0, "atr_max": 3.0,
        }),
        "DJC_04": (15, {
            "gap_mode": "fill", "gap_min": 0.20, "htf_filt": "none",
            "exit_mode": "tp_stale", "sl_m": 1.5, "tp_m": 2.8, "max_hold": 16, "roll_flat": 0, "atr_max": 3.0,
        }),
        "DJC_05": (30, {
            "dir_mode": "both", "rsi_lo": 32.0, "stretch_m": 0.45, "htf_filt": "none",
            "exit_mode": "be_ratchet", "sl_m": 1.5, "tp_m": 3.0, "max_hold": 16, "roll_flat": 0, "atr_max": 3.0,
        }),
        "DJC_06": (15, {
            "drift_mode": "follow", "drift_th": 0.30, "htf_filt": "none",
            "exit_mode": "chandelier_22", "sl_m": 1.5, "tp_m": 3.2, "max_hold": 14, "roll_flat": -1, "atr_max": 3.0,
        }),
        "DJC_07": (15, {
            "kc_m": 1.50, "sq_lb": 6, "sess_win": "cash_pm", "htf_filt": "none",
            "exit_mode": "chandelier_22", "sl_m": 1.5, "tp_m": 3.4, "max_hold": 18, "roll_flat": 0, "atr_max": 3.0,
        }),
        "DJC_08": (45, {
            "reg_mode": "adaptive", "er_th": 0.25, "ibs_lo": 0.30, "htf_filt": "none",
            "exit_mode": "ind_exit", "sl_m": 1.5, "tp_m": 3.0, "max_hold": 16, "roll_flat": 0, "atr_max": 3.0,
        }),
    }

    summary: Dict[str, Any] = {"families": {}, "composites": {}, "total_violations": 0}
    comp_specs: List[Dict[str, Any]] = []
    failures: List[str] = []

    for fam in DJC_FAMILIES:
        tf_min, params = test_configs[fam]
        ctx_tested, ctx_viol = _check_ctx_prefix_truncation(ticks, tf_min, fam, params, max_sp, ps)
        cand = {
            "candidate_id": f"{TARGET_SYMBOL}_{fam}_M{tf_min}_SELFTEST",
            "symbol": TARGET_SYMBOL,
            "family": fam,
            "tf": tf_min,
            "params": params,
            "max_spread": max_sp,
            "target_risk_usd": float(spec["target_risk_usd"]),
            "min_lot": float(spec["min_lot"]),
            "max_lot": float(spec["max_lot"]),
        }
        code_str = render_djc_strategy(cand)
        gate0 = verify_djc_strategy(code_str, symbol=TARGET_SYMBOL, test_ticks=ticks)
        ns: Dict[str, Any] = {}
        exec(compile(code_str, f"<selftest_{fam}>", "exec"), ns)
        inst = ns["Strategy"](symbol=TARGET_SYMBOL, asset=TARGET_SYMBOL, pip_size=ps)
        sigs, _, _ = inst.generate_signals(ticks)
        n_entries = int(np.count_nonzero((sigs == 1) | (sigs == -1)))

        summary["families"][fam] = {
            "tf": tf_min,
            "entries": n_entries,
            "ctx_tested": ctx_tested,
            "ctx_violations": ctx_viol,
            "gate0": gate0,
        }
        summary["total_violations"] += int(ctx_viol) + int(gate0["violations"])
        print(
            f"[SELF-TEST {fam} M{tf_min}] entries={n_entries} ctx_tested={ctx_tested} "
            f"ctx_viol={ctx_viol} gate0={gate0}",
            flush=True,
        )
        if n_entries < 3:
            failures.append(f"{fam} M{tf_min} emitted only {n_entries} (< 3) entry signals")
        if ctx_viol != 0 or not gate0["ok"] or gate0["violations"] != 0:
            failures.append(f"Gate-0 failure on {fam}: ctx_viol={ctx_viol}, gate0={gate0}")
        if fam in ("DJC_01", "DJC_05", "DJC_08"):
            comp_specs.append({"candidate_id": cand["candidate_id"], "family": fam, "tf": tf_min, "params": params})

    for trail_flag in (False, True):
        tag = "TR" if trail_flag else "NT"
        ccand = {
            "candidate_id": f"{TARGET_SYMBOL}_DJC_{tag}_3X_SELFTEST",
            "symbol": TARGET_SYMBOL,
            "family": f"DJC_COMP_{tag}",
            "tf": 15,
            "enable_trail": trail_flag,
            "comp_meta": {"enable_trail": trail_flag},
            "components": comp_specs,
            "max_spread": max_sp,
            "target_risk_usd": 90.0,
            "min_lot": float(spec["min_lot"]),
            "max_lot": float(spec["max_lot"]),
        }
        code_c = render_djc_strategy(ccand)
        gate0_c = verify_djc_strategy(code_c, symbol=TARGET_SYMBOL, test_ticks=ticks)
        ns_c: Dict[str, Any] = {}
        exec(compile(code_c, f"<selftest_comp_{tag}>", "exec"), ns_c)
        inst_c = ns_c["Strategy"](symbol=TARGET_SYMBOL, asset=TARGET_SYMBOL, pip_size=ps)
        sigs_c, _, _ = inst_c.generate_signals(ticks)
        n_ent_c = int(np.count_nonzero((sigs_c == 1) | (sigs_c == -1)))
        summary["composites"][tag] = {
            "entries": n_ent_c,
            "gate0": gate0_c,
        }
        summary["total_violations"] += int(gate0_c["violations"])
        print(f"[SELF-TEST COMP_{tag}] entries={n_ent_c} gate0={gate0_c}", flush=True)
        if n_ent_c < 3:
            failures.append(f"Composite {tag} emitted only {n_ent_c} (< 3) entry signals")
        if not gate0_c["ok"] or gate0_c["violations"] != 0:
            failures.append(f"Gate-0 failure on composite {tag}: {gate0_c}")

    if failures:
        raise AssertionError("; ".join(failures))
    print(json.dumps(summary, indent=2), flush=True)
    return summary


# ==============================================================================
# 9. End-to-End Discovery, Hope Refinement, Composite & Holdout Orchestrator
# ==============================================================================
def _select_djc_finalists(
    standalone_pool: List[Dict[str, Any]],
    composite_pool: List[Dict[str, Any]],
    existing_disc_ts: Sequence[Tuple[str, List[int]]],
    max_holdout_finalists: int = 20,
) -> List[Dict[str, Any]]:
    finalists: List[Dict[str, Any]] = []
    per_fam: Dict[str, int] = {}
    picked_ids: set[str] = set()

    def _try_add(cand: Dict[str, Any], fam_cap: int) -> bool:
        cid = str(cand["candidate_id"])
        if cid in picked_ids:
            return False
        fkey = str(cand.get("family", "")).upper()
        if fam_cap > 0 and per_fam.get(fkey, 0) >= fam_cap:
            return False
        c_ts = cand.get("disc_ts", [])
        if any(_sym_overlap_pct(c_ts, ex_ts) >= EXISTING_OVERLAP_MAX_PCT for _, ex_ts in existing_disc_ts):
            return False
        if any(_sym_overlap_pct(c_ts, sel.get("disc_ts", [])) >= PEER_OVERLAP_MAX_PCT for sel in finalists):
            return False
        code_str = render_djc_strategy(cand)
        smoke = verify_djc_strategy(code_str, symbol=TARGET_SYMBOL)
        if not smoke.get("ok") or int(smoke.get("violations", 1)) != 0:
            print(f"  [GATE-0 FAIL] {cid} smoke={smoke}", flush=True)
            return False
        cand["code_str"] = code_str
        cand["smoke"] = smoke
        finalists.append(cand)
        picked_ids.add(cid)
        per_fam[fkey] = per_fam.get(fkey, 0) + 1
        return True

    st_sorted = sorted(
        standalone_pool,
        key=lambda x: (
            2 if x.get("disc_tier") in ("STRICT_DISC", "HIGH_FREQ_DISC") else 1,
            float(x.get("disc_score", 0.0)),
            float(x.get("diag_score", 0.0)),
        ),
        reverse=True,
    )
    co_sorted = sorted(
        composite_pool,
        key=lambda x: (
            2 if x.get("disc_tier") in ("STRICT_DISC", "HIGH_FREQ_DISC") else 1,
            float(x.get("disc_score", 0.0)),
            float(x.get("diag_score", 0.0)),
        ),
        reverse=True,
    )

    st_cap = max(1, int(max_holdout_finalists) // 2) if co_sorted else int(max_holdout_finalists)
    st_added = 0
    for c in st_sorted:
        if len(finalists) >= max_holdout_finalists or st_added >= st_cap:
            break
        if _try_add(c, fam_cap=2):
            st_added += 1

    for c in co_sorted:
        if len(finalists) >= max_holdout_finalists:
            break
        _try_add(c, fam_cap=0)

    # Backfill remaining Holdout budget with extra standalones if composites were scarce
    for c in st_sorted:
        if len(finalists) >= max_holdout_finalists:
            break
        _try_add(c, fam_cap=3)

    return finalists


def run_dji30_cash_session_miner(
    *,
    input_root: Path = Path("/kaggle/input"),
    out_dir: Path = Path("/kaggle/working"),
    strat_dir: Optional[Path] = ROOT_DIR / "v5.2" / "strategies",
    timeframes: Sequence[int] = DEFAULT_TIMEFRAMES,
    families: Sequence[str] = DJC_FAMILIES,
    workers: int = 2,
    max_holdout_finalists: int = 20,
    target_risk_usd: float = 75.0,
    skip_holdout: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    register_macro_miner_specs()
    spec = get_macro_asset_spec(TARGET_SYMBOL)
    ps = float(spec["pip_size"])
    max_sp = float(spec["max_spread"])
    min_lot = float(spec["min_lot"])
    max_lot = float(spec["max_lot"])
    base_risk = float(target_risk_usd)
    tfs = [int(tf) for tf in timeframes]
    fam_list = [str(f).strip().upper() for f in families if str(f).strip()]
    for f in fam_list:
        if f not in DJC_FAMILY_NAMES:
            raise ValueError(f"Unsupported DJC family {f!r}; valid: {DJC_FAMILIES}")

    accel_type, accel_name = _detect_accelerator()
    split_info = load_dji30_dual_era_split(Path(input_root))
    out_path_dir = Path(out_dir)
    out_path_dir.mkdir(parents=True, exist_ok=True)
    cache_pq = out_path_dir / "_cache" / f"{TARGET_SYMBOL}_disc_macro28_m15.parquet"
    disc_pq = build_dji30_disc_m15_cache(split_info, ps, cache_pq=cache_pq, workers=workers)
    disc_df = pd.read_parquet(disc_pq)

    all_tfs = sorted(set(tfs) | {15})
    tf_segments: Dict[int, List[Dict[str, Any]]] = {
        tf: load_dji30_tf_segments(disc_df, split_info, tf)
        for tf in all_tfs
    }
    existing_disc_ts = _load_existing_dji30_disc_ts(strat_dir, disc_df, split_info, tf_segments=tf_segments)
    print(
        f"[DJC INIT] accel={accel_type}:{accel_name} | tfs={tfs} | fams={fam_list} | existing_dji30={len(existing_disc_ts)}",
        flush=True,
    )
    del disc_df
    gc.collect()

    tf_inds: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for fam in fam_list:
        for tf_min in tfs:
            tf_inds[(fam, tf_min)] = [precompute_djc_indicators(fam, ctx) for ctx in tf_segments[tf_min]]

    tested_configs = 0
    disc_survivors: List[Dict[str, Any]] = []
    near_misses: List[Dict[str, Any]] = []
    diag_pool: List[Dict[str, Any]] = []

    hope_profiles: Tuple[Tuple[str, float, float, int, float, int], ...] = (
        ("be_ratchet", 1.5, 3.2, 18, 75.0, 0),
        ("be_ratchet", 1.7, 3.6, 22, 90.0, 0),
        ("chandelier_22", 1.6, 3.8, 24, 90.0, 0),
        ("ind_exit", 1.5, 3.2, 18, 90.0, -1),
        ("tp_stale", 1.4, 3.0, 16, 90.0, 0),
        ("tp_time", 1.8, 4.0, 24, 90.0, -1),
    )

    def _eval_and_record(
        cid: str,
        fam: str,
        tf_min: int,
        params: Dict[str, Any],
        inds: List[Dict[str, Any]],
        segs: List[Dict[str, Any]],
        r_usd: float,
        min_sig: int,
    ) -> Optional[Dict[str, Any]]:
        seg_sigs: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        tot_cnt = 0
        for ind in inds:
            s, sl_a, tp_a, cnt = compute_djc_signals(fam, ind, params, max_sp)
            seg_sigs.append((s, sl_a, tp_a))
            tot_cnt += cnt
        if tot_cnt < min_sig:
            return None
        rf = int(params.get("roll_flat", 0))
        ev = evaluate_multiasset_candidate(
            segs,
            seg_sigs,
            max_spread=max_sp,
            rollover_flat=rf if rf in (0, -1) else 0,
            target_risk_usd=float(r_usd),
            min_lot=min_lot,
            max_lot=max_lot,
        )
        pos_h = _count_pos_halves(ev)
        rec: Dict[str, Any] = {
            "candidate_id": cid,
            "symbol": TARGET_SYMBOL,
            "family": fam,
            "family_name": DJC_FAMILY_NAMES[fam],
            "tf": int(tf_min),
            "params": dict(params),
            "max_spread": max_sp,
            "sizing_mode": "atr_norm",
            "target_risk_usd": float(r_usd),
            "min_lot": min_lot,
            "max_lot": max_lot,
            "pos_halves": pos_h,
            "disc_tier": ev["tier"],
            "disc_score": ev["score"],
            "diag_score": ev["diag_score"],
            "disc_viability": ev["viability"],
            "disc_era_a": ev["seg_a"],
            "disc_era_b": ev["seg_b"],
            "disc_combined": ev["combined"],
        }
        diag_pool.append(rec)
        if ev["tier"] != "REJECTED":
            disc_survivors.append({**rec, "disc_ts": ev["trade_ts"]})
        elif _is_comp_pool_eligible(ev):
            near_misses.append({**rec, "disc_ts": ev["trade_ts"]})
        return {**rec, "disc_ts": ev["trade_ts"], "_ev": ev}

    for fam in fam_list:
        grid = build_djc_family_grid(fam)
        fam_seeds: List[Dict[str, Any]] = []
        for tf_min in tfs:
            segs = tf_segments[tf_min]
            inds = tf_inds[(fam, tf_min)]
            tot_bars = sum(int(ctx["n"]) for ctx in segs)
            min_sig = 35 if tot_bars >= 5000 else max(3, tot_bars // 120)
            for gi, base_p in enumerate(grid):
                tested_configs += 1
                params = {**base_p, "sizing_mode": "atr_norm", "target_risk_usd": base_risk}
                res_r = _eval_and_record(
                    f"{TARGET_SYMBOL}_{fam}_M{tf_min}_{gi:04d}",
                    fam, tf_min, params, inds, segs, base_risk, min_sig,
                )
                if res_r is not None:
                    ev_r = res_r["_ev"]
                    if ev_r["combined"]["trades"] >= 30 and min(float(ev_r["seg_a"]["pf"]), float(ev_r["seg_b"]["pf"])) >= 1.01:
                        fam_seeds.append(res_r)

        fam_seeds.sort(
            key=lambda x: (
                1 if x["disc_tier"] != "REJECTED" else 0,
                int(x["pos_halves"]),
                float(x["diag_score"]),
            ),
            reverse=True,
        )
        ri = 0
        for seed in fam_seeds[:3]:
            tf_i = int(seed["tf"])
            segs_h = tf_segments[tf_i]
            inds_h = tf_inds[(fam, tf_i)]
            tot_bars_h = sum(int(ctx["n"]) for ctx in segs_h)
            min_sig_h = 30 if tot_bars_h >= 5000 else max(3, tot_bars_h // 120)
            for ex_m, sl_m, tp_m, mh, r_usd, rf_h in hope_profiles:
                ri += 1
                tested_configs += 1
                rp = {
                    **seed["params"],
                    "exit_mode": ex_m,
                    "sl_m": float(sl_m),
                    "tp_m": float(tp_m),
                    "max_hold": int(mh),
                    "roll_flat": int(rf_h),
                    "sizing_mode": "atr_norm",
                    "target_risk_usd": float(r_usd),
                }
                _eval_and_record(
                    f"{TARGET_SYMBOL}_{fam}_M{tf_i}_R{ri:03d}",
                    fam, tf_i, rp, inds_h, segs_h, r_usd, min_sig_h,
                )

    # Filter composite pool for `< 25%` overlap vs existing `v5.2/strategies/DJI30/*.py` first
    raw_comp_pool = disc_survivors + near_misses
    ortho_existing_pool = [
        c for c in raw_comp_pool
        if not any(_sym_overlap_pct(c.get("disc_ts", []), ex_ts) >= EXISTING_OVERLAP_MAX_PCT for _, ex_ts in existing_disc_ts)
    ]
    comp_pool = ortho_existing_pool if len(ortho_existing_pool) >= 4 else raw_comp_pool

    comp_nt = run_djc_composite_search(
        tf_segments[15], comp_pool, target_risk_usd=90.0,
        max_composites=max(8, max_holdout_finalists // 2), overlap_pct=22.0, enable_trail=False,
    )
    comp_tr = run_djc_composite_search(
        tf_segments[15], comp_pool, target_risk_usd=90.0,
        max_composites=max(8, max_holdout_finalists // 2), overlap_pct=22.0, enable_trail=True,
    )
    comp_survivors = comp_nt + comp_tr

    finalists = _select_djc_finalists(
        disc_survivors, comp_survivors, existing_disc_ts, max_holdout_finalists=max_holdout_finalists,
    )
    tf_segments.clear()
    tf_inds.clear()
    del tf_segments, tf_inds
    gc.collect()

    if not skip_holdout and finalists:
        evaluate_djc_holdout(split_info, finalists)

    certified = [
        f for f in finalists
        if f.get("holdout_tier") in CERTIFIED_TIERS
        and float(f.get("holdout_viability", {}).get("comb_ann_return_pct", 0.0)) >= 5.00
    ]
    for f in finalists:
        f.pop("disc_ts", None)
        if (
            f.get("holdout_tier") in CERTIFIED_TIERS
            and float(f.get("holdout_viability", {}).get("comb_ann_return_pct", 0.0)) >= 5.00
            and "code_str" in f
        ):
            strat_file = out_path_dir / f"{f['candidate_id']}.py"
            strat_file.write_text(f["code_str"], encoding="utf-8")
        elif not skip_holdout:
            f.pop("code_str", None)
            for tk in ("holdout_era_a_tr", "holdout_era_b_tr", "holdout_era_a_stress_tr", "holdout_era_b_stress_tr"):
                f.pop(tk, None)

    diag_pool.sort(
        key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, int(x.get("pos_halves", 0)), float(x["diag_score"])),
        reverse=True,
    )
    report = {
        "symbol": TARGET_SYMBOL,
        "accelerator": f"{accel_type}:{accel_name}",
        "eras": [e["era_key"] for e in split_info["eras"]],
        "timeframes": tfs,
        "families": fam_list,
        "existing_dji30_checked": [name for name, _ in existing_disc_ts],
        "tested_configs": int(tested_configs),
        "disc_survivors_count": len(disc_survivors),
        "near_misses_count": len(near_misses),
        "comp_survivors_count": len(comp_survivors),
        "holdout_finalists_count": len(finalists),
        "certified_count": len(certified),
        "elapsed_s": round(time.time() - t0, 1),
        "top_disc_diagnostic": diag_pool[:12],
        "finalists": finalists,
    }
    report_path = out_path_dir / "dji30_cash_ltf_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[DONE DJC DJI30] tested={tested_configs} | disc={len(disc_survivors)} | "
        f"near_miss={len(near_misses)} | comp={len(comp_survivors)} | "
        f"cert={len(certified)}/{len(finalists)} | elapsed={report['elapsed_s']}s | saved={report_path}",
        flush=True,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="DJI30 Lower-Timeframe US Cash-Session Clock Miner")
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"), help="Input dataset root")
    parser.add_argument("--timeframes", default="15,30,45", help="Comma-separated timeframes in minutes")
    parser.add_argument("--families", default="", help="Optional comma-separated DJC families (default: all 8)")
    parser.add_argument("--workers", type=int, default=2, help="Parallel worker count for Discovery cache")
    parser.add_argument("--out-dir", type=Path, default=Path("/kaggle/working"), help="Output directory")
    parser.add_argument("--strat-dir", type=Path, default=ROOT_DIR / "v5.2" / "strategies", help="Existing strategies dir for overlap check")
    parser.add_argument("--max-holdout-finalists", type=int, default=20, help="Max finalists passed to Blind Holdout")
    parser.add_argument("--target-risk-usd", type=float, default=75.0, help="Base target risk USD per trade")
    parser.add_argument("--skip-holdout", action="store_true", help="Skip blind Holdout evaluation")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic multi-day Gate-0 self-test")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    tfs = [int(x.strip()) for x in str(args.timeframes).split(",") if x.strip()]
    fams = (
        [x.strip().upper() for x in str(args.families).split(",") if x.strip()]
        if str(args.families).strip()
        else list(DJC_FAMILIES)
    )
    run_dji30_cash_session_miner(
        input_root=args.input_root,
        out_dir=args.out_dir,
        strat_dir=args.strat_dir,
        timeframes=tfs,
        families=fams,
        workers=args.workers,
        max_holdout_finalists=args.max_holdout_finalists,
        target_risk_usd=args.target_risk_usd,
        skip_holdout=args.skip_holdout,
    )


if __name__ == "__main__":
    main()
