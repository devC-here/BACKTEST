#!/usr/bin/env python3
"""
Dukascopy Macro & Equity Tick Downloader + Isolated Dual-Era Manifest Builder
(`ta_edge_sop/four_frontiers/dukascopy_macro_downloader.py`)
=============================================================================
Downloads hourly `.bi5` tick archives from Dukascopy's public datafeed for
curated non-FX macro & equity instruments (`MACRO_SPECS`, strictly excluding
`USATECHIDXUSD` and `USDJPY`), decodes big-endian `>3i2f` 20-byte records,
auto-detects & sanity-checks the integer price scale, writes delta-compressed
weekly `.parquet` files (`dt`, `b`, `sp` + `ts0`, `scale`) compatible with
`tick_engine.core.dataloader.load_ticks()`, and builds an isolated dual-era
`split_10yr_100_100.json` manifest (no 2020 stitch).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import lzma
from pathlib import Path
import random
import shutil
import struct
import subprocess
import sys
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import requests

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


DUKASCOPY_URL_TEMPLATE = (
    "https://datafeed.dukascopy.com/datafeed/"
    "{duka_sym}/{year:04d}/{month0:02d}/{day:02d}/{hour:02d}h_ticks.bi5"
)
BI5_RECORD_STRUCT = struct.Struct(">3i2f")
BI5_DTYPE = np.dtype(
    [
        ("dt_ms", ">i4"),
        ("ask_i", ">i4"),
        ("bid_i", ">i4"),
        ("ask_vol", ">f4"),
        ("bid_vol", ">f4"),
    ]
)

EXCLUDED_SYMBOLS = frozenset({"USATECHIDXUSD", "USDJPY"})
CANDIDATE_SCALES: Tuple[int, ...] = (1000, 100, 100000, 10, 10000, 1)


@dataclass(frozen=True)
class EraWindow:
    key: str
    start_date: str  # YYYY-MM-DD (UTC)
    end_date: str    # YYYY-MM-DD (UTC, inclusive week coverage)


@dataclass(frozen=True)
class MacroSymbolSpec:
    symbol: str
    dukascopy_symbol: str
    asset_class: str
    preferred_scale: int
    expected_price_range: Tuple[float, float]
    skip_last_2yr: bool
    eras: Tuple[EraWindow, EraWindow]
    description: str = ""


_ERAS_STANDARD = (
    EraWindow("era_2015_2019", "2015-01-04", "2019-12-29"),
    EraWindow("era_2021_2026", "2021-01-03", "2026-09-27"),
)

_ERAS_ENERGY = (
    EraWindow("era_2013_2019", "2013-01-06", "2019-12-29"),
    EraWindow("era_2021_2024", "2021-01-03", "2024-09-29"),
)

_ERAS_STOCKS = (
    EraWindow("era_2017_2019", "2017-02-05", "2019-12-29"),
    EraWindow("era_2021_2026", "2021-01-03", "2026-09-27"),
)


MACRO_SPECS: Dict[str, MacroSymbolSpec] = {
    # Energy (skip_last_2yr=True: skip ~2024-11..2026-11, extend era_1 into 2013-2019)
    "BCOUSD": MacroSymbolSpec(
        symbol="BCOUSD",
        dukascopy_symbol="BRENTCMDUSD",
        asset_class="ENERGY",
        preferred_scale=1000,
        expected_price_range=(15.0, 160.0),
        skip_last_2yr=True,
        eras=_ERAS_ENERGY,
        description="Brent Crude Oil",
    ),
    "WTIUSD": MacroSymbolSpec(
        symbol="WTIUSD",
        dukascopy_symbol="LIGHTCMDUSD",
        asset_class="ENERGY",
        preferred_scale=1000,
        expected_price_range=(5.0, 160.0),
        skip_last_2yr=True,
        eras=_ERAS_ENERGY,
        description="WTI Light Crude Oil",
    ),
    "NGASUSD": MacroSymbolSpec(
        symbol="NGASUSD",
        dukascopy_symbol="GASCMDUSD",
        asset_class="ENERGY",
        preferred_scale=1000,
        expected_price_range=(1.0, 15.0),
        skip_last_2yr=True,
        eras=_ERAS_ENERGY,
        description="Henry Hub Natural Gas",
    ),
    # Metals
    "XAUUSD": MacroSymbolSpec(
        symbol="XAUUSD",
        dukascopy_symbol="XAUUSD",
        asset_class="METALS",
        preferred_scale=1000,
        expected_price_range=(800.0, 5500.0),
        skip_last_2yr=False,
        eras=_ERAS_STANDARD,
        description="Gold Spot vs USD",
    ),
    "XAGUSD": MacroSymbolSpec(
        symbol="XAGUSD",
        dukascopy_symbol="XAGUSD",
        asset_class="METALS",
        preferred_scale=1000,
        expected_price_range=(10.0, 120.0),
        skip_last_2yr=False,
        eras=_ERAS_STANDARD,
        description="Silver Spot vs USD",
    ),
    # Indices (skip_last_2yr=True: skip ~2024-11..2026-11, extend era_1 into 2013-2019)
    "UKXGBP": MacroSymbolSpec(
        symbol="UKXGBP",
        dukascopy_symbol="GBRIDXGBP",
        asset_class="INDICES",
        preferred_scale=1000,
        expected_price_range=(4000.0, 12000.0),
        skip_last_2yr=True,
        eras=_ERAS_ENERGY,
        description="FTSE 100 Index",
    ),
    "FRXEUR": MacroSymbolSpec(
        symbol="FRXEUR",
        dukascopy_symbol="FRAIDXEUR",
        asset_class="INDICES",
        preferred_scale=1000,
        expected_price_range=(3000.0, 11000.0),
        skip_last_2yr=True,
        eras=_ERAS_ENERGY,
        description="CAC 40 Index",
    ),
    "HKXHKD": MacroSymbolSpec(
        symbol="HKXHKD",
        dukascopy_symbol="HKGIDXHKD",
        asset_class="INDICES",
        preferred_scale=1000,
        expected_price_range=(12000.0, 36000.0),
        skip_last_2yr=True,
        eras=_ERAS_ENERGY,
        description="Hang Seng Index",
    ),
    "SPXUSD": MacroSymbolSpec(
        symbol="SPXUSD",
        dukascopy_symbol="USA500IDXUSD",
        asset_class="INDICES",
        preferred_scale=1000,
        expected_price_range=(1200.0, 8000.0),
        skip_last_2yr=True,
        eras=_ERAS_ENERGY,
        description="S&P 500 Index",
    ),
    "GER40": MacroSymbolSpec(
        symbol="GER40",
        dukascopy_symbol="DEUIDXEUR",
        asset_class="INDICES",
        preferred_scale=1000,
        expected_price_range=(6000.0, 26000.0),
        skip_last_2yr=True,
        eras=_ERAS_ENERGY,
        description="DAX 40 Index",
    ),
    "STX50": MacroSymbolSpec(
        symbol="STX50",
        dukascopy_symbol="EUSIDXEUR",
        asset_class="INDICES",
        preferred_scale=1000,
        expected_price_range=(2000.0, 7000.0),
        skip_last_2yr=True,
        eras=_ERAS_ENERGY,
        description="EURO STOXX 50 Index",
    ),
    "JP225": MacroSymbolSpec(
        symbol="JP225",
        dukascopy_symbol="JPNIDXJPY",
        asset_class="INDICES",
        preferred_scale=1000,
        expected_price_range=(8000.0, 50000.0),
        skip_last_2yr=True,
        eras=_ERAS_ENERGY,
        description="Nikkei 225 Index",
    ),
    # Stocks
    "AAPL": MacroSymbolSpec(
        symbol="AAPL",
        dukascopy_symbol="AAPLUSUSD",
        asset_class="STOCKS",
        preferred_scale=1000,
        expected_price_range=(15.0, 400.0),
        skip_last_2yr=False,
        eras=_ERAS_STOCKS,
        description="Apple Inc.",
    ),
    "MSFT": MacroSymbolSpec(
        symbol="MSFT",
        dukascopy_symbol="MSFTUSUSD",
        asset_class="STOCKS",
        preferred_scale=1000,
        expected_price_range=(40.0, 700.0),
        skip_last_2yr=False,
        eras=_ERAS_STOCKS,
        description="Microsoft Corp.",
    ),
    "NVDA": MacroSymbolSpec(
        symbol="NVDA",
        dukascopy_symbol="NVDAUSUSD",
        asset_class="STOCKS",
        preferred_scale=1000,
        expected_price_range=(2.0, 1600.0),
        skip_last_2yr=False,
        eras=_ERAS_STOCKS,
        description="NVIDIA Corp.",
    ),
    "TSLA": MacroSymbolSpec(
        symbol="TSLA",
        dukascopy_symbol="TSLAUSUSD",
        asset_class="STOCKS",
        preferred_scale=1000,
        expected_price_range=(15.0, 1500.0),
        skip_last_2yr=False,
        eras=_ERAS_STOCKS,
        description="Tesla Inc.",
    ),
}


def get_macro_spec(symbol: str) -> MacroSymbolSpec:
    sym = symbol.strip().upper()
    if sym in EXCLUDED_SYMBOLS:
        raise ValueError(f"Symbol {sym} is permanently excluded from MACRO_SPECS.")
    if sym not in MACRO_SPECS:
        raise KeyError(f"Unknown macro symbol {sym!r}. Valid: {sorted(MACRO_SPECS)}")
    return MACRO_SPECS[sym]


def decode_bi5_bytes(
    raw_compressed: bytes,
    hour_utc: datetime,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Decompress and decode a Dukascopy `.bi5` payload (`>3i2f` 20-byte records).
    Returns `(timestamps_ms, bid_int, ask_int)` or `None` if empty.
    """
    if not raw_compressed:
        return None
    raw = lzma.decompress(raw_compressed)
    if not raw:
        return None
    n_bytes = len(raw)
    usable = (n_bytes // BI5_RECORD_STRUCT.size) * BI5_RECORD_STRUCT.size
    if usable <= 0:
        return None
    arr = np.frombuffer(raw[:usable], dtype=BI5_DTYPE)
    hour_ms = int(hour_utc.replace(tzinfo=timezone.utc).timestamp() * 1000)
    ts_ms = hour_ms + arr["dt_ms"].astype(np.int64)
    bid_i = arr["bid_i"].astype(np.int64)
    ask_i = arr["ask_i"].astype(np.int64)
    return ts_ms, bid_i, ask_i


def detect_and_verify_scale(
    bid_i: np.ndarray,
    ask_i: np.ndarray,
    spec: MacroSymbolSpec,
) -> int:
    """
    Auto-detect and sanity-verify the integer price divisor (`scale`) against
    `spec.expected_price_range` and spread sanity bounds.
    """
    if len(bid_i) == 0:
        return spec.preferred_scale

    valid_mask = (bid_i > 0) & (ask_i >= bid_i)
    if not np.any(valid_mask):
        raise ValueError(f"{spec.symbol}: no valid positive bid<=ask quotes in chunk.")

    med_bid_i = float(np.median(bid_i[valid_mask]))
    med_ask_i = float(np.median(ask_i[valid_mask]))
    lo, hi = spec.expected_price_range

    ordered_candidates = [spec.preferred_scale] + [
        s for s in CANDIDATE_SCALES if s != spec.preferred_scale
    ]
    for scale in ordered_candidates:
        price_bid = med_bid_i / float(scale)
        price_ask = med_ask_i / float(scale)
        if lo <= price_bid <= hi and lo <= price_ask <= hi:
            rel_spread = (price_ask - price_bid) / max(price_bid, 1e-12)
            if 0.0 <= rel_spread <= 0.10:
                return int(scale)

    raise ValueError(
        f"{spec.symbol}: could not match median raw bid_i={med_bid_i:.1f} "
        f"to expected_price_range={spec.expected_price_range} with candidates={ordered_candidates}."
    )


_RATE_LOCK = threading.Lock()
_COOLDOWN_UNTIL = 0.0
_NEXT_REQ_AT = 0.0
_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "*/*",
}


def _pace_request(min_interval_s: float = 0.14) -> None:
    global _NEXT_REQ_AT
    while True:
        with _RATE_LOCK:
            now = time.monotonic()
            wait_for = max(_COOLDOWN_UNTIL, _NEXT_REQ_AT) - now
            if wait_for <= 0.0:
                _NEXT_REQ_AT = now + min_interval_s
                return
        time.sleep(min(wait_for, 1.0))


def _trigger_cooldown(delay_s: float) -> None:
    global _COOLDOWN_UNTIL
    with _RATE_LOCK:
        target = time.monotonic() + max(0.5, float(delay_s))
        if target > _COOLDOWN_UNTIL:
            _COOLDOWN_UNTIL = target


def fetch_bi5_hour(
    duka_sym: str,
    hour_utc: datetime,
    session: Optional[requests.Session] = None,
    max_retries: int = 12,
    timeout_s: float = 20.0,
    min_interval_s: float = 0.14,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Fetch and decode one hourly `.bi5` file with coordinated 429/503 cooldown & retries."""
    url = DUKASCOPY_URL_TEMPLATE.format(
        duka_sym=duka_sym,
        year=hour_utc.year,
        month0=hour_utc.month - 1,
        day=hour_utc.day,
        hour=hour_utc.hour,
    )
    sess = session or requests
    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        _pace_request(min_interval_s)
        try:
            resp = sess.get(url, headers=_BROWSER_HEADERS, timeout=timeout_s)
            if resp.status_code == 404:
                return None
            if resp.status_code in (429, 500, 502, 503, 504):
                ra = resp.headers.get("Retry-After", "")
                try:
                    ra_s = float(ra)
                except ValueError:
                    ra_s = 0.0
                cooldown_s = max(ra_s, min(75.0, 4.0 * (1.55 ** attempt)) + random.uniform(0.5, 2.5))
                _trigger_cooldown(cooldown_s)
                last_err = requests.HTTPError(f"HTTP {resp.status_code} for {url}")
                continue
            resp.raise_for_status()
            if not resp.content:
                return None
            return decode_bi5_bytes(resp.content, hour_utc)
        except (requests.RequestException, lzma.LZMAError) as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                time.sleep(min(30.0, 1.0 * (2 ** attempt)) + random.uniform(0.2, 0.8))
    raise RuntimeError(f"Failed fetching {url} after {max_retries} attempts: {last_err}")


def write_delta_tick_parquet(
    out_path: Path,
    ts_ms: np.ndarray,
    bid_i: np.ndarray,
    ask_i: np.ndarray,
    scale: int,
) -> int:
    """
    Write delta-compressed weekly tick parquet matching `tick_engine/core/dataloader.py`:
    columns `dt`, `b`, `sp` (int64) and schema metadata `ts0`, `scale`.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if len(ts_ms) == 0:
        return 0

    valid = (bid_i > 0) & (ask_i >= bid_i)
    if not np.any(valid):
        return 0
    ts_ms = ts_ms[valid]
    bid_i = bid_i[valid]
    ask_i = ask_i[valid]

    order = np.argsort(ts_ms, kind="mergesort")
    ts_ms = ts_ms[order]
    bid_i = bid_i[order]
    ask_i = ask_i[order]

    ts0 = int(ts_ms[0])
    dt = np.empty(len(ts_ms), dtype=np.int64)
    dt[0] = 0
    if len(ts_ms) > 1:
        dt[1:] = np.diff(ts_ms)

    sp_i = (ask_i - bid_i).astype(np.int64)
    schema = pa.schema(
        [
            pa.field("dt", pa.int64()),
            pa.field("b", pa.int64()),
            pa.field("sp", pa.int64()),
        ],
        metadata={
            b"ts0": str(ts0).encode("ascii"),
            b"scale": str(int(scale)).encode("ascii"),
        },
    )
    table = pa.table(
        {
            "dt": pa.array(dt, type=pa.int64()),
            "b": pa.array(bid_i.astype(np.int64), type=pa.int64()),
            "sp": pa.array(sp_i, type=pa.int64()),
        },
        schema=schema,
    )
    tmp_path = out_path.with_suffix(".parquet.tmp")
    pq.write_table(table, str(tmp_path), compression="zstd")
    tmp_path.replace(out_path)
    return len(ts_ms)


def iter_era_week_starts(era: EraWindow) -> List[datetime]:
    """
    Generate weekly Sunday 21:00 UTC start timestamps covering `[start_date, end_date]`.
    """
    d_start = datetime.strptime(era.start_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    d_end = datetime.strptime(era.end_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    # Align to Sunday 21:00 UTC on or before d_start (weekday(): Mon=0 .. Sun=6)
    days_since_sun = (d_start.weekday() + 1) % 7
    first_sun = (d_start - timedelta(days=days_since_sun)).replace(
        hour=21, minute=0, second=0, microsecond=0
    )
    weeks: List[datetime] = []
    cur = first_sun
    while cur <= d_end + timedelta(days=1):
        weeks.append(cur)
        cur += timedelta(days=7)
    return weeks


def download_week_to_parquet(
    spec: MacroSymbolSpec,
    week_start_utc: datetime,
    out_path: Path,
    max_workers: int = 3,
    overwrite: bool = False,
    min_interval_s: float = 0.14,
) -> Dict[str, Any]:
    """Download active-market hours of `.bi5` ticks for one week and write delta-compressed parquet."""
    if out_path.exists() and not overwrite:
        pf = pq.ParquetFile(str(out_path))
        return {
            "file": out_path.name,
            "status": "skipped_exists",
            "ticks": int(pf.metadata.num_rows),
        }

    # Skip Saturday (weekday==5) and Sunday before 20:00 UTC (weekday==6 and hour<20)
    hours = [
        hr for hr in (week_start_utc + timedelta(hours=h) for h in range(168))
        if not (hr.weekday() == 5 or (hr.weekday() == 6 and hr.hour < 20))
    ]
    chunks: List[Tuple[datetime, np.ndarray, np.ndarray, np.ndarray]] = []
    failed_hours = 0
    with requests.Session() as sess:
        adapter = requests.adapters.HTTPAdapter(pool_connections=max_workers, pool_maxsize=max_workers)
        sess.mount("https://", adapter)
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {
                pool.submit(
                    fetch_bi5_hour,
                    spec.dukascopy_symbol,
                    hr,
                    sess,
                    min_interval_s=min_interval_s,
                ): hr
                for hr in hours
            }
            for fut in as_completed(futs):
                hr = futs[fut]
                try:
                    res = fut.result()
                except RuntimeError as exc:
                    failed_hours += 1
                    print(f"[WARN {spec.symbol}] {exc}", flush=True)
                    if failed_hours >= 6:
                        raise
                    continue
                if res is not None:
                    ts_ms, bid_i, ask_i = res
                    if len(ts_ms) > 0:
                        chunks.append((hr, ts_ms, bid_i, ask_i))

    if not chunks:
        return {"file": out_path.name, "status": "empty_week", "ticks": 0}

    chunks.sort(key=lambda item: item[0])
    ts_all = np.concatenate([c[1] for c in chunks])
    bid_all = np.concatenate([c[2] for c in chunks])
    ask_all = np.concatenate([c[3] for c in chunks])

    scale = detect_and_verify_scale(bid_all, ask_all, spec)
    n_written = write_delta_tick_parquet(out_path, ts_all, bid_all, ask_all, scale)
    return {
        "file": out_path.name,
        "status": "written",
        "ticks": n_written,
        "scale": scale,
    }


def _centered_holdout_split(
    week_numbers: Sequence[int],
    holdout_ratio: float = 100.0 / 261.0,
) -> Tuple[List[int], List[int]]:
    """
    Compute centered Holdout / Discovery split for an era's sorted week numbers.
    Matches the canonical 261w->100w (81..180) and 300w->100w (101..200) splits
    when those exact counts are present, and scales proportionally otherwise.
    """
    weeks = sorted(int(w) for w in week_numbers)
    n = len(weeks)
    if n == 0:
        return [], []
    if n == 261 and weeks[0] == 1 and weeks[-1] == 261:
        hold = list(range(81, 181))
        disc = list(range(1, 81)) + list(range(181, 262))
        return hold, disc
    if n == 300 and weeks[0] == 1 and weeks[-1] == 300:
        hold = list(range(101, 201))
        disc = list(range(1, 101)) + list(range(201, 301))
        return hold, disc

    n_hold = max(1, min(n - 2, int(round(n * holdout_ratio)))) if n >= 3 else 0
    start_idx = (n - n_hold) // 2
    end_idx = start_idx + n_hold
    hold_set = set(weeks[start_idx:end_idx])
    hold = [w for w in weeks if w in hold_set]
    disc = [w for w in weeks if w not in hold_set]
    return hold, disc


def _parse_week_num(filename: str) -> int:
    stem = Path(filename).stem
    return int(stem.replace("week_", ""))


def build_macro_split_manifest(
    spec: MacroSymbolSpec,
    out_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Build the isolated dual-era `split_10yr_100_100.json` manifest (no 2020 stitch).
    If `out_dir` contains actual `week_*.parquet` files per era, uses them;
    otherwise uses the planned era week counts.
    """
    base_dir = Path(out_dir) if out_dir is not None else None
    manifest: Dict[str, Any] = {
        "symbol": spec.symbol,
        "dukascopy_symbol": spec.dukascopy_symbol,
        "asset_class": spec.asset_class,
        "schema": "isolated_dual_era_10yr_100_100",
        "no_2020_stitch": True,
        "skip_last_2yr": spec.skip_last_2yr,
        "summary": {},
    }

    total_weeks = 0
    total_hold = 0
    total_disc = 0

    for era in spec.eras:
        planned_weeks = iter_era_week_starts(era)
        expected_n = len(planned_weeks)
        era_dir = (base_dir / era.key) if base_dir is not None else None

        if era_dir is not None and era_dir.exists():
            actual_files = sorted(p.name for p in era_dir.glob("week_*.parquet"))
        else:
            actual_files = []

        if actual_files:
            week_nums = [_parse_week_num(fn) for fn in actual_files]
            file_by_week = {_parse_week_num(fn): f"{era.key}/{fn}" for fn in actual_files}
        else:
            week_nums = list(range(1, expected_n + 1))
            file_by_week = {
                w: f"{era.key}/week_{w:03d}.parquet" for w in week_nums
            }

        # Standard FX/Metals/Indices use ~38.3% in era_1 (100/261) and ~33.3% in era_2 (100/300);
        # Energy & Stocks use ~36% centered holdout in each era.
        ratio = 0.36 if (spec.skip_last_2yr or spec.asset_class == "STOCKS") else (100.0 / 261.0)
        hold_weeks, disc_weeks = _centered_holdout_split(week_nums, holdout_ratio=ratio)

        manifest[era.key] = {
            "date_range": [era.start_date, era.end_date],
            "expected_weeks": expected_n,
            "actual_count": len(actual_files) if actual_files else expected_n,
            "holdout_weeks": hold_weeks,
            "discovery_weeks": disc_weeks,
            "holdout_files": [file_by_week[w] for w in hold_weeks],
            "discovery_files": [file_by_week[w] for w in disc_weeks],
        }
        total_weeks += manifest[era.key]["actual_count"]
        total_hold += len(hold_weeks)
        total_disc += len(disc_weeks)

    manifest["summary"] = {
        "total_weeks": total_weeks,
        "holdout_weeks_total": total_hold,
        "discovery_weeks_total": total_disc,
        "holdout_pct": round(100.0 * total_hold / max(total_weeks, 1), 2),
        "discovery_pct": round(100.0 * total_disc / max(total_weeks, 1), 2),
    }
    return manifest


def _parse_weeks_arg(weeks_str: str) -> Optional[set[int]]:
    txt = str(weeks_str or "").strip()
    if not txt:
        return None
    out: set[int] = set()
    for part in txt.split(","):
        p = part.strip()
        if not p:
            continue
        if "-" in p:
            a, b = p.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(p))
    return out or None


def _rclone_list_existing(remote_era_dir: str) -> set[str]:
    if not remote_era_dir or not shutil.which("rclone"):
        return set()
    r = subprocess.run(
        ["rclone", "lsf", remote_era_dir, "--files-only"],
        text=True, capture_output=True, check=False,
    )
    if r.returncode != 0:
        return set()
    return {ln.strip() for ln in (r.stdout or "").splitlines() if ln.strip().endswith(".parquet")}


def _rclone_copyto(local_path: Path, remote_file: str, max_tries: int = 4) -> bool:
    if not remote_file or not shutil.which("rclone"):
        return False
    for attempt in range(max_tries):
        r = subprocess.run(
            ["rclone", "copyto", str(local_path), remote_file, "--retries", "3"],
            text=True, capture_output=True, check=False,
        )
        if r.returncode == 0:
            return True
        time.sleep(2.0 * (attempt + 1))
    return False


def download_symbol_to_dir(
    symbol: str,
    out_dir: Union[str, Path],
    eras: Optional[Sequence[str]] = None,
    max_workers: int = 16,
    overwrite: bool = False,
    manifest_only: bool = False,
    min_interval_s: float = 0.14,
    weeks: Optional[Sequence[int]] = None,
    gdrive_dir: str = "",
    job_tag: str = "",
    log_every: int = 5,
) -> Dict[str, Any]:
    """
    Download all configured eras for `symbol` into `out_dir/<era_key>/week_XXX.parquet`,
    optionally streaming each completed week immediately to `<gdrive_dir>/<SYMBOL>/<era_key>/`,
    continuously emit per-week progress logs, and write `out_dir/split_10yr_100_100.json`.
    """
    spec = get_macro_spec(symbol)
    sym_dir = Path(out_dir)
    sym_dir.mkdir(parents=True, exist_ok=True)

    selected_eras = set(eras) if eras else {e.key for e in spec.eras}
    week_filter = set(int(w) for w in weeks) if weeks else None
    gd_base = gdrive_dir.rstrip("/")
    stats: Dict[str, Any] = {"symbol": spec.symbol, "eras": {}}

    if not manifest_only:
        for era in spec.eras:
            if era.key not in selected_eras:
                continue
            era_dir = sym_dir / era.key
            era_dir.mkdir(parents=True, exist_ok=True)
            remote_era = f"{gd_base}/{spec.symbol}/{era.key}" if gd_base else ""
            remote_existing = _rclone_list_existing(remote_era) if (remote_era and not overwrite) else set()
            week_starts = iter_era_week_starts(era)
            target_indices = [
                idx for idx, _ in enumerate(week_starts, start=1)
                if (week_filter is None or idx in week_filter)
            ]
            target_total = len(target_indices)
            tag_safe = (job_tag or "worker").replace("/", "_").replace(" ", "_")
            t_era_start = time.monotonic()
            era_log_path = era_dir / f"progress_{tag_safe}.jsonl"
            status_path = era_dir / f"status_{tag_safe}.json"

            written = skipped = empty = uploaded = done_count = 0
            empty_weeks: List[int] = []
            last_week_done: Optional[int] = None

            def _emit_progress(final: bool = False) -> None:
                snap = {
                    "ts_utc": datetime.now(timezone.utc).isoformat(),
                    "symbol": spec.symbol,
                    "era": era.key,
                    "job_tag": job_tag or tag_safe,
                    "target_weeks": target_total,
                    "done": done_count,
                    "written": written,
                    "uploaded": uploaded,
                    "skipped": skipped,
                    "empty": empty,
                    "empty_weeks": empty_weeks,
                    "last_week": last_week_done,
                    "elapsed_s": round(time.monotonic() - t_era_start, 2),
                    "completed": bool(final),
                }
                status_path.write_text(json.dumps(snap, indent=2), encoding="utf-8")
                if gd_base:
                    _rclone_copyto(status_path, f"{gd_base}/_logs/{spec.symbol}/{era.key}/{tag_safe}.json")

            for idx, wk_start in enumerate(week_starts, start=1):
                if week_filter is not None and idx not in week_filter:
                    continue
                fname = f"week_{idx:03d}.parquet"
                wk_status = "empty"
                wk_ticks = 0
                wk_scale = 0
                wk_uploaded = False

                if fname in remote_existing:
                    skipped += 1
                    wk_status = "skipped_remote"
                else:
                    pq_path = era_dir / fname
                    res = download_week_to_parquet(
                        spec=spec,
                        week_start_utc=wk_start,
                        out_path=pq_path,
                        max_workers=max_workers,
                        overwrite=overwrite,
                        min_interval_s=min_interval_s,
                    )
                    wk_status = str(res["status"])
                    wk_ticks = int(res.get("ticks", 0) or 0)
                    wk_scale = int(res.get("scale", 0) or 0)
                    if wk_status == "written":
                        written += 1
                        if remote_era and _rclone_copyto(pq_path, f"{remote_era}/{fname}"):
                            uploaded += 1
                            wk_uploaded = True
                            pq_path.unlink(missing_ok=True)
                    elif wk_status == "skipped_exists":
                        skipped += 1
                        if remote_era and fname not in remote_existing:
                            if _rclone_copyto(pq_path, f"{remote_era}/{fname}"):
                                uploaded += 1
                                wk_uploaded = True
                    else:
                        empty += 1
                        empty_weeks.append(idx)

                done_count += 1
                last_week_done = idx
                elapsed_s = time.monotonic() - t_era_start
                now_utc = datetime.now(timezone.utc)
                rec = {
                    "ts_utc": now_utc.isoformat(),
                    "symbol": spec.symbol,
                    "era": era.key,
                    "week": idx,
                    "file": fname,
                    "status": wk_status,
                    "ticks": wk_ticks,
                    "scale": wk_scale,
                    "uploaded": wk_uploaded,
                    "elapsed_s": round(elapsed_s, 2),
                }
                with era_log_path.open("a", encoding="utf-8") as lf:
                    lf.write(json.dumps(rec) + "\n")
                print(
                    f"[WEEK {now_utc.strftime('%H:%M:%S')} {spec.symbol}/{era.key} {fname}] "
                    f"status={wk_status} ticks={wk_ticks} uploaded={wk_uploaded} "
                    f"done={done_count}/{target_total} empty={empty} elapsed={elapsed_s:.1f}s",
                    flush=True,
                )
                if log_every > 0 and (done_count % log_every == 0):
                    _emit_progress(final=False)

            if target_total > 0:
                _emit_progress(final=True)
            stats["eras"][era.key] = {
                "planned_weeks": len(week_starts),
                "written": written,
                "uploaded": uploaded,
                "skipped": skipped,
                "empty": empty,
                "empty_weeks": empty_weeks,
            }

    manifest = build_macro_split_manifest(spec, out_dir=sym_dir)
    manifest_path = sym_dir / "split_10yr_100_100.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    stats["manifest_path"] = str(manifest_path)
    stats["summary"] = manifest["summary"]
    return stats


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dukascopy Macro & Equity .bi5 Tick Downloader + Isolated Dual-Era Manifest Builder"
    )
    parser.add_argument(
        "--symbols",
        type=str,
        default="",
        help="Comma-separated symbol list from MACRO_SPECS (e.g. XAUUSD,BCOUSD,SPXUSD,NVDA).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Process all symbols in MACRO_SPECS.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="data_macro",
        help="Base output directory (each symbol goes to <out-dir>/<SYMBOL>/).",
    )
    parser.add_argument(
        "--eras",
        type=str,
        default="",
        help="Optional comma-separated era keys to download.",
    )
    parser.add_argument(
        "--weeks",
        type=str,
        default="",
        help="Optional week numbers or ranges within selected era(s), e.g. '1-120' or '1,5,10-20'.",
    )
    parser.add_argument(
        "--gdrive-dir",
        type=str,
        default="",
        help="Optional rclone remote dir (e.g. gdrive:TRD_10YR_MACRO_VAULT) for live per-week upload.",
    )
    parser.add_argument(
        "--job-tag",
        type=str,
        default="",
        help="Optional worker tag for structured progress telemetry logs.",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=5,
        help="Emit remote status JSON snapshot every N completed weeks (default: 5).",
    )
    parser.add_argument("--workers", type=int, default=16, help="Hourly download threads per week.")
    parser.add_argument(
        "--min-interval",
        type=float,
        default=0.14,
        help="Minimum pacing interval in seconds between Dukascopy HTTP requests (default: 0.14).",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing week parquets.")
    parser.add_argument(
        "--manifest-only",
        action="store_true",
        help="Only build split_10yr_100_100.json without downloading .bi5 files.",
    )
    parser.add_argument("--list-specs", action="store_true", help="Print MACRO_SPECS and exit.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    if args.list_specs:
        for sym, spec in MACRO_SPECS.items():
            era_desc = ", ".join(f"{e.key}[{e.start_date}..{e.end_date}]" for e in spec.eras)
            print(
                f"{sym:8s} -> {spec.dukascopy_symbol:14s} | {spec.asset_class:7s} "
                f"| skip_last_2yr={str(spec.skip_last_2yr):5s} | {era_desc}"
            )
        return 0

    if args.all:
        symbols = list(MACRO_SPECS.keys())
    elif args.symbols.strip():
        symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    else:
        raise SystemExit("Provide --symbols <SYM1,SYM2> or --all (or --list-specs).")

    era_filter = [e.strip() for e in args.eras.split(",") if e.strip()] or None
    week_filter = _parse_weeks_arg(args.weeks)
    base_out = Path(args.out_dir)

    for sym in symbols:
        res = download_symbol_to_dir(
            symbol=sym,
            out_dir=base_out / sym,
            eras=era_filter,
            max_workers=max(1, args.workers),
            overwrite=args.overwrite,
            manifest_only=args.manifest_only,
            min_interval_s=max(0.0, float(args.min_interval)),
            weeks=sorted(week_filter) if week_filter else None,
            gdrive_dir=args.gdrive_dir.strip(),
            job_tag=args.job_tag.strip(),
            log_every=max(0, int(args.log_every)),
        )
        print(json.dumps(res), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
