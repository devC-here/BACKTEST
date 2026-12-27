#!/usr/bin/env python3
"""
v5.1 Multi-Asset 10-Year Blind Holdout Portfolio Builder & Manifest Syncer
(`scripts/build_v51_portfolio_report.py`)
==========================================================================
1. Optional `--sync-manifest`: scans `v5.1/wave_reports/*_report.json` (handling both
   `holdout_15_19*` and `holdout_era_a*` schema variants), promotes certified
   finalists (`holdout_tier in CERTIFIED_TIERS`) whose `.py` file exists in
   `v5.1/strategies/<SYM>/` into `v5.1/FLEET_MANIFEST.json`, applies same-symbol
   anti-redundancy overlap checks (`< 45%` for `PORTFOLIO_COMPONENT`, `< 85%` for
   `STRICT_DEPLOYABLE` / `HIGH_FREQ_EXCEPTION`) ONLY on newly promoted strategies,
   and NEVER drops existing manifest entries.
2. Normalizes legacy `holdout_era_a*` / `holdout_era_b*` keys in memory (and persists
   when `--sync-manifest` runs) and explicitly audits/reports any strategies missing
   `*_tr` trade arrays (never fabricating or zeroing them).
3. Verifies `manifest == disk` file parity, `py_compile` across all
   `v5.1/strategies/**/*.py`, and Gate-0 prefix-truncation causality
   (`smoke_test_rendered_strategy`, `0` violations required).
4. Aggregates chronological discontinuous 10-year Holdout trade series
   (`era_2015_2019` and `era_2021_2026`, `ERA_YEARS = 100.0 / 52.0`, NEVER stitched)
   into `v5.1/PORTFOLIO_10YR_REPORT.json` across 5 portfolio blocks:
     1) `v50_forex_base` (`asset_class == "forex"`)
     2) `v51_non_fx_multiasset` (`asset_class in {"metal", "index", "stock"}`)
     3) `v51_all_certified_fleet` (all `v5.1` strategies)
     4) `v51_non_overlapping_fleet` (greedy by `comb_ann`, same-symbol overlap `< 35%`)
     5) `v51_diversified_one_per_symbol` (top 1 per symbol across all active symbols)
5. Updates `v5.1/README.md` with asset-class breakdown, 5-portfolio summary, and
   certified strategy inventory.
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import py_compile
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.build_10yr_portfolio_report import (  # noqa: E402
    ERA_YEARS,
    _build_portfolio_block,
    _sym_ts_overlap_pct,
)
from ta_edge_sop.ta_core import (  # noqa: E402
    CERTIFIED_TIERS,
    smoke_test_rendered_strategy,
)
from tick_engine.core.multipair import ACTIVE_14_SYMBOLS  # noqa: E402

ASSET_CLASS_ORDER: Tuple[str, ...] = ("forex", "metal", "index", "stock")
NON_FX_ASSET_CLASSES: frozenset[str] = frozenset({"metal", "index", "stock"})
EXCLUDED_SYMBOLS: frozenset[str] = frozenset({"USDJPY", "USATECHIDXUSD"})

DEFAULT_SYMBOL_ASSET_CLASS: Dict[str, str] = {
    **{sym: "forex" for sym in ACTIVE_14_SYMBOLS if sym not in EXCLUDED_SYMBOLS},
    **{
        sym: "forex"
        for sym in (
            "AUDCAD", "AUDCHF", "AUDNZD", "CADCHF", "CADJPY", "CHFJPY",
            "EURAUD", "EURCAD", "EURCHF", "EURGBP", "EURNZD", "GBPAUD",
            "GBPCAD", "GBPCHF", "GBPNZD", "NZDCAD", "NZDCHF", "NZDJPY", "NZDUSD",
        )
    },
    "XAUUSD": "metal",
    "XAGUSD": "metal",
    "FRXEUR": "index",
    "HKXHKD": "index",
    "SPXUSD": "index",
    "UKXGBP": "index",
    "AAPL": "stock",
    "MSFT": "stock",
    "NVDA": "stock",
    "TSLA": "stock",
}

REQUIRED_TR_FIELDS: Tuple[str, ...] = (
    "holdout_15_19_tr",
    "holdout_21_26_tr",
    "holdout_15_19_stress_tr",
    "holdout_21_26_stress_tr",
)

ERA_FIELD_ALIASES: Tuple[Tuple[str, str], ...] = (
    ("holdout_15_19", "holdout_era_a"),
    ("holdout_21_26", "holdout_era_b"),
    ("holdout_15_19_stress", "holdout_era_a_stress"),
    ("holdout_21_26_stress", "holdout_era_b_stress"),
    ("holdout_15_19_tr", "holdout_era_a_tr"),
    ("holdout_21_26_tr", "holdout_era_b_tr"),
    ("holdout_15_19_stress_tr", "holdout_era_a_stress_tr"),
    ("holdout_21_26_stress_tr", "holdout_era_b_stress_tr"),
    ("holdout_15_19_ts", "holdout_era_a_ts"),
    ("holdout_21_26_ts", "holdout_era_b_ts"),
)

PORTFOLIO_KEYS: Tuple[str, ...] = (
    "v50_forex_base",
    "v51_non_fx_multiasset",
    "v51_all_certified_fleet",
    "v51_non_overlapping_fleet",
    "v51_diversified_one_per_symbol",
)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _atomic_write_json(path: Path, data: Any) -> None:
    _atomic_write_text(path, json.dumps(data, indent=2))


def resolve_asset_class(
    symbol: str,
    manifest_asset_classes: Optional[Mapping[str, Any]] = None,
) -> str:
    """Resolve `symbol` to its canonical v5.1 asset class (`forex`/`metal`/`index`/`stock`)."""
    sym = str(symbol).strip().upper()
    if manifest_asset_classes:
        for ac, meta in manifest_asset_classes.items():
            if not isinstance(meta, Mapping):
                continue
            pool = set(meta.get("symbols_active") or []) | set(meta.get("symbols_reserved") or [])
            if sym in {str(x).upper() for x in pool}:
                return str(ac)
    if sym in DEFAULT_SYMBOL_ASSET_CLASS:
        return DEFAULT_SYMBOL_ASSET_CLASS[sym]
    raise ValueError(f"Cannot resolve asset_class for unknown symbol {sym!r}")


def normalize_strategy_record(
    raw: Mapping[str, Any],
    manifest_asset_classes: Optional[Mapping[str, Any]] = None,
) -> Tuple[Dict[str, Any], bool]:
    """
    Normalize legacy `holdout_era_a*` / `holdout_era_b*` field aliases into canonical
    `holdout_15_19*` / `holdout_21_26*` fields without fabricating missing trade arrays.
    Returns `(normalized_record, was_modified)`.
    """
    rec: Dict[str, Any] = dict(raw)
    changed = False

    if not rec.get("strategy_id") and rec.get("candidate_id"):
        rec["strategy_id"] = str(rec["candidate_id"])
        changed = True
    if not rec.get("tier") and rec.get("holdout_tier"):
        rec["tier"] = str(rec["holdout_tier"])
        changed = True
    if rec.get("symbol"):
        sym_u = str(rec["symbol"]).strip().upper()
        if rec["symbol"] != sym_u:
            rec["symbol"] = sym_u
            changed = True
    if not rec.get("asset_class") and rec.get("symbol"):
        rec["asset_class"] = resolve_asset_class(str(rec["symbol"]), manifest_asset_classes)
        changed = True

    for canon_k, alias_k in ERA_FIELD_ALIASES:
        if alias_k not in rec:
            continue
        canon_val = rec.get(canon_k)
        alias_val = rec.get(alias_k)
        has_canon = bool(canon_val) if isinstance(canon_val, (list, dict)) else (canon_val is not None)
        if not has_canon and alias_val is not None:
            rec[canon_k] = alias_val
            changed = True

    return rec, changed


def _is_valid_tr_list(val: Any) -> bool:
    return isinstance(val, list) and len(val) > 0


def audit_missing_tr_arrays(strategies: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """
    Explicitly inspect all strategies for missing/empty `*_tr` arrays and mismatches
    against reported Holdout trade counts. Never fabricates or zeros missing arrays.
    """
    missing_rows: List[Dict[str, Any]] = []
    mismatch_rows: List[Dict[str, Any]] = []

    pair_checks = (
        ("holdout_15_19_tr", "holdout_15_19"),
        ("holdout_21_26_tr", "holdout_21_26"),
        ("holdout_15_19_stress_tr", "holdout_15_19_stress"),
        ("holdout_21_26_stress_tr", "holdout_21_26_stress"),
    )
    for s in strategies:
        sid = str(s.get("strategy_id") or s.get("candidate_id") or "<unknown>")
        sym = str(s.get("symbol") or "").upper()
        src = str(s.get("source") or "")
        missing_fields: List[str] = []
        mismatches: List[Dict[str, Any]] = []
        for tr_k, meta_k in pair_checks:
            tr_val = s.get(tr_k)
            meta_trades = int((s.get(meta_k) or {}).get("trades", 0) or 0)
            if not _is_valid_tr_list(tr_val):
                missing_fields.append(tr_k)
            elif meta_trades > 0 and len(tr_val) != meta_trades:
                mismatches.append({
                    "field": tr_k,
                    "tr_len": len(tr_val),
                    "reported_trades": meta_trades,
                })
        if missing_fields:
            missing_rows.append({
                "strategy_id": sid,
                "symbol": sym,
                "source": src,
                "missing_fields": missing_fields,
            })
        if mismatches:
            mismatch_rows.append({
                "strategy_id": sid,
                "symbol": sym,
                "mismatches": mismatches,
            })

    return {
        "strategies_checked": len(strategies),
        "missing_tr_count": len(missing_rows),
        "missing_tr_strategies": missing_rows,
        "count_mismatch_count": len(mismatch_rows),
        "count_mismatch_strategies": mismatch_rows,
    }


def _strategy_rank_key(s: Mapping[str, Any]) -> Tuple[float, float, str]:
    comb_ann = float((s.get("holdout_viability") or {}).get("comb_ann_return_pct", 0.0) or 0.0)
    c15 = float((s.get("holdout_15_19") or {}).get("calmar", 0.0) or 0.0)
    c21 = float((s.get("holdout_21_26") or {}).get("calmar", 0.0) or 0.0)
    return (comb_ann, min(c15, c21), str(s.get("strategy_id") or s.get("candidate_id") or ""))


def _extract_tr_exit_ts(s: Mapping[str, Any], tr_key: str) -> List[int]:
    arr = s.get(tr_key)
    if not isinstance(arr, list):
        return []
    out: List[int] = []
    for item in arr:
        if isinstance(item, (list, tuple)) and len(item) >= 1:
            out.append(int(item[0]))
    return out


def _pair_era_overlap_pct(
    a_entry_ts: Sequence[int],
    b_entry_ts: Sequence[int],
    a_exit_ts: Sequence[int],
    b_exit_ts: Sequence[int],
) -> float:
    if a_entry_ts and b_entry_ts:
        return _sym_ts_overlap_pct(list(a_entry_ts), list(b_entry_ts), tol_ms=15 * 60_000)
    return _sym_ts_overlap_pct(list(a_exit_ts), list(b_exit_ts), tol_ms=30 * 60_000)


def _pair_max_overlap_pct(
    cand: Mapping[str, Any],
    peer: Mapping[str, Any],
    ts_cache: Optional[Mapping[str, Any]] = None,
) -> float:
    sym = str(cand.get("symbol") or "").upper()
    cid = str(cand.get("strategy_id") or cand.get("candidate_id") or "")
    pid = str(peer.get("strategy_id") or peer.get("candidate_id") or "")
    c_ent = (ts_cache or {}).get(sym, {}).get(cid, {})
    p_ent = (ts_cache or {}).get(sym, {}).get(pid, {})

    c_e15 = cand.get("holdout_15_19_ts") or cand.get("holdout_era_a_ts") or c_ent.get("h15") or []
    c_e21 = cand.get("holdout_21_26_ts") or cand.get("holdout_era_b_ts") or c_ent.get("h21") or []
    p_e15 = peer.get("holdout_15_19_ts") or peer.get("holdout_era_a_ts") or p_ent.get("h15") or []
    p_e21 = peer.get("holdout_21_26_ts") or peer.get("holdout_era_b_ts") or p_ent.get("h21") or []

    ov15 = _pair_era_overlap_pct(
        c_e15, p_e15,
        _extract_tr_exit_ts(cand, "holdout_15_19_tr"),
        _extract_tr_exit_ts(peer, "holdout_15_19_tr"),
    )
    ov21 = _pair_era_overlap_pct(
        c_e21, p_e21,
        _extract_tr_exit_ts(cand, "holdout_21_26_tr"),
        _extract_tr_exit_ts(peer, "holdout_21_26_tr"),
    )
    return max(ov15, ov21)


def _load_ts_cache(root_dir: Path) -> Dict[str, Any]:
    ts_cache_p = root_dir / "scratch" / "ta_waves" / "certified_ts_cache.json"
    if ts_cache_p.is_file():
        return json.loads(ts_cache_p.read_text(encoding="utf-8"))
    return {}


def _rel_path_str(path: Path, root_dir: Path) -> str:
    """Return a POSIX-style path string relative to `root_dir` when possible."""
    try:
        return str(path.relative_to(root_dir)).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


def _is_within_dir(path: Path, parent: Path) -> bool:
    """Return True if resolved `path` resides inside resolved `parent`."""
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _quarantine_strategy_file(
    py_path: Path,
    v51_root: Path,
    sym: str,
    root_dir: Path,
) -> str:
    """Move a rejected or leftover unreferenced `.py` into `v5.1/rejected_overlap/<SYM>/`."""
    q_path = v51_root / "rejected_overlap" / sym / py_path.name
    q_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(py_path), str(q_path))
    return _rel_path_str(q_path, root_dir)


def _build_manifest_entry_from_finalist(
    finalist: Mapping[str, Any],
    report: Mapping[str, Any],
    report_path: Path,
    py_path: Path,
    root_dir: Path,
    asset_classes: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    norm, _ = normalize_strategy_record(finalist, asset_classes)
    sym = str(norm.get("symbol") or report.get("symbol") or py_path.parent.name).strip().upper()
    cid = str(norm.get("strategy_id") or norm.get("candidate_id") or py_path.stem)
    fam = str(norm.get("family") or report.get("family") or "UNKNOWN")
    ta_id = str(
        report.get("family")
        or (str(report.get("mode", "")).upper() if report.get("mode") else "")
        or norm.get("ta_id")
        or fam
    )
    risk = float(norm.get("target_risk_usd") or 0.0)
    sizing_mode = str(norm.get("sizing_mode") or ("atr_norm" if risk > 0.0 else "fixed_lot"))
    rel_src = _rel_path_str(report_path, root_dir)
    rel_file = _rel_path_str(py_path, root_dir)

    entry: Dict[str, Any] = {
        "strategy_id": cid,
        "symbol": sym,
        "asset_class": resolve_asset_class(sym, asset_classes),
        "source": rel_src,
        "ta_id": ta_id,
        "family": fam,
        "family_name": str(norm.get("family_name") or report.get("family_name") or fam),
        "tf": int(norm.get("tf") or 15),
        "tier": str(norm.get("tier") or norm.get("holdout_tier")),
        "sizing_mode": sizing_mode,
        "target_risk_usd": risk,
        "file": rel_file,
        "params": norm.get("params") if norm.get("params") is not None else (norm.get("components") or []),
        "holdout_viability": dict(norm.get("holdout_viability") or {}),
        "holdout_15_19": dict(norm.get("holdout_15_19") or {}),
        "holdout_21_26": dict(norm.get("holdout_21_26") or {}),
        "holdout_15_19_stress": dict(norm.get("holdout_15_19_stress") or {}),
        "holdout_21_26_stress": dict(norm.get("holdout_21_26_stress") or {}),
    }
    for tr_k in REQUIRED_TR_FIELDS:
        if tr_k in norm and norm[tr_k] is not None:
            entry[tr_k] = list(norm[tr_k])
    if norm.get("era_names"):
        entry["era_names"] = list(norm["era_names"])
    return entry


def _recompute_manifest_metadata(
    manifest: Dict[str, Any],
    strategies: List[Dict[str, Any]],
) -> None:
    ac_map = dict(manifest.get("asset_classes") or {})
    for ac in ASSET_CLASS_ORDER:
        ac_strats = [s for s in strategies if s.get("asset_class") == ac]
        prev = dict(ac_map.get(ac) or {})
        default_status = "CERTIFIED_BASE_COPIED_FROM_V5_0" if ac == "forex" else "DISCOVERY_TRACK_ACTIVE"
        prev["status"] = prev.get("status") or default_status
        prev["strategy_count"] = len(ac_strats)
        prev["symbols_active"] = sorted({str(s["symbol"]).upper() for s in ac_strats})
        if "symbols_reserved" not in prev:
            prev["symbols_reserved"] = sorted(
                sym for sym, klass in DEFAULT_SYMBOL_ASSET_CLASS.items() if klass == ac
            )
        ac_map[ac] = prev

    manifest["asset_classes"] = ac_map
    manifest["summary"] = {
        "total_strategies": len(strategies),
        "by_asset_class": dict(Counter(str(s["asset_class"]) for s in strategies)),
        "by_tier": dict(Counter(str(s["tier"]) for s in strategies)),
        "by_symbol": dict(sorted(Counter(str(s["symbol"]).upper() for s in strategies).items())),
    }


def _collect_wave_candidates(
    reports_dir: Path,
    strategies_dir: Path,
    existing_ids: set[str],
    ac_meta: Mapping[str, Any],
) -> Tuple[
    Dict[str, Tuple[Dict[str, Any], Dict[str, Any], Path, Path]],
    Dict[Tuple[str, str], str],
    Dict[str, str],
]:
    """
    Scan `reports_dir/*_report.json` deterministically to collect:
    - eligible certified candidates with an unpromoted `.py` on disk, and
    - all wave candidate identifiers (`CERTIFIED_TIERS` and non-certified) for leftover cleanup.
    """
    candidates_by_id: Dict[str, Tuple[Dict[str, Any], Dict[str, Any], Path, Path]] = {}
    wave_candidates: Dict[Tuple[str, str], str] = {}
    wave_cids: Dict[str, str] = {}

    if not reports_dir.is_dir():
        return candidates_by_id, wave_candidates, wave_cids

    def _record_wave_candidate(sym: str, cid: str, status: str, prefer_certified: bool) -> None:
        if not cid:
            return
        prev_st = wave_candidates.get((sym, cid))
        if prev_st is None or (prefer_certified and prev_st.startswith("NON_CERTIFIED")):
            wave_candidates[(sym, cid)] = status
        prev_cid_st = wave_cids.get(cid)
        if prev_cid_st is None or (prefer_certified and prev_cid_st.startswith("NON_CERTIFIED")):
            wave_cids[cid] = status

    for rep_path in sorted(reports_dir.glob("*_report.json")):
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        if not isinstance(rep, dict):
            continue
        rep_sym = str(rep.get("symbol") or "").strip().upper()

        for fin in rep.get("finalists") or []:
            if not isinstance(fin, dict):
                continue
            tier = fin.get("holdout_tier") or fin.get("tier")
            cid = str(fin.get("candidate_id") or fin.get("strategy_id") or "")
            sym = str(fin.get("symbol") or rep_sym or "").strip().upper()
            is_cert = tier in CERTIFIED_TIERS
            status = str(tier) if is_cert else f"NON_CERTIFIED:{tier or 'UNKNOWN'}"
            _record_wave_candidate(sym, cid, status, prefer_certified=is_cert)
            if not is_cert:
                continue
            if not cid or not sym or sym in EXCLUDED_SYMBOLS:
                continue
            if cid in existing_ids:
                continue
            py_path = strategies_dir / sym / f"{cid}.py"
            if not py_path.is_file():
                continue
            norm_fin, _ = normalize_strategy_record({**fin, "symbol": sym}, ac_meta)
            prev = candidates_by_id.get(cid)
            if prev is None or _strategy_rank_key(norm_fin) > _strategy_rank_key(prev[0]):
                candidates_by_id[cid] = (norm_fin, rep, rep_path, py_path)

        for list_key in ("top_disc_diagnostic", "top_positive_components", "candidates", "all_candidates"):
            for item in rep.get(list_key) or []:
                if not isinstance(item, dict):
                    continue
                cid = str(item.get("candidate_id") or item.get("strategy_id") or "")
                sym = str(item.get("symbol") or rep_sym or "").strip().upper()
                _record_wave_candidate(sym, cid, f"NON_CERTIFIED:{list_key}", prefer_certified=False)

    return candidates_by_id, wave_candidates, wave_cids


def sync_manifest_from_wave_reports(
    root_dir: Path = ROOT_DIR,
    v51_dir: Optional[Path] = None,
    ts_cache: Optional[Dict[str, Any]] = None,
    quarantine_rejected: bool = True,
) -> Dict[str, Any]:
    """
    Scan `v5.1/wave_reports/*_report.json` and promote certified finalists whose `.py`
    exists under `v5.1/strategies/<SYM>/` into `v5.1/FLEET_MANIFEST.json`.
    Applies anti-redundancy overlap checks (`< 45%` `PORTFOLIO_COMPONENT`, `< 85%`
    `STRICT_DEPLOYABLE` / `HIGH_FREQ_EXCEPTION`) ONLY to newly promoted strategies,
    preserving all existing entries untouched.
    When `quarantine_rejected` is True, moves overlap-rejected `.py` files and any leftover
    unreferenced `.py` files matching wave candidates out of `v5.1/strategies/<SYM>/` into
    `v5.1/rejected_overlap/<SYM>/`.
    """
    v51_root = v51_dir if v51_dir is not None else (root_dir / "v5.1")
    mf_path = v51_root / "FLEET_MANIFEST.json"
    reports_dir = v51_root / "wave_reports"
    strategies_dir = v51_root / "strategies"
    cache = ts_cache if ts_cache is not None else _load_ts_cache(root_dir)

    if mf_path.is_file():
        manifest = json.loads(mf_path.read_text(encoding="utf-8"))
    else:
        manifest = {
            "schema": "trd_v5_1_multiasset_deployable",
            "fleet_version": "5.1",
            "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "account_basis_usd": 10000.0,
            "lot_basis": 0.2,
            "asset_classes": {},
            "summary": {},
            "strategies": [],
        }

    ac_meta = manifest.get("asset_classes") or {}
    existing_raw = list(manifest.get("strategies") or [])
    strategies: List[Dict[str, Any]] = []
    normalized_existing = 0
    for item in existing_raw:
        norm_item, was_mod = normalize_strategy_record(item, ac_meta)
        strategies.append(norm_item)
        if was_mod:
            normalized_existing += 1

    existing_ids = {str(s["strategy_id"]) for s in strategies}

    # Collect eligible new candidates deterministically across all *_report.json
    candidates_by_id, wave_candidates, wave_cids = _collect_wave_candidates(
        reports_dir, strategies_dir, existing_ids, ac_meta
    )

    ranked_cands = sorted(candidates_by_id.values(), key=lambda tup: _strategy_rank_key(tup[0]), reverse=True)
    promoted: List[Dict[str, Any]] = []
    rejected_overlap: List[Dict[str, Any]] = []

    for norm_fin, rep, rep_path, py_path in ranked_cands:
        cid = str(norm_fin.get("strategy_id") or norm_fin.get("candidate_id"))
        sym = str(norm_fin["symbol"]).upper()
        tier = str(norm_fin.get("tier") or norm_fin.get("holdout_tier"))
        ov_lim = 45.0 if tier == "PORTFOLIO_COMPONENT" else 85.0

        max_ov = 0.0
        matched_peer = ""
        for peer in strategies:
            if str(peer.get("symbol", "")).upper() != sym:
                continue
            ov = _pair_max_overlap_pct(norm_fin, peer, ts_cache=cache)
            if ov > max_ov:
                max_ov = ov
                matched_peer = str(peer.get("strategy_id", ""))
            if max_ov >= ov_lim:
                break

        if max_ov >= ov_lim:
            rej_rec: Dict[str, Any] = {
                "strategy_id": cid,
                "symbol": sym,
                "tier": tier,
                "max_overlap_pct": round(max_ov, 2),
                "limit_pct": ov_lim,
                "matched_peer_id": matched_peer,
            }
            if (
                quarantine_rejected
                and sym not in EXCLUDED_SYMBOLS
                and py_path.is_file()
                and _is_within_dir(py_path, strategies_dir)
            ):
                rej_rec["quarantined_to"] = _quarantine_strategy_file(py_path, v51_root, sym, root_dir)
            rejected_overlap.append(rej_rec)
            continue

        entry = _build_manifest_entry_from_finalist(
            norm_fin, rep, rep_path, py_path, root_dir, asset_classes=ac_meta
        )
        strategies.append(entry)
        existing_ids.add(cid)
        promoted.append({
            "strategy_id": cid,
            "symbol": sym,
            "tier": tier,
            "max_overlap_pct": round(max_ov, 2),
            "source": entry["source"],
        })

    quarantined_leftovers: List[Dict[str, Any]] = []
    if quarantine_rejected and strategies_dir.is_dir():
        referenced_resolved = {
            (root_dir / str(s["file"]) if not Path(str(s["file"])).is_absolute() else Path(str(s["file"]))).resolve()
            for s in strategies
            if s.get("file")
        }
        disk_py_files = sorted(
            p for p in strategies_dir.rglob("*.py")
            if p.name != "__init__.py" and "__pycache__" not in p.parts
        )
        for py_path in disk_py_files:
            rel_parts = py_path.relative_to(strategies_dir).parts
            if len(rel_parts) < 2:
                continue
            sym = rel_parts[0].strip().upper()
            cid = py_path.stem
            if not sym or sym in EXCLUDED_SYMBOLS:
                continue
            if cid in existing_ids or py_path.resolve() in referenced_resolved:
                continue
            cand_kind = (
                wave_candidates.get((sym, cid))
                or wave_candidates.get(("", cid))
                or wave_cids.get(cid)
            )
            if cand_kind is None:
                continue
            q_rel = _quarantine_strategy_file(py_path, v51_root, sym, root_dir)
            quarantined_leftovers.append({
                "strategy_id": cid,
                "symbol": sym,
                "candidate_status": cand_kind,
                "quarantined_to": q_rel,
            })

    if promoted or normalized_existing or not mf_path.is_file():
        manifest["strategies"] = strategies
        manifest["updated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        _recompute_manifest_metadata(manifest, strategies)
        _atomic_write_json(mf_path, manifest)

    return {
        "manifest_path": str(mf_path),
        "existing_count": len(existing_raw),
        "normalized_existing_count": normalized_existing,
        "promoted_count": len(promoted),
        "promoted": promoted,
        "rejected_overlap_count": len(rejected_overlap),
        "rejected_overlap": rejected_overlap,
        "quarantined_leftovers_count": len(quarantined_leftovers),
        "quarantined_leftovers": quarantined_leftovers,
        "total_strategies": len(strategies),
    }


def verify_manifest_disk_and_compile(
    strategies: Sequence[Mapping[str, Any]],
    v51_dir: Path,
    root_dir: Path,
) -> Dict[str, Any]:
    """Verify exact `manifest == disk` `.py` file parity and `py_compile` across all files."""
    strat_root = v51_dir / "strategies"
    disk_files = sorted(
        p for p in strat_root.rglob("*.py")
        if p.name != "__init__.py" and "__pycache__" not in p.parts
    )
    disk_rel = {_rel_path_str(p, root_dir) for p in disk_files}
    mf_rel_list = [str(s.get("file", "")).replace("\\", "/") for s in strategies]
    mf_rel = set(mf_rel_list)

    if len(mf_rel_list) != len(mf_rel):
        dups = [k for k, cnt in Counter(mf_rel_list).items() if cnt > 1]
        raise RuntimeError(f"Duplicate strategy file paths in FLEET_MANIFEST.json: {dups}")

    on_disk_only = sorted(disk_rel - mf_rel)
    in_mf_only = sorted(mf_rel - disk_rel)
    if on_disk_only or in_mf_only or len(disk_files) != len(strategies):
        raise RuntimeError(
            f"Manifest/disk parity mismatch: disk={len(disk_files)} vs manifest={len(strategies)} | "
            f"on_disk_only={on_disk_only} | in_manifest_only={in_mf_only}"
        )

    compiled_count = 0
    for fp in disk_files:
        py_compile.compile(str(fp), doraise=True)
        compiled_count += 1

    return {
        "disk_count": len(disk_files),
        "manifest_count": len(strategies),
        "parity_ok": True,
        "py_compile_verified_count": compiled_count,
        "py_compile_failed_count": 0,
    }


def verify_gate0_causality(
    strategies: Sequence[Mapping[str, Any]],
    root_dir: Path,
    verify_gate0: bool = True,
) -> List[Dict[str, Any]]:
    """Run `smoke_test_rendered_strategy` across all strategies; assert `0` violations."""
    if not verify_gate0:
        return []
    smoke_results: List[Dict[str, Any]] = []
    for s in strategies:
        sid = str(s["strategy_id"])
        sym = str(s["symbol"]).upper()
        fp = root_dir / str(s["file"])
        res = smoke_test_rendered_strategy(fp.read_text(encoding="utf-8"), symbol=sym)
        rec = {"strategy_id": sid, "symbol": sym, **res}
        smoke_results.append(rec)
        if not res.get("ok") or int(res.get("violations", 1)) != 0:
            raise RuntimeError(f"Gate-0 causality check failed for {sid} ({sym}): {res}")
    return smoke_results


def select_v51_non_overlapping(
    strategies: Sequence[Mapping[str, Any]],
    max_ov_pct: float = 35.0,
    ts_cache: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Greedy selection by `comb_ann` (tie-broken by `min(calmar)`), same-symbol overlap `< max_ov_pct`."""
    ranked = sorted((dict(s) for s in strategies), key=_strategy_rank_key, reverse=True)
    kept: List[Dict[str, Any]] = []
    for s in ranked:
        sym = str(s["symbol"]).upper()
        dup = False
        for k in kept:
            if str(k["symbol"]).upper() != sym:
                continue
            if _pair_max_overlap_pct(s, k, ts_cache=ts_cache) >= max_ov_pct:
                dup = True
                break
        if not dup:
            kept.append(s)
    return kept


def select_diversified_one_per_symbol(strategies: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Select top 1 strategy per unique active symbol using `_strategy_rank_key`."""
    by_sym: Dict[str, List[Dict[str, Any]]] = {}
    for s in strategies:
        by_sym.setdefault(str(s["symbol"]).upper(), []).append(dict(s))
    return [max(by_sym[sym], key=_strategy_rank_key) for sym in sorted(by_sym)]


def _sanitize_for_aggregation(strategies: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Return in-memory strategy copies ensuring absent/None `*_tr` resolve to `[]` without mutating raw data."""
    out: List[Dict[str, Any]] = []
    for s in strategies:
        d = dict(s)
        for tr_k in REQUIRED_TR_FIELDS:
            if not isinstance(d.get(tr_k), list):
                d[tr_k] = []
        out.append(d)
    return out


def _build_asset_class_breakdown(
    strategies: Sequence[Mapping[str, Any]],
    manifest_asset_classes: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for ac in ASSET_CLASS_ORDER:
        grp = [s for s in strategies if s.get("asset_class") == ac]
        meta = (manifest_asset_classes or {}).get(ac) or {}
        out[ac] = {
            "strategy_count": len(grp),
            "symbols_active": sorted({str(s["symbol"]).upper() for s in grp}),
            "symbols_reserved": list(meta.get("symbols_reserved") or []),
            "by_tier": dict(Counter(str(s.get("tier", "")) for s in grp)),
        }
    return out


def _render_v51_readme(
    report: Mapping[str, Any],
    manifest: Mapping[str, Any],
    strategies: Sequence[Mapping[str, Any]],
) -> str:
    ac_break = report["asset_class_breakdown"]
    all_syms = sorted({str(s["symbol"]).upper() for s in strategies})

    def _source_summary(ac: str) -> str:
        grp = [s for s in strategies if s.get("asset_class") == ac]
        if not grp:
            return "—"
        counts = Counter(str(s.get("source", "unknown")) for s in grp)
        if ac == "forex":
            v50_n = counts.get("v5.0/strategies", 0)
            p2_n = counts.get("v5.0/four_frontiers/plan2_microstructure/wave2", 0)
            parts = []
            if v50_n:
                parts.append(f"`v5.0/strategies/` ({v50_n})")
            if p2_n:
                parts.append(f"`v5.0/four_frontiers/plan2_microstructure/wave2/` ({p2_n})")
            other = len(grp) - v50_n - p2_n
            if other > 0:
                parts.append(f"v5.1 waves ({other})")
            return " + ".join(parts)
        macro_n = counts.get("v5.0/macro_strategies", 0)
        duka_n = sum(v for k, v in counts.items() if "dukascopy_macro" in k)
        wave_n = len(grp) - macro_n - duka_n
        parts = []
        if macro_n:
            parts.append(f"`v5.0/macro_strategies/` ({macro_n})")
        if duka_n:
            parts.append(f"`dukascopy_macro` ({duka_n})")
        if wave_n:
            parts.append(f"v5.1 waves ({wave_n})")
        return " + ".join(parts)

    lines = [
        "# TRD v5.1 Multi-Asset Institutional Fleet",
        "",
        "## Overview",
        "`v5.1/` unifies the certified **v5.0 Forex base** with the **v5.0 Macro certified base** and certified multi-asset discoveries across **Metals**, **Indices**, and **Stocks**.",
        "",
        f"- **Account Basis**: `${float(report.get('account_basis_usd', 10000.0)):,.2f}` (max `1` open position per strategy)",
        "- **Validation**: Discontinuous 10-Year Raw-Tick Blind Holdouts (`era_2015_2019` and `era_2021_2026`, `ERA_YEARS = 100/52`; never stitched)",
        f"- **Gate-0 Causality & Parity**: `py_compile` `{report['py_compile_verified_count']}/{report['disk_strategy_count']}`, `manifest == disk == {report['manifest_strategy_count']}`, Gate-0 `{report['gate0_verified_count']}/{report['manifest_strategy_count']}` (`{report['gate0_violations_total']}` violations)",
        "- **Layout**: `v5.1/strategies/<SYMBOL>/<STRATEGY>.py` (preserving `<SYMBOL>/<STRATEGY>.py` structure for `tick_engine` / portfolio compatibility)",
        "",
        "## Asset Class Breakdown (Current Certified Base)",
        "| Asset Class | Strategies | Active Symbols | Reserved Discovery Symbols | Source |",
        "| --- | ---: | --- | --- | --- |",
    ]

    for ac in ASSET_CLASS_ORDER:
        info = ac_break[ac]
        act_str = ", ".join(f"`{sym}`" for sym in info["symbols_active"]) or "—"
        res_only = [sym for sym in info.get("symbols_reserved", []) if sym not in set(info["symbols_active"])]
        if ac == "forex":
            res_str = f"{len(res_only)} minor/cross FX pairs" if res_only else "—"
        else:
            res_str = ", ".join(f"`{sym}`" for sym in res_only) or "—"
        lines.append(f"| `{ac}` | {info['strategy_count']} | {act_str} | {res_str} | {_source_summary(ac)} |")

    lines.extend([
        f"| **Total** | **{len(strategies)}** | **{len(all_syms)} symbols** | — | — |",
        "",
        "## Multi-Asset Portfolio Summary",
        "| Portfolio | Strategies | Symbols | Comb Return | Worst DD | Portfolio Calmar | 2015–19 Holdout | 2021–26 Holdout | 1.30x Stress (15–19 / 21–26) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |",
    ])

    for pkey in PORTFOLIO_KEYS:
        p = report[pkey]
        e15 = p["era_2015_2019"]
        e21 = p["era_2021_2026"]
        s15 = p["era_2015_2019_stress_13x"]
        s21 = p["era_2021_2026_stress_13x"]
        lines.append(
            f"| `{pkey}` | {p['strategy_count']} | {len(p['symbols'])} | "
            f"**{p['comb_ann_return_pct']:+.2f}%/yr** | {p['worst_dd_pct']:.2f}% | **{p['portfolio_calmar']:.2f}** | "
            f"{e15['ann_return_pct']:+.2f}%/yr (DD {e15['max_dd_pct']:.2f}%) | "
            f"{e21['ann_return_pct']:+.2f}%/yr (DD {e21['max_dd_pct']:.2f}%) | "
            f"{s15['ann_return_pct']:+.2f}% / {s21['ann_return_pct']:+.2f}%/yr |"
        )

    lines.extend([
        "",
        "## Directory Structure",
        "- `v5.1/FLEET_MANIFEST.json`: Canonical multi-asset manifest (`schema: trd_v5_1_multiasset_deployable`) with `asset_class`, `source`, `tier`, holdout metrics, and trade arrays.",
        "- `v5.1/PORTFOLIO_10YR_REPORT.json`: Discontinuous 10-year Holdout portfolio aggregation (`v50_forex_base`, `v51_non_fx_multiasset`, `v51_all_certified_fleet`, `v51_non_overlapping_fleet`, `v51_diversified_one_per_symbol`) + Gate-0 and `*_tr` audits.",
        "- `v5.1/strategies/<SYMBOL>/<STRATEGY>.py`: Standalone causal strategy modules (`Strategy` alias).",
        "- `v5.1/README.md`: This specification, portfolio summary, and fleet inventory.",
        "",
        "## Certified Strategies",
        "| Asset Class | Symbol | Strategy ID | Family | Sizing | Tier | Comb Return | 2015–19 Holdout | 2021–26 Holdout | File |",
        "| --- | --- | --- | --- | --- | --- | ---: | --- | --- | --- |",
    ])

    ac_rank = {ac: idx for idx, ac in enumerate(ASSET_CLASS_ORDER)}
    ordered_strats = sorted(
        strategies,
        key=lambda s: (
            ac_rank.get(str(s.get("asset_class", "")), 99),
            str(s.get("symbol", "")),
            -float((s.get("holdout_viability") or {}).get("comb_ann_return_pct", 0.0)),
            str(s.get("strategy_id", "")),
        ),
    )
    for s in ordered_strats:
        v = s["holdout_viability"]
        h15 = s["holdout_15_19"]
        h21 = s["holdout_21_26"]
        smode = s.get("sizing_mode", "fixed_lot")
        if smode == "atr_norm":
            smode_str = f"atr_norm (${float(s.get('target_risk_usd', 68.0)):.0f})"
        else:
            smode_str = "fixed 0.20"
        rel_file = str(s["file"]).replace("v5.1/", "")
        lines.append(
            f"| `{s['asset_class']}` | {s['symbol']} | `{s['strategy_id']}` | {s['family']} | {smode_str} | `{s['tier']}` | "
            f"**{float(v['comb_ann_return_pct']):+.2f}%/yr** | "
            f"{float(h15['ann_return_pct']):+.2f}%/yr (DD {float(h15['max_dd_pct']):.2f}%, Cal {float(h15['calmar']):.2f}, PF {float(h15['pf']):.2f}, {int(h15['trades'])}t) | "
            f"{float(h21['ann_return_pct']):+.2f}%/yr (DD {float(h21['max_dd_pct']):.2f}%, Cal {float(h21['calmar']):.2f}, PF {float(h21['pf']):.2f}, {int(h21['trades'])}t) | "
            f"`{rel_file}` |"
        )

    lines.extend([
        "",
        "> [!NOTE]",
        "> `v5.0/` (including `v5.0/FLEET_MANIFEST.json`) remains strictly unmodified as the frozen v5.0 baseline.",
        "",
    ])
    return "\n".join(lines)


def build_v51_portfolio_report(
    root_dir: Path = ROOT_DIR,
    *,
    v51_dir: Optional[Path] = None,
    sync_manifest: bool = False,
    verify_gate0: bool = True,
    ts_cache: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Build `v5.1/PORTFOLIO_10YR_REPORT.json` and update `v5.1/README.md` (plus optionally
    sync `v5.1/FLEET_MANIFEST.json` from `v5.1/wave_reports/*_report.json` first).
    """
    v51_root = v51_dir if v51_dir is not None else (root_dir / "v5.1")
    cache = ts_cache if ts_cache is not None else _load_ts_cache(root_dir)

    sync_info: Optional[Dict[str, Any]] = None
    if sync_manifest:
        sync_info = sync_manifest_from_wave_reports(root_dir=root_dir, v51_dir=v51_root, ts_cache=cache)

    mf_path = v51_root / "FLEET_MANIFEST.json"
    manifest = json.loads(mf_path.read_text(encoding="utf-8"))
    ac_meta = manifest.get("asset_classes") or {}
    norm_strategies: List[Dict[str, Any]] = []
    for raw_s in manifest.get("strategies") or []:
        ns, _ = normalize_strategy_record(raw_s, ac_meta)
        norm_strategies.append(ns)

    missing_tr_audit = audit_missing_tr_arrays(norm_strategies)
    parity_compile = verify_manifest_disk_and_compile(norm_strategies, v51_root, root_dir)
    smoke_results = verify_gate0_causality(norm_strategies, root_dir, verify_gate0=verify_gate0)

    agg_strats = _sanitize_for_aggregation(norm_strategies)
    forex_strats = [s for s in agg_strats if s.get("asset_class") == "forex"]
    non_fx_strats = [s for s in agg_strats if s.get("asset_class") in NON_FX_ASSET_CLASSES]
    non_ov_strats = select_v51_non_overlapping(agg_strats, max_ov_pct=35.0, ts_cache=cache)
    div_strats = select_diversified_one_per_symbol(agg_strats)

    report: Dict[str, Any] = {
        "schema": "trd_v51_10yr_portfolio_v1",
        "fleet_version": manifest.get("fleet_version", "5.1"),
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "account_basis_usd": float(manifest.get("account_basis_usd", 10000.0)),
        "era_years": round(ERA_YEARS, 4),
        "manifest_strategy_count": parity_compile["manifest_count"],
        "disk_strategy_count": parity_compile["disk_count"],
        "manifest_disk_parity": parity_compile["parity_ok"],
        "py_compile_verified_count": parity_compile["py_compile_verified_count"],
        "py_compile_failed_count": parity_compile["py_compile_failed_count"],
        "gate0_verified_count": len(smoke_results),
        "gate0_violations_total": sum(int(r.get("violations", 0)) for r in smoke_results),
        "missing_tr_audit": missing_tr_audit,
        "asset_class_breakdown": _build_asset_class_breakdown(norm_strategies, ac_meta),
        "smoke_checks": smoke_results,
        "v50_forex_base": _build_portfolio_block("v50_forex_base", forex_strats),
        "v51_non_fx_multiasset": _build_portfolio_block("v51_non_fx_multiasset", non_fx_strats),
        "v51_all_certified_fleet": _build_portfolio_block("v51_all_certified_fleet", agg_strats),
        "v51_non_overlapping_fleet": _build_portfolio_block("v51_non_overlapping_fleet", non_ov_strats),
        "v51_diversified_one_per_symbol": _build_portfolio_block("v51_diversified_one_per_symbol", div_strats),
    }
    if sync_info is not None:
        report["manifest_sync"] = sync_info

    out_path = v51_root / "PORTFOLIO_10YR_REPORT.json"
    _atomic_write_json(out_path, report)
    readme_path = v51_root / "README.md"
    _atomic_write_text(readme_path, _render_v51_readme(report, manifest, norm_strategies))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build v5.1 Multi-Asset 10-Year Portfolio Report & sync manifest.")
    parser.add_argument(
        "--sync-manifest",
        action="store_true",
        help="Scan v5.1/wave_reports/*_report.json and promote newly certified strategies into v5.1/FLEET_MANIFEST.json.",
    )
    parser.add_argument(
        "--skip-gate0",
        action="store_true",
        help="Skip live Gate-0 smoke_test_rendered_strategy checks (not recommended for release builds).",
    )
    args = parser.parse_args()

    rep = build_v51_portfolio_report(
        root_dir=ROOT_DIR,
        sync_manifest=bool(args.sync_manifest),
        verify_gate0=not bool(args.skip_gate0),
    )

    if "manifest_sync" in rep:
        ms = rep["manifest_sync"]
        print(
            f"[MANIFEST SYNC] existing={ms['existing_count']} promoted={ms['promoted_count']} "
            f"rejected_overlap={ms['rejected_overlap_count']} total={ms['total_strategies']}",
            flush=True,
        )

    m_tr = rep["missing_tr_audit"]
    print(
        f"[VERIFICATION] manifest==disk=={rep['manifest_strategy_count']} | "
        f"py_compile={rep['py_compile_verified_count']}/{rep['disk_strategy_count']} | "
        f"gate0={rep['gate0_verified_count']}/{rep['manifest_strategy_count']} (violations={rep['gate0_violations_total']}) | "
        f"missing_tr={m_tr['missing_tr_count']}/{m_tr['strategies_checked']}",
        flush=True,
    )
    if m_tr["missing_tr_count"] > 0:
        print(f"  [WARNING MISSING *_tr] {json.dumps(m_tr['missing_tr_strategies'])}", flush=True)

    print(f"[PORTFOLIO REPORT SAVED] {ROOT_DIR / 'v5.1' / 'PORTFOLIO_10YR_REPORT.json'}", flush=True)
    for k in PORTFOLIO_KEYS:
        p = rep[k]
        print(
            f"  {k:<32} | strats={p['strategy_count']:2d} syms={len(p['symbols']):2d} | "
            f"Comb={p['comb_ann_return_pct']:+7.2f}%/yr WorstDD={p['worst_dd_pct']:5.2f}% PortCalmar={p['portfolio_calmar']:5.2f} | "
            f"15-19={p['era_2015_2019']['ann_return_pct']:+7.2f}% (DD={p['era_2015_2019']['max_dd_pct']:5.2f}%) | "
            f"21-26={p['era_2021_2026']['ann_return_pct']:+7.2f}% (DD={p['era_2021_2026']['max_dd_pct']:5.2f}%)",
            flush=True,
        )


if __name__ == "__main__":
    main()
