from __future__ import annotations

import json
import py_compile
from pathlib import Path
from typing import Any, Dict, List

import pytest

import scripts.build_v51_portfolio_report as b51


def _make_tr_series(start_ms: int, rets: List[float], step_ms: int = 4 * 3600_000) -> List[List[float]]:
    return [[int(start_ms + i * step_ms), float(r)] for i, r in enumerate(rets)]


def _make_era_stats(rets: List[float], years: float = b51.ERA_YEARS) -> Dict[str, Any]:
    tot = round(sum(rets), 2)
    ann = round(tot / years, 2)
    eq = 0.0
    peak = 0.0
    dd = 0.0
    for r in rets:
        eq += r
        peak = max(peak, eq)
        dd = max(dd, peak - eq)
    dd = round(dd, 2)
    cal = round(ann / max(dd, 0.20), 2) if tot > 0 else 0.0
    gp = sum(r for r in rets if r > 0)
    gl = abs(sum(r for r in rets if r < 0))
    pf = round(gp / gl, 2) if gl > 0 else (99.0 if gp > 0 else 0.0)
    return {
        "years": round(years, 4),
        "trades": len(rets),
        "trades_per_yr": round(len(rets) / years, 1),
        "wr": round(100.0 * sum(1 for r in rets if r > 0) / max(1, len(rets)), 1),
        "pf": pf,
        "net": tot * 100.0,
        "ann_return_pct": ann,
        "total_return_pct": tot,
        "max_dd_pct": dd,
        "calmar": cal,
    }


def _make_manifest_strategy(
    sid: str,
    symbol: str,
    asset_class: str,
    tier: str,
    rets15: List[float],
    rets21: List[float],
    *,
    start15_ms: int = 1_470_000_000_000,
    start21_ms: int = 1_660_000_000_000,
    step_ms: int = 4 * 3600_000,
    source: str = "v5.0/strategies",
    include_tr: bool = True,
) -> Dict[str, Any]:
    h15 = _make_era_stats(rets15)
    h21 = _make_era_stats(rets21)
    comb_ann = round((h15["total_return_pct"] + h21["total_return_pct"]) / (2.0 * b51.ERA_YEARS), 2)
    worst_dd = max(h15["max_dd_pct"], h21["max_dd_pct"])
    rec: Dict[str, Any] = {
        "strategy_id": sid,
        "symbol": symbol,
        "asset_class": asset_class,
        "source": source,
        "ta_id": "TEST_TA",
        "family": "CM_01",
        "family_name": "TEST_FAMILY",
        "tf": 120,
        "tier": tier,
        "sizing_mode": "atr_norm",
        "target_risk_usd": 75.0,
        "file": f"v5.1/strategies/{symbol}/{sid}.py",
        "params": {"sl_m": 1.5},
        "holdout_viability": {
            "comb_ann_return_pct": comb_ann,
            "worst_dd_pct": worst_dd,
            "worst_calmar": round(comb_ann / max(worst_dd, 0.20), 2) if comb_ann > 0 else 0.0,
        },
        "holdout_15_19": h15,
        "holdout_21_26": h21,
        "holdout_15_19_stress": h15,
        "holdout_21_26_stress": h21,
    }
    if include_tr:
        rec["holdout_15_19_tr"] = _make_tr_series(start15_ms, rets15, step_ms=step_ms)
        rec["holdout_21_26_tr"] = _make_tr_series(start21_ms, rets21, step_ms=step_ms)
        rec["holdout_15_19_stress_tr"] = _make_tr_series(start15_ms, [round(r * 0.9, 4) for r in rets15], step_ms=step_ms)
        rec["holdout_21_26_stress_tr"] = _make_tr_series(start21_ms, [round(r * 0.9, 4) for r in rets21], step_ms=step_ms)
    return rec


def _write_stub_strategy(root_dir: Path, symbol: str, sid: str, *, valid_syntax: bool = True) -> Path:
    fp = root_dir / "v5.1" / "strategies" / symbol / f"{sid}.py"
    fp.parent.mkdir(parents=True, exist_ok=True)
    if valid_syntax:
        fp.write_text(
            "class Strategy:\n"
            "    def __init__(self, symbol='EURUSD', asset=None, pip_size=0.0001):\n"
            "        self.symbol = symbol\n"
            "    def generate_signals(self, ticks):\n"
            "        import numpy as np\n"
            "        n = len(ticks)\n"
            "        return np.zeros(n, dtype=np.int8), np.zeros(n), np.zeros(n)\n",
            encoding="utf-8",
        )
    else:
        fp.write_text("def broken(:\n    pass\n", encoding="utf-8")
    return fp


def test_resolve_asset_class_and_exclusions() -> None:
    assert b51.resolve_asset_class("EURUSD") == "forex"
    assert b51.resolve_asset_class("XAUUSD") == "metal"
    assert b51.resolve_asset_class("XAGUSD") == "metal"
    assert b51.resolve_asset_class("SPXUSD") == "index"
    assert b51.resolve_asset_class("AAPL") == "stock"
    assert "USDJPY" in b51.EXCLUDED_SYMBOLS
    assert "USATECHIDXUSD" in b51.EXCLUDED_SYMBOLS
    with pytest.raises(ValueError):
        b51.resolve_asset_class("UNKNOWN_SYM")


def test_normalize_era_aliases_and_audit_missing_tr_never_fakes() -> None:
    legacy = {
        "candidate_id": "AAPL_CM_01_M120_TEST",
        "symbol": "aapl",
        "holdout_tier": "STRICT_DEPLOYABLE",
        "holdout_era_a": {"trades": 2, "ann_return_pct": 5.0, "total_return_pct": 9.6, "max_dd_pct": 2.0, "calmar": 2.5},
        "holdout_era_b": {"trades": 2, "ann_return_pct": 4.0, "total_return_pct": 7.7, "max_dd_pct": 2.0, "calmar": 2.0},
        "holdout_era_a_stress": {"trades": 2},
        "holdout_era_b_stress": {"trades": 2},
        "holdout_era_a_tr": [[1_470_000_000_000, 4.8], [1_470_010_000_000, 4.8]],
        "holdout_era_b_tr": [[1_660_000_000_000, 3.8], [1_660_010_000_000, 3.9]],
        # Deliberately omit holdout_era_a_stress_tr & holdout_era_b_stress_tr
    }
    norm, modified = b51.normalize_strategy_record(legacy)
    assert modified is True
    assert norm["strategy_id"] == "AAPL_CM_01_M120_TEST"
    assert norm["symbol"] == "AAPL"
    assert norm["asset_class"] == "stock"
    assert norm["tier"] == "STRICT_DEPLOYABLE"
    assert len(norm["holdout_15_19_tr"]) == 2
    assert "holdout_15_19_stress_tr" not in norm
    assert "holdout_21_26_stress_tr" not in norm

    audit = b51.audit_missing_tr_arrays([norm])
    assert audit["missing_tr_count"] == 1
    assert audit["missing_tr_strategies"][0]["missing_fields"] == [
        "holdout_15_19_stress_tr",
        "holdout_21_26_stress_tr",
    ]


def test_sync_manifest_preserves_existing_and_enforces_overlap_only_on_new(tmp_path: Path) -> None:
    v51_dir = tmp_path / "v5.1"
    reports_dir = v51_dir / "wave_reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Two existing strategies on EURUSD that ALREADY overlap 100% — must NEVER be dropped!
    ex1 = _make_manifest_strategy("EURUSD_EX_1", "EURUSD", "forex", "STRICT_DEPLOYABLE", [4.0, 3.0, -1.0, 2.0], [3.0, 2.0, -1.0, 2.0])
    ex2 = _make_manifest_strategy("EURUSD_EX_2", "EURUSD", "forex", "PORTFOLIO_COMPONENT", [3.0, 2.0, -1.0, 1.5], [2.5, 1.5, -1.0, 1.5])
    ex_xau = _make_manifest_strategy("XAUUSD_EX_1", "XAUUSD", "metal", "PORTFOLIO_COMPONENT", [2.0, 2.0, -0.5, 1.5], [2.0, 1.5, -0.5, 1.0])
    for s in (ex1, ex2, ex_xau):
        _write_stub_strategy(tmp_path, s["symbol"], s["strategy_id"])

    manifest = {
        "schema": "trd_v5_1_multiasset_deployable",
        "fleet_version": "5.1",
        "updated_utc": "2026-12-09T00:00:00Z",
        "account_basis_usd": 10000.0,
        "lot_basis": 0.2,
        "asset_classes": {},
        "summary": {},
        "strategies": [ex1, ex2, ex_xau],
    }
    (v51_dir / "FLEET_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Wave report finalists:
    # 1) XAUUSD_PC_OV_50: PORTFOLIO_COMPONENT overlapping 50% (2/4 trades) with XAUUSD_EX_1 -> REJECTED (>= 45%)
    # 2) XAUUSD_SD_OV_50: STRICT_DEPLOYABLE overlapping 50% (2/4 trades) with XAUUSD_EX_1 -> PROMOTED (< 85%)
    # 3) SPXUSD_NEW_OK: STRICT_DEPLOYABLE on new index symbol -> PROMOTED (via holdout_era_a schema)
    # 4) SPXUSD_NO_PY: certified but missing .py on disk -> NOT promoted
    # 5) USDJPY_BAD: excluded symbol even if certified -> NOT promoted
    xau_ex_tr15 = ex_xau["holdout_15_19_tr"]
    xau_ex_tr21 = ex_xau["holdout_21_26_tr"]
    ov50_tr15 = [xau_ex_tr15[0], xau_ex_tr15[1], [xau_ex_tr15[3][0] + 100_000_000, 1.5], [xau_ex_tr15[3][0] + 200_000_000, 1.5]]
    ov50_tr21 = [xau_ex_tr21[0], xau_ex_tr21[1], [xau_ex_tr21[3][0] + 100_000_000, 1.5], [xau_ex_tr21[3][0] + 200_000_000, 1.5]]

    _write_stub_strategy(tmp_path, "XAUUSD", "XAUUSD_PC_OV_50")
    _write_stub_strategy(tmp_path, "XAUUSD", "XAUUSD_SD_OV_50")
    _write_stub_strategy(tmp_path, "SPXUSD", "SPXUSD_NEW_OK")
    _write_stub_strategy(tmp_path, "USDJPY", "USDJPY_BAD")

    xau_rep = {
        "symbol": "XAUUSD",
        "family": "MA_SWARM_B",
        "finalists": [
            {
                "candidate_id": "XAUUSD_PC_OV_50",
                "symbol": "XAUUSD",
                "family": "RX_01",
                "tf": 120,
                "holdout_tier": "PORTFOLIO_COMPONENT",
                "holdout_viability": {"comb_ann_return_pct": 4.0, "worst_dd_pct": 2.0, "worst_calmar": 2.0},
                "holdout_15_19": _make_era_stats([2.0, 2.0, 1.5, 1.5]),
                "holdout_21_26": _make_era_stats([2.0, 1.5, 1.5, 1.5]),
                "holdout_15_19_stress": _make_era_stats([1.8, 1.8, 1.3, 1.3]),
                "holdout_21_26_stress": _make_era_stats([1.8, 1.3, 1.3, 1.3]),
                "holdout_15_19_tr": ov50_tr15,
                "holdout_21_26_tr": ov50_tr21,
                "holdout_15_19_stress_tr": ov50_tr15,
                "holdout_21_26_stress_tr": ov50_tr21,
            },
            {
                "candidate_id": "XAUUSD_SD_OV_50",
                "symbol": "XAUUSD",
                "family": "FX_03",
                "tf": 60,
                "holdout_tier": "STRICT_DEPLOYABLE",
                "holdout_viability": {"comb_ann_return_pct": 6.0, "worst_dd_pct": 2.0, "worst_calmar": 3.0},
                "holdout_15_19": _make_era_stats([3.0, 2.0, 2.0, 2.0]),
                "holdout_21_26": _make_era_stats([3.0, 2.0, 2.0, 2.0]),
                "holdout_15_19_stress": _make_era_stats([2.8, 1.8, 1.8, 1.8]),
                "holdout_21_26_stress": _make_era_stats([2.8, 1.8, 1.8, 1.8]),
                "holdout_15_19_tr": ov50_tr15,
                "holdout_21_26_tr": ov50_tr21,
                "holdout_15_19_stress_tr": ov50_tr15,
                "holdout_21_26_stress_tr": ov50_tr21,
            },
        ],
    }
    spx_rep = {
        "symbol": "SPXUSD",
        "mode": "macro28",
        "finalists": [
            {
                "candidate_id": "SPXUSD_NEW_OK",
                "symbol": "SPXUSD",
                "family": "CM_02",
                "tf": 60,
                "holdout_tier": "STRICT_DEPLOYABLE",
                "holdout_viability": {"comb_ann_return_pct": 5.5, "worst_dd_pct": 2.5, "worst_calmar": 2.2},
                "holdout_era_a": _make_era_stats([3.0, 3.0, -1.0, 5.5]),
                "holdout_era_b": _make_era_stats([3.5, 3.0, -1.0, 5.1]),
                "holdout_era_a_stress": _make_era_stats([2.8, 2.8, -1.0, 5.0]),
                "holdout_era_b_stress": _make_era_stats([3.2, 2.8, -1.0, 4.7]),
                "holdout_era_a_tr": _make_tr_series(1_470_000_000_000, [3.0, 3.0, -1.0, 5.5]),
                "holdout_era_b_tr": _make_tr_series(1_660_000_000_000, [3.5, 3.0, -1.0, 5.1]),
                "holdout_era_a_stress_tr": _make_tr_series(1_470_000_000_000, [2.8, 2.8, -1.0, 5.0]),
                "holdout_era_b_stress_tr": _make_tr_series(1_660_000_000_000, [3.2, 2.8, -1.0, 4.7]),
            },
            {
                "candidate_id": "SPXUSD_NO_PY",
                "symbol": "SPXUSD",
                "family": "CM_01",
                "tf": 60,
                "holdout_tier": "STRICT_DEPLOYABLE",
                "holdout_viability": {"comb_ann_return_pct": 7.0},
            },
        ],
    }
    usdjpy_rep = {
        "symbol": "USDJPY",
        "mode": "macro28",
        "finalists": [
            {"candidate_id": "USDJPY_BAD", "symbol": "USDJPY", "holdout_tier": "STRICT_DEPLOYABLE"},
        ],
    }
    (reports_dir / "xauusd_ma_swarm_b_report.json").write_text(json.dumps(xau_rep), encoding="utf-8")
    (reports_dir / "spxusd_macro28_report.json").write_text(json.dumps(spx_rep), encoding="utf-8")
    (reports_dir / "usdjpy_macro28_report.json").write_text(json.dumps(usdjpy_rep), encoding="utf-8")

    res = b51.sync_manifest_from_wave_reports(root_dir=tmp_path, v51_dir=v51_dir, ts_cache={})
    assert res["existing_count"] == 3
    assert res["promoted_count"] == 2
    assert res["rejected_overlap_count"] == 1
    assert res["rejected_overlap"][0]["strategy_id"] == "XAUUSD_PC_OV_50"
    assert res["total_strategies"] == 5

    updated_mf = json.loads((v51_dir / "FLEET_MANIFEST.json").read_text(encoding="utf-8"))
    ids = {s["strategy_id"] for s in updated_mf["strategies"]}
    assert {"EURUSD_EX_1", "EURUSD_EX_2", "XAUUSD_EX_1", "XAUUSD_SD_OV_50", "SPXUSD_NEW_OK"} == ids
    assert updated_mf["summary"]["by_asset_class"] == {"forex": 2, "metal": 2, "index": 1}
    assert res["rejected_overlap"][0]["quarantined_to"] == "v5.1/rejected_overlap/XAUUSD/XAUUSD_PC_OV_50.py"
    assert not (v51_dir / "strategies" / "XAUUSD" / "XAUUSD_PC_OV_50.py").exists()
    assert (v51_dir / "rejected_overlap" / "XAUUSD" / "XAUUSD_PC_OV_50.py").is_file()
    assert (v51_dir / "strategies" / "USDJPY" / "USDJPY_BAD.py").is_file()


def test_five_portfolio_blocks_discontinuous_eras_and_readme(tmp_path: Path) -> None:
    v51_dir = tmp_path / "v5.1"
    # EURUSD_HI and EURUSD_OV share exact exit timestamps -> non_overlapping keeps EURUSD_HI (higher comb_ann)
    # EURUSD_ORTHO has offset exit timestamps (+48h) -> kept in non_overlapping!
    # AAPL_TOP and MSFT_TOP share exact exit timestamps across different symbols -> BOTH kept (cross-symbol allowed)
    fx_hi = _make_manifest_strategy("EURUSD_HI", "EURUSD", "forex", "STRICT_DEPLOYABLE", [5.0, 5.0, -2.0], [6.0, -3.0, 4.0])
    fx_ov = _make_manifest_strategy("EURUSD_OV", "EURUSD", "forex", "PORTFOLIO_COMPONENT", [2.0, 2.0, -1.0], [2.0, 2.0, -1.0])
    fx_or = _make_manifest_strategy(
        "EURUSD_ORTHO", "EURUSD", "forex", "PORTFOLIO_COMPONENT", [3.0, 2.0, 1.0], [3.0, 2.0, 1.0],
        start15_ms=1_475_000_000_000, start21_ms=1_665_000_000_000,
    )
    aapl = _make_manifest_strategy("AAPL_TOP", "AAPL", "stock", "STRICT_DEPLOYABLE", [4.0, 4.0], [5.0, -1.0])
    xau = _make_manifest_strategy("XAUUSD_TOP", "XAUUSD", "metal", "PORTFOLIO_COMPONENT", [3.0, 2.0], [2.5, 2.5])
    spx = _make_manifest_strategy("SPXUSD_TOP", "SPXUSD", "index", "PORTFOLIO_COMPONENT", [2.0, 2.0], [3.0, 2.0])

    strats = [fx_hi, fx_ov, fx_or, aapl, xau, spx]
    for s in strats:
        _write_stub_strategy(tmp_path, s["symbol"], s["strategy_id"])

    manifest = {
        "schema": "trd_v5_1_multiasset_deployable",
        "fleet_version": "5.1",
        "updated_utc": "2026-12-09T00:00:00Z",
        "account_basis_usd": 10000.0,
        "lot_basis": 0.2,
        "asset_classes": {},
        "summary": {},
        "strategies": strats,
    }
    b51._recompute_manifest_metadata(manifest, strats)
    (v51_dir / "FLEET_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    rep = b51.build_v51_portfolio_report(root_dir=tmp_path, v51_dir=v51_dir, verify_gate0=False, ts_cache={})
    assert rep["manifest_strategy_count"] == 6
    assert rep["disk_strategy_count"] == 6
    assert rep["py_compile_verified_count"] == 6
    assert rep["missing_tr_audit"]["missing_tr_count"] == 0

    assert rep["v50_forex_base"]["strategy_count"] == 3
    assert rep["v50_forex_base"]["symbols"] == ["EURUSD"]
    assert rep["v51_non_fx_multiasset"]["strategy_count"] == 3
    assert rep["v51_non_fx_multiasset"]["symbols"] == ["AAPL", "SPXUSD", "XAUUSD"]
    assert rep["v51_all_certified_fleet"]["strategy_count"] == 6

    non_ov = rep["v51_non_overlapping_fleet"]
    assert non_ov["strategy_count"] == 5
    assert "EURUSD_HI" in non_ov["strategy_ids"]
    assert "EURUSD_OV" not in non_ov["strategy_ids"]
    assert "EURUSD_ORTHO" in non_ov["strategy_ids"]

    div = rep["v51_diversified_one_per_symbol"]
    assert div["strategy_count"] == 4
    assert div["symbols"] == ["AAPL", "EURUSD", "SPXUSD", "XAUUSD"]
    assert "EURUSD_HI" in div["strategy_ids"]

    # Discontinuous eras invariant: worst_dd_pct equals max of isolated era DDs (never stitched)
    all_blk = rep["v51_all_certified_fleet"]
    assert all_blk["worst_dd_pct"] == max(
        all_blk["era_2015_2019"]["max_dd_pct"],
        all_blk["era_2021_2026"]["max_dd_pct"],
    )

    assert (v51_dir / "PORTFOLIO_10YR_REPORT.json").is_file()
    readme_txt = (v51_dir / "README.md").read_text(encoding="utf-8")
    for key in b51.PORTFOLIO_KEYS:
        assert key in readme_txt
    assert "v5.0/" in readme_txt


def test_parity_compile_and_gate0_causality_checks(tmp_path: Path) -> None:
    v51_dir = tmp_path / "v5.1"
    causal_fp = v51_dir / "strategies" / "EURUSD" / "EURUSD_CAUSAL.py"
    causal_fp.parent.mkdir(parents=True, exist_ok=True)
    causal_fp.write_text(
        "import numpy as np\n"
        "class Strategy:\n"
        "    def __init__(self, symbol='EURUSD', asset=None, pip_size=0.0001):\n"
        "        self.symbol = symbol\n"
        "    def generate_signals(self, ticks):\n"
        "        n = len(ticks)\n"
        "        sigs = np.zeros(n, dtype=np.int8)\n"
        "        sl = np.zeros(n, dtype=np.float64)\n"
        "        tp = np.zeros(n, dtype=np.float64)\n"
        "        if n > 150:\n"
        "            sigs[150] = 1\n"
        "            sl[150] = 20.0\n"
        "            tp[150] = 40.0\n"
        "        return sigs, sl, tp\n",
        encoding="utf-8",
    )
    strats = [{"strategy_id": "EURUSD_CAUSAL", "symbol": "EURUSD", "file": "v5.1/strategies/EURUSD/EURUSD_CAUSAL.py"}]
    parity = b51.verify_manifest_disk_and_compile(strats, v51_dir, tmp_path)
    assert parity["parity_ok"] is True
    assert parity["py_compile_verified_count"] == 1

    smoke = b51.verify_gate0_causality(strats, tmp_path, verify_gate0=True)
    assert len(smoke) == 1
    assert smoke[0]["ok"] is True
    assert smoke[0]["violations"] == 0

    # Extra orphan .py triggers parity mismatch
    _write_stub_strategy(tmp_path, "EURUSD", "EURUSD_ORPHAN")
    with pytest.raises(RuntimeError, match="parity mismatch"):
        b51.verify_manifest_disk_and_compile(strats, v51_dir, tmp_path)

    # Deliberately lookahead strategy (uses len(ticks) directly in signal at idx 150) fails Gate-0
    leaky_fp = v51_dir / "strategies" / "EURUSD" / "EURUSD_LEAKY.py"
    leaky_fp.write_text(
        "import numpy as np\n"
        "class Strategy:\n"
        "    def __init__(self, symbol='EURUSD', asset=None, pip_size=0.0001):\n"
        "        self.symbol = symbol\n"
        "    def generate_signals(self, ticks):\n"
        "        n = len(ticks)\n"
        "        sigs = np.zeros(n, dtype=np.int8)\n"
        "        sl = np.zeros(n, dtype=np.float64)\n"
        "        tp = np.zeros(n, dtype=np.float64)\n"
        "        if n > 150:\n"
        "            sigs[150] = 1 if n > 5000 else -1\n"
        "            sl[150] = 20.0\n"
        "            tp[150] = 40.0\n"
        "        return sigs, sl, tp\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="Gate-0 causality check failed"):
        b51.verify_gate0_causality(
            [{"strategy_id": "EURUSD_LEAKY", "symbol": "EURUSD", "file": "v5.1/strategies/EURUSD/EURUSD_LEAKY.py"}],
            tmp_path,
            verify_gate0=True,
        )

    # Syntax error fails py_compile
    bad_fp = _write_stub_strategy(tmp_path, "EURUSD", "EURUSD_BAD_SYNTAX", valid_syntax=False)
    with pytest.raises(py_compile.PyCompileError):
        py_compile.compile(str(bad_fp), doraise=True)


def test_sync_manifest_idempotent_and_ts_cache_overlap(tmp_path: Path) -> None:
    v51_dir = tmp_path / "v5.1"
    reports_dir = v51_dir / "wave_reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    ex = _make_manifest_strategy("NVDA_EX_1", "NVDA", "stock", "STRICT_DEPLOYABLE", [4.0, 3.0], [3.0, 2.0])
    _write_stub_strategy(tmp_path, "NVDA", "NVDA_EX_1")
    _write_stub_strategy(tmp_path, "NVDA", "NVDA_HF_OK")
    manifest = {
        "schema": "trd_v5_1_multiasset_deployable",
        "fleet_version": "5.1",
        "updated_utc": "2026-12-09T00:00:00Z",
        "account_basis_usd": 10000.0,
        "lot_basis": 0.2,
        "asset_classes": {},
        "summary": {},
        "strategies": [ex],
    }
    (v51_dir / "FLEET_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # HIGH_FREQ_EXCEPTION with 50% overlap (1/2 trades) should be promoted (< 85%)
    hf_tr15 = [ex["holdout_15_19_tr"][0], [ex["holdout_15_19_tr"][1][0] + 100_000_000, 2.0]]
    hf_tr21 = [ex["holdout_21_26_tr"][0], [ex["holdout_21_26_tr"][1][0] + 100_000_000, 2.0]]
    rep = {
        "symbol": "NVDA",
        "family": "MA_C1",
        "finalists": [
            {
                "candidate_id": "NVDA_HF_OK",
                "symbol": "NVDA",
                "family": "C01",
                "tf": 15,
                "holdout_tier": "HIGH_FREQ_EXCEPTION",
                "holdout_viability": {"comb_ann_return_pct": 5.0, "worst_dd_pct": 3.0, "worst_calmar": 1.67},
                "holdout_15_19": _make_era_stats([2.5, 2.0]),
                "holdout_21_26": _make_era_stats([2.5, 2.0]),
                "holdout_15_19_stress": _make_era_stats([2.2, 1.8]),
                "holdout_21_26_stress": _make_era_stats([2.2, 1.8]),
                "holdout_15_19_tr": hf_tr15,
                "holdout_21_26_tr": hf_tr21,
                "holdout_15_19_stress_tr": hf_tr15,
                "holdout_21_26_stress_tr": hf_tr21,
            }
        ],
    }
    (reports_dir / "nvda_c01_report.json").write_text(json.dumps(rep), encoding="utf-8")

    r1 = b51.sync_manifest_from_wave_reports(root_dir=tmp_path, v51_dir=v51_dir, ts_cache={})
    assert r1["promoted_count"] == 1
    assert r1["total_strategies"] == 2

    # Second run must be completely idempotent
    r2 = b51.sync_manifest_from_wave_reports(root_dir=tmp_path, v51_dir=v51_dir, ts_cache={})
    assert r2["promoted_count"] == 0
    assert r2["total_strategies"] == 2


def test_build_report_with_sync_manifest_quarantines_overlap_rejected(tmp_path: Path) -> None:
    v51_dir = tmp_path / "v5.1"
    reports_dir = v51_dir / "wave_reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    ex_xau = _make_manifest_strategy(
        "XAUUSD_EX_1", "XAUUSD", "metal", "STRICT_DEPLOYABLE",
        [2.0, 2.0, -0.5, 1.5], [2.0, 1.5, -0.5, 1.0],
    )
    _write_stub_strategy(tmp_path, "XAUUSD", "XAUUSD_EX_1")
    manifest = {
        "schema": "trd_v5_1_multiasset_deployable",
        "fleet_version": "5.1",
        "updated_utc": "2026-12-09T00:00:00Z",
        "account_basis_usd": 10000.0,
        "lot_basis": 0.2,
        "asset_classes": {},
        "summary": {},
        "strategies": [ex_xau],
    }
    b51._recompute_manifest_metadata(manifest, [ex_xau])
    (v51_dir / "FLEET_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    ex_tr15 = ex_xau["holdout_15_19_tr"]
    ex_tr21 = ex_xau["holdout_21_26_tr"]
    ov50_tr15 = [ex_tr15[0], ex_tr15[1], [ex_tr15[3][0] + 100_000_000, 1.5], [ex_tr15[3][0] + 200_000_000, 1.5]]
    ov50_tr21 = [ex_tr21[0], ex_tr21[1], [ex_tr21[3][0] + 100_000_000, 1.5], [ex_tr21[3][0] + 200_000_000, 1.5]]
    ortho_tr15 = _make_tr_series(1_490_000_000_000, [3.0, 2.5, -0.5, 2.0])
    ortho_tr21 = _make_tr_series(1_680_000_000_000, [3.0, 2.5, -0.5, 2.0])

    for sid in ("XAUUSD_PC_OV_50", "XAUUSD_SD_OV_100", "XAUUSD_NEW_OK", "XAUUSD_NON_CERT", "XAUUSD_DIAG_ONLY"):
        _write_stub_strategy(tmp_path, "XAUUSD", sid)

    rep_json = {
        "symbol": "XAUUSD",
        "family": "MA_SWARM_B",
        "finalists": [
            {
                "candidate_id": "XAUUSD_PC_OV_50",
                "symbol": "XAUUSD",
                "family": "RX_01",
                "tf": 120,
                "holdout_tier": "PORTFOLIO_COMPONENT",
                "holdout_viability": {"comb_ann_return_pct": 4.5, "worst_dd_pct": 2.0, "worst_calmar": 2.25},
                "holdout_15_19": _make_era_stats([2.0, 2.0, 1.5, 1.5]),
                "holdout_21_26": _make_era_stats([2.0, 1.5, 1.5, 1.5]),
                "holdout_15_19_stress": _make_era_stats([1.8, 1.8, 1.3, 1.3]),
                "holdout_21_26_stress": _make_era_stats([1.8, 1.3, 1.3, 1.3]),
                "holdout_15_19_tr": ov50_tr15,
                "holdout_21_26_tr": ov50_tr21,
                "holdout_15_19_stress_tr": ov50_tr15,
                "holdout_21_26_stress_tr": ov50_tr21,
            },
            {
                "candidate_id": "XAUUSD_SD_OV_100",
                "symbol": "XAUUSD",
                "family": "FX_03",
                "tf": 60,
                "holdout_tier": "STRICT_DEPLOYABLE",
                "holdout_viability": {"comb_ann_return_pct": 6.0, "worst_dd_pct": 2.0, "worst_calmar": 3.0},
                "holdout_15_19": _make_era_stats([2.0, 2.0, -0.5, 1.5]),
                "holdout_21_26": _make_era_stats([2.0, 1.5, -0.5, 1.0]),
                "holdout_15_19_stress": _make_era_stats([1.8, 1.8, -0.5, 1.3]),
                "holdout_21_26_stress": _make_era_stats([1.8, 1.3, -0.5, 0.9]),
                "holdout_15_19_tr": ex_tr15,
                "holdout_21_26_tr": ex_tr21,
                "holdout_15_19_stress_tr": ex_tr15,
                "holdout_21_26_stress_tr": ex_tr21,
            },
            {
                "candidate_id": "XAUUSD_NEW_OK",
                "symbol": "XAUUSD",
                "family": "QX_01",
                "tf": 60,
                "holdout_tier": "STRICT_DEPLOYABLE",
                "holdout_viability": {"comb_ann_return_pct": 5.5, "worst_dd_pct": 1.5, "worst_calmar": 3.67},
                "holdout_15_19": _make_era_stats([3.0, 2.5, -0.5, 2.0]),
                "holdout_21_26": _make_era_stats([3.0, 2.5, -0.5, 2.0]),
                "holdout_15_19_stress": _make_era_stats([2.8, 2.3, -0.5, 1.8]),
                "holdout_21_26_stress": _make_era_stats([2.8, 2.3, -0.5, 1.8]),
                "holdout_15_19_tr": ortho_tr15,
                "holdout_21_26_tr": ortho_tr21,
                "holdout_15_19_stress_tr": ortho_tr15,
                "holdout_21_26_stress_tr": ortho_tr21,
            },
            {
                "candidate_id": "XAUUSD_NON_CERT",
                "symbol": "XAUUSD",
                "family": "KX_01",
                "tf": 120,
                "holdout_tier": "REJECTED",
            },
        ],
        "top_disc_diagnostic": [
            {"candidate_id": "XAUUSD_DIAG_ONLY", "symbol": "XAUUSD", "family": "OX_01", "tf": 120},
        ],
    }
    (reports_dir / "xauusd_w5b_compose_v2_report.json").write_text(json.dumps(rep_json), encoding="utf-8")

    rep = b51.build_v51_portfolio_report(
        root_dir=tmp_path, v51_dir=v51_dir, sync_manifest=True, verify_gate0=False, ts_cache={}
    )
    assert rep["manifest_disk_parity"] is True
    assert rep["manifest_strategy_count"] == 2
    assert rep["disk_strategy_count"] == 2
    assert rep["py_compile_verified_count"] == 2

    ms = rep["manifest_sync"]
    assert ms["promoted_count"] == 1
    assert ms["rejected_overlap_count"] == 2
    assert ms["quarantined_leftovers_count"] == 2
    quarantined_map = {r["strategy_id"]: r["quarantined_to"] for r in ms["rejected_overlap"]}
    assert quarantined_map == {
        "XAUUSD_PC_OV_50": "v5.1/rejected_overlap/XAUUSD/XAUUSD_PC_OV_50.py",
        "XAUUSD_SD_OV_100": "v5.1/rejected_overlap/XAUUSD/XAUUSD_SD_OV_100.py",
    }

    for q_sid in ("XAUUSD_PC_OV_50", "XAUUSD_SD_OV_100", "XAUUSD_NON_CERT", "XAUUSD_DIAG_ONLY"):
        assert not (v51_dir / "strategies" / "XAUUSD" / f"{q_sid}.py").exists()
        assert (v51_dir / "rejected_overlap" / "XAUUSD" / f"{q_sid}.py").is_file()

    assert (v51_dir / "strategies" / "XAUUSD" / "XAUUSD_EX_1.py").is_file()
    assert (v51_dir / "strategies" / "XAUUSD" / "XAUUSD_NEW_OK.py").is_file()

    updated_mf = json.loads((v51_dir / "FLEET_MANIFEST.json").read_text(encoding="utf-8"))
    parity = b51.verify_manifest_disk_and_compile(updated_mf["strategies"], v51_dir, tmp_path)
    assert parity["parity_ok"] is True

    # Re-running end-to-end build with sync_manifest=True remains idempotent and passes parity
    rep2 = b51.build_v51_portfolio_report(
        root_dir=tmp_path, v51_dir=v51_dir, sync_manifest=True, verify_gate0=False, ts_cache={}
    )
    assert rep2["manifest_disk_parity"] is True
    assert rep2["manifest_sync"]["promoted_count"] == 0
    assert rep2["manifest_sync"]["rejected_overlap_count"] == 0
    assert rep2["manifest_sync"]["quarantined_leftovers_count"] == 0


def test_sync_manifest_quarantine_flag_and_rerun_leftovers(tmp_path: Path) -> None:
    v51_dir = tmp_path / "v5.1"
    reports_dir = v51_dir / "wave_reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    ex = _make_manifest_strategy("AAPL_EX_1", "AAPL", "stock", "STRICT_DEPLOYABLE", [4.0, 3.0], [3.0, 2.0])
    _write_stub_strategy(tmp_path, "AAPL", "AAPL_EX_1")
    _write_stub_strategy(tmp_path, "AAPL", "AAPL_PC_OV_100")
    _write_stub_strategy(tmp_path, "AAPL", "AAPL_NON_CERT")
    manifest = {
        "schema": "trd_v5_1_multiasset_deployable",
        "fleet_version": "5.1",
        "updated_utc": "2026-12-09T00:00:00Z",
        "account_basis_usd": 10000.0,
        "lot_basis": 0.2,
        "asset_classes": {},
        "summary": {},
        "strategies": [ex],
    }
    (v51_dir / "FLEET_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    rep = {
        "symbol": "AAPL",
        "family": "MA_C1",
        "finalists": [
            {
                "candidate_id": "AAPL_PC_OV_100",
                "symbol": "AAPL",
                "family": "CM_01",
                "tf": 60,
                "holdout_tier": "PORTFOLIO_COMPONENT",
                "holdout_viability": {"comb_ann_return_pct": 5.0, "worst_dd_pct": 2.0, "worst_calmar": 2.5},
                "holdout_15_19": _make_era_stats([4.0, 3.0]),
                "holdout_21_26": _make_era_stats([3.0, 2.0]),
                "holdout_15_19_stress": _make_era_stats([3.5, 2.5]),
                "holdout_21_26_stress": _make_era_stats([2.5, 1.5]),
                "holdout_15_19_tr": ex["holdout_15_19_tr"],
                "holdout_21_26_tr": ex["holdout_21_26_tr"],
                "holdout_15_19_stress_tr": ex["holdout_15_19_stress_tr"],
                "holdout_21_26_stress_tr": ex["holdout_21_26_stress_tr"],
            },
            {
                "candidate_id": "AAPL_NON_CERT",
                "symbol": "AAPL",
                "family": "CM_02",
                "tf": 60,
                "holdout_tier": "REJECTED",
            },
        ],
    }
    (reports_dir / "aapl_w5a_compose_nt_report.json").write_text(json.dumps(rep), encoding="utf-8")

    # With quarantine_rejected=False, files remain on disk and quarantined_to is omitted
    r_noq = b51.sync_manifest_from_wave_reports(
        root_dir=tmp_path, v51_dir=v51_dir, ts_cache={}, quarantine_rejected=False
    )
    assert r_noq["rejected_overlap_count"] == 1
    assert "quarantined_to" not in r_noq["rejected_overlap"][0]
    assert (v51_dir / "strategies" / "AAPL" / "AAPL_PC_OV_100.py").is_file()
    assert (v51_dir / "strategies" / "AAPL" / "AAPL_NON_CERT.py").is_file()

    # Subsequent run with quarantine_rejected=True cleans up both and passes parity
    r_q = b51.sync_manifest_from_wave_reports(
        root_dir=tmp_path, v51_dir=v51_dir, ts_cache={}, quarantine_rejected=True
    )
    assert r_q["rejected_overlap_count"] == 1
    assert r_q["rejected_overlap"][0]["quarantined_to"] == "v5.1/rejected_overlap/AAPL/AAPL_PC_OV_100.py"
    assert r_q["quarantined_leftovers_count"] == 1
    assert r_q["quarantined_leftovers"][0]["strategy_id"] == "AAPL_NON_CERT"
    assert not (v51_dir / "strategies" / "AAPL" / "AAPL_PC_OV_100.py").exists()
    assert not (v51_dir / "strategies" / "AAPL" / "AAPL_NON_CERT.py").exists()
    assert (v51_dir / "rejected_overlap" / "AAPL" / "AAPL_PC_OV_100.py").is_file()
    assert (v51_dir / "rejected_overlap" / "AAPL" / "AAPL_NON_CERT.py").is_file()
    assert (v51_dir / "strategies" / "AAPL" / "AAPL_EX_1.py").is_file()

    updated_mf = json.loads((v51_dir / "FLEET_MANIFEST.json").read_text(encoding="utf-8"))
    assert b51.verify_manifest_disk_and_compile(updated_mf["strategies"], v51_dir, tmp_path)["parity_ok"] is True

    # Simulate re-harvest putting the same overlap-rejected file back while q_path already exists
    reharvested = _write_stub_strategy(tmp_path, "AAPL", "AAPL_PC_OV_100")
    reharvested.write_text("# re-harvested\n" + reharvested.read_text(encoding="utf-8"), encoding="utf-8")
    r_re = b51.sync_manifest_from_wave_reports(
        root_dir=tmp_path, v51_dir=v51_dir, ts_cache={}, quarantine_rejected=True
    )
    assert r_re["rejected_overlap_count"] == 1
    assert not reharvested.exists()
    assert (v51_dir / "rejected_overlap" / "AAPL" / "AAPL_PC_OV_100.py").read_text(encoding="utf-8").startswith("# re-harvested")

