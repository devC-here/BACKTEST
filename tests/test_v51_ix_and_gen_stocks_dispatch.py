from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import ast
import base64
import json
from pathlib import Path
import shutil
import sys
import zlib
from typing import Any, Dict, List

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import scripts.build_v51_deployment_handoff as bdh  # noqa: E402
import scripts.dispatch_v51_ix_and_gen_stocks as dix  # noqa: E402


def _fake_instance_info(iid: int | str) -> Dict[str, Any]:
    users = {
        1: "devchaudharyyyy",
        2: "devchaudharyyy2",
        3: "roboloxo",
        4: "rohankumarrrrr01",
        5: "hritiknautiyal",
        6: "anushkasinghhh01",
    }
    i = int(iid)
    return {"name": f"K{i}", "username": users[i]}


def _extract_payload_files_b64(py_code: str) -> Dict[str, str]:
    tree = ast.parse(py_code)
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            tgt = node.targets[0]
            if isinstance(tgt, ast.Name) and tgt.id == "PAYLOAD_FILES_B64":
                return ast.literal_eval(node.value)
    raise AssertionError("PAYLOAD_FILES_B64 not found in kernel script")


def _assert_zero_dollar_json(path: Path) -> Dict[str, Any]:
    txt = path.read_text(encoding="utf-8")
    assert "$" not in txt, f"Forbidden '$' in {path}"
    obj = json.loads(txt)
    bdh.assert_zero_dollar_tree(obj, path.name)
    return obj


# ---------------------------------------------------------------------------
# 1. Wave 1 (21) & Wave 2 (12) Kernel Plan, Guardrails & Payload Tests
# ---------------------------------------------------------------------------
def test_wave1_21_and_wave2_12_bundles_guardrails_and_k1_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dix, "get_instance_info", _fake_instance_info)

    strat_root = tmp_path / "v5.1" / "strategies"
    for sym in (*dix.INDEX_4_SYMBOLS, *dix.STOCK_4_SYMBOLS):
        sdir = strat_root / sym
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / f"{sym}_EXISTING_S1.py").write_text("class Strategy:\n    pass\n", encoding="utf-8")

    ix_focus_root = tmp_path / "scratch" / "v51_index_focus"
    for st in (1, 3, 4, 6):
        cdir = ix_focus_root / f"stage{st}_components"
        cdir.mkdir(parents=True, exist_ok=True)
        for sym in dix.INDEX_4_SYMBOLS:
            (cdir / f"{sym.lower()}_s{st}_comp_disc_components.json").write_text(
                json.dumps([{"candidate_id": f"{sym}_S{st}_C1"}]), encoding="utf-8"
            )

    w1_comp_dir = tmp_path / "work" / "wave1_components"
    w1_comp_dir.mkdir(parents=True, exist_ok=True)
    for sym in dix.INDEX_4_SYMBOLS:
        (w1_comp_dir / f"{sym.lower()}_ix_wave6_inst_26_32_disc_components.json").write_text(
            json.dumps([{"candidate_id": f"{sym}_W6_C1"}]), encoding="utf-8"
        )
    for sym in dix.STOCK_4_SYMBOLS:
        (w1_comp_dir / f"{sym.lower()}_sg_universal_1_5_disc_components.json").write_text(
            json.dumps([{"candidate_id": f"{sym}_SG_C1"}]), encoding="utf-8"
        )

    w1_targets = dix.build_wave_plan(1, accounts=(2, 3, 4, 5, 6, 1), allow_gpu=True)
    assert len(w1_targets) == 21
    assert sum(1 for t in w1_targets if t["iid"] == 1) <= 1

    w1_bundles = dix.dry_run_wave(
        1,
        w1_targets,
        work_root=tmp_path / "work",
        strategies_dir=strat_root,
        index_focus_root=ix_focus_root,
        wave1_components_dir=w1_comp_dir,
    )
    assert len(w1_bundles) == 21

    w2_targets = dix.build_wave_plan(2, accounts=(2, 3, 4, 5, 6, 1), allow_gpu=True)
    assert len(w2_targets) == 12
    assert sum(1 for t in w2_targets if t["iid"] == 1) <= 1

    w2_bundles = dix.dry_run_wave(
        2,
        w2_targets,
        work_root=tmp_path / "work",
        strategies_dir=strat_root,
        index_focus_root=ix_focus_root,
        wave1_components_dir=w1_comp_dir,
    )
    assert len(w2_bundles) == 12

    # Stress K1 <= 1 even when only K1 and K2 are given with allow_gpu=True
    tight_targets = dix.build_wave_plan(2, accounts=(1, 2), allow_gpu=True)
    assert sum(1 for t in tight_targets if t["iid"] == 1) <= 1

    all_bundles = w1_bundles + w2_bundles
    assert len(all_bundles) == 33
    assert len({b["slug"] for b in all_bundles}) == 33

    for b in all_bundles:
        meta = b["meta"]
        assert meta["is_private"] is True
        assert meta["enable_internet"] is False
        assert meta["enable_tpu"] is False
        slug_tail = meta["id"].split("/", 1)[1]
        assert len(slug_tail) <= 50
        assert "-".join(meta["title"].lower().split()) == slug_tail

        py_path = Path(b["py_file"])
        py_name_l = py_path.name.lower()
        for tok in dix.PROTECTED_TOKENS:
            assert tok not in py_name_l

        code = py_path.read_text(encoding="utf-8")
        assert "rglob(" in code
        assert "/tmp/payload/" in code
        blob = (json.dumps(meta) + "\n" + code).lower()
        for ex in dix.EXCLUDED_SYMBOLS:
            assert ex.lower() not in blob

        payload_map = _extract_payload_files_b64(code)
        for dst, b64_txt in payload_map.items():
            assert dst.startswith("/tmp/payload/")
            for tok in dix.PROTECTED_TOKENS:
                assert tok not in Path(dst).name.lower()
            raw_txt = zlib.decompress(base64.b64decode(b64_txt.encode("ascii"))).decode("utf-8")
            for ex in dix.EXCLUDED_SYMBOLS:
                assert ex.lower() not in raw_txt.lower()

        if b["mode"] == "ix_robust_comp":
            comp_keys = [k for k in payload_map if k.startswith("/tmp/payload/components/")]
            assert len(comp_keys) == 4  # s1, s3, s4, s6
        elif b["mode"] == "ix_robust_comp_v2":
            comp_keys = [k for k in payload_map if k.startswith("/tmp/payload/components/")]
            assert len(comp_keys) == 5  # s1, s3, s4, s6 + wave1
        elif b["mode"] == "sg_universal_2x":
            comp_keys = [k for k in payload_map if k.startswith("/tmp/payload/components/")]
            assert len(comp_keys) == 4  # 4 stock wave1 sg components
            assert "--target-symbols" in code and b["symbol"] in code

    _assert_zero_dollar_json(tmp_path / "work" / "wave1_staging_metadata.json")
    _assert_zero_dollar_json(tmp_path / "work" / "wave2_staging_metadata.json")


def test_dataset_attachments_and_only_filter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dix, "get_instance_info", _fake_instance_info)
    bundles = dix.dry_run_wave(
        1,
        dix.build_wave_plan(1, accounts=(2, 3, 4, 5, 6, 1)),
        work_root=tmp_path / "work",
        strategies_dir=tmp_path / "empty_strats",
        index_focus_root=tmp_path / "empty_ix",
        wave1_components_dir=tmp_path / "empty_w1",
    )

    expected_ix_4 = {f"devchaudharyyy2/trd-10yr-macro-{s.lower()}" for s in dix.INDEX_4_SYMBOLS}
    expected_sg_4 = {f"devchaudharyyy2/trd-10yr-macro-{s.lower()}" for s in dix.STOCK_4_SYMBOLS}

    for b in bundles:
        ds = set(b["meta"]["dataset_sources"])
        assert f"{b['username']}/{dix.CODE_SYNC_SLUG}" in ds
        if b["mode"] == "ix_cross_universal":
            assert expected_ix_4.issubset(ds)
        elif b["asset_scope"] == "index":
            assert ds == {f"devchaudharyyy2/trd-10yr-macro-{b['symbol'].lower()}", f"{b['username']}/{dix.CODE_SYNC_SLUG}"}
        elif b["asset_scope"] == "stock":
            assert expected_sg_4.issubset(ds)

    # Wave 2 sg_universal_2x also attaches all 4 stock macro datasets
    w2_sg = dix.dry_run_wave(
        2,
        dix.build_wave_plan(2, only="sg_universal_2x", accounts=(2, 3, 4, 5, 6, 1)),
        work_root=tmp_path / "work2",
        strategies_dir=tmp_path / "empty_strats",
        index_focus_root=tmp_path / "empty_ix",
        wave1_components_dir=tmp_path / "empty_w1",
    )
    assert len(w2_sg) == 4
    for b in w2_sg:
        assert expected_sg_4.issubset(set(b["meta"]["dataset_sources"]))

    for bad_tok in ("USDJPY", "USATECHIDXUSD", "NSXUSD"):
        with pytest.raises(ValueError):
            dix.build_wave_plan(1, only=bad_tok)


def test_harvest_wave_promotes_non_overlapping_quarantines_overlap_and_saves_audit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dix, "get_instance_info", _fake_instance_info)
    work_root = tmp_path / "work"
    reports_dir = tmp_path / "v5.1" / "wave_reports"
    strategies_dir = tmp_path / "v5.1" / "strategies"
    rejected_dir = tmp_path / "v5.1" / "rejected_overlap"
    mf_path = tmp_path / "v5.1" / "FLEET_MANIFEST.json"
    strategies_dir.mkdir(parents=True, exist_ok=True)

    ts_peer = [1_600_000_000_000 + i * 20_000_000 for i in range(10)]
    ts_orth = [1_700_000_000_000 + i * 20_000_000 for i in range(10)]
    mf_path.write_text(json.dumps({
        "strategies": [{
            "strategy_id": "SPXUSD_EXISTING_PEER",
            "symbol": "SPXUSD",
            "asset_class": "index",
            "tier": "STRICT_DEPLOYABLE",
            "file": "v5.1/strategies/SPXUSD/SPXUSD_EXISTING_PEER.py",
            "holdout_15_19_ts": ts_peer,
            "holdout_21_26_ts": ts_peer,
            "holdout_15_19_tr": [[t, 1.0] for t in ts_peer],
            "holdout_21_26_tr": [[t, 1.0] for t in ts_peer],
        }]
    }), encoding="utf-8")

    manifest_p = work_root / "dispatch_wave1_manifest.json"
    manifest_p.parent.mkdir(parents=True, exist_ok=True)
    manifest_p.write_text(json.dumps({
        "dispatched": [
            {
                "wave": 1,
                "task_id": "ix_wave6_inst_26_32:SPXUSD",
                "iid": 2,
                "asset_scope": "index",
                "symbol": "SPXUSD",
                "target_symbols": ["SPXUSD"],
                "mode": "ix_wave6_inst_26_32",
                "runner_module": dix.INDEX_SPECIALIST_MOD,
                "is_sharded_stock": False,
                "is_audit": False,
                "accel": "cpu",
                "slug": "devchaudharyyy2/trd-v51-ix-wave6-inst-26-32-spxusd",
            },
            {
                "wave": 1,
                "task_id": "sg_audit_existing:ALL",
                "iid": 3,
                "asset_scope": "stock",
                "symbol": "ALL",
                "target_symbols": list(dix.STOCK_4_SYMBOLS),
                "mode": "sg_audit_existing",
                "runner_module": dix.STOCK_GEN_MOD,
                "is_sharded_stock": False,
                "is_audit": True,
                "accel": "cpu",
                "slug": "roboloxo/trd-v51-sg-audit-existing",
            },
        ]
    }), encoding="utf-8")

    class _FakeProc:
        returncode = 0
        stdout = "ok"
        stderr = ""

    def _fake_cli(iid: int, args: List[str], check: bool = False, capture_output: bool = True) -> _FakeProc:
        slug = args[2]
        out_p = Path(args[4])
        out_p.mkdir(parents=True, exist_ok=True)
        if "spxusd" in slug:
            (out_p / "spxusd_ix_wave6_inst_26_32_disc_components.json").write_text(
                json.dumps([{"candidate_id": "SPXUSD_IX_26_C1"}]), encoding="utf-8"
            )
            (out_p / "spxusd_ix_wave6_inst_26_32_report.json").write_text(json.dumps({
                "symbol": "SPXUSD",
                "mode": "ix_wave6_inst_26_32",
                "tested_configs": 200,
                "disc_survivors_count": 10,
                "holdout_finalists_count": 2,
                "certified_count": 2,
                "elapsed_s": 42.0,
                "finalists": [
                    {
                        "candidate_id": "SPXUSD_NEW_ORTH",
                        "symbol": "SPXUSD",
                        "holdout_tier": "STRICT_DEPLOYABLE",
                        "holdout_viability": {"comb_ann_return_pct": 8.0},
                        "holdout_15_19_ts": ts_orth,
                        "holdout_21_26_ts": ts_orth,
                        "code_str": "class Strategy:\n    pass\n",
                    },
                    {
                        "candidate_id": "SPXUSD_NEW_OVERLAP",
                        "symbol": "SPXUSD",
                        "holdout_tier": "PORTFOLIO_COMPONENT",
                        "holdout_viability": {"comb_ann_return_pct": 6.0},
                        "holdout_15_19_ts": ts_peer,
                        "holdout_21_26_ts": ts_peer,
                        "code_str": "class Strategy:\n    pass\n",
                    },
                ],
            }), encoding="utf-8")
        else:
            (out_p / "stock_cross_transfer_audit.json").write_text(json.dumps({
                "strategies_audited": 1,
                "strategies": [{
                    "strategy_id": "AAPL_TEST",
                    "symbol": "AAPL",
                    "cross_stock_generalization_tier": "UNIVERSAL",
                    "tickers_positive_both_eras": 4,
                    "pooled_pf": 1.35,
                }],
            }), encoding="utf-8")
        return _FakeProc()

    monkeypatch.setattr(dix, "run_kaggle_cli", _fake_cli)
    summary = dix.harvest_wave(
        1,
        verify_gate0=False,
        work_root=work_root,
        manifest_path=manifest_p,
        dl_dir=work_root / "harvest",
        reports_dir=reports_dir,
        strategies_dir=strategies_dir,
        rejected_dir=rejected_dir,
        fleet_manifest_path=mf_path,
        wave_components_dirs={1: work_root / "wave1_components", 2: work_root / "wave2_components"},
        ts_cache={},
    )

    assert summary["total_reports"] == 2
    assert summary["total_saved"] == 1
    assert summary["total_rejected_overlap"] == 1
    assert (strategies_dir / "SPXUSD" / "SPXUSD_NEW_ORTH.py").is_file()
    assert not (strategies_dir / "SPXUSD" / "SPXUSD_NEW_OVERLAP.py").is_file()
    assert (rejected_dir / "SPXUSD" / "SPXUSD_NEW_OVERLAP.py").is_file()
    assert (work_root / "wave1_components" / "spxusd_ix_wave6_inst_26_32_disc_components.json").is_file()
    assert (reports_dir / "stock_cross_transfer_audit.json").is_file()
    _assert_zero_dollar_json(reports_dir / "v51_ix_gen_stocks_wave1_summary.json")


# ---------------------------------------------------------------------------
# 2. Deployment Handoff Zero-Dollar & Schema Tests
# ---------------------------------------------------------------------------
def test_build_v51_deployment_handoff_zero_dollars_and_audit_integration(tmp_path: Path) -> None:
    v51_dir = tmp_path / "v5.1"
    (v51_dir / "backtest_results").mkdir(parents=True, exist_ok=True)
    (v51_dir / "wave_reports").mkdir(parents=True, exist_ok=True)

    # 1) Copy pruned live 13-symbol / 52-strategy reports into temp v51_dir and verify 52 / 39 / 13 parity
    shutil.copy2(ROOT_DIR / "v5.1" / "FLEET_MANIFEST.json", v51_dir / "FLEET_MANIFEST.json")
    shutil.copy2(ROOT_DIR / "v5.1" / "PORTFOLIO_10YR_REPORT.json", v51_dir / "PORTFOLIO_10YR_REPORT.json")
    shutil.copy2(
        ROOT_DIR / "v5.1" / "backtest_results" / "V51_CAMPAIGN_MASTER_REPORT.json",
        v51_dir / "backtest_results" / "V51_CAMPAIGN_MASTER_REPORT.json",
    )
    shutil.copy2(
        ROOT_DIR / "v5.1" / "backtest_results" / "V51_INDICES_SLICE_SUMMARY.json",
        v51_dir / "backtest_results" / "V51_INDICES_SLICE_SUMMARY.json",
    )
    shutil.copy2(
        ROOT_DIR / "v5.1" / "backtest_results" / "V51_LOT_AND_PROP_ANALYSIS.json",
        v51_dir / "backtest_results" / "V51_LOT_AND_PROP_ANALYSIS.json",
    )

    port_rep = json.loads((v51_dir / "PORTFOLIO_10YR_REPORT.json").read_text(encoding="utf-8"))
    nonov_ids = port_rep["v51_non_overlapping_fleet"]["strategy_ids"]
    mf_obj = json.loads((v51_dir / "FLEET_MANIFEST.json").read_text(encoding="utf-8"))

    res = bdh.build_v51_deployment_handoff(root_dir=tmp_path, v51_dir=v51_dir)
    all_mf_ids = [s["strategy_id"] for s in mf_obj["strategies"]]
    nonov_id_set = set(nonov_ids)
    optional_ids_expected = {sid for sid in all_mf_ids if sid not in nonov_id_set}

    assert res["deployed_strategy_count"] == len(all_mf_ids) == 52
    assert res["default_enabled_strategy_count"] == len(nonov_ids) == 39
    assert res["optional_overlapping_strategy_count"] == len(optional_ids_expected) == 13
    assert res["has_indices_slice"] is True
    assert res["has_stock_cross_transfer_audit"] is False

    cfg = _assert_zero_dollar_json(v51_dir / "deployed_config.json")
    assert cfg["champions_count"] == len(all_mf_ids) == 52
    assert cfg["default_enabled_champions_count"] == len(nonov_ids) == 39
    assert cfg["optional_overlapping_champions_count"] == 13
    assert cfg["lot_divisor"] == 3.0
    assert cfg["risk_model"]["lot_divisor"] == 3.0
    assert cfg["concurrency_cap"] == 24
    assert cfg["per_symbol_cap"] == 2
    assert cfg["per_asset_class_caps"] == {"forex": 20, "stock": 6, "index": 4, "metal": 3}
    assert cfg["asset_class_strategy_counts"] == {"forex": 38, "metal": 3, "index": 11, "stock": 0}
    assert cfg["default_enabled_asset_class_counts"] == {"forex": 25, "metal": 3, "index": 11, "stock": 0}
    assert set(cfg["excluded_symbols_lockout"]) == {"USDJPY", "USATECHIDXUSD", "NSXUSD"}
    for ex in ("USDJPY", "USATECHIDXUSD", "NSXUSD"):
        assert ex not in cfg["symbols"]
    dc = cfg["dashboard_controls"]
    assert dc["allow_per_strategy_toggle"] is True
    assert dc["allow_overlap_mode_switch"] is True
    assert dc["active_roster_mode"] == "non_overlapping_default"
    assert dc["roster_modes"]["non_overlapping_default"]["active_count"] == 39
    assert dc["roster_modes"]["all_certified"]["active_count"] == 52
    assert isinstance(dc["strategy_enabled_overrides"], list)
    assert cfg["risk_model"]["correlation_guardrails"]["enabled"] is True
    assert cfg["risk_model"]["correlation_guardrails"]["max_net_currency_slots"] == 4
    assert "v51_all_shield24_ccy4" in cfg["verified_profiles"]
    assert cfg["verified_profiles"]["v51_shield8"]["correlation_guardrails"]["enabled"] is False

    dep_mf = _assert_zero_dollar_json(v51_dir / "DEPLOYED_FLEET_MANIFEST.json")
    assert dep_mf["selection_policy"] == "dashboard_discretion"
    assert dep_mf["deployed_strategy_count"] == len(all_mf_ids) == 52
    assert dep_mf["default_enabled_strategy_count"] == len(nonov_ids) == 39
    assert dep_mf["optional_overlapping_strategy_count"] == 13
    assert [s["strategy_id"] for s in dep_mf["strategies"] if s["enabled_by_default"]] == nonov_ids
    optional_entries = [s for s in dep_mf["strategies"] if not s["enabled_by_default"]]
    assert {s["strategy_id"] for s in optional_entries} == optional_ids_expected
    for s in dep_mf["strategies"]:
        assert s["file"].startswith("v5.1/strategies/")
        assert s["symbol"] not in ("USDJPY", "USATECHIDXUSD", "NSXUSD")
        hm = s["holdout_metrics"]
        assert "comb_holdout_r_1x" in hm and "min_pf" in hm and "worst_calmar" in hm
    for s in optional_entries:
        assert s["enabled"] is False
        assert s["is_non_overlapping_core"] is False
        assert s["overlap_status"] == "OVERLAPPING_OPTIONAL"
        assert s["overlaps_with_primary_id"] in nonov_id_set
        assert s["max_overlap_pct_with_primary"] >= 35.0

    md_txt = (v51_dir / "V5_1_DEPLOYMENT_HANDOFF.md").read_text(encoding="utf-8")
    assert "$" not in md_txt
    assert "v51_nonov_shield24_ccy4" in md_txt
    assert "v51_nonov_shield20" in md_txt
    assert "v51_all_shield20" in md_txt
    assert "v51_nonov_shield24_stress13x" in md_txt
    assert "indices_only_nonov_shield8_1x" in md_txt
    assert "Dashboard-Toggleable Optional Overlapping Strategies" in md_txt

    # 2) Optional stock_cross_transfer_audit.json parsing regression check in isolated temp dir
    v51_stock_dir = tmp_path / "with_stock_audit" / "v5.1"
    shutil.copytree(v51_dir, v51_stock_dir)
    aapl_sid = "AAPL_SYNTH_AUDIT_TEST"
    nvda_sid = "NVDA_SYNTH_AUDIT_TEST"
    base_entry = dict(mf_obj["strategies"][0])
    mf_obj_2 = json.loads((v51_stock_dir / "FLEET_MANIFEST.json").read_text(encoding="utf-8"))
    for sid, sym in ((aapl_sid, "AAPL"), (nvda_sid, "NVDA")):
        e = dict(base_entry)
        e["strategy_id"] = sid
        e["symbol"] = sym
        e["asset_class"] = "stock"
        e["file"] = f"v5.1/strategies/{sym}/{sid}.py"
        mf_obj_2["strategies"].append(e)
    (v51_stock_dir / "FLEET_MANIFEST.json").write_text(json.dumps(mf_obj_2), encoding="utf-8")
    pr_2 = json.loads((v51_stock_dir / "PORTFOLIO_10YR_REPORT.json").read_text(encoding="utf-8"))
    pr_2["v51_non_overlapping_fleet"]["strategy_ids"] = list(nonov_ids) + [aapl_sid, nvda_sid]
    (v51_stock_dir / "PORTFOLIO_10YR_REPORT.json").write_text(json.dumps(pr_2), encoding="utf-8")
    (v51_stock_dir / "wave_reports" / "stock_cross_transfer_audit.json").write_text(json.dumps({
        "mode": "sg_audit_existing",
        "total_strategies": 2,
        "classification_counts": {"UNIVERSAL": 1, "PARTIAL_TRANSFER": 0, "TICKER_SPECIFIC": 1},
        "strategies": [
            {
                "strategy_id": aapl_sid,
                "home_symbol": "AAPL",
                "classification": "UNIVERSAL",
                "generalization_tier": "UNIVERSAL",
                "cross_stock_pass_count": 4,
                "per_ticker": {
                    "AAPL": {"disc_combined_pf": 1.42, "positive_both_eras": True},
                    "MSFT": {"disc_combined_pf": 1.34, "positive_both_eras": True},
                },
            },
            {
                "strategy_id": nvda_sid,
                "symbol": "NVDA",
                "cross_stock_generalization_tier": "TICKER_SPECIFIC",
                "tickers_positive_both_eras": 1,
                "pooled_pf": 1.09,
            },
        ],
    }), encoding="utf-8")

    res_st = bdh.build_v51_deployment_handoff(root_dir=tmp_path / "with_stock_audit", v51_dir=v51_stock_dir)
    assert res_st["has_stock_cross_transfer_audit"] is True
    dep_mf_st = _assert_zero_dollar_json(v51_stock_dir / "DEPLOYED_FLEET_MANIFEST.json")
    by_sid_dep = {s["strategy_id"]: s for s in dep_mf_st["strategies"]}
    assert by_sid_dep[aapl_sid]["cross_stock_generalization_tier"] == "UNIVERSAL"
    assert by_sid_dep[nvda_sid]["cross_stock_generalization_tier"] == "TICKER_SPECIFIC"
    md_st_txt = (v51_stock_dir / "V5_1_DEPLOYMENT_HANDOFF.md").read_text(encoding="utf-8")
    assert "$" not in md_st_txt
    assert "Stock Cross-Transfer Generalization Scorecard" in md_st_txt
    assert "UNIVERSAL" in md_st_txt
