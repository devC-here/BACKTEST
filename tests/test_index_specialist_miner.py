from __future__ import annotations

import ast
import base64
import json
import py_compile
import subprocess
import zlib
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

import scripts.dispatch_v51_index_focus as dix
import ta_edge_sop.four_frontiers.dukascopy_macro_miner as dmm
import ta_edge_sop.four_frontiers.index_specialist_miner as ism
from ta_edge_sop.four_frontiers.plan3_multiasset_miner import (
    _build_multiasset_segment_context,
    verify_rendered_multiasset_strategy,
)
from ta_edge_sop.ta_core import grade_dual_era_viability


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


def _extract_payload_files(code: str) -> Dict[str, bytes]:
    tree = ast.parse(code)
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id == "PAYLOAD_FILES_B64":
                raw_map = ast.literal_eval(node.value)
                return {
                    k: zlib.decompress(base64.b64decode(v.encode("ascii")))
                    for k, v in raw_map.items()
                }
    raise AssertionError("PAYLOAD_FILES_B64 not found in kernel script")


def _extract_cmd_list(code: str) -> List[str]:
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "main":
            for stmt in node.body:
                if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                    target = stmt.targets[0]
                    if isinstance(target, ast.Name) and target.id == "cmd" and isinstance(stmt.value, ast.List):
                        return [str(elt.value) for elt in stmt.value.elts if isinstance(elt, ast.Constant)]
    raise AssertionError("cmd list not found in main()")


def _assert_zero_dollar_and_usd_keys(obj: Any, raw_text: str) -> None:
    assert "$" not in raw_text
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            assert "$" not in kl and "usd" not in kl and "dollar" not in kl, f"Forbidden key {k!r}"
            _assert_zero_dollar_and_usd_keys(v, raw_text)
    elif isinstance(obj, list):
        for item in obj:
            _assert_zero_dollar_and_usd_keys(item, raw_text)


# ==============================================================================
# Part A — Index Focus Kaggle Dispatcher (`scripts/dispatch_v51_index_focus.py`)
# ==============================================================================
def test_dispatch_symbol_exclusions_and_slot_allocation() -> None:
    assert dix.INDEX_4_SYMBOLS == ("SPXUSD", "UKXGBP", "FRXEUR", "HKXHKD")
    assert set(dix.EXCLUDED_SYMBOLS) == {"USDJPY", "USATECHIDXUSD", "NSXUSD"}

    for bad in ("USDJPY", "USATECHIDXUSD", "NSXUSD", "EURUSD", "AAPL"):
        with pytest.raises(ValueError):
            dix.parse_symbols(bad)

    s1_gpu = dix.build_index_wave_plan(1, accounts=(2, 6, 1), allow_gpu=True)
    assert len(s1_gpu) == 12
    assert {t["symbol"] for t in s1_gpu} == set(dix.INDEX_4_SYMBOLS)
    assert {t["mode"] for t in s1_gpu} == set(dix.STAGE1_MODES)
    assert {t["iid"] for t in s1_gpu} <= {1, 2, 6}
    assert sum(1 for t in s1_gpu if t["accel"] == "cpu") == 11
    assert sum(1 for t in s1_gpu if t["accel"] == "gpu") == 1
    assert sum(1 for t in s1_gpu if t["iid"] == 1) <= 1
    assert all(t["iid"] in (2, 6) for t in s1_gpu if t["accel"] == "gpu")

    s1_cpu = dix.build_index_wave_plan(1, accounts=(2, 6, 1), allow_gpu=False)
    assert len(s1_cpu) == 12
    assert all(t["accel"] == "cpu" for t in s1_cpu)
    assert {t["iid"] for t in s1_cpu} <= {1, 2, 6}

    s2 = dix.build_index_wave_plan(2, accounts=(2, 6, 1), allow_gpu=True)
    assert len(s2) == 4
    assert all(t["mode"] == "ix_super_comp" and t["accel"] == "cpu" for t in s2)
    assert {t["iid"] for t in s2} <= {1, 2, 6}


def test_dispatch_stage1_and_stage2_dry_run_bundles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dix, "get_instance_info", _fake_instance_info)
    work_root = tmp_path / "scratch_ix"
    strat_dir = tmp_path / "strategies"
    s1_comp_dir = work_root / "stage1_components"
    rep_dir = tmp_path / "wave_reports"
    s1_comp_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)
    (strat_dir / "UKXGBP").mkdir(parents=True, exist_ok=True)
    (strat_dir / "UKXGBP" / "UKXGBP_EXISTING.py").write_text("class Strategy:\n    pass\n", encoding="utf-8")

    # Seed harvested Stage 1 component JSONs for Stage 2 packaging
    for sym in dix.INDEX_4_SYMBOLS:
        comp_payload = [{"candidate_id": f"{sym}_IX_01_M60_0001", "family": "IX_01", "tf": 60, "disc_ts": [1000, 2000]}]
        (s1_comp_dir / f"{sym.lower()}_ix_pit_trend_disc_components.json").write_text(
            json.dumps(comp_payload),
            encoding="utf-8",
        )

    s1_targets = dix.build_index_wave_plan(1, accounts=(2, 6, 1), allow_gpu=True)
    s1_bundles = dix.dry_run_wave(
        1,
        s1_targets,
        workers=4,
        max_overlap=0.35,
        work_root=work_root,
        strategies_dir=strat_dir,
        stage1_components_dir=s1_comp_dir,
        wave_reports_dir=rep_dir,
    )
    assert len(s1_bundles) == 12

    s2_targets = dix.build_index_wave_plan(2, accounts=(2, 6, 1), allow_gpu=True)
    s2_bundles = dix.dry_run_wave(
        2,
        s2_targets,
        workers=4,
        max_overlap=0.35,
        work_root=work_root,
        strategies_dir=strat_dir,
        stage1_components_dir=s1_comp_dir,
        wave_reports_dir=rep_dir,
    )
    assert len(s2_bundles) == 4

    for b in s1_bundles + s2_bundles:
        meta = b["meta"]
        py_path = Path(b["py_file"])
        code = py_path.read_text(encoding="utf-8")
        ast.parse(code)
        py_compile.compile(str(py_path), doraise=True)
        assert meta["is_private"] is True
        assert meta["enable_internet"] is False
        assert meta["enable_tpu"] is False
        assert f"devchaudharyyy2/trd-10yr-macro-{b['symbol'].lower()}" in meta["dataset_sources"]
        assert f"{b['username']}/trd-10yr-code-sync" in meta["dataset_sources"]
        blob = (json.dumps(meta) + "\n" + code).lower()
        for ex in ("usdjpy", "usatechidxusd", "nsxusd"):
            assert ex not in blob

        cmd = _extract_cmd_list(code)
        assert "ta_edge_sop.four_frontiers.index_specialist_miner" in cmd
        assert cmd[cmd.index("--symbol") + 1] == b["symbol"]
        assert cmd[cmd.index("--mode") + 1] == b["mode"]
        assert cmd[cmd.index("--workers") + 1] == "4"
        assert cmd[cmd.index("--max-overlap") + 1] == "0.3500"

        payloads = _extract_payload_files(code)
        if b["symbol"] == "UKXGBP":
            assert "/tmp/existing_strategies/UKXGBP/UKXGBP_EXISTING.py" in payloads
        if b["stage"] == 2:
            assert "--comp-dirs" in cmd
            exp_comp = f"/tmp/stage1_components/{b['symbol'].lower()}_ix_pit_trend_disc_components.json"
            assert exp_comp in payloads
            assert len(json.loads(payloads[exp_comp].decode("utf-8"))) == 1

    for st_num in (1, 2):
        meta_p = work_root / f"stage{st_num}_staging_metadata.json"
        assert meta_p.is_file()
        raw_txt = meta_p.read_text(encoding="utf-8")
        _assert_zero_dollar_and_usd_keys(json.loads(raw_txt), raw_txt)


def test_dispatch_stages_3_to_7_plans_multistage_pooling_and_harvest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dix, "get_instance_info", _fake_instance_info)
    assert dix.VALID_STAGES == (1, 2, 3, 4, 5, 6, 7)
    assert dix.STAGE3_MODES == ("ix_htf_proven_asym", "ix_htf_struct_asym", "ix_swing_cal_11_15")
    assert dix.STAGE4_MODES == ("ix_regime_16_20", "ix_m180_ix01_10", "ix_super_comp")
    assert dix.STAGE5_MODES == ("ix_super_comp",)
    assert dix.STAGE6_MODES == ("ix_htf_quant_21_25",)
    assert dix.STAGE7_MODES == ("ix_super_comp",)
    assert dix.STAGE_SUPER_COMP_SOURCES[7] == (1, 3, 4, 6)
    for st in (1, 2, 3, 4, 5, 6, 7):
        assert dix.parse_stage(st) == st
        assert dix.STAGE_COMPONENTS_DIRS[st].name == f"stage{st}_components"
    with pytest.raises(ValueError):
        dix.parse_stage(8)

    work_root = tmp_path / "scratch_ix"
    strat_dir = tmp_path / "strategies"
    rep_dir = tmp_path / "wave_reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    comp_dirs = {st: work_root / f"stage{st}_components" for st in (1, 2, 3, 4, 5, 6, 7)}
    for d in comp_dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    for sym in dix.INDEX_4_SYMBOLS:
        sym_l = sym.lower()
        (comp_dirs[1] / f"{sym_l}_ix_pit_trend_disc_components.json").write_text(
            json.dumps([{"candidate_id": f"{sym}_S1", "family": "IX_01", "tf": 30, "disc_ts": [1000]}]),
            encoding="utf-8",
        )
        (comp_dirs[3] / f"{sym_l}_ix_swing_cal_11_15_disc_components.json").write_text(
            json.dumps([{"candidate_id": f"{sym}_S3", "family": "IX_11", "tf": 60, "disc_ts": [2000]}]),
            encoding="utf-8",
        )
        (comp_dirs[4] / f"{sym_l}_ix_regime_16_20_disc_components.json").write_text(
            json.dumps([{"candidate_id": f"{sym}_S4", "family": "IX_16", "tf": 60, "disc_ts": [3000]}]),
            encoding="utf-8",
        )
        (comp_dirs[6] / f"{sym_l}_ix_htf_quant_21_25_disc_components.json").write_text(
            json.dumps([{"candidate_id": f"{sym}_S6", "family": "IX_21", "tf": 180, "disc_ts": [3500]}]),
            encoding="utf-8",
        )
        # ix_super_comp intermediate components from stage 4 must NOT be re-packaged as Stage 1..6 components
        (comp_dirs[4] / f"{sym_l}_ix_super_comp_disc_components.json").write_text(
            json.dumps([{"candidate_id": f"{sym}_S4_COMP_IGNORE", "family": "IX_COMP_TR", "tf": 15, "disc_ts": [4000]}]),
            encoding="utf-8",
        )

    # 1. Stage 3 & 4 (12 kernels), Stage 5, 6, & 7 (4 kernels) wave plans + K1 <= 1 guard
    s3_plan = dix.build_index_wave_plan(3, accounts=(2, 6, 1), allow_gpu=True)
    s4_plan = dix.build_index_wave_plan(4, accounts=(2, 6, 1), allow_gpu=True)
    s5_plan = dix.build_index_wave_plan(5, accounts=(2, 6, 1), allow_gpu=True)
    s6_plan = dix.build_index_wave_plan(6, accounts=(2, 6, 1), allow_gpu=True)
    s7_plan = dix.build_index_wave_plan(7, accounts=(2, 6, 1), allow_gpu=True)
    for plan, exp_modes in ((s3_plan, dix.STAGE3_MODES), (s4_plan, dix.STAGE4_MODES)):
        assert len(plan) == 12
        assert {t["mode"] for t in plan} == set(exp_modes)
        assert sum(1 for t in plan if t["accel"] == "cpu") == 11
        assert sum(1 for t in plan if t["accel"] == "gpu") == 1
        assert sum(1 for t in plan if t["iid"] == 1) <= 1
        assert all(t["iid"] in (2, 6) for t in plan if t["accel"] == "gpu")
    for plan, exp_mode in ((s5_plan, "ix_super_comp"), (s6_plan, "ix_htf_quant_21_25"), (s7_plan, "ix_super_comp")):
        assert len(plan) == 4
        assert all(t["mode"] == exp_mode and t["accel"] == "cpu" for t in plan)
        assert sum(1 for t in plan if t["iid"] == 1) <= 1

    # 2. Dry-run Stage 3..7 & verify multi-stage component pooling
    s3_bundles = dix.dry_run_wave(3, s3_plan, work_root=work_root, strategies_dir=strat_dir, wave_reports_dir=rep_dir)
    s4_bundles = dix.dry_run_wave(4, s4_plan, work_root=work_root, strategies_dir=strat_dir, wave_reports_dir=rep_dir)
    s5_bundles = dix.dry_run_wave(5, s5_plan, work_root=work_root, strategies_dir=strat_dir, wave_reports_dir=rep_dir)
    s6_bundles = dix.dry_run_wave(6, s6_plan, work_root=work_root, strategies_dir=strat_dir, wave_reports_dir=rep_dir)
    s7_bundles = dix.dry_run_wave(7, s7_plan, work_root=work_root, strategies_dir=strat_dir, wave_reports_dir=rep_dir)
    assert len(s3_bundles) == 12
    assert len(s4_bundles) == 12
    assert len(s5_bundles) == 4
    assert len(s6_bundles) == 4
    assert len(s7_bundles) == 4

    for b in s3_bundles + s4_bundles + s5_bundles + s6_bundles + s7_bundles:
        meta = b["meta"]
        code = Path(b["py_file"]).read_text(encoding="utf-8")
        assert meta["is_private"] is True
        assert meta["enable_internet"] is False
        assert meta["enable_tpu"] is False
        blob = (json.dumps(meta) + "\n" + code).lower()
        for ex in ("usdjpy", "usatechidxusd", "nsxusd"):
            assert ex not in blob
        cmd = _extract_cmd_list(code)
        payloads = _extract_payload_files(code)
        sym_l = b["symbol"].lower()
        if b["stage"] == 4 and b["mode"] == "ix_super_comp":
            assert "--comp-dirs" in cmd
            assert f"/tmp/stage1_components/{sym_l}_ix_pit_trend_disc_components.json" in payloads
            assert f"/tmp/stage1_components/{sym_l}_ix_swing_cal_11_15_disc_components.json" in payloads
            assert f"/tmp/stage1_components/{sym_l}_ix_regime_16_20_disc_components.json" not in payloads
        elif b["stage"] == 5:
            assert "--comp-dirs" in cmd
            assert f"/tmp/stage1_components/{sym_l}_ix_pit_trend_disc_components.json" in payloads
            assert f"/tmp/stage1_components/{sym_l}_ix_swing_cal_11_15_disc_components.json" in payloads
            assert f"/tmp/stage1_components/{sym_l}_ix_regime_16_20_disc_components.json" in payloads
            assert f"/tmp/stage1_components/{sym_l}_ix_htf_quant_21_25_disc_components.json" not in payloads
            assert f"/tmp/stage1_components/{sym_l}_ix_super_comp_disc_components.json" not in payloads
        elif b["stage"] == 7:
            assert "--comp-dirs" in cmd
            assert f"/tmp/stage1_components/{sym_l}_ix_pit_trend_disc_components.json" in payloads
            assert f"/tmp/stage1_components/{sym_l}_ix_swing_cal_11_15_disc_components.json" in payloads
            assert f"/tmp/stage1_components/{sym_l}_ix_regime_16_20_disc_components.json" in payloads
            assert f"/tmp/stage1_components/{sym_l}_ix_htf_quant_21_25_disc_components.json" in payloads
            assert f"/tmp/stage1_components/{sym_l}_ix_super_comp_disc_components.json" not in payloads

    for st in (3, 4, 5, 6, 7):
        meta_p = work_root / f"stage{st}_staging_metadata.json"
        assert meta_p.is_file()
        raw_txt = meta_p.read_text(encoding="utf-8")
        _assert_zero_dollar_and_usd_keys(json.loads(raw_txt), raw_txt)

    # 3. Stage 4, 5, 6, 7 harvest write stage-isolated summaries, component dirs, and non-clobbering reports
    for st, modes_list in (
        (4, ("ix_regime_16_20", "ix_super_comp")),
        (5, ("ix_super_comp",)),
        (6, ("ix_htf_quant_21_25",)),
        (7, ("ix_super_comp",)),
    ):
        mf_p = work_root / f"dispatch_stage{st}_manifest.json"
        mf_p.write_text(
            json.dumps({
                "dispatched": [
                    {"iid": 2, "symbol": "SPXUSD", "mode": m, "accel": "cpu", "slug": f"devchaudharyyy2/trd-v51-ix-s{st}-{m.replace('_', '-')}-spxusd"}
                    for m in modes_list
                ]
            }),
            encoding="utf-8",
        )

        def _fake_harvest_cli(iid: int, args: List[str], check: bool = False, capture_output: bool = True) -> subprocess.CompletedProcess:
            out_dir = Path(args[args.index("-p") + 1])
            out_dir.mkdir(parents=True, exist_ok=True)
            slug = args[2]
            if "super-comp" in slug:
                mode = "ix_super_comp"
            elif "htf-quant-21-25" in slug:
                mode = "ix_htf_quant_21_25"
            else:
                mode = "ix_regime_16_20"
            rep = {
                "symbol": "SPXUSD",
                "mode": mode,
                "tested_configs": 25,
                "disc_survivors_count": 2,
                "holdout_finalists_count": 1,
                "certified_count": 0,
                "elapsed_s": 5.0,
                "finalists": [],
            }
            (out_dir / f"spxusd_{mode}_report.json").write_text(json.dumps(rep), encoding="utf-8")
            (out_dir / f"spxusd_{mode}_disc_components.json").write_text(
                json.dumps([{"candidate_id": f"SPX_S{st}_{mode}", "family": "IX_21", "tf": 180, "disc_ts": [5000]}]),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(args, 0, stdout="Downloaded", stderr="")

        monkeypatch.setattr(dix, "run_kaggle_cli", _fake_harvest_cli)
        summ = dix.harvest_wave(
            st,
            work_root=work_root,
            manifest_path=mf_p,
            dl_dir=work_root / "harvest",
            reports_dir=rep_dir,
            strategies_dir=strat_dir,
            rejected_dir=tmp_path / "v5.1" / "rejected_overlap",
            fleet_manifest_path=tmp_path / "v5.1" / "FLEET_MANIFEST.json",
            ts_cache={},
        )
        assert summ["stage"] == st
        sum_p = rep_dir / f"v51_ix_stage{st}_summary.json"
        assert sum_p.is_file()
        _assert_zero_dollar_and_usd_keys(json.loads(sum_p.read_text(encoding="utf-8")), sum_p.read_text(encoding="utf-8"))

    assert (rep_dir / "spxusd_ix_regime_16_20_report.json").is_file()
    assert (rep_dir / "spxusd_s4_ix_super_comp_report.json").is_file()
    assert (rep_dir / "spxusd_s5_ix_super_comp_report.json").is_file()
    assert (rep_dir / "spxusd_ix_htf_quant_21_25_report.json").is_file()
    assert (rep_dir / "spxusd_s7_ix_super_comp_report.json").is_file()
    assert (comp_dirs[4] / "spxusd_ix_regime_16_20_disc_components.json").is_file()
    assert (comp_dirs[5] / "spxusd_ix_super_comp_disc_components.json").is_file()
    assert (comp_dirs[6] / "spxusd_ix_htf_quant_21_25_disc_components.json").is_file()
    assert (comp_dirs[7] / "spxusd_ix_super_comp_disc_components.json").is_file()


def test_dispatch_push_sync_and_gpu_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dix, "get_instance_info", _fake_instance_info)
    sync_calls: List[List[int]] = []
    monkeypatch.setattr(dix, "sync_all_accounts", lambda insts: sync_calls.append(list(insts)) or 0)

    def _fake_cli(iid: int, args: List[str], check: bool = False, capture_output: bool = True) -> subprocess.CompletedProcess:
        kdir = Path(args[args.index("-p") + 1])
        meta = json.loads((kdir / "kernel-metadata.json").read_text(encoding="utf-8"))
        if meta.get("enable_gpu"):
            return subprocess.CompletedProcess(args, 1, stdout="", stderr="Kernel push error: GPU quota exceeded")
        return subprocess.CompletedProcess(args, 0, stdout="Kernel version 1 successfully pushed", stderr="")

    monkeypatch.setattr(dix, "run_kaggle_cli", _fake_cli)
    targets = dix.build_index_wave_plan(1, accounts=(2, 6, 1), allow_gpu=True)
    manifest_p = tmp_path / "dispatch_stage1_manifest.json"

    dispatched = dix.push_wave(
        1,
        targets,
        skip_sync=False,
        work_root=tmp_path,
        manifest_path=manifest_p,
        strategies_dir=tmp_path / "strats",
    )
    assert sync_calls == [[1, 2, 6]]
    assert len(dispatched) == 12
    assert all(d["ok"] is True for d in dispatched)
    assert all(d["accel"] == "cpu" for d in dispatched)
    raw_mf = manifest_p.read_text(encoding="utf-8")
    _assert_zero_dollar_and_usd_keys(json.loads(raw_mf), raw_mf)

    # skip_sync=True skips sync_all_accounts
    dix.push_wave(
        1,
        targets[:2],
        skip_sync=True,
        work_root=tmp_path,
        manifest_path=tmp_path / "m2.json",
        strategies_dir=tmp_path / "strats",
    )
    assert len(sync_calls) == 1


def test_dispatch_harvest_overlap_syntax_components_and_zero_dollar(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work_root = tmp_path / "scratch_ix"
    dl_dir = work_root / "harvest"
    s1_comp_dir = work_root / "stage1_components"
    s2_comp_dir = work_root / "stage2_components"
    reports_dir = tmp_path / "v5.1" / "wave_reports"
    strategies_dir = tmp_path / "v5.1" / "strategies"
    rejected_dir = tmp_path / "v5.1" / "rejected_overlap"
    fleet_mf_path = tmp_path / "v5.1" / "FLEET_MANIFEST.json"
    fleet_mf_path.parent.mkdir(parents=True, exist_ok=True)

    # Seed existing SPXUSD manifest peer so overlap check runs against it
    ex_ts15 = [[1_470_000_000_000 + i * 3600_000, 1.5] for i in range(4)]
    ex_ts21 = [[1_660_000_000_000 + i * 3600_000, 1.5] for i in range(4)]
    fleet_mf_path.write_text(
        json.dumps({
            "strategies": [{
                "strategy_id": "SPXUSD_EXISTING_1",
                "symbol": "SPXUSD",
                "asset_class": "index",
                "tier": "STRICT_DEPLOYABLE",
                "holdout_15_19_tr": ex_ts15,
                "holdout_21_26_tr": ex_ts21,
            }]
        }),
        encoding="utf-8",
    )

    manifest_p = work_root / "dispatch_stage1_manifest.json"
    manifest_p.parent.mkdir(parents=True, exist_ok=True)
    manifest_p.write_text(
        json.dumps({
            "dispatched": [
                {"iid": 2, "symbol": "SPXUSD", "mode": "ix_pit_trend", "accel": "cpu", "slug": "devchaudharyyy2/trd-v51-ix-s1-ix-pit-trend-spxusd"},
            ]
        }),
        encoding="utf-8",
    )

    valid_code = "class Strategy:\n    def generate_signals(self, ticks):\n        return None\n"
    broken_code = "def broken(:\n    pass\n"
    ortho_tr15 = [[1_490_000_000_000 + i * 3600_000, 2.0] for i in range(4)]
    ortho_tr21 = [[1_680_000_000_000 + i * 3600_000, 2.0] for i in range(4)]
    ov50_tr15 = [ex_ts15[0], ex_ts15[1], [ex_ts15[3][0] + 100_000_000, 1.0], [ex_ts15[3][0] + 200_000_000, 1.0]]
    ov50_tr21 = [ex_ts21[0], ex_ts21[1], [ex_ts21[3][0] + 100_000_000, 1.0], [ex_ts21[3][0] + 200_000_000, 1.0]]

    def _fake_cli(iid: int, args: List[str], check: bool = False, capture_output: bool = True) -> subprocess.CompletedProcess:
        out_dir = Path(args[args.index("-p") + 1])
        out_dir.mkdir(parents=True, exist_ok=True)
        rep = {
            "symbol": "SPXUSD",
            "mode": "ix_pit_trend",
            "tested_configs": 120,
            "disc_survivors_count": 6,
            "holdout_finalists_count": 4,
            "certified_count": 3,
            "elapsed_s": 42.0,
            "finalists": [
                {
                    "candidate_id": "SPXUSD_IX_01_OK",
                    "holdout_tier": "STRICT_DEPLOYABLE",
                    "holdout_viability": {"comb_ann_return_pct": 6.0},
                    "holdout_15_19_tr": ortho_tr15,
                    "holdout_21_26_tr": ortho_tr21,
                    "code_str": valid_code,
                },
                {
                    "candidate_id": "SPXUSD_IX_02_OV",
                    "holdout_tier": "PORTFOLIO_COMPONENT",
                    "holdout_viability": {"comb_ann_return_pct": 4.0},
                    "holdout_15_19_tr": ov50_tr15,
                    "holdout_21_26_tr": ov50_tr21,
                    "code_str": valid_code,
                },
                {
                    "candidate_id": "SPXUSD_IX_03_SYN",
                    "holdout_tier": "PORTFOLIO_COMPONENT",
                    "holdout_viability": {"comb_ann_return_pct": 3.0},
                    "holdout_15_19_tr": ortho_tr15,
                    "holdout_21_26_tr": ortho_tr21,
                    "code_str": broken_code,
                },
                {
                    "candidate_id": "SPXUSD_IX_04_REJ",
                    "holdout_tier": "REJECTED",
                    "code_str": valid_code,
                },
            ],
        }
        (out_dir / "spxusd_ix_pit_trend_report.json").write_text(json.dumps(rep), encoding="utf-8")
        (out_dir / "spxusd_ix_pit_trend_disc_components.json").write_text(
            json.dumps([{"candidate_id": "SPXUSD_IX_01_OK", "family": "IX_01", "tf": 60, "disc_ts": [1000, 2000]}]),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(args, 0, stdout="Downloaded", stderr="")

    monkeypatch.setattr(dix, "run_kaggle_cli", _fake_cli)
    summary = dix.harvest_wave(
        1,
        max_overlap=0.35,
        work_root=work_root,
        manifest_path=manifest_p,
        dl_dir=dl_dir,
        reports_dir=reports_dir,
        strategies_dir=strategies_dir,
        rejected_dir=rejected_dir,
        fleet_manifest_path=fleet_mf_path,
        stage1_components_dir=s1_comp_dir,
        stage2_components_dir=s2_comp_dir,
        ts_cache={},
    )
    assert summary["total_reports"] == 1
    assert summary["total_saved"] == 1
    assert summary["total_rejected_overlap"] == 1
    assert summary["total_rejected_syntax"] == 1
    assert (reports_dir / "spxusd_ix_pit_trend_report.json").is_file()
    assert (s1_comp_dir / "spxusd_ix_pit_trend_disc_components.json").is_file()
    assert (strategies_dir / "SPXUSD" / "SPXUSD_IX_01_OK.py").is_file()
    assert not (strategies_dir / "SPXUSD" / "SPXUSD_IX_02_OV.py").exists()
    assert (rejected_dir / "SPXUSD" / "SPXUSD_IX_02_OV.py").is_file()
    assert not (strategies_dir / "SPXUSD" / "SPXUSD_IX_03_SYN.py").exists()
    assert not (strategies_dir / "SPXUSD" / "SPXUSD_IX_04_REJ.py").exists()

    summary_p = reports_dir / "v51_ix_stage1_summary.json"
    assert summary_p.is_file()
    raw_sum = summary_p.read_text(encoding="utf-8")
    _assert_zero_dollar_and_usd_keys(json.loads(raw_sum), raw_sum)

    with pytest.raises(AssertionError):
        dix.sanitize_report_obj({"net_usd": 100.0})
    with pytest.raises(AssertionError):
        dix.sanitize_report_obj({"profit_dollar": 50.0})


# ==============================================================================
# Part B — Equity Index Specialist Miner (`index_specialist_miner.py`)
# ==============================================================================
def _make_synthetic_m15_bars(
    n_bars: int = 1200,
    *,
    symbol: str = "SPXUSD",
    start_utc: str = "2024-01-01T00:00:00Z",
    trend_per_bar: float = 0.0,
    wave_amp_pct: float = 0.008,
    seed: int = 42,
) -> pd.DataFrame:
    ism.validate_index_symbol(symbol)
    spec = ism.get_index_asset_spec(symbol)
    ps = float(spec["pip_size"])
    base_px = {"SPXUSD": 4800.0, "UKXGBP": 7700.0, "FRXEUR": 7600.0, "HKXHKD": 17500.0}[symbol]

    rng = np.random.default_rng(seed)
    ts_open = pd.date_range(start_utc, periods=n_bars, freq="15min", tz="UTC")
    t = np.arange(n_bars, dtype=np.float64)
    # Multi-frequency oscillation + gentle trend so breakouts, pullbacks, RSI flushes, and squeezes all occur
    osc = base_px * wave_amp_pct * (
        0.65 * np.sin(2.0 * np.pi * t / 48.0)
        + 0.35 * np.cos(2.0 * np.pi * t / 19.0)
    )
    noise = rng.normal(0.0, base_px * 0.0012, size=n_bars)
    close = np.maximum(base_px + trend_per_bar * t + osc + np.cumsum(noise * 0.25), base_px * 0.25)
    open_px = np.empty(n_bars, dtype=np.float64)
    open_px[0] = close[0]
    open_px[1:] = close[:-1] + rng.normal(0.0, ps * 2.0, size=n_bars - 1)

    wick = np.abs(rng.normal(0.0, base_px * 0.0018, size=n_bars)) + 4.0 * ps
    high = np.maximum(open_px, close) + wick
    low = np.minimum(open_px, close) - wick
    spread_pips = np.full(n_bars, max(float(spec["spread_floor_pips"]), min(float(spec["max_spread"]) * 0.35, 3.0)), dtype=np.float64)
    vol = rng.integers(50, 400, size=n_bars).astype(np.float64)

    close_dt = ts_open + pd.Timedelta(minutes=15)
    close_ms = close_dt.as_unit("ms").asi8.astype(np.int64)
    iso_week = ts_open.isocalendar().week.to_numpy(dtype=np.int32)
    week_num = (ts_open.year.to_numpy(dtype=np.int32) - ts_open.year[0]) * 52 + iso_week

    df = pd.DataFrame(
        {
            "open": open_px,
            "high": high,
            "low": low,
            "close": close,
            "spread_pips": spread_pips,
            "close_time_ms": close_ms,
            "week_num": week_num,
            "vol": vol,
        },
        index=close_dt.tz_localize(None).as_unit("ms"),
    )
    return df


def _make_directional_segment(
    *,
    symbol: str = "SPXUSD",
    seg_id: int = 0,
    era_id: int = 0,
    direction: int = 1,
    n_bars: int = 1200,
    seg_years: float = 0.85,
) -> Dict[str, Any]:
    """Builds a segment context where monotonic directional drift + pullbacks yields clean trades."""
    spec = ism.get_index_asset_spec(symbol)
    ps = float(spec["pip_size"])
    step_pips = 0.35 if direction > 0 else -0.35
    bars = _make_synthetic_m15_bars(
        n_bars=n_bars,
        symbol=symbol,
        start_utc="2023-01-02T00:00:00Z" if era_id == 0 else "2024-06-03T00:00:00Z",
        trend_per_bar=step_pips * ps,
        wave_amp_pct=0.0,
        seed=100 + seg_id,
    )
    # Build deterministic clean OHLC candles moving with direction (plus controlled small pullbacks)
    base = 4800.0 if direction > 0 else 5600.0
    t = np.arange(n_bars, dtype=np.float64)
    # Pull back briefly every 180 bars so controlled small losses exist (sd > 0 -> finite positive t-stat)
    pb = np.zeros(n_bars, dtype=np.float64)
    for k in range(180, n_bars - 25, 180):
        pb[k:k + 10] = -32.0 * ps * direction
    mid = base + t * (1.25 * ps * direction) + np.cumsum(np.where(pb != 0.0, pb * 0.1, 0.0))
    bars["open"] = np.concatenate([[mid[0]], mid[:-1]])
    bars["close"] = mid
    bars["high"] = np.maximum(bars["open"], bars["close"]) + 2.0 * ps
    bars["low"] = np.minimum(bars["open"], bars["close"]) - 2.0 * ps
    bars["spread_pips"] = np.full(n_bars, 1.5, dtype=np.float64)
    return _build_multiasset_segment_context(
        bars, symbol, tf_min=15, seg_id=seg_id, era_id=era_id, seg_years=seg_years, base_tf=15
    )


def test_index_universe_exclusions_and_session_anchors() -> None:
    assert ism.INDEX_4_SYMBOLS == ("SPXUSD", "UKXGBP", "FRXEUR", "HKXHKD")
    for ex in ("USATECHIDXUSD", "NSXUSD", "USDJPY"):
        assert ex in ism.EXCLUDED_INDEX_SYMBOLS
        assert ex not in ism.INDEX_4_SYMBOLS
        with pytest.raises(ValueError):
            ism.validate_index_symbol(ex)
        with pytest.raises(ValueError):
            ism.get_index_asset_spec(ex)

    for sym in ism.INDEX_4_SYMBOLS:
        assert ism.validate_index_symbol(sym.lower()) == sym
        spec = ism.get_index_asset_spec(sym)
        assert spec["symbol"] == sym
        assert sym in ism.INDEX_SESSION_ANCHORS

    # HKXHKD lunch hour (04:00 UTC) must be excluded from cash presets
    hrs = np.arange(24, dtype=np.int8)
    for preset in ("cash_open", "cash_full", "cash_pm", "pre_to_cash"):
        mask = ism.index_session_mask(hrs, "HKXHKD", preset=preset, tf_min=15)
        assert not bool(mask[4]), f"HKXHKD preset={preset} failed to exclude lunch hour 4"
    assert bool(ism.index_session_mask(hrs, "HKXHKD", preset="all", tf_min=15)[4])


@pytest.mark.parametrize(
    "symbol,open_hr,close_hr,lunch_hr",
    [
        ("SPXUSD", 13, 21, None),
        ("HKXHKD", 1, 9, 4),
    ],
)
def test_causal_wilder_rsi_and_anchored_session_levels_prefix_invariance(
    symbol: str,
    open_hr: int,
    close_hr: int,
    lunch_hr: int | None,
) -> None:
    bars = _make_synthetic_m15_bars(n_bars=720, symbol=symbol, seed=7)
    close = bars["close"].to_numpy(np.float64)

    for period in (2, 3, 5, 14):
        full_rsi = ism.causal_wilder_rsi(close, period)
        assert full_rsi.shape == close.shape
        for cut in (25, 120, 310, 540):
            pref_rsi = ism.causal_wilder_rsi(close[:cut], period)
            assert np.array_equal(pref_rsi, full_rsi[:cut], equal_nan=True)

    ctx_full = {
        "symbol": symbol,
        "tf": 15,
        "bars": bars,
        "o": bars["open"].to_numpy(np.float64),
        "h": bars["high"].to_numpy(np.float64),
        "l": bars["low"].to_numpy(np.float64),
        "c": close,
        "cm": bars["close_time_ms"].to_numpy(np.int64),
        "vol": bars["vol"].to_numpy(np.float64),
    }
    lvl_full = ism.compute_anchored_session_levels(
        ctx_full, open_hr=open_hr, close_hr=close_hr, lunch_hr=lunch_hr
    )

    if lunch_hr is not None:
        open_ms = bars["close_time_ms"].to_numpy(np.int64) - 15 * 60_000
        o_hr = ((open_ms // 3_600_000) % 24).astype(np.int32)
        lunch_idx = np.where(o_hr == lunch_hr)[0]
        assert len(lunch_idx) > 0
        assert np.all(lvl_full["is_lunch"][lunch_idx] == 1)
        assert np.all(lvl_full["is_cash"][lunch_idx] == 0)

    for cut in (96, 200, 353, 520):
        bars_cut = bars.iloc[:cut]
        ctx_cut = {
            "symbol": symbol,
            "tf": 15,
            "bars": bars_cut,
            "o": bars_cut["open"].to_numpy(np.float64),
            "h": bars_cut["high"].to_numpy(np.float64),
            "l": bars_cut["low"].to_numpy(np.float64),
            "c": bars_cut["close"].to_numpy(np.float64),
            "cm": bars_cut["close_time_ms"].to_numpy(np.int64),
            "vol": bars_cut["vol"].to_numpy(np.float64),
        }
        lvl_cut = ism.compute_anchored_session_levels(
            ctx_cut, open_hr=open_hr, close_hr=close_hr, lunch_hr=lunch_hr
        )
        assert set(lvl_cut.keys()) == set(lvl_full.keys())
        for key in lvl_full:
            assert np.array_equal(lvl_cut[key], lvl_full[key][:cut], equal_nan=True), (
                f"Prefix-invariance violated for {symbol} key={key} at cut={cut}"
            )


def test_all_ten_families_and_classic_asym_produce_valid_signals() -> None:
    bars_spx = _make_synthetic_m15_bars(n_bars=1200, symbol="SPXUSD", seed=11)
    ctx_spx = _build_multiasset_segment_context(
        bars_spx, "SPXUSD", tf_min=15, seg_id=0, era_id=0, seg_years=0.5, base_tf=15
    )
    bars_hk = _make_synthetic_m15_bars(n_bars=1200, symbol="HKXHKD", seed=22)
    ctx_hk = _build_multiasset_segment_context(
        bars_hk, "HKXHKD", tf_min=15, seg_id=0, era_id=0, seg_years=0.5, base_tf=15
    )

    assert len(ism.INDEX_SPECIALIST_FAMILIES) == 38
    assert ism.INDEX_SPECIALIST_FAMILIES == tuple(f"IX_{i:02d}" for i in range(1, 39))

    for sym, ctx in (("SPXUSD", ctx_spx), ("HKXHKD", ctx_hk)):
        max_sp = float(ism.get_index_asset_spec(sym)["max_spread"])
        fams = ism.INDEX_SPECIALIST_FAMILIES if sym == "SPXUSD" else ism.INDEX_PIT_TREND_FAMILIES
        for fam in fams:
            grid = ism.build_index_family_grid(fam, symbol=sym)
            assert len(grid) > 0, f"Empty grid for {fam} {sym}"
            ind = ism.precompute_index_indicators(fam, ctx)
            assert int(ind["n"]) == int(ctx["n"])

            params = dict(grid[0])
            sigs, sl_a, tp_a, cnt = ism.compute_index_signals(fam, ind, params, max_sp)
            assert sigs.shape == (ctx["n"],)
            assert sigs.dtype == np.int8
            assert set(np.unique(sigs).tolist()) <= {-2, -1, 0, 1, 2}
            assert sl_a.shape == (ctx["n"],) and np.all(np.isfinite(sl_a)) and np.all(sl_a > 0)
            assert tp_a.shape == (ctx["n"],) and np.all(np.isfinite(tp_a)) and np.all(tp_a > 0)
            assert isinstance(cnt, int) and cnt >= 0

            raw_es, _, _, _ = ism.compute_index_raw_entries(fam, ind, params, max_sp)
            if fam == "IX_10":
                assert int(np.count_nonzero(raw_es == 1)) == 0
            if fam == "IX_06" and str(params.get("dir_mode", "")).lower() == "long_only":
                assert int(np.count_nonzero(raw_es == -1)) == 0

    # Verify classic asymmetric family (CM_01) with Index anchors & dir_mode
    cm_grid = ism.build_index_family_grid("CM_01", symbol="SPXUSD", dir_modes=("long_only",))
    assert len(cm_grid) > 0
    cm_ind = ism.precompute_index_indicators("CM_01", ctx_spx)
    cm_sigs, cm_sl, cm_tp, _ = ism.compute_index_signals("CM_01", cm_ind, cm_grid[0], 8.0)
    assert cm_sigs.shape == (ctx_spx["n"],)
    assert np.all(np.isfinite(cm_sl)) and np.all(np.isfinite(cm_tp))


def test_evaluate_index_candidate_asymmetric_toxic_and_holdout_untouched() -> None:
    assert ism.evaluate_macro_holdout is dmm.evaluate_macro_holdout

    # 1. Clean long_only asymmetric edge (0 short trades) -> accepted under long_only, rejected under both
    long_segs = [
        _make_directional_segment(symbol="SPXUSD", seg_id=sid, era_id=(0 if sid < 2 else 1), direction=1)
        for sid in range(4)
    ]
    long_sigs: List[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for ctx in long_segs:
        n = int(ctx["n"])
        sigs = np.zeros(n, dtype=np.int8)
        sl_a = np.full(n, 25.0, dtype=np.float64)
        tp_a = np.full(n, 40.0, dtype=np.float64)
        for bi in range(40, n - 50, 65):
            # Vary TP slightly across trades so std(pips) > 0 and t-stat is finite & positive
            tp_a[bi] = 35.0 + float((bi // 65) % 4) * 10.0
            sigs[bi] = 1
            sigs[bi + 30] = 2
        long_sigs.append((sigs, sl_a, tp_a))

    ev_long = ism.evaluate_index_candidate(long_segs, long_sigs, dir_mode="long_only", max_spread=8.0)
    assert ev_long["long"]["trades"] >= 10
    assert ev_long["short"]["trades"] == 0
    assert ev_long["tier"] != "REJECTED", f"long_only unexpectedly rejected: {ev_long['viability']}"

    ev_long_as_both = ism.evaluate_index_candidate(long_segs, long_sigs, dir_mode="both", max_spread=8.0)
    assert ev_long_as_both["tier"] == "REJECTED"

    # 2. Clean short_only asymmetric edge (0 long trades) -> accepted under short_only, rejected under both
    short_segs = [
        _make_directional_segment(symbol="SPXUSD", seg_id=sid, era_id=(0 if sid < 2 else 1), direction=-1)
        for sid in range(4)
    ]
    short_sigs: List[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for ctx in short_segs:
        n = int(ctx["n"])
        sigs = np.zeros(n, dtype=np.int8)
        sl_a = np.full(n, 25.0, dtype=np.float64)
        tp_a = np.full(n, 40.0, dtype=np.float64)
        for bi in range(40, n - 50, 65):
            tp_a[bi] = 35.0 + float((bi // 65) % 4) * 10.0
            sigs[bi] = -1
            sigs[bi + 30] = 2
        short_sigs.append((sigs, sl_a, tp_a))

    ev_short = ism.evaluate_index_candidate(short_segs, short_sigs, dir_mode="short_only", max_spread=8.0)
    assert ev_short["short"]["trades"] >= 10
    assert ev_short["long"]["trades"] == 0
    assert ev_short["tier"] != "REJECTED", f"short_only unexpectedly rejected: {ev_short['viability']}"

    ev_short_as_both = ism.evaluate_index_candidate(short_segs, short_sigs, dir_mode="both", max_spread=8.0)
    assert ev_short_as_both["tier"] == "REJECTED"

    # 3. Single-era edge (only Era 0 trades; Era 1 empty) -> rejected even with long_only
    single_era_sigs = [long_sigs[0], long_sigs[1]] + [
        (np.zeros(int(ctx["n"]), dtype=np.int8), np.full(int(ctx["n"]), 25.0), np.full(int(ctx["n"]), 40.0))
        for ctx in long_segs[2:]
    ]
    ev_single = ism.evaluate_index_candidate(long_segs, single_era_sigs, dir_mode="long_only", max_spread=8.0)
    assert ev_single["tier"] == "REJECTED"

    # 4. Toxic losing edge -> rejected
    toxic_sigs = []
    for ctx in short_segs:
        # Buying into falling market produces negative PF
        n = int(ctx["n"])
        sigs = np.zeros(n, dtype=np.int8)
        sl_a = np.full(n, 20.0, dtype=np.float64)
        tp_a = np.full(n, 45.0, dtype=np.float64)
        for bi in range(40, n - 50, 65):
            sigs[bi] = 1
            sigs[bi + 30] = 2
        toxic_sigs.append((sigs, sl_a, tp_a))
    ev_toxic = ism.evaluate_index_candidate(short_segs, toxic_sigs, dir_mode="long_only", max_spread=8.0)
    assert ev_toxic["tier"] == "REJECTED"

    # 5. stage="HOLDOUT" remains completely unchanged and strict
    h_tier, _ = grade_dual_era_viability(
        {"years": 1.9, "trades": 40, "trades_per_yr": 21.0, "ann_return_pct": 5.0, "total_return_pct": 9.5, "calmar": 2.0, "pf": 1.5, "max_dd_pct": 2.5},
        {"years": 1.9, "trades": 5, "trades_per_yr": 2.6, "ann_return_pct": 0.4, "total_return_pct": 0.76, "calmar": 0.2, "pf": 1.05, "max_dd_pct": 2.0},
        {"net": 500.0},
        {"net": 10.0},
        stage="HOLDOUT",
    )
    assert h_tier == "REJECTED"


def test_rendered_standalone_and_composite_strategies_compile_and_pass_gate0(tmp_path: Path) -> None:
    # 1. Verify all 10 IX families + CM_01 render valid, py_compile-clean Python
    for fam in (*ism.INDEX_SPECIALIST_FAMILIES, "CM_01"):
        sym = "HKXHKD" if fam == "IX_05" else "SPXUSD"
        params = dict(ism.build_index_family_grid(fam, symbol=sym)[0])
        cand = {
            "candidate_id": f"{sym}_{fam}_M30_0000",
            "symbol": sym,
            "family": fam,
            "tf": 30,
            "params": params,
        }
        code = ism.render_index_standalone_strategy(cand)
        ast.parse(code)
        out_py = tmp_path / f"{cand['candidate_id']}.py"
        out_py.write_text(code, encoding="utf-8")
        py_compile.compile(str(out_py), doraise=True)

    # 2. Full Gate-0 verify_rendered_multiasset_strategy across all 4 index symbols + asymmetric modes
    gate0_cases = [
        ("SPXUSD", "IX_01", 30, {}),
        ("HKXHKD", "IX_05", 30, {}),
        ("UKXGBP", "IX_06", 60, {"dir_mode": "long_only"}),
        ("FRXEUR", "IX_10", 60, {"dir_mode": "short_only"}),
    ]
    for sym, fam, tf_min, p_over in gate0_cases:
        params = dict(ism.build_index_family_grid(fam, symbol=sym)[0])
        params.update(p_over)
        cand = {
            "candidate_id": f"{sym}_{fam}_M{tf_min}_GATE0",
            "symbol": sym,
            "family": fam,
            "tf": tf_min,
            "params": params,
        }
        code = ism.render_index_standalone_strategy(cand)
        res = verify_rendered_multiasset_strategy(code, sym)
        assert res["ok"] is True, f"Gate-0 failed for {sym} {fam}: {res}"
        assert res["violations"] == 0, f"Gate-0 violations for {sym} {fam}: {res}"

    # 3. Stage 2 component loader + M15 composite signal + rendered composite Gate-0 verification
    comp_dir = tmp_path / "stage1_comps"
    comp_dir.mkdir(parents=True, exist_ok=True)
    c1 = {
        "candidate_id": "SPXUSD_IX_01_M30_0000",
        "symbol": "SPXUSD",
        "family": "IX_01",
        "tf": 30,
        "params": dict(ism.build_index_family_grid("IX_01", symbol="SPXUSD")[0]),
        "disc_tier": "STRICT_DISC",
        "disc_score": 4.2,
        "diag_score": 4.2,
        "disc_ts": [1_700_000_000_000, 1_700_010_000_000],
    }
    c2 = {
        "candidate_id": "SPXUSD_IX_06_M60_0000",
        "symbol": "SPXUSD",
        "family": "IX_06",
        "tf": 60,
        "params": dict(ism.build_index_family_grid("IX_06", symbol="SPXUSD")[0]),
        "disc_tier": "PORTFOLIO_COMPONENT_DISC",
        "disc_score": 3.5,
        "diag_score": 3.5,
        "disc_ts": [1_700_500_000_000, 1_700_510_000_000],
    }
    c3 = {
        "candidate_id": "SPXUSD_CM_01_M60_0000",
        "symbol": "SPXUSD",
        "family": "CM_01",
        "tf": 60,
        "params": dict(ism.build_index_family_grid("CM_01", symbol="SPXUSD")[0]),
        "disc_tier": "PORTFOLIO_COMPONENT_DISC",
        "disc_score": 3.1,
        "diag_score": 3.1,
        "disc_ts": [1_701_000_000_000, 1_701_010_000_000],
    }
    (comp_dir / "spxusd_ix_pit_trend_disc_components.json").write_text(json.dumps([c1]), encoding="utf-8")
    (comp_dir / "spxusd_ix_mr_vol_disc_components.json").write_text(json.dumps([c2]), encoding="utf-8")
    (comp_dir / "spxusd_ix_classic_asym_disc_components.json").write_text(json.dumps([c3]), encoding="utf-8")

    loaded = ism.load_index_stage1_components("SPXUSD", comp_dirs=[comp_dir])
    assert len(loaded) == 3

    bars_m15 = _make_synthetic_m15_bars(n_bars=1200, symbol="SPXUSD", seed=33)
    m15_ctx = _build_multiasset_segment_context(
        bars_m15, "SPXUSD", tf_min=15, seg_id=0, era_id=0, seg_years=0.5, base_tf=15
    )
    csigs, csl, ctp = ism.compute_index_composite_m15_signals(
        m15_ctx, [c1, c2, c3], max_sp=8.0, comp_meta={"enable_trail": True, "loss_cd": 4, "adv_cut": 0.75}
    )
    assert csigs.shape == (m15_ctx["n"],)
    assert np.all(np.isfinite(csl)) and np.all(np.isfinite(ctp))

    comp_cand = {
        "candidate_id": "SPXUSD_IX_COMP_TR_3X_TEST",
        "symbol": "SPXUSD",
        "family": "IX_COMP_TR",
        "tf": 15,
        "components": [c1, c2, c3],
        "comp_meta": {"enable_trail": True, "loss_cd": 4, "adv_cut": 0.75, "dir_mode": "both"},
    }
    comp_code = ism.render_index_composite_strategy(comp_cand)
    ast.parse(comp_code)
    comp_py = tmp_path / "SPXUSD_IX_COMP_TR_3X_TEST.py"
    comp_py.write_text(comp_code, encoding="utf-8")
    py_compile.compile(str(comp_py), doraise=True)

    comp_res = verify_rendered_multiasset_strategy(comp_code, "SPXUSD")
    assert comp_res["ok"] is True, f"Composite Gate-0 failed: {comp_res}"
    assert comp_res["violations"] == 0, f"Composite Gate-0 violations: {comp_res}"


def test_run_index_super_composite_search_interleaved_4x_and_unique_cid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Build 40 orthogonal components across IX_, CM_, and RN_ (TA_) buckets,
    # deliberately sharing identical (family, tf) within each bucket to test cid uniqueness.
    comp_pool: List[Dict[str, Any]] = []
    ts_cursor = 1_650_000_000_000
    for b_idx in range(14):
        for fam, tf_min in (("IX_01", 30), ("CM_01", 60), ("TA_01", 60)):
            if fam == "TA_01" and b_idx >= 12:
                continue
            comp_pool.append({
                "candidate_id": f"SPXUSD_{fam}_M{tf_min}_{b_idx:04d}",
                "symbol": "SPXUSD",
                "family": fam,
                "tf": tf_min,
                "params": {"sl_m": 1.5},
                "disc_tier": "STRICT_DISC",
                "disc_score": 5.0 - 0.05 * b_idx,
                "diag_score": 4.0 - 0.05 * b_idx,
                "disc_ts": [ts_cursor + k * 3_600_000 for k in range(4)],
            })
            ts_cursor += 200_000_000  # > 55h apart -> 0% overlap

    built_cids: List[str] = []

    def _fake_build_arrays(m15_ctx, comp_spec, max_sp, tf_ctx_cache=None, ind_cache=None):
        built_cids.append(str(comp_spec["candidate_id"]))
        return {"es": np.zeros(8, dtype=np.int8)}

    call_state: Dict[str, Any] = {
        "specs": [],
        "counter": 0,
        "by_k": {2: 0, 3: 0, 4: 0},
        "strict_by_k": {2: 0, 3: 0, 4: 0},
        "nm": 0,
    }

    def _fake_comp_sigs(m15_ctx, comp_specs, max_sp, precomp_list=None, comp_meta=None, enable_trail=None):
        call_state["specs"] = list(comp_specs)
        return np.zeros(8, dtype=np.int8), np.zeros(8), np.zeros(8)

    def _fake_eval(segments, seg_signals, dir_mode="both", max_spread=None, rollover_flat=0, **kw):
        call_state["counter"] += 1
        k_len = len(call_state["specs"])
        call_state["by_k"][k_len] = call_state["by_k"].get(k_len, 0) + 1
        base_ts = 1_500_000_000_000 + call_state["counter"] * 200_000_000

        if k_len in (3, 4) and call_state["strict_by_k"][k_len] < 15:
            call_state["strict_by_k"][k_len] += 1
            tier = "STRICT_DISC"
            score = float(k_len * 10.0) - 0.001 * call_state["counter"]
            stress_ok = True
        elif k_len == 2 and call_state["nm"] < 5:
            call_state["nm"] += 1
            tier = "REJECTED"
            score = 0.0
            stress_ok = True
        else:
            tier = "REJECTED"
            score = 0.0
            stress_ok = False

        return {
            "tier": tier,
            "score": score,
            "diag_score": float(k_len * 5.0) - 0.0001 * call_state["counter"],
            "viability": {"stress_both_pos": stress_ok},
            "seg_a": {"net": 250.0, "calmar": 1.5, "ann_return_pct": 4.0},
            "seg_b": {"net": 220.0, "calmar": 1.4, "ann_return_pct": 3.8},
            "combined": {"t": 3.0, "pf": 1.8},
            "trade_ts": [base_ts + j * 3_600_000 for j in range(4)],
        }

    monkeypatch.setattr(ism, "build_index_m15_component_arrays", _fake_build_arrays)
    monkeypatch.setattr(ism, "compute_index_composite_m15_signals", _fake_comp_sigs)
    monkeypatch.setattr(ism, "evaluate_index_candidate", _fake_eval)

    m15_dummy = [{"symbol": "SPXUSD", "n": 8}]
    results = ism.run_index_super_composite_search(
        "SPXUSD", m15_dummy, comp_pool, max_composites=40, overlap_pct=22.0
    )

    # Cap raised from 28 -> 36 and IX/CM/TA interleaved (12 each)
    assert len(built_cids) == 36
    assert built_cids[:3] == [
        "SPXUSD_IX_01_M30_0000",
        "SPXUSD_CM_01_M60_0000",
        "SPXUSD_TA_01_M60_0000",
    ]
    assert sum(1 for c in built_cids if "_IX_01_" in c) == 12
    assert sum(1 for c in built_cids if "_CM_01_" in c) == 12
    assert sum(1 for c in built_cids if "_TA_01_" in c) == 12

    assert call_state["by_k"][2] > 0
    assert call_state["by_k"][3] > 0
    assert call_state["by_k"][4] > 0

    assert len(results) == 35
    assert sum(1 for r in results if len(r["components"]) == 4) == 15
    assert sum(1 for r in results if len(r["components"]) == 3) == 15
    assert sum(1 for r in results if r["disc_tier"] == "REJECTED") == 5

    # Verify <=64-char candidate_id uniqueness even when (family, tf) tuples collide
    cids = [r["candidate_id"] for r in results]
    assert len(cids) == len(set(cids))
    assert all(len(cid) <= 64 for cid in cids)

    # Verify all 3 families participated in composite results and near-misses trail certified tiers
    used_fams = {c["family"] for r in results for c in r["components"]}
    assert {"IX_01", "CM_01", "TA_01"} <= used_fams
    seen_nm = False
    for r in results:
        if r["disc_tier"] == "REJECTED":
            seen_nm = True
        elif seen_nm:
            raise AssertionError("Near-miss appeared ahead of disc_tier != REJECTED")


def test_select_index_finalists_composite_peer_vs_existing_overlap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ism, "render_index_composite_strategy", lambda c: "class Strategy:\n    pass\n")
    monkeypatch.setattr(ism, "verify_index_strategy", lambda code, sym: {"ok": True, "violations": 0})

    # 10 timestamps; peer has 4/10 = 40% overlap (< 52% peer cap for composites -> kept)
    # while ex_cand has 4/10 = 40% overlap with existing_disc_ts (>= 35% existing cap -> rejected)
    base_ts = [1_600_000_000_000 + i * 20_000_000 for i in range(10)]
    peer_40_ts = base_ts[:4] + [1_610_000_000_000 + i * 20_000_000 for i in range(6)]
    ex_ts = [1_620_000_000_000 + i * 20_000_000 for i in range(10)]
    blocked_40_ts = ex_ts[:4] + [1_630_000_000_000 + i * 20_000_000 for i in range(6)]

    pool = [
        {"candidate_id": "SPX_TOP", "family": "IX_COMP_TR", "disc_tier": "STRICT_DISC", "disc_score": 9.0, "diag_score": 9.0, "disc_ts": base_ts},
        {"candidate_id": "SPX_PEER40", "family": "IX_COMP_NT", "disc_tier": "STRICT_DISC", "disc_score": 8.0, "diag_score": 8.0, "disc_ts": peer_40_ts},
        {"candidate_id": "SPX_EX40", "family": "IX_COMP_TR", "disc_tier": "STRICT_DISC", "disc_score": 7.0, "diag_score": 7.0, "disc_ts": blocked_40_ts},
    ]
    selected = ism.select_index_finalists(
        "SPXUSD",
        pool,
        is_composite=True,
        n_finalists=10,
        max_overlap=0.35,
        existing_disc_ts=[("EXISTING_1", ex_ts)],
    )
    sel_ids = [s["candidate_id"] for s in selected]
    assert sel_ids == ["SPX_TOP", "SPX_PEER40"]


def test_wave3_wave4_modes_and_htf_super_composite_prioritization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ast
    import inspect

    expected_modes = (
        "ix_pit_trend",
        "ix_mr_vol",
        "ix_classic_asym",
        "ix_htf_proven_asym",
        "ix_htf_struct_asym",
        "ix_swing_cal_11_15",
        "ix_regime_16_20",
        "ix_m180_ix01_10",
        "ix_super_comp",
    )
    assert all(m in ism.VALID_INDEX_MODES for m in expected_modes)
    assert all(m in ism.DEFAULT_MODE_TIMEFRAMES for m in expected_modes)
    assert ism.DEFAULT_MODE_TIMEFRAMES["ix_htf_proven_asym"] == (120, 180, 240)
    assert ism.DEFAULT_MODE_TIMEFRAMES["ix_htf_struct_asym"] == (120, 180, 240)
    assert ism.DEFAULT_MODE_TIMEFRAMES["ix_swing_cal_11_15"] == (60, 120, 180, 240)
    assert ism.DEFAULT_MODE_TIMEFRAMES["ix_regime_16_20"] == (60, 120, 180, 240)
    assert ism.DEFAULT_MODE_TIMEFRAMES["ix_m180_ix01_10"] == (120, 180, 240)

    # Extra BASE_FAMILY_NAMES HTF structural families also work end-to-end
    bars = _make_synthetic_m15_bars(n_bars=1200, symbol="SPXUSD", seed=33)
    ctx_h4 = _build_multiasset_segment_context(bars, "SPXUSD", tf_min=240, seg_id=0, era_id=0, seg_years=0.5, base_tf=15)
    for fam in ("CX_01", "SE_08", "TA_13"):
        grid = ism.build_index_family_grid(fam, symbol="SPXUSD")
        assert len(grid) > 0
        ind = ism.precompute_index_indicators(fam, ctx_h4)
        es, _, _, _ = ism.compute_index_raw_entries(fam, ind, grid[0], 8.0)
        assert es.shape == (ctx_h4["n"],)
        code = ism.render_index_standalone_strategy(
            {
                "candidate_id": f"SPXUSD_{fam}_M240_0000",
                "symbol": "SPXUSD",
                "family": fam,
                "tf": 240,
                "params": dict(grid[0]),
            }
        )
        v = ism.verify_index_strategy(code, "SPXUSD")
        assert v["ok"] and v["violations"] == 0

    # Discovery-only HTF (~75%) slot prioritization + smooth backfill in run_index_super_composite_search
    src_super = inspect.getsource(ism.run_index_super_composite_search)
    tree = ast.parse(src_super)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node is not tree.body[0].body[0].value:
            assert "holdout" not in node.value.lower()
        if isinstance(node, ast.Name):
            assert "holdout" not in node.id.lower()

    m15_segs = [_build_multiasset_segment_context(_make_synthetic_m15_bars(n_bars=120, symbol="SPXUSD", seed=9), "SPXUSD", 15, 0, 0, 0.1, base_tf=15)]
    captured: List[str] = []

    def _spy_build(seg_ctx, c, max_sp, tf_c=None, ind_c=None):
        captured.append(c["candidate_id"])
        n_c = len(seg_ctx["c"])
        return {
            "es": np.zeros(n_c, dtype=np.int8),
            "el": np.zeros(n_c, dtype=np.uint8),
            "exs": np.zeros(n_c, dtype=np.uint8),
            "sl": np.full(n_c, 20.0),
            "tp": np.full(n_c, 40.0),
            "atr": np.full(n_c, 1.0),
            "mh": 20, "stale": 0, "ratchet": 0, "roll_flat": 0,
            "trail": 0.0, "be_trig": 0.0, "adv_cut": 0.0, "prog_lock": 0,
        }

    monkeypatch.setattr(ism, "build_index_m15_component_arrays", _spy_build)
    pool_mixed = [
        {
            "candidate_id": f"HTF_{('IX_11', 'CX_01', 'SE_08', 'CM_01')[i % 4]}_M{180 if i % 2 else 240}_{i:02d}",
            "symbol": "SPXUSD",
            "family": ("IX_11", "CX_01", "SE_08", "CM_01")[i % 4],
            "tf": 180 if i % 2 else 240,
            "params": {"exit_mode": "tp_time", "sl_m": 1.4, "tp_m": 2.8, "max_hold": 16, "dir_mode": "both"},
            "disc_tier": "TIER_3", "disc_score": 1.2 + i * 0.01, "diag_score": 1.2,
            "disc_era_a": {"pf": 1.3}, "disc_era_b": {"pf": 1.25}, "disc_combined": {"pf": 1.28},
            "disc_ts": [1700000000_000 + i * 1_000_000 + k * 10_000 for k in range(5)],
        }
        for i in range(30)
    ] + [
        {
            "candidate_id": f"LTF_IX_01_M30_{j:02d}",
            "symbol": "SPXUSD",
            "family": "IX_01",
            "tf": 30,
            "params": {"exit_mode": "tp_time", "sl_m": 1.4, "tp_m": 2.8, "max_hold": 16, "dir_mode": "both"},
            "disc_tier": "TIER_1", "disc_score": 9.9 - j * 0.01, "diag_score": 9.9,
            "disc_era_a": {"pf": 2.5}, "disc_era_b": {"pf": 2.4}, "disc_combined": {"pf": 2.45},
            "disc_ts": [1800000000_000 + j * 1_000_000 + k * 10_000 for k in range(5)],
        }
        for j in range(20)
    ]

    ism.run_index_super_composite_search("SPXUSD", m15_segs, pool_mixed, max_composites=4, overlap_pct=22.0)
    assert len(captured) == 36
    assert sum(1 for x in captured if x.startswith("HTF_")) == 27
    assert sum(1 for x in captured if x.startswith("LTF_")) == 9

    captured.clear()
    pool_sparse = pool_mixed[:10] + pool_mixed[30:] + [
        {
            **pool_mixed[30],
            "candidate_id": f"LTF_EXTRA_{k:02d}",
            "disc_ts": [1900000000_000 + k * 1_000_000 + m * 10_000 for m in range(5)],
        }
        for k in range(10)
    ]
    ism.run_index_super_composite_search("SPXUSD", m15_segs, pool_sparse, max_composites=4, overlap_pct=22.0)
    assert len(captured) == 36
    assert sum(1 for x in captured if x.startswith("HTF_")) == 10
    assert sum(1 for x in captured if x.startswith("LTF_")) == 26


def test_wave5_mode_ix_htf_quant_21_25_gate0_and_composite(tmp_path: Path) -> None:
    assert "ix_htf_quant_21_25" in ism.VALID_INDEX_MODES
    assert ism.DEFAULT_MODE_TIMEFRAMES["ix_htf_quant_21_25"] == (120, 180, 240)
    assert ism.INDEX_HTF_QUANT_FAMILIES == ("IX_21", "IX_22", "IX_23", "IX_24", "IX_25")

    sym_cycle = ("SPXUSD", "UKXGBP", "FRXEUR", "HKXHKD", "SPXUSD")
    for fam, sym in zip(ism.INDEX_HTF_QUANT_FAMILIES, sym_cycle):
        grid = ism.build_index_family_grid(fam, symbol=sym)
        assert len(grid) > 0
        cand = {
            "candidate_id": f"{sym}_{fam}_M180_GATE0",
            "symbol": sym,
            "family": fam,
            "tf": 180,
            "params": dict(grid[0]),
        }
        code = ism.render_index_standalone_strategy(cand)
        ast.parse(code)
        out_py = tmp_path / f"{cand['candidate_id']}.py"
        out_py.write_text(code, encoding="utf-8")
        py_compile.compile(str(out_py), doraise=True)
        res = verify_rendered_multiasset_strategy(code, sym)
        assert res["ok"] is True, f"Gate-0 failed for {sym} {fam}: {res}"
        assert res["violations"] == 0, f"Gate-0 violations for {sym} {fam}: {res}"

    # Mixed 4X composite incorporating Wave 5 + Wave 3 + Wave 4 HTF specialists
    comps_4x = [
        {
            "candidate_id": f"SPXUSD_{fam}_M180_0000",
            "symbol": "SPXUSD",
            "family": fam,
            "tf": 180,
            "params": dict(ism.build_index_family_grid(fam, symbol="SPXUSD")[0]),
        }
        for fam in ("IX_21", "IX_24", "IX_11", "IX_16")
    ]
    comp_code = ism.render_index_composite_strategy({
        "candidate_id": "SPXUSD_IXSC_TR_4X_W5_MIXED",
        "symbol": "SPXUSD",
        "family": "IX_COMP_TR",
        "tf": 15,
        "components": comps_4x,
        "comp_meta": {"enable_trail": True, "loss_cd": 3, "adv_cut": 0.75, "dir_mode": "both"},
    })
    ast.parse(comp_code)
    comp_py = tmp_path / "SPXUSD_IXSC_TR_4X_W5_MIXED.py"
    comp_py.write_text(comp_code, encoding="utf-8")
    py_compile.compile(str(comp_py), doraise=True)
    comp_res = verify_rendered_multiasset_strategy(comp_code, "SPXUSD")
    assert comp_res["ok"] is True, f"Mixed 4X Wave 5 composite Gate-0 failed: {comp_res}"
    assert comp_res["violations"] == 0, f"Mixed 4X Wave 5 composite Gate-0 violations: {comp_res}"
