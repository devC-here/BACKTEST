from __future__ import annotations

import ast
import base64
import json
import subprocess
import zlib
from pathlib import Path
from typing import Any, Dict, List

import pytest

import scripts.dispatch_v51_multiasset_wave as d51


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


def _extract_payload_files(code: str) -> Dict[str, Any]:
    tree = ast.parse(code)
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id == "PAYLOAD_FILES_B64":
                raw_map = ast.literal_eval(node.value)
                out: Dict[str, Any] = {}
                for k, b64_txt in raw_map.items():
                    out[k] = json.loads(zlib.decompress(base64.b64decode(b64_txt.encode("ascii"))).decode("utf-8"))
                return out
    raise AssertionError("PAYLOAD_FILES_B64 not found in kernel script")


def _extract_cmd_list(code: str) -> List[Any]:
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "main":
            for stmt in node.body:
                if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                    target = stmt.targets[0]
                    if isinstance(target, ast.Name) and target.id == "cmd" and isinstance(stmt.value, ast.List):
                        return [elt.value for elt in stmt.value.elts if isinstance(elt, ast.Constant)]
    raise AssertionError("cmd list not found in main()")


def _seed_tmp_payload_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sym: str = "SPXUSD") -> None:
    comp_dir = tmp_path / "components_rn"
    seen_dir = tmp_path / "seen_comp_keys"
    rep_dir = tmp_path / "wave_reports"
    comp_dir.mkdir(parents=True, exist_ok=True)
    seen_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    comps = [
        {
            "candidate_id": f"{sym}_OX_01_M120_0001",
            "family": "OX_01",
            "tf": 120,
            "params": {"mode": "break", "sl_m": 1.4},
            "disc_score": 3.5,
            "diag_score": 4.2,
            "disc_ts": [1000, 2000],
        },
        {
            "candidate_id": f"{sym}_TA_03_M60_0002",
            "family": "TA_03",
            "tf": 60,
            "params": {"pa_mode": "impulse", "sl_m": 1.6},
            "disc_score": 3.1,
            "diag_score": 3.8,
            "disc_ts": [3000, 4000],
        },
    ]
    (comp_dir / f"{sym}.json").write_text(json.dumps(comps), encoding="utf-8")
    (seen_dir / f"{sym}.json").write_text(json.dumps([f"{sym}_COMP_2X_OLD"]), encoding="utf-8")

    monkeypatch.setattr(d51, "COMPONENTS_RN_DIR", comp_dir)
    monkeypatch.setattr(d51, "SEEN_COMP_KEYS_DIR", seen_dir)
    monkeypatch.setattr(d51, "V51_WAVE_REPORTS_DIR", rep_dir)


def test_parse_filters_and_exclusions() -> None:
    assert len(d51.V51_SYMBOLS) == 10
    assert d51.parse_symbols("") == list(d51.V51_SYMBOLS)
    assert d51.parse_symbols("xauusd, aapl") == ["XAUUSD", "AAPL"]
    assert d51.parse_modes("") == [
        "macro28",
        "micro12",
        "ma_swarm_b",
        "compose_c1",
        "compose_nt",
        "compose_v2",
        "rn_surgical",
    ]
    assert d51.parse_modes("compose_c1, rn_surgical, compose_nt") == [
        "compose_c1",
        "rn_surgical",
        "compose_nt",
    ]
    assert d51.parse_accounts("K2,k6,1") == [2, 6, 1]

    with pytest.raises(ValueError):
        d51.parse_symbols("USDJPY")
    with pytest.raises(ValueError):
        d51.parse_symbols("USATECHIDXUSD")
    with pytest.raises(ValueError):
        d51.parse_modes("invalid_mode")
    with pytest.raises(ValueError):
        d51.parse_accounts("9")


def test_template_deduplication_and_shared_payload_template() -> None:
    src = Path(d51.__file__).read_text(encoding="utf-8")
    assert "COMPOSE_V2_KERNEL_TEMPLATE" not in src
    assert hasattr(d51, "SYMBOL_MINER_PAYLOAD_KERNEL_TEMPLATE")
    assert src.count("SYMBOL_MINER_PAYLOAD_KERNEL_TEMPLATE = ") == 1


def test_build_wave_plan_k1_to_k6_balanced() -> None:
    targets = d51.build_wave_plan(
        d51.V51_SYMBOLS,
        ("macro28", "micro12", "ma_swarm_b"),
        accounts=(2, 3, 4, 5, 6, 1),
        accel="auto",
    )
    assert len(targets) == 30
    iids = {t["iid"] for t in targets}
    assert iids == {1, 2, 3, 4, 5, 6}
    assert all(t["accel"] == "cpu" for t in targets)
    # K1 has capacity 1 vs K2..K6 capacity 5, so K1 should get fewer slots than K2..K6
    k1_count = sum(1 for t in targets if t["iid"] == 1)
    k2_count = sum(1 for t in targets if t["iid"] == 2)
    assert k1_count < k2_count


def test_load_compose_components_filters_and_dedups(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    comp_dir = tmp_path / "components_rn"
    rep_dir = tmp_path / "wave_reports"
    comp_dir.mkdir()
    rep_dir.mkdir()

    (comp_dir / "XAUUSD.json").write_text(
        json.dumps([
            {"candidate_id": "XAUUSD_OX_01_A", "family": "OX_01", "disc_score": 2.0, "disc_ts": [1, 2]},
            {"candidate_id": "XAUUSD_CM_01_BAD", "family": "CM_01", "disc_score": 9.9, "disc_ts": [1, 2]},
            {"candidate_id": "XAUUSD_OX_02_NOTS", "family": "OX_02", "disc_score": 9.9},
        ]),
        encoding="utf-8",
    )
    # Non-composite swarm report upgrades duplicate candidate_id score and adds valid disc_survivor
    (rep_dir / "xauusd_ma_swarm_b_report.json").write_text(
        json.dumps({
            "top_positive_components": [
                {"candidate_id": "XAUUSD_OX_01_A", "family": "OX_01", "disc_score": 5.0, "disc_ts": [1, 2, 3]},
                {"candidate_id": "XAUUSD_CM_08_BAD", "family": "CM_08", "disc_score": 8.0, "disc_ts": [4]},
            ],
            "disc_survivors": [
                {"candidate_id": "XAUUSD_QX_01_B", "family": "QX_01", "disc_score": 3.2, "disc_ts": [5, 6]},
            ],
        }),
        encoding="utf-8",
    )
    # Must be skipped by filename tokens
    for skipped_name in (
        "xauusd_w3_compose_v2_report.json",
        "xauusd_c01_report.json",
        "xauusd_c01_notrail_report.json",
        "xauusd_macro28_report.json",
        "xauusd_micro12_report.json",
        "xauusd_rn_surgical_report.json",
    ):
        (rep_dir / skipped_name).write_text(
            json.dumps({
                "disc_survivors": [
                    {"candidate_id": f"SKIP_{skipped_name}", "family": "VX_01", "disc_score": 10.0, "disc_ts": [9]},
                ]
            }),
            encoding="utf-8",
        )

    monkeypatch.setattr(d51, "COMPONENTS_RN_DIR", comp_dir)
    monkeypatch.setattr(d51, "V51_WAVE_REPORTS_DIR", rep_dir)

    comps = d51._load_compose_components("XAUUSD")
    by_id = {c["candidate_id"]: c for c in comps}
    assert set(by_id) == {"XAUUSD_OX_01_A", "XAUUSD_QX_01_B"}
    assert by_id["XAUUSD_OX_01_A"]["disc_score"] == 5.0
    assert by_id["XAUUSD_OX_01_A"]["disc_ts"] == [1, 2, 3]


def test_load_seen_comp_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen_dir = tmp_path / "seen_comp_keys"
    rep_dir = tmp_path / "wave_reports"
    seen_dir.mkdir()
    rep_dir.mkdir()

    (seen_dir / "SPXUSD.json").write_text(json.dumps(["SPXUSD_COMP_2X_SEED"]), encoding="utf-8")
    (rep_dir / "spxusd_w3_compose_v2_report.json").write_text(
        json.dumps({
            "finalists": [
                {
                    "candidate_id": "SPXUSD_C2_A",
                    "components": [{"candidate_id": "C_Z"}, {"candidate_id": "C_A"}],
                }
            ],
            "top_disc_diagnostic": [
                {
                    "candidate_id": "SPXUSD_C2_B",
                    "components": [{"candidate_id": "C_C"}, {"candidate_id": "C_B"}],
                }
            ],
        }),
        encoding="utf-8",
    )
    (rep_dir / "spxusd_c01_report.json").write_text(
        json.dumps({
            "finalists": [
                {"candidate_id": "SPXUSD_C01_X", "components": [{"candidate_id": "C_2"}, {"candidate_id": "C_1"}]}
            ]
        }),
        encoding="utf-8",
    )
    (rep_dir / "spxusd_ma_swarm_b_report.json").write_text(
        json.dumps({"finalists": [{"candidate_id": "IGNORE_NON_COMPOSE"}]}),
        encoding="utf-8",
    )

    monkeypatch.setattr(d51, "SEEN_COMP_KEYS_DIR", seen_dir)
    monkeypatch.setattr(d51, "V51_WAVE_REPORTS_DIR", rep_dir)

    keys = d51._load_seen_comp_keys("SPXUSD")
    assert keys == sorted([
        "SPXUSD_COMP_2X_SEED",
        "SPXUSD_C2_A",
        "C_A|C_Z",
        "SPXUSD_C2_B",
        "C_B|C_C",
        "SPXUSD_C01_X",
        "C_1|C_2",
    ])


def test_build_v51_rn_seeds_quarantine_tf_dedup_and_caps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    comp_dir = tmp_path / "components_rn"
    rep_dir = tmp_path / "wave_reports"
    comp_dir.mkdir()
    rep_dir.mkdir()
    monkeypatch.setattr(d51, "COMPONENTS_RN_DIR", comp_dir)
    monkeypatch.setattr(d51, "V51_WAVE_REPORTS_DIR", rep_dir)

    # 1. Poisoned holdout/finalist entries must NEVER be surfaced
    swarm_items: List[Dict[str, Any]] = [
        {
            "candidate_id": f"XAU_KX_{i}",
            "family": "KX_01",
            "tf": 60,
            "params": {"mode": f"m_{i}"},
            "diag_score": 10.0 - i * 0.1,
        }
        for i in range(12)
    ]
    # Duplicate (family, tf, mode) should deduplicate
    swarm_items.append({
        "candidate_id": "XAU_KX_DUP",
        "family": "KX_01",
        "tf": 60,
        "params": {"mode": "m_0"},
        "diag_score": 99.0,
    })
    # Below non-stock min_tf=45 -> must drop for XAUUSD
    swarm_items.append({
        "candidate_id": "XAU_TOO_LOW_TF",
        "family": "QX_01",
        "tf": 30,
        "params": {"mode": "fast"},
        "diag_score": 50.0,
    })
    # Invalid family not in FAMILY_NAMES -> must drop
    swarm_items.append({
        "candidate_id": "XAU_CM_BAD",
        "family": "CM_01",
        "tf": 120,
        "params": {"mode": "cm"},
        "diag_score": 50.0,
    })
    (comp_dir / "XAUUSD.json").write_text(json.dumps(swarm_items), encoding="utf-8")

    se_ta_diags = [
        {
            "candidate_id": f"XAU_TA_{i}",
            "family": "TA_01" if i % 2 == 0 else "SE_01",
            "tf": 120,
            "params": {"pa_mode": f"pa_{i}"},
            "diag_score": 5.0 - i * 0.1,
            "disc_15_19": {"ann_return_pct": 0.40, "pf": 1.10},
            "disc_21_26": {"ann_return_pct": 0.45, "pf": 1.05},
        }
        for i in range(10)
    ]
    # Failing top_disc_diagnostic gate (ann <= 0.35 or pf < 1.05) -> must drop
    se_ta_diags.append({
        "candidate_id": "XAU_TA_FAIL_ANN",
        "family": "TA_02",
        "tf": 120,
        "params": {"pa_mode": "fail_ann"},
        "diag_score": 99.0,
        "disc_15_19": {"ann_return_pct": 0.35, "pf": 1.50},
        "disc_21_26": {"ann_return_pct": 1.20, "pf": 1.50},
    })
    se_ta_diags.append({
        "candidate_id": "XAU_TA_FAIL_PF",
        "family": "TA_03",
        "tf": 120,
        "params": {"pa_mode": "fail_pf"},
        "diag_score": 99.0,
        "disc_15_19": {"ann_return_pct": 1.20, "pf": 1.04},
        "disc_21_26": {"ann_return_pct": 1.20, "pf": 1.50},
    })
    (rep_dir / "xauusd_ma_swarm_b_report.json").write_text(
        json.dumps({
            "top_positive_components": [],
            "disc_survivors": [],
            "top_disc_diagnostic": se_ta_diags,
            "finalists": [
                {
                    "candidate_id": "POISON_HOLDOUT_FINALIST",
                    "family": "VX_01",
                    "tf": 120,
                    "params": {"mode": "poison_finalist"},
                    "diag_score": 999.0,
                    "holdout_15_19": {"ann_return_pct": 50.0, "pf": 9.0},
                }
            ],
            "holdout_15_19": {
                "family": "OX_01",
                "tf": 120,
                "params": {"mode": "poison_holdout"},
                "diag_score": 999.0,
            },
        }),
        encoding="utf-8",
    )

    xau_seeds = d51._build_v51_rn_seeds("XAUUSD")
    assert len(xau_seeds) == 18
    swarm_sel = [s for s in xau_seeds if s["family"].startswith(d51._RN_SWARM_PREFIXES)]
    se_ta_sel = [s for s in xau_seeds if s["family"].startswith(("SE_", "TA_"))]
    assert len(swarm_sel) == 10
    assert len(se_ta_sel) == 8
    modes = {s["params"].get("mode") or s["params"].get("pa_mode") for s in xau_seeds}
    assert "fast" not in modes
    assert "cm" not in modes
    assert "fail_ann" not in modes
    assert "fail_pf" not in modes
    assert "poison_finalist" not in modes
    assert "poison_holdout" not in modes

    # Stocks allow tf >= 30 but drop tf < 30
    (comp_dir / "AAPL.json").write_text(
        json.dumps([
            {"family": "OX_01", "tf": 30, "params": {"osc": "ok30"}, "diag_score": 3.0},
            {"family": "OX_01", "tf": 15, "params": {"osc": "drop15"}, "diag_score": 9.0},
        ]),
        encoding="utf-8",
    )
    aapl_seeds = d51._build_v51_rn_seeds("AAPL")
    assert len(aapl_seeds) == 1
    assert aapl_seeds[0]["tf"] == 30
    assert aapl_seeds[0]["params"]["osc"] == "ok30"


@pytest.mark.parametrize(
    "sym,mode,accel,expected_tfs",
    [
        ("XAUUSD", "macro28", "cpu", "60,120,180,240"),
        ("SPXUSD", "micro12", "gpu", "60,120,180,240"),
        ("AAPL", "ma_swarm_b", "cpu", "30,60,120,180,240"),
        ("NVDA", "macro28", "tpu", "30,60,120,180,240"),
        ("SPXUSD", "compose_c1", "cpu", "60,120,180,240"),
        ("SPXUSD", "compose_nt", "cpu", "60,120,180,240"),
        ("SPXUSD", "compose_v2", "cpu", "30,60,120"),
        ("AAPL", "rn_surgical", "cpu", "30,60,120,180,240"),
    ],
)
def test_build_and_validate_kernel_bundle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sym: str,
    mode: str,
    accel: str,
    expected_tfs: str,
) -> None:
    monkeypatch.setattr(d51, "get_instance_info", _fake_instance_info)
    _seed_tmp_payload_dirs(tmp_path, monkeypatch, sym=sym)

    wave_tag = "w3" if mode == "compose_v2" else ("w4" if mode in ("compose_c1", "rn_surgical") else ("w5" if mode == "compose_nt" else ""))
    bundle = d51.build_kernel_bundle(
        6, sym, mode, accel,
        timeframes="30,60,120" if mode == "compose_v2" else "",
        work_root=tmp_path,
        wave_tag=wave_tag,
    )
    assert bundle is not None
    meta = bundle["meta"]
    code = Path(bundle["py_file"]).read_text(encoding="utf-8")

    ast.parse(code)
    assert meta["is_private"] is True
    assert meta["enable_internet"] is False
    assert meta["enable_tpu"] is (accel == "tpu")
    assert meta["enable_gpu"] is (accel == "gpu")
    assert f"devchaudharyyy2/trd-10yr-macro-{sym.lower()}" in meta["dataset_sources"]
    assert "anushkasinghhh01/trd-10yr-code-sync" in meta["dataset_sources"]
    assert "rglob(" in code
    assert "split_10yr_100_100.json" in code or mode in ("macro28", "micro12")
    assert "OPENBLAS_NUM_THREADS" in code
    assert "MKL_NUM_THREADS" in code
    assert "OMP_NUM_THREADS" in code
    assert "v5.0" not in code
    assert f"'{expected_tfs}'" in code or f'"{expected_tfs}"' in code

    cmd_consts = _extract_cmd_list(code)
    if mode in ("macro28", "micro12"):
        assert "ta_edge_sop.four_frontiers.dukascopy_macro_miner" in cmd_consts
        assert cmd_consts[cmd_consts.index("--mode") + 1] == mode
        assert cmd_consts[cmd_consts.index("--workers") + 1] == "2"
        assert cmd_consts[cmd_consts.index("--timeframes") + 1] == expected_tfs
    else:
        assert "ta_edge_sop.symbol_miner_10yr" in cmd_consts
        assert cmd_consts[cmd_consts.index("--symbol") + 1] == sym
        assert cmd_consts[cmd_consts.index("--timeframes") + 1] == expected_tfs
        assert cmd_consts[cmd_consts.index("--max-holdout-finalists") + 1] == "14"
        assert cmd_consts[cmd_consts.index("--target-risk-usd") + 1] == "75.0"
        assert cmd_consts[cmd_consts.index("--workers") + 1] == "16"
        assert cmd_consts[cmd_consts.index("--out-dir") + 1] == "/kaggle/working"
        payloads = _extract_payload_files(code)
        if mode == "ma_swarm_b":
            assert cmd_consts[cmd_consts.index("--family") + 1] == "MA_SWARM_B"
            assert "--families" in cmd_consts
            assert payloads == {}
        elif mode == "compose_c1":
            assert cmd_consts[cmd_consts.index("--family") + 1] == "MA_C1"
            assert "--compose" in cmd_consts
            assert cmd_consts[cmd_consts.index("--report-key") + 1] == "c01"
            assert cmd_consts[cmd_consts.index("--components-file") + 1] == "/tmp/components.json"
            assert len(payloads["/tmp/components.json"]) == 2
        elif mode == "compose_nt":
            assert cmd_consts[cmd_consts.index("--family") + 1] == "MA_NT2"
            assert "--compose" in cmd_consts
            assert cmd_consts[cmd_consts.index("--report-key") + 1] == "c01_notrail"
            assert cmd_consts[cmd_consts.index("--components-file") + 1] == "/tmp/components.json"
            assert cmd_consts[cmd_consts.index("--exclude-comp-keys-file") + 1] == "/tmp/exclude_keys.json"
            assert len(payloads["/tmp/components.json"]) == 2
            assert payloads["/tmp/exclude_keys.json"] == [f"{sym}_COMP_2X_OLD"]
        elif mode == "compose_v2":
            assert cmd_consts[cmd_consts.index("--family") + 1] == "MA_C1_V2"
            assert "--compose-v2" in cmd_consts
            assert cmd_consts[cmd_consts.index("--report-key") + 1] == "compose_v2"
            assert cmd_consts[cmd_consts.index("--components-file") + 1] == "/tmp/components.json"
            assert "trd-v51-w3-compose-v2-spxusd" in meta["id"]
            assert len(payloads["/tmp/components.json"]) == 2
        elif mode == "rn_surgical":
            assert cmd_consts[cmd_consts.index("--family") + 1] == "MA_RN1"
            assert cmd_consts[cmd_consts.index("--surgical-seeds-file") + 1] == "/tmp/seeds.json"
            assert len(payloads["/tmp/seeds.json"]) == 2


def test_skip_insufficient_payload_gracefully(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(d51, "get_instance_info", _fake_instance_info)
    empty_comp = tmp_path / "empty_comp"
    empty_rep = tmp_path / "empty_rep"
    empty_comp.mkdir()
    empty_rep.mkdir()
    (empty_comp / "XAGUSD.json").write_text(
        json.dumps([{"candidate_id": "ONLY_ONE", "family": "OX_01", "tf": 30, "params": {}, "disc_ts": [1]}]),
        encoding="utf-8",
    )
    monkeypatch.setattr(d51, "COMPONENTS_RN_DIR", empty_comp)
    monkeypatch.setattr(d51, "V51_WAVE_REPORTS_DIR", empty_rep)

    push_calls: List[Any] = []
    monkeypatch.setattr(d51, "run_kaggle_cli", lambda *a, **kw: push_calls.append(a))

    for mode in ("compose_c1", "compose_nt", "compose_v2", "rn_surgical"):
        assert d51.build_kernel_bundle(2, "XAGUSD", mode, "cpu", work_root=tmp_path) is None
        targets = [{"iid": 2, "symbol": "XAGUSD", "mode": mode, "accel": "cpu"}]
        assert d51.dry_run_wave(targets, work_root=tmp_path) == []
        res = d51.push_wave(targets, work_root=tmp_path, manifest_path=tmp_path / f"{mode}_m.json")
        assert res == []
    assert push_calls == []


def test_v51_paths_never_reference_v50() -> None:
    assert "v5.0" not in str(d51.V51_WAVE_REPORTS_DIR)
    assert "v5.0" not in str(d51.V51_STRATEGIES_DIR)
    assert str(d51.V51_WAVE_REPORTS_DIR).endswith(str(Path("v5.1") / "wave_reports"))
    assert str(d51.V51_STRATEGIES_DIR).endswith(str(Path("v5.1") / "strategies"))


def test_push_wave_concurrent_and_gpu_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(d51, "get_instance_info", _fake_instance_info)
    calls: List[tuple[int, List[str]]] = []

    def _fake_cli(iid: int, args: List[str], check: bool = False, capture_output: bool = True) -> subprocess.CompletedProcess:
        calls.append((int(iid), list(args)))
        kdir = Path(args[args.index("-p") + 1])
        meta = json.loads((kdir / "kernel-metadata.json").read_text(encoding="utf-8"))
        if meta.get("enable_gpu"):
            return subprocess.CompletedProcess(args, 1, stdout="", stderr="Kernel push error: GPU quota exceeded")
        return subprocess.CompletedProcess(args, 0, stdout="Kernel version 1 successfully pushed", stderr="")

    monkeypatch.setattr(d51, "run_kaggle_cli", _fake_cli)
    targets = [
        {"iid": 2, "symbol": "XAUUSD", "mode": "macro28", "accel": "gpu"},
        {"iid": 6, "symbol": "AAPL", "mode": "ma_swarm_b", "accel": "cpu"},
    ]
    manifest_p = tmp_path / "manifest.json"
    dispatched = d51.push_wave(targets, work_root=tmp_path, manifest_path=manifest_p)
    assert len(dispatched) == 2
    assert all(d["ok"] is True for d in dispatched)
    xau_rec = next(d for d in dispatched if d["symbol"] == "XAUUSD")
    assert xau_rec["accel"] == "cpu"
    assert manifest_p.is_file()


def test_harvest_wave_outputs_to_v51_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest_p = tmp_path / "manifest.json"
    manifest_p.write_text(
        json.dumps({
            "dispatched": [
                {"iid": 6, "symbol": "XAUUSD", "mode": "macro28", "accel": "cpu", "slug": "anushkasinghhh01/trd-v51-macro28-xauusd"},
                {"iid": 3, "symbol": "AAPL", "mode": "ma_swarm_b", "accel": "cpu", "slug": "roboloxo/trd-v51-ma-swarm-b-aapl"},
                {"iid": 2, "symbol": "SPXUSD", "mode": "compose_c1", "accel": "cpu", "slug": "devchaudharyyy2/trd-v51-w4-compose-c1-spxusd"},
                {"iid": 4, "symbol": "HKXHKD", "mode": "compose_nt", "accel": "cpu", "slug": "rohankumarrrrr01/trd-v51-w4-compose-nt-hkxhkd"},
                {"iid": 5, "symbol": "FRXEUR", "mode": "compose_v2", "accel": "cpu", "slug": "hritiknautiyal/trd-v51-w4-compose-v2-frxeur"},
                {"iid": 1, "symbol": "XAGUSD", "mode": "rn_surgical", "accel": "cpu", "slug": "devchaudharyyyy/trd-v51-w4-rn-surgical-xagusd"},
            ]
        }),
        encoding="utf-8",
    )

    def _fake_cli(iid: int, args: List[str], check: bool = False, capture_output: bool = True) -> subprocess.CompletedProcess:
        out_dir = Path(args[args.index("-p") + 1])
        out_dir.mkdir(parents=True, exist_ok=True)
        slug = args[2]
        if "xauusd" in slug:
            rep = {
                "symbol": "XAUUSD",
                "mode": "macro28",
                "tested_configs": 500,
                "disc_survivors_count": 10,
                "holdout_finalists_count": 2,
                "certified_count": 1,
                "elapsed_s": 120.5,
                "finalists": [
                    {"candidate_id": "XAUUSD_CM01_A", "holdout_tier": "STRICT_DEPLOYABLE", "code_str": "# certified xau\n"},
                    {"candidate_id": "XAUUSD_CM02_B", "holdout_tier": "REJECTED", "code_str": "# rejected\n"},
                ],
            }
            (out_dir / "xauusd_macro28_report.json").write_text(json.dumps(rep), encoding="utf-8")
        elif "aapl" in slug:
            rep = {
                "symbol": "AAPL",
                "mode": "ma_swarm_b",
                "tested_configs": 400,
                "disc_survivors_count": 5,
                "holdout_finalists_count": 1,
                "certified_count": 1,
                "elapsed_s": 95.0,
                "finalists": [
                    {"candidate_id": "AAPL_OX01_A", "holdout_tier": "PORTFOLIO_COMPONENT"},
                ],
            }
            (out_dir / "aapl_ma_swarm_b_report.json").write_text(json.dumps(rep), encoding="utf-8")
            (out_dir / "AAPL_OX01_A.py").write_text("# certified aapl from file\n", encoding="utf-8")
        elif "spxusd" in slug:
            rep = {"symbol": "SPXUSD", "tested_configs": 50, "disc_survivors_count": 4, "holdout_finalists_count": 1, "certified_count": 0, "elapsed_s": 12.0, "finalists": []}
            (out_dir / "spxusd_c01_report.json").write_text(json.dumps(rep), encoding="utf-8")
        elif "hkxhkd" in slug:
            rep = {"symbol": "HKXHKD", "tested_configs": 60, "disc_survivors_count": 3, "holdout_finalists_count": 1, "certified_count": 0, "elapsed_s": 14.0, "finalists": []}
            (out_dir / "hkxhkd_c01_notrail_report.json").write_text(json.dumps(rep), encoding="utf-8")
        elif "frxeur" in slug:
            rep = {"symbol": "FRXEUR", "tested_configs": 70, "disc_survivors_count": 2, "holdout_finalists_count": 1, "certified_count": 0, "elapsed_s": 15.0, "finalists": []}
            (out_dir / "nested" / "frxeur_compose_v2_report.json").parent.mkdir(parents=True, exist_ok=True)
            (out_dir / "nested" / "frxeur_compose_v2_report.json").write_text(json.dumps(rep), encoding="utf-8")
        elif "xagusd" in slug:
            rep = {"symbol": "XAGUSD", "tested_configs": 80, "disc_survivors_count": 1, "holdout_finalists_count": 1, "certified_count": 0, "elapsed_s": 16.0, "finalists": []}
            (out_dir / "xagusd_ma_rn1_report.json").write_text(json.dumps(rep), encoding="utf-8")
        return subprocess.CompletedProcess(args, 0, stdout="Downloaded", stderr="")

    monkeypatch.setattr(d51, "run_kaggle_cli", _fake_cli)
    dl_dir = tmp_path / "dl"
    reports_dir = tmp_path / "v5.1" / "wave_reports"
    strategies_dir = tmp_path / "v5.1" / "strategies"

    summary = d51.harvest_wave(
        manifest_path=manifest_p,
        dl_dir=dl_dir,
        reports_dir=reports_dir,
        strategies_dir=strategies_dir,
        wave_tag="w4",
    )
    assert summary["total_reports"] == 6
    assert summary["total_certified"] == 2
    assert (reports_dir / "xauusd_w4_macro28_report.json").is_file()
    assert (reports_dir / "aapl_w4_ma_swarm_b_report.json").is_file()
    assert (reports_dir / "spxusd_w4_compose_c1_report.json").is_file()
    assert (reports_dir / "hkxhkd_w4_compose_nt_report.json").is_file()
    assert (reports_dir / "frxeur_w4_compose_v2_report.json").is_file()
    assert (reports_dir / "xagusd_w4_rn_surgical_report.json").is_file()
    assert (reports_dir / "v51_w4_wave_summary.json").is_file()
    assert (strategies_dir / "XAUUSD" / "XAUUSD_CM01_A.py").is_file()
    assert not (strategies_dir / "XAUUSD" / "XAUUSD_CM02_B.py").exists()
    assert (strategies_dir / "AAPL" / "AAPL_OX01_A.py").is_file()
