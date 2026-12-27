#!/usr/bin/env python3
"""
Fresh Dukascopy Oct 4 – Dec 11, 2026 Distributed Downloader (`scripts/dispatch_fresh_oct_dec_2026.py`)
====================================================================================================
Downloads fresh tick data from Sunday Oct 4, 2026 (next working session after Oct 2, 2026)
through Friday Dec 11, 2026 (10 weeks/symbol, 270 total weeks across all 27 active symbols):
  - FX (14): AUDCAD, AUDJPY, AUDNZD, AUDUSD, EURGBP, EURJPY, EURNZD, EURUSD,
             GBPCHF, GBPJPY, GBPUSD, NZDCAD, USDCAD, USDCHF
  - MACRO (13): BCOUSD, WTIUSD, NGASUSD, XAUUSD, XAGUSD, UKXGBP, FRXEUR, HKXHKD,
                SPXUSD, AAPL, MSFT, NVDA, TSLA
  (Strictly excludes USDJPY and USATECHIDXUSD.)

Stores output in a separate Google Drive vault:
  - `gdrive:DUKASCOPY_FRESH_OCT_DEC_2026/FX/<SYM>/era_2026_10_12/week_001..010.parquet`
  - `gdrive:DUKASCOPY_FRESH_OCT_DEC_2026/MACRO/<SYM>/era_2026_10_12/week_001..010.parquet`

Uses our 20-slot distributed Kaggle K2..K5 system (K2=5, K3=5, K4=5, K5=5; K1 kept offline-free)
with autonomous self-pulling `_claims/` inside every VM and continuous local monitoring/logging.
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import lzma
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import traceback
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ta_edge_sop.four_frontiers.dukascopy_macro_downloader import (  # noqa: E402
    MACRO_SPECS,
    EraWindow,
    MacroSymbolSpec,
    iter_era_week_starts,
)
from ta_edge_sop.kaggle_accounts import (  # noqa: E402
    CODE_SYNC_SLUG,
    get_instance_info,
    run_kaggle_cli,
)
from ta_edge_sop.lib.kaggle_wave import sync_all_accounts  # noqa: E402

FRESH_GDRIVE_VAULT = "gdrive:DUKASCOPY_FRESH_OCT_DEC_2026"
FRESH_ERA = EraWindow("era_2026_10_12", "2026-10-04", "2026-12-11")
WORK_ROOT = ROOT_DIR / "scratch" / "fresh_oct_dec_2026"
STATE_PATH = WORK_ROOT / "fresh_state.json"
PROGRESS_LOG_PATH = WORK_ROOT / "fresh_progress.log"
HISTORY_JSONL_PATH = WORK_ROOT / "progress_history.jsonl"

SLOT_CAPACITY: Dict[int, int] = {2: 5, 3: 5, 4: 5, 5: 5, 6: 5}
_WEEK_FILE_RE = re.compile(r"^week_(\d+)\.parquet$")

FX_14_SYMBOLS: Tuple[str, ...] = (
    "AUDCAD", "AUDJPY", "AUDNZD", "AUDUSD",
    "EURGBP", "EURJPY", "EURNZD", "EURUSD",
    "GBPCHF", "GBPJPY", "GBPUSD",
    "NZDCAD", "USDCAD", "USDCHF",
)


def build_fresh_specs() -> Dict[str, Tuple[str, MacroSymbolSpec]]:
    """Return {sym: (group_dir ['FX'|'MACRO'], MacroSymbolSpec)} for all 27 active symbols."""
    specs: Dict[str, Tuple[str, MacroSymbolSpec]] = {}
    for sym in FX_14_SYMBOLS:
        is_jpy = sym.endswith("JPY")
        specs[sym] = (
            "FX",
            MacroSymbolSpec(
                symbol=sym,
                dukascopy_symbol=sym,
                asset_class="FX",
                preferred_scale=1000 if is_jpy else 100000,
                expected_price_range=(50.0, 250.0) if is_jpy else (0.35, 3.0),
                skip_last_2yr=False,
                eras=(FRESH_ERA, FRESH_ERA),
                description=f"FX {sym}",
            ),
        )
    for sym, mspec in MACRO_SPECS.items():
        specs[sym] = (
            "MACRO",
            MacroSymbolSpec(
                symbol=mspec.symbol,
                dukascopy_symbol=mspec.dukascopy_symbol,
                asset_class=mspec.asset_class,
                preferred_scale=mspec.preferred_scale,
                expected_price_range=mspec.expected_price_range,
                skip_last_2yr=False,
                eras=(FRESH_ERA, FRESH_ERA),
                description=mspec.description,
            ),
        )
    return specs


FRESH_WORKER_TEMPLATE = r'''#!/usr/bin/env python3
"""Fresh Oct-Dec 2026 Autonomous Dukascopy Worker: __JOB_TAG__"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import base64
from datetime import datetime, timezone
import json
import lzma
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile

RCLONE_B64 = "__RCLONE_B64__"
INIT_SYMBOLS = __INIT_SYMBOLS__
GDRIVE_DIR = "__GDRIVE_DIR__"
JOB_TAG = "__JOB_TAG__"
ERA_KEY = "era_2026_10_12"
START_DATE = "2026-10-04"
END_DATE = "2026-12-11"
CLAIM_TTL_SEC = 5400.0
_WK_RE = re.compile(r"^week_(\d+)\.parquet$")


def _locate_code_sync() -> Path:
    k_in = Path("/kaggle/input")
    for p in k_in.iterdir():
        if "trd-10yr-code-sync" in p.name or (p / "ta_edge_sop").exists():
            return p
    for p in k_in.rglob("ta_edge_sop"):
        if p.is_dir():
            return p.parent
    raise FileNotFoundError("Could not locate trd-10yr-code-sync under /kaggle/input")


def _ensure_rclone() -> None:
    if not shutil.which("rclone"):
        subprocess.run(["bash", "-c", "curl -fsSL https://rclone.org/install.sh | sudo bash"], check=False)
    if not shutil.which("rclone"):
        bin_dir = Path("/tmp/bin")
        bin_dir.mkdir(parents=True, exist_ok=True)
        rc_bin = bin_dir / "rclone"
        url = "https://github.com/rclone/rclone/releases/download/v1.76.0/rclone-v1.76.0-linux-amd64.zip"
        zip_p = bin_dir / "rclone.zip"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            zip_p.write_bytes(resp.read())
        with zipfile.ZipFile(zip_p, "r") as zf:
            for name in zf.namelist():
                if name.endswith("/rclone"):
                    rc_bin.write_bytes(zf.read(name))
                    os.chmod(rc_bin, 0o755)
                    break
        zip_p.unlink(missing_ok=True)
        os.environ["PATH"] = f"{bin_dir}:{os.environ.get('PATH', '')}"
    if not shutil.which("rclone"):
        raise RuntimeError("Failed to install rclone on Kaggle worker")
    rc_dir = Path.home() / ".config" / "rclone"
    rc_dir.mkdir(parents=True, exist_ok=True)
    (rc_dir / "rclone.conf").write_bytes(lzma.decompress(base64.b64decode(RCLONE_B64)))


def _scan_vault_and_claims(all_syms: set[str]) -> tuple[dict, dict]:
    present: dict = {}
    claims: dict = {}
    now_ep = time.time()
    for args in (
        ["rclone", "lsf", GDRIVE_DIR, "-R", "--files-only", "--fast-list"],
        ["rclone", "lsf", GDRIVE_DIR, "-R", "--files-only"],
    ):
        r = subprocess.run(args, capture_output=True, text=True, timeout=120, check=False)
        if r.returncode != 0:
            continue
        for raw in (r.stdout or "").splitlines():
            ln = raw.strip().replace("\\", "/")
            if not ln:
                continue
            if ln.startswith("_claims/"):
                fn = ln.split("/", 1)[1]
                if not fn.endswith(".json"):
                    continue
                parts = fn[:-5].split("__")
                if len(parts) != 3:
                    continue
                sym, owner, ep_s = parts
                try:
                    ep = int(ep_s)
                except Exception:
                    continue
                if (now_ep - ep) <= CLAIM_TTL_SEC:
                    claims.setdefault(sym, []).append((owner, ep, ln))
                continue
            if ln.startswith("_logs/"):
                continue
            parts = ln.split("/")
            if len(parts) != 4:
                continue
            _grp, sym, era_k, fname = parts
            if sym not in all_syms or era_k != ERA_KEY:
                continue
            m = _WK_RE.match(fname)
            if m:
                present.setdefault(sym, set()).add(int(m.group(1)))
        return present, claims
    return present, claims


def _delete_remote_file(rel_path: str) -> None:
    if rel_path:
        subprocess.run(["rclone", "deletefile", f"{GDRIVE_DIR}/{rel_path}"], capture_output=True, timeout=30, check=False)


def _download_symbol_fresh(sym: str, grp: str, spec, dl_mod, week_starts: list, tag: str) -> list[int]:
    out_dir = Path("/tmp/fresh_stage") / grp / sym / ERA_KEY
    out_dir.mkdir(parents=True, exist_ok=True)
    remote_era = f"{GDRIVE_DIR}/{grp}/{sym}/{ERA_KEY}"
    remote_existing = dl_mod._rclone_list_existing(remote_era)
    empty_wks: list[int] = []

    for idx, wk_start in enumerate(week_starts, start=1):
        fname = f"week_{idx:03d}.parquet"
        if fname in remote_existing:
            continue
        pq_path = out_dir / fname
        res = dl_mod.download_week_to_parquet(
            spec=spec,
            week_start_utc=wk_start,
            out_path=pq_path,
            max_workers=2,
            overwrite=False,
            min_interval_s=0.18,
        )
        st = str(res["status"])
        if st == "written":
            if dl_mod._rclone_copyto(pq_path, f"{remote_era}/{fname}"):
                pq_path.unlink(missing_ok=True)
        elif st == "empty":
            empty_wks.append(idx)
        print(f"[FRESH {tag} {grp}/{sym} {fname}] status={st} ticks={res.get('ticks', 0)}", flush=True)
    return empty_wks


def main() -> None:
    vm_start = time.monotonic()
    _ensure_rclone()
    code_src = _locate_code_sync()
    work_repo = Path("/tmp/repo")
    if work_repo.exists():
        shutil.rmtree(work_repo, ignore_errors=True)
    shutil.copytree(code_src, work_repo)
    os.chdir(work_repo)
    sys.path.insert(0, str(work_repo))

    import ta_edge_sop.four_frontiers.dukascopy_macro_downloader as dl_mod
    from scripts.dispatch_fresh_oct_dec_2026 import FRESH_ERA, build_fresh_specs

    specs = build_fresh_specs()
    week_starts = dl_mod.iter_era_week_starts(FRESH_ERA)
    expected_n = len(week_starts)
    all_syms = set(specs.keys())
    session_done: set[str] = set()

    # 1) Initial assigned symbol(s)
    for sym in INIT_SYMBOLS:
        grp, spec = specs[sym]
        ep = int(time.time())
        rel0 = f"_claims/{sym}__{JOB_TAG}__{ep}.json"
        lc0 = Path("/tmp/claim_init.json")
        lc0.write_text(json.dumps({"owner": JOB_TAG, "sym": sym, "ts": ep}), encoding="utf-8")
        subprocess.run(["rclone", "copyto", str(lc0), f"{GDRIVE_DIR}/{rel0}"], capture_output=True, check=False)
        try:
            _download_symbol_fresh(sym, grp, spec, dl_mod, week_starts, JOB_TAG)
            session_done.add(sym)
        finally:
            _delete_remote_file(rel0)

    # 2) Self-pull any remaining incomplete symbols across all 27
    round_i = 0
    while (time.monotonic() - vm_start) < 6.0 * 3600.0:
        round_i += 1
        present, claims = _scan_vault_and_claims(all_syms)
        candidates = [
            s for s in sorted(all_syms)
            if s not in session_done and len(present.get(s, set())) < expected_n and not claims.get(s)
        ]
        if not candidates:
            break
        sym = candidates[0]
        grp, spec = specs[sym]
        ep = int(time.time())
        owner = f"{JOB_TAG}_c{round_i}"
        rel_c = f"_claims/{sym}__{owner}__{ep}.json"
        lc = Path(f"/tmp/claim_{round_i}.json")
        lc.write_text(json.dumps({"owner": owner, "sym": sym, "ts": ep}), encoding="utf-8")
        subprocess.run(["rclone", "copyto", str(lc), f"{GDRIVE_DIR}/{rel_c}"], capture_output=True, check=False)
        time.sleep(random.uniform(1.0, 2.2))
        _, claims_after = _scan_vault_and_claims(all_syms)
        conflict = any(
            (co != owner and (cep, co) < (ep, owner))
            for co, cep, _crel in claims_after.get(sym, [])
        )
        if conflict:
            _delete_remote_file(rel_c)
            continue
        try:
            _download_symbol_fresh(sym, grp, spec, dl_mod, week_starts, owner)
            session_done.add(sym)
        finally:
            _delete_remote_file(rel_c)

    print(f"[FRESH WORKER COMPLETE {JOB_TAG}] done_syms={sorted(session_done)}", flush=True)


if __name__ == "__main__":
    main()
'''


def _find_rclone() -> str:
    rc = shutil.which("rclone")
    if rc:
        return rc
    winget_root = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
    if winget_root.exists():
        for hit in winget_root.rglob("rclone.exe"):
            return str(hit)
    raise FileNotFoundError("rclone executable not found")


def _encode_rclone_conf() -> str:
    appdata = Path(os.environ.get("APPDATA", "")) / "rclone" / "rclone.conf"
    home_rc = Path.home() / ".config" / "rclone" / "rclone.conf"
    rc_p = appdata if appdata.exists() else home_rc
    if not rc_p.exists():
        raise FileNotFoundError(f"Missing rclone.conf at {appdata} or {home_rc}")
    return base64.b64encode(lzma.compress(rc_p.read_bytes())).decode("ascii")


def _build_initial_20_slot_assignments(specs: Dict[str, Tuple[str, MacroSymbolSpec]]) -> List[Tuple[int, int, str, List[str]]]:
    syms = list(specs.keys())  # 27 symbols: 14 FX + 13 MACRO
    slot_list: List[Tuple[int, int, str]] = []
    for iid in sorted(SLOT_CAPACITY.keys()):
        for idx in range(SLOT_CAPACITY[iid]):
            slot_list.append((iid, idx, f"k{iid}_s{idx}"))
    buckets: List[List[str]] = [[] for _ in slot_list]
    for i, sym in enumerate(syms):
        buckets[i % len(slot_list)].append(sym)
    return [(iid, idx, sk, buckets[i]) for i, (iid, idx, sk) in enumerate(slot_list)]


def push_all_20_slots(dry_run: bool = False, do_sync: bool = True) -> None:
    specs = build_fresh_specs()
    expected_w = len(iter_era_week_starts(FRESH_ERA))
    assignments = _build_initial_20_slot_assignments(specs)
    print(
        f"[FRESH PLAN] {len(specs)} symbols x {expected_w} weeks ({FRESH_ERA.start_date}..{FRESH_ERA.end_date}) "
        f"= {len(specs) * expected_w} total weeks -> {FRESH_GDRIVE_VAULT}/{{FX,MACRO}}/ across 20 slots (K2..K5)",
        flush=True,
    )
    if dry_run:
        for iid, idx, sk, syms in assignments:
            print(f"  [DRY-RUN K{iid} {sk}] {','.join(syms)} ({len(syms) * expected_w}w)", flush=True)
        return

    if do_sync:
        rc = sync_all_accounts([1, 2, 3, 4, 5])
        if rc != 0:
            raise RuntimeError(f"Code sync failed with exit code {rc}")

    rc_b64 = _encode_rclone_conf()
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    slots_state: Dict[str, Any] = {}

    def _push_one(item: Tuple[int, int, str, List[str]]) -> Tuple[str, Dict[str, Any]]:
        iid, idx, sk, syms = item
        user = str(get_instance_info(iid)["username"])
        slug = f"{user}/trd-fresh-octdec26-{sk.replace('_', '-')}"
        title = f"TRD Fresh OctDec26 {sk.upper().replace('_', ' ')}"
        kdir = WORK_ROOT / f"fresh_{sk}"
        kdir.mkdir(parents=True, exist_ok=True)
        py_name = f"fresh_{sk}.py"
        code = (
            FRESH_WORKER_TEMPLATE
            .replace("__RCLONE_B64__", rc_b64)
            .replace("__INIT_SYMBOLS__", json.dumps(syms))
            .replace("__GDRIVE_DIR__", FRESH_GDRIVE_VAULT)
            .replace("__JOB_TAG__", sk)
        )
        (kdir / py_name).write_text(code, encoding="utf-8")
        meta = {
            "id": slug,
            "title": title,
            "code_file": py_name,
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": False,
            "enable_tpu": False,
            "enable_internet": True,
            "dataset_sources": [f"{user}/{CODE_SYNC_SLUG}"],
            "competition_sources": [],
            "kernel_sources": [],
        }
        (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        r = run_kaggle_cli(iid, ["kernels", "push", "-p", str(kdir)], check=False, capture_output=True)
        out = ((r.stdout or "") + "\n" + (r.stderr or "")).strip()
        ok = (r.returncode == 0) and ("kernel push error" not in out.lower()) and ("error:" not in out.lower())
        print(f"[PUSH K{iid} {sk:<6s}] ok={ok} syms={','.join(syms)} | {out}", flush=True)
        return sk, {
            "iid": iid,
            "idx": idx,
            "slug": slug,
            "symbols": syms,
            "ok": ok,
            "pushed_at_utc": datetime.now(timezone.utc).isoformat(),
        }

    with ThreadPoolExecutor(max_workers=8) as pool:
        for sk, rec in pool.map(_push_one, assignments):
            slots_state[sk] = rec

    state = {"round": 0, "started_at_epoch": time.time(), "slots": slots_state}
    STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")
    print(f"[FRESH DISPATCHED] {sum(1 for v in slots_state.values() if v['ok'])}/{len(slots_state)} -> {STATE_PATH}", flush=True)


def _scan_fresh_vault(rc_bin: str, all_syms: Set[str]) -> Optional[Dict[str, Set[int]]]:
    for cmd in (
        [rc_bin, "lsf", FRESH_GDRIVE_VAULT, "-R", "--files-only", "--no-check-certificate", "--fast-list"],
        [rc_bin, "lsf", FRESH_GDRIVE_VAULT, "-R", "--files-only", "--no-check-certificate"],
    ):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
            if r.returncode == 0:
                present: Dict[str, Set[int]] = {}
                for raw in (r.stdout or "").splitlines():
                    ln = raw.strip().replace("\\", "/")
                    if not ln or ln.startswith("_"):
                        continue
                    parts = ln.split("/")
                    if len(parts) != 4:
                        continue
                    _grp, sym, era_k, fname = parts
                    if sym in all_syms and era_k == FRESH_ERA.key:
                        m = _WEEK_FILE_RE.match(fname)
                        if m:
                            present.setdefault(sym, set()).add(int(m.group(1)))
                return present
        except Exception:
            pass
    return None


def monitor_once(rc_bin: str) -> bool:
    specs = build_fresh_specs()
    expected_w = len(iter_era_week_starts(FRESH_ERA))
    total_planned = len(specs) * expected_w
    present = _scan_fresh_vault(rc_bin, set(specs.keys()))
    if present is None:
        print(f"[{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S UTC}] rclone scan failed — will retry", flush=True)
        return False

    state = json.loads(STATE_PATH.read_text(encoding="utf-8")) if STATE_PATH.exists() else {"round": 0, "slots": {}}
    state["round"] = int(state.get("round", 0)) + 1
    total_present = sum(len(present.get(s, set())) for s in specs)
    missing = total_planned - total_present

    def _chk(sk: str) -> Tuple[str, str]:
        rec = state["slots"][sk]
        r = run_kaggle_cli(int(rec["iid"]), ["kernels", "status", str(rec["slug"])], check=False, capture_output=True)
        out = (r.stdout or r.stderr or "").strip()
        return sk, out

    slot_keys = list(state.get("slots", {}).keys())
    busy = 0
    if slot_keys:
        with ThreadPoolExecutor(max_workers=8) as pool:
            for _sk, out in pool.map(_chk, slot_keys):
                if "RUNNING" in out.upper() or "QUEUED" in out.upper():
                    busy += 1

    pct = 100.0 * total_present / max(total_planned, 1)
    line = (
        f"[{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S UTC}] [ROUND {state['round']}] "
        f"FRESH={total_present}/{total_planned} ({pct:.1f}%) | Missing={missing} | BusySlots={busy}/{len(slot_keys)}"
    )
    print(line, flush=True)
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    with PROGRESS_LOG_PATH.open("a", encoding="utf-8") as lf:
        lf.write(line + "\n")
        for sym in specs:
            got = len(present.get(sym, set()))
            if got < expected_w:
                lf.write(f"  {sym:<8s}: {got}/{expected_w}\n")
    STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")
    return missing == 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Distributed Fresh Oct 4 – Dec 11, 2026 Dukascopy Downloader.")
    parser.add_argument("--dry-run", action="store_true", help="Preview 20-slot plan without pushing.")
    parser.add_argument("--push", action="store_true", help="Sync code and push all 20 slots across K2..K5.")
    parser.add_argument("--no-sync", action="store_true", help="Skip trd-10yr-code-sync before pushing.")
    parser.add_argument("--status", action="store_true", help="Run a single Drive + Kaggle status check.")
    parser.add_argument("--monitor", action="store_true", help="Continuously monitor & log until complete.")
    parser.add_argument("--interval-sec", type=int, default=120, help="Monitor poll interval in seconds (default: 120).")
    args = parser.parse_args()

    if args.dry_run or args.push:
        push_all_20_slots(dry_run=bool(args.dry_run), do_sync=not args.no_sync)
        if args.dry_run:
            return
    if args.status or args.monitor:
        rc_bin = _find_rclone()
        while True:
            try:
                done = monitor_once(rc_bin)
                if done or args.status:
                    break
            except Exception:
                traceback.print_exc()
                if args.status:
                    raise
            time.sleep(max(30, int(args.interval_sec)))


if __name__ == "__main__":
    main()
