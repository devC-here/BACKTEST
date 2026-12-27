#!/usr/bin/env python3
"""
Macro & Equity 10-Year Auto-Rebalancing Work Distributor & Progress Logger
(`scripts/monitor_macro_autobalance.py`)
==========================================================================
Continuously monitors all Kaggle accounts (K1..K5) and Google Drive
(`gdrive:TRD_10YR_MACRO_VAULT/`) across all 13 non-FX symbols (26 eras, 6,857 planned weeks):
  - Seeds from the live Batch 1 `dispatch_macro_gdrive_chunks.BATCH1_JOBS` without disrupting
    any RUNNING Batch 1 kernel.
  - Scans `gdrive:TRD_10YR_MACRO_VAULT` recursively via `rclone lsf` every cycle.
  - Tracks slot completions (`COMPLETE`), detects confirmed empty/holiday weeks (>= 2 empty runs),
    and auto-detects per-account concurrent session limits (e.g., `K5=1` vs `K5=5`).
  - Dynamically assigns free slots to unclaimed missing weeks (max 120w/chunk) with active-symbol
    priority and tail-splitting fallback, pushing reusable per-slot kernels.
  - Emits continuous human-readable logs (`autobalance_progress.log`) + structured JSONL telemetry
    (`progress_history.jsonl`) + atomic state persistence (`macro_autobalance_state.json`).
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

from scripts.dispatch_macro_gdrive_chunks import (  # noqa: E402
    BATCH1_JOBS,
    GDRIVE_VAULT,
    WORK_ROOT,
)
from ta_edge_sop.four_frontiers.dukascopy_macro_downloader import (  # noqa: E402
    MACRO_SPECS,
    _parse_weeks_arg,
    iter_era_week_starts,
)
from ta_edge_sop.kaggle_accounts import (  # noqa: E402
    CODE_SYNC_SLUG,
    get_instance_info,
    run_kaggle_cli,
)
from ta_edge_sop.lib.kaggle_wave import sync_all_accounts  # noqa: E402

STATE_PATH = WORK_ROOT / "macro_autobalance_state.json"
PROGRESS_LOG_PATH = WORK_ROOT / "autobalance_progress.log"
HISTORY_JSONL_PATH = WORK_ROOT / "progress_history.jsonl"
PUBLISHED_PATH = WORK_ROOT / "published_datasets.json"

SLOT_CAPACITY: Dict[int, int] = {1: 0, 2: 5, 3: 5, 4: 5, 5: 5}
MAX_WEEKS_PER_CHUNK = 120
_WEEK_FILE_RE = re.compile(r"^week_(\d+)\.parquet$")

AUTO_WORKER_TEMPLATE = r'''#!/usr/bin/env python3
"""Autonomous Self-Rebalancing Dukascopy Macro Worker: __JOB_TAG__ (__SYMBOL__ __ERA__ __WEEKS__)"""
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
SYMBOL = "__SYMBOL__"
ERA = "__ERA__"
WEEKS = "__WEEKS__"
GDRIVE_DIR = "__GDRIVE_DIR__"
JOB_TAG = "__JOB_TAG__"
VM_WALL_CAP_SEC = 10.0 * 3600.0
CLAIM_TTL_SEC = 9000.0
AUTO_CHUNK_WEEKS = 60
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
        subprocess.run(
            ["bash", "-c", "curl -fsSL https://rclone.org/install.sh | sudo bash"],
            check=False,
        )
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


def _scan_vault_and_claims(macro_specs: dict) -> tuple[dict, dict]:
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
                stem = fn[:-5]
                parts = stem.split("__")
                if len(parts) != 5:
                    continue
                sym, era_k, rng_s, owner, ep_s = parts
                try:
                    w0_s, w1_s = rng_s.split("_", 1)
                    w0, w1, ep = int(w0_s), int(w1_s), int(ep_s)
                except Exception:
                    continue
                if (now_ep - ep) <= CLAIM_TTL_SEC:
                    claims.setdefault((sym, era_k), []).append((w0, w1, owner, ep, ln))
                continue
            if ln.startswith("_logs/"):
                continue
            parts = ln.split("/")
            if len(parts) != 3:
                continue
            sym, era_k, fname = parts
            if sym not in macro_specs:
                continue
            m = _WK_RE.match(fname)
            if m:
                present.setdefault((sym, era_k), set()).add(int(m.group(1)))
        return present, claims
    return present, claims


def _delete_remote_file(rel_path: str) -> None:
    if not rel_path:
        return
    subprocess.run(
        ["rclone", "deletefile", f"{GDRIVE_DIR}/{rel_path}"],
        capture_output=True, text=True, timeout=30, check=False,
    )


def _claim_next_chunk(planned_map: dict, macro_specs: dict, session_skip: dict, round_idx: int) -> tuple[str, str, list[int], str] | None:
    present, claims = _scan_vault_and_claims(macro_specs)
    sym_present = {s: 0 for s in macro_specs}
    sym_planned = {s: 0 for s in macro_specs}
    unclaimed_by_se: dict = {}

    for (sym, era_k), planned in planned_map.items():
        pres = present.get((sym, era_k), set())
        sym_present[sym] += len(pres)
        sym_planned[sym] += len(planned)
        claimed_wks: set[int] = set()
        for w0, w1, _owner, _ep, _rel in claims.get((sym, era_k), []):
            claimed_wks.update(range(w0, w1 + 1))
        skipped = session_skip.get((sym, era_k), set())
        uncl = [w for w in planned if w not in pres and w not in claimed_wks and w not in skipped]
        if uncl:
            unclaimed_by_se[(sym, era_k)] = uncl

    if not unclaimed_by_se:
        return None

    # Sort candidate (sym, era) by active-symbol momentum + unclaimed count, pick top with random tie-break among close ones
    scored = []
    for (sym, era_k), uncl in unclaimed_by_se.items():
        has_mom = (0 < sym_present[sym] < sym_planned[sym]) or bool(claims.get((sym, era_k)))
        score = (1000 if has_mom else 0) + len(uncl)
        scored.append((score, sym, era_k, uncl))
    scored.sort(key=lambda x: -x[0])

    for _score, sym, era_k, uncl in scored[:5]:
        chunk = uncl[:AUTO_CHUNK_WEEKS]
        w0, w1 = chunk[0], chunk[-1]
        ep = int(time.time())
        owner = f"{JOB_TAG}_c{round_idx}"
        rel_claim = f"_claims/{sym}__{era_k}__{w0:03d}_{w1:03d}__{owner}__{ep}.json"
        local_claim = Path("/tmp") / f"claim_{round_idx}.json"
        local_claim.write_text(
            json.dumps({"owner": owner, "symbol": sym, "era": era_k, "w0": w0, "w1": w1, "ts": ep}),
            encoding="utf-8",
        )
        up = subprocess.run(
            ["rclone", "copyto", str(local_claim), f"{GDRIVE_DIR}/{rel_claim}"],
            capture_output=True, text=True, timeout=45, check=False,
        )
        if up.returncode != 0:
            continue
        time.sleep(random.uniform(1.2, 2.8))
        _, claims_after = _scan_vault_and_claims(macro_specs)
        # Check for overlapping claim by an earlier/lower-tag owner
        conflict = False
        for cw0, cw1, c_owner, c_ep, _crel in claims_after.get((sym, era_k), []):
            if c_owner == owner:
                continue
            if not (cw1 < w0 or cw0 > w1):
                if (c_ep, c_owner) < (ep, owner):
                    conflict = True
                    break
        if conflict:
            _delete_remote_file(rel_claim)
            continue
        return sym, era_k, chunk, rel_claim
    return None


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

    from ta_edge_sop.four_frontiers.dukascopy_macro_downloader import (
        MACRO_SPECS,
        _parse_weeks_arg,
        download_symbol_to_dir,
        iter_era_week_starts,
    )

    planned_map = {}
    for sym, spec in MACRO_SPECS.items():
        for era in spec.eras:
            planned_map[(sym, era.key)] = list(range(1, len(iter_era_week_starts(era)) + 1))

    session_skip: dict = {}
    wk_set = sorted(_parse_weeks_arg(WEEKS) or set())
    if wk_set:
        ep = int(time.time())
        rel0 = f"_claims/{SYMBOL}__{ERA}__{wk_set[0]:03d}_{wk_set[-1]:03d}__{JOB_TAG}__{ep}.json"
        lc0 = Path("/tmp/claim_0.json")
        lc0.write_text(json.dumps({"owner": JOB_TAG, "symbol": SYMBOL, "era": ERA, "ts": ep}), encoding="utf-8")
        subprocess.run(["rclone", "copyto", str(lc0), f"{GDRIVE_DIR}/{rel0}"], capture_output=True, check=False)
        try:
            res = download_symbol_to_dir(
                symbol=SYMBOL,
                out_dir=Path("/tmp/macro_chunk") / SYMBOL,
                eras=[ERA],
                max_workers=2,
                overwrite=False,
                manifest_only=False,
                min_interval_s=0.18,
                weeks=wk_set,
                gdrive_dir=GDRIVE_DIR,
                job_tag=JOB_TAG,
                log_every=5,
            )
            ew = res.get("eras", {}).get(ERA, {}).get("empty_weeks", [])
            if ew:
                session_skip.setdefault((SYMBOL, ERA), set()).update(ew)
            print(json.dumps(res, indent=2), flush=True)
        finally:
            _delete_remote_file(rel0)

    # Autonomous self-pulling loop inside the same Kaggle VM up to 10h wall limit
    round_idx = 0
    while (time.monotonic() - vm_start) < VM_WALL_CAP_SEC:
        round_idx += 1
        pick = _claim_next_chunk(planned_map, MACRO_SPECS, session_skip, round_idx)
        if pick is None:
            print(f"[VM COMPLETE {JOB_TAG}] No remaining unclaimed weeks across all 13 symbols.", flush=True)
            break
        sym, era_k, chunk_wks, rel_claim = pick
        sub_tag = f"{JOB_TAG}_c{round_idx}"
        print(
            f"[SELF-PULL {datetime.now(timezone.utc).strftime('%H:%M:%S')} {sub_tag}] "
            f"Claimed {sym}/{era_k} weeks={chunk_wks[0]}-{chunk_wks[-1]} ({len(chunk_wks)}w)",
            flush=True,
        )
        try:
            res = download_symbol_to_dir(
                symbol=sym,
                out_dir=Path("/tmp/macro_chunk") / sym,
                eras=[era_k],
                max_workers=2,
                overwrite=False,
                manifest_only=False,
                min_interval_s=0.18,
                weeks=chunk_wks,
                gdrive_dir=GDRIVE_DIR,
                job_tag=sub_tag,
                log_every=5,
            )
            ew = res.get("eras", {}).get(era_k, {}).get("empty_weeks", [])
            if ew:
                session_skip.setdefault((sym, era_k), set()).update(ew)
            print(json.dumps(res, indent=2), flush=True)
        finally:
            _delete_remote_file(rel_claim)


if __name__ == "__main__":
    main()
'''

PACKER_WORKER_TEMPLATE = r'''#!/usr/bin/env python3
"""Cloud Kaggle Dataset Packer & Canonical Formatter: __PENDING_SYMS__"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import base64
from datetime import datetime, timezone
import json
import lzma
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request
import zipfile

RCLONE_B64 = "__RCLONE_B64__"
INSTANCES_B64 = "__INSTANCES_B64__"
K2_TOKEN_B64 = "__K2_TOKEN_B64__"
GDRIVE_DIR = "__GDRIVE_DIR__"
PENDING_SYMS = __PENDING_SYMS__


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
    rc_dir = Path.home() / ".config" / "rclone"
    rc_dir.mkdir(parents=True, exist_ok=True)
    (rc_dir / "rclone.conf").write_bytes(lzma.decompress(base64.b64decode(RCLONE_B64)))


def _setup_kaggle_creds() -> None:
    kdir = Path.home() / ".kaggle"
    kdir.mkdir(parents=True, exist_ok=True)
    tok_p = kdir / "k2_token.txt"
    tok_p.write_bytes(lzma.decompress(base64.b64decode(K2_TOKEN_B64)))
    os.chmod(tok_p, 0o600)
    inst = json.loads(lzma.decompress(base64.b64decode(INSTANCES_B64)).decode("utf-8"))
    inst["2"]["token_file"] = str(tok_p)
    inst_p = kdir / "instances.json"
    inst_p.write_text(json.dumps(inst, indent=2), encoding="utf-8")
    os.chmod(inst_p, 0o600)


def main() -> None:
    _ensure_rclone()
    _setup_kaggle_creds()
    code_src = _locate_code_sync()
    work_repo = Path("/tmp/repo")
    if work_repo.exists():
        shutil.rmtree(work_repo, ignore_errors=True)
    shutil.copytree(code_src, work_repo)
    os.chdir(work_repo)
    sys.path.insert(0, str(work_repo))

    from scripts.pack_macro_datasets import pack_and_distribute

    remote_pub = f"{GDRIVE_DIR}/_logs/published_datasets.json"
    local_pub = Path("/tmp/published_datasets.json")
    subprocess.run(["rclone", "copyto", remote_pub, str(local_pub)], capture_output=True, check=False)
    pub = json.loads(local_pub.read_text(encoding="utf-8")) if local_pub.exists() else {}

    res = pack_and_distribute(PENDING_SYMS, [1, 2, 3, 4, 5], hub_iid=2, keep_local=False, skip_verify=True)
    for sym, info in res.items():
        if info.get("all_ok"):
            pub[sym] = {
                "format": "trd_10yr_shard_with_disc_m15",
                "slug": f"devchaudharyyy2/trd-10yr-macro-{sym.lower()}",
                "shared_accounts": [1, 2, 3, 4, 5],
                "disc_m15": info.get("audit", {}).get("disc_m15", {}),
                "published_at_utc": datetime.now(timezone.utc).isoformat(),
            }
    local_pub.write_text(json.dumps(pub, indent=2), encoding="utf-8")
    subprocess.run(["rclone", "copyto", str(local_pub), remote_pub], check=True)
    print(f"[CLOUD PACKER DONE] published={sorted(pub.keys())}", flush=True)


if __name__ == "__main__":
    main()
'''


def _build_planned_map() -> Dict[Tuple[str, str], List[int]]:
    planned: Dict[Tuple[str, str], List[int]] = {}
    for sym, spec in MACRO_SPECS.items():
        for era in spec.eras:
            n = len(iter_era_week_starts(era))
            planned[(sym, era.key)] = list(range(1, n + 1))
    return planned


def _compress_weeks_ranges(weeks: List[int]) -> str:
    if not weeks:
        return ""
    wks = sorted(set(int(w) for w in weeks))
    parts: List[str] = []
    start = prev = wks[0]
    for w in wks[1:]:
        if w == prev + 1:
            prev = w
        else:
            parts.append(str(start) if start == prev else f"{start}-{prev}")
            start = prev = w
    parts.append(str(start) if start == prev else f"{start}-{prev}")
    return ",".join(parts)


def _find_rclone() -> str:
    rc = shutil.which("rclone")
    if rc:
        return rc
    winget_root = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
    if winget_root.exists():
        for hit in winget_root.rglob("rclone.exe"):
            return str(hit)
    raise FileNotFoundError("rclone executable not found on PATH or WinGet")


def _encode_rclone_conf() -> str:
    appdata = Path(os.environ.get("APPDATA", "")) / "rclone" / "rclone.conf"
    home_rc = Path.home() / ".config" / "rclone" / "rclone.conf"
    rc_p = appdata if appdata.exists() else home_rc
    if not rc_p.exists():
        raise FileNotFoundError(f"Missing rclone.conf at {appdata} or {home_rc}")
    return base64.b64encode(lzma.compress(rc_p.read_bytes())).decode("ascii")


def _scan_gdrive_vault(rc_bin: str) -> Optional[Dict[Tuple[str, str], Set[int]]]:
    cmds = [
        [rc_bin, "lsf", GDRIVE_VAULT, "-R", "--files-only", "--no-check-certificate", "--fast-list"],
        [rc_bin, "lsf", GDRIVE_VAULT, "-R", "--files-only", "--no-check-certificate"],
    ]
    for attempt in range(3):
        cmd = cmds[0] if attempt < 2 else cmds[1]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
            if r.returncode == 0:
                present: Dict[Tuple[str, str], Set[int]] = {}
                for raw in (r.stdout or "").splitlines():
                    ln = raw.strip().replace("\\", "/")
                    if not ln or ln.startswith("_logs/"):
                        continue
                    parts = ln.split("/")
                    if len(parts) != 3:
                        continue
                    sym, era_key, fname = parts
                    if sym not in MACRO_SPECS:
                        continue
                    m = _WEEK_FILE_RE.match(fname)
                    if not m:
                        continue
                    present.setdefault((sym, era_key), set()).add(int(m.group(1)))
                return present
        except Exception:
            pass
        time.sleep(2.0 * (attempt + 1))
    return None


def _seed_initial_state() -> Dict[str, Any]:
    by_iid: Dict[int, List[Tuple[int, str, str, str, str]]] = {iid: [] for iid in SLOT_CAPACITY}
    for job in BATCH1_JOBS:
        by_iid[int(job[0])].append(job)

    slots: Dict[str, Dict[str, Any]] = {}
    for iid in sorted(SLOT_CAPACITY.keys()):
        uname = str(get_instance_info(iid)["username"])
        assigned = by_iid.get(iid, [])
        for idx in range(SLOT_CAPACITY[iid]):
            slot_key = f"k{iid}_s{idx}"
            if idx < len(assigned):
                _, tag, sym, era_key, wks_str = assigned[idx]
                wks = sorted(_parse_weeks_arg(wks_str) or set())
                slots[slot_key] = {
                    "iid": iid,
                    "idx": idx,
                    "slug": f"{uname}/trd-10yr-gd-{tag}",
                    "tag": tag,
                    "symbol": sym,
                    "era": era_key,
                    "weeks": wks,
                    "weeks_spec": wks_str,
                    "round": 0,
                    "pushed_at_utc": None,
                    "counted_completion": False,
                }
            else:
                slots[slot_key] = {
                    "iid": iid,
                    "idx": idx,
                    "slug": None,
                    "tag": None,
                    "symbol": None,
                    "era": None,
                    "weeks": [],
                    "weeks_spec": "",
                    "round": 0,
                    "pushed_at_utc": None,
                    "counted_completion": True,
                }
    return {
        "round": 0,
        "started_at_epoch": time.time(),
        "slots": slots,
        "empty_attempts": {},
        "confirmed_empty": [],
        "detected_account_caps": {},
        "last_completed_slug_ts": {},
    }


def _load_or_init_state() -> Dict[str, Any]:
    if STATE_PATH.exists():
        st = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        st.setdefault("empty_attempts", {})
        st.setdefault("confirmed_empty", [])
        st.setdefault("detected_account_caps", {})
        st.setdefault("last_completed_slug_ts", {})
        return st
    return _seed_initial_state()


def _save_state_atomic(state: Dict[str, Any]) -> None:
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    tmp_p = STATE_PATH.with_suffix(".json.tmp")
    tmp_p.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp_p, STATE_PATH)


def _classify_status(out: str, rc: int) -> str:
    up = out.upper()
    if "RUNNING" in up or "QUEUED" in up:
        return "RUNNING"
    if "COMPLETE" in up:
        return "COMPLETE"
    if "ERROR" in up:
        return "ERROR"
    if "CANCEL" in up:
        return "CANCELLED"
    if "404" in up or "NOT FOUND" in up:
        return "NOT_FOUND"
    if rc != 0:
        return "UNKNOWN_TRANSIENT"
    return "IDLE"


def _effective_cap(state: Dict[str, Any], iid: int) -> int:
    caps = state.get("detected_account_caps", {})
    if str(iid) in caps:
        return int(caps[str(iid)])
    return int(SLOT_CAPACITY[iid])


def _pick_chunk_for_slot(
    planned_map: Dict[Tuple[str, str], List[int]],
    present_map: Dict[Tuple[str, str], Set[int]],
    confirmed_empty: Set[str],
    active_claimed: Dict[Tuple[str, str], Set[int]],
    max_chunk_weeks: int,
) -> Optional[Tuple[str, str, List[int], bool]]:
    missing_by_se: Dict[Tuple[str, str], List[int]] = {}
    unclaimed_by_se: Dict[Tuple[str, str], List[int]] = {}
    sym_present: Dict[str, int] = {sym: 0 for sym in MACRO_SPECS}
    sym_planned: Dict[str, int] = {sym: 0 for sym in MACRO_SPECS}
    sym_active: Dict[str, bool] = {sym: False for sym in MACRO_SPECS}

    for (sym, era_key), planned in planned_map.items():
        pres = present_map.get((sym, era_key), set())
        sym_present[sym] += len(pres)
        sym_planned[sym] += len(planned)
        if active_claimed.get((sym, era_key)):
            sym_active[sym] = True
        miss = [
            w for w in planned
            if w not in pres and f"{sym}|{era_key}|{w}" not in confirmed_empty
        ]
        missing_by_se[(sym, era_key)] = miss
        claimed = active_claimed.get((sym, era_key), set())
        unclaimed_by_se[(sym, era_key)] = [w for w in miss if w not in claimed]

    # 1) Primary: unclaimed missing weeks, boosting symbols with partial progress or active slots
    best_key: Optional[Tuple[str, str]] = None
    best_score = -1
    for se, uncl in unclaimed_by_se.items():
        if not uncl:
            continue
        sym, _ = se
        has_momentum = (0 < sym_present[sym] < sym_planned[sym]) or sym_active[sym]
        score = (1000 if has_momentum else 0) + len(uncl)
        if score > best_score:
            best_score = score
            best_key = se

    if best_key is not None:
        sym, era_key = best_key
        chunk = unclaimed_by_se[best_key][:max_chunk_weeks]
        return sym, era_key, chunk, False

    # 2) Tail fallback: every remaining missing week already claimed once -> split largest missing tail
    best_tail_key: Optional[Tuple[str, str]] = None
    best_miss_len = 1
    for se, miss in missing_by_se.items():
        if len(miss) > best_miss_len:
            best_miss_len = len(miss)
            best_tail_key = se

    if best_tail_key is not None:
        sym, era_key = best_tail_key
        miss = missing_by_se[best_tail_key]
        tail = miss[len(miss) // 2:]
        if len(tail) > max_chunk_weeks:
            tail = tail[-max_chunk_weeks:]
        if tail:
            return sym, era_key, tail, True

    return None


def _stage_and_push_slot(
    iid: int,
    slot_key: str,
    sym: str,
    era_key: str,
    weeks: List[int],
    round_num: int,
    rc_b64: str,
) -> Dict[str, Any]:
    user = str(get_instance_info(iid)["username"])
    slug_suffix = slot_key.replace("_", "-")
    slug = f"{user}/trd-10yr-gd-auto-{slug_suffix}"
    title = f"TRD 10YR GD AUTO {slot_key.upper().replace('_', ' ')}"
    kdir = WORK_ROOT / f"auto_{slot_key}"
    kdir.mkdir(parents=True, exist_ok=True)
    py_name = f"gd_auto_{slot_key}.py"
    weeks_spec = _compress_weeks_ranges(weeks)
    job_tag = f"{slot_key}_r{round_num}"

    code = (
        AUTO_WORKER_TEMPLATE
        .replace("__RCLONE_B64__", rc_b64)
        .replace("__SYMBOL__", sym)
        .replace("__ERA__", era_key)
        .replace("__WEEKS__", weeks_spec)
        .replace("__GDRIVE_DIR__", GDRIVE_VAULT)
        .replace("__JOB_TAG__", job_tag)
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
    res = run_kaggle_cli(iid, ["kernels", "push", "-p", str(kdir)], check=False, capture_output=True)
    out = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
    low = out.lower()
    ok = (res.returncode == 0) and ("kernel push error" not in low) and ("error:" not in low)
    return {
        "ok": ok,
        "slug": slug,
        "job_tag": job_tag,
        "weeks_spec": weeks_spec,
        "output": out,
    }


def _read_history_stats() -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    if not HISTORY_JSONL_PATH.exists():
        return None, None
    first_rec = last_rec = None
    with HISTORY_JSONL_PATH.open("r", encoding="utf-8") as fh:
        for raw in fh:
            ln = raw.strip()
            if not ln:
                continue
            try:
                rec = json.loads(ln)
            except Exception:
                continue
            if first_rec is None:
                first_rec = rec
            last_rec = rec
    return first_rec, last_rec


def _append_log_and_print(lines: List[str], json_rec: Dict[str, Any], dry_run: bool) -> None:
    block = "\n".join(lines) + "\n"
    print(block, end="", flush=True)
    if not dry_run:
        WORK_ROOT.mkdir(parents=True, exist_ok=True)
        with PROGRESS_LOG_PATH.open("a", encoding="utf-8") as lf:
            lf.write(block)
        with HISTORY_JSONL_PATH.open("a", encoding="utf-8") as jf:
            jf.write(json.dumps(json_rec) + "\n")


def run_cycle(
    rc_bin: str,
    rc_b64: str,
    planned_map: Dict[Tuple[str, str], List[int]],
    max_chunk_weeks: int,
    dry_run: bool,
) -> bool:
    """Execute one scan + rebalance + logging cycle. Returns True if 100% done."""
    state = _load_or_init_state()
    state["round"] = int(state.get("round", 0)) + 1
    round_num = state["round"]
    now_dt = datetime.now(timezone.utc)
    now_epoch = time.time()

    present_map = _scan_gdrive_vault(rc_bin)
    if present_map is None:
        err_msg = f"[{now_dt.strftime('%Y-%m-%d %H:%M:%S UTC')}] [ROUND {round_num}] ERROR: rclone vault scan failed after retries — will retry next cycle."
        print(err_msg, flush=True)
        if not dry_run:
            WORK_ROOT.mkdir(parents=True, exist_ok=True)
            with PROGRESS_LOG_PATH.open("a", encoding="utf-8") as lf:
                lf.write(err_msg + "\n")
        return False

    # Parallel Kaggle status query across all active-slug slots within effective cap
    slots: Dict[str, Dict[str, Any]] = state["slots"]
    check_keys: List[str] = []
    for slot_key, rec in slots.items():
        iid = int(rec["iid"])
        idx = int(rec["idx"])
        if idx >= _effective_cap(state, iid):
            continue
        if rec.get("slug"):
            check_keys.append(slot_key)

    def _query_one(sk: str) -> Tuple[str, str, str]:
        rec = slots[sk]
        r = run_kaggle_cli(
            int(rec["iid"]),
            ["kernels", "status", str(rec["slug"])],
            check=False,
            capture_output=True,
        )
        out = ((r.stdout or "") + " " + (r.stderr or "")).strip()
        return sk, _classify_status(out, r.returncode), out

    status_map: Dict[str, Tuple[str, str]] = {}
    if check_keys:
        with ThreadPoolExecutor(max_workers=6) as pool:
            for sk, st_cls, raw_out in pool.map(_query_one, check_keys):
                status_map[sk] = (st_cls, raw_out)

    confirmed_empty: Set[str] = set(state.get("confirmed_empty", []))
    empty_attempts: Dict[str, int] = state.get("empty_attempts", {})
    active_claimed: Dict[Tuple[str, str], Set[int]] = {}
    free_by_iid: Dict[int, List[str]] = {iid: [] for iid in SLOT_CAPACITY}
    busy_slots: List[str] = []
    events: List[str] = []

    for iid in sorted(SLOT_CAPACITY.keys()):
        cap = _effective_cap(state, iid)
        for idx in range(cap):
            slot_key = f"k{iid}_s{idx}"
            rec = slots[slot_key]
            slug = rec.get("slug")
            st_cls, _ = status_map.get(slot_key, ("FREE" if not slug else "UNKNOWN", ""))

            if st_cls in ("RUNNING", "UNKNOWN_TRANSIENT"):
                busy_slots.append(slot_key)
                sym = rec.get("symbol")
                era_key = rec.get("era")
                wks = rec.get("weeks") or []
                if sym and era_key and wks:
                    active_claimed.setdefault((sym, era_key), set()).update(int(w) for w in wks)
                continue

            # Slot finished or free
            if slug and not rec.get("counted_completion", False) and st_cls == "COMPLETE":
                sym = rec.get("symbol")
                era_key = rec.get("era")
                wks = [int(w) for w in (rec.get("weeks") or [])]
                if sym and era_key and wks:
                    pres = present_map.get((sym, era_key), set())
                    still_absent = [w for w in wks if w not in pres]
                    new_conf = 0
                    for w in still_absent:
                        ek = f"{sym}|{era_key}|{w}"
                        empty_attempts[ek] = int(empty_attempts.get(ek, 0)) + 1
                        if empty_attempts[ek] >= 2 and ek not in confirmed_empty:
                            confirmed_empty.add(ek)
                            new_conf += 1
                    events.append(
                        f"  [COMPLETE] {slot_key} ({slug}) -> {sym}/{era_key} "
                        f"present={len(wks)-len(still_absent)}/{len(wks)} "
                        f"absent={len(still_absent)} newly_confirmed_empty={new_conf}"
                    )
                rec["counted_completion"] = True
                state["last_completed_slug_ts"][str(slug)] = now_epoch
            elif slug and st_cls == "ERROR" and not rec.get("counted_completion", False):
                events.append(f"  [ERROR] {slot_key} ({slug}) -> releasing slot for rebalance")
                rec["counted_completion"] = True

            free_by_iid[iid].append(slot_key)

    state["confirmed_empty"] = sorted(confirmed_empty)

    # Calculate global progress & remaining work
    total_planned = sum(len(v) for v in planned_map.values())
    total_present = sum(len(present_map.get(k, set())) for k in planned_map)
    total_confirmed_empty = len(confirmed_empty)
    total_missing = 0
    sym_stats: Dict[str, Dict[str, Any]] = {}
    for sym, spec in MACRO_SPECS.items():
        s_plan = s_pres = s_miss = s_empty = 0
        for era in spec.eras:
            key = (sym, era.key)
            pl = planned_map[key]
            pr = present_map.get(key, set())
            em = [w for w in pl if f"{sym}|{era.key}|{w}" in confirmed_empty and w not in pr]
            mi = [w for w in pl if w not in pr and f"{sym}|{era.key}|{w}" not in confirmed_empty]
            s_plan += len(pl)
            s_pres += len(pr)
            s_empty += len(em)
            s_miss += len(mi)
        total_missing += s_miss
        sym_stats[sym] = {
            "planned": s_plan,
            "present": s_pres,
            "empty": s_empty,
            "missing": s_miss,
        }

    pub_map = _sync_remote_published(rc_bin) if not dry_run else _load_published()
    completed_syms = [sym for sym, st in sym_stats.items() if st["missing"] == 0]
    pending_pub = [
        s for s in completed_syms
        if pub_map.get(s, {}).get("format") != "trd_10yr_shard_with_disc_m15"
    ]
    packer_running = any(
        sk in busy_slots and slots[sk].get("symbol") == "PACKER"
        for sk in slots
    )

    pushed_count = 0
    cap_detected_now: List[str] = []

    if total_missing > 0 or pending_pub:
        # Prepare assignments dynamically before pushing (per-account sequential pushes via parallel pool)
        def _process_account(iid: int) -> List[str]:
            nonlocal pushed_count, packer_running
            acc_events: List[str] = []
            for slot_key in free_by_iid.get(iid, []):
                if slots[slot_key]["idx"] >= _effective_cap(state, iid):
                    break

                # Offload canonical dataset packing + K1..K5 sharing onto 1 Kaggle VM when needed
                if pending_pub and not packer_running:
                    if dry_run:
                        packer_running = True
                        acc_events.append(
                            f"  [DRY-RUN ASSIGN PACKER] {slot_key} -> canonical pack+share {pending_pub}"
                        )
                        continue
                    pack_res = _stage_and_push_packer(
                        iid=iid,
                        slot_key=slot_key,
                        pending_syms=pending_pub,
                        round_num=round_num,
                        rc_b64=rc_b64,
                    )
                    out = pack_res["output"]
                    low = out.lower()
                    if pack_res["ok"]:
                        pushed_count += 1
                        packer_running = True
                        busy_slots.append(slot_key)
                        slots[slot_key] = {
                            "iid": iid,
                            "idx": slots[slot_key]["idx"],
                            "slug": pack_res["slug"],
                            "tag": pack_res["job_tag"],
                            "symbol": "PACKER",
                            "era": ",".join(pending_pub),
                            "weeks": [],
                            "weeks_spec": "PACK",
                            "round": round_num,
                            "pushed_at_utc": now_dt.isoformat(),
                            "counted_completion": False,
                        }
                        acc_events.append(
                            f"  [PUSH OK PACKER] {slot_key} ({pack_res['slug']}) -> cloud pack+share {pending_pub}"
                        )
                        continue
                    elif "maximum batch cpu session count of 1 reached" in low:
                        state["detected_account_caps"][str(iid)] = 1
                        cap_detected_now.append(f"K{iid}=1")
                        acc_events.append(
                            f"  [CAP DETECTED] K{iid} max_batch_cpu=1 — disabling remaining free slots on K{iid}"
                        )
                        break
                    elif "maximum batch cpu session count" in low:
                        acc_events.append(
                            f"  [CAP BUSY] {slot_key} hit session limit ({out}) — skipping remaining slots on K{iid} this round"
                        )
                        break
                    else:
                        acc_events.append(
                            f"  [PACKER PUSH FAIL] {slot_key} ({pack_res['slug']}) -> {out}"
                        )
                        continue

                if total_missing == 0:
                    continue

                choice = _pick_chunk_for_slot(
                    planned_map=planned_map,
                    present_map=present_map,
                    confirmed_empty=confirmed_empty,
                    active_claimed=active_claimed,
                    max_chunk_weeks=max_chunk_weeks,
                )
                if choice is None:
                    acc_events.append(f"  [IDLE] {slot_key} -> no remaining assignable weeks")
                    continue
                sym, era_key, chunk_wks, is_tail = choice
                wk_spec = _compress_weeks_ranges(chunk_wks)
                mode_lbl = "TAIL" if is_tail else "PRIMARY"
                if dry_run:
                    active_claimed.setdefault((sym, era_key), set()).update(chunk_wks)
                    acc_events.append(
                        f"  [DRY-RUN ASSIGN {mode_lbl}] {slot_key} -> {sym}/{era_key} weeks={wk_spec} ({len(chunk_wks)}w)"
                    )
                    continue

                push_res = _stage_and_push_slot(
                    iid=iid,
                    slot_key=slot_key,
                    sym=sym,
                    era_key=era_key,
                    weeks=chunk_wks,
                    round_num=round_num,
                    rc_b64=rc_b64,
                )
                out = push_res["output"]
                low = out.lower()
                if push_res["ok"]:
                    pushed_count += 1
                    busy_slots.append(slot_key)
                    active_claimed.setdefault((sym, era_key), set()).update(chunk_wks)
                    slots[slot_key] = {
                        "iid": iid,
                        "idx": slots[slot_key]["idx"],
                        "slug": push_res["slug"],
                        "tag": push_res["job_tag"],
                        "symbol": sym,
                        "era": era_key,
                        "weeks": list(chunk_wks),
                        "weeks_spec": wk_spec,
                        "round": round_num,
                        "pushed_at_utc": now_dt.isoformat(),
                        "counted_completion": False,
                    }
                    acc_events.append(
                        f"  [PUSH OK {mode_lbl}] {slot_key} ({push_res['slug']}) -> {sym}/{era_key} weeks={wk_spec} ({len(chunk_wks)}w)"
                    )
                else:
                    if "maximum batch cpu session count of 1 reached" in low:
                        state["detected_account_caps"][str(iid)] = 1
                        cap_detected_now.append(f"K{iid}=1")
                        acc_events.append(
                            f"  [CAP DETECTED] K{iid} max_batch_cpu=1 — disabling remaining free slots on K{iid}"
                        )
                        break
                    elif "maximum batch cpu session count" in low:
                        acc_events.append(
                            f"  [CAP BUSY] {slot_key} hit session limit ({out}) — skipping remaining slots on K{iid} this round"
                        )
                        break
                    else:
                        acc_events.append(
                            f"  [PUSH FAIL] {slot_key} ({push_res['slug']}) -> {out}"
                        )
            return acc_events

        # Note: _pick_chunk_for_slot mutates shared `active_claimed`, so assign + push cleanly:
        # We run per-account sequentially OR lock selection? Wait: sequential slot assignment + parallel pushes?
        # No, sequential across K1..K5 (only free slots!) avoids race conditions when multiple accounts are free AND handles K5=1 immediately!
        # Let's execute _process_account sequentially over accounts with free slots so active_claimed never collides across free slots!
        for iid in sorted(SLOT_CAPACITY.keys()):
            if free_by_iid.get(iid):
                events.extend(_process_account(iid))

    eff_cap_total = sum(_effective_cap(state, iid) for iid in SLOT_CAPACITY)
    first_hist, prev_hist = _read_history_stats()
    delta_wks = (total_present - int(prev_hist["present"])) if prev_hist else 0

    rate_wk_hr: Optional[float] = None
    eta_hr: Optional[float] = None
    if first_hist and (now_epoch - float(first_hist["ts_epoch"])) >= 60.0:
        elapsed_hr = (now_epoch - float(first_hist["ts_epoch"])) / 3600.0
        gained = total_present - int(first_hist["present"])
        if elapsed_hr > 0 and gained > 0:
            rate_wk_hr = gained / elapsed_hr
            eta_hr = total_missing / rate_wk_hr
    elif prev_hist and (now_epoch - float(prev_hist["ts_epoch"])) >= 30.0 and delta_wks > 0:
        dt_hr = (now_epoch - float(prev_hist["ts_epoch"])) / 3600.0
        rate_wk_hr = delta_wks / dt_hr
        eta_hr = total_missing / rate_wk_hr

    rate_str = f"{rate_wk_hr:.1f} wks/hr" if rate_wk_hr is not None else "warming-up"
    eta_str = f"{eta_hr:.2f}h" if eta_hr is not None else "TBD"
    pct_done = 100.0 * (total_present + total_confirmed_empty) / max(total_planned, 1)

    header = (
        f"[{now_dt.strftime('%Y-%m-%d %H:%M:%S UTC')}] [ROUND {round_num}] "
        f"VAULT={total_present}/{total_planned} ({pct_done:.2f}%) | "
        f"Empty={total_confirmed_empty} | Missing={total_missing} | +{delta_wks}w | "
        f"Rate={rate_str} | ETA={eta_str} | Slots={len(busy_slots)}/{eff_cap_total}"
    )
    lines = [header]
    for sym, st in sym_stats.items():
        if st["missing"] > 0 or st["present"] > 0:
            pct_s = 100.0 * (st["present"] + st["empty"]) / max(st["planned"], 1)
            lines.append(
                f"  {sym:<8s}: {st['present']:>3d}/{st['planned']:<3d} ({pct_s:5.1f}%) | "
                f"empty={st['empty']:<2d} missing={st['missing']:<3d}"
            )
    if events:
        lines.extend(events)

    json_rec = {
        "ts_utc": now_dt.isoformat(),
        "ts_epoch": round(now_epoch, 2),
        "round": round_num,
        "planned": total_planned,
        "present": total_present,
        "confirmed_empty": total_confirmed_empty,
        "missing": total_missing,
        "delta_weeks": delta_wks,
        "rate_wks_per_hr": round(rate_wk_hr, 2) if rate_wk_hr is not None else None,
        "eta_hours": round(eta_hr, 2) if eta_hr is not None else None,
        "busy_slots": len(busy_slots),
        "effective_capacity": eff_cap_total,
        "detected_account_caps": state["detected_account_caps"],
        "pushed_count": pushed_count,
        "symbols": sym_stats,
    }

    _append_log_and_print(lines, json_rec, dry_run=dry_run)
    if not dry_run:
        _save_state_atomic(state)

    if total_missing == 0 and not pending_pub and not packer_running:
        done_line = f"[COMPLETE] All 13 symbols downloaded & published ({total_present} parquets + {total_confirmed_empty} confirmed empty)!"
        print(done_line, flush=True)
        if not dry_run:
            with PROGRESS_LOG_PATH.open("a", encoding="utf-8") as lf:
                lf.write(done_line + "\n")
        return True
    return False


def _load_published() -> Dict[str, Any]:
    if not PUBLISHED_PATH.exists():
        return {}
    try:
        return json.loads(PUBLISHED_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _sync_remote_published(rc_bin: str) -> Dict[str, Any]:
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    remote_pub = f"{GDRIVE_VAULT}/_logs/published_datasets.json"
    try:
        subprocess.run(
            [rc_bin, "copyto", remote_pub, str(PUBLISHED_PATH), "--no-check-certificate"],
            capture_output=True, text=True, timeout=60, check=False,
        )
    except Exception:
        pass
    return _load_published()


def _stage_and_push_packer(
    iid: int,
    slot_key: str,
    pending_syms: List[str],
    round_num: int,
    rc_b64: str,
) -> Dict[str, Any]:
    user = str(get_instance_info(iid)["username"])
    slug_suffix = slot_key.replace("_", "-")
    slug = f"{user}/trd-10yr-gd-auto-{slug_suffix}"
    title = f"TRD 10YR GD AUTO {slot_key.upper().replace('_', ' ')}"
    kdir = WORK_ROOT / f"auto_{slot_key}"
    kdir.mkdir(parents=True, exist_ok=True)
    py_name = f"gd_auto_{slot_key}.py"
    job_tag = f"packer_{slot_key}_r{round_num}"

    inst_sanitized = {}
    for k in range(1, 6):
        inf = get_instance_info(k)
        inst_sanitized[str(k)] = {"id": k, "name": inf["name"], "username": inf["username"]}
    inst_b64 = base64.b64encode(lzma.compress(json.dumps(inst_sanitized).encode("utf-8"))).decode("ascii")
    k2_tok_bytes = Path(str(get_instance_info(2)["token_file"])).read_bytes()
    k2_tok_b64 = base64.b64encode(lzma.compress(k2_tok_bytes)).decode("ascii")

    code = (
        PACKER_WORKER_TEMPLATE
        .replace("__RCLONE_B64__", rc_b64)
        .replace("__INSTANCES_B64__", inst_b64)
        .replace("__K2_TOKEN_B64__", k2_tok_b64)
        .replace("__GDRIVE_DIR__", GDRIVE_VAULT)
        .replace("__PENDING_SYMS__", json.dumps(pending_syms))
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
    res = run_kaggle_cli(iid, ["kernels", "push", "-p", str(kdir)], check=False, capture_output=True)
    out = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
    low = out.lower()
    ok = (res.returncode == 0) and ("kernel push error" not in low) and ("error:" not in low)
    return {"ok": ok, "slug": slug, "job_tag": job_tag, "output": out}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Auto-rebalancing Kaggle K1..K5 work distributor + continuous progress logger."
    )
    parser.add_argument("--interval-sec", type=int, default=180, help="Polling interval in seconds (default: 180).")
    parser.add_argument("--once", action="store_true", help="Run a single scan + rebalance cycle and exit.")
    parser.add_argument("--dry-run", action="store_true", help="Preview assignments without pushing or saving state.")
    parser.add_argument("--max-chunk-weeks", type=int, default=MAX_WEEKS_PER_CHUNK, help="Max weeks per auto chunk (default: 120).")
    parser.add_argument("--sync", action="store_true", help="Sync trd-10yr-code-sync across K1..K5 before starting.")
    args = parser.parse_args()

    if args.sync:
        rc = sync_all_accounts([1, 2, 3, 4, 5])
        if rc != 0:
            raise RuntimeError(f"Code sync failed with exit code {rc}")

    rc_bin = _find_rclone()
    rc_b64 = _encode_rclone_conf()
    planned_map = _build_planned_map()

    while True:
        try:
            finished = run_cycle(
                rc_bin=rc_bin,
                rc_b64=rc_b64,
                planned_map=planned_map,
                max_chunk_weeks=max(1, int(args.max_chunk_weeks)),
                dry_run=bool(args.dry_run),
            )
            if finished or args.once:
                break
        except Exception:
            ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            tb = traceback.format_exc()
            print(f"[{ts}] [CYCLE EXCEPTION]\n{tb}", flush=True)
            if not args.dry_run:
                WORK_ROOT.mkdir(parents=True, exist_ok=True)
                with PROGRESS_LOG_PATH.open("a", encoding="utf-8") as lf:
                    lf.write(f"[{ts}] [CYCLE EXCEPTION]\n{tb}\n")
            if args.once:
                raise
        time.sleep(max(15, int(args.interval_sec)))


if __name__ == "__main__":
    main()
