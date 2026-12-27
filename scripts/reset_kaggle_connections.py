#!/usr/bin/env python3
"""
Sever, Clean & Rebuild Fresh Kaggle Connections (`K1`..`K6`)
(`scripts/reset_kaggle_connections.py`)
===========================================================
Non-destructively tears down stale local caches, shared CLI state, stale staging/probe
artifacts, and stuck remote `trd-*` queued kernels across Kaggle accounts `K1`..`K6`,
rebuilds isolated per-account CLI/SDK profiles, verifies token/quota/dataset health,
and runs paced live canary checks.

NEVER modifies, deletes, expires, or prints `~/.kaggle/access_token*` or `instances.json`.
NEVER touches `v5.0/`, `v5.1/`, `v5.2/strategies/`, `v5.2/wave_reports/`, or user UI notebooks.
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetStatusRequest  # noqa: E402
from kagglesdk.kernels.types.kernels_api_service import (  # noqa: E402
    ApiCancelKernelSessionRequest,
    ApiCreateKernelSessionRequest,
    ApiDeleteKernelRequest,
    ApiGetAcceleratorQuotaStatisticsRequest,
    ApiGetKernelSessionStatusRequest,
    ApiSaveKernelRequest,
)
from kagglesdk.security.types.oauth_service import IntrospectTokenRequest  # noqa: E402

from ta_edge_sop.kaggle_accounts import (  # noqa: E402
    CODE_SYNC_SLUG,
    build_kaggle_client,
    get_all_instance_ids,
    get_instance_info,
    get_isolated_config_dir,
    get_profile_root,
    read_api_token,
    run_kaggle_cli,
)

SCRATCH_DIR = ROOT_DIR / "scratch"
MANIFEST_PATH = SCRATCH_DIR / "new6_ta_waves" / "dispatch_new6_manifest.json"
MANIFEST_BACKUP_PATH = SCRATCH_DIR / "new6_ta_waves" / "dispatch_new6_manifest.pre_reset.bak.json"
CANARY_STAGE_DIR = SCRATCH_DIR / "kaggle_canary_stage"
CANARY_STATE_PATH = SCRATCH_DIR / "kaggle_canary_state.json"

KNOWN_STUCK_KERNELS: Dict[int, List[str]] = {
    2: ["devchaudharyyy2/trd-fresh-octdec26-k2-s0"],
    3: ["roboloxo/trd-v51-w4-rn-surgical-spxusd"],
}

SHARED_V52_DATASETS: Tuple[str, ...] = (
    "devchaudharyyy2/trd-10yr-ticks-shard-2v2",
    "devchaudharyyy2/trd-10yr-fx-nzdchf",
    "roboloxo/trd-10yr-fx-gbpnzd",
    "devchaudharyyy2/trd-10yr-macro-dji30",
)

ACTIVE_STATUS_TOKENS = ("QUEUED", "RUNNING", "CANCEL_REQUESTED")


def _parse_instances(raw: str) -> List[int]:
    if not raw.strip():
        return get_all_instance_ids()
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _clear_temp_uploads() -> List[str]:
    removed: List[str] = []
    temp_dir = Path(os.environ.get("TEMP") or os.environ.get("TMP") or "")
    uploads_dir = temp_dir / ".kaggle-uploads" if str(temp_dir) else None
    if uploads_dir and uploads_dir.exists():
        for item in sorted(uploads_dir.iterdir()):
            try:
                if item.is_dir():
                    shutil.rmtree(item, ignore_errors=True)
                else:
                    item.unlink(missing_ok=True)
                removed.append(str(item))
            except Exception as exc:
                print(f"[WARN] Could not remove temp upload artifact {item}: {exc}", flush=True)
    return removed


def _rebuild_isolated_profiles(instances: List[int]) -> List[str]:
    prof_root = get_profile_root()
    if prof_root.exists():
        shutil.rmtree(prof_root, ignore_errors=True)
    rebuilt: List[str] = []
    for iid in instances:
        cfg_dir = get_isolated_config_dir(iid)
        rebuilt.append(str(cfg_dir))
    return rebuilt


def _clean_stale_scratch() -> List[str]:
    removed: List[str] = []
    stale_files = (
        SCRATCH_DIR / "kaggle_code_sync_state.json",
        SCRATCH_DIR / "kaggle_signal.json",
        CANARY_STATE_PATH,
    )
    stale_dirs = [
        SCRATCH_DIR / "kaggle_code_sync_stage",
        SCRATCH_DIR / "k2_fresh_probe",
        SCRATCH_DIR / "k2_k6_diag",
        SCRATCH_DIR / "djx_v2_errlog",
        SCRATCH_DIR / "eurchf_v3_errlog",
        SCRATCH_DIR / "k5_probe",
        CANARY_STAGE_DIR,
    ]
    if SCRATCH_DIR.exists():
        for p in sorted(SCRATCH_DIR.glob("kaggle_10yr_runner_k*")):
            if p.is_dir():
                stale_dirs.append(p)

    for fp in stale_files:
        if fp.exists():
            fp.unlink(missing_ok=True)
            removed.append(str(fp.relative_to(ROOT_DIR)))

    for dp in stale_dirs:
        if dp.exists():
            shutil.rmtree(dp, ignore_errors=True)
            removed.append(str(dp.relative_to(ROOT_DIR)) + "/")

    return removed


def _get_status_safe(kc: Any, user_name: str, kernel_slug: str) -> Tuple[str, str]:
    req = ApiGetKernelSessionStatusRequest()
    req.user_name = user_name
    req.kernel_slug = kernel_slug
    last_err = ""
    for attempt in range(2):
        try:
            st = kc.kernels.kernels_api_client.get_kernel_session_status(req)
            return str(st.status), str(getattr(st, "failure_message", "") or "")
        except Exception as exc:
            last_err = str(exc)
            if "404" in last_err or "not found" in last_err.lower():
                return "NOT_FOUND", last_err
            if attempt == 0:
                time.sleep(0.5)
    return "ERR", last_err


def _delete_kernel_safe(kc: Any, user_name: str, kernel_slug: str) -> Tuple[bool, str]:
    req = ApiDeleteKernelRequest()
    req.user_name = user_name
    req.kernel_slug = kernel_slug
    try:
        kc.kernels.kernels_api_client.delete_kernel(req)
        return True, "deleted"
    except Exception as exc:
        msg = str(exc)
        if "404" in msg or "not found" in msg.lower():
            return True, "already_absent_404"
        return False, msg


def _list_top_date_run_slugs(iid: int, page_size: int = 30) -> List[str]:
    r = run_kaggle_cli(
        iid,
        ["kernels", "list", "--mine", "--sort-by", "dateRun", "--page-size", str(page_size), "--csv"],
        check=False,
        capture_output=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"kaggle kernels list failed for K{iid}: {(r.stderr or r.stdout).strip()}")
    slugs: List[str] = []
    reader = csv.reader(io.StringIO(r.stdout or ""))
    rows = list(reader)
    for row in rows[1:]:
        if not row:
            continue
        ref = row[0].strip()
        if ref and "/" in ref:
            slugs.append(ref)
    return slugs


def _remote_teardown(instances: List[int]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {"deleted": [], "remaining_active": [], "errors": []}
    for iid in instances:
        info = get_instance_info(iid)
        expected_user = str(info["username"]).strip()
        seen = set()
        candidates: List[str] = []

        for ref in KNOWN_STUCK_KERNELS.get(iid, []):
            if ref not in seen:
                seen.add(ref)
                candidates.append(ref)

        top_slugs = _list_top_date_run_slugs(iid, page_size=30)
        for ref in top_slugs:
            if ref not in seen:
                seen.add(ref)
                candidates.append(ref)

        checked = 0
        deleted_here = 0
        with build_kaggle_client(iid) as kc:
            for ref in candidates:
                owner, slug = ref.split("/", 1)
                if owner.lower() != expected_user.lower():
                    continue
                # Strictly preserve user UI notebooks (never touch non-trd-* slugs).
                if not slug.lower().startswith("trd-"):
                    continue
                status_str, msg = _get_status_safe(kc, owner, slug)
                checked += 1
                time.sleep(0.25)
                is_active = any(tok in status_str.upper() for tok in ACTIVE_STATUS_TOKENS)
                if is_active:
                    ok, dmsg = _delete_kernel_safe(kc, owner, slug)
                    time.sleep(0.25)
                    if ok:
                        deleted_here += 1
                        summary["deleted"].append({"instance": iid, "ref": ref, "was_status": status_str})
                        print(f"  [DEL K{iid}] {ref} (was {status_str}) -> {dmsg}", flush=True)
                    else:
                        summary["errors"].append({"instance": iid, "ref": ref, "error": dmsg})
                        print(f"  [DEL ERR K{iid}] {ref}: {dmsg}", flush=True)

            # Confirm zero active trd-* kernels remain among scanned candidates.
            rem = 0
            for ref in candidates:
                owner, slug = ref.split("/", 1)
                if owner.lower() != expected_user.lower() or not slug.lower().startswith("trd-"):
                    continue
                status_str, _ = _get_status_safe(kc, owner, slug)
                time.sleep(0.25)
                if any(tok in status_str.upper() for tok in ACTIVE_STATUS_TOKENS):
                    rem += 1
                    summary["remaining_active"].append({"instance": iid, "ref": ref, "status": status_str})

        print(
            f"[SEVER REMOTE K{iid}] user={expected_user} trd_checked={checked} deleted={deleted_here} remaining_active={rem}",
            flush=True,
        )
    return summary


def _prune_dispatch_manifest() -> Tuple[int, int]:
    if not MANIFEST_PATH.exists():
        return 0, 0
    if not MANIFEST_BACKUP_PATH.exists():
        shutil.copy2(MANIFEST_PATH, MANIFEST_BACKUP_PATH)
        print(f"[MANIFEST] Backed up -> {MANIFEST_BACKUP_PATH.relative_to(ROOT_DIR)}", flush=True)

    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    jobs: Dict[str, Any] = data.get("jobs", {})
    clients: Dict[int, Any] = {}
    pruned_keys: List[str] = []

    try:
        for job_key, rec in list(jobs.items()):
            iid = rec.get("iid")
            if iid not in (2, 3, 4, 5, 6):
                continue
            slug_ref = str(rec.get("slug") or "").strip()
            if "/" not in slug_ref:
                pruned_keys.append(job_key)
                continue
            owner, slug = slug_ref.split("/", 1)
            if iid not in clients:
                clients[iid] = build_kaggle_client(iid)
                clients[iid].__enter__()
            st, _ = _get_status_safe(clients[iid], owner, slug)
            time.sleep(0.25)
            if "COMPLETE" not in st.upper():
                pruned_keys.append(job_key)
    finally:
        for kc in clients.values():
            try:
                kc.__exit__(None, None, None)
            except Exception:
                pass

    if pruned_keys:
        for k in pruned_keys:
            jobs.pop(k, None)
        data["jobs"] = jobs
        data["reset_pruned_at_utc"] = datetime.now(timezone.utc).isoformat()
        MANIFEST_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")

    return len(pruned_keys), len(jobs)


def run_sever(instances: List[int]) -> None:
    print("=== SEVER & REBUILD KAGGLE CONNECTIONS ===", flush=True)
    temp_removed = _clear_temp_uploads()
    print(f"[LOCAL] Cleared %TEMP%/.kaggle-uploads artifacts: {len(temp_removed)}", flush=True)

    rebuilt_dirs = _rebuild_isolated_profiles(instances)
    print(f"[LOCAL] Rebuilt isolated profiles ({len(rebuilt_dirs)}): {get_profile_root()}", flush=True)

    scratch_removed = _clean_stale_scratch()
    print(f"[LOCAL] Removed stale scratch items ({len(scratch_removed)}): {scratch_removed}", flush=True)

    remote_res = _remote_teardown(instances)
    if remote_res["errors"]:
        raise RuntimeError(f"Remote teardown errors: {remote_res['errors']}")
    if remote_res["remaining_active"]:
        raise RuntimeError(f"Active trd-* kernels remain after teardown: {remote_res['remaining_active']}")

    pruned, kept = _prune_dispatch_manifest()
    print(f"[MANIFEST] Pruned dead K2-K6 Stage-1 entries: {pruned} | Kept entries: {kept}", flush=True)


def run_verify(instances: List[int]) -> None:
    print("\n=== VERIFY FRESH KAGGLE CONNECTIONS ===", flush=True)
    all_ok = True
    for iid in instances:
        info = get_instance_info(iid)
        expected_user = str(info["username"]).strip()
        expected_cfg_dir = get_isolated_config_dir(iid)

        cli_res = run_kaggle_cli(iid, ["config", "view"], check=True, capture_output=True)
        cli_out = cli_res.stdout or ""
        if f"username: {expected_user}" not in cli_out:
            raise AssertionError(f"[K{iid}] CLI username mismatch; got:\n{cli_out}")
        expected_frag = f"trd_kaggle_profiles{os.sep}k{iid}".lower()
        if expected_frag not in cli_out.lower():
            raise AssertionError(f"[K{iid}] Expected isolated KAGGLE_CONFIG_DIR {expected_cfg_dir}, got:\n{cli_out}")

        tok = read_api_token(iid)
        with build_kaggle_client(iid) as kc:
            ireq = IntrospectTokenRequest()
            ireq.token = tok
            iresp = kc.security.oauth_client.introspect_token(ireq)
            if not getattr(iresp, "active", False) or str(getattr(iresp, "username", "")) != expected_user:
                raise AssertionError(
                    f"[K{iid}] introspect_token mismatch: active={getattr(iresp, 'active', None)} "
                    f"user={getattr(iresp, 'username', None)}"
                )

            qresp = kc.kernels.kernels_api_client.get_accelerator_quota_statistics(
                ApiGetAcceleratorQuotaStatisticsRequest()
            )
            gpu_u = qresp.gpu_quota.time_used if qresp.gpu_quota else None
            gpu_t = qresp.gpu_quota.total_time_allowed if qresp.gpu_quota else None
            tpu_u = qresp.tpu_quota.time_used if qresp.tpu_quota else None
            tpu_t = qresp.tpu_quota.total_time_allowed if qresp.tpu_quota else None

            ds_statuses: Dict[str, str] = {}
            targets = [f"{expected_user}/{CODE_SYNC_SLUG}", *SHARED_V52_DATASETS]
            for full_slug in targets:
                owner, ds_slug = full_slug.split("/", 1)
                ds_req = ApiGetDatasetStatusRequest()
                ds_req.owner_slug = owner
                ds_req.dataset_slug = ds_slug
                try:
                    st_val = kc.datasets.dataset_api_client.get_dataset_status(ds_req)
                    ds_statuses[full_slug] = str(st_val).replace("\n", " ").strip()
                except Exception as exc:
                    ds_statuses[full_slug] = f"ERR:{exc}"
                    if full_slug.startswith(expected_user + "/"):
                        all_ok = False
                time.sleep(0.15)

        print(
            f"[VERIFY K{iid}] user={expected_user} uid={iresp.user_id} active={iresp.active} "
            f"scope={iresp.scope} cfg={expected_cfg_dir} "
            f"GPU={gpu_u}/{gpu_t} TPU={tpu_u}/{tpu_t} reset={qresp.quota_refresh_time}",
            flush=True,
        )
        for ds_slug, ds_val in ds_statuses.items():
            print(f"    dataset {ds_slug}: {ds_val}", flush=True)

    if not all_ok:
        raise RuntimeError("One or more accounts failed verification.")


def run_push_canaries(instances: List[int]) -> None:
    print("\n=== PUSH PACED 0-DATASET CPU CANARIES ===", flush=True)
    tag = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    CANARY_STAGE_DIR.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []

    for idx, iid in enumerate(instances):
        if idx > 0:
            print("  [PACE] Waiting 8s before next canary push...", flush=True)
            time.sleep(8.0)
        info = get_instance_info(iid)
        user = str(info["username"]).strip()
        slug_name = f"trd-conn-canary-k{iid}-{tag}"
        title = f"TRD Conn Canary K{iid} {tag}"
        full_slug = f"{user}/{slug_name}"

        kdir = CANARY_STAGE_DIR / f"k{iid}"
        if kdir.exists():
            shutil.rmtree(kdir, ignore_errors=True)
        kdir.mkdir(parents=True, exist_ok=True)

        code = (
            "#!/usr/bin/env python3\n"
            f'"""Fresh connection canary for K{iid} ({user})"""\n'
            "import os, platform\n"
            f'print("CANARY_OK", "K{iid}", "{user}", platform.python_version(), os.cpu_count(), flush=True)\n'
        )
        script_name = f"canary_k{iid}.py"
        (kdir / script_name).write_text(code, encoding="utf-8")
        meta = {
            "id": full_slug,
            "title": title,
            "code_file": script_name,
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": False,
            "enable_tpu": False,
            "enable_internet": False,
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [],
        }
        (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        r = run_kaggle_cli(iid, ["kernels", "push", "-p", str(kdir)], check=False, capture_output=True)
        out = ((r.stdout or "") + "\n" + (r.stderr or "")).strip()
        records.append(
            {
                "instance": iid,
                "username": user,
                "slug": full_slug,
                "title": title,
                "push_rc": int(r.returncode),
                "push_output": out,
                "pushed_at_utc": datetime.now(timezone.utc).isoformat(),
            }
        )
        print(f"[CANARY PUSH K{iid}] rc={r.returncode} slug={full_slug} | {out}", flush=True)

    CANARY_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CANARY_STATE_PATH.write_text(json.dumps({"canaries": records}, indent=2), encoding="utf-8")
    print(f"[CANARY] Saved state -> {CANARY_STATE_PATH.relative_to(ROOT_DIR)}", flush=True)


def run_check_canaries() -> None:
    if not CANARY_STATE_PATH.exists():
        raise FileNotFoundError(f"No canary state file found at {CANARY_STATE_PATH}")
    state = json.loads(CANARY_STATE_PATH.read_text(encoding="utf-8"))
    records = state.get("canaries", [])
    print("\n=== CANARY STATUS REPORT ===", flush=True)
    for rec in records:
        iid = int(rec["instance"])
        owner, slug = str(rec["slug"]).split("/", 1)
        with build_kaggle_client(iid) as kc:
            st, fm = _get_status_safe(kc, owner, slug)
        print(f"K{iid:<2} | {rec['slug']:<48} | status={st:<28} | failure={fm!r}", flush=True)
        time.sleep(0.25)


def run_cleanup_canaries() -> None:
    print("\n=== CLEANUP CANARY KERNELS & STAGING ===", flush=True)
    if CANARY_STATE_PATH.exists():
        state = json.loads(CANARY_STATE_PATH.read_text(encoding="utf-8"))
        for rec in state.get("canaries", []):
            iid = int(rec["instance"])
            owner, slug = str(rec["slug"]).split("/", 1)
            with build_kaggle_client(iid) as kc:
                ok, msg = _delete_kernel_safe(kc, owner, slug)
            print(f"[CANARY DEL K{iid}] {rec['slug']} -> ok={ok} ({msg})", flush=True)
            time.sleep(0.25)
        CANARY_STATE_PATH.unlink(missing_ok=True)
    else:
        print("[CANARY] No canary state file to clean remotely.", flush=True)

    if CANARY_STAGE_DIR.exists():
        shutil.rmtree(CANARY_STAGE_DIR, ignore_errors=True)
        print(f"[CANARY] Removed staging dir {CANARY_STAGE_DIR.relative_to(ROOT_DIR)}", flush=True)


def run_probe_interactive(iid: int) -> None:
    info = get_instance_info(iid)
    user = str(info["username"]).strip()
    tag = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    slug_name = f"trd-conn-interactive-k{iid}-{tag}"
    full_slug = f"{user}/{slug_name}"
    print(f"\n=== INTERACTIVE SESSION PROBE K{iid} ({full_slug}) ===", flush=True)

    with build_kaggle_client(iid) as kc:
        try:
            sreq = ApiSaveKernelRequest()
            sreq.slug = full_slug
            sreq.new_title = f"TRD Conn Interactive K{iid} {tag}"
            sreq.text = f'print("INTERACTIVE PROBE K{iid}")\n'
            sreq.language = "python"
            sreq.kernel_type = "script"
            sreq.is_private = True
            sreq.enable_gpu = False
            sreq.enable_tpu = False
            sreq.enable_internet = False
            sresp = kc.kernels.kernels_api_client.save_kernel(sreq)
            print(f"[SAVE_KERNEL] ref={sresp.ref} kernel_id={sresp.kernel_id} err={sresp.error!r}", flush=True)
        except Exception as exc:
            print(f"[SAVE_KERNEL ERR] {exc}", flush=True)

        op = None
        try:
            creq = ApiCreateKernelSessionRequest()
            creq.slug = full_slug
            creq.language = "python"
            creq.kernel_type = "script"
            creq.enable_internet = False
            op = kc.kernels.kernels_api_client.create_kernel_session(creq)
            print(f"[CREATE_KERNEL_SESSION] op={op}", flush=True)
        except Exception as exc:
            print(f"[CREATE_KERNEL_SESSION ERR] {exc}", flush=True)

        # Best-effort cancel if an integer kernelSessionId/metadata id was returned, then always delete_kernel.
        try:
            if op is not None:
                meta = getattr(op, "metadata", None) or {}
                sid = meta.get("kernelSessionId") if isinstance(meta, dict) else getattr(meta, "kernelSessionId", None)
                if sid:
                    can_req = ApiCancelKernelSessionRequest()
                    can_req.kernel_session_id = int(sid)
                    cresp = kc.kernels.kernels_api_client.cancel_kernel_session(can_req)
                    print(f"[CANCEL_SESSION] sid={sid} err={cresp.error_message!r}", flush=True)
        except Exception as exc:
            print(f"[CANCEL_SESSION WARN] {exc}", flush=True)

        ok, dmsg = _delete_kernel_safe(kc, user, slug_name)
        print(f"[PROBE CLEANUP] delete_kernel {full_slug} -> ok={ok} ({dmsg})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sever, clean & rebuild fresh Kaggle K1-K6 connections.")
    parser.add_argument("--instances", default="1,2,3,4,5,6", help="Comma-separated instance IDs (default: 1,2,3,4,5,6)")
    parser.add_argument("--sever", action="store_true", help="Sever local caches, profiles, scratch state, and remote queued trd-* jobs")
    parser.add_argument("--verify", action="store_true", help="Verify K1-K6 isolated CLI, token introspection, quotas, and datasets")
    parser.add_argument("--push-canaries", action="store_true", help="Push paced 8s-apart 0-dataset CPU canary probes")
    parser.add_argument("--check-canaries", action="store_true", help="Check status of pushed canary probes")
    parser.add_argument("--cleanup-canaries", action="store_true", help="Delete temporary canary probes and staging state")
    parser.add_argument("--probe-interactive", type=int, default=0, help="Run single interactive session diagnostic probe on given instance ID")
    args = parser.parse_args()

    instances = _parse_instances(args.instances)
    if args.sever:
        run_sever(instances)
    if args.verify:
        run_verify(instances)
    if args.push_canaries:
        run_push_canaries(instances)
    if args.check_canaries:
        run_check_canaries()
    if args.cleanup_canaries:
        run_cleanup_canaries()
    if args.probe_interactive:
        run_probe_interactive(int(args.probe_interactive))


if __name__ == "__main__":
    main()
