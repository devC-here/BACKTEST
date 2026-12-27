"""Immutable release lock guard for v5.3 deployment artifacts.

Validates that all 69 protected v5.3 release files (67 non-bytecode files
under v5.3/** plus 2 companion deployment scripts) remain byte-identical,
OS Read-Only, free of extra or missing non-bytecode files, and protected
against append-mode writes. Also verifies that V53_IMMUTABLE_LOCK_MANIFEST.json
itself is OS Read-Only, contains zero forbidden currency symbols, and contains
zero forbidden dictionary keys.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MANIFEST_REL_PATH = "v5.4_streak_lab/V53_IMMUTABLE_LOCK_MANIFEST.json"
DEFAULT_WRITE_PROBE_REL_PATH = "v5.3/deployed_config.json"
EXPECTED_V53_TREE_COUNT = 67
EXPECTED_COMPANION_COUNT = 2
EXPECTED_TOTAL_COUNT = EXPECTED_V53_TREE_COUNT + EXPECTED_COMPANION_COUNT

_FORBIDDEN_BYTE = bytes([36])
_FORBIDDEN_CHAR = chr(36)
_FORBIDDEN_KEY_TOKENS = (chr(36), "".join(("u", "s", "d")), "".join(("d", "o", "l", "l", "a", "r")))
_BYTECODE_SUFFIXES = frozenset({".pyc", ".pyo"})
_ALLOWED_GROUPS = frozenset({"v5.3_tree", "v5.3_companion"})


class V53LockViolationError(RuntimeError):
    """Raised when any v5.3 immutability or lock-manifest check fails."""


def _default_root_dir() -> Path:
    return Path(__file__).resolve().parent.parent


def _is_bytecode_path(rel_path: Path) -> bool:
    return any(part.lower() == "__pycache__" for part in rel_path.parts) or (
        rel_path.suffix.lower() in _BYTECODE_SUFFIXES
    )


def _sha256_and_size(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
            total += len(chunk)
    return digest.hexdigest(), total


def _is_os_read_only(path: Path) -> bool:
    st = path.stat()
    mode_ro = not bool(st.st_mode & stat.S_IWRITE)
    if os.name == "nt":
        file_attrs = getattr(st, "st_file_attributes", None)
        win_ro_flag = getattr(stat, "FILE_ATTRIBUTE_READONLY", 0x1)
        if file_attrs is not None:
            return mode_ro and bool(file_attrs & win_ro_flag)
    return mode_ro


def _find_forbidden_keys(node: Any, path_prefix: str = "") -> list[str]:
    bad: list[str] = []
    if isinstance(node, dict):
        for key, value in node.items():
            key_str = str(key)
            key_low = key_str.lower()
            loc = f"{path_prefix}.{key_str}" if path_prefix else key_str
            if any(tok in key_low for tok in _FORBIDDEN_KEY_TOKENS):
                bad.append(loc)
            bad.extend(_find_forbidden_keys(value, loc))
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            bad.extend(_find_forbidden_keys(item, f"{path_prefix}[{idx}]"))
    return bad


def _is_safe_posix_rel_path(rel_str: str) -> bool:
    if not rel_str or "\\" in rel_str or rel_str.startswith("/"):
        return False
    parts = rel_str.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return False
    if ":" in parts[0]:
        return False
    return True


def _validate_manifest(manifest_path: Path) -> tuple[dict[str, Any], str, list[str]]:
    errors: list[str] = []
    if not manifest_path.exists():
        return {}, "", [f"Lock manifest missing: {manifest_path}"]
    if manifest_path.is_symlink() or not manifest_path.is_file():
        return {}, "", [f"Lock manifest is not a regular file: {manifest_path}"]

    if not _is_os_read_only(manifest_path):
        errors.append(f"Lock manifest is not OS Read-Only: {manifest_path}")

    raw = manifest_path.read_bytes()
    manifest_sha256 = hashlib.sha256(raw).hexdigest()
    forbidden_count = raw.count(_FORBIDDEN_BYTE)
    if forbidden_count > 0:
        errors.append(f"Lock manifest contains {forbidden_count} forbidden currency byte(s)")

    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        errors.append(f"Lock manifest JSON parse failed: {exc}")
        return {}, manifest_sha256, errors

    if not isinstance(data, dict):
        errors.append("Lock manifest root must be a JSON object")
        return {}, manifest_sha256, errors

    bad_keys = _find_forbidden_keys(data)
    if bad_keys:
        errors.append(f"Lock manifest contains forbidden dict key(s): {bad_keys[:10]}")

    files = data.get("files")
    if not isinstance(files, list) or not files:
        errors.append("Lock manifest 'files' must be a non-empty list of objects")
        return data, manifest_sha256, errors

    seen: set[str] = set()
    tree_count = 0
    comp_count = 0
    for idx, entry in enumerate(files):
        if not isinstance(entry, dict):
            errors.append(f"Manifest entry[{idx}] is not an object")
            continue
        rel = entry.get("rel_path")
        size = entry.get("bytes")
        sha = entry.get("sha256")
        group = entry.get("group")
        locked_utc = entry.get("locked_utc")

        if not isinstance(rel, str) or not _is_safe_posix_rel_path(rel):
            errors.append(f"Manifest entry[{idx}] has invalid POSIX rel_path: {rel!r}")
            continue
        if rel in seen:
            errors.append(f"Manifest contains duplicate rel_path: {rel}")
            continue
        seen.add(rel)

        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            errors.append(f"Manifest entry {rel} has invalid bytes: {size!r}")
        if not isinstance(sha, str) or len(sha) != 64 or any(
            ch not in "0123456789abcdef" for ch in sha
        ):
            errors.append(f"Manifest entry {rel} has invalid lowercase sha256: {sha!r}")
        if group not in _ALLOWED_GROUPS:
            errors.append(f"Manifest entry {rel} has invalid group: {group!r}")
        elif group == "v5.3_tree":
            tree_count += 1
            if not rel.startswith("v5.3/"):
                errors.append(f"Manifest v5.3_tree entry outside v5.3/: {rel}")
        else:
            comp_count += 1
            if rel.startswith("v5.3/"):
                errors.append(f"Manifest v5.3_companion entry inside v5.3/: {rel}")
        if not isinstance(locked_utc, str) or not locked_utc:
            errors.append(f"Manifest entry {rel} missing locked_utc")

    exp_tree = data.get("expected_v53_tree_count", EXPECTED_V53_TREE_COUNT)
    exp_comp = data.get("expected_companion_count", EXPECTED_COMPANION_COUNT)
    exp_total = data.get("total_protected_count", EXPECTED_TOTAL_COUNT)
    if tree_count != exp_tree:
        errors.append(f"Manifest v5.3_tree count mismatch: actual={tree_count} expected={exp_tree}")
    if comp_count != exp_comp:
        errors.append(f"Manifest v5.3_companion count mismatch: actual={comp_count} expected={exp_comp}")
    if len(seen) != exp_total:
        errors.append(f"Manifest total count mismatch: actual={len(seen)} expected={exp_total}")

    return data, manifest_sha256, errors


def assert_v53_immutable(
    root_dir: str | Path | None = None,
    check_write_denied: bool = True,
) -> dict[str, Any]:
    """Verify all locked v5.3 release files and the lock manifest itself.

    Raises V53LockViolationError (subclass of RuntimeError) on any mismatch.
    """
    root = Path(root_dir).resolve() if root_dir is not None else _default_root_dir()
    manifest_path = root / Path(*MANIFEST_REL_PATH.split("/"))

    data, manifest_sha256, errors = _validate_manifest(manifest_path)
    if not data or not isinstance(data.get("files"), list):
        raise V53LockViolationError(
            "[V53-LOCK-VIOLATION] " + "; ".join(errors or ["invalid manifest"])
        )

    entries: list[dict[str, Any]] = data["files"]
    expected_tree_paths = {
        e["rel_path"]
        for e in entries
        if isinstance(e, dict) and e.get("group") == "v5.3_tree" and isinstance(e.get("rel_path"), str)
    }
    expected_comp_paths = {
        e["rel_path"]
        for e in entries
        if isinstance(e, dict)
        and e.get("group") == "v5.3_companion"
        and isinstance(e.get("rel_path"), str)
    }

    # 1. Exact non-bytecode file-set check under v5.3/**
    v53_dir = root / "v5.3"
    actual_tree_paths: set[str] = set()
    bytecode_ignored_count = 0
    if not v53_dir.is_dir():
        errors.append(f"Protected directory missing: {v53_dir}")
    else:
        for item in v53_dir.rglob("*"):
            if item.is_dir() and not item.is_symlink():
                continue
            rel = item.relative_to(root)
            if _is_bytecode_path(rel):
                bytecode_ignored_count += 1
                continue
            if item.is_symlink():
                errors.append(f"Unexpected symlink inside v5.3/: {rel.as_posix()}")
                continue
            actual_tree_paths.add(rel.as_posix())

        missing_tree = sorted(expected_tree_paths - actual_tree_paths)
        extra_tree = sorted(actual_tree_paths - expected_tree_paths)
        if missing_tree:
            errors.append(f"Missing v5.3 files ({len(missing_tree)}): {missing_tree[:10]}")
        if extra_tree:
            errors.append(f"Extra non-bytecode v5.3 files ({len(extra_tree)}): {extra_tree[:10]}")

    # 2. Byte size, SHA-256, and OS Read-Only verification for every locked file
    verified_count = 0
    ro_verified_count = 0
    entry_by_rel: dict[str, dict[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        rel_str = entry.get("rel_path")
        if not isinstance(rel_str, str) or not _is_safe_posix_rel_path(rel_str):
            continue
        entry_by_rel[rel_str] = entry
        full_path = root / Path(*rel_str.split("/"))
        if not full_path.exists():
            errors.append(f"Locked file missing: {rel_str}")
            continue
        if full_path.is_symlink() or not full_path.is_file():
            errors.append(f"Locked path is not a regular file: {rel_str}")
            continue

        if _is_os_read_only(full_path):
            ro_verified_count += 1
        else:
            errors.append(f"Locked file is not OS Read-Only: {rel_str}")

        actual_sha, actual_size = _sha256_and_size(full_path)
        exp_size = entry.get("bytes")
        exp_sha = entry.get("sha256")
        if actual_size != exp_size:
            errors.append(
                f"Size mismatch for {rel_str}: actual={actual_size} expected={exp_size}"
            )
            continue
        if actual_sha != exp_sha:
            errors.append(
                f"SHA256 mismatch for {rel_str}: actual={actual_sha} expected={exp_sha}"
            )
            continue
        verified_count += 1

    # 3. Active append-mode PermissionError probe on v5.3/deployed_config.json
    write_probe_rel = data.get("write_probe_rel_path", DEFAULT_WRITE_PROBE_REL_PATH)
    write_denied_ok = False
    if check_write_denied:
        if not isinstance(write_probe_rel, str) or write_probe_rel not in entry_by_rel:
            errors.append(f"Write probe path not in lock manifest: {write_probe_rel!r}")
        else:
            probe_path = root / Path(*write_probe_rel.split("/"))
            if probe_path.is_file() and not probe_path.is_symlink():
                pre_sha, pre_size = _sha256_and_size(probe_path)
                try:
                    # Never write a byte even if open unexpectedly succeeds.
                    with open(probe_path, "a", encoding="utf-8"):
                        pass
                except PermissionError:
                    write_denied_ok = True
                except OSError as exc:
                    errors.append(
                        f"Write probe raised unexpected OSError instead of PermissionError on "
                        f"{write_probe_rel}: {exc!r}"
                    )
                else:
                    errors.append(
                        f"Write probe succeeded (expected PermissionError) on {write_probe_rel}"
                    )
                post_sha, post_size = _sha256_and_size(probe_path)
                if post_size != pre_size or post_sha != pre_sha:
                    errors.append(
                        f"Write probe altered {write_probe_rel}: "
                        f"pre=({pre_size},{pre_sha}) post=({post_size},{post_sha})"
                    )
                    write_denied_ok = False
            else:
                errors.append(f"Write probe file missing: {write_probe_rel}")

    if errors:
        raise V53LockViolationError(
            "[V53-LOCK-VIOLATION] " + " | ".join(errors)
        )

    return {
        "ok": True,
        "root_dir": str(root),
        "manifest_rel_path": MANIFEST_REL_PATH,
        "manifest_sha256": manifest_sha256,
        "manifest_read_only": True,
        "v53_tree_count": len(expected_tree_paths),
        "companion_count": len(expected_comp_paths),
        "total_protected_count": len(entry_by_rel),
        "sha256_verified_count": verified_count,
        "read_only_verified_count": ro_verified_count,
        "bytecode_ignored_count": bytecode_ignored_count,
        "write_probe_rel_path": write_probe_rel,
        "write_denied_checked": check_write_denied,
        "write_denied_ok": write_denied_ok,
    }


def _set_read_only(path: Path) -> None:
    os.chmod(path, stat.S_IREAD)


def _set_writable(path: Path) -> None:
    if path.exists():
        os.chmod(path, stat.S_IREAD | stat.S_IWRITE)


def _write_sandbox(
    base: Path,
    file_contents: dict[str, bytes],
    manifest_override: dict[str, Any] | None = None,
    raw_manifest_bytes: bytes | None = None,
    lock_manifest: bool = True,
    writable_files: set[str] | None = None,
) -> Path:
    writable_files = writable_files or set()
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    entries: list[dict[str, Any]] = []
    tree_cnt = 0
    comp_cnt = 0
    for rel_str, payload in sorted(file_contents.items()):
        fp = base / Path(*rel_str.split("/"))
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_bytes(payload)
        if rel_str in writable_files:
            _set_writable(fp)
        else:
            _set_read_only(fp)
        sha = hashlib.sha256(payload).hexdigest()
        group = "v5.3_tree" if rel_str.startswith("v5.3/") else "v5.3_companion"
        if group == "v5.3_tree":
            tree_cnt += 1
        else:
            comp_cnt += 1
        entries.append(
            {
                "rel_path": rel_str,
                "bytes": len(payload),
                "sha256": sha,
                "group": group,
                "locked_utc": now_utc,
            }
        )

    manifest_path = base / Path(*MANIFEST_REL_PATH.split("/"))
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if raw_manifest_bytes is not None:
        manifest_path.write_bytes(raw_manifest_bytes)
    else:
        manifest_obj: dict[str, Any] = {
            "schema": "trd_v5_3_immutable_lock_manifest_v1",
            "locked_version": "v5.3.0",
            "locked_utc": now_utc,
            "expected_v53_tree_count": tree_cnt,
            "expected_companion_count": comp_cnt,
            "total_protected_count": tree_cnt + comp_cnt,
            "bytecode_ignored_patterns": ["__pycache__", "*.pyc", "*.pyo"],
            "write_probe_rel_path": DEFAULT_WRITE_PROBE_REL_PATH,
            "files": entries,
        }
        if manifest_override is not None:
            manifest_obj.update(manifest_override)
        manifest_path.write_text(
            json.dumps(manifest_obj, indent=2) + "\n",
            encoding="utf-8",
        )
    if lock_manifest:
        _set_read_only(manifest_path)
    else:
        _set_writable(manifest_path)
    return manifest_path


def _unlock_tree(base: Path) -> None:
    if not base.exists():
        return
    for p in base.rglob("*"):
        if p.is_file() and not p.is_symlink():
            try:
                _set_writable(p)
            except OSError:
                pass


def _expect_violation(label: str, fn: Any, expected_substr: str) -> None:
    try:
        fn()
    except V53LockViolationError as exc:
        msg = str(exc)
        if expected_substr not in msg:
            raise AssertionError(
                f"Self-test case {label} raised wrong message: expected {expected_substr!r} in {msg!r}"
            ) from exc
        return
    raise AssertionError(f"Self-test case {label} did not raise V53LockViolationError")


def _run_self_test(root_dir: str | Path | None = None) -> dict[str, Any]:
    root = Path(root_dir).resolve() if root_dir is not None else _default_root_dir()

    # 1. Live workspace verification (all 69 files + manifest + append PermissionError probe)
    live_summary = assert_v53_immutable(root_dir=root, check_write_denied=True)

    # 2. Source hygiene check on this guard script itself
    guard_raw = Path(__file__).read_bytes()
    if _FORBIDDEN_BYTE in guard_raw:
        raise AssertionError("v53_lock_guard.py contains forbidden currency byte")

    # 3. Synthetic negative-path tests inside isolated temp dirs (never touches real v5.3/)
    base_files = {
        "v5.3/deployed_config.json": b'{"active_version": "v5.3.0"}\n',
        "ta_edge_sop/v53_deploy_engine.py": b"# stub companion\n",
    }
    cases_passed: list[str] = []

    with tempfile.TemporaryDirectory(prefix="v53_lock_selftest_") as td:
        td_path = Path(td)
        try:
            # A: Clean sandbox + ignored __pycache__/*.pyc passes
            s_a = td_path / "case_a"
            _write_sandbox(s_a, base_files)
            pyc = s_a / "v5.3" / "strategies" / "__pycache__" / "demo.cpython-314.pyc"
            pyc.parent.mkdir(parents=True, exist_ok=True)
            pyc.write_bytes(b"bytecode")
            res_a = assert_v53_immutable(s_a, check_write_denied=True)
            assert res_a["ok"] and res_a["bytecode_ignored_count"] == 1
            cases_passed.append("clean_plus_ignored_pyc")

            # B: Extra non-bytecode file under v5.3/ fails
            s_b = td_path / "case_b"
            _write_sandbox(s_b, base_files)
            extra = s_b / "v5.3" / "unexpected.txt"
            extra.write_bytes(b"extra")
            _expect_violation(
                "extra_v53_file",
                lambda: assert_v53_immutable(s_b, check_write_denied=True),
                "Extra non-bytecode v5.3 files",
            )
            cases_passed.append("reject_extra_v53_file")

            # C: Missing file under v5.3/ fails
            s_c = td_path / "case_c"
            _write_sandbox(s_c, base_files)
            target_c = s_c / "v5.3" / "deployed_config.json"
            _set_writable(target_c)
            target_c.unlink()
            _expect_violation(
                "missing_v53_file",
                lambda: assert_v53_immutable(s_c, check_write_denied=True),
                "Missing v5.3 files",
            )
            cases_passed.append("reject_missing_v53_file")

            # D: 1-byte content tamper (even re-locked RO) fails SHA256/size
            s_d = td_path / "case_d"
            _write_sandbox(s_d, base_files)
            target_d = s_d / "v5.3" / "deployed_config.json"
            _set_writable(target_d)
            target_d.write_bytes(b'{"active_version": "v5.3.1"}\n')
            _set_read_only(target_d)
            _expect_violation(
                "tampered_content",
                lambda: assert_v53_immutable(s_d, check_write_denied=True),
                "SHA256 mismatch",
            )
            cases_passed.append("reject_sha256_tamper")

            # E: Writable protected file fails Read-Only + write probe
            s_e = td_path / "case_e"
            _write_sandbox(s_e, base_files, writable_files={"v5.3/deployed_config.json"})
            _expect_violation(
                "writable_protected_file",
                lambda: assert_v53_immutable(s_e, check_write_denied=True),
                "not OS Read-Only",
            )
            cases_passed.append("reject_writable_protected_file")

            # F: Writable manifest fails Read-Only
            s_f = td_path / "case_f"
            _write_sandbox(s_f, base_files, lock_manifest=False)
            _expect_violation(
                "writable_manifest",
                lambda: assert_v53_immutable(s_f, check_write_denied=True),
                "Lock manifest is not OS Read-Only",
            )
            cases_passed.append("reject_writable_manifest")

            # G: Forbidden dict key inside manifest fails
            s_g = td_path / "case_g"
            bad_key_name = "".join(("test_", "u", "s", "d", "_key"))
            _write_sandbox(s_g, base_files, manifest_override={bad_key_name: 1})
            _expect_violation(
                "forbidden_manifest_key",
                lambda: assert_v53_immutable(s_g, check_write_denied=True),
                "forbidden dict key",
            )
            cases_passed.append("reject_forbidden_manifest_key")

            # H: Forbidden bare currency byte inside manifest fails
            s_h = td_path / "case_h"
            m_path = _write_sandbox(s_h, base_files)
            _set_writable(m_path)
            raw_bad = m_path.read_bytes().replace(
                b'"v5.3.0"', f'"v5.3.0{_FORBIDDEN_CHAR}"'.encode("utf-8")
            )
            m_path.write_bytes(raw_bad)
            _set_read_only(m_path)
            _expect_violation(
                "forbidden_manifest_byte",
                lambda: assert_v53_immutable(s_h, check_write_denied=True),
                "forbidden currency byte",
            )
            cases_passed.append("reject_forbidden_manifest_byte")
        finally:
            _unlock_tree(td_path)

    # 4. Re-confirm live workspace untouched after self-test
    post_summary = assert_v53_immutable(root_dir=root, check_write_denied=True)
    assert post_summary["manifest_sha256"] == live_summary["manifest_sha256"]

    return {
        "self_test": "PASS",
        "guard_forbidden_bytes": 0,
        "sandbox_cases_passed": cases_passed,
        "live": post_summary,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify immutability of locked v5.3 release artifacts."
    )
    parser.add_argument("--verify", action="store_true", help="Verify live lock manifest and all 69 files.")
    parser.add_argument("--self-test", action="store_true", help="Run live verification plus isolated tamper tests.")
    parser.add_argument("--root", type=str, default=None, help="Optional workspace root override.")
    parser.add_argument(
        "--no-write-probe",
        action="store_true",
        help="Skip active append-mode PermissionError probe.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not args.verify and not args.self_test:
        args.verify = True

    try:
        if args.self_test:
            result = _run_self_test(root_dir=args.root)
            print("[V53 LOCK SELF-TEST PASS]")
            print(json.dumps(result, indent=2))
        else:
            result = assert_v53_immutable(
                root_dir=args.root,
                check_write_denied=not args.no_write_probe,
            )
            print("[V53 LOCK VERIFY PASS]")
            print(json.dumps(result, indent=2))
    except Exception as exc:
        print(f"[V53 LOCK FAIL] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
