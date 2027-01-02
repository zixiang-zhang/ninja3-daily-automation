"""Automatic & on-demand storage hygiene for runtime screenshots, debug artifacts, and old logs.

Safety invariants:
  - NEVER deletes persistent user/game ledgers (`history.json`, `history_report.txt`,
    `checkpoint.json`, `redeemed_codes.json`, `boss_lady_quiz*.json`, `module_test_history.json`).
  - Automatic pruning (`auto_prune_runtime_artifacts`) ONLY trims known runtime outputs
    (`errors/`, `rewards/`, `failure_bundles/`, `module_tests/`, loose images in `logs/`,
    rotated `.log` files, and stale temp ADB captures) by age & count caps.
  - User-triggered deep cleanup (`deep_clean_screenshots_and_cache`) additionally reclaims
    stale exploration/debug subdirectories inside `logs/` while strictly preserving all ledgers.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

logger = logging.getLogger("nmd3.cleanup")

PROTECTED_ROOT_FILES = {
    "history.json",
    "history_report.txt",
    "checkpoint.json",
    "redeemed_codes.json",
    "module_test_history.json",
    "gui.log",
}
PROTECTED_ROOT_PREFIXES = (
    "boss_lady_quiz",
    "cabin_",
    "history.corrupt.",
    "checkpoint.json.corrupt",
)
KNOWN_RUNTIME_SUBDIRS = {"rewards", "errors", "failure_bundles", "module_tests"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tmp"}


def _is_protected_root_file(name: str) -> bool:
    low = name.lower()
    if low in PROTECTED_ROOT_FILES:
        return True
    return any(low.startswith(p) for p in PROTECTED_ROOT_PREFIXES)


def _dir_size_and_count(path: Path) -> Tuple[int, int]:
    total_bytes = 0
    total_files = 0
    if not path.exists():
        return 0, 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total_bytes += p.stat().st_size
                total_files += 1
            except OSError:
                pass
    return total_bytes, total_files


def _prune_files_by_age_and_cap(
    files: Iterable[Path],
    *,
    keep_newest: int,
    max_age_days: float,
    now_ts: float,
) -> Tuple[int, int]:
    entries: List[Tuple[float, int, Path]] = []
    for p in files:
        if not p.is_file():
            continue
        try:
            st = p.stat()
            entries.append((st.st_mtime, st.st_size, p))
        except OSError:
            pass
    entries.sort(key=lambda x: x[0], reverse=True)
    cutoff = now_ts - max(0.0, max_age_days) * 86400.0
    removed = 0
    freed = 0
    for idx, (mtime, size, p) in enumerate(entries):
        if idx >= keep_newest or (max_age_days > 0 and mtime < cutoff):
            try:
                p.unlink()
                removed += 1
                freed += size
            except OSError:
                pass
    return removed, freed


def _prune_subdirs_by_cap(parent: Path, *, keep_newest: int, preserve_files: set[str] | None = None) -> Tuple[int, int]:
    if not parent.is_dir():
        return 0, 0
    preserve = {s.lower() for s in (preserve_files or set())}
    dirs: List[Tuple[float, Path]] = []
    for child in parent.iterdir():
        if child.is_dir():
            try:
                dirs.append((child.stat().st_mtime, child))
            except OSError:
                pass
    dirs.sort(key=lambda x: x[0], reverse=True)
    removed = 0
    freed = 0
    for idx, (_, d) in enumerate(dirs):
        if idx >= keep_newest:
            sz, cnt = _dir_size_and_count(d)
            try:
                shutil.rmtree(d)
                removed += max(1, cnt)
                freed += sz
            except OSError:
                pass
    # Also remove stray images directly inside parent unless preserved
    for child in parent.iterdir():
        if child.is_file() and child.name.lower() not in preserve and child.suffix.lower() in IMAGE_EXTS:
            try:
                sz = child.stat().st_size
                child.unlink()
                removed += 1
                freed += sz
            except OSError:
                pass
    return removed, freed


def get_storage_stats(log_dir: str | Path) -> Dict[str, Any]:
    """Compute fast disk breakdown of screenshots, debug junk, and logs inside `log_dir`."""
    root = Path(log_dir)
    if not root.exists():
        return {
            "total_bytes": 0, "total_mb": 0.0,
            "cleanable_bytes": 0, "cleanable_mb": 0.0, "cleanable_files": 0,
            "rewards_files": 0, "rewards_mb": 0.0,
            "errors_files": 0, "errors_mb": 0.0,
            "debug_files": 0, "debug_mb": 0.0,
            "logs_files": 0, "logs_mb": 0.0,
        }

    rewards_b, rewards_n = _dir_size_and_count(root / "rewards")
    errors_b, errors_n = _dir_size_and_count(root / "errors")

    debug_b = 0
    debug_n = 0
    logs_b = 0
    logs_n = 0
    protected_b = 0

    for child in root.iterdir():
        if child.is_dir():
            name = child.name
            if name in ("rewards", "errors"):
                continue
            b, n = _dir_size_and_count(child)
            debug_b += b
            debug_n += n
        elif child.is_file():
            try:
                sz = child.stat().st_size
            except OSError:
                continue
            if _is_protected_root_file(child.name):
                protected_b += sz
            elif child.suffix.lower() in IMAGE_EXTS:
                debug_b += sz
                debug_n += 1
            elif child.suffix.lower() in (".log", ".txt"):
                logs_b += sz
                logs_n += 1
            else:
                protected_b += sz

    cleanable_b = rewards_b + errors_b + debug_b
    cleanable_n = rewards_n + errors_n + debug_n
    total_b = cleanable_b + logs_b + protected_b

    return {
        "total_bytes": total_b,
        "total_mb": round(total_b / (1024 * 1024), 2),
        "cleanable_bytes": cleanable_b,
        "cleanable_mb": round(cleanable_b / (1024 * 1024), 2),
        "cleanable_files": cleanable_n,
        "rewards_files": rewards_n,
        "rewards_mb": round(rewards_b / (1024 * 1024), 2),
        "errors_files": errors_n,
        "errors_mb": round(errors_b / (1024 * 1024), 2),
        "debug_files": debug_n,
        "debug_mb": round(debug_b / (1024 * 1024), 2),
        "logs_files": logs_n,
        "logs_mb": round(logs_b / (1024 * 1024), 2),
    }


def auto_prune_runtime_artifacts(
    log_dir: str | Path,
    *,
    keep_error_shots: int = 15,
    keep_reward_shots: int = 40,
    keep_error_days: float = 3.0,
    keep_reward_days: float = 7.0,
    keep_logs: int = 15,
    keep_failure_bundles: int = 12,
    keep_module_tests: int = 15,
) -> Dict[str, Any]:
    """Silently prune expired/excess runtime screenshots, bundles, temp ADB frames & old logs."""
    root = Path(log_dir)
    if not root.exists():
        return {"removed": 0, "freed_bytes": 0, "freed_mb": 0.0}

    now_ts = time.time()
    total_removed = 0
    total_freed = 0

    def _acc(pair: Tuple[int, int]) -> None:
        nonlocal total_removed, total_freed
        total_removed += pair[0]
        total_freed += pair[1]

    # 1. Error diagnostic screenshots (keep newest N within max days)
    err_dir = root / "errors"
    if err_dir.is_dir():
        _acc(_prune_files_by_age_and_cap(
            (p for p in err_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS),
            keep_newest=keep_error_shots, max_age_days=keep_error_days, now_ts=now_ts,
        ))

    # 2. Reward/settlement screenshots (keep newest N within max days)
    rew_dir = root / "rewards"
    if rew_dir.is_dir():
        _acc(_prune_files_by_age_and_cap(
            (p for p in rew_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS),
            keep_newest=keep_reward_shots, max_age_days=keep_reward_days, now_ts=now_ts,
        ))

    # 3. Failure bundles & single-module test artifacts
    _acc(_prune_subdirs_by_cap(root / "failure_bundles", keep_newest=keep_failure_bundles))
    _acc(_prune_subdirs_by_cap(root / "module_tests", keep_newest=keep_module_tests, preserve_files={"history.json"}))

    # 4. Loose stray images directly inside logs/ older than 6 hours
    loose_imgs = [
        p for p in root.iterdir()
        if p.is_file() and not _is_protected_root_file(p.name) and p.suffix.lower() in IMAGE_EXTS
    ]
    _acc(_prune_files_by_age_and_cap(loose_imgs, keep_newest=0, max_age_days=0.25, now_ts=now_ts))

    # 5. Rotated text log files (keep newest N, never touch protected files)
    log_files = [
        p for p in root.iterdir()
        if p.is_file() and not _is_protected_root_file(p.name) and p.suffix.lower() == ".log"
    ]
    _acc(_prune_files_by_age_and_cap(log_files, keep_newest=keep_logs, max_age_days=14.0, now_ts=now_ts))

    # 6. Stale ADB fallback temp frames in OS temp dir (>1h old)
    try:
        tmp_dir = Path(tempfile.gettempdir())
        stale_caps = [p for p in tmp_dir.glob("_nmd3_cap_*.png") if p.is_file()]
        _acc(_prune_files_by_age_and_cap(stale_caps, keep_newest=0, max_age_days=1.0 / 24.0, now_ts=now_ts))
    except OSError:
        pass

    return {
        "removed": total_removed,
        "freed_bytes": total_freed,
        "freed_mb": round(total_freed / (1024 * 1024), 2),
    }


def deep_clean_screenshots_and_cache(log_dir: str | Path, *, keep_recent_logs: int = 5) -> Dict[str, Any]:
    """One-click deep cleanup of all screenshots, debug probe folders, and old logs.

    Strictly preserves `history.json`, `history_report.txt`, `checkpoint.json`,
    `redeemed_codes.json`, `boss_lady_quiz*.json`, and `module_test_history.json`.
    """
    root = Path(log_dir)
    if not root.exists():
        return {"removed": 0, "freed_bytes": 0, "freed_mb": 0.0}

    removed = 0
    freed = 0

    for child in list(root.iterdir()):
        if child.is_dir():
            name = child.name
            if name in ("rewards", "errors"):
                for f in list(child.rglob("*")):
                    if f.is_file():
                        try:
                            sz = f.stat().st_size
                            f.unlink()
                            removed += 1
                            freed += sz
                        except OSError:
                            pass
            elif name == "module_tests":
                for sub in list(child.iterdir()):
                    if sub.is_dir():
                        sz, cnt = _dir_size_and_count(sub)
                        try:
                            shutil.rmtree(sub)
                            removed += max(1, cnt)
                            freed += sz
                        except OSError:
                            pass
                    elif sub.is_file() and sub.name.lower() != "history.json":
                        try:
                            sz = sub.stat().st_size
                            sub.unlink()
                            removed += 1
                            freed += sz
                        except OSError:
                            pass
            else:
                # failure_bundles and any stale exploration/debug probe folders inside logs/
                sz, cnt = _dir_size_and_count(child)
                try:
                    shutil.rmtree(child)
                    removed += max(1, cnt)
                    freed += sz
                except OSError:
                    pass
        elif child.is_file():
            if _is_protected_root_file(child.name):
                continue
            if child.suffix.lower() in IMAGE_EXTS:
                try:
                    sz = child.stat().st_size
                    child.unlink()
                    removed += 1
                    freed += sz
                except OSError:
                    pass

    # Also trim older .log files, keeping newest few for active troubleshooting
    now_ts = time.time()
    log_files = [
        p for p in root.iterdir()
        if p.is_file() and not _is_protected_root_file(p.name) and p.suffix.lower() == ".log"
    ]
    r_log, f_log = _prune_files_by_age_and_cap(log_files, keep_newest=keep_recent_logs, max_age_days=30.0, now_ts=now_ts)
    removed += r_log
    freed += f_log

    # Clean stale ADB fallback temp frames
    try:
        for p in Path(tempfile.gettempdir()).glob("_nmd3_cap_*.png"):
            if p.is_file():
                try:
                    sz = p.stat().st_size
                    p.unlink()
                    removed += 1
                    freed += sz
                except OSError:
                    pass
    except OSError:
        pass

    return {
        "removed": removed,
        "freed_bytes": freed,
        "freed_mb": round(freed / (1024 * 1024), 2),
    }
