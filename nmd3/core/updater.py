"""One-click authenticated self-updater (Parrot-style download -> verify SHA-256 -> replace -> relaunch).

Security invariants:
  - Package download requires active (invite_code, machine_id) authentication.
  - Downloaded zip is verified against the server-supplied SHA-256 digest before extraction.
  - Zip extraction validates every member path against directory traversal (Zip Slip).
  - User data (`config.yaml`, `logs/`, `routes/`) is STRICTLY preserved across updates.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import requests

from nmd3.core import version as app_version
from nmd3.core.license import LicenseManager, ReleaseManifest, is_compiled_release

logger = logging.getLogger("nmd3.updater")

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_DETACHED_PROCESS = getattr(subprocess, "DETACHED_PROCESS", 0)


def parse_version_tuple(ver: str) -> tuple[int, ...]:
    nums = [int(x) for x in re.findall(r"\d+", str(ver or "0"))]
    while len(nums) < 3:
        nums.append(0)
    return tuple(nums[:4])


def compare_versions(a: str, b: str) -> int:
    va, vb = parse_version_tuple(a), parse_version_tuple(b)
    return -1 if va < vb else (1 if va > vb else 0)


@dataclass
class UpdateCheckResult:
    current_version: str
    latest_version: str
    min_version: str
    update_available: bool
    force_required: bool
    has_package: bool
    sha256: str = ""
    release_notes: str = ""
    error: str = ""


def check_for_update(license_mgr: LicenseManager) -> UpdateCheckResult:
    """Refresh release manifest from license server and compare against APP_VERSION."""
    cur = str(getattr(app_version, "APP_VERSION", "1.0.0"))
    if not license_mgr.server_url:
        return UpdateCheckResult(
            current_version=cur,
            latest_version=cur,
            min_version=cur,
            update_available=False,
            force_required=False,
            has_package=False,
            error="当前未配置在线更新服务器",
        )
    st = license_mgr.verify_online(require_network=False)
    rel: ReleaseManifest = st.release
    latest = rel.latest_version or cur
    min_v = rel.min_version or cur
    avail = compare_versions(cur, latest) < 0
    forced = compare_versions(cur, min_v) < 0
    return UpdateCheckResult(
        current_version=cur,
        latest_version=latest,
        min_version=min_v,
        update_available=avail,
        force_required=forced,
        has_package=rel.has_package,
        sha256=rel.sha256,
        release_notes=rel.release_notes,
        error="" if st.valid else (st.reason or "授权未激活"),
    )


def download_update_zip(
    license_mgr: LicenseManager,
    expected_sha256: str = "",
    dest_dir: Optional[Path] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    http_post=None,
    http_get=None,
) -> Path:
    """Download authenticated update zip from `/api/download` and verify its SHA-256."""
    code = license_mgr.get_saved_code()
    if not code or not license_mgr.server_url:
        raise RuntimeError("尚未激活邀请码或未配置更新服务器，无法下载更新")

    post_fn = http_post or requests.post
    get_fn = http_get or requests.get
    out_dir = Path(dest_dir) if dest_dir else (Path(tempfile.gettempdir()) / "nmd3_update")
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / "update_pkg.zip"

    url = f"{license_mgr.server_url}/api/download"
    resp = post_fn(
        url,
        json={"code": code, "machine_id": license_mgr.machine_id()},
        stream=True,
        timeout=120.0,
    )
    if resp.status_code != 200:
        try:
            msg = resp.json().get("message") or resp.text[:200]
        except Exception:
            msg = f"HTTP {resp.status_code}"
        raise RuntimeError(f"下载更新被拒绝：{msg}")

    ctype = str(resp.headers.get("Content-Type") or "").lower()
    if "application/json" in ctype:
        data = resp.json()
        redir = str(data.get("redirect_url") or "")
        if not redir:
            raise RuntimeError(str(data.get("message") or "服务端未返回有效下载链接"))
        if not expected_sha256 and data.get("sha256"):
            expected_sha256 = str(data["sha256"])
        resp = get_fn(redir, stream=True, timeout=180.0)
        if resp.status_code != 200:
            raise RuntimeError(f"下载镜像更新包失败 (HTTP {resp.status_code})")

    total = int(resp.headers.get("Content-Length") or 0)
    hasher = hashlib.sha256()
    written = 0
    with zip_path.open("wb") as fh:
        for chunk in resp.iter_content(chunk_size=128 * 1024):
            if not chunk:
                continue
            fh.write(chunk)
            hasher.update(chunk)
            written += len(chunk)
            if progress_cb is not None:
                progress_cb(written, total)

    actual_sha = hasher.hexdigest().lower()
    exp = str(expected_sha256 or resp.headers.get("X-Package-Sha256") or "").strip().lower()
    if exp and actual_sha != exp:
        try:
            zip_path.unlink()
        except OSError:
            pass
        raise RuntimeError(f"更新包校验失败（SHA-256 不匹配），已丢弃以保护安全")
    return zip_path


def safe_extract_zip(zip_path: Path, target_dir: Path) -> Path:
    """Safely extract zip while blocking Zip-Slip path traversal, unwrapping single top-level folder."""
    if target_dir.exists():
        shutil.rmtree(target_dir, ignore_errors=True)
    target_dir.mkdir(parents=True, exist_ok=True)
    resolved_root = target_dir.resolve()

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            dest = (target_dir / info.filename).resolve()
            if not str(dest).startswith(str(resolved_root)):
                raise RuntimeError(f"检测到非法压缩包路径：{info.filename}")
        zf.extractall(target_dir)

    # If the archive contains a single top-level directory (e.g. `忍卷日常助手/`), unwrap it
    entries = list(target_dir.iterdir())
    if len(entries) == 1 and entries[0].is_dir():
        return entries[0]
    return target_dir


def current_app_root() -> Path:
    if is_compiled_release():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def prepare_and_launch_hot_update(zip_path: Path, *, app_dir: Optional[Path] = None, launch: bool = True) -> Path:
    """Stage extracted files and spawn detached Windows updater script that replaces binaries & restarts."""
    if not is_compiled_release() and launch:
        raise RuntimeError("源码开发模式不支持自覆盖更新，请直接 git pull 更新源码")

    work_dir = zip_path.parent
    staged = safe_extract_zip(zip_path, work_dir / "staged")
    target_dir = Path(app_dir) if app_dir else current_app_root()
    exe_path = Path(sys.executable).resolve()
    exe_name = exe_path.name if exe_path.suffix.lower() == ".exe" else "忍卷日常助手.exe"
    pid = os.getpid()

    # Never overwrite user's personal config, logs, or custom recorded routes during update!
    for preserve in ("config.yaml", "logs", "routes"):
        p = staged / preserve
        if p.is_file():
            p.unlink()
        elif p.is_dir():
            shutil.rmtree(p, ignore_errors=True)

    cmd_path = work_dir / "apply_update.cmd"
    script = f"""@echo off
chcp 65001 >nul
set PID={pid}
set SRC={staged}
set DST={target_dir}
set EXE={target_dir / exe_name}

:waitloop
tasklist /FI "PID eq %PID%" 2>nul | find /I "%PID%" >nul
if not errorlevel 1 (
    timeout /t 1 /nobreak >nul
    goto waitloop
)

robocopy "%SRC%" "%DST%" /E /IS /IT /R:5 /W:1 /NFL /NDL /NJH /NJS /NC /NS >nul
start "" "%EXE%"
rmdir /S /Q "{work_dir / 'staged'}" >nul 2>&1
del /F /Q "{zip_path}" >nul 2>&1
(goto) 2>nul & del "%~f0"
"""
    cmd_path.write_text(script, encoding="utf-8")

    if launch:
        subprocess.Popen(
            ["cmd.exe", "/c", str(cmd_path)],
            creationflags=_CREATE_NO_WINDOW | _DETACHED_PROCESS,
            close_fds=True,
        )
    return cmd_path
