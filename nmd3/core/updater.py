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
from nmd3.core.license import LicenseManager, LicenseStatus, ReleaseManifest, is_compiled_release

logger = logging.getLogger("nmd3.updater")

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_DETACHED_PROCESS = getattr(subprocess, "DETACHED_PROCESS", 0)


def parse_version_tuple(ver: str) -> tuple[int, ...]:
    nums = [int(x) for x in re.findall(r"\d+", str(ver or "0"))]
    while len(nums) < 4:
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


def check_for_update(license_mgr: LicenseManager, *, require_network: bool = False) -> UpdateCheckResult:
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
    return update_from_status(license_mgr.verify_online(require_network=require_network))


def update_from_status(st: LicenseStatus) -> UpdateCheckResult:
    """Use the release metadata returned by the just-completed activation or verification."""
    cur = app_version.APP_VERSION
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
        finally:
            if hasattr(resp, "close"):
                resp.close()
        raise RuntimeError(f"下载更新被拒绝：{msg}")

    ctype = str(resp.headers.get("Content-Type") or "").lower()
    if "application/json" in ctype:
        try:
            data = resp.json()
        finally:
            if hasattr(resp, "close"):
                resp.close()
        redir = str(data.get("redirect_url") or "")
        if not redir:
            raise RuntimeError(str(data.get("message") or "服务端未返回有效下载链接"))
        if not expected_sha256 and data.get("sha256"):
            expected_sha256 = str(data["sha256"])
        resp = get_fn(redir, stream=True, timeout=180.0)
        if resp.status_code != 200:
            if hasattr(resp, "close"):
                resp.close()
            raise RuntimeError(f"下载镜像更新包失败 (HTTP {resp.status_code})")

    exp = str(expected_sha256 or resp.headers.get("X-Package-Sha256") or "").strip().lower()
    auto_dir = dest_dir is None
    out_dir = Path(tempfile.mkdtemp(prefix="nmd3_update_")) if auto_dir else Path(dest_dir)
    zip_path = out_dir / "update_pkg.zip"
    partial = None
    try:
        if not re.fullmatch(r"[0-9a-f]{64}", exp):
            raise RuntimeError("缺少有效的更新包 SHA-256，已停止更新")
        total = int(resp.headers.get("Content-Length") or 0)
        hasher = hashlib.sha256()
        written = 0
        out_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=out_dir, suffix=".part", delete=False) as fh:
            partial = Path(fh.name)
            for chunk in resp.iter_content(chunk_size=128 * 1024):
                if not chunk:
                    continue
                fh.write(chunk)
                hasher.update(chunk)
                written += len(chunk)
                if progress_cb is not None:
                    progress_cb(written, total)
        if not written or hasher.hexdigest() != exp:
            raise RuntimeError("更新包校验失败（SHA-256 不匹配），已丢弃")
        partial.replace(zip_path)
        return zip_path
    finally:
        if hasattr(resp, "close"):
            resp.close()
        if partial is not None:
            partial.unlink(missing_ok=True)
        if auto_dir and not zip_path.exists():
            out_dir.rmdir()


def safe_extract_zip(zip_path: Path, target_dir: Path) -> Path:
    """Safely extract zip while blocking Zip-Slip path traversal, unwrapping single top-level folder."""
    if target_dir.exists() and any(target_dir.iterdir()):
        raise RuntimeError("更新暂存目录非空，请使用新的目录")
    target_dir.mkdir(parents=True, exist_ok=True)
    resolved_root = target_dir.resolve()

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            member = Path(info.filename.replace("\\", "/"))
            dest = (target_dir / member).resolve()
            if (member.anchor or ".." in member.parts or ":" in info.filename
                    or not dest.is_relative_to(resolved_root)):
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

    zip_path = zip_path.resolve()
    work_dir = zip_path.parent
    stage_dir = work_dir / "staged"
    if stage_dir.exists():
        stage_dir = Path(tempfile.mkdtemp(prefix="staged_", dir=work_dir))
    staged = safe_extract_zip(zip_path, stage_dir)
    target_dir = Path(app_dir).resolve() if app_dir else current_app_root()
    exe_name = Path(sys.executable).name if is_compiled_release() else "忍卷日常助手.exe"
    if not (staged / exe_name).is_file():
        raise RuntimeError(f"更新包缺少启动程序 {exe_name}，未替换现有文件")
    pid = os.getpid()

    # Never overwrite user's personal config, logs, or custom recorded routes during update!
    for preserve in ("config.yaml", "logs", "routes", "presets"):
        p = staged / preserve
        if p.is_file():
            p.unlink()
        elif p.is_dir():
            shutil.rmtree(p)

    cmd_path = work_dir / "apply_update.cmd"
    # cmd interprets percent signs even in quoted strings. Keep path values literal.
    def literal(path):
        return str(path).replace("%", "%%")

    script = f"""@echo off
setlocal DisableDelayedExpansion
chcp 65001 >nul
set "PID={pid}"
set "SRC={literal(staged)}"
set "DST={literal(target_dir)}"
set "EXE={literal(target_dir / exe_name)}"

:waitloop
tasklist /FI "PID eq %PID%" 2>nul | find /I "%PID%" >nul
if not errorlevel 1 (
    ping -n 2 127.0.0.1 >nul
    goto waitloop
)

robocopy "%SRC%" "%DST%" /E /IS /IT /R:5 /W:1 /NFL /NDL /NJH /NJS /NC /NS /LOG:"%~dp0update.log"
if errorlevel 8 exit /b 1
if not exist "%EXE%" exit /b 1
start "" /D "%DST%" "%EXE%"
if errorlevel 1 exit /b 1
rmdir /S /Q "{literal(stage_dir)}" >nul 2>&1
del /F /Q "{literal(zip_path)}" >nul 2>&1
(goto) 2>nul & del "%~f0"
"""
    cmd_path.write_text(script, encoding="utf-8")

    if launch:
        # 绝不能与 DETACHED_PROCESS 混用：无控制台时 chcp 65001 失效，中文路径按 GBK 乱码导致 robocopy 失败！
        # CREATE_NO_WINDOW + CREATE_NEW_PROCESS_GROUP 提供隐藏控制台且与父进程解耦。
        new_group = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        subprocess.Popen(
            ["cmd.exe", "/d", "/c", cmd_path.name],
            cwd=str(work_dir),
            creationflags=_CREATE_NO_WINDOW | new_group,
            close_fds=True,
        )
    return cmd_path
