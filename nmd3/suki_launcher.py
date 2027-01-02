"""Shared launcher for the native .NET 8 Avalonia + SukiUI desktop interface.

Lookup order:
  1. Packaged release binary: `<base_dir>/suki_ui/Nmd3SukiUI.exe` or `<base_dir>/Nmd3SukiUI.exe`
  2. Source-mode Release/Debug build: `<base_dir>/nmd3_avalonia/bin/{Release,Debug}/net8.0/Nmd3SukiUI.{dll,exe}`
  3. Source-mode auto-build via `dotnet build nmd3_avalonia/Nmd3SukiUI.csproj -c Release` (one-time)
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import time
from pathlib import Path
from typing import List, Optional

from nmd3.core.license import is_compiled_release
from nmd3.ui_server import Nmd3UIServer

logger = logging.getLogger("nmd3.suki_launcher")


def _source_newer_than(csproj_dir: Path, artifact: Path) -> bool:
    if not artifact.is_file():
        return True
    try:
        art_mtime = artifact.stat().st_mtime
        for pat in ("*.cs", "*.axaml", "*.csproj"):
            for src in csproj_dir.glob(pat):
                if src.stat().st_mtime > art_mtime:
                    return True
    except OSError:
        return False
    return False


def find_suki_command(base_dir: Path, *, auto_build: bool = True) -> Optional[List[str]]:
    """Locate compiled Nmd3SukiUI command; auto-builds in source mode if dotnet SDK is available."""
    base_dir = Path(base_dir).resolve()

    # 1. Self-contained release bundle next to the compiled executable
    for rel_exe in (
        base_dir / "suki_ui" / "Nmd3SukiUI.exe",
        base_dir / "Nmd3SukiUI.exe",
    ):
        if rel_exe.is_file():
            return [str(rel_exe)]

    # 2. In source mode, auto-rebuild Release when any .cs/.axaml/.csproj is newer than compiled dll
    dotnet = shutil.which("dotnet")
    proj_dir = base_dir / "nmd3_avalonia"
    csproj = proj_dir / "Nmd3SukiUI.csproj"
    rel_dll = proj_dir / "bin" / "Release" / "net8.0" / "Nmd3SukiUI.dll"
    if auto_build and not is_compiled_release() and csproj.is_file() and dotnet and _source_newer_than(proj_dir, rel_dll):
        logger.info("检测到 SukiUI 源码更新或首次启动，正在静默自动构建 %s ...", csproj)
        no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        assets_json = proj_dir / "obj" / "project.assets.json"
        cmd = [dotnet, "build", str(csproj), "-c", "Release"]
        if assets_json.is_file():
            cmd.append("--no-restore")
        res = subprocess.run(cmd, cwd=str(base_dir), capture_output=True, text=True, creationflags=no_win)
        if res.returncode != 0 and "--no-restore" in cmd:
            res = subprocess.run(
                [dotnet, "build", str(csproj), "-c", "Release"],
                cwd=str(base_dir), capture_output=True, text=True, creationflags=no_win,
            )
        if res.returncode == 0 and rel_dll.is_file():
            return [dotnet, str(rel_dll)]
        if res.returncode != 0:
            logger.warning("SukiUI 自动构建失败(code=%s): %s", res.returncode, (res.stdout or res.stderr or "")[-400:])

    # 3. Local source build outputs (prefer dotnet + dll when SDK is installed, else apphost exe)
    for cfg in ("Release", "Debug"):
        out_dir = proj_dir / "bin" / cfg / "net8.0"
        dll = out_dir / "Nmd3SukiUI.dll"
        exe = out_dir / "Nmd3SukiUI.exe"
        if dll.is_file() and dotnet:
            return [dotnet, str(dll)]
        if exe.is_file():
            return [str(exe)]

    return None


def launch_suki_ui(base_dir: Path, *, port: int = 0, auto_build: bool = True) -> bool:
    """Start local authenticated backend bridge and run Nmd3SukiUI until window closes.

    Returns True if SukiUI launched and exited cleanly, False if SukiUI binary is unavailable
    (caller may fall back to legacy Tkinter GUI).
    """
    cmd_prefix = find_suki_command(base_dir, auto_build=auto_build)
    if not cmd_prefix:
        return False

    server = Nmd3UIServer(base_dir, port=port)
    server.start()
    proc: Optional[subprocess.Popen] = None
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if cmd_prefix[0].lower().endswith("dotnet.exe") or cmd_prefix[0].lower() == "dotnet" else 0
    try:
        cmd = [*cmd_prefix, "--server", server.base_url, "--token", server.backend.session_token]
        proc = subprocess.Popen(cmd, creationflags=creationflags)
        while proc.poll() is None and not server.shutdown_event.is_set():
            time.sleep(0.25)
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass
    except KeyboardInterrupt:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
    finally:
        server.stop()
    return True
