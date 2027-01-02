"""One-click Nuitka native release compiler & zero-source-leak auditor.

Compiles `run_gui.py` + entire `nmd3/` package into native C/C++ machine code (`.exe` + `.pyd`)
inside a clean temporary staging folder, injects ONLY the public Ed25519 key & license server URL
(NEVER touches private keys, admin secrets, personal `config.yaml`, `.git/`, `tests/`, or `logs/`),
verifies ZERO project `.py`/`.pyc` files exist in the compiled output, and packages a clean
distributable zip ready to share or upload to Cloudflare R2!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_SECRETS = REPO_ROOT.parent / "nmd3_license_server" / ".admin_secrets.json"
DEFAULT_OUT_DIR = REPO_ROOT.parent / "release_out"
EXE_DISPLAY_NAME = "忍卷日常助手.exe"


def _read_public_release_config(args) -> tuple[str, str]:
    server_url = (args.server_url or "").strip().rstrip("/")
    pubkey = (args.public_key or "").strip()
    if (not server_url or not pubkey) and args.secrets_file:
        sp = Path(args.secrets_file)
        if sp.is_file():
            data = json.loads(sp.read_text(encoding="utf-8"))
            # STRICTLY read ONLY public fields — NEVER touch admin_secret or private key!
            server_url = server_url or str(data.get("server_url") or "").strip().rstrip("/")
            pubkey = pubkey or str(data.get("public_key_b64") or "").strip()
    return server_url, pubkey


def _stage_clean_source(stage_dir: Path, app_ver: str, server_url: str, pubkey: str, hide_dev_tabs: bool) -> None:
    if stage_dir.exists():
        shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)

    # Copy ONLY runtime code & static assets (strictly exclude .git, tests, logs, config.yaml, recordings!)
    shutil.copy2(REPO_ROOT / "run_gui.py", stage_dir / "run_gui.py")
    shutil.copy2(REPO_ROOT / "config.example.yaml", stage_dir / "config.example.yaml")

    def _ignore(_dir, names):
        return [n for n in names if n in ("__pycache__", ".pytest_cache") or n.endswith((".pyc", ".pyo"))]

    shutil.copytree(REPO_ROOT / "nmd3", stage_dir / "nmd3", ignore=_ignore)
    if (REPO_ROOT / "assets").is_dir():
        shutil.copytree(REPO_ROOT / "assets", stage_dir / "assets")

    # Patch ONLY the staging copy of nmd3/core/version.py for release enforcement!
    ver_file = stage_dir / "nmd3" / "core" / "version.py"
    ver_code = f'''"""Auto-generated release build metadata (compiled into native binary)."""

APP_VERSION = {app_ver!r}
BUILD_CHANNEL = "release"
REQUIRE_LICENSE = True
LICENSE_SERVER_URL = {server_url!r}
LICENSE_PUBLIC_KEY_B64 = {pubkey!r}
HIDE_DEV_TABS = {bool(hide_dev_tabs)!r}
'''
    ver_file.write_text(ver_code, encoding="utf-8")


def _audit_release_dir(dist_dir: Path) -> None:
    """Hard security audit: fail build if ANY project .py/.pyc or personal secret file leaked into dist!"""
    leaks = []
    for p in dist_dir.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(dist_dir).as_posix()
        name = p.name.lower()
        # Reject any project source or personal files (allow third-party rapidocr_onnxruntime/config.yaml)
        if rel.startswith("nmd3/") and p.suffix.lower() in (".py", ".pyc", ".pyo"):
            leaks.append(f"源码泄露: {rel}")
        if rel == "config.yaml" or name in ("run_gui.py", ".admin_secrets.json", "admin_cli.py", "license.dat"):
            leaks.append(f"敏感/个人文件泄露: {rel}")
    if leaks:
        raise RuntimeError("发布安全自检未通过：\n  - " + "\n  - ".join(leaks))


def _zip_directory(src_dir: Path, zip_path: Path, top_folder_name: str) -> str:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(src_dir.rglob("*")):
            if p.is_file():
                arc = f"{top_folder_name}/{p.relative_to(src_dir).as_posix()}"
                zf.write(p, arc)
    h = hashlib.sha256()
    with zip_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description="Nuitka 原生编译 + 零源码泄露打包脚本")
    ap.add_argument("--version", default="", help="发布版本号（默认读取 nmd3/core/version.py）")
    ap.add_argument("--server-url", default="", help="Cloudflare Worker 授权服务地址")
    ap.add_argument("--public-key", default="", help="Ed25519 公钥 (Base64)")
    ap.add_argument("--secrets-file", default=str(DEFAULT_SECRETS), help="仅读取公开字段 (server_url, public_key_b64)")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--keep-dev-tabs", action="store_true", help="保留单模块测试页（默认隐藏）")
    ap.add_argument("--allow-unconfigured", action="store_true", help="允许仅做编译演练（无线上服务器地址）")
    args = ap.parse_args()

    sys.path.insert(0, str(REPO_ROOT))
    from nmd3.core import version as cur_ver

    app_ver = (args.version or cur_ver.APP_VERSION).strip()
    server_url, pubkey = _read_public_release_config(args)
    if (not server_url or not pubkey) and not args.allow_unconfigured:
        print("错误：缺少 server_url 或 public_key_b64！")
        print(f"请先部署 nmd3_license_server（生成 {DEFAULT_SECRETS}），或通过 --server-url 与 --public-key 传入。")
        sys.exit(1)

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    # Reuse persistent stage & build dirs across versions so Nuitka/Scons ccache hits on all unchanged modules!
    stage_dir = out_dir / "_stage_src"
    build_out = out_dir / "_nuitka_build"

    print(f"=== [1/4] 准备干净源码隔离目录 -> {stage_dir} ===", flush=True)
    _stage_clean_source(stage_dir, app_ver, server_url, pubkey, hide_dev_tabs=(not args.keep_dev_tabs))

    print(f"=== [2/4] 启动 Nuitka 原生 C/C++ 编译 (v{app_ver}) ===", flush=True)
    cmd = [
        sys.executable,
        "-m",
        "nuitka",
        "--standalone",
        "--mingw64",
        "--lto=no",
        "--low-memory",
        "--assume-yes-for-downloads",
        "--windows-console-mode=disable",
        "--enable-plugin=tk-inter",
        "--include-package=nmd3",
        "--include-package-data=rapidocr_onnxruntime",
        "--include-data-files=nmd3/core/win_ocr_worker.ps1=nmd3/core/win_ocr_worker.ps1",
        "--include-data-dir=assets=assets",
        "--include-data-files=config.example.yaml=config.example.yaml",
        f"--output-dir={build_out}",
        f"--output-filename={EXE_DISPLAY_NAME}",
        "--nofollow-import-to=pytest,unittest,tests",
        "run_gui.py",
    ]
    print("CMD:", " ".join(cmd), flush=True)
    res = subprocess.run(cmd, cwd=str(stage_dir))
    if res.returncode != 0:
        print(f"Nuitka 编译失败 (exit={res.returncode})")
        sys.exit(res.returncode)

    dist_dir = build_out / "run_gui.dist"
    if not dist_dir.is_dir():
        cands = [p for p in build_out.glob("*.dist") if p.is_dir()]
        if not cands:
            print(f"未在 {build_out} 找到编译产物 *.dist 目录")
            sys.exit(1)
        dist_dir = cands[0]

    print("=== [3/4] 执行发布包零源码泄露安全自检 ===", flush=True)
    for required in (EXE_DISPLAY_NAME, "config.example.yaml", "nmd3/core/win_ocr_worker.ps1"):
        if not (dist_dir / required).is_file():
            raise RuntimeError(f"发布目录缺少运行文件 {required}")
    _audit_release_dir(dist_dir)
    print("✓ 安全自检通过：0 个项目 .py/.pyc 源码，0 个个人配置或私钥文件！", flush=True)

    zip_path = out_dir / f"忍卷日常助手_v{app_ver}.zip"
    print(f"=== [4/4] 压缩发布包 -> {zip_path} ===", flush=True)
    sha256 = _zip_directory(dist_dir, zip_path, f"忍卷日常助手_v{app_ver}")
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"\n✓ 发布包构建完成！")
    print(f"  文件路径: {zip_path}")
    print(f"  包体积:   {size_mb:.1f} MB")
    print(f"  SHA-256:  {sha256}")
    print("\n下一步发布热更新命令示例：")
    print(
        f'  python "{REPO_ROOT.parent / "nmd3_license_server" / "admin_cli.py"}" publish '
        f'--version {app_ver} --min-version {app_ver} --zip "{zip_path}" --notes "版本更新"'
    )


if __name__ == "__main__":
    main()
