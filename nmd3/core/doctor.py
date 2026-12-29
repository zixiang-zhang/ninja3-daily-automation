"""Doctor 开跑前自检：环境问题 5 秒定位，不等实机挂了才猜。

只做离线/只读检查（不连模拟器、不操作游戏）：配置、模板、OCR
依赖、ADB 程序、黄金截图、日志目录、实例锁。每项给出 ok/说明/
修复建议，GUI 测试页与 CLI --doctor 共用。
"""

from __future__ import annotations

import base64
import importlib.util
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional


def _check(name: str, ok: bool, detail: str, fix: str = "") -> Dict[str, Any]:
    return {"name": name, "ok": bool(ok), "detail": detail, "fix": fix}


def run_doctor(cfg: Optional[dict] = None, base_dir: str | Path = ".") -> Dict[str, Any]:
    base = Path(base_dir)
    cfg = cfg if isinstance(cfg, dict) else {}
    checks: List[Dict[str, Any]] = []

    checks.append(_check(
        "配置可加载", bool(cfg),
        f"{len(cfg)} 个顶层键" if cfg else "配置为空",
        "检查 config.yaml 是否存在/格式是否正确"))

    templates = base / "assets" / "templates"
    pngs = list(templates.glob("*.png")) if templates.is_dir() else []
    b64s = list(templates.glob("*.png.b64")) if templates.is_dir() else []
    checks.append(_check(
        "模板齐全", templates.is_dir() and bool(pngs or b64s),
        f"{len(pngs)} 张 PNG + {len(b64s)} 张 base64 模板",
        "git pull 补齐 assets/templates"))
    bad_b64 = []
    for f in b64s:
        try:
            base64.b64decode("".join(f.read_text(encoding="utf-8").split()), validate=True)
        except Exception:
            bad_b64.append(f.name)
    checks.append(_check(
        "base64 模板可解码", not bad_b64,
        "全部可解码" if not bad_b64 else f"损坏: {', '.join(bad_b64)}",
        "重新 git pull 该文件"))

    ocr_backend = str((cfg.get("safety", {}) or {}).get("ocr_backend", "auto"))
    rapid = importlib.util.find_spec("rapidocr_onnxruntime") is not None
    checks.append(_check(
        "OCR 依赖", rapid or ocr_backend not in ("rapid", "rapidocr"),
        f"后端={ocr_backend}，RapidOCR {'已装' if rapid else '未装'}",
        "pip install rapidocr-onnxruntime，或把 ocr_backend 改回 auto"))

    emu = cfg.get("emulator", {}) or {}
    ld_dir = str(emu.get("ldplayer_dir", "") or "")
    adb_found = ""
    try:
        from nmd3.core.adb_client import _discover_adb_binary, _discover_ldplayer_dir
        discovered_dir = _discover_ldplayer_dir(ld_dir)
        adb_found = _discover_adb_binary(discovered_dir)
    except Exception:
        adb_candidates = [shutil.which("adb"), shutil.which("adb.exe")]
        if ld_dir:
            adb_candidates += [str(Path(ld_dir) / "adb.exe"), str(Path(ld_dir) / "adb")]
        adb_found = next((c for c in adb_candidates if c and Path(c).exists()), "")
    checks.append(_check(
        "ADB 程序", bool(adb_found),
        adb_found or "PATH 与模拟器目录里都没找到 adb",
        "在「引擎设置 → 模拟器目录」指定雷电安装目录"))

    golden = base / "tests" / "golden" / "manifest.json"
    golden_ok, golden_detail = False, "无黄金截图清单"
    if golden.exists():
        try:
            cases = json.loads(golden.read_text(encoding="utf-8")).get("cases", [])
            golden_ok = bool(cases)
            golden_detail = f"{len(cases)} 张黄金截图（离线识别回归）"
        except (OSError, ValueError) as exc:
            golden_detail = f"清单损坏: {exc}"
    checks.append(_check("黄金截图", golden_ok, golden_detail,
                         "用 scripts/add_golden.py 添加关键页面截图"))

    log_dir = base / str((cfg.get("logging", {}) or {}).get("log_dir", "logs") or "logs")
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        probe = log_dir / ".doctor_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        writable = True
    except OSError:
        writable = False
    checks.append(_check("日志目录可写", writable, str(log_dir),
                         "检查目录权限/磁盘空间"))

    try:
        from nmd3.core.page_graph import graph_summary, validate_graph
        problems = validate_graph()
        summary = graph_summary()
        checks.append(_check(
            "页面图完整", not problems,
            f"{summary['pages']} 页 / {summary['edges']} 边"
            f"（{summary['verified_edges']} 已验证），"
            f"主界面可达 {summary['reachable_from_home']} 页"
            + (f"；问题: {problems}" if problems else ""),
            "修复 page_graph.py 里未登记/越界的边"))
    except Exception as exc:  # 页面图坏了不拖垮自检
        checks.append(_check("页面图完整", False, str(exc), "检查 page_graph.py"))

    from nmd3.core.instance_lock import InstanceLock
    lock_file = InstanceLock(base).path
    checks.append(_check(
        "无残留实例锁提示", True,
        "存在锁文件（可能有实例在跑）" if lock_file.exists() else "无锁文件",
        "确认没有另一个脚本实例在跑"))

    passed = sum(1 for c in checks if c["ok"])
    return {"total": len(checks), "passed": passed,
            "ok": passed == len(checks), "checks": checks}


def format_doctor_text(result: Dict[str, Any]) -> str:
    lines = [f"Doctor 自检：{result['passed']}/{result['total']} 通过"]
    for c in result["checks"]:
        lines.append(f"  {'✓' if c['ok'] else '✗'} {c['name']}：{c['detail']}")
        if not c["ok"] and c.get("fix"):
            lines.append(f"      修复：{c['fix']}")
    return "\n".join(lines)
