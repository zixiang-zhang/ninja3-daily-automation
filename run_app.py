"""Direct launcher alias for the native .NET 8 Avalonia + SukiUI desktop interface.

`python run_gui.py` now also launches this SukiUI interface by default (with `--legacy`
available to open the older Tkinter GUI).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

from nmd3.core.license import is_compiled_release
from nmd3.suki_launcher import launch_suki_ui

BASE_DIR = (
    Path(sys.executable).resolve().parent
    if is_compiled_release()
    else Path(__file__).resolve().parent
)
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="忍卷 · 原生 Avalonia + SukiUI 桌面启动器")
    parser.add_argument("--port", type=int, default=0, help="指定本地服务端口（默认随机空闲端口）")
    args = parser.parse_args(argv)

    from run_gui import _ensure_gui_startup_license

    if not _ensure_gui_startup_license():
        return 0
    if not launch_suki_ui(BASE_DIR, port=args.port):
        print("未找到或无法构建 Nmd3SukiUI，请安装 .NET 8 SDK 或运行 python run_gui.py --legacy")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
