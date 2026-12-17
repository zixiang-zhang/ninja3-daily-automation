"""Record your own route （跑法） while playing manually.

Usage (Windows, in this folder):
    python record_route.py --serial 127.0.0.1:5557 --mode 3v3 --style no_damage --name 我的无伤跑法

Steps:
1. Run the command, then enter a match in the emulator.
2. The moment the combat HUD appears, press Enter here (sets t=0).
3. Play the fixed-map section manually.
4. Press Enter again to stop; the route is saved into routes/.
Pick it afterwards in the GUI/config (duel.route_3v3 = file name).
"""

from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path

from nmd3.core.route import Route, RouteRecorder, routes_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="录制自己的跑法")
    ap.add_argument("--serial", required=True, help="模拟器 ADB 地址，如 127.0.0.1:5557")
    ap.add_argument("--mode", default="3v3", choices=["3v3", "arena", "trial"])
    ap.add_argument("--style", default="custom", choices=["no_damage", "speed", "coins", "custom"])
    ap.add_argument("--name", required=True, help="跑法名字，如 我的无伤跑法")
    ap.add_argument("--ninja", default="", help="录制用的忍者（回放须同配置）")
    ap.add_argument("--weapon", default="", help="录制用的武器")
    args = ap.parse_args()

    adb = shutil.which("adb") or "adb"
    rec = RouteRecorder(adb, args.serial)
    rec.start()
    input("进对局后，战斗画面出现的那一刻按 Enter 开始计时...")
    rec.mark_start()
    input("手动跑完前段地图后按 Enter 停止录制...")
    actions = rec.stop()
    if not actions:
        print("没有录到任何点击：确认模拟器触摸事件可被 getevent 读取，或检查 serial。")
        return
    route = Route(
        name=args.name, mode=args.mode, style=args.style,
        ninja=args.ninja, weapon=args.weapon,
        recorded_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
        is_template=False, actions=actions,
    )
    out = routes_dir(Path(__file__).resolve().parent) / f"{args.mode}_{args.name}.json"
    route.save(out)
    print(f"已保存 {len(actions)} 个动作到 {out}")


if __name__ == "__main__":
    main()
