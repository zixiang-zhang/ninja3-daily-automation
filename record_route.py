"""Record your own route （跑法） while playing manually.

Usage (Windows, in this folder):
    python record_route.py --serial 127.0.0.1:5557 --mode 3v3 --style no_damage --name 我的无伤跑法

Steps:
1. Run the command, then enter a match in the emulator.
2. The moment the combat HUD appears, press Enter here to start synchronized video/touch capture.
3. Play the fixed-map section manually.
4. Press Enter again to stop; the route is saved into routes/.
Pick it afterwards in the GUI/config (duel.route_3v3 = file name).
"""

from __future__ import annotations

import argparse
import shutil
import time
import uuid
from datetime import datetime
from pathlib import Path

from nmd3.core.adb_client import _discover_adb_binary, _discover_ldplayer_dir
from nmd3.core.route import Route, RouteRecorder, RouteVideoRecorder, route_output_path, routes_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="录制自己的跑法")
    ap.add_argument("--serial", required=True, help="模拟器 ADB 地址，如 127.0.0.1:5557")
    ap.add_argument("--mode", default="3v3", choices=["3v3", "arena", "trial"])
    ap.add_argument("--style", default="custom", choices=["no_damage", "speed", "coins", "custom"])
    ap.add_argument("--name", required=True, help="跑法名字，如 我的无伤跑法")
    ap.add_argument("--ninja", default="", help="录制用的忍者（回放须同配置）")
    ap.add_argument("--weapon", default="", help="录制用的武器")
    args = ap.parse_args()

    adb = _discover_adb_binary(_discover_ldplayer_dir()) or shutil.which("adb") or "adb"
    rec = RouteRecorder(adb, args.serial)
    rec.start()
    touch_frames = None
    video = None
    saved_video = None
    try:
        input("进对局后，战斗画面出现时按 Enter 开始同步录制...")
        video = RouteVideoRecorder(adb, args.serial)
        recording_started_at = time.monotonic()
        rec.mark_start(recording_started_at)
        video.start()
        video.mark_alignment(recording_started_at)
        input("手动跑完前段地图后按 Enter 停止录制...")
        touch_frames = rec.stop()
        video_path = routes_dir(Path(__file__).resolve().parent) / "recordings" / f"{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}.mp4"
        saved_video = video.stop(video_path)
    finally:
        if touch_frames is None:
            rec.stop()
    if not touch_frames:
        print(f"没有录到触控操作；同步视频已保存到 {saved_video}")
        return
    route = Route(
        name=args.name, mode=args.mode, style=args.style,
        ninja=args.ninja, weapon=args.weapon,
        recorded_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
        is_template=False, touch_frames=touch_frames,
        recording_video=saved_video.relative_to(routes_dir(Path(__file__).resolve().parent).parent).as_posix(),
        video_alignment_offset=video.alignment_offset,
    )
    out, saved_name = route_output_path(args.name, args.mode, Path(__file__).resolve().parent)
    route.name = saved_name
    route.save(out)
    print(f"已保存「{route.name}」的 {route.action_count} 个操作和 {len(touch_frames)} 个输入帧到 {out}")
    print(f"同步视频：{saved_video}")


if __name__ == "__main__":
    main()
