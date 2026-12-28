"""Record your own route （跑法） while playing manually.

Usage (Windows, in this folder):
    python record_route.py --serial 127.0.0.1:5557 --mode 3v3 --difficulty 困难 --map-name 炎之窟 --name 我的跑法

3V3 starts from the verified single-training setup and shared early HUD clock;
no manual timing. Reaching shop/boss or relay stops input capture automatically.
The route is a draft until the GUI single-training verification passes.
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
    ap.add_argument("--difficulty", default="", help="3V3难度，例如困难")
    ap.add_argument("--map-name", default="", help="3V3地图，例如炎之窟")
    ap.add_argument("--segment", default="first", choices=["first","second"])
    args = ap.parse_args()
    if args.mode=="3v3":
        if not args.difficulty or not args.map_name:ap.error("3V3请填写 --difficulty 和 --map-name，或使用GUI录制。")
        record_training(args)
        return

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
        is_template=False, validation_state="draft", touch_frames=touch_frames,
        recording_video=saved_video.relative_to(routes_dir(Path(__file__).resolve().parent).parent).as_posix(),
        video_alignment_offset=video.alignment_offset,
    )
    out, saved_name = route_output_path(args.name, args.mode, Path(__file__).resolve().parent)
    route.name = saved_name
    route.save(out)
    print(f"已保存「{route.name}」的 {route.action_count} 个操作和 {len(touch_frames)} 个输入帧到 {out}")
    print(f"同步视频：{saved_video}")


def record_training(args):
    import cv2
    from nmd3.core.adb_client import AdbClient
    from nmd3.core.instance_lock import InstanceLock
    from nmd3.core.vision import VisionEngine
    from nmd3.core.route_verify import _training_map_matches
    from nmd3.tasks.base import CombatAdapter
    root=Path(__file__).resolve().parent
    store=root/"routes"/"recordings";store.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now().strftime("%Y%m%d_%H%M%S")+"_"+uuid.uuid4().hex[:8]
    with InstanceLock(root):
        client=AdbClient({"serial":args.serial});client.connect()
        vision=VisionEngine(root/"assets"/"templates")
        rec=RouteRecorder(client.adb_path,client.serial);video=RouteVideoRecorder(client.adb_path,client.serial)
        rec.start();ready=False;start=None;end=None;marker="";last_ocr=0;start_file=None;video_file=None
        print("录制待命：请进入选定地图的单人训练配置页，保持雷电游戏窗口前台。",flush=True)
        try:
            deadline=time.monotonic()+180
            while start is not None or time.monotonic()<deadline:
                rec.check_running();a=time.monotonic();img=client.screencap_fast();t=(a+time.monotonic())/2
                if start is None:
                    if CombatAdapter.is_3v3_route_start_hud(img):
                        if not ready:raise RuntimeError("未核验单人训练地图/难度/阶段，拒绝录制。")
                        start=t;rec.mark_start(t);start_file=store/f"{stamp}_start.jpg";cv2.imwrite(str(start_file),img)
                        print("实际开局已自动对齐，开始跑图；抵达目标自动保存。",flush=True)
                        try:video.start();video.mark_alignment(start)
                        except Exception as exc:print("视频启动失败，继续保存原生输入：",exc)
                    elif t-last_ocr>1:
                        last_ocr=t;txt=vision.read_text_concat(img)
                        if "单人训练" in txt and "完成" in txt:
                            prev=ready;mode=vision.read_text_concat(img,roi=(700,635,965,705));ready=_training_map_matches(txt,args.map_name) and args.difficulty in txt and (("地图第二部分" in mode) if args.segment=="second" else ("常规训练模式" in mode or "开启秒杀BOSS模式" in mode))
                            if ready and not prev:print("地图、难度、阶段已核验，点击游戏内完成。",flush=True)
                        elif "单人训练" in txt and "进入战场" in txt:ready=False
                else:
                    if CombatAdapter.looks_like_relay_overlay(img):marker="relay"
                    elif CombatAdapter.is_3v3_boss_battle(img) and CombatAdapter.is_3v3_boss_battle(img,vision=vision):marker="boss"
                    elif not CombatAdapter._has_bottom_run_controls(img):
                        txt=vision.read_text_concat(img,roi=(320,15,960,245))
                        if "卡片商店" in txt or "抵达商店" in txt:marker="shop"
                        elif any(k in txt for k in ("关卡选择","重新开始","训练结束")):marker="interrupted"
                    if marker:end=t;rec.mark_end(t);break
                time.sleep(.02)
        except KeyboardInterrupt:
            if start is not None: end=time.monotonic();rec.mark_end(end)
        finally:
            frames=rec.stop()
            if video.process is not None:
                try:video_file=video.stop(store/f"{stamp}.mp4")
                except Exception as exc:print("录像保存失败：",exc)
            client.close_shell()
        if not frames:print("未捕获战斗输入，不生成跑法。");return
        route=Route(name=args.name,mode="3v3",style=args.style,ninja=args.ninja,weapon=args.weapon,map_name=args.map_name,difficulty=args.difficulty,segment=args.segment,validation_state="draft",end_marker=marker,end_marker_t=max(0,end-start) if end is not None and start is not None else 0,recorded_at=datetime.now().strftime("%Y-%m-%d %H:%M"),touch_frames=frames,start_frame=start_file.relative_to(root).as_posix() if start_file else "",recording_video=video_file.relative_to(root).as_posix() if video_file else "",video_alignment_offset=video.alignment_offset)
        out,name=route_output_path(route.name,"3v3",root,route.difficulty,route.map_name);route.name=name;route.save(out)
        print(f"草稿已保存：{out}；{route.action_count}个手势；请用GUI单人训练验证通过后启用。")


if __name__ == "__main__":
    main()
