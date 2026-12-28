"""Record your own route （跑法） while playing manually.

Usage (Windows, in this folder):
    python record_route.py --serial 127.0.0.1:5557 --mode 3v3 --difficulty 困难 --map-name 炎之窟 --name 我的跑法

3V3 starts from the verified single-training setup and shared early HUD clock;
no manual timing. Ctrl+C stops and saves; landmarks never end recording automatically.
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
        recording_started_at = time.perf_counter()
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
    from nmd3.core.route_sync import RouteTrace, observed_marker,effect_name,BATTLE_EFFECTS,SEASON_EFFECTS
    from nmd3.core.route import RouteCheckpoint
    root=Path(__file__).resolve().parent
    store=root/"routes"/"recordings";store.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now().strftime("%Y%m%d_%H%M%S")+"_"+uuid.uuid4().hex[:8]
    with InstanceLock(root):
        client=AdbClient({"serial":args.serial});client.connect()
        vision=VisionEngine(root/"assets"/"templates")
        rec=RouteRecorder(client.adb_path,client.serial);video=RouteVideoRecorder(client.adb_path,client.serial)
        rec.start();ready=False;start=None;end=None;marker="";last_ocr=0;start_file=None;video_file=None
        trace=RouteTrace();phase="run";checkpoints=[RouteCheckpoint(0,"phase:run")];error="";last_marker="";target_time=0.;clock_source="adb";season="";battle=""
        print("录制待命：请进入选定地图的单人训练配置页，保持雷电游戏窗口前台。",flush=True)
        try:
            while True:
                rec.check_running();a=time.perf_counter();img=client.screencap_route();t=(a+time.perf_counter())/2
                if start is None:
                    if CombatAdapter.is_3v3_route_start_hud(img):
                        if not ready:raise RuntimeError("未核验单人训练地图/难度/阶段，拒绝录制。")
                        start=t;rec.mark_start(t);clock_source=client.last_route_capture_source;start_file=store/f"{stamp}_start.jpg";cv2.imwrite(str(start_file),img)
                        print("实际开局已自动对齐，开始跑图；按 Ctrl+C 随时停止并保存。",flush=True)
                        try:video.start();video.mark_alignment(start)
                        except Exception as exc:print("视频启动失败，继续保存原生输入：",exc)
                    elif t-last_ocr>1:
                        last_ocr=t;txt=vision.read_text_concat(img)
                        if "单人训练" in txt and "完成" in txt:
                            prev=ready;mode=vision.read_text_concat(img,roi=(700,635,965,705));ready=_training_map_matches(txt,args.map_name) and args.difficulty in txt and (("地图第二部分" in mode) if args.segment=="second" else ("常规训练模式" in mode or (args.segment!="full" and "开启秒杀BOSS模式" in mode)))
                            if ready:
                                season=effect_name(vision.read_text_concat(img,roi=(580,245,1235,323)),SEASON_EFFECTS);battle=effect_name(vision.read_text_concat(img,roi=(580,190,1235,248)),BATTLE_EFFECTS)
                                if not prev:print("地图、难度、阶段已核验，点击游戏内完成。",flush=True)
                        elif "单人训练" in txt and "进入战场" in txt:ready=False
                else:
                    trace.add(t-start,img)
                    current=observed_marker(img,CombatAdapter,vision,full=args.segment=="full")
                    stage=current if current in ("shop","boss") else ("run" if CombatAdapter._has_bottom_run_controls(img) else "")
                    if stage and stage!=phase:
                        phase=stage;checkpoints.append(RouteCheckpoint(t-start,"phase:"+phase))
                    if current in ("relay","unsafe") and not marker:error="录制出现接力或支付风险"
                    if not marker and current=="shop":
                        marker=current;target_time=t-start;rec.mark_end(t)
                        print("已到商店，跑图操作已封存。按Ctrl+C保存。",flush=True)
                    if current=="boss" and not marker:error="未核验商店便进入Boss";rec.mark_end(t)
                    if current and current!=last_marker:print(f"地标 {current}，持续录制，请按 Ctrl+C 保存。",flush=True)
                    last_marker=current
                time.sleep(.02)
        except RuntimeError as exc:
            error=str(exc);print("采集中断，保存草稿：",error)
        except KeyboardInterrupt:
            if start is not None: end=time.perf_counter();rec.mark_end(end)
        finally:
            rec.mark_end(end);frames=rec.stop()
            if video.process is not None:
                try:video_file=video.stop(store/f"{stamp}.mp4")
                except Exception as exc:print("录像保存失败：",exc)
            client.close_shell()
        if not frames:print("未捕获战斗输入，不生成跑法。");return
        trace_path=store/f"{stamp}.npz";trace_file=trace_path.relative_to(root).as_posix() if trace.save(trace_path) else ""
        route=Route(name=args.name,mode="3v3",style=args.style,ninja=args.ninja,weapon=args.weapon,map_name=args.map_name,difficulty=args.difficulty,segment=args.segment,validation_state="draft",end_marker=marker,end_marker_t=target_time,stop_on_boss=args.segment!="full",checkpoints=checkpoints,visual_trace=trace_file,capture_error=error,clock_source=clock_source,host_key_curves=client.route_key_curves(),season_effect=season,battle_effect=battle,recorded_at=datetime.now().strftime("%Y-%m-%d %H:%M"),touch_frames=frames,start_frame=start_file.relative_to(root).as_posix() if start_file else "",recording_video=video_file.relative_to(root).as_posix() if video_file else "",video_alignment_offset=video.alignment_offset)
        out,name=route_output_path(route.name,"3v3",root,route.difficulty,route.map_name);route.name=name;route.save(out)
        print(f"草稿已保存：{out}；{route.action_count}个手势；请用GUI单人训练验证通过后启用。")


if __name__ == "__main__":
    main()
