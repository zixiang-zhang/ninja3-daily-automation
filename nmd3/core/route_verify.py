"""Navigate to single-player training and replay a recorded route."""

from __future__ import annotations

from typing import Optional
from pathlib import Path
from functools import lru_cache


def _find_text_box(
    hits,
    target: str,
    exact: bool = False,
    x_range: Optional[tuple[int, int]] = None,
    y_range: Optional[tuple[int, int]] = None,
):
    target = (target or "").strip()
    if not target:
        return None  # "" is a substring of every OCR box; never match it
    for hit in hits:
        text = hit.text.strip()
        matches = text == target if exact else target in text
        if not matches:
            continue
        if x_range is not None and not x_range[0] <= hit.cx <= x_range[1]:
            continue
        if y_range is not None and not y_range[0] <= hit.cy <= y_range[1]:
            continue
        return hit
    return None


def _perform_route_action(adb_client, action) -> None:
    if action.kind == "swipe":
        adb_client.swipe(
            int(action.x),
            int(action.y),
            int(action.x2),
            int(action.y2),
            duration_ms=max(80, int(action.dur_ms or 200)),
            delay_after=0,
            humanize=False,
        )
    else:
        adb_client.tap(int(action.x), int(action.y), jitter=0, delay_after=0)


@lru_cache(maxsize=1)
def _single_training_title():
    import cv2
    path=Path(__file__).resolve().parents[2]/"assets"/"templates"/"single_training_title.png"
    return cv2.imread(str(path),cv2.IMREAD_GRAYSCALE) if path.exists() else None


DIFFICULTIES=("新手","普通","精锐","困难","危险","噩梦","无双","天元")

TRAINING_MAP_ALIASES={"雾隐湖":("雾隐湖","零隐湖")}

def _training_map_matches(text,target):
    return any(a in text for a in TRAINING_MAP_ALIASES.get(target,(target,)))

def recording_setup_status(vision, img, full_text, target_map, target_diff, segment):
    """Verify the actual setup header and selected mode, even while 完成 is loading.

    Missing OCR is unknown (not a conflicting selection). Explicitly different
    map, difficulty or segment invalidates any previously verified context.
    """
    from nmd3.core.route import KNOWN_3V3_MAPS, detect_difficulty, detect_map_name
    compact=lambda value: ''.join((value or '').split())
    text=compact(full_text)
    if "单人训练" not in text and "单人训练" not in compact(vision.read_text_concat(img,roi=(490,0,790,80))):
        return "unknown"
    if "进入战场" in text or "进入训练场" in text or "选择战场" in text:
        return "selection"
    # The real title row is independent of the OCR on cards/instructions.
    header=compact(vision.read_text_concat(img,roi=(760,140,1050,190)))
    selected=compact(vision.read_text_concat(img,roi=(700,635,965,705)))
    actual_map=detect_map_name(header,KNOWN_3V3_MAPS)
    if not actual_map and _training_map_matches(header,target_map):actual_map=target_map
    actual_diff=detect_difficulty(header)
    wanted_modes=("地图第二部分",) if segment=="后半段" else (("常规训练模式",) if segment=="全程" else ("常规训练模式","开启秒杀BOSS模式"))
    known_modes=("地图第二部分","常规训练模式","开启秒杀BOSS模式")
    if (actual_map and actual_map!=target_map) or (actual_diff and actual_diff!=target_diff):return "mismatch"
    if any(x in selected for x in known_modes) and not any(x in selected for x in wanted_modes):return "mismatch"
    if actual_map==target_map and actual_diff==target_diff and any(x in selected for x in wanted_modes):return "ready"
    return "unknown"


def _training_current_difficulty(hits):
    for b in hits:
        if 530<=b.cx<=750 and 82<=b.cy<=145 and b.text.strip() in DIFFICULTIES:return b.text.strip()
    return ""

def _training_difficulty_action(hits,target):
    """Return verified selection or a one-step arrow, never click map body for a difficulty name."""
    current=_training_current_difficulty(hits)
    if target not in DIFFICULTIES or current not in DIFFICULTIES:return None
    if current==target:return "ready"
    return (403,110) if DIFFICULTIES.index(target)<DIFFICULTIES.index(current) else (875,110)

def _find_single_training_label(hits, img=None) -> Optional[str]:
    for label in ("单人练习模式", "单人训练模式", "单人练习", "单人训练"):
        box = _find_text_box(
            hits,
            label,
            x_range=(1020, 1225),
            y_range=(200, 720),
        )
        if box is not None:
            return box.text

    if img is not None:
        hint = next(
            (
                hit
                for hit in hits
                if any(cue in hit.text for cue in ("单人", "练", "训"))
                and 1080 <= hit.cx <= 1270
                and 280 <= hit.cy <= 520
            ),
            None,
        )
        import cv2
        import numpy as np

        title=_single_training_title(); title_roi=cv2.cvtColor(img[235:470,985:1280],cv2.COLOR_BGR2GRAY)
        if title is not None and title_roi.shape[0]>=title.shape[0] and title_roi.shape[1]>=title.shape[1]:
            score=float(cv2.matchTemplate(title_roi,title,cv2.TM_CCOEFF_NORMED).max())
            if score>=.85:return "单人训练(实机标题)"
        panel = img[120:590, 990:1280]
        if panel.size:
            hsv = cv2.cvtColor(panel, cv2.COLOR_BGR2HSV)
            gold = (
                (hsv[:, :, 0] >= 15)
                & (hsv[:, :, 0] <= 45)
                & (hsv[:, :, 1] >= 60)
                & (hsv[:, :, 2] >= 100)
            )
            gold_ratio = np.count_nonzero(gold) / gold.size
            if gold_ratio >= 0.60:
                return hint.text if hint is not None else f"右侧金色卡片({gold_ratio:.2f})"
    return None


def _is_route_home(nav, img) -> bool:
    return nav.detect_page(img) == "home"


def _ensure_game_foreground(adb_client, stop_event, pause_wait, log, max_attempts: int = 20) -> bool:
    if adb_client.is_game_foreground():
        return True
    log("游戏当前不在前台，启动/切回游戏后再导航。")
    adb_client.launch_game()
    for _ in range(max_attempts):
        if stop_event is not None and stop_event.is_set():
            return False
        pause_wait(1.0)
        if adb_client.is_game_foreground():
            pause_wait(3.0)
            return True
    log("启动后仍无法确认游戏在前台，停止验证。")
    return False


def _return_home_for_route(nav, stop_event, log):
    if stop_event is not None and stop_event.is_set():
        return None
    if nav.return_home(max_steps=14):
        img = nav.capture(handle_interrupts=True, check_drift=False)
        if _is_route_home(nav, img):
            return img
    log("无法确认返回主界面，停止验证以避免误操作。")
    return None


def _enter_duel_from_home(nav, adb_client, pause_wait, log) -> bool:
    adb_client.tap(*nav.HOME_COORDS["duel"], jitter=0, delay_after=0)
    pause_wait(1.5)
    duel_img = nav.capture(handle_interrupts=True, check_drift=False)
    duel_page = nav.detect_page(duel_img)
    if duel_page != "duel":
        log(f"点击决斗场入口后页面未确认为决斗场 (当前={duel_page})，停止验证")
        return False
    log("已进入决斗场，开始查找右侧训练入口")
    return True


def estimate_start_landmark(reference, current):
    """Conservative horizontal foreground displacement, or None if ambiguous.

    Match several high-contrast terrain patches below the sky but above the
    controls. Never guess an offset from animation/character pixels.
    """
    import cv2
    import numpy as np
    if reference is None or current is None or reference.shape!=current.shape:return None
    a=cv2.Canny(cv2.cvtColor(reference,cv2.COLOR_BGR2GRAY),50,120)
    b=cv2.Canny(cv2.cvtColor(current,cv2.COLOR_BGR2GRAY),50,120)
    candidates=[]
    for x in range(480,1050,100):
        for y in (390,450,490):
            patch=a[y:y+75,x:x+100]
            if np.count_nonzero(patch)<90:continue
            left=max(360,x-240);right=min(1280,x+340)
            roi=b[y-15:y+90,left:right]
            corr=cv2.matchTemplate(roi,patch,cv2.TM_CCOEFF_NORMED)
            _,score,_,(px,py)=cv2.minMaxLoc(corr)
            if score>=.58 and abs(py-15)<=12:candidates.append((px+left-x,score))
    if len(candidates)<2:return None
    # Agreement between separate terrain patches is mandatory.
    best=max(candidates,key=lambda c:sum(abs(c[0]-d[0])<=18 for d in candidates))
    cluster=[c for c in candidates if abs(c[0]-best[0])<=18]
    if len(cluster)<2:return None
    return float(np.median([c[0] for c in cluster]))


def recorded_effects(route, reference, vision, base_path):
    from nmd3.core.route_sync import normalize_effects
    season=normalize_effects(getattr(route,"season_effect",""))
    battle=getattr(route,"battle_effect","")
    if reference is not None:
        if not season:
            text=vision.read_text_concat(reference,roi=(630,655,860,718))
            for name in ("掣浪逐邪","墨龙缭舞","唤潮","灵愿之狩","舞霜裂冰"):
                if name in normalize_effects(text):season=name;break
        if not battle:
            import cv2,numpy as np
            template=cv2.imread(str(Path(base_path)/"assets"/"templates"/"route_effect_shield.png"))
            if template is not None:
                patch=reference[8:46,928:966]
                ref=cv2.resize(template,(38,38))
                hsv=cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)
                purple=float(((hsv[:,:,0]>125)&(hsv[:,:,0]<165)&(hsv[:,:,1]>60)).mean())
                score=float(cv2.matchTemplate(cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY),cv2.cvtColor(ref,cv2.COLOR_BGR2GRAY),cv2.TM_CCOEFF_NORMED)[0,0])
                if purple>.20 and score>.52:battle="盾墙"
    return battle,season


def select_training_effect(adb,vision,which,name,pause_wait,log):
    """Effect icon opens details; yellow Choose commits it."""
    if not name:return True
    from nmd3.core.route_sync import normalize_effects
    aliases=[name,"丰浪逐邪","浪逐邪"] if name=="掣浪逐邪" else [name]
    tab=(795,169) if which=="battle" else (945,166)
    adb.tap(*tab,jitter=0,delay_after=0);pause_wait(.3)
    for attempt in range(4):
        frame=adb.screencap_fast()
        selected=vision.read_text_concat(frame,roi=(690,202,1030,326))
        if name in normalize_effects(selected):return True
        hit=vision.find_text(frame,aliases,roi=(460,330,1240,525))
        if hit and name in normalize_effects(hit.text):
            adb.tap(hit.cx,max(350,hit.cy-35),jitter=0,delay_after=0);pause_wait(.3)
            detail=adb.screencap_fast()
            txt=vision.read_text_concat(detail,roi=(462,525,1040,595))
            btn=vision.find_text(detail,["选择"],roi=(1050,520,1240,598))
            if name not in normalize_effects(txt) or not btn:
                log(f"未确认效果「{name}」详情，拒绝盲选。");return False
            adb.tap(btn.cx,btn.cy,jitter=0,delay_after=0);pause_wait(.4)
            check=adb.screencap_fast()
            if name in normalize_effects(vision.read_text_concat(check,roi=(690,202,1030,326))):
                log(f"已核验训练效果：{name}");return True
            log(f"效果选择未确认：{name}");return False
        x1,x2=(1180,550) if attempt<2 else (550,1180)
        adb.swipe(x1,419,x2,419,duration_ms=350,humanize=False,delay_after=0);pause_wait(.3)
    log(f"训练效果列表未找到：{name}");return False


def verify_route(route, cfg, base_dir, log, on_frame, stop_event=None, video_result=None):
    if route.segment not in ("first","second"):
        log("现仅验证两段纯跑图，请分别录制开局至商店1和Boss1结束至商店2。")
        return "unsupported_segment"
    """Run synchronously; the GUI owns the worker thread and its button state."""
    if not str(getattr(route, "difficulty", "") or "").strip() or not str(
        getattr(route, "map_name", "") or ""
    ).strip():
        log("拒绝验证：跑法未标注难度或地图，无法在单人训练中可靠选图。")
        return
    if getattr(route,"legacy_menu_preamble",lambda:False)():
        log("旧录制包含开局菜单/加载操作，时间轴不是战斗首帧；请在单人训练重新录制，保留原文件不盲回放。")
        return
    import shutil as _sh
    import subprocess as _sp
    import time as _time
    import traceback

    try:
        from nmd3.core.instance_lock import InstanceLock
        with InstanceLock(base_dir):
            return _verify_route(route, cfg, base_dir, log, on_frame, stop_event, _sp, _sh, _time, video_result)
    except Exception as exc:
        if stop_event is not None and stop_event.is_set():
            log("验证已按请求停止。")
            return
        log(f"验证线程异常: {exc}")
        try:
            with open(Path(base_dir) / "logs" / "route_debug.log", "a", encoding="utf-8") as f:
                f.write(traceback.format_exc() + "\n")
        except OSError:
            pass


def _verify_route(route, cfg, base_dir, log, on_frame, stop_event, subprocess, shutil, time, video_result=None):
    import cv2
    import numpy as np

    from nmd3.core.adb_client import AdbClient
    from nmd3.core.navigator import GameNavigator
    from nmd3.core.vision import VisionEngine
    from nmd3.tasks.base import CombatAdapter

    base_path = Path(base_dir)
    emulator_cfg = cfg.get("emulator", {})
    hide = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    vision = VisionEngine(
        base_path / "assets" / "templates",
        ocr_backend=str(cfg.get("safety", {}).get("ocr_backend", "auto")),
    )
    adb_client = AdbClient(emulator_cfg, cfg.get("safety", {}))
    adb = adb_client.adb_path or shutil.which("adb") or "adb"
    serial = adb_client.connect()
    log(f"验证启动: adb={adb}, serial={serial}")
    nav = GameNavigator(
        adb_client,
        vision,
        cfg,
        stop_check=(stop_event.is_set if stop_event is not None else None),
        on_screenshot=on_frame,
    )

    def pause_wait(seconds: float) -> None:
        if stop_event is not None:
            stop_event.wait(seconds)
        else:
            time.sleep(seconds)

    from nmd3.core.route_sync import RouteTrace
    trace=RouteTrace() if video_result is not None else None
    video=None;video_thread=None
    def record_replay(t0):
        nonlocal video,video_thread
        if video_result is None:return
        import threading
        from nmd3.core.route import RouteVideoRecorder
        video=RouteVideoRecorder(adb_client.adb_path,adb_client.serial)
        def start_video():
            try:video.start();video.mark_alignment(t0)
            except Exception as exc:log(f"验证录像启动失败（仍继续回放）：{exc}")
        video_thread=threading.Thread(target=start_video,daemon=True);video_thread.start()
    try:
        reason = _run_verify_steps(
            route, adb_client, adb, serial, hide, vision, nav, CombatAdapter,
            stop_event, pause_wait, log, on_frame, subprocess, time, cv2, np, record_replay, trace, video_result,
            base_path=base_path,
        )
    finally:
        if video_thread:video_thread.join(timeout=5)
        if video is not None and video.process is not None and video.remote_pid is not None:
            import uuid
            from datetime import datetime
            path=base_path/"routes"/"recordings"/f"verify_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}.mp4"
            try:
                video.stop(path)
                video_result.update(video=path.relative_to(base_path).as_posix(),offset=video.alignment_offset)
                log(f"验证录像已保存：{path.name}")
            except Exception as exc:log(f"验证录像保存失败：{exc}")
        if trace is not None:
            import uuid
            path=base_path/"routes"/"recordings"/f"verify_trace_{uuid.uuid4().hex[:8]}.npz"
            try:
                if trace.save(path):video_result["trace"]=path.relative_to(base_path).as_posix()
            except Exception as exc:log(f"验证地标保存失败：{exc}")
        if video_result is not None and "_input_rows" in video_result:
            import json,uuid
            timing_path=base_path/"routes"/"recordings"/f"verify_inputs_{uuid.uuid4().hex[:8]}.json"
            rows=video_result.pop("_input_rows");holds=video_result.pop("_holds",[])
            try:
                timing_path.parent.mkdir(parents=True,exist_ok=True)
                timing_path.write_text(json.dumps({"summary":video_result.get("input_timing",{}),"frames":rows,"holds":holds},ensure_ascii=False,indent=2),encoding="utf8")
                video_result["input_timing_path"]=timing_path.relative_to(base_path).as_posix()
            except (OSError,ValueError) as exc:log(f"操作时序保存失败：{exc}")
        adb_client.close_shell()
    if reason == "review_positions":
        from nmd3.core.route_spatial import review_missing_positions
        if stop_event is not None and stop_event.is_set():
            return "stopped"
        try:
            if review_missing_positions(route, video_result, base_path):
                log("已到店，验证录像补齐了现场漏采的起跳位置。")
                return "shop"
        except (OSError, ValueError, KeyError, cv2.error) as exc:
            log(f"无法补核验证录像中的起跳位置：{exc}")
        log("录像中没有足够的落板证据，保留草稿。")
        return "spatial_mismatch"
    return reason


def _run_verify_steps(
    route, adb_client, adb, serial, hide, vision, nav, CombatAdapter,
    stop_event, pause_wait, log, on_frame, subprocess, time, cv2, np, record_replay=None, replay_trace=None, verification_metrics=None,
    base_path=None,
) -> None:
    if not _ensure_game_foreground(adb_client, stop_event, pause_wait, log):
        return
    root_dir = Path(base_path) if base_path is not None else Path(__file__).resolve().parents[2]
    from nmd3.core.host_pointer import HOST_POINTER_EVENT
    from nmd3.core.route_sync import load_route_trace, observed_marker, FullRouteGuard, load_progress_guard
    # A fresh/draft recording with an actual trace can use conservative
    # landmark calibration. Preserve the replay mode of already verified routes.
    use_adaptive=(getattr(route,"clock_mode","absolute") in ("adaptive", "sections") or
                  (getattr(route,"validation_state","")=="draft" and bool(getattr(route,"visual_trace",""))))
    sync=load_route_trace(route,root_dir) if use_adaptive else None
    if route.clock_mode == "sections" and sync is None:
        log("分段地标缺失，请重新录制。")
        return "setup_mismatch"
    if hasattr(sync, "sections"):
        log(f"分段校准已就绪，共 {len(sync.sections)} 段。连续短按保留录制节奏。")
    elif sync:log("采用地标辅助校准（保持按住时长，真实终点为准）。")
    else:log("使用录制的原始绝对时间轴，画面不改动操作时序。")
    progress_guard=load_progress_guard(route,root_dir)
    full=route.segment=="full"
    guard=FullRouteGuard(route) if full and route.checkpoints else None
    reference=None
    anchor=getattr(route,"start_frame","")
    if anchor:
        from nmd3.core.route_sync import _recording_path
        path=_recording_path(root_dir,anchor)
        if path:reference=cv2.imread(str(path))
    battle_effect,season_effect=recorded_effects(route,reference,vision,root_dir)
    if battle_effect:route.battle_effect=battle_effect
    if season_effect:route.season_effect=season_effect
    if battle_effect or season_effect:log(f"录制战场条件：{battle_effect or '未识别'} / {season_effect or '未识别'}")
    if getattr(route, "validation_state", "") == "draft" and getattr(route, "host_key_curves", None):
        route.preserve_key_holds = True
    try:playback_route=adb_client.prepare_background_route(route)
    except Exception as exc:log(f"后台触控初始化失败（未抢鼠标）：{exc}");return "background_unavailable"
    from nmd3.core.route_spatial import extract_spatial_record,SpatialJumpGate
    anchors,rope_entry=extract_spatial_record(route,playback_route,root_dir)
    if ((route.spatial_anchors and not anchors)
            or (route.rope_entry_t is not None and rope_entry is None)):
        log("原有位置标记无法从录像重新核验，保留草稿。")
        return "spatial_mismatch"
    spatial=SpatialJumpGate(anchors,rope_entry,sync,route.slide_transitions) if anchors or rope_entry is not None or route.slide_transitions else None
    if spatial and anchors and sync is not None:sync.spatial_priority=True
    if route.slide_transitions:
        log(f"从当前录像识别到 {len(route.slide_transitions)} 组下落接滑行。")
    if anchors or rope_entry is not None:
        route.spatial_anchors=anchors;route.rope_entry_t=rope_entry
        log(f"地板边缘锚点 {len(anchors)} 个，原录像绳索阶段 {rope_entry:.2f}s" if rope_entry is not None else f"地板边缘锚点 {len(anchors)} 个")
    nav.capture(handle_interrupts=True, check_drift=False)

    # -1: recover Home and locate Duel; -3: open the Duel Training card;
    # -2: choose the single-player card in the Training hub;
    # 0..7: select the saved training route and enter its run.
    step = -1
    previous_step = None
    swipe_count = 0
    last_swipe_frame = None
    swipe_blocked = False
    single_tap_retries = 0
    single_wait_frames = 0
    map_scrolls=0
    difficulty_tries=0
    combat_started_at: Optional[float] = None
    navigation_deadline=time.perf_counter()+180.0
    loading_deadline=None
    # Screenshot throughput must never define a loading timeout. Faster
    # capture otherwise consumes a fixed frame budget before actual loading.
    while time.perf_counter() < (loading_deadline if loading_deadline is not None else navigation_deadline):
        if stop_event is not None and stop_event.is_set():
            log("验证已按请求停止。")
            return
        capture_started_at = time.perf_counter()
        try:
            if hasattr(adb_client,"screencap_fast"):
                img=adb_client.screencap_route(prefer_host=route.clock_source=="host") if step==7 and hasattr(adb_client,"screencap_route") else adb_client.screencap_fast()
            else:
                raw = subprocess.run([adb,"-s",serial,"exec-out","screencap","-p"], capture_output=True,timeout=5,creationflags=hide).stdout
                img=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR) if raw else None
                if img is not None and hasattr(adb_client,"_normalize_frame"):img=adb_client._normalize_frame(img,img.shape[1],img.shape[0])
        except (OSError, subprocess.SubprocessError):
            img = None
        if img is None:
            if stop_event is not None:
                stop_event.wait(0.5)
            else:
                time.sleep(0.5)
            continue

        if last_swipe_frame is not None:
            swipe_diff = vision.screen_diff(last_swipe_frame, img, roi=(0, 120, 1280, 590))
            if swipe_diff < 0.6:
                swipe_blocked = True
                log("检测到横向页面未移动，按到达滑动边界处理，不再继续拖动。")
            last_swipe_frame = None

        captured_at=(capture_started_at+time.perf_counter())/2
        # The Tk preview can block on its event loop. Start the playback clock
        # before queueing preview, trace and video work on the watcher thread.
        if step == 7 and CombatAdapter.is_3v3_route_start_hud(img):
            combat_started_at = captured_at
            break
        on_frame(img)
        if step==7:
            pause_wait(.005);continue
        try:
            hits = vision.ocr(img)
        except Exception as exc:
            log(f"OCR失败: {exc}")
            hits = []
        texts = [hit.text.strip() for hit in hits if hit.text.strip()]

        if step != previous_step:
            log(f"验证导航阶段: {step}")
            previous_step = step

        def tap_box(box, target: str) -> None:
            adb_client.tap(box.cx, box.cy, jitter=0, delay_after=0)
            log(f"点击「{target}」({box.cx},{box.cy})")

        def tap_text(target: str, exact: bool = False) -> bool:
            box = _find_text_box(hits, target, exact)
            if box is None:
                return False
            tap_box(box, target)
            return True

        def tap_single_training_card(label: str) -> None:
            # The card title is near its center; avoid a narrow OCR-box tap.
            adb_client.tap(1135, 420, jitter=0, delay_after=0)
            log(f"识别到「单人训练」入口 ({label})，点击卡片中心 (1135,420)")
            pause_wait(1.0)

        def swipe_left() -> bool:
            nonlocal swipe_count, last_swipe_frame
            if swipe_blocked or swipe_count >= 5:
                return False
            # The cards advance to the right when the finger swipes left.
            adb_client.swipe(1100, 360, 200, 360, duration_ms=420, delay_after=0, humanize=False)
            swipe_count += 1
            last_swipe_frame = img.copy()
            pause_wait(0.8)
            log(f"向左滑动以显示右侧训练入口 ({swipe_count}/5)")
            return True

        if step == -1:
            page = nav.detect_page(img)
            if page == "home":
                log("导航: 从主界面进入决斗场入口")
                if _enter_duel_from_home(nav, adb_client, pause_wait, log):
                    step = -3
                else:
                    return
            elif page == "duel":
                step = -3
            elif page == "training_hub":
                step=-2
            elif page == "training_detail":
                step=0
            elif page == "training_maps":
                step=1
            else:
                log(f"当前页面({page})不是训练场或决斗场，尝试安全返回主界面")
                home_img = _return_home_for_route(nav, stop_event, log)
                if home_img is None:
                    return
                log("已确认返回主界面，准备点击决斗场")
                if _enter_duel_from_home(nav, adb_client, pause_wait, log):
                    step = -3
                else:
                    return
        elif step == -3:
            single_label = _find_single_training_label(hits, img)
            if single_label is not None:
                tap_single_training_card(single_label)
                step = -2
                swipe_count = 0
                swipe_blocked = False
                last_swipe_frame = None
            else:
                if not swipe_left():
                    log("未找到决斗场中的训练场入口且已到滑动边界，停止验证以避免误点。")
                    return
        elif step == -2:
            single_label = _find_single_training_label(hits, img)
            if single_label is not None:
                tap_single_training_card(single_label)
                step = -5
                swipe_count = 0
                swipe_blocked = False
                last_swipe_frame = None
            else:
                if not swipe_left():
                    log("未识别到完整的单人训练卡片且已到滑动边界，停止验证以避免误点。")
                    return
        elif step == -5:
            single_wait_frames += 1
            if any(
                phrase in text
                for text in texts
                for phrase in ("选择战场", "进入战场", "进入训练场")
            ):
                step = 0
            elif single_wait_frames >= 16:
                retry_label = _find_single_training_label(hits, img) if single_tap_retries < 1 and nav.detect_page(img)=="training_hub" else None
                if retry_label is not None:
                    single_tap_retries += 1
                    tap_single_training_card(retry_label)
                    single_wait_frames = 0
                elif single_wait_frames >= 40:
                    log("点击单人训练卡片后页面未切换，停止验证；没有继续滑动或回放。")
                    return
        elif step == 0:
            if any("选择战场" in t for t in texts):
                step = 1
            elif any("进入战场" in t or "进入训练场" in t for t in texts):
                adb_client.tap(838, 70, jitter=0, delay_after=0)
                log("点击训练场详情，选择地图")
                pause_wait(1.0)
            else:
                log("等待训练场战场选择界面")
        elif step == 1:
            difficulty_action=_training_difficulty_action(hits,route.difficulty)
            if difficulty_action=="ready":step=2
            elif isinstance(difficulty_action,tuple) and difficulty_tries<9:
                adb_client.tap(*difficulty_action,jitter=0,delay_after=0);difficulty_tries+=1;pause_wait(.8)
            else:
                log(f"难度选择未核验：{route.difficulty}，停止以避免误进地图")
                return
        elif step == 2:
            if _training_current_difficulty(hits)!=route.difficulty:
                step=1;continue
            box=next((m for a in TRAINING_MAP_ALIASES.get(route.map_name,(route.map_name,)) if (m:=_find_text_box(hits,a,x_range=(20,440),y_range=(190,605))) is not None),None)
            if box:
                tap_box(box,route.map_name);pause_wait(.8);step=3
            elif map_scrolls<6:
                map_scrolls+=1
                y1,y2=(550,255) if map_scrolls<=3 else (255,550)
                adb_client.swipe(230,y1,230,y2,duration_ms=420,delay_after=0,humanize=False);pause_wait(.7)
            else:
                log(f"未在当前难度地图列表定位到{route.map_name}，不盲点")
                return
        elif step == 3:
            if battle_effect and not select_training_effect(adb_client,vision,"battle",battle_effect,pause_wait,log):return "setup_mismatch"
            if season_effect and not select_training_effect(adb_client,vision,"season",season_effect,pause_wait,log):return "setup_mismatch"
            img=adb_client.screencap_fast();hits=vision.ocr(img);texts=[hit.text.strip() for hit in hits if hit.text.strip()]
            if tap_text("确定", exact=True):
                pause_wait(1.0)
                step = 4
        elif step == 4:
            if not any(_training_map_matches(t,route.map_name) for t in texts) or not any(route.difficulty in t for t in texts):
                log("选图确认后地图/难度未核验，拒绝开局");return
            if tap_text("进入训练场") or tap_text("进入战场"):
                pause_wait(1.5)
                step = 5
        elif step == 5:
            # Only the bottom selected-mode label counts; dropdown options are not selection evidence.
            selected=vision.read_text_concat(img,roi=(700,635,965,705))
            if route.segment=="second":
                if "地图第二部分" in selected:step=6
                elif tap_text("从地图第二部分开始"):pause_wait(.6)
                else:adb_client.tap(937,670,jitter=0,delay_after=0);pause_wait(.6)
            elif "常规训练模式" in selected or (not full and "开启秒杀BOSS模式" in selected):step=6
            elif tap_text("常规训练模式"):pause_wait(.6)
            else:adb_client.tap(937,670,jitter=0,delay_after=0);pause_wait(.6)
        elif step == 6:
            if not any(_training_map_matches(t,route.map_name) for t in texts) or not any(route.difficulty in t for t in texts):
                log("训练战场配置未核验目标地图/难度，停止");return
            effect=vision.read_text_concat(img,roi=(580,245,1235,323)).strip()
            if effect:log(f"当前训练赛季效果：{effect}")
            from nmd3.core.route_sync import normalize_effects
            if season_effect and season_effect not in normalize_effects(effect) and season_effect not in normalize_effects("".join(texts)):
                log(f"录制赛季效果是「{season_effect}」，当前为「{effect}」，初始战场条件不同。")
                return "setup_mismatch"
            if battle_effect and battle_effect not in vision.read_text_concat(img,roi=(580,190,1235,251)):
                log(f"录制战场效果「{battle_effect}」未核验，拒绝错配。");return "setup_mismatch"
            if tap_text("完成", exact=True):
                pause_wait(0.2)
                step = 7
                loading_deadline=time.perf_counter()+120.0

        pause_wait(0.1 if step == 7 else 0.5)
    else:
        log("验证超时: 未确认进入单人训练战斗，未执行回放。")
        return

    t0 = combat_started_at if combat_started_at is not None else time.perf_counter()
    # No synchronous Tk calls, image analysis or screenrecord launch before
    # sending the first input. Those operations belong to the stop watcher.
    start_img=img
    from nmd3.core.route import RoutePlayer
    missing=[0]
    running_inputs=[True]
    first=[True]
    def stop_check():
        if stop_event is not None and stop_event.is_set():return "stopped"
        if first[0]:
            first[0]=False
            if record_replay:record_replay(t0)
            if replay_trace is not None:replay_trace.add(0.,start_img)
            log(f"检测到单人训练战斗，开始回放「{route.name}」({route.action_count} 个操作，约 {route.duration:.1f} 秒)")
            if reference is not None:
                shift=estimate_start_landmark(reference,start_img)
                if shift is not None:
                    log(f"开局地标核验：横向偏移 {shift:.0f}px")
                    if abs(shift)>180:
                        log("开局地标显著错位，拒绝错拍回放。");return "start_mismatch"
        a=time.perf_counter();frame=adb_client.screencap_route();cap_time=(a+time.perf_counter())/2
        if spatial:spatial.observe(cap_time-t0,frame)
        if replay_trace is not None:replay_trace.add(cap_time-t0,frame)
        on_frame(frame)
        marker=observed_marker(frame,CombatAdapter,vision,full=full)
        if marker in ("relay","unsafe","interrupted"):return marker
        if marker=="complete":return marker
        if guard:guard.observe(cap_time-t0,marker if marker in ("boss","shop") else ("run" if CombatAdapter._has_bottom_run_controls(frame) else ""))
        if not full and marker in ("shop","boss"):return marker
        if progress_guard and CombatAdapter._has_bottom_run_controls(frame) and marker not in ("shop","boss"):
            bad=progress_guard.observe(cap_time-t0,frame)
            if bad:log(f"实际游戏进度严重偏离：{bad}，停止盲目回放。");return bad
        if sync and CombatAdapter._has_bottom_run_controls(frame) and marker!="boss":
            state=sync.observe(cap_time-t0,frame)
            if state:return state
        if marker in ("shop","boss") or CombatAdapter._looks_like_active_combat_hud(frame):
            missing[0]=0;return ""
        missing[0]+=1
        if running_inputs[0] and missing[0]>=12:return "hud_unverified"
        return ""
    player=RoutePlayer(playback_route,
        tap=lambda x,y:adb_client.tap(x,y,jitter=0,delay_after=0),
        swipe=lambda x,y,x2,y2,ms:adb_client.swipe(x,y,x2,y2,duration_ms=max(80,ms),delay_after=0,humanize=False),
        should_stop=stop_check,touch_frame=adb_client.inject_touch_frame,
        release_touches=adb_client.release_route_touches, stop_check_interval=.12, visual_sync=sync, input_guard=guard.allow if guard else None, spatial_gate=spatial)
    try:reason=player.play(t0=t0)
    finally:
        if verification_metrics is not None:
            metrics=dict(player.input_timing);metrics.pop("hold_details",None)
            if hasattr(sync, "sections"):
                metrics["sections"] = sync.history
            verification_metrics["input_timing"]=metrics
            verification_metrics["_input_rows"]=player.input_timing_rows
            verification_metrics["_holds"]=player.input_timing.get("hold_details",[])
    if reason=="finished":
        running_inputs[0]=False
        deadline=time.perf_counter()+max(8,min(45,getattr(route,"end_marker_t",0)-route.duration+8))
        while time.perf_counter()<deadline:
            observed=stop_check()
            if observed:reason=observed;break
            pause_wait(.15)
    elapsed=time.perf_counter()-t0
    if verification_metrics is not None:
        verification_metrics["input_timing"]["endpoint_elapsed_s"]=round(elapsed,3)
        if reason=="shop" and route.end_marker_t>0:verification_metrics["input_timing"]["endpoint_error_ms"]=round(abs(elapsed-route.end_marker_t)*1000,1)
    if spatial and (anchors or rope_entry is not None):
        if verification_metrics is not None:
            verification_metrics["spatial"]={"anchors":anchors,"applied":spatial.applied,"expected_rope":rope_entry,"actual_rope":spatial.actual_rope,"branch_ok":spatial.branch_ok(),"anchors_ok":spatial.anchors_ok(),"measurements":spatial.measurements,"rescue_flashes":spatial.rescue_flashes}
        log(f"关键跳跃校准：{spatial.applied}；位置采样 {spatial.measurements}；额外保命爆发={spatial.rescue_flashes}；绳索阶段原始={rope_entry}，回放={spatial.actual_rope}")
        if reason=="shop" and not spatial.branch_ok():
            log("虽然到店，但分支不同或触发额外救场，验证未通过。")
            return "spatial_mismatch"
    if reason=="shop" and route.segment in ("first","second"):
        expected=getattr(route,"end_marker","");expected_t=getattr(route,"end_marker_t",0)
        if expected not in ("","shop"):
            log(f"达到{reason}但与原录制终点{expected}不符，验证不通过。")
            return "mismatch"
        if expected_t>0 and abs(elapsed-expected_t)>max(4,expected_t*.12):
            log(f"实际终点一致，耗时差异仅供参考：实测{elapsed:.1f}s，原录制{expected_t:.1f}s。")
        if not getattr(route,"capture_error",""):
            route.clock_mode = "sections" if hasattr(sync, "sections") else ("adaptive" if sync else "absolute")
        if spatial and not spatial.anchors_ok():
            log("已到店，现场未核验全部起跳位置。")
            return "review_positions" if verification_metrics is not None else "spatial_mismatch"
        log(f"实际抵达{reason}，用时{elapsed:.1f}s，训练验证通过。")
        return reason
    log(f"训练回放结束：{reason}。未核验终点，不能判定为成功。")
    return reason
