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


def verify_route(route, cfg, base_dir, log, on_frame, stop_event=None) -> None:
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
            return _verify_route(route, cfg, base_dir, log, on_frame, stop_event, _sp, _sh, _time)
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


def _verify_route(route, cfg, base_dir, log, on_frame, stop_event, subprocess, shutil, time) -> None:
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

    try:
        return _run_verify_steps(
            route, adb_client, adb, serial, hide, vision, nav, CombatAdapter,
            stop_event, pause_wait, log, on_frame, subprocess, time, cv2, np,
        )
    finally:
        adb_client.close_shell()


def _run_verify_steps(
    route, adb_client, adb, serial, hide, vision, nav, CombatAdapter,
    stop_event, pause_wait, log, on_frame, subprocess, time, cv2, np,
) -> None:
    if not _ensure_game_foreground(adb_client, stop_event, pause_wait, log):
        return
    from nmd3.core.host_pointer import HOST_POINTER_EVENT
    native_pointer=any(e[0]==HOST_POINTER_EVENT for f in route.touch_frames for e in f.events)
    if native_pointer:adb_client.prepare_host_pointer()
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
    for _ in range(600):
        if stop_event is not None and stop_event.is_set():
            log("验证已按请求停止。")
            return
        capture_started_at = time.monotonic()
        try:
            if hasattr(adb_client,"screencap_fast"):
                img=adb_client.screencap_fast()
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

        on_frame(img)
        # Check the final screen before OCR so the replay clock starts at the
        # first observed combat HUD, not after text recognition and logging.
        if step == 7 and CombatAdapter.is_3v3_route_start_hud(img):
            combat_started_at = (capture_started_at + time.monotonic()) / 2
            break
        if step==7:
            pause_wait(.02);continue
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
            elif "常规训练模式" in selected or "开启秒杀BOSS模式" in selected:step=6
            elif tap_text("常规训练模式"):pause_wait(.6)
            else:adb_client.tap(937,670,jitter=0,delay_after=0);pause_wait(.6)
        elif step == 6:
            if not any(_training_map_matches(t,route.map_name) for t in texts) or not any(route.difficulty in t for t in texts):
                log("训练战场配置未核验目标地图/难度，停止");return
            if native_pointer:adb_client.prepare_host_pointer(focus=True)
            if tap_text("完成", exact=True):
                pause_wait(0.2)
                step = 7

        pause_wait(0.1 if step == 7 else 0.5)
    else:
        log("验证超时: 未确认进入单人训练战斗，未执行回放。")
        return

    timeline = (
        sorted(route.touch_frames, key=lambda frame: frame.t)
        if route.touch_frames
        else sorted(route.actions, key=lambda action: action.t)
    )
    if route.touch_frames:
        log(
            f"检测到单人训练战斗，开始回放「{route.name}」"
            f"({route.action_count} 个操作，{len(timeline)} 个输入帧，约 {route.duration:.1f} 秒)"
        )
    else:
        log(f"检测到单人训练战斗，开始回放旧版跑法「{route.name}」{len(timeline)} 个点按/滑动")
    t0 = combat_started_at if combat_started_at is not None else time.monotonic()
    anchor=getattr(route,"start_frame", "")
    if anchor:
        reference_path=(Path(__file__).resolve().parents[2]/anchor).resolve()
        try:reference_path.relative_to((Path(__file__).resolve().parents[2]/"routes"/"recordings").resolve())
        except ValueError:reference_path=None
        if reference_path and reference_path.is_file():
            shift=estimate_start_landmark(cv2.imread(str(reference_path)),img)
            if shift is not None:
                log(f"开局地标检查：横向偏差 {shift:.0f}px")
                if abs(shift)>120:
                    log("开局地标偏差过大，停止本次验证，避免错拍；请重新试跑。")
                    return "start_mismatch"
            else:log("开局地标对比不明确；按同一 HUD 时间轴回放，仍须终点核验。")
    from nmd3.core.route import RoutePlayer
    missing=[0]
    def stop_check():
        if stop_event is not None and stop_event.is_set():return "stopped"
        frame=adb_client.screencap()
        on_frame(frame)
        if CombatAdapter.looks_like_relay_overlay(frame):return "relay"
        if route.stop_on_boss and CombatAdapter.is_3v3_boss_battle(frame) and CombatAdapter.is_3v3_boss_battle(frame,vision=vision):return "boss"
        if CombatAdapter._has_bottom_run_controls(frame):
            missing[0]=0;return ""
        missing[0]+=1
        text=vision.read_text_concat(frame)
        if "卡片商店" in text or "抵达商店" in text:return "shop"
        if any(k in text for k in ("选择忍者接力","训练结束","单人训练","回到游戏","退出训练","载入中")):
            return "training_menu_or_settlement"
        if missing[0]>=12:return "hud_unverified"
        return ""
    player=RoutePlayer(route,
        tap=lambda x,y:adb_client.tap(x,y,jitter=0,delay_after=0),
        swipe=lambda x,y,x2,y2,ms:adb_client.swipe(x,y,x2,y2,duration_ms=max(80,ms),delay_after=0,humanize=False),
        should_stop=stop_check,touch_frame=adb_client.inject_touch_frame,
        release_touches=adb_client.release_route_touches,stop_check_interval=.35)
    reason=player.play(t0=t0)
    if reason=="finished":
        deadline=time.monotonic()+max(8,min(45,getattr(route,"end_marker_t",0)-route.duration+8))
        while time.monotonic()<deadline:
            observed=stop_check()
            if observed:reason=observed;break
            pause_wait(.15)
    elapsed=time.monotonic()-t0
    if reason in ("boss","shop"):
        expected=getattr(route,"end_marker","");expected_t=getattr(route,"end_marker_t",0)
        if expected not in ("",reason) or (expected_t>0 and abs(elapsed-expected_t)>max(4,expected_t*.12)):
            log(f"达到{reason}但与原录制终点/时间不一致，验证不通过。实测{elapsed:.1f}s，录制{expected_t:.1f}s。")
            return "mismatch"
        log(f"实际抵达{reason}，用时{elapsed:.1f}s，训练验证通过。")
        return reason
    log(f"训练回放结束：{reason}。未核验终点，不能判定为成功。")
    return reason
