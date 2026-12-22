"""Navigate to single-player training and replay a recorded route."""

from __future__ import annotations

from typing import Optional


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


def _find_single_training_label(hits, img=None) -> Optional[str]:
    for label in ("单人练习模式", "单人训练模式", "单人练习", "单人训练"):
        box = _find_text_box(
            hits,
            label,
            x_range=(980, 1270),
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


def verify_route(route, cfg, base_dir, log, on_frame, stop_event=None) -> None:
    """Run synchronously; the GUI owns the worker thread and its button state."""
    if not str(getattr(route, "difficulty", "") or "").strip() or not str(
        getattr(route, "map_name", "") or ""
    ).strip():
        log("拒绝验证：跑法未标注难度或地图，无法在单人训练中可靠选图。")
        return
    import shutil as _sh
    import subprocess as _sp
    import time as _time
    import traceback

    try:
        _verify_route(route, cfg, base_dir, log, on_frame, stop_event, _sp, _sh, _time)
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
        _run_verify_steps(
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
    combat_started_at: Optional[float] = None
    for _ in range(600):
        if stop_event is not None and stop_event.is_set():
            log("验证已按请求停止。")
            return
        capture_started_at = time.monotonic()
        try:
            raw = subprocess.run(
                [adb, "-s", serial, "exec-out", "screencap", "-p"],
                capture_output=True,
                timeout=5,
                creationflags=hide,
            ).stdout
            img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR) if raw else None
            if img is not None and hasattr(adb_client, "_normalize_frame"):
                img = adb_client._normalize_frame(img, img.shape[1], img.shape[0])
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
        if step == 7 and CombatAdapter._looks_like_active_combat_hud(img):
            combat_started_at = (capture_started_at + time.monotonic()) / 2
            break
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
            elif single_wait_frames >= 6:
                retry_label = _find_single_training_label(hits, img) if single_tap_retries < 1 else None
                if retry_label is not None:
                    single_tap_retries += 1
                    tap_single_training_card(retry_label)
                    single_wait_frames = 0
                elif single_wait_frames >= 12:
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
            if tap_text(route.difficulty, exact=True):
                pause_wait(0.8)
                step = 2
            else:
                log(f"未找到难度「{route.difficulty}」，继续等待")
        elif step == 2:
            if tap_text(route.map_name):
                pause_wait(0.8)
                step = 3
            else:
                log(f"未找到地图「{route.map_name}」，继续等待")
        elif step == 3:
            if tap_text("确定", exact=True):
                pause_wait(1.0)
                step = 4
        elif step == 4:
            if tap_text("进入训练场") or tap_text("进入战场"):
                pause_wait(1.5)
                step = 5
        elif step == 5:
            if route.segment == "second":
                if tap_text("从地图第二部分开始"):
                    pause_wait(0.8)
                    step = 6
                elif tap_text("常规训练模式"):
                    pause_wait(0.8)
            else:
                step = 6
        elif step == 6:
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
    try:
        for event in timeline:
            if stop_event is not None and stop_event.is_set():
                log("回放已按请求停止。")
                return
            wait = t0 + event.t - time.monotonic()
            if wait > 0:
                if stop_event is not None:
                    if stop_event.wait(wait):
                        log("回放已按请求停止。")
                        return
                else:
                    pause_wait(wait)
            if route.touch_frames:
                adb_client.inject_touch_frame(event)
            else:
                _perform_route_action(adb_client, event)
        log(f"✅ 回放完成「{route.name}」({route.action_count} 个操作)。")
    finally:
        if route.touch_frames:
            adb_client.release_route_touches()
