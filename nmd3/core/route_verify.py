"""Route verification: navigate to single-player training, select the
route's difficulty/map/segment, enter combat and replay the timeline.

Pure logic module: GUI passes log/on_frame callbacks; no Tk here.
"""
from __future__ import annotations


def verify_route(route, cfg, base_dir, log, on_frame) -> None:
    import shutil as _sh
    import subprocess as _sp
    import threading as _th
    import time as _time

    from nmd3.core.adb_client import _discover_adb_binary, _discover_ldplayer_dir

    def _run():
        try:
            _run_inner()
        except Exception as exc:
            import traceback

            log(f"验证线程异常: {exc}")
            try:
                with open(base_dir / "logs" / "route_debug.log", "a", encoding="utf-8") as f:
                    f.write(traceback.format_exc() + "\n")
            except Exception:
                pass

    def _run_inner():
        adb = _discover_adb_binary(_discover_ldplayer_dir()) or _sh.which("adb") or "adb"
        log(f"验证启动: adb={adb}")
        serial = str(cfg.get("adb", {}).get("serial", "") or "127.0.0.1:5557")
        hide = getattr(_sp, "CREATE_NO_WINDOW", 0)
        import cv2
        import numpy as np

        from nmd3.tasks.base import CombatAdapter

        # Full auto flow: 顶部箭头开详情 -> 选难度/地图 -> 确定 ->
        # 进入战场 -> 常规/第二部分 -> 完成 -> 等战斗画面.
        from nmd3.core.vision import VisionEngine as _Vision

        vision = _Vision()
        step = -1
        for _ in range(600):
            try:
                raw = _sp.run([adb, "-s", serial, "exec-out", "screencap", "-p"],
                              capture_output=True, timeout=5, creationflags=hide).stdout
                img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            except Exception:
                img = None
            if img is None:
                _time.sleep(0.5)
                continue
            on_frame(img)
            if CombatAdapter._looks_like_active_combat_hud(img):
                break
            try:
                hits = vision.ocr(img)
            except Exception as exc:
                log(f"OCR失败: {exc}")
                hits = []
            texts = [h.text for h in hits]
            if step >= 0 and texts:
                log(f"步骤{step} 识别: " + "/".join(texts[:8]))

            def _tap_text(target, exact=False):
                for h in hits:
                    if (h.text.strip() == target) if exact else (target in h.text):
                        cx, cy = (h.x1 + h.x2) // 2, (h.y1 + h.y2) // 2
                        _sp.run([adb, "-s", serial, "shell", "input", "tap", str(cx), str(cy)],
                                capture_output=True, timeout=5, creationflags=hide)
                        log(f"点击「{target}」({cx},{cy})")
                        return True
                return False

            if step == -4:
                # 训练场内: swipe left to the end, tap 单人训练 card
                if any("单人训练" in t or "单人练习模式" in t for t in texts):
                    if _tap_text("单人练习模式") or _tap_text("单人训练"):
                        _time.sleep(1.5)
                        step = 0
                else:
                    _sp.run([adb, "-s", serial, "shell", "input", "swipe", "1000", "400", "300", "400", "700"],
                            capture_output=True, timeout=5, creationflags=hide)
                    log("训练场左滑找单人训练")
                    _time.sleep(1.0)
            elif any(k in t for t in texts for k in ("黄金组", "组别榜", "经典模式", "当前排名奖励")):
                log("误入竞技场，退回重走")
                _sp.run([adb, "-s", serial, "shell", "input", "tap", "60", "60"],
                        capture_output=True, timeout=5, creationflags=hide)
                _time.sleep(1.2)
                step = -1
            elif step == -3:
                # 决斗场: swipe left to 训练场 card, tap in
                if any("切磋训练场" in t for t in texts):
                    step = -4
                elif any(t.strip() == "训练场" for t in texts):
                    if _tap_text("训练场", exact=True):
                        _time.sleep(1.5)
                        step = -4
                else:
                    _sp.run([adb, "-s", serial, "shell", "input", "swipe", "1000", "400", "300", "400", "700"],
                            capture_output=True, timeout=5, creationflags=hide)
                    log("决斗场左滑找训练场")
                    _time.sleep(1.0)
            elif step == -1:
                if any("进入战场" in t or "选择战场" in t for t in texts):
                    step = 0
                else:
                    # Proven navigation: return home + enter duel hub.
                    from nmd3.core.adb_client import AdbClient
                    from nmd3.core.navigator import Navigator

                    log("导航: 回主界面并进入决斗场")
                    _adb = AdbClient(cfg.get("emulator", {}), cfg.get("safety", {}))
                    _adb.connect()
                    _nav = Navigator(_adb, vision, cfg,
                                     on_screenshot=on_frame)
                    _nav.return_home()
                    if _nav.enter_or_reuse_hub("duel", wait=1.5):
                        log("已进入决斗场")
                        step = -3
                    else:
                        log("进入决斗场失败，重试")
                        _time.sleep(1.0)
            elif step == 0:
                if any("选择战场" in t for t in texts):
                    step = 1
                elif any("进入战场" in t for t in texts):
                    # tap top detail arrow to open map selection
                    _sp.run([adb, "-s", serial, "shell", "input", "tap", "838", "105"],
                            capture_output=True, timeout=5, creationflags=hide)
                    log("点击顶部箭头打开详情")
                    _time.sleep(1.0)
            elif step == 1:
                # difficulty tabs across top; tap target difficulty then map
                if _tap_text(route.difficulty, exact=True):
                    _time.sleep(0.8)
                step = 2
            elif step == 2:
                if _tap_text(route.map_name):
                    _time.sleep(0.8)
                    step = 3
            elif step == 3:
                if _tap_text("确定", exact=True):
                    _time.sleep(1.0)
                    step = 4
            elif step == 4:
                if _tap_text("进入战场"):
                    _time.sleep(1.5)
                    step = 5
            elif step == 5:
                if route.segment == "second":
                    # open mode dropdown then pick 从地图第二部分开始
                    if any("从地图第二部分开始" in t for t in texts):
                        if _tap_text("从地图第二部分开始"):
                            _time.sleep(0.8)
                            step = 6
                    elif _tap_text("常规训练模式"):
                        _time.sleep(0.8)
                else:
                    step = 6
            elif step == 6:
                if _tap_text("完成", exact=True):
                    _time.sleep(1.5)
                    step = 7
            _time.sleep(0.5)
        else:
            log("验证超时: 未检测到战斗画面。")
            return
        log(f"检测到战斗画面，开始回放「{route.name}」{len(route.actions)} 个动作")
        t0 = _time.time()
        for a in route.actions:
            wait = t0 + a.t - _time.time()
            if wait > 0:
                _time.sleep(wait)
            if a.kind == "swipe" and a.x2 is not None:
                cmd = [adb, "-s", serial, "shell", "input", "swipe",
                       str(int(a.x)), str(int(a.y)), str(int(a.x2)), str(int(a.y2)), str(int(a.dur_ms or 200))]
            else:
                # Press with duration: instant taps are often ignored by the game.
                dur = int(a.dur_ms or 120)
                cmd = [adb, "-s", serial, "shell", "input", "swipe",
                       str(int(a.x)), str(int(a.y)), str(int(a.x)), str(int(a.y)), str(max(dur, 80))]
            _sp.run(cmd, capture_output=True, timeout=5, creationflags=hide)
        log(f"✅ 回放完成「{route.name}」({len(route.actions)} 个动作)。跑图顺畅=可复现；撞障碍/偏了就重录。")

    _th.Thread(target=_run, daemon=True).start()

