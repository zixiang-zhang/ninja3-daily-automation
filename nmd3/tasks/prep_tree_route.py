"""Single-run Clan Prep trial. Only jump and slide during a verified live HUD."""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from nmd3.core.host_pointer import precise_windows_timer
from nmd3.core.route import RoutePlayer
from nmd3.core.route_sections import SectionClock, compile_sections
from nmd3.core.vision import imread_unicode


ROOT = Path(__file__).resolve().parents[2]
BUTTONS = {"J": (1110, 615), "A": (1110, 615), "C": (176, 615), "D": (176, 615)}
REASONS = {
    "target": "单局达到目标", "relay": "出现接力，已停手", "off_route": "持续偏离参考路线",
    "stale": "画面延迟过高", "hud_lost": "战斗界面消失", "timeout": "等待开局超时",
    "stopped": "已停止", "no_start": "未确认新一局", "drift": "输入错拍",
    "no_landmark": "未核验关键地标", "finished": "跑法结束，未确认达到目标",
}


def _score(img, template):
    return float(cv2.matchTemplate(img, template, cv2.TM_CCOEFF_NORMED).max())


def read_count(board, digits):
    """Right-aligned digits in the single-run counter. Reject partial strings."""
    value = 0
    for place, x in enumerate((77, 60, 42)):
        area = board[6:34, x:x+17]
        if np.count_nonzero(area > 150) < 28:
            return value if place and not np.any(board[8:32, 22:x] > 160) else None
        roi = board[4:36, x-3:x+20]
        scores = [_score(roi, ref) for ref in digits]
        digit = int(np.argmax(scores))
        if scores[digit] < .78 or scores[digit] - sorted(scores)[-2] < .035:
            return None
        value += digit * 10**place
    return value


class BranchDrops:
    """Time the two consecutive drops using fruit motion above a real branch."""

    def __init__(self, plan):
        lead = plan["lead_ms"]
        drops = {s["start_ms"] + dt for s in plan["sections"]
                 for dt, key, _ in s["actions"] if key == "D"}
        self.targets = {}
        for stamp, x in plan.get("branch_drops", ()):
            if stamp not in drops or not 320 <= x <= 500:
                raise ValueError("穿板地标未对应下落动作")
            self.targets[(stamp-lead)/1000] = x
        self.used = set()
        self.samples = []
        self.prediction = None
        self.history = []

    def near(self, elapsed):
        return any(t not in self.used and abs(elapsed-t) < 1.6 for t in self.targets)

    @staticmethod
    def fruit_x(frame):
        hsv = cv2.cvtColor(frame[290:510, 400:820], cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (23,70,128), (60,255,255))
        hits = []
        for x, y, w, h, area in cv2.connectedComponentsWithStats(mask)[2][1:]:
            if not (46 <= w <= 68 and 46 <= h <= 68 and 1300 <= area <= 2500):
                continue
            y = int(y + 290 + h//2)
            # A fruit while falling past a trunk must not trigger a stroke.
            dark = np.max(frame[y+48:y+152, 300:500], axis=2) < 92
            if np.count_nonzero(dark.sum(axis=1) > 135) >= 4:
                hits.append(int(x + 400 + w//2))
        return hits[0] if len(hits) == 1 else None

    def observe(self, elapsed, frame):
        if not self.near(elapsed):
            return
        key = next((t for t in sorted(self.targets) if t not in self.used), None)
        if key is None or abs(elapsed-key) >= 1.6:
            return
        x = self.fruit_x(frame)
        if x is None:
            return
        if self.samples:
            last_key, last_t, last_x = self.samples[-1]
            if last_key != key or elapsed-last_t > .13 or x > last_x + 8:
                self.samples.clear()
            elif last_x == x:
                return
        self.samples.append((key, elapsed, x))
        self.samples = [s for s in self.samples if elapsed-s[1] <= .20]
        span = elapsed-self.samples[0][1]
        if len(self.samples) < 3 or span < .06 or x > 595:
            return
        speed = (self.samples[0][2]-x) / span
        if 370 <= speed <= 850:
            due = elapsed + (x-self.targets[key])/speed
            if 0 <= due-elapsed < .36 and abs(due-key) <= 1.45:
                self.prediction = (key, due, x, round(speed))

    def phase_offset(self, elapsed, current):
        return None

    def deadline(self, t, elapsed):
        if t not in self.targets:
            return None
        obs = self.prediction
        # Bound waiting for a missing branch. The guard rejects an unconfirmed
        # deadline even if ReplayTimeline has already reached its shift limit.
        return obs[1] if obs and obs[0] == t else t + 1.45

    def confirmed(self, t, elapsed):
        obs = self.prediction
        return t not in self.targets or bool(obs and obs[0] == t and abs(elapsed-obs[1]) <= .055)

    def committed(self, t, elapsed, deadline):
        if t in self.targets:
            self.used.add(t)
            self.history.append(dict(action=t, sent=elapsed, prediction=self.prediction))


class TreeTrial:
    """One instance per attempt. No navigation, retries, relay or reward taps."""

    def __init__(self, root=ROOT):
        base = Path(root) / "routes" / "prep"
        plan = json.loads((base / "tree.json").read_text(encoding="utf-8"))
        sections, self.route = compile_sections(plan, BUTTONS)
        self.drops = BranchDrops(plan)
        if plan["name"] != "拯救神木" or plan["target"] != 120:
            raise ValueError("神木地图或分数目标不符")
        self.target = plan["target"]
        with np.load(base / "tree_reference.npz", allow_pickle=False) as data:
            self.images = {k: data[k] for k in ("title", "menu", "challenge", "digits")}
            self.clock = SectionClock(sections, data["times"], data["features"].astype(np.float32)/600.,
                                      strict=True, max_offset=1.45)
        if self.route.duration > self.clock.times[-1] or self.route.touch_frames[0].t < 1.:
            raise ValueError("神木时间轴超出地标覆盖范围")
        relay = imread_unicode(Path(root) / "assets/prep_bats/relay.png")
        if relay is None:
            raise ValueError("缺少接力识别模板")
        self.relay = relay
        self.score = None
        self.score_at_stop = None
        self._sample = None
        self._sample_at = None
        self.last_hud = None
        self.history = []
        self.reason = ""
        self.player = None

    def menu(self, image):
        return (image is not None and image.shape == (720, 1280, 3)
                and _score(image[99:168, 213:412, 1], self.images["menu"]) > .90
                and _score(image[408:477, 1009:1138, 1], self.images["challenge"]) > .90
                and np.mean(image[429:454, 1137:1162, 2]) > 185)

    def live(self, image):
        return (image is not None and image.shape == (720, 1280, 3)
                and _score(image[16:64, 560:725, 1], self.images["title"]) > .82
                # The live pause bars are black even in front of moving trees.
                # They are absent in the spectator replay.
                and image[21:37, 1244:1249, 1].mean() < 45
                and image[21:37, 1261:1266, 1].mean() < 45
                and image[21:37, 1253:1258, 1].mean() > 50)

    def observe(self, elapsed, frame, *, read_only=False):
        if self.reason and not read_only:
            return self.reason
        if frame is None or frame.shape != (720, 1280, 3):
            if read_only:
                return "hud_lost"
            self.reason = "hud_lost"
        elif _score(frame[40:112, 485:795], self.relay) > .79:
            if read_only:
                return "relay"
            self.reason = "relay"
        elif not self.live(frame):
            if read_only:
                return "hud_lost"
            self.reason = "hud_lost"
        else:
            self.last_hud = elapsed
            value = read_count(frame[48:87, 558:727, 1], self.images["digits"])
            # Require distinct samples. Never count the clan's cumulative total.
            if value is not None and 0 <= value <= 200:
                if self._sample != value:
                    self._sample, self._sample_at = value, elapsed
                elif elapsed - self._sample_at >= .025 and (self.score is None or value > self.score):
                    self.score = value
                    self.history.append([round(elapsed, 3), value])
            else:
                self._sample = None
            if read_only:
                return ""
            self.drops.observe(elapsed, frame)
            if self.score is not None and self.score >= self.target:
                self.reason = "target"
            elif elapsed <= self.route.duration + 1.5:
                self.reason = self.clock.observe(elapsed, frame)
        return self.reason

    def guard(self, when, elapsed):
        if self.reason:
            return self.reason
        if self.last_hud is None or not 0 <= elapsed - self.last_hud < .19:
            return "stale"
        if self.clock.last_good is None or not self.drops.confirmed(when, elapsed):
            return "no_landmark"
        return ""

    def report(self):
        return dict(reason=self.reason, score=self.score, score_at_stop=self.score_at_stop,
                    target=self.target, branch_drops=self.drops.history,
                    section=self.clock.current, sections=self.clock.history,
                    counts=self.history, timing=self.player.input_timing if self.player else {},
                    sent=self.player.input_timing_rows if self.player else [])

    def run(self, adb, stop, notify, start=None, on_frame=None):
        """Arm only at the selected map. With no start callback wait for the user."""
        if ((adb.actual_w, adb.actual_h) != (1280, 720)
                or not self.menu(adb.screencap_fast()) or not adb.is_game_foreground()):
            raise RuntimeError("请先进入雷电 1280×720 的拯救神木备战页")
        compiled = adb.prepare_background_route(self.route)
        for _ in range(3):
            a = time.perf_counter()
            frame = adb.screencap_route()
            if (time.perf_counter()-a > .125 or adb.last_route_capture_source != "host"
                    or not self.menu(frame)):
                raise RuntimeError("请保持雷电窗口可见，确认神木挑战页和截图速度")
        if stop.is_set():
            self.reason = "stopped"
            return self.report()
        notify("已就绪，请在雷电点一次「挑战」。进入对局后自动操作，接力时停手。")
        if start is not None:
            start()
        with precise_windows_timer():
            limit = time.perf_counter()+90.
            previous = None
            while not stop.is_set() and time.perf_counter() < limit:
                a = time.perf_counter()
                frame = adb.screencap_route()
                b = time.perf_counter()
                stamp = (a+b)/2
                if self.live(frame):
                    value = read_count(frame[48:87, 558:727, 1], self.images["digits"])
                    if previous is None or stamp-previous > .16 or value != 0:
                        self.reason = "no_start"
                        return self.report()
                    t0 = (previous+stamp)/2
                    break
                previous = stamp
                stop.wait(.018)
            else:
                self.reason = "stopped" if stop.is_set() else "timeout"
                return self.report()

            def sample(read_only=False):
                if stop.is_set():
                    return "stopped"
                a = time.perf_counter()
                image = adb.screencap_route()
                b = time.perf_counter()
                if b-a > .18 or adb.last_route_capture_source != "host":
                    return "stale"
                elapsed = (a+b)/2-t0
                reason = self.observe(elapsed, image, read_only=read_only)
                if on_frame:
                    on_frame(elapsed, image)
                return reason

            def check(when, elapsed):
                return "stopped" if stop.is_set() else self.guard(when, elapsed)

            self.player = RoutePlayer(compiled, None, None, should_stop=sample,
                                      touch_frame=adb.inject_touch_frame,
                                      release_touches=adb.release_route_touches,
                                      input_guard=check, visual_sync=self.clock,
                                      spatial_gate=self.drops,
                                      stop_check_interval=.023, poll_sec=.003)
            reason = self.player.play(t0=t0)
            self.score_at_stop = self.score
            if reason == "finished":
                # The last few pickups are automatic, continue reading the score.
                while time.perf_counter()-t0 < self.clock.times[-1]+2.:
                    result = sample()
                    if result:
                        reason = result
                        break
                    stop.wait(.03)
            self.reason = reason
            if reason in ("off_route", "no_landmark", "drift") and not stop.is_set():
                notify(f"{REASONS[reason]}，已松开按键，只观察计数。可随时停止。")
                while time.perf_counter()-t0 < self.clock.times[-1]+2.:
                    if sample(read_only=True) or stop.wait(.09):
                        break
        return self.report()


def run_tree_trial(cfg, stop, notify, root=ROOT):
    from nmd3.core.adb_client import AdbClient
    from nmd3.core.instance_lock import InstanceLock

    root = Path(root)
    with InstanceLock(root):
        trial = TreeTrial(root)
        adb = AdbClient(cfg.get("emulator", {}), cfg.get("safety", {}))
        try:
            adb.connect()
            result = trial.run(adb, stop, notify)
        finally:
            adb.close_shell()
        folder = root / "logs" / "tree_trials"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / time.strftime("tree_%Y%m%d_%H%M%S.json")
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        reason = REASONS.get(trial.reason, trial.reason)
        score = f"画面最高 {trial.score} 个" if trial.score is not None else "未读到分数"
        notify(f"{reason} · {score} · {trial.clock.current} · 记录在 logs/tree_trials/{path.name}")
        return result
