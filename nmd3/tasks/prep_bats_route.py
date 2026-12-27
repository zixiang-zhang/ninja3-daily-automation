"""Experimentally calibrated, loadout-gated Clan Prep bat route.

The 220-bat run (2026-12-27, no relay) used a fixed action timeline, initial
water-orb sync and a single falling-platform alignment. Frame capture is a
background safety/clock signal, not an AI decision loop. Never select a relay.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from nmd3.core.vision import imread_unicode

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]
POINTS = {"J": (1090, 622), "D": (190, 622), "O": (745, 622),
          "U": (63, 67), "U2": (63, 330), "U3": (185, 245),
          "U4": (198, 390), "W1": (380, 622), "W2": (520, 622), "W3": (635, 622)}


def _match(img, template, roi):
    x1, y1, x2, y2 = roi
    patch = img[y1:y2, x1:x2]
    if patch.shape[0] < template.shape[0] or patch.shape[1] < template.shape[1]:
        return 0.0, (0, 0)
    _, score, _, point = cv2.minMaxLoc(cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED))
    return score, (point[0] + x1, point[1] + y1)


class BatsTimedRoute:
    def __init__(self, root=ROOT):
        root = Path(root)
        self.templates = {name: imread_unicode(root / "assets" / "prep_bats" / f"{name}.png")
                          for name in ("title", "orb", "edge", "relay", "loadout")}
        if any(im is None for im in self.templates.values()):
            raise ValueError("备战定时路线缺少识别模板")
        route = json.loads((root / "routes" / "prep" / "bats_timed.json").read_text(encoding="utf-8"))
        if route.get("relay") is not False or route.get("resolution") != [1280, 720]:
            raise ValueError("备战定时路线不是1280x720无接力路线")
        self.actions = [(float(t), str(k)) for t, k in route["actions"]]
        if (not self.actions or self.actions != sorted(self.actions) or
                any(k not in POINTS or not 0 <= t <= 115 for t, k in self.actions)):
            raise ValueError("备战定时路线动作无效")

    def matches_loadout(self, image):
        # Match the actual ninja/weapon/treasure bar, not just a combat page.
        return image.shape[:2] == (720, 1280) and _match(
            image, self.templates["loadout"], (607, 407, 962, 480))[0] >= 0.90

    def try_orb_offset(self, image):
        score, (x, _) = _match(image, self.templates["orb"], (480, 355, 1279, 444))
        return float(np.clip((x + 27 - 921) / 880, -.45, .45)) if score > .80 else 0.0

    def try_edge_shift(self, image, elapsed):
        score, (x, y) = _match(image, self.templates["edge"], (300, 380, 1250, 690))
        x += 30
        correction = (x - (474 + 720 * (17.334 - elapsed))) / 720
        if score > .83 and 478 < y < 515 and 500 < x < 1120 and abs(correction) < .45:
            return correction
        return None

    def play(self, nav, on_action=None):
        """Play once from an already-started challenge. Return whether HUD was seen.

        Explicitly never taps settlement or relay. The caller handles those with
        strict no-relay idle settlement. A stale or missing HUD skips the action;
        no catch-up burst after a pause, no blind input after death.
        """
        adb = nav.adb
        state = {"t0": None, "hud": False, "last": 0., "last_good": 0.,
                 "shift": 0., "synced": False, "error": None}
        stop = threading.Event()
        lock = threading.Lock()

        def capture():
            try:
                while not stop.is_set():
                    before = time.monotonic()
                    # Canonical framebuffer, independent of action dispatch.
                    img = adb.screencap_fast()
                    after = time.monotonic()
                    stamp = (before + after) / 2
                    hud = _match(img, self.templates["title"], (570, 16, 712, 56))[0] > .78
                    relay = not hud and _match(img, self.templates["relay"], (485, 40, 795, 112))[0] > .82
                    with lock:
                        if stop.is_set():
                            return
                        if relay:
                            stop.set()
                            return
                        if hud and state["t0"] is None:
                            offset = self.try_orb_offset(img)
                            state["t0"] = stamp + offset
                            logger.info("[蝙蝠定时路线] 开局同步 %.3fs", offset)
                        if state["t0"] is not None:
                            elapsed = stamp - state["t0"]
                            state.update(hud=hud, last=after)
                            if hud:
                                state["last_good"] = after
                                if not state["synced"] and 16.7 < elapsed < 17.29:
                                    shift = self.try_edge_shift(img, elapsed)
                                    if shift is not None:
                                        state.update(shift=shift, synced=True)
                                        logger.info("[蝙蝠定时路线] 地标同步 %.3fs", shift)
                            elif elapsed > 3 and (relay or after - state["last_good"] > 3):
                                stop.set()
                    stop.wait(.04)
            except Exception as exc:
                with lock:
                    state["error"] = exc
                    stop.set()

        worker = threading.Thread(target=capture, daemon=True, name="prep-bats-capture")
        worker.start()
        try:
            deadline = time.monotonic() + 80
            while not stop.is_set() and state["t0"] is None and time.monotonic() < deadline:
                nav.check_control()
                stop.wait(.04)
            if state["t0"] is None:
                logger.warning("[蝙蝠定时路线] 未核验战斗HUD，不发送操作")
                return False
            for number, (when, action) in enumerate(self.actions):
                while not stop.is_set():
                    nav.check_control()
                    with lock:
                        target = state["t0"] + when + (state["shift"] if when >= 17.3 else 0.)
                    if time.monotonic() >= target:
                        break
                    stop.wait(min(.015, max(0., target - time.monotonic())))
                if stop.is_set():
                    break
                with lock:
                    now = time.monotonic()
                    safe = state["hud"] and now - state["last"] < .9 and now - target < .25
                if not safe:
                    continue
                # Only the known combat controls above are eligible; no relay slots.
                adb.precise_route_tap(*POINTS[action], tracking_id=1000 + number)
                if on_action:
                    on_action(now - state["t0"], action, POINTS[action])
            # Allow result overlay to appear naturally; this thread never clicks it.
            end = time.monotonic() + 12
            while not stop.is_set() and time.monotonic() < end:
                nav.check_control()
                stop.wait(.1)
            if state["error"] is not None:
                logger.warning("[蝙蝠定时路线] 截图中止：%s", state["error"])
            return True
        finally:
            stop.set()
            worker.join(timeout=10)
            adb.release_route_touches()
