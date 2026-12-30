"""Only SS+ hazards observed before the first HP bar, including 犬太郎 on the coin runway."""
from __future__ import annotations

import time
from typing import NamedTuple

import cv2
import numpy as np


class OpeningMove(NamedTuple):
    xy: tuple[int, int]
    reason: str
    taps: int = 1
    delay: float = 0.0

    def perform(self, adb):
        if self.delay:
            time.sleep(self.delay)
        if self.taps > 1:
            adb.tap_burst([self.xy] * self.taps, jitter=0, gap_sec=.18)
        else:
            adb.tap(*self.xy, jitter=0, delay_after=.02)


def has_dog_laser(img: np.ndarray) -> bool:
    """犬太郎 aims a thin magenta beam across the second row of coins."""
    hsv = cv2.cvtColor(img[378:410], cv2.COLOR_BGR2HSV)
    beam = cv2.inRange(hsv, (119, 60, 152), (170, 255, 255))
    rows = np.count_nonzero(beam, axis=1)
    return bool(rows.max() >= 940 and np.count_nonzero(rows > 700) <= 11)


def slide_delay(img: np.ndarray) -> float:
    """The second row advances ~730 px/s. Center one short slide on the beam."""
    coins = cv2.inRange(img[407:459, 400:], (120, 122, 128), (248, 250, 252))
    columns = np.flatnonzero(np.count_nonzero(coins, axis=0) > 8)
    if len(columns) < 8:
        return 0.
    front = 400 + int(columns[0])
    return min(.45, max(0., (front - 641) / 730))


def phoenix_cave(img: np.ndarray) -> bool:
    """Blue stalactites above a turquoise floor. 金面年兽王 shares this scene."""
    field = cv2.cvtColor(img[85:462:4, 420::4], cv2.COLOR_BGR2HSV)
    if cv2.inRange(field, (84, 115, 63), (111, 255, 213)).mean() < 210:
        return False
    b, g, r = cv2.split(img[370:460:3, 400:1240:3])
    return bool(((g >= 140) & (b >= 140) & (r < 70) & (g >= b*.86)).mean() >= .6)


def has_binary_wave(img: np.ndarray) -> bool:
    """汇编工程师 shoots 35 px black squares with red 0/1s across the rope."""
    lane = img[170:548, 475:1260]
    dark = cv2.inRange(lane, (0, 0, 0), (55, 55, 65))
    boxes = cv2.connectedComponentsWithStats(dark)[2][1:]
    count = 0
    for x, y, w, h, area in boxes:
        if 31 <= w <= 38 and 31 <= h <= 38 and 490 <= area <= 1120:
            glyph = cv2.inRange(lane[y:y+h, x:x+w], (0, 0, 85), (55, 59, 255))
            if 135 <= cv2.countNonZero(glyph) <= 515:
                count += 1
                if count >= 2:
                    return True
    return False


def cherry_grove(img: np.ndarray) -> bool:
    """绫翼 passes across a cherry grove, with a brief full-screen petal flash."""
    b, g, r = cv2.split(img[116:408:3, 252:1170:3].astype(np.int16))
    petals = ((r > 205) & (b > 160) & (r > g+23) & (b > g+12)).mean()
    if petals >= .36:
        return True
    if petals < .085:
        return False
    # Bright petals can briefly wash out one control. Do not rely on the
    # flash alone. The other cherry map (复仇者) has a green sky.
    b, g, r = cv2.split(img[98:392:3, 42:970:3].astype(np.int16))
    return bool(((b > 189) & (g > 138) & (b > r+29) & (g >= r-3)).mean() >= .13)


def has_dragon_sparks(img: np.ndarray) -> bool:
    """赤青龙王 dims the sky and lights both endpoints before the laser grid."""
    sky = img[140:400:4, 160:1110:4]
    if (sky.max(axis=2) < 50).mean() < .8:
        return False
    for x in (0, 1104):
        b, g, r = cv2.split(img[386:518, x:x+176].astype(np.int16))
        if np.count_nonzero((b > 170) & (b > r+65) & (b > g+16) & (g > 60)) < 900:
            return False
    return True


def has_coin_row(img: np.ndarray) -> bool:
    """Silver coins rotate, but repeated edges stay 29–30 or 40 pixels apart."""
    gray = cv2.cvtColor(img[401:473:2, 367:1267], cv2.COLOR_BGR2GRAY)
    edges = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=1)
    # Compare horizontal gradients across ~6 coins. Low-contrast backgrounds
    # do not count, even when the scenery itself has a repeating pattern.
    for pitch in (29, 30, 40):
        left, right = edges[:, :-pitch], edges[:, pitch:]
        cross = np.cumsum((left * right).sum(axis=0))
        power = np.cumsum((left * left + right * right).sum(axis=0))
        score = 2 * (cross[228:] - cross[:-228]) / (power[228:] - power[:-228] + 450_000)
        if score.max() > .43:
            return True
    return False


def _binary_move(ca, img, ms, now, bar):
    """Two short excursions under the rope. Confirm the side before every tap."""
    stage = ms.get("binary_stage", 0)
    if stage >= 4:
        return None
    below = ca.is_upside_down_hud(img)
    due = ms["binary_due"]
    if stage % 2 == 0:
        if bar or now > due + .82:
            ms["binary_stage"] = 4
            return None
        if now < due or below or not ca.is_flip_down_arrow_icon(img):
            return None
        ms["binary_stage"] = stage + 1
        ms["binary_due"] = now + (1.05 if stage == 0 else 1.35)
        return OpeningMove(ca.FLIP_XY, f"汇编工程师数字波，第 {stage//2 + 1} 次下翻")
    if not below or (not bar and now < due):
        return None
    ms["binary_stage"] = stage + 1
    ms["binary_due"] = now + .62
    return OpeningMove(ca.JUMP_XY, f"汇编工程师数字波，第 {stage//2 + 1} 次上翻")


def opening_move(ca, img, ms, now, bar) -> OpeningMove | None:
    """Only one opening per fight. Key off the visible hazard, never room entry."""
    if ms.get("boss_seen") or ms.get("relay"):
        return None
    # The down arrow can briefly appear in mid-air over the first coin
    # row. Keep this guard in front of *every* SS+ action, including casts.
    if has_coin_row(img):
        ms["coins_until"] = now + .45
    if now < ms.get("coins_until", -1):
        was_on_rope = ms.pop("rope_since", None) is not None
        ms.pop("cave_ruled_out", None)
        ms["last_ground"] = now
        if (not bar and not was_on_rope and not ms.get("opening_done") and not ca.is_flip_down_arrow_icon(img)
                and not ca.is_upside_down_hud(img) and has_dog_laser(img)):
            ms["opening_done"] = True
            return OpeningMove(ca.FLIP_XY, "犬太郎紫色瞄准线，贴地滑过激光", delay=slide_delay(img))
        return None
    if "binary_due" in ms:
        return _binary_move(ca, img, ms, now, bar)
    if ms.get("under_rope"):
        if not ca.is_upside_down_hud(img):
            return None
        if (bar or now >= ms["rise_at"]) and now >= ms.get("rise_retry", 0) and ms.get("rise_tries", 0) < 2:
            ms["rise_tries"] = ms.get("rise_tries", 0) + 1
            ms["rise_retry"] = now + .85
            return OpeningMove(ca.JUMP_XY, "开场避障结束，回到绳上")
        return None
    if bar or ms.get("opening_done") or ca.is_upside_down_hud(img):
        return None

    if not ca.is_flip_down_arrow_icon(img):
        if "rope_since" in ms:
            return None
        ms["last_ground"] = now
        return None
    rope_age = now - ms.setdefault("rope_since", now)
    # The first feathers are visible too late for three jumps. Only 凤栖
    # stays in this cave without a red WARNING across the first rope second.
    if rope_age <= 1.7 and not ms.get("cave_ruled_out"):
        if not phoenix_cave(img):
            ms["cave_ruled_out"] = True
        elif rope_age >= 1.0:
            ms["opening_done"] = True
            # Align the apex with the highest feather. Waiting for another
            # screencap can add 400 ms and move the jump into the lower fan.
            frame_gap = ms["rope_since"] - ms.get("last_ground", ms["rope_since"])
            # Slow captures also delay the very first sighting of the rope.
            lag = min(.32, max(0., frame_gap - .45) * 1.5)
            return OpeningMove(ca.JUMP_XY, "凤栖上绳后避开飞羽，三段跳",
                               taps=3, delay=max(0., 1.35 - lag - rope_age))

    if has_dragon_sparks(img):
        ms.update(under_rope=True, rise_at=now + 5.3)
        return OpeningMove(ca.FLIP_XY, "赤青龙王两侧蓝光，下翻避让交叉雷网")
    if has_binary_wave(img):
        ms["binary_due"] = now + 1.13
        return None
    if cherry_grove(img):
        ms.update(under_rope=True, rise_at=now + max(2.45, 4 - rope_age))
        return OpeningMove(ca.FLIP_XY, "绫翼樱花林，下翻避让背后飞刃")
    return None
