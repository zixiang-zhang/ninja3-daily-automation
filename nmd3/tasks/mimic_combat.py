"""拟态特训的满能判断。调用方已检查当前帧血条和战斗 HUD。"""
from __future__ import annotations

import logging
from typing import NamedTuple, Tuple

import cv2
import numpy as np

from nmd3.tasks import ninja_combat as ninja

logger = logging.getLogger("nmd3.task")
# 普通、放大两种按钮及上下两套位置。各取 144 个角度，分别检查外环和两侧黑边。
_ANGLES = np.arange(144) * np.pi / 72
_CENTERS = ((74, 374, 56, 41), (74, 333, 56, 0), (84, 340, 63, 0), (84, 381, 63, 41),
            (80, 338, 54, 0), (80, 379, 54, 41))
_RADII = np.array([c[2] for c in _CENTERS])[:, None, None] + np.array([-8, -1, 0, 1, 8])[None, :, None]
_X = np.array([c[0] for c in _CENTERS])[:, None, None] + np.rint(_RADII * np.cos(_ANGLES)).astype(int)
_Y = np.array([c[1] for c in _CENTERS])[:, None, None] + np.rint(_RADII * np.sin(_ANGLES)).astype(int)


class Gauge(NamedTuple):
    xy: Tuple[int, int]
    offset: int
    white: int
    gold: int

    @property
    def ready(self):
        # 满能还会有顶部黑色刻线。环中有黄缺口时，即便只剩 2% 也要等。
        return self.white >= 139 and self.gold == 0


def gauge(img):
    """只检查同心的能量环，忍术图标的颜色和亮度不参与判满。"""
    if img is None or img.shape[0] < 453 or img.shape[1] < 156:
        return None
    pixels = img[_Y, _X].reshape(-1, 144, 3)
    hsv = cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV).reshape(len(_CENTERS), 5, 144, 3)
    border = (hsv[:, ::4, :, 2] < 125).sum(axis=2).min(axis=1)
    h, s, v = np.moveaxis(hsv[:, 1:4], -1, 0)
    white = ((s <= 72) & (v >= 210)).sum(axis=1) >= 2
    gold = ((h >= 9) & (h <= 38) & (s >= 110) & (v >= 165)).sum(axis=1) >= 2
    for i, (_, _, _, offset) in enumerate(_CENTERS):
        if border[i] >= 88 and (white[i] | gold[i]).sum() >= 65:
            return Gauge((74, 376) if offset else (76, 330), offset,
                         int(white[i].sum()), int(gold[i].sum()))
    return None


def play_ultimate(ca, img, state, taps, now, elapsed, label):
    """拟态只判满能和出手反馈，角色操作与悬赏共用。调用方已确认本帧有 Boss。"""
    button = ninja.observe_role(img, state, taps, label)
    role = state.get("role", "通用")
    meter = gauge(img)
    xy = meter.xy if meter and meter.ready else None
    if meter is None:
        xy = ca.mimic_top_ult_ready_xy(img)
    offset = meter.offset if meter else state.get("offset", 0)
    if not state.get("meter_logged"):
        info = f"白环{meter.white}/144，黄缺口{meter.gold}/144" if meter else "中部能量环未定位"
        logger.info("[%s] %s %s，%s", label, role, info, "大招就绪" if xy else "等待满能")
        state["meter_logged"] = True

    # 灰色背景不代表已经开大。能量环重新蓄力则结束旧连招，不能让前一轮计时挡住新满能。
    # 追击特效会把消退中的白环重新照满。只有重新出现充能缺口才解锁下一轮。
    if "ult_opened_ts" in state and meter and meter.gold >= 3:
        ninja.reset_cast(state)

    drained = bool(meter and not meter.ready and meter.white >= 65 and not meter.gold)
    ninja.observe_cast(ca, img, state, offset, now, label, drained=drained, button=button)
    orb = (xy, offset, False) if xy else None
    used = ninja.play_ultimate(ca, img, label, now, elapsed, state, taps, True, orb, button, verify=True)
    until = state["ult_opened_ts"] + 12.5 if "ult_opened_ts" in state else 0.
    return used, until, bool(state.get("purple"))
