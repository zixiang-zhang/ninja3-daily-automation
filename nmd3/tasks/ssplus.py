"""SS+ bounty controls at 1280×720. Solo training and team HUDs differ by 41 px."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import cv2
import numpy as np

from nmd3.tasks.ninja_combat import (
    _LEFT_WEAPONS as _LEFT_WEAPONS, _LINK, _WEAPONS as _WEAPONS, _template,
    cast_link, cooldown_digits, link_ready, observe_role, play_ultimate, ready_orb, weapon_ready, weapon_slots,
)
from nmd3.tasks.ssplus_opening import opening_move

if TYPE_CHECKING:
    from nmd3.tasks.base import CombatAdapter

logger = logging.getLogger("nmd3.task")


def is_ssplus(label: str) -> bool:
    return bool(label) and "SS+" in label and "S/SS+" not in label and ("悬赏" in label or "召令" in label)


def boss_bar(img: np.ndarray) -> bool:
    """Both black rails must surround the same bright health strip."""
    v = img[62:85, 450:790].max(axis=2)
    bright = v[8:15].min(axis=0)
    edges = np.maximum(v[:4].mean(axis=0), v[-4:].mean(axis=0))
    columns = (bright >= 112) & (edges < 80) & (bright > edges + 85)
    return bool(np.count_nonzero(columns) >= 200)


def card_label(label, img, px, py):
    """Resolve a mixed scroll by its selected card, without OCR on the join path."""
    if "S/SS+" not in label:
        return label
    icon = _template("grade")
    patch = img[max(0, py-142):py-40, max(0, px-337):px-165]
    if icon is None or patch.shape[0] < icon.shape[0] or patch.shape[1] < icon.shape[1]:
        return label
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    ss = cv2.matchTemplate(gray, icon, cv2.TM_CCOEFF_NORMED).max() >= .78
    return label.replace("S/SS+", "SS+" if ss else "S")


def combat_tick(ca: CombatAdapter, img, label, now, elapsed, ms, taps, last_weapon):
    """One HUD frame, one action. A new relay gets a completely new state."""
    def press(xy, reason):
        ca.nav.adb.tap(*xy, jitter=2, delay_after=.02)
        logger.info("[%s] %s (%d,%d) t=%.2fs", label, reason, *xy, elapsed)

    if "link" in taps and not ms.get("link_used") and now - taps["link"] >= .3:
        if not link_ready(img) and (cooldown_digits(img, _LINK) or now - taps["link"] >= 2.5):
            ms["link_used"] = True

    # 残心的红月贯穿战斗，通用红色 WARNING 检测会持续误报。
    # 这里只认独立的血条上下边框和填充，不用背景颜色否决真实血条。
    bar = boss_bar(img)
    ms["bar_frames"] = ms.get("bar_frames", 0) + 1 if bar else 0
    move = opening_move(ca, img, ms, now, bar)
    collecting = now < ms.get("coins_until", -1)
    if collecting:
        ms["bar_frames"] = 0
    if move is not None:
        move.perform(ca.nav.adb)
        logger.info("[%s] %s t=%.2fs", label, move.reason, elapsed)
        return last_weapon
    if collecting:
        return last_weapon
    # 先记录角色再等第二帧血条，避免接力后的图标闪白。
    button = observe_role(img, ms, taps, label) if bar or "ult_opened_ts" in ms else None
    boss = ms["bar_frames"] >= 2
    if boss and not ms.get("boss_seen"):
        logger.info("[%s] 确认 Boss 血条 t=%.2fs", label, elapsed)
        ms["boss_seen"] = True
    pending = ms.setdefault("pending_weapons", {})
    for name, xy in list(pending.items()):
        if now - taps[name] > 5:
            del pending[name]
        elif cooldown_digits(img, xy):
            logger.info("[%s] %s已进入冷却 t=%.2fs", label, name, elapsed)
            del pending[name]

    orb = ready_orb(img) if boss and "ult_opened_ts" not in ms else None
    if play_ultimate(ca, img, label, now, elapsed, ms, taps, boss, orb, button):
        return last_weapon
    if not boss:
        return last_weapon
    if cast_link(img, ms, taps, now, press):
        return last_weapon
    # 520 is the stance toggle, never a weapon. A refreshed main can have
    # two charges. Retry only if its full halo is still visible next time.
    main, secondary = weapon_slots(img, ms)
    weapons = (("副武器", secondary), ("主武器", main))
    for name, xy in sorted(weapons, key=lambda item: taps.get(item[0], -100)):
        if now - taps.get(name, -100) >= 1.2 and weapon_ready(img, xy):
            press(xy, name)
            taps[name] = now
            pending[name] = xy
            return now
    if ("ult_opened_ts" not in ms or now - ms["ult_opened_ts"] > 14) and now - taps.get("jump", -100) >= .85 and ca.has_danger_ahead(img):
        press(ca.JUMP_XY, "Boss 战避障")
        taps["jump"] = now
    return last_weapon
