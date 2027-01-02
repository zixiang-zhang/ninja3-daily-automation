"""标准战斗 HUD 上的忍者识别和共用连招。各玩法独立判断血条、跑道和可开大的时机。"""

from __future__ import annotations

from functools import lru_cache
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from nmd3.tasks.base import CombatAdapter

logger = logging.getLogger("nmd3.task")

# Sample an entire circle at each radius. Highlights on different radii are
# not a full ring (common on the orange runway and during the birth flash).
_ANGLES = np.arange(96) * np.pi / 48
_RADII = np.arange(41, 65)[:, None]
_DX = np.rint(_RADII * np.cos(_ANGLES)).astype(int)
_DY = np.rint(_RADII * np.sin(_ANGLES)).astype(int)
_OFFSETS = (0, 41)
_LINK = (636, 620)
_WEAPONS = ((380, 622), (900, 622))
_LEFT_WEAPONS = ((80, 624), (80, 506))


def _ring(img, x, y):
    h, s, v = cv2.split(cv2.cvtColor(img[y + _DY[8:], x + _DX[8:]], cv2.COLOR_BGR2HSV))
    white = (s < 60) & (v > 210)
    gold = (h > 12) & (h < 40) & (s > 120) & (v > 190)
    return int((white | gold).sum(axis=1).max()), int(white.sum(axis=1).max())


def ready_orb(img):
    """Only the enlarged cast button is actionable. The top-left meter can look full early."""
    for offset in _OFFSETS:
        for x, y in ((74, 333 + offset), (80, 338 + offset)):
            total, _ = _ring(img, x, y)
            if total < 84:
                continue
            h, s, v = cv2.split(cv2.cvtColor(img[y-30:y+30, x-30:x+30], cv2.COLOR_BGR2HSV))
            if np.count_nonzero(v < 145) < 120:
                continue
            fire = np.count_nonzero((h < 38) & (s > 130) & (v > 180)) > 1350
            return (x, y), offset, bool(fire)
    return None


@lru_cache(maxsize=None)
def _template(name):
    prefix = "ninja" if name in ("double_flame", "crane") else "ssplus"
    path = Path(__file__).resolve().parents[2] / "assets" / "templates" / f"{prefix}_{name}.png"
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) if path.exists() else None


def _icon_at(img, name, x, y):
    icon = _template(name)
    if icon is None:
        return False
    patch = cv2.cvtColor(img[y-38:y+38, x-38:x+38], cv2.COLOR_BGR2GRAY)
    return cv2.matchTemplate(patch, icon, cv2.TM_CCOEFF_NORMED).max() >= .84


def active_ring(img, offset):
    return _ring(img, 80, 338 + offset)[1] >= 60


def cast_flying_sword(ca, img, offset, now, taps, label, elapsed):
    """Only the middle fan of swords. The same icon stays visible while dimmed."""
    x, y = 218, 350 + offset
    if now - taps.get("flying_sword", -100) < 1.1:
        return False
    if not _icon_at(img, "flying_sword", x, y):
        return False
    center = img[y-26:y+26, x-26:x+26]
    if np.count_nonzero(center.min(axis=2) > 200) < 450:
        return False
    ca.nav.adb.tap(x, y, jitter=2, delay_after=.02)
    taps["flying_sword"] = now
    logger.info("[%s] 卫鲤飞剑式 (%d,%d) t=%.2fs", label, x, y, elapsed)
    return True


def switch_button(img):
    """The button shows the destination. A shield means 血驭 is already active."""
    patch = cv2.cvtColor(img[580:658, 480:562], cv2.COLOR_BGR2GRAY)
    for name in ("attack", "defend"):
        icon = _template(name)
        if icon is not None and cv2.matchTemplate(patch, icon, cv2.TM_CCOEFF_NORMED).max() >= .86:
            return name
    return None


def charges(img, offset):
    # 出生动画从上往下亮，消耗也从上往下消失。只有从底端连续排列才是有效余量，
    # 例如只亮上面两颗是动画，不能把首次追击当成第三式。
    count = 0
    gap = False
    for x, y in ((126, 408), (159, 388), (175, 357), (173, 326)):
        patch = img[y+offset-13:y+offset+13, x-13:x+13]
        if cv2.countNonZero(cv2.inRange(patch, (210, 170, 210), (255, 255, 255))) < 150:
            gap = True
        elif gap:
            return 0
        else:
            count += 1
    return count


def link_ready(img):
    """冰羽兮兰·霜戈绽放. The same slot shows cooldown digits between uses."""
    icon = _template("link")
    if icon is None:
        return False
    patch = cv2.cvtColor(img[584:656, 600:672], cv2.COLOR_BGR2GRAY)
    return cv2.matchTemplate(patch, icon, cv2.TM_CCOEFF_NORMED).max() >= .85


def cooldown_digits(img, xy):
    """Two or three aligned white digits confirm weapon cooldown, even against a white sky."""
    x, y = xy
    patch = img[y-29:y+29, x-31:x+31]
    mask = cv2.inRange(patch, (200, 200, 200), (255, 255, 255))
    stats = cv2.connectedComponentsWithStats(mask)[2][1:]
    return sum(1 for _, top, w, h, area in stats
               if 9 <= w <= 22 and 24 <= h <= 30 and 110 <= area <= 380
               and abs(top + h / 2 - 29) <= 6) >= 2


def weapon_ready(img, xy):
    # The weapon halo is larger than the normal skill radius of 35–48.
    x, y = xy
    patch = img[y-34:y+34, x-34:x+34]
    if np.count_nonzero(patch.max(axis=2) < 145) < 300:
        return False
    circle = img[y + _DY[:15], x + _DX[:15]]
    white = (circle.min(axis=2) > 175) & (circle.max(axis=2) > 210)
    # A light backdrop fills the outer arc even on a cooldown number.
    # Require the dark outline just inside the ring as well.
    contrast = white[8:].any(axis=0) & ~white[:4].any(axis=0)
    return bool(white[8:].sum(axis=1).max() >= 51 and contrast.sum() >= 42
                and not cooldown_digits(img, xy))


def weapon_slots(img, ms):
    # The team replay stacks both weapons under the ult. Require the pair
    # before selecting it, never infer positions from the ult height alone.
    if "weapons" not in ms:
        for layout in (_LEFT_WEAPONS, _WEAPONS):
            if all(weapon_ready(img, xy) for xy in layout):
                ms["weapons"] = layout
                break
    return ms.get("weapons", _WEAPONS)


def observe_role(img, ms, taps, label):
    """只认自己的技能按钮。攻击键显示的是目标形态，不能把它当副武器。"""
    stance = switch_button(img)
    role = "紫原" if stance else None
    dy = None
    if not role:
        for offset in _OFFSETS:
            if _icon_at(img, "weili", 80, 338 + offset) or _icon_at(img, "flying_sword", 218, 350 + offset):
                role, dy = "卫鲤", offset
                break
    if not role:
        patch = cv2.cvtColor(img[293:421, 38:121], cv2.COLOR_BGR2GRAY)
        for key, name in (("double_flame", "双焰"), ("crane", "伊鹤")):
            icon = _template(key)
            if icon is None:
                continue
            scores = cv2.matchTemplate(patch, icon, cv2.TM_CCOEFF_NORMED)
            _, score, _, (_, y) = cv2.minMaxLoc(scores)
            if score >= .84:
                role = name
                dy = 41 if y + 293 + icon.shape[0] // 2 >= 355 else 0
                break
    if role and role != ms.get("role"):
        if ms.get("role"):
            # 手动接力不一定经过脚本的接力页，清除上一位的连招。
            reset_cast(ms)
            for key in ("purple", "attack_confirmed", "switch_tries", "return_to_guard", "guard_confirmed",
                        "guard_tries", "weili_offset", "weapons", "link_used", "pending_weapons", "offset"):
                ms.pop(key, None)
            taps.clear()
        ms["role"] = role
        ms.pop("meter_status", None)
        ms.pop("mixed_xy", None)
        logger.info("[%s] 技能图标确认当前出场角色 %s", label, role)
    if role == "紫原":
        ms["purple"] = True
    elif role == "卫鲤":
        ms["weili_offset"] = dy
    if dy is not None:
        ms["offset"] = dy
    return stance


def observe_cast(ca, img, state, offset, now, label, *, drained, button):
    """确认分段按钮或耗能反馈。只有眼前的控件能证明应接哪套连招。"""
    role = state.get("role", "通用")
    # 首次看见分段按钮时，起手可能来自手动操作或漏帧。仅接续画面里确实出现的技能。
    if role == "卫鲤":
        offset = state["weili_offset"]
        phase = _icon_at(img, "flying_sword", 218, 350 + offset)
    elif role == "紫原":
        phase = (button != "attack" and (state.get("attack_confirmed") or "ult_opened_ts" in state)) and (
            _ring(img, 80, 338 + offset)[1] >= 64 and charges(img, offset) > 0
        )
    elif role in ("通用", "双焰"):
        fork = next((dy for dy in (offset, 41 - offset) if ca.is_fire_fork_sub_orb1_ready(img[dy:])), None)
        phase = fork is not None
        if phase:
            offset = fork
            role = state["role"] = "双焰"
    else:
        phase = False
    if phase:
        state["offset"] = offset
    if phase and "ult_opened_ts" not in state:
        state.update(ult_opened_ts=now, offset=offset, kind=role, cast_confirmed=True, adopted=True)
        logger.info("[%s] %s 已出现分段键，未记录本次起手，接续当前忍术", label, role)
    if "ult_opened_ts" in state:
        if drained:
            state["cast_drained"] = True
        if not state.get("cast_confirmed") and (phase or state.get("cast_drained")):
            state["cast_confirmed"] = True
            logger.info("[%s] %s 已观察到忍术分段键或能量环消退", label, role)


def reset_cast(ms):
    for key in ("ult_opened_ts", "sub_stage", "ult_ring_confirmed", "burst_3rd_logged",
                "sub_orb_cooldown_seen", "finisher_3rd_seen", "retries", "last_charge",
                "charges_spent", "quiet_frames", "sub_2nd_consumed", "last_sub_tap_ts",
                "kind", "adopted", "cast_confirmed", "cast_drained", "ult_first_attempt_ts"):
        ms.pop(key, None)


def cast_link(img, ms, taps, now, press):
    if ms.get("reserve_second_link") and ms.get("link_used"):
        return False
    if now - taps.get("link", -100) < 1.0 or not link_ready(img):
        return False
    press(_LINK, "冰羽连携·霜戈绽放")
    taps["link"] = now
    return True


def play_ultimate(ca: CombatAdapter, img, label, now, elapsed, ms, taps, boss, orb, button, *, verify=False):
    """执行同一套角色连招。orb 是本玩法核验的满能键，boss 是当前帧的出手许可。"""
    def press(xy, reason):
        ca.nav.adb.tap(*xy, jitter=2, delay_after=.02)
        logger.info("[%s] %s (%d,%d) t=%.2fs", label, reason, *xy, elapsed)

    if boss and not verify and "ult_opened_ts" not in ms and ms.get("role") == "卫鲤":
        observe_cast(ca, img, ms, ms["weili_offset"], now, label, drained=False, button=button)
    opened = ms.get("ult_opened_ts")
    age = now - opened if opened is not None else 0
    if opened is not None and ms.get("role"):
        ms["kind"] = ms["role"]
        ms.setdefault("offset", orb[1] if orb else 0)
    # Four charges disappearing starts the finisher. Wait for its expanded
    # ring to disappear too, then allow two HUD frames to settle.
    if opened is not None and ms["kind"] == "紫原" and age >= 10 and "strike" in taps:
        quiet = all(_ring(img, 80, 338 + dy)[0] < 30 for dy in _OFFSETS)
        ms["quiet_frames"] = ms.get("quiet_frames", 0) + 1 if quiet else 0
        if ms["quiet_frames"] >= 2:
            ms["return_to_guard"] = True
    if opened is not None and (ms.get("return_to_guard") or (
        age > 18 and ready_orb(img) is None and (ms["kind"] != "紫原" or "strike" not in taps)
    )):
        # Rearm only after the expanded orb disappears. Keep the current
        # ninja, weapon layout and switch confirmation until actual relay.
        reset_cast(ms)
        opened = None

    if ms.get("return_to_guard"):
        if button == "attack":
            if not ms.get("guard_confirmed"):
                logger.info("[%s] 紫原已确认雷御防御状态 t=%.2fs", label, elapsed)
                ms["guard_confirmed"] = True
                ms["attack_confirmed"] = False
                ms["switch_tries"] = 0
            # Stay in 雷御 until a new full cast button actually appears.
            if boss and orb:
                ms.pop("return_to_guard")
                ms.pop("guard_confirmed")
                ms.pop("guard_tries", None)
                taps.pop("strike", None)
        elif (button == "defend" and not ms.get("guard_confirmed")
              and not any(weapon_ready(img, xy) for xy in weapon_slots(img, ms))
              and not link_ready(img) and now - taps.get("guard", -100) >= 1.2
              and ms.get("guard_tries", 0) < 3):
            press((520, 619), "紫原终结技结束，切回雷御")
            taps["guard"] = now
            ms["guard_tries"] = ms.get("guard_tries", 0) + 1
            return True

    if opened is None and not ms.get("return_to_guard"):
        if not boss:
            return True
        if button == "attack":
            ms["attack_confirmed"] = False
            ms["purple"] = True
            if now - taps.get("switch", -100) >= 1.1 and ms.get("switch_tries", 0) < 3:
                press((520, 619), "紫原切换血驭")
                taps["switch"] = now
                ms["switch_tries"] = ms.get("switch_tries", 0) + 1
            return True
        if button == "defend" and not ms.get("attack_confirmed"):
            ms["purple"] = ms["attack_confirmed"] = True
            ms["switch_tries"] = 0
            logger.info("[%s] 紫原已确认血驭攻击状态", label)
        if ms.get("purple") and not ms.get("attack_confirmed"):
            return True
        if ms.get("purple") and button != "defend":
            # 形态键被演出遮住时先不点忍术，仍允许已刷新的主武器出手。
            return False
        if ms.get("purple"):
            weapon_slots(img, ms)
            if orb and cast_link(img, ms, taps, now, press):
                return True
        if orb:
            xy, offset, fire = orb
            if ms.get("purple"):
                kind = "紫原"
            elif "weili_offset" in ms:
                kind = "卫鲤"
            else:
                kind = ms.get("role") or ("双焰" if fire else "忍术")
            press(xy, f"{kind}忍术就绪，已发送开大点击")
            ms.update(ult_opened_ts=now, offset=offset, kind=kind)
            return True
    if opened is None:
        return False
    if verify and not ms.get("cast_confirmed"):
        # 只有满能键持续未变才补点，不能被灰色场景或队友特效锁住。
        # 紫原开大到四颗标记完全亮起实录约 3.3～3.8 秒，白环先出现，不能中途重置起手。
        retry_after = 4.2 if ms.get("purple") else 1.2
        if ms.get("retries", 0) >= 2:
            retry_after = max(retry_after, 4.)
        if orb and age >= retry_after:
            press(orb[0], f"{ms['kind']}忍术键仍亮且无起手反馈，补点开大")
            ms["retries"] = ms.get("retries", 0) + 1
            ms["ult_opened_ts"] = now
            return True
        return False

    if "weili_offset" in ms and ms["kind"] != "紫原":
        ms.update(kind="卫鲤", offset=ms["weili_offset"])
    if ms["kind"] == "卫鲤":
        if cast_flying_sword(ca, img, ms["offset"], now, taps, label, elapsed):
            return True
    elif ms["kind"] == "双焰" and not ms.get("burst_3rd_logged"):
        offset = ms["offset"]
        active = next((dy for dy in _OFFSETS if _ring(img, 80, 338 + dy)[1] >= 70), None)
        if active is not None:
            ms["ult_ring_confirmed"] = True
            offset = ms["offset"] = active
        elif not verify and not ms.get("ult_ring_confirmed") and age >= 1.1:
            # Retry only a still-visible, charged fire icon, never the old coordinate.
            orb = ready_orb(img)
            if boss and orb and orb[2] and now - taps.get("retry", -100) >= 1 and ms.get("retries", 0) < 2:
                press(orb[0], "双焰满能键仍在，重试开大")
                taps["retry"] = ms["ult_opened_ts"] = now
                ms["retries"] = ms.get("retries", 0) + 1
                return True
        view = img[offset:]
        gold = ca.is_3rd_ult_finisher_ready(view)
        stage = ms.get("sub_stage", 0)
        if (ms.get("ult_ring_confirmed") or ms.get("cast_confirmed")) and ca._advance_daily_11(
            view, ms, now, elapsed, label, None, gold, boss, offset
        ):
            press((76, 330 + offset), "双焰11 血条已出现，三式神凤破，四式自动衔接")
            ms["burst_3rd_logged"] = True
        if ms.get("burst_3rd_logged") or ms.get("sub_stage", 0) != stage:
            return True
    elif ms["kind"] == "紫原" and age < 18:
        if boss and cast_link(img, ms, taps, now, press):
            return True
        if (age >= 1.6 or ms.get("adopted")) and not ms.get("charges_spent"):
            offset = ms["offset"]
            # 有的 HUD 开大后收起头像，追击环及标记会一起上移。
            visible = _ring(img, 80, 338 + offset)[1] >= 64
            if not visible and _ring(img, 80, 338 + 41 - offset)[1] >= 64:
                offset = ms["offset"] = 41 - offset
                visible = True
            left = charges(img, offset)
            if visible and not left and ms.get("last_charge") == 1:
                ms["charges_spent"] = True
                logger.info("[%s] 紫原最后一个追击标记消失，等待终结技。", label)
            if visible and left and left < ms.get("last_charge", 5) and now - taps.get("strike", -100) >= 1.15:
                press((80, 338 + offset), f"紫原第{5-left}式（剩余标记 {left}）")
                taps["strike"] = now
                ms["last_charge"] = left
                return True

    return False
