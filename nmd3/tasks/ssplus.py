"""SS+ bounty controls at 1280×720. Solo training and team HUDs differ by 41 px."""

from __future__ import annotations

from functools import lru_cache
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from nmd3.tasks.ssplus_opening import opening_move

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


def is_ssplus(label: str) -> bool:
    return bool(label) and "SS+" in label and "S/SS+" not in label and ("悬赏" in label or "召令" in label)


def boss_bar(img: np.ndarray) -> bool:
    """Both black rails must surround the same bright health strip."""
    v = img[62:85, 450:790].max(axis=2)
    bright = v[8:15].min(axis=0)
    edges = np.maximum(v[:4].mean(axis=0), v[-4:].mean(axis=0))
    columns = (bright >= 112) & (edges < 80) & (bright > edges + 85)
    return bool(np.count_nonzero(columns) >= 200)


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
    path = Path(__file__).resolve().parents[2] / "assets" / "templates" / f"ssplus_{name}.png"
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) if path.exists() else None


def _icon_at(img, name, x, y):
    icon = _template(name)
    if icon is None:
        return False
    patch = cv2.cvtColor(img[y-38:y+38, x-38:x+38], cv2.COLOR_BGR2GRAY)
    return cv2.matchTemplate(patch, icon, cv2.TM_CCOEFF_NORMED).max() >= .84


def weili_offset(img, ms):
    """剑心的鲤鱼和双焰的火焰都能通过火色检测，按图案区分。"""
    if "weili_offset" not in ms:
        for dy in _OFFSETS:
            if _icon_at(img, "weili", 80, 338 + dy):
                ms["weili_offset"] = dy
                break
    return ms.get("weili_offset")


def weili_active(img, offset):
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


def switch_button(img):
    """The button shows the destination. A shield means 血驭 is already active."""
    patch = cv2.cvtColor(img[580:658, 480:562], cv2.COLOR_BGR2GRAY)
    for name in ("attack", "defend"):
        icon = _template(name)
        if icon is not None and cv2.matchTemplate(patch, icon, cv2.TM_CCOEFF_NORMED).max() >= .86:
            return name
    return None


def charges(img, offset):
    # Four white/purple wisps disappear from the top down during 天雷遣将魂.
    count = 0
    for x, y in ((173, 326), (175, 357), (159, 388), (126, 408)):
        patch = img[y+offset-13:y+offset+13, x-13:x+13]
        if cv2.countNonZero(cv2.inRange(patch, (210, 170, 210), (255, 255, 255))) >= 150:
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


def combat_tick(ca: CombatAdapter, img, label, now, elapsed, ms, taps, last_weapon):
    """One HUD frame, one action. A new relay gets a completely new state."""
    def press(xy, reason):
        ca.nav.adb.tap(*xy, jitter=2, delay_after=.02)
        logger.info("[%s] %s (%d,%d) t=%.2fs", label, reason, *xy, elapsed)

    def cast_link():
        if ms.get("reserve_second_link") and ms.get("link_used"):
            return False
        if now - taps.get("link", -100) < 1.0 or not link_ready(img):
            return False
        press(_LINK, "冰羽连携·霜戈绽放")
        taps["link"] = now
        return True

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
    # 接力满能图标会闪白。首帧就保存识别结果，仍等两帧血条再开大。
    if (bar or "ult_opened_ts" in ms) and not ms.get("purple"):
        weili_offset(img, ms)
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

    opened = ms.get("ult_opened_ts")
    age = now - opened if opened is not None else 0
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
        for key in ("ult_opened_ts", "sub_stage", "ult_ring_confirmed", "burst_3rd_logged",
                    "sub_orb_cooldown_seen", "finisher_3rd_seen", "retries", "last_charge",
                    "charges_spent", "quiet_frames"):
            ms.pop(key, None)
        opened = None

    if ms.get("return_to_guard"):
        button = switch_button(img)
        if button == "attack":
            if not ms.get("guard_confirmed"):
                logger.info("[%s] 紫原已确认雷御防御状态 t=%.2fs", label, elapsed)
                ms["guard_confirmed"] = True
                ms["attack_confirmed"] = False
                ms["switch_tries"] = 0
            # Stay in 雷御 until a new full cast button actually appears.
            if boss and ready_orb(img):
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
            return last_weapon

    if opened is None and not ms.get("return_to_guard"):
        # SS+ is a sustained team fight. Save even a full meter for the
        # first confirmed bar. Only the opening hazard handler can move before it.
        if not boss:
            return last_weapon
        button = switch_button(img)
        if button == "attack":
            ms["purple"] = True
            if now - taps.get("switch", -100) >= 1.1 and ms.get("switch_tries", 0) < 3:
                press((520, 619), "紫原切换血驭")
                taps["switch"] = now
                ms["switch_tries"] = ms.get("switch_tries", 0) + 1
            return last_weapon
        if button == "defend" and not ms.get("attack_confirmed"):
            ms["purple"] = ms["attack_confirmed"] = True
            logger.info("[%s] 紫原已确认血驭攻击状态", label)
        if ms.get("purple") and not ms.get("attack_confirmed"):
            return last_weapon
        if ms.get("purple"):
            weapon_slots(img, ms)
            if cast_link():
                return last_weapon
        orb = ready_orb(img)
        if orb:
            xy, offset, fire = orb
            if ms.get("purple"):
                kind = "紫原"
            elif "weili_offset" in ms:
                kind = "卫鲤"
            else:
                kind = "双焰" if fire else "忍术"
            press(xy, f"{kind}血条已出现且满能，开大")
            ms.update(ult_opened_ts=now, offset=offset, kind=kind)
            return last_weapon
    if opened is not None and "weili_offset" in ms and ms["kind"] != "紫原":
        ms.update(kind="卫鲤", offset=ms["weili_offset"])
    if opened is not None and ms["kind"] == "卫鲤":
        if cast_flying_sword(ca, img, ms["offset"], now, taps, label, elapsed):
            return last_weapon
    elif opened is not None and ms["kind"] == "双焰" and not ms.get("burst_3rd_logged"):
        offset = ms["offset"]
        active = next((dy for dy in _OFFSETS if _ring(img, 80, 338 + dy)[1] >= 70), None)
        if active is not None:
            ms["ult_ring_confirmed"] = True
            offset = ms["offset"] = active
        elif not ms.get("ult_ring_confirmed") and age >= 1.1:
            # Retry only a still-visible, charged fire icon, never the old coordinate.
            orb = ready_orb(img)
            if boss and orb and orb[2] and now - taps.get("retry", -100) >= 1 and ms.get("retries", 0) < 2:
                press(orb[0], "双焰满能键仍在，重试开大")
                taps["retry"] = ms["ult_opened_ts"] = now
                ms["retries"] = ms.get("retries", 0) + 1
                return last_weapon
        view = img[offset:]
        gold = ca.is_3rd_ult_finisher_ready(view)
        stage = ms.get("sub_stage", 0)
        if ms.get("ult_ring_confirmed") and ca._advance_daily_11(
            view, ms, now, elapsed, label, None, gold, boss, offset
        ):
            press((76, 330 + offset), "双焰11 血条已出现，三式神凤破，四式自动衔接")
            ms["burst_3rd_logged"] = True
        if ms.get("burst_3rd_logged") or ms.get("sub_stage", 0) != stage:
            return last_weapon
    elif opened is not None and ms["kind"] == "紫原" and age < 18:
        if boss and cast_link():
            return last_weapon
        if age >= 1.6 and not ms.get("charges_spent"):
            offset = ms["offset"]
            left = charges(img, offset)
            visible = _ring(img, 80, 338 + offset)[1] >= 64
            if visible and not left and ms.get("last_charge") == 1:
                ms["charges_spent"] = True
                logger.info("[%s] 紫原最后一个追击标记消失，等待终结技。", label)
            if visible and left and now - taps.get("strike", -100) >= 1.15:
                press((80, 338 + offset), f"紫原追击（剩余标记 {left}）")
                taps["strike"] = now
                ms["last_charge"] = left
                return last_weapon

    # Never spend skills or dodge during the coin runway. Do not let the
    # generic MVP routine probe a stale ultimate or flip on a periodic tick.
    if not boss:
        return last_weapon
    if cast_link():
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
    if (opened is None or age > 14) and now - taps.get("jump", -100) >= .85 and ca.has_danger_ahead(img):
        press(ca.JUMP_XY, "Boss 战避障")
        taps["jump"] = now
    return last_weapon
