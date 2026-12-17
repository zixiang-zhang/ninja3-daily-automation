"""Base task abstraction and real Auto-Combat engine (Ultimate, Weapons, Link, Beast, Cards, Jump/Flip, Relay)."""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np

from nmd3.core.navigator import GameNavigator

logger = logging.getLogger("nmd3.task")


@dataclass
class TaskResult:
    name: str
    status: str = "ok"  # "ok", "skipped", "partial", "error"
    summary: str = ""
    details: List[str] = field(default_factory=list)
    duration_sec: float = 0.0
    needs_rice_ball_retry: bool = False  # True when stopped partway due to 饭团不足 so runner retries after other tasks!


def read_zones_safe(vision, img: np.ndarray, rois: Sequence[Tuple[int, int, int, int]]) -> str:
    """Read text across tight UI ROIs without full-screen OCR (compatible with both VisionEngine & test mocks)."""
    if hasattr(vision, "read_text_zones"):
        return vision.read_text_zones(img, rois)
    return " ".join(vision.read_text_concat(img, roi=r) for r in rois)


class CombatAdapter:
    """Real Ninja Must Die 3 Combat Engine verified on 1280x720 live Arena & Bounty HUD.

    Exact measured HUD coordinates (1280x720):
      - 忍术大招 (Ultimate):        (76, 330)   [top-left (55, 58) during dragon dash]
      - 忍术分段子球 (Sub-Orbs):    (185, 250) / (205, 405)  [e.g. 绯斩小椒 白虎/朱雀]
      - 下翻 / 下滑 (Flip/Slide):   (190, 622)
      - 主武器技能 (Primary):       (380, 622)  [8-octant glowing white/gold ring when ready]
      - 充能/主动技 (Charge/Active):(520, 622)  [orange charge ring when ready]
      - 流派/通灵珠 (Active/Beast): (636, 622)
      - 通灵宝珠 (Boss Beast):      (745, 622)  [appears in Bounty BOSS fights]
      - 副武器/连携 (Secondary):    (900, 622)
      - 跳跃 (Jump):                (1090, 622)
      - 暂停 (Pause):               (1242, 34)
    """

    # Canonical 1280x720 combat button coordinates (live-verified on Arena + Bounty frames)
    ULTIMATE_TOP_XY = (63, 67)   # Bounty / top-left HUD Ultimate orb (live-verified on Bounty screenshot!)
    ULTIMATE_XY = (76, 330)      # Arena / mid-left HUD Ultimate orb
    ULT_SUB_ORBS = ((185, 250), (205, 405))
    FLIP_XY = (190, 622)
    PRIMARY_WEAPON_XY = (380, 622)
    SECONDARY_WEAPON_XY = (520, 622)
    ACTIVE_SKILL_XY = (636, 622)
    SUMMON_BEAST_XY = (745, 622)
    LINK_SKILL_XY = (900, 622)
    JUMP_XY = (1090, 622)

    # Exact 3-ninja Relay centers calibrated on exp_arena_end_now.png (1280x720)
    RELAY_SLOT_XS = (445, 640, 835)

    # Skill/card row to trigger in priority order during active combat
    SKILL_SLOTS = (
        ("主武器", PRIMARY_WEAPON_XY),
        ("副武器", LINK_SKILL_XY),      # Right-most weapon slot (e.g. 赤芒 at 900, 622)
        ("充能/主动技", SECONDARY_WEAPON_XY),
        ("通灵宝珠", SUMMON_BEAST_XY),
        ("流派/秘卷", ACTIVE_SKILL_XY),
    )

    LOBBY_PAGES = ("home", "bounty", "arena", "duel", "mode_3v3", "assembly", "clan", "clan_prep", "clan_boss", "rank", "workshop", "chat")

    # Precomputed 8-octant outer-ring masks (35 <= r <= 48) + inner disc (r <= 28) — 55/55 (100%) accuracy
    # across dark night, snow, bamboo forest, blue sky clouds, orange temple wall, cherry blossoms & monochrome Ult!
    @staticmethod
    def _build_skill_masks():
        yy, xx = np.ogrid[-52:52, -52:52]
        rr = np.sqrt(xx * xx + yy * yy)
        ang = (np.degrees(np.arctan2(yy, xx)) + 360.0) % 360.0
        octs = tuple(
            (rr >= 35.0) & (rr <= 48.0) & (ang >= i * 45.0) & (ang < (i + 1) * 45.0)
            for i in range(8)
        )
        return octs, (rr >= 36.0) & (rr <= 46.0), (rr <= 28.0)

    @staticmethod
    def _build_ult_sectors(half: int = 62, r_lo: float = 44.0, r_hi: float = 58.0):
        uy, ux = np.ogrid[-half:half, -half:half]
        ur = np.sqrt(ux * ux + uy * uy)
        ua = (np.degrees(np.arctan2(uy, ux)) + 360.0) % 360.0
        return tuple(
            (ur >= r_lo) & (ur <= r_hi) & (ua >= i * 30.0) & (ua < (i + 1) * 30.0)
            for i in range(12)
        )

    _OCT_MASKS, _RING_ALL, _INNER_DISC = _build_skill_masks.__func__()
    _ULT_SECTORS = _build_ult_sectors.__func__(62, 44.0, 58.0)
    _ULT_TOP_SECTORS = _build_ult_sectors.__func__(62, 45.0, 59.0)

    def __init__(self, nav: GameNavigator):
        self.nav = nav

    @classmethod
    def is_skill_slot_ready(cls, img: np.ndarray, cx: int, cy: int) -> bool:
        """Detect a true 360-degree ready halo on the outer ring (35 <= r <= 48) around a skill button.
        Calibrated 55/55 (100%) across 11 live frames (green bamboo, blue clouds, orange wall, cherry blossoms,
        monochrome Ult, Arena & Bounty): rejects cooldown digits AND bright colorful map backgrounds cleanly!
        """
        h, w = img.shape[:2]
        if cy - 52 < 0 or cy + 52 > h or cx - 52 < 0 or cx + 52 > w:
            return False
        patch = cv2.cvtColor(img[cy - 52 : cy + 52, cx - 52 : cx + 52], cv2.COLOR_BGR2HSV)
        w_mask = (patch[:, :, 2] >= 220) & (patch[:, :, 1] <= 65)
        o_mask = (patch[:, :, 0] <= 24) & (patch[:, :, 1] >= 150) & (patch[:, :, 2] >= 220)
        g_mask = w_mask | o_mask

        w_oct = sum(1 for m in cls._OCT_MASKS if int(np.count_nonzero(m & w_mask)) >= 18)
        o_oct = sum(1 for m in cls._OCT_MASKS if int(np.count_nonzero(m & o_mask)) >= 18)
        g_oct = sum(1 for m in cls._OCT_MASKS if int(np.count_nonzero(m & g_mask)) >= 18)

        in_dark = int(np.count_nonzero(cls._INNER_DISC & (patch[:, :, 2] <= 125)))
        out_v = float(patch[:, :, 2][cls._RING_ALL].mean())
        in_v = float(patch[:, :, 2][cls._INNER_DISC].mean())

        if w_oct >= 5 and (in_dark >= 50 or abs(out_v - in_v) >= 20.0):
            return True
        if g_oct >= 6 and w_oct >= 3 and (in_dark >= 50 or abs(out_v - in_v) >= 20.0):
            return True
        if o_oct >= 6 and in_dark >= 300 and (out_v - in_v) >= 25.0:
            return True
        return False

    @staticmethod
    def _has_white_ready_ring(img: np.ndarray, cx: int, cy: int, radius: int = 44) -> bool:
        """Backward-compatible wrapper pointing to 8-octant calibrated skill readiness detector."""
        return CombatAdapter.is_skill_slot_ready(img, cx, cy)

    @staticmethod
    def has_boss_hp_bar(img: np.ndarray) -> bool:
        """Detect exposed top-center BOSS HP bar (x=440..830, y=60..86) in <0.4ms.
        Filters out teal/cyan/blue map skies (H in [78..126]) and verifies vertical contrast against
        the sky strip immediately below (y=102..128) so vivid Bounty skies NEVER false-trigger on frame 0!
        """
        bar = img[60:86, 440:830]
        if bar.size == 0:
            return False
        hsv = cv2.cvtColor(bar, cv2.COLOR_BGR2HSV)
        # Valid Boss HP bar hues: Red/Orange/Yellow (0..42), Lime/Green (43..76), Purple/Magenta/Red (127..179).
        # Explicitly exclude teal/cyan/blue skies (77..126) which falsely triggered on Bounty opening runway!
        hue_ok = (hsv[:, :, 0] <= 76) | (hsv[:, :, 0] >= 127)
        bar_px = int(np.count_nonzero(hue_ok & (hsv[:, :, 1] >= 140) & (hsv[:, :, 2] >= 145)))
        if bar_px < 550:
            return False
        # Reject uniform warm/green sky covering BOTH the HP bar band AND the open sky right below it (y=102..128)
        below = img[102:128, 440:830]
        if below.size > 0:
            bhsv = cv2.cvtColor(below, cv2.COLOR_BGR2HSV)
            bhue_ok = (bhsv[:, :, 0] <= 76) | (bhsv[:, :, 0] >= 127)
            below_px = int(np.count_nonzero(bhue_ok & (bhsv[:, :, 1] >= 140) & (bhsv[:, :, 2] >= 145)))
            if below_px > 0 and bar_px < int(below_px * 1.45):
                # Allow if crisp dark HP casing outline exists directly above or below the bar (y=54..61 or y=84..91)
                edge_top = cv2.cvtColor(img[54:61, 440:830], cv2.COLOR_BGR2GRAY)
                edge_bot = cv2.cvtColor(img[84:91, 440:830], cv2.COLOR_BGR2GRAY)
                dark_edge = int(np.count_nonzero(edge_top <= 65)) + int(np.count_nonzero(edge_bot <= 65))
                if dark_edge < 600:
                    return False
        return True

    @classmethod
    def is_dragon_ride(cls, img: np.ndarray) -> bool:
        """Detect Opening Sprint / Summoned Dragon invincible flight phase in <0.3ms.
        During dragon ride in Arena, the fire orb sits at top-left (55, 58) while bottom Flip/Jump buttons
        AND the Bounty top-right team damage scoreboard are absent!
        """
        patch = img[6:110, 3:107]
        if patch.size == 0:
            return False
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        d_fire = int(np.count_nonzero((hsv[:, :, 0] <= 35) & (hsv[:, :, 1] >= 120) & (hsv[:, :, 2] >= 180)))
        if d_fire < 900:
            return False
        # Confirm bottom-left Flip button dark circle is NOT present (dragon ride hides bottom buttons)
        flip = img[577:667, 145:235]
        fhsv = cv2.cvtColor(flip, cv2.COLOR_BGR2HSV)
        fw = int(np.count_nonzero((fhsv[:, :, 2] >= 215) & (fhsv[:, :, 1] <= 45)))
        fd = int(np.count_nonzero(fhsv[:, :, 2] <= 90))
        if fw >= 750 and fd >= 3500:
            return False
        # Also confirm bottom-right Jump button is NOT present
        jump = img[577:667, 1045:1135]
        jhsv = cv2.cvtColor(jump, cv2.COLOR_BGR2HSV)
        jw = int(np.count_nonzero((jhsv[:, :, 2] >= 215) & (jhsv[:, :, 1] <= 45)))
        jd = int(np.count_nonzero(jhsv[:, :, 2] <= 90))
        return not (jw >= 650 and jd >= 3500)

    @classmethod
    def _has_top_left_ult_orb(cls, img: np.ndarray) -> bool:
        """True if this combat HUD renders the circular Ultimate orb at top-left (63, 67) (standard Bounty HUD!)."""
        h, w = img.shape[:2]
        if h < 140 or w < 140:
            return False
        sub = cv2.cvtColor(img[5:129, 1:125], cv2.COLOR_BGR2HSV)
        # Top-left Ult orb has a bold black circular casing (~4000+ dark ring/border px) + vivid inner skill icon
        vivid = int(np.count_nonzero((sub[:, :, 1] >= 110) & (sub[:, :, 2] >= 120)))
        dark_ring = int(np.count_nonzero(sub[:, :, 2] <= 55))
        return vivid >= 1200 and dark_ring >= 1800

    @classmethod
    def _check_ult_ring_at(
        cls,
        img: np.ndarray,
        cx: int,
        cy: int,
        sectors: Tuple[np.ndarray, ...],
        allow_full_gold: bool = False,
    ) -> bool:
        """Check 100%-ready outer ring around an Ultimate orb center (cx, cy)."""
        h, w = img.shape[:2]
        half = 62
        if cy - half < 0 or cy + half > h or cx - half < 0 or cx + half > w:
            return False
        up = cv2.cvtColor(img[cy - half : cy + half, cx - half : cx + half], cv2.COLOR_BGR2HSV)
        w_mask = (up[:, :, 2] >= 220) & (up[:, :, 1] <= 55)
        y_mask = (up[:, :, 0] >= 15) & (up[:, :, 0] <= 40) & (up[:, :, 1] >= 130) & (up[:, :, 2] >= 200)
        w_sec = sum(1 for m in sectors if int(np.count_nonzero(m & w_mask)) >= 12)
        y_sec = sum(1 for m in sectors if int(np.count_nonzero(m & y_mask)) >= 12)
        if w_sec >= 8 and y_sec <= 3:
            return True
        # In Bounty, some skins/elements keep a full 360-degree (12/12) glowing gold/white ring when 100% charged
        # (whereas 85% charged in live screenshot only hits <=10/12 yellow sectors!)
        if allow_full_gold and (w_sec + y_sec) >= 12 and (w_sec >= 6 or y_sec >= 12):
            return True
        return False

    @classmethod
    def detect_ultimate_ready_xy(cls, img: np.ndarray, is_bounty: bool = False) -> Tuple[int, int] | None:
        """Return exact (cx, cy) of a 100%-ready Ultimate orb, supporting BOTH:
        - Top-left Bounty HUD orb at (63, 67)
        - Mid-left Arena HUD orb at (76, 330)
        """
        if is_bounty:
            if cls._check_ult_ring_at(img, cls.ULTIMATE_TOP_XY[0], cls.ULTIMATE_TOP_XY[1], cls._ULT_TOP_SECTORS, allow_full_gold=True):
                return cls.ULTIMATE_TOP_XY
            if cls._check_ult_ring_at(img, cls.ULTIMATE_XY[0], cls.ULTIMATE_XY[1], cls._ULT_SECTORS, allow_full_gold=True):
                return cls.ULTIMATE_XY
            return None
        if cls._check_ult_ring_at(img, cls.ULTIMATE_XY[0], cls.ULTIMATE_XY[1], cls._ULT_SECTORS, allow_full_gold=False):
            return cls.ULTIMATE_XY
        if cls._check_ult_ring_at(img, cls.ULTIMATE_TOP_XY[0], cls.ULTIMATE_TOP_XY[1], cls._ULT_TOP_SECTORS, allow_full_gold=False):
            return cls.ULTIMATE_TOP_XY
        return None

    @classmethod
    def is_ultimate_ready(cls, img: np.ndarray) -> bool:
        """Detect TRUE 100% charged Ultimate orb at (76, 330) OR top-left (63, 67)."""
        return cls.detect_ultimate_ready_xy(img, is_bounty=False) is not None

    @classmethod
    def _is_ultimate_bright(cls, img: np.ndarray) -> bool:
        """Backward-compatible alias pointing to calibrated 100% Ultimate ring detector."""
        return cls.is_ultimate_ready(img)

    @classmethod
    def detect_ult_sub_orbs(cls, img: np.ndarray) -> List[Tuple[int, int]]:
        """Detect glowing multi-stage Ultimate sub-buttons beside (76, 330) — e.g. 绯斩小椒 白虎(185,250)/朱雀(205,405)."""
        hits: List[Tuple[int, int]] = []
        for cx, cy in cls.ULT_SUB_ORBS:
            sub = img[cy - 40 : cy + 40, cx - 40 : cx + 40]
            if sub.size == 0:
                continue
            hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
            fire_px = int(np.count_nonzero((hsv[:, :, 0] <= 32) & (hsv[:, :, 1] >= 140) & (hsv[:, :, 2] >= 190)))
            if fire_px >= 1600:
                hits.append((cx, cy))
        return hits

    @staticmethod
    def has_danger_ahead(img: np.ndarray) -> bool:
        """Fast <0.3ms front-corridor hazard detector (x=620..1040, y=170..560) for red fireballs, shuriken walls,
        laser warnings, and red spiders. Calibrated on live frames: safe bamboo/cherry/coins = 0 px vs
        shuriken wall = 1259 px, boss fireball barrage = 1536 px (>= 450 threshold).
        """
        roi = img[170:560, 620:1040]
        if roi.size == 0:
            return False
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        red_hz = int(
            np.count_nonzero(
                ((hsv[:, :, 0] <= 8) | (hsv[:, :, 0] >= 172)) & (hsv[:, :, 1] >= 170) & (hsv[:, :, 2] >= 140)
            )
        )
        return red_hz >= 450

    @staticmethod
    def is_player_hp_low(img: np.ndarray) -> bool:
        """Fast <0.5ms scan for low-HP red/orange floating player HP bar above the ninja (x=340..680, y=150..500)."""
        roi = img[150:500, 340:680]
        if roi.size == 0:
            return False
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        # Healthy HP bar is green/yellow-green (H=25..75); low HP (<35%) turns bright red/orange-red
        red_mask = (
            ((hsv[:, :, 0] <= 12) | (hsv[:, :, 0] >= 170))
            & (hsv[:, :, 1] >= 170)
            & (hsv[:, :, 2] >= 180)
        ).astype(np.uint8)
        num, _, stats, _ = cv2.connectedComponentsWithStats(red_mask, connectivity=8)
        for i in range(1, num):
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            area = int(stats[i, cv2.CC_STAT_AREA])
            # Thin horizontal bar segment (width 10..42, height 3..9, filled rectangle)
            if 10 <= bw <= 42 and 3 <= bh <= 9 and area >= int(bw * bh * 0.65):
                return True
        return False

    @classmethod
    def _has_bottom_run_controls(cls, img: np.ndarray) -> bool:
        """Detect bottom-left Flip (190,622) + bottom-right Jump (1090,622) circular HUD controls.
        Works reliably even when ALL weapons are on cooldown and Ultimate is 0% charged!
        """
        flip = cv2.cvtColor(img[577:667, 145:235], cv2.COLOR_BGR2HSV)
        jump = cv2.cvtColor(img[577:667, 1045:1135], cv2.COLOR_BGR2HSV)
        fw = int(np.count_nonzero((flip[:, :, 2] >= 215) & (flip[:, :, 1] <= 45)))
        jw = int(np.count_nonzero((jump[:, :, 2] >= 215) & (jump[:, :, 1] <= 45)))
        fd = int(np.count_nonzero(flip[:, :, 2] <= 90))
        jd = int(np.count_nonzero(jump[:, :, 2] <= 90))
        # Normal bright HUD: both have crisp white icons (>=650px) inside dark translucent discs (>=3500px)
        if fw >= 650 and jw >= 650 and fd >= 3500 and jd >= 3500:
            return True
        # Darkened Ult overlay (e.g. arena_exp_10_run_90s): both discs are very dark (>=5500px) with Ult ring visible
        if fd >= 5500 and jd >= 5500 and cls.is_ultimate_ready(img):
            return True
        return False

    @classmethod
    def _looks_like_active_combat_hud(cls, img: np.ndarray) -> bool:
        """Fast <1ms visual check that live run/battle HUD (normal OR dragon ride) is on screen."""
        if cls.is_dragon_ride(img) or cls.has_boss_hp_bar(img) or cls.is_ultimate_ready(img):
            return True
        if cls._has_bottom_run_controls(img):
            return True
        for _, (sx, sy) in cls.SKILL_SLOTS:
            if cls.is_skill_slot_ready(img, sx, sy):
                return True
        return False

    def _perform_dragon_ride_tick(self, tick: int, label: str) -> None:
        """During invincible Dragon Ride (骑龙开场冲刺/通灵兽): sweep vertically UP and DOWN to smash
        maximum obstacles/barrages and collect coins to rapidly build Ult energy & score!
        """
        if tick % 2 == 0:
            # Press & hold left/center screen ~420ms -> dragon climbs UP into upper shuriken/coin columns
            self.nav.adb.swipe(320, 360, 320, 360, duration_ms=420, delay_after=0.05)
        else:
            # Release ~380ms -> dragon swoops DOWN into lower obstacles/spiders/coin rows
            self.nav.sleep(0.38)

    def _perform_auto_combat_tick(
        self,
        img: np.ndarray,
        tick: int,
        label: str,
        boss_exposed: bool,
        hud_elapsed: float,
        ult_burst_until: float,
        last_slot_tap: Dict[str, float],
        is_arena: bool = False,
        priority_ult: bool = False,
        ult_ready_since: float = 0.0,
        last_any_weapon_ts: float = 0.0,
    ) -> Tuple[float, float, float]:
        """Execute 1 low-latency combat cycle tailored for Bounty (Boss burst) OR Arena (survival/weekly farming):
        - Bounty (`is_arena=False`):
          1. STRICTLY hold flat (ZERO jump, ZERO flip!) on the opening 2-row Ninbi runway until Boss HP bar
             appears (or >=18s fallback) so the ninja eats ALL opening coins and enters Boss with 100% Ultimate!
          2. The instant Boss appears, IMMEDIATELY fire Ultimate at the real orb position (top-left (63,67) OR
             mid-left (76,330)) + proactive Boss-entry Ult probe every ~0.9s + all ready weapons for maximum MVP DPS!
        - Arena (`is_arena=True`):
          1. Smart Ult timing & skill conservation + pure fixed-frequency Jump rhythm.
        Returns updated `(ult_burst_until, ult_ready_since, last_any_weapon_ts)`.
        """
        now = time.time()

        # 0. Bounty opening coin runway BEFORE Boss HP bar appears:
        #    NEVER jump or flip! Running flat collects BOTH opening rows of Ninbi so Ultimate energy hits 100%!
        if not is_arena and not (boss_exposed or hud_elapsed >= 18.0):
            return ult_burst_until, ult_ready_since, last_any_weapon_ts

        # 1. Pre-scan ready skill slots & front-corridor danger (used by Arena skill conservation!)
        ready_slots: List[Tuple[str, Tuple[int, int]]] = [
            (name, xy)
            for name, xy in self.SKILL_SLOTS
            if self.is_skill_slot_ready(img, xy[0], xy[1]) and (now - last_slot_tap.get(name, 0.0)) >= 1.5
        ]
        low_hp = self.is_player_hp_low(img) if is_arena else False
        danger_ahead = self.has_danger_ahead(img) if is_arena else False

        # 2. Ultimate readiness & smart conservation/firing trigger (supports BOTH top-left (63,67) & mid-left (76,330)!)
        ult_xy = self.detect_ultimate_ready_xy(img, is_bounty=(not is_arena))
        ult_ready = ult_xy is not None
        active_ult_xy = ult_xy or (
            self.ULTIMATE_TOP_XY if (not is_arena and self._has_top_left_ult_orb(img)) else self.ULTIMATE_XY
        )
        if ult_ready:
            if ult_ready_since == 0.0:
                ult_ready_since = now
            should_fire_ult = True
            ult_reason = "Boss已露血条，" if boss_exposed else ""
            if is_arena and now >= ult_burst_until:
                held_sec = now - ult_ready_since
                since_weapon = now - last_any_weapon_ts
                if low_hp:
                    ult_reason = "低血量紧急保命，"
                elif priority_ult and since_weapon >= 4.5:
                    ult_reason = "周常忍术优先，"
                elif boss_exposed and since_weapon >= 5.0:
                    ult_reason = "遭遇Boss接力开大，"
                elif danger_ahead and not ready_slots and since_weapon >= 4.5:
                    ult_reason = "前方密集弹幕且无武器保命，"
                elif held_sec >= 25.0 and not ready_slots and since_weapon >= 5.0:
                    ult_reason = "满能防溢出清屏，"
                else:
                    should_fire_ult = False

            if should_fire_ult:
                if now >= ult_burst_until:
                    logger.info(
                        "[%s] %s忍术大招就绪(%d,%d)，立即开大并进入分段忍术连点！",
                        label,
                        ult_reason,
                        active_ult_xy[0],
                        active_ult_xy[1],
                    )
                    ult_burst_until = now + 8.5
                self.nav.adb.tap(active_ult_xy[0], active_ult_xy[1], jitter=4, delay_after=0.05)
                sub_hits = self.detect_ult_sub_orbs(img)
                if sub_hits:
                    sx_u, sy_u = sub_hits[tick % len(sub_hits)]
                    self.nav.adb.tap(sx_u, sy_u, jitter=5, delay_after=0.04)
                else:
                    self.nav.adb.tap(active_ult_xy[0], active_ult_xy[1], jitter=4, delay_after=0.04)
                last_slot_tap["__ult_probe__"] = now
        else:
            ult_ready_since = 0.0
            if now < ult_burst_until:
                # Active multi-stage Ult window: tap glowing sub-orbs (白虎/朱雀) or active Ult orb!
                sub_hits = self.detect_ult_sub_orbs(img)
                if sub_hits:
                    sx_u, sy_u = sub_hits[tick % len(sub_hits)]
                    self.nav.adb.tap(sx_u, sy_u, jitter=5, delay_after=0.05)
                else:
                    self.nav.adb.tap(active_ult_xy[0], active_ult_xy[1], jitter=4, delay_after=0.05)
            elif not is_arena and (boss_exposed or hud_elapsed >= 18.0):
                # Foolproof Bounty Boss DPS safeguard: even if a character/element uses a non-white full-Ult ring
                # (e.g. gold/blue/purple/red glow), probe-tap the real Ult orb every 0.9s once Boss is exposed!
                # Tapping a non-full Ult orb is a safe no-op; tapping a full orb fires Ult IMMEDIATELY for MVP!
                if (now - last_slot_tap.get("__ult_probe__", 0.0)) >= 0.9:
                    if last_slot_tap.get("__ult_probe__", 0.0) == 0.0:
                        logger.info(
                            "[%s] Boss战已触发，立即尝试释放忍术大招(%d,%d)抢伤害/MVP！",
                            label,
                            active_ult_xy[0],
                            active_ult_xy[1],
                        )
                    self.nav.adb.tap(active_ult_xy[0], active_ult_xy[1], jitter=4, delay_after=0.04)
                    last_slot_tap["__ult_probe__"] = now

        # 3. Weapon / Beast / Charge Skill firing:
        #    - Arena: STRICTLY conserve skills to survive farther! NEVER dump weapons during active Ult;
        #      fire AT MOST 1 skill at a time with spaced pacing.
        #    - Bounty: burst all ready weapons immediately once Boss HP bar is exposed.
        in_ult_window = now < ult_burst_until
        if is_arena:
            if not in_ult_window and ready_slots:
                since_weapon = now - last_any_weapon_ts
                since_ult_end = (now - ult_burst_until) if ult_burst_until > 0 else 999.0
                fire_reason = ""
                if low_hp and since_weapon >= 3.5:
                    fire_reason = "低血保命接力"
                elif since_ult_end >= 2.0:
                    if danger_ahead and since_weapon >= 4.5:
                        fire_reason = "前方密集弹幕清障"
                    elif boss_exposed and since_weapon >= 5.5:
                        fire_reason = "Boss战单技接力"
                    elif since_weapon >= 12.0 and (len(ready_slots) >= 2 or ult_ready):
                        fire_reason = "留保命位清怪攒能"
                if fire_reason:
                    name, (sx, sy) = ready_slots[0]
                    logger.info("[%s] [%s] 释放「%s」(保留其余技能保命)！", label, fire_reason, name)
                    self.nav.adb.tap(sx, sy, jitter=4, delay_after=0.04)
                    ts = time.time()
                    last_slot_tap[name] = ts
                    last_any_weapon_ts = ts
        else:
            for name, (sx, sy) in ready_slots:
                logger.info("[%s] 检测到「%s」冷却就绪，立即释放！", label, name)
                self.nav.adb.tap(sx, sy, jitter=4, delay_after=0.04)
                ts = time.time()
                last_slot_tap[name] = ts
                last_any_weapon_ts = ts

        # 4. Movement rhythm:
        #    - Arena: pure fixed-frequency Jump (alternating double-jump / single-jump, ZERO blind downward pit-flips!)
        #    - Bounty: gentle dodge once Boss is active (avoid excessive jumps while Ult/weapons are hitting Boss)
        if is_arena:
            if tick % 2 == 0:
                self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=6, delay_after=0.13)
                self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=6, delay_after=0.04)
            else:
                self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=6, delay_after=0.04)
        else:
            if tick % 6 == 5:
                self.nav.adb.tap(self.FLIP_XY[0], self.FLIP_XY[1], jitter=6, delay_after=0.04)
            elif tick % 3 == 0:
                self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=6, delay_after=0.04)

        return ult_burst_until, ult_ready_since, last_any_weapon_ts

    # Tight settlement/relay OCR strips (1280x720) — avoids full-screen OCR during combat & settlement!
    SETTLE_TOP_ROI = (240, 20, 1040, 195)
    SETTLE_BOT_ROI = (120, 560, 1265, 718)
    SETTLE_MID_ROI = (260, 220, 1020, 560)

    def _clear_settlement_screens(self, label: str, first_img: np.ndarray, save_settlement: bool = True) -> bool:
        """Exit ALL layers of post-combat screens (恭喜获得 / 本局获得宝箱 / 经典模式得分 / 失败不消耗饭团)."""
        logger.info("[%s] 检测到结算画面，正在退出结算...", label)
        if save_settlement:
            self.nav.save_shot(first_img, f"settle_{label}")
        saved_exp = self.nav._expected_pages
        self.nav.clear_expected_pages()
        try:
            for _ in range(14):
                self.nav.sleep(0.95)
                s_img = self.nav.adb.screencap()
                s_txt = read_zones_safe(self.nav.vision, s_img, (self.SETTLE_TOP_ROI, self.SETTLE_BOT_ROI))
                cur_page = self.nav.detect_page(s_img)

                if cur_page in self.LOBBY_PAGES:
                    if not any(k in s_txt for k in ("恭喜获得", "点击空白处", "点击屏幕继续", "点击任意", "本局获得宝箱", "分享和收藏")):
                        return True

                if "载入中" in s_txt:
                    self.nav.sleep(0.7)
                    continue

                # Coarse-to-fine: only scan centered body if top+bot didn't already identify the overlay!
                if not any(
                    k in s_txt
                    for k in ("选择忍者接力", "本局获得宝箱", "分享和收藏", "恭喜获得", "点击空白处", "点击屏幕继续", "点击任意")
                ):
                    s_txt = f"{s_txt} {self.nav.vision.read_text_concat(s_img, roi=self.SETTLE_MID_ROI)}"

                # Relay modal that popped right at settlement -> tap 跳过 (NEVER pay jade!)
                if "选择忍者接力" in s_txt:
                    self.nav.tap(640, 695, wait=1.2, check_drift=False)
                    continue

                # Arena post-run chest popup ('本局获得宝箱' -> '确定' at 640, 595)
                if "本局获得宝箱" in s_txt:
                    if not self.nav.tap_text(["确定", "确认"], roi=(460, 530, 820, 650), wait=1.2, img=s_img, check_drift=False):
                        self.nav.tap(640, 595, wait=1.2, check_drift=False)
                    continue

                # Final settlement screen ('分享和收藏'):
                # - Bounty / team settlement has centered yellow '确定' at (648, 678)!
                # - Arena score screen ('最高分' / '经典模式' / '疾风模式' / '距离') has right '确定' at (1065, 658)!
                # Search the FULL bottom bar (420..1255) first so BOTH Bounty & Arena exit immediately on attempt 1!
                if "分享和收藏" in s_txt or ("最高分" in s_txt and ("距离" in s_txt or "忍币" in s_txt)):
                    if self.nav.tap_text(["确定", "确认"], roi=(420, 580, 1255, 718), wait=1.3, img=s_img, check_drift=False):
                        continue
                    is_arena_score = any(k in s_txt for k in ("最高分", "经典模式", "疾风模式", "距离"))
                    if is_arena_score:
                        self.nav.tap(1065, 658, wait=1.3, check_drift=False)
                    else:
                        m_btn = self.nav.vision.match_template(s_img, "btn_confirm_yellow", roi=(460, 620, 840, 718), threshold=0.75)
                        if m_btn:
                            self.nav.tap(m_btn[0], m_btn[1], wait=1.3, check_drift=False)
                        else:
                            self.nav.tap(648, 678, wait=1.3, check_drift=False)
                    continue

                # Failure screen ('失败不消耗饭团 / 返回 / 再来一次' -> STRICTLY tap LEFT '返回', NEVER '再来一次'!)
                if "失败不消耗饭团" in s_txt or "再来一次" in s_txt:
                    if not self.nav.tap_text(["返回", "离开", "退出"], roi=(300, 420, 680, 600), wait=1.3, img=s_img, check_drift=False):
                        self.nav.tap(520, 505, wait=1.3, check_drift=False)
                    continue

                # Bounty / 3V3 drop overlay ('恭喜获得 / 点击空白处关闭')
                if any(k in s_txt for k in ("恭喜获得", "点击空白处", "点击屏幕继续", "点击任意")):
                    self.nav.tap(640, 665, wait=1.2, check_drift=False)
                    continue

                if any(k in s_txt for k in ("购买饭团", "饭团不足", "是否消耗", "消耗勾玉", "补签", "确认购买")):
                    logger.warning("[结算] 检测到购买/消耗确认框，拒绝点确定，改点取消/返回。")
                    self.nav.tap_text(["取消", "返回", "离开"], roi=(160, 460, 900, 718), wait=1.3, img=s_img, check_drift=False)
                    break
                if self.nav.tap_text(["返回大厅", "返回", "确定", "离开", "退出", "继续"], roi=(160, 460, 1240, 718), wait=1.3, img=s_img, check_drift=False):
                    continue

                if any(k in s_txt for k in ("伤害排行", "胜利", "失败", "每日悬赏", "召令悬赏", "悬赏成功", "悬赏失败", "分享和收藏")):
                    self.nav.tap(640, 675, wait=1.2, check_drift=False)
                    continue
                break
            return True
        finally:
            if saved_exp is not None:
                self.nav.set_expected_pages(saved_exp)

    def run_until_settled(
        self,
        mode: str = "auto",
        max_seconds: int = 120,
        allow_auto_skill: bool = True,
        allow_free_relay: bool = False,
        allow_paid_relay: bool = False,
        relay_slot: int = 1,
        label: str = "战斗",
        save_settlement: bool = True,
        is_arena: bool = False,
        priority_ult: bool = False,
    ) -> bool:
        """Run active auto-combat (or idle) until settlement/result screen appears, then exit cleanly.
        When max_seconds <= 0 (e.g. Arena endless runner), NEVER timeout or pause-forfeit mid-run —
        keeps running until the character naturally dies and reaches Relay/Settlement (or Stop is pressed)!
        """
        effective_mode = mode if mode in ("auto", "idle") else "auto"
        limit_desc = "不限时(直至角色阵亡正常结算)" if max_seconds <= 0 else f"{max_seconds}s"
        logger.info("[%s] 已进入战斗 (模式=%s, 竞技场=%s, 时长=%s)...", label, effective_mode, is_arena, limit_desc)
        start = time.time()
        tick = 0
        dragon_tick = 0
        hud_first_seen_ts: float = 0.0
        ult_burst_until: float = 0.0
        ult_ready_since: float = 0.0
        last_any_weapon_ts: float = 0.0
        last_ocr_ts: float = 0.0
        last_slot_tap: Dict[str, float] = {}
        ocr_interval = 1.1 if is_arena else 1.6

        while max_seconds <= 0 or (time.time() - start < max_seconds):
            self.nav.check_control()
            img = self.nav.adb.screencap_fast()
            now = time.time()

            # Only detect Dragon Ride in Arena (Bounty permanently displays a flaming Ult orb at top-left (63,67)!)
            dragon_active = self.is_dragon_ride(img) if is_arena else False
            hud_active = dragon_active or self._looks_like_active_combat_hud(img)
            boss_exposed = False if dragon_active else self.has_boss_hp_bar(img)
            if hud_active and hud_first_seen_ts == 0.0:
                hud_first_seen_ts = now

            # Fast-path combat loop: check tight settlement/relay ROIs every 1.1s (Arena) / 1.6s (Bounty),
            # or immediately whenever HUD disappears (NEVER run full-screen OCR while actively fighting!)
            need_ocr = (not hud_active) or (now - last_ocr_ts >= ocr_interval)
            if need_ocr:
                last_ocr_ts = now
                if hud_active:
                    txt = read_zones_safe(self.nav.vision, img, (self.SETTLE_TOP_ROI, self.SETTLE_BOT_ROI))
                    cur_page = "unknown"
                else:
                    txt = read_zones_safe(
                        self.nav.vision, img, (self.SETTLE_TOP_ROI, self.SETTLE_BOT_ROI, self.SETTLE_MID_ROI)
                    )
                    cur_page = self.nav.detect_page(img)
                if cur_page in self.LOBBY_PAGES:
                    if not any(k in txt for k in ("恭喜获得", "点击空白处", "本局获得宝箱", "分享和收藏")):
                        logger.info("[%s] 已自动回到页面 %s，战斗结束。", label, cur_page)
                        return True

                # 2. Relay screen ('选择忍者接力'): exact measured slot Xs (445, 640, 835)!
                if "选择忍者接力" in txt:
                    slot_idx = max(1, min(3, int(relay_slot))) - 1 if relay_slot > 0 else -1
                    relay_x = self.RELAY_SLOT_XS[slot_idx] if slot_idx >= 0 else 445
                    if relay_slot > 0 and allow_free_relay and "每日首次接力免费" in txt:
                        logger.info("[%s] 检测到「每日首次接力免费」，立即点击位置%d (%d,365) 接力续跑！", label, relay_slot, relay_x)
                        self.nav.tap(relay_x, 365, wait=1.8, check_drift=False)
                    elif relay_slot > 0 and allow_paid_relay:
                        logger.info("[%s] 按用户「允许勾玉接力」配置点击位置%d (%d,365) 接力！", label, relay_slot, relay_x)
                        self.nav.tap(relay_x, 365, wait=1.8, check_drift=False)
                    else:
                        logger.info("[%s] 检测到接力界面，点击「跳过」(0勾玉) 进入结算...", label)
                        self.nav.tap(640, 695, wait=1.3, check_drift=False)
                    ult_burst_until = 0.0
                    ult_ready_since = 0.0
                    continue

                # 3. Settlement / end-of-run detection
                if any(
                    k in txt
                    for k in (
                        "点击屏幕继续",
                        "点击任意处继续",
                        "点击任意位置",
                        "点击空白处",
                        "战斗胜利",
                        "挑战成功",
                        "挑战失败",
                        "战斗失败",
                        "失败不消耗饭团",
                        "再来一次",
                        "再次挑战",
                        "本次得分",
                        "本局得分",
                        "本局获得宝箱",
                        "分享和收藏",
                        "伤害排行",
                        "悬赏成功",
                        "悬赏失败",
                        "恭喜获得",
                        "返回大厅",
                    )
                ):
                    return self._clear_settlement_screens(label, img, save_settlement=save_settlement)

                if "载入中" in txt:
                    self.nav.sleep(0.45)
                    continue

            # 4. Active Auto-Combat: Dragon Ride wave sweep OR Smart Ult + Staggered Weapons + Jump rhythm!
            if effective_mode == "auto" and allow_auto_skill and hud_active:
                if dragon_active:
                    if dragon_tick == 0:
                        logger.info("[%s] 检测到骑龙无敌状态，启动上下波浪扫荡吃忍币/清弹幕攒能量！", label)
                    self._perform_dragon_ride_tick(dragon_tick, label)
                    dragon_tick += 1
                    continue

                hud_elapsed = (now - hud_first_seen_ts) if hud_first_seen_ts > 0 else 0.0
                ult_burst_until, ult_ready_since, last_any_weapon_ts = self._perform_auto_combat_tick(
                    img,
                    tick,
                    label,
                    boss_exposed,
                    hud_elapsed,
                    ult_burst_until,
                    last_slot_tap,
                    is_arena=is_arena,
                    priority_ult=priority_ult,
                    ult_ready_since=ult_ready_since,
                    last_any_weapon_ts=last_any_weapon_ts,
                )
                tick += 1
                self.nav.sleep(0.12 if now < ult_burst_until else (0.18 if is_arena else 0.25))
            else:
                self.nav.sleep(0.40 if effective_mode == "auto" else 2.0)

        logger.warning("[%s] 战斗等待超时 (%ds)，尝试安全退出...", label, max_seconds)
        # Tap pause icon top-right (with Android BACK fallback if needed), then ONLY proceed on positively-read
        # pause/exit wording. Blind-tapping on an unrecognised screen can confirm a purchase dialog.
        pause_kws = ("关卡选择", "主界面", "退出", "放弃", "离开", "暂停", "回到游戏", "继续游戏", "重新开始")
        self.nav.tap(1242, 34, wait=1.0, check_drift=False)
        img = self.nav.adb.screencap()
        pause_txt = self.nav.vision.read_text_concat(img, roi=(40, 40, 1220, 660))
        if not any(k in pause_txt for k in pause_kws):
            # Fallback: Android BACK cleanly opens the in-game pause menu during gameplay
            self.nav.adb.keyevent(4)
            self.nav.sleep(1.0)
            img = self.nav.adb.screencap()
            pause_txt = self.nav.vision.read_text_concat(img, roi=(40, 40, 1220, 660))
        if not any(k in pause_txt for k in pause_kws):
            logger.warning("[%s] 超时后未识别到暂停菜单(%s)，不盲点退出。", label, pause_txt[:40])
            return False
        if not self.nav.tap_text(
            ["主界面", "关卡选择", "退出", "放弃", "离开", "结束"],
            roi=(40, 40, 1220, 660),
            wait=1.4,
            img=img,
            check_drift=False,
        ):
            return False
        img = self.nav.adb.screencap()
        confirm_txt = self.nav.vision.read_text_concat(img, roi=(260, 180, 1020, 640))
        if any(k in confirm_txt for k in ("购买", "消耗勾玉", "饭团不足", "补签", "龙玉")):
            logger.warning("[%s] 退出确认框疑似购买弹窗(%s)，拒绝确认。", label, confirm_txt[:40])
            return False
        if any(k in confirm_txt for k in ("退出", "放弃", "离开", "返回", "是否", "确定")):
            self.nav.tap_text(["确定", "确认"], roi=(520, 440, 1020, 640), wait=2.0, img=img, check_drift=False)
        # Clear any post-quit settlement/chest screen cleanly so the next module never starts stuck!
        after_quit = self.nav.adb.screencap()
        after_q_txt = read_zones_safe(self.nav.vision, after_quit, (self.SETTLE_TOP_ROI, self.SETTLE_BOT_ROI))
        if any(k in after_q_txt for k in ("分享和收藏", "本局获得宝箱", "恭喜获得", "确定", "返回")):
            self._clear_settlement_screens(label, after_quit, save_settlement=False)
        return False


class BaseTask(ABC):
    task_id: str = "base"
    display_name: str = "基础任务"
    # False for tasks that spend currency: after an unexpected error the
    # whole task is NOT replayed from scratch (it may already have spent).
    idempotent: bool = True
    # Shared Home-entry hub identifier ("assembly" / "duel" / "chat" / "") for seamless consecutive handoff
    hub_key: str = ""

    def __init__(self, nav: GameNavigator, cfg: Dict[str, Any]):
        self.nav = nav
        self.cfg = cfg
        self.combat = CombatAdapter(nav)
        # Set True automatically by DailyRunner when the next enabled task shares the same hub_key!
        self.stay_in_hub: bool = False

    def required_squad_slot(self) -> int:
        """Return >0 if this task needs a Home-screen squad preset switch before entering its hub."""
        return 0

    @abstractmethod
    def is_enabled(self) -> bool:
        ...

    @abstractmethod
    def run(self) -> TaskResult:
        ...

    def execute(self, force: bool = False) -> TaskResult:
        if not force and not self.is_enabled():
            return TaskResult(name=self.display_name, status="skipped", summary="配置已关闭")
        from nmd3.core.navigator import KickedOfflineError, PageDriftError, StopRequested

        t0 = time.time()
        max_drift_retries = max(0, min(5, int(self.cfg.get("safety", {}).get("max_drift_retries", 5))))
        max_error_retries = max(0, min(2, int(self.cfg.get("safety", {}).get("max_error_retries", 2))))
        if not self.idempotent:
            max_error_retries = 0
        drift_count = 0
        drift_same_page_streak = 0
        drift_last_actual = ""
        error_count = 0
        logger.info("========== 开始执行模块: %s ==========", self.display_name)

        while True:
            self.nav.clear_expected_pages()
            try:
                res = self.run()
                # Strict post-module Home exit gate: unless intentionally staying inside a shared hub
                # (assembly / duel / chat) after a non-error result, verify we actually returned to Home!
                # Prevents a stuck module (e.g. Battle Pass / Rank / Modal) from falsely reporting [OK]
                # and causing cascaded '无法返回主界面' errors in subsequent modules.
                need_home_gate = res.status != "skipped" and (not self.stay_in_hub or res.status == "error")
                if need_home_gate and hasattr(self.nav, "is_home") and getattr(self.nav, "adb", None) is not None:
                    self.nav.clear_expected_pages()
                    chk_img = None
                    if (
                        getattr(self.nav, "_last_img", None) is not None
                        and (time.time() - float(getattr(self.nav, "_last_capture_ts", 0.0))) < 0.8
                    ):
                        chk_img = self.nav._last_img
                    elif hasattr(self.nav, "capture"):
                        chk_img = self.nav.capture(handle_interrupts=False, check_drift=False)
                    already_home = bool(self.nav.is_home(chk_img)) if chk_img is not None else bool(self.nav.is_home())
                    if already_home:
                        setattr(self.nav, "_last_task_ended_home", True)
                    else:
                        logger.warning("[模块收尾核验] 模块「%s」结束后尚未回到主界面，执行强制归位...", self.display_name)
                        home_ok = bool(self.nav.return_home(max_steps=10))
                        setattr(self.nav, "_last_task_ended_home", home_ok)
                        if not home_ok:
                            logger.error("[模块收尾失败] 模块「%s」未能退出回主界面，标记未完整收尾！", self.display_name)
                            if res.status == "ok":
                                res.status = "partial"
                            if not any(k in res.summary for k in ("未能返回主界面", "未能退出", "无法返回主界面")):
                                res.details.append("收尾未能返回主界面")
                                res.summary = f"{res.summary}；收尾未能返回主界面" if res.summary else "收尾未能返回主界面"
                else:
                    setattr(self.nav, "_last_task_ended_home", True)
                res.duration_sec = round(time.time() - t0, 1)
                notes = []
                if drift_count > 0:
                    notes.append(f"经{drift_count}次偏离纠偏")
                if error_count > 0:
                    notes.append(f"经{error_count}次异常自愈")
                if notes:
                    res.summary = f"({'、'.join(notes)}后完成) {res.summary}"
                badge = "✓ 完成" if res.status == "ok" else ("△ 部分完成" if res.status == "partial" else "✕ 结束")
                logger.info(
                    "========== %s模块: %s [%s] (%ss) - %s ==========",
                    badge,
                    self.display_name,
                    res.status,
                    res.duration_sec,
                    res.summary,
                )
                return res
            except PageDriftError as drift:
                self.nav.clear_expected_pages()
                drift_count += 1
                # Deterministic misclassification (same wrong page every retry, e.g.
                # clan hall read as "summon") will never heal by re-entering: break
                # after 3 identical drifts instead of burning all 5 retries.
                if drift.actual == drift_last_actual:
                    drift_same_page_streak += 1
                else:
                    drift_last_actual = drift.actual
                    drift_same_page_streak = 1
                if drift_same_page_streak >= 3:
                    logger.error(
                        "[页面纠偏熔断] 模块「%s」连续 %d 次偏离到同一页面 %s，判定为确定性误判/入口失效，提前跳出本模块。",
                        self.display_name, drift_same_page_streak, drift.actual,
                    )
                    home_ok = False
                    try:
                        home_ok = bool(self.nav.return_home(max_steps=14))
                    except Exception:
                        pass
                    setattr(self.nav, "_last_task_ended_home", home_ok)
                    return TaskResult(
                        name=self.display_name,
                        status="error",
                        summary=f"连续偏离到同一页面 {drift.actual}（已熔断跳出）: {drift}",
                        duration_sec=round(time.time() - t0, 1),
                    )
                if drift_count <= max_drift_retries:
                    logger.warning(
                        "[页面纠偏 %d/%d] %s -> 正在自动退回主界面并重新进入「%s」断点续做...",
                        drift_count,
                        max_drift_retries,
                        drift,
                        self.display_name,
                    )
                    self.nav.return_home(max_steps=14)
                    continue
                logger.error("[页面纠偏失败] 模块「%s」连续偏离 %d 次，跳出本模块并退回主界面继续后续任务。", self.display_name, max_drift_retries)
                home_ok = False
                try:
                    home_ok = bool(self.nav.return_home(max_steps=14))
                except Exception:
                    pass
                setattr(self.nav, "_last_task_ended_home", home_ok)
                return TaskResult(
                    name=self.display_name,
                    status="error",
                    summary=f"连续页面偏离未能恢复(已安全跳出): {drift}",
                    duration_sec=round(time.time() - t0, 1),
                )
            except (StopRequested, KickedOfflineError):
                self.nav.clear_expected_pages()
                raise
            except Exception as e:
                self.nav.clear_expected_pages()
                error_count += 1
                logger.exception("模块 %s 发生意外异常 (%d/%d): %s", self.display_name, error_count, max_error_retries, e)
                try:
                    err_img = self.nav.adb.screencap()
                    self.nav.save_shot(err_img, f"err_{self.task_id}", subfolder="errors")
                except Exception:
                    pass
                # Self-heal: reconnect/re-foreground if needed, escape any stuck screen back to Home, and retry!
                home_ok = False
                try:
                    if self.nav.adb is not None:
                        self.nav.adb.ensure_connected()
                        if self.nav.safety.get("crash_auto_restart", True) and not self.nav.adb.is_game_foreground():
                            logger.warning("[异常自愈] 检测到游戏不在前台，尝试拉起游戏后恢复...")
                            self.nav.adb.launch_game()
                            self.nav.sleep(4.0)
                    home_ok = bool(self.nav.return_home(max_steps=14))
                except (StopRequested, KickedOfflineError):
                    raise
                except Exception:
                    pass
                setattr(self.nav, "_last_task_ended_home", home_ok)
                if error_count <= max_error_retries:
                    logger.warning(
                        "[异常自愈 %d/%d] 已退回主界面，正在重新开始「%s」...",
                        error_count,
                        max_error_retries,
                        self.display_name,
                    )
                    continue
                return TaskResult(
                    name=self.display_name,
                    status="error",
                    summary=f"发生意外异常已安全跳出({error_count}次重试均失败): {e}",
                    duration_sec=round(time.time() - t0, 1),
                )
