"""Base task abstraction and real Auto-Combat engine (Ultimate, Weapons, Link, Beast, Cards, Jump/Flip, Relay)."""

from __future__ import annotations

import logging
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from nmd3.tasks import mimic_combat, ninja_combat, ssplus
from nmd3.core.squad import selected_slot, squad_slot

from nmd3.core.navigator import (GameNavigator, arena_rank_rise_text, arena_rank_rise_layout, handle_arena_rank_rise,
    snow_spectate_scoreboard_layout, dismiss_snow_spectate_board,
    snow_spectate_confirm_text, confirm_snow_spectate_leave)

logger = logging.getLogger("nmd3.task")


@dataclass
class TaskResult:
    name: str
    status: str = "ok"  # "ok", "skipped", "partial", "error"
    summary: str = ""
    details: List[str] = field(default_factory=list)
    duration_sec: float = 0.0
    needs_rice_ball_retry: bool = False  # True when stopped partway due to 饭团不足 so runner retries after other tasks!
    write_checkpoint: bool = True  # Set False for multi-phase/periodic tasks that shouldn't lock out later phases today!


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

    # Canonical 1280x720 combat button coordinates (live-verified on Arena + Bounty + 3V3 frames)
    ULTIMATE_TOP_XY = (63, 67)       # Bounty / 3V3 runner top-left HUD Ultimate orb
    ULTIMATE_3V3_BOSS_XY = (63, 218) # 3V3 Boss fight HUD Ultimate orb (below 3-player damage board!)
    ULTIMATE_XY = (76, 330)          # Arena / mid-left HUD Ultimate orb
    ULTIMATE_MID_LOW_XY = (74, 376)  # Seasonal/Multiplayer Boss HUD Ultimate orb (live-verified on snow_07_battle.png!)
    CHARACTER_SKILL_XY = (60, 212)   # Left-side ninja active skill (e.g. 双椒火球/踢击小技能, live-verified on snow_07_battle.png!)
    ULT_SUB_ORBS = ((185, 250), (205, 405))
    # 双焰小椒：从战斗 HUD 初次出现算开大时间，后两次从实际点击算间隔。
    BOUNTY_OPEN_SEC = 12.0
    DAILY_FIRST_UPPER_SEC = 1.60
    DAILY_SECOND_UPPER_SEC = 2.85
    FLIP_XY = (190, 622)
    PRIMARY_WEAPON_XY = (380, 622)
    MIMIC_BATTLE_TIMEOUT = 750  # 实机倒计时 600 秒，另留加载及结算时间。
    SECONDARY_WEAPON_XY = (520, 622) # Also 3V3 Season Active Skill (522, 619)
    ACTIVE_SKILL_XY = (636, 622)     # Also 3V3 Bought Active Battle Card #1
    SUMMON_BEAST_XY = (745, 622)     # Also 3V3 Bought Active Battle Card #2
    LINK_SKILL_XY = (900, 622)       # Also 3V3 Summon Beast (900, 626)
    JUMP_XY = (1090, 622)

    # Exact 3-ninja Relay centers calibrated on exp_arena_end_now.png (1280x720)
    RELAY_SLOT_XS = (445, 640, 835)

    # Skill/card row to trigger in priority order during active combat
    SKILL_SLOTS = (
        ("主武器", PRIMARY_WEAPON_XY),
        ("副武器", SECONDARY_WEAPON_XY),
        ("角色小技能", CHARACTER_SKILL_XY),
        ("流派/秘卷", ACTIVE_SKILL_XY),
        ("通灵宝珠", SUMMON_BEAST_XY),
        ("连携技", LINK_SKILL_XY),
    )

    LOBBY_PAGES = (
        "home", "bounty", "arena", "duel", "mode_3v3", "assembly",
        "clan", "clan_prep", "abyss_home", "clan_boss", "clan_war", "rank", "workshop",
        "snow_realm", "mimic_training", "weekend_event", "chat",
    )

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
    _ULT_3V3_BOSS_SECTORS = _build_ult_sectors.__func__(62, 38.0, 50.0)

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
        bar_mask = hue_ok & (hsv[:, :, 1] >= 140) & (hsv[:, :, 2] >= 145)
        bar_px = int(np.count_nonzero(bar_mask))
        # A real horizontal Boss HP bar spans >=80px horizontally (typically 370px full);
        # reject compact <=55px square reward icons (e.g. Clan Boss room x20 reward icon at x=635..685)!
        if bar_px < 550 or int(np.any(bar_mask, axis=0).sum()) < 80:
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

    @staticmethod
    def has_boss_warning_banner(img: np.ndarray) -> bool:
        """Detect giant crimson-red Boss 'WARNING!!' banner in <0.3ms.
        Live-calibrated on 2026-12-25 Bounty frames: WARNING!! = 45,887 red px vs normal combat = 0..1,989 px (>=12,000).
        """
        if img is None or img.size == 0 or img.shape[0] < 440 or img.shape[1] < 1030:
            return False
        mid = img[230:430, 260:1020]
        hsv = cv2.cvtColor(mid, cv2.COLOR_BGR2HSV)
        red_px = int(
            np.count_nonzero(
                ((hsv[:, :, 0] <= 8) | (hsv[:, :, 0] >= 172))
                & (hsv[:, :, 1] >= 160)
                & (hsv[:, :, 2] >= 150)
            )
        )
        return red_px >= 12000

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
        if allow_full_gold and (w_sec + y_sec) >= 12 and (w_sec >= 4 or y_sec >= 11):
            return True
        return False

    BLOODSHADOW_LEFT_XY = (95,535)
    BLOODSHADOW_RIGHT_XY = (1200,545)

    @staticmethod
    @lru_cache(maxsize=1)
    def _bloodshadow_move_templates():
        root=Path(__file__).resolve().parents[2]/"assets"/"templates"
        return tuple(tuple(cv2.imread(str(root/f"snow_blood_{side}_{state}.png"),cv2.IMREAD_GRAYSCALE) for state in ("ready","cool","dim")) for side in ("left","right"))

    @classmethod
    def bloodshadow_move_status(cls,img):
        """Real ready/cooldown/dim samples; a visible countdown is not the end of the free phase."""
        if img is None or img.shape[0]<600 or img.shape[1]<1250:return ((False,False),(False,False))
        fallback=cls.bloodshadow_stage_buttons(img)
        out=[]
        for i,((x,y),templates) in enumerate(zip((cls.BLOODSHADOW_LEFT_XY,cls.BLOODSHADOW_RIGHT_XY),cls._bloodshadow_move_templates())):
            if any(t is None for t in templates):out.append((fallback[i],fallback[i]));continue
            patch=img[y-42:y+42,x-42:x+42];gray=cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY)
            scores=[cv2.minMaxLoc(cv2.matchTemplate(gray,t,cv2.TM_CCOEFF_NORMED))[1] for t in templates]
            h,s,v=cv2.split(cv2.cvtColor(img[y-28:y+28,x-28:x+28],cv2.COLOR_BGR2HSV))
            bright=np.count_nonzero(((h<12)|(h>168))&(s>100)&(v>165))
            visible=max(scores)>=.63
            ready=visible and scores[0]>=.70 and scores[1]<scores[0]+.05 and bright>=300 and 70<=v.mean()<=190
            out.append((visible,ready))
        return tuple(out)

    @classmethod
    def bloodshadow_stage_buttons(cls,img):
        """Bloodshadow's two red circular moves appear on the far sides only
        during the six-move free phase. Both discs/casings must be present;
        normal red right active skill alone and WARNING overlay are rejected."""
        if img is None or img.shape[0]<600 or img.shape[1]<1250: return False,False
        yy,xx=np.ogrid[-42:42,-42:42]
        disc=xx*xx+yy*yy<=38**2
        found=[]
        for x,y in (cls.BLOODSHADOW_LEFT_XY,cls.BLOODSHADOW_RIGHT_XY):
            h,s,v=cv2.split(cv2.cvtColor(img[y-42:y+42,x-42:x+42],cv2.COLOR_BGR2HSV))
            red=np.count_nonzero(disc&((h<12)|(h>168))&(s>100)&(v>45))
            dark=np.count_nonzero(disc&(v<80))
            found.append(red>=700 and dark>=1400)
        return tuple(found)

    @classmethod
    def bloodshadow_free_stage(cls,img):
        return all(cls.bloodshadow_stage_buttons(img))

    @staticmethod
    def bloodshadow_cinematic(img):
        # Actual Bloodshadow red slashes cover ~18% of the black-and-white scene;
        # generic monochrome threshold misses it (65% grey vs required 72%).
        h,s,v=cv2.split(cv2.cvtColor(img[160:520,260:920],cv2.COLOR_BGR2HSV))
        gray=float(np.mean(s<=32));red=float(np.mean(((h<12)|(h>168))&(s>100)&(v>100)))
        return gray>=.45 and gray+red>=.77 and red>=.03 and float(v.std())>=18.

    def _bloodshadow_ult_tick(self,img,ms,last_slot_tap,now,ult_burst_until):
        """自由阶段左右各三次，两个可并行点击，实际按钮消失才转终结。
        手动终结只在游戏明确显示滑动提示时执行；自动出剑则等待动画结束。
        Return (handled, burst_until)."""
        (left,left_ready),(right,right_ready)=self.bloodshadow_move_status(img)
        cinematic=self.bloodshadow_cinematic(img) or self.is_ult_monochrome_active(img)
        recent_self_cast=0 <= now-float(ms.get('ult_opened_ts',-100.0)) <= 8.0
        # Hanzo's colored purple arena is NOT monochrome during Bloodshadow's
        # ult. Both independently matched side buttons are stronger evidence
        # than the background; a recent own ult tap also covers cooldown frames.
        verified_pair=left and right and (cinematic or recent_self_cast or
                                          (left_ready and right_ready and all(self.bloodshadow_stage_buttons(img))))
        if verified_pair or (ms.get('bloodshadow_stage')=='free' and (left or right)):
            if not ms.get('bloodshadow_stage'):
                logger.info('[极刃血影] 核验左右轮斩/狂刃按钮，进入自由阶段，各三次可并行释放。')
                ms['bloodshadow_stage']='free'
                ms['bloodshadow_first']=now
                if hasattr(self.nav,'save_shot'): self.nav.save_shot(img,'bloodshadow_free_stage',subfolder='snow_explore')
            ms['bloodshadow_last_pair']=now
            pts=[]
            for ready,xy,key,tag in ((right_ready,self.BLOODSHADOW_RIGHT_XY,'__bloodshadow_right__','狂刃'),(left_ready,self.BLOODSHADOW_LEFT_XY,'__bloodshadow_left__','轮斩')):
                if ready and now-last_slot_tap.get(key,0.)>=.65:
                    pts.append(xy);last_slot_tap[key]=now;logger.info('[极刃血影] %s按钮已就绪，释放。',tag)
            if pts:
                if hasattr(self.nav.adb,'tap_burst'):self.nav.adb.tap_burst(pts,jitter=2,gap_sec=.02)
                else:
                    for x,y in pts:self.nav.adb.tap(x,y,jitter=2,delay_after=.02)
            return True,max(ult_burst_until,now+3.0)
        if not ms.get('bloodshadow_stage'): return False,ult_burst_until
        mono=self.is_ult_monochrome_active(img) or cinematic
        since=now-float(ms.get('bloodshadow_last_pair',now))
        if ms['bloodshadow_stage']=='free' and since<2.8:
            return True,max(ult_burst_until,now+2.0)
        if since>=2.8 and ms['bloodshadow_stage']=='free':
            ms['bloodshadow_stage']='finish'
            logger.info('[极刃血影] 自由阶段按钮已消失，核验终结式。')
            if hasattr(self.nav,'save_shot'): self.nav.save_shot(img,'bloodshadow_finish_stage',subfolder='snow_explore')
        if ms['bloodshadow_stage']=='finish' and since<12.0:
            if now-last_slot_tap.get('__bloodshadow_finish_ocr__',0.)>=.8:
                last_slot_tap['__bloodshadow_finish_ocr__']=now
                txt=self.nav.vision.read_text_concat(img,roi=(200,100,1120,620))
                if any(k in txt for k in ('滑动屏幕','滑动释放','滑屏','滑动手指')):
                    ms['bloodshadow_manual_until']=now+1.8
                    if not ms.get('bloodshadow_manual_logged'):
                        logger.info('[极刃血影] 核验手动滑动提示，执行终结式剑气。')
                        ms['bloodshadow_manual_logged']=True
                        if hasattr(self.nav,'save_shot'): self.nav.save_shot(img,'bloodshadow_manual_finish',subfolder='snow_explore')
            if now<float(ms.get('bloodshadow_manual_until',0.)) and now-last_slot_tap.get('__bloodshadow_swipe__',0.)>=.25:
                k=int(ms.get('bloodshadow_swipes',0));ms['bloodshadow_swipes']=k+1
                x1,y1,x2,y2=((450,230,1010,475) if k%2==0 else (1010,230,450,475))
                self.nav.adb.swipe(x1,y1,x2,y2,duration_ms=160,delay_after=.02,humanize=False)
                last_slot_tap['__bloodshadow_swipe__']=time.time()
            if mono or since < 5.5 or now < float(ms.get('bloodshadow_manual_until', 0.)):
                return True, max(ult_burst_until, now + 1.5)
        ms.pop('bloodshadow_stage',None)
        ms.pop('bloodshadow_manual_until',None)
        ms.pop('bloodshadow_manual_logged',None)
        return False,0.0

    @staticmethod
    @lru_cache(maxsize=1)
    def _bloodshadow_ult_templates():
        root=Path(__file__).resolve().parents[2]/"assets"/"templates"
        t=cv2.imread(str(root/"snow_bloodshadow_ult_core.png"),cv2.IMREAD_GRAYSCALE)
        if t is None:return ()
        return tuple((scale,cv2.resize(t,None,fx=scale,fy=scale)) for scale in (.90,1.0,1.10))

    @classmethod
    def bloodshadow_ult_orb(cls,img):
        """Identify the actual Bloodshadow mask and 360-degree pink/white charge ring.

        Live full frames (83,340, radius57–69) have all 72 five-degree sectors;
        the old 44–58px white/gold detector missed them. A 5% depleted frame
        loses 3 adjacent sectors. Require the hero-specific core to reject scenery.
        Return (center, full); a recognized depleted orb must not fall back to
        the generic white/gold detector at an overlapping wrong center.
        """
        if img is None or img.shape[0]<440 or img.shape[1]<165:return None,False
        gray=cv2.cvtColor(img[240:440,:165],cv2.COLOR_BGR2GRAY)
        best=(0.,None,1.)
        for scale,t in cls._bloodshadow_ult_templates():
            _,score,_,xy=cv2.minMaxLoc(cv2.matchTemplate(gray,t,cv2.TM_CCOEFF_NORMED))
            if score>best[0]:best=(score,(xy[0]+t.shape[1]//2,240+xy[1]+t.shape[0]//2),scale)
        score,center,scale=best
        if center is None or score<.82:return None,False
        x,y=center;r=int(round(71*scale))
        if x-r<0 or y-r<0 or x+r>=img.shape[1] or y+r>=img.shape[0]:return center,False
        h,s,v=cv2.split(cv2.cvtColor(img[y-r:y+r+1,x-r:x+r+1],cv2.COLOR_BGR2HSV))
        yy,xx=np.ogrid[-r:r+1,-r:r+1];rr=xx*xx+yy*yy
        ann=(rr>=(57*scale)**2)&(rr<=(69*scale)**2)
        angle=(np.degrees(np.arctan2(yy,xx))+360)%360
        bins=(angle//5).astype(np.int32)
        bright=(v>=205)&((s<80)|(h<14)|(h>165))
        totals=np.bincount(bins[ann],minlength=72)
        hits=np.bincount(bins[ann&bright],minlength=72)
        covered=hits/np.maximum(1,totals)>=.45
        # Allow one very small seam from animation/antialiasing, never a real depleted arc.
        return center,bool(np.count_nonzero(covered)>=71)

    @classmethod
    def seasonal_ult_ready_xy(cls, img: np.ndarray, solo: bool = False):
        """Locate the actual charged orb. Multiplayer starts with the top-left
        orb on the first boss and moves it to the mid-left later. A bright
        background or a neighboring skill is not an orb."""
        if solo:
            blood_center, blood_full = cls.bloodshadow_ult_orb(img)
            if blood_center is not None:
                return blood_center if blood_full else None
        # Other solo heroes and multiplayer retain their existing detector.
        candidates = [(cls.ULTIMATE_TOP_XY, cls._ULT_TOP_SECTORS), (cls.ULTIMATE_MID_LOW_XY, cls._ULT_SECTORS), (cls.ULTIMATE_XY, cls._ULT_SECTORS)]
        scored = []
        for (x,y), sectors in candidates:
            if not cls._check_ult_ring_at(img,x,y,sectors,allow_full_gold=True):
                continue
            patch = cv2.cvtColor(img[y-50:y+50,x-50:x+50],cv2.COLOR_BGR2HSV)
            h,s,v = cv2.split(patch)
            yy,xx = np.ogrid[-50:50,-50:50]
            rr = xx*xx+yy*yy
            inner = rr <= 29**2
            ring = (rr >= 35**2) & (rr <= 49**2)
            vivid = int(np.count_nonzero(inner & (s>=100) & (v>=135)))
            dark_fraction = np.count_nonzero(ring & (v<=60)) / np.count_nonzero(ring)
            white_core = int(np.count_nonzero(inner & (s<65) & (v>200)))
            # Solo 血影's charged icon turns mostly WHITE (real frame: vivid=315,
            # white=1879, dark casing=0.266); require both colored logo AND white
            # interior plus the charged ring, not plain white scenery.
            real_core = vivid>=1200 or (solo and vivid>=200 and white_core>=1000)
            if real_core and dark_fraction >= .24:
                scored.append((vivid+white_core,(x,y)))
        return max(scored)[1] if scored else None

    @staticmethod
    @lru_cache(maxsize=1)
    def _snow_multi_boss_templates():
        root = Path(__file__).resolve().parents[2] / "assets" / "templates"
        levels = cv2.imread(str(root / "snow_multi_boss_levels.png"), cv2.IMREAD_GRAYSCALE)
        digits = cv2.imread(str(root / "snow_multi_hp_digits.png"), cv2.IMREAD_GRAYSCALE)
        prefix = cv2.imread(str(root / "snow_multi_hp_prefix.png"), cv2.IMREAD_GRAYSCALE)
        if levels is None or digits is None or prefix is None:
            return (), (), None
        return tuple(t > 127 for t in np.hsplit(levels, 3)), tuple(t > 127 for t in np.hsplit(digits, 10)), prefix > 127

    @classmethod
    def snow_multi_boss_health(cls, img: np.ndarray):
        """Identify the three snow stages by fixed Lv.90/100/130 HUD glyphs.
        The elite portraits rotate, as verified in live play. Read xN HP layers
        from game-font glyphs. No full-screen OCR in the combat loop.
        An obscured/uncertain layer count is None, never a guessed healthy boss.
        """
        if img is None or img.shape[0] < 100 or img.shape[1] < 880:
            return None, None
        levels, digits, prefix = cls._snow_multi_boss_templates()
        if not levels or prefix is None:
            return None, None
        white = lambda a: cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) > 180
        def iou(a, b):
            return np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b))
        patch = white(img[38:63, 448:520])
        scores = sorted(((iou(patch, t), i + 1) for i, t in enumerate(levels)), reverse=True)
        if scores[0][0] < .78 or scores[0][0] - scores[1][0] < .18:
            return None, None
        stage = scores[0][1]
        if iou(white(img[64:80, 823:834]), prefix) < .72:
            return stage, None
        mask = white(img[64:80, 835:865]).astype(np.uint8)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        glyphs = []
        for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
            if h >= 12 and 4 <= w <= 12 and area >= 35:
                glyph = cv2.resize((labels[y:y+h, x:x+w] == i).astype(np.uint8), (12, 18),
                                   interpolation=cv2.INTER_NEAREST).astype(bool)
                matches = sorted(((iou(glyph, t), d) for d, t in enumerate(digits)), reverse=True)
                if matches[0][0] < .70 or matches[0][0] - matches[1][0] < .08:
                    return stage, None
                glyphs.append((x, matches[0][1]))
        # First digit begins at stable x835; reject detached or clipped digits.
        glyphs.sort()
        if not 1 <= len(glyphs) <= 2 or glyphs[0][0] > 2:
            return stage, None
        # A spurious missing second digit would only make us conserve energy.
        layers = int("".join(str(d) for _, d in glyphs))
        return stage, layers if 1 <= layers <= 40 else None

    @classmethod
    def snow_multi_ult_decision(cls, img, ms, now, boss_exposed):
        """Allow first/second boss opening burst, then bank the next full orb
        for the next boss. Never spend on a dying elite or uncertain HP.
        Final 何罗神 may use every confirmed full orb.
        """
        if not boss_exposed:
            return False, None, None, "走廊/血条未核验"
        stage, layers = cls.snow_multi_boss_health(img)
        previous = int(ms.get("snow_boss_stage", 0))
        if stage is None:
            if previous == 3 and ms.get("snow_final_hp_seen"):
                return True, 3, None, "何罗神持续爆发"
            return False, None, None, "首领身份未核验，保留能量"
        if stage < previous:
            return False, stage, layers, "旧首领画面，保留能量"
        if stage > previous:
            ms["snow_boss_stage"] = stage
            ms["snow_hp_history"] = []
            ms["snow_hp_peak"] = 0
        if stage == 3:
            # In live entry the boss HUD briefly shows x1 before x30 appears.
            # Do not throw away the saved ult on the not-yet-vulnerable spawn.
            if layers is not None and layers >= 2:
                ms["snow_final_hp_seen"] = True
            if not ms.get("snow_final_hp_seen"):
                return False, stage, layers, "何罗神入场血条初始化，等待真实血量"
            return True, stage, layers, "何罗神持续爆发"
        if stage in ms.get("snow_ult_used_stages", set()):
            return False, stage, layers, "本关已开大，武器蓄能留下一关"
        reserved = ms.setdefault("snow_ult_reserve_stages", {})
        if stage in reserved:
            return False, stage, layers, reserved[stage]
        if layers is None:
            return False, stage, layers, "层数未核验，保留能量"
        ms["snow_hp_peak"] = max(int(ms.get("snow_hp_peak", 0)), layers)
        history = [(t, hp) for t, hp in ms.get("snow_hp_history", []) if now - t <= 8.0]
        # Layer count can animate from x1 at entry; don't infer huge damage
        # from an increasing counter or a previous boss's health.
        if history and layers > history[-1][1]:
            history = []
        if not history or history[-1][1] != layers:
            history.append((now, layers))
        ms["snow_hp_history"] = history
        if layers <= 5:
            # Entry health can count upward from x1. Only latch the reserve
            # after observing a real healthier value in this same encounter.
            if ms["snow_hp_peak"] > 5:
                reserved[stage] = "首领残血，锁定留大直到下一关"
                return False, stage, layers, reserved[stage]
            return False, stage, layers, "首领低层数/入场初始化，保留能量"
        if history:
            elapsed = now - history[0][0]
            lost = history[0][1] - layers
            if elapsed >= .75 and lost >= 2 and layers * elapsed / lost <= 8.0:
                # Once the elite is close to dying, brief damage pauses or
                # an expired observation window must not reopen its ult.
                reserved[stage] = "血量下降很快，锁定留大直到下一关"
                return False, stage, layers, reserved[stage]
        return True, stage, layers, "精英血量充足，开大后武器蓄能"

    @classmethod
    def detect_ultimate_ready_xy(
        cls,
        img: np.ndarray,
        is_bounty: bool = False,
        allow_top: bool = True,
    ) -> Tuple[int, int] | None:
        """Return exact (cx, cy) of a 100%-ready Ultimate orb, supporting ALL 3 HUD layouts:
        - Top-left Bounty HUD orb at (63, 67) (disabled when allow_top=False, e.g. 雪落忍界多人/单人!)
        - Mid-left Arena HUD orb at (76, 330)
        - Lower-mid-left Multiplayer/Seasonal Boss HUD orb at (74, 376)
        """
        if is_bounty:
            if cls._check_ult_ring_at(img, cls.ULTIMATE_MID_LOW_XY[0], cls.ULTIMATE_MID_LOW_XY[1], cls._ULT_SECTORS, allow_full_gold=True):
                return cls.ULTIMATE_MID_LOW_XY
            if cls._check_ult_ring_at(img, cls.ULTIMATE_XY[0], cls.ULTIMATE_XY[1], cls._ULT_SECTORS, allow_full_gold=True):
                return cls.ULTIMATE_XY
            # 有中部能量环按钮时，左上角状态/头像图标 (63,67) 绝不能误触发成大招！
            if (
                allow_top
                and mimic_combat.gauge(img) is None
                and cls._has_top_left_ult_orb(img)
                and cls._check_ult_ring_at(img, cls.ULTIMATE_TOP_XY[0], cls.ULTIMATE_TOP_XY[1], cls._ULT_TOP_SECTORS, allow_full_gold=True)
            ):
                return cls.ULTIMATE_TOP_XY
            return None
        if cls._check_ult_ring_at(img, cls.ULTIMATE_XY[0], cls.ULTIMATE_XY[1], cls._ULT_SECTORS, allow_full_gold=False):
            return cls.ULTIMATE_XY
        if cls._check_ult_ring_at(img, cls.ULTIMATE_MID_LOW_XY[0], cls.ULTIMATE_MID_LOW_XY[1], cls._ULT_SECTORS, allow_full_gold=False):
            return cls.ULTIMATE_MID_LOW_XY
        if (
            allow_top
            and mimic_combat.gauge(img) is None
            and cls._has_top_left_ult_orb(img)
            and cls._check_ult_ring_at(img, cls.ULTIMATE_TOP_XY[0], cls.ULTIMATE_TOP_XY[1], cls._ULT_TOP_SECTORS, allow_full_gold=False)
        ):
            return cls.ULTIMATE_TOP_XY
        return None

    @classmethod
    def is_ultimate_ready(cls, img: np.ndarray) -> bool:
        """Detect TRUE 100% charged Ultimate orb at (76, 330) OR top-left (63, 67)."""
        return cls.detect_ultimate_ready_xy(img, is_bounty=False) is not None

    # Seasonal Warm-Snow / Reskinned Roguelike Event special skills (official in-game manual verified 37_multi_bonus.png):
    # - 飞剑 (left-orange hand holding 5 golden swords, max 7 swords, shoots straight ahead): (307, 535)
    # - 剑反 (right-cyan recall/parry burst, pulls all stuck flying swords back & refills ammo): (972, 536)
    # - 2-button Ninja Character Skill (e.g. 双焰小椒/猎魅 diamond): (60, 200)
    EVENT_SWORDS_XY = (307, 535)
    EVENT_RECALL_XY = (972, 536)
    EVENT_SKILL_SLOTS = (
        ("飞剑", EVENT_SWORDS_XY),
        ("剑反", EVENT_RECALL_XY),
    )
    CHAR_SKILL_2BTN_XY = (60, 200)

    @staticmethod
    def is_seasonal_swords_ready(img: np.ndarray) -> bool:
        """Calibrated 100% detector for Warm-Snow 飞剑 (307, 535): bright orange >= 400 px (live: 926 ready vs 0 empty)."""
        h, w = img.shape[:2]
        if h < 580 or w < 355:
            return False
        fp = cv2.cvtColor(img[495:575, 267:347], cv2.COLOR_BGR2HSV)
        ora = int(np.count_nonzero((fp[:, :, 0] <= 26) & (fp[:, :, 1] >= 130) & (fp[:, :, 2] >= 170)))
        return ora >= 400

    @staticmethod
    def is_seasonal_recall_ready(img: np.ndarray) -> bool:
        """Calibrated 100% detector for Warm-Snow 剑反/收剑 (972, 536): bright cyan >= 500 px (live: 1107+ ready vs <=195 CD)."""
        h, w = img.shape[:2]
        if h < 580 or w < 1020:
            return False
        rp = cv2.cvtColor(img[496:576, 932:1012], cv2.COLOR_BGR2HSV)
        cyn = int(np.count_nonzero((rp[:, :, 0] >= 75) & (rp[:, :, 0] <= 108) & (rp[:, :, 1] >= 110) & (rp[:, :, 2] >= 160)))
        return cyn >= 500

    @staticmethod
    def is_char_skill_2btn_ready(img: np.ndarray) -> bool:
        """Calibrated 100% detector for left diamond ninja skill (60, 200): warm portrait >= 450 px + dark border >= 400 px
        (live: 1195 ready vs <=93 on CD vs 0 over bright white Moon — ZERO Moon false positives!).
        """
        h, w = img.shape[:2]
        if h < 250 or w < 110:
            return False
        cp = cv2.cvtColor(img[160:245, 18:104], cv2.COLOR_BGR2HSV)
        c_dark = int(np.count_nonzero(cp[:, :, 2] <= 60))
        c_warm = int(np.count_nonzero((cp[:, :, 0] <= 28) & (cp[:, :, 1] >= 70) & (cp[:, :, 2] >= 130)))
        return c_warm >= 450 and c_dark >= 400

    @staticmethod
    def seasonal_barrage_bands(img: np.ndarray) -> Tuple[int, int]:
        """Fast 2-band close-range hazard density (x=250..660) returning `(upper_px, lower_px)`:
        - Band U (`y=150..340`): aerial Ice Blades / 何罗神 upper cyan fireballs & lasers (DO NOT jump into!).
        - Band L (`y=350..500`): rope/water level hazards right at ninja feet (JUMP over when Band U is safer!).
        Calibrated 100% on 08_combat_*.png & live2_*.png (Ice Boss U=14358/L=2, 何罗神 rain U=5744/L=1417).
        """
        h, w = img.shape[:2]
        if h < 510 or w < 670:
            return 0, 0
        hsv = cv2.cvtColor(img[150:500, 260:760], cv2.COLOR_BGR2HSV)
        red = ((hsv[:, :, 0] <= 8) | (hsv[:, :, 0] >= 172)) & (hsv[:, :, 1] >= 165) & (hsv[:, :, 2] >= 140)
        cyn = (hsv[:, :, 0] >= 82) & (hsv[:, :, 0] <= 128) & (hsv[:, :, 1] >= 90) & (hsv[:, :, 2] >= 220)
        prp = (hsv[:, :, 0] >= 125) & (hsv[:, :, 0] <= 162) & (hsv[:, :, 1] >= 120) & (hsv[:, :, 2] >= 140)
        hz = red | cyn | prp
        upper_px = int(np.count_nonzero(hz[:190, :]))   # y=150..340
        lower_px = int(np.count_nonzero(hz[200:, :]))   # y=350..500
        return upper_px, lower_px

    @staticmethod
    def seasonal_direct_hit_px(img: np.ndarray) -> int:
        """Tight direct-impact corridor right in front of ninja's chest (x=460..820, y=380..500).
        Calibrated on live 何罗神 & Boss 2 frames: safe=0 px, single cyan fireball=386 px, ice shard=917 px, spear=8777 px!
        """
        h, w = img.shape[:2]
        if h < 510 or w < 830:
            return 0
        hsv = cv2.cvtColor(img[380:500, 460:820], cv2.COLOR_BGR2HSV)
        cyn = int(np.count_nonzero((hsv[:, :, 0] >= 82) & (hsv[:, :, 0] <= 128) & (hsv[:, :, 1] >= 85) & (hsv[:, :, 2] >= 215)))
        red = int(np.count_nonzero(((hsv[:, :, 0] <= 10) | (hsv[:, :, 0] >= 170)) & (hsv[:, :, 1] >= 160) & (hsv[:, :, 2] >= 140)))
        prp = int(np.count_nonzero((hsv[:, :, 0] >= 125) & (hsv[:, :, 0] <= 162) & (hsv[:, :, 1] >= 115) & (hsv[:, :, 2] >= 140)))
        return cyn + red + prp

    @staticmethod
    def is_upside_down_hud(img: np.ndarray) -> bool:
        """Calibrated 100% detector for upside-down under-rope HUD: bottom-right (1090,622) displays a thick white ↑
        arrow (live4_06: shaft=897, lw=148) vs normal top-of-rope Jump ninja (live4_05/09/live2_02/08: lw=0!).
        When True, tapping JUMP_XY (1090,622) flips back ON TOP of the rope (NEVER tap FLIP_XY which jumps down!).
        """
        h, w = img.shape[:2]
        if h < 660 or w < 1130:
            return False
        p = cv2.cvtColor(img[592:650, 1078:1104], cv2.COLOR_BGR2HSV)
        shaft = int(np.count_nonzero((p[:, :, 2] >= 215) & (p[:, :, 1] <= 50)))
        lp = cv2.cvtColor(img[596:622, 1062:1078], cv2.COLOR_BGR2HSV)
        lw = int(np.count_nonzero((lp[:, :, 2] >= 215) & (lp[:, :, 1] <= 55)))
        return shaft >= 750 and lw >= 60

    _ULT_ACTIVE_RING_SECTORS = _build_ult_sectors.__func__(68, 48.0, 63.0)

    @classmethod
    def active_ult_ring_sectors_81_338(cls, img: np.ndarray) -> int:
        """Count bright white outer-ring sectors (0..12) of the expanded active Ult orb at (81, 338).
        Calibrated on live frames: Standby-Full (live4_09=10, live2_08=11) vs Firing/Draining (live2_09=7, live4_10=8)
        vs Non-Ult (live4_05=6, 012s=5). Used to kick standby Ults (e.g. 星闪小椒) into active beam firing!
        """
        h, w = img.shape[:2]
        cx, cy, half = 81, 338, 68
        if cy - half < 0 or cy + half > h or cx - half < 0 or cx + half > w:
            return 0
        up = cv2.cvtColor(img[cy - half : cy + half, cx - half : cx + half], cv2.COLOR_BGR2HSV)
        wm = (up[:, :, 2] >= 220) & (up[:, :, 1] <= 55)
        return sum(1 for m in cls._ULT_ACTIVE_RING_SECTORS if int(np.count_nonzero(m & wm)) >= 14)

    @staticmethod
    def is_flip_down_arrow_icon(img: np.ndarray) -> bool:
        """True if bottom-left (190, 622) displays a ROPE down-arrow (↓) rather than flat-ground SLIDE ninja icon.
        On Boss 1 & Boss 2 infinite ropes, flipping under the rope dodges sky-filling ice blades safely;
        on flat ground/water (何罗神), (190, 622) is Slide (crouch under mid-air fireballs, zero pit risk!).
        """
        h, w = img.shape[:2]
        if h < 660 or w < 230:
            return False
        # Down-arrow shaft sits vertically right at x=184..198, y=592..646; slide ninja is wide horizontally!
        p = cv2.cvtColor(img[592:648, 178:204], cv2.COLOR_BGR2HSV)
        shaft_w = int(np.count_nonzero((p[:, :, 2] >= 215) & (p[:, :, 1] <= 50)))
        side_p = cv2.cvtColor(img[598:630, 155:176], cv2.COLOR_BGR2HSV)
        side_w = int(np.count_nonzero((side_p[:, :, 2] >= 215) & (side_p[:, :, 1] <= 50)))
        return shaft_w >= 600 and side_w <= 120

    @classmethod
    def has_seasonal_barrage_ahead(cls, img: np.ndarray) -> bool:
        """True if either close-range band has heavy RED/CYAN/PURPLE Boss barrage."""
        u_px, l_px = cls.seasonal_barrage_bands(img)
        return u_px >= 900 or l_px >= 700

    # Smart Roguelike buff picker card columns (1280x720, live-verified on 09_buff_1..6.png):
    # (x1, y1, x2, y2, select_btn_cx, select_btn_cy)
    BUFF_CARD_ROIS = (
        (120, 355, 450, 535, 286, 570),
        (475, 355, 805, 535, 641, 570),
        (830, 355, 1160, 535, 996, 570),
    )

    @classmethod
    def pick_roguelike_buff(cls, img: np.ndarray, vision) -> Tuple[Tuple[int, int], str]:
        """Score all 3 Roguelike buff/tome cards ('选择一项增益' / '选择秘籍') and pick the highest-value safe option.
        Strictly avoids self-harm traps like '走火入魔 (受到的伤害+100%)' and prioritizes stacking DPS on 何罗神
        (易伤/忍术伤害/武器伤害/飞剑增伤与充能/回复保命). Returns ('', ...) cue if cards haven't rendered Chinese text yet.
        """
        best_xy = (641, 570)
        best_score = -9999
        best_desc = "未渲染(0字)"
        total_cjk = 0
        trap_kws = (
            "走火入魔", "受到的伤害+", "受到伤害+", "受伤+", "受到的伤害提高",
            "生命上限-", "扣除生命", "流失生命", "损失生命", "减少生命",
        )
        tier0_kws = ("恢复", "回复", "治疗", "护盾", "减伤", "吸血", "生命上限+", "生命值+")
        tier1_kws = ("忍术能量", "忍术伤害", "易伤", "武器伤害", "所有伤害", "所有攻击", "攻击加成", "攻击力+")
        tier2_kws = ("飞剑", "固定伤害", "伤害提高", "伤害提升", "暴击", "飞镖球强化")
        tier3_kws = ("冷却", "飞镖球", "剑反", "攻速")

        for idx, (x1, y1, x2, y2, bx, by) in enumerate(cls.BUFF_CARD_ROIS):
            txt = (vision.read_text_concat(img, roi=(x1, y1, x2, y2)) or "").replace(" ", "")
            cjk = len(re.findall(r"[\u4e00-\u9fff]", txt))
            total_cjk += cjk
            score = 0
            if any(bad in txt for bad in trap_kws):
                score -= 300
            for kw in tier0_kws:
                if kw in txt:
                    score += 55
            for kw in tier1_kws:
                if kw in txt:
                    score += 42
            for kw in tier2_kws:
                if kw in txt:
                    score += 24
            for kw in tier3_kws:
                if kw in txt:
                    score += 14
            if cjk >= 4:
                score += 2
            if score > best_score:
                best_score = score
                best_xy = (bx, by)
                best_desc = f"卡{idx + 1}(分={score}):{txt[:24]}"
        if total_cjk < 6:
            return (641, 570), f"未渲染({total_cjk}字)"
        return best_xy, best_desc

    @classmethod
    def detect_ult_sub_orbs(cls, img: np.ndarray) -> List[Tuple[int, int]]:
        """Detect glowing multi-stage Ultimate sub-buttons beside Ult orb:
        - Fire fork orbs: (185, 250) / (205, 405) (e.g. 绯斩小椒 白虎/朱雀)
        - White-cyan active-Ult sub-skill orb: (182, 330) (live-verified on 08_combat_065s.png!)
        """
        hits: List[Tuple[int, int]] = []
        for cx, cy in cls.ULT_SUB_ORBS:
            sub = img[cy - 40 : cy + 40, cx - 40 : cx + 40]
            if sub.size == 0:
                continue
            hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
            fire_px = int(np.count_nonzero((hsv[:, :, 0] <= 32) & (hsv[:, :, 1] >= 140) & (hsv[:, :, 2] >= 190)))
            if fire_px >= 1600:
                hits.append((cx, cy))
        # Also detect bright white/cyan sub-skill orb at (182, 330) inside dark circular casing
        if img is not None and img.shape[0] >= 375 and img.shape[1] >= 225:
            sub_m = cv2.cvtColor(img[290:370, 142:222], cv2.COLOR_BGR2HSV)
            dark_m = int(np.count_nonzero(sub_m[:, :, 2] <= 60))
            bright_m = int(np.count_nonzero((sub_m[:, :, 2] >= 210) & (sub_m[:, :, 1] <= 90)))
            if dark_m >= 1800 and bright_m >= 650:
                hits.append((182, 330))
        return hits

    @classmethod
    def is_fire_fork_sub_orb1_ready(cls, img: np.ndarray) -> bool:
        """Fast (<0.5ms) calibrated detector for the dual-fork Ult '1式/2式' orbs ((185,250) & (205,405)).
        Live-calibrated across 69 frames (boss_11_probe + ult_timing_probe + prod_113_dbg, 100.0% precision & recall):
        - Orb 1 (185, 250, 上方神炎): steady golden-yellow flame (H=12..36, S>=110, V>=210 >= 1400px) + bright core (>= 900px);
        - Orb 2 (205, 405, 下方冥焰): steady fiery red-orange ring (H<=34 or >=172, S>=120, V>=200 >= 1100px)
          + bright white/golden phoenix core (>= 500px);
        - Works on BOTH the 0.3s golden birth-flash AND the steady-state glow (including over WARNING!! banner),
          while remaining 100% immune to WARNING!! alone, dark radial-CD sweep, 3式 slash VFX, and (182, 330).
        """
        if img is None or img.shape[0] < 450 or img.shape[1] < 250:
            return False
        (x1, y1), (x2, y2) = cls.ULT_SUB_ORBS[0], cls.ULT_SUB_ORBS[1]
        p1 = cv2.cvtColor(img[y1 - 36 : y1 + 36, x1 - 36 : x1 + 36], cv2.COLOR_BGR2HSV)
        g1 = int(
            np.count_nonzero(
                (p1[:, :, 0] >= 12) & (p1[:, :, 0] <= 36) & (p1[:, :, 1] >= 110) & (p1[:, :, 2] >= 210)
            )
        )
        if g1 < 1400:
            return False
        c1 = p1[16:56, 16:56]
        w1 = int(
            np.count_nonzero(
                (c1[:, :, 2] >= 230) & ((c1[:, :, 1] <= 90) | ((c1[:, :, 0] >= 14) & (c1[:, :, 0] <= 36)))
            )
        )
        if w1 < 900:
            return False

        p2 = cv2.cvtColor(img[y2 - 36 : y2 + 36, x2 - 36 : x2 + 36], cv2.COLOR_BGR2HSV)
        f2 = int(
            np.count_nonzero(
                ((p2[:, :, 0] <= 34) | (p2[:, :, 0] >= 172)) & (p2[:, :, 1] >= 120) & (p2[:, :, 2] >= 200)
            )
        )
        if f2 < 1100:
            return False
        c2 = p2[16:56, 16:56]
        w2 = int(
            np.count_nonzero(
                (c2[:, :, 2] >= 230) & ((c2[:, :, 1] <= 110) | ((c2[:, :, 0] >= 14) & (c2[:, :, 0] <= 36)))
            )
        )
        return w2 >= 500

    @classmethod
    def is_3rd_ult_finisher_ready(cls, img: np.ndarray) -> bool:
        """Fast (<0.4ms) calibrated detector for the glowing golden 3式 (11 路线为神凤破) at (76, 330).
        Live-calibrated across 58 frames (100% precision & recall):
        - Runway / 1式 / 2式 red flame orb: gold_px <= 2704
        - 3式 golden Tiger Head READY:      gold_px = 4754..4843 (>= 3400 threshold)
        - Immediately after 3式 fires:      gold_px = 33..2160
        """
        if img is None or img.shape[0] < 380 or img.shape[1] < 130:
            return False
        cx, cy = cls.ULTIMATE_XY
        patch = img[cy - 45 : cy + 45, cx - 45 : cx + 45]
        if patch.size == 0:
            return False
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        gold = int(
            np.count_nonzero(
                (hsv[:, :, 0] >= 12) & (hsv[:, :, 0] <= 36) & (hsv[:, :, 1] >= 140) & (hsv[:, :, 2] >= 190)
            )
        )
        return gold >= 3400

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
    def has_coin_row_ahead(img: np.ndarray) -> bool:
        """Fast <1.5ms silver/gold coin-row detector along the runner track ahead (x=360..1180, y=320..535).
        Every NMD3 silver/gold coin has a bright metallic circular rim (18..46px) surrounding a darker square center hole.
        Calibrated across 150 real screenshots: nt_f028_coins_live=19, 08_combat_000s=20, all 148 non-coin frames<=3 (100% precision).
        Used to prevent blind jumping/flipping over coin runways so the ninja collects coins and charges Ult energy!
        """
        if img is None or img.size == 0 or img.shape[0] < 540 or img.shape[1] < 1180:
            return False
        roi = img[320:535, 360:1180]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        silver = ((hsv[:, :, 1] <= 52) & (hsv[:, :, 2] >= 182)).astype(np.uint8)
        gold = (
            (hsv[:, :, 0] >= 14) & (hsv[:, :, 0] <= 38) & (hsv[:, :, 1] >= 115) & (hsv[:, :, 2] >= 182)
        ).astype(np.uint8)
        for mask in (silver, gold):
            num, _, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
            coins: List[Tuple[float, float]] = []
            for i in range(1, num):
                x, y, w, h, a = stats[i]
                if not (18 <= w <= 46 and 18 <= h <= 46 and 0.72 <= w / max(1, h) <= 1.38 and a >= 150):
                    continue
                cx, cy = int(round(cents[i][0])), int(round(cents[i][1]))
                sub_v = hsv[max(0, cy - 4) : cy + 5, max(0, cx - 4) : cx + 5, 2]
                if sub_v.size == 0:
                    continue
                center_v = float(sub_v.mean())
                ring_v = float(hsv[y : y + h, x : x + w, 2][mask[y : y + h, x : x + w] > 0].mean())
                if center_v <= ring_v - 25.0 and center_v <= 175.0:
                    coins.append((float(cents[i][0]), float(cents[i][1])))
            if len(coins) < 4:
                continue
            for _, cy in coins:
                xs = sorted(px for px, py in coins if abs(py - cy) <= 11)
                if len(xs) < 4:
                    continue
                chain = 1
                for k in range(1, len(xs)):
                    if 24 <= (xs[k] - xs[k - 1]) <= 68:
                        chain += 1
                if chain >= 4:
                    return True
        return False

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
    def is_3v3_boss_battle(cls, img: np.ndarray, vision=None) -> bool:
        """Zero-false-positive 3V3 Boss battlefield detector calibrated across 163 live frames + main-account Boss frames.
        Works for ALL ninjas (1-button 伊鹤 at y=218 AND 2-button 双焰小椒 with 小技能+大招 at y=212..376):
          - Runner / Shop / Settlement: pill_dark <= 376, sb_dark <= 934, left_band_dark == 0
          - Real 3V3 Boss fight:        pill_dark = 2684..2864, sb_dark = 3854..4107, left_band_dark = 5384..10797
        """
        if img is None or img.size == 0 or img.shape[0] < 450 or img.shape[1] < 900:
            return False
        pill = cv2.cvtColor(img[14:48, 575:705], cv2.COLOR_BGR2HSV)
        pill_dark = int(np.count_nonzero(pill[:, :, 2] <= 55))
        if pill_dark < 1300:
            return False
        sb = cv2.cvtColor(img[52:92, 50:175], cv2.COLOR_BGR2HSV)
        sb_dark = int(np.count_nonzero(sb[:, :, 2] <= 60))
        if sb_dark < 2000:
            return False
        lband = cv2.cvtColor(img[155:440, 1:130], cv2.COLOR_BGR2HSV)
        lband_dark = int(np.count_nonzero(lband[:, :, 2] <= 55))
        if lband_dark < 1800:
            return False
        # CRITICAL: require a real bright colored Boss HP bar at top-center (y=60..86, x=440..830) so
        # pitch-black maps (暗之狱/鸦之巢/幽冥府) NEVER false-trigger Boss on Frame 1 of the running track!
        # (Allow monochrome active Ult frames where HP bar stays colored above the greyscale background.)
        if not cls.has_boss_hp_bar(img):
            return False
        if vision is not None:
            boss_txt = vision.read_text_concat(img, roi=(435, 10, 875, 100))
            if any(k in boss_txt for k in ("Lv", "lv", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "X1", "X2", "X3", "X4", "X5", "X6", ":")):
                return True
            return False
        return True

    @staticmethod
    def is_ult_monochrome_active(img: np.ndarray) -> bool:
        """Detect active Ultimate ink/monochrome screen overlay in <0.3ms.
        Calibrated: active Ult = 1.00 vs normal colorful combat = 0.00..0.06 (>= 0.72).
        """
        if img is None or img.size == 0 or img.shape[0] < 530 or img.shape[1] < 930:
            return False
        bg = cv2.cvtColor(img[160:520, 260:920], cv2.COLOR_BGR2HSV)
        v_ch = bg[:, :, 2]
        if float(v_ch.mean()) < 28.0 or float(v_ch.std()) < 18.0:
            return False
        low_sat = int(np.count_nonzero(bg[:, :, 1] <= 32))
        return (low_sat / max(1, bg[:, :, 1].size)) >= 0.72

    @classmethod
    def detect_3v3_boss_ult_ready_xy(cls, img: np.ndarray) -> Optional[Tuple[int, int]]:
        """Detect a TRUE 100%-charged Ultimate orb across ALL 3 left-column Boss layouts:
        - (76, 330): enlarged 100%-ready Ult orb (1-button ninja pops down here when full, e.g. boss_01_tick0/064)
        - (74, 376): 2-button ninja with Character Skill above Ult (e.g. 双焰小椒 t15.28: w4+y9=13)
        - (63, 218): small top-row orb ONLY accepted when >=11/12 sectors glow (rejects 70% w7 & 85% w9!)
        """
        if img is None or img.size == 0 or img.shape[0] < 450 or img.shape[1] < 160:
            return None
        candidates = (
            (cls.ULTIMATE_XY, cls._ULT_SECTORS, 7, 10),
            (cls.ULTIMATE_MID_LOW_XY, cls._ULT_SECTORS, 7, 11),
            (cls.ULTIMATE_3V3_BOSS_XY, cls._ULT_3V3_BOSS_SECTORS, 11, 12),
        )
        best_xy = None
        best_score = 0
        for (cx, cy), sectors, min_w, min_sum in candidates:
            half = 62
            if cy - half < 0 or cy + half > img.shape[0] or cx - half < 0 or cx + half > img.shape[1]:
                continue
            up = cv2.cvtColor(img[cy - half : cy + half, cx - half : cx + half], cv2.COLOR_BGR2HSV)
            w_m = (up[:, :, 2] >= 210) & (up[:, :, 1] <= 65)
            y_m = (up[:, :, 0] >= 12) & (up[:, :, 0] <= 42) & (up[:, :, 1] >= 110) & (up[:, :, 2] >= 180)
            ws = sum(1 for m in sectors if int(np.count_nonzero(m & w_m)) >= 10)
            ys = sum(1 for m in sectors if int(np.count_nonzero(m & y_m)) >= 10)
            if ws >= min_w or (ws + ys) >= min_sum:
                score = ws * 2 + ys
                if score > best_score:
                    best_score = score
                    best_xy = (cx, cy)
        return best_xy

    @classmethod
    def _has_lower_ult_orb_casing(cls, img: np.ndarray) -> bool:
        """True if a 2-button ninja (e.g. 双焰小椒) renders its Ult orb down at (74, 376) below Character Skill (60, 212)."""
        if img is None or img.size == 0 or img.shape[0] < 440 or img.shape[1] < 140:
            return False
        sub = cv2.cvtColor(img[320:432, 18:130], cv2.COLOR_BGR2HSV)
        dark = int(np.count_nonzero(sub[:, :, 2] <= 55))
        vivid = int(np.count_nonzero((sub[:, :, 1] >= 90) & (sub[:, :, 2] >= 110)))
        return dark >= 2200 and vivid >= 700

    @classmethod
    def is_3v3_slot_ready(cls, img: np.ndarray, cx: int, cy: int) -> bool:
        """Detect ready state on any 3V3 Boss bottom slot (Primary/Secondary Weapon, Season Weapon,
        Link Skill, Bought Battle Card, Summon Beast):
        - Standard white/orange 360-degree halo (is_skill_slot_ready), OR
        - Vivid saturated icon inside a dark circular button casing (e.g. blue 掣浪逐邪 / 群体缴械 / 勇气战鼓):
          calibrated ready sat=914..1035 & dark=1637..1716 vs CD sat=0..27 & empty lava dark=0.
        """
        if cls.is_skill_slot_ready(img, cx, cy):
            return True
        h, w = img.shape[:2]
        if cy - 42 < 0 or cy + 42 > h or cx - 42 < 0 or cx + 42 > w:
            return False
        patch = cv2.cvtColor(img[cy - 42 : cy + 42, cx - 42 : cx + 42], cv2.COLOR_BGR2HSV)
        yy, xx = np.ogrid[-42:42, -42:42]
        disc = (xx * xx + yy * yy) <= (36 * 36)
        sat_px = int(np.count_nonzero(disc & (patch[:, :, 1] >= 100) & (patch[:, :, 2] >= 110)))
        dark_px = int(np.count_nonzero(disc & (patch[:, :, 2] <= 80)))
        return sat_px >= 450 and dark_px >= 500

    @classmethod
    def _has_runner_top_left_ult(cls, img: np.ndarray) -> bool:
        """Detect the 3V3 runner HUD top-left Ultimate orb at (63, 67) (absent during Boss/Shop/Ult cut-in).
        Calibrated 21/21 (100%) on match_run3: True on Segment 1 & exact Segment 2 '速度提升' start (075_151.1s+),
        False on Boss 1, Ult cut-in (065), Boss death/blessing corridor (069..074), Shop, and Boss 2.
        """
        if img is None or img.size == 0 or img.shape[0] < 140 or img.shape[1] < 140:
            return False
        if cls.is_3v3_boss_battle(img):
            return False
        tl = cv2.cvtColor(img[5:129, 1:125], cv2.COLOR_BGR2HSV)
        dark = int(np.count_nonzero(tl[:, :, 2] <= 60))
        bright_or_vivid = int(
            np.count_nonzero(
                ((tl[:, :, 2] >= 180) & (tl[:, :, 1] <= 70))
                | ((tl[:, :, 1] >= 100) & (tl[:, :, 2] >= 120))
            )
        )
        return (2600 <= dark <= 8500) and (bright_or_vivid >= 800)

    @staticmethod
    def detect_floating_card_blessing(img: np.ndarray) -> List[Tuple[int, int]]:
        """Detect post-Boss-1 rainbow-halo floating '?' Card Blessing(s) & catch-up floating cards in <1ms.
        Calibrated across all 164 live match_run3 frames: hits 071_144.9s (1235,144) & 072_146.0s (1074,368)
        with 0 false positives on all normal runner/lava frames; returns list of (cx, cy) sorted leftmost-first.
        """
        if img is None or img.size == 0 or img.shape[0] < 490 or img.shape[1] < 1265:
            return []
        roi = img[90:480, 280:1260]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mag = ((hsv[:, :, 0] >= 125) & (hsv[:, :, 0] <= 170) & (hsv[:, :, 1] >= 55) & (hsv[:, :, 2] >= 165)).astype(np.uint8)
        cool = ((hsv[:, :, 0] >= 38) & (hsv[:, :, 0] <= 124) & (hsv[:, :, 1] >= 55) & (hsv[:, :, 2] >= 165)).astype(np.uint8)
        wht = ((hsv[:, :, 1] <= 45) & (hsv[:, :, 2] >= 235)).astype(np.uint8)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (65, 65))
        ov = cv2.dilate(mag, k) & cv2.dilate(cool, k) & cv2.dilate(wht, k)
        if int(np.count_nonzero(ov)) < 250:
            return []
        num, _, stats, cents = cv2.connectedComponentsWithStats(ov, connectivity=8)
        cards: List[Tuple[int, int]] = []
        for i in range(1, num):
            if int(stats[i, cv2.CC_STAT_AREA]) < 250:
                continue
            cx = int(cents[i][0]) + 280
            cy = int(cents[i][1]) + 90
            x1, y1 = max(280, cx - 75), max(90, cy - 75)
            x2, y2 = min(1260, cx + 75), min(480, cy + 75)
            sub = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
            m_c = int(np.count_nonzero((sub[:, :, 0] >= 125) & (sub[:, :, 0] <= 170) & (sub[:, :, 1] >= 55) & (sub[:, :, 2] >= 165)))
            c_c = int(np.count_nonzero((sub[:, :, 0] >= 38) & (sub[:, :, 0] <= 124) & (sub[:, :, 1] >= 55) & (sub[:, :, 2] >= 165)))
            w_c = int(np.count_nonzero((sub[:, :, 1] <= 45) & (sub[:, :, 2] >= 235)))
            d_c = int(np.count_nonzero(sub[:, :, 2] <= 90))
            if m_c >= 450 and c_c >= 250 and w_c >= 900 and d_c >= 1200:
                cards.append((cx, cy))
        cards.sort(key=lambda pt: pt[0])
        return cards

    @classmethod
    def _has_bottom_run_controls(cls, img: np.ndarray, *, strict: bool = False) -> bool:
        """Detect bottom-left Flip (190,622) + bottom-right Jump (1090,622) circular HUD controls.
        Calibrated on dark arenas AND bright orange-red lava (炎之窟):
          - Real combat frames: fw=1044..1364, jw=1254..1330, d135=(4168..6712, 6072..6417)
          - Lobby / Prep / Shop / Settlement: fw<=213, jw<=176
        """
        flip = cv2.cvtColor(img[577:667, 145:235], cv2.COLOR_BGR2HSV)
        jump = cv2.cvtColor(img[577:667, 1045:1135], cv2.COLOR_BGR2HSV)
        fw = int(np.count_nonzero((flip[:, :, 2] >= 215) & (flip[:, :, 1] <= 45)))
        jw = int(np.count_nonzero((jump[:, :, 2] >= 215) & (jump[:, :, 1] <= 45)))
        fd = int(np.count_nonzero(flip[:, :, 2] <= 135))
        jd = int(np.count_nonzero(jump[:, :, 2] <= 135))
        # Normal bright HUD: both have crisp white icons (>=650px) inside translucent dark discs (>=3500px)
        if fw >= 650 and jw >= 650 and fd >= 3500 and jd >= 3500:
            return True
        # Darkened Ult overlay (e.g. arena_exp_10_run_90s or active monochrome Ult with visible white Flip/Jump glyphs)
        if strict:
            return False
        if fd >= 5500 and jd >= 5500 and (
            cls.is_ultimate_ready(img)
            or (fw >= 180 and jw >= 180 and cls.is_ult_monochrome_active(img))
        ):
            return True
        return False

    @classmethod
    def is_3v3_route_start_hud(cls,img):
        """Shared recording/replay clock: include actual controls sliding up on the first rendered frame."""
        if cls.looks_like_relay_overlay(img):return False
        if cls._has_bottom_run_controls(img):return True
        if img is None or img.shape[:2]!=(720,1280):return False
        for x in (190,1090):
            hsv=cv2.cvtColor(img[570:720,x-50:x+50],cv2.COLOR_BGR2HSV)
            white=(hsv[:,:,2]>=215)&(hsv[:,:,1]<=45)
            if int(white[75:].sum())<500 or int((hsv[:,:,2]<=135).sum())<10500:return False
        return True

    @staticmethod
    @lru_cache(maxsize=1)
    def _relay_title_template():
        path=Path(__file__).resolve().parents[2]/"assets"/"templates"/"relay_title.png"
        return cv2.imread(str(path),cv2.IMREAD_GRAYSCALE) if path.exists() else None

    @classmethod
    def looks_like_relay_overlay(cls,img):
        """Live 3V3 training relay keeps background battle art that can fake HUD.
        The distinctive green 选择忍者接力 header must override run/boss pixels.
        """
        if img is None or img.shape[0]<110 or img.shape[1]<800:return False
        patch=img[30:115,480:800];hsv=cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)
        green=((hsv[:,:,0]>=35)&(hsv[:,:,0]<=90)&(hsv[:,:,1]>=95)&(hsv[:,:,2]>=190))
        if green.sum()<900:return False
        template=cls._relay_title_template()
        if template is None:return False
        gray=cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY)
        return float(cv2.matchTemplate(gray,template,cv2.TM_CCOEFF_NORMED).max())>=.86

    @classmethod
    def _looks_like_active_combat_hud(cls, img: np.ndarray) -> bool:
        """Fast <1ms visual check that live run/battle HUD (normal OR dragon ride OR Boss HP bar) is on screen.
        CRITICAL (caught live 2026-12-26 on 家族Boss waiting room): NEVER treat an isolated skill slot
        (especially 角色小技能 (60,200) which overlaps the captain's avatar frame in every team waiting room!)
        as active combat without Flip/Jump controls, Dragon Ride, or a Boss HP bar!
        """
        if cls.looks_like_relay_overlay(img):return False
        if cls._has_bottom_run_controls(img):
            return True
        if cls.is_dragon_ride(img) or cls.has_boss_hp_bar(img):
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

    def _advance_daily_11(
        self, img: np.ndarray, ms: Dict[str, Any], now: float, hud_elapsed: float,
        label: str, ult_xy: Optional[Tuple[int, int]], gold_ready: bool, boss_exposed: bool,
        y_offset: int = 0,
    ) -> bool:
        """双焰只选两次上方神炎。返回 True 时，本帧可以点三式。"""
        stage = int(ms.get("sub_stage", 0))
        if ms.get("burst_3rd_logged"):
            return False
        if stage == 2:
            if not gold_ready:
                return False
            ms["sub_2nd_consumed"] = True
            if not ms.get("finisher_3rd_seen"):
                ms["finisher_3rd_seen"] = True
                logger.info("[%s] 双焰11 三式就绪 t=%.2fs，等待 Boss 血条。", label, hud_elapsed)
            # 仅认当前帧。预警、上一次看到的血条和等待超时都不能触发三式。
            return boss_exposed
        if gold_ready:
            return False

        fork_ready = self.is_fire_fork_sub_orb1_ready(img)
        ring = self.active_ult_ring_sectors_81_338(img) >= 8
        if stage == 0:
            opened = ms["ult_opened_ts"]
            if ring:
                ms["ult_ring_confirmed"] = True
            # 开大动画约 1.6s，动画中主按钮会暗掉，不能反复点主键重置计时。
            if not fork_ready and not (ring and now >= opened + self.DAILY_FIRST_UPPER_SEC):
                # 满能键还在且没有出现白环时，最多补一次开大。
                if (
                    not ms.get("ult_ring_confirmed")
                    and ult_xy == self.ULTIMATE_MID_LOW_XY
                    and opened == ms.get("ult_first_attempt_ts")
                    and now >= opened + self.DAILY_FIRST_UPPER_SEC
                ):
                    self.nav.adb.tap(*ult_xy, jitter=3, delay_after=0.02)
                    ms["ult_opened_ts"] = now
                    logger.info("[%s] 双焰11 满能键仍在，重试开大 t=%.2fs。", label, hud_elapsed)
                return False
        else:
            last = ms["last_sub_tap_ts"]
            if not fork_ready:
                ms["sub_orb_cooldown_seen"] = True
            # 短暂闪烁不算第二段。冷却结束重新亮起可稍早按，漏帧则看计时和大招白环。
            relit = fork_ready and ms.get("sub_orb_cooldown_seen") and now >= last + 2.5
            timed = now >= last + self.DAILY_SECOND_UPPER_SEC and (fork_ready or ring)
            if not (relit or timed):
                return False

        x, y = self.ULT_SUB_ORBS[0]
        self.nav.adb.tap(x, y + y_offset, jitter=3, delay_after=0.02)
        ms["sub_stage"] = stage + 1
        ms["last_sub_tap_ts"] = now
        logger.info("[%s] 双焰11 第%d段选上方神炎 t=%.2fs，开大后 %.2fs（%s）。",
                    label, stage + 1, hud_elapsed, now - ms["ult_opened_ts"],
                    "按键亮起" if fork_ready else "计时+白环")
        return False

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
        bounty_mvp_burst: bool = False,
        mvp_state: Optional[Dict[str, Any]] = None,
        hold_opening_runway: bool = True,
        seasonal_event_combat: bool = False,
    ) -> Tuple[float, float, float]:
        """Execute 1 low-latency combat cycle tailored for Bounty MVP Burst, General Boss, OR Arena:
        - Bounty MVP (`bounty_mvp_burst=True`, e.g. 每日悬赏/召令悬赏/受邀悬赏):
          Open a charged Ult at 12s or on an earlier Boss warning. In 每日悬赏 choose the upper
          branch twice, then tap the golden third skill once when the Boss HP bar is visible.
          双焰小椒 automatically performs the final attack after the third skill.
        - Other Boss modes (`is_arena=False, bounty_mvp_burst=False`, e.g. 雪落忍界/家族首领/地区):
          Standard Boss-exposed Ult + high-damage `22` combo + active dodging for maximum total DPS.
        - Arena (`is_arena=True`):
          Smart Ult timing & skill conservation + pure fixed-frequency Jump rhythm.
        Returns updated `(ult_burst_until, ult_ready_since, last_any_weapon_ts)`.
        """
        now = time.time()
        ms = mvp_state if mvp_state is not None else {}
        if not is_arena and not seasonal_event_combat and ssplus.is_ssplus(label):
            last_any_weapon_ts = ssplus.combat_tick(
                self, img, label, now, hud_elapsed, ms, last_slot_tap, last_any_weapon_ts
            )
            return 0.0, 0.0, last_any_weapon_ts

        # 0. Pre-scan Ultimate readiness first so early-Ult window knows whether Ult is truly charged!
        #    In seasonal Multiplayer (雪落多人), forbid top-left (63,67) so bright snow/sky NEVER false-triggers;
        #    in seasonal Solo (雪落单人, single ninja e.g. 极刃·血影), top-left (63,67) IS the actual Ult orb!
        is_solo_seasonal = seasonal_event_combat and ("单人" in (label or ""))
        blood_center, blood_full = self.bloodshadow_ult_orb(img) if is_solo_seasonal else (None, False)
        if seasonal_event_combat:
            ult_xy = (blood_center if blood_full else None) if blood_center is not None else self.seasonal_ult_ready_xy(img, solo=is_solo_seasonal)
        else:
            allow_top = not (label or "").startswith("讨伐鬼族") and not ms.get("role")
            ult_xy = self.detect_ultimate_ready_xy(img, is_bounty=(not is_arena), allow_top=allow_top)
        # 标准 Boss HUD 共用角色操作，保留各玩法自己的开大时机和每日悬赏的武器同步。
        role = button = orb = None
        if not is_arena and not seasonal_event_combat and (bounty_mvp_burst or boss_exposed or ms.get("role")):
            previous = ms.get("role")
            button = ninja_combat.observe_role(img, ms, last_slot_tap, label)
            role = ms.get("role")
            if previous and role != previous:
                ult_burst_until = ult_ready_since = last_any_weapon_ts = 0.
                ms.pop("ult_xy", None)
            if role in ("卫鲤", "紫原"):
                orb = ninja_combat.ready_orb(img)
                ult_xy = orb[0] if orb else None
            elif role and ult_xy:
                orb = (ult_xy, ms.get("offset", 0), False)
        ult_ready = ult_xy is not None

        #    Bounty / Boss opening coin runway BEFORE trigger:
        #    - 每日悬赏满能后，跑图到 12s 或提前看到 WARNING 就开大。
        #    - For non-Boss minigames (家族备战副本 / 工坊 / 家族战团队战), hold_opening_runway=False so they
        #      NEVER freeze for 18s waiting for a non-existent Boss HP bar!
        daily_11 = bounty_mvp_burst and not is_arena and (
            (label or "").startswith("每日悬赏") or role == "双焰"
        )
        early_ult_window = False
        if bounty_mvp_burst and not is_arena:
            if ms.get("warning_ts", 0.0) == 0.0 and self.has_boss_warning_banner(img):
                ms["warning_ts"] = now
                logger.info(
                    "[%s] [悬赏抢MVP] 检测到 Boss WARNING!! 预警(t=%.2fs)。",
                    label, hud_elapsed,
                )
            warn_ts = float(ms.get("warning_ts", 0.0))
            pre_ult_runway = hud_elapsed >= self.BOUNTY_OPEN_SEC and ult_ready
            early_ult_window = pre_ult_runway or (
                warn_ts > 0.0 and (ult_ready or (not daily_11 and now - warn_ts >= 1.5))
            )

        # 0b. Dedicated High-DPS Seasonal / Warm-Snow Boss & Roguelike Combat (雪落忍界多人/单人 & 未来同类肉鸽活动):
        #     Official mechanics (37_multi_bonus.png):
        #     - 飞剑 (307, 535): max 7 floating swords, shoots straight ahead -> burst-fire 3-4 taps at rope height!
        #     - 剑反 (972, 536): recalls all stuck flying swords for massive pull-back burst & refills all 7 swords!
        #       NEVER fire 剑反 before emptying 飞剑 (wastes 剑反 CD while 6 swords sit unused!).
        #     - 5.5s Boss hysteresis (`last_boss_seen_ts`) so Ultimate cut-ins & low-HP white bars NEVER stall DPS!
        #     - Close-range multi-color barrage dodge (`has_seasonal_barrage_ahead`: RED + CYAN Ice/何罗神 + PURPLE)!
        #     - ZERO downward FLIP_XY on corridors/cliffs/water! Stay near rope height so 100% of 飞剑 hit Boss!
        if seasonal_event_combat and not is_arena:
            is_solo_room = "单人" in (label or "")
            is_snow_multi = "多人" in (label or "") and any(k in (label or "") for k in ("雪落", "暖雪"))
            # Specialized sword-tech state before generic ult handling: do not consume normal skills or jump while executing it.
            if is_solo_room:
                handled,ult_burst_until=self._bloodshadow_ult_tick(img,ms,last_slot_tap,now,ult_burst_until)
                if handled:
                    return ult_burst_until,ult_ready_since,last_any_weapon_ts
            if boss_exposed:
                if not ms.get("boss_visible"):
                    logger.info("[%s] Boss血条已核验，结束跑图保能量阶段，启用飞剑/剑反和武器爆发；大招%s。", label, "已满" if ult_ready else "尚未满")
                ms["last_boss_seen_ts"] = now
                ms["boss_visible"] = True
            elif now - float(ms.get("last_boss_seen_ts", 0.0)) > 3.0:
                ms["boss_visible"] = False
            boss_active = boss_exposed or (
                ms.get("last_boss_seen_ts", 0.0) > 0.0 and now < ult_burst_until
                and (now - float(ms.get("last_boss_seen_ts", 0.0))) <= 5.5
            )
            if blood_center is not None:
                ms["bloodshadow_orb_seen"] = True
            if is_solo_room and blood_full and boss_exposed and not ms.get("bloodshadow_stage"):
                last_probe = float(last_slot_tap.get("__seasonal_ult_probe__", -100.0))
                if now - last_probe >= .80:
                    logger.info("[%s] 极刃血影红白圆环满能(%d,%d)，优先释放忍术！", label, *blood_center)
                    ms["ult_xy"] = blood_center
                    ms["ult_opened_ts"] = now
                    ms["bloodshadow_cast_probe_ts"] = now
                    self.nav.adb.tap(*blood_center, jitter=2, delay_after=.02)
                    last_slot_tap["__seasonal_ult_probe__"] = time.time()
                    # Do not issue a batch of sword/weapon taps on a frame that just started the ult.
                    return ult_burst_until, ult_ready_since, last_any_weapon_ts
                if now - last_probe < .45:
                    return ult_burst_until, ult_ready_since, last_any_weapon_ts
            band_u, band_l = self.seasonal_barrage_bands(img)
            direct_hit = self.seasonal_direct_hit_px(img)
            lower_threat = band_l >= 700 or direct_hit >= 280
            upper_threat = band_u >= 900
            swords_ready = self.is_seasonal_swords_ready(img)
            recall_ready = self.is_seasonal_recall_ready(img)

            def _fire_burst(pts: List[Tuple[int, int]], gap: float = 0.0) -> None:
                if hasattr(self.nav.adb, "tap_burst"):
                    self.nav.adb.tap_burst(pts, jitter=4, gap_sec=gap)
                else:
                    for bx_t, by_t in pts:
                        self.nav.adb.tap(bx_t, by_t, jitter=4, delay_after=max(0.02, gap))

            # 1) Multi transition corridor / rope runway between Elite Bosses (NOT Boss fight, NOT active Ult):
            #    STRICTLY ZERO downward FLIP_XY (avoid wall/pit death after Elite Bosses!).
            #    If visually upside-down under the rope (right button is ↑), IMMEDIATELY tap JUMP_XY (1090,622)
            #    to flip back ON TOP of the rope before hitting any cliff/wall!
            is_upside_down = self.is_upside_down_hud(img)
            if (not boss_active) and now >= ult_burst_until:
                if is_upside_down:
                    self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=4, delay_after=0.03)
                    ms["flipped_under_rope"] = False
                    return ult_burst_until, ult_ready_since, last_any_weapon_ts
                ms["flipped_under_rope"] = False
                # Both modes: reserve flying swords and energy until a boss
                # actually appears. No blind jumping on the two coin rows.
                return ult_burst_until, ult_ready_since, last_any_weapon_ts

            # 2) Low-Latency 7-Sword Machine Gun: 飞剑 (307,535) 2-shot burst -> instant 剑反 (972,536) recall!
            #    2-tap burst (~340ms vs 765ms for 4-tap) keeps combat loop reactive at ~2 FPS while still
            #    emptying all 7 swords within ~1.2s and instantly recalling all 7 the frame 飞剑 darkens!
            if swords_ready and (now - last_slot_tap.get("飞剑", 0.0)) >= 0.25:
                _fire_burst([self.EVENT_SWORDS_XY, self.EVENT_SWORDS_XY], gap=0.02)
                last_slot_tap["飞剑"] = time.time()
                ms["swords_fired"] = int(ms.get("swords_fired", 0)) + 2
            elif (not swords_ready) and recall_ready and (now - last_slot_tap.get("剑反", 0.0)) >= 1.2:
                self.nav.adb.tap(self.EVENT_RECALL_XY[0], self.EVENT_RECALL_XY[1], jitter=4, delay_after=0.02)
                last_slot_tap["剑反"] = time.time()
                ms["swords_fired"] = 0

            # 3) Do NOT blindly tap (60,200) on dual/tag-switch ninjas (e.g. 猎魁/双生小椒):
            #    Live-verified on live7_03->live7_04: Form #1 (Red 小椒) has 4 weapons & deals 1,000,000+ (100万+)
            #    in ONE single 10s fork-orb Ult! Tapping (60,200) swapped her out to a 2-weapon backup form!
            #    Keep main ninja in the whole fight so she carries full 4 weapons + 100万 Ult directly into 何罗神!

            # 4) Ultimate orb (ONLY mid-left (74,376)/(76,330), NEVER (63,67)!):
            #    - Probe-tap (74,376)/(76,330) every 1.4s whenever `not mono_now` so Ult fires the exact ms it hits 100%!
            #    - Once Ult IS confirmed open (`mono_now == True`):
            #      * If fork sub-orbs (185,250)/(205,405) are visible (绯斩/神炎小椒 100万 Ult!), ALWAYS pick highest-DPS
            #        2式 (`active_subs[-1]`)!
            #      * After fork sub-orbs disappear while still in `mono_now`, tap Ult orb (76,330) every 0.85s to unleash
            #        3式/4式 final finisher (and ignite standby Ults like 星闪小椒)!
            sub_hits = self.detect_ult_sub_orbs(img)
            mono_now = self.is_ult_monochrome_active(img)
            allow_new_ult = True
            multi_stage = None
            multi_layers = None
            recent_probe = False
            if is_snow_multi:
                allow_new_ult, multi_stage, multi_layers, reason = self.snow_multi_ult_decision(img, ms, now, boss_exposed)
                if multi_stage is not None and multi_stage >= int(ms.get("snow_stage_logged", 0)) and multi_stage != ms.get("snow_stage_logged"):
                    ms["snow_stage_logged"] = multi_stage
                    logger.info("[%s] 核验第%d关%s，当前血条x%s。", label, multi_stage, "何罗神" if multi_stage == 3 else "精英Boss", multi_layers or "?")
                recent_probe = now - float(ms.get("snow_ult_probe_ts", -100.0)) <= 5.0
                # A grey map or teammate animation is not evidence that OUR
                # ultimate opened. Only a recent own tap or confirmed burst
                # can enable segmented/final moves, including during HP hold.
                mono_now = mono_now and (recent_probe or now < ult_burst_until)
                if recent_probe and (mono_now or len([p for p in sub_hits if p != (182, 330)]) >= 2):
                    cast_stage = ms.get("snow_ult_probe_stage")
                    if cast_stage is not None and (multi_stage is None or multi_stage == cast_stage):
                        used = ms.setdefault("snow_ult_used_stages", set())
                        if cast_stage not in used and not mono_now:
                            logger.info("[%s] 第%d关已核验双分段忍术按钮，确认开大成功。", label, cast_stage)
                        used.add(cast_stage)
                        if cast_stage < 3:
                            allow_new_ult = False
                        if not mono_now and now >= ult_burst_until:
                            ult_burst_until = now + 11.5
                if ult_ready and not allow_new_ult and not mono_now and now >= ult_burst_until:
                    hold_key = (multi_stage, reason)
                    if ms.get("snow_ult_hold_key") != hold_key:
                        logger.info("[%s] 大招已保留：第%s关，血条x%s，%s。继续武器/飞剑蓄能。", label, multi_stage or "?", multi_layers or "?", reason)
                        ms["snow_ult_hold_key"] = hold_key
                elif allow_new_ult:
                    ms.pop("snow_ult_hold_key", None)
            if is_solo_room:
                mono_now = mono_now and (now - float(ms.get("ult_opened_ts", 0.0))) <= 12.0
                if ms.get("bloodshadow_orb_seen"):
                    mono_now = False
                    if blood_center is not None:
                        allow_new_ult = False  # this hero uses the exact red/white ring and priority tap above
            active_subs = [p for p in sub_hits if p != (182, 330)] if (not mono_now and now >= ult_burst_until) else sub_hits

            if mono_now:
                if now >= ult_burst_until:
                    logger.info("[%s] 确认进入大招爆发态(mono=True)，全力打满分段忍术与终结式！", label)
                    ult_burst_until = now + 11.5
                    ms["ult_opened_ts"] = now
                if active_subs and (now - last_slot_tap.get("__seasonal_sub__", 0.0)) >= 0.65:
                    # Pick 2式 (bottom fork orb) for maximum total Boss DPS!
                    sx_u, sy_u = active_subs[-1]
                    logger.info("[%s] 点击高爆发分段忍术子球(%d,%d)！", label, sx_u, sy_u)
                    self.nav.adb.tap(sx_u, sy_u, jitter=4, delay_after=0.02)
                    last_slot_tap["__seasonal_sub__"] = time.time()
                elif (now - float(ms.get("ult_opened_ts", 0.0))) >= 1.2 and (now - last_slot_tap.get("__seasonal_ult_fin__", 0.0)) >= 0.85:
                    # Trigger 3式/4式 finisher or ignite standby laser beam (Solo uses top-left (63,67), Multi uses (76,330))!
                    u_act_xy = ms.get("ult_xy") or (self.ULTIMATE_TOP_XY if is_solo_room else (76, 330))
                    self.nav.adb.tap(u_act_xy[0], u_act_xy[1], jitter=4, delay_after=0.02)
                    last_slot_tap["__seasonal_ult_fin__"] = time.time()
            elif ult_ready and allow_new_ult and not (is_snow_multi and active_subs and (recent_probe or now < ult_burst_until)) and (now - last_slot_tap.get("__seasonal_ult_probe__", 0.0)) >= 1.1:
                if is_snow_multi:
                    ms["snow_ult_probe_ts"] = now
                    ms["snow_ult_probe_stage"] = multi_stage
                    if now - float(ms.get("snow_ult_probe_log_ts", -100.0)) >= 5.0 or ms.get("snow_ult_probe_log_stage") != multi_stage:
                        logger.info("[%s] 第%s关血条x%s，检测到满能候选(%d,%d)，尝试开大；等待爆发态核验。", label, multi_stage or "?", multi_layers or "?", *ult_xy)
                        ms["snow_ult_probe_log_ts"] = now
                        ms["snow_ult_probe_log_stage"] = multi_stage
                else:
                    logger.info("[%s] 大招满能(%d,%d)，立即开大爆发！", label, ult_xy[0], ult_xy[1])
                ms["ult_xy"] = ult_xy
                ms["ult_opened_ts"] = now
                self.nav.adb.tap(ult_xy[0], ult_xy[1], jitter=4, delay_after=0.02)
                last_slot_tap["__seasonal_ult_probe__"] = time.time()
            elif (not is_solo_room) and active_subs and (not is_snow_multi or recent_probe or now < ult_burst_until) and (now - last_slot_tap.get("__seasonal_sub__", 0.0)) >= 0.65:
                sx_u, sy_u = active_subs[-1]
                self.nav.adb.tap(sx_u, sy_u, jitter=4, delay_after=0.02)
                last_slot_tap["__seasonal_sub__"] = time.time()

            # 5) Calibrated Weapons / Fire Fist Ult Charges (520,622) / Link / Summon!
            in_ult = mono_now or (now < ult_burst_until)
            for name, (sx, sy) in self.SKILL_SLOTS:
                if name == "角色小技能":
                    continue
                slot_cd = 0.55 if (in_ult and name == "副武器") else (1.1 if in_ult else 1.15)
                if (now - last_slot_tap.get(name, 0.0)) < slot_cd:
                    continue
                is_ready_btn = self.is_skill_slot_ready(img, sx, sy) or self.is_skill_slot_ready(img, sx - 8, sy - 6)
                if (not is_ready_btn) and name == "副武器" and in_ult:
                    is_ready_btn = self.is_3v3_slot_ready(img, sx, sy)
                if is_ready_btn:
                    logger.info("[%s] 检测到「%s」就绪，立即释放消弹幕/打伤充能！", label, name)
                    self.nav.adb.tap(sx - 4, sy - 3, jitter=4, delay_after=0.02)
                    ts_w = time.time()
                    last_slot_tap[name] = ts_w
                    last_any_weapon_ts = ts_w

            # 6) Top-Only 2-Band Smart Survival Dodge (100% ZERO downward rope flips -> never sliced under Boss 2
            #    or walled in corridors! On 何罗神 flat water, short safe slide under heavy upper cyan rain!):
            if is_upside_down:
                self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=4, delay_after=0.02)
                ms["flipped_under_rope"] = False
            elif direct_hit >= 280 and band_u < 3200:
                if direct_hit >= 1400 and band_u < 1200:
                    _fire_burst([self.JUMP_XY, self.JUMP_XY], gap=0.11)
                else:
                    self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=5, delay_after=0.02)
            elif lower_threat and band_u < int(band_l * 0.85):
                _fire_burst([self.JUMP_XY, self.JUMP_XY], gap=0.11)
            elif boss_exposed and (not self.is_flip_down_arrow_icon(img)) and band_u >= 2400 and band_l <= 1600 and (now - last_slot_tap.get("__dodge_low__", 0.0)) >= 2.2:
                # 何罗神 flat water surface ONLY: safe crouch/slide under dense upper cyan rain (zero pit risk!)
                self.nav.adb.swipe(self.FLIP_XY[0], self.FLIP_XY[1], self.FLIP_XY[0], self.FLIP_XY[1], duration_ms=300, delay_after=0.02, humanize=False)
                last_slot_tap["__dodge_low__"] = time.time()
            elif (not is_solo_room) and (not upper_threat) and tick % 5 == 0 and (not self.has_coin_row_ahead(img)):
                self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=5, delay_after=0.02)
            return ult_burst_until, ult_ready_since, last_any_weapon_ts

        is_ghost_hunt = False
        boss_grace = 4.5
        if boss_exposed and not is_arena:
            ms["last_boss_seen_ts"] = now
        boss_active = boss_exposed or (
            (not is_arena)
            and ms.get("last_boss_seen_ts", 0.0) > 0.0
            and (now - float(ms.get("last_boss_seen_ts", 0.0))) <= boss_grace
        )

        coin_row_ahead = self.has_coin_row_ahead(img)
        if (
            not is_arena
            and hold_opening_runway
            and not (boss_active or early_ult_window or now < ult_burst_until)
        ):
            # 开局跑道与多Boss换场银币跑道：严禁乱跳、严禁空放技能，贴地吃满银币给大招攒能！
            if self.is_upside_down_hud(img):
                self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=4, delay_after=0.03)
            if is_ghost_hunt or ms.get("last_boss_seen_ts", 0.0) > 0.0 or hud_elapsed < 25.0 or coin_row_ahead:
                return ult_burst_until, ult_ready_since, last_any_weapon_ts

        # 1. Pre-scan ready skill slots & front-corridor danger (skip 角色小技能 (60,212) so dual/tag-switch ninjas
        #    like 双焰小椒/猎魅 NEVER get swapped out from their full-Ult main ninja!)
        ready_slots: List[Tuple[str, Tuple[int, int]]] = [
            (name, xy)
            for name, xy in self.SKILL_SLOTS
            if name != "角色小技能"
            and (
                self.is_skill_slot_ready(img, xy[0], xy[1])
                or (not is_arena and self.is_skill_slot_ready(img, xy[0] - 8, xy[1] - 6))
            )
            and (now - last_slot_tap.get(name, 0.0)) >= 1.5
        ]
        low_hp = self.is_player_hp_low(img) if is_arena else False
        danger_ahead = self.has_danger_ahead(img) if is_arena else False

        # 2. Ultimate readiness & smart conservation/firing trigger (supports top-left (63,67), mid-low (74,376) & mid (76,330)!)
        locked_ult_xy = ms.get("ult_xy") if (now < ult_burst_until and ms.get("ult_xy")) else None
        probe_fallback_xy = (
            self.ULTIMATE_TOP_XY
            if (not is_arena and allow_top and mimic_combat.gauge(img) is None and self._has_top_left_ult_orb(img))
            else (
                self.ULTIMATE_MID_LOW_XY
                if (not is_arena and (bounty_mvp_burst or tick % 2 == 0))
                else self.ULTIMATE_XY
            )
        )
        active_ult_xy = locked_ult_xy or ult_xy or probe_fallback_xy
        if ult_xy is not None and not locked_ult_xy:
            ms["ult_xy"] = ult_xy

        # 2a. Priority fast-path for active Bounty MVP 1-1-3 combo!
        #     MUST run BEFORE `if ult_ready:` because the main Ult orb stays glowing (or flickers at (76,330))
        #     for 1~2s right after opening Ult and during 1式 animations — previously `if ult_ready:` blocked
        #     1式 detection for 1.4~2.9s!
        #     Live-calibrated rhythm: 开大(t≈12s/WARNING) -> 1式亮起(+1.6s)秒点1式 -> CD结束(+2.85s)秒点1式
        #     -> 3式黄金虎头亮起(+2.5s)留手等Boss -> Boss露血瞬间 副/主武器+3式 同步瞬发抢MVP！
        in_mvp_burst_active = bounty_mvp_burst and (not is_arena) and (now < ult_burst_until)
        # 三式也会被满能检测识别。即便超过爆发计时，也不能把它当新一轮大招点掉。
        daily_gold = daily_11 and self.is_3rd_ult_finisher_ready(img)
        fire_daily_third = False
        shared_ult = role is not None and not (role == "双焰" and daily_11)
        if shared_ult:
            used = ninja_combat.play_ultimate(
                self, img, label, now, hud_elapsed, ms, last_slot_tap,
                boss_exposed or early_ult_window, orb, button
            )
            ult_burst_until = ms["ult_opened_ts"] + 14.5 if "ult_opened_ts" in ms else 0.
            if used:
                return ult_burst_until, 0., last_any_weapon_ts
            if role == "紫原":
                ready_slots = [(name, xy) for name, xy in ready_slots if xy != self.SECONDARY_WEAPON_XY
                               and not (xy == self.ACTIVE_SKILL_XY and now - last_slot_tap.get("link", -100) < 1.35)]
        elif daily_11 and (in_mvp_burst_active or daily_gold):
            fire_daily_third = self._advance_daily_11(
                img, ms, now, hud_elapsed, label, ult_xy, daily_gold, boss_exposed,
            )
        elif in_mvp_burst_active:
            sub_stage = int(ms.get("sub_stage", 0))
            last_sub_ts = float(ms.get("last_sub_tap_ts", 0.0))
            ult_opened_ts = float(ms.get("ult_opened_ts", now))
            orb1_ready = self.is_fire_fork_sub_orb1_ready(img)
            finisher_ready = self.is_3rd_ult_finisher_ready(img)
            sub1_xy = self.ULT_SUB_ORBS[0]
            # Live-calibrated (f015/f026/f029): active-Ult 3式 golden Tiger orb sits dead-center at (76, 330),
            # unless this ninja uses the top-left (63, 67) Ult slot!
            finisher_xy = self.ULTIMATE_TOP_XY if active_ult_xy == self.ULTIMATE_TOP_XY else self.ULTIMATE_XY

            # Direct visual lock-on: if the golden 3式 Tiger Head is already glowing, promote straight to Stage 2!
            if finisher_ready and sub_stage < 2:
                sub_stage = 2
                ms["sub_stage"] = 2
                ms["sub_2nd_consumed"] = True

            if sub_stage == 0:
                ring_sec = self.active_ult_ring_sectors_81_338(img)
                if ring_sec >= 8:
                    ms["ult_ring_confirmed"] = True
                if orb1_ready:
                    ms["sub_stage"] = 1
                    ms["last_sub_tap_ts"] = now
                    ms["sub_orb_cooldown_seen"] = False
                    ms["ult_ring_confirmed"] = True
                    logger.info(
                        "[%s] [悬赏11爆发] 第1/2次极速点击「1式」(%d,%d) (开大+%.2fs, Boss露血=%s)！",
                        label, sub1_xy[0], sub1_xy[1], now - ult_opened_ts, boss_active,
                    )
                    self.nav.adb.tap(sub1_xy[0], sub1_xy[1], jitter=3, delay_after=0.02)
                elif (
                    (not ms.get("ult_ring_confirmed", False))
                    and active_ult_xy != self.ULTIMATE_TOP_XY
                    and (now - ult_opened_ts) >= 0.45
                    and (now - last_slot_tap.get("__ult_retry__", 0.0)) >= 0.45
                    and (now - float(ms.get("ult_first_attempt_ts", ult_opened_ts))) <= 12.0
                ):
                    # Active Ult white ring (sec338 >= 8) NOT yet visible: either Ult was ~95% charged on runway
                    # (picking up final coins) or opening tap got dropped! Re-tap main Ult orb every 0.45s until
                    # the active Ult ring or 1式/2式 fork orbs confirm Ult genuinely opened!
                    self.nav.adb.tap(active_ult_xy[0], active_ult_xy[1], jitter=3, delay_after=0.02)
                    last_slot_tap["__ult_retry__"] = now
                    ms["ult_opened_ts"] = now
                    ult_burst_until = max(ult_burst_until, now + 13.5)
                elif boss_active and (now - ult_opened_ts) >= 2.2:
                    # Non-fork single/continuous Ult fallback once Boss HP bar is exposed
                    self.nav.adb.tap(finisher_xy[0], finisher_xy[1], jitter=3, delay_after=0.02)
            elif sub_stage == 1:
                if not orb1_ready:
                    ms["sub_orb_cooldown_seen"] = True
                elif ms.get("sub_orb_cooldown_seen", False):
                    # 1st 1式 finished CD and 2nd 1式 JUST lit up ("好了") -> tap IMMEDIATELY (0ms artificial delay)!
                    ms["sub_stage"] = 2
                    ms["last_sub_tap_ts"] = now
                    ms["sub_2nd_consumed"] = False
                    logger.info(
                        "[%s] [悬赏11爆发] 第2/2次极速点击「1式」(%d,%d) (距1式+%.2fs, Boss露血=%s)！",
                        label, sub1_xy[0], sub1_xy[1], now - last_sub_ts, boss_active,
                    )
                    self.nav.adb.tap(sub1_xy[0], sub1_xy[1], jitter=3, delay_after=0.02)
                elif (now - last_sub_ts) >= 0.90:
                    # Screencap stepped over a brief CD gap -> fire 2nd 1式 now!
                    ms["sub_stage"] = 2
                    ms["last_sub_tap_ts"] = now
                    ms["sub_2nd_consumed"] = False
                    logger.info(
                        "[%s] [悬赏11爆发] 第2/2次极速点击「1式」(%d,%d) (距1式+%.2fs, Boss露血=%s)！",
                        label, sub1_xy[0], sub1_xy[1], now - last_sub_ts, boss_active,
                    )
                    self.nav.adb.tap(sub1_xy[0], sub1_xy[1], jitter=3, delay_after=0.02)
                elif (now - last_sub_ts) >= 0.28:
                    # 1st tap hit cut-in lock and didn't consume the orb yet -> re-tap 1st 1式 without advancing stage!
                    ms["last_sub_tap_ts"] = now
                    self.nav.adb.tap(sub1_xy[0], sub1_xy[1], jitter=3, delay_after=0.02)
            else:
                # Stage >= 2: 2nd 1式 tapped -> ensure it consumed, then fire ready weapons + 3式 on Frame 1 of Boss!
                if not orb1_ready:
                    ms["sub_2nd_consumed"] = True
                elif not ms.get("sub_2nd_consumed", False):
                    if (now - last_sub_ts) >= 0.90:
                        ms["sub_2nd_consumed"] = True
                    elif (now - last_sub_ts) >= 0.28:
                        ms["last_sub_tap_ts"] = now
                        self.nav.adb.tap(sub1_xy[0], sub1_xy[1], jitter=3, delay_after=0.02)
                if ms.get("sub_2nd_consumed", False):
                    if finisher_ready:
                        ms["finisher_3rd_seen"] = True
                    can_cast_3rd = finisher_ready or bool(ms.get("finisher_3rd_seen", False)) or ((now - last_sub_ts) >= 1.8)
                    if boss_active:
                        if can_cast_3rd:
                            if not ms.get("burst_3rd_logged", False):
                                ms["burst_3rd_logged"] = True
                                # Launch ready weapons IMMEDIATELY right before 3式 (since 3式 cinematic hides the
                                # bottom weapon bar for ~2.6s -> casting weapon+3式 together deals BOTH bursts at once!)
                                for w_name, (wx, wy) in ready_slots:
                                    logger.info("[%s] [悬赏11爆发] Boss露血，先秒切「%s」再接3式同步爆发！", label, w_name)
                                    self.nav.adb.tap(wx, wy, jitter=3, delay_after=0.02)
                                    ts_w = time.time()
                                    last_slot_tap[w_name] = ts_w
                                    last_any_weapon_ts = ts_w
                                ready_slots = []
                                logger.info(
                                    "[%s] [悬赏11爆发] Boss血条已露！瞬间点击3式/4式(%d,%d)高爆发抢MVP！",
                                    label, finisher_xy[0], finisher_xy[1],
                                )
                            self.nav.adb.tap(finisher_xy[0], finisher_xy[1], jitter=3, delay_after=0.02)
                    else:
                        # HOLD 3式 cleanly until Boss HP bar appears; only start safety timer once 3式 is actually ready!
                        if finisher_ready or (now - last_sub_ts) >= 2.6:
                            hold_since = float(ms.get("hold_3rd_since", 0.0))
                            if hold_since == 0.0:
                                ms["hold_3rd_since"] = now
                                logger.info("[%s] [悬赏11爆发] 11连招已完成，3式就绪！留手等待Boss露血瞬间爆发...", label)
                            elif (now - hold_since) >= 4.5:
                                if not ms.get("burst_3rd_logged", False):
                                    ms["burst_3rd_logged"] = True
                                    logger.info(
                                        "[%s] [悬赏11爆发] 3式留手4.5s兜底释放(%d,%d)！",
                                        label, finisher_xy[0], finisher_xy[1],
                                    )
                                self.nav.adb.tap(finisher_xy[0], finisher_xy[1], jitter=3, delay_after=0.02)
        elif ult_ready:
            if ult_ready_since == 0.0:
                ult_ready_since = now
            should_fire_ult = True
            ult_reason = (
                "Boss已露血条，"
                if boss_active
                else (
                    "WARNING提前开大(11极速爆发)，"
                    if (early_ult_window and float(ms.get("warning_ts", 0.0)) > 0.0)
                    else ("跑图12s提前开大(11极速爆发)，" if early_ult_window else "")
                )
            )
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
                        "[%s] %s忍术大招就绪(%d,%d)，立即开大并进入分段忍术！t=%.2fs",
                        label,
                        ult_reason,
                        active_ult_xy[0],
                        active_ult_xy[1],
                        hud_elapsed,
                    )
                    ult_burst_until = now + (14.5 if bounty_mvp_burst else 12.5)
                    ms["ult_opened_ts"] = now
                    ms["ult_first_attempt_ts"] = now
                    ms["ult_ring_confirmed"] = False
                    ms["sub_stage"] = 0
                    ms["last_sub_tap_ts"] = 0.0
                    ms["sub_orb_cooldown_seen"] = False
                    ms["sub_2nd_consumed"] = False
                    ms["finisher_3rd_seen"] = False
                    ms["hold_3rd_since"] = 0.0
                    ms["burst_3rd_logged"] = False
                self.nav.adb.tap(active_ult_xy[0], active_ult_xy[1], jitter=4, delay_after=(0.02 if bounty_mvp_burst else 0.05))
                if not bounty_mvp_burst:
                    if (not is_arena) and self.is_fire_fork_sub_orb1_ready(img):
                        sx_u, sy_u = self.ULT_SUB_ORBS[1]  # 非悬赏Boss优先高总伤 2式 (205, 405)
                        self.nav.adb.tap(sx_u, sy_u, jitter=5, delay_after=0.04)
                    else:
                        sub_hits = self.detect_ult_sub_orbs(img)
                        if sub_hits:
                            sx_u, sy_u = sub_hits[-1] if (not is_arena and len(sub_hits) >= 2) else sub_hits[tick % len(sub_hits)]
                            self.nav.adb.tap(sx_u, sy_u, jitter=5, delay_after=0.04)
                last_slot_tap["__ult_probe__"] = now
        else:
            ult_ready_since = 0.0
            if now < ult_burst_until:
                # General Boss / Arena multi-stage Ult: other Boss activities prefer high-damage 2式 (22连招)
                if (not is_arena) and self.is_fire_fork_sub_orb1_ready(img):
                    sx_u, sy_u = self.ULT_SUB_ORBS[1]  # 严格点下方 2式 (205, 405)，防误触 (182, 330)
                    self.nav.adb.tap(sx_u, sy_u, jitter=5, delay_after=0.05)
                else:
                    sub_hits = self.detect_ult_sub_orbs(img)
                    if sub_hits:
                        sx_u, sy_u = sub_hits[-1] if (not is_arena and len(sub_hits) >= 2) else sub_hits[tick % len(sub_hits)]
                        self.nav.adb.tap(sx_u, sy_u, jitter=5, delay_after=0.05)
                    else:
                        fin_xy = self.ULTIMATE_TOP_XY if active_ult_xy == self.ULTIMATE_TOP_XY else self.ULTIMATE_XY
                        self.nav.adb.tap(fin_xy[0], fin_xy[1], jitter=4, delay_after=0.05)
            elif not is_arena and (boss_active or early_ult_window or (hold_opening_runway and hud_elapsed >= 18.0)):
                # Foolproof Boss DPS safeguard (works for BOTH 悬赏11爆发 AND 家族首领/地区首领 22高伤爆发!):
                # probe-tap real Ult orb every 0.9s once Boss/WARNING triggers, and enter burst lock as soon as
                # Ult actually activates (monochrome ink or fork sub-orbs visible)!
                fork_probe = self.is_fire_fork_sub_orb1_ready(img)
                sub_probe = (
                    [self.ULT_SUB_ORBS[0] if bounty_mvp_burst else self.ULT_SUB_ORBS[1]]
                    if fork_probe
                    else ([] if bounty_mvp_burst else self.detect_ult_sub_orbs(img))
                )
                ult_activated_now = bool(sub_probe) or self.is_ult_monochrome_active(img)
                if ult_activated_now:
                    ult_burst_until = now + (14.5 if bounty_mvp_burst else 12.5)
                    ms["ult_opened_ts"] = now
                    ms["ult_first_attempt_ts"] = now
                    ms["ult_ring_confirmed"] = False
                    ms["sub_stage"] = 0
                    ms["last_sub_tap_ts"] = 0.0
                    ms["sub_orb_cooldown_seen"] = False
                    ms["sub_2nd_consumed"] = False
                    ms["finisher_3rd_seen"] = False
                    ms["hold_3rd_since"] = 0.0
                    ms["burst_3rd_logged"] = False
                    if sub_probe:
                        sx_u, sy_u = sub_probe[0] if bounty_mvp_burst else (sub_probe[-1] if len(sub_probe) >= 2 else sub_probe[0])
                        ms["sub_stage"] = 1
                        ms["last_sub_tap_ts"] = now
                        if bounty_mvp_burst:
                            logger.info(
                                "[%s] [悬赏11爆发] 第1/2次极速点击「1式」(%d,%d) (Boss露血=%s)！",
                                label, sx_u, sy_u, boss_active,
                            )
                        self.nav.adb.tap(sx_u, sy_u, jitter=3, delay_after=0.02)
                elif not daily_11 and (now - last_slot_tap.get("__ult_probe__", 0.0)) >= 0.9:
                    if last_slot_tap.get("__ult_probe__", 0.0) == 0.0:
                        logger.info(
                            "[%s] %s尝试释放忍术大招(%d,%d)抢伤害/MVP！",
                            label,
                            "WARNING提前开大，" if early_ult_window and not boss_active else "Boss战已触发，",
                            active_ult_xy[0],
                            active_ult_xy[1],
                        )
                    self.nav.adb.tap(active_ult_xy[0], active_ult_xy[1], jitter=4, delay_after=0.02)
                    last_slot_tap["__ult_probe__"] = now

        # 3. Weapon / Beast / Charge Skill firing:
        #    - Arena: STRICTLY conserve skills to survive farther! NEVER dump weapons during active Ult;
        #      fire AT MOST 1 skill at a time with spaced pacing.
        #    - Bounty MVP: while executing the 1式 -> 1式 setup (`in_mvp_11_setup`), dedicate 100% of ticks to
        #      finishing 1-1 at maximum speed; the INSTANT 2nd 1式 is consumed and Boss HP bar is exposed,
        #      unleash 3式 + ALL ready 主武器 / 副武器 / 流派秘卷 / 通灵宝珠 / 连携技 together!
        in_ult_window = now < ult_burst_until
        in_mvp_11_setup = (
            bounty_mvp_burst
            and not shared_ult
            and (not is_arena)
            and in_ult_window
            and not (int(ms.get("sub_stage", 0)) >= 2 and bool(ms.get("sub_2nd_consumed", False)))
            and (now - float(ms.get("ult_opened_ts", now))) < 4.5
        )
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
        elif (boss_active or not bounty_mvp_burst) and not in_mvp_11_setup:
            for name, (sx, sy) in ready_slots:
                if name == "连携技" and not boss_active:
                    # 非Boss战阶段连携优先配合大招/刚放的武器或密集弹幕；Boss血条出现时直接全技能爆发！
                    in_burst = (now < ult_burst_until) or ((now - last_any_weapon_ts) <= 3.5)
                    if not (in_burst or self.has_danger_ahead(img)):
                        continue
                logger.info("[%s] 检测到「%s」冷却就绪，立即释放！", label, name)
                self.nav.adb.tap(sx, sy, jitter=4, delay_after=0.04)
                ts = time.time()
                last_slot_tap[name] = ts
                last_any_weapon_ts = ts

        if fire_daily_third:
            self.nav.adb.tap(*self.ULTIMATE_XY, jitter=3, delay_after=0.02)
            ms["burst_3rd_logged"] = True
            logger.info("[%s] 双焰11 Boss 血条已出现，点三式神凤破 t=%.2fs，终结技由游戏自动释放。",
                        label, hud_elapsed)

        # 4. Movement rhythm:
        #    - Silver/gold coin preservation: NEVER blind-jump/flip over a horizontal row of energy coins when safe!
        #    - Arena: skip blind jump on flat ground coin rows (no danger); otherwise fixed-frequency Jump (ZERO pit-flips!)
        #    - Bounty MVP 1-1-3 burst: stay flat on rope with ZERO jump/flip delays until 3式 fires!
        #    - Boss-runway modes (讨伐鬼族/悬赏/首领/深渊): ZERO blind jumping/flipping when Boss is absent or coins ahead;
        #      during active Boss fight, dodge ONLY real front danger/barrage (and flip right-side-up if upside down).
        #    - Non-Boss minigames (备战/工坊): active jump unless a safe coin row is directly ahead.
        in_mvp_pre_3rd = bounty_mvp_burst and not shared_ult and not is_arena and in_ult_window and (not ms.get("burst_3rd_logged", False))
        if is_arena:
            if not (coin_row_ahead and not danger_ahead):
                if tick % 2 == 0:
                    self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=6, delay_after=0.13)
                    self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=6, delay_after=0.04)
                else:
                    self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=6, delay_after=0.04)
        elif hold_opening_runway:
            if boss_exposed and not in_mvp_pre_3rd and not (
                role == "卫鲤" and "ult_opened_ts" in ms and ninja_combat.active_ring(img, ms["offset"])
            ):
                front_danger = self.has_danger_ahead(img)
                band_u, band_l = self.seasonal_barrage_bands(img)
                barrage_danger = (band_l >= 1400 and band_u < int(band_l * 0.85)) or self.seasonal_direct_hit_px(img) >= 350
                if self.is_upside_down_hud(img) and not front_danger:
                    self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=4, delay_after=0.03)
                elif front_danger or barrage_danger:
                    if front_danger or (band_l >= 1400 and band_u < 1600):
                        self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=5, delay_after=0.12)
                        self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=5, delay_after=0.03)
                    else:
                        self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=5, delay_after=0.03)
                elif coin_row_ahead:
                    # 银币/忍币攒能量阶段：稳贴绳面吃满，严禁乱跳或翻绳
                    pass
        elif (boss_exposed or not bounty_mvp_burst) and not in_mvp_pre_3rd and not (
            role == "卫鲤" and "ult_opened_ts" in ms and ninja_combat.active_ring(img, ms["offset"])
        ):
            # 非Boss小游戏（如备战/工坊）：遇到银币行且无危险时贴地吃币，其余按节奏跳跃
            if hud_elapsed >= 2.0 and not (coin_row_ahead and not self.has_danger_ahead(img)):
                if self.has_danger_ahead(img) or tick % 3 == 0:
                    self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=6, delay_after=0.14)
                    self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=6, delay_after=0.04)
                elif tick % 5 == 4:
                    self.nav.adb.tap(self.FLIP_XY[0], self.FLIP_XY[1], jitter=6, delay_after=0.04)
                else:
                    self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=6, delay_after=0.04)

        return ult_burst_until, ult_ready_since, last_any_weapon_ts

    @classmethod
    def has_mimic_boss_hp_bar(cls, img: np.ndarray) -> bool:
        """Boss HP bar detector for 拟态特训: accepts standard colored Boss HP bar PLUS
        bright yellow-white hit-flash Boss HP bars (f_049: dark=3420, bright_yw=5010)
        while staying 0% false-positive on coin runways (dark=0) and WARNING!! (bright_yw=0).
        """
        if cls.has_boss_hp_bar(img):
            return True
        if img is None or img.size == 0 or img.shape[0] < 95 or img.shape[1] < 840:
            return False
        roi = img[58:86, 440:830]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        dark = int(np.count_nonzero(hsv[:, :, 2] <= 55))
        bright_yw = int(
            np.count_nonzero(
                (hsv[:, :, 2] >= 210)
                & ((hsv[:, :, 1] <= 80) | ((hsv[:, :, 0] >= 16) & (hsv[:, :, 0] <= 42)))
            )
        )
        return 2200 <= dark <= 7000 and bright_yw >= 1800

    @classmethod
    def mimic_ult_ready_xy(cls, img: np.ndarray) -> Optional[Tuple[int, int]]:
        """拟态特训只在满环时开大。有中部按钮时，角落的状态图标不能代替按键。"""
        meter = mimic_combat.gauge(img)
        if meter is not None:
            return meter.xy if meter.ready else None
        return cls.mimic_top_ult_ready_xy(img)

    @classmethod
    def mimic_top_ult_ready_xy(cls, img: np.ndarray) -> Optional[Tuple[int, int]]:
        if img is None or not cls._has_top_left_ult_orb(img):
            return None
        tx, ty = cls.ULTIMATE_TOP_XY
        patch = cv2.cvtColor(img[ty-62:ty+62, tx-62:tx+62], cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(patch)
        white = (v >= 220) & (s <= 55)
        gold = (h <= 34) & (s >= 120) & (v >= 180)
        if all(np.count_nonzero(m & white) >= 5 and np.count_nonzero(m & gold) < 5
               for m in cls._ULT_TOP_SECTORS):
            return tx, ty
        return None

    @classmethod
    def is_skill_slot_silenced(cls, img: np.ndarray, cx: int, cy: int) -> bool:
        """Detect red-ring prohibition overlay (🚫) on silenced weapon/summon slots (f_001: 7-8/8 octants)."""
        if img is None or img.size == 0:
            return False
        h, w = img.shape[:2]
        if cy - 52 < 0 or cy + 52 > h or cx - 52 < 0 or cx + 52 > w:
            return False
        patch = cv2.cvtColor(img[cy - 52 : cy + 52, cx - 52 : cx + 52], cv2.COLOR_BGR2HSV)
        rm = ((patch[:, :, 0] <= 7) | (patch[:, :, 0] >= 172)) & (patch[:, :, 1] >= 150) & (patch[:, :, 2] >= 140)
        roct = sum(1 for m in cls._OCT_MASKS if int(np.count_nonzero(m & rm)) >= 12)
        if roct >= 6:
            return True
        # 禁用标志闪白时红色会褪掉。识别斜杠和浅红外圈，避免把冷却中的技能当成可用。
        pale_red = ((patch[:, :, 0] <= 9) | (patch[:, :, 0] >= 171)) & (patch[:, :, 1] > 38) & (patch[:, :, 2] > 95)
        if sum(np.count_nonzero(m & pale_red) >= 8 for m in cls._OCT_MASKS) < 6:
            return False
        white = (patch[:, :, 1] < 75) & (patch[:, :, 2] > 190)
        return sum(np.trace(white[:, ::-1], offset=d) for d in range(-4, 5)) >= 450

    @classmethod
    def is_ghost_slot_silenced(cls, img: np.ndarray, cx: int, cy: int) -> bool:
        """Detect both standard red 🚫 silence AND 讨伐鬼族 thick white/red diagonal 🚫 weapon lock."""
        if cls.is_skill_slot_silenced(img, cx, cy):
            return True
        if img is None or img.size == 0 or cy < 48 or cx < 48 or cy + 48 > img.shape[0] or cx + 48 > img.shape[1]:
            return False
        p = img[cy - 48 : cy + 48, cx - 48 : cx + 48]
        hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)
        d_w = 0
        for d in range(-30, 31):
            sub = hsv[48 - d - 3 : 48 - d + 4, 48 + d]
            d_w += int(((sub[:, 1] <= 70) & (sub[:, 2] >= 185)).sum())
        if d_w < 200:
            return False
        yy, xx = np.ogrid[-48:48, -48:48]
        rr = np.sqrt(xx * xx + yy * yy)
        ring = (rr >= 34) & (rr <= 46)
        rim_w = int((ring & (hsv[:, :, 1] <= 70) & (hsv[:, :, 2] >= 185)).sum())
        return rim_w >= 450

    @classmethod
    def is_ghost_card_ready(cls, img: np.ndarray, cx: int, cy: int) -> bool:
        """Detect a populated, non-silenced, ready skill/supply card circle (r≈38..42px) in 讨伐鬼族 / 拟态特训.
        Live-verified 100% across ghost_live_now.png (U1..U3 & L1..L3 = Ready, WL/WR 🚫 = Silenced, empty sky = False).
        """
        if cls.is_ghost_slot_silenced(img, cx, cy):
            return False
        if img is None or img.size == 0 or cy < 42 or cx < 42 or cy + 42 > img.shape[0] or cx + 42 > img.shape[1]:
            return False
        p = img[cy - 42 : cy + 42, cx - 42 : cx + 42]
        hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)
        yy, xx = np.ogrid[-42:42, -42:42]
        rr = np.sqrt(xx * xx + yy * yy)
        dark_casing = int(((rr <= 38) & (hsv[:, :, 2] <= 55)).sum())
        bright_art = int(((rr <= 32) & (hsv[:, :, 2] >= 165)).sum())
        vivid_art = int(((rr <= 32) & (hsv[:, :, 1] >= 90) & (hsv[:, :, 2] >= 135)).sum())
        return dark_casing >= 280 and (bright_art >= 650 or vivid_art >= 650)

    @staticmethod
    def detect_ghost_enemy_x(img: np.ndarray) -> Optional[int]:
        """Detect floating green/yellow/red enemy HP bars in 讨伐鬼族 (x=420..1220, y=140..470).
        Returns the closest enemy bar center X, or None if no floating monster HP bar is visible.
        """
        if img is None or img.size == 0 or img.shape[0] < 470 or img.shape[1] < 1220:
            return None
        roi = img[140:470, 420:1220]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        hp_col = (
            ((hsv[:, :, 0] >= 25) & (hsv[:, :, 0] <= 75) & (hsv[:, :, 1] >= 130) & (hsv[:, :, 2] >= 150))
            | (((hsv[:, :, 0] <= 10) | (hsv[:, :, 0] >= 170)) & (hsv[:, :, 1] >= 160) & (hsv[:, :, 2] >= 160))
        ).astype(np.uint8)
        num, _, stats, cents = cv2.connectedComponentsWithStats(hp_col, connectivity=8)
        closest: Optional[int] = None
        for i in range(1, num):
            w = int(stats[i, cv2.CC_STAT_WIDTH])
            h = int(stats[i, cv2.CC_STAT_HEIGHT])
            a = int(stats[i, cv2.CC_STAT_AREA])
            if 18 <= w <= 115 and 6 <= h <= 18 and a >= int(w * h * 0.65):
                cx = int(cents[i][0]) + 420
                if closest is None or cx < closest:
                    closest = cx
        return closest

    # 讨伐鬼族专属双排 6 卡牌/小技能 + 两侧武器位（实机 1280x720 精确测定）
    GHOST_HUNT_SLOTS: Tuple[Tuple[str, Tuple[int, int]], ...] = (
        ("鬼族卡牌1", (522, 566)),
        ("鬼族卡牌2", (637, 567)),
        ("鬼族卡牌3", (749, 566)),
        ("鬼族小技能1", (523, 668)),
        ("鬼族连携技", (635, 668)),
        ("鬼族小技能2", (750, 669)),
        ("主武器", (381, 626)),
        ("副武器/通灵", (902, 626)),
    )

    def _perform_ghost_hunt_combat_tick(
        self,
        img: np.ndarray,
        tick: int,
        label: str,
        hud_elapsed: float,
        ult_burst_until: float,
        last_slot_tap: Dict[str, float],
        ult_ready_since: float,
        last_any_weapon_ts: float,
        ms: Dict[str, Any],
    ) -> Tuple[float, float, float]:
        """Dedicated combat controller for 讨伐鬼族 (1~3星):
        - 讨伐鬼族 has NO top-center Boss HP bar (enemies have floating mini HP bars) and a purple night sky!
        - Bottom HUD has 2 rows of 3 active cards/skills (y=566 & y=668) plus side weapons (often 🚫 silenced).
        - Ultimate charges at top-left (63,67) and drops to mid-left (74,376) when 100% ready (mimic_combat.gauge).
        - Preserves silver/gold coin runways (ZERO blind jumping/flipping when coins ahead and safe).
        - Fires ALL populated non-silenced cards, 小技能, 连携技, and full Ult for fast kills, barrage clearing & Ult charging!
        """
        now = time.time()
        is_upside_down = self.is_upside_down_hud(img)
        coin_row_ahead = self.has_coin_row_ahead(img)
        enemy_x = self.detect_ghost_enemy_x(img)
        danger_ahead = self.has_danger_ahead(img)
        low_hp = self.is_player_hp_low(img)

        # 1. Pure silver-coin runway (no visible enemy, no front danger): stay flat on rope to eat coins & charge Ult!
        if coin_row_ahead and enemy_x is None and not danger_ahead:
            if is_upside_down:
                self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=4, delay_after=0.03)
            return ult_burst_until, ult_ready_since, last_any_weapon_ts

        # 2. Strict 100%-ready Ultimate + multi-stage role combos via mimic_combat.play_ultimate (zero false 63,67 triggers!)
        ult_state = ms.setdefault("ghost_ult", {})
        used_ult, ult_burst_until, purple = mimic_combat.play_ultimate(
            self, img, ult_state, last_slot_tap, now, hud_elapsed, label
        )

        # 3. Catch mid-air floating supply cards when not skipping a silver-coin runway
        card_xy = None if (used_ult or coin_row_ahead) else self.detect_mimic_floating_card(img)
        if card_xy is not None:
            cx_c, cy_c = card_xy
            if 540 <= cx_c <= 860 and (now - last_slot_tap.get("__ghost_card_jump__", 0.0)) >= 1.1:
                logger.info("[%s] 发现浮空补给卡牌(%d,%d)，起跳拾取！", label, cx_c, cy_c)
                if is_upside_down:
                    self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=4, delay_after=0.05)
                if cy_c < 320:
                    self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=4, delay_after=0.11)
                    self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=4, delay_after=0.02)
                else:
                    self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=4, delay_after=0.02)
                last_slot_tap["__ghost_card_jump__"] = time.time()
                return ult_burst_until, ult_ready_since, last_any_weapon_ts

        # 4. Fire ALL populated, non-silenced ready Cards / 小技能 / 连携技 / Weapons (deals DPS, clears barrages & builds Ult!)
        for name, (sx, sy) in self.GHOST_HUNT_SLOTS:
            if purple and name == "副武器/通灵":
                continue
            if (now - last_slot_tap.get(name, 0.0)) < 1.15:
                continue
            if self.is_ghost_slot_silenced(img, sx, sy):
                continue
            is_side = name in ("主武器", "副武器/通灵")
            ready = (
                (self.is_skill_slot_ready(img, sx, sy) or self.is_ghost_card_ready(img, sx, sy))
                if is_side
                else self.is_ghost_card_ready(img, sx, sy)
            )
            if ready:
                logger.info("[%s] 释放就绪「%s」(%d,%d)！", label, name, sx, sy)
                self.nav.adb.tap(sx, sy, jitter=4, delay_after=0.03)
                ts_w = time.time()
                last_slot_tap[name] = ts_w
                last_any_weapon_ts = ts_w

        # 5. Purple-sky-safe, coin-safe survival dodging (ZERO blind downward rope flips!)
        if used_ult:
            return ult_burst_until, ult_ready_since, last_any_weapon_ts
        if is_upside_down and not danger_ahead:
            self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=4, delay_after=0.02)
        elif danger_ahead or (low_hp and not coin_row_ahead):
            self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=5, delay_after=0.11)
            self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=5, delay_after=0.02)
            last_slot_tap["__ghost_dodge__"] = time.time()
        elif (not coin_row_ahead) and enemy_x is not None and enemy_x <= 980 and (now - last_slot_tap.get("__ghost_dodge__", 0.0)) >= 1.6:
            if enemy_x <= 720:
                self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=5, delay_after=0.11)
                self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=5, delay_after=0.02)
            else:
                self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=5, delay_after=0.02)
            last_slot_tap["__ghost_dodge__"] = time.time()

        return ult_burst_until, ult_ready_since, last_any_weapon_ts

    @staticmethod
    def detect_mimic_floating_card(img: np.ndarray) -> Optional[Tuple[int, int]]:
        """Detect the floating cream-parchment mid-boss Weapon Card (calibrated 52/52 on live frames:
        hits f_012=(1035,215) & f_013=(711,211) with 0 false positives on all 50 other frames!).
        Returns (cx, cy) of the card center in screen coordinates, or None.
        """
        if img is None or img.size == 0 or img.shape[0] < 400 or img.shape[1] < 1090:
            return None
        roi = img[115:390, 520:1080]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = (
            (hsv[:, :, 0] >= 14) & (hsv[:, :, 0] <= 34)
            & (hsv[:, :, 1] >= 25) & (hsv[:, :, 1] <= 130)
            & (hsv[:, :, 2] >= 210)
        ).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
        num, _, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for i in range(1, num):
            area = int(stats[i, cv2.CC_STAT_AREA])
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            if area >= 1800 and 45 <= bw <= 170 and 55 <= bh <= 185 and (area / float(max(1, bw * bh))) >= 0.36:
                return int(cents[i][0]) + 520, int(cents[i][1]) + 115
        return None

    def _perform_mimic_combat_tick(
        self,
        img: np.ndarray,
        tick: int,
        label: str,
        boss_exposed: bool,
        hud_elapsed: float,
        ult_burst_until: float,
        last_slot_tap: Dict[str, float],
        ult_ready_since: float,
        last_any_weapon_ts: float,
        ms: Dict[str, Any],
    ) -> Tuple[float, float, float]:
        """Dedicated 3-Boss combat controller for 拟态特训:
        1. Strictly Boss-HP-bar gated (only 0.9s flicker grace — NEVER wastes Ult/连携/Weapons before Boss 1
           or after Boss 1/2 dies!).
        2. During opening & inter-boss silver-coin runways (boss_alive == False): ZERO skills & ZERO jumping
           so the ninja runs flat through BOTH rows of silver coins and charges Ult to 100%!
        3. During active Boss fights (boss_alive == True):
           - Catches floating mid-air parchment Weapon Cards via timed jump/double-jump;
           - Fires strict 100%-charged Ult + multi-stage 2式/finisher;
           - Fires all non-silenced ready 主武器 / 副武器 / 连携技 / 武器卡牌 / 通灵宝珠;
           - Uses top-of-rope barrage dodge (zero blind downward pit flips).
        """
        now = time.time()
        if boss_exposed:
            ms["last_boss_seen_ts"] = now

        if not boss_exposed:
            # 短暂丢帧可以保留连招计时，不能沿用上一只 Boss 的血条发出动作。
            if now - ms.get("last_boss_seen_ts", -100.) <= .9:
                return ult_burst_until, ult_ready_since, last_any_weapon_ts
            if ms.get("mimic_boss_was_alive"):
                logger.info("[%s] Boss已退场/换场跑道：停止释放技能与跳跃，贴地吃满两排银币攒能量...", label)
                ms["mimic_boss_was_alive"] = False
            elif not ms.get("mimic_opening_logged"):
                logger.info("[%s] 开局跑道等待Boss出场：保留大招与连携，贴地吃银币攒能量...", label)
                ms["mimic_opening_logged"] = True
            ms.pop("mimic_ult", None)
            ult_burst_until = 0.0
            ult_ready_since = 0.0
            return ult_burst_until, ult_ready_since, last_any_weapon_ts

        is_upside_down = self.is_upside_down_hud(img)
        if not ms.get("mimic_boss_was_alive"):
            logger.info("[%s] Boss血条已出现(t=%.1fs)，开始检查忍术与武器就绪状态。", label, hud_elapsed)
            ms["mimic_boss_was_alive"] = True

        # 满能和分段按键优先于跳起拾卡。接力或换场后重新核验角色。
        ult_state = ms.setdefault("mimic_ult", {})
        used_ult, ult_burst_until, purple = mimic_combat.play_ultimate(
            self, img, ult_state, last_slot_tap, now, hud_elapsed, label
        )
        card_xy = None if used_ult else self.detect_mimic_floating_card(img)
        if card_xy is not None:
            cx_c, cy_c = card_xy
            if 540 <= cx_c <= 860 and (now - last_slot_tap.get("__mimic_card_jump__", 0.0)) >= 1.1:
                logger.info("[%s] 发现浮空武器卡牌(%d,%d)，起跳拾取武器卡牌！", label, cx_c, cy_c)
                if is_upside_down:
                    self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=4, delay_after=0.06)
                if cy_c < 320:
                    self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=4, delay_after=0.12)
                    self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=4, delay_after=0.02)
                else:
                    self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=4, delay_after=0.02)
                last_slot_tap["__mimic_card_jump__"] = time.time()
                return ult_burst_until, ult_ready_since, last_any_weapon_ts

        # 3. Weapons + 连携技 + Picked-up Weapon Card slot (755,622) + 通灵宝珠 (skip silenced 🚫 slots!)
        mimic_slots = (
            ("主武器", self.PRIMARY_WEAPON_XY),
            ("副武器", self.SECONDARY_WEAPON_XY),
            ("连携技", self.ACTIVE_SKILL_XY),       # Live-verified on f_004/f_031/f_036: (636, 622) is 连携技(唤潮)!
            ("武器卡牌", (755, 622)),              # Dedicated open card slot between 连携(636) and 通灵(900)!
            ("通灵宝珠", self.LINK_SKILL_XY),      # Live-verified on f_001..f_049: (900, 622) is 通灵!
        )
        recent_card_catch = (now - float(last_slot_tap.get("__mimic_card_jump__", 0.0))) <= 12.0
        for name, (sx, sy) in mimic_slots:
            if purple and name == "副武器":
                # 紫原的 520 是形态切换，不能再按副武器点回去。
                continue
            if purple and name == "连携技" and (
                not ult_state.get("attack_confirmed") or now - last_slot_tap.get("link", -100.) < 1.35
            ):
                continue
            if (now - last_slot_tap.get(name, 0.0)) < 1.35:
                continue
            if self.is_ghost_slot_silenced(img, sx, sy):
                continue
            is_ready = self.is_skill_slot_ready(img, sx, sy) or self.is_skill_slot_ready(img, sx - 8, sy - 6)
            if (not is_ready) and name == "武器卡牌":
                # 拾取的补给卡牌（无论起跳还是贴地撞到）随时检测就绪并释放打伤害/清弹幕/攒能量！
                is_ready = self.is_ghost_card_ready(img, sx, sy) or (
                    recent_card_catch and (self.is_3v3_slot_ready(img, sx, sy) or self.is_3v3_slot_ready(img, 768, 622))
                )
            elif (not is_ready) and recent_card_catch and name == "连携技":
                is_ready = self.is_3v3_slot_ready(img, sx, sy)
            if is_ready:
                logger.info("[%s] Boss在场，释放就绪「%s」(%d,%d)！", label, name, sx, sy)
                self.nav.adb.tap(sx, sy, jitter=4, delay_after=0.03)
                ts_w = time.time()
                last_slot_tap[name] = ts_w
                last_any_weapon_ts = ts_w

        # 4. Top-of-rope survival dodge (ZERO blind downward flips; dodge front barrages cleanly!)
        band_u, band_l = self.seasonal_barrage_bands(img)
        direct_hit = self.seasonal_direct_hit_px(img)
        if is_upside_down:
            self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=4, delay_after=0.02)
        elif direct_hit >= 280 and band_u < 3200:
            if direct_hit >= 1400 and band_u < 1200:
                self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=4, delay_after=0.11)
                self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=4, delay_after=0.02)
            else:
                self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=5, delay_after=0.02)
        elif (band_l >= 1400 and band_u < int(band_l * 0.85)) or (self.has_danger_ahead(img) and band_u < 2200):
            self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=5, delay_after=0.11)
            self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=5, delay_after=0.02)
        elif band_u < 1400 and tick % 5 == 0 and (not self.has_coin_row_ahead(img)):
            self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=5, delay_after=0.02)

        return ult_burst_until, ult_ready_since, last_any_weapon_ts

    # Tight settlement/relay OCR strips (1280x720) — covers 选择忍者接力(y=140..235), 分享和收藏(x=50), Workshop 返回/再来一局(y=574)!
    SETTLE_TOP_ROI = (240, 20, 1140, 245)
    SETTLE_BOT_ROI = (0, 520, 1275, 718)
    SETTLE_MID_ROI = (260, 220, 1020, 560)
    # Settlement overlays that can coexist with LOBBY_PAGES keywords (e.g. 每日悬赏/召令悬赏/家族首领 settlement):
    SETTLE_OVERLAY_BLOCKERS = (
        "恭喜获得",
        "获得奖励",
        "点击空白处",
        "点击屏幕继续",
        "点击任意",
        "本局获得宝箱",
        "排名上升",
        "分享和收藏",
        "悬赏成功",
        "悬赏失败",
        "伤害排行",
        "失败不消耗饭团",
        "战斗胜利",
        "战斗失败",
        "挑战成功",
        "挑战失败",
        "挑战结束",
        "选择忍者接力",
        "再来一次",
        "再来一局",
    )

    def _clear_settlement_screens(self, label: str, first_img: np.ndarray, save_settlement: bool = True) -> bool:
        """Exit ALL layers of post-combat screens (恭喜获得 / 本局获得宝箱 / 经典模式得分 / 失败不消耗饭团)."""
        logger.info("[%s] 检测到结算画面，正在退出结算...", label)
        if save_settlement:
            self.nav.save_shot(first_img, f"settle_{label}")
        saved_exp = self.nav._expected_pages
        self.nav.clear_expected_pages()
        unrecognized_streak = 0
        lobby_streak = 0
        try:
            for _ in range(18):
                self.nav.sleep(0.95)
                s_img = self.nav.adb.screencap()
                s_txt = read_zones_safe(self.nav.vision, s_img, (self.SETTLE_TOP_ROI, self.SETTLE_BOT_ROI))
                cur_page = self.nav.detect_page(s_img)
                if ("拟态特训" in label and ("胜利" in s_txt or "失败" in s_txt)
                        and not GameNavigator.looks_like_payment_request_text(s_txt)):
                    # 失败时只有居中的确定，胜利时确定在左侧。失败页可能被识别为 unknown。
                    btn = self.nav.vision.find_text(s_img, ["确定", "确认"], roi=(240, 520, 790, 650), exact=True)
                    if btn and self.nav.vision.is_safe_non_jade_roi(
                        s_img, (btn.x1-45, btn.y1-25, btn.x2+45, btn.y2+25), strict_no_jade=True
                    ):
                        self.nav.tap(btn.cx, btn.cy, wait=1.3, check_drift=False)
                        continue
                    unrecognized_streak += 1
                    if unrecognized_streak >= 3:
                        break
                    continue
                rank_result=handle_arena_rank_rise(self.nav,s_img,s_txt)
                if rank_result is not None:
                    unrecognized_streak=0
                    lobby_streak=0
                    if not rank_result:self.nav.sleep(.5)
                    continue

                if cur_page in self.LOBBY_PAGES:
                    mid_chk = self.nav.vision.read_text_concat(s_img, roi=self.SETTLE_MID_ROI)
                    if not any(k in f"{s_txt} {mid_chk}" for k in self.SETTLE_OVERLAY_BLOCKERS):
                        lobby_streak += 1
                        if lobby_streak >= 2:
                            return True
                        continue
                lobby_streak = 0

                if any(k in s_txt for k in ("载入中", "加载中", "连接中", "同步中")):
                    unrecognized_streak = 0
                    self.nav.sleep(0.7)
                    continue

                # Coarse-to-fine: only scan centered body if top+bot didn't already identify the overlay!
                if not any(
                    k in s_txt
                    for k in ("选择忍者接力", "本局获得宝箱", "分享和收藏", "恭喜获得", "点击空白处", "点击屏幕继续", "点击任意")
                ):
                    s_txt = f"{s_txt} {self.nav.vision.read_text_concat(s_img, roi=self.SETTLE_MID_ROI)}"

                # Mid-settlement network lag / reconnect modal (non-ideal WiFi jitter)
                if any(k in s_txt for k in ("网络异常", "重新连接", "连接断开", "连接超时", "连接失败")):
                    if not GameNavigator.looks_like_payment_request_text(s_txt):
                        unrecognized_streak = 0
                        logger.warning("[%s] 结算期间检测到网络异常提示，尝试安全重连...", label)
                        self.nav.tap_text(["重新连接", "重连", "重试", "确定"], roi=(320, 380, 960, 640), wait=1.5, img=s_img, check_drift=False)
                        continue

                # Relay modal that popped right at settlement -> tap 跳过 (NEVER pay jade!)
                if cur_page == "combat_relay" or "选择忍者接力" in s_txt:
                    unrecognized_streak = 0
                    if not self.nav.tap_text(["跳过"], roi=(420, 580, 860, 718), wait=1.2, img=s_img, check_drift=False):
                        logger.warning("[%s] 接力跳过按钮未核验，禁止坐标盲点。", label)
                        self.nav.sleep(0.6)
                    continue

                # A real payment request must be recovered before any generic
                # reward/settlement confirm. Ordinary task/reward text is not enough.
                if cur_page == "recharge_popup" or GameNavigator.looks_like_payment_request_text(s_txt):
                    logger.warning("[结算] 核验到真实购买/充值请求，取消后重新识别结算。")
                    if cur_page == "recharge_popup" and hasattr(self.nav,"close_verified_recharge_page"):
                        recovered=self.nav.close_verified_recharge_page(s_img,s_txt)
                    else:
                        recovered=self.nav.tap_text(["取消", "返回", "关闭"],roi=(160,420,1120,718),wait=1.0,img=s_img,exact=True,check_drift=False)
                    if recovered:
                        continue
                    return False

                # Arena post-run chest popup ('本局获得宝箱' -> '确定' at 640, 595)
                if "本局获得宝箱" in s_txt:
                    unrecognized_streak = 0
                    if not self.nav.tap_text(["确定", "确认"], roi=(460, 530, 820, 650), wait=1.2, img=s_img, check_drift=False):
                        self.nav.tap(640, 595, wait=1.2, check_drift=False)
                    continue

                # Failure / replay screen ('失败不消耗饭团 / 返回 / 再来一次 / 再来一局') -> MUST run BEFORE generic
                # 分享和收藏 because Workshop settlement shows 分享和收藏 at bottom-left AND 返回(771,574)+再来一局(1088,576)!
                # STRICTLY tap LEFT '返回', NEVER '再来一次' / '再来一局'!
                if any(k in s_txt for k in ("失败不消耗饭团", "再来一次", "再来一局")):
                    unrecognized_streak = 0
                    if not self.nav.tap_text(["返回", "离开", "退出"], roi=(280, 420, 920, 650), wait=1.3, img=s_img, check_drift=False):
                        self.nav.tap(771 if "再来一局" in s_txt else 520, 574 if "再来一局" in s_txt else 505, wait=1.3, check_drift=False)
                    continue

                # Clan War Team Battle / Seasonal settlement ('挑战结束 / 本局贡献 / 点击任意位置继续' — may also
                # display '分享和收藏' at bottom-left, so MUST run BEFORE generic '分享和收藏'!)
                if any(k in s_txt for k in ("挑战结束", "点击此处返回", "点击任意位置继续", "本局贡献", "数据统计")):
                    unrecognized_streak = 0
                    if "挑战结束" in s_txt and "点击任意" not in s_txt and "点击此处返回" not in s_txt:
                        # Result animation initially displays only 挑战结束; wait for contribution/continue.
                        detail = self.nav.vision.read_text_concat(s_img, roi=self.SETTLE_MID_ROI)
                        if "本局贡献" not in detail and "数据统计" not in detail:
                            self.nav.sleep(0.6)
                            continue
                    if save_settlement and ("本局贡献" in s_txt or "挑战结束" in s_txt):
                        self.nav.save_shot(s_img, f"settle_detail_{label}")
                    if not self.nav.tap_text(["点击此处返回", "点击任意位置继续", "点击继续", "返回"], roi=(300, 560, 980, 718), wait=1.4, img=s_img, check_drift=False):
                        self.nav.tap(641, 662, wait=1.4, check_drift=False)
                    continue

                # Final settlement screen ('分享和收藏'):
                # - Bounty / team settlement has centered yellow '确定' at (648, 678)!
                # - Arena score screen ('最高分' / '经典模式' / '疾风模式' / '距离') has right '确定' at (1065, 658)!
                # Search the FULL bottom bar (420..1255) first so BOTH Bounty & Arena exit immediately on attempt 1!
                if "分享和收藏" in s_txt or (any(k in s_txt for k in ("最高分","本轮最佳")) and ("距离" in s_txt or "忍币" in s_txt)):
                    unrecognized_streak = 0
                    if self.nav.tap_text(["确定", "确认"], roi=(420, 540, 1255, 718), wait=1.3, img=s_img, check_drift=False):
                        continue
                    if self.nav.tap_text(["返回"], roi=(280, 520, 920, 660), wait=1.3, img=s_img, check_drift=False):
                        continue
                    is_arena_score = any(k in s_txt for k in ("最高分", "本轮最佳", "经典模式", "疾风模式", "距离"))
                    if is_arena_score:
                        self.nav.tap(1065, 658, wait=1.3, check_drift=False)
                    else:
                        m_btn = self.nav.vision.match_template(s_img, "btn_confirm_yellow", roi=(460, 620, 840, 718), threshold=0.75)
                        if m_btn:
                            self.nav.tap(m_btn[0], m_btn[1], wait=1.3, check_drift=False)
                        else:
                            self.nav.tap(648, 678, wait=1.3, check_drift=False)
                    continue

                # Bounty / 3V3 drop overlay ('恭喜获得 / 点击空白处关闭') or rank-up / new-record celebration
                if any(k in s_txt for k in ("恭喜获得", "点击空白处", "点击屏幕继续", "点击任意", "忍阶提升", "段位提升", "历史新高", "新纪录")):
                    unrecognized_streak = 0
                    self.nav.tap(640, 665, wait=1.2, check_drift=False)
                    continue

                if self.nav.tap_text(["返回大厅", "返回", "离开", "退出", "继续"], roi=(160, 460, 1240, 718), wait=1.3, img=s_img, exact=True, check_drift=False):
                    unrecognized_streak = 0
                    continue
                if cur_page in ("combat_settle","combat_result","reward_modal"):
                    btn=self.nav.vision.find_text(s_img,["确定","确认"],roi=(160,460,1240,718),exact=True)
                    if btn is not None:
                        local=(max(0,btn.x1-50),max(0,btn.y1-35),min(1280,btn.x2+50),min(720,btn.y2+35))
                        if self.nav.vision.is_safe_non_jade_roi(s_img,local,strict_no_jade=True):
                            self.nav.tap(btn.cx,btn.cy,wait=1.3,check_drift=False)
                            unrecognized_streak=0
                            continue

                if any(k in s_txt for k in ("伤害排行", "胜利", "失败", "挑战成功", "挑战失败", "每日悬赏", "召令悬赏", "悬赏成功", "悬赏失败", "分享和收藏")):
                    unrecognized_streak = 0
                    self.nav.tap(640, 668, wait=1.2, check_drift=False)
                    continue
                # Tolerate brief black/fade transition frames while returning from combat to lobby!
                unrecognized_streak += 1
                if unrecognized_streak <= 3 and not self._looks_like_active_combat_hud(s_img):
                    self.nav.sleep(0.75)
                    continue
                break
            # 循环耗尽/未知画面 break 都不是清理成功证据：只有回到大厅页
            # 且无结算覆盖层（上方 return True）才算清理完成。
            logger.warning("[%s] 结算清理未核验回到大厅页，报未完成", label)
            return False
        finally:
            if saved_exp is not None:
                self.nav.set_expected_pages(saved_exp)

    @staticmethod
    def _confirmed_free_relay(text: str, jade_icon: bool) -> bool:
        text = re.sub(r"\s+", "", text)
        return (
            "选择忍者接力" in text and not jade_icon
            and not any(k in text for k in ("勾玉", "消耗", "购买", "充值", "龙玉", "555"))
            and any(k in text for k in ("每日首次接力免费", "本次接力免费", "单人训练接力免费"))
        )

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
        bounty_mvp_burst: Optional[bool] = None,
        seasonal_event_combat: Optional[bool] = None,
        mimic_training_combat: Optional[bool] = None,
    ) -> bool:
        """Run active auto-combat (or idle) until settlement/result screen appears, then exit cleanly.
        When max_seconds <= 0 (e.g. Arena endless runner), NEVER timeout or pause-forfeit mid-run —
        keeps running until the character naturally dies and reaches Relay/Settlement (or Stop is pressed)!
        """
        effective_mode = mode if mode in ("auto", "idle") else "auto"
        use_mimic_combat = (
            bool(mimic_training_combat)
            if mimic_training_combat is not None
            else ((not is_arena) and ("拟态特训" in (label or "")))
        )
        use_seasonal_combat = (
            bool(seasonal_event_combat)
            if seasonal_event_combat is not None
            else ((not is_arena) and (not use_mimic_combat) and any(k in (label or "") for k in ("雪落", "暖雪")))
        )
        use_ghost_combat = (
            (not is_arena)
            and (not use_seasonal_combat)
            and (not use_mimic_combat)
            and ("讨伐鬼族" in (label or "") or "鬼族" in (label or ""))
        )
        ss_battle = not is_arena and not use_seasonal_combat and not use_mimic_combat and not use_ghost_combat and ssplus.is_ssplus(label)
        use_mvp_burst = not ss_battle and (
            bool(bounty_mvp_burst)
            if bounty_mvp_burst is not None
            else ((not is_arena) and (not use_seasonal_combat) and (not use_mimic_combat) and (not use_ghost_combat)
                  and ("悬赏" in (label or "") or "帮打召令" in (label or "")))
        )
        # Only hold the opening & inter-boss silver-coin runway on real Boss/Bounty/Abyss runs —
        # NOT on Clan Prep minigames, Workshop maps, Seasonal events, Mimic, or Ghost Hunt (dedicated controllers)!
        use_opening_runway = (not is_arena) and (not use_seasonal_combat) and (not use_mimic_combat) and (not use_ghost_combat) and (
            use_mvp_burst
            or any(k in (label or "") for k in ("悬赏", "首领", "BOSS", "Boss", "boss", "深渊"))
        )
        snow_multi = use_seasonal_combat and ("多人" in (label or ""))
        waiting_relay_until = 0.0
        free_frames = 0
        snow_solo = use_seasonal_combat and ("单人" in (label or ""))
        snow_timed = snow_multi or snow_solo
        limit_desc = ("不限时(直至角色阵亡正常结算)" if max_seconds<=0 else
                      f"连续无真实计时进展 {max_seconds}s（不限制单局总时长）" if snow_timed else f"{max_seconds}s")
        logger.info(
            "[%s] 已进入战斗 (模式=%s, 竞技场=%s, 悬赏抢MVP11爆发=%s, 时长=%s)...",
            label, effective_mode, is_arena, use_mvp_burst, limit_desc,
        )
        start = time.time()
        last_multi_progress=start
        last_multi_timer=None
        saw_spectate=False
        pending_spectate_leave=False
        snow_opening_frames = set()
        tick = 0
        dragon_tick = 0
        hud_first_seen_ts: float = 0.0
        saw_combat_or_settle: bool = False
        lobby_no_hud_ticks: int = 0
        ult_burst_until: float = 0.0
        ult_ready_since: float = 0.0
        last_any_weapon_ts: float = 0.0
        last_ocr_ts: float = 0.0
        last_slot_tap: Dict[str, float] = {}
        mvp_state: Dict[str, Any] = {}
        if ss_battle and allow_free_relay and relay_slot > 0:
            mvp_state["reserve_second_link"] = True
        relay_attempts: int = 0
        unreadable_relay_streak = 0
        # CRITICAL PERFORMANCE FIX (live-profiled 1963ms per OCR call!):
        # In seasonal_event_combat (雪落忍界), ALL buff pickers / relay / spectate / settlement screens hide
        # bottom Flip/Jump controls (`hud_active == False`). Running 2-second CPU OCR every 1.6s WHILE hud_active
        # froze combat for 60% of the fight! Only OCR while hud_active once every 8.0s (immediate OCR when HUD vanishes)!
        ocr_interval = 1.1 if is_arena else (8.0 if use_seasonal_combat else (4.5 if (use_mimic_combat or use_ghost_combat) else (2.8 if use_mvp_burst else 1.6)))

        while max_seconds <= 0 or (time.time() - (last_multi_progress if snow_timed else start) < max_seconds):
            self.nav.check_control()
            img = self.nav.adb.screencap_fast()
            now = time.time()
            # Highest-priority spectator detection must precede monochrome
            # and HUD detection. Black scoreboards previously re-triggered
            # the Ultimate skill until the 240s hard timeout.
            if snow_multi and snow_spectate_scoreboard_layout(img):
                saw_combat_or_settle=True
                ult_burst_until=0.0
                if not saw_spectate:
                    saw_spectate=True
                    last_multi_progress=now
                    note=getattr(self.nav,"note_task_progress",None)
                    if note:note("snow_multi_spectate",label)
                pending_spectate_leave=dismiss_snow_spectate_board(self.nav,img)
                if not pending_spectate_leave:self.nav.sleep(.45)
                continue
            if snow_multi and pending_spectate_leave:
                if confirm_snow_spectate_leave(self.nav,img):
                    pending_spectate_leave=False
                    last_multi_progress=now
                    continue
                pending_spectate_leave=False

            # Only detect Dragon Ride in Arena (Bounty permanently displays a flaming Ult orb at top-left (63,67)!)
            dragon_active = self.is_dragon_ride(img) if is_arena else False
            mono_ult_active = saw_combat_or_settle and (now < ult_burst_until) and (self.is_ult_monochrome_active(img) or (snow_solo and mvp_state.get('bloodshadow_stage') and self.bloodshadow_cinematic(img)))
            # In seasonal multiplayer, the post-death 5-player damage board (08_combat_154s.png) STILL displays the
            # Boss HP bar at top with NO bottom Flip/Jump controls! Require Flip/Jump (or monochrome Ult) for HUD!
            blood_recent = snow_solo and 0 <= now-float(mvp_state.get("bloodshadow_cast_probe_ts",-1000.0)) <= 8.0
            blood_controls = False
            if snow_solo and (blood_recent or mvp_state.get("bloodshadow_stage")):
                (left,_),(right,_)=self.bloodshadow_move_status(img)
                blood_controls = (left and right) or (bool(mvp_state.get("bloodshadow_stage")) and (left or right))
            if ss_battle:
                relay_visible = self.looks_like_relay_overlay(img)
                if not relay_visible:
                    free_frames = 0
                if relay_visible and now < waiting_relay_until:
                    self.nav.sleep(.15)
                    continue
                hud_active = not relay_visible and self._has_bottom_run_controls(img, strict=True)
                if hud_active:
                    waiting_relay_until = 0.0
                    free_frames = 0
            elif use_seasonal_combat or use_mimic_combat or use_ghost_combat:
                hud_active = self._has_bottom_run_controls(img) or mono_ult_active or blood_controls
            else:
                hud_active = dragon_active or self._looks_like_active_combat_hud(img) or mono_ult_active
            boss_exposed = (
                False
                if (ss_battle or dragon_active or not hud_active)
                else (self.has_mimic_boss_hp_bar(img) if use_mimic_combat else self.has_boss_hp_bar(img))
            )
            if snow_multi and hud_active and not boss_exposed:
                # The last HP layer can be almost white/empty; a verified boss
                # level AND health counter still permit weapon charging.
                hp_stage, hp_layers = self.snow_multi_boss_health(img)
                boss_exposed = hp_stage is not None and hp_layers is not None
            if hud_active:
                saw_combat_or_settle = True
                lobby_no_hud_ticks = 0
                if hud_first_seen_ts == 0.0:
                    hud_first_seen_ts = now
                if snow_solo and not boss_exposed:
                    elapsed = now - hud_first_seen_ts
                    for stamp in (0, 3, 6, 10):
                        if elapsed >= stamp and stamp not in snow_opening_frames:
                            snow_opening_frames.add(stamp)
                            if hasattr(self.nav, "save_shot"):
                                self.nav.save_shot(img, f"snow_solo_runway_{stamp}s", subfolder="snow_explore")
                            break

            # Fast-path combat loop: check tight settlement/relay ROIs every 1.1s (Arena) / 1.6s (Bounty),
            # or immediately whenever HUD disappears (NEVER run full-screen OCR while actively fighting!).
            # During active Bounty MVP 1-1-3 Ult burst (`use_mvp_burst and hud_active and now < ult_burst_until`),
            # suppress periodic CPU OCR (~1.5s freeze!) so 1式 -> 1式 -> 3式 fires at raw screencap speed!
            # If battle finishes early and HUD vanishes (`not hud_active`), OCR still runs immediately.
            cur_page = "unknown"
            suppress_periodic_ocr = hud_active and (ss_battle or (use_mimic_combat and boss_exposed) or (use_mvp_burst and now < ult_burst_until))
            if snow_solo and hud_active:
                # A verified cast/free phase must not wait behind multi-second OCR, but retain
                # independent popup handling when HUD vanishes and timer checks after the burst.
                _,blood_full_now=self.bloodshadow_ult_orb(img) if boss_exposed else (None,False)
                ready_to_cast = blood_full_now and now-last_slot_tap.get("__seasonal_ult_probe__",-100.0)>=.80
                suppress_periodic_ocr = suppress_periodic_ocr or blood_controls or ready_to_cast or (blood_recent and now-float(mvp_state.get("bloodshadow_cast_probe_ts",0.0))<.8)
            if use_mimic_combat and saw_combat_or_settle and not hud_active and snow_spectate_scoreboard_layout(img, mimic=True):
                if not saw_spectate:
                    logger.info("[%s] 已阵亡进入观战，等待队友结算。", label)
                    saw_spectate = True
                ult_burst_until = 0.0
                self.nav.sleep(1.0)
                continue
            need_ocr = (not hud_active) or ((not suppress_periodic_ocr) and (now - last_ocr_ts >= ocr_interval))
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
                # A generic snow_realm page may be a loading/cutscene; solo only
                # finishes when the courtyard/menu or actual result is visible.
                if snow_solo and cur_page == "snow_realm":
                    txt += " " + self.nav.vision.read_text_concat(img,roi=(80,70,420,120))
                    if "战斗内用时" not in txt and "尚未开始" not in txt and not ("单人模式" in txt and "多人模式" in txt):
                        cur_page = "unknown"
                if cur_page in self.LOBBY_PAGES or any(
                    rk in txt for rk in ("点击邀请族员", "点击邀请好友", "队伍至少需要", "未就绪")
                ):
                    if not any(k in txt for k in self.SETTLE_OVERLAY_BLOCKERS):
                        if saw_combat_or_settle and cur_page in self.LOBBY_PAGES and not any(
                            rk in txt for rk in ("点击邀请族员", "点击邀请好友", "队伍至少需要", "未就绪")
                        ):
                            # Recheck a second fresh frame; Arena settlement may overlay a transient lobby.
                            self.nav.sleep(0.8)
                            follow = self.nav.adb.screencap()
                            follow_page = self.nav.detect_page(follow)
                            follow_txt = read_zones_safe(self.nav.vision, follow, (self.SETTLE_TOP_ROI, self.SETTLE_BOT_ROI, self.SETTLE_MID_ROI))
                            if follow_page == cur_page and not any(k in follow_txt for k in self.SETTLE_OVERLAY_BLOCKERS):
                                logger.info("[%s] 已连续核验回到页面 %s，战斗结束。", label, cur_page)
                                return True
                            continue
                        lobby_no_hud_ticks += 1
                        if (lobby_no_hud_ticks >= 4 and (now - start) >= 3.5) or lobby_no_hud_ticks >= 8:
                            logger.warning("[%s] 始终停留在页面 %s / 组队房且未检测到战斗 HUD/结算，判定未开局。", label, cur_page)
                            return False
                        self.nav.sleep(0.5)
                        continue

                if snow_timed and hud_active:
                    # Actual top-center game countdown (e.g. 286:4) must
                    # decrease; compare full (sec, frac/sub) tuple so sub-second ticks count too!
                    clock_text=self.nav.vision.read_text_concat(img,roi=(565,8,780,142)) or ""
                    m=re.search(r"(?<!\d)(\d{1,3})\s*[:：]\s*(\d{1,2})(?!\d)",clock_text)
                    if m:
                        cur_clock=(int(m.group(1)), int(m.group(2)))
                        if last_multi_timer is None or cur_clock<last_multi_timer:
                            last_multi_timer=cur_clock
                            last_multi_progress=now
                            note=getattr(self.nav,"note_task_progress",None)
                            if note:note("snow_multi_timer" if snow_multi else "snow_solo_timer",(label,cur_clock[0]))
                    elif snow_solo and last_multi_timer is None and (boss_exposed or mono_ult_active or (now - last_any_weapon_ts) < 12.0):
                        # Solo rooms without a top-center countdown still advance via active combat/boss/weapons
                        last_multi_progress=now

                # 1.5 Mid-battle Roguelike buff picker ('选择一项增益', e.g. 雪落忍界多人/同类活动)
                #     Smart scoring strictly avoids self-harm debuffs like '走火入魔 (受到的伤害+100%)'!
                #     NEVER tap until >=6 Chinese characters actually rendered (eliminates fade-animation blind taps!).
                if cur_page == "combat_buff_pick" or any(k in txt for k in ("选择一项增益", "选择增益", "选择秘籍")):
                    saw_combat_or_settle = True
                    pick_xy, pick_desc = self.pick_roguelike_buff(img, self.nav.vision)
                    if not pick_desc.startswith("未渲染"):
                        logger.info("[%s] 检测到战中「选择一项增益」，智能选择 %s -> (%d,%d)！", label, pick_desc, pick_xy[0], pick_xy[1])
                        self.nav.tap(pick_xy[0], pick_xy[1], wait=1.2, check_drift=False)
                    else:
                        self.nav.sleep(0.45)
                    continue

                # 2. Relay screen ('选择忍者接力'): exact measured slot Xs (445, 640, 835)!
                #    CRITICAL (live-verified on 09b_relay.png): Snow Realm relay shows ONLY green jade icons + '5'
                #    WITHOUT the text '勾玉'! ALWAYS check vision.has_jade_icon() so paid jade relay NEVER triggers!
                if cur_page == "combat_relay" or "选择忍者接力" in txt:
                    saw_combat_or_settle = True
                    if ss_battle and now < waiting_relay_until:
                        self.nav.sleep(.2)
                        continue
                    slot_idx = max(1, min(3, int(relay_slot))) - 1 if relay_slot > 0 else -1
                    cur_idx = (slot_idx + relay_attempts) % len(self.RELAY_SLOT_XS) if slot_idx >= 0 else 0
                    relay_x = self.RELAY_SLOT_XS[cur_idx]
                    has_jade_relay_icon = (
                        hasattr(self.nav.vision, "has_jade_icon")
                        and self.nav.vision.has_jade_icon(img, (360, 420, 920, 490), min_pixels=25)
                    )
                    # A price can appear a frame after the portraits. Never infer
                    # free relay from a missing jade icon or incomplete OCR.
                    can_free_relay = (
                        relay_slot > 0 and allow_free_relay and self._confirmed_free_relay(txt, has_jade_relay_icon)
                    )
                    paid_enabled = not ss_battle and relay_slot > 0 and allow_paid_relay
                    if ss_battle:
                        can_free_relay = can_free_relay and relay_visible
                        free_frames = free_frames + 1 if can_free_relay else 0
                        if free_frames == 1:
                            self.nav.sleep(.2)
                            continue
                    if "选择忍者接力" in txt and relay_attempts < 3 and (can_free_relay or paid_enabled):
                        unreadable_relay_streak = 0
                        relay_attempts += 1
                        mode_tag = "免费接力" if can_free_relay else "勾玉接力"
                        logger.info("[%s] 检测到接力界面(%s)，点击位置%d (%d,365) 接力续跑(第%d次)！", label, mode_tag, cur_idx + 1, relay_x, relay_attempts)
                        self.nav.tap(relay_x, 365, wait=1.5, check_drift=False)
                        if use_mimic_combat or (not ss_battle and mvp_state.get("role")):
                            # 接力会更换忍者并刷新武器，不沿用前一位的飞剑/多段大招状态。
                            mvp_state.clear()
                            last_slot_tap.clear()
                            ult_burst_until = ult_ready_since = last_any_weapon_ts = 0.0
                        if ss_battle:
                            waiting_relay_until = time.time() + 11.0
                            free_frames = 0
                            mvp_state.clear()
                            mvp_state["relay"] = True
                            last_slot_tap.clear()
                            last_any_weapon_ts = hud_first_seen_ts = 0.0
                        chk_r = self.nav.adb.screencap_fast()
                        chk_rt = self.nav.vision.read_text_concat(chk_r, roi=self.SETTLE_MID_ROI)
                        if any(k in chk_rt for k in ("勾玉不足", "龙玉不足", "充值", "确认购买", "是否消耗")):
                            logger.warning("[%s] 接力触发扣费/余额不足弹窗，立即取消并跳过接力！", label)
                            self.nav.tap_text(["取消", "返回", "关闭"], roi=(260, 420, 960, 660), wait=0.9, img=chk_r, check_drift=False)
                            relay_attempts = 3
                    else:
                        logger.info("[%s] 检测到接力界面，点击「跳过」(0勾玉) 进入结算...", label)
                        if not self.nav.tap_text(["跳过"], roi=(420, 580, 860, 718), wait=1.3, img=img, check_drift=False):
                            unreadable_relay_streak += 1
                            logger.warning("[%s] 接力跳过按钮未核验，禁止坐标盲点。", label)
                            if unreadable_relay_streak >= 3:
                                return False
                            self.nav.sleep(0.6)
                        else:
                            unreadable_relay_streak = 0
                    ult_burst_until = 0.0
                    ult_ready_since = 0.0
                    continue

                # 2.5 Seasonal Multiplayer post-death spectate scoreboard (live-verified on 31_resume_check.png):
                #     After dying & skipping 5-jade relay, game shows black 5-player damage board + countdown timer
                #     + bottom yellow '返回 (640,667)'. Leaving via 返回 -> 确认离开队伍 确定(809,530) IMMEDIATELY
                #     opens '挑战结束 / 数据统计' AND credits 100% of our damage (saving 3+ min of spectating)!
                if snow_multi and saw_combat_or_settle and (not hud_active):
                    if snow_spectate_confirm_text(txt):
                        if confirm_snow_spectate_leave(self.nav,img,txt):
                            last_multi_progress=now
                        else:
                            self.nav.sleep(.5)
                        continue
                    if (
                        "选择忍者接力" not in txt
                        and "挑战结束" not in txt
                        and "点击此处返回" not in txt
                        and self.nav.vision.find_text(img, ["返回"], roi=(460, 620, 820, 718)) is not None
                        and (
                            "何罗神" in txt
                            or "Lv." in txt
                            or "Lv" in txt
                            or bool(re.search(r"\d{2,3}\s*[:：]\s*\d{2}", txt))
                        )
                    ):
                        logger.info("[%s] 已阵亡跳过接力进入观战计分板，主动点击「返回」立即结算本局伤害！", label)
                        self.nav.tap(640, 667, wait=1.3, check_drift=False)
                        chk_lv = self.nav.adb.screencap_fast()
                        chk_lv_txt = self.nav.vision.read_text_concat(chk_lv, roi=(240, 220, 1040, 600))
                        confirm_snow_spectate_leave(self.nav,chk_lv,chk_lv_txt)
                        if not saw_spectate:
                            saw_spectate=True
                            last_multi_progress=now
                        ult_burst_until=0.0
                        continue

                # 2.6 拟态特训 post-death spectate: teammates are still fighting Boss 2/3 —
                #     NEVER click 返回 (forfeits all 5 β核心 + 5 β数据 rewards)! Wait for automatic 胜利/失败!
                if use_mimic_combat and saw_combat_or_settle and (not hud_active):
                    if snow_spectate_scoreboard_layout(img) or "正在获取战场数据" in txt:
                        if not saw_spectate:
                            saw_spectate = True
                            logger.info("[%s] 已阵亡进入观战，耐心等待队友击杀剩余Boss自动结算奖励（绝不点返回退队）...", label)
                        ult_burst_until = 0.0
                        self.nav.sleep(1.0)
                        continue

                # 3. Settlement / end-of-run detection:
                #    CRITICAL (verified on live Arena mid-run screenshot 20261225_104531_settle_竞技场首次进组.png):
                #    Arena mid-run bonus mini-challenges (cutting bananas/coins) pop a yellow top banner '挑战成功'
                #    WHILE combat HUD is still active! NEVER treat '挑战成功'/'挑战失败'/'战斗胜利' as end-of-match
                #    settlement while HUD is active (or during Arena runs, which end via Relay/本局获得宝箱/分享和收藏)!
                strong_settle_kws = (
                    "点击屏幕继续",
                    "点击任意处继续",
                    "点击任意位置",
                    "点击空白处",
                    "点击此处返回",
                    "挑战结束",
                    "失败不消耗饭团",
                    "再来一次",
                    "再来一局",
                    "再次挑战",
                    "本局获得宝箱",
                    "分享和收藏",
                    "伤害排行",
                    "悬赏成功",
                    "悬赏失败",
                    "返回大厅",
                )
                hud_gated_settle_kws = (
                    "战斗胜利",
                    "挑战成功",
                    "挑战失败",
                    "战斗失败",
                    "本次收集",
                    "最高排名",
                    "本次得分",
                    "本局得分",
                    "恭喜获得",
                )
                rank_popup = is_arena and not hud_active and arena_rank_rise_layout(img) and arena_rank_rise_text(
                    self.nav.vision.read_text_concat(img,roi=(455,25,825,112)))
                is_strong_settle = any(k in txt for k in strong_settle_kws) or arena_rank_rise_text(txt) or rank_popup
                is_hud_gated_settle = (not hud_active) and (
                    cur_page in ("combat_settle", "combat_result")
                    or "获得奖励" in txt
                    or (("胜利" in txt or "失败" in txt) and "确定" in txt)
                    or (
                        any(k in txt for k in hud_gated_settle_kws)
                        and not (is_arena and any(k in txt for k in ("挑战成功", "挑战失败")))
                    )
                )
                if is_strong_settle or is_hud_gated_settle:
                    return self._clear_settlement_screens(label, img, save_settlement=save_settlement)

                if BossRoomHelper.is_loading_screen(img, txt):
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
                if use_mimic_combat:
                    ult_burst_until, ult_ready_since, last_any_weapon_ts = self._perform_mimic_combat_tick(
                        img,
                        tick,
                        label,
                        boss_exposed,
                        hud_elapsed,
                        ult_burst_until,
                        last_slot_tap,
                        ult_ready_since=ult_ready_since,
                        last_any_weapon_ts=last_any_weapon_ts,
                        ms=mvp_state,
                    )
                elif use_ghost_combat:
                    ult_burst_until, ult_ready_since, last_any_weapon_ts = self._perform_ghost_hunt_combat_tick(
                        img,
                        tick,
                        label,
                        hud_elapsed,
                        ult_burst_until,
                        last_slot_tap,
                        ult_ready_since=ult_ready_since,
                        last_any_weapon_ts=last_any_weapon_ts,
                        ms=mvp_state,
                    )
                else:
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
                        bounty_mvp_burst=use_mvp_burst,
                        mvp_state=mvp_state,
                        hold_opening_runway=use_opening_runway,
                        seasonal_event_combat=use_seasonal_combat,
                    )
                tick += 1
                self.nav.sleep(
                    0.04 if use_seasonal_combat or ss_battle
                    else (
                        0.08 if (use_mimic_combat or use_ghost_combat)
                        else (
                            0.02 if (now < ult_burst_until and use_mvp_burst)
                            else (0.12 if now < ult_burst_until else (0.15 if use_mvp_burst else (0.18 if is_arena else 0.25)))
                        )
                    )
                )
            else:
                self.nav.sleep(0.40 if effective_mode == "auto" else 2.0)

        if use_mimic_combat:
            logger.warning("[%s] 未核验拟态特训结算，保留现场，不自动放弃或退出观战。", label)
            return False
        if snow_timed:
            # Never press a presumed solo Pause icon on multiplayer
            # combat/spectator. A local inactivity timeout is partial, not
            # a reason to forfeit or blindly tap through live combat.
            frame=self.nav.adb.screencap_fast()
            self.nav.save_shot(frame,f"snow_no_progress_{label}",subfolder="errors")
            logger.warning("[%s] 连续%d秒未核验新的战斗进展，保留现场，不强退雪落战斗。",label,max_seconds)
            return False
        logger.warning("[%s] 战斗等待超时 (%ds)，尝试安全退出...", label, max_seconds)
        # Tap pause icon top-right (with Android BACK fallback if needed), then ONLY proceed on positively-read
        # pause/exit wording. Blind-tapping on an unrecognised screen can confirm a purchase dialog.
        pause_kws = ("关卡选择", "主界面", "退出", "放弃", "离开", "暂停", "回到游戏", "继续游戏", "重新开始")
        self.nav.tap(1242, 34, wait=1.0, check_drift=False)
        img = self.nav.adb.screencap()
        pause_txt = self.nav.vision.read_text_concat(img, roi=(40, 40, 1220, 660))
        if not any(k in pause_txt for k in pause_kws):
            # 绝不发 Android keyevent(4)（小米等渠道会弹出「退出游戏」），再点一次右上角暂停位
            self.nav.tap(1242, 34, wait=1.0, check_drift=False)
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
        if GameNavigator.looks_like_payment_request_text(confirm_txt):
            logger.warning("[%s] 退出时实际出现购买请求，取消后保留待恢复。",label)
            self.nav.tap_text(["取消","返回","关闭"],roi=(260,400,980,690),wait=.8,img=img,exact=True,check_drift=False)
            return False
        if any(k in confirm_txt for k in ("退出", "放弃", "离开", "返回")):
            btn=self.nav.vision.find_text(img,["确定","确认"],roi=(520,440,1020,640),exact=True)
            if btn is not None:
                local=(max(0,btn.x1-50),max(0,btn.y1-35),min(1280,btn.x2+50),min(720,btn.y2+35))
                if self.nav.vision.is_safe_non_jade_roi(img,local,strict_no_jade=True):
                    self.nav.tap(btn.cx,btn.cy,wait=2.0,check_drift=False)
        # Clear any post-quit settlement/chest screen cleanly so the next module never starts stuck!
        after_quit = self.nav.adb.screencap()
        after_q_txt = read_zones_safe(self.nav.vision, after_quit, (self.SETTLE_TOP_ROI, self.SETTLE_BOT_ROI))
        if any(k in after_q_txt for k in ("分享和收藏", "本局获得宝箱", "恭喜获得", "确定", "返回")):
            self._clear_settlement_screens(label, after_quit, save_settlement=False)
        return False

    # ---------- Dedicated 3V3 Match Engine (2026-12-25 live-verified) ----------
    # Strict rules from live 3V3 matches & user instructions:
    #   1. Running track (NOT Boss): ZERO interference — NEVER cast Ult, NEVER waste weapons/skills,
    #      NEVER random-jump! Only invoke the user's route hook for Segment 1 ('first') & Segment 2 ('second').
    #   2. Mid-match 卡片商店 (5s countdown): auto-read Goldfish Coins & 4 cards, strictly skip banned/self-harm
    #      cards, buy the highest-value affordable safe card(s).
    #   3. Boss in battlefield ONLY (is_3v3_boss_battle == True): unleash Primary Weapon (380,622),
    #      Season Weapon (522,619), Bought Card (636,622)/(745,622), Summon Beast (900,626), and
    #      Ultimate (63,218) + active dodge rhythm.
    #   4. 4-screen 3V3 settlement: 点击任意位置继续 -> 继续(1133,601) -> 继续(1133,603) -> 确定(1148,680)
    #      -> stop cleanly the instant 3V3决斗场 (返回队伍 / 匹配模式 / 排位模式) appears.
    BANNED_3V3_CARDS = (
        "力量代价", "能量代价", "两败", "两败俱伤", "破斧", "破釜",
        "贪婪之壶", "诅咒盾", "奔袭", "疾风步", "通灵号角", "断波锁澜", "能量奉献",
    )
    BANNED_3V3_DESC_KEYWORDS = (
        "自身忍术能量清空", "最大生命值", "扣除生命", "消耗生命", "消耗自身", "两败", "扣5倍血",
    )
    SHOP_CARD_XS = (296, 521, 748, 972)

    @classmethod
    def _parse_3v3_shop_cards_with_flag(cls, img: np.ndarray, vision) -> Tuple[int, bool, List[Dict[str, Any]]]:
        """Internal parser returning ``(coins, coin_read_ok, cards)`` so literal '0' coins is NEVER
        overwritten by stale ``fallback_coins`` while transient OCR misses still fall back safely."""
        coin_txt = vision.read_text_concat(img, roi=(1055, 4, 1225, 58))
        m_coin = re.search(r"(\d+)", coin_txt or "")
        coin_read_ok = m_coin is not None
        coins = int(m_coin.group(1)) if m_coin else 0

        boxes = vision.ocr(img, roi=(160, 225, 1110, 580))
        cards: List[Dict[str, Any]] = []
        for idx, slot_x in enumerate(cls.SHOP_CARD_XS):
            price = 0
            name = ""
            desc_parts: List[str] = []
            tap_x = slot_x
            for b in boxes:
                if abs(b.cx - slot_x) > 105:
                    continue
                t = (b.text or "").strip()
                if not t:
                    continue
                if 225 <= b.cy <= 300:
                    mp = re.search(r"(\d+)", t)
                    if mp:
                        price = int(mp.group(1))
                elif 432 <= b.cy <= 484:
                    if not t.isdigit():
                        name = f"{name}{t}" if name else t
                        if abs(b.cx - slot_x) <= 60:
                            tap_x = int(b.cx)
                elif 485 <= b.cy <= 580:
                    desc_parts.append(t)
            # Targeted crop fallback if a priced card missed its title in the combined box pass
            if price > 0 and not name and img is not None and img.shape[0] >= 490 and img.shape[1] >= slot_x + 90:
                crop_t = (vision.read_text_concat(img, roi=(max(0, slot_x - 88), 434, slot_x + 88, 484)) or "").strip()
                if crop_t and not crop_t.isdigit():
                    name = crop_t
            desc = "".join(desc_parts)
            if price > 0 or name:
                cards.append({
                    "slot": idx,
                    "cx": tap_x,
                    "cy": 370,
                    "price": price,
                    "name": name,
                    "desc": desc,
                })
        return coins, coin_read_ok, cards

    @classmethod
    def parse_3v3_shop_cards(cls, img: np.ndarray, vision) -> Tuple[int, List[Dict[str, Any]]]:
        """Parse current Goldfish Coins and the 4 card slots on the 3V3 卡片商店 screen.
        Strictly separates card title (y=434..482) from card description (y=484..575) so descriptions
        NEVER overwrite card names (live-verified 12/12 on match_run3 Shop #1 & Shop #2 frames!).
        """
        coins, _ok, cards = cls._parse_3v3_shop_cards_with_flag(img, vision)
        return coins, cards

    def _handle_3v3_card_shop(
        self,
        img: np.ndarray,
        label: str,
        bought_slots: set,
        fallback_coins: int = 0,
    ) -> Tuple[bool, int]:
        """Auto-pick the best affordable non-banned card in 3V3 卡片商店 (works in Shop #1 AND Shop #2!).
        Returns ``(bought_any: bool, remaining_coins_estimate: int)``.
        """
        coins, coin_read_ok, cards = self._parse_3v3_shop_cards_with_flag(img, self.nav.vision)
        if (not coin_read_ok) and fallback_coins > 0:
            # Brief teammate buff toast covered top-right coins -> keep prior shop balance (never override literal 0!)
            coins = fallback_coins
        if not cards:
            return False, coins
        candidates = []
        for c in cards:
            if c["slot"] in bought_slots:
                continue
            cname = c.get("name", "") or ""
            cdesc = c.get("desc", "") or ""
            if any(bad in cname for bad in self.BANNED_3V3_CARDS):
                continue
            if any(bad in cdesc for bad in self.BANNED_3V3_DESC_KEYWORDS):
                continue
            price = int(c["price"])
            if coins <= 0 or price <= 0 or price > coins:
                continue
            # Prefer highest-price affordable buff/debuff card (e.g. 群体缴械 600, 勇气战鼓 550, 武器秘籍 495)
            candidates.append((price, c))
        if not candidates:
            logger.info("[%s] [卡片商店] 金鱼币=%d，当前无可买安全卡牌(跳过禁用/已买/买不起卡)。", label, coins)
            return False, coins
        candidates.sort(key=lambda item: item[0], reverse=True)
        _, pick = candidates[0]
        logger.info(
            "[%s] [卡片商店] 金鱼币=%d，自动购买安全卡牌「%s」(价格%d, 槽位%d -> %d,%d)！",
            label, coins, pick["name"] or "未知", pick["price"], pick["slot"] + 1, pick["cx"], pick["cy"],
        )
        self.nav.adb.tap(pick["cx"], pick["cy"], jitter=3, delay_after=0.38)
        bought_slots.add(pick["slot"])
        return True, max(0, coins - int(pick["price"]))

    def _perform_3v3_boss_tick(
        self,
        img: np.ndarray,
        tick: int,
        label: str,
        ult_burst_until: float,
        last_slot_tap: Dict[str, float],
        probe_idx: int,
    ) -> Tuple[float, int]:
        """Universal strictly Boss-only 3V3 combat cycle handling BOTH full-Ult AND uncharged-Ult entry:
        - Phase 1 (能量未满攒能期): when Ult < 100%, NEVER falsely lock into Ult-spam! Aggressively fires
          主武器(380,622), 副武器/赛季武器(520,622), 连携/卡牌1(636,622), 卡牌2/流派(745,622), 召唤兽(900,626),
          plus 2-button 角色小技能(60,212) (unlocked immediately on frame 0!) to charge Ult energy fast!
        - Phase 2 (满能爆发期): the instant true 100% Ult lights up at (76,330)/(74,376) (or 12/12 full (63,218)),
          unleashes Ultimate + stacks 连携/副武器, enters multi-stage tapping (water-ink monochrome + 2式 sub-orbs).
          If an Ult tap does NOT activate monochrome ink/sub-orbs within 1.35s (e.g. silenced/stunned/not full),
          immediately cancels ult_burst_until and returns to weapon/link energy charging!
        - Active jump/flip dodging ONLY while Boss is in the battlefield.
        """
        now = time.time()
        mono_ult = self.is_ult_monochrome_active(img)
        sub_hits = self.detect_ult_sub_orbs(img) if (mono_ult or now < ult_burst_until) else []
        if mono_ult or sub_hits:
            last_slot_tap["__ult_confirmed__"] = 1.0
            if now >= ult_burst_until:
                logger.info("[%s] [3V3 Boss] 检测到忍术大招水墨生效，进入分段大招连点！", label)
                ult_burst_until = now + 9.0

        # Non-ideal guard: if Ult was tapped >= 1.35s ago but neither monochrome ink nor sub-orbs appeared
        # (e.g., energy wasn't actually 100% / blocked by enemy card / Boss hit-stun), cancel fake Ult lock immediately!
        ult_tapped_ts = float(last_slot_tap.get("__ult_tapped_ts__", 0.0))
        if (
            now < ult_burst_until
            and float(last_slot_tap.get("__ult_confirmed__", 0.0)) < 0.5
            and ult_tapped_ts > 0.0
            and (now - ult_tapped_ts) >= 1.35
        ):
            logger.info("[%s] [3V3 Boss] 大招点击后1.35s未检测到水墨生效（能量未满/被控），切回武器与连携继续攒能！", label)
            ult_burst_until = 0.0
            last_slot_tap["__ult_tapped_ts__"] = 0.0

        # 1. Ultimate detection across ALL 3 left positions + active multi-stage tapping
        ult_xy = self.detect_3v3_boss_ult_ready_xy(img)
        fired_major_burst = False
        in_active_ult = mono_ult or (now < ult_burst_until)
        if ult_xy is not None and not mono_ult and now >= ult_burst_until:
            logger.info("[%s] [3V3 Boss] 大招能量已满(%d,%d)，立即开大并叠加连携/武器爆发！", label, ult_xy[0], ult_xy[1])
            ult_burst_until = now + 9.0
            last_slot_tap["__ult_origin_y__"] = float(ult_xy[1])
            last_slot_tap["__ult_tapped_ts__"] = now
            last_slot_tap["__ult_confirmed__"] = 0.0
            self.nav.adb.tap(ult_xy[0], ult_xy[1], jitter=3, delay_after=0.04)
            last_slot_tap["__3v3_ult__"] = now
            fired_major_burst = True
            in_active_ult = True
        elif in_active_ult:
            # Active Ult phase: sub-orbs (185,250)/(205,405) take priority (prefer 2式 for peak Boss DPS);
            # otherwise tap enlarged active Ult orb at (76,330) (live-verified on 032_064.2s!)
            if sub_hits:
                sx_u, sy_u = sub_hits[-1] if len(sub_hits) >= 2 else sub_hits[0]
                logger.info("[%s] [3V3 Boss] 点击大招分段子球(%d,%d)！", label, sx_u, sy_u)
                self.nav.adb.tap(sx_u, sy_u, jitter=4, delay_after=0.04)
            else:
                tap_u = ult_xy or self.ULTIMATE_XY
                self.nav.adb.tap(tap_u[0], tap_u[1], jitter=4, delay_after=0.04)
        elif (now - last_slot_tap.get("__3v3_ult__", 0.0)) >= 2.6:
            # Gentle low-frequency safety Ult probe ONLY every 2.6s (never wastes charging ticks spamming empty Ult!)
            ult_probe_seq = (self.ULTIMATE_XY, self.ULTIMATE_MID_LOW_XY)
            u_idx = int(last_slot_tap.get("__ult_probe_i__", 0))
            ux, uy = ult_probe_seq[u_idx % len(ult_probe_seq)]
            last_slot_tap["__ult_probe_i__"] = u_idx + 1
            self.nav.adb.tap(ux, uy, jitter=3, delay_after=0.03)
            last_slot_tap["__3v3_ult__"] = now

        # 2. ALL 5 bottom Boss skill slots: 主武器 / 副武器(赛季武器) / 连携(战斗卡牌1) / 卡牌2(流派) / 召唤兽
        #    When Ult is NOT full yet, firing these aggressively builds Ult energy + deals Boss damage!
        boss_slots = (
            ("主武器", self.PRIMARY_WEAPON_XY),
            ("副武器/赛季武器", (520, 622)),
            ("连携/战斗卡牌", self.ACTIVE_SKILL_XY),
            ("卡牌2/流派", self.SUMMON_BEAST_XY),
            ("召唤兽", (900, 626)),
        )
        fired_any = False
        for name, (sx, sy) in boss_slots:
            if (now - last_slot_tap.get(name, 0.0)) < 1.5:
                continue
            if self.is_3v3_slot_ready(img, sx, sy):
                phase_tag = "攒能释放" if not in_active_ult else "爆发叠加"
                logger.info("[%s] [3V3 Boss] [%s]「%s」(%d,%d)！", label, phase_tag, name, sx, sy)
                self.nav.adb.tap(sx, sy, jitter=3, delay_after=0.04)
                last_slot_tap[name] = time.time()
                fired_any = True
                if name == "主武器":
                    fired_major_burst = True

        # Synergy follow-up: whenever 大招 or 主武器 just fired, immediately trigger 连携(636,622) + 副武器(520,622)!
        if fired_major_burst:
            for syn_name, (sx, sy) in (("连携/战斗卡牌", self.ACTIVE_SKILL_XY), ("副武器/赛季武器", (520, 622))):
                if (now - last_slot_tap.get(syn_name, 0.0)) >= 1.5:
                    self.nav.adb.tap(sx, sy, jitter=3, delay_after=0.03)
                    last_slot_tap[syn_name] = time.time()

        # Left Character Skill (60, 212) for 2-button ninjas (e.g. 双焰小椒):
        # Unlocked on Frame 0 (even when Ult < 100%!) whenever lower Ult orb casing is detected at (74, 376)!
        is_two_btn_ninja = (
            float(last_slot_tap.get("__ult_origin_y__", 0.0)) >= 350.0
            or self._has_lower_ult_orb_casing(img)
        )
        if not mono_ult and is_two_btn_ninja:
            if (now - last_slot_tap.get("角色小技能", 0.0)) >= 2.0 and self.is_3v3_slot_ready(img, *self.CHARACTER_SKILL_XY):
                logger.info("[%s] [3V3 Boss] 释放「角色小技能」(%d,%d) 攒能输出！", label, *self.CHARACTER_SKILL_XY)
                self.nav.adb.tap(self.CHARACTER_SKILL_XY[0], self.CHARACTER_SKILL_XY[1], jitter=3, delay_after=0.04)
                last_slot_tap["角色小技能"] = time.time()
                fired_any = True

        # Faster staggered safety probe while energy-charging (0.65s) vs normal (0.95s) so exotic weapon/link skins
        # NEVER sit idle when Ult energy is still charging!
        probe_gap = 0.65 if not in_active_ult else 0.95
        if not fired_any and not mono_ult and (now - last_slot_tap.get("__boss_probe__", 0.0)) >= probe_gap:
            name, (sx, sy) = boss_slots[probe_idx % len(boss_slots)]
            probe_idx += 1
            self.nav.adb.tap(sx, sy, jitter=3, delay_after=0.03)
            last_slot_tap["__boss_probe__"] = time.time()

        # 3. Active Boss survival dodge (only during Boss fight, never during running!)
        if tick % 5 == 1:
            self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=4, delay_after=0.10)
            self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=4, delay_after=0.03)
        elif tick % 5 == 3:
            self.nav.adb.tap(self.FLIP_XY[0], self.FLIP_XY[1], jitter=4, delay_after=0.04)
        return ult_burst_until, probe_idx

    @staticmethod
    def detect_3v3_settle_like_buttons(img: np.ndarray) -> List[Tuple[int, int]]:
        """Detect teammate blue-diamond thumbs-up (👍) buttons at the bottom of player cards on 3V3 settlement screen 4.
        Calibrated on live 160_307.2s_settle_step.png: each teammate button is a 46x46 blue diamond (area=726)
        in y=550..615 (strictly below the '+' add-friend icons at y≈530 and above bottom bar y>=630).
        Self's card has no 👍 button so it is automatically skipped regardless of left/center/right slot!
        """
        if img is None or img.size == 0 or img.shape[0] < 620 or img.shape[1] < 860:
            return []
        band = cv2.cvtColor(img[550:615, 50:850], cv2.COLOR_BGR2HSV)
        blue = (
            (band[:, :, 0] >= 88) & (band[:, :, 0] <= 122)
            & (band[:, :, 1] >= 110) & (band[:, :, 2] >= 135)
        ).astype(np.uint8)
        num, _, stats, cents = cv2.connectedComponentsWithStats(blue, connectivity=8)
        hits: List[Tuple[int, int]] = []
        for i in range(1, num):
            area = int(stats[i, cv2.CC_STAT_AREA])
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            if area >= 350 and 24 <= bw <= 85 and 24 <= bh <= 65:
                hits.append((int(cents[i][0]) + 50, int(cents[i][1]) + 550))
        hits.sort(key=lambda pt: pt[0])
        return hits

    def _clear_3v3_settlement(
        self,
        label: str,
        first_img: np.ndarray,
        save_settlement: bool = True,
        auto_like: bool = False,
    ) -> bool:
        """Clear all 4 live-verified 3V3 settlement screens cleanly back to 3V3决斗场 / 匹配大厅:
        1) 胜利/失败 + 点击任意位置继续 (641,688)
        2) 战场进度图 + 继续 (1133,601)
        3) 表现评分/金鱼币/总伤害 + 继续 (1133,603)
        4) MVP & 6人点赞评分榜 -> (optional 👍 teammate likes when auto_like=True) -> 确定 (1148,680)
        NEVER taps bottom S29赛季奖励 area (y>=600) blindly when advancing blank screens!
        """
        if save_settlement:
            self.nav.save_shot(first_img, f"settle_{label}")
        logger.info("[%s] 检测到3V3结算画面，开始依次清理4步结算...", label)
        liked_teammates = False
        for step in range(24):
            self.nav.check_control()
            img = first_img if step == 0 else self.nav.adb.screencap()
            boxes = self.nav.vision.ocr(img)
            flat = "".join(b.text for b in boxes)

            # Wudao 1V1 reuses the same battle/settlement screens but returns
            # to its own group lobby; the caller rechecks actual gift progress.
            if ("武道大会" in label and self.nav.detect_page(img)=="wudao_detail"
                    and ("甲组" in flat or "乙组" in flat) and "赛事流程" in flat):
                logger.info("[%s] ✓ 已安全回到武道大会组别大厅，等待奖励进度复核。", label)
                return True

            # Done once back on 3V3 main screen (返回队伍 / 匹配模式 / 排位模式) or Match Lobby!
            if any(k in flat for k in ("3V3决斗场", "返回队伍", "匹配模式", "排位模式", "单人匹配", "难度选择")):
                logger.info("[%s] ✓ 3V3结算已全部清理，安全回到3V3界面！", label)
                return True

            # Optional human-like teammate 👍 likes on Screen 4 BEFORE clicking「确定」!
            # Strictly gated on auto_like=True AND final screen markers ('确定' + '分享和收藏'/'详细信息').
            if auto_like and (not liked_teammates) and ("确定" in flat) and any(k in flat for k in ("分享和收藏", "详细信息")):
                like_pts = self.detect_3v3_settle_like_buttons(img)
                if like_pts:
                    import random as _rnd
                    logger.info("[%s] [结算点赞] 已勾选给队友点赞，检测到 %d 个小手点赞图标，逐个点赞...", label, len(like_pts))
                    for lx, ly in like_pts:
                        self.nav.adb.tap(lx, ly, jitter=3, delay_after=round(_rnd.uniform(0.28, 0.48), 2))
                    liked_teammates = True

            # Click explicit advance buttons first (NEVER 再来一局 / 分享 / 举报 / 加好友 / 勾玉!)
            tapped = False
            for kw in ("确定", "继续", "点击任意位置继续", "点击屏幕继续", "点击空白处", "返回大厅", "返回房间", "返回", "领取", "跳过"):
                for b in boxes:
                    if kw not in b.text:
                        continue
                    if any(bad in b.text for bad in ("购买", "勾玉", "龙玉", "充值", "再来一局", "分享", "举报", "加好友", "点赞")):
                        continue
                    self.nav.tap(b.cx, b.cy, wait=1.5, check_drift=False)
                    tapped = True
                    break
                if tapped:
                    break
            if tapped:
                continue

            # Animation/transition frame (e.g. 表现评分/MVP animating in): tap safe upper-center blank area (640, 260)
            # NEVER tap (640, 660) which hits S29赛季奖励 on 3V3决斗场!
            self.nav.tap(640, 260, wait=1.4, check_drift=False)

        logger.warning("[%s] 3V3结算清理超时未核验回到3V3界面。", label)
        return False

    def run_3v3_until_settled(
        self,
        max_seconds: int = 360,
        label: str = "3V3匹配",
        save_settlement: bool = True,
        on_segment_start: Optional[Any] = None,
        allow_relay: bool = False,
        auto_like: bool = False,
        initial_frame=None, initial_t0=None, custom_second_route=False,
    ) -> bool:
        """Run one complete 3V3 casual match from combat HUD start through BOTH stages (Segment 1 -> Shop 1
        -> Boss 1 -> Floating Card Blessing(s) -> Segment 2 -> Shop 2 -> Boss 2) to clean 4-screen settlement.

        ``on_segment_start(segment: str, t0: float)`` is called when:
          - ``segment == "first"``: exact first combat HUD frame of Segment 1
          - ``segment == "second"``: right after Boss 1 dies & runner HUD ('速度提升' / top-left Ult) starts Segment 2
        During running segments (when Boss is NOT in the battlefield):
          - STRICTLY ZERO Ultimate / weapon / skill interference!
          - Only watches for 卡片商店 (auto-buy all affordable safe cards in Shop #1 & #2),
            post-Boss-1 floating '?' Card Blessing(s) & catch-up floating cards, 接力/跳过, Boss, or settlement!
        """
        logger.info("[%s] 已进入3V3实战监视（前后两段跑法钩子 + 双商店买安全卡 + Boss战后漂浮卡牌祝福 + 真Boss全技能爆发）...", label)
        start = time.time()
        tick = 0
        probe_idx = 0
        ult_burst_until = 0.0
        last_slot_tap: Dict[str, float] = {}
        last_ocr_ts = 0.0
        saw_combat = False
        lobby_no_hud_ticks = 0
        spectating = False
        in_boss = False
        boss_count_seen = 0
        boss_absent_streak = 0
        boss_absent_since = 0.0
        boss1_end_ts = 0.0
        post_boss1_blessing_active = False
        last_blessing_jump_ts = 0.0
        seg1_dispatched = False
        seg2_dispatched = False
        seg2_has_route = False
        shop_bought_slots: set = set()
        last_shop_ts = 0.0
        last_shop_coins = 0

        while time.time() - start < max_seconds:
            self.nav.check_control()
            if initial_frame is not None:
                img=initial_frame;initial_frame=None
                cap_t0=cap_t1=initial_t0 if initial_t0 is not None else time.perf_counter()
            else:
                cap_t0 = time.perf_counter()
                img = getattr(self.nav.adb,"screencap_route",self.nav.adb.screencap_fast)()
                cap_t1 = time.perf_counter()
            now = time.time()

            # 1. Fast visual checks (<1ms): HUD controls + monochrome Ult + runner Ult + strict 3V3 Boss detector
            #    When spectating teammates after skipping relay (allow_relay=False), NEVER fire Boss/Route/Blessing!
            mono_ult = (not spectating) and self.is_ult_monochrome_active(img)
            hud_active = (not spectating) and (
                self._has_bottom_run_controls(img)
                or self.is_dragon_ride(img)
                or (in_boss and mono_ult)
            )
            boss_visual = (not spectating) and self.is_3v3_boss_battle(img)
            runner_tl_ult = (not spectating) and (not in_boss or not boss_visual) and self._has_runner_top_left_ult(img)

            # Confirm Boss transitions with tight Boss-bar OCR + Ult cut-in debounce (ZERO premature Boss exit!)
            if boss_visual and not in_boss:
                if self.is_3v3_boss_battle(img, vision=self.nav.vision):
                    in_boss = True
                    boss_count_seen += 1
                    boss_absent_streak = 0
                    boss_absent_since = 0.0
                    post_boss1_blessing_active = False
                    saw_combat = True
                    ult_burst_until = 0.0
                    logger.info("[%s] 检测到第 %d 个 Boss 登场（真Boss血条核验通过），启动Boss全技能爆发！", label, boss_count_seen)
            elif in_boss:
                if boss_visual or mono_ult:
                    boss_absent_streak = 0
                    boss_absent_since = 0.0
                else:
                    # Fast exit if runner top-left Ult orb visibly returned, else debounce >= 1.6s (3 frames)
                    # so 1.2s Ult cut-in splashes (e.g. 景优千舞) NEVER prematurely end Boss 1 & fire Segment 2!
                    boss_txt = self.nav.vision.read_text_concat(img, roi=(435, 10, 875, 100))
                    still_boss_txt = any(
                        k in boss_txt
                        for k in ("Lv", "lv", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "X1", "X2", "X3", "X4", "X5", "X6", ":")
                    )
                    if still_boss_txt:
                        boss_absent_streak = 0
                        boss_absent_since = 0.0
                    else:
                        # Freeze Boss exit counter while 选择忍者接力 overlay covers Boss 1 so backup relay
                        # does NOT falsely mark Boss 1 as defeated and bump boss_count_seen to 2!
                        relay_chk_txt = self.nav.vision.read_text_concat(img, roi=(360, 120, 920, 245))
                        if "接力" in relay_chk_txt:
                            boss_absent_streak = 0
                            boss_absent_since = 0.0
                        else:
                            if boss_absent_since == 0.0:
                                boss_absent_since = now
                            boss_absent_streak += 1
                            if (runner_tl_ult and hud_active) or (boss_absent_streak >= 3 and (now - boss_absent_since) >= 1.6):
                                in_boss = False
                                ult_burst_until = 0.0
                                boss_absent_streak = 0
                                boss_absent_since = 0.0
                                if boss_count_seen == 1 and not seg2_dispatched:
                                    boss1_end_ts = now
                                    post_boss1_blessing_active = True
                                    logger.info(
                                        "[%s] 第 1 个 Boss 已击杀，进入战后漂浮卡牌祝福拾取与后半段(阶段二)衔接监视！",
                                        label,
                                    )
                                else:
                                    logger.info(
                                        "[%s] 第 %d 个 Boss 阶段结束，切回跑图/结算监视（停止一切大招与武器释放）！",
                                        label, boss_count_seen,
                                    )

            # 1.5 Post-Boss-1 Floating Card Blessing(s) & Catch-Up Floating Cards catcher!
            #     Runs ONLY during the flat safe post-Boss-1 corridor BEFORE Segment 2 route starts
            #     (or first 6s of Segment 2 when no user Segment-2 route is loaded — NEVER interferes with routes!).
            blessing_window = (
                (not custom_second_route or (seg2_dispatched and not seg2_has_route))
                and (not in_boss)
                and boss_count_seen == 1
                and (
                    post_boss1_blessing_active
                    or (seg2_dispatched and (not seg2_has_route) and (now - boss1_end_ts) <= 7.5)
                )
            )
            floating_cards = self.detect_floating_card_blessing(img) if blessing_window else []
            if floating_cards and (now - last_blessing_jump_ts) >= 0.50:
                fx, fy = floating_cards[0]
                if 240 <= fx <= 1060:
                    last_blessing_jump_ts = now
                    if fy < 290:
                        logger.info("[%s] [卡牌祝福] 检测到高位漂浮卡牌(%d,%d)，二段跳拾取！", label, fx, fy)
                        self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=4, delay_after=0.13)
                        self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=4, delay_after=0.04)
                    else:
                        logger.info("[%s] [卡牌祝福] 检测到中位漂浮卡牌(%d,%d)，起跳拾取！", label, fx, fy)
                        self.nav.adb.tap(self.JUMP_XY[0], self.JUMP_XY[1], jitter=4, delay_after=0.04)

            if hud_active or (not spectating and not in_boss and self.is_3v3_route_start_hud(img)):
                saw_combat = True
                # Dispatch Segment 1 route hook at shared first visible control frame.
                if not seg1_dispatched and not in_boss:
                    seg1_dispatched = True
                    if on_segment_start is not None:
                        on_segment_start("first", (cap_t0 + cap_t1) / 2)
                        continue
                # Dispatch Segment 2 route hook right when Segment 2 begins (top-left Ult orb back on
                # '速度提升', or after 4.2s flat corridor timeout — and never while a blessing card is mid-catch!)
                if seg1_dispatched and boss_count_seen >= 1 and not in_boss and not seg2_dispatched:
                    seg2_ready = (self.is_3v3_route_start_hud(img) and not boss_visual) if custom_second_route else (runner_tl_ult or (boss1_end_ts > 0.0 and (now - boss1_end_ts) >= 4.2))
                    if seg2_ready and not floating_cards:
                        post_boss1_blessing_active = False
                        seg2_dispatched = True
                        logger.info("[%s] ✓ 进入阶段二（后半段跑图），交接后半段跑法/商店/Boss 2监视！", label)
                        if on_segment_start is not None:
                            seg2_has_route = bool(on_segment_start("second", (cap_t0 + cap_t1) / 2))
                            continue

            # 2. Periodic / non-HUD OCR for 卡片商店, 选择忍者接力/跳过, 结算, or Lobby return
            #    NOTE: Zone 1 extends to y=240 so '选择忍者接力' (y=140..220), '卡片商店' (y=55) AND '速度提升' are ALL read!
            need_ocr = (not hud_active) or (now - last_ocr_ts >= (2.2 if in_boss else 1.2))
            if need_ocr:
                last_ocr_ts = now
                top_mid_txt = read_zones_safe(
                    self.nav.vision, img, ((320, 15, 960, 245), (380, 275, 900, 445), (420, 560, 1250, 718))
                )

                # Back on 3V3 / Wudao main / lobby?
                if any(k in top_mid_txt for k in ("3V3决斗场", "返回队伍", "匹配模式", "单人匹配", "难度选择", "武道大会", "积分赛", "开始匹配")):
                    if saw_combat:
                        logger.info("[%s] 已自动回到3V3/武道大会界面，本局结束。", label)
                        return True
                    lobby_no_hud_ticks += 1
                    if (lobby_no_hud_ticks >= 5 and (now - start) >= 6.0) or lobby_no_hud_ticks >= 8:
                        logger.warning("[%s] 始终停留在3V3/武道大会大厅/匹配页且未见战斗HUD，判定对局流局/未开局，提前退出。", label)
                        return False
                    self.nav.sleep(0.5)
                    continue

                # Mid-match network reconnect popup (non-ideal WiFi jitter): tap safe reconnect button!
                if any(k in top_mid_txt for k in ("重新连接", "网络异常", "连接断开", "连接失败")):
                    if not GameNavigator.looks_like_payment_request_text(top_mid_txt):
                        logger.warning("[%s] 检测到局内网络波动提示(%s)，尝试重连...", label, top_mid_txt[:30])
                        self.nav.tap_text(["重新连接", "重连", "确定", "重试"], roi=(340, 380, 940, 620), wait=1.5, img=img, check_drift=False)
                        continue

                # Non-ideal Stage-2 fallback: if teammates insta-killed Boss 1 before we saw Boss 1 HP bar,
                # detecting '速度提升' after 35s still dispatches Segment 2 cleanly!
                if (
                    (not spectating)
                    and seg1_dispatched
                    and (not seg2_dispatched)
                    and (not in_boss)
                    and (now - start) >= 35.0
                    and ("速度提升" in top_mid_txt)
                ):
                    boss_count_seen = max(1, boss_count_seen)
                    if custom_second_route and not self.is_3v3_route_start_hud(img):
                        # Recognized transition, but route zero is first actual runner HUD.
                        boss1_end_ts=now
                        post_boss1_blessing_active=True
                        continue
                    post_boss1_blessing_active = False
                    seg2_dispatched = True
                    logger.info("[%s] 检测到「速度提升」（即使Boss 1已由队友秒杀），立刻切换阶段二（后半段跑图）！", label)
                    if on_segment_start is not None:
                        seg2_has_route = bool(on_segment_start("second", (cap_t0 + cap_t1) / 2))
                        continue

                # Mid-match 卡片商店 (5s countdown — works identically in BOTH Shop #1 and Shop #2!):
                # Buy ALL affordable safe cards (up to 4) while 金鱼币 is enough!
                if (not spectating) and ("卡片商店" in top_mid_txt):
                    saw_combat = True
                    if (now - last_shop_ts) > 12.0:
                        shop_bought_slots.clear()
                        last_shop_coins = 0
                    last_shop_ts = now
                    if len(shop_bought_slots) < 4:
                        bought_ok, est_coins = self._handle_3v3_card_shop(
                            img, label, shop_bought_slots, fallback_coins=last_shop_coins
                        )
                        last_shop_coins = est_coins
                        self.nav.sleep(0.32 if bought_ok else 0.22)
                    else:
                        self.nav.sleep(0.40)
                    continue

                # Spectating teammate after death? Stop any combat clicks and wait cleanly for settlement!
                if (not hud_active) and any(k in top_mid_txt for k in ("观战中", "切换视角")):
                    if not spectating:
                        logger.info("[%s] 当前处于观战状态，停止操作静候队友结束与结算。", label)
                    spectating = True
                    in_boss = False
                    self.nav.sleep(0.8)
                    continue

                # 3V3 Relay (选择忍者接力): STRICTLY obey user's relay_enabled switch!
                # Require explicit relay wording (never match bare '跳过' alone which can appear on non-relay banners!)
                if "选择忍者接力" in top_mid_txt or (
                    not hud_active
                    and (
                        "忍者接力" in top_mid_txt
                        or ("接力" in top_mid_txt and "跳过" in top_mid_txt)
                    )
                ):
                    saw_combat = True
                    if not allow_relay:
                        logger.info("[%s] 检测到接力界面，未勾选「阵亡自动接力」，立即点击「跳过」跳过读秒（绝不接力）！", label)
                        if not self.nav.tap_text(["跳过"], roi=(420, 560, 860, 718), wait=1.0, img=img, check_drift=False):
                            self.nav.tap(640, 695, wait=1.0, check_drift=False)
                        spectating = True
                        in_boss = False
                        ult_burst_until = 0.0
                    elif any(paid in top_mid_txt for paid in ("勾玉", "消耗", "购买", "消费", "龙玉")):
                        logger.info("[%s] 检测到付费接力(%s)，点击「跳过」(0勾玉)！", label, top_mid_txt[:30])
                        if not self.nav.tap_text(["跳过"], roi=(420, 560, 860, 718), wait=1.0, img=img, check_drift=False):
                            self.nav.tap(640, 695, wait=1.0, check_drift=False)
                        spectating = True
                        in_boss = False
                        ult_burst_until = 0.0
                    else:
                        relay_idx = int(last_slot_tap.get("__relay_idx__", 0))
                        rx = self.RELAY_SLOT_XS[relay_idx % len(self.RELAY_SLOT_XS)]
                        logger.info("[%s] 检测到3V3小队接力(已勾选接力)，点击位置%d (%d,365) 切备用忍者继续战斗！", label, (relay_idx % 3) + 1, rx)
                        self.nav.tap(rx, 365, wait=1.4, check_drift=False)
                        # Backup ninja enters with 0% Ult & potentially different skill layout -> reset combat state!
                        last_slot_tap.clear()
                        last_slot_tap["__relay_idx__"] = relay_idx + 1
                        ult_burst_until = 0.0
                        boss_absent_streak = 0
                        boss_absent_since = 0.0
                    continue

                # 3V3 Settlement detection (strictly when NOT in active combat HUD!)
                if (not hud_active) and (not in_boss) and any(
                    k in top_mid_txt
                    for k in (
                        "点击任意位置继续", "点击屏幕继续", "点击空白处",
                        "表现评分", "战场进度", "获得金鱼币", "总伤害量",
                        "敌方挑战超时", "挑战超时", "胜利", "失败", "MVP",
                    )
                ):
                    return self._clear_3v3_settlement(label, img, save_settlement=save_settlement, auto_like=auto_like)

            # 3. Combat Action:
            #    - ONLY when Boss is truly in the battlefield (in_boss == True)!
            #    - During post-Boss-1 blessing window: fast 0.12s visual scan to catch floating '?' cards!
            #    - During running segments (in_boss == False): ZERO interference!
            if in_boss:
                ult_burst_until, probe_idx = self._perform_3v3_boss_tick(
                    img, tick, label, ult_burst_until, last_slot_tap, probe_idx
                )
                tick += 1
                self.nav.sleep(0.14 if now < ult_burst_until else 0.18)
            elif blessing_window:
                self.nav.sleep(0.12)
            else:
                self.nav.sleep(0.28)

        logger.warning("[%s] 3V3单局监视超时 (%ds)，检查是否已进入结算...", label, max_seconds)
        end_img = self.nav.adb.screencap()
        return self._clear_3v3_settlement(label, end_img, save_settlement=save_settlement, auto_like=auto_like)


class BaseTask(ABC):
    task_id: str = "base"
    display_name: str = "基础任务"
    # False for tasks that spend currency: after an unexpected error the
    # whole task is NOT replayed from scratch (it may already have spent).
    idempotent: bool = True
    # Shared Home-entry hub identifier ("assembly" / "duel" / "chat" / "") for seamless consecutive handoff
    hub_key: str = ""
    # 单模块黑盒测试的预期清单（nmd3/core/module_harness.py 读取）。
    # 新模块填上自己的预期即可自动进测试台；留空则用通用预期。
    expectations: Tuple[str, ...] = ()
    # True for long-camping tasks exempt from the global watchdog
    # (safety.task_timeout_sec). Built-in campers are also exempt by task_id
    # below so their files need no change.
    watchdog_exempt: bool = False
    WATCHDOG_EXEMPT_TASK_IDS = frozenset({"region_hangup", "call_bounty_camp", "clan_daily", "bounty_daily"})  # 悬赏蹲守按设计长时运行
    # Checkpoint-skip exemption for repeat-by-design tasks: daemon red-dot
    # patrol + camping timed-maintenance re-run these when new rewards/timers
    # appear (runner.TIMED_MAINTENANCE_IDS), and clan_daily must re-run for
    # the evening clan war even if the morning pass was ok. Skipping them
    # after the first ok would silently disable those patrols. They still
    # record completion; only the skip is bypassed.
    checkpoint_exempt: bool = False
    CHECKPOINT_EXEMPT_TASK_IDS = frozenset({
        "beast_patrol", "ninja_cabin_training", "friend_rice_ball", "mail_claim",
        "red_dot_sweep", "battlepass_claim", "rank_prestige_claim", "village_trial",
        "clan_daily",
    })

    def __init__(self, nav: GameNavigator, cfg: Dict[str, Any]):
        self.nav = nav
        self.cfg = cfg
        self.combat = CombatAdapter(nav)
        # Set True automatically by DailyRunner when the next enabled task shares the same hub_key!
        self.stay_in_hub: bool = False

    # None denotes a non-combat task. A combat task without a dedicated position uses default_slot.
    squad_key: Optional[str] = None

    def required_squad_slot(self) -> int:
        """Also used by the runner to decide whether the next task can reuse this hub."""
        return squad_slot(self.cfg, self.squad_key) if self.squad_key else 0

    def prepare_squad(self, slot: Optional[int] = None, label: str = "") -> Optional[TaskResult]:
        """Run before entering a combat lobby, including single-module and maintenance paths."""
        slot = self.required_squad_slot() if slot is None else slot
        if slot == 0:
            return None
        name = label or self.display_name
        source = "活动指定"
        if not label and self.squad_key:
            source = ("默认" if self.squad_key == "default_slot" else
                      "专用" if selected_slot(self.cfg.get("squad") or {}, self.squad_key) else "未启用专用，继承默认")
        logger.info("[小队切换] %s 开战前核验方案%d（%s）", name, slot, source)
        if slot > 0 and self.nav.switch_squad_preset(slot):
            return None
        reason = f"小队方案{slot}未核验启用" if slot > 0 else "小队位置无效，未核验"
        note = f"{name}：{reason}，已中止本次战斗"
        logger.warning("[小队切换] %s", note)
        return TaskResult(self.display_name, "partial", note, details=[note], write_checkpoint=False)

    @abstractmethod
    def is_enabled(self) -> bool:
        ...

    @abstractmethod
    def run(self) -> TaskResult:
        ...

    # ---------- 抗干扰架构：checkpoint / 看门狗 / 页面恢复 ----------
    # 人为干扰（手动切页、暂停、杀进程、弹窗打断）后的恢复分工：
    # 1. checkpoint（core/resilience.py）：今日已 ok 完成的模块整模块跳过；
    # 2. 模块内幂等：中途打断后重跑 run()，靠各模块已有的完成态核验
    #    （次数归 0 / 已领取变暗 / 进度已满等）顺现状继续，不重复消费，
    #    消费类模块（idempotent=False）ok 后同样写 checkpoint 受益；
    # 3. 页面恢复：execute 开始前 ensure_known_page + 非主界面先归位；
    # 4. 全局看门狗：单模块超时打断退回主界面记 partial，下次续做。

    def _safety_cfg(self) -> Dict[str, Any]:
        safety = self.cfg.get("safety", {}) if isinstance(self.cfg, dict) else {}
        return safety if isinstance(safety, dict) else {}

    @staticmethod
    def _cfg_bool(value: Any, default: bool) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.strip().lower() in ("true", "false", "yes", "no", "on", "off", "1", "0"):
            return value.strip().lower() in ("true", "yes", "on", "1")
        if isinstance(value, (int, float)):
            return bool(value)
        return default

    def _checkpoint_store(self):
        from nmd3.core.resilience import CheckpointStore

        raw = str(self._safety_cfg().get("checkpoint_path", "logs/checkpoint.json") or "logs/checkpoint.json")
        nav_log_dir = getattr(self.nav, "log_dir", None)
        path = Path(raw)
        if raw == "logs/checkpoint.json":
            # 默认路径跟随 nav.log_dir（跨 CWD 安全）或 logging.log_dir
            if nav_log_dir is not None:
                path = Path(nav_log_dir) / "checkpoint.json"
            else:
                log_dir = str((self.cfg.get("logging", {}) or {}).get("log_dir", "logs") or "logs")
                if log_dir != "logs":
                    path = Path(log_dir) / "checkpoint.json"
        elif not path.is_absolute() and nav_log_dir is not None:
            path = Path(nav_log_dir).parent / path
        return CheckpointStore(path)

    def _game_day(self, now: Optional[datetime] = None) -> date:
        """游戏日日期键：按 schedule.daily_reset_hour/minute（默认 05:05）换算，
        凌晨重置前完成算昨日、重置后自动失效；daemon 跨天无需清理。"""
        cn_tz=timezone(timedelta(hours=8))
        now = datetime.now(cn_tz) if now is None else (now.astimezone(cn_tz) if now.tzinfo is not None else now)
        sched = self.cfg.get("schedule", {}) if isinstance(self.cfg, dict) else {}
        try:
            reset = timedelta(
                hours=int((sched or {}).get("daily_reset_hour", 5)),
                minutes=int((sched or {}).get("daily_reset_minute", 5)),
            )
        except (TypeError, ValueError):
            reset = timedelta(hours=5, minutes=5)
        return (now - reset).date()

    def note_progress(self, milestone: str, state) -> bool:
        """Report a verified game-state change, never just a click or elapsed time."""
        note = getattr(self.nav, "note_task_progress", None)
        return bool(note and note(milestone, state))

    def _watchdog_timeout_sec(self) -> float:
        """本任务的看门狗上限秒数；0 = 关闭/豁免（长蹲守类任务）。"""
        if self.watchdog_exempt or self.task_id in self.WATCHDOG_EXEMPT_TASK_IDS:
            return 0.0
        try:
            return max(0.0, float(self._safety_cfg().get("task_timeout_sec", 1800)))
        except (TypeError, ValueError):
            return 1800.0

    def _recover_to_home_before_run(self) -> None:
        """execute 开始前页面恢复：被手动切页/弹窗打断后先回到主界面再跑模块。

        stay_in_hub 无缝衔接（上一模块留在共享 hub、且本模块同 hub）时跳过
        强制回主界面，保持单入口衔接；恢复失败不阻断，顺现状继续（模块入口
        逻辑 + 页面偏离守卫是下一道防线）。
        """
        from nmd3.core.navigator import ClanWarPreemptError, KickedOfflineError, StopRequested, TaskTimeoutError

        handoff = str(getattr(self.nav, "_hub_handoff_key", "") or "")
        if self.hub_key and handoff == self.hub_key:
            logger.info("[页面恢复] 上一模块留在共享入口(%s)，本模块无缝衔接，跳过强制回主界面。", self.hub_key)
            setattr(self.nav, "_hub_handoff_key", "")
            return
        if getattr(self.nav, "adb", None) is None or not hasattr(self.nav, "ensure_known_page"):
            return
        try:
            page = self.nav.ensure_known_page()
        except (StopRequested, KickedOfflineError, TaskTimeoutError, ClanWarPreemptError):
            raise
        except Exception as exc:
            logger.warning("[页面恢复] 开始前页面识别异常(%s)，顺现状继续执行「%s」。", exc, self.display_name)
            return
        if page == "home":
            setattr(self.nav, "_last_task_ended_home", True)
            setattr(self.nav, "_hub_handoff_key", "")
            return
        logger.warning(
            "[页面恢复] 模块「%s」开始前不在主界面(当前=%s，可能被手动切页/打断)，先恢复到主界面再执行...",
            self.display_name,
            page,
        )
        home_ok = False
        try:
            home_ok = bool(self.nav.return_home(max_steps=12))
        except (StopRequested, KickedOfflineError, TaskTimeoutError, ClanWarPreemptError):
            raise
        except Exception as exc:
            logger.warning("[页面恢复] return_home 异常(%s)，顺现状继续。", exc)
        setattr(self.nav, "_last_task_ended_home", home_ok)
        setattr(self.nav, "_hub_handoff_key", "")
        if home_ok:
            logger.info("[页面恢复] ✓ 已恢复到主界面，继续执行「%s」。", self.display_name)
        else:
            logger.warning("[页面恢复] 未能恢复到主界面，顺现状继续执行「%s」（靠模块入口与偏离守卫兜底）。", self.display_name)

    @staticmethod
    def _checkpoint_timer_still_running(record, now=None, *, margin_seconds=120) -> bool:
        """A verified timer is valid until expiry minus the requested margin."""
        summary=record.get("summary","")
        # Match contiguous Chinese countdown units, not arbitrary resource numbers.
        timers=list(re.finditer(r"(?:(\d+)天)?\s*(?:(\d+)小时)?\s*(?:(\d+)分(?:钟)?)?\s*(?:(\d+)秒)?",summary))
        seconds=[]
        for match in timers:
            if not any(match.groups()):continue
            d,h,m,sec=(int(x or 0) for x in match.groups())
            seconds.append(d*86400+h*3600+m*60+sec)
        if not seconds:return False
        try:
            completed=datetime.fromisoformat(record["completed_at"])
            elapsed=((now or datetime.now(completed.tzinfo))-completed).total_seconds()
        except (TypeError,ValueError,KeyError):return False
        # When dispatch text includes both nominal duration and remaining time,
        # use the last (actual) timer, not the full nominal duration.
        return 0<=elapsed<seconds[-1]-margin_seconds

    def _home_badge_absent(self,roi) -> bool:
        from nmd3.core.navigator import ClanWarPreemptError, KickedOfflineError, StopRequested
        try:
            im=self.nav.capture(handle_interrupts=False,check_drift=False)
            return bool(self.nav.is_home(im) and self.nav.vision.has_red_dot_badge(im,roi,threshold=.58)==False)
        except (StopRequested, KickedOfflineError, ClanWarPreemptError):raise
        except Exception:return False

    def _checkpoint_can_skip(self, record) -> bool:
        # Repeat-by-design modules may override this with stronger evidence.
        return not self.checkpoint_exempt and self.task_id not in self.CHECKPOINT_EXEMPT_TASK_IDS

    def execute(self, force: bool = False) -> TaskResult:
        """抗干扰外壳：checkpoint 跳过已完成 -> 看门狗 -> 偏离/异常自愈执行
        -> ok 写 checkpoint。force=True（单模块调试）绕过 checkpoint 跳过。"""
        if not force and not self.is_enabled():
            return TaskResult(name=self.display_name, status="skipped", summary="配置已关闭")
        from nmd3.core.navigator import ClanWarPreemptError, KickedOfflineError, StopRequested, TaskTimeoutError

        safety = self._safety_cfg()
        store = None
        game_day = self._game_day()
        checkpoint_skip = (
            not force
            and self._cfg_bool(safety.get("resume_skip_completed", True), True)
        )
        if checkpoint_skip:
            try:
                store = self._checkpoint_store()
                record = store.get_record(self.task_id, day=game_day)
            except Exception as exc:  # checkpoint 读失败绝不阻断任务
                logger.warning("[checkpoint] 读取完成记录失败(%s)，照常执行「%s」。", exc, self.display_name)
                record = None
            if record is not None and self._checkpoint_can_skip(record):
                logger.info(
                    "[checkpoint] 模块「%s」今日(%s)已于 %s 完成，跳过续做（单模块调试 force 可强制重跑）。",
                    self.display_name,
                    game_day.isoformat(),
                    record.get("completed_at", "未知时间"),
                )
                return TaskResult(
                    name=self.display_name,
                    status="skipped",
                    summary=f"今日已完成(checkpoint {record.get('completed_at', '')})，断点续做跳过",
                )

        timeout_sec = self._watchdog_timeout_sec()
        t0 = time.time()
        if timeout_sec > 0 and hasattr(self.nav, "set_task_deadline"):
            self.nav.set_task_deadline(timeout_sec, label=self.display_name)
        try:
            res = self._execute_with_recovery(force=force)
        except TaskTimeoutError as exc:
            # 先关看门狗再归位，否则 return_home 内部 check_control 会立刻再抛超时。
            if hasattr(self.nav, "clear_task_deadline"):
                self.nav.clear_task_deadline()
            logger.warning("[看门狗] %s，正在退回主界面恢复（未完成，不写 checkpoint，下次续做）...", exc)
            home_ok = False
            try:
                home_ok = bool(self.nav.return_home(max_steps=10))
            except (StopRequested, KickedOfflineError, ClanWarPreemptError):
                raise
            except Exception:
                pass
            setattr(self.nav, "_last_task_ended_home", home_ok)
            setattr(self.nav, "_hub_handoff_key", "")
            return TaskResult(
                name=self.display_name,
                status="partial",
                summary=(
                    f"连续无已核验进展超时({timeout_sec:g}s)看门狗中断，已{'退回主界面' if home_ok else '尝试恢复'}，"
                    "下次将从断点续做"
                ),
                duration_sec=round(time.time() - t0, 1),
            )
        finally:
            if hasattr(self.nav, "clear_task_deadline"):
                self.nav.clear_task_deadline()

        if res.status == "ok" and res.write_checkpoint and not bool(safety.get("_disable_checkpoint_write", False)):
            # 只有最终 ok（且非黑盒测试台隔离运行）才写 checkpoint（收尾门禁降级 partial 的不写）；
            # 写失败只告警，不改变任务结果。
            try:
                # 固定任务开始时的游戏日：跨 05:05 重置完成不得写进新一天。
                (store or self._checkpoint_store()).mark_completed(
                    self.task_id, summary=res.summary, day=game_day
                )
            except Exception as exc:
                logger.warning("[checkpoint] 写入完成记录失败(%s)，任务结果不受影响。", exc)
        return res

    def _execute_with_recovery(self, force: bool = False) -> TaskResult:
        # is_enabled 已由 execute() 外壳检查过，这里不重复调用。
        from nmd3.core.navigator import ClanWarPreemptError, KickedOfflineError, PageDriftError, StopRequested, TaskTimeoutError

        t0 = time.time()
        max_drift_retries = max(0, min(5, int(self.cfg.get("safety", {}).get("max_drift_retries", 5))))
        max_error_retries = max(0, min(2, int(self.cfg.get("safety", {}).get("max_error_retries", 2))))
        max_invite_resumes = 3
        if not self.idempotent:
            # 消费类任务仍禁止「未知异常后整任务盲重放」(max_error_retries=0)；
            # 但 PageDriftError 发生在点击动作「之前」(零漏点)，且商店/召唤/竞技场等全部实时核验
            # 剩余次数与已售罄态，因此被邀请参战或用户手动接管切页打悬赏后，允许安全归位续做！
            max_error_retries = 0
            max_drift_retries = min(2, max_drift_retries)
        drift_count = 0
        invite_resume_count = 0
        drift_same_page_streak = 0
        drift_last_actual = ""
        error_count = 0
        logger.info("========== 开始执行模块: %s ==========", self.display_name)
        # 页面状态机恢复：被手动切页/弹窗打断后先归位再跑（hub 衔接时跳过）。
        self._recover_to_home_before_run()

        while True:
            self.nav.clear_expected_pages()
            if hasattr(self.nav, "_invite_interrupted_task"):
                self.nav._invite_interrupted_task = False
            try:
                res = self.run()
                # If a task actually ran run() and returned "skipped" after navigating away from Home/Hub
                # (e.g. absent Snow Realm / multi-phase Wudao/Weekend events), verify hub handoff or run Home gate!
                skipped_after_nav = (
                    res.status == "skipped"
                    and res.summary != "配置已关闭"
                    and "checkpoint" not in (res.summary or "")
                )
                can_stay_in_hub = (
                    self.stay_in_hub
                    and bool(self.hub_key)
                    and (res.status in ("ok", "partial") or skipped_after_nav)
                )
                # Strict post-module Home / Hub exit gate: if staying inside a shared hub, verify we ACTUALLY
                # landed on self.hub_key (otherwise fall through to Home exit gate so broken hubs never leak!).
                if (
                    can_stay_in_hub
                    and hasattr(self.nav, "detect_page")
                    and getattr(self.nav, "adb", None) is not None
                ):
                    self.nav.clear_expected_pages()
                    hub_img = None
                    if (
                        getattr(self.nav, "_last_img", None) is not None
                        and (time.time() - float(getattr(self.nav, "_last_capture_ts", 0.0))) < 0.8
                    ):
                        hub_img = self.nav._last_img
                    elif hasattr(self.nav, "capture"):
                        hub_img = self.nav.capture(handle_interrupts=False, check_drift=False)
                    if hub_img is not None and self.nav.detect_page(hub_img) != self.hub_key:
                        logger.warning(
                            "[模块收尾核验] 模块「%s」预期留在共享入口(%s)但当前页为 %s，降级走主界面归位！",
                            self.display_name, self.hub_key, self.nav.detect_page(hub_img),
                        )
                        self.stay_in_hub = False
                        can_stay_in_hub = False

                need_home_gate = (res.status != "skipped" or skipped_after_nav) and (not self.stay_in_hub or res.status == "error")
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
                    setattr(self.nav, "_hub_handoff_key", "")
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
                elif can_stay_in_hub:
                    # 留在共享 hub 等下一同 hub 模块无缝衔接（含已进集会所后 skip 的模块，如未找到雪落忍界）：
                    # 明确标记 _hub_handoff_key，避免下一同 hub 模块误触发回主界面再进集会所！
                    setattr(self.nav, "_hub_handoff_key", self.hub_key)
                    setattr(self.nav, "_last_task_ended_home", False)
                elif res.status != "skipped":
                    setattr(self.nav, "_hub_handoff_key", "")
                    setattr(self.nav, "_last_task_ended_home", True)
                # status == "skipped"：页面未动，保留原有 home/hub 标志供下一模块判断。
                res.duration_sec = round(time.time() - t0, 1)
                notes = []
                if invite_resume_count > 0:
                    notes.append(f"经{invite_resume_count}次受邀参战后自动续做")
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
                # Accepted team invite (悬赏/家族首领/季节活动): ALWAYS cleanly return Home & resume interrupted module!
                if getattr(drift, "by_invite", False):
                    invite_resume_count += 1
                    if invite_resume_count <= max_invite_resumes:
                        logger.info(
                            "[受邀参战续做 %d/%d] 受邀参战已结束(%s)，正在确认归位主界面并回到「%s」继续未完进度...",
                            invite_resume_count,
                            max_invite_resumes,
                            drift.actual,
                            self.display_name,
                        )
                        self.nav.return_home(max_steps=14)
                        continue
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
                    except (StopRequested, KickedOfflineError, TaskTimeoutError, ClanWarPreemptError):
                        raise
                    except Exception:
                        pass
                    setattr(self.nav, "_last_task_ended_home", home_ok)
                    setattr(self.nav, "_hub_handoff_key", "")
                    return TaskResult(
                        name=self.display_name,
                        status="error",
                        summary=f"连续偏离到同一页面 {drift.actual}（已熔断跳出）: {drift}",
                        duration_sec=round(time.time() - t0, 1),
                    )
                if drift_count <= max_drift_retries:
                    logger.warning(
                        "[页面纠偏 %d/%d] %s -> 正在等待当前对局/操作结束并自动退回主界面，重新进入「%s」断点续做...",
                        drift_count,
                        max_drift_retries,
                        drift,
                        self.display_name,
                    )
                    self.nav.return_home(max_steps=14)
                    continue
                logger.error(
                    "[页面纠偏失败] 模块「%s」页面偏离第 %d 次（允许重试 %d 次，%s），跳出本模块并退回主界面继续后续任务。",
                    self.display_name,
                    drift_count,
                    max_drift_retries,
                    drift,
                )
                home_ok = False
                try:
                    home_ok = bool(self.nav.return_home(max_steps=14))
                except (StopRequested, KickedOfflineError, TaskTimeoutError, ClanWarPreemptError):
                    raise
                except Exception:
                    pass
                setattr(self.nav, "_last_task_ended_home", home_ok)
                setattr(self.nav, "_hub_handoff_key", "")
                return TaskResult(
                    name=self.display_name,
                    status="error",
                    summary=f"连续页面偏离未能恢复(已安全跳出): {drift}",
                    duration_sec=round(time.time() - t0, 1),
                )
            except (StopRequested, KickedOfflineError, TaskTimeoutError, ClanWarPreemptError):
                # 看门狗超时/用户停止/顶号/周六日20点家族战抢占不走异常重试，原样上抛。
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
                except (StopRequested, KickedOfflineError, TaskTimeoutError, ClanWarPreemptError):
                    raise
                except Exception:
                    pass
                setattr(self.nav, "_last_task_ended_home", home_ok)
                setattr(self.nav, "_hub_handoff_key", "")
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


class BossRoomHelper:
    """Unified 6-stage co-op Boss room lifecycle helper shared across Clan Boss, Region Hangup,
    Bounty rooms, Invite acceptance, and future reskinned Boss events:
      ① 进房校验 (人数已满/解散/次数已满)
      ② 房内准备/拉人 (识别等待房绝不误触战斗HUD；点「准备」并核验「取消准备」绝不误取消)
      ③ 加载过渡 (0% 0% 黑底角色卡 / 载入中 / 黑屏切场 -> 耐心等待绝不误退房)
      ④ 实时战斗 (仅确认真正进入战斗HUD后启动 CombatAdapter)
      ⑤ 战后结算 (挑战成功/失败 + 确定 / 伤害排行 / 分享和收藏 / 恭喜获得 统一清完)
      ⑥ 干净退出 (安全退房 / 回大厅或主界面)
    """

    ROOM_CUES = (
        "点击邀请族员",
        "点击邀请好友",
        "允许队员邀请好友",
        "最大接力次数",
        "等待队长",
        "战斗部署",
        "队员已准备",
        "队伍至少需要",
        "未就绪",
        "家族Boss",
        "家族BOSS",
        "邀请族员",
    )
    SETTLE_CUES = (
        "恭喜获得",
        "伤害排行",
        "战斗胜利",
        "战斗失败",
        "挑战成功",
        "挑战失败",
        "挑战结束",
        "点击空白处",
        "点击屏幕继续",
        "点击此处返回",
        "分享和收藏",
        "本局获得宝箱",
        "获得奖励",
    )
    CAP_REACHED_CUES = (
        "协助次数已达上限",
        "助战次数已满",
        "奖励次数已用完",
        "今日次数已达上限",
        "今日奖励次数已用完",
        "今日奖励次数已满",
        "今日奖励次数已达上限",
        "今日奖励次数不足",
        "今日奖励次数为0",
        "次数已用完",
        "不会获得奖励",
        "无奖励",
        "挑战次数不足",
        "特训点不足",
        "特训点数不足",
        "能量不足",
        "音符不足",
        "体力不足",
    )
    CLOSED_OR_KICKED_CUES = (
        "队伍已满",
        "人数已满",
        "房间已满",
        "房间不存在",
        "队伍已解散",
        "已解散",
        "踢出",
        "请离",
        "房主已离开",
        "已开始",
        "已经开始战斗",
        "已过期",
        "超时失效",
        "加入失败",
        "邀请已过期",
        "忍阶不足",
    )
    READY_BTN_ROI = (930, 608, 1265, 710)

    @classmethod
    def is_team_room(cls, mid_txt: str, bot_txt: str = "") -> bool:
        """True when current screen is a co-op Boss/Bounty/Activity waiting room."""
        m = re.sub(r"\s+", "", mid_txt or "")
        b = re.sub(r"\s+", "", bot_txt or m)
        if any(k in m for k in ("忍村试炼", "关卡列表")):
            return False
        if "取消准备" in b or ("准备" in b and "备战" not in b and "购买" not in b):
            return True
        return any(k in m for k in cls.ROOM_CUES)

    @classmethod
    def is_loading_screen(cls, img: Optional[np.ndarray], txt: str = "", allow_black_fade: bool = False) -> bool:
        """True during co-op Boss loading cards ('0% 0%' on dark background), '载入中', or black transition fade."""
        return GameNavigator._looks_like_team_loading_screen(img, txt, allow_black_fade=allow_black_fade)

    @classmethod
    def is_settlement_screen(cls, page: str, txt: str = "") -> bool:
        """True on ANY post-combat settlement/result/reward screen (including 家族Boss 挑战成功+确定)."""
        if page in ("combat_settle", "combat_result", "reward_modal"):
            return True
        t = re.sub(r"\s+", "", txt or "")
        return any(k in t for k in cls.SETTLE_CUES)

    @classmethod
    def check_abort_reason(cls, txt: str) -> Optional[str]:
        """Classify room entry/wait abort messages -> 'cap_reached', 'full_or_closed', or None."""
        t = re.sub(r"\s+", "", txt or "")
        if any(k in t for k in cls.CAP_REACHED_CUES):
            return "cap_reached"
        if any(k in t for k in cls.CLOSED_OR_KICKED_CUES):
            return "full_or_closed"
        return None

    @staticmethod
    def find_green_ready_button(img: Optional[np.ndarray]) -> Optional[Tuple[int, int]]:
        """Fast HSV detector for the bright green 准备 button in bottom-right (x=920..1265, y=560..705)."""
        if img is None or img.size == 0 or img.shape[0] < 705 or img.shape[1] < 1265:
            return None
        x1, y1, x2, y2 = 920, 560, 1265, 705
        roi = img[y1:y2, x1:x2]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = (hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 88) & (hsv[:, :, 1] >= 110) & (hsv[:, :, 2] >= 120)
        if int(mask.sum()) < 1600:
            return None
        ys, xs = np.where(mask)
        return x1 + int(xs.mean()), y1 + int(ys.mean())

    @classmethod
    def ensure_ready(
        cls,
        nav: GameNavigator,
        img: np.ndarray,
        label: str,
        last_tap_ts: float = 0.0,
    ) -> Tuple[bool, bool, float]:
        """Press bottom-right '准备' safely ONCE and verify it flips to '取消准备'/'已准备' (NEVER cancels!).
        Returns (ready_confirmed, did_tap, new_last_tap_ts).
        """
        btn_txt = nav.vision.read_text_concat(img, roi=cls.READY_BTN_ROI)
        if "取消" in btn_txt or "已准备" in btn_txt:
            logger.info("[%s] 已核验右下角按钮为「%s」(已准备就绪)！", label, btn_txt[:10])
            return True, False, last_tap_ts
        now = time.time()
        if (now - last_tap_ts) < 2.5:
            return False, False, last_tap_ts
        ready_box = nav.vision.find_text(img, ["准备", "出战", "开始挑战"], roi=cls.READY_BTN_ROI)
        if ready_box and "取消" not in (ready_box.text or "") and "已准备" not in (ready_box.text or ""):
            nav.tap(ready_box.cx, ready_box.cy, wait=0.8, jitter=6, humanize=False, check_drift=False)
            chk = nav.capture(handle_interrupts=False, check_drift=False)
            chk_bt = nav.vision.read_text_concat(chk, roi=cls.READY_BTN_ROI)
            confirmed = ("取消" in chk_bt) or ("已准备" in chk_bt)
            logger.info("[%s] 已点击「%s」(核验已准备=%s)！", label, ready_box.text, confirmed)
            return confirmed, True, time.time()
        green_pt = cls.find_green_ready_button(img)
        if green_pt is not None:
            nav.tap(green_pt[0], green_pt[1], wait=0.8, jitter=6, humanize=False, check_drift=False)
            chk = nav.capture(handle_interrupts=False, check_drift=False)
            chk_bt = nav.vision.read_text_concat(chk, roi=cls.READY_BTN_ROI)
            confirmed = ("取消" in chk_bt) or ("已准备" in chk_bt)
            logger.info("[%s] 已点击绿色准备按钮 %s (核验已准备=%s)！", label, green_pt, confirmed)
            return confirmed, True, time.time()
        return False, False, last_tap_ts

    @staticmethod
    def leave_room(nav: GameNavigator) -> None:
        """Exit any co-op Boss/Bounty waiting room via top-left back arrow and safely confirm leave."""
        nav.tap(64, 48, wait=1.2, check_drift=False)
        pop = nav.capture(handle_interrupts=False, check_drift=False)
        pop_t = re.sub(r"\s+", "", read_zones_safe(nav.vision, pop, ((220, 140, 1060, 620),)))
        if GameNavigator.looks_like_payment_request_text(pop_t):
            nav.tap_text(["取消","返回","关闭"],roi=(200,400,1050,680),wait=.8,img=pop,exact=True,check_drift=False)
            return
        if any(bad in pop_t for bad in ("不会获得奖励", "次数已用完")):
            return
        if any(k in pop_t for k in ("离开队伍", "解散队伍", "退出队伍", "确定退出", "确认离开")):
            btn=nav.vision.find_text(pop,["确定","确认","离开"],roi=(560,420,1040,640),exact=True)
            if btn is not None:
                local=(max(0,btn.x1-50),max(0,btn.y1-35),min(1280,btn.x2+50),min(720,btn.y2+35))
                if nav.vision.is_safe_non_jade_roi(pop,local,strict_no_jade=True):
                    nav.tap(btn.cx,btn.cy,wait=1.2,check_drift=False)

    @classmethod
    def clear_post_battle_and_exit(
        cls,
        nav: GameNavigator,
        label: str,
        save_settlement: bool = True,
        return_home: bool = True,
    ) -> None:
        """Sweep all post-battle settlement/reward popups (including 挑战成功+确定) and cleanly return Home."""
        for i in range(3):
            cur = nav.adb.screencap() if nav.adb is not None else nav.capture(handle_interrupts=False, check_drift=False)
            pg = nav.detect_page(cur)
            if pg == "home":
                break
            txt = nav.vision.read_text_concat(cur, roi=(140, 20, 1140, 700))
            if cls.is_settlement_screen(pg, txt):
                CombatAdapter(nav)._clear_settlement_screens(label, cur, save_settlement=(save_settlement and i == 0))
                nav.dismiss_reward_popups(3)
                continue
            break
        if return_home:
            nav.return_home(max_steps=10)
