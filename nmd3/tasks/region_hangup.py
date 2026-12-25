"""Province-agnostic Region Chat hangup & BOSS/Activity recruitment auto-joiner.

Opens Home -> 聊天 -> 4th top tab (地区频道, automatically adapts to ANY province/region such as
福建省/广东省/浙江省/北京市/etc.), calibrates the right-side 筛选 panel (ALWAYS turns 3V3 OFF and
keeps 活动玩法 ON), watches live recruitment cards for:
  - 家族BOSS (家族首领/家族副本)
  - 师徒BOSS (师徒首领/师徒挑战)
  - 首领BOSS (with configurable level filter, default 90~130)
  - 讨伐鬼族 (周末活动)
  - Opt-in seasonal rotating events (镜界百器/异鬼活动/拟态特训/天权演武/幽狱永镇/海音长鸣/逆袭悬赏/藏宝图/深渊军团)
Also supports optional clan-chat scanning and scheduled region auto-shout (自动喊话).
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from nmd3.core.navigator import KickedOfflineError, StopRequested
from nmd3.tasks.base import BaseTask, CombatAdapter, TaskResult, read_zones_safe

logger = logging.getLogger("nmd3.tasks.region")


# Hard-rejected card tokens (expired/full/non-combat/3V3 credit-risk)
CARD_REJECT_KEYWORDS = (
    "超时失效",
    "超时尖效",
    "超时",
    "已失效",
    "已过期",
    "已满",
    "队伍已满",
    "房间已满",
    "已开始",
    "已结束",
    "已解散",
    "已完成",
    "家族邀请",
    "加入家族",
    "拜师",
    "收徒",
    "3V3",
    "3v3",
    "排位",
    "决胜峡路",
    "武道大会",
    "切磋",
    "悬赏令",
    "发红包",
    "通过召唤",
    "合成SS",
    "获得皮肤",
    "获得头像",
    "获得忍者",
    "获得SSR",
)

# Hard-rejected tokens for Clan Chat opportunistic bounty/BOSS cards (allows 悬赏令, blocks expired/full/3V3)
CLAN_EXPIRED_OR_BAD_TOKENS = (
    "超时失效",
    "超时尖效",
    "超时",
    "已失效",
    "已过期",
    "已满",
    "队伍已满",
    "房间已满",
    "已开始",
    "已结束",
    "已解散",
    "已完成",
    "已领取",
    "已领完",
    "手慢了",
    "家族邀请",
    "加入家族",
    "拜师",
    "收徒",
    "3V3",
    "3v3",
    "排位",
    "决胜峡路",
    "武道大会",
    "切磋",
    "发红包",
    "红包数量",
    "通过召唤",
    "合成SS",
    "获得皮肤",
    "获得头像",
    "获得忍者",
    "获得SSR",
)

# Join/invite cues that distinguish real clickable recruitment cards from plain player chat messages
CARD_ACTION_CUES = (
    "点击加入",
    "立即加入",
    "加入队伍",
    "前往助战",
    "协助",
    "助战",
    "申请加入",
    "点击进入",
    "点击参与",
    "邀请你",
    "一起挑战",
    "组队",
    "人数",
    "难度",
    "Lv.",
    "LV.",
    "lv.",
    "级",
)

JOIN_BUTTON_WORDS = ("点击加入", "立即加入", "加入队伍", "前往助战", "点击进入", "点击参与", "协助", "助战", "加入")


@dataclass
class ChatCard:
    y1: int
    y2: int
    text: str
    tap_x: int
    tap_y: int
    signature: str


def is_team_full_or_expired(card_text: str) -> bool:
    """Return True if a chat recruitment card is expired, already ended, or has a full team (e.g. 5/5)."""
    txt = re.sub(r"\s+", "", card_text or "")
    if any(
        bad in txt
        for bad in ("超时", "失效", "尖效", "已过期", "已结束", "已满", "已开始", "已解散", "已完成", "已领完", "已领取", "手慢了")
    ):
        return True
    # Check team member ratio like 5/5, 3/3, 4/4 (ignore dates like 12/14 or timestamps)
    for m in re.finditer(r"(\d{1,2})\s*/\s*(\d{1,2})", txt):
        cur_n, max_n = int(m.group(1)), int(m.group(2))
        if 1 <= max_n <= 10 and cur_n >= max_n:
            return True
    return False


def segment_chat_cards(img: np.ndarray) -> List[Tuple[int, int]]:
    """Pixel-exact vertical card segmentation inside Chat panel (x=100..610, y=80..640).

    Separates distinct chat bubbles / bounty cards / red envelopes from the cream chat background
    (R>225, G>220, B>195), ensuring tall cards like S/SS+ 悬赏令 (180~215px tall with a 92px portrait
    gap between title and '队伍人数') are NEVER split into two halves!
    """
    roi = img[80:640, 100:610]
    if roi.size == 0:
        return []
    is_bg = (roi[:, :, 2] > 225) & (roi[:, :, 1] > 220) & (roi[:, :, 0] > 195)
    non_bg = (~is_bg).sum(axis=1)
    bands: List[Tuple[int, int]] = []
    in_b = False
    s = 0
    gap = 0
    for i, cnt in enumerate(non_bg):
        if cnt >= 180:
            if not in_b:
                in_b = True
                s = i
            gap = 0
        elif in_b:
            gap += 1
            if gap > 6:
                e = i - gap
                if e - s >= 28:
                    bands.append((80 + s, 80 + e))
                in_b = False
    if in_b and (len(non_bg) - 1 - s) >= 28:
        bands.append((80 + s, 80 + len(non_bg) - 1))
    return bands


def is_card_visually_expired_gray(img: np.ndarray, y1: int, y2: int) -> bool:
    """Detect pure-grayscale expired bounty/invite cards in Clan Chat (verified: expired mean_S=1.9, p90_S=4.0)."""
    ry1 = max(85, y1 + 45)
    ry2 = min(635, y2 - 30)
    if ry2 - ry1 < 25:
        return False
    patch = img[ry1:ry2, 410:590]
    if patch.size == 0:
        return False
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    mean_s = float(hsv[:, :, 1].mean())
    p90_s = float(np.percentile(hsv[:, :, 1], 90))
    mean_v = float(hsv[:, :, 2].mean())
    return mean_s < 10.0 and p90_s < 18.0 and 75.0 <= mean_v <= 185.0


def find_clan_red_envelopes(img: np.ndarray, vision) -> List[Tuple[int, int, str]]:
    """Locate unclaimed 忍币红包 / 勾玉红包 cards in Clan Chat (x=85..650, y=85..635).

    Real-game calibrated on exp_real_rp_0_chat.png (unclaimed: vivid crimson H=176, S=193, V=197 + '点击拆开')
    and exp_real_rp_2_after.png (claimed: dark muted maroon + '已拆开' -> 0 false positives!):
    1. Calibrated crimson/scarlet red-envelope pixel block detector (handles both left-side clanmate
       envelopes x=88..252 and right-side self envelopes x=482..646, excluding avatars x<82 / x>652).
    2. OCR verification excluding '已拆开'/'已领取'/'已领完'/'已过期'/'发红包'/bounty cards, plus
       fallback OCR scan for '点击拆开'/'忍币红包'/'勾玉红包'/'家族红包' in case of special artwork.

    Returns list of `(tap_x, tap_y, label)` sorted bottom-to-top (newest first).
    """
    reject_tokens = (
        "已拆开",
        "已领取",
        "已领完",
        "已被领完",
        "已过期",
        "手慢了",
        "已失效",
        "超时",
        "失效",
        "尖效",
        "发红包",
        "红包数量",
        "当前拥有",
        "领取了",
        "悬赏令",
        "级赏令",
        "队伍人数",
        "点击加入",
        "加入家族",
        "离开家族",
    )
    results: List[Tuple[int, int, str]] = []
    seen_ys: List[int] = []

    # Pass 1: Crimson/scarlet red-envelope rectangular block detector (covers both left & right envelopes)
    x1, y1, x2, y2 = 85, 85, 650, 635
    strip = img[y1:y2, x1:x2]
    if strip.size > 0:
        hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
        red_mask = (
            ((hsv[:, :, 0] <= 14) | (hsv[:, :, 0] >= 166))
            & (hsv[:, :, 1] >= 120)
            & (hsv[:, :, 2] >= 135)
        )
        row_red = red_mask.sum(axis=1)
        in_band = False
        b_start = 0
        gap = 0

        def _commit_env(bs: int, be: int) -> None:
            height = be - bs + 1
            total_px = int(row_red[bs : be + 1].sum())
            if height < 42 or total_px < 2200:
                return
            abs_y1, abs_y2 = y1 + bs, y1 + be
            sub_mask = red_mask[bs : be + 1]
            xs = np.where(sub_mask.any(axis=0))[0]
            if len(xs) == 0:
                return
            span_w = int(xs[-1] - xs[0] + 1)
            if span_w < 85:
                return
            cx = max(130, min(585, x1 + int((xs[0] + xs[-1]) // 2)))
            cy = max(112, min(615, (abs_y1 + abs_y2) // 2))
            card_roi = (max(85, x1 + int(xs[0]) - 15), max(80, abs_y1 - 24), min(660, x1 + int(xs[-1]) + 15), min(640, abs_y2 + 24))
            card_txt = re.sub(r"\s+", "", vision.read_text_concat(img, roi=card_roi))
            if any(bad in card_txt for bad in reject_tokens):
                return
            label = "勾玉红包" if "勾玉" in card_txt else ("忍币红包" if "忍币" in card_txt else "家族红包")
            seen_ys.append(cy)
            results.append((cx, cy, label))

        for row_i, cnt in enumerate(row_red):
            if cnt >= 45:
                if not in_band:
                    in_band = True
                    b_start = row_i
                gap = 0
            elif in_band:
                gap += 1
                if gap > 14:
                    _commit_env(b_start, row_i - gap)
                    in_band = False
        if in_band:
            _commit_env(b_start, len(row_red) - 1)

    # Pass 2: Fallback OCR scan for explicit '点击拆开' / special non-crimson red envelopes
    boxes = vision.ocr(img, roi=(85, 85, 650, 635))
    for b in boxes:
        bt = re.sub(r"\s+", "", b.text)
        if not any(k in bt for k in ("点击拆开", "忍币红包", "勾玉红包", "家族红包", "领取红包")):
            continue
        cy = max(112, min(615, b.cy - 40 if "点击拆开" in bt else b.cy))
        cx = max(130, min(585, b.cx))
        if any(abs(cy - sy) <= 55 for sy in seen_ys):
            continue
        near_txt = re.sub(
            r"\s+",
            "",
            vision.read_text_concat(img, roi=(max(85, cx - 100), max(80, cy - 110), min(660, cx + 100), min(640, cy + 110))),
        )
        if any(bad in near_txt for bad in reject_tokens):
            continue
        label = "勾玉红包" if "勾玉" in near_txt else ("忍币红包" if "忍币" in near_txt else "家族红包")
        seen_ys.append(cy)
        results.append((cx, cy, label))

    results.reverse()  # Newest (bottom) first
    return results


def parse_red_envelope_result_modal(img: np.ndarray, vision) -> Optional[Tuple[bool, str]]:
    """Inspect the centered red-envelope result popup (x=410..870, y=65..660, verified on exp_real_rp_1_opened.png).

    Returns:
      - `(True, '忍币红包 x660')` / `(True, '勾玉红包 x88')` if a reward result popup is open,
      - `(False, '已领完/无法领取')` if an empty/late popup is open,
      - `None` if no red-envelope result modal is currently visible.
    """
    modal_txt = re.sub(r"\s+", "", vision.read_text_concat(img, roi=(400, 60, 880, 670)))
    if not modal_txt:
        return None
    if any(k in modal_txt for k in ("发红包", "红包数量", "当前拥有")):
        return None
    is_rp_modal = (
        ("来自" in modal_txt and any(k in modal_txt for k in ("红包", "详情", "詳情", "恭喜发财", "手慢了", "领完")))
        or any(k in modal_txt for k in ("忍币红包", "勾玉红包", "领取详情", "颌取詳情", "手慢了"))
    )
    if not is_rp_modal:
        return None
    if any(k in modal_txt for k in ("手慢了", "已领完", "已被领完", "已过期", "忍阶不足", "无法领取")):
        return False, "红包已领完或条件不符"
    kind = "勾玉红包" if "勾玉" in modal_txt else ("忍币红包" if "忍币" in modal_txt else "家族红包")
    m_amt = re.search(r"[xX×]\s*(\d+)", modal_txt)
    if m_amt:
        return True, f"{kind} x{m_amt.group(1)}"
    if any(k in modal_txt for k in ("来自", "领取详情", "颌取詳情", "恭喜获得", "手气")):
        return True, kind
    return None


def claim_clan_red_envelope(nav, cx: int, cy: int, label: str = "家族红包") -> Tuple[bool, str]:
    """Safely tap and claim a Clan Chat 忍币红包 / 勾玉红包 (strictly guards against 发红包 modal!).

    Verified live on exp_real_rp_0_chat.png -> exp_real_rp_1_opened.png -> exp_real_rp_2_after.png:
    - Single tap on the red envelope claims it immediately and displays the centered result modal
      (e.g. '忍币红包 x660 / 来自 xxx / 领取详情 >') on top of the dimmed Chat drawer.
    - Tapping dimmed left margin (200, 360) cleanly closes the modal back into 聊天 -> 家族.

    Returns `(claimed_ok, detail_note)`.
    """
    # Safety clamp: never tap bottom input bar / 发红包 icon (y > 635)
    safe_y = max(112, min(615, cy))
    safe_x = max(130, min(585, cx))
    logger.info("[家族红包] 发现未领取%s (%d, %d)，点击拆开...", label, safe_x, safe_y)
    nav.tap(safe_x, safe_y, wait=0.95, jitter=6)

    pop = nav.adb.screencap()
    pop_txt = re.sub(r"\s+", "", nav.vision.read_text_concat(pop, roi=(240, 90, 1040, 640)))

    # Ironclad guard: NEVER interact with the 发红包 send modal!
    if any(k in pop_txt for k in ("发红包", "红包数量", "当前拥有")):
        logger.warning("[家族红包] 误入发红包弹窗，立即安全退出（绝不发送）！")
        nav.tap(640, 42, wait=0.7, check_drift=False)
        if nav.detect_page(nav.adb.screencap()) != "chat":
            x_pos = nav._find_close_x(nav.adb.screencap()) if hasattr(nav, "_find_close_x") else None
            nav.tap(x_pos[0] if x_pos else 1100, x_pos[1] if x_pos else 120, wait=0.6, check_drift=False)
        return False, "误入发红包界面已取消"

    # Check if the centered red-envelope result popup opened immediately (verified NMD3 behavior!)
    parsed = parse_red_envelope_result_modal(pop, nav.vision)
    claimed_ok = False
    note = f"{label}未领到"

    if parsed is not None:
        claimed_ok, parsed_desc = parsed
        note = f"成功领取{parsed_desc}" if claimed_ok else parsed_desc
    else:
        # Fallback if some special event red envelope has a separate '开'/'拆' confirmation button
        open_box = nav.vision.find_text(pop, ["开", "拆开", "拆", "抢红包", "立即领取"], roi=(420, 220, 860, 580))
        if open_box and "详情" not in open_box.text:
            nav.tap(open_box.cx, open_box.cy, wait=0.95, jitter=6, check_drift=False)
            pop = nav.adb.screencap()
            parsed2 = parse_red_envelope_result_modal(pop, nav.vision)
            if parsed2 is not None:
                claimed_ok, parsed_desc = parsed2
                note = f"成功领取{parsed_desc}" if claimed_ok else parsed_desc
            else:
                pop_txt = re.sub(r"\s+", "", nav.vision.read_text_concat(pop, roi=(240, 90, 1040, 640)))
                if any(k in pop_txt for k in ("手慢了", "已领完", "已被领完", "已领取", "已过期", "忍阶不足")):
                    note = f"{label}已领完或条件不符"
                elif any(k in pop_txt for k in ("恭喜获得", "手气", "抢到了", "获得忍币", "获得勾玉", "领取成功")):
                    claimed_ok = True
                    note = f"成功领取{label}"
        else:
            if any(k in pop_txt for k in ("手慢了", "已领完", "已被领完", "已领取", "已过期", "忍阶不足")):
                note = f"{label}已领完或条件不符"
            elif any(k in pop_txt for k in ("恭喜获得", "手气", "抢到了", "领取了")):
                claimed_ok = True
                note = f"成功领取{label}"

    # Cleanly dismiss the centered red-envelope result popup back to 聊天 -> 家族
    # Strictly use check_drift=False on modal dismiss taps so _pre_action_drift_guard() NEVER closes
    # '恭喜获得' first and lets the tap click through onto Clan Chat's bottom '发送' button (606..668, 667..701)!
    for _ in range(3):
        cur = nav.adb.screencap()
        cur_txt = re.sub(r"\s+", "", nav.vision.read_text_concat(cur, roi=(240, 90, 1040, 640)))
        if any(k in cur_txt for k in ("发红包", "红包数量", "当前拥有")):
            nav.tap(640, 42, wait=0.6, check_drift=False)
            continue
        if parse_red_envelope_result_modal(cur, nav.vision) is not None:
            # Verified on exp_real_rp_1_opened.png -> exp_real_rp_2_after.png: dimmed left area closes modal!
            nav.tap(200, 360, wait=0.65, jitter=8, check_drift=False)
            continue
        if nav.detect_page(cur) == "chat":
            break
        m_ok = nav.vision.match_template(cur, "btn_confirm_yellow", roi=(420, 560, 860, 712), threshold=0.75)
        if m_ok:
            nav.tap(m_ok[0], m_ok[1], wait=0.6, jitter=6, check_drift=False)
        else:
            nav.tap(200, 360, wait=0.6, jitter=8, check_drift=False)

    return claimed_ok, note


def match_clan_opportunistic_card(card_text: str, cfg: Dict) -> Optional[Tuple[str, str]]:
    """Match an ACTIVE, NOT-FULL Clan Chat S/SS+ bounty or BOSS card for opportunistic joining (zero camping).

    Respects user's `assembly.bounty` grade/star settings and `region` BOSS toggles, and strictly blocks 3V3,
    expired cards (`超时失效`/`超时尖效`), and full teams (`5/5`).
    """
    txt = re.sub(r"\s+", "", card_text or "")
    if len(txt) < 4:
        return None
    if is_team_full_or_expired(txt) or any(bad in txt for bad in CLAN_EXPIRED_OR_BAD_TOKENS):
        return None

    # 1. Opportunistic Clan S / SS+ / SS / A Bounty cards (strictly honors user's target_grades & call-bounty toggle!)
    bcfg = cfg.get("assembly", {}).get("bounty", {})
    if bool(bcfg.get("enabled", True)) and bool(bcfg.get("join_call_bounty", True)):
        upper = txt.upper()
        is_bounty = any(k in txt for k in ("悬赏令", "级赏令", "悬赏")) or (
            "忍阶限制" in txt and "队伍人数" in txt
        )
        if is_bounty:
            allowed_raw = bcfg.get("target_grades", bcfg.get("allowed_grades", ["S", "SS+"]))
            allowed_grades = {str(g).upper() for g in allowed_raw} if isinstance(allowed_raw, (list, tuple, set)) else set()

            # Determine card bounty grade (check SS+ before SS before S!)
            grade: Optional[str] = None
            if "SS+" in upper or "SS十" in upper or "SS＋" in upper:
                grade = "SS+"
            elif re.search(r"(?<![A-Z])SS(?:级|悬|赏)", upper):
                grade = "SS"
            elif re.search(r"(?<![A-Z])S(?:级|悬|赏)", upper):
                grade = "S"
            elif re.search(r"(?<![A-Z])A(?:级|悬|赏)", upper):
                grade = "A"

            if grade == "SS+" and "SS+" in allowed_grades:
                # SS+ 星级只读 min/max（删 ss_plus_allowed_stars 双源）
                try:
                    lo = max(1, min(6, int(bcfg.get("ss_plus_min_star", 1))))
                except (TypeError, ValueError):
                    lo = 1
                try:
                    hi = min(6, int(bcfg.get("ss_plus_max_star", 5)))
                except (TypeError, ValueError):
                    hi = max(lo, 5)
                allowed_stars = set(range(lo, hi + 1))
                if not allowed_stars:
                    return None
                m_star = re.search(r"([1-6])\s*星", txt)
                if m_star:
                    star = int(m_star.group(1))
                    if star not in allowed_stars:
                        return None
                    return "clan_bounty_ss_plus", f"家族SS+({star}星)悬赏"
                # 星级读不到 fail-closed：不得绕过星级白名单加入。
                return None
            if grade == "SS" and "SS" in allowed_grades:  # SS 与 SS+ 严格分离
                return "clan_bounty_ss", "家族SS悬赏"
            if grade == "S" and "S" in allowed_grades:
                return "clan_bounty_s", "家族S悬赏"
            if grade == "A" and "A" in allowed_grades:
                return "clan_bounty_a", "家族A悬赏"
            return None

    # 2. Opportunistic Clan BOSS / Mentor BOSS / Weekend Ghost Hunt / enabled seasonal events
    rcfg = cfg.get("region", {})
    return match_region_card(card_text, rcfg)


def parse_boss_level(text: str) -> Optional[int]:
    """Extract boss level integer (e.g. 'Lv.110', '120级', '首领100') from a recruitment card string."""
    s = text or ""
    # Priority 1: explicit Lv.NNN or NNN级
    m = re.search(r"(?:Lv\.?|LV\.?|lv\.?|等级[:：\s]*)\s*(\d{2,3})", s)
    if m:
        return int(m.group(1))
    m2 = re.search(r"(\d{2,3})\s*级", s)
    if m2:
        return int(m2.group(1))
    # Priority 2: number right next to 首领/BOSS (e.g. '首领110', 'BOSS 95')
    m3 = re.search(r"(?:首领|BOSS|Boss|boss)[^\d]{0,6}(\d{2,3})(?!\s*/\s*\d)", s)
    if m3:
        return int(m3.group(1))
    return None


# Seasonal rotating activity keywords & Ninja Rank hierarchy for rich card filtering
SEASONAL_ACTIVITY_ALIASES: Dict[str, Tuple[str, ...]] = {
    "镜界百器": ("镜界百器", "镜界", "明镜"),
    "异鬼活动": ("异鬼活动", "特殊异鬼", "异鬼"),
    "拟态特训": ("拟态特训", "拟态"),
    "天权演武": ("天权演武", "天权"),
    "幽狱永镇": ("幽狱永镇", "幽狱"),
    "海音长鸣": ("海音长鸣", "落铃谷", "幻音塔", "海音"),
}

NINJA_RANK_ORDER: Dict[str, int] = {
    "下忍": 1,
    "中忍": 2,
    "上忍": 3,
    "狂忍": 4,
    "超忍": 5,
    "影忍": 6,
    "极忍": 7,
    "绝忍": 8,
}


def _rank_limit_to_min_tier(rank_limit: str) -> int:
    s = str(rank_limit or "")
    for name, tier in NINJA_RANK_ORDER.items():
        if name in s:
            return tier
    return 0


def _card_passes_rank_limit(txt: str, rank_limit: str) -> bool:
    """If card advertises a ninja rank requirement or host rank, reject rooms below user's min rank tier."""
    min_tier = _rank_limit_to_min_tier(rank_limit)
    if min_tier <= 0:
        return True
    found_tiers = [tier for name, tier in NINJA_RANK_ORDER.items() if name in txt]
    if not found_tiers:
        return True
    return max(found_tiers) >= min_tier


def parse_solo_mode_target(policy) -> int:
    """明镜单人模式下拉 -> 目标局数：完成1局每日任务=1，打5/10/30/50局=N。"""
    m = re.search(r"(\d+)\s*局", str(policy or ""))
    return max(1, min(50, int(m.group(1)))) if m else 1


def _match_rich_seasonal_event(txt: str, rcfg: Dict, allow_fallback: bool = False) -> Optional[Tuple[str, str]]:
    """Match any enabled rotating seasonal activity card using its full per-activity config (difficulties,
    skip_exhausted 枯竭, rank_limit 忍阶限制, BOSS level range, special_boss, fallback_policy).
    """
    s_cfgs = rcfg.get("seasonal_configs") or {}
    s_flags = rcfg.get("seasonal_events") or {}

    for ev_name, aliases in SEASONAL_ACTIVITY_ALIASES.items():
        ecfg = s_cfgs.get(ev_name) if isinstance(s_cfgs.get(ev_name), dict) else {}
        enabled = bool(ecfg.get("enabled", False)) or bool(s_flags.get(ev_name, False))
        if not enabled:
            continue
        if not any(a in txt for a in aliases):
            continue

        # 0. 镜界百器明镜单人模式（鹦鹉细项，当前开放活动）：单人卡单独分类，
        #    按 solo_mode_policy 目标局数封顶（run 循环计数）；入口/重置关卡
        #    方式未实机核验，卡片路径与多人招募卡一致，待开放时盯守。
        if ev_name == "镜界百器" and bool(ecfg.get("solo_mode_enabled", False)) \
                and "单人" in txt:
            return "event:镜界百器单人", "明镜单人模式"

        # 1. 不打枯竭 filter (镜界百器 / 天权演武 / 海音长鸣)
        if bool(ecfg.get("skip_exhausted", False)) and "枯竭" in txt:
            return None

        # 2. 异鬼活动: BOSS等级范围 + 特殊BOSS
        if ev_name == "异鬼活动":
            lv = parse_boss_level(txt)
            min_lv = int(ecfg.get("min_level", 20))
            max_lv = int(ecfg.get("max_level", 135))
            if min_lv > max_lv:
                min_lv, max_lv = max_lv, min_lv
            if lv is not None and not (min_lv <= lv <= max_lv):
                return None
            if "特殊" in txt and not bool(ecfg.get("special_boss", True)):
                return None
            tag = f"异鬼活动(特殊Lv.{lv})" if ("特殊" in txt and lv) else (f"异鬼活动(Lv.{lv})" if lv else "异鬼活动")
            return f"event:{ev_name}", tag

        # 3. Single-difficulty events (拟态特训: 入门/标准/精英; 幽狱永镇: 简单/标准/困难)
        if ev_name in ("拟态特训", "幽狱永镇"):
            pool = ("入门", "标准", "精英") if ev_name == "拟态特训" else ("简单", "标准", "困难")
            wanted = str(ecfg.get("difficulty", pool[-1]))
            card_diff = next((d for d in pool if d in txt), None)
            if card_diff is not None and card_diff != wanted:
                return None
            if ev_name == "幽狱永镇" and not _card_passes_rank_limit(txt, str(ecfg.get("rank_limit", ""))):
                return None
            return f"event:{ev_name}", f"{ev_name}({card_diff or wanted})"

        # 4. Multi-difficulty events (镜界百器 / 天权演武 / 海音长鸣: 简单/普通/困难/噩梦/炼狱)
        all_diffs = ("简单", "普通", "困难", "噩梦", "炼狱")
        allowed = [str(d) for d in (ecfg.get("difficulties") or []) if str(d) in all_diffs]
        if allow_fallback:
            fb = str(ecfg.get("fallback_policy", ""))
            if "简单普通困难" in fb:
                for d in ("简单", "普通", "困难"):
                    if d not in allowed:
                        allowed.append(d)
            elif "简单普通" in fb:
                for d in ("简单", "普通"):
                    if d not in allowed:
                        allowed.append(d)
        card_diff = next((d for d in all_diffs if d in txt), None)
        if allowed and card_diff is not None and card_diff not in allowed:
            return None
        if card_diff == "炼狱" and not _card_passes_rank_limit(txt, str(ecfg.get("rank_limit", ""))):
            return None
        return f"event:{ev_name}", f"{ev_name}({card_diff})" if card_diff else ev_name

    # Fallback for remaining lightweight events (逆袭悬赏 / 藏宝图 / 深渊军团)
    if isinstance(s_flags, dict):
        for ev_name, enabled in s_flags.items():
            if not enabled or ev_name in SEASONAL_ACTIVITY_ALIASES:
                continue
            key = str(ev_name).strip()
            stem = key.replace("活动", "")
            if key in txt or (len(stem) >= 2 and stem in txt):
                return f"event:{key}", key
    return None


def match_region_card(card_text: str, rcfg: Dict, allow_fallback: bool = False) -> Optional[Tuple[str, str]]:
    """Determine if a Region/Clan chat card matches enabled hangup targets.

    Returns `(category_key, display_label)` or `None` if rejected / unmatched.
    """
    txt = re.sub(r"\s+", "", card_text or "")
    if len(txt) < 4:
        return None

    # 1. Hard safety & dead-card rejections (NEVER tap expired/full cards, clan invites, or 3V3!)
    if is_team_full_or_expired(txt) or any(bad in txt for bad in CARD_REJECT_KEYWORDS):
        return None

    # Must look like a real recruitment card (has at least one recruitment/boss cue)
    has_card_cue = any(cue in txt for cue in CARD_ACTION_CUES) or any(
        k in txt
        for k in (
            "家族首领",
            "家族BOSS",
            "师徒首领",
            "师徒BOSS",
            "讨伐鬼族",
            "地区首领",
            "镜界",
            "异鬼",
            "拟态",
            "天权",
            "幽狱",
            "海音",
            "落铃谷",
        )
    )
    if not has_card_cue:
        return None

    # 2. 家族BOSS
    if bool(rcfg.get("clan_boss", True)):
        if any(k in txt for k in ("家族首领", "家族BOSS", "家族Boss", "家族boss", "家族副本")):
            return "clan_boss", "家族BOSS"

    # 3. 师徒BOSS
    if bool(rcfg.get("mentor_boss", True)):
        if "师徒" in txt and any(k in txt for k in ("首领", "BOSS", "Boss", "boss", "副本", "挑战", "修行", "加入", "协助")):
            return "mentor_boss", "师徒BOSS"

    # 4. 讨伐鬼族 (周末活动)
    if bool(rcfg.get("weekend_ghost_hunt", True)):
        if any(k in txt for k in ("讨伐鬼族", "鬼族讨伐", "鬼族入侵", "鬼族首领")):
            return "weekend_ghost_hunt", "讨伐鬼族"

    # 5. Seasonal rotating events (rich per-activity filters + lightweight fallback!)
    ev_hit = _match_rich_seasonal_event(txt, rcfg, allow_fallback=allow_fallback)
    if ev_hit is not None:
        return ev_hit

    # 6. 首领BOSS (with configurable level filter, default 90 ~ 130)
    if bool(rcfg.get("story_boss", True)):
        is_boss_card = any(
            k in txt for k in ("地区首领", "首领讨伐", "精英首领", "首领BOSS", "首领Boss", "首领挑战", "故事首领")
        ) or ("首领" in txt and any(c in txt for c in ("点击加入", "立即加入", "加入队伍", "协助", "助战", "Lv", "级", "人数")))
        if is_boss_card:
            lv = parse_boss_level(txt)
            min_lv = int(rcfg.get("story_boss_min_level", 90))
            max_lv = int(rcfg.get("story_boss_max_level", 130))
            if min_lv > max_lv:
                min_lv, max_lv = max_lv, min_lv
            if lv is not None:
                if min_lv <= lv <= max_lv:
                    return "story_boss", f"首领BOSS(Lv.{lv})"
                return None
            # If card says 地区首领/首领讨伐 without explicit Lv number, accept only if min_lv <= 90
            if min_lv <= 90 and any(k in txt for k in ("地区首领", "首领讨伐", "精英首领")):
                return "story_boss", "首领BOSS"

    return None


class RegionHangupTask(BaseTask):
    """Province-agnostic Region Chat BOSS & Activity recruitment monitor + optional auto-shout."""

    task_id = "region_hangup"
    display_name = "地区频道首领/活动玩法挂机"
    hub_key = "chat"
    idempotent = False  # joins fights / shouts; never replay whole task after an error
    _region_filter_confirmed = False
    _region_name = ""

    # Calibrated 1280x720 coordinates verified on exp_chat_1_open.png, exp_chat_2_region.png, exp_chat_f1/f2/f3
    TAB_PRIVATE = (92, 38)
    TAB_CLAN = (275, 38)
    TAB_ARENA = (458, 38)
    TAB_REGION = (641, 38)  # 4th top tab: ALWAYS the player's current Region/Province (福建省/广东省/etc.)!

    BTN_FILTER_ICON = (760, 218)  # Yellow funnel icon when collapsed
    BTN_FILTER_COLLAPSE = (925, 215)  # '<' arrow inside expanded 筛选 header
    RADIO_3V3 = (766, 267)  # 3V3 checkbox circle center
    RADIO_ACTIVITY = (766, 330)  # 活动玩法 checkbox circle center

    INPUT_CHAT_BOX = (195, 682)  # <最多输入50个字符>
    IME_BAR_CONFIRM = (1175, 655)
    BTN_CHAT_SEND = (635, 682)  # Yellow 发送 button
    CLOSE_CHAT_EMPTY_SKY = (1100, 460)  # Safe sky OUTSIDE chat drawer (775 was inside chat cards!)

    def is_enabled(self) -> bool:
        rcfg = self.cfg.get("region", {})
        if not bool(rcfg.get("enabled", True)):
            return False
        has_target = any(
            bool(rcfg.get(k, False))
            for k in ("clan_boss", "mentor_boss", "story_boss", "weekend_ghost_hunt", "auto_shout_enabled")
        )
        seasonal = rcfg.get("seasonal_events") or {}
        if isinstance(seasonal, dict) and any(bool(v) for v in seasonal.values()):
            has_target = True
        s_cfgs = rcfg.get("seasonal_configs") or {}
        if isinstance(s_cfgs, dict) and any(isinstance(v, dict) and bool(v.get("enabled", False)) for v in s_cfgs.values()):
            has_target = True
        return has_target

    @staticmethod
    def _is_radio_checked(img: np.ndarray, cx: int, cy: int) -> bool:
        """Detect filled dark-brown dot (◉) vs hollow cream circle (○) inside the 筛选 radio button (<1ms)."""
        patch = img[max(0, cy - 5) : min(720, cy + 6), max(0, cx - 5) : min(1280, cx + 6)]
        if patch.size == 0:
            return False
        # Unchecked center is bright cream (~225-245); checked brown dot is dark (~75-115)
        return float(np.mean(patch)) < 165.0

    def _is_filter_panel_expanded(self, img: np.ndarray) -> bool:
        txt = self.nav.vision.read_text_concat(img, roi=(735, 195, 955, 365))
        return ("活动" in txt and "玩法" in txt) or ("3V3" in txt.upper() and "筛选" in txt)

    def _locate_filter_radios(self, img: np.ndarray) -> Tuple[Optional[Tuple[int, int]], Optional[Tuple[int, int]]]:
        """Dynamically locate the 3V3 and 活动玩法 radio circle centers inside the expanded 筛选 panel
        by OCRing the row labels (prevents version-added filter rows from leaving 3V3 ON!).
        """
        panel_roi = (735, 195, 975, 430)
        b_3v3 = self.nav.vision.find_text(img, ["3V3", "3v3"], roi=panel_roi)
        b_act = self.nav.vision.find_text(img, ["活动玩法", "活动"], roi=panel_roi)
        r_3v3 = (max(748, b_3v3.x1 - 24), b_3v3.cy) if b_3v3 is not None else None
        r_act = (max(748, b_act.x1 - 24), b_act.cy) if b_act is not None else None
        return r_3v3, r_act

    def _ensure_region_filter_activity_only(self) -> bool:
        """Ensure Region Chat filter has 3V3=OFF (protects 3V3 credit!) and 活动玩法=ON.

        Returns True only when that state is verified on screen; callers must
        not join recruitment cards while it is unconfirmed.
        """
        img = self.nav.capture(check_drift=False)
        if not self._is_filter_panel_expanded(img):
            # Tap yellow funnel icon to expand 筛选 panel
            self.nav.tap(*self.BTN_FILTER_ICON, wait=0.75, jitter=5)
            img = self.nav.capture(check_drift=False)
            if not self._is_filter_panel_expanded(img):
                logger.warning("[地区挂机] 未检测到右侧筛选面板展开，筛选未确认，不加入招募卡片。")
                return False

        r_3v3, r_act = self._locate_filter_radios(img)
        if r_3v3 is None or r_act is None:
            logger.warning("[地区挂机] 筛选面板未同时定位到「3V3」与「活动玩法」项(3v3=%s, act=%s)，安全中止防误勾3V3！", r_3v3, r_act)
            return False

        v3_on = self._is_radio_checked(img, *r_3v3)
        act_on = self._is_radio_checked(img, *r_act)
        logger.info("[地区挂机] 筛选面板状态: 3V3=%s %s, 活动玩法=%s %s", v3_on, r_3v3, act_on, r_act)

        if v3_on:
            logger.info("[地区挂机] 自动取消勾选「3V3」筛选（严格保护3V3信誉分）...")
            self.nav.tap(*r_3v3, wait=0.7, jitter=4)
            img = self.nav.capture(check_drift=False)
            act_on = self._is_radio_checked(img, *r_act)

        if not act_on:
            logger.info("[地区挂机] 自动开启勾选「活动玩法」筛选...")
            self.nav.tap(*r_act, wait=0.7, jitter=4)
            img = self.nav.capture(check_drift=False)

        confirmed = (
            self._is_filter_panel_expanded(img)
            and not self._is_radio_checked(img, *r_3v3)
            and self._is_radio_checked(img, *r_act)
        )
        if not confirmed:
            logger.warning("[地区挂机] 筛选状态未能确认（需3V3关/活动玩法开），不加入招募卡片。")
            return False

        # Collapse filter panel cleanly so screen stays tidy
        self.nav.human_pause(0.3, 0.55)
        self.nav.tap(*self.BTN_FILTER_COLLAPSE, wait=0.55, jitter=4)
        return True

    def _locate_region_tab_xy(self, img: np.ndarray) -> Tuple[int, int]:
        """Locate the 4th Chat top tab (province/region name, e.g. 福建省/广东省/地区) dynamically via top-bar OCR."""
        boxes = self.nav.vision.ocr(img, roi=(500, 6, 745, 72))
        for b in boxes:
            bt = re.sub(r"\s+", "", b.text or "")
            if bt and not any(k in bt for k in ("私聊", "家族", "竞技场", "好友", "世界", "综合")):
                return (b.cx, b.cy)
        return self.TAB_REGION

    def _open_region_chat(self) -> Tuple[bool, str]:
        """Open (or seamlessly reuse!) 聊天 -> 4th tab (Region, province-agnostic) and return `(ok, region_name)`."""
        if not self.nav.enter_or_reuse_hub("chat", wait=1.25, expected_pages={"chat"}):
            return False, ""
        self.nav.human_pause(0.35, 0.65)
        # 点页签前先确认当前确在 chat 页（被切页后不按坐标盲点）。
        pre_chat = self.nav.capture(check_drift=False)
        if self.nav.detect_page(pre_chat) != "chat":
            return False, ""

        # OCR-locate the 4th Region tab in the top bar before tapping, then verify.
        self._region_filter_confirmed = False
        reg_xy = self._locate_region_tab_xy(pre_chat)
        self.nav.tap(reg_xy[0], reg_xy[1], wait=1.1, jitter=8)
        self.nav.human_pause(0.3, 0.55)
        img = self.nav.capture(check_drift=False)
        if self.nav.detect_page(img) != "chat":
            return False, ""
        region_name = (self.nav.vision.read_text_concat(img, roi=(555, 16, 725, 58)) or "").strip()
        self._region_name = region_name
        for _flt_try in range(3):
            if self._ensure_region_filter_activity_only():
                self._region_filter_confirmed = True
                break
            if _flt_try < 2:
                self.nav.sleep(0.6)
        return True, region_name or "地区频道"

    # 地区页签特征词：省/市/自治区/特别行政区/地区（私聊/家族/竞技场等不算）
    _REGION_LABEL_CUES = ("省", "市", "自治区", "特别行政区", "地区")

    def _confirm_region_channel(self, region_name: str = "") -> bool:
        """确认当前为地区频道：点页签前先确认 chat 页，点后页签名须含
        地区特征词或与已知 region_name 比对一致；否则不喊话/不盲加入。"""
        pre_c = self.nav.capture(check_drift=False)
        if self.nav.detect_page(pre_c) != "chat":
            return False
        reg_xy = self._locate_region_tab_xy(pre_c)
        self.nav.tap(reg_xy[0], reg_xy[1], wait=0.9, jitter=8)
        img = self.nav.capture(check_drift=False)
        if self.nav.detect_page(img) != "chat":
            return False
        label = re.sub(r"\s+", "", self.nav.vision.read_text_concat(img, roi=(555, 16, 725, 58)) or "")
        if not label or any(k in label for k in ("私聊", "家族", "竞技场", "好友", "世界", "综合")):
            return False
        known = re.sub(r"\s+", "", region_name or self._region_name or "")
        if known and known != "地区频道" and (known in label or label in known):
            return True
        return any(cue in label for cue in self._REGION_LABEL_CUES)

    @staticmethod
    def extract_chat_cards(img: np.ndarray, vision) -> List[ChatCard]:
        """Group OCR boxes inside the chat message pane (x=95..725, y=85..645) into logical cards.

        Uses pixel-exact non-cream card segmentation first so tall cards like S/SS+ 悬赏令
        (with a 92px portrait gap between title and '队伍人数') are NEVER split in half!
        """
        boxes = vision.ocr(img, roi=(95, 85, 725, 645))
        if not boxes:
            return []
        boxes_sorted = sorted(boxes, key=lambda b: (b.y1, b.x1))

        card_bands = segment_chat_cards(img)
        band_groups: List[Tuple[int, int, List]] = [(by1, by2, []) for by1, by2 in card_bands]
        leftovers: List = []

        for b in boxes_sorted:
            placed = False
            for by1, by2, grp in band_groups:
                if (by1 - 6) <= b.cy <= (by2 + 6):
                    grp.append(b)
                    placed = True
                    break
            if not placed:
                leftovers.append(b)

        # Attach sender/timestamp header lines sitting directly above a visual card (e.g. '素郁 [族员] 17:16')
        truly_outside: List = []
        for b in leftovers:
            attached = False
            for by1, by2, grp in band_groups:
                if (by1 - 38) <= b.cy < (by1 - 6):
                    grp.append(b)
                    attached = True
                    break
            if not attached:
                truly_outside.append(b)

        # Fallback vertical-gap grouping for any OCR boxes outside visual card bands (e.g. white text bubbles)
        fallback_groups: List[List] = []
        for b in truly_outside:
            if not fallback_groups:
                fallback_groups.append([b])
                continue
            prev_max_y = max(item.y2 for item in fallback_groups[-1])
            if b.y1 - prev_max_y <= 52:
                fallback_groups[-1].append(b)
            else:
                fallback_groups.append([b])

        merged_items: List[Tuple[int, int, List]] = []
        for by1, by2, grp in band_groups:
            if grp:
                merged_items.append((by1, by2, grp))
        for grp in fallback_groups:
            merged_items.append((min(i.y1 for i in grp), max(i.y2 for i in grp), grp))
        merged_items.sort(key=lambda item: item[0])

        cards: List[ChatCard] = []
        for y1, y2, grp in merged_items:
            text = " ".join(item.text.strip() for item in grp if item.text.strip())
            if not text:
                continue

            # Prefer explicit join button box inside this card (avoiding left avatar x < 110!)
            tap_x = 380
            tap_y = max(112, min(618, (y1 + y2) // 2))
            for item in grp:
                if item.cx >= 120 and any(w in item.text for w in JOIN_BUTTON_WORDS):
                    tap_x, tap_y = item.cx, max(112, min(618, item.cy))
                    break
            else:
                # Otherwise tap safely inside the horizontal center of the card body (x=220..540)
                body_boxes = [item for item in grp if item.cx >= 130]
                if body_boxes:
                    tap_x = max(180, min(540, int(sum(it.cx for it in body_boxes) / len(body_boxes))))
                    tap_y = max(112, min(618, (y1 + y2) // 2))

            sig = re.sub(r"\d{2}[:：]\d{2}", "", text)[:36]
            cards.append(ChatCard(y1=y1, y2=y2, text=text, tap_x=tap_x, tap_y=tap_y, signature=sig))

        # Newest cards sit at the bottom of the chat list -> check bottom-up!
        cards.reverse()
        return cards

    def _extract_chat_cards(self, img: np.ndarray) -> List[ChatCard]:
        return self.extract_chat_cards(img, self.nav.vision)

    _SHOUT_BLOCK_WORDS = ("发送失败", "内容违规", "敏感词", "发送过于频繁", "过于频繁",
                          "请稍后再试", "稍后再发送", "禁言", "已被拦截", "消息未发送", "发送间隔")

    def _maybe_send_shout(self, text: str, region_name: str = "") -> bool:
        """Send an optional region shout naturally using Unicode input.

        Only after re-confirming the region channel; unconfirmed = no shout.
        发送后核验：无拦截 toast，且（频道出现该条新消息 或 输入框已清空）；
        输入框仍留有原文/出现拦截文案 = 失败，不虚报成功。
        """
        msg = (text or "").strip()[:50]
        if not msg:
            return False
        if not self._confirm_region_channel(region_name):
            logger.warning("[地区挂机] 无法确认当前为地区频道，跳过本次自动喊话。")
            return False
        snippet = re.sub(r"\s+", "", msg)[:12]
        before_txt = re.sub(r"\s+", "", self.nav.vision.read_text_concat(
            self.nav.capture(check_drift=False), roi=(95, 85, 725, 645)) or "")
        before_count = before_txt.count(snippet) if snippet else 0
        logger.info("[地区挂机] 发送地区自动喊话: %s", msg)
        self.nav.tap(*self.INPUT_CHAT_BOX, wait=0.8, jitter=8)
        self.nav.adb.clear_focused_text(50)
        self.nav.human_pause(0.25, 0.45)
        if not self.nav.adb.input_unicode_text(msg):
            self.nav.tap(*self.IME_BAR_CONFIRM, wait=0.5)
            return False
        self.nav.human_pause(0.5, 0.85)
        self.nav.tap(*self.IME_BAR_CONFIRM, wait=0.55, jitter=8)
        self.nav.human_pause(0.4, 0.75)
        self.nav.tap(*self.BTN_CHAT_SEND, wait=0.9, jitter=6)
        self.nav.human_pause(0.5, 0.8)
        after = self.nav.capture(check_drift=False)
        after_all = re.sub(r"\s+", "", self.nav.vision.read_text_concat(
            after, roi=(60, 60, 980, 718)) or "")
        blocked = next((w for w in self._SHOUT_BLOCK_WORDS if w in after_all), "")
        if blocked:
            logger.warning("[地区挂机] 喊话被拦截/未发送（%s），记失败。", blocked)
            return False
        pane_txt = re.sub(r"\s+", "", self.nav.vision.read_text_concat(
            after, roi=(95, 85, 725, 645)) or "")
        appeared = bool(snippet) and pane_txt.count(snippet) > before_count
        input_txt = re.sub(r"\s+", "", self.nav.vision.read_text_concat(
            after, roi=(90, 650, 560, 715)) or "")
        input_cleared = (snippet not in input_txt) if snippet else True
        if appeared or input_cleared:
            logger.info("[地区挂机] 喊话已核验发送（频道出现=%s，输入框清空=%s）。",
                        appeared, input_cleared)
            return True
        logger.warning("[地区挂机] 喊话发送后输入框仍留原文且频道未出现，记失败。")
        return False

    @staticmethod
    def _find_green_ready_button(img: np.ndarray) -> Optional[Tuple[int, int]]:
        """Fast HSV detector for the bright green 准备 button in bottom-right (x=920..1265, y=560..705)."""
        x1, y1, x2, y2 = 920, 560, 1265, 705
        roi = img[y1:y2, x1:x2]
        if roi.size == 0:
            return None
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = (hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 88) & (hsv[:, :, 1] >= 110) & (hsv[:, :, 2] >= 120)
        if int(mask.sum()) < 1600:
            return None
        ys, xs = np.where(mask)
        return x1 + int(xs.mean()), y1 + int(ys.mean())

    def _ready_and_fight_room(self, label: str, rcfg: Dict) -> Tuple[str, str]:
        """Handle joining a BOSS/Bounty/Activity team room: rapid Ready (never cancel!), wait for start, auto-combat.

        Returns `(outcome, note)` where outcome ∈ {'completed', 'full_or_closed', 'cap_reached', 'timeout'}.
        """
        self.nav.clear_expected_pages()
        wait_timeout = max(25, int(rcfg.get("room_wait_timeout_sec", 90)))
        combat_mode = str(rcfg.get("combat_mode", "auto"))
        relay_slot = int(rcfg.get("relay_slot", 1))
        s_cfgs = rcfg.get("seasonal_configs") or {}
        if "海音长鸣" in label or "落铃谷" in label or "幻音塔" in label:
            haiyin_cfg = s_cfgs.get("海音长鸣") or {}
            relay_slot = int(haiyin_cfg.get("relay_slot", relay_slot))
        save_settle = bool(self.cfg.get("assembly", {}).get("bounty", {}).get("save_settlement_screenshots", False))
        for ev_k in ("异鬼活动", "海音长鸣"):
            if ev_k[:2] in label and bool((s_cfgs.get(ev_k) or {}).get("reward_screenshot", False)):
                save_settle = True
        combat = CombatAdapter(self.nav)

        # Quick check right after clicking the recruitment card (toast or room screen)
        self.nav.sleep(1.0)
        img = self.nav.adb.screencap_fast()
        full_txt = self.nav.vision.read_text_concat(img, roi=(220, 160, 1060, 520))

        if any(
            k in full_txt
            for k in (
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
                "挑战次数不足",
                "能量不足",
                "音符不足",
                "体力不足",
            )
        ):
            return "cap_reached", f"{label} 今日/本期次数已满"
        if any(k in full_txt for k in ("队伍已满", "房间已满", "房间不存在", "队伍已解散", "已开始", "已过期", "超时失效", "忍阶不足")):
            return "full_or_closed", "房间已满或已失效"
        if self.nav.detect_page(img) == "chat":
            # Still sitting on chat -> card was already dead or unclickable
            return "full_or_closed", "卡片未进入房间"

        # Wait inside room -> click Ready -> wait for combat start
        logger.info("[组队房间] 已进入「%s」组队房间，迅速准备并等待开战...", label)
        room_start = time.time()
        pressed_ready = False

        while time.time() - room_start < wait_timeout:
            self.nav.check_control()
            cur = self.nav.adb.screencap_fast()
            page = self.nav.detect_page(cur)
            txt = read_zones_safe(self.nav.vision, cur, ((20, 10, 560, 145), (20, 520, 1265, 718)))

            if page == "home" or page == "chat":
                return "full_or_closed", "队伍已解散或返回主界面"
            if page in ("combat_settle", "combat_result"):
                if save_settle or "悬赏" not in label:
                    self.nav.save_shot(cur, f"chat_{label[:6]}_settle")
                self.nav.return_home()
                return "completed", f"完成 {label}"

            # Check if battle has actually started (UI overlays gone + combat indicators / boss HP / pause icon)
            if self._looks_like_in_combat(cur, txt):
                logger.info("[组队房间] 「%s」已进入战斗，启动自动战斗适配器(%s)...", label, combat_mode)
                settled = combat.run_until_settled(
                    mode=combat_mode,
                    max_seconds=210,
                    allow_free_relay=(relay_slot > 0),
                    relay_slot=max(1, relay_slot),
                    label=label,
                    save_settlement=save_settle,
                )
                self.nav.return_home()
                if settled:
                    return "completed", f"完成 {label} 战斗与结算"
                return "unsettled", f"{label} 战斗未正常结算"

            # Press green 准备 button cleanly (NEVER click 取消准备 / 已准备 / 取消!),
            # and confirm button flipped to '取消准备'/'已准备' before locking pressed_ready=True!
            if not pressed_ready:
                btn_roi = (920, 560, 1265, 705)
                btn_txt = self.nav.vision.read_text_concat(cur, roi=btn_roi)
                if "取消" in btn_txt or "已准备" in btn_txt:
                    pressed_ready = True
                    logger.info("[组队房间] 已核验右下角按钮为「%s」(已准备就绪)！", btn_txt[:10])
                elif (time.time() - locals().get("last_ready_tap_ts", 0.0)) >= 2.5:
                    ready_box = self.nav.vision.find_text(cur, ["准备", "出战", "开始挑战"], roi=btn_roi)
                    if ready_box and "取消" not in ready_box.text and "已准备" not in ready_box.text:
                        self.nav.tap(ready_box.cx, ready_box.cy, wait=0.8, jitter=6, humanize=False)
                        last_ready_tap_ts = time.time()
                        chk_r = self.nav.capture(check_drift=False)
                        chk_bt = self.nav.vision.read_text_concat(chk_r, roi=btn_roi)
                        if "取消" in chk_bt or "已准备" in chk_bt:
                            pressed_ready = True
                        logger.info("[组队房间] 已点击「%s」(核验已准备=%s)！", ready_box.text, pressed_ready)
                        continue
                    green_pt = self._find_green_ready_button(cur)
                    if green_pt is not None:
                        self.nav.tap(green_pt[0], green_pt[1], wait=0.8, jitter=6, humanize=False)
                        last_ready_tap_ts = time.time()
                        chk_r = self.nav.capture(check_drift=False)
                        chk_bt = self.nav.vision.read_text_concat(chk_r, roi=btn_roi)
                        if "取消" in chk_bt or "已准备" in chk_bt:
                            pressed_ready = True
                        logger.info("[组队房间] 已点击绿色准备按钮 %s (核验已准备=%s)！", green_pt, pressed_ready)
                        continue
            self.nav.sleep(0.8)

        logger.warning("[组队房间] 房间等待超过 %ds 未开战，自动退出防卡死。", wait_timeout)
        self.nav.return_home()
        return "timeout", "房主长时间未开战已自动退房"

    def _looks_like_in_combat(self, img: np.ndarray, full_txt: str) -> bool:
        """Detect transition from lobby/room into active combat stage."""
        if any(k in full_txt for k in ("准备", "取消准备", "退出队伍", "离开队伍", "开始战斗", "发送", "私聊", "50个字符")):
            return False
        # Combat has pause icon top-left and/or dark HUD without lobby/home buttons
        if getattr(self.combat, "_looks_like_active_combat_hud", lambda _i: False)(img):
            return True
        if self.nav.vision.has_text(img, ["BOSS", "接力", "忍术", "得分", "距离", "伤害"], roi=(0, 0, 1280, 160)):
            return True
        page = self.nav.detect_page(img)
        if page in ("combat_relay", "combat_pause"):
            return True
        return False

    @staticmethod
    def _collect_enabled_categories(rcfg: Dict) -> Set[str]:
        """Collect all enabled target category keys so each BOSS/event tracks its own cap independently!"""
        cats: Set[str] = set()
        for k in ("clan_boss", "mentor_boss", "story_boss", "weekend_ghost_hunt"):
            if bool(rcfg.get(k, False)):
                cats.add(k)
        s_flags = rcfg.get("seasonal_events") or {}
        s_cfgs = rcfg.get("seasonal_configs") or {}
        for ev_name in set(list(s_flags.keys()) + list(s_cfgs.keys())):
            ecfg = s_cfgs.get(ev_name) if isinstance(s_cfgs.get(ev_name), dict) else {}
            if bool(ecfg.get("enabled", False)) or bool(s_flags.get(ev_name, False)):
                cats.add(f"event:{ev_name}")
                if ev_name == "镜界百器" and bool(ecfg.get("solo_mode_enabled", False)):
                    cats.add("event:镜界百器单人")
        return cats

    def run(self) -> TaskResult:
        rcfg = self.cfg.get("region", {})
        # duration_minutes acts as idle timeout (resets after each real match!); 0 = unlimited until ALL categories cap!
        idle_timeout_min = max(0, min(180, int(rcfg.get("duration_minutes", 10))))
        # max_runs=0 (default): no artificial global cap — each BOSS/event runs until its OWN game limit!
        max_runs = max(0, int(rcfg.get("max_runs", 0)))
        watch_clan = bool(rcfg.get("watch_clan_chat", True)) and bool(rcfg.get("clan_boss", True))
        shout_enabled = bool(rcfg.get("auto_shout_enabled", False))
        shout_text = str(rcfg.get("auto_shout_text", "")).strip()
        try:
            shout_interval = max(30, min(3600, int(rcfg.get("auto_shout_interval_sec", 120))))
        except (TypeError, ValueError):
            shout_interval = 120  # 间隔兜底 120 秒（鹦鹉默认）

        enabled_cats = self._collect_enabled_categories(rcfg)
        if not enabled_cats and not (shout_enabled and shout_text):
            return TaskResult(self.display_name, "skipped", "未勾选任何地区BOSS或周期复刻活动目标，无需蹲守")

        ok_open, region_name = self._open_region_chat()
        if not ok_open:
            return TaskResult(self.display_name, "error", "无法打开主界面聊天窗口")

        if enabled_cats and not self._region_filter_confirmed:
            self.nav.clear_expected_pages()
            cur_end = self.nav.capture(check_drift=False)
            if self.nav.detect_page(cur_end) == "chat":
                self.nav.tap(*self.CLOSE_CHAT_EMPTY_SKY, wait=0.9, jitter=8, check_drift=False)
            self.nav.return_home()
            return TaskResult(
                self.display_name,
                "partial",
                f"地区频道({region_name})筛选状态未核验(需3V3关/活动玩法开)，已中止避免误入或空转",
            )

        exhausted_cats: Set[str] = set()
        timeout_desc = f"无车兜底 {idle_timeout_min} 分钟" if idle_timeout_min > 0 else "不限时直至全部打满"
        runs_desc = f"上限 {max_runs} 场" if max_runs > 0 else "按各类别自身上限自动停"
        logger.info(
            "[地区挂机] 已进入「%s」(已关3V3/留活动玩法)，启用目标 %d 类，策略：%s / %s...",
            region_name,
            len(enabled_cats),
            timeout_desc,
            runs_desc,
        )

        last_activity_ts = time.time()
        # 首条喊话等满一个间隔再发（不进频道就立即刷屏）。
        last_shout_ts = time.time()
        shout_ok = 0
        shout_fail = 0
        shout_only = bool(shout_enabled and shout_text and not enabled_cats)
        # shout-only 时长语义：总条数上限（时长/间隔），成功重置活动计时；
        # 不限时(0)也封顶 30 条防无限刷屏。有巡逻目标时喊话不重置巡逻计时。
        shout_cap = (max(1, (idle_timeout_min * 60) // shout_interval)
                     if idle_timeout_min > 0 else 30) if shout_only else 0
        last_clan_peek_ts = time.time()
        tried_cards: Dict[str, float] = {}  # signature -> expiry timestamp
        completed_runs: List[str] = []
        clan_envelopes_claimed = 0
        cap_notes: List[str] = []
        scans = 0

        def _should_continue() -> bool:
            if shout_only and shout_ok >= shout_cap:
                return False
            if enabled_cats and enabled_cats.issubset(exhausted_cats):
                return False
            if max_runs > 0 and len(completed_runs) >= max_runs:
                return False
            if idle_timeout_min > 0 and (time.time() - last_activity_ts) >= idle_timeout_min * 60.0:
                return False
            return True

        aborted_by_control = False
        try:
            while _should_continue():
                self.nav.check_control()
                scans += 1
                now = time.time()

                # Re-ensure chat drawer is open on Region tab
                cur = self.nav.capture(check_drift=False)
                if self.nav.detect_page(cur) != "chat":
                    ok_reopen, _ = self._open_region_chat()
                    if not ok_reopen:
                        break
                    cur = self.nav.capture(check_drift=False)
                self.nav.set_expected_pages({"chat"})

                # Optional periodic auto-shout in Region Chat
                if shout_enabled and shout_text and (now - last_shout_ts >= shout_interval):
                    sent = self._maybe_send_shout(shout_text, region_name)
                    if sent:
                        shout_ok += 1
                        if shout_only:
                            last_activity_ts = time.time()
                    else:
                        shout_fail += 1
                    last_shout_ts = time.time() if sent else time.time() - shout_interval + 30.0
                    cur = self.nav.capture(check_drift=False)

                # Allow fallback difficulties (e.g. 简单/普通) if half the idle timeout passed with no primary hits
                allow_fb = idle_timeout_min > 0 and (now - last_activity_ts) >= idle_timeout_min * 30.0

                # Scan current Region Chat cards (newest at bottom first);
                # 筛选未确认时不加入任何地区卡片（防误入3V3）；先尝试补确认一次，仍失败则跳出避免0卡空转！
                if enabled_cats and not self._region_filter_confirmed:
                    self._region_filter_confirmed = self._ensure_region_filter_activity_only()
                    if not self._region_filter_confirmed:
                        logger.warning("[地区挂机] 地区筛选仍未核验「仅活动」，中止防空转与误入3V3。")
                        break
                    cur = self.nav.capture(check_drift=False)
                cards = self._extract_chat_cards(cur) if self._region_filter_confirmed else []
                joined_any = False
                for card in cards:
                    if tried_cards.get(card.signature, 0.0) > now:
                        continue
                    match = match_region_card(card.text, rcfg, allow_fallback=allow_fb)
                    if not match:
                        continue
                    cat_key, label = match
                    if cat_key in exhausted_cats:
                        continue
                    logger.info("[地区挂机] 发现可加入招募卡片 [%s]: %s", label, card.text[:50])
                    tried_cards[card.signature] = now + 75.0
                    self.nav.tap(card.tap_x, card.tap_y, wait=0.4, jitter=6)

                    outcome, note = self._ready_and_fight_room(label, rcfg)
                    joined_any = True
                    if outcome == "completed":
                        completed_runs.append(label)
                        last_activity_ts = time.time()  # Reset idle timer after real participation!
                        logger.info("[地区挂机] ✓ 成功完成 %s (累计已打 %d 场)!", label, len(completed_runs))
                        if cat_key == "event:镜界百器单人":
                            _solo_cfg = ((rcfg.get("seasonal_configs") or {}).get("镜界百器") or {})
                            _solo_target = parse_solo_mode_target(_solo_cfg.get("solo_mode_policy"))
                            _solo_done = sum(1 for x in completed_runs if x == "明镜单人模式")
                            if _solo_done >= _solo_target:
                                exhausted_cats.add(cat_key)
                                cap_notes.append(f"明镜单人模式已完成{_solo_done}/{_solo_target}局，停止单人")
                                logger.info("[地区挂机] 明镜单人已达目标 %d 局，停止单人。", _solo_target)
                    elif outcome == "cap_reached":
                        exhausted_cats.add(cat_key)
                        cap_notes.append(note)
                        last_activity_ts = time.time()
                        rem_cnt = len(enabled_cats - exhausted_cats)
                        if rem_cnt == 0:
                            logger.info("[地区挂机] ✓ %s，全部已选目标均已打满上限，自动收工！", note)
                        else:
                            logger.info("[地区挂机] %s，已跳过该类，继续蹲守其余 %d 类未满目标...", note, rem_cnt)
                    else:
                        logger.info("[地区挂机] 加入尝试未成行: %s", note)
                    break

                if joined_any:
                    continue

                # Brief opportunistic peek into 家族 tab every ~25s (ZERO camping!):
                # grab any unclaimed 忍币/勾玉红包, and if an active not-full 家族悬赏/家族BOSS is visible, join it!
                if watch_clan and ("clan_boss" not in exhausted_cats) and (now - last_clan_peek_ts >= 25.0) and _should_continue():
                    last_clan_peek_ts = now
                    peek_pre = self.nav.capture(check_drift=False)
                    if self.nav.detect_page(peek_pre) != "chat":
                        continue
                    if not self.nav.tap_text("家族", roi=(160, 6, 440, 72), wait=1.0, img=peek_pre, check_drift=False):
                        self.nav.tap(*self.TAB_CLAN, wait=1.0, jitter=8)
                    clan_img = self.nav.capture(check_drift=False)
                    # 1) Opportunistic Clan red envelopes
                    for ex, ey, elabel in find_clan_red_envelopes(clan_img, self.nav.vision)[:2]:
                        ok_env, env_note = claim_clan_red_envelope(self.nav, ex, ey, elabel)
                        if ok_env:
                            clan_envelopes_claimed += 1
                            logger.info("[地区挂机] 顺手在家族频道%s！", env_note)
                        clan_img = self.nav.capture(check_drift=False)
                    # 2) Opportunistic not-full Clan S/SS+ bounty or Clan BOSS on current screen
                    for card in self._extract_chat_cards(clan_img):
                        if tried_cards.get(card.signature, 0.0) > time.time():
                            continue
                        if is_card_visually_expired_gray(clan_img, card.y1, card.y2):
                            continue
                        match = match_clan_opportunistic_card(card.text, self.cfg)
                        if match:
                            tried_cards[card.signature] = time.time() + 75.0
                            logger.info("[地区挂机] 顺手在家族频道发现未满[%s]: %s", match[1], card.text[:50])
                            self.nav.tap(card.tap_x, card.tap_y, wait=0.4, jitter=6)
                            outcome, note = self._ready_and_fight_room(match[1], rcfg)
                            if outcome == "completed":
                                completed_runs.append(match[1])
                                last_activity_ts = time.time()
                            elif outcome == "cap_reached":
                                cap_notes.append(note)
                                exhausted_cats.add(match[0])
                            break
                    back_c = self.nav.capture(check_drift=False)
                    if _should_continue() and self.nav.detect_page(back_c) == "chat":
                        reg_xy2 = self._locate_region_tab_xy(back_c)
                        self.nav.tap(reg_xy2[0], reg_xy2[1], wait=0.9, jitter=8)  # OCR定位地区页签再点

                # Natural polling cadence (~2.5s ~ 3.8s between scans)
                self.nav.human_pause(2.5, 3.8)
        except (StopRequested, KickedOfflineError):
            aborted_by_control = True
            raise
        finally:
            # Always close Chat drawer cleanly via safe blue sky & return Home (skip taps on Stop/Kick!)
            self.nav.clear_expected_pages()
            if not aborted_by_control:
                cur_end = self.nav.capture(check_drift=False)
                if self.nav.detect_page(cur_end) == "chat":
                    self.nav.tap(*self.CLOSE_CHAT_EMPTY_SKY, wait=0.9, jitter=8, check_drift=False)
                self.nav.return_home()

        details: List[str] = [f"地区频道: {region_name}（{'已屏蔽3V3，仅看活动玩法' if self._region_filter_confirmed else '筛选未确认，未加入地区卡片'}）"]
        if clan_envelopes_claimed:
            details.append(f"顺手领家族红包 {clan_envelopes_claimed} 个")
        if completed_runs:
            details.append(f"蹭车/参战完成 {len(completed_runs)} 场: {'、'.join(completed_runs)}")
        elif not shout_only:
            details.append(f"巡逻扫描 {scans} 次（当前时段未刷出可加入的首领/活动招募卡片）")
        if shout_enabled and shout_text:
            if shout_only:
                details.append(f"仅喊话模式：成功 {shout_ok} 条/失败 {shout_fail} 条（总条数上限 {shout_cap} 条，间隔 {shout_interval} 秒，首条等满间隔）")
            else:
                details.append(f"地区喊话成功 {shout_ok} 条/失败 {shout_fail} 条")
            if shout_ok == 0 and shout_fail == 0:
                details.append("未到首条喊话间隔，未发送")
        if cap_notes:
            details.extend(cap_notes)

        status = "ok"
        if enabled_cats and not self._region_filter_confirmed:
            status = "partial"
            details.append("地区筛选未核验确认，下次重试")
        if shout_enabled and shout_text and shout_ok == 0 and (shout_fail > 0 or shout_only):
            # 喊话全失败（或仅喊话模式一条未发）：partial 不写 checkpoint。
            status = "partial"
            details.append("地区喊话未核验成功任何一条，下次重试")
        return TaskResult(self.display_name, status, "；".join(details), details=details)
