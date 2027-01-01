"""拟态特训 (Mimic Training) full seasonal activity module.

Live-verified 2026-12-31 on LDPlayer (1280x720):
- Assembly Hall entry: 「拟态特训」 carousel card -> main screen with 「普通模式」 / 「挑战模式」,
  top-right 「任务」 (每日目标) & bottom-right 「特训点 (cur/3)」.
- Normal Mode (普通模式): 入门 / 标准 / 精英 -> live 5-player room list (组队中 x/5 + 「+」 join circles,
  刷新, 1 创建队伍) -> Stage 1 room (准备 -> 取消准备) -> Stage 2 3-boss preview (战斗将在XX秒后开始,
  准备 -> 已准备) -> 3-boss combat -> 胜利 / 失败，识别对应的确定按钮。
  Challenge failures do NOT deduct 特训点; strictly NEVER taps 「30 重新抽取」 or 「+」 jade purchase!
- Optional Daily Tasks (region.seasonal_configs.拟态特训.do_daily_tasks):
  1. 「成功挑战一次普通模式」 (satisfied by Normal Mode clear above)
  2. 「分享自己小屋的云游商人一次」 (忍者小屋 -> 云游商人 -> 分享 -> in-game icon -> 家族 -> pick 1st -> 分享)
  3. 「在云游商人处出售一个道具」 (忍者小屋 -> 云游商人 -> ONLY 「出售一个」 when 拥有 >= 1, NEVER 「全部出售」!)
  4. Return to 拟态特训 -> 「任务」 (每日目标) and claim all completed x500 β币 rewards with verified 「已领取」.
"""

from __future__ import annotations

import logging
import math
import re
import time
from typing import Dict, List, Optional, Tuple

import cv2

from nmd3.core.navigator import GameNavigator
from nmd3.tasks.assembly import find_and_tap_assembly_card
from nmd3.tasks.base import BaseTask, BossRoomHelper, CombatAdapter, TaskResult, read_zones_safe

logger = logging.getLogger("nmd3.tasks.mimic_training")


class MimicTrainingTask(BaseTask):
    task_id = "mimic_training"
    squad_key = "default_slot"
    display_name = "拟态特训(普通模式/云游商人每日任务)"
    hub_key = "assembly"
    idempotent = False
    expectations = (
        "仅打配置的普通模式难度(入门/标准/精英)，绝不碰30勾玉重抽或购买特训点",
        "每日出售任务未完成时在自家卖1个β核心并领奖，剩余核心按高价出售设置处理",
    )

    DIFFICULTIES = ("入门", "标准", "精英")
    DIFF_FALLBACK_XY = {
        "入门": (820, 243),
        "标准": (819, 377),
        "精英": (818, 513),
    }
    ROOM_ROW_YS = (240, 345, 450, 555)
    ROOM_JOIN_PLUS_X = 1205
    LOBBY_REFRESH_XY = (1179, 163)
    LOBBY_CREATE_XY = (1163, 655)
    TASK_ICON_XY = (1096, 60)
    NORMAL_MODE_XY = (833, 471)
    MERCHANT_ICON_XY = (1200, 560)
    MERCHANT_CLOSE_FALLBACK_XY = (1082, 120)
    CABIN_CHAT_XY = (48, 660)
    CABIN_MY_HOME_XY = (325, 660)  # Fixed icon center (OCR often merges '好友随机访问我的小屋' into one box!)
    MERCHANT_SHARE_INGAME_XY = (865, 567)  # Dark-blue in-game player/clan share icon (NOT QQ/WeChat/Douyin)
    MERCHANT_SHARE_FIRST_CARD_XY = (474, 302)
    EVENT_ENDED_KEYWORDS = ("活动已结束", "活动已经结束", "玩法已结束", "已结束领奖")
    PRICE_RECHECK = "已核验保留核心待复查价格"
    POINTS_ROI = (960, 580, 1265, 695)

    def _nt_cfg(self) -> dict:
        reg = (self.cfg.get("region", {}) or {}) if isinstance(self.cfg, dict) else {}
        s_cfgs = reg.get("seasonal_configs") or {}
        nt = s_cfgs.get("拟态特训")
        return nt if isinstance(nt, dict) else {}

    def is_enabled(self) -> bool:
        from nmd3.tasks.region_hangup import seasonal_event_enabled
        reg = (self.cfg.get("region", {}) or {}) if isinstance(self.cfg, dict) else {}
        return bool(seasonal_event_enabled(reg, "拟态特训"))

    def _checkpoint_can_skip(self, record: dict) -> bool:
        if not super()._checkpoint_can_skip(record):
            return False
        summary = str(record.get("summary", ""))
        if "活动已结束" in summary:
            return "任务奖励已核验无待领" in summary
        if "特训点已清零" not in summary:
            return False
        nt_cfg = self._nt_cfg()
        if bool(nt_cfg.get("do_daily_tasks", False)) and "每日目标已全领" not in summary:
            return False
        if bool(nt_cfg.get("auto_sell_highest", False)) and "核心已售空" not in summary:
            return False
        # 旧版已落盘的清零记录没有倒计时，下一次巡检重新核验。
        return "completed_at" not in record or self._checkpoint_timer_still_running(record, margin_seconds=0)

    @staticmethod
    def parse_recovery_seconds(text: str) -> Optional[int]:
        # 只读特训点旁的倒计时，不把活动结束时间或环境刷新时间当成能量。
        match = re.search(
            r"恢复1点能量还需[:：]?(?:(\d{1,2})小时)?(?:(\d{1,2})分(?:钟)?)?(?:(\d{1,2})秒)?",
            re.sub(r"\s+", "", text or ""),
        )
        if not match or not any(match.groups()):
            return None
        hours, minutes, seconds = (int(n or 0) for n in match.groups())
        if hours > 23 or minutes > 59 or seconds > 59:
            return None
        return hours * 3600 + minutes * 60 + seconds

    def _relay_settings(self) -> Tuple[bool, int]:
        """Honor parrot.relay_extra.拟态特训接力 first, falling back to region.relay_slot."""
        re_cfg = (((self.cfg.get("parrot", {}) or {}).get("relay_extra", {}) or {}).get("拟态特训接力", {}) or {})
        if isinstance(re_cfg, dict) and "enabled" in re_cfg:
            if not bool(re_cfg.get("enabled", False)):
                return False, 1
            m = re.search(r"(\d+)", str(re_cfg.get("slot1", "位置1")))
            slot = max(1, min(2, int(m.group(1)))) if m else 1
            return True, slot
        try:
            r_slot = int((self.cfg.get("region", {}) or {}).get("relay_slot", 1))
        except (TypeError, ValueError):
            r_slot = 1
        return (r_slot > 0), max(1, min(2, r_slot))

    # ---------- Pure OCR parsers (unit-tested against real live captures) ----------

    @staticmethod
    def parse_main_training_points(text: str) -> Optional[Tuple[int, int]]:
        """Parse bottom-right '特训点 (3/3)' on 拟态特训 main screen."""
        t = re.sub(r"\s+", "", text or "")
        m = re.search(r"(?:特训点)?[（(]?(\d{1,2})\s*/\s*(\d{1,2})[）)]?", t)
        if not m:
            return None
        cur, cap = int(m.group(1)), int(m.group(2))
        if 0 <= cur <= 10 and 1 <= cap <= 10 and cur <= cap:
            return cur, cap
        return None

    @staticmethod
    def parse_lobby_training_points(text: str) -> Optional[int]:
        """Parse top-right single count next to purple triangle on 拟态特训 difficulty lobby."""
        t = re.sub(r"\s+", "", text or "")
        m = re.search(r"(?<!\d)(\d{1,2})(?!\d)", t)
        if not m:
            return None
        val = int(m.group(1))
        return val if 0 <= val <= 10 else None

    @staticmethod
    def parse_merchant_owned(text: str) -> Optional[int]:
        """Parse '拥有：5' on 云游商人 modal."""
        t = re.sub(r"\s+", "", text or "")
        m = re.search(r"拥有[:：]?(\d{1,4})", t)
        return int(m.group(1)) if m else None

    @staticmethod
    def clan_effective_price(base_price: int) -> int:
        """Live-verified +5% clan-friend bonus rounds up (485->510, 497->522)."""
        return int(math.ceil(base_price * 1.05))

    @staticmethod
    def parse_merchant_price(text: str) -> Tuple[Optional[int], Optional[int]]:
        """Parse '今日回收价格：372' -> (372, 372) or '今日回收价格：485(510) 家族加成5%' -> (485, 510)."""
        t = re.sub(r"\s+", "", text or "")
        m = re.search(r"今日回收价格[:：]?(\d{2,4})(?:[（(](\d{2,4})[）)])?", t)
        if not m:
            return None, None
        base = int(m.group(1))
        eff = int(m.group(2)) if m.group(2) else base
        if not (100 <= base <= 500 and 100 <= eff <= 525):
            return None, None
        if m.group(2) and eff != MimicTrainingTask.clan_effective_price(base):
            return None, None
        return base, eff

    @staticmethod
    def parse_merchant_quota(text: str) -> Optional[Tuple[int, int]]:
        """Parse '可回收次数：50/70' -> (remaining=50, cap=70) on a friend's 云游商人 modal."""
        t = re.sub(r"\s+", "", text or "")
        m = re.search(r"可回收次数[:：]?(\d{1,3})/(\d{1,3})", t)
        if not m:
            return None
        rem, cap = int(m.group(1)), int(m.group(2))
        return (rem, cap) if (0 <= rem <= cap and cap > 0) else None

    @staticmethod
    def has_previous_day_timestamp(boxes) -> bool:
        """Return True if chat viewport shows a previous-day 'MM-DD' date stamp (e.g. '12-30')."""
        for b in boxes or ():
            txt = re.sub(r"\s+", "", str(b.text or ""))
            if re.fullmatch(r"\d{1,2}-\d{1,2}", txt) and (b.cx <= 140 or b.cx >= 580):
                return True
        return False

    @classmethod
    def parse_clan_merchant_cards(cls, boxes) -> List[Dict[str, object]]:
        """Parse shared 云游商人 cards from Clan Chat boxes (ROI x=0..720, y=78..650).
        Only cards with an intact tappable yellow '前往' button below the price are returned
        (automatically excluding our own shared card and bottom-clipped cards).
        """
        cards: List[Dict[str, object]] = []
        all_boxes = list(boxes or ())
        go_boxes = [
            b for b in all_boxes
            if re.sub(r"\s+", "", str(b.text or "")) == "前往"
            and 140 <= b.cx <= 430
            and 115 <= b.cy <= 628
        ]
        for pb in all_boxes:
            pt = re.sub(r"\s+", "", str(pb.text or ""))
            m = re.search(r"今日回收价格[:：]?(\d{2,4})", pt)
            if not m:
                continue
            price = int(m.group(1))
            if not (100 <= price <= 500):
                continue
            # Match the yellow '前往' button directly below this card's price line
            matched_go = None
            best_dy = 999
            for gb in go_boxes:
                dy = gb.cy - pb.cy
                if 15 <= dy <= 95 and abs(gb.cx - pb.cx) <= 130 and dy < best_dy:
                    best_dy = dy
                    matched_go = gb
            if matched_go is None:
                continue
            # Locate sender name & timestamp just above the card
            sender = ""
            ts_str = ""
            is_prev_day = False
            for hb in all_boxes:
                dy = pb.cy - hb.cy
                if not (45 <= dy <= 125):
                    continue
                ht = re.sub(r"\s+", "", str(hb.text or ""))
                if not ht:
                    continue
                if re.fullmatch(r"\d{1,2}-\d{1,2}", ht):
                    is_prev_day = True
                    ts_str = ht
                    continue
                if re.fullmatch(r"\d{1,2}:\d{2}", ht):
                    ts_str = ht
                    continue
                if any(k in ht for k in ("快来我的小屋", "β核心", "今日回收", "在线", "悬赏", "超时失效")):
                    continue
                if hb.cx < 500 and not sender:
                    cleaned = re.sub(r"[\[【](?:族长|副族长|长老|精英|豪杰|成员|实习)[\]】]?", "", ht).strip()
                    sender = cleaned or ht
            if is_prev_day:
                continue
            cards.append({
                "sender": sender,
                "price": price,
                "effective_price": cls.clan_effective_price(price),
                "go_xy": (matched_go.cx, matched_go.cy),
                "ts": ts_str,
            })
        return cards

    @classmethod
    def parse_daily_targets(cls, boxes) -> Dict[str, str]:
        """Parse daily progress. Missing right-hand text is unknown, never permission to sell/share."""
        out: Dict[str, str] = {}
        rows = []
        for b in boxes or ():
            if not (160 <= b.cy <= 540 and 240 <= b.cx <= 760):
                continue
            txt = re.sub(r"\s+", "", str(b.text or ""))
            key = ""
            if "普通模式" in txt or "挑战一次" in txt:
                key = "challenge"
            elif "出售" in txt and ("道具" in txt or "核心" in txt or "商人" in txt):
                key = "sell"
            elif "分享" in txt and ("云游商人" in txt or "小屋" in txt):
                key = "share"
            elif ("好友" in txt or "拜访" in txt or "查看" in txt) and "商人" in txt:
                key = "visit"
            if key:
                rows.append((key, b.cy))

        for key, ry in rows:
            right_boxes = [x for x in (boxes or ()) if x.cx >= 840 and abs(x.cy - ry) <= 45]
            state = "unknown"
            for rb in right_boxes:
                rt = re.sub(r"\s+", "", str(rb.text or ""))
                if any(k in rt for k in ("已领取", "己领取", "已领")):
                    state = "done"
                    break
                if rt in ("领取", "可领取", "领取奖励"):
                    state = "claimable"
                    break
                # 小字号的 0/1 有时被识别为 071。挑战只影响领奖，出售和分享必须读到明确进度。
                if key == "challenge" and rt == "071":
                    state = "todo"
                    break
                m = re.fullmatch(r"(\d+)[/／](\d+)", rt)
                if m and int(m.group(2)) > 0:
                    state = "claimable" if int(m.group(1)) >= int(m.group(2)) else "todo"
                    break
            out[key] = state
        return out

    # ---------- Screen helpers ----------

    def _is_mimic_main(self, img) -> bool:
        txt = read_zones_safe(self.nav.vision, img, ((40, 10, 420, 110), (160, 220, 1260, 680)))
        if "集会所" in txt or "四象探秘" in txt:
            return False
        return "拟态特训" in txt and any(k in txt for k in ("普通模式", "挑战模式", "特训点", "环境生成中", "环境已生成", "活动已结束"))

    def _dismiss_first_visit_guide(self, img):
        # 回归号首次入场时底层主页和点数仍能被 OCR 读到。
        footer = self.nav.vision.read_text_concat(img, roi=(610, 548, 1220, 645)) or ""
        if "下一页" in footer or "上一页" in footer:
            body = self.nav.vision.read_text_concat(img, roi=(525, 125, 1275, 547)) or ""
            if any(k in body for k in ("组队完成挑战", "需要消耗1点", "组队进行挑战",
                                        "无尽难度", "云游商人", "相关功能入口")):
                self.nav.tap(634, 47, wait=.9, check_drift=False)
                return self.nav.capture(check_drift=False)
        return img

    def _is_normal_diff_select(self, img) -> bool:
        txt = read_zones_safe(self.nav.vision, img, ((680, 180, 1160, 660),))
        return sum(1 for d in self.DIFFICULTIES if d in txt) >= 2 and "奖励预览" in txt

    def _is_diff_lobby(self, img) -> bool:
        txt = read_zones_safe(self.nav.vision, img, ((40, 10, 420, 110), (960, 120, 1270, 700)))
        return "拟态特训" in txt and ("创建队伍" in txt or ("刷新" in txt and "组队中" in txt))

    def _is_event_ended(self, img) -> bool:
        if img is None:
            return False
        bot = self.nav.vision.read_text_concat(img, roi=(280, 580, 1000, 720)) or ""
        return any(k in bot for k in self.EVENT_ENDED_KEYWORDS)

    def _read_main_points(self, img) -> Optional[Tuple[int, int]]:
        txt = self.nav.vision.read_text_concat(img, roi=self.POINTS_ROI) or ""
        return self.parse_main_training_points(txt)

    def _read_lobby_points(self, img) -> Optional[int]:
        """Read top-right 特训点 digit next to purple triangle on difficulty lobby.
        The thin '1' on a scaled 1600×900 screen needs an unpadded 4x crop.
        """
        if img is not None and hasattr(img, "shape") and len(getattr(img, "shape", ())) >= 2:
            h, w = img.shape[:2]
            if h >= 50 and w >= 980:
                crop = img[6:46, 902:970]
                big = cv2.resize(crop, (0, 0), fx=4.0, fy=4.0, interpolation=cv2.INTER_CUBIC)
                val = self.parse_lobby_training_points(self.nav.vision.read_text_concat(big) or "")
                if val is not None:
                    return val
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                _, bw = cv2.threshold(gray, 160, 255, cv2.THRESH_BINARY)
                big_bw = cv2.resize(cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR), (0, 0), fx=3.0, fy=3.0, interpolation=cv2.INTER_NEAREST)
                big_bw = cv2.copyMakeBorder(big_bw, 20, 20, 30, 30, cv2.BORDER_CONSTANT, value=(0, 0, 0))
                val_bw = self.parse_lobby_training_points(self.nav.vision.read_text_concat(big_bw) or "")
                if val_bw is not None:
                    return val_bw
        txt = self.nav.vision.read_text_concat(img, roi=(870, 8, 975, 52)) or ""
        return self.parse_lobby_training_points(txt)

    def _ensure_on_mimic_main(self) -> Optional[object]:
        """Return cleanly from diff select / lobby / modal back to 拟态特训 main screen."""
        for _ in range(5):
            cur = self.nav.capture(check_drift=False)
            mid = self.nav.vision.read_text_concat(cur, roi=(420, 100, 880, 200)) or ""
            if "每日目标" in mid or "增益" in mid:
                xb = self.nav.vision.find_close_x_button(cur, roi=(800, 40, 1260, 240)) or (1128, 98)
                self.nav.tap(xb[0], xb[1], wait=1.0, check_drift=False)
                continue
            if self._is_mimic_main(cur) and not self._is_normal_diff_select(cur) and not self._is_diff_lobby(cur):
                return cur
            if self.nav.detect_page(cur) in ("home", "assembly"):
                return None
            if self._is_normal_diff_select(cur):
                if not self.nav.tap_text(["返回"], roi=(960, 560, 1220, 660), wait=1.0, img=cur, check_drift=False):
                    self.nav.tap(1083, 609, wait=1.0, check_drift=False)
                continue
            if self._is_diff_lobby(cur):
                self.nav.tap(56, 52, wait=1.3, check_drift=False)
            else:
                self.nav.sleep(.5)
        return None

    # ---------- 每日目标 (任务) modal ----------

    def _open_and_claim_daily_targets(self) -> Tuple[int, Dict[str, str], bool]:
        """Open top-right 「任务」 (每日目标), claim all safe 「领取」 rewards, read remaining states, and close.
        Returns (claimed_count, states_dict, modal_verified).
        """
        cur = self._ensure_on_mimic_main()
        if cur is None:
            return 0, {}, False
        t_box = self.nav.vision.find_text(cur, ["任务"], roi=(1020, 20, 1150, 120))
        tx, ty = (t_box.cx, max(45, t_box.cy - 20)) if t_box else self.TASK_ICON_XY
        self.nav.tap(tx, ty, wait=1.3, check_drift=False)
        modal = self.nav.capture(check_drift=False)
        title = self.nav.vision.read_text_concat(modal, roi=(450, 100, 850, 190)) or ""
        if "每日目标" not in title:
            logger.warning("[拟态特训] 点击「任务」后未核验打开「每日目标」弹窗。")
            return 0, {}, False

        claimed = 0
        for _ in range(5):
            modal = self.nav.capture(check_drift=False)
            if "每日目标" not in (self.nav.vision.read_text_concat(modal, roi=(450, 100, 850, 190)) or ""):
                break
            boxes_before = self.nav.vision.ocr(modal, roi=(180, 160, 1120, 540))
            states_before = self.parse_daily_targets(boxes_before)
            claim_boxes = [
                b for b in boxes_before
                if b.cx >= 840 and re.sub(r"\s+", "", b.text or "") in ("领取", "可领取", "领取奖励")
            ]
            before_claimable = len(claim_boxes)
            before_done = sum(1 for v in states_before.values() if v == "done")
            tapped = False
            for b in claim_boxes:
                local_roi = (max(0, b.x1 - 45), max(0, b.y1 - 25), min(1280, b.x2 + 45), min(720, b.y2 + 25))
                if not self.nav.vision.is_safe_non_jade_roi(modal, local_roi, strict_no_jade=True):
                    continue
                logger.info("[拟态特训] 领取每日目标奖励 (%d, %d)...", b.cx, b.cy)
                self.nav.tap(b.cx, b.cy, wait=1.1, check_drift=False)
                self.nav.dismiss_reward_popups(2)
                after = self.nav.capture(check_drift=False)
                # Note: When 2+ rows are claimable, claiming row 1 moves it to the bottom as '已领取'
                # and row 2 slides UP into row 1's exact Y slot with its own '领取' button!
                # Therefore verify progress at modal level (total claimable decreased OR done increased).
                boxes_after = self.nav.vision.ocr(after, roi=(180, 160, 1120, 540))
                states_after = self.parse_daily_targets(boxes_after)
                after_claimable = sum(
                    1 for x in boxes_after
                    if x.cx >= 840 and re.sub(r"\s+", "", x.text or "") in ("领取", "可领取", "领取奖励")
                )
                after_done = sum(1 for v in states_after.values() if v == "done")
                if after_done <= before_done and (after_claimable >= before_claimable or len(states_after) < len(states_before)):
                    logger.warning(
                        "[拟态特训] 点击领取后可领项未减少且已领取未增加 (claimable %d->%d, done %d->%d)，停止重复点击。",
                        before_claimable, after_claimable, before_done, after_done,
                    )
                    tapped = False
                    break
                claimed += 1
                tapped = True
                break
            if not tapped:
                break

        final_modal = self.nav.capture(check_drift=False)
        if "每日目标" not in (self.nav.vision.read_text_concat(final_modal, roi=(450, 100, 850, 190)) or ""):
            return claimed, {}, False
        boxes = self.nav.vision.ocr(final_modal, roi=(180, 160, 1120, 540))
        states = self.parse_daily_targets(boxes)
        logger.info("[拟态特训] 当日目标核验 %s", states)
        # Close modal cleanly via X (1128, 98)
        xb = self.nav.vision.find_close_x_button(final_modal, roi=(800, 40, 1260, 240)) or (1128, 98)
        self.nav.tap(xb[0], xb[1], wait=1.0, check_drift=False)
        return claimed, states, True

    # ---------- Normal Mode room join / ready / fight ----------

    def _enter_difficulty_lobby(self, difficulty: str) -> Optional[object]:
        """From 拟态特训 main screen -> tap 普通模式 -> tap <difficulty> -> verify lobby."""
        cur = self.nav.capture(check_drift=False)
        if self._is_diff_lobby(cur):
            return cur
        if not self._is_normal_diff_select(cur):
            cur = self._ensure_on_mimic_main()
            if cur is None:
                return None
            btn = self.nav.vision.find_text(cur, ["普通模式"], roi=(680, 380, 990, 550))
            tx, ty = (btn.cx, btn.cy) if btn else self.NORMAL_MODE_XY
            self.nav.tap(tx, ty, wait=1.3, check_drift=False)
            cur = self.nav.capture(check_drift=False)
            if not self._is_normal_diff_select(cur):
                logger.warning("[拟态特训] 点击「普通模式」后未核验难度选择界面。")
                return None

        d_btn = self.nav.vision.find_text(cur, [difficulty], roi=(720, 180, 940, 580))
        dx, dy = (d_btn.cx, d_btn.cy) if d_btn else self.DIFF_FALLBACK_XY.get(difficulty, (818, 513))
        logger.info("[拟态特训] 进入普通模式·%s (%d, %d)...", difficulty, dx, dy)
        self.nav.tap(dx, dy, wait=1.6, check_drift=False)
        lob = self.nav.capture(check_drift=False)
        if self._is_diff_lobby(lob):
            return lob
        lob = self.nav.wait_stable(timeout=2.0, interval=0.35)
        return lob if self._is_diff_lobby(lob) else None

    def _is_mimic_team_room(self, img) -> bool:
        # 加入最后一个空位时会直接切到预览，倒计时在 y=125，标题栏没有活动名。
        txt = read_zones_safe(self.nav.vision, img, ((40, 10, 820, 152), (700, 560, 1270, 718)))
        if "创建队伍" in txt:
            return False
        return (
            ("拟态特训" in txt and any(k in txt for k in ("准备", "出发", "点击邀请好友", "发送招募", "队伍至少需要", "开始挑战", "开始战斗")))
            or ("战斗将在" in txt and any(k in txt for k in ("准备", "已准备")))
        )

    @classmethod
    def _open_rooms(cls, boxes):
        candidates = []
        for ry in cls.ROOM_ROW_YS:
            text = " ".join(b.text for b in boxes if abs(b.cy - ry) <= 46)
            if any(k in text for k in ("战斗中", "已满", "已开始")):
                continue
            count = re.search(r"(\d+)\s*[/／]\s*(\d+)", text)
            if count:
                players, capacity = map(int, count.groups())
                if 1 <= players < capacity <= 5:
                    candidates.append((players, ry))
            elif "组队中" in text:
                candidates.append((1, ry))
        return sorted(candidates, key=lambda item: -item[0])

    def _room_after_tap(self) -> str:
        """首帧可能仍是旧列表，切页完成前不要刷新或再次建房。"""
        for attempt in range(3):
            if attempt:
                self.nav.sleep(.45)
            img = self.nav.capture(check_drift=False)
            if self._is_mimic_team_room(img) or CombatAdapter._has_bottom_run_controls(img, strict=True):
                return "room"
            mid = self.nav.vision.read_text_concat(img, roi=(240, 180, 1040, 520)) or ""
            if BossRoomHelper.check_abort_reason(mid) == "cap_reached":
                return "empty"
            if "房间人数已满" in mid or BossRoomHelper.check_abort_reason(mid) == "full_or_closed":
                break
        return "lobby" if self._is_diff_lobby(img) else "unknown"

    def _join_or_create_room(self, difficulty: str) -> bool:
        """入门为三人房，按画面实际容量选择未满的队伍。"""
        refresh_at = 0.0
        for refresh_i in range(4):
            self.nav.check_control()
            lob = self.nav.capture(check_drift=False)
            if self._is_mimic_team_room(lob):
                return True
            if not self._is_diff_lobby(lob):
                return False
            # Parse open rooms and prefer highest current member count (< 5) so battle starts quickly!
            boxes = self.nav.vision.ocr(lob, roi=(1020, 180, 1265, 610))
            for cnt, ry in self._open_rooms(boxes):
                logger.info("[拟态特训-%s] 尝试加入公开队伍 (%d人, y=%d)...", difficulty, cnt, ry)
                self.nav.tap(self.ROOM_JOIN_PLUS_X, ry, wait=1.2, check_drift=False)
                result = self._room_after_tap()
                if result == "room":
                    return True
                if result != "lobby":
                    return False
                # 等列表刷新后重新识别，避免用过期行号点到另一个房间。
                break

            if refresh_i < 3:
                if refresh_at > time.monotonic():
                    self.nav.sleep(max(0, refresh_at - time.monotonic()))
                    fresh = self.nav.capture(check_drift=False)
                    if self._is_mimic_team_room(fresh):
                        return True
                    if not self._is_diff_lobby(fresh):
                        return False
                refresh_at = time.monotonic() + 5.5
                self.nav.tap(*self.LOBBY_REFRESH_XY, wait=1.4, check_drift=False)

        # Fallback: create our own room (uses 1 特训点 only on win!)
        lob = self.nav.capture(check_drift=False)
        if self._is_mimic_team_room(lob):
            return True
        if not self._is_diff_lobby(lob) or not self._read_lobby_points(lob):
            return False
        c_btn = self.nav.vision.find_text(lob, ["创建队伍"], roi=(980, 600, 1265, 710))
        cx, cy = (c_btn.cx, c_btn.cy) if c_btn else self.LOBBY_CREATE_XY
        logger.info("[拟态特训-%s] 公开列表暂无可进房间，点击「创建队伍」(%d, %d)...", difficulty, cx, cy)
        self.nav.tap(cx, cy, wait=1.6, check_drift=False)
        return self._room_after_tap() == "room"

    def _wait_room_and_fight(self, difficulty: str, combat_mode: str, relay_on: bool, relay_slot: int) -> Tuple[str, str]:
        """Handle Stage 1 (5-player room 准备) -> Stage 2 (3-boss 战斗将在XX秒后开始 准备) ->
        3-boss combat -> Victory/Defeat settlement.
        Returns ('settled'|'aborted', note).
        """
        label = f"拟态特训-{difficulty}"
        combat = CombatAdapter(self.nav)
        room_t0 = time.monotonic()
        wait_limit = 90.0
        last_ready_ts = 0.0
        recruited = False
        in_boss_preview = False

        hard_deadline = room_t0 + wait_limit + 60
        while time.monotonic() < min(hard_deadline, room_t0 + wait_limit):
            self.nav.check_control()
            cur = self.nav.adb.screencap_fast() if self.nav.adb is not None else self.nav.capture(check_drift=False)
            if combat._has_bottom_run_controls(cur) or combat._looks_like_active_combat_hud(cur):
                logger.info("[%s] 已进入3-Boss拟态实战，启动自动战斗(%s, 接力=%s)...", label, combat_mode, relay_on)
                settled = combat.run_until_settled(
                    mode=combat_mode,
                    max_seconds=CombatAdapter.MIMIC_BATTLE_TIMEOUT,
                    allow_free_relay=relay_on,
                    relay_slot=relay_slot,
                    label=label,
                    save_settlement=False,
                    mimic_training_combat=True,
                )
                BossRoomHelper.clear_post_battle_and_exit(self.nav, label, save_settlement=False, return_home=False)
                return ("settled" if settled else "aborted"), ("战斗正常结算" if settled else "战斗未核验结算")

            page = self.nav.detect_page(cur)
            if page in ("combat_settle", "combat_result"):
                settled = combat._clear_settlement_screens(label, cur, save_settlement=False)
                return ("settled", "已完成结算") if settled else ("aborted", "战斗未核验结算")

            hdr = read_zones_safe(self.nav.vision, cur, ((20, 10, 820, 145), (20, 520, 1265, 718)))
            mid = self.nav.vision.read_text_concat(cur, roi=(220, 150, 1060, 520)) or ""
            txt = hdr + "\n" + mid
            if GameNavigator.looks_like_payment_request_text(mid):
                self.nav.tap_text(["取消", "关闭"], roi=(220, 400, 760, 640), wait=.7, img=cur, check_drift=False)
                return "aborted", "出现消费确认，停止匹配"

            if BossRoomHelper.is_loading_screen(cur, txt):
                room_t0 = max(room_t0, time.monotonic() - 30.0)
                self.nav.sleep(1.2)
                continue

            if page in ("home", "assembly") or self._is_diff_lobby(cur):
                return "aborted", "队伍已解散或退回大厅"

            abort = BossRoomHelper.check_abort_reason(mid)
            if abort == "cap_reached":
                self.nav.tap_text(["确定", "取消", "关闭"], roi=(220, 400, 960, 660), wait=0.7, img=cur, check_drift=False)
                BossRoomHelper.leave_room(self.nav)
                return "aborted", "特训点不足"

            # Stage 2: 3-boss preview screen ('战斗将在XX秒后开始' + '特性：' + bottom-right '准备')
            if "战斗将在" in txt and ("特性" in txt or "准备" in txt):
                if not in_boss_preview:
                    in_boss_preview = True
                    room_t0 = time.monotonic()
                    last_ready_ts = 0.0
                    logger.info("[%s] 进入战前3-Boss特性预览，点击「准备」加速开战...", label)
                _, _, last_ready_ts = BossRoomHelper.ensure_ready(self.nav, cur, label, last_ready_ts)
                self.nav.sleep(1.0)
                continue

            # Host controls (if we created the room): recruit once, then start once teammates arrive or after 20s
            b_start = self.nav.vision.find_text(cur, ["出发", "开始挑战", "开始战斗"], roi=BossRoomHelper.READY_BTN_ROI)
            if b_start is not None:
                if not recruited:
                    b_rec = self.nav.vision.find_text(cur, ["发送招募", "招募"], roi=(520, 560, 1060, 718))
                    if b_rec:
                        self.nav.tap(b_rec.cx, b_rec.cy, wait=1.0, check_drift=False)
                        recruited = True
                elapsed = time.monotonic() - room_t0
                ready_cnt = txt.count("已准备")
                if ready_cnt >= 2 or elapsed >= 22.0:
                    logger.info("[%s] 房主点击「%s」开战 (已准备=%d, 已等=%.0fs)...", label, b_start.text, ready_cnt, elapsed)
                    self.nav.tap(b_start.cx, b_start.cy, wait=1.4, check_drift=False)
                    continue
                self.nav.sleep(1.5)
                continue

            # Stage 1: Member ready button
            if self._is_mimic_team_room(cur):
                _, _, last_ready_ts = BossRoomHelper.ensure_ready(self.nav, cur, label, last_ready_ts)
            self.nav.sleep(1.2)

        cur = self.nav.capture(check_drift=False)
        if self._is_mimic_team_room(cur) and not in_boss_preview:
            BossRoomHelper.leave_room(self.nav)
            return "aborted", "房间等待超时已请求退出"
        return "aborted", "房间切换超时，停止匹配"

    def _run_normal_clears(self, difficulty: str, combat_mode: str, relay_on: bool, relay_slot: int) -> Tuple[int, Optional[int], List[str]]:
        """Spend remaining 特训点 in 普通模式·<difficulty>. Returns (clears_count, remaining_points, notes)."""
        clears = 0
        notes: List[str] = []
        consec_fails = 0
        remaining: Optional[int] = None

        for _round in range(6):
            self.nav.check_control()
            lob = self._enter_difficulty_lobby(difficulty)
            if lob is None:
                notes.append(f"未能进入普通模式·{difficulty}大厅")
                break
            pts_before = self._read_lobby_points(lob)
            if pts_before is None:
                self.nav.sleep(.6)
                fresh = self.nav.capture(check_drift=False)
                if self._is_diff_lobby(fresh):
                    pts_before = self._read_lobby_points(fresh)
                if pts_before is None:
                    notes.append("特训点未读出，停止匹配")
                    break
            remaining = pts_before
            if pts_before <= 0:
                logger.info("[拟态特训] 当前特训点=0，无需继续挑战普通模式。")
                break
            logger.info("[拟态特训-%s] 当前特训点=%s，开始第 %d 场匹配/挑战...", difficulty, pts_before, _round + 1)
            if not self._join_or_create_room(difficulty):
                consec_fails += 1
                if consec_fails >= 2:
                    notes.append(f"普通模式·{difficulty}连续{consec_fails}次未能成团，停止")
                    break
                continue

            status, fight_note = self._wait_room_and_fight(difficulty, combat_mode, relay_on, relay_slot)
            if status != "settled":
                consec_fails += 1
                notes.append(fight_note)
                if "战斗未核验结算" in fight_note or "停止匹配" in fight_note:
                    remaining = None
                    break
                if "特训点不足" in fight_note:
                    remaining = 0
                    break
                if consec_fails >= 2:
                    break
                continue

            # After settlement wait out brief '载入中' fade before checking whether 特训点 decreased (fail does NOT deduct!)
            for _w in range(8):
                cur_after = self.nav.capture(check_drift=False)
                if self._is_diff_lobby(cur_after) or self._is_mimic_main(cur_after) or self._is_normal_diff_select(cur_after):
                    break
                if self.nav.detect_page(cur_after) in ("home", "assembly"):
                    break
                self.nav.sleep(1.0)
            # 实战结算通常直接回活动主页。最后一点用完时不再点普通模式。
            pts_after = None
            if self._is_mimic_main(cur_after) and not self._is_normal_diff_select(cur_after):
                points = self._read_main_points(cur_after)
                if points is not None:
                    pts_after = points[0]
            if pts_after is None:
                after_lob = self._enter_difficulty_lobby(difficulty)
                pts_after = self._read_lobby_points(after_lob) if after_lob is not None else None
            if pts_after is not None:
                remaining = pts_after
                if pts_after < pts_before:
                    clears += 1
                    consec_fails = 0
                    logger.info("[拟态特训-%s] ✓ 挑战成功！特训点 %d -> %d。", difficulty, pts_before, pts_after)
                    if not remaining:
                        break
                else:
                    consec_fails += 1
                    logger.info("[拟态特训-%s] 本场未扣特训点(%d -> %d，挑战失败不扣能量)，累计失败 %d 次。",
                                difficulty, pts_before, pts_after, consec_fails)
                    if consec_fails >= 2:
                        notes.append(f"普通模式·{difficulty}连续挑战失败{consec_fails}次（未消耗特训点），停止重试")
                        break
            else:
                remaining = None
                notes.append("战后特训点未核验，不计通关，停止重试")
                break

        return clears, remaining, notes

    # ---------- Ninja Cabin 云游商人 daily tasks & highest-price clan-friend selling ----------

    def _is_own_cabin(self, img) -> bool:
        txt = read_zones_safe(self.nav.vision, img, ((960, 0, 1280, 150), (1040, 560, 1280, 720)))
        return any(k in txt for k in ("小屋图鉴", "小屋商店", "管理家具"))

    def _is_visited_cabin(self, img) -> bool:
        bot = self.nav.vision.read_text_concat(img, roi=(0, 620, 520, 720)) or ""
        return "我的小屋" in bot

    def _is_non_friend_cabin(self, img) -> bool:
        bot = self.nav.vision.read_text_concat(img, roi=(160, 620, 540, 720)) or ""
        return "添加好友" in bot

    def _close_merchant_modal(self) -> None:
        cur = self.nav.capture(check_drift=False)
        txt = self.nav.vision.read_text_concat(cur, roi=(220, 70, 960, 640)) or ""
        if any(k in txt for k in ("今日回收价格", "云游商人", "请先添加好友", "分享摊位", "选择玩家")):
            xb = self.nav.vision.find_close_x_button(cur, roi=(800, 40, 1260, 240)) or self.MERCHANT_CLOSE_FALLBACK_XY
            self.nav.tap(xb[0], xb[1], wait=1.0, check_drift=False)

    def _open_merchant_in_current_cabin(self) -> Optional[object]:
        cur = self.nav.capture(check_drift=False)
        txt0 = self.nav.vision.read_text_concat(cur, roi=(200, 70, 960, 640)) or ""
        if "云游商人" in txt0 and any(k in txt0 for k in ("今日回收价格", "出售一个", "全部出售", "请先添加好友")):
            return cur
        m_btn = self.nav.vision.find_text(cur, ["云游商人"], roi=(1080, 480, 1275, 650))
        mx, my = (m_btn.cx, max(500, m_btn.cy - 24)) if m_btn else self.MERCHANT_ICON_XY
        self.nav.tap(mx, my, wait=1.5, check_drift=False)
        modal = self.nav.capture(check_drift=False)
        txt = self.nav.vision.read_text_concat(modal, roi=(200, 70, 960, 640)) or ""
        if "云游商人" in txt and any(k in txt for k in ("今日回收价格", "出售一个", "全部出售", "拥有", "请先添加好友")):
            return modal
        return None

    def _return_to_own_cabin(self) -> Optional[object]:
        self._close_merchant_modal()
        cur = self.nav.capture(check_drift=False)
        if self._is_own_cabin(cur):
            return cur
        if self._is_visited_cabin(cur):
            # Fixed icon center for '我的小屋' (325, 660) — OCR merges '好友随机访问我的小屋' into one box!
            self.nav.tap(*self.CABIN_MY_HOME_XY, wait=2.2, check_drift=False)
            cur = self.nav.capture(check_drift=False)
            if self._is_own_cabin(cur):
                return cur
        self.nav.clear_expected_pages()
        if not self.nav.return_home(max_steps=10):
            return None
        if not self.nav.goto_home_entry("cabin", wait=1.8, expected_pages={"cabin"}):
            return None
        self.nav.sleep(0.8)
        cur = self.nav.capture(check_drift=False)
        return cur if (self._is_own_cabin(cur) or self.nav.detect_page(cur) == "cabin") else None

    def _open_cabin_merchant(self) -> Optional[object]:
        """Go Home -> 忍者小屋 -> 云游商人 and verify our own merchant modal opened."""
        cab = self._return_to_own_cabin()
        if cab is None:
            return None
        modal = self._open_merchant_in_current_cabin()
        if modal is None:
            logger.warning("[拟态特训·云游商人] 点击云游商人后未核验打开弹窗。")
        return modal

    def _visit_listed_friend(self, seen, target="") -> str:
        """只从好友列表进小屋。返访报价时按昵称重新定位，不能沿用行号。"""
        self.nav.check_control()
        cabin = self.nav.capture(check_drift=False)
        if not (self._is_own_cabin(cabin) or self._is_visited_cabin(cabin)):
            return ""
        self.nav.tap(138, 655, wait=1.3, check_drift=False)
        listing = self.nav.capture(check_drift=False)
        if self.nav.detect_page(listing) != "friends" or not self.nav.vision.has_text(
            listing, ["好友列表"], roi=(0, 110, 280, 234)
        ):
            return ""
        # 小屋图标在饭团左侧，必须有黄箭头且好友名可读，不点击聊天或赠送。
        for y in (236, 337, 438, 539, 640):
            patch = listing[y-38:y+38, 1040:1125]
            if not patch.size:
                continue
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            if cv2.countNonZero(cv2.inRange(hsv, (17, 100, 170), (36, 255, 255))) < 300:
                continue
            name = (self.nav.vision.read_text_concat(listing, roi=(380, y-41, 680, y+1)) or "").strip()
            if name and name not in seen and (not target or name == target):
                seen.add(name)
                self.nav.tap(1072, y, wait=2.1, check_drift=False)
                break
        else:
            self.nav.tap(54, 48, wait=1.0, check_drift=False)
            return ""
        house = self.nav.capture(check_drift=False)
        if not self._is_visited_cabin(house) or self._is_non_friend_cabin(house):
            return ""
        return name

    def _visit_friend_merchants(self) -> List[Dict[str, object]]:
        """从小屋好友列表查看三个不同摊位。只读报价，是否完成以活动页为准。"""
        if self._return_to_own_cabin() is None:
            return []
        seen = set()
        quotes = []
        for _ in range(5):
            name = self._visit_listed_friend(seen)
            if not name:
                break
            modal = self._open_merchant_in_current_cabin()
            if modal is None:
                break
            body = self.nav.vision.read_text_concat(modal, roi=(280, 330, 860, 560)) or ""
            _, price = self.parse_merchant_price(body)
            quota = self.parse_merchant_quota(body)
            self._close_merchant_modal()
            if price is not None and quota is not None:
                quotes.append({"sender": name, "price": price, "effective_price": price, "quota": quota[0], "friend": True})
                logger.info("[拟态特训] 好友云游商人已查看 %d/3，报价 %d", len(quotes), price)
            if len(quotes) >= 3:
                break
        return quotes

    def _open_clan_chat_from_cabin(self) -> Optional[object]:
        """Open Chat -> 家族 tab directly from inside any Cabin (or fallback via Home)."""
        self._close_merchant_modal()
        cur = self.nav.capture(check_drift=False)
        hdr = self.nav.vision.read_text_concat(cur, roi=(0, 0, 720, 120)) or ""
        if "私聊" not in hdr or "家族" not in hdr:
            if self._is_own_cabin(cur) or self._is_visited_cabin(cur) or self.nav.detect_page(cur) == "cabin":
                self.nav.tap(*self.CABIN_CHAT_XY, wait=1.3, check_drift=False)
            else:
                self.nav.return_home(max_steps=8)
                self.nav.goto_home_entry("chat", wait=1.4)
            cur = self.nav.capture(check_drift=False)
        clan_tab = self.nav.vision.find_text(cur, ["家族"], roi=(140, 15, 420, 115))
        tx, ty = (clan_tab.cx, clan_tab.cy) if clan_tab else (245, 70)
        self.nav.tap(tx, ty, wait=1.1, check_drift=False)
        c_img = self.nav.capture(check_drift=False)
        c_bot = self.nav.vision.read_text_concat(c_img, roi=(0, 620, 720, 720)) or ""
        return c_img if ("发送" in c_bot or "字符" in c_bot) else None

    def _close_chat_overlay(self) -> None:
        cur = self.nav.capture(check_drift=False)
        c_bot = self.nav.vision.read_text_concat(cur, roi=(0, 620, 720, 720)) or ""
        if "发送" in c_bot or "最多输入" in c_bot:
            self.nav.tap(1020, 360, wait=0.9, check_drift=False)

    def _scan_clan_chat_candidates(
        self, min_price: int, own_price: int, max_scrolls: int = 5
    ) -> List[Dict[str, object]]:
        """Scan 家族 chat (newest -> older) and return qualifying merchant cards sorted by effective_price DESC."""
        first = self._open_clan_chat_from_cabin()
        if first is None:
            logger.warning("[拟态特训·高价出售] 未能打开家族频道，跳过扫描。")
            return []
        best_by_key: Dict[Tuple[str, int], Dict[str, object]] = {}
        prev_sig = ""
        cur = first
        for depth in range(max_scrolls + 1):
            self.nav.check_control()
            boxes = self.nav.vision.ocr(cur, roi=(0, 78, 720, 650))
            sig = "|".join(re.sub(r"\s+", "", b.text or "") for b in boxes[:12])
            for card in self.parse_clan_merchant_cards(boxes):
                eff = int(card["effective_price"])
                if eff < min_price or eff <= own_price:
                    continue
                key = (str(card["sender"]) or f"ts:{card['ts']}", int(card["price"]))
                if key not in best_by_key:
                    entry = dict(card)
                    entry["depth"] = depth
                    best_by_key[key] = entry
            if self.has_previous_day_timestamp(boxes):
                break
            if depth > 0 and sig and sig == prev_sig:
                break
            prev_sig = sig
            if depth < max_scrolls:
                self.nav.adb.swipe(340, 230, 340, 550, duration_ms=420, delay_after=0.9)
                cur = self.nav.capture(check_drift=False)

        self._close_chat_overlay()
        ranked = sorted(
            best_by_key.values(),
            key=lambda c: (-int(c["effective_price"]), -int(c["price"]), int(c.get("depth", 0))),
        )
        logger.info(
            "[拟态特训·高价出售] 家族频道扫描完成：找到 %d 个高于自己(%d)且≥%d的候选摊位: %s",
            len(ranked), own_price, min_price,
            [(c["sender"] or "匿名", c["price"], c["effective_price"]) for c in ranked[:5]],
        )
        return ranked

    def _visit_clan_candidate(self, target: Dict[str, object], max_scrolls: int = 6) -> bool:
        """Open 家族 chat, scroll to the target merchant share card, and tap its '前往' button."""
        cur = self._open_clan_chat_from_cabin()
        if cur is None:
            return False
        want_price = int(target["price"])
        want_sender = str(target.get("sender") or "")
        prev_sig = ""
        for depth in range(max_scrolls + 1):
            self.nav.check_control()
            boxes = self.nav.vision.ocr(cur, roi=(0, 78, 720, 650))
            sig = "|".join(re.sub(r"\s+", "", b.text or "") for b in boxes[:12])
            for card in self.parse_clan_merchant_cards(boxes):
                if int(card["price"]) != want_price:
                    continue
                if want_sender and card["sender"] and str(card["sender"]) != want_sender:
                    continue
                gx, gy = card["go_xy"]
                logger.info(
                    "[拟态特训·高价出售] 点击「前往」(%d, %d) 拜访族员「%s」(标价%d/加成后%d)...",
                    gx, gy, want_sender or "族员", want_price, int(card["effective_price"]),
                )
                self.nav.tap(gx, gy, wait=2.4, check_drift=False)
                arrived = self.nav.capture(check_drift=False)
                if self._is_visited_cabin(arrived) or self.nav.vision.find_text(arrived, ["云游商人"], roi=(1080, 480, 1275, 650)):
                    return True
                self.nav.sleep(1.2)
                arrived = self.nav.capture(check_drift=False)
                return bool(self._is_visited_cabin(arrived) or self.nav.vision.find_text(arrived, ["云游商人"], roi=(1080, 480, 1275, 650)))
            if self.has_previous_day_timestamp(boxes) or (depth > 0 and sig and sig == prev_sig):
                break
            prev_sig = sig
            if depth < max_scrolls:
                self.nav.adb.swipe(340, 230, 340, 550, duration_ms=420, delay_after=0.9)
                cur = self.nav.capture(check_drift=False)
        self._close_chat_overlay()
        return False

    def _sell_all_in_open_merchant(self, modal, *, dry_run: bool = False) -> Tuple[int, int, str]:
        """Inside an already-verified high-price 云游商人 modal, safely tap '全部出售' and verify owned decreased."""
        owned_before = self.parse_merchant_owned(self.nav.vision.read_text_concat(modal, roi=(460, 340, 740, 430)) or "")
        if owned_before is None:
            return 0, -1, "未识别β核心持有量"
        if owned_before <= 0:
            return 0, 0, "持有0个β核心"
        sell_all_btn = self.nav.vision.find_text(modal, ["全部出售"], roi=(640, 560, 927, 660))
        if sell_all_btn is None or "全部出售" not in re.sub(r"\s+", "", sell_all_btn.text or ""):
            return 0, owned_before, "未精确定位到「全部出售」按钮"
        local_roi = (
            max(0, sell_all_btn.x1 - 40), max(0, sell_all_btn.y1 - 25),
            min(1280, sell_all_btn.x2 + 40), min(720, sell_all_btn.y2 + 25),
        )
        if not self.nav.vision.is_safe_non_jade_roi(modal, local_roi, strict_no_jade=True):
            return 0, owned_before, "全部出售按钮安全校验未通过"
        if dry_run:
            return 0, owned_before, f"演练核验「全部出售」({sell_all_btn.cx},{sell_all_btn.cy})就绪(未实际出售)"
        logger.info("[拟态特训·高价出售] 点击「全部出售」(%d, %d)，当前持有=%d...", sell_all_btn.cx, sell_all_btn.cy, owned_before)
        self.nav.tap(sell_all_btn.cx, sell_all_btn.cy, wait=1.2, check_drift=False)
        self.nav.dismiss_reward_popups(2)
        after = self.nav.capture(check_drift=False)
        owned_after = self.parse_merchant_owned(self.nav.vision.read_text_concat(after, roi=(460, 340, 740, 430)) or "")
        if owned_after is not None and owned_after < owned_before:
            sold = owned_before - owned_after
            logger.info("[拟态特训·高价出售] ✓ 已核验售出 %d 个β核心 (%d -> %d)！", sold, owned_before, owned_after)
            return sold, owned_after, f"售出{sold}个({owned_before}->{owned_after})"
        return 0, owned_before, f"出售后β核心数量未核验减少({owned_before}->{owned_after})"

    def _sell_cores_at_highest_price(self, min_price: int, *, dry_run: bool = False, friend_quotes=()) -> Tuple[int, int, List[str]]:
        """Compare own merchant price vs Clan Chat friend stalls (+5% bonus), visit highest-price
        friends first (skipping non-friends & 0-quota stalls), and sell all cores if >= min_price.
        Falls back to own merchant if own_price >= min_price; retains cores if no stall meets min_price.
        Returns (total_sold, remaining_owned, notes).
        """
        notes: List[str] = []
        own_modal = self._open_cabin_merchant()
        if own_modal is None:
            return 0, -1, ["未能打开自己小屋云游商人"]

        own_txt = self.nav.vision.read_text_concat(own_modal, roi=(280, 330, 860, 560)) or ""
        owned = self.parse_merchant_owned(own_txt)
        _, own_price = self.parse_merchant_price(own_txt)
        if owned is None:
            self._close_merchant_modal()
            return 0, -1, ["未识别当前β核心数量"]
        if owned <= 0:
            self._close_merchant_modal()
            return 0, 0, ["核心已售空(拥有0)"]
        if own_price is None:
            self._close_merchant_modal()
            return 0, owned, ["未核验自家回收价，取消比价出售"]
        own_p = own_price
        logger.info("[拟态特训·高价出售] 自己小屋云游商人：持有=%d，今日回收价=%s，最低出售阈值=%d", owned, own_price, min_price)
        self._close_merchant_modal()

        # Scan Clan Chat for any stall strictly beating own_price and meeting min_price
        max_sc = 3 if own_p >= 480 else 5
        candidates = self._scan_clan_chat_candidates(min_price=min_price, own_price=own_p, max_scrolls=max_sc)
        # 查看任务已读到的好友原价也参与比价，不叠加家族加成，不选回收次数为零的摊位。
        for quote in friend_quotes:
            price = int(quote["effective_price"])
            if quote["quota"] > 0 and price >= min_price and price > own_p:
                candidates.append(quote)
        candidates.sort(key=lambda c: -int(c["effective_price"]))
        total_sold = 0

        for cand in candidates:
            if owned <= 0:
                break
            sender_lbl = str(cand.get("sender") or f"价{cand['price']}")
            if cand.get("friend"):
                if self._return_to_own_cabin() is None or not self._visit_listed_friend(set(), sender_lbl):
                    continue
            elif not self._visit_clan_candidate(cand):
                logger.info("[拟态特训·高价出售] 未能通过「前往」进入「%s」小屋，换下一位。", sender_lbl)
                continue
            cab_img = self.nav.capture(check_drift=False)
            if self._is_non_friend_cabin(cab_img):
                logger.info(
                    "[拟态特训·高价出售] 族员「%s」(标价%d/加成后%d) 尚非好友(底部有添加好友)，跳过寻找下一位高价好友...",
                    sender_lbl, int(cand["price"]), int(cand["effective_price"]),
                )
                continue
            f_modal = self._open_merchant_in_current_cabin()
            if f_modal is None:
                continue
            f_txt = self.nav.vision.read_text_concat(f_modal, roi=(240, 330, 880, 620)) or ""
            if "请先添加好友" in f_txt or "添加好友" in f_txt:
                logger.info("[拟态特训·高价出售] 族员「%s」弹窗提示需先添加好友，跳过。", sender_lbl)
                self._close_merchant_modal()
                continue
            _, real_eff = self.parse_merchant_price(f_txt)
            quota = self.parse_merchant_quota(f_txt)
            owned_now = self.parse_merchant_owned(f_txt)
            if owned_now is not None:
                owned = owned_now
            if real_eff is None or real_eff < min_price or real_eff <= own_p:
                logger.info(
                    "[拟态特训·高价出售] 「%s」实际价格(%s)低于阈值(%d)或不如自价(%d)，跳过。",
                    sender_lbl, real_eff, min_price, own_p,
                )
                self._close_merchant_modal()
                continue
            if quota is None:
                self._close_merchant_modal()
                continue
            if quota[0] <= 0:
                logger.info("[拟态特训·高价出售] 好友「%s」(%dβ币) 可回收次数已满(0/%d)，换下一位。", sender_lbl, real_eff, quota[1])
                self._close_merchant_modal()
                continue
            if real_eff != int(cand["effective_price"]):
                self._close_merchant_modal()
                notes.append("好友实际报价与分享不符，跳过过期摊位")
                continue
            sold, rem, s_note = self._sell_all_in_open_merchant(f_modal, dry_run=dry_run)
            self._close_merchant_modal()
            if dry_run:
                q_str = f"{quota[0]}/{quota[1]}" if quota else "?"
                notes.append(f"锁定最高价家族好友「{sender_lbl}」({real_eff}β币,可回收{q_str})：{s_note}")
                return 0, owned, notes
            if sold > 0:
                total_sold += sold
                owned = rem
                notes.append(f"好友「{sender_lbl}」高价({real_eff}β币)售出{sold}个")
            elif "未核验减少" in s_note:
                return total_sold, -1, notes + [s_note]

        # Fallback: sell remaining cores at our own merchant if own_price >= min_price!
        if owned > 0 and own_p >= min_price:
            own_modal2 = self._open_cabin_merchant()
            if own_modal2 is not None:
                current = self.nav.vision.read_text_concat(own_modal2, roi=(280, 330, 860, 560)) or ""
                _, live_price = self.parse_merchant_price(current)
                if live_price != own_p or live_price < min_price:
                    self._close_merchant_modal()
                    return total_sold, owned, notes + ["自家回收价变化或未核验，取消出售"]
                sold, rem, s_note = self._sell_all_in_open_merchant(own_modal2, dry_run=dry_run)
                self._close_merchant_modal()
                if dry_run:
                    notes.append(f"锁定自己高价小屋({own_p}β币)：{s_note}")
                    return 0, owned, notes
                if sold > 0:
                    total_sold += sold
                    owned = rem
                    notes.append(f"自己高价小屋({own_p}β币)售出{sold}个")
                else:
                    notes.append(s_note)
        elif owned > 0:
            notes.append(f"保留{owned}个β核心待高价(自价{own_p}<{min_price}且家族暂无更高价好友)")

        if owned == 0:
            notes.append("核心已售空")
        return total_sold, owned, notes

    def _share_own_merchant(self) -> bool:
        """Inside 云游商人 modal: tap 分享 -> in-game share icon -> 家族 tab -> 1st player -> 分享 -> verify."""
        modal = self.nav.capture(check_drift=False)
        s_btn = self.nav.vision.find_text(modal, ["分享"], roi=(140, 260, 320, 370))
        if not s_btn:
            return False
        self.nav.tap(s_btn.cx, s_btn.cy, wait=1.2, check_drift=False)
        sh = self.nav.capture(check_drift=False)
        sh_txt = self.nav.vision.read_text_concat(sh, roi=(260, 70, 980, 560)) or ""
        if "分享摊位" not in sh_txt and "我的摊位码" not in sh_txt:
            logger.warning("[拟态特训·云游商人] 未核验打开「分享摊位」弹窗。")
            return False

        # Tap dark-blue in-game share button (865, 567) — NEVER QQ/WeChat/Douyin!
        self.nav.tap(*self.MERCHANT_SHARE_INGAME_XY, wait=1.2, check_drift=False)
        pick = self.nav.capture(check_drift=False)
        pick_txt = self.nav.vision.read_text_concat(pick, roi=(320, 90, 960, 660)) or ""
        if "选择玩家" not in pick_txt:
            logger.warning("[拟态特训·云游商人] 未核验打开「选择玩家」弹窗。")
            xb = self.nav.vision.find_close_x_button(pick, roi=(800, 40, 1220, 220)) or (1082, 120)
            self.nav.tap(xb[0], xb[1], wait=0.9, check_drift=False)
            return False

        # 不因未加入家族或列表识别失败改发给私人好友。
        clan_tab = self.nav.vision.find_text(pick, ["家族"], roi=(500, 165, 680, 240))
        if not clan_tab:
            return False
        self.nav.tap(clan_tab.cx, clan_tab.cy, wait=0.9, check_drift=False)
        pick = self.nav.capture(check_drift=False)
        cards_txt = self.nav.vision.read_text_concat(pick, roi=(340, 250, 635, 355)) or ""
        if not cards_txt.strip() or any(k in cards_txt for k in ("暂无", "未加入", "尚未", "没有")):
            logger.info("[拟态特训] 未核验到家族成员，跳过分享。")
            return False

        # Select 1st player card (474, 302) -> tap bottom gold 分享 (641, 622)
        self.nav.tap(*self.MERCHANT_SHARE_FIRST_CARD_XY, wait=0.6, check_drift=False)
        confirm = self.nav.vision.find_text(self.nav.capture(check_drift=False), ["分享"], roi=(540, 580, 740, 665))
        if not confirm:
            return False
        self.nav.tap(confirm.cx, confirm.cy, wait=0.8, check_drift=False)
        after = self.nav.capture(check_drift=False)
        after_txt = self.nav.vision.read_text_concat(after, roi=(280, 80, 980, 560)) or ""
        ok = ("分享成功" in after_txt) or ("分享摊位" in after_txt and "选择玩家" not in after_txt)
        logger.info("[拟态特训·云游商人] 分享小屋摊位结果: ok=%s", ok)
        # Close 分享摊位 back to 云游商人 modal
        for _ in range(2):
            cur = self.nav.capture(check_drift=False)
            cur_t = self.nav.vision.read_text_concat(cur, roi=(280, 80, 980, 640)) or ""
            if "出售一个" in cur_t and "选择玩家" not in cur_t and "分享摊位" not in cur_t:
                break
            xb = self.nav.vision.find_close_x_button(cur, roi=(800, 40, 1220, 220)) or (1082, 120)
            self.nav.tap(xb[0], xb[1], wait=0.9, check_drift=False)
        return ok

    def _sell_one_core(self) -> Tuple[bool, str]:
        """Inside 云游商人 modal: ONLY tap 「出售一个」 when 拥有 >= 1 (STRICTLY NEVER 「全部出售」!)."""
        modal = self.nav.capture(check_drift=False)
        owned_before = self.parse_merchant_owned(self.nav.vision.read_text_concat(modal, roi=(460, 340, 740, 430)) or "")
        if owned_before is None:
            return False, "未识别当前β核心持有量，跳过出售"
        if owned_before <= 0:
            return False, "当前拥有0个β核心，无法出售"
        sell_btn = self.nav.vision.find_text(modal, ["出售一个"], roi=(460, 560, 700, 660))
        if sell_btn is None or re.sub(r"\s+", "", sell_btn.text or "") != "出售一个":
            return False, "未精确定位到「出售一个」按钮，拒绝盲点防误触全部出售"
        local_roi = (max(0, sell_btn.x1 - 40), max(0, sell_btn.y1 - 25), min(1280, sell_btn.x2 + 40), min(720, sell_btn.y2 + 25))
        if not self.nav.vision.is_safe_non_jade_roi(modal, local_roi, strict_no_jade=True):
            return False, "出售按钮安全校验未通过"
        logger.info("[拟态特训·云游商人] 持有β核心=%d，点击「出售一个」(%d, %d)完成每日任务...", owned_before, sell_btn.cx, sell_btn.cy)
        self.nav.tap(sell_btn.cx, sell_btn.cy, wait=1.1, check_drift=False)
        self.nav.dismiss_reward_popups(2)
        after = self.nav.capture(check_drift=False)
        owned_after = self.parse_merchant_owned(self.nav.vision.read_text_concat(after, roi=(460, 340, 740, 430)) or "")
        if owned_after == owned_before - 1:
            logger.info("[拟态特训·云游商人] ✓ 已核验出售1个β核心 (%d -> %d)！", owned_before, owned_after)
            return True, f"出售1个β核心({owned_before}->{owned_after})"
        return False, f"未核验β核心恰好减少1个({owned_before}->{owned_after})，停止本轮出售"

    def _claim_after_cabin(self) -> Tuple[int, Dict[str, str], bool]:
        """离开小屋后重新读取活动任务，不能把出售成功当成已领奖。"""
        self._close_merchant_modal()
        if not self.nav.return_home(max_steps=10):
            return 0, {}, False
        if not self.nav.enter_or_reuse_hub("assembly", wait=1.5, expected_pages={"assembly", "mimic_training"}):
            return 0, {}, False
        main = find_and_tap_assembly_card(
            self.nav, ["拟态特训", "拟态"],
            verify_fn=self._is_mimic_main, card_label="拟态特训", swipe_left_first=True,
        )
        if main is None:
            return 0, {}, False
        return self._open_and_claim_daily_targets()

    # ---------- Main entry ----------

    def run(self) -> TaskResult:
        nt_cfg = self._nt_cfg()
        difficulty = str(nt_cfg.get("difficulty", "精英"))
        if difficulty not in self.DIFFICULTIES:
            difficulty = "精英"
        do_daily_tasks = bool(nt_cfg.get("do_daily_tasks", False))
        auto_sell_highest = bool(nt_cfg.get("auto_sell_highest", False))
        try:
            min_sell_price = max(300, min(525, int(nt_cfg.get("min_sell_price", 400))))
        except (TypeError, ValueError):
            min_sell_price = 400
        combat_mode = str((self.cfg.get("region", {}) or {}).get("combat_mode", "auto"))
        relay_on, relay_slot = self._relay_settings()

        if blocked := self.prepare_squad():
            return blocked
        if not self.nav.enter_or_reuse_hub("assembly", wait=1.5, expected_pages={"assembly", "mimic_training"}):
            return TaskResult(self.display_name, "error", "无法进入集会所")

        main_img = find_and_tap_assembly_card(
            self.nav,
            ["拟态特训", "拟态"],
            verify_fn=self._is_mimic_main,
            card_label="拟态特训",
            swipe_left_first=True,
        )
        if main_img is None:
            cur_asm = self.nav.capture(check_drift=False)
            self.nav.exit_to_hub_or_home("assembly", self.stay_in_hub)
            if self.nav.detect_page(cur_asm) == "assembly":
                return TaskResult(self.display_name, "skipped", "当前集会所未开放「拟态特训」，跳过")
            return TaskResult(self.display_name, "error", "未能进入拟态特训界面(未核验)")

        main_img = self._dismiss_first_visit_guide(main_img)
        self.nav.set_expected_pages({"assembly", "mimic_training"})
        details: List[str] = []

        # 1. Check ended state & pre-claim any already completed 每日目标 rewards
        #    (Dismiss any delayed reward toast from an earlier match before reading 特训点!)
        ended = self._is_event_ended(main_img)
        points_img = main_img
        points_at = time.monotonic()
        pts_info = self._read_main_points(main_img)
        if pts_info is None and not ended:
            self.nav.dismiss_reward_popups(2)
            refreshed = self._ensure_on_mimic_main()
            if refreshed is not None:
                main_img = refreshed
                points_img = refreshed
                points_at = time.monotonic()
                ended = self._is_event_ended(main_img)
                pts_info = self._read_main_points(main_img)
        total_claimed, target_states, modal_ok = self._open_and_claim_daily_targets()
        if total_claimed > 0:
            details.append(f"领每日目标奖{total_claimed}项")
        if ended:
            self.nav.exit_to_hub_or_home("assembly", self.stay_in_hub)
            # 活动结束不代表奖励到账。完整三项目标均为已领或未达成，才无待领奖。
            # 活动已经结束，无论奖励核验结果如何，都不要进入战斗或执行商人操作。
            settled = modal_ok and len(target_states) >= 3 and all(
                state in ("done", "todo") for state in target_states.values()
            )
            if settled:
                details.append("拟态特训活动已结束，任务奖励已核验无待领")
                return TaskResult(self.display_name, "ok", "；".join(details), details=details)
            details.append("拟态特训活动已结束，任务奖励未完整核验或仍有待领")
            return TaskResult(self.display_name, "partial", "；".join(details), details=details,
                              write_checkpoint=False)

        # 2. Spend available 特训点 in 普通模式·<difficulty>
        clears = 0
        rem_pts: Optional[int] = pts_info[0] if pts_info else None
        if rem_pts is None or rem_pts > 0:
            clears, rem_pts, clear_notes = self._run_normal_clears(difficulty, combat_mode, relay_on, relay_slot)
            if clears > 0:
                details.append(f"普通模式·{difficulty}通关{clears}场")
            details.extend(clear_notes)
            if rem_pts == 0:
                points_img = self._ensure_on_mimic_main()
                points_at = time.monotonic()
        recovery_due = None
        if rem_pts == 0:
            text = self.nav.vision.read_text_concat(points_img, roi=self.POINTS_ROI) if points_img is not None else ""
            verified = self.parse_main_training_points(text)
            if verified and verified[0] > 0:
                rem_pts = verified[0]
                details.append(f"复核时特训点已恢复至{rem_pts}")
            else:
                details.append("特训点已清零(0/3)")
                recovery = self.parse_recovery_seconds(text)
                if recovery is None:
                    details.append("恢复时间未读出，稍后复查")
                    recovery = 1800
                recovery_due = points_at + recovery
        elif rem_pts is not None:
            details.append(f"剩余特训点{rem_pts}")

        # 3. Optional Ninja Cabin 云游商人 tasks: share, highest-price auto-sell, and/or daily 1-core sell!
        retained = False
        cores_cleared = True
        need_share = False
        need_sell = False
        need_visit = False
        # 无论是否开启小屋每日目标，先在特训主页领完挑战奖励。离开小屋前不再点特训入口。
        if clears or (do_daily_tasks and not modal_ok) or target_states.get("challenge") == "claimable":
            c0, target_states, modal_ok = self._open_and_claim_daily_targets()
            total_claimed += c0
            if c0:
                details.append(f"战后领每日目标奖{c0}项")
        if do_daily_tasks and modal_ok:
            need_share = target_states.get("share") == "todo"
            need_sell = target_states.get("sell") == "todo"
            need_visit = target_states.get("visit") == "todo"

        if need_share or need_sell or need_visit or auto_sell_highest:
            # Leaving Assembly Hub to visit Ninja Cabin -> cannot stay_in_hub for Assembly!
            self.stay_in_hub = False
            quotes = []
            if need_visit:
                quotes = self._visit_friend_merchants()
                details.append(f"查看好友云游商人{len(quotes)}个")
            # 每日任务只卖一个，不受批量出售底价限制。分享和出售复用自家摊位。
            daily_sale_ok = not need_sell
            if need_sell or need_share:
                if self._open_cabin_merchant() is None:
                    details.append("未能打开自己小屋云游商人")
                else:
                    if need_sell:
                        daily_sale_ok, note = self._sell_one_core()
                        details.append(note)
                    if need_share:
                        shared = self._share_own_merchant()
                        details.append("已分享小屋云游商人" if shared else "分享云游商人未核验")

            # 家族比价可能需要数分钟，先回活动页领取本次完成的任务奖励。
            if need_sell or need_share or need_visit:
                claimed, target_states, modal_ok = self._claim_after_cabin()
                if claimed:
                    details.append(f"领取小屋每日目标奖{claimed}项")

            if auto_sell_highest and daily_sale_ok:
                sold, rem_cores, sell_notes = self._sell_cores_at_highest_price(
                    min_sell_price, friend_quotes=quotes
                )
                cores_cleared = rem_cores == 0
                retained = rem_cores > 0 and any(n.startswith("保留") for n in sell_notes)
                details.extend(sell_notes)
                # 只启用高价出售时，成交也可能顺带完成当天的出售目标。
                if sold > 0 and target_states.get("sell") != "done":
                    claimed, target_states, modal_ok = self._claim_after_cabin()
                    if claimed:
                        details.append(f"出售后领每日目标奖{claimed}项")
            elif auto_sell_highest:
                cores_cleared = False
                details.append("每日单卖未核验，未执行批量出售")

        # 每天轮换三个目标，例：出售、查看三个好友、挑战。缺行绝不判全领。
        required = set(target_states)
        all_targets_done = modal_ok and len(required) >= 3 and all(
            v == "done" for v in target_states.values()
        )
        if all_targets_done:
            details.append("每日目标已全领(已核验)")
        elif do_daily_tasks:
            if not modal_ok or len(required) < 3:
                details.append("每日目标面板未完整核验")
            labels = {"challenge": "挑战", "share": "分享", "visit": "查看好友商人", "sell": "出售"}
            rem_t = sorted(labels.get(k, k) for k in required if target_states[k] != "done")
            if rem_t:
                details.append(f"每日目标待完成:{','.join(rem_t)}")

        if self.stay_in_hub:
            self._ensure_on_mimic_main()
        self.nav.exit_to_hub_or_home("assembly", self.stay_in_hub)

        ok_points = (rem_pts == 0)
        ok_dailies = (not do_daily_tasks) or all_targets_done
        ok_sell = (not auto_sell_highest) or cores_cleared
        if recovery_due is not None:
            seconds = max(0, math.ceil(recovery_due - time.monotonic()))
            details.append(f"特训点复查倒计时{seconds // 3600}小时{seconds // 60 % 60}分{seconds % 60}秒")
        if ok_points and retained and ok_dailies:
            details.append(self.PRICE_RECHECK)
        status = "ok" if (ok_points and ok_dailies and ok_sell) else "partial"
        if not details:
            details.append(f"拟态特训·{difficulty}检查完成")
        return TaskResult(self.display_name, status, "；".join(details), details=details)
