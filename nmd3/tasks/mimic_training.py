"""拟态特训 (Mimic Training) full seasonal activity module.

Live-verified 2026-12-31 on LDPlayer (1280x720):
- Assembly Hall entry: 「拟态特训」 carousel card -> main screen with 「普通模式」 / 「挑战模式」,
  top-right 「任务」 (每日目标) & bottom-right 「特训点 (cur/3)」.
- Normal Mode (普通模式): 入门 / 标准 / 精英 -> live 5-player room list (组队中 x/5 + 「+」 join circles,
  刷新, 1 创建队伍) -> Stage 1 room (准备 -> 取消准备) -> Stage 2 3-boss preview (战斗将在XX秒后开始,
  准备 -> 已准备) -> 3-boss combat (standard Boss HUD, max_seconds=360) -> 胜利 / 获得奖励 / 确定(388,586).
  Challenge failures do NOT deduct 特训点; strictly NEVER taps 「30 重新抽取」 or 「+」 jade purchase!
- Optional Daily Tasks (region.seasonal_configs.拟态特训.do_daily_tasks):
  1. 「成功挑战一次普通模式」 (satisfied by Normal Mode clear above)
  2. 「分享自己小屋的云游商人一次」 (忍者小屋 -> 云游商人 -> 分享 -> in-game icon -> 家族 -> pick 1st -> 分享)
  3. 「在云游商人处出售一个道具」 (忍者小屋 -> 云游商人 -> ONLY 「出售一个」 when 拥有 >= 1, NEVER 「全部出售」!)
  4. Return to 拟态特训 -> 「任务」 (每日目标) and claim all completed x500 β币 rewards with verified 「已领取」.
"""

from __future__ import annotations

import logging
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
    display_name = "拟态特训(普通模式/云游商人每日任务)"
    hub_key = "assembly"
    idempotent = False
    expectations = (
        "仅打配置的普通模式难度(入门/标准/精英)，绝不碰30勾玉重抽或购买特训点",
        "勾选做每日任务时自动分享小屋云游商人、仅出售1个β核心(绝不全部出售)并领取每日目标奖励",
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
    MERCHANT_SHARE_XY = (234, 316)
    MERCHANT_SHARE_INGAME_XY = (865, 567)  # Dark-blue in-game player/clan share icon (NOT QQ/WeChat/Douyin)
    MERCHANT_SHARE_CLAN_TAB_XY = (589, 203)
    MERCHANT_SHARE_FRIEND_TAB_XY = (402, 204)
    MERCHANT_SHARE_FIRST_CARD_XY = (474, 302)
    MERCHANT_SHARE_CONFIRM_XY = (641, 622)
    EVENT_ENDED_KEYWORDS = ("活动已结束", "活动已经结束", "玩法已结束", "已结束领奖")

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
            return True
        if "特训点已清零" not in summary:
            return False
        if bool(self._nt_cfg().get("do_daily_tasks", False)) and "每日目标已全领" not in summary:
            return False
        return True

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

    @classmethod
    def parse_daily_targets(cls, boxes) -> Dict[str, str]:
        """Parse 拟态特训「每日目标」 modal rows -> {'challenge'|'sell'|'share'|'visit': 'done'|'claimable'|'todo'}."""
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
            state = "todo"
            for rb in right_boxes:
                rt = re.sub(r"\s+", "", str(rb.text or ""))
                if any(k in rt for k in ("已领取", "己领取", "已领")):
                    state = "done"
                    break
                if rt in ("领取", "可领取", "领取奖励"):
                    state = "claimable"
                    break
                m = re.search(r"(\d+)/(\d+)", rt)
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
        txt = self.nav.vision.read_text_concat(img, roi=(960, 580, 1265, 695)) or ""
        return self.parse_main_training_points(txt)

    def _read_lobby_points(self, img) -> Optional[int]:
        """Read top-right 特训点 digit next to purple triangle on difficulty lobby.
        Upscaling 3x with black padding makes the tiny ~11x12 white digit (0/1/2/3)
        read reliably where native 1x RapidOCR sometimes drops '2' or '0'.
        """
        if img is not None and hasattr(img, "shape") and len(getattr(img, "shape", ())) >= 2:
            h, w = img.shape[:2]
            if h >= 50 and w >= 980:
                crop = img[6:46, 902:970]
                big = cv2.resize(crop, (0, 0), fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
                big = cv2.copyMakeBorder(big, 16, 16, 24, 24, cv2.BORDER_CONSTANT, value=(0, 0, 0))
                txt_hi = self.nav.vision.read_text_concat(big) or ""
                val = self.parse_lobby_training_points(txt_hi)
                if val is not None:
                    return val
        txt = self.nav.vision.read_text_concat(img, roi=(870, 8, 975, 52)) or ""
        return self.parse_lobby_training_points(txt)

    def _ensure_on_mimic_main(self) -> Optional[object]:
        """Return cleanly from diff select / lobby / modal back to 拟态特训 main screen."""
        for _ in range(5):
            cur = self.nav.capture(check_drift=False)
            if self._is_mimic_main(cur) and not self._is_normal_diff_select(cur) and not self._is_diff_lobby(cur):
                return cur
            if self.nav.detect_page(cur) in ("home", "assembly"):
                return None
            if self._is_normal_diff_select(cur):
                if not self.nav.tap_text(["返回"], roi=(960, 560, 1220, 660), wait=1.0, img=cur, check_drift=False):
                    self.nav.tap(1083, 609, wait=1.0, check_drift=False)
                continue
            mid = self.nav.vision.read_text_concat(cur, roi=(420, 100, 880, 200)) or ""
            if "每日目标" in mid or "增益" in mid:
                xb = self.nav.vision.find_close_x_button(cur, roi=(800, 40, 1260, 240)) or (1128, 98)
                self.nav.tap(xb[0], xb[1], wait=1.0, check_drift=False)
                continue
            self.nav.tap(56, 52, wait=1.3, check_drift=False)
        cur = self.nav.capture(check_drift=False)
        return cur if (self._is_mimic_main(cur) and not self._is_normal_diff_select(cur) and not self._is_diff_lobby(cur)) else None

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
                if after_claimable >= before_claimable and after_done <= before_done:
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
        boxes = self.nav.vision.ocr(final_modal, roi=(180, 160, 1120, 540))
        states = self.parse_daily_targets(boxes)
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
        txt = read_zones_safe(self.nav.vision, img, ((40, 10, 820, 110), (700, 560, 1270, 718)))
        if "创建队伍" in txt and "刷新" in txt:
            return False
        return (
            ("拟态特训" in txt and any(k in txt for k in ("准备", "取消准备", "出发", "点击邀请好友", "发送招募")))
            or ("战斗将在" in txt and any(k in txt for k in ("准备", "已准备")))
        )

    def _join_or_create_room(self, difficulty: str) -> bool:
        """Join an open 组队中 room (preferring 4/5 -> 3/5 -> 2/5 -> 1/5) via '+', or create a room."""
        for refresh_i in range(4):
            self.nav.check_control()
            lob = self.nav.capture(check_drift=False)
            if self._is_mimic_team_room(lob):
                return True
            if not self._is_diff_lobby(lob):
                return False
            # Parse open rooms and prefer highest current member count (< 5) so battle starts quickly!
            boxes = self.nav.vision.ocr(lob, roi=(1020, 180, 1265, 610))
            candidates: List[Tuple[int, int]] = []
            for ry in self.ROOM_ROW_YS:
                row_txt = " ".join(b.text for b in boxes if abs(b.cy - ry) <= 46)
                m = re.search(r"(\d)\s*/\s*5", row_txt)
                if m and int(m.group(1)) < 5:
                    candidates.append((int(m.group(1)), ry))
                elif "组队中" in row_txt:
                    candidates.append((1, ry))
            candidates.sort(key=lambda item: -item[0])

            for cnt, ry in candidates:
                logger.info("[拟态特训-%s] 尝试点击「+」加入公开队伍 (%d/5, y=%d)...", difficulty, cnt, ry)
                self.nav.tap(self.ROOM_JOIN_PLUS_X, ry, wait=1.2, check_drift=False)
                after = self.nav.capture(check_drift=False)
                if self._is_mimic_team_room(after):
                    return True
                mid = self.nav.vision.read_text_concat(after, roi=(240, 180, 1040, 520)) or ""
                if BossRoomHelper.check_abort_reason(mid) == "cap_reached":
                    logger.info("[拟态特训-%s] 检测到特训点不足提示，停止加入。", difficulty)
                    return False

            if refresh_i < 3:
                self.nav.tap(*self.LOBBY_REFRESH_XY, wait=1.4, check_drift=False)

        # Fallback: create our own room (uses 1 特训点 only on win!)
        lob = self.nav.capture(check_drift=False)
        if not self._is_diff_lobby(lob):
            return False
        c_btn = self.nav.vision.find_text(lob, ["创建队伍"], roi=(980, 600, 1265, 710))
        cx, cy = (c_btn.cx, c_btn.cy) if c_btn else self.LOBBY_CREATE_XY
        logger.info("[拟态特训-%s] 公开列表暂无可进房间，点击「创建队伍」(%d, %d)...", difficulty, cx, cy)
        self.nav.tap(cx, cy, wait=1.6, check_drift=False)
        return self._is_mimic_team_room(self.nav.capture(check_drift=False))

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

        while time.monotonic() - room_t0 < wait_limit:
            self.nav.check_control()
            cur = self.nav.adb.screencap_fast() if self.nav.adb is not None else self.nav.capture(check_drift=False)
            page = self.nav.detect_page(cur)
            if page in ("combat_settle", "combat_result"):
                BossRoomHelper.clear_post_battle_and_exit(self.nav, label, save_settlement=False, return_home=False)
                return "settled", "已完成结算"
            if combat._has_bottom_run_controls(cur) or combat._looks_like_active_combat_hud(cur):
                logger.info("[%s] 已进入3-Boss拟态实战，启动自动战斗(%s, 接力=%s)...", label, combat_mode, relay_on)
                settled = combat.run_until_settled(
                    mode=combat_mode,
                    max_seconds=360,
                    allow_free_relay=relay_on,
                    relay_slot=relay_slot,
                    label=label,
                    save_settlement=False,
                )
                BossRoomHelper.clear_post_battle_and_exit(self.nav, label, save_settlement=False, return_home=False)
                return ("settled" if settled else "aborted"), ("战斗正常结算" if settled else "战斗未核验结算")

            hdr = read_zones_safe(self.nav.vision, cur, ((20, 10, 820, 145), (20, 520, 1265, 718)))
            mid = self.nav.vision.read_text_concat(cur, roi=(220, 150, 1060, 520)) or ""
            txt = hdr + "\n" + mid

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
            if "战斗将在" in txt and "特性" in txt:
                if not in_boss_preview:
                    in_boss_preview = True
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
            _, _, last_ready_ts = BossRoomHelper.ensure_ready(self.nav, cur, label, last_ready_ts)
            self.nav.sleep(1.2)

        BossRoomHelper.leave_room(self.nav)
        return "aborted", "房间等待超时已退出"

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
            if pts_before is not None:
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
            after_lob = self._enter_difficulty_lobby(difficulty)
            pts_after = self._read_lobby_points(after_lob) if after_lob is not None else None
            if pts_after is not None:
                remaining = pts_after
            if pts_before is not None and pts_after is not None:
                if pts_after < pts_before:
                    clears += 1
                    consec_fails = 0
                    logger.info("[拟态特训-%s] ✓ 挑战成功！特训点 %d -> %d。", difficulty, pts_before, pts_after)
                else:
                    consec_fails += 1
                    logger.info("[拟态特训-%s] 本场未扣特训点(%d -> %d，挑战失败不扣能量)，累计失败 %d 次。",
                                difficulty, pts_before, pts_after, consec_fails)
                    if consec_fails >= 2:
                        notes.append(f"普通模式·{difficulty}连续挑战失败{consec_fails}次（未消耗特训点），停止重试")
                        break
            else:
                clears += 1
                consec_fails = 0
                if clears >= 3:
                    break

        return clears, remaining, notes

    # ---------- Ninja Cabin 云游商人 daily tasks (share + sell 1) ----------

    def _open_cabin_merchant(self) -> Optional[object]:
        """Go Home -> 忍者小屋 -> 云游商人 and verify the merchant modal opened."""
        self.nav.clear_expected_pages()
        if not self.nav.return_home(max_steps=10):
            return None
        if not self.nav.goto_home_entry("cabin", wait=1.8, expected_pages={"cabin"}):
            return None
        self.nav.sleep(0.8)
        cab = self.nav.capture(check_drift=False)
        m_btn = self.nav.vision.find_text(cab, ["云游商人"], roi=(1080, 480, 1275, 650))
        mx, my = (m_btn.cx, max(500, m_btn.cy - 20)) if m_btn else self.MERCHANT_ICON_XY
        self.nav.tap(mx, my, wait=1.5, check_drift=False)
        modal = self.nav.capture(check_drift=False)
        txt = self.nav.vision.read_text_concat(modal, roi=(200, 70, 960, 640)) or ""
        if "云游商人" in txt and any(k in txt for k in ("今日回收价格", "出售一个", "拥有")):
            return modal
        logger.warning("[拟态特训·云游商人] 点击云游商人后未核验打开弹窗。")
        return None

    def _share_own_merchant(self) -> bool:
        """Inside 云游商人 modal: tap 分享 -> in-game share icon -> 家族 tab -> 1st player -> 分享 -> verify."""
        modal = self.nav.capture(check_drift=False)
        s_btn = self.nav.vision.find_text(modal, ["分享"], roi=(140, 260, 320, 370))
        sx, sy = (s_btn.cx, s_btn.cy) if s_btn else self.MERCHANT_SHARE_XY
        self.nav.tap(sx, sy, wait=1.2, check_drift=False)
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

        # Prefer 家族 tab so we don't spam private friends; fall back to 好友 if 家族 list is empty
        clan_tab = self.nav.vision.find_text(pick, ["家族"], roi=(500, 165, 680, 240))
        self.nav.tap(*( (clan_tab.cx, clan_tab.cy) if clan_tab else self.MERCHANT_SHARE_CLAN_TAB_XY ), wait=0.9, check_drift=False)
        pick = self.nav.capture(check_drift=False)
        cards_txt = self.nav.vision.read_text_concat(pick, roi=(340, 250, 940, 580)) or ""
        if not cards_txt.strip():
            f_tab = self.nav.vision.find_text(pick, ["好友"], roi=(320, 165, 480, 240))
            self.nav.tap(*( (f_tab.cx, f_tab.cy) if f_tab else self.MERCHANT_SHARE_FRIEND_TAB_XY ), wait=0.9, check_drift=False)

        # Select 1st player card (474, 302) -> tap bottom gold 分享 (641, 622)
        self.nav.tap(*self.MERCHANT_SHARE_FIRST_CARD_XY, wait=0.6, check_drift=False)
        confirm = self.nav.vision.find_text(self.nav.capture(check_drift=False), ["分享"], roi=(540, 580, 740, 665))
        cx, cy = (confirm.cx, confirm.cy) if confirm else self.MERCHANT_SHARE_CONFIRM_XY
        self.nav.tap(cx, cy, wait=0.8, check_drift=False)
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
        if sell_btn is None or "全部" in (sell_btn.text or ""):
            return False, "未精确定位到「出售一个」按钮，拒绝盲点防误触全部出售"
        local_roi = (max(0, sell_btn.x1 - 40), max(0, sell_btn.y1 - 25), min(1280, sell_btn.x2 + 40), min(720, sell_btn.y2 + 25))
        if not self.nav.vision.is_safe_non_jade_roi(modal, local_roi, strict_no_jade=True):
            return False, "出售按钮安全校验未通过"
        logger.info("[拟态特训·云游商人] 持有β核心=%d，点击「出售一个」(%d, %d)完成每日任务...", owned_before, sell_btn.cx, sell_btn.cy)
        self.nav.tap(sell_btn.cx, sell_btn.cy, wait=1.1, check_drift=False)
        self.nav.dismiss_reward_popups(2)
        after = self.nav.capture(check_drift=False)
        owned_after = self.parse_merchant_owned(self.nav.vision.read_text_concat(after, roi=(460, 340, 740, 430)) or "")
        if owned_after is not None and owned_after < owned_before:
            logger.info("[拟态特训·云游商人] ✓ 已核验出售1个β核心 (%d -> %d)！", owned_before, owned_after)
            return True, f"出售1个β核心({owned_before}->{owned_after})"
        return False, f"出售后β核心数量未核验减少({owned_before}->{owned_after})"

    # ---------- Main entry ----------

    def run(self) -> TaskResult:
        nt_cfg = self._nt_cfg()
        difficulty = str(nt_cfg.get("difficulty", "精英"))
        if difficulty not in self.DIFFICULTIES:
            difficulty = "精英"
        do_daily_tasks = bool(nt_cfg.get("do_daily_tasks", False))
        combat_mode = str((self.cfg.get("region", {}) or {}).get("combat_mode", "auto"))
        relay_on, relay_slot = self._relay_settings()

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

        self.nav.set_expected_pages({"assembly", "mimic_training"})
        details: List[str] = []

        # 1. Check ended state & pre-claim any already completed 每日目标 rewards
        ended = self._is_event_ended(main_img)
        pts_info = self._read_main_points(main_img)
        total_claimed, target_states, modal_ok = self._open_and_claim_daily_targets()
        if total_claimed > 0:
            details.append(f"领每日目标奖{total_claimed}项")
        if ended:
            self.nav.exit_to_hub_or_home("assembly", self.stay_in_hub)
            details.append("拟态特训活动已结束，已核验任务奖励并安全退出")
            return TaskResult(self.display_name, "ok", "；".join(details), details=details)

        # 2. Spend available 特训点 in 普通模式·<difficulty>
        clears = 0
        rem_pts: Optional[int] = pts_info[0] if pts_info else None
        if rem_pts is None or rem_pts > 0:
            clears, rem_pts, clear_notes = self._run_normal_clears(difficulty, combat_mode, relay_on, relay_slot)
            if clears > 0:
                details.append(f"普通模式·{difficulty}通关{clears}场")
            details.extend(clear_notes)
        if rem_pts == 0:
            details.append("特训点已清零(0/3)")
        elif rem_pts is not None:
            details.append(f"剩余特训点{rem_pts}")

        # 3. Optional 云游商人 daily tasks (share + sell 1 β核心) when do_daily_tasks is checked!
        reclaimed_after_clears = False
        if do_daily_tasks:
            need_share = target_states.get("share") == "todo"
            need_sell = target_states.get("sell") == "todo"
            if not modal_ok:
                c0, target_states, modal_ok = self._open_and_claim_daily_targets()
                total_claimed += c0
                need_share = target_states.get("share") == "todo"
                need_sell = target_states.get("sell") == "todo"
            if need_share or need_sell:
                # Leaving Assembly Hub to visit Ninja Cabin -> cannot stay_in_hub for Assembly!
                self.stay_in_hub = False
                m_img = self._open_cabin_merchant()
                if m_img is not None:
                    if need_share:
                        if self._share_own_merchant():
                            details.append("已分享小屋云游商人")
                        else:
                            details.append("分享云游商人未核验")
                    if need_sell:
                        sold_ok, sold_note = self._sell_one_core()
                        details.append(sold_note)
                else:
                    details.append("未能打开忍者小屋云游商人弹窗")

                # Return to 集会所 -> 拟态特训 to claim the newly completed 每日目标 rewards!
                self.nav.return_home(max_steps=10)
                if self.nav.enter_or_reuse_hub("assembly", wait=1.5, expected_pages={"assembly", "mimic_training"}):
                    re_img = find_and_tap_assembly_card(
                        self.nav, ["拟态特训", "拟态"],
                        verify_fn=self._is_mimic_main, card_label="拟态特训", swipe_left_first=True,
                    )
                    if re_img is not None:
                        c2, target_states, modal_ok = self._open_and_claim_daily_targets()
                        reclaimed_after_clears = True
                        if c2 > 0:
                            total_claimed += c2
                            details.append(f"战后领每日目标奖{c2}项")
        if (clears > 0 or target_states.get("challenge") == "claimable") and not reclaimed_after_clears:
            # Always claim the 「成功挑战一次普通模式」 x500 reward we just earned!
            c2, target_states, modal_ok = self._open_and_claim_daily_targets()
            if c2 > 0:
                total_claimed += c2
                details.append(f"领普通模式每日奖{c2}项")

        all_targets_done = bool(modal_ok and target_states and all(v == "done" for v in target_states.values()))
        if all_targets_done:
            details.append("每日目标已全领(已核验)")
        elif do_daily_tasks and target_states:
            rem_t = [k for k, v in target_states.items() if v != "done"]
            if rem_t:
                details.append(f"每日目标待完成:{','.join(rem_t)}")

        self._ensure_on_mimic_main()
        self.nav.exit_to_hub_or_home("assembly", self.stay_in_hub)

        ok_points = (rem_pts == 0)
        ok_dailies = (not do_daily_tasks) or all_targets_done
        status = "ok" if (ok_points and ok_dailies) else "partial"
        if not details:
            details.append(f"拟态特训·{difficulty}检查完成")
        return TaskResult(self.display_name, status, "；".join(details), details=details)
