"""Clan daily tasks: Free Pray, Clan Boss, Prep Dungeon, Clan War, Abyss.

Verified against live 1280x720 Clan screenshots (e09_clan, e09h_clan_right_real, e09i_clan_boss, e09j_clan_prep, e09l_prep_inner):
- NEVER tap (60, 52) while already in Clan Hall (top-left (88, 62) is the Exit-to-Home icon -> causes enter/exit loop!).
- Verify room/sub-screen entry BEFORE interacting and close any stray clan-member profile popup cleanly without aborting Clan.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta, timezone
from typing import List, Optional

import cv2
import numpy as np

from nmd3.tasks.base import BaseTask, BossRoomHelper, TaskResult, read_zones_safe
from nmd3.core.navigator import GameNavigator
from nmd3.core.squad import squad_slot

logger = logging.getLogger("nmd3.tasks.clan")
CN_TZ = timezone(timedelta(hours=8))
# 深渊冒险是备战副本合法的中转大厅，不等同于备战副本内页。
CLAN_DAILY_PAGES = frozenset({"clan", "clan_pray", "clan_boss", "clan_prep", "abyss_home", "profile"})


def clan_war_verified_complete(summary: str) -> bool:
    """A completed battle or one quiet scan is not proof of all war chests."""
    return ("家族战领箱完成" in summary and "完整复查" in summary and
            not any(k in summary for k in ("未核验","未完成","未能","无法","未参加")))


class ClanDailyTask(BaseTask):
    task_id = "clan_daily"
    display_name = "家族日常(祈福/首领/备战/家族战)"

    def is_enabled(self) -> bool:
        c = self.cfg.get("clan", {})
        if not bool(c.get("enabled", True)):
            return False
        return bool(
            c.get("pray_free", True)
            or c.get("boss_claim_and_run", True)
            or c.get("prep_dungeon", True)
            or c.get("clan_war", True)
            or c.get("abyss_enabled", False)
        )

    def _checkpoint_can_skip(self, record):
        c = self.cfg.get("clan", {})
        summary = record.get("summary", "")
        # Daily hall tasks are independent of the time-gated war and abyss.
        if c.get("pray_free", True) and "免费祈福已完成(已核验" not in summary:
            return False
        if c.get("boss_claim_and_run", True) and "本周首领全部击杀并核验领奖" not in summary:
            return False
        if c.get("prep_dungeon", True) and "备战副本3个模块奖励全部已领取" not in summary:
            return False
        if c.get("clan_war", True) and self._clan_war_schedule_state()[0] == "active" and not self._is_clan_war_done_today():
            return False
        from datetime import datetime, timezone, timedelta
        cn = datetime.now(timezone(timedelta(hours=8)))
        if c.get("abyss_enabled", False) and cn.weekday() == 4 and cn.hour == 20:
            rec = self._checkpoint_store().get_record("_scheduled_abyss_friday", day=self._game_day())
            if not rec and not re.search(r"深渊挑战完成\s+[1-9]\d*\s*场（已结算）", summary):
                return False
        return True

    @staticmethod
    def _has_right_room_blue_portal(img) -> bool:
        """Fast <1ms HSV detector for the vivid neon-blue abyss/prep portal in Clan Right Hall (x=1050..1245, y=300..570).
        S >= 195 strictly separates the electric-blue portal from pale blue UI badges/leaderboards!
        """
        roi = img[300:570, 1050:1245]
        if roi.size == 0:
            return False
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        blue = (hsv[:, :, 0] >= 102) & (hsv[:, :, 0] <= 125) & (hsv[:, :, 1] >= 195) & (hsv[:, :, 2] >= 120)
        return int(blue.sum()) >= 1200

    def _is_clan_hall(self, img) -> bool:
        """True ONLY when in Clan Left or Right Hall (where top-left (88,62) is Exit-to-Home, NOT a sub-screen back arrow!).
        Explicitly excludes Clan sub-screens (家族首领/家族祈福/深渊冒险/备战副本) via tight header+footer+progress ROIs.
        """
        txt = read_zones_safe(
            self.nav.vision,
            img,
            ((60, 10, 560, 140), (140, 400, 860, 560), (40, 555, 1265, 718)),
        )
        if any(
            sub in txt
            for sub in (
                "加入家族",
                "创建家族",
                "申请加入",
                "一键申请",
                "推荐家族",
                "家族首领",
                "本周已完成首领击杀",
                "首领击杀",
                "本周排行",
                "家族祈福",
                "今日已祈福",
                "深渊冒险",
                "深渊挑战",
                "全族进度",
                "个人累计进度",
            )
        ):
            return False
        if self._has_right_room_blue_portal(img):
            return True
        if any(
            k in txt
            for k in ("在线成员", "在线咸员", "家族换装", "家族荣誉", "家族荣老", "家族秧", "家族商店")
        ):
            return True
        if "声望" in txt and any(k in txt for k in ("副本", "已刷新", "巳刷新", "公告", "家族")):
            return True
        return False

    def _is_clan_right_room(self, img) -> bool:
        """True ONLY when in Clan Right Room (must be Clan Hall + blue portal / '首领' lantern / '可挑战')."""
        if not self._is_clan_hall(img):
            return False
        if self._has_right_room_blue_portal(img):
            return True
        return (
            self.nav.vision.has_text(img, ["首领"], roi=(120, 90, 340, 260))
            or self.nav.vision.has_text(img, ["可挑战"], roi=(960, 110, 1265, 340))
        )

    def _dismiss_stray_profile(self, img) -> bool:
        """If tapping near a walking clan member accidentally opened their 个人信息 modal, close it cleanly in place!"""
        if self.nav.detect_page(img) == "profile":
            logger.info("[家族] 误点到走动的家族成员头像，自动关闭个人信息面板...")
            self.nav.tap(1164, 92, wait=0.8)
            return True
        return False

    def _safe_back_to_clan_hall(self, max_taps: int = 2) -> None:
        """Back out of a Clan sub-screen (祈福/首领/深渊冒险/备战副本) to Clan Hall — NEVER taps (60,52) once in Hall!"""
        for _ in range(max_taps):
            cur = self.nav.capture()
            if self._dismiss_stray_profile(cur):
                continue
            if self._is_clan_hall(cur):
                return
            self.nav.tap(60, 52, wait=1.6, jitter=4)

    def _ensure_clan_right_room(self) -> bool:
        """From Clan Left Room (dbg_clan_enter.png), tap exact '>' chevron (1168, 368) / '备战副本' bubble (1085, 365) and VERIFY Right Room."""
        for tap_xy in ((1168, 368), (1085, 365), (1168, 368), (1160, 368)):
            cur = self.nav.capture()
            if self._dismiss_stray_profile(cur):
                cur = self.nav.capture()
            if self._is_clan_right_room(cur):
                return True
            if not self._is_clan_hall(cur):
                self._safe_back_to_clan_hall(2)
                cur = self.nav.capture()
                if self._is_clan_right_room(cur):
                    return True
            if self._is_clan_hall(cur):
                self.nav.tap(tap_xy[0], tap_xy[1], wait=2.2, jitter=3)
        return self._is_clan_right_room(self.nav.capture())

    def _do_clan_pray(self) -> str:
        # Tap exact center of left lottery wheel at (412, 480) (verified on e09c_clan_left.png after zoom settles)
        entered = False
        img = None
        for tap_xy in ((412, 480), (400, 495)):
            self.nav.tap(tap_xy[0], tap_xy[1], wait=1.6)
            img = self.nav.capture()
            if self._dismiss_stray_profile(img):
                continue
            pray_txt = read_zones_safe(self.nav.vision, img, ((60, 10, 520, 125), (140, 565, 480, 710)))
            if any(k in pray_txt for k in ("家族祈福", "今日已祈福", "祈福")):
                entered = True
                break
        if not entered or img is None:
            return "未能进入家族祈福界面"

        area_roi = (150, 575, 470, 705)
        btn_roi = (170, 615, 435, 695)
        txt = self.nav.vision.read_text_concat(img, roi=area_roi)
        has_jade = self.nav.vision.has_jade_icon(img, btn_roi, min_pixels=70)
        extra_jade_prays = int(self.cfg.get("clan", {}).get("pray_jade_count", 0))
        want_free = bool(self.cfg.get("clan", {}).get("pray_free", True))

        def _parse_pray_count(s: str) -> Optional[int]:
            m_p = re.search(r"([0-5O〇o])\s*/\s*5", s or "")
            if not m_p:
                return None
            raw_d = m_p.group(1)
            return 0 if raw_d in ("O", "〇", "o") else int(raw_d)

        cur_pray_cnt = _parse_pray_count(txt)

        # Real count evidence is authoritative. Jade pixels alone could be
        # an unrelated green reward icon or OCR misread; never declare today's
        # free prayer complete solely from a charge-looking button.
        if not want_free:
            msg = "免费祈福已按设置跳过"
        elif cur_pray_cnt is not None and cur_pray_cnt >= 1:
            logger.info("[家族祈福] 已核验今日祈福次数=%d，跳过重复祈福。", cur_pray_cnt)
            msg = "今日免费祈福已完成(已核验跳过勾玉)"
        elif (not has_jade) and (cur_pray_cnt == 0 or "免费" in txt):
            p_box = self.nav.vision.find_text(img, ["祈福", "免费"], roi=btn_roi)
            btn_text = re.sub(r"\s+", "", p_box.text or "") if p_box is not None else ""
            if btn_text not in ("祈福", "免费", "免费祈福") or not self.nav.vision.is_safe_non_jade_roi(img, btn_roi, strict_no_jade=True):
                msg = "免费祈福按钮未核验安全，停止点击"
            else:
                logger.info("[家族祈福] 检测到免费祈福 (%s)，点击 (%d, %d) 执行祈福...", txt, p_box.cx, p_box.cy)
                self.nav.tap(p_box.cx, p_box.cy, wait=5.5)
                self.nav.dismiss_reward_popups(4)
                after_img = self.nav.capture()
                after_txt = self.nav.vision.read_text_concat(after_img, roi=area_roi)
                after_cnt = _parse_pray_count(after_txt)
                if after_cnt is not None and after_cnt >= 1 and (cur_pray_cnt is None or after_cnt > cur_pray_cnt):
                    self.note_progress("clan_free_pray",after_cnt)
                    msg = "免费祈福已完成(已核验)"
                else:
                    msg = f"免费祈福未核验完成(仍为:{after_txt or '空OCR'})"
        else:
            msg = f"未能核验家族祈福状态({txt})，安全跳过勾玉"

        if extra_jade_prays > 0:
            msg += "；严格零勾玉保护已跳过额外祈福"

        self._safe_back_to_clan_hall(1)
        return msg

    @staticmethod
    def _boss_firstclear_red_dot(img) -> bool:
        patch = img[11:35, 1220:1245]
        if not patch.size:
            return False
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        red = ((hsv[:,:,0] <= 10) | (hsv[:,:,0] >= 170)) & (hsv[:,:,1] > 160) & (hsv[:,:,2] > 155)
        return int(red.sum()) >= 65

    def _claim_boss_firstclear_rewards(self, img):
        """Open the upper-right clan-wide first-clear reward, not the personal tier.
        Disaster advances the SAME button to Annihilation; repeat until no red dot.
        Return (verified_claimed_count, verified, fresh_image).
        """
        claimed = 0
        for _ in range(4):
            title = self.nav.vision.read_text_concat(img, roi=(100,5,400,82)) or ""
            if "家族首领" not in title:
                return claimed, False, img
            top = self.nav.vision.read_text_concat(img, roi=(1128,1,1279,100)) or ""
            if not self._boss_firstclear_red_dot(img):
                return claimed, True, img
            if "首领奖励" not in top and "首通" not in top:
                return claimed, False, img
            logger.info("[家族首领] 右上首通宝箱可领取：%s", top)
            self.nav.tap(1200,43,wait=1.1,check_drift=False)
            pop = self.nav.capture(check_drift=False)
            pt = self.nav.vision.read_text_concat(pop,roi=(500,140,790,205)) or ""
            body = self.nav.vision.read_text_concat(pop,roi=(230,290,1050,351)) or ""
            btn = self.nav.vision.find_text(pop,"领取奖励",roi=(500,527,788,610))
            if (("首领奖励" not in pt and "首通" not in pt)
                or "首次通关" not in body or "所有成员" not in body or btn is None):
                logger.warning("[家族首领] 首通奖励弹窗未核验，关闭弹窗后继续个人首领：%s %s",pt,body)
                fx = self.nav._find_close_x(pop) if hasattr(self.nav, "_find_close_x") else None
                if fx is not None:
                    self.nav.tap(fx[0], fx[1], wait=0.7, check_drift=False)
                else:
                    self.nav.tap(150, 150, wait=0.7, check_drift=False)
                return claimed, False, self.nav.capture(check_drift=False)
            if not self.nav.vision.is_safe_non_jade_roi(pop,(500,527,788,610),strict_no_jade=True):
                fx = self.nav._find_close_x(pop) if hasattr(self.nav, "_find_close_x") else None
                self.nav.tap(*(fx or (150, 150)), wait=0.7, check_drift=False)
                return claimed,False,self.nav.capture(check_drift=False)
            self.nav.tap(btn.cx,btn.cy,wait=1.0,check_drift=False)
            self.nav.dismiss_reward_popups(3)
            after = self.nav.capture(check_drift=False)
            nexttop = self.nav.vision.read_text_concat(after,roi=(1128,1,1279,100)) or ""
            aftertitle = self.nav.vision.read_text_concat(after,roi=(100,5,400,82)) or ""
            if "家族首领" not in aftertitle:
                return claimed,False,after
            if self._boss_firstclear_red_dot(after) and (nexttop == top or "首领奖励" not in nexttop):
                logger.warning("[家族首领] 首通宝箱领取后红点未发生可核验变化")
                return claimed,False,after
            claimed += 1
            img = after
            logger.info("[家族首领] 首通宝箱已领取核验：%s；下一入口%s",top,nexttop or "无")
        return claimed, not self._boss_firstclear_red_dot(img), img

    def _do_clan_boss(self) -> str:
        """家族首领连打循环：进首领页 -> 有「领取奖励」先领奖并自动刷新下一难度(如普通→精英) ->
        继续「创建队伍」拉人开打 -> 打完领奖再打下一阶，直到全部击杀或没人来达到重试上限后安全退出。"""
        def _enter_boss_page():
            for _ in range(3):
                cur = self.nav.capture()
                if self._dismiss_stray_profile(cur):
                    continue
                b_txt = read_zones_safe(self.nav.vision, cur, ((60, 10, 520, 125), (150, 470, 860, 680)))
                if any(k in b_txt for k in ("家族首领", "本周已完成首领击杀", "首领击杀", "切换")):
                    return cur
                # If combat exited back into Clan Left Room, move to Clan Right Room first!
                left_txt = self.nav.vision.read_text_concat(cur, roi=(60, 240, 1240, 460))
                if any(k in left_txt for k in ("商品", "已刷新", "祈福")) and "首领" not in left_txt:
                    self._ensure_clan_right_room()
                    continue
                lantern = self.nav.vision.find_text(cur, ["首领"], roi=(120, 90, 460, 260))
                if lantern is not None:
                    self.nav.tap(lantern.cx, lantern.cy, wait=1.8)
                else:
                    self.nav.tap(225, 168, wait=1.8)
            cur = self.nav.capture()
            b_txt = read_zones_safe(self.nav.vision, cur, ((60, 10, 520, 125), (150, 470, 860, 680)))
            if any(k in b_txt for k in ("家族首领", "本周已完成首领击杀", "首领击杀", "切换")):
                return cur
            return None

        claimed_cnt = 0
        fought_cnt = 0
        firstclear_cnt = 0
        fights_without_claim = 0
        stop_note = ""
        # Continue through verified tiers, not a fixed number of operations.
        seen_claimed_tiers = set()
        while True:
            img = _enter_boss_page()
            if img is None:
                stop_note = "未能进入家族首领界面（未核验）"
                break

            n, firstclear_ok, img = self._claim_boss_firstclear_rewards(img)
            firstclear_cnt += n
            if not firstclear_ok:
                logger.warning("[家族首领] 右上首通奖励未核验，继续检查个人首领奖励与挑战。")

            mid_txt = self.nav.vision.read_text_concat(img, roi=(150, 480, 860, 680))

            # 1) 有「领取奖励」先领奖（领完会出现下一难度如 雷龙·精英，立刻继续循环！）
            claim_box = self.nav.vision.find_text(img, ["领取奖励", "领取"], roi=(150, 450, 860, 700))
            if claim_box and "已领取" not in claim_box.text:
                c_roi = (max(0, claim_box.x1 - 50), max(0, claim_box.y1 - 20), min(1280, claim_box.x2 + 50), min(720, claim_box.y2 + 20))
                if self.nav.vision.is_safe_non_jade_roi(img, c_roi, strict_no_jade=self.nav.strict_no_jade):
                    logger.info("[家族首领] 检测到「%s」，点击领取并检查下一难度首领...", claim_box.text)
                    before_tier = self.nav.vision.read_text_concat(img, roi=(550,205,815,275)) or ""
                    normalized_tier = re.sub(r"\s+", "", before_tier)
                    if normalized_tier and normalized_tier in seen_claimed_tiers:
                        stop_note = "首领奖励档位重复（未核验），避免重复挑战"
                        break
                    self.nav.tap(claim_box.cx, claim_box.cy, wait=1.2,check_drift=False)
                    dis_cnt = int(self.nav.dismiss_reward_popups(3) or 0)
                    after = self.nav.capture(check_drift=False)
                    still = self.nav.vision.find_text(after, ["领取奖励", "领取"], roi=(150, 450, 860, 700))
                    after_txt = self.nav.vision.read_text_concat(after, roi=(150, 450, 860, 700))
                    after_title = self.nav.vision.read_text_concat(after,roi=(100,5,400,82)) or ""
                    after_tier = self.nav.vision.read_text_concat(after,roi=(550,205,815,275)) or ""
                    tier_changed = bool(before_tier and after_tier and before_tier != after_tier) or dis_cnt > 0
                    if "家族首领" not in after_title or (still is not None and "已领取" not in still.text
                            and "已领取" not in after_txt and not tier_changed):
                        stop_note = "家族首领奖励点击后未核验领取"
                        break
                    claimed_cnt += 1
                    if normalized_tier:
                        seen_claimed_tiers.add(normalized_tier)
                        self.note_progress("clan_boss_claim",normalized_tier)
                    fights_without_claim = 0
                    continue
                stop_note = "家族首领奖励按钮安全性未核验"
                break

            if "本周已完成首领击杀" in mid_txt:
                stop_note = ("本周首领全部击杀并核验领奖" if firstclear_ok
                             else "本周首领全部击杀，首通宝箱未核验")
                break
            if any(k in mid_txt for k in ("今日已挑战","剩余挑战次数:0","剩余挑战次数：0","未召唤","暂无首领")):
                stop_note = "当前无剩余挑战/召唤次数（未核验全部难度）"
                break

            if fights_without_claim >= 2:
                stop_note = "连续两场首领结算未出现个人领奖（未核验），停止重复挑战"
                break

            # 2) 「创建队伍」拉人开打：打完后继续循环领奖并打下一难度；若没人来达到重试上限则直接结束进入下一模块！
            create_btn = self.nav.vision.find_text(img, "创建队伍", roi=(200, 480, 850, 690))
            if create_btn is not None:
                if self.nav.vision.has_jade_icon(
                        img, (create_btn.x1 - 50, create_btn.y1 - 20,
                              create_btn.x2 + 50, create_btn.y2 + 20)):
                    stop_note = "创建队伍按钮附近检出勾玉，跳过"
                    break
                logger.info("[家族首领] 点击创建队伍（第%d阶），防御式进入首领房...", fought_cnt + 1)
                self.nav.clear_expected_pages()
                self.nav.tap(create_btn.cx, create_btn.cy, wait=2.5, check_drift=False)
                outcome = self._handle_clan_boss_room()
                self.nav.set_expected_pages(CLAN_DAILY_PAGES)
                if outcome == "fought":
                    fought_cnt += 1
                    fights_without_claim += 1
                    logger.info("[家族首领] 第%d阶首领战斗结束，返回首领页领奖并检查下一难度...", fought_cnt)
                    continue
                if outcome.startswith("wait_timeout"):
                    stop_note = f"招募达重试上限({outcome.split(':', 1)[-1]})已退房（未完成）"
                    break
                stop_note = f"创建队伍后{outcome}（未核验）"
                break

            # 3) Direct challenge button fallback
            btn = None
            for cand in self.nav.vision.find_all_text(img, ["开始挑战", "挑战", "进入"], roi=(200, 480, 850, 690)):
                if not any(bad in cand.text for bad in ("次数", "时间", "记录", "排行", "已挑战")):
                    btn = cand
                    break
            if btn and not self.nav.vision.has_jade_icon(img, (btn.x1 - 50, btn.y1 - 20, btn.x2 + 50, btn.y2 + 20)):
                self.nav.clear_expected_pages()
                self.nav.tap(btn.cx, btn.cy, wait=3.0, check_drift=False)
                settled = self.combat.run_until_settled(mode="auto", max_seconds=150, label="家族首领")
                self.nav.set_expected_pages(CLAN_DAILY_PAGES)
                if settled:
                    fought_cnt += 1
                    fights_without_claim += 1
                    continue
                stop_note = "自动战斗未正常结算（未核验）"
                break

            # 实机：雷龙困难/12只召唤门槛未达时无挑战按钮，并非漏点或所有难度完成。
            gate_txt = self.nav.vision.read_text_concat(img, roi=(560, 350, 862, 450))
            if "可以召唤" in gate_txt and "累计达到" in gate_txt:
                stop_note = "下一难度尚未达到家族召唤门槛，等待族员推进（未全部完成）"
            else:
                stop_note = "无领取/挑战/创建队伍入口（未核验全部难度）"
            break

        self._safe_back_to_clan_hall(2)
        parts = []
        if fought_cnt:
            parts.append(f"连打首领{fought_cnt}场")
        if claimed_cnt:
            parts.append(f"领取首领奖励{claimed_cnt}次")
        if firstclear_cnt:
            parts.append(f"领取家族首通宝箱{firstclear_cnt}次")
        if stop_note:
            parts.append(stop_note)
        return "家族首领：" + "，".join(parts) if parts else "家族首领已检查"

    def _invite_clan_members_and_chat(self, room_img) -> tuple[int, bool]:
        """Inside 家族Boss room: click an empty '+ 点击邀请族员' slot to open right drawer ->
        1) On '邀请族员' tab, invite online clan members (strictly skip '离线'/'已邀请'/'战斗中');
        2) Switch to '聊天' tab and tap yellow '发送消息' to broadcast into Family Chat;
        3) Close right drawer by tapping left captain area so the bottom-right Start button is visible.
        Returns (online_invited_count, chat_broadcast_sent).
        """
        invited_cnt = 0
        chat_sent = False

        # Open right drawer if not already open (tabs '邀请族员' & '聊天' at y=55..135, x=800..1265)
        drawer_img = room_img
        if not self.nav.vision.has_text(drawer_img, ["邀请族员", "聊天"], roi=(800, 50, 1265, 150)):
            slot = self.nav.vision.find_text(drawer_img, ["点击邀请族员", "邀请族员"], roi=(200, 180, 1250, 580))
            if slot is None:
                return 0, False
            self.nav.tap(slot.cx, max(200, slot.cy - 20), wait=1.2, check_drift=False)
            drawer_img = self.nav.capture(handle_interrupts=False, check_drift=False)
            if not self.nav.vision.has_text(drawer_img, ["邀请族员", "聊天"], roi=(800, 50, 1265, 150)):
                return 0, False

        # 1) Invite ALL online members on '邀请族员' tab using slow, zero-fling overlapping drags
        #    (live layout cb_exp_1_invite_tab.png: 6 full rows visible y=102..708, ~101px/row;
        #     dragging dy=250px over 1100ms with humanize=False kills ScrollRect momentum so ~3.5 rows
        #     overlap between pages and ZERO online clanmates are ever skipped!).
        inv_tab = self.nav.vision.find_text(drawer_img, ["邀请族员"], roi=(800, 40, 1020, 150))
        if inv_tab is not None and self.nav.vision.has_text(drawer_img, ["发送消息", "忍阶限制"], roi=(820, 340, 1265, 650)):
            self.nav.tap(inv_tab.cx, inv_tab.cy, wait=0.9, check_drift=False)
            drawer_img = self.nav.capture(handle_interrupts=False, check_drift=False)

        pages_scanned = 0
        for page_idx in range(18):
            if not self.nav.vision.has_text(drawer_img, ["邀请族员", "聊天"], roi=(800, 40, 1265, 150)):
                break
            pages_scanned += 1
            right_boxes = sorted(
                self.nav.vision.ocr(drawer_img, roi=(1110, 102, 1275, 705)),
                key=lambda bx: bx.cy,
            )
            has_offline = any("离线" in (b.text or "") for b in right_boxes)
            for b in right_boxes:
                # Skip partially clipped sliver buttons at top/bottom edge — the gentle overlap drag brings them fully on screen!
                if b.cy < 115 or b.cy > 695:
                    continue
                bt = re.sub(r"\s+", "", b.text or "")
                if any(ch.isdigit() for ch in bt):
                    continue
                if bt in ("邀请", "组队邀请") or (
                    "邀请" in bt and not any(bad in bt for bad in ("已邀请", "己邀请", "离线", "不可", "中", "冷却", "秒"))
                ):
                    self.nav.tap(b.cx, b.cy, wait=0.50, jitter=3, check_drift=False)
                    invited_cnt += 1
                    if invited_cnt >= 50:
                        break
            if invited_cnt >= 50 or has_offline or page_idx == 17:
                break
            prev_list = drawer_img
            # Gentle steady drag: 250px (~2.45 rows) over 1100ms -> near-zero inertia, 3.5-row overlap!
            self.nav.swipe(1040, 560, 1040, 310, ms=1100, wait=0.65, humanize=False, check_drift=False)
            drawer_img = self.nav.capture(handle_interrupts=False, check_drift=False)
            if self.nav.vision.screen_diff(prev_list, drawer_img, roi=(820, 115, 1270, 695)) < 1.2:
                break
        if pages_scanned > 1:
            logger.info("[家族首领] 缓速翻页扫描 %d 屏（重叠防漏滑），累计点击邀请 %d 人。", pages_scanned, invited_cnt)

        # 2) Switch to '聊天' tab and tap yellow '发送消息' to broadcast Boss invite to Family Chat!
        chat_tab = self.nav.vision.find_text(drawer_img, ["聊天"], roi=(950, 40, 1265, 150))
        if chat_tab is not None:
            self.nav.tap(chat_tab.cx, chat_tab.cy, wait=0.9, check_drift=False)
            chat_img = self.nav.capture(handle_interrupts=False, check_drift=False)
            send_btn = self.nav.vision.find_text(chat_img, ["发送消息", "发送"], roi=(860, 480, 1255, 665))
            if send_btn is not None:
                self.nav.tap(send_btn.cx, send_btn.cy, wait=0.8, check_drift=False)
                chat_sent = True

        # 3) Close right drawer cleanly by tapping left captain card area so bottom-right Start button is uncovered
        self.nav.tap(140, 380, wait=0.7, check_drift=False)
        return invited_cnt, chat_sent

    def _leave_clan_boss_room(self) -> None:
        """Exit 家族Boss room via unified BossRoomHelper.leave_room()."""
        BossRoomHelper.leave_room(self.nav)

    def _handle_clan_boss_room(self) -> str:
        """创建家族首领队伍后的完整招募与开战流程：
        1) 进房后点「点击邀请族员」-> 邀请在线族员 + 切「聊天」点「发送消息」喊家族车；
        2) 按配置的等待时长(clan.boss_wait_seconds，默认90s)耐心等待族员加入与准备，期间每25s补发一次家族聊天；
        3) 无论该首领要求2/3/5人，只要右下角亮起「开始战斗/开始挑战/开始/出发」立即开打并自动战斗至结算；
        4) 等待超时仍未凑齐/未开战时，才点击返回安全退房。"""
        import time as _time

        clan_cfg = self.cfg.get("clan", {})
        wait_budget = max(30, int(clan_cfg.get("boss_wait_seconds", 90)))
        recruit_attempts = max(1, min(10, int(clan_cfg.get("boss_recruit_attempts", 3))))
        t0 = _time.time()
        fought = False
        unknown_streak = 0
        start_taps = 0
        started_ts = 0.0
        loading_logged = False
        last_broadcast_ts = 0.0
        broadcast_count = 0
        total_invited = 0
        initial_empty_slots: Optional[int] = None

        while _time.time() - t0 < (wait_budget + 260):
            img = self.nav.capture(handle_interrupts=False, check_drift=False)
            txt = read_zones_safe(
                self.nav.vision, img,
                ((0, 0, 1280, 240), (0, 240, 1280, 480), (0, 480, 1280, 720)),
            )
            t = re.sub(r"\s+", "", txt)
            if fought and (
                self._is_clan_hall(img)
                or any(k in t for k in ("本周已完成首领击杀", "首领击杀", "领取奖励", "今日已挑战", "剩余挑战次数:0", "剩余挑战次数：0"))
                or ("家族首领" in t and "创建队伍" in t)
            ):
                return "fought"
            if "家族首领" in t and "创建队伍" in t:
                return "未能进入房间"
            if GameNavigator.looks_like_payment_request_text(t):
                self.nav.save_shot(img, "clan_boss_room_purchase_guard", subfolder="errors")
                if GameNavigator.looks_like_recharge_shop_text(t):
                    self.nav.close_verified_recharge_page(img,t)
                else:
                    self.nav.tap_text(["取消", "关闭", "返回"], roi=(260, 390, 1020, 650),
                                      wait=1.2, img=img, exact=True, check_drift=False)
                return "遇购买/消耗弹窗已拒绝"
            if BossRoomHelper.is_settlement_screen("", t):
                fought = True
                unknown_streak = 0
                self.nav.save_shot(img, "clan_boss_room_settlement")
                if not self.nav.tap_text(["确定", "关闭", "返回", "继续"],
                                         roi=(160, 420, 1240, 718), wait=1.4,
                                         img=img, check_drift=False):
                    self.nav.tap(640, 668, wait=1.4, check_drift=False)
                continue

            # 1. Check whether still in 家族Boss waiting room FIRST (unified BossRoomHelper — NEVER let HUD hijack room!)
            in_room = BossRoomHelper.is_team_room(t, t)

            # 2. Check clickable Start button in bottom-right (enabled once 2/3/5 required teammates are ready!)
            #    Ignore gray/disabled Start buttons (mean HSV saturation < 55) so recruitment proceeds cleanly!
            start_btn = None
            if not any(wait_k in t for wait_k in ("未就绪", "至少需要", "队员未准备", "人数不足")):
                for b in self.nav.vision.ocr(img, roi=(880, 560, 1275, 715)):
                    bt = re.sub(r"\s+", "", b.text or "")
                    if bt in ("开始挑战", "开始战斗", "开始", "出战", "确认出战", "出发"):
                        sp = img[max(0, b.y1 - 12):min(720, b.y2 + 12), max(0, b.x1 - 24):min(1280, b.x2 + 24)]
                        if sp.size > 0 and float(cv2.cvtColor(sp, cv2.COLOR_BGR2HSV)[:, :, 1].mean()) < 55.0:
                            continue
                        start_btn = b
                        break
            if start_btn is not None:
                unknown_streak = 0
                roi = (max(0, start_btn.x1 - 45), max(0, start_btn.y1 - 20),
                       min(1280, start_btn.x2 + 45), min(720, start_btn.y2 + 20))
                if not self.nav.vision.is_safe_non_jade_roi(
                        img, roi, strict_no_jade=self.nav.strict_no_jade):
                    return "开始按钮附近检出勾玉"
                start_taps += 1
                if start_taps > 4 and broadcast_count > 0:
                    self._leave_clan_boss_room()
                    return "开始按钮多次点击未进战斗已离开"
                if start_taps <= 4:
                    logger.info("[家族首领] 人数已达标且就绪！点击开始按钮「%s」(%d, %d)...", start_btn.text, start_btn.cx, start_btn.cy)
                    started_ts = _time.time()
                    loading_logged = False
                    self.nav.tap(start_btn.cx, start_btn.cy, wait=2.5, jitter=3, check_drift=False)
                    continue

            # 3. In Clan Boss waiting room: invite online clanmates & broadcast to Family Chat;
            #    run up to clan.boss_recruit_attempts waves (default 3); if still short after final wave, leave cleanly!
            if in_room:
                unknown_streak = 0
                now_ts = _time.time()
                elapsed = now_ts - t0
                empty_slots = len(self.nav.vision.find_all_text(img, ["点击邀请族员"], roi=(180, 180, 1265, 580)))
                if initial_empty_slots is None and empty_slots > 0:
                    initial_empty_slots = empty_slots
                teammate_joined = initial_empty_slots is not None and empty_slots < initial_empty_slots

                # Recruit wave 1 immediately + subsequent waves every 18s (up to user-configured boss_recruit_attempts)
                wave_gap = 20.0 if teammate_joined else 16.0
                if broadcast_count < recruit_attempts and (last_broadcast_ts == 0.0 or (now_ts - last_broadcast_ts) >= wave_gap):
                    inv_n, chat_ok = self._invite_clan_members_and_chat(img)
                    total_invited += inv_n
                    broadcast_count += 1
                    last_broadcast_ts = _time.time()
                    logger.info(
                        "[家族首领] 第%d/%d遍尝试拉人：邀请在线族员 %d 人，家族聊天发送=%s（已等 %.0f/%ds）...",
                        broadcast_count, recruit_attempts, inv_n, chat_ok, elapsed, wait_budget,
                    )
                    continue

                # Once all configured recruit attempts finished (+ 15s grace for last wave), exit promptly if nobody joined!
                effective_limit = (wait_budget + 30) if teammate_joined else max(wait_budget, recruit_attempts * 20 + 15)
                attempts_exhausted = (not teammate_joined) and broadcast_count >= recruit_attempts and (now_ts - last_broadcast_ts) >= 15.0
                if attempts_exhausted or elapsed >= effective_limit:
                    logger.info(
                        "[家族首领] 已尝试拉人 %d/%d 遍（邀请在线族员 %d 人）仍未凑齐开战人数（已等 %.0fs），安全退房继续执行下个模块。",
                        broadcast_count, recruit_attempts, total_invited, elapsed,
                    )
                    self._leave_clan_boss_room()
                    return f"wait_timeout:已尝试拉人{broadcast_count}/{recruit_attempts}遍仍未凑齐人数(已邀{total_invited}人/等{int(elapsed)}s)"

                self.nav.sleep(2.5)
                continue

            # 4. Co-op Boss loading screen ('0% 0%' player cards on black screen / 载入中 / post-start black fade) -> NEVER bail out!
            recent_start = started_ts > 0.0 and (_time.time() - started_ts) < 35.0
            if BossRoomHelper.is_loading_screen(img, t, allow_black_fade=recent_start):
                unknown_streak = 0
                if not loading_logged:
                    loading_logged = True
                    logger.info("[家族首领] 检测到联机加载画面，耐心等待进图自动战斗...")
                self.nav.sleep(1.5)
                continue

            # 5. Only check active combat HUD when NOT inside the team waiting room!
            hud_check = getattr(self.combat, "_looks_like_active_combat_hud", None)
            if hud_check is not None and hud_check(img):
                unknown_streak = 0
                loading_logged = False
                logger.info("[家族首领] 已进入战斗，自动战斗打完...")
                if self.combat.run_until_settled(mode="auto", max_seconds=240, label="家族首领"):
                    fought = True
                continue

            if any(k in t for k in ("队伍", "首领")):
                unknown_streak = 0
                self.nav.sleep(2.5)
                continue
            unknown_streak += 1
            if unknown_streak == 1:
                self.nav.save_shot(img, "clan_boss_room_unknown", subfolder="errors")
            # Allow extra grace right after clicking Start (loading fade / Boss intro cutscene)
            max_unknown = 16 if (started_ts > 0.0 and (_time.time() - started_ts) < 40.0) else 6
            if unknown_streak >= max_unknown:
                self._leave_clan_boss_room()
                return "房内未识别画面已离开"
            self.nav.sleep(2.0)
        self._leave_clan_boss_room()
        return f"wait_timeout:等待{wait_budget}秒超时"

    # Bottom module cards on the 备战副本 page (2026-12-17 screenshots):
    # 模块名按周轮换(2026-12-21: 消灭河豚/收集礼带/守护春日祭; 旧: 消灭蝙蝠/切西瓜/收集金币)
    # at fixed slots; tapping a card selects it
    # and the top panel (progress / 奖励入口 / 挑战) switches to that module.
    PREP_MODULE_SLOTS = ((285, 620), (660, 620), (1030, 620))

    @staticmethod
    def _parse_prep_reward_status(txt: str) -> tuple[int, int, bool]:
        """Parse 奖励信息 popup text -> (rows, claimed_rows, all_claimed).

        Each reward tier row shows 'cur/target' plus 已领取 when claimed
        (e.g. '200/200 已领取', '400/400 已领取'). A module is complete ONLY
        when every tier row is 已领取 — personal progress alone (e.g. 400 on
        one module) says nothing about the other modules.
        """
        t = re.sub(r"\s+", " ", txt or "")  # keep spaces: deleting them merges 0/200 0/400 into 0/2000/400
        pairs = list(re.finditer(r"(\d+)\s*/\s*(\d+)", t))
        rows = len(pairs)
        claimed = 0
        for i, pair in enumerate(pairs):
            end = pairs[i + 1].start() if i + 1 < rows else len(t)
            cur, target = map(int, pair.groups())
            if target > 0 and cur >= target and "已领取" in t[pair.end():end]:
                claimed += 1
        # All three known prep maps have exactly two distinct reward thresholds.
        # OCR losing a row or duplicating a row must never turn partial into complete.
        targets = {int(pair.group(2)) for pair in pairs}
        complete = rows == 2 and len(targets) == 2 and claimed == 2
        return rows, claimed, complete

    @staticmethod
    def _prep_progress_signature(txt: str) -> tuple[tuple[int, int], ...]:
        """Compare only actual personal reward progress; ignore OCR label/color noise."""
        pairs = re.findall(r"(\d+)\s*/\s*(\d+)", txt or "")
        return tuple(sorted((int(cur), int(target)) for cur, target in pairs if int(target) > 0))

    def _is_prep_page(self, img) -> bool:
        txt = read_zones_safe(self.nav.vision, img, ((60, 10, 560, 125), (140, 390, 700, 500)))
        return any(k in txt for k in ("全族进度", "个人累计进度", "备战排行", "奖励入口"))

    def _enter_prep_page(self):
        """Clan Right Room -> blue portal (深渊冒险) -> 备战副本 inner page.
        Returns the prep-page image, or None."""
        if not self._ensure_clan_right_room():
            return None
        in_abyss = False
        img = None
        for tap_xy in ((1145, 435), (1150, 228), (1135, 455)):
            self.nav.tap(tap_xy[0], tap_xy[1], wait=2.1, jitter=6)
            img = self.nav.capture()
            if self._dismiss_stray_profile(img):
                continue
            if self._is_prep_page(img):
                return img
            abyss_txt = read_zones_safe(self.nav.vision, img, ((60, 10, 560, 125), (180, 480, 1100, 660)))
            if any(k in abyss_txt for k in ("深渊冒险", "深渊挑战", "当前备战祝福", "深渊卡牌", "深渊积分")):
                in_abyss = True
                break
        if not in_abyss or img is None:
            return None
        for _ in range(2):
            if not self.nav.tap_text("备战副本", roi=(240, 500, 580, 635), wait=1.6, img=img):
                self.nav.tap(410, 560, wait=1.6)
            img = self.nav.capture()
            if self._is_prep_page(img):
                return img
        return None

    def _open_prep_rewards(self, img):
        """Tap 奖励入口 (gift box ~ (475,445)) and return popup image or None."""
        for tap_xy in ((500, 445), (475, 440), (560, 445)):
            self.nav.tap(tap_xy[0], tap_xy[1], wait=1.2)
            pop = self.nav.capture()
            txt = self.nav.vision.read_text_concat(pop, roi=(260, 200, 1040, 560))
            if "奖励信息" in txt or self._parse_prep_reward_status(txt)[0] > 0:
                return pop, txt
        return None, ""

    def _close_prep_rewards(self) -> None:
        # Live 2026-12-27 reward popup X center (985, 200).
        self.nav.tap(985, 200, wait=0.8)

    def _do_prep_dungeon(self) -> str:
        """备战副本: for EACH of the 3 modules, open 奖励入口 and verify every
        reward tier is 已领取; claim claimable tiers, otherwise tap 挑战 and
        fight, then re-check — exit only when all 3 modules are fully claimed
        (user-verified flow 2026-12-17)."""
        img = self._enter_prep_page()
        if img is None:
            self._safe_back_to_clan_hall(2)
            return "未能进入备战副本界面"

        try:
            no_progress_limit = max(1,min(5,int(self.cfg.get("clan",{}).get("prep_no_progress_rounds",2))))
        except (TypeError,ValueError):
            no_progress_limit = 2
        summaries: List[str] = []
        all_done = True

        for slot_idx, (card_x, card_y) in enumerate(self.PREP_MODULE_SLOTS):
            module_done = False
            challenges = 0
            seen_progress = set()
            seen_claim_states = set()
            stagnant = 0
            while True:
                cur = self.nav.capture(check_drift=False)
                if not self._is_prep_page(cur):
                    # Combat settlement may land on abyss/hall: re-enter prep page.
                    cur = self._enter_prep_page()
                    if cur is None:
                        summaries.append(f"模块{slot_idx + 1}未能回到备战副本页")
                        all_done = False
                        break
                # Select this module card, read its name from the top panel.
                self.nav.tap(card_x, card_y, wait=1.0)
                cur = self.nav.capture(check_drift=False)
                name = self.nav.vision.read_text_concat(cur, roi=(235, 105, 450, 170)).strip() or f"模块{slot_idx + 1}"

                pop, pop_txt = self._open_prep_rewards(cur)
                if pop is None:
                    logger.warning("[备战副本] %s 未能打开奖励入口。", name)
                    summaries.append(f"{name}奖励入口未打开(未核验)")
                    all_done = False
                    break
                rows, claimed, complete = self._parse_prep_reward_status(pop_txt)
                logger.info("[备战副本] %s 奖励核验: %d/%d 档已领取，实际进度=%s",
                            name, claimed, rows, self._prep_progress_signature(pop_txt))
                if complete:
                    self._close_prep_rewards()
                    summaries.append(f"{name}奖励全部已领取")
                    module_done = True
                    break

                initial_claim_state = (rows, claimed, self._prep_progress_signature(pop_txt))
                # Claim ONLY genuinely unlocked tiers (yellow/gold button + progress cur >= req);
                # NEVER click disabled GRAY 「领取」 buttons (e.g. 0/70, 0/130) — close & go fight 「挑战」!
                claimed_in_popup = 0
                for _claim_i in range(5):
                    claim_btn = None
                    for b in self.nav.vision.find_all_text(pop, ["领取"], roi=(600, 240, 1020, 540)):
                        if any(bad in b.text for bad in ("已领取", "己领取", "已领", "不可领取", "未领取", "无法领取", "未达成")):
                            continue
                        # 1) 按钮颜色核验：未达成时「领取」是灰底(低饱和度 S<65)，可领取时为高亮黄/橙底
                        bp = pop[max(0, b.y1 - 10):min(720, b.y2 + 10), max(0, b.x1 - 28):min(1280, b.x2 + 28)]
                        if bp.size > 0:
                            bhsv = cv2.cvtColor(bp, cv2.COLOR_BGR2HSV)
                            if float(bhsv[:, :, 1].mean()) < 65.0:
                                continue
                        # 2) 同行进度分数核验：0/70、0/130 (cur < req) 或进度读不到绝不点击！
                        row_txt = self.nav.vision.read_text_concat(
                            pop, roi=(360, max(200, b.y1 - 18), max(380, b.x1 - 5), min(560, b.y2 + 18))
                        )
                        m_prog = re.search(r"(\d+)\s*/\s*(\d+)", row_txt)
                        if not m_prog or int(m_prog.group(1)) < int(m_prog.group(2)):
                            continue
                        claim_btn = b
                        break
                    if claim_btn is None:
                        break
                    logger.info("[备战副本] %s 有可领取奖励档，点击领取...", name)
                    prev_claimed = claimed
                    self.nav.tap(claim_btn.cx, claim_btn.cy, wait=1.2)
                    pop_dis = self.nav.dismiss_reward_popups(2)
                    pop = self.nav.capture(check_drift=False)
                    pop_txt = self.nav.vision.read_text_concat(pop, roi=(260, 200, 1040, 560))
                    rows, claimed, complete = self._parse_prep_reward_status(pop_txt)
                    if claimed > prev_claimed or pop_dis > 0:
                        claimed_in_popup += 1
                    else:
                        break
                    if complete:
                        break
                if complete:
                    self._close_prep_rewards()
                    summaries.append(f"{name}奖励全部已领取")
                    module_done = True
                    break
                if claimed_in_popup > 0:
                    self._close_prep_rewards()
                    if initial_claim_state in seen_claim_states:
                        summaries.append(f"{name}领奖状态反复出现（未核验）")
                        all_done = False
                        break
                    seen_claim_states.add(initial_claim_state)
                    self.note_progress("clan_prep_claim",(slot_idx,rows,claimed,self._prep_progress_signature(pop_txt)))
                    continue

                # Progress incomplete -> close popup and challenge.
                self._close_prep_rewards()
                # Stagnation guard: same progress signature after a fight = stuck.
                sig = self._prep_progress_signature(pop_txt)
                if not sig:
                    summaries.append(f"{name}个人贡献进度未核验，停止重复挑战")
                    all_done = False
                    break
                if (sig,claimed) in seen_progress:
                    stagnant += 1
                    if stagnant >= no_progress_limit:
                        summaries.append(f"{name}实际贡献连续无变化停止({claimed}/{rows}档已领取，{sig})")
                        all_done = False
                        break
                else:
                    stagnant = 0
                    seen_progress.add((sig,claimed))
                    self.note_progress("clan_prep",(slot_idx,sig,claimed))

                cur = self.nav.capture(check_drift=False)
                btn = self.nav.vision.find_text(cur, "挑战", roi=(880, 420, 1230, 560))
                if btn is None:
                    logger.warning("[备战副本] %s 未找到「挑战」按钮。", name)
                    summaries.append(f"{name}未找到挑战按钮(未核验)")
                    all_done = False
                    break
                challenges += 1
                logger.info("[备战副本] %s 奖励未领满，点击挑战（第%d次）...", name, challenges)
                timed_route = None
                if "蝙蝠" in name and self.cfg.get("clan", {}).get("prep_bats_timed_route", True):
                    try:
                        from nmd3.tasks.prep_bats_route import BatsTimedRoute
                        candidate = BatsTimedRoute()
                        if (candidate.matches_loadout(cur) and
                                getattr(self.nav.adb, "actual_w", 0) == 1280 and
                                getattr(self.nav.adb, "actual_h", 0) == 720 and
                                hasattr(self.nav.adb, "precise_route_tap")):
                            timed_route = candidate
                        else:
                            logger.info("[备战副本] 蝙蝠定时路线阵容/分辨率不匹配，保留原跑法")
                    except (OSError, ValueError, AttributeError) as exc:
                        logger.warning("[备战副本] 定时路线不可用：%s", exc)
                self.nav.clear_expected_pages()
                self.nav.tap(btn.cx, btn.cy, wait=0.15 if timed_route else 3.0, check_drift=False)
                if timed_route is not None:
                    try:
                        timed_route.play(self.nav)
                    except (RuntimeError, OSError) as exc:
                        # Do not fall back to taps mid-round after a failed timed input.
                        logger.warning("[备战副本] 路线输入中止，等待无接力结算：%s", exc)
                settled = self.combat.run_until_settled(
                    mode="idle" if timed_route else "auto", max_seconds=60 if timed_route else 150,
                    allow_free_relay=False, allow_paid_relay=False, relay_slot=0,
                    label=f"家族备战副本-{name}",
                )
                self.nav.set_expected_pages(CLAN_DAILY_PAGES)
                if not settled:
                    self.nav.save_shot(self.nav.capture(check_drift=False), "prep_settlement_unverified", subfolder="errors")
                    summaries.append(f"{name}挑战结算未核验，停止全部备战挑战")
                    # A combat/result overlay is not a prep menu. Do not select
                    # another card or blindly tap back until the outer home gate.
                    return f"备战副本未全部完成（{'；'.join(summaries)}）"
                self.nav.dismiss_reward_popups(2)
            if not module_done:
                all_done = False

        self._safe_back_to_clan_hall(2)
        summary = "；".join(summaries) if summaries else "备战副本已检查"
        if all_done:
            return f"备战副本3个模块奖励全部已领取（{summary}）"
        return f"备战副本未全部完成（{summary}）"

    # ---------- 家族战领宝箱（2026-12-20 周日晚全程实测） ----------
    # 宝箱是图标没文字：单场宝箱在卡片左下角（中心 x≈215）+黄色「剩余时间」
    # 横幅，领取窗口 10 分钟；全部结束顶部总结区有银灰宝箱+「家族战奖励」，
    # 窗口约 3 小时。外观至少三种（红/深棕/银灰），单模板必漏，必须多模板。
    # 半分辨率灰度 NCC 实测：真阳性 ≥0.82，负例 ≤0.59，阈值取 0.80。
    CLAN_WAR_CHEST_TEMPLATES = (
        "clan_war_chest_red",
        "clan_war_chest_brown",
        "clan_war_chest_summary",
    )
    CLAN_WAR_CHEST_THRESHOLD = 0.80
    CLAN_WAR_BATTLE_NAMES = (
        "先锋战", "副将战", "主将战", "团队战", "王牌对战", "终极头目战",
    )

    @staticmethod
    def _parse_clan_war_countdown(txt: str) -> int | None:
        """解析「剩余时间 9分钟38秒 / 领取倒计时 2小时40分 / 准备阶段 3分43秒
        后结束」等倒计时为总秒数；无倒计时返回 None。"""
        t = re.sub(r"\s+", "", txt or "")
        m = re.search(
            r"(?:剩余时间|领取倒计时|准备阶段|参战阶段|提交成绩阶段|距离下场比赛开始还有)"
            r"(?:(\d+)小时)?(?:(\d+)分(?:钟)?)?(?:(\d+)秒)?",
            t,
        )
        if not m or not any(m.groups()):
            return None
        h, mi, s = (int(g) if g else 0 for g in m.groups())
        return h * 3600 + mi * 60 + s

    @staticmethod
    def _classify_clan_war_text(txt: str) -> set:
        """家族战页面文案 -> 状态标志集合（纯逻辑，可离线测）。

        标志：hall(家族战大厅) / list(在列表页) / preparing / running /
        settling(结算过渡) / not_started / finished / summary(总结区) /
        summary_claimed / chest_banner(剩余时间横幅) / reward_popup。

        2026-12-20 21:57 实测：主界面点「家族战」先落到大厅页（顶部
        赛季积分/胜率/最近对战 + 家族战大厅/江门市/广东省/南部赛区/全服
        页签 + 双方本场积分 + 底部黄色「进入战场」+ 左下奖励预览/右下
        详细规则），点「进入战场」(640,645) 才进战斗列表页。大厅文案含
        本场积分+进入战场，旧分类会误判 list+summary 直接退出、一个宝箱
        都领不到，必须先识别 hall 并进列表。
        """
        t = re.sub(r"\s+", "", txt or "")
        flags = set()
        if "家族战大厅" in t or ("奖励预览" in t and "详细规则" in t) or (
            "赛季积分" in t and "最近对战" in t
        ):
            flags.add("hall")
            return flags
        if any(k in t for k in ClanDailyTask.CLAN_WAR_BATTLE_NAMES):
            flags.add("battle_card")
        # list 必须有列表页特有文案：仅战斗名（如战斗 HUD/聊天弹幕里的
        # 「团队战」）不能判定在列表页，否则巡逻会在战斗中误滑动。
        if any(k in t for k in ("查看战报", "进入战场", "剩余时间", "家族战奖励",
                                 "奖励已领取", "领取倒计时", "本场积分",
                                 "准备阶段", "参战阶段", "正在进行中",
                                 "提交成绩", "距离下场比赛")) or re.search(
                                     r"\d{1,2}:\d{2}开始", t):
            flags.add("battle_card")
            flags.add("list")
        if "准备阶段" in t or "参战阶段" in t:
            flags.add("preparing")
        if "正在进行中" in t:
            flags.add("card_running")
            flags.add("running")
        elif "战场正在进行" in t:
            flags.add("running")
        if "上方有战场" in t or "上方有宝箱" in t:
            flags.add("upper_active")
        if "下方有战场" in t or "下方有宝箱" in t:
            flags.add("lower_active")
        if "提交成绩" in t or "对战结束" in t:
            flags.add("settling")
        if "距离下场比赛" in t or re.search(r"\d{1,2}:\d{2}开始", t):
            flags.add("not_started")
        if "查看战报" in t or "我方胜利" in t or "敌方胜利" in t:
            flags.add("finished")
        # NOTE: '本场积分' permanently sits in the top blue/red header on EVERY Clan War list screen
        # (live-proven 2026-12-26 media_1798286502033_68a933a1.jpg) — NEVER treat it as bottom 'summary'!
        if "家族战奖励" in t or "领取倒计时" in t or "家族战总结" in t:
            flags.add("summary")
        if "奖励可领取" in t:
            flags.add("participation_reward_ready")
        if "奖励已领取" in t:
            flags.add("summary_claimed")
            flags.add("summary")
        if "剩余时间" in t:
            flags.add("chest_banner")
        if any(k in t for k in ("胜利奖励", "参与奖励", "恭喜获得", "获得奖励")):
            flags.add("reward_popup")
        if "团队战" in t or "团体战" in t:
            flags.add("team_card")
        # 未参与提示（早期见过，出现/消失逻辑未实测）：存在≈未参加过战斗，
        # 总结区参与奖励宝箱不可领；仅作辅助信号，不作唯一判定。
        if "参与家族战即可领取" in t:
            flags.add("not_participated_hint")
        if any(k in t for k in ("成绩总和", "剩余可参战时间", "只提交更好的成绩")):
            flags.add("team_inner")
        return flags

    @staticmethod
    def _clan_war_schedule_state(now: datetime | None = None) -> tuple:
        """中国时区家族战时段判定（纯逻辑）：周六/周日 20:00 开始。

        返回 (state, minutes_until_start)：state 为 before_start（周六/日
        20:00 前）/ active（周六/日 20:00 后）/ off_day（其他日子）。
        显式换算 Asia/Shanghai，不假设本机时区。仅用于日志与决定是否等待
        团队战开始，绝不拦截领宝箱（总结奖励窗口延续到结束后约 3 小时）。
        """
        if now is None:
            now = datetime.now(timezone.utc)
        elif now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        cn = now.astimezone(CN_TZ)
        if cn.weekday() not in (5, 6):  # 周六=5, 周日=6
            return "off_day", None
        start = cn.replace(hour=20, minute=0, second=0, microsecond=0)
        if cn >= start:
            return "active", 0
        return "before_start", int((start - cn).total_seconds() // 60)

    @staticmethod
    def _clan_war_should_join(auto_join: bool, participated: bool,
                              attempts: int, max_attempts: int = 2) -> bool:
        """是否还应尝试自动参加团队战：只打一场，失败最多重试 max_attempts 次。"""
        return bool(auto_join) and not participated and attempts < max_attempts

    @staticmethod
    def _find_joinable_team_battle(boxes) -> tuple | None:
        """在一屏 OCR boxes 里找可进入的团队战卡片（纯逻辑，可离线测）。

        boxes: 含 .text/.cx/.cy 的对象序列。两场团队战（3分/5分）随便选
        当前可进入的那场。判定三重对齐，缺一不点：
        ① 标题含团队战/团体战且居中；② 同卡片带内有准备阶段/参战阶段
        （提交成绩/正在进行中/查看战报在带内则不可进）；③ 「进入战场」
        按钮居中且位于标题下方 120~280px（实测卡片标题→按钮约 200px），
        且标题与按钮之间没有其他战斗卡片标题。
        返回 (button_x, button_y, title_y) 或 None。
        """
        def _txt(b):
            return re.sub(r"\s+", "", getattr(b, "text", "") or "")

        titles = [b for b in boxes
                  if ("团队战" in _txt(b) or "团体战" in _txt(b))
                  and 450 <= b.cx <= 830]
        # Crisp printed fallback: '全员参战' is unique to 团队战 cards (guards brush-font OCR misses!)
        if not titles:
            titles = [b for b in boxes
                      if "全员参战" in _txt(b) and 450 <= b.cx <= 830]
        buttons = [b for b in boxes
                   if "进入战场" in _txt(b) and 500 <= b.cx <= 780]
        other_titles = [b for b in boxes
                        if any(k in _txt(b) for k in
                               ("先锋战", "副将战", "主将战", "王牌对战", "终极头目战"))]
        for title in sorted(titles, key=lambda b: b.cy):
            for btn in sorted(buttons, key=lambda b: b.cy):
                # Live-measured on 2026-12-26 1280x720 团队战: title.cy=210, btn.cy=490 -> dy=280..310px
                # (for 全员参战 fallback at cy=348 -> dy=142px). Allow 90..360px cleanly!
                if not (90 <= btn.cy - title.cy <= 360):
                    continue
                band_top = title.cy - (130 if "全员参战" in _txt(title) else 15)
                band = [b for b in boxes if band_top <= b.cy <= btn.cy]
                band_txt = "".join(_txt(b) for b in band)
                if "准备阶段" not in band_txt and "参战阶段" not in band_txt:
                    continue
                if any(k in band_txt for k in ("提交成绩", "正在进行中", "查看战报")):
                    continue
                if any(band_top < o.cy < btn.cy for o in other_titles):
                    continue
                return btn.cx, btn.cy, title.cy
        return None

    @staticmethod
    def _clan_war_round_done(flags: set, claimed_this_round: int) -> bool:
        """一轮全列表巡逻后是否可退出：无准备/进行/结算/未开始，且总结区已
        出现（全部结束的标志），且本轮没再领到宝箱（领过要再巡一轮确认
        终极单场宝箱等没漏）。无总结区时不退出——可能总结区还没刷出来。"""
        active = {"preparing", "running", "settling", "not_started"}
        if flags & active:
            return False
        if "summary" not in flags:
            return False
        return claimed_this_round == 0

    def _clan_war_templates_gray_half(self) -> dict:
        """加载三类宝箱模板（灰度半分辨率，与实测匹配方式一致），带缓存。"""
        cache = getattr(self, "_clan_war_tpl_cache", None)
        if cache is not None:
            return cache
        cache = {}
        tdir = getattr(self.nav.vision, "templates_dir", None)
        if tdir is not None:
            for name in self.CLAN_WAR_CHEST_TEMPLATES:
                png_path = tdir / f"{name}.png"
                tpl = None
                if png_path.exists():
                    try:
                        tpl = cv2.imdecode(np.fromfile(str(png_path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                    except Exception:
                        tpl = None
                if tpl is None:
                    # 仓库里模板以 base64 文本存放（.png.b64），无 PNG 时解码加载
                    b64_path = tdir / f"{name}.png.b64"
                    if b64_path.exists():
                        import base64

                        raw = base64.b64decode(b64_path.read_text())
                        tpl = cv2.imdecode(
                            np.frombuffer(raw, dtype=np.uint8),
                            cv2.IMREAD_GRAYSCALE,
                        )
                if tpl is not None:
                    cache[name] = cv2.resize(tpl, (tpl.shape[1] // 2, tpl.shape[0] // 2))
                else:
                    logger.warning("[家族战] 宝箱模板缺失: %s.png", name)
        self._clan_war_tpl_cache = cache
        return cache

    def _find_clan_war_chests_templates(self, img) -> List[tuple]:
        """<15ms 纯多模板半分辨率灰度宝箱检测（零 OCR），供聚焦监听与双路检测共用。"""
        if img is None or getattr(img, "size", 0) == 0:
            return []
        templates = self._clan_war_templates_gray_half()
        if not templates:
            return []
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        half = cv2.resize(gray, (gray.shape[1] // 2, gray.shape[0] // 2))
        found: List[tuple] = []
        for name, tpl in templates.items():
            if half.shape[0] < tpl.shape[0] or half.shape[1] < tpl.shape[1]:
                continue
            res = cv2.matchTemplate(half, tpl, cv2.TM_CCOEFF_NORMED)
            work = res.copy()
            for _ in range(4):  # 每模板最多取 4 个峰
                _, val, _, loc = cv2.minMaxLoc(work)
                if val < self.CLAN_WAR_CHEST_THRESHOLD:
                    break
                cx = loc[0] * 2 + tpl.shape[1]
                cy = loc[1] * 2 + tpl.shape[0]
                found.append((cx, cy, float(val), name))
                x1, y1 = max(0, loc[0] - 40), max(0, loc[1] - 40)
                x2 = min(work.shape[1], loc[0] + tpl.shape[1] + 40)
                y2 = min(work.shape[0], loc[1] + tpl.shape[0] + 40)
                work[y1:y2, x1:x2] = -1.0
        found.sort(key=lambda c: -c[2])
        deduped: List[tuple] = []
        for chest in found:
            if all(abs(chest[0] - d[0]) > 70 or abs(chest[1] - d[1]) > 70 for d in deduped):
                deduped.append(chest)
        return deduped

    def _find_clan_war_chests(self, img, ocr_boxes=None) -> List[tuple]:
        """双路检测可领取宝箱（半分辨率灰度多模板 + OCR「剩余时间」横幅/总结领奖按钮联合定位）。

        支持传入单遍扫描已识别好的 `ocr_boxes`（0 额外 OCR 开销！），大幅提升巡逻速度：
        - 模板匹配：<15ms 精准捕获完整入画的红/棕/总结宝箱；
        - OCR「剩余时间」横幅：免疫边缘截断（如 y=682）与强光特效/高级宝箱变体；
        - 总结区「领取奖励」按钮：当顶部出现「领取倒计时」且未见「奖励已领取」时兜底定位总结宝箱。
        返回 [(x, y, score, source_name), ...]，已做峰值抑制与 70px 去重。
        """
        if img is None or getattr(img, "size", 0) == 0:
            return []
        found: List[tuple] = list(self._find_clan_war_chests_templates(img))

        # 联合 OCR 兜底：优先直接复用调用方已做完的单遍 ocr_boxes（0ms 额外开销）
        banner_boxes = None
        if ocr_boxes is not None:
            banner_boxes = list(ocr_boxes)
        else:
            ocr_fn = getattr(getattr(self.nav, "vision", None), "ocr", None)
            if callable(ocr_fn) and img.shape[0] >= 600 and img.shape[1] >= 1000:
                try:
                    banner_boxes = ocr_fn(img, roi=(245, 15, 470, 718))
                except Exception:
                    banner_boxes = []

        if banner_boxes:
            all_txt = "".join(re.sub(r"\s+", "", getattr(b, "text", "") or "") for b in banner_boxes)
            for b in banner_boxes:
                bt = re.sub(r"\s+", "", getattr(b, "text", "") or "")
                if "剩余时间" not in bt:
                    continue
                if not (220 <= b.x1 <= 430 and 15 <= b.cy <= 712):
                    continue
                # 双重佐证：同横幅存在暖黄色底条 或 紧邻倒计时数字（分/秒），杜绝误触发普通文案
                bx1, by1 = max(0, b.x1 - 20), max(0, b.y1 - 10)
                bx2, by2 = min(img.shape[1], b.x2 + 25), min(img.shape[0], b.y2 + 35)
                patch = img[by1:by2, bx1:bx2]
                yellow_px = 0
                if patch.size > 0:
                    hsv_p = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
                    yellow_px = int(
                        np.count_nonzero(
                            (hsv_p[:, :, 0] >= 12)
                            & (hsv_p[:, :, 0] <= 40)
                            & (hsv_p[:, :, 1] >= 80)
                            & (hsv_p[:, :, 2] >= 150)
                        )
                    )
                has_timer_below = any(
                    o is not b
                    and abs(o.cy - b.cy) <= 48
                    and re.search(r"\d+\s*(?:分|秒)", getattr(o, "text", "") or "")
                    for o in banner_boxes
                )
                if yellow_px < 150 and not has_timer_below:
                    continue
                # 实测 5fe1137d.jpg: 剩余时间 x1=291/292, cy=281/682 -> 宝箱中心 (215, cy)
                chest_cx = max(165, min(260, int(b.x1) - 76))
                chest_cy = max(25, min(705, int(b.cy)))
                found.append((chest_cx, chest_cy, 0.88, "ocr_timer_chest"))

            # 顶部总结区兜底：若已见「领取倒计时」且尚未「奖励已领取」，检出居中「领取奖励/点击领取」按钮也纳入领取
            if "领取倒计时" in all_txt and "奖励已领取" not in all_txt:
                for b in banner_boxes:
                    bt = re.sub(r"\s+", "", getattr(b, "text", "") or "")
                    if bt in ("领取奖励", "点击领取", "领取宝箱") and 420 <= b.cx <= 860 and 140 <= b.cy <= 340:
                        found.append((int(b.cx), int(b.cy), 0.86, "ocr_summary_chest"))

        # 模板命中优先保留精确质心，OCR 补充漏检的边缘/特效宝箱
        found.sort(key=lambda c: (0 if not str(c[3]).startswith("ocr_") else 1, -c[2]))
        deduped: List[tuple] = []
        for chest in found:
            if all(abs(chest[0] - d[0]) > 70 or abs(chest[1] - d[1]) > 70 for d in deduped):
                deduped.append(chest)
        return deduped

    def _read_clan_war_flags(self, img) -> set:
        txt = read_zones_safe(
            self.nav.vision,
            img,
            ((0, 0, 1280, 240), (0, 240, 1280, 480), (0, 480, 1280, 720)),
        )
        return self._classify_clan_war_text(txt)

    def _read_clan_war_view_once(self, img) -> tuple:
        """单遍全屏 OCR（替代原先每屏 4~6 次重复裁剪 OCR），一次产出 `(flags, boxes)`，
        供邀请兜底 + 状态判定 + 宝箱检测 + 团队战检测共享，单屏耗时降低 70%+！"""
        ocr_fn = getattr(getattr(self.nav, "vision", None), "ocr", None)
        if callable(ocr_fn) and img is not None and getattr(img, "size", 0) > 0:
            try:
                boxes = list(ocr_fn(img))
                txt = " ".join(getattr(b, "text", "") or "" for b in boxes)
                return self._classify_clan_war_text(txt), boxes
            except Exception:
                pass
        return self._read_clan_war_flags(img), None

    def _claim_clan_war_chest(self, img, chest: tuple) -> str:
        """tap 宝箱 -> 奖励弹窗 -> 确定 -> 复查消失。
        返回 claimed / expired / unverified / unknown_popup。看不懂的弹窗绝不乱点。"""
        x, y, score, name = chest
        roi = (max(0, x - 90), max(0, y - 60), min(1280, x + 90), min(720, y + 60))
        if not self.nav.vision.is_safe_non_jade_roi(
            img, roi, strict_no_jade=self.nav.strict_no_jade
        ):
            logger.warning("[家族战] 宝箱(%d,%d)附近检出勾玉图标，安全跳过。", x, y)
            return "unverified"
        logger.info("[家族战] 发现可领取宝箱 (%d,%d) 来源=%s 分数=%.3f，点击领取...", x, y, name, score)
        self.nav.tap(x, y, wait=1.15, jitter=3, check_drift=False)
        rew = self._capture_clan_war_clean(check_ocr_fallback=True)
        flags, rew_boxes = self._read_clan_war_view_once(rew)
        if "reward_popup" in flags:
            self.nav.save_shot(rew, "clan_war_chest")
            btn = None
            if rew_boxes:
                for b in rew_boxes:
                    bt = re.sub(r"\s+", "", getattr(b, "text", "") or "")
                    if bt in ("确定", "确认") and 450 <= b.cx <= 830 and 560 <= b.cy <= 715:
                        btn = b
                        break
            if btn is None:
                btn = self.nav.vision.find_text(rew, ["确定", "确认"], roi=(450, 560, 830, 715))
            if btn is not None:
                self.nav.tap(btn.cx, btn.cy, wait=0.85, jitter=3, check_drift=False)
            else:
                self.nav.tap(640, 645, wait=0.85, jitter=3, check_drift=False)
            after = self._capture_clan_war_clean()
            # 复查消失：优先快查模板，若原来源是 OCR 横幅再做一次局部 OCR 核验
            if str(name).startswith("ocr_"):
                still = [
                    c for c in self._find_clan_war_chests(after)
                    if abs(c[0] - x) <= 80 and abs(c[1] - y) <= 80
                ]
            else:
                still = [
                    c for c in self._find_clan_war_chests_templates(after)
                    if abs(c[0] - x) <= 80 and abs(c[1] - y) <= 80
                ]
            if still:
                logger.warning("[家族战] 领取后原位置仍检出宝箱，未核验消失。")
                return "unverified"
            logger.info("[家族战] 宝箱领取完成并已核验消失。")
            return "claimed"
        # 无奖励弹窗：宝箱消失=点击时已过期；还在=看不懂的状态，不反复点。
        try:
            found_still = self._find_clan_war_chests(rew, ocr_boxes=rew_boxes)
        except TypeError:
            found_still = self._find_clan_war_chests(rew)
        still = [
            c for c in found_still
            if abs(c[0] - x) <= 80 and abs(c[1] - y) <= 80
        ]
        if not still and "list" in flags:
            logger.info("[家族战] tap 后无弹窗且宝箱消失，按已过期处理。")
            return "expired"
        self.nav.save_shot(rew, "clan_war_unknown_popup", subfolder="errors")
        logger.warning("[家族战] tap 宝箱后出现未识别画面，已截图，不乱点。")
        return "unknown_popup"

    def _capture_clan_war_clean(self, check_ocr_fallback: bool = False):
        """Capture inside Clan War and immediately reject ANY intrusive team invite popup
        (e.g. 家族BOSS组队邀请 / 悬赏 / 3V3) so Clan War NEVER freezes behind an invite banner!
        Default uses <3ms `btn_reject` template (live score 0.981); full OCR invite check also runs
        for FREE inside `_clan_war_scan_view`'s single-pass OCR!"""
        img = self.nav.capture(handle_interrupts=False, check_drift=False)
        inv_fn = getattr(self.nav, "handle_invite_overlay", None)
        if callable(inv_fn):
            for _ in range(4):
                handled, img = inv_fn(img, force_reject=True, check_ocr_fallback=check_ocr_fallback)
                if not handled:
                    break
        return img

    def _clan_war_sleep_guarded(self, seconds: float) -> None:
        """短等待保底（仅用于大厅重进等短停顿）：每 1.5s 秒查邀请，弹出即拒。"""
        import time as _time

        end_ts = _time.time() + max(0.0, float(seconds))
        inv_fn = getattr(self.nav, "handle_invite_overlay", None)
        adb = getattr(self.nav, "adb", None)
        cap_fast = getattr(adb, "screencap_fast", None) or getattr(adb, "screencap", None)
        slice_idx = 0
        while _time.time() < end_ts:
            rem = end_ts - _time.time()
            self.nav.sleep(min(1.5, max(0.1, rem)))
            if _time.time() >= end_ts:
                break
            if callable(inv_fn) and callable(cap_fast):
                slice_idx += 1
                try:
                    snap = cap_fast()
                    if snap is not None and snap.size > 0:
                        inv_fn(snap, force_reject=True, check_ocr_fallback=(slice_idx % 3 == 0))
                except Exception:
                    pass

    def _clan_war_watch_for_focus_jump(self, wait_sec: float, baseline_img=None) -> tuple:
        """轮间聚焦监听：每隔 1.2s 以 <18ms 开销同步监测三件事：
        1. 突发邀请弹窗（<3ms 模板秒拒）；
        2. 画面直接出现可领取宝箱模板（<15ms）；
        3. 游戏因某场战斗结束自动聚焦跳转至待领宝箱栏（screen_diff >= 5.5）！
        一旦检测到聚焦跳转或宝箱模板，立刻唤醒并**原屏直接领取**，绝不等到下一轮来回滑屏！
        返回 `(claimed, flags, unverified, latest_img)`。"""
        import time as _time

        claimed = 0
        unverified = 0
        flags: set = set()
        end_ts = _time.time() + max(0.0, float(wait_sec))
        inv_fn = getattr(self.nav, "handle_invite_overlay", None)
        adb = getattr(self.nav, "adb", None)
        cap_fast = getattr(adb, "screencap_fast", None) or getattr(adb, "screencap", None)
        prev = baseline_img
        if prev is None and callable(cap_fast):
            try:
                prev = cap_fast()
            except Exception:
                prev = None
        slice_idx = 0
        while _time.time() < end_ts:
            rem = end_ts - _time.time()
            self.nav.sleep(min(1.2, max(0.1, rem)))
            if _time.time() >= end_ts:
                break
            if not callable(cap_fast):
                continue
            slice_idx += 1
            try:
                snap = cap_fast()
            except Exception:
                continue
            if snap is None or getattr(snap, "size", 0) == 0:
                continue
            # 1) 突发邀请秒拒
            if callable(inv_fn):
                handled_i, snap = inv_fn(snap, force_reject=True, check_ocr_fallback=(slice_idx % 4 == 0))
                if handled_i:
                    prev = snap
                    continue
            # 2) <15ms 宝箱模板直检 + 3) 窗口自动聚焦跳转检测（战斗结束自动滚到宝箱栏！）
            fast_chests = self._find_clan_war_chests_templates(snap)
            diff_val = 0.0
            if not fast_chests and prev is not None and hasattr(self.nav.vision, "screen_diff"):
                try:
                    diff_val = float(self.nav.vision.screen_diff(prev, snap, roi=(0, 80, 1280, 600)))
                except Exception:
                    diff_val = 0.0
            if fast_chests or diff_val >= 5.5:
                if fast_chests:
                    logger.info("[家族战] 原屏实时检测到新宝箱 (%d,%d)，无需滑屏立即领取！",
                                fast_chests[0][0], fast_chests[0][1])
                else:
                    logger.info("[家族战] 检测到战斗结束页面自动聚焦跳转 (diff=%.1f)，立即原屏检测并领取宝箱！", diff_val)
                # 聚焦动画稍稳 0.35s 后直接原屏扫描领取
                self.nav.sleep(0.35)
                focused_img = self._capture_clan_war_clean()
                c_f, f_f, u_f = self._clan_war_scan_view(focused_img)
                claimed += c_f
                unverified += u_f
                flags |= f_f
                prev = self._capture_clan_war_clean()
                if c_f > 0:
                    # 连续两场相继结束聚焦时，立即再复扫一次原屏再退出等待
                    c_f2, f_f2, u_f2 = self._clan_war_scan_view(prev)
                    claimed += c_f2
                    unverified += u_f2
                    flags |= f_f2
                    return claimed, flags, unverified, prev
                # 若跳转到了总结区（全部战斗结束），立刻结束等待进入收尾全检！
                if "summary" in f_f:
                    return claimed, flags, unverified, prev
            else:
                prev = snap
        return claimed, flags, unverified, prev

    def _clan_war_scan_view(self, img) -> tuple:
        """扫描当前视图（单遍 OCR 复用）：处理突发邀请弹窗 + 已打开的奖励弹窗 + 领取参与礼盒与所有可见宝箱。
        返回 (claimed, flags, unverified_count)。"""
        claimed = 0
        unverified = 0
        flags, boxes = self._read_clan_war_view_once(img)
        # 复用单遍 OCR 免费完成邀请兜底检测（即使 btn_reject 模板失效也能秒拒！）
        if boxes:
            rej_b = next(
                (b for b in boxes if "拒绝" in re.sub(r"\s+", "", b.text or "") and 300 <= b.cx <= 640 and 450 <= b.cy <= 640),
                None,
            )
            agr_b = next(
                (b for b in boxes if any(k in re.sub(r"\s+", "", b.text or "") for k in ("同意", "接受")) and 640 <= b.cx <= 980 and 450 <= b.cy <= 640),
                None,
            )
            all_b_txt = "".join(getattr(b, "text", "") or "" for b in boxes)
            if rej_b is not None and agr_b is not None and not any(k in all_b_txt for k in ("隐私政策", "用户协议", "实名认证")):
                logger.info("[防打断] 家族战视图单遍OCR检测到邀请弹窗，立即点击「拒绝」(%d,%d)！", rej_b.cx, rej_b.cy)
                self.nav.tap(rej_b.cx, rej_b.cy, wait=0.8, check_drift=False)
                img = self._capture_clan_war_clean()
                flags, boxes = self._read_clan_war_view_once(img)
        self._last_scan_boxes = boxes
        if "reward_popup" in flags:
            # 玩家自己点开的奖励弹窗：确认是奖励弹窗才点确定。
            logger.info("[家族战] 检测到已打开的奖励弹窗，点击确定关闭...")
            self.nav.save_shot(img, "clan_war_chest")
            btn = self.nav.vision.find_text(img, ["确定", "确认"], roi=(450, 560, 830, 715))
            if btn is not None:
                self.nav.tap(btn.cx, btn.cy, wait=0.9, jitter=3, check_drift=False)
            else:
                self.nav.tap(640, 645, wait=0.9, jitter=3, check_drift=False)
            claimed += 1
            img = self._capture_clan_war_clean()
            flags, boxes = self._read_clan_war_view_once(img)
            self._last_scan_boxes = boxes
        if "list" not in flags:
            return claimed, flags, unverified
        # 优先领取左下角家族战参与宝箱「奖励可领取」(2026-12-26 实测 4a502d2c: 气泡(237,570)，红金礼盒(193,645), red_px=1459)
        # 严格校验：必须有 OCR「奖励可领取」或（顶部团队战页 + 红金礼盒像素 800..3400 + 上方黄色气泡像素>=250），
        # 绝不再因红色卡片/宝箱滑过左下角 (red_px=5621) 而误触发！
        gift_patch = img[605:678, 155:232] if (img is not None and img.shape[0] >= 680 and img.shape[1] >= 240) else None
        gift_red_px = 0
        gift_yellow_bubble_px = 0
        if gift_patch is not None and gift_patch.size > 0:
            ghsv = cv2.cvtColor(gift_patch, cv2.COLOR_BGR2HSV)
            gift_red_px = int(
                np.count_nonzero(
                    ((ghsv[:, :, 0] <= 12) | (ghsv[:, :, 0] >= 168))
                    & (ghsv[:, :, 1] >= 130)
                    & (ghsv[:, :, 2] >= 110)
                )
            )
            bubble_patch = img[545:598, 150:310]
            if bubble_patch.size > 0:
                bhsv = cv2.cvtColor(bubble_patch, cv2.COLOR_BGR2HSV)
                gift_yellow_bubble_px = int(
                    np.count_nonzero(
                        (bhsv[:, :, 0] >= 15)
                        & (bhsv[:, :, 0] <= 36)
                        & (bhsv[:, :, 1] >= 120)
                        & (bhsv[:, :, 2] >= 180)
                    )
                )
        gift_visual_ready = (
            800 <= gift_red_px <= 3400
            and gift_yellow_bubble_px >= 250
            and "team_card" in flags
            and "not_participated_hint" not in flags
        )
        if ("participation_reward_ready" in flags) or gift_visual_ready:
            gift_b = None
            if boxes:
                gift_b = next(
                    (b for b in boxes if "奖励可领取" in re.sub(r"\s+", "", b.text or "") and 130 <= b.cx <= 340 and 535 <= b.cy <= 610),
                    None,
                )
            if gift_b is None:
                gift_b = self.nav.vision.find_text(img, ["奖励可领取"], roi=(130, 535, 340, 610))
            gx = max(165, min(220, gift_b.cx - 44)) if gift_b is not None else 193
            gy = 645
            logger.info(
                "[家族战] 检测到左下角家族战参与宝箱可领取 (red_px=%d, bubble_px=%d)，点击 (%d, %d) 领取...",
                gift_red_px, gift_yellow_bubble_px, gx, gy,
            )
            self.nav.tap(gx, gy, wait=1.3, jitter=3, check_drift=False)
            # 可能是直出恭喜获得弹窗，也可能是带「领取/一键领取」按钮的宝箱弹窗，统一收完再关闭
            for _g_step in range(4):
                rew_g = self._capture_clan_war_clean(check_ocr_fallback=True)
                rew_txt = self.nav.vision.read_text_concat(rew_g, roi=(220, 80, 1060, 715))
                if any(k in rew_txt for k in ("恭喜获得", "获得奖励", "参与奖励", "胜利奖励")):
                    if not self.nav.tap_text(["确定", "确认"], roi=(420, 540, 860, 715), wait=0.95, img=rew_g, check_drift=False):
                        self.nav.tap(640, 645, wait=0.95, check_drift=False)
                    claimed += 1
                    continue
                claim_b = self.nav.vision.find_text(rew_g, ["一键领取", "领取奖励", "领取"], roi=(220, 180, 1080, 690))
                if claim_b is not None and "已领取" not in (claim_b.text or "") and "可领取" not in (claim_b.text or ""):
                    c_roi = (max(0, claim_b.x1 - 45), max(0, claim_b.y1 - 20), min(1280, claim_b.x2 + 45), min(720, claim_b.y2 + 20))
                    if self.nav.vision.is_safe_non_jade_roi(rew_g, c_roi, strict_no_jade=self.nav.strict_no_jade):
                        self.nav.tap(claim_b.cx, claim_b.cy, wait=1.0, jitter=3, check_drift=False)
                        self.nav.dismiss_reward_popups(2)
                        claimed += 1
                        continue
                break
            self.nav.dismiss_reward_popups(2)
            rew_after = self._capture_clan_war_clean()
            # 若仍停留在宝箱子弹窗（不在列表页），点右上角 X 或空白处关闭回到列表页
            after_flags, after_boxes = self._read_clan_war_view_once(rew_after)
            if "list" not in after_flags:
                x_g = self.nav._find_close_x(rew_after) if hasattr(self.nav, "_find_close_x") else None
                if x_g is not None:
                    self.nav.tap(x_g[0], x_g[1], wait=0.9, check_drift=False)
                else:
                    self.nav.tap(640, 660, wait=0.9, check_drift=False)
                rew_after = self._capture_clan_war_clean()
                after_flags, after_boxes = self._read_clan_war_view_once(rew_after)
            if "participation_reward_ready" not in after_flags:
                logger.info("[家族战] ✓ 左下角家族战参与宝箱领取完成！")
                flags.add("participation_claimed")
                if claimed == 0:
                    claimed = 1
            img = rew_after
            boxes = after_boxes
            self._last_scan_boxes = boxes
            flags |= after_flags
        # 每领一个就重新检测：半屏滑动/领取后旧坐标失效，沿用旧宝箱列表
        # 会点到错位位置；未核验的同一宝箱本视图只试一次防反复 tap。
        attempted: list = []
        cur_boxes = boxes
        for _ in range(6):
            try:
                raw_chests = self._find_clan_war_chests(img, ocr_boxes=cur_boxes)
            except TypeError:
                raw_chests = self._find_clan_war_chests(img)
            chests = [
                c for c in raw_chests
                if all(abs(c[0] - a[0]) > 70 or abs(c[1] - a[1]) > 70
                       for a in attempted)
            ]
            if not chests:
                break
            chest = chests[0]
            x, y = chest[0], chest[1]
            if y < 95 or y > 630:
                # 边缘半露：防惯性轻拖 160px 让宝箱完整入画后立刻重新检测领取（绝不滑飞！）
                logger.info("[家族战] 宝箱(%d,%d)靠近屏幕边缘，轻拖入画后立即领取...", x, y)
                if y > 630:
                    self.nav.swipe(900, 520, 900, 360, ms=420, wait=0.5, humanize=False, check_drift=False)
                else:
                    self.nav.swipe(900, 260, 900, 420, ms=420, wait=0.5, humanize=False, check_drift=False)
                img = self._capture_clan_war_clean()
                cur_flags, cur_boxes = self._read_clan_war_view_once(img)
                self._last_scan_boxes = cur_boxes
                flags |= cur_flags
                if "list" not in cur_flags:
                    flags.add("left_list")
                    break
                continue
            attempted.append(chest)
            outcome = self._claim_clan_war_chest(img, chest)
            if outcome == "claimed":
                claimed += 1
            elif outcome in ("unverified", "unknown_popup"):
                unverified += 1
            img = self._capture_clan_war_clean()
            cur_flags, cur_boxes = self._read_clan_war_view_once(img)
            self._last_scan_boxes = cur_boxes
            flags |= cur_flags
            if outcome == "unknown_popup":
                # 未识别弹窗未关闭前绝不再点/滑，避免点到弹窗按钮
                flags.add("unknown_popup")
                break
            if "list" not in cur_flags:
                flags.add("left_list")
                break
        return claimed, flags, unverified

    def _enter_clan_war_list(self, max_tries: int = 6) -> bool:
        """家族战大厅 -> 点底部「进入战场」进战斗列表页（2026-12-20 实测）。

        大厅的「进入战场」(640,645) 只是进列表看各场战斗，不是进某场
        战斗；列表里每场卡片另有自己的进入战场按钮，自动参战仍走团队战
        三重对齐校验。已在列表页直接返回 True；加载中/未知画面只等待。
        """
        hall_miss = 0
        for _ in range(max_tries):
            img = self._capture_clan_war_clean(check_ocr_fallback=True)
            flags, _ = self._read_clan_war_view_once(img)
            if "list" in flags:
                return True
            if "team_inner" in flags:
                logger.info("[家族战] 当前停留在团队战内页，点击左上角返回 (60, 52) 退回家族战列表页...")
                self.nav.tap(60, 52, wait=1.3, check_drift=False)
                continue
            if "hall" in flags:
                btn = self.nav.vision.find_text(
                    img, ["进入战场", "前往战场"], roi=(400, 480, 880, 720))
                if btn is None:
                    hall_miss += 1
                    if hall_miss < 3:
                        self.nav.sleep(1.2)
                        continue
                    logger.info("[家族战] 家族战大厅当前无「进入战场」按钮，停止盲点。")
                    return False
                logger.info("[家族战] 在家族战大厅，点击「进入战场」进列表页 (%d,%d)...",
                            btn.cx, btn.cy)
                self.nav.tap(btn.cx, btn.cy, wait=1.8, jitter=3, check_drift=False)
                continue
            if "reward_popup" in flags:
                return False  # 交给巡逻领箱处理弹窗
            self.nav.sleep(1.2)  # 加载中/未知：只等不点
        return "list" in self._read_clan_war_view_once(self._capture_clan_war_clean(check_ocr_fallback=True))[0]

    def _try_join_team_on_view(self, img, ocr_boxes=None) -> str:
        """在当前列表屏直接检测并参加可进入的团队战（复用单遍 ocr_boxes，不额外盲滑，绝不错过同屏宝箱！）。
        返回 'joined' / 'joined_unverified' / 'failed' / 'unknown' / 'not_found'。"""
        ocr_fn = getattr(getattr(self.nav, "vision", None), "ocr", None)
        if ocr_boxes is not None:
            boxes = list(ocr_boxes)
        elif callable(ocr_fn):
            boxes = ocr_fn(img)
        else:
            return "not_found"
        target = self._find_joinable_team_battle(boxes)
        if target is None:
            return "not_found"
        bx, by, _title_y = target
        if by > 640:  # 按钮半屏：轻拖完整入画后复查
            self.nav.swipe(900, 520, 900, 380, ms=420, wait=0.55, humanize=False, check_drift=False)
            img = self._capture_clan_war_clean()
            if not callable(ocr_fn):
                return "not_found"
            target = self._find_joinable_team_battle(ocr_fn(img))
            if target is None:
                return "not_found"
            bx, by, _title_y = target
        roi = (max(0, bx - 130), max(0, by - 45),
               min(1280, bx + 130), min(720, by + 45))
        if not self.nav.vision.is_safe_non_jade_roi(
                img, roi, strict_no_jade=self.nav.strict_no_jade):
            logger.warning("[家族战] 进入战场按钮附近检出勾玉图标，安全跳过。")
            return "unknown"
        logger.info("[家族战] 同屏发现可进入的团队战，立即点击进入战场 (%d,%d)...", bx, by)
        self.nav.save_shot(img, "clan_war_team_join")
        self.nav.tap(bx, by, wait=2.2, jitter=3, check_drift=False)
        return self._handle_team_battle_inside()

    def _clan_war_patrol_round(
        self,
        try_join_team: bool = False,
        force_full_top_to_bottom: bool = False,
    ) -> tuple:
        """一轮一体化高速智能巡逻（单遍 OCR + 380px 重叠快滑 + 同屏参战/领箱）：
        1. `force_full_top_to_bottom=True`（收尾完整全检模式）：强制先滑到最顶（含顶部总结区），
           再一路不折返地滑到最底（含终极头目战），确保全列表 100% 核验无遗漏宝箱！
        2. 平时活跃期：按「上方有战场正在进行 / 下方有战场正在进行」智能决定首滑方向，
           下滑连续 2 屏仅见未开场场次提前折返，步长 380px（保留 ~240px ≈ 3 倍宝箱高度重叠）大幅提速！
        3. 全程每帧即时拒绝突发邀请，记录最新画面供轮间聚焦跳转监听秒领宝箱。
        返回 (claimed, flags, unverified, saw_list)。"""
        claimed = 0
        unverified = 0
        flags: set = set()
        saw_list = False
        self._last_patrol_team_outcome = "not_found"
        # 可能停在大厅（刚进家族战/参战后回大厅）：先进列表再巡逻
        self._enter_clan_war_list()
        img = self._capture_clan_war_clean()

        def _process_screen(cur_img):
            nonlocal claimed, unverified, flags, saw_list, try_join_team
            c, f, u = self._clan_war_scan_view(cur_img)
            claimed += c
            unverified += u
            flags |= f
            if "list" in f:
                saw_list = True
            if "participation_claimed" in f or "participation_reward_ready" in f:
                try_join_team = False
            if "unknown_popup" in f or "left_list" in f:
                return c, f, "abort", cur_img
            if "list" not in f and "reward_popup" not in f:
                return c, f, "not_list", cur_img
            # 仅当列表左下角明确存在「参与家族战即可领取」未参战灰盒时才进入团队战！
            # 若参与宝箱已解锁(奖励可领取)或已领取(灰盒已消失)，绝不再进入任何团队战（包括后半场5分团队战）！
            if try_join_team and ("not_participated_hint" in f) and ("preparing" in f or "team_card" in f):
                try:
                    t_out = self._try_join_team_on_view(cur_img, ocr_boxes=getattr(self, "_last_scan_boxes", None))
                except TypeError:
                    t_out = self._try_join_team_on_view(cur_img)
                if t_out != "not_found":
                    self._last_patrol_team_outcome = t_out
                    if t_out in ("joined", "joined_unverified"):
                        try_join_team = False
                    # 团队战返回大厅/列表后立刻复查领取左下角「家族战参与宝箱」与当前可见宝箱！
                    self._enter_clan_war_list()
                    fresh = self._capture_clan_war_clean()
                    c2, f2, u2 = self._clan_war_scan_view(fresh)
                    claimed += c2
                    unverified += u2
                    flags |= f2
                    if "list" in f2:
                        saw_list = True
                    return c + c2, f | f2, "ok", fresh
            return c, f, "ok", cur_img

        # 0) 先查当前初始屏（若战斗结束刚把窗口聚焦到宝箱栏，这里直接原地秒领！）
        c0, f0, st0, img = _process_screen(img)
        self._last_patrol_img = img
        if st0 == "abort":
            logger.warning("[家族战] 视图扫描遇到未识别弹窗或已离开列表页，立即停止本轮滑动！")
            return claimed, flags, unverified, saw_list
        if st0 == "not_list":
            logger.info("[家族战] 当前不在家族战列表页，停止本轮巡逻只等待。")
            return claimed, flags, unverified, saw_list

        if force_full_top_to_bottom:
            # 收尾完整全检：先钳制到最顶（总结区+团队战），再一路扫到最底（王牌/终极头目战）绝不漏任何一格！
            directions = (1, -1)
        elif "upper_active" in f0 and "lower_active" not in f0:
            directions = (1, -1)  # 当前在下方未开场区域 -> 优先向上滑回正在进行/刚结束有宝箱的场次！
            logger.info("[家族战] 检测到「上方有战场正在进行」，优先向上滑巡逻领宝箱！")
        else:
            directions = (-1, 1)

        # direction: -1 上滑看下方，+1 下滑回上方；步长 380px（视口 620px 留 240px ≈ 3 倍宝箱高度重叠）
        for d_idx, direction in enumerate(directions):
            future_only_streak = 0
            for _step in range(14):
                if d_idx > 0 or _step > 0:
                    c, f, st, img = _process_screen(img)
                    self._last_patrol_img = img
                    if st == "abort":
                        logger.warning("[家族战] 视图扫描遇到未识别弹窗或已离开列表页，立即停止本轮滑动！")
                        return claimed, flags, unverified, saw_list
                    if st == "not_list":
                        logger.info("[家族战] 当前不在家族战列表页，停止本轮巡逻只等待。")
                        return claimed, flags, unverified, saw_list
                else:
                    c, f = c0, f0

                # 下滑优化（非收尾全检时）：连续 2 屏仅见未来未开始场次(如 20:20开始)且无下方活跃战场 -> 提前折返上滑！
                if direction < 0 and not force_full_top_to_bottom:
                    is_future_only = (
                        "not_started" in f
                        and c == 0
                        and not (f & {
                            "preparing", "card_running", "settling", "finished",
                            "chest_banner", "summary", "lower_active",
                            "participation_reward_ready",
                        })
                    )
                    if is_future_only:
                        future_only_streak += 1
                        if future_only_streak >= 2:
                            logger.info("[家族战] 下方连续 2 屏均为未开始场次且无下方活跃战场，提前折返上方巡逻领箱！")
                            break
                    else:
                        future_only_streak = 0

                prev = img
                if direction < 0:
                    self.nav.swipe(900, 560, 900, 180, ms=420, wait=0.45, humanize=False, check_drift=False)
                else:
                    self.nav.swipe(900, 180, 900, 560, ms=420, wait=0.45, humanize=False, check_drift=False)
                img = self._capture_clan_war_clean()
                self._last_patrol_img = img
                # 钳制判定：滑到底/顶后画面基本不变（避开聊天弹幕区取中部）
                if self.nav.vision.screen_diff(prev, img, roi=(0, 80, 1280, 600)) < 3.0:
                    c, f, st, img = _process_screen(img)
                    self._last_patrol_img = img
                    if st == "abort":
                        return claimed, flags, unverified, saw_list
                    break
        return claimed, flags, unverified, saw_list

    def _handle_team_battle_inside(self) -> str:
        """点「进入战场」后的防御式处理（团队战内部流程未经实机观察）。

        返回 joined（打完/结算并回到列表）/ joined_unverified（进过场内
        并回到列表但未确认战斗/结算）/ failed（仍在列表，未进入）/
        unknown（停在未识别画面，已截图，不乱点）。
        只点明确的准备/开始/出战与结算确定/关闭/返回，绝不点购买/再来一次。
        """
        import time as _time

        t0 = _time.time()
        entered_inside = False
        entered_combat = False
        saw_settlement = False
        unknown_streak = 0
        saved_unknown = False
        lobby_wait_since = None
        while _time.time() - t0 < 600:
            img = self._capture_clan_war_clean()
            txt = read_zones_safe(
                self.nav.vision, img,
                ((0, 0, 1280, 240), (0, 240, 1280, 480), (0, 480, 1280, 720)),
            )
            t = re.sub(r"\s+", "", txt)
            flags = self._classify_clan_war_text(txt)
            if "hall" in flags and (entered_combat or saw_settlement):
                logger.info("[家族战] 团队战已打完/结算并回到家族战大厅。")
                return "joined"
            if "hall" in flags and entered_inside:
                logger.warning("[家族战] 已回到大厅但未确认团队战战斗/结算（未核验）。")
                return "joined_unverified"
            if "list" in flags and ("进入战场" in t or "查看战报" in t):
                if entered_combat or saw_settlement:
                    logger.info("[家族战] 团队战已打完/结算并回到列表页。")
                    return "joined"
                if entered_inside:
                    logger.warning("[家族战] 已回到列表但未确认团队战战斗/结算（未核验）。")
                    return "joined_unverified"
                if _time.time() - t0 > 6:
                    logger.warning("[家族战] tap 进入战场后仍在列表页，未能进入团队战。")
                    return "failed"
                self.nav.sleep(1.5)  # 可能还在载入
                continue
            if BossRoomHelper.is_loading_screen(img, t) or any(k in t for k in ("载入中", "加载中", "正在进入")):
                unknown_streak = 0
                self.nav.sleep(1.5)
                continue
            if GameNavigator.looks_like_payment_request_text(t):
                logger.warning("[家族战] 场内出现购买/消耗弹窗，拒绝确认，改点取消/关闭。")
                self.nav.save_shot(img, "clan_war_team_purchase_guard", subfolder="errors")
                if GameNavigator.looks_like_recharge_shop_text(t):
                    self.nav.close_verified_recharge_page(img,t)
                else:
                    self.nav.tap_text(["取消", "关闭", "返回"], roi=(260, 390, 1020, 650),
                                      wait=1.2, img=img, exact=True, check_drift=False)
                return "unknown"
            # 团队战结算页（2026-12-26 实测 0a2969bb：挑战结束 / 本局贡献 / 点击任意位置继续(641,662)）：
            # 绝不点再来一次/再次挑战，点击底部继续回到团队战积分页！
            if any(k in t for k in ("挑战结束", "本局贡献", "点击任意位置继续", "恭喜获得", "分享和收藏",
                                     "伤害排行", "本次得分", "本局得分", "战斗胜利", "战斗失败",
                                     "挑战成功", "挑战失败", "点击空白处", "点击屏幕继续")):
                entered_inside = True
                saw_settlement = True
                unknown_streak = 0
                lobby_wait_since = None
                self.nav.save_shot(img, "clan_war_team_settlement")
                if any(k in t for k in ("点击任意位置继续", "点击任意", "点击空白处", "点击屏幕继续", "挑战结束", "本局贡献")):
                    self.nav.tap(641, 662, wait=1.5, check_drift=False)
                elif not self.nav.tap_text(["确定", "关闭", "返回", "继续"],
                                           roi=(160, 420, 1240, 718), wait=1.4,
                                           img=img, check_drift=False):
                    self.nav.tap(640, 668, wait=1.4, check_drift=False)
                continue
            # 团队战内页已打完一场的铁证（2026-12-26 实测 ff3cf4a4：底部按钮变为「再次挑战 / 只提交更好的成绩」）：
            # 绝不再点再次挑战，立刻点左上角返回箭头 (60, 52) 干净退回家族战列表页！
            if "再次挑战" in t or "只提交更好的成绩" in t:
                entered_inside = True
                entered_combat = True
                unknown_streak = 0
                lobby_wait_since = None
                logger.info("[家族战] 检测到「再次挑战」(本场团队战已打完)，点击左上角返回 (60, 52) 退回列表领宝箱...")
                self.nav.tap(60, 52, wait=1.5, check_drift=False)
                continue
            if any(k in t for k in ("人数已满", "队伍已满", "战场已满", "已达上限", "已结束", "无法参战", "未满足", "无参战资格")):
                logger.warning("[家族战] 无法进入团队战(%s)，关闭提示返回列表。", t[:35])
                if not self.nav.tap_text(["确定", "确认", "关闭", "返回"], roi=(240, 400, 1040, 680), wait=1.2, img=img, check_drift=False):
                    self.nav.tap(60, 52, wait=1.4, check_drift=False)
                return "failed"
            # 明确的开始类按钮（2026-12-26 实测 18ff2525 按钮为「加入战斗」(882,674)；限定底部操作区 + 精确匹配，绝不点再次挑战！）
            start_btn = None
            for b in self.nav.vision.ocr(img, roi=(600, 560, 1265, 718)):
                bt = re.sub(r"\s+", "", b.text or "")
                if "再次" in bt or "再来" in bt:
                    continue
                if bt in (
                    "加入战斗", "准备", "开始", "开始战斗", "开始挑战", "开始参战",
                    "出战", "出发", "进入战斗", "立即参战", "参加战斗", "确认出战",
                    "前往战斗", "立即战斗", "参战",
                ):
                    start_btn = b
                    break
            if start_btn is not None:
                entered_inside = True
                unknown_streak = 0
                lobby_wait_since = None
                roi = (max(0, start_btn.x1 - 45), max(0, start_btn.y1 - 20),
                       min(1280, start_btn.x2 + 45), min(720, start_btn.y2 + 20))
                if not self.nav.vision.is_safe_non_jade_roi(
                        img, roi, strict_no_jade=self.nav.strict_no_jade):
                    logger.warning("[家族战] 开始按钮附近检出勾玉图标，安全跳过。")
                    return "unknown"
                logger.info("[家族战] 点击团队战开始按钮「%s」(%d,%d)...", start_btn.text, start_btn.cx, start_btn.cy)
                self.nav.tap(start_btn.cx, start_btn.cy, wait=2.0, jitter=3,
                             check_drift=False)
                continue
            # 战斗 HUD：交给现有自动战斗打完（严格不接力：allow_free_relay=False, allow_paid_relay=False, relay_slot=0！）
            hud_check = getattr(self.combat, "_looks_like_active_combat_hud", None)
            if hud_check is not None and hud_check(img):
                entered_inside = True
                unknown_streak = 0
                lobby_wait_since = None
                logger.info("[家族战] 已进入团队战战斗，自动战斗打完（不接力）...")
                if self.combat.run_until_settled(
                    mode="auto",
                    max_seconds=300,
                    allow_free_relay=False,
                    allow_paid_relay=False,
                    relay_slot=0,
                    label="家族战团队战",
                ):
                    entered_combat = True
                continue
            # 场内等待类画面（等待参战/提交成绩/成绩总和榜）：
            # ① 已打过 -> 立即左上角返回 (60,52)
            # ② 未打过且停留超过 25s 仍无「加入战斗」按钮（参战已截止/提交成绩阶段）-> 主动左上角返回 (60,52) 绝不卡死！
            if any(k in t for k in ("成绩总和", "剩余可参战时间", "团队战", "团体战", "参战", "提交成绩",
                                     "等待", "全员参战")):
                entered_inside = True
                unknown_streak = 0
                if entered_combat or saw_settlement:
                    logger.info("[家族战] 团队战已结算，点击左上角返回 (60, 52) 退回列表...")
                    self.nav.tap(60, 52, wait=1.5, check_drift=False)
                    continue
                if "提交成绩" in t:
                    logger.info("[家族战] 当前团队战处于「提交成绩」阶段(未进入战斗)，点左上角返回 (60, 52) 退出...")
                    self.nav.tap(60, 52, wait=1.5, check_drift=False)
                    return "failed"
                if lobby_wait_since is None:
                    lobby_wait_since = _time.time()
                if (_time.time() - lobby_wait_since) >= 25.0:
                    logger.warning("[家族战] 团队战内页等待超 25s 未检出「加入战斗」按钮，主动点左上角返回 (60, 52) 退出防卡死！")
                    self.nav.tap(60, 52, wait=1.5, check_drift=False)
                    return "failed"
                self.nav.sleep(2.0)
                continue
            unknown_streak += 1
            if not saved_unknown:
                self.nav.save_shot(img, "clan_war_team_unknown", subfolder="errors")
                saved_unknown = True
            if unknown_streak >= 6:
                logger.warning("[家族战] 团队战场内未识别画面，已截图，不乱点。")
                return "unknown"
            self.nav.sleep(2.0)
        logger.warning("[家族战] 团队战场内处理超时（未核验）。")
        return "unknown"

    def _try_join_team_battle(self) -> tuple:
        """上下滑动扫描列表，找可进入的团队战并参加一场。

        返回 (outcome, flags)：outcome 为 joined / joined_unverified /
        failed / unknown / not_found（本轮无可进入的团队战，不计重试次数）。
        只进团队战：标题+阶段+按钮三重对齐校验通过才 tap 进入战场。
        """
        flags: set = set()
        self._enter_clan_war_list()
        img = self._capture_clan_war_clean()
        for direction in (-1, 1):
            for _step in range(16):
                boxes = self.nav.vision.ocr(img)
                view_txt = " ".join(b.text for b in boxes)
                view_flags = self._classify_clan_war_text(view_txt)
                flags |= view_flags
                if "list" not in view_flags:
                    if "reward_popup" in view_flags:
                        return "not_found", flags  # 交给巡逻领箱处理弹窗
                    logger.info("[家族战] 当前不在列表页，跳过本轮自动参战扫描。")
                    return "not_found", flags
                target = self._find_joinable_team_battle(boxes)
                if target is not None:
                    bx, by, _title_y = target
                    if by > 640:  # 按钮半屏：小步滑动完整入画后复查
                        self.nav.swipe(900, 520, 900, 400, ms=500, wait=0.8,
                                       humanize=False, check_drift=False)
                        img = self._capture_clan_war_clean()
                        target = self._find_joinable_team_battle(
                            self.nav.vision.ocr(img))
                        if target is None:
                            continue
                        bx, by, _title_y = target
                    roi = (max(0, bx - 130), max(0, by - 45),
                           min(1280, bx + 130), min(720, by + 45))
                    if not self.nav.vision.is_safe_non_jade_roi(
                            img, roi, strict_no_jade=self.nav.strict_no_jade):
                        logger.warning("[家族战] 进入战场按钮附近检出勾玉图标，安全跳过。")
                        return "unknown", flags
                    logger.info("[家族战] 找到可进入的团队战，点击进入战场 (%d,%d)...",
                                bx, by)
                    self.nav.save_shot(img, "clan_war_team_join")
                    self.nav.tap(bx, by, wait=2.5, jitter=3, check_drift=False)
                    outcome = self._handle_team_battle_inside()
                    return outcome, flags
                prev = img
                if direction < 0:
                    self.nav.swipe(900, 520, 900, 260, ms=620, wait=0.75,
                                   humanize=False, check_drift=False)
                else:
                    self.nav.swipe(900, 260, 900, 520, ms=620, wait=0.75,
                                   humanize=False, check_drift=False)
                img = self._capture_clan_war_clean()
                if self.nav.vision.screen_diff(prev, img, roi=(0, 80, 1280, 600)) < 3.0:
                    break  # 已钳制到底/顶
        return "not_found", flags

    def _do_clan_war(self) -> str:
        """家族战巡逻领宝箱：进列表页后上下滑动逐场查宝箱，有战斗未结束
        就等待其结束出宝箱，全部结束+总结奖励领完才退出。配置开启时自动
        参加一场团队战解锁总结区参与奖励宝箱（仅团队战，只打一场）。"""
        import time as _time

        c_cfg = self.cfg.get("clan", {})
        patrol_minutes = max(0, int(c_cfg.get("clan_war_patrol_minutes", 120)))
        interval_sec = max(5, int(c_cfg.get("clan_war_patrol_interval_sec", 20)))
        auto_join = bool(c_cfg.get("clan_war_auto_join_team", True))
        sched_state, mins_until = self._clan_war_schedule_state()
        logger.info("[家族战] 中国时区时段=%s（距20:00开始约%s分钟），自动参战团队战=%s",
                    sched_state, mins_until, auto_join)
        if sched_state == "off_day" or (sched_state == "before_start" and mins_until is not None and mins_until > 15):
            return f"当前非家族战开放窗口({sched_state}，距开战{mins_until}分钟)，跳过"
        self.nav.clear_expected_pages()
        prev_in_cw = bool(getattr(self.nav, "_in_clan_war", False))
        setattr(self.nav, "_in_clan_war", True)
        try:
            if auto_join and (blocked := self.prepare_squad(squad_slot(self.cfg), "家族战")):
                return blocked.summary
            return self._do_clan_war_body(
                patrol_minutes=patrol_minutes,
                interval_sec=interval_sec,
                auto_join=auto_join,
                sched_state=sched_state,
            )
        finally:
            setattr(self.nav, "_in_clan_war", prev_in_cw)

    def _is_clan_war_done_today(self) -> bool:
        """检查今日(北京时间)家族战是否已完整收尾（防优先抢占完毕或受邀续做后重复进家族战！）。"""
        cn_today = self._game_day()
        today_str = cn_today.isoformat()
        if getattr(self.nav, "_clan_war_done_date", "") == today_str:
            return True
        log_dir = getattr(self.nav, "log_dir", None)
        if log_dir is not None:
            try:
                rec = self._checkpoint_store().get_record("_clan_war_done", day=cn_today)
                if rec is not None and clan_war_verified_complete(rec.get("summary","")):
                    setattr(self.nav, "_clan_war_done_date", today_str)
                    return True
            except Exception:
                pass
        return False

    def _mark_clan_war_done_local(self, summary: str = "") -> None:
        """记录今日(北京时间)家族战已完整核验无剩余宝箱退出，防止同轮家族日常或受邀续做重复进入。"""
        cn_today = self._game_day()
        if not clan_war_verified_complete(summary):
            return
        today_str = cn_today.isoformat()
        setattr(self.nav, "_clan_war_done_date", today_str)
        if bool((self.cfg.get("safety", {}) or {}).get("_disable_checkpoint_write", False)):
            return
        log_dir = getattr(self.nav, "log_dir", None)
        if log_dir is not None:
            try:
                self._checkpoint_store().mark_completed(
                    "_clan_war_done", summary=summary, day=cn_today
                )
            except Exception:
                pass

    def _do_clan_war_body(
        self,
        patrol_minutes: int,
        interval_sec: int,
        auto_join: bool,
        sched_state: str,
    ) -> str:
        import time as _time

        participated = False
        self_joined_team = False
        join_attempts = 0
        join_unverified = False
        saw_not_participated_hint = False

        def join_note(summary_claimed_ok: bool = False) -> str:
            if not auto_join:
                return "（自动参战已关闭，特殊宝箱需自行参加一场战斗解锁）"
            if self_joined_team and not join_unverified:
                return "（已自动参加一场团队战）"
            if self_joined_team:
                return "（已自动参加一场团队战，未核验战斗/结算）"
            if participated:
                return "（家族战参与宝箱已解锁/已领取）"
            if summary_claimed_ok and not saw_not_participated_hint:
                return "（总结区奖励已核验领取，无需额外参战）"
            hint = "，且见「参与家族战即可领取」未参与提示" if saw_not_participated_hint else ""
            return f"（未参加团队战{hint}，总结区特殊宝箱可能因未参与不可领，未核验）"

        # 若当前已经在家族战大厅/列表/团队战内页/领奖弹窗内（含刚拒绝突发邀请后），直接原地进入巡逻，无需退回主界面再重进！
        cur_entry_img = self._capture_clan_war_clean(check_ocr_fallback=True)
        cur_entry_flags, _ = self._read_clan_war_view_once(cur_entry_img)
        if not (cur_entry_flags & {"list", "hall", "reward_popup", "team_inner"}):
            if not self.nav.return_home():
                return "无法返回主界面检查家族战"
            img = self._capture_clan_war_clean(check_ocr_fallback=True)
            cw_box = self.nav.vision.find_text(img, ["家族战"], roi=(5, 130, 240, 640))
            if cw_box is None and sched_state == "active":
                self._clan_war_sleep_guarded(2.0)
                img = self._capture_clan_war_clean(check_ocr_fallback=True)
                cw_box = self.nav.vision.find_text(img, ["家族战"], roi=(5, 130, 240, 640))
            if cw_box is None:
                return "今日非家族战开放时间，跳过"
            # Dynamically tap OCR-located 家族战 icon center (NEVER blind-tap (140, 365) which collides with 猫太酬宾礼!)
            self.nav.tap(cw_box.cx, max(160, cw_box.cy - 18), wait=2.0)
        else:
            logger.info("[家族战] 当前已在家族战界面 (%s)，直接开始参战与蹲领宝箱！", sorted(cur_entry_flags))
        t0 = _time.time()
        deadline = t0 + patrol_minutes * 60
        total_claimed = 0
        total_unverified = 0
        if not self._clan_war_templates_gray_half():
            logger.warning("[家族战] 宝箱模板全部缺失，将依赖 OCR「剩余时间」兜底检测。")
            total_unverified += 1
        idle_rounds = 0
        round_no = 0
        not_list_since = None  # 连续不在列表页起始时刻（玩家战斗中/大厅无入口等）
        active_set = {"preparing", "running", "card_running", "settling", "not_started"}
        while True:
            round_no += 1
            # 一体化高速单轮巡逻：同屏优先检查未参战团队战 + 领参与宝箱 + 领光所有可见宝箱
            need_join = self._clan_war_should_join(auto_join, participated, join_attempts)
            claimed, flags, unverified, saw_list = self._clan_war_patrol_round(try_join_team=need_join)
            team_out = getattr(self, "_last_patrol_team_outcome", "not_found")
            if "not_participated_hint" in flags:
                saw_not_participated_hint = True
            if "participation_reward_ready" in flags or "participation_claimed" in flags:
                participated = True
            elif saw_list and not participated and "not_participated_hint" not in flags:
                # 列表页固定底部栏未见「参与家族战即可领取」灰盒 -> 说明玩家本场已打过且参与宝箱已领完，
                # 绝不再进后半场 5 分团队战，专注上下滑蹲领宝箱即可！
                participated = True
                logger.info("[家族战] 列表页未见「参与家族战即可领取」提示，核验家族战参与宝箱已解锁/已领取，后续仅上下滑蹲领宝箱，不再进入团队战！")
            if team_out == "joined":
                participated = True
                self_joined_team = True
                join_unverified = False
                idle_rounds = 0
            elif team_out == "joined_unverified":
                join_attempts += 1
                join_unverified = True
                logger.warning("[家族战] 团队战未核验完成战斗（第%d/2次尝试），不标记已参战。", join_attempts)
            elif team_out in ("failed", "unknown"):
                join_attempts += 1
                logger.warning("[家族战] 自动参战团队战%s（第%d/2次尝试）", team_out, join_attempts)
            elif need_join and "summary" in flags and not (flags & active_set):
                join_attempts = 2
                logger.info("[家族战] 已见总结区且全部战斗结束，无可进入的团队战，放弃自动参战。")
            total_claimed += claimed
            total_unverified += unverified
            waited_min = (_time.time() - t0) / 60.0
            logger.info(
                "[家族战] 第%d轮巡逻完成：本轮领箱%d，累计%d，已参战=%s，状态=%s，已等%.1f分钟",
                round_no, claimed, total_claimed, participated, sorted(flags), waited_min,
            )
            # 收尾完整全检：只要总结区已出现且全部战斗结束，立即从顶到底完整复查一遍全部场次与总结宝箱
            # （不傻等 20s 轮间冷却！），确认从顶到底 0 个可领宝箱后立即退出家族战并打今日完结标记！
            if saw_list and "summary" in flags and not (flags & active_set):
                final_ok = False
                final_flags = set(flags)
                for verify_pass in range(1, 4):
                    logger.info("[家族战收尾] 第 %d 遍从顶到底完整复查全部场次与总结宝箱...", verify_pass)
                    fc, ff, fu, fsaw = self._clan_war_patrol_round(
                        try_join_team=False,
                        force_full_top_to_bottom=True,
                    )
                    total_claimed += fc
                    total_unverified += fu
                    final_flags |= ff
                    if not fsaw or (ff & active_set):
                        break
                    if fc == 0 and fu == 0 and "summary" in ff and "chest_banner" not in ff and "participation_reward_ready" not in ff:
                        final_ok = True
                        logger.info("[家族战收尾] ✓ 已从顶到底完整检查全部场次与总结区，确认无剩余宝箱可领，立即退出家族战领宝箱环节！")
                        break
                    logger.info("[家族战收尾] 复查中补领了 %d 个遗漏宝箱，立即再做一轮完整复核...", fc)
                if final_ok:
                    waited_min = (_time.time() - t0) / 60.0
                    msg = (
                        f"家族战领箱完成：领箱{total_claimed}个，巡逻{round_no}轮约{waited_min:.0f}分钟，"
                        "已从顶到底完整复查全部场次无剩余可领宝箱并退出"
                    )
                    if total_unverified:
                        msg += f"（{total_unverified}个宝箱未核验）"
                    final_msg = msg + join_note("summary_claimed" in final_flags)
                    self._mark_clan_war_done_local(final_msg)
                    self.nav.return_home()
                    return final_msg
            if saw_list:
                not_list_since = None
            elif not_list_since is None:
                not_list_since = _time.time()
            # 连续 15 分钟不在列表页（大厅无进入按钮/未知页/玩家久战）：
            # 退出报未核验，不空转满巡逻上限堵住后续日常模块。
            if not saw_list and not_list_since is not None and \
                    _time.time() - not_list_since >= 900 and patrol_minutes != 0:
                self.nav.return_home()
                return (
                    f"家族战巡逻结束：连续15分钟未进入列表页，领箱{total_claimed}个"
                    "（未核验宝箱）" + join_note()
                )
            if not saw_list:
                idle_rounds += 1
            elif not (flags & active_set) and claimed == 0:
                idle_rounds += 1
            else:
                idle_rounds = 0
            # 无总结区且连续两轮无进行中战斗无宝箱：再从顶到底补扫一遍确认无宝箱后安全退出
            sched_now, mins_now = self._clan_war_schedule_state()
            waiting_for_start = (
                sched_now == "before_start" and mins_now is not None
                and _time.time() + mins_now * 60 < deadline
            )
            if saw_list and idle_rounds >= 2 and "summary" not in flags \
                    and not waiting_for_start:
                logger.info("[家族战收尾] 连续两轮未见进行中战斗，先从顶到底完整检查一遍再退出...")
                fc, ff, fu, fsaw = self._clan_war_patrol_round(try_join_team=False, force_full_top_to_bottom=True)
                total_claimed += fc
                total_unverified += fu
                if fc > 0 or (ff & active_set):
                    idle_rounds = 0
                    continue
                if fsaw and fu == 0 and "summary" in ff and "chest_banner" not in ff and "participation_reward_ready" not in ff:
                    msg = f"家族战领箱完成：领箱{total_claimed}个，已从顶到底完整复查无剩余可领宝箱并退出"
                    if total_unverified:
                        msg += f"（{total_unverified}个宝箱未核验）"
                    final_msg = msg + join_note("summary_claimed" in ff)
                    self._mark_clan_war_done_local(final_msg)
                    self.nav.return_home()
                    return final_msg
                self.nav.return_home()
                return (
                    f"家族战巡逻结束：领箱{total_claimed}个，已完整检查一遍未见进行中战斗与可领宝箱，"
                    "但未见总结区（未核验是否全部结束）" + join_note()
                )
            if patrol_minutes == 0:
                self.nav.return_home()
                if not saw_list:
                    return "家族战只查一轮：未进入家族战列表页（未核验宝箱）" + join_note()
                active = flags & active_set
                if active:
                    return (
                        f"家族战只查一轮：领箱{total_claimed}个，仍有战斗未结束"
                        "（未核验后续宝箱）" + join_note()
                    )
                return f"家族战只查一轮：领箱{total_claimed}个，未见可领宝箱" + join_note()
            if _time.time() >= deadline:
                self.nav.return_home()
                if not saw_list:
                    return (
                        f"家族战巡逻等待超时{patrol_minutes}分钟：未进入列表页"
                        f"（未核验宝箱），已领箱{total_claimed}个" + join_note()
                    )
                return (
                    f"家族战巡逻等待超时{patrol_minutes}分钟：领箱{total_claimed}个，"
                    "仍有战斗未结束或宝箱未领完（未核验）" + join_note()
                )
            # 轮间聚焦监听（上限 10s，每 1.2s 检测窗口自动聚焦跳转与新宝箱，弹出即原地秒领！）
            watch_sec = min(float(interval_sec), 10.0) if saw_list else float(interval_sec)
            fc_w, ff_w, fu_w, _ = self._clan_war_watch_for_focus_jump(
                watch_sec,
                baseline_img=getattr(self, "_last_patrol_img", None),
            )
            total_claimed += fc_w
            total_unverified += fu_w
            if fc_w > 0:
                idle_rounds = 0

    def _maybe_equip_abyss_cards(self, c_cfg: dict) -> str:
        """深渊卡牌装配（2026-12-21 实机坐标，待周五实机验证）。

        深渊冒险页顶部「深渊卡牌」(761,52) -> 6 槽位弹窗，右下「一键装配」
        (1145,385)，关闭 X (1215,45)。判定走 parrot_parity.abyss_card_decision
        （时钟门槛/百分比卡15分钟护栏/装备方式）。逐张装备的点选确认方式与
        百分比/普通卡名称区分缺实机数据：该方式下只记录不盲点（TODO）。
        任何核验失败都关弹窗继续深渊流程，不阻塞、不假装装配成功。
        """
        if not bool(c_cfg.get("abyss_card_equip_enabled", True)):
            return "深渊卡牌装配已关闭(clan.abyss_card_equip_enabled)"
        from nmd3.tasks.parrot_parity import abyss_card_decision
        now = datetime.now(CN_TZ)
        plan = abyss_card_decision(
            self.cfg, now_minutes=now.hour * 60 + now.minute, phase="prebattle",
            minutes_until_abyss_end=21 * 60 - (now.hour * 60 + now.minute))
        if not (plan["equip_normal"] or plan["equip_pct"]):
            return "深渊卡牌本轮不装配：" + ("；".join(plan["reasons"]) or "已装配")
        if plan["equip_method"] != "one_click":
            return ("深渊卡牌逐张装备TODO：点选确认方式未实机核验，未盲点"
                    "（可改一键装配方式启用自动装配）")
        if not (plan["equip_normal"] and plan["equip_pct"]):
            return "深渊一键装配会混装两类卡，当前门槛未同时满足；保留待到时核验"
        img = self.nav.capture(check_drift=False)
        page_txt = read_zones_safe(self.nav.vision, img, ((60, 10, 560, 125), (600, 10, 1265, 125)))
        if "深渊" not in page_txt:
            return "深渊卡牌装配未核验：不在深渊冒险页，跳过装配"
        if not self.nav.tap_text("深渊卡牌",roi=(680,10,850,125),wait=1.6,img=img,check_drift=False):
            return "深渊卡牌入口未核验，禁止盲点"
        pop=self.nav.capture(check_drift=False)
        if self.nav.detect_page(pop)!="abyss_cards":
            return "深渊卡牌弹窗未核验打开，跳过装配"
        def empty_slots(frame):
            return sum("未选择" in (self.nav.vision.read_text_concat(frame,roi=(x,170,x+190,260)) or "") for x in (25,234,442,650,858,1067))
        empty_before=empty_slots(pop)
        if empty_before==0:
            self.nav.tap(1215,45,wait=.8,check_drift=False)
            return "深渊卡牌空槽未检出，未核验已装满，不重复点装配"
        if not self.nav.tap_text("一键装配",roi=(1040,340,1265,430),wait=1.6,img=pop,check_drift=False):
            self.nav.tap(1215,45,wait=.8,check_drift=False)
            return "深渊一键装配按钮未核验，禁止盲点"
        after=self.nav.capture(check_drift=False)
        if self.nav.detect_page(after)!="abyss_cards":
            return "深渊装配后页面未核验，保留现场"
        empty_after=empty_slots(after)
        self.nav.tap(1215,45,wait=.8,check_drift=False)
        if empty_after < empty_before:
            return f"深渊卡牌一键装配已核验（空槽{empty_before}->{empty_after}，待周五实机确认）"
        return f"深渊卡牌一键装配未核验（空槽仍{empty_after}），继续深渊流程"


    @staticmethod
    def _abyss_schedule_active(now: datetime | None = None) -> bool:
        """Friday 20:00-21:00 China server wall time, independently of host TZ."""
        if now is None:
            now = datetime.now(CN_TZ)
        elif now.tzinfo is None:
            now = now.replace(tzinfo=CN_TZ)
        else:
            now = now.astimezone(CN_TZ)
        return now.weekday() == 4 and now.hour == 20

    def run_abyss_only(self) -> TaskResult:
        """Priority Friday entry, callable during a safe tail-camp/daemon pause.

        Does not rerun祈福/首领/备战/家族战. Success is a verified battle
        settlement plus safe return to Home, not mere entry or time elapsed.
        The runner remains responsible for scheduling/retry and marking the
        day, so an unverified result must stay partial.
        """
        label = "家族深渊(周五20:00优先参战)"
        c_cfg = self.cfg.get("clan", {}) or {}
        if not c_cfg.get("enabled", True) or not c_cfg.get("abyss_enabled", False):
            return TaskResult(label, "skipped", "家族深渊未启用")
        if not self._abyss_schedule_active():
            return TaskResult(label, "skipped", "非周五20:00-21:00北京时间深渊开放时段，跳过")
        import time as _time
        t0 = _time.time()
        prev_inh = bool(getattr(self.nav, "_preempt_inhibited", False))
        setattr(self.nav, "_preempt_inhibited", True)
        try:
            msg = self._do_abyss_friday(c_cfg)
            home_ok = bool(self.nav.return_home(max_steps=8))
            verified = bool(re.search(r"深渊挑战完成\s+[1-9]\d*\s*场（已结算）", msg))
            has_unverified = any(k in msg for k in ("未核验", "未能", "无法", "未全部", "TODO"))
            if not home_ok:
                msg += "；收尾未核验回到主界面"
            return TaskResult(label, "ok" if verified and home_ok and not has_unverified else "partial",
                              msg, details=[msg], duration_sec=round(_time.time() - t0, 1))
        finally:
            setattr(self.nav, "_preempt_inhibited", prev_inh)

    def _do_abyss_friday(self, c_cfg: dict) -> str:
        """Friday 20:00-21:00 Clan Abyss helper with auto-leave-if-leader & idle-room timeout guard."""
        # 深渊时段按中国时区判定（与家族战一致），不依赖本机时区。
        if not self._abyss_schedule_active():
            return "非周五20:00-21:00北京时间深渊时段，跳过"

        if blocked := self.prepare_squad(squad_slot(self.cfg, "clan_abyss_slot"), "深渊挑战"):
            return blocked.summary
        if not self.nav.goto_home_entry("clan", wait=3.0, expected_pages={"clan", "clan_prep", "abyss_home", "profile"}):
            return "深渊无法进入家族"
        if not self._ensure_clan_right_room():
            return "深渊无法切入右侧大厅"

        entered_abyss = False
        img = None
        for _ in range(2):
            self.nav.tap(1150, 420, wait=1.8, check_drift=False)
            img = self.nav.capture(check_drift=False)
            if self._dismiss_stray_profile(img):
                continue
            ab_txt = read_zones_safe(self.nav.vision, img, ((60, 10, 620, 130), (620, 460, 1140, 660)))
            if "深渊" in ab_txt:
                entered_abyss = True
                break
        if not entered_abyss or img is None:
            self._safe_back_to_clan_hall(2)
            return "深渊未能进入深渊冒险页(未核验)"

        # 深渊冒险页（2026-12-21 实机）：先按判定装配卡牌，再点深渊挑战 (860,568)
        self.nav.clear_expected_pages()
        card_note = self._maybe_equip_abyss_cards(c_cfg)
        logger.info("[深渊挑战] %s", card_note)
        img = self.nav.capture(check_drift=False)
        if not self.nav.tap_text("深渊挑战", roi=(600, 460, 1140, 680), wait=1.8, img=img, check_drift=False):
            self._safe_back_to_clan_hall(2)
            return f"深渊冒险页未定位到「深渊挑战」入口（未盲点）；{card_note}"

        leave_if_leader = bool(c_cfg.get("abyss_auto_leave_if_leader", True))
        room_timeout = max(30, int(c_cfg.get("abyss_auto_leave_timeout_sec", 90)))
        cur = self.nav.capture(check_drift=False)
        if not self.nav.tap_text(["加入队伍", "快捷加入", "开始挑战", "进入"], roi=(200, 480, 1240, 715), wait=2.0, img=cur, check_drift=False):
            self._safe_back_to_clan_hall(2)
            return f"深渊当前无可加入队伍；{card_note}"

        import time as _time
        t0 = _time.time()
        fought = 0
        while _time.time() - t0 < room_timeout:
            r_img = self.nav.capture(check_drift=False)
            r_txt = read_zones_safe(self.nav.vision, r_img, ((20, 10, 520, 125), (20, 520, 1265, 718)))
            if leave_if_leader and any(k in r_txt for k in ("开始挑战", "开始战斗", "踢出")):
                logger.info("[深渊挑战] 检测到成为队长，按防卡房策略退出房间...")
                self.nav.tap_text(["离开队伍", "退出队伍"], roi=(20, 0, 420, 715), wait=1.0, img=r_img, check_drift=False)
                cfm = self.nav.capture(check_drift=False)
                if self.nav.vision.has_text(cfm, ["离开队伍", "确定退出", "确认离开", "解散"], roi=(320, 220, 960, 620)):
                    self.nav.tap_text(["确定", "确认", "离开"], roi=(560, 420, 1020, 640), wait=1.0, img=cfm, check_drift=False)
                break
            own_btn_txt = self.nav.vision.read_text_concat(r_img, roi=(840, 560, 1265, 715))
            if "准备" in own_btn_txt and "取消准备" not in own_btn_txt and "已准备" not in own_btn_txt:
                self.nav.tap_text("准备", roi=(840, 560, 1265, 715), wait=0.8, img=r_img, check_drift=False)
            elif (
                getattr(self.combat, "_looks_like_active_combat_hud", lambda _i: False)(r_img)
                or self.nav.detect_page(r_img) in ("combat_relay", "combat_settle", "combat_result", "combat_pause")
            ):
                # Unknown OCR alone is not proof of entering combat. In this
                # strict-zero-jade flow never try relay (even a purportedly
                # free relay may expose a paid follow-up).
                settled = self.combat.run_until_settled(mode="auto", max_seconds=240, allow_free_relay=False, label="家族深渊")
                if settled:
                    fought += 1
                break
            self.nav.sleep(1.5)
        self._safe_back_to_clan_hall(2)
        # 战斗内扔卡按钮缺实机截图：判定层已就绪(abyss_card_decision battle阶段)，
        # 实际扔卡点击保留 TODO，不盲点。
        return (f"深渊挑战完成 {fought} 场（已结算）；{card_note}" if fought
                else f"深渊未核验完成战斗（防卡房退出/无队伍/未结算）；{card_note}")

    def run_clan_war_only(self) -> TaskResult:
        """Priority Sat/Sun 20:00 (China Time) entry point: jump straight into Clan War (team battle + chests)
        without re-running Clan Pray / Boss / Prep, cleanly returning Home afterwards."""
        import time as _time

        c_cfg=self.cfg.get("clan",{}) or {}
        if not c_cfg.get("enabled",True) or not c_cfg.get("clan_war",True):
            return TaskResult("家族战(周六/日20:00优先参战领箱)", "skipped", "家族战未启用")
        t0 = _time.time()
        prev_inh = bool(getattr(self.nav, "_preempt_inhibited", False))
        setattr(self.nav, "_preempt_inhibited", True)
        try:
            msg_w = self._do_clan_war()
            logger.info("[家族战优先] 执行完成：%s", msg_w)
            self.nav.return_home(max_steps=8)
            has_unverified = any(
                k in msg_w
                for k in ("未核验", "未能", "无法", "超时", "未识别", "未进入", "未完成")
            )
            status = "skipped" if ("跳过" in msg_w and "领箱" not in msg_w) else ("ok" if clan_war_verified_complete(msg_w) and not has_unverified else "partial")
            return TaskResult(
                name="家族战(周六/日20:00优先参战领箱)",
                status=status,
                summary=msg_w,
                details=[msg_w],
                duration_sec=round(_time.time() - t0, 1),
            )
        finally:
            setattr(self.nav, "_preempt_inhibited", prev_inh)

    def run(self) -> TaskResult:
        c_cfg = self.cfg.get("clan", {})
        details = []
        want_pray = bool(c_cfg.get("pray_free", True))
        want_boss = bool(c_cfg.get("boss_claim_and_run", True))
        want_prep = bool(c_cfg.get("prep_dungeon", True))
        want_war = bool(c_cfg.get("clan_war", True))

        def do_war() -> None:
            if self._is_clan_war_done_today():
                logger.info("[家族一站式] 今日家族战已完整领完并核验退出，跳过重复进入。")
                details.append("今日家族战已领完结，跳过重复进入")
                return
            msg_w = self._do_clan_war()
            logger.info("[家族一站式] 家族战：%s", msg_w)
            details.append(msg_w)

        def do_hall_part() -> None:
            if not (want_pray or want_boss or want_prep):
                return
            boss_slot = squad_slot(self.cfg)
            prep_slot = squad_slot(self.cfg, "clan_prep_slot")
            first_slot = boss_slot if want_boss else prep_slot
            blocked = None
            if want_boss or want_prep:
                blocked = self.prepare_squad(first_slot, "家族首领" if want_boss else "备战副本")
                if blocked:
                    details.append(blocked.summary)
                    if not want_pray:
                        return
            entered_clan = False
            for _attempt in range(2):
                if not self.nav.goto_home_entry("clan", wait=3.0, expected_pages=CLAN_DAILY_PAGES):
                    continue
                # Verify we really are in the clan hall before touching anything:
                # an "unknown" landing used to be accepted blindly and the next
                # capture then drifted (2026-12-17: read as summon, looped 5x).
                _img = self.nav.capture(check_drift=False)
                _no_clan_txt = read_zones_safe(self.nav.vision, _img, ((60, 10, 720, 140), (140, 500, 1140, 715)))
                if any(k in _no_clan_txt for k in ("加入家族", "创建家族", "申请加入", "一键申请", "推荐家族")):
                    logger.info("[家族一站式] 当前账号尚未加入家族，跳过家族大厅日常。")
                    details.append("未加入家族，跳过家族日常")
                    self.nav.return_home()
                    return
                _page = self.nav.detect_page(_img)
                if _page in CLAN_DAILY_PAGES or self._is_clan_hall(_img):
                    entered_clan = True
                    break
                logger.warning("[家族一站式] 入口落点核验失败（实际页面=%s），回主界面重试进入家族...", _page)
                try:
                    self.nav.save_shot(_img, "clan_entry_miss", subfolder="errors")
                except Exception:
                    pass
                self.nav.return_home()
            if not entered_clan:
                # 大厅进不去只影响祈福/首领/备战，家族战走主界面独立入口，
                # 不能连带跳过（旧代码直接 return error，家族战永不执行）。
                details.append("未能进入家族大厅（祈福/首领/备战未核验）")
                return
            logger.info("[家族一站式] 已进入家族大厅，依次扫描：家族祈福 → 家族首领 → 备战副本...")

            # 1. Clan Pray (left table wheel)
            if want_pray:
                msg_p = self._do_clan_pray()
                logger.info("[家族一站式] ① 家族祈福：%s", msg_p)
                details.append(msg_p)

            # 2 & 3. Switch to Clan Right Room (strictly verified!) -> Clan Boss + Prep Dungeon
            if (want_boss or want_prep) and not blocked:
                if self._ensure_clan_right_room():
                    if want_boss:
                        msg_b = self._do_clan_boss()
                        logger.info("[家族一站式] ② 家族首领：%s", msg_b)
                        details.append(msg_b)
                    if want_prep:
                        if want_boss and "挑战结算未核验" in msg_b:
                            return
                        if want_boss and prep_slot != boss_slot and prep_slot:
                            if blocked := self.prepare_squad(prep_slot, "备战副本"):
                                details.append(blocked.summary)
                                return
                            if not self.nav.goto_home_entry("clan", wait=3.0, expected_pages=CLAN_DAILY_PAGES):
                                details.append("切队后未能回到家族大厅，备战副本未核验")
                                return
                        msg_pr = self._do_prep_dungeon()
                        logger.info("[家族一站式] ③ 备战副本：%s", msg_pr)
                        details.append(msg_pr)
                else:
                    details.append("未能切入家族右侧大厅")

        # 家族战时段（周六/日20:00后）先家族战后大厅日常：祈福/首领/
        # 备战打完可能错过团队战参战与单场宝箱10分钟窗口。
        war_first = want_war and self._clan_war_schedule_state()[0] == "active"
        if war_first:
            do_war()
            do_hall_part()
        else:
            do_hall_part()
            if want_war and not any("挑战结算未核验" in d for d in details):
                do_war()

        if any("挑战结算未核验" in d for d in details):
            # BaseTask/runner independently verify Home before the next module.
            return TaskResult(self.display_name, "partial", "；".join(details), details=details)

        # Abyss Friday 20:00-21:00 helper (auto-leave-if-leader & room timeout guard)
        if c_cfg.get("abyss_enabled", False):
            details.append(self._do_abyss_friday(c_cfg))

        self.nav.return_home()
        # 关键词判定收紧：子项只要出现失败/未核验措辞，整站不得报 ok。
        # （已完成/已领满/已结算等成功措辞不含下列词，不会误降级。）
        has_unverified = any(
            any(k in d for k in ("未核验", "未能", "无法", "未全部完成", "未领满",
                                 "未正常结算", "超时", "未识别", "已离开",
                                 "检出勾玉", "无可加入", "未进入", "未完成"))
            for d in details
        )
        status = "partial" if has_unverified else "ok"
        if status == "ok":
            logger.info("[家族一站式] ✓ 家族一站式全部检查完成！")
        return TaskResult(self.display_name, status, "；".join(details), details=details)
