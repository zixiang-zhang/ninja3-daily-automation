"""Clan daily tasks: Free Pray, Clan Boss, Prep Dungeon, Clan War, Abyss.

Verified against live 1280x720 Clan screenshots (e09_clan, e09h_clan_right_real, e09i_clan_boss, e09j_clan_prep, e09l_prep_inner):
- NEVER tap (60, 52) while already in Clan Hall (top-left (88, 62) is the Exit-to-Home icon -> causes enter/exit loop!).
- Verify room/sub-screen entry BEFORE interacting and close any stray clan-member profile popup cleanly without aborting Clan.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime
from typing import List

import cv2

from nmd3.tasks.base import BaseTask, TaskResult, read_zones_safe

logger = logging.getLogger("nmd3.tasks.clan")


class ClanDailyTask(BaseTask):
    task_id = "clan_daily"
    display_name = "家族日常(祈福/首领/备战/家族战)"

    def is_enabled(self) -> bool:
        c = self.cfg.get("clan", {})
        if not bool(c.get("enabled", True)):
            return False
        return bool(
            c.get("pray_free", True)
            or int(c.get("pray_jade_count", 0)) > 0
            or c.get("boss_claim_and_run", True)
            or c.get("prep_dungeon", True)
            or c.get("clan_war", True)
            or c.get("abyss_enabled", False)
        )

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
        allow_jade = extra_jade_prays > 0

        # STRICT SAFETY GUARD + POST-CHECK: free pray always allowed; extra jade prays ONLY if explicitly opted in!
        if want_free and (not has_jade) and ("0/5" in txt or "免费" in txt):
            logger.info("[家族祈福] 检测到免费祈福 (%s)，执行祈福...", txt)
            self.nav.tap(305, 650, wait=5.5)  # Wait for lottery wheel spin animation
            self.nav.dismiss_reward_popups(4)
            after_img = self.nav.capture()
            after_txt = self.nav.vision.read_text_concat(after_img, roi=area_roi)
            if (
                self.nav.vision.has_jade_icon(after_img, btn_roi, min_pixels=70)
                or "0/5" not in after_txt
                or "已祈福" in after_txt
            ):
                msg = "免费祈福已完成(已核验)"
            else:
                msg = f"免费祈福未核验完成(仍为:{after_txt})"
        elif has_jade or "祈福" in txt:
            logger.info("[家族祈福] 今日免费祈福已完成或需勾玉 (%s, jade=%s)，安全跳过。", txt, has_jade)
            msg = "今日免费祈福已完成(已核验跳过勾玉)"
        else:
            msg = f"未能核验家族祈福状态({txt})"

        if allow_jade:
            jade_done = 0
            for _ in range(min(extra_jade_prays, 4)):
                cur = self.nav.capture()
                cur_txt = self.nav.vision.read_text_concat(cur, roi=area_roi)
                if "5/5" in cur_txt:
                    break
                logger.info("[家族祈福] 按用户勾玉祈福配置执行第 %d/%d 次额外祈福...", jade_done + 1, extra_jade_prays)
                self.nav.tap(305, 650, wait=5.5)
                self.nav.dismiss_reward_popups(4)
                jade_done += 1
            if jade_done:
                msg += f" + 额外勾玉祈福{jade_done}次"

        self._safe_back_to_clan_hall(1)
        return msg

    def _do_clan_boss(self) -> str:
        # In Clan Right Room: 首领 lantern high up at (225, 168)
        entered = False
        img = None
        for _ in range(2):
            self.nav.tap(225, 168, wait=1.8)
            img = self.nav.capture()
            if self._dismiss_stray_profile(img):
                continue
            boss_txt = read_zones_safe(self.nav.vision, img, ((60, 10, 520, 125), (150, 470, 860, 680)))
            if any(k in boss_txt for k in ("家族首领", "本周已完成首领击杀", "首领击杀", "切换")):
                entered = True
                break
        if not entered or img is None:
            return "未能进入家族首领界面"

        mid_txt = self.nav.vision.read_text_concat(img, roi=(150, 480, 860, 680))

        # Check for claimable rewards first (strictly skip 已领取 & paid buttons; x <= 860 avoids leaderboard!)
        claim_box = self.nav.vision.find_text(img, ["领取奖励", "领取"], roi=(150, 450, 860, 700))
        if claim_box and "已领取" not in claim_box.text:
            c_roi = (max(0, claim_box.x1 - 50), max(0, claim_box.y1 - 20), min(1280, claim_box.x2 + 50), min(720, claim_box.y2 + 20))
            if self.nav.vision.is_safe_non_jade_roi(img, c_roi, strict_no_jade=self.nav.strict_no_jade):
                self.nav.tap(claim_box.cx, claim_box.cy, wait=1.2)
                self.nav.dismiss_reward_popups(3)
                self._safe_back_to_clan_hall(1)
                return "已领取家族首领奖励"

        if "本周已完成首领击杀" in mid_txt or "已击杀" in mid_txt:
            self._safe_back_to_clan_hall(1)
            return "本周首领已击杀"

        # If boss challenge is active (e.g. 挑战 / 开始挑战), enter auto combat
        btn = self.nav.vision.find_text(img, ["挑战", "开始挑战", "进入"], roi=(200, 480, 850, 690))
        if btn and not self.nav.vision.has_jade_icon(img, (btn.x1 - 50, btn.y1 - 20, btn.x2 + 50, btn.y2 + 20)):
            self.nav.tap(btn.cx, btn.cy, wait=3.0)
            self.combat.run_until_settled(mode="auto", max_seconds=150, label="家族首领")
            self._safe_back_to_clan_hall(2)
            return "已参与家族首领(自动战斗)"

        self._safe_back_to_clan_hall(1)
        return "家族首领已检查"

    # Bottom module cards on the 备战副本 page (2026-12-17 screenshots):
    # 消灭蝙蝠 / 切西瓜 / 收集金币 at fixed slots; tapping a card selects it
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
        pairs = re.findall(r"(\d+)/(\d+)", t)
        rows = len(pairs)
        claimed = t.count("已领取")
        return rows, claimed, rows > 0 and claimed >= rows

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
        # Popup X sits at ~(1015, 228) (2026-12-17 screenshot).
        self.nav.tap(1015, 228, wait=0.8)

    def _do_prep_dungeon(self) -> str:
        """备战副本: for EACH of the 3 modules, open 奖励入口 and verify every
        reward tier is 已领取; claim claimable tiers, otherwise tap 挑战 and
        fight, then re-check — exit only when all 3 modules are fully claimed
        (user-verified flow 2026-12-17)."""
        img = self._enter_prep_page()
        if img is None:
            self._safe_back_to_clan_hall(2)
            return "未能进入备战副本界面"

        max_challenges_per_module = max(1, int(self.cfg.get("clan", {}).get("prep_max_challenges_per_module", 6)))
        summaries: List[str] = []
        all_done = True

        for slot_idx, (card_x, card_y) in enumerate(self.PREP_MODULE_SLOTS):
            module_done = False
            challenges = 0
            last_progress_sig = ""
            stagnant = 0
            for _round in range(max_challenges_per_module + 3):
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
                logger.info("[备战副本] %s 奖励核验: %d/%d 档已领取", name, claimed, rows)
                if complete:
                    self._close_prep_rewards()
                    summaries.append(f"{name}奖励全部已领取")
                    module_done = True
                    break

                # Claim any claimable tier first (领取 button, never 已领取).
                claim_btn = None
                for b in self.nav.vision.find_all_text(pop, ["领取"], roi=(600, 240, 1020, 540)):
                    if "已领取" not in b.text:
                        claim_btn = b
                        break
                if claim_btn is not None:
                    logger.info("[备战副本] %s 有可领取奖励档，点击领取...", name)
                    self.nav.tap(claim_btn.cx, claim_btn.cy, wait=1.2)
                    self.nav.dismiss_reward_popups(2)
                    self._close_prep_rewards()
                    continue

                # Progress incomplete -> close popup and challenge.
                self._close_prep_rewards()
                if challenges >= max_challenges_per_module:
                    summaries.append(f"{name}挑战{challenges}次后奖励仍未领满({claimed}/{rows}档)")
                    all_done = False
                    break
                # Stagnation guard: same progress signature after a fight = stuck.
                sig = re.sub(r"\s+", "", pop_txt)
                if sig == last_progress_sig:
                    stagnant += 1
                    if stagnant >= 2:
                        summaries.append(f"{name}进度无变化停止({claimed}/{rows}档已领取)")
                        all_done = False
                        break
                else:
                    stagnant = 0
                    last_progress_sig = sig

                cur = self.nav.capture(check_drift=False)
                btn = self.nav.vision.find_text(cur, "挑战", roi=(900, 390, 1230, 500))
                if btn is None:
                    logger.warning("[备战副本] %s 未找到「挑战」按钮。", name)
                    summaries.append(f"{name}未找到挑战按钮(未核验)")
                    all_done = False
                    break
                challenges += 1
                logger.info("[备战副本] %s 奖励未领满，点击挑战（第%d次）...", name, challenges)
                self.nav.tap(btn.cx, btn.cy, wait=3.0)
                self.combat.run_until_settled(mode="auto", max_seconds=150, label=f"家族备战副本-{name}")
                self.nav.dismiss_reward_popups(2)
            if not module_done:
                all_done = False

        self._safe_back_to_clan_hall(2)
        summary = "；".join(summaries) if summaries else "备战副本已检查"
        if all_done:
            return f"备战副本3个模块奖励全部已领取（{summary}）"
        return f"备战副本未全部完成（{summary}）"

    def _do_clan_war(self) -> str:
        # Return Home and check if 家族战 icon is visible around (140, 365)
        self.nav.clear_expected_pages()
        if not self.nav.return_home():
            return "无法返回主界面检查家族战"
        img = self.nav.capture()
        if not self.nav.vision.has_text(img, "家族战", roi=(80, 310, 210, 425)):
            return "今日非家族战开放时间，跳过"

        self.nav.tap(140, 365, wait=2.0)
        cur = self.nav.capture()
        claimed = 0
        # Claim any available war chests / participation rewards and save screenshot (strictly non-jade!)
        for _ in range(3):
            boxes = self.nav.vision.find_all_text(cur, ["一键领取", "领取奖励", "领取", "开启"], roi=(100, 120, 1200, 680))
            tapped_box = False
            for box in boxes:
                if any(bad in box.text for bad in ("已领取", "已开启", "前往", "购买", "勾玉", "龙玉")):
                    continue
                b_roi = (max(0, box.x1 - 45), max(0, box.y1 - 20), min(1280, box.x2 + 45), min(720, box.y2 + 20))
                if not self.nav.vision.is_safe_non_jade_roi(cur, b_roi, strict_no_jade=self.nav.strict_no_jade):
                    continue
                self.nav.tap(box.cx, box.cy, wait=1.3)
                rew = self.nav.capture(handle_interrupts=False)
                self.nav.save_shot(rew, "clan_war_chest")
                self.nav.dismiss_reward_popups(2)
                claimed += 1
                cur = self.nav.capture()
                tapped_box = True
                break
            if not tapped_box:
                break

        self.nav.return_home()
        return f"家族战检查完成，领箱{claimed}次"

    def _do_abyss_friday(self, c_cfg: dict) -> str:
        """Friday 20:00-21:00 Clan Abyss helper with auto-leave-if-leader & idle-room timeout guard."""
        now = datetime.now()
        if not (now.weekday() == 4 and now.hour == 20):
            return "非周五20:00深渊时段，跳过"

        self.nav.switch_squad_preset(int(self.cfg.get("squad", {}).get("clan_abyss_slot", 0)))
        if not self.nav.goto_home_entry("clan", wait=3.0, expected_pages={"clan", "clan_prep", "profile"}):
            return "深渊无法进入家族"
        if not self._ensure_clan_right_room():
            return "深渊无法切入右侧大厅"

        self.nav.tap(1150, 420, wait=1.8)
        img = self.nav.capture()
        if not self.nav.tap_text("深渊挑战", roi=(640, 490, 1080, 640), wait=1.8, img=img):
            self.nav.tap(860, 560, wait=1.8)

        leave_if_leader = bool(c_cfg.get("abyss_auto_leave_if_leader", True))
        room_timeout = max(30, int(c_cfg.get("abyss_auto_leave_timeout_sec", 90)))
        cur = self.nav.capture()
        if not self.nav.tap_text(["加入队伍", "快捷加入", "开始挑战", "进入"], roi=(200, 480, 1240, 715), wait=2.0, img=cur):
            self._safe_back_to_clan_hall(2)
            return "深渊当前无可加入队伍"

        import time as _time
        t0 = _time.time()
        fought = 0
        while _time.time() - t0 < room_timeout:
            r_img = self.nav.capture(check_drift=False)
            r_txt = read_zones_safe(self.nav.vision, r_img, ((20, 10, 520, 125), (20, 520, 1265, 718)))
            if leave_if_leader and any(k in r_txt for k in ("开始挑战", "开始战斗", "踢出")):
                logger.info("[深渊挑战] 检测到成为队长，按防卡房策略退出房间...")
                self.nav.tap_text(["离开队伍", "退出队伍"], roi=(20, 0, 420, 715), wait=1.0, img=r_img)
                break
            if "准备" in r_txt and "取消准备" not in r_txt and "已准备" not in r_txt:
                self.nav.tap_text("准备", roi=(400, 500, 1260, 715), wait=0.8, img=r_img)
            elif not any(k in r_txt for k in ("离开队伍", "取消准备", "等待", "深渊挑战")):
                self.combat.run_until_settled(mode="auto", max_seconds=240, allow_free_relay=True, label="家族深渊")
                fought += 1
                break
            self.nav.sleep(1.5)
        self._safe_back_to_clan_hall(2)
        return f"深渊挑战完成 {fought} 场" if fought else "深渊已巡检(防卡房退出)"

    def run(self) -> TaskResult:
        c_cfg = self.cfg.get("clan", {})
        details = []
        want_pray = bool(c_cfg.get("pray_free", True)) or (int(c_cfg.get("pray_jade_count", 0)) > 0)
        want_boss = bool(c_cfg.get("boss_claim_and_run", True))
        want_prep = bool(c_cfg.get("prep_dungeon", True))

        if want_pray or want_boss or want_prep:
            if want_prep or want_boss:
                self.nav.switch_squad_preset(int(self.cfg.get("squad", {}).get("clan_prep_slot", 0)))
            entered_clan = False
            for _attempt in range(2):
                if not self.nav.goto_home_entry("clan", wait=3.0, expected_pages={"clan", "clan_pray", "clan_boss", "clan_prep", "profile"}):
                    continue
                # Verify we really are in the clan hall before touching anything:
                # an "unknown" landing used to be accepted blindly and the next
                # capture then drifted (2026-12-17: read as summon, looped 5x).
                _img = self.nav.capture(check_drift=False)
                _page = self.nav.detect_page(_img)
                if _page in ("clan", "clan_pray", "clan_boss", "clan_prep", "profile") or self._is_clan_hall(_img):
                    entered_clan = True
                    break
                logger.warning("[家族一站式] 入口落点核验失败（实际页面=%s），回主界面重试进入家族...", _page)
                try:
                    self.nav.save_shot(_img, "clan_entry_miss", subfolder="errors")
                except Exception:
                    pass
                self.nav.return_home()
            if not entered_clan:
                return TaskResult(self.display_name, "error", "无法进入家族大厅（入口落点核验失败）")
            logger.info("[家族一站式] 已进入家族大厅，依次扫描：①家族祈福 → ②家族首领 → ③备战副本 → ④家族战...")

            # 1. Clan Pray (left table wheel)
            if want_pray:
                msg_p = self._do_clan_pray()
                logger.info("[家族一站式] ① 家族祈福：%s", msg_p)
                details.append(msg_p)

            # 2 & 3. Switch to Clan Right Room (strictly verified!) -> Clan Boss + Prep Dungeon
            if want_boss or want_prep:
                if self._ensure_clan_right_room():
                    if want_boss:
                        msg_b = self._do_clan_boss()
                        logger.info("[家族一站式] ② 家族首领：%s", msg_b)
                        details.append(msg_b)
                    if want_prep:
                        msg_pr = self._do_prep_dungeon()
                        logger.info("[家族一站式] ③ 备战副本：%s", msg_pr)
                        details.append(msg_pr)
                else:
                    details.append("未能切入家族右侧大厅")

        # 4. Clan War (from Home icon when active on war days)
        if c_cfg.get("clan_war", True):
            msg_w = self._do_clan_war()
            logger.info("[家族一站式] ④ 家族战：%s", msg_w)
            details.append(msg_w)

        # 5. Abyss Friday 20:00-21:00 helper (auto-leave-if-leader & room timeout guard)
        if c_cfg.get("abyss_enabled", False):
            details.append(self._do_abyss_friday(c_cfg))

        self.nav.return_home()
        has_unverified = any(
            any(k in d for k in ("未核验", "未能进入", "未能切入", "无法返回", "未全部完成", "未领满"))
            for d in details
        )
        status = "partial" if has_unverified else "ok"
        if status == "ok":
            logger.info("[家族一站式] ✓ 家族一站式全部检查完成！")
        return TaskResult(self.display_name, status, "；".join(details), details=details)
