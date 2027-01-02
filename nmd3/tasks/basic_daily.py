"""Basic daily tasks: Mail, Daily Sign-in, Friends Rice Balls, Rank Prestige, Battle Pass, Limited Events, Redeem Codes."""

from __future__ import annotations

import logging
import re
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

from nmd3.core.gift_codes import GiftCodeLedger, classify_redeem_toast, collect_candidate_codes
from nmd3.tasks.base import BaseTask, TaskResult, read_zones_safe
from nmd3.core.navigator import ClanWarPreemptError, GameNavigator, KickedOfflineError, StopRequested

logger = logging.getLogger("nmd3.tasks.basic")


def _verified_reward_receipt(nav) -> bool:
    """A dismissed generic confirmation is not proof of a reward receipt."""
    raw=nav.capture(handle_interrupts=False,check_drift=False)
    text=nav.vision.read_text_concat(raw,roi=(260,20,1040,205))
    if not isinstance(text,str):return False
    return any(k in text for k in ("恭喜获得","领取成功","签到成功")) and GameNavigator.is_pure_reward_modal(text, "")


class MailClaimTask(BaseTask):
    task_id = "mail_claim"
    display_name = "邮件一键领取与未读消红"
    expectations = (
        "一键领取带附件邮件并消未读红点，跳过无附件/过期邮件",
        "领取后以邮件列表状态复核，不重复领取",
    )

    # Left mail list row centers in 1280x720 (verified on exp_rd_mail_open.png)
    MAIL_ROW_YS = (172, 254, 336, 418, 500, 582)

    def is_enabled(self) -> bool:
        return bool(self.cfg.get("daily", {}).get("mail_claim", True))

    def _checkpoint_can_skip(self,record):
        summary=record.get("summary","")
        return (any(k in summary for k in ("邮箱红点已核验清零","已核验邮箱无待领附件与未读红点")) and
                self._home_badge_absent((1140,10,1188,54)))

    def _fast_cap(self) -> np.ndarray:
        fast_fn = getattr(getattr(self.nav, "adb", None), "screencap_fast", None)
        return fast_fn() if fast_fn is not None else self.nav.capture(check_drift=False)

    def _clear_unread_mail_rows(self) -> int:
        """Click any unread text/title mails (red dot on right corner of left-list card) that 一键领取 cannot clear."""
        read_cnt = 0
        cur = self.nav.capture()
        for _scroll_pass in range(3):
            tried_ys = set()
            for _round in range(6):
                if _round > 0:
                    cur = self._fast_cap()
                tapped_row = False
                for ry in self.MAIL_ROW_YS:
                    if ry in tried_ys:
                        continue  # Avoid infinite re-tap if bag is full and red dot persists on same row!
                    # Red dot sits at top-right of each left-list mail card (x=358..404, y=ry-36..ry+8)
                    dot_roi = (358, max(120, ry - 38), 404, min(615, ry + 10))
                    if self.nav.vision.has_red_dot(cur, dot_roi, min_pixels=18):
                        logger.info("[邮件] 检测到未读邮件红点 (y=%d)，点击阅读并检查附件...", ry)
                        tried_ys.add(ry)
                        self.nav.tap(235, ry, wait=0.75, jitter=8)
                        tapped_row = True
                        # If right mail body happens to have an individual '领取' button, claim it safely!
                        body_img = self.nav.capture()
                        claim_btn = self.nav.vision.find_text(body_img, ["领取"], roi=(620, 520, 1140, 670))
                        if claim_btn and claim_btn.text.strip()=="领取":
                            button_roi=(max(0,claim_btn.x1-35),max(0,claim_btn.y1-18),min(1280,claim_btn.x2+35),min(720,claim_btn.y2+18))
                            if self.nav.vision.is_safe_non_jade_roi(body_img,button_roi,strict_no_jade=True):
                                self.nav.tap(claim_btn.cx, claim_btn.cy, wait=0.9)
                                self.nav.dismiss_reward_popups(2)
                        after_row = self._fast_cap()
                        if not self.nav.vision.has_red_dot(after_row, dot_roi, min_pixels=18):
                            read_cnt += 1
                        cur = after_row
                        break
                if not tapped_row:
                    break
            prev = cur
            self.nav.swipe(235, 540, 235, 190, ms=420, wait=0.65)
            cur = self._fast_cap()
            if self.nav.vision.screen_diff(prev, cur) < 1.5:
                break
        return read_cnt

    def run(self) -> TaskResult:
        if not self.nav.goto_home_entry("mail", wait=1.4, expected_pages={"mail"}):
            return TaskResult(self.display_name, "error", "无法打开邮件界面")

        img = self.nav.capture()
        mail_txt = read_zones_safe(self.nav.vision, img, ((140, 50, 560, 155), (160, 575, 680, 685)))
        if not any(k in mail_txt for k in ("邮件", "一键领取", "删除已读")):
            return TaskResult(self.display_name, "error", "未检测到邮件弹窗")

        self.nav.human_pause(0.4, 0.75)
        # Step 1: Click 一键领取 at (323, 628) for attachment mails
        self.nav.tap_text("一键领取", roi=(220, 580, 430, 680), wait=1.25, img=img)
        claimed_popups = int(self.nav.dismiss_reward_popups(max_clicks=4) or 0)

        # Step 2: Tap any remaining unread pure-text/notice mails (e.g. 来自离的信件 / 恭喜获得称号) to clear their red dots!
        unread_cleared = self._clear_unread_mail_rows()

        self.nav.human_pause(0.35, 0.65)
        # Close mail popup
        self.nav.tap(1170, 92, wait=0.85)
        if not self._home_badge_absent((1140,10,1188,54)):
            return TaskResult(self.display_name,"partial",f"邮件附件弹窗{claimed_popups}次，已清除未读{unread_cleared}封；收尾邮箱红点未核验清零")
        if claimed_popups > 0 and unread_cleared > 0:
            logger.info("[邮件一键领] ✓ 已领附件奖励并清零 %d 封未读红点邮件，直接退出！", unread_cleared)
            return TaskResult(self.display_name, "ok", f"已一键领取邮件附件并清除 {unread_cleared} 封未读红点邮件；邮箱红点已核验清零")
        if claimed_popups > 0:
            logger.info("[邮件一键领] ✓ 已一键领取邮件附件奖励并核验无未读红点，直接退出！")
            return TaskResult(self.display_name, "ok", "已一键领取邮件附件奖励并核验清空；邮箱红点已核验清零")
        if unread_cleared > 0:
            logger.info("[邮件一键领] ✓ 已清零 %d 封未读红点邮件，直接退出！", unread_cleared)
            return TaskResult(self.display_name, "ok", f"已阅读清除 {unread_cleared} 封未读红点邮件；邮箱红点已核验清零")
        logger.info("[邮件一键领] ✓ 邮箱已无待领附件与未读红点，直接退出！")
        return TaskResult(self.display_name, "ok", "已核验邮箱无待领附件与未读红点，直接退出")


class DailySignInTask(BaseTask):
    task_id = "daily_signin"
    display_name = "活动每日签到"
    expectations = (
        "只领今日签到，今日已签则识别已完成直接退出",
        "不点补签、不触发任何付费弹窗",
    )

    # Exact 5-column x centers in 1280x720 (verified against e06_activity.png)
    COL_XS = [360, 560, 760, 960, 1160]

    def is_enabled(self) -> bool:
        return bool(self.cfg.get("daily", {}).get("daily_signin", True))

    def _read_signin_count(self, img) -> int:
        header = self.nav.vision.read_text_concat(img, roi=(540, 215, 930, 280))
        # Require '累计签到 / 签到 / 次' context so an item preview tooltip ('x3') can NEVER be misread as days=3!
        m = re.search(r"(?:累计签到|签到)[^\d]{0,8}(\d+)", header)
        if not m:
            m = re.search(r"(\d+)\s*次", header)
        if m:
            val = int(m.group(1))
            if 0 <= val <= 31:
                return val
        return -1

    @staticmethod
    def _has_claimed_day_card(img, vision, day_num: int) -> bool:
        """Verify positive circular gold checkmark at lower-right of the given `第{day_num}天` card.
        Calibrated on live 01_signin.png: claimed Day 1/2 = area 503..505 px, dark check 264..265 px;
        unclaimed Day 3/4/5 = 0 matches.
        """
        if img is None or getattr(img, "size", 0) == 0 or day_num <= 0:
            return False
        label = f"第{day_num}天"
        box = vision.find_text(img, label, roi=(250, 275, 1265, 690))
        if not box or re.sub(r"\s+", "", box.text) != label:
            return False
        y1, y2 = max(280, box.cy + 145), min(715, box.cy + 205)
        x1, x2 = max(250, box.cx + 49), min(1265, box.cx + 103)
        if y2 <= y1 or x2 <= x1:
            return False
        patch = img[y1:y2, x1:x2]
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        gold = ((hsv[:, :, 0] >= 14) & (hsv[:, :, 0] <= 38) & (hsv[:, :, 1] >= 130) & (hsv[:, :, 2] >= 150)).astype(np.uint8)
        cnt, _, stats, _ = cv2.connectedComponentsWithStats(gold)
        for x, y, w, h, area in stats[1:]:
            if not (17 <= w <= 40 and 17 <= h <= 40 and area >= 150 and 0.6 <= w / h <= 1.5):
                continue
            sub = patch[y : y + h, x : x + w]
            if int((cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY) < 65).sum()) >= 35:
                return True
        return False

    @classmethod
    def _has_claimed_day25_card(cls, img, vision) -> bool:
        """The real 25th reward card ends with a circular gold check at its
        lower right. This is positive monthly-cap evidence, not a failed tap.
        """
        return cls._has_claimed_day_card(img, vision, 25)

    @staticmethod
    def _card_has_claimable_glow(img, box) -> bool:
        """Detect the bright white outer halo around today's actively claimable sign-in card.
        Calibrated on live 01_signin.png: claimable Day 3 = 1003 white-halo px vs 0 px on
        every claimed (Day 1/2) and locked future (Day 4/5) card.
        """
        if img is None or getattr(img, "size", 0) == 0 or box is None:
            return False
        h_img, w_img = img.shape[:2]
        strips = [
            img[max(0, box.cy - 34) : max(1, box.cy - 18), max(0, box.cx - 85) : min(w_img, box.cx + 85)],
            img[max(0, box.cy - 20) : min(h_img, box.cy + 165), max(0, box.cx - 104) : max(1, box.cx - 88)],
            img[max(0, box.cy - 20) : min(h_img, box.cy + 165), min(w_img - 1, box.cx + 88) : min(w_img, box.cx + 104)],
        ]
        glow_px = 0
        for st in strips:
            if st.size == 0:
                continue
            hsv = cv2.cvtColor(st, cv2.COLOR_BGR2HSV)
            glow_px += int(np.count_nonzero((hsv[:, :, 2] >= 230) & (hsv[:, :, 1] <= 45)))
        return glow_px >= 180

    def run(self) -> TaskResult:
        if not self.nav.goto_home_entry("activity", wait=1.5, expected_pages={"activity"}):
            return TaskResult(self.display_name, "error", "无法打开活动界面")

        img = self.nav.capture()
        # Ensure 每日签到 tab is active
        self.nav.tap_text("每日签到", roi=(10, 120, 260, 260), wait=0.8, img=img)
        img = self.nav.capture()

        # If the page itself says today is already signed, do not tap the
        # next day's card (which may open a 补签/paid prompt).
        page_txt = self.nav.vision.read_text_concat(img, roi=(250, 200, 1265, 690))
        if any(k in page_txt for k in ("今日已签到", "今天已签到", "今日已签")):
            self.nav.clear_expected_pages()
            self.nav.tap(1235, 45, wait=0.8)
            return TaskResult(self.display_name, "ok", "今日已签到（页面已确认）")
        days_before = self._read_signin_count(img)
        if days_before < 0:
            self.nav.clear_expected_pages()
            self.nav.return_home()
            return TaskResult(self.display_name, "error", "未识别到「本月累计签到」计数，拒绝假成功")
        # Month-end guard: if player already signed every day of this month (CN game day), finish cleanly!
        import calendar as _calendar
        from datetime import datetime as _dt, timedelta as _td, timezone as _tz
        _game_cn = _dt.now(_tz(_td(hours=8))) - _td(hours=5, minutes=5)
        _days_in_month = _calendar.monthrange(_game_cn.year, _game_cn.month)[1]
        if days_before >= _days_in_month:
            self.nav.clear_expected_pages()
            self.nav.tap(1235, 45, wait=0.8)
            self.nav.return_home()
            return TaskResult(self.display_name, "ok", f"本月签到已全满 ({days_before}/{_days_in_month} 次)")
        if days_before >= 25:
            # Monthly sign-in has at most 25 reward cards (no Day 26 card exists!).
            # Scroll down cleanly to inspect Day 25's gold checkmark; NEVER blind-tap Day 26!
            for _s25 in range(4):
                cur25 = img if _s25 == 0 else self.nav.capture()
                if self._has_claimed_day25_card(cur25, self.nav.vision):
                    self.nav.clear_expected_pages()
                    self.nav.tap(1235, 45, wait=0.8)
                    self.nav.return_home()
                    return TaskResult(
                        self.display_name,
                        "ok",
                        f"本月25天签到奖励已全部领满(累计 {days_before} 次，第25天勾选已核验)",
                    )
                if _s25 < 3:
                    self.nav.swipe(750, 565, 750, 320, ms=650, wait=0.75)
            self.nav.clear_expected_pages()
            self.nav.tap(1235, 45, wait=0.8)
            self.nav.return_home()
            return TaskResult(
                self.display_name,
                "partial",
                f"本月累计签到已达 {days_before} 次，但未核验到第25天勾选标记（绝不盲点第26天）",
            )
        target_day = days_before + 1
        target_row = (target_day - 1) // 5  # 0-based row (0=1..5, 1=6..10, 2=11..15...)
        target_col = (target_day - 1) % 5
        target_x = self.COL_XS[target_col]

        target_txt = f"第{target_day}天"
        below_txt = f"第{target_day + 5}天"
        above_txt = f"第{target_day - 5}天" if target_day > 5 else ""

        tapped_card = False
        got_reward = False
        saw_paid_prompt = False
        target_had_glow = False
        prev_card_gold_checked = False
        _bj_now = _dt.now(_tz(_td(hours=8)))
        # Gentle zero-fling scroll (~1 row per step) to bring target_day cleanly into view
        max_scrolls = max(1, target_row + 1)
        for step in range(max_scrolls + 1):
            cur = self.nav.capture()
            tap_xy = None
            if days_before>=25 and self._has_claimed_day25_card(cur,self.nav.vision):
                self.nav.clear_expected_pages()
                self.nav.return_home()
                return TaskResult(self.display_name,"ok",f"本月25天签到奖励已全部领满(累计 {days_before} 次，第25天勾选已核验)")

            # Method 1: Direct OCR match for "第{target_day}天"
            box = self.nav.vision.find_text(cur, target_txt, roi=(250, 275, 1265, 690))
            if box:
                target_had_glow = self._card_has_claimable_glow(cur, box)
                if days_before > 0:
                    prev_card_gold_checked = self._has_claimed_day_card(cur, self.nav.vision, days_before)
                # Live-verified (01_signin.png): Daily sign-in resets at 00:00 Beijing Time, and the
                # actively claimable card ALWAYS wears a bright white outer glow (~1000 px vs 0 px).
                # If previous card already bears the real gold checkmark AND target_day has NO glow
                # AND days_before >= Beijing calendar day, today's sign-in is positively proven done!
                if (
                    days_before >= _bj_now.day
                    and prev_card_gold_checked
                    and not target_had_glow
                ):
                    logger.info(
                        "[每日签到] 已核验第%d天金勾且%s无亮起光环(本月%d日累计%d次)，今日已签到，直接退出！",
                        days_before, target_txt, _bj_now.day, days_before,
                    )
                    self.nav.clear_expected_pages()
                    self.nav.tap(1235, 45, wait=0.8)
                    self.nav.return_home()
                    return TaskResult(
                        self.display_name,
                        "ok",
                        f"今日已签到（已核验第{days_before}天金勾且{target_txt}明日开放，累计 {days_before} 次）",
                    )
                tap_xy = (box.cx, min(675, box.cy + 85))
                logger.info("[每日签到] 定位到 %s (%d, %d, glow=%s)，点击签到...", target_txt, tap_xy[0], tap_xy[1], target_had_glow)
            else:
                # Method 2: Infer position directly ABOVE "第{target_day + 5}天" (handles top-clipped headers!)
                below_box = self.nav.vision.find_text(cur, below_txt, roi=(250, 420, 1265, 715))
                if below_box:
                    tap_xy = (target_x, max(315, below_box.cy - 135))
                    logger.info("[每日签到] 通过下方 %s 定位到 %s (%d, %d)，点击签到...", below_txt, target_txt, tap_xy[0], tap_xy[1])
                elif above_txt:
                    # Method 3: Infer position directly BELOW "第{target_day - 5}天" if near bottom
                    above_box = self.nav.vision.find_text(cur, above_txt, roi=(250, 275, 1265, 480))
                    if above_box and above_box.cy < 360:
                        tap_xy = (target_x, min(675, above_box.cy + 290))
                        logger.info("[每日签到] 通过上方 %s 定位到 %s (%d, %d)，点击签到...", above_txt, target_txt, tap_xy[0], tap_xy[1])

            if tap_xy is not None:
                # Pre-tap paid-补签 guard: if the target card already says '补签' / shows jade cost, NEVER click it!
                card_roi = (max(250, tap_xy[0] - 95), max(260, tap_xy[1] - 95), min(1265, tap_xy[0] + 95), min(715, tap_xy[1] + 95))
                card_txt = self.nav.vision.read_text_concat(cur, roi=card_roi)
                if "补签" in card_txt:
                    logger.info("[每日签到] 目标卡 %s 为付费「补签」卡，不点击；未核验今日签到状态。", target_txt)
                    self.nav.clear_expected_pages()
                    self.nav.tap(1235, 45, wait=0.8)
                    self.nav.return_home()
                    return TaskResult(self.display_name, "partial", f"今日签到未核验(本月累计 {days_before} 次，已跳过付费补签卡 {target_txt})")
                self.nav.tap(tap_xy[0], tap_xy[1], wait=1.3)
                pop = self.nav.capture(handle_interrupts=False, check_drift=False)
                pop_top = self.nav.vision.read_text_concat(pop, roi=(320, 20, 960, 200))
                pop_mid = self.nav.vision.read_text_concat(pop, roi=(280, 220, 1000, 560))
                if any(k in pop_top for k in ("恭喜获得", "获得奖励", "签到成功", "领取成功")):
                    got_reward = True
                # Require explicit spend/makeup wording (NOT bare '勾玉', which appears in Day 5/10/15/20/25 reward previews!)
                if any(k in pop_mid for k in ("补签", "消耗勾玉", "花费勾玉", "是否消耗", "勾玉不足")):
                    saw_paid_prompt = True
                    if not self.nav.tap_text(["取消", "关闭"], roi=(260, 420, 720, 640), wait=0.8, img=pop, check_drift=False):
                        self.nav.tap(470, 528, wait=0.8, check_drift=False)
                self.nav.dismiss_reward_popups(3)
                tapped_card = True
                break

            if step < max_scrolls:
                # Slow 750ms drag avoids Android inertial overscroll!
                self.nav.swipe(750, 565, 750, 355, ms=750, wait=0.8)

        self.nav.clear_expected_pages()
        after_img = self.nav.capture(check_drift=False)
        days_after = self._read_signin_count(after_img) if self.nav.detect_page(after_img) == "activity" else -1
        # If tapping tomorrow's card opened an item preview tooltip covering the top header, dismiss it & re-read!
        if tapped_card and days_after < 0:
            self.nav.tap(120, 420, wait=0.7, check_drift=False)
            after_img = self.nav.capture(check_drift=False)
            days_after = self._read_signin_count(after_img) if self.nav.detect_page(after_img) == "activity" else -1
        today_label_confirmed = self.nav.detect_page(after_img) == "activity" and any(
            k in self.nav.vision.read_text_concat(after_img, roi=(250, 200, 1265, 690))
            for k in ("今日已签到", "今天已签到", "今日已签")
        )
        if self.nav.detect_page(after_img) == "activity":
            self.nav.tap(1235, 45, wait=0.8)
        # Always leave on Home so the runner's end-of-module check stays quiet
        # (tap(1235,45) alone sometimes missed and forced a recovery warning).
        self.nav.return_home()

        if got_reward or (days_before >= 0 and days_after > days_before):
            return TaskResult(
                self.display_name,
                "ok",
                f"签到成功！本月累计签到 {days_before} → {days_after if days_after >= 0 else target_day} 次 ({target_txt})",
            )
        if today_label_confirmed:
            return TaskResult(self.display_name, "ok", f"今日已签到（页面确认，累计 {days_after if days_after >= 0 else days_before} 次）")
        if saw_paid_prompt:
            return TaskResult(self.display_name, "partial", f"今日签到未核验（累计 {days_before} 次，已拦截付费补签弹窗）")
        if (
            tapped_card
            and days_before > 0
            and days_after == days_before
            and prev_card_gold_checked
            and not target_had_glow
        ):
            return TaskResult(
                self.display_name,
                "ok",
                f"今日已签到（第{days_before}天金勾已核验且{target_txt}未亮起，累计 {days_before} 次）",
            )
        if tapped_card:
            return TaskResult(
                self.display_name,
                "partial",
                f"已点击 {target_txt} 但累计签到未增长({days_before}→{days_after})，未核验签到成功",
            )
        return TaskResult(
            self.display_name,
            "partial",
            f"未定位到 {target_txt} 签到卡，未确认今日是否已签(累计 {days_before} 次)",
        )


class FriendRiceBallTask(BaseTask):
    task_id = "friend_rice_ball"
    display_name = "好友饭团回赠与领取"

    def is_enabled(self) -> bool:
        d = self.cfg.get("daily", {})
        return bool(d.get("friend_rice_ball", True) or d.get("friend_list_extra_send", True))

    def _checkpoint_can_skip(self, record):
        # Only a real daily cap seals receipt; new friends may send more until then.
        d = self.cfg.get("daily", {})
        summary = record.get("summary", "")
        counts = re.findall(r"(\d+)\s*/\s*(\d+)", summary.split("；")[0])
        received = bool(counts and int(counts[-1][0]) >= int(counts[-1][1]) > 0)
        sent = "已达每日赠送上限" in summary or bool(re.search(r"列表补送:\s*15人", summary))
        return ((not d.get("friend_rice_ball", True) or received) and
                (not d.get("friend_list_extra_send", True) or sent))

    def run(self) -> TaskResult:
        d = self.cfg.get("daily", {})
        want_receive = bool(d.get("friend_rice_ball", True))
        want_send = bool(d.get("friend_list_extra_send", True))
        if not self.nav.goto_home_entry("friends", wait=1.5, expected_pages={"friends"}):
            return TaskResult(self.display_name, "error", "无法打开好友界面")

        details = []
        receive_verified = not want_receive
        return_verified = not want_receive
        send_cap_reached = False
        if want_receive:
            def read_popup():
                frame = self.nav.capture(handle_interrupts=False, check_drift=False)
                header = self.nav.vision.read_text_concat(frame, roi=(500, 20, 1120, 95)) or ""
                # 好友列表右上角本身也有「收取饭团」，不能作为已打开弹窗的依据。
                match = re.search(r"今日[已己]领取\s*[:：]?\s*(\d{1,2})\s*[/／]\s*15(?!\d)", header)
                count = int(match[1]) if match else None
                return frame, count if count is not None and count <= 15 else None

            def open_popup():
                frame, count = read_popup()
                if count is None and self.nav.detect_page(frame) == "friends":
                    self.nav.tap(1216, 70, wait=1.2)
                    frame, count = read_popup()
                    if count is None:
                        self.nav.sleep(.6)
                        frame, count = read_popup()
                return frame, count

            img, before = open_popup()
            if before is None:
                self.nav.return_home()
                return TaskResult(self.display_name, "partial", "未核验收取饭团弹窗今日领取数")
            before_str = f"{before}/15"
            logger.info("[好友饭团] 回赠前今日已收 %s", before_str)
            returned = self.nav.tap_text("全部回赠", roi=(280, 610, 560, 695), wait=.35, img=img)
            if returned:
                toast = self.nav.capture(handle_interrupts=False, check_drift=False)
                hint = self.nav.vision.read_text_concat(toast, roi=(280, 175, 990, 340)) or ""
                self.nav.dismiss_reward_popups(2)
                send_cap_reached = any(k in hint for k in ("最多赠送", "赠送上限"))
                return_verified = send_cap_reached or any(k in hint for k in ("赠送成功", "回赠成功", "已回赠"))
                logger.info("[好友饭团] 已点全部回赠，提示核验=%s", return_verified)
            img, current = open_popup()
            if current is not None and current < 15 and self.nav.tap_text(
                "全部收取", roi=(770, 610, 1060, 695), wait=1.2, img=img
            ):
                self.nav.dismiss_reward_popups(2)

            _, after = open_popup()
            after_str = f"{after}/15" if after is not None else ""
            receive_verified = after == 15
            if before_str and after_str and before_str != after_str:
                details.append(f"饭团今日已领取: {before_str} → {after_str}")
            elif after_str:
                details.append(f"饭团今日已领取: {after_str}")
            else:
                details.append("饭团领取次数未核验")

            # Close popup by tapping outside left margin ONLY if popup is still open
            # (tapping (60, 50) when popup already closed hits Friends back-arrow and crashes want_send!)
            if return_verified:
                details.append("已达每日赠送上限" if send_cap_reached else "回赠成功(已核验)")
            elif returned:
                details.append("已点全部回赠，等待核验")
            else:
                details.append("全部回赠按钮未核验")
            if after is not None:
                self.nav.tap(60, 50, wait=0.8)

        # Step 2: Optional extra send to friends in friend list who have bright orange send arrow
        sent_count = 0
        send_unverified = False
        if want_send and not send_cap_reached:
            row_rois = [
                (1140, 195, 1255, 280),
                (1140, 295, 1255, 380),
                (1140, 395, 1255, 480),
                (1140, 495, 1255, 580),
                (1140, 595, 1255, 680),
            ]
            previous_page = None
            for scroll_round in range(5):
                cur = self.nav.capture()
                if self.nav.detect_page(cur) != "friends":
                    send_unverified = True
                    break
                if previous_page is not None and self.nav.vision.screen_diff(
                    previous_page, cur, roi=(290, 190, 750, 675)
                ) < 1.5:
                    break
                for r in row_rois:
                    if self.nav.vision.has_orange_send_arrow(cur, r):
                        cx = (r[0] + r[2]) // 2
                        cy = (r[1] + r[3]) // 2
                        # Live-verified: when daily send cap (15/15) is already reached via 一键回赠,
                        # remaining friends still show orange arrows and tapping pops a short (~1s) toast
                        # 「每日最多赠送15个饭团」 at y=225..285! Sample fast at ~0.22s to catch it!
                        self.nav.tap(cx, cy, wait=0.22)
                        toast_img = (
                            self.nav.adb.screencap_fast()
                            if getattr(self.nav, "adb", None) is not None and hasattr(self.nav.adb, "screencap_fast")
                            else self.nav.capture(handle_interrupts=False, check_drift=False)
                        )
                        raw_toast = self.nav.vision.read_text_concat(toast_img, roi=(240, 180, 1040, 340))
                        toast_txt = raw_toast if isinstance(raw_toast, str) else ""
                        if any(k in toast_txt for k in ("每日最多赠送", "最多赠送", "赠送上限", "已达上限")):
                            logger.info("[好友饭团] 检测到每日赠送上限提示(%s)，今日赠送已满，停止列表补送。", toast_txt[:30])
                            send_cap_reached = True
                            break
                        self.nav.sleep(0.25)
                        after = self.nav.capture()
                        if self.nav.detect_page(after) != "friends":
                            send_unverified = True
                            break
                        if self.nav.vision.has_orange_send_arrow(after, r):
                            send_unverified = True
                            logger.warning("[好友饭团] 点击补送后同一位置仍有橙色箭头，未核验发送；不再重复点击该行。")
                            break
                        else:
                            sent_count += 1
                        cur = after
                        if sent_count >= 15:
                            break
                if send_cap_reached or send_unverified or self.nav.detect_page(cur) != "friends" or sent_count >= 15:
                    break
                if scroll_round < 4:
                    previous_page = cur
                    self.nav.swipe(700, 600, 700, 240, ms=400, wait=0.8)
            if send_cap_reached:
                details = [
                    "已点全部回赠(已达每日赠送上限)" if item == "已点全部回赠，等待核验" else item
                    for item in details
                ]
            details.append(f"列表补送: {sent_count}人" + ("(已达每日赠送上限)" if send_cap_reached else ""))
            if send_unverified:
                details.append("列表补送部分未核验")

        self.nav.return_home()
        if not receive_verified:
            details.append("今日饭团未达领取上限或未核验，待新饭团")
        sent = send_cap_reached or sent_count >= 15
        verified = receive_verified and not send_unverified and (sent if want_send else return_verified)
        return TaskResult(self.display_name, "ok" if verified else "partial", "；".join(details), details=details)


class RankPrestigeTask(BaseTask):
    task_id = "rank_prestige_claim"
    squad_key = "arena_slot"
    display_name = "忍阶每日任务与声望宝箱"

    def is_enabled(self) -> bool:
        return bool(self.cfg.get("daily", {}).get("rank_prestige_claim", True))

    def _checkpoint_can_skip(self, record) -> bool:
        summary=record.get("summary","")
        if (not self._weekly_rank_record() or getattr(self.nav,"_pending_rank_quests",[]) or
                not any(k in summary for k in ("忍阶每日任务已全部完成(已核验)","其余忍阶每日任务与宝箱均已完成","回领核验忍阶每日任务已全部完成"))):
            return False
        # A fresh home red dot may announce newly unlocked mainline/box rewards.
        # No panel visit unless the already verified tasks have new evidence.
        try:
            im=self.nav.capture(handle_interrupts=False,check_drift=False)
            return self.nav.is_home(im) and not self.nav.vision.has_red_dot_badge(im,(0,10,125,112),threshold=.58)
        except (StopRequested, KickedOfflineError, ClanWarPreemptError):raise
        except Exception:return False

    def _rank_week_key(self):
        from datetime import timedelta
        # Game weekly reset is Sunday 05:00 CN; _game_day already applies
        # the 05:05 safety buffer. Keep the ISO Monday label for compatibility.
        day=self._game_day()+timedelta(days=1)
        return day-timedelta(days=day.weekday())

    def _weekly_rank_record(self):
        try:
            return self._checkpoint_store().get_record("_rank_weekly_random_items",day=self._rank_week_key())
        except Exception:
            return None

    def _weekly_rank_state(self,img):
        if self.nav.detect_page(img)!="rank":return "unknown"
        text=(self.nav.vision.read_text_concat(img,roi=(540,215,1110,545)) or "").replace(" ","")
        next_tab=self.nav.vision.has_text(img,["下一忍阶"],roi=(980,640,1275,718))
        if not next_tab:return "unknown"
        if "每周随机道具" in text and "领取" in text:return "ready"
        if "每周随机获得道具" in text and ("得分加成" in text or "忍币加成" in text):return "claimed"
        return "unknown"

    def _check_weekly_rank_items(self,img):
        if self._weekly_rank_record():
            return True,"忍阶每周道具本周已核验领取"
        state=self._weekly_rank_state(img)
        if state=="unknown" and self.nav.detect_page(img)=="rank":
            if self.nav.tap_text("当前忍阶",roi=(980,640,1275,718),wait=1.1,img=img,check_drift=False):
                img=self.nav.capture(check_drift=False);state=self._weekly_rank_state(img)
        clicked=False
        if state=="ready":
            self.nav.tap(800,365,wait=1.2,check_drift=False)
            self.nav.dismiss_reward_popups(3)
            clicked=True
            for _ in range(3):
                img=self.nav.capture(check_drift=False);state=self._weekly_rank_state(img)
                if state=="claimed":break
                self.nav.sleep(.5)
        if state!="claimed":return False,"忍阶每周道具状态未核验"
        msg="忍阶每周随机道具已领取并核验" if clicked else "忍阶每周道具本周已领取(实机核验)"
        if not self._safety_cfg().get("_disable_checkpoint_write",False):
            try:self._checkpoint_store().mark_completed("_rank_weekly_random_items",summary=msg,day=self._rank_week_key())
            except Exception:pass
        return True,msg

    def _open_next_rank_page(self) -> bool:
        if not self.nav.goto_home_entry("rank", wait=1.5, expected_pages={"rank"}):
            return False
        img = self.nav.capture()
        if not getattr(self,"_rank_weekly_checked",False):
            self._rank_weekly_ok,self._rank_weekly_summary=self._check_weekly_rank_items(img)
            self._rank_weekly_checked=True
            img=self.nav.capture(check_drift=False)
        # IMPORTANT: If a rank reward/daily quest is ready, tapping 绝忍 may open 下一忍阶 directly!
        # Strictly match right-panel quest headers ('忍阶宝箱 / 每日任务 / 主线任务') in (580,100,1265,340)
        # so '当前忍阶' overview screen NEVER fools this check, and NEVER tap (1150, 685) when already on 下一忍阶!
        header_roi = (580, 100, 1265, 340)
        if self.nav.vision.has_text(img, ["忍阶宝箱", "每日任务", "主线任务"], roi=header_roi):
            if hasattr(self.nav, "sleep"):
                self.nav.sleep(0.35)
            return True
        if self.nav.tap_text("下一忍阶", roi=(980, 640, 1275, 718), wait=1.4, img=img):
            for wait_try in range(2):
                chk = self.nav.capture()
                if self.nav.vision.has_text(chk, ["忍阶宝箱", "每日任务", "主线任务"], roi=header_roi):
                    if hasattr(self.nav, "sleep"):
                        self.nav.sleep(0.35)
                    return True
                if wait_try == 0 and hasattr(self.nav, "sleep"):
                    self.nav.sleep(0.6)
        return False

    @classmethod
    def find_green_completed_quest_rows(cls, img: np.ndarray) -> List[int]:
        """Detect bright-green completed quest cards (BOTH 每日任务 & 主线任务) in the right button column
        (x=1075..1225, y=255..675) in <0.5ms.
        Verified on live cur_screen.png: uncompleted yellow/blue cards have 0.0000 green pixels in this column
        (their thin progress bar stays left of x=1040), whereas completed cards turn solid bright green across
        the entire card including the right column — catching completed quests immediately on first entry even
        when OCR misses low-contrast button text or text reads '已完成' / '点击完成'!
        """
        if img is None or img.size == 0 or img.shape[0] < 675 or img.shape[1] < 1225:
            return []
        col = img[255:675, 1075:1225]
        hsv = cv2.cvtColor(col, cv2.COLOR_BGR2HSV)
        green_mask = (
            (hsv[:, :, 0] >= 34)
            & (hsv[:, :, 0] <= 86)
            & (hsv[:, :, 1] >= 65)
            & (hsv[:, :, 2] >= 115)
        )
        row_frac = green_mask.mean(axis=1)
        runs: List[Tuple[int, int]] = []
        in_band = False
        band_start = 0
        for y_off, frac in enumerate(row_frac):
            if frac >= 0.28:
                if not in_band:
                    in_band = True
                    band_start = y_off
            else:
                if in_band:
                    runs.append((band_start, y_off))
                    in_band = False
        if in_band:
            runs.append((band_start, len(row_frac)))
        if not runs:
            return []
        # Merge thin text-line dips (<=14px) inside a single 75px quest card
        merged: List[Tuple[int, int]] = [runs[0]]
        for s, e in runs[1:]:
            ps, pe = merged[-1]
            if s - pe <= 14:
                merged[-1] = (ps, e)
            else:
                merged.append((s, e))
        ys: List[int] = []
        for s, e in merged:
            if (e - s) >= 28 and float(green_mask[s:e, :].mean()) >= 0.38:
                ys.append(255 + (s + e) // 2)
        return ys

    def _read_active_daily_quests(self, img) -> List[Tuple[str, str, Tuple[int, int]]]:
        """Parse 每日任务 cards strictly ABOVE '主线任务' in 下一忍阶 page.
        Returns list of (quest_text, button_text, tap_xy).
        """
        full_panel = self.nav.vision.read_text_concat(img, roi=(600, 215, 1245, 560))
        if "每日任务已完成" in full_panel:
            return []

        main_box = self.nav.vision.find_text(img, "主线任务", roi=(600, 240, 860, 660))
        main_y = main_box.y1 if main_box else 460

        quests: List[Tuple[str, str, Tuple[int, int]]] = []
        # Each daily quest bar is ~76px tall (84px stride) starting at y=276
        for slot_y1 in (276, 360, 444):
            slot_y2 = slot_y1 + 80
            if slot_y1 + 25 >= main_y:
                break
            q_txt = self.nav.vision.read_text_concat(img, roi=(612, slot_y1, 1075, min(slot_y2, main_y))).strip()
            btn_txt = self.nav.vision.read_text_concat(img, roi=(1075, slot_y1, 1275, min(slot_y2, main_y))).strip()
            if q_txt and len(q_txt) >= 3:
                quests.append((q_txt, btn_txt, (1175, (slot_y1 + min(slot_y2, main_y)) // 2)))
        return quests

    def _claim_all_ready_on_rank_page(self) -> int:
        claimed = 0
        last_green_y: Optional[int] = None
        same_green_hits = 0
        for _ in range(10):
            cur = self.nav.capture()
            # 1. Primary: HSV bright-green completed quest cards (BOTH 每日任务 & 主线任务)
            green_ys = self.find_green_completed_quest_rows(cur)
            if green_ys:
                gy = green_ys[0]
                if last_green_y is not None and abs(gy - last_green_y) <= 18:
                    same_green_hits += 1
                    if same_green_hits >= 2:
                        logger.warning("[忍阶] 同一绿色任务卡 (1150, %d) 连续点击未消失，停止重复点击。", gy)
                        break
                else:
                    last_green_y = gy
                    same_green_hits = 0
                logger.info("[忍阶] 检测到绿色已完成任务卡 (1150, %d)，立即点击领取声望！", gy)
                self.nav.tap(1150, gy, wait=1.0)
                self.nav.dismiss_reward_popups(2)
                claimed += 1
                continue

            # 2. Fallback: OCR '点击领取 / 领取 / 点击完成' in right button column
            boxes = self.nav.vision.find_all_text(cur, ["点击领取", "领取", "点击完成"], roi=(1050, 240, 1275, 690))
            target_box = next(
                (b for b in boxes if not any(bad in b.text for bad in ("已领取", "己领取", "前往"))),
                None,
            )
            if target_box:
                logger.info(
                    "[忍阶] 检测到可领取任务按钮「%s」(%d, %d)，点击领取声望...",
                    target_box.text,
                    target_box.cx,
                    target_box.cy,
                )
                self.nav.tap(target_box.cx, target_box.cy, wait=1.0)
                self.nav.dismiss_reward_popups(2)
                claimed += 1
                last_green_y = None
                same_green_hits = 0
            else:
                break

        # 3. Check 忍阶宝箱 at (1156, 136) up to 3 times (claiming quests above may fill 1+ chests!)
        prev_prog: Optional[str] = None
        for chest_try in range(3):
            cur = self.nav.capture()
            prog_txt = self.nav.vision.read_text_concat(cur, roi=(1050, 185, 1245, 232))
            m = re.search(r"(\d+)\s*/\s*(\d+)", prog_txt)
            chest_full = bool(m and int(m.group(1)) >= int(m.group(2)) > 0)
            has_chest_dot = self.nav.vision.has_red_dot(cur, (1080, 75, 1245, 200))
            if not (chest_full or has_chest_dot):
                break
            if chest_try > 0 and prev_prog == prog_txt and not has_chest_dot:
                break
            prev_prog = prog_txt
            logger.info("[忍阶] 检测到忍阶宝箱可领取 (%s, red_dot=%s)，点击开启...", prog_txt, has_chest_dot)
            self.nav.tap(1156, 136, wait=1.3)
            self.nav.dismiss_reward_popups(3)
            claimed += 1
        return claimed

    def _do_arena_run_from_rank(self, tap_xy: Tuple[int, int], quest_text: str = "") -> str:
        """Jump from 忍阶每日任务 Arena quest -> run 1 battle-tested Arena match via ArenaDailyTask engine.
        Returns 'ok', 'no_ticket', 'jade_blocked', or 'not_started'.
        """
        from nmd3.tasks.duel_arena import ArenaDailyTask
        from nmd3.core.navigator import arena_settlement_lockout_text, handle_arena_weekly_settle

        a_cfg = self.cfg.get("duel", {}).get("arena", {})
        difficulty = "疾风模式" if "疾风" in quest_text else str(a_cfg.get("difficulty", "经典模式"))
        priority_ult = any(k in quest_text for k in ("忍术", "大招"))
        logger.info("[忍阶每日任务] 点击前往执行「%s」(模式=%s)...", quest_text or "竞技场跑酷", difficulty)
        self.nav.clear_expected_pages()
        self.nav.tap(tap_xy[0], tap_xy[1], wait=2.2, check_drift=False)
        self.nav.dismiss_reward_popups(2)
        img = None
        already_prep = False
        for _wait_i in range(10):
            img = self.nav.capture(check_drift=False)
            pg = self.nav.detect_page(img)
            if pg == "arena_weekly_settle" or handle_arena_weekly_settle(self.nav, img) is True:
                logger.info("[忍阶每日任务] 已确认竞技场每周结算弹窗，等待进入竞技场...")
                self.nav.sleep(0.8)
                continue
            if pg == "reward_modal":
                self.nav.dismiss_reward_popups(2)
                continue
            right_panel_txt = self.nav.vision.read_text_concat(img, roi=(740, 95, 1265, 710))
            already_prep = any(k in right_panel_txt for k in ("备战道具", "饭团选择", "开始游戏")) and not any(
                k in right_panel_txt for k in ("经典模式", "疾风模式", "周常挑战")
            )
            if already_prep or pg == "arena":
                break
            mid_txt = self.nav.vision.read_text_concat(img, roi=(180, 160, 1100, 660)) or ""
            if arena_settlement_lockout_text(mid_txt):
                logger.info("[忍阶每日任务] 竞技场排位结算/封榜中(%s)，暂不跑图。", mid_txt[:40])
                if not self.nav.vision.has_paid_currency(img, (300, 420, 980, 660), is_price_strip=False):
                    self.nav.tap_text(["确定", "知道了", "关闭"], roi=(320, 440, 960, 660), wait=0.8, img=img, check_drift=False)
                return "settlement_lockout"
            self.nav.sleep(0.8)
        if img is None or (not already_prep and self.nav.detect_page(img) != "arena"):
            logger.warning("[忍阶每日任务] 点击前往后未进入竞技场界面(当前=%s)，取消执行避免盲点。", self.nav.detect_page(img) if img is not None else "none")
            return "not_started"
        self.nav.set_expected_pages({"arena", "arena_weekly_settle", "reward_modal"})
        return ArenaDailyTask.run_single_arena_match(
            self.nav,
            self.combat,
            a_cfg,
            difficulty,
            run_label="忍阶每日-竞技场",
            priority_ult=priority_ult,
            already_in_prep=already_prep,
        )

    def _replay_3v3_route_if_selected(self) -> None:
        """Replay the user-selected recorded route for the fixed-map section,
        then hand over to auto-combat at the boss (see nmd3/core/route.py).
        No route selected / file missing / template not yet recorded over:
        skip silently and let auto-combat handle the whole match."""
        route_name = str(self.cfg.get("duel", {}).get("route_3v3", "") or "").strip()
        if route_name in ("", "不使用跑法"):
            return
        from nmd3.core.route import Route, RoutePlayer, routes_dir

        if route_name == "自动识别地图":
            # OCR the loading/select screens until a known map name appears,
            # then pick: user's own route for that map first, bundled
            # default second (see route.resolve_route).
            from nmd3.core.route import detect_difficulty, detect_map_name, resolve_route

            map_name = ""
            difficulty = ""
            for _ in range(40):
                frame = self.nav.capture(check_drift=False)
                _txt = self.nav.vision.read_text_concat(frame)
                map_name = detect_map_name(_txt)
                difficulty = detect_difficulty(_txt)
                if map_name:
                    break
                if self.combat._looks_like_active_combat_hud(frame):
                    break
                self.nav.sleep(0.8)
            style = {"无伤": "no_damage", "一速": "speed", "金币": "coins"}.get(str(self.cfg.get("duel", {}).get("route_3v3_style", "") or ""), str(self.cfg.get("duel", {}).get("route_3v3_style", "") or ""))
            _per_map = (self.cfg.get("duel", {}).get("route_map_styles", {}) or {}).get(f"{difficulty}-{map_name}", "默认跑法")

            _owner_pref = "default" if _per_map == "默认跑法" else ""
            _named_route = None
            if _per_map not in ("默认跑法", "无伤", "一速", "金币", "自定义"):
                from nmd3.core.route import Route as _R, list_routes as _lr
                for _p in _lr("3v3"):
                    try:
                        _r = _R.load(_p)
                    except Exception:
                        continue
                    if _r.name == _per_map and _r.difficulty == difficulty and _r.map_name == map_name:
                        _named_route = _p
                        break

            _style_cn = {"无伤": "no_damage", "一速": "speed", "金币": "coins", "自定义": "custom"}

            if _per_map in _style_cn:

                style = _style_cn[_per_map]

            resolved = _named_route or resolve_route("3v3", map_name, style, difficulty=difficulty, owner_pref=_owner_pref)
            if resolved is None:
                logger.warning("[跑法] 地图「%s」暂无可用跑法（默认/自录都没有），改用纯自动战斗。", map_name or "未识别")
                return
            logger.info("[跑法] 识别到地图「%s」，选用跑法 %s。", map_name or "通用", resolved.name)
            route_name = resolved.name
        path = routes_dir() / route_name
        if not path.exists():
            logger.warning("[跑法] 选定的路线文件不存在：%s，改用纯自动战斗。", route_name)
            return
        try:
            route = Route.load(path)
        except Exception as exc:
            logger.warning("[跑法] 路线文件读取失败（%s），改用纯自动战斗。", exc)
            return
        if route.is_template:
            logger.warning("[跑法] 「%s」还是模板未录制，请先用 record_route.py 录一遍覆盖。", route.name)
            return
        try:route=self.nav.adb.prepare_background_route(route)
        except Exception as exc:logger.warning("[跑法] 后台触控不可用，不抢鼠标：%s",exc);return
        # Wait for combat HUD (t=0 alignment), up to 30s of loading/matching.
        import time as _time

        deadline = _time.time() + 30
        combat_started_at = None
        while _time.time() < deadline:
            capture_started_at = _time.perf_counter()
            img = self.nav.adb.screencap_fast()
            capture_finished_at = _time.perf_counter()
            if self.combat._looks_like_active_combat_hud(img):
                combat_started_at = (capture_started_at + capture_finished_at) / 2
                break
            self.nav.sleep(0.5)
        else:
            logger.warning("[跑法] 等待战斗画面超时，改用纯自动战斗。")
            return

        def should_stop() -> str:
            frame = self.nav.adb.screencap_fast()
            if route.stop_on_boss and self.combat.has_boss_hp_bar(frame):
                return "boss"
            if not self.combat._looks_like_active_combat_hud(frame):
                return "settlement"
            return ""

        player = RoutePlayer(
            route,
            tap=lambda x, y: self.nav.adb.tap(x, y, jitter=2, delay_after=0.0),
            swipe=lambda x, y, x2, y2, d: self.nav.adb.swipe(x, y, x2, y2, duration_ms=d),
            should_stop=should_stop,
            touch_frame=self.nav.adb.inject_touch_frame,
            release_touches=self.nav.adb.release_route_touches,
        )
        player.play(t0=combat_started_at)

    def claim_only_return_pass(self) -> Tuple[int, List[str]]:
        """Lightweight post-daily return visit to 忍阶「下一忍阶」:
        claims any daily/main quest cards that turned green during subsequent modules (Bounty/VillageTrial/Workshop/etc.)
        plus any newly filled 忍阶宝箱, then updates `_pending_rank_quests` and returns Home cleanly.
        """
        if not self._open_next_rank_page():
            self.nav.return_home()
            return 0, list(getattr(self.nav, "_pending_rank_quests", []))
        claimed = self._claim_all_ready_on_rank_page()
        final_img = self.nav.capture(check_drift=False)
        if hasattr(self.nav, "detect_page") and self.nav.detect_page(final_img) != "rank":
            self.nav.return_home()
            return claimed, list(getattr(self.nav, "_pending_rank_quests", []))
        remaining_quests = self._read_active_daily_quests(final_img)
        if not remaining_quests and "每日任务已完成" not in (self.nav.vision.read_text_concat(final_img,roi=(600,215,1245,560)) or ""):
            self.nav.return_home()
            return claimed, list(getattr(self.nav,"_pending_rank_quests",[])) or ["忍阶每日任务未核验"]
        rem_names = [q for q, _, _ in remaining_quests]
        pending_non_3v3 = [q for q in rem_names if "3V3" not in q.upper()]
        setattr(self.nav, "_pending_rank_quests", pending_non_3v3)
        if not getattr(self,"_rank_weekly_ok",False):
            rem_names.append("忍阶每周随机道具未核验")
        self.nav.return_home()
        return claimed, rem_names

    def run(self) -> TaskResult:
        setattr(self.nav, "_pending_rank_quests", [])
        if not self._open_next_rank_page():
            self.nav.return_home()
            return TaskResult(self.display_name, "error", "无法打开忍阶「下一忍阶」界面")

        details: List[str] = [getattr(self,"_rank_weekly_summary","忍阶每周道具状态未核验")]
        claimed = self._claim_all_ready_on_rank_page()

        auto_do = bool(self.cfg.get("daily", {}).get("rank_auto_do_daily_quests", True))
        arena_runs_done = 0
        arena_squad_checked = False
        rice_ball_shortage = False
        on_rank_page = True
        logged_initial_quests = False
        if auto_do:
            noted_3v3 = False
            seen_quest_states = set()
            stagnant = 0
            arena_blocked = False
            while True:
                cur = self.nav.capture()
                quests = self._read_active_daily_quests(cur)
                if not quests:
                    break
                quest_state = tuple((re.sub(r"\s+","",q),re.sub(r"\s+","",b)) for q,b,_ in quests)
                if quest_state in seen_quest_states:
                    stagnant += 1
                    if stagnant >= 2:
                        details.append("忍阶每日任务连续两次无已核验进展，保留待续做")
                        break
                else:
                    seen_quest_states.add(quest_state)
                    stagnant = 0
                    self.note_progress("rank_daily",quest_state)
                if not logged_initial_quests:
                    logged_initial_quests = True
                    logger.info(
                        "[忍阶每日任务] 记录今日未完成每日任务 (%d项): %s",
                        len(quests),
                        "、".join(q for q, _, _ in quests),
                    )
                claimed_in_place = False
                navigated_away = False
                for q_txt, btn_txt, tap_xy in quests:
                    if (
                        any(k in btn_txt for k in ("领取", "点击完成"))
                        and not any(bad in btn_txt for bad in ("已领取", "己领取", "已完成", "未完成", "不可领取", "前往"))
                    ):
                        logger.info("[忍阶每日任务] 任务「%s」可直接领取 (%s)，原地点击领取！", q_txt, btn_txt)
                        self.nav.tap(tap_xy[0], tap_xy[1], wait=1.0)
                        self.nav.dismiss_reward_popups(2)
                        claimed += 1
                        claimed_in_place = True
                        break
                    if "3V3" in q_txt.upper():
                        if not noted_3v3:
                            noted_3v3 = True
                            # User explicitly requested NOT automating 3V3 matches for now
                            details.append("跳过3V3每日任务(暂不自动打3V3)")
                        continue
                    is_arena_quest = any(k in q_txt for k in ("竞技场", "竞技", "跑酷", "场酷", "酷1次", "酷2次", "酷3次", "经典模式", "疾风模式"))
                    if is_arena_quest and not arena_blocked and not rice_ball_shortage:
                        if not arena_squad_checked and self.required_squad_slot():
                            if blocked := self.prepare_squad(label="忍阶竞技场"):
                                return blocked
                            arena_squad_checked = True
                            # Switching left the rank page. Re-read the quest before using any coordinates.
                            if not self._open_next_rank_page():
                                return TaskResult(self.display_name, "partial", "切队后未核验回到忍阶页面")
                            claimed_in_place = True
                            break
                        res_arena = self._do_arena_run_from_rank(tap_xy, q_txt)
                        navigated_away = True
                        if res_arena == "ok":
                            arena_runs_done += 1
                        elif res_arena == "no_ticket":
                            rice_ball_shortage = True
                            details.append("忍阶竞技场任务因饭团不足暂退，待饭团恢复再来续跑")
                        elif res_arena == "settlement_lockout":
                            details.append("忍阶竞技场任务因排位结算/封榜暂缓，待结算结束后重试")
                            arena_blocked = True
                        elif res_arena == "timeout":
                            details.append("忍阶竞技场跑图超时已安全退出")
                            arena_blocked = True
                        else:
                            # Could not start Arena run -> don't spin infinitely
                            arena_blocked = True
                        break
                if claimed_in_place:
                    # Stay right on 下一忍阶 (NEVER exit & re-enter Home!) and sweep any newly green cards / chests!
                    claimed += self._claim_all_ready_on_rank_page()
                    continue
                if not navigated_away:
                    break
                # Re-open 下一忍阶 to claim newly completed prestige rewards & check if multi-run Arena quest is finished!
                if not self._open_next_rank_page():
                    on_rank_page = False
                    break
                claimed += self._claim_all_ready_on_rank_page()
                if rice_ball_shortage:
                    break
            if arena_runs_done > 0:
                details.append(f"忍阶每日竞技场跑图x{arena_runs_done}")

        if claimed > 0:
            details.insert(0, f"领取忍阶声望/宝箱 {claimed} 项")

        # NEVER read daily quest cards off-page (prevents hallucinating stray numbers like '9513' from combat/lobby!)
        if not on_rank_page:
            self.nav.return_home()
            details.append("未能返回忍阶页复核每日任务")
            return TaskResult(
                self.display_name,
                "partial",
                "；".join(details),
                details=details,
                needs_rice_ball_retry=rice_ball_shortage,
            )

        # Final strict check on 每日任务 completion (confirmed still on 下一忍阶)
        final_img = self.nav.capture(check_drift=False)
        if hasattr(self.nav, "detect_page") and self.nav.detect_page(final_img) != "rank":
            self.nav.return_home()
            details.append("收尾复核时已偏离忍阶页，未核验每日任务")
            return TaskResult(
                self.display_name,
                "partial",
                "；".join(details),
                details=details,
                needs_rice_ball_retry=rice_ball_shortage,
            )
        remaining_quests = self._read_active_daily_quests(final_img)
        panel=self.nav.vision.read_text_concat(final_img,roi=(600,215,1245,560)) or ""
        ready_claims=bool(self.find_green_completed_quest_rows(final_img))
        weekly_ok=bool(getattr(self,"_rank_weekly_ok",False))
        self.nav.return_home()
        if not remaining_quests:
            if "每日任务已完成" not in panel or ready_claims:
                details.append("忍阶每日任务或可领取状态未核验，保留待续做")
                return TaskResult(
                    self.display_name,
                    "partial",
                    "；".join(details),
                    details=details,
                    needs_rice_ball_retry=rice_ball_shortage,
                )
            setattr(self.nav, "_rank_daily_all_done", True)
            details.append("忍阶每日任务已全部完成(已核验)")
            return TaskResult(self.display_name, "ok" if weekly_ok else "partial", "；".join(details), details=details)

        rem_names = [q for q, _, _ in remaining_quests]
        if all("3V3" in q.upper() for q in rem_names) and not ready_claims:
            details.append("其余忍阶每日任务与宝箱均已完成(已按安全策略跳过3V3)")
            return TaskResult(self.display_name, "ok" if weekly_ok else "partial", "；".join(details), details=details)
        pending_non_3v3 = [q for q in rem_names if "3V3" not in q.upper()]
        setattr(self.nav, "_pending_rank_quests", pending_non_3v3)
        logger.info(
            "[忍阶每日任务] 已登记 %d 项待后续模块完成后自动回忍阶领取: %s",
            len(pending_non_3v3),
            "、".join(pending_non_3v3),
        )
        details.append(f"剩余未完每日任务(已登记后续回领): {'、'.join(rem_names)}")
        return TaskResult(
            self.display_name,
            "partial",
            "；".join(details),
            details=details,
            needs_rice_ball_retry=rice_ball_shortage,
        )


class BattlePassTask(BaseTask):
    task_id = "battlepass_claim"
    display_name = "战令一站式(每日试炼/月度试炼/试炼奖励)"

    # Exact 5 milestone chests along bottom of 每日试炼 (calibrated on e02c_bp_daily.png): (cx, required_points)
    DAILY_CHESTS = ((707, 10), (824, 20), (940, 30), (1055, 40), (1172, 50))

    def _checkpoint_can_skip(self, record):
        # At 150 the daily trial progress is full; lower values may unlock
        # additional objectives as the rest of the daily tasks finish.
        m = re.search(r"今日试炼进度\s*[:：]?\s*(\d+)", record.get("summary", ""))
        return bool(m and int(m[1]) >= 150)


    def is_enabled(self) -> bool:
        return bool(self.cfg.get("daily", {}).get("battlepass_claim", True))

    @staticmethod
    def _is_bp_chest_claimed(img, cx: int) -> bool:
        """Detect claimed daily milestone chest via its crisp black-outlined top-right checkmark circle
        (calibrated on e02c_bp_daily.png: claimed dark_ring = 154..193 px vs unclaimed < 60 px;
        immune to the yellow background panel that previously fooled yellow-pixel detectors!).
        """
        patch = img[574:602, cx + 12 : cx + 42]
        if patch.size == 0:
            return False
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        dark_ring = int((gray < 50).sum())
        # 忍币图标自身的深色底图也可能超过 95 像素。勾选圆环会越过宝箱上沿。
        return dark_ring >= 95 and int((gray[:9] < 50).sum()) >= 12

    def _tap_bp_top_tab(self, tab_name: str, fallback_xy: Tuple[int, int], wait: float = 0.95) -> bool:
        """OCR-locate Battle Pass top tab (试炼奖励 / 月度试炼 / 每日试炼) in top bar before tapping."""
        cur = self.nav.capture()
        tab_roi = (520, 45, 1265, 135)
        box = self.nav.vision.find_text(cur, [tab_name], roi=tab_roi)
        if box is not None:
            self.nav.tap(box.cx, box.cy, wait=wait)
            return True
        bar_txt = self.nav.vision.read_text_concat(cur, roi=tab_roi)
        if any(k in bar_txt for k in ("试炼奖励", "月度试炼", "每日试炼")):
            logger.warning("[战令] 顶部页签栏(%s)未找到「%s」，拒绝盲点固定坐标。", bar_txt[:36], tab_name)
            return False
        logger.warning("[战令] 顶部页签栏未核验，拒绝盲点「%s」。", tab_name)
        return False

    def _read_daily_trial_progress(self, img) -> str:
        """Positive evidence of daily trial content, not just the common top tab."""
        text = self.nav.vision.read_text_concat(img, roi=(330, 580, 520, 695))
        if "试炼进度" not in text:
            # Minor OCR clipping on the left edge must not hide an available page.
            wider = self.nav.vision.read_text_concat(img, roi=(315, 575, 585, 705))
            if "试炼进度" in wider:
                text = wider
        if "试炼进度" not in text or not re.search(r"\d+", text):
            return ""
        if self.nav.vision.has_text(img, ["进阶战令", "购买等级"], roi=(620, 560, 1265, 718)):
            return ""
        return text

    def _open_daily_trial_tab(self):
        """Return (state, image, progress), retrying the tab on a verified reward page.

        The initial tap may be absorbed during a transition; the reward tab
        being visible is a reason to retry the correct tab, not to abort.
        """
        tapped = False
        img = self.nav.capture(check_drift=False)
        progress = self._read_daily_trial_progress(img)
        if progress:
            return "ready", img, progress
        for attempt in range(3):
            top = self.nav.vision.find_text(img, ["每日试炼"], roi=(1040, 45, 1265, 135))
            if top is not None and "每日试炼" in top.text:
                self.nav.tap(top.cx, top.cy, wait=1.0 + .2 * attempt)
                tapped = True
            # Some OCR frames miss the tab immediately after a page change.
            # Always poll content before another click, even on reward tab.
            for _ in range(3):
                img = self.nav.capture(check_drift=False)
                progress = self._read_daily_trial_progress(img)
                if progress:
                    return "ready", img, progress
                sleep = getattr(self.nav, "sleep", None)
                if sleep:
                    sleep(.4)
        if not tapped:
            bar_txt = self.nav.vision.read_text_concat(img, roi=(520, 45, 1265, 135))
            if "每日试炼" not in bar_txt and any(k in bar_txt for k in ("试炼奖励", "月度试炼")):
                return "unavailable", img, ""
        return "unverified", img, ""

    @staticmethod
    def _trial_claim_verified(after, vision, box, receipt: bool) -> bool:
        if receipt:
            return True
        roi=(max(0,box.x1-45),max(0,box.y1-20),min(1280,box.x2+45),min(720,box.y2+20))
        text=(vision.read_text_concat(after,roi=roi) or "").replace(" ","")
        return any(k in text for k in ("已领取","己领取","领取成功","前往","已完成")) and not any(
            k in text for k in ("不可领取","未领取")
        )

    def _claim_monthly_trial_tab(self) -> int:
        """Inside 战令 → 月度试炼 (OCR-located top tab): claim any completed monthly trial mission rewards!"""
        self._monthly_claim_unverified=False
        if not self._tap_bp_top_tab("月度试炼", (925, 92), wait=0.95):
            bar=self.nav.vision.read_text_concat(self.nav.capture(check_drift=False),roi=(520,45,1265,135)) or ""
            self._monthly_claim_unverified=("月度试炼" in bar or not any(k in bar for k in ("每日试炼","试炼奖励")))
            return 0
        chk = self.nav.capture()
        # Do not mistake the common top tab labels for monthly body content or
        # scan a still-visible daily/level reward tab.
        if (self._read_daily_trial_progress(chk) or
            self.nav.vision.has_text(chk,["进阶战令","购买等级","获取经验"],roi=(450,560,1180,718)) or
            not self.nav.vision.has_text(chk, ["可获得试炼点数", "已完成试炼", "挑战剩余时间"], roi=(300, 140, 1255, 690))):
            self._monthly_claim_unverified=True
            return 0
        claimed = 0
        for _ in range(4):
            cur = chk if claimed == 0 else self.nav.capture()
            boxes = self.nav.vision.find_all_text(cur, ["一键领取", "点击领取", "领取"], roi=(300, 140, 1255, 690))
            hit = False
            for b in boxes:
                if any(bad in b.text for bad in ("已领取", "己领取", "不可领取", "未领取", "不可", "已完成", "前往", "解锁", "购买", "进阶")):
                    continue
                b_roi = (max(0, b.x1 - 45), max(0, b.y1 - 18), min(1280, b.x2 + 45), min(720, b.y2 + 18))
                if not self.nav.vision.is_safe_non_jade_roi(cur, b_roi, strict_no_jade=True):
                    continue
                self.nav.tap(b.cx, b.cy, wait=0.9)
                receipt=_verified_reward_receipt(self.nav)
                self.nav.dismiss_reward_popups(2)
                after=self.nav.capture(check_drift=False)
                if not self._trial_claim_verified(after,self.nav.vision,b,receipt):
                    self._monthly_claim_unverified=True
                    logger.warning("[战令] 月度试炼点击后未核验领取，不重复点击")
                    return claimed
                claimed += 1
                hit = True
                break
            if not hit:
                break
        return claimed

    def run(self) -> TaskResult:
        if not self.nav.goto_home_entry("battlepass", wait=2.4, expected_pages={"battlepass"}):
            return TaskResult(self.display_name, "error", "无法打开战令界面")

        # Step 0: Dismiss first-of-day '进阶黄金战令 / ¥45 购买' promo overlay safely (NEVER touch ¥45 at 640,625!)
        # NOTE: '大奖预览' permanently sits at bottom-left of normal 试炼奖励 page — NEVER match it as a promo popup!
        for attempt in range(2):
            pre_bp = self.nav.capture()
            pre_txt = read_zones_safe(self.nav.vision, pre_bp, ((260, 60, 1020, 260), (400, 535, 880, 695)))
            if "战令冲刺" in pre_txt or "每日试炼点数" in pre_txt:
                # The seasonal full-screen announcement consumes the first
                # tap. This corner was verified to dismiss it without a purchase.
                notice = self.nav.vision.read_text_concat(pre_bp, roi=(135, 50, 1110, 470))
                if "战令冲刺" in notice and "每日试炼点数" in notice:
                    self.nav.tap(60, 51, wait=.8, check_drift=False)
                    continue
            if any(k in pre_txt for k in ("进阶黄金战令", "迸阶黄金战令", "达成30级", "45购买", "¥45", "超值返利", "解锁更多")):
                logger.info("[战令] 检测到「进阶黄金战令」推广弹窗，安全点击外部区域关闭（绝不触碰¥45按钮）...")
                self.nav.tap(180, 42 if attempt == 0 else 670, wait=0.8)
                continue
            break

        details = []
        # Step 1: 每日试炼 (OCR-located top tab) — verify tab actually opened (season-end may hide 每日试炼;
        # NEVER tap DAILY_CHESTS onto 试炼奖励's 进阶战令/购买等级!).
        daily_state, img, progress_txt = self._open_daily_trial_tab()
        if daily_state == "unverified":
            logger.warning("[战令] 未核验到每日试炼，回主界面重新打开一次。")
            if not self.nav.return_home() or not self.nav.goto_home_entry(
                "battlepass", wait=2.4, expected_pages={"battlepass"}
            ):
                return TaskResult(self.display_name, "partial", "战令重新进入失败，待续做")
            daily_state, img, progress_txt = self._open_daily_trial_tab()

        m_prog = None
        claim_unverified = False
        if daily_state == "ready":
            details.append(progress_txt if "进度" in progress_txt else f"今日试炼进度: {progress_txt}")
            m_prog = re.search(r"(\d+)", progress_txt)
            prog_val = int(m_prog.group(1)) if m_prog else 0
            if not m_prog:
                details.append("每日试炼进度未读到，宝箱未核验")

            # Claim ALL individual daily trial tasks showing '领取' (up to 8 tasks!)
            daily_tasks_claimed = 0
            for _ in range(8):
                d_boxes = self.nav.vision.find_all_text(img, ["点击领取", "领取"], roi=(320, 150, 1250, 555))
                d_box = next(
                    (b for b in d_boxes if not any(bad in b.text for bad in ("已领取", "己领取", "不可领取", "未领取", "不可", "已完成", "前往"))),
                    None,
                )
                if d_box:
                    d_roi = (max(0, d_box.x1 - 60), max(0, d_box.y1 - 25), min(1280, d_box.x2 + 60), min(720, d_box.y2 + 25))
                    if not self.nav.vision.is_safe_non_jade_roi(img, d_roi, strict_no_jade=self.nav.strict_no_jade):
                        logger.warning("[战令] 每日试炼领取按钮附近检出付费标识，安全跳过。")
                        break
                    self.nav.tap(d_box.cx, d_box.cy, wait=0.8)
                    receipt=_verified_reward_receipt(self.nav)
                    self.nav.dismiss_reward_popups(2)
                    img = self.nav.capture()
                    if not self._trial_claim_verified(img,self.nav.vision,d_box,receipt):
                        claim_unverified=True
                        details.append("每日试炼任务领取点击后未核验")
                        break
                    daily_tasks_claimed += 1
                else:
                    break

            # Re-read daily progress AFTER claiming daily trial quests so newly unlocked milestone chests are claimed!
            if daily_tasks_claimed > 0:
                new_prog_txt = self.nav.vision.read_text_concat(img, roi=(330, 580, 520, 695))
                m_new = re.search(r"(\d+)", new_prog_txt or "")
                if m_new:
                    m_prog = m_new
                    prog_val = int(m_new.group(1))
                    progress_txt = new_prog_txt

            # Tap all unlocked & unclaimed daily milestone chests (10, 20, 30, 40, 50)
            # 新战令点一个可同时领完所有已解锁档位，按前后勾选变化计数。
            pending_chests = [
                cx for cx, required in self.DAILY_CHESTS
                if prog_val >= required and not self._is_bp_chest_claimed(img, cx)
            ]
            chest_claimed = 0
            for cx, req_pts in self.DAILY_CHESTS:
                if prog_val < req_pts:
                    continue
                if not self._read_daily_trial_progress(img):
                    claim_unverified=True
                    details.append("每日试炼页变更，剩余宝箱未核验")
                    break
                if not self._is_bp_chest_claimed(img, cx):
                    self.nav.tap(cx, 615, wait=0.85)
                    self.nav.dismiss_reward_popups(2)
                    img = self.nav.capture()
                    if self._read_daily_trial_progress(img) and self._is_bp_chest_claimed(img,cx):
                        chest_claimed = sum(self._is_bp_chest_claimed(img, x) for x in pending_chests)
                    else:
                        claim_unverified=True
                        details.append("每日试炼宝箱点击后未核验领取")
                        break
            if chest_claimed:
                logger.info("[战令一站式] ① 每日试炼：%s，已领取活跃宝箱 %d 个！", progress_txt, chest_claimed)
                details.append(f"领取每日试炼宝箱 {chest_claimed} 个")
            elif not claim_unverified and m_prog:
                logger.info("[战令一站式] ① 每日试炼：%s，已解锁宝箱均已领完。", progress_txt)
        elif daily_state == "unavailable":
            logger.info("[战令一站式] ① 每日试炼：多帧复核未找到页签（可能赛季已结束），继续其他免费项目。")
            details.append("每日试炼页签不可用（已安全跳过）")
            m_prog = True
        else:
            logger.warning("[战令一站式] ① 每日试炼：多次切换后仍未核验进度面板，不点击宝箱，继续检查其他页签。")
            details.append("每日试炼进度页未核验，待下次续做")

        # Step 2: 月度试炼 (925, 92) — check & claim any completed monthly trial points in the SAME visit!
        monthly_claimed = (self._claim_monthly_trial_tab() if self.cfg.get("daily", {}).get("battlepass_mode", "all") == "all" else 0)
        if getattr(self,"_monthly_claim_unverified",False):
            claim_unverified=True
            details.append("月度试炼页面或领奖未核验")
        if monthly_claimed:
            logger.info("[战令一站式] ② 月度试炼：已领取 %d 项奖励！", monthly_claimed)
            details.append(f"月度试炼领奖 {monthly_claimed} 项")
        elif not getattr(self, "_monthly_claim_unverified", False) and self.cfg.get("daily", {}).get("battlepass_mode", "all") == "all":
            logger.info("[战令一站式] ② 月度试炼：暂无待领项目，跳过。")

        # Step 3: 试炼奖励 (OCR-located top tab) — one-click claim unlocked Battle Pass tier rewards ONLY when red badge + OCR button!
        if self.cfg.get("daily", {}).get("battlepass_mode", "all") == "all":
            reward_page_ready = False
            for _ in range(2):
                self._tap_bp_top_tab("试炼奖励", (695, 92), wait=0.95)
                img = self.nav.capture()
                # The verified reward panel has a bottom-row upgrade action next
                # to the one-click claim. The monthly panel instead has the
                # progress body "可获得试炼点数 / 已完成试炼".
                reward_page_ready = (not self._read_daily_trial_progress(img) and
                    not self.nav.vision.has_text(img, ["可获得试炼点数", "已完成试炼"], roi=(450, 140, 1255, 560)) and
                    self.nav.vision.has_text(img, ["一键领取", "进阶战令"], roi=(450, 600, 1180, 718)))
                if reward_page_ready:
                    break
            # Strictly x < 815 — NEVER touches yellow '进阶战令' (x=840..1030)!
            # Require red dot AND positive OCR of '一键领取'/'领取' (never blind-tap (642, 656) without OCR!).
            claim_box = self.nav.vision.find_text(img, ["一键领取", "领取"], roi=(480, 600, 815, 718))
            has_btn_badge = self.nav.vision.has_red_dot(img, (665, 608, 765, 675), min_pixels=25)
            has_tab_badge = self.nav.vision.has_red_dot(img, (720, 58, 800, 112), min_pixels=20)
            if not reward_page_ready:
                claim_unverified=True
                details.append("试炼奖励页面未核验")
            elif (has_btn_badge or has_tab_badge) and claim_box is not None and "已领取" not in claim_box.text and "进阶" not in claim_box.text:
                tx, ty = claim_box.cx, claim_box.cy
                logger.info(
                    "[战令] 检测到「试炼奖励」可一键领取 (%d, %d, btn_dot=%s, tab_dot=%s)，点击领取...",
                    tx,
                    ty,
                    has_btn_badge,
                    has_tab_badge,
                )
                self.nav.tap(tx, ty, wait=1.2)
                receipt=_verified_reward_receipt(self.nav)
                self.nav.dismiss_reward_popups(3)
                after=self.nav.capture()
                btn_left=self.nav.vision.has_red_dot(after,(665,608,765,675),min_pixels=25)
                tab_left=self.nav.vision.has_red_dot(after,(720,58,800,112),min_pixels=20)
                if receipt or (not btn_left and not tab_left):
                    details.append("已一键领取试炼奖励")
                else:
                    claim_unverified=True
                    details.append("试炼奖励一键领取后红点仍在(未核验)")
            elif has_btn_badge or has_tab_badge:
                claim_unverified=True
                details.append("试炼奖励有红点但领取按钮未核验")
            else:
                logger.info("[战令一站式] ③ 试炼奖励：当前无可领等级奖励(无红点)，跳过。")

        home_ok = self.nav.return_home()
        if not home_ok:
            details.append("未能退出战令回主界面")
            return TaskResult(self.display_name, "partial", "；".join(details), details=details)
        if not m_prog or claim_unverified:
            return TaskResult(self.display_name, "partial", "；".join(details), details=details)
        return TaskResult(self.display_name, "ok", "；".join(details), details=details)


class LimitedEventTask(BaseTask):
    task_id = "limited_event_claim"
    display_name = "顶部限时活动与累充每日免费领"
    expectations = (
        "累充只点「可领取」，永不点「立即充值」和 ¥ 礼包卡",
        "限时活动只领免费奖励，付费项一律跳过",
    )

    # Left sidebar tab y-centers inside the top limited-event hub (verified on exp_d4_top_event.png / exp_d5_xiuluo.png)
    SIDEBAR_SLOT_YS = (195, 297, 398, 498, 598)

    def is_enabled(self) -> bool:
        d = self.cfg.get("daily", {})
        return bool(d.get("limited_event_claim", True) or d.get("cum_recharge_daily", True))

    def _checkpoint_can_skip(self,record):
        if not super()._checkpoint_can_skip(record):return False
        summary=record.get("summary","")
        daily=self.cfg.get("daily",{})
        if daily.get("cum_recharge_daily",True) and not any(evidence in summary for evidence in (
            "累充每日免费奖励今日已领取", "已领取累充每日免费奖励(已核验)",
            "累充每日免费奖励当前未达成(已核验)",
        )):return False
        if daily.get("limited_event_claim",True) and "顶部武道大会" not in summary:return False
        if daily.get("maotai_daily_gift",False) and "猫太" not in summary:return False
        return True

    # Each row is fixed only after the real activity-page heading and
    # matching row label are independently OCR-verified (2026-12-28).
    WUDAO_TOP_ROWS = (("天枢",263),("天璇",352),("天玑",440),("天权",529),("所有组",618))

    @classmethod
    def is_wudao_top_page(cls,nav,img):
        heading=(nav.vision.read_text_concat(img,roi=(265,130,850,195)) or "").replace(" ","")
        return "参加武道大会" in heading and "获得游戏奖励" in heading

    @classmethod
    def _wudao_top_row(cls,nav,img,name,y):
        if not cls.is_wudao_top_page(nav,img):return "unknown",None
        title=(nav.vision.read_text_concat(img,roi=(680,y-44,945,y+44)) or "").replace(" ","")
        if not all(k in title for k in ("参加",name,"武道大会")):return "unknown",None
        roi=(1050,y-34,1171,y+34)
        text=(nav.vision.read_text_concat(img,roi=roi) or "").replace(" ","")
        if text in ("已领取","己领取","已领"):return "claimed",None
        if text in ("未完成","未达成","不可领取"):return "pending",None
        if text in ("领取","可领取","免费领取"):
            button=nav.vision.find_text(img,["领取","可领取","免费领取"],roi=roi)
            if button and button.text.strip() in ("领取","可领取","免费领取") and nav.vision.is_safe_non_jade_roi(img,roi,strict_no_jade=True):
                return "ready",button
        return "unknown",None

    @classmethod
    def claim_wudao_top_in_hub(cls,nav,initial_img=None):
        """Find the independent Wudao participation event and claim only its
        five labeled, genuinely claimable free buttons, without using red dots
        as completion evidence. Returns status, detail, number newly received."""
        frame=initial_img if initial_img is not None else nav.capture(check_drift=False)
        if not cls.is_wudao_top_page(nav,frame):
            # Scroll both ways; the event can appear first or last depending
            # on the current tab and other seasonal events. Preserve the first
            # verified frame rather than abandoning on a transient OCR miss.
            def wait_hub(img):
                deadline=time.monotonic()+5
                while time.monotonic()<deadline:
                    if cls.is_wudao_top_page(nav,img) or nav.detect_page(img) in ("limited_event","maotai"):
                        return img
                    nav.sleep(.35)
                    img=nav.capture(handle_interrupts=False,check_drift=False)
                return None
            for direction in (None,"down","up"):
                nav.check_control()
                frame=wait_hub(frame)
                if frame is None:
                    return "partial","顶部武道大会活动页未核验，未点击领奖",0
                if cls.is_wudao_top_page(nav,frame):break
                if direction=="down":nav.swipe(115,580,115,180,ms=450,wait=.65,check_drift=False)
                elif direction=="up":nav.swipe(115,180,115,580,ms=450,wait=.65,check_drift=False)
                if direction:
                    frame=wait_hub(nav.capture(handle_interrupts=False,check_drift=False))
                    if frame is None:
                        return "partial","顶部武道大会活动页未核验，未点击领奖",0
                    if cls.is_wudao_top_page(nav,frame):break
                tab=nav.vision.find_text(frame,"武道大会",roi=(10,95,245,705))
                if tab is None:continue
                nav.tap(tab.cx,tab.cy,wait=1.2,check_drift=False)
                deadline=time.monotonic()+12
                while time.monotonic()<deadline:
                    nav.check_control()
                    frame=nav.capture(handle_interrupts=False,check_drift=False)
                    if cls.is_wudao_top_page(nav,frame):break
                    nav.sleep(.35)
                if cls.is_wudao_top_page(nav,frame):break
                return "partial","顶部武道大会页签已找到但详情未核验",0
            else:
                return "absent","顶部武道大会活动页签未出现",0
        claimed=0;states=[]
        for name,y in cls.WUDAO_TOP_ROWS:
            nav.check_control()
            frame=nav.capture(check_drift=False)
            state,button=cls._wudao_top_row(nav,frame,name,y)
            if state=="ready":
                nav.tap(button.cx,button.cy,wait=1.0,check_drift=False)
                nav.dismiss_reward_popups(3)
                # The exact clicked row must become claimed; absence of a
                # red dot or a disappearing button alone is not evidence.
                deadline=time.monotonic()+5
                state="unknown"
                while time.monotonic()<deadline:
                    frame=nav.capture(check_drift=False)
                    new_state,_=cls._wudao_top_row(nav,frame,name,y)
                    if new_state=="claimed":
                        state="claimed";claimed+=1
                        logger.info("[顶部武道大会] %s组免费参与奖励已核验领取",name)
                        note=getattr(nav,"note_task_progress",None)
                        if note:note(f"顶部武道大会{name}组",True)
                        break
                    nav.sleep(.35)
            states.append((name,state))
        labels={"claimed":"已领取","pending":"未完成","ready":"可领取","unknown":"未核验"}
        summary="顶部武道大会:"+ "、".join(f"{n}{labels[st]}" for n,st in states)+f"；新领{claimed}项"
        return ("partial" if any(st in ("unknown","ready") for _,st in states) else "ok"),summary,claimed

    @classmethod
    def claim_wudao_top_from_home(cls,nav):
        """Dedicated post-match check; does not run unrelated limited tabs."""
        nav.clear_expected_pages()
        if not nav.return_home():
            return "partial","顶部武道大会无法回主界面核验",0
        home=nav.capture(check_drift=False)
        banner=nav.vision.find_text(home,["月","刃间","飘雪","限时"],roi=(420,10,660,82))
        nav.tap(banner.cx if banner else 526,max(32,min(62,banner.cy)) if banner else 48,wait=2.2,check_drift=False)
        # Actual 12/30 top hub remained Home for over 8s before loading.
        # Wait only until verified arrival, and retry the known banner position
        # once if still unequivocally Home. Never click a late-loaded page.
        frame=None
        for attempt in range(2):
            deadline=time.monotonic()+15
            while time.monotonic()<deadline:
                frame=nav.capture(check_drift=False)
                if nav.detect_page(frame) in ("limited_event","maotai"):break
                nav.sleep(.35)
            if frame is not None and nav.detect_page(frame) in ("limited_event","maotai"):break
            if attempt==0:
                fresh=nav.capture(check_drift=False)
                if nav.detect_page(fresh) in ("limited_event","maotai"):
                    frame=fresh;break
                if nav.detect_page(fresh)=="home":
                    nav.tap(545,52,wait=2.2,check_drift=False)
                    continue
            frame=None;break
        if frame is None or nav.detect_page(frame) not in ("limited_event","maotai"):
            nav.clear_expected_pages()
            nav.return_home()
            return "partial","顶部武道大会活动入口未核验",0
        result=cls.claim_wudao_top_in_hub(nav,frame)
        nav.clear_expected_pages()
        nav.return_home()
        return result

    @staticmethod
    def _is_weapon_lore_page(page_txt: str) -> bool:
        """True on new/illusion weapon lore story-reward events (e.g. 雪原剑客行: '不为人知的忍界秘闻，将带来惊喜的礼物')."""
        t = re.sub(r"\s+", "", page_txt or "")
        return any(k in t for k in ("忍界秘闻", "惊喜的礼物", "秘闻")) or (
            "前往获取" in t and any(k in t for k in ("幻化", "剑客行"))
        )

    @staticmethod
    def _read_weapon_lore_rows(img: np.ndarray, vision) -> List[Tuple[int, int, str, bool]]:
        """Locate ONLY unclaimed chapter strips on a weapon-lore event page (e.g. 雪原剑客行).
        Calibrated on real screenshots: claimed rows have 3 crimson claw-slashes ('///', red_slash=234..326 px)
        right beside the chapter title; unclaimed rows have a reward icon & red_slash=0..55 px (< 140).
        NEVER clicks already-claimed rows (avoids replaying story cutscene!) and NEVER clicks '前往获取'.
        """
        if img is None or img.size == 0:
            return []
        boxes = vision.ocr(img, roi=(640, 275, 1080, 585))
        rows: List[Tuple[int, int, str, bool]] = []
        for b in sorted(boxes, key=lambda x: x.cy):
            bt = (b.text or "").strip()
            if not bt or len(bt) < 2 or any(
                bad in bt for bad in ("前往", "获取", "幻化", "已领", "解锁", "开放", "秘闻", "礼物", "活动时间", "已达成")
            ):
                continue
            x1 = min(1260, max(0, b.x2 - 8))
            x2 = min(1160, b.x2 + 120)
            y1 = max(260, b.y1 - 12)
            y2 = min(600, b.y2 + 12)
            if x2 <= x1 or y2 <= y1:
                continue
            sub = img[y1:y2, x1:x2]
            if sub.size == 0:
                continue
            hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
            red_slash = int(
                np.count_nonzero(
                    ((hsv[:, :, 0] <= 10) | (hsv[:, :, 0] >= 170))
                    & (hsv[:, :, 1] >= 130)
                    & (hsv[:, :, 2] >= 110)
                )
            )
            rows.append((b.cx,b.cy,bt,red_slash>=140))
        return rows

    @classmethod
    def find_unclaimed_weapon_lore_rows(cls,img: np.ndarray,vision) -> List[Tuple[int,int,str]]:
        return [(x,y,title) for x,y,title,claimed in cls._read_weapon_lore_rows(img,vision) if not claimed]

    @classmethod
    def _weapon_lore_complete(cls,img,vision) -> bool:
        rows=cls._read_weapon_lore_rows(img,vision)
        # All four actual distinct chapter rows must be positively recognized
        # and each marked claimed. Blank OCR must not become "4章已核验".
        return len(rows)==4 and len({title for _,_,title,_ in rows})==4 and all(r[3] for r in rows)

    def _claim_weapon_lore_chapters(self, initial_img: np.ndarray, tab_has_red_dot: bool) -> int:
        """Claim all unclaimed free lore chapters on a weapon-lore event page (skipping cutscenes safely).
        When the left sidebar tab has NO red dot AND no unclaimed rows, performs ZERO clicks (never replays story!).
        """
        if not tab_has_red_dot:
            return 0
        claimed = 0
        saved_exp = self.nav._expected_pages
        for _ in range(5):
            cur = initial_img if claimed == 0 else self.nav.capture(check_drift=False)
            rows = self.find_unclaimed_weapon_lore_rows(cur, self.nav.vision)
            if not rows:
                break
            tx, ty, title = rows[0]
            logger.info("[限时武器秘闻] 发现未领免费奖励章节「%s」(%d, %d)，进入快速跳过剧情并领取...", title, tx, ty)
            self.nav.clear_expected_pages()
            try:
                self.nav.tap(tx, ty, wait=1.3, check_drift=False)
                got_this = False
                for _step in range(18):
                    st = self.nav.adb.screencap()
                    top_t = self.nav.vision.read_text_concat(st, roi=(250, 20, 1180, 260))
                    mid_t = self.nav.vision.read_text_concat(st, roi=(220, 220, 1100, 620))
                    # Reward popup appeared!
                    if any(k in f"{top_t} {mid_t}" for k in ("恭喜获得", "获得奖励", "领取成功")):
                        self.nav.dismiss_reward_popups(3)
                        got_this = True
                        break
                    # Back on weapon-lore event page after finishing story?
                    if self._is_weapon_lore_page(f"{top_t} {mid_t}"):
                        break
                    # Prefer explicit '跳过' button (top-right or bottom-right) during story cutscene
                    skip_b = self.nav.vision.find_text(st, ["跳过", "跳过剧情"], roi=(880, 10, 1275, 160))
                    if skip_b is not None:
                        self.nav.tap(skip_b.cx, skip_b.cy, wait=0.9, check_drift=False)
                        continue
                    # Advance dialogue cleanly (safe lower-right dialogue box)
                    self.nav.tap(960, 560, wait=0.55, check_drift=False)
                self.nav.dismiss_reward_popups(2)
                after = self.nav.adb.screencap()
                after_rows=self._read_weapon_lore_rows(after,self.nav.vision)
                same_claimed=any(row_title==title and row_claimed for _,_,row_title,row_claimed in after_rows)
                if same_claimed:
                    claimed += 1
                    logger.info("[限时武器秘闻] ✓ 章节「%s」免费奖励已领取并核验！", title)
                else:
                    logger.warning("[限时武器秘闻] 章节「%s」未核验到领取，停止重复点进剧情。", title)
                    break
            finally:
                if saved_exp is not None:
                    self.nav.set_expected_pages(saved_exp)
        return claimed

    @staticmethod
    def _is_cum_recharge_page(page_txt: str) -> bool:
        """Cumulative-recharge page cues, space-insensitive.

        OCR frequently splits '累计充值:6' into separate boxes, and
        read_text_concat joins boxes with spaces, so a literal '累计充值'
        substring check silently failed on the 修罗之剑 page (2026-12-17:
        entered the page, claimed nothing, reported 领取 0 项).
        """
        t = re.sub(r"\s+", "", page_txt or "")
        if "累计充值" in t or ("累计" in t and "充值" in t):
            return True
        # 修罗之剑-style layout: claimable banner + 立即充值 + ¥ milestones
        return "立即充值" in t and ("可领取" in t or "修罗之剑" in t)

    @staticmethod
    def _top_payment_overlay_kind(img, vision) -> str:
        """Distinguish actual payment screens from ordinary event descriptions.

        Never use the generic word 充值 alone: it appears on the normal
        修罗之剑 activity page. Real confirmation requires explicit request
        wording; the top-up shop requires its title AND product evidence.
        """
        heading = re.sub(r"\s+", "", vision.read_text_concat(img, roi=(245, 35, 1200, 190)) or "")
        body = re.sub(r"\s+", "", vision.read_text_concat(img, roi=(245, 160, 1200, 660)) or "")
        if any(k in heading + body for k in ("确认购买", "是否购买", "购买确认", "确认充值", "是否充值", "龙玉不足", "确认支付", "支付订单")):
            return "confirm"
        if "龙玉充值" in heading and any(k in body for k in ("一个龙玉", "一小串龙玉", "一大串龙玉", "一袋龙玉", "一箱龙玉", "首充双倍")):
            return "topup"
        return ""

    def _recover_top_payment_overlay(self, img):
        """Return (state, frame). Only positively identified cancel/back/X is used.

        If a payment page cannot safely be closed or the activity is no longer
        visible, abort rather than click anything inside that payment page.
        """
        state = self._top_payment_overlay_kind(img, self.nav.vision)
        if not state:
            return "clear", img
        logger.warning("[顶部活动] 识别到真实充值/购买弹窗(%s)，尝试取消返回原活动", state)
        for _ in range(2):
            cancel = self.nav.vision.find_text(img, ("取消", "返回", "关闭"), roi=(200, 420, 1150, 705), exact=True)
            if cancel is not None and getattr(cancel, "text", None) in ("取消", "返回", "关闭"):
                xy = (cancel.cx, cancel.cy)
            else:
                xy = self.nav._find_close_x(img, roi=(850, 35, 1275, 245), threshold=0.82)
            if not isinstance(xy, tuple) or len(xy)!=2 or not all(isinstance(n, (int,float)) for n in xy):
                return "blocked", img
            self.nav.tap(int(xy[0]), int(xy[1]), wait=.8, jitter=0, check_drift=False)
            img = self.nav.capture(handle_interrupts=False,check_drift=False)
            state = self._top_payment_overlay_kind(img, self.nav.vision)
            if not state:
                if self.nav.detect_page(img) in ("limited_event", "maotai") or self._is_cum_recharge_page(self.nav.vision.read_text_concat(img, roi=(250,90,1180,430))):
                    logger.info("[顶部活动] 已退出充值/购买弹窗并重新核验活动页面")
                    return "restored", img
                return "blocked", img
        return "blocked", img

    def _try_claim_cum_recharge_daily(self, cur, sidebar_red_dot: Optional[bool] = None) -> tuple[bool, str]:
        """Only the free claim banner on 修罗之剑, never the recharge or paid cards.

        Its actual OCR box (707,206,789,239) was calibrated on the 12/28
        screenshot. The wider event introduction includes normal words such
        as 累计充值; they are not evidence of an unavailable daily reward.
        Live-verified 2026-12-29: after today's free daily gift is claimed,
        the 「可领取」 button vanishes completely (no 「已领取」 label renders)
        and the 修罗之剑 sidebar tab has no red dot.
        """
        page_roi = (250, 90, 1180, 430)
        payment_state, cur = self._recover_top_payment_overlay(cur)
        if payment_state == "blocked":
            return True, "累充误入充值/购买页面后原活动未核验"
        page_txt = self.nav.vision.read_text_concat(cur, roi=page_roi)
        if not self._is_cum_recharge_page(page_txt):
            return False, ""
        btn_roi = (650, 185, 840, 270)
        claim_words = ("可领取", "免费领取", "领取")
        done_words = ("已领取", "己领取", "已领完")
        pending_words = ("不可领取", "未达成", "未完成")

        def button_text(frame):
            return re.sub(r"\s+", "", self.nav.vision.read_text_concat(frame, roi=btn_roi) or "")

        def _is_verified_vanished_claimed(frame) -> bool:
            """Live-verified 2026-12-29 on 修罗之剑: once claimed, 「可领取」 disappears completely
            (no text, no red dot on button or sidebar tab, no saturated button patch), while the
            real cum-recharge bottom bar positively shows 「累计充值」 and 「立即充值」."""
            if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[0] < 690 or frame.shape[1] < 1220:
                return False
            if sidebar_red_dot is True:
                return False
            if self.nav.vision.has_red_dot(frame, btn_roi):
                return False
            if sidebar_red_dot is None:
                tab_box = self.nav.vision.find_text(frame, ["修罗", "累充", "充值", "累积"], roi=(10, 95, 245, 695))
                if tab_box is None:
                    return False
                if self.nav.vision.has_red_dot_badge(
                    frame, (175, max(90, tab_box.cy - 55), 248, min(700, tab_box.cy + 25)), threshold=0.58
                ):
                    return False
            bot_l = re.sub(r"\s+", "", self.nav.vision.read_text_concat(frame, roi=(250, 620, 540, 690)) or "")
            bot_r = re.sub(r"\s+", "", self.nav.vision.read_text_concat(frame, roi=(960, 580, 1220, 680)) or "")
            if "累计充值" not in bot_l or "立即充值" not in bot_r:
                return False
            import cv2
            patch = frame[btn_roi[1] : btn_roi[3], btn_roi[0] : btn_roi[2]]
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            bright_btn_px = int(np.count_nonzero((hsv[:, :, 1] >= 110) & (hsv[:, :, 2] >= 140)))
            return bright_btn_px < 400

        for attempt in range(2):
            frame = cur if attempt == 0 else self.nav.capture()
            if not self._is_cum_recharge_page(self.nav.vision.read_text_concat(frame, roi=page_roi)):
                continue
            text = button_text(frame)
            box = self.nav.vision.find_text(frame, claim_words, roi=btn_roi, exact=True)
            # Only an exact standalone action is clickable. Prefer positive
            # action evidence even if the wider description mentions recharge.
            if box is not None and re.sub(r"\s+", "", box.text or "") in claim_words and 680 <= box.cx <= 815 and 190 <= box.cy <= 255:
                local = (max(0, box.x1-25), max(0, box.y1-12), min(1280, box.x2+25), min(720, box.y2+12))
                if text in done_words + pending_words or not self.nav.vision.is_safe_non_jade_roi(frame, local, strict_no_jade=True):
                    return True, "累充每日免费领取按钮安全性未核验"
                self.nav.tap(box.cx, box.cy, wait=1.3)
                # Observe the actual post-click state before the generic reward
                # closer. Never treat a payment cancellation as a reward.
                raw = self.nav.capture(handle_interrupts=False,check_drift=False)
                payment_state, raw = self._recover_top_payment_overlay(raw)
                if payment_state != "clear":
                    if payment_state == "restored" and button_text(raw) in done_words:
                        return True, "已领取累充每日免费奖励(已核验)"
                    return True, "累充误入购买/充值页面后领取未核验"
                receipt = _verified_reward_receipt(self.nav)
                self.nav.dismiss_reward_popups(3)
                after = self.nav.capture()
                if receipt or (
                    self._is_cum_recharge_page(self.nav.vision.read_text_concat(after, roi=page_roi))
                    and (button_text(after) in done_words or (button_text(after) == "" and _is_verified_vanished_claimed(after)))
                ):
                    return True, "已领取累充每日免费奖励(已核验)"
                logger.warning("[累充每日] 点击后无法核验免费领取，不重复确认。")
                return True, "累充每日免费奖励点击后未核验"
            # Only exact state in the calibrated banner is conclusive. A
            # paid label, missing OCR, or normal intro is never a success.
            if text in done_words:
                return True, "累充每日免费奖励今日已领取"
            if text in pending_words:
                return True, "累充每日免费奖励当前未达成(已核验)"
            if text == "" and _is_verified_vanished_claimed(frame):
                return True, "累充每日免费奖励今日已领取"
            if attempt == 0:
                self.nav.sleep(0.4)
        return True, "累充每日免费领取按钮或状态未核验"

    def run(self) -> TaskResult:
        d = self.cfg.get("daily", {})
        want_limited = bool(d.get("limited_event_claim", True))
        want_cum = bool(d.get("cum_recharge_daily", True))
        if not self.nav.return_home():
            return TaskResult(self.display_name, "error", "无法返回主界面")

        # Locate top seasonal/limited event banner (on returning accounts, the '回归' badge pushes it slightly right).
        home_img = self.nav.capture(check_drift=False)
        banner_btn = self.nav.vision.find_text(home_img, ["月", "刃间", "飘雪", "限时"], roi=(420, 10, 660, 82))
        if banner_btn is not None:
            self.nav.tap(banner_btn.cx, max(32, min(62, banner_btn.cy)), wait=2.2)
        else:
            self.nav.tap(526, 48, wait=2.2)
        img = self.nav.capture(check_drift=False)
        if self.nav.is_home(img):
            self.nav.tap(545, 52, wait=2.2)
            img = self.nav.capture(check_drift=False)
            if self.nav.is_home(img):
                return TaskResult(self.display_name, "partial",
                                  "顶部限时活动横幅未能打开，未核验完成，下次重试")
        # Verify we actually opened the limited-event hub (not some unrelated page!)
        pg_lim = self.nav.detect_page(img)
        if pg_lim not in ("limited_event", "maotai"):
            lim_chk_txt = self.nav.vision.read_text_concat(img, roi=(10, 80, 1265, 680))
            if not any(k in lim_chk_txt for k in ("活动时间", "累计充值", "修罗", "特惠", "剩余", "限时")):
                self.nav.return_home()
                return TaskResult(self.display_name, "partial",
                                  f"顶部限时活动横幅打开页面异常(page={pg_lim})，已安全退出未盲点")

        self.nav.set_expected_pages({"limited_event", "maotai"})
        details: List[str] = []
        claimed_limited = 0
        cum_checked = False
        cum_unverified = False

        # Step 0: The hub often opens directly on the cum-recharge tab
        # (修罗之剑) — try claiming here BEFORE touring sidebar slots, which
        # can navigate away and never come back to the claimable page.
        if want_cum:
            is_cum_tab, cum_msg = self._try_claim_cum_recharge_daily(img)
            if is_cum_tab:
                cum_checked = True
                cum_unverified = "未核验" in cum_msg
                details.append(cum_msg)

        # Step 1: Dynamically OCR-scan the left sidebar (with downward scroll if >5 tabs!) to locate the
        # cum-recharge tab (修罗/累充/充值/累积) by real OCR box coordinates instead of fixed SIDEBAR_SLOT_YS!
        if want_cum and not cum_checked:
            seen_labels: List[str] = []
            for scroll_try in range(2):
                scan_img = img if scroll_try == 0 else self.nav.capture()
                sidebar_boxes = self.nav.vision.ocr(scan_img, roi=(10, 95, 245, 695))
                cand_tabs = []
                for b in sidebar_boxes:
                    bt = (b.text or "").strip()
                    if not bt or re.fullmatch(r"[\d天小时分秒:：\-\s]+", bt):
                        continue
                    if bt not in seen_labels:
                        seen_labels.append(bt)
                    if any(skip in bt for skip in ("特惠", "猫太")):
                        continue
                    if any(k in bt for k in ("修罗", "累充", "充值", "累积")):
                        cand_tabs.append((b.cx, b.cy, bt))
                if not cand_tabs:
                    # Fallback: only red-dot tabs whose text doesn't say 特惠/猫太
                    for b in sidebar_boxes:
                        bt = (b.text or "").strip()
                        if not bt or any(skip in bt for skip in ("特惠", "猫太")) or re.fullmatch(r"[\d天小时分秒:：\-\s]+", bt):
                            continue
                        if self.nav.vision.has_red_dot_badge(
                            scan_img, (175, max(90, b.cy - 55), 248, min(700, b.cy + 25)), threshold=0.58
                        ):
                            cand_tabs.append((b.cx, b.cy, bt))
                for tx, ty, tname in cand_tabs:
                    tab_has_rd = bool(
                        self.nav.vision.has_red_dot_badge(
                            scan_img, (175, max(90, ty - 55), 248, min(700, ty + 25)), threshold=0.58
                        )
                    )
                    self.nav.tap(tx, ty, wait=1.3)
                    cur = self.nav.capture()
                    is_cum_tab, cum_msg = self._try_claim_cum_recharge_daily(cur, sidebar_red_dot=tab_has_rd)
                    if not is_cum_tab:
                        # Give heavy animated banner 1 extra beat before concluding not cum-recharge
                        self.nav.sleep(0.8)
                        cur = self.nav.capture()
                        is_cum_tab, cum_msg = self._try_claim_cum_recharge_daily(cur, sidebar_red_dot=tab_has_rd)
                    if is_cum_tab:
                        cum_checked = True
                        cum_unverified = "未核验" in cum_msg
                        details.append(cum_msg)
                        break
                if cum_checked:
                    break
                if scroll_try == 0:
                    self.nav.swipe(115, 580, 115, 200, ms=450, wait=0.85)
            if not cum_checked:
                logger.warning("[累充每日] 未识别到累计充值页（want_cum=%s，页签=%s）。", want_cum, seen_labels)
                details.append("累充页未找到（未核验）")

        # If a payment overlay is still open, do not scan its reward-like
        # labels or swipe it. Existing global recovery will return to Home.
        payment_state, payment_frame = self._recover_top_payment_overlay(self.nav.capture(handle_interrupts=False,check_drift=False))
        if payment_state == "blocked":
            self.nav.return_home()
            details.append("充值/购买页面仍未核验退出")
            return TaskResult(self.display_name,"partial","；".join(details),details=details)
        # Step 2: General safe free claim scan on top limited-event screen (only when limited_event_claim=True!)
        limited_unverified = 0
        claim_tap_unverified = 0
        if want_limited:
            # If Step 0/1 left us on the cum-recharge tab, hop to any non-paid red-dot sidebar tab dynamically via OCR!
            cur_step2 = self.nav.capture()
            cur_step2_txt = self.nav.vision.read_text_concat(cur_step2, roi=(250, 90, 1180, 700))
            if self._is_cum_recharge_page(cur_step2_txt):
                for b in self.nav.vision.ocr(cur_step2, roi=(10, 95, 245, 695)):
                    s_lbl = (b.text or "").strip()
                    if not s_lbl or any(skip in s_lbl for skip in ("修罗", "累充", "充值", "累积", "特惠", "猫太")):
                        continue
                    if self.nav.vision.has_red_dot_badge(
                        cur_step2, (175, max(90, b.cy - 55), 248, min(700, b.cy + 25)), threshold=0.58
                    ):
                        self.nav.tap(b.cx, b.cy, wait=1.1)
                        break

            for _ in range(4):
                cur = self.nav.capture()
                _cur_txt = self.nav.vision.read_text_concat(cur, roi=(250, 90, 1180, 700))
                if self.is_wudao_top_page(self.nav,cur):break
                # 猫太开关关时绝不在猫太/特惠页扫领取（防绕过开关，2026-12-20审查）
                if any(k in _cur_txt for k in ("猫太酬宾", "猫太", "每日限购1个礼包")):
                    break  # 猫太只走独立每周惊喜核验，绝不在付费页扫泛用领取。
                if self._is_cum_recharge_page(_cur_txt):
                    # Never click inside cumulative recharge page if want_cum is OFF!
                    if not want_cum:
                        break
                    if not cum_checked:
                        is_cum_tab, cum_msg = self._try_claim_cum_recharge_daily(cur)
                        if is_cum_tab:
                            cum_checked = True
                            cum_unverified = "未核验" in cum_msg
                            details.append(cum_msg)
                    break
                boxes = self.nav.vision.find_all_text(
                    cur, ["免费领取", "点击领取", "一键领取", "领取", "签到"], roi=(190, 90, 1265, 705)
                )
                clicked = False
                for b in boxes:
                    bt_clean = re.sub(r"\s+", "", b.text or "")
                    if bt_clean not in ("免费领取", "点击领取", "一键领取", "领取", "签到"):
                        continue
                    roi = (max(0, b.x1 - 90), max(0, b.y1 - 35), min(1280, b.x2 + 90), min(720, b.y2 + 35))
                    if not self.nav.vision.is_safe_non_jade_roi(cur, roi, strict_no_jade=self.nav.strict_no_jade):
                        continue
                    self.nav.tap(b.cx, b.cy, wait=1.1)
                    payment_state, _ = self._recover_top_payment_overlay(self.nav.capture(handle_interrupts=False,check_drift=False))
                    if payment_state == "blocked":
                        self.nav.return_home()
                        details.append("限时活动误入充值/购买页面后未核验退出")
                        return TaskResult(self.display_name,"partial","；".join(details),details=details)
                    if payment_state == "restored":
                        limited_unverified += 1
                        claim_tap_unverified += 1
                        clicked = True
                        break
                    receipt=_verified_reward_receipt(self.nav)
                    self.nav.dismiss_reward_popups(2)
                    # 领取计数加核验：只在被点按钮局部区域检查按钮消失或变为已领取/已签到，不被同页其他行"已领取"欺骗！
                    after = self.nav.capture()
                    local_roi = (max(190, b.cx - 75), max(90, b.cy - 45), min(1265, b.cx + 75), min(705, b.cy + 45))
                    still = [x for x in self.nav.vision.find_all_text(
                        after, ["免费领取", "点击领取", "一键领取", "领取", "签到"],
                        roi=local_roi)
                        if not any(k in x.text for k in ("已领取", "己领取", "已签到"))]
                    local_txt = self.nav.vision.read_text_concat(after, roi=local_roi)
                    if not receipt and not any(k in local_txt for k in ("已领取", "己领取", "领取成功", "已签到")):
                        logger.warning("[限时活动] 点击领取后按钮仍在原位，未核验到账，停止重复点击")
                        limited_unverified += 1
                        claim_tap_unverified += 1
                        clicked = True
                        break
                    claimed_limited += 1
                    clicked = True
                    break
                if not clicked or limited_unverified:
                    break
            # Also scroll the left sidebar DOWN once to inspect bottom limited tabs:
            # 1) 「雪原剑客行」等武器秘闻页签主动点开核验4章是否全部领完（即使上面有未核验项也不漏检！）
            # 2) 其他带红点免费活动页签核验领取
            if True:
                cur_sb = self.nav.capture()
                self.nav.swipe(115, 580, 115, 180, ms=450, wait=0.9)
                bot_sb = self.nav.capture()
                # Collect candidate tabs first, then re-locate each tab's fresh (cx, cy) before tapping!
                # Selecting an upper tab expands its yellow banner (+28~40px) and shifts lower tabs like
                # 「雪原剑客行」 downward, so reusing cached coordinates from bot_sb would miss the tab!
                bot_candidates: List[Tuple[str, bool, bool, int, int]] = []
                for b in self.nav.vision.ocr(bot_sb, roi=(10, 95, 245, 705)):
                    s_lbl = (b.text or "").strip()
                    if (
                        not s_lbl
                        or b.cy < 170  # Skip half-clipped top residual text (e.g. '修夕之则' from 修罗之剑)
                        or re.fullmatch(r"(?:剩余)?[\d天小时分秒:：\-\s]+", s_lbl)
                        or any(skip in s_lbl for skip in ("修罗", "累充", "充值", "累积", "特惠", "猫太", "武道大会", "雪原狼影"))
                    ):
                        continue
                    is_sword_lore = any(k in s_lbl for k in ("雪原剑客", "剑客行"))
                    tab_dot_roi = (170, max(85, b.cy - 68), 248, min(710, b.cy + 22))
                    has_dot = self.nav.vision.has_red_dot_badge(bot_sb, tab_dot_roi, threshold=0.58)
                    if not has_dot and not is_sword_lore:
                        continue
                    bot_candidates.append((s_lbl, is_sword_lore, has_dot, b.cx, b.cy))

                for idx_cand, (s_lbl, is_sword_lore, has_dot, init_cx, init_cy) in enumerate(bot_candidates):
                    tap_x, tap_y = init_cx, init_cy
                    if idx_cand > 0:
                        fresh_sb = self.nav.capture(check_drift=False)
                        fresh_box = self.nav.vision.find_text(fresh_sb, [s_lbl] + (["雪原剑客行", "雪原剑客", "剑客行"] if is_sword_lore else []), roi=(10, 95, 245, 715))
                        if fresh_box is not None:
                            tap_x, tap_y = fresh_box.cx, fresh_box.cy
                    logger.info("[限时活动] 左侧栏下方切换至活动页签「%s」(%d, %d, red_dot=%s)核验免费奖励...", s_lbl, tap_x, tap_y, has_dot)
                    self.nav.tap(tap_x, tap_y, wait=1.4 if is_sword_lore else 1.2)
                    pg_img = self.nav.capture()
                    pg_txt = self.nav.vision.read_text_concat(pg_img, roi=(250, 90, 1180, 620))
                    if is_sword_lore and not self._is_weapon_lore_page(pg_txt):
                        # Retry once: heavy slash-intro animation or slight sidebar shift
                        self.nav.sleep(0.8)
                        pg_img = self.nav.capture(check_drift=False)
                        pg_txt = self.nav.vision.read_text_concat(pg_img, roi=(250, 90, 1180, 620))
                        if not self._is_weapon_lore_page(pg_txt):
                            retry_box = self.nav.vision.find_text(pg_img, ["雪原剑客行", "雪原剑客", "剑客行"], roi=(10, 95, 245, 715))
                            if retry_box is not None:
                                self.nav.tap(retry_box.cx, retry_box.cy, wait=1.5)
                                pg_img = self.nav.capture(check_drift=False)
                                pg_txt = self.nav.vision.read_text_concat(pg_img, roi=(250, 90, 1180, 620))
                    if self._is_weapon_lore_page(pg_txt):
                        rows_before=self._read_weapon_lore_rows(pg_img,self.nav.vision)
                        if len(rows_before)!=4 or len({r[2] for r in rows_before})!=4:
                            limited_unverified+=1
                            details.append(f"武器秘闻({s_lbl})章节未核验")
                            continue
                        lore_c = self._claim_weapon_lore_chapters(pg_img, tab_has_red_dot=True)
                        if lore_c > 0:
                            claimed_limited += lore_c
                            details.append(f"武器秘闻({s_lbl})免费领x{lore_c}")
                        lore_after=self.nav.capture(check_drift=False)
                        if self._weapon_lore_complete(lore_after,self.nav.vision):
                            details.append(f"武器秘闻({s_lbl})4章已核验")
                        else:
                            limited_unverified+=1
                            details.append(f"武器秘闻({s_lbl})仍有未核验章节")
                    elif is_sword_lore:
                        limited_unverified+=1
                        details.append(f"武器秘闻({s_lbl})页面未核验")
                    elif not self._is_cum_recharge_page(pg_txt) and not any(k in pg_txt for k in ("猫太酬宾", "猫太")):
                        # Standard free claim button on any other newly-scrolled limited tab (strict filter + verify!)
                        for b_c in self.nav.vision.find_all_text(
                            pg_img, ["免费领取", "点击领取", "一键领取", "领取"], roi=(220, 100, 1265, 700)
                        ):
                            if any(bad in b_c.text for bad in ("已领取", "己领取", "不可领取", "未领取", "解锁", "累充", "首充", "购买", "充值", "龙玉", "勾玉", "前往", "¥", "￥")):
                                continue
                            b_roi = (max(0, b_c.x1 - 90), max(0, b_c.y1 - 35), min(1280, b_c.x2 + 90), min(720, b_c.y2 + 35))
                            if self.nav.vision.is_safe_non_jade_roi(pg_img, b_roi, strict_no_jade=self.nav.strict_no_jade):
                                self.nav.tap(b_c.cx, b_c.cy, wait=1.1)
                                payment_state, _ = self._recover_top_payment_overlay(self.nav.capture(handle_interrupts=False,check_drift=False))
                                if payment_state == "blocked":
                                    self.nav.return_home()
                                    details.append("限时活动误入充值/购买页面后未核验退出")
                                    return TaskResult(self.display_name,"partial","；".join(details),details=details)
                                if payment_state == "restored":
                                    limited_unverified += 1
                                    claim_tap_unverified += 1
                                    break
                                receipt=_verified_reward_receipt(self.nav)
                                self.nav.dismiss_reward_popups(2)
                                after_lim = self.nav.capture()
                                local_after=self.nav.vision.read_text_concat(after_lim,roi=b_roi)
                                if receipt or any(k in local_after for k in ("已领取","己领取","领取成功")):
                                    claimed_limited += 1
                                else:
                                    limited_unverified+=1
                                    claim_tap_unverified += 1
                                break

            w_status,w_summary,w_count=self.claim_wudao_top_in_hub(self.nav,self.nav.capture(check_drift=False))
            if w_status == "ok":
                self.nav._wudao_top_this_run = (self._game_day(), w_summary)
            details.append(w_summary)
            claimed_limited+=w_count
            if w_status=="partial":limited_unverified+=1
            details.append(f"限时活动巡检领取 {claimed_limited} 项（已核验）")
            if claim_tap_unverified:
                details.append(f"{claim_tap_unverified} 次限时活动领取点击未核验到账")
        # 猫太 is an independent free weekly check in the SAME open hub.
        # Always honor its own switch even if another event is incomplete.
        if bool(d.get("maotai_daily_gift", False)):
            from nmd3.tasks.shop_summon import MaotaiGiftTask
            mt_status, mt_summary = MaotaiGiftTask.claim_weekly_in_hub(self.nav,self.nav.capture(check_drift=False))
            details.append(mt_summary)
            if mt_status == "partial":
                limited_unverified += 1
        if want_cum and not cum_checked and not any("累充页未找到" in d for d in details):
            details.append("累充页未找到（未核验）")

        self.nav.return_home()
        status = "partial" if (cum_unverified or limited_unverified
                                or (want_cum and not cum_checked)) else "ok"
        return TaskResult(self.display_name, status, "；".join(details) if details else "限时活动巡检完成", details=details)


class RedeemCodeTask(BaseTask):
    """Auto-fetch active gift codes (BWIKI Semantic MediaWiki API + custom URL + manual list),
    skip already-redeemed/expired codes via persistent local ledger (`logs/redeemed_codes.json`),
    enter Chinese & ASCII codes human-naturally inside Settings -> 兑换码 -> 确定,
    and automatically close Settings & claim rewards from Mail when any code succeeds!"""

    task_id = "redeem_codes"
    display_name = "兑换码自动获取与兑换"
    checkpoint_exempt = True  # New codes can appear at any time; ledger deduplicates UI actions.

    # Calibrated 1280x720 coordinates (verified on exp_redeem_modal.png & probe_5_after_ldconsole.png)
    BTN_REDEEM_ICON = (165, 575)
    INPUT_BOX_CENTER = (714, 347)
    IME_BAR_CONFIRM = (1175, 655)
    BTN_YELLOW_CONFIRM = (640, 535)
    BTN_MODAL_DISMISS = (210, 148)
    BTN_SETTINGS_CLOSE = (1166, 86)

    def is_enabled(self) -> bool:
        dcfg = self.cfg.get("daily", {})
        if bool(dcfg.get("redeem_auto_fetch", True)):
            return True
        if str(dcfg.get("redeem_custom_url", "")).strip():
            return True
        codes = dcfg.get("redeem_codes") or []
        return len([c for c in codes if str(c).strip()]) > 0

    def _is_redeem_modal_open(self, img) -> bool:
        lbl = self.nav.vision.read_text_concat(img, roi=(420, 310, 575, 380))
        btn = self.nav.vision.read_text_concat(img, roi=(555, 495, 730, 575))
        return ("兑换码" in lbl) and ("确定" in btn)

    def _ensure_redeem_modal_open(self) -> bool:
        img = self.nav.capture()
        if self._is_redeem_modal_open(img):
            return True
        for _ in range(2):
            rd_box = self.nav.vision.find_text(img, ["兑换码"], roi=(60, 420, 620, 660))
            if rd_box is not None:
                self.nav.tap(rd_box.cx, max(440, rd_box.cy - 18), wait=1.0, jitter=6)
            else:
                self.nav.tap(*self.BTN_REDEEM_ICON, wait=1.0, jitter=8)
            img = self.nav.capture()
            if self._is_redeem_modal_open(img):
                return True
        return False

    def _input_code_into_box(self, code: str) -> bool:
        """Focus input box, wipe cached text, inject Chinese/ASCII code, close IME bar, and verify non-empty."""
        for attempt in range(2):
            self.nav.tap(*self.INPUT_BOX_CENTER, wait=0.85, jitter=8)
            self.nav.adb.clear_focused_text(32)
            self.nav.human_pause(0.25, 0.45)

            ok = self.nav.adb.input_unicode_text(code)
            if not ok:
                # Dismiss IME bar cleanly before returning False so subsequent codes don't stall on open keyboard!
                self.nav.tap(*self.IME_BAR_CONFIRM, wait=0.5, jitter=6)
                return False
            # Pause briefly like a human confirming what was pasted into the bottom bar
            self.nav.human_pause(0.55, 0.95)

            # Tap bottom-right white IME bar '确定' to commit text & dismiss IME bar cleanly
            self.nav.tap(*self.IME_BAR_CONFIRM, wait=0.6, jitter=8)

            # Verify text actually entered the in-game white box (placeholder '请输入兑换码' should be gone)
            img = self.nav.capture()
            box_txt = self.nav.vision.read_text_concat(img, roi=(575, 320, 865, 375))
            if box_txt and "请输入" not in box_txt:
                return True
            logger.warning("[兑换码] 第 %d 次输入 '%s' 未检测到输入框内容(box=%s)，重试...", attempt + 1, code, box_txt)
            self.nav.human_pause(0.4, 0.7)
        return False

    def _read_submit_feedback(self, code: str) -> tuple[str, str, bool]:
        """Poll rapidly after clicking yellow 确定 to capture the game toast/dialog feedback.
        Returns `(status, toast_text, modal_still_open)`.
        """
        ignored_fragments = ("兑换码", "确定", "切换账号", "二级密码", "常见问题", "设置", "音乐", "音效", "画质")
        best_status = "unknown"
        best_msg = ""
        modal_open = True

        # Natural ~1.8s reading window split into 5 fast frames so transient toasts (~1.0s) are never missed
        for frame_idx in range(5):
            self.nav.sleep(0.36)
            img = self.nav.adb.screencap_fast()
            modal_open = self._is_redeem_modal_open(img)

            # Primary toast area sits right above the white input box at y=200..305 (verified on probe_7_result_1.png)
            toast_txt = self.nav.vision.read_text_concat(img, roi=(240, 195, 1040, 310))
            st, norm = classify_redeem_toast(toast_txt)
            if st != "unknown":
                best_status, best_msg = st, norm
                # Wait briefly so toast fades naturally like a human reading it
                self.nav.human_pause(0.55, 0.95)
                break

            # Secondary check: in case a success/error dialog popped up in the center of the screen
            if not modal_open:
                center_boxes = self.nav.vision.ocr(img, roi=(260, 180, 1020, 560))
                filtered = [
                    b.text
                    for b in center_boxes
                    if b.text.strip()
                    and b.text.strip() not in code
                    and not any(ig == b.text.strip() for ig in ignored_fragments)
                ]
                joined = "".join(filtered)
                st2, norm2 = classify_redeem_toast(joined)
                if st2 != "unknown":
                    best_status, best_msg = st2, norm2
                    self.nav.human_pause(0.55, 0.95)
                    break
            elif toast_txt and len(toast_txt) >= 3 and not best_msg:
                best_msg = toast_txt

        return best_status, best_msg, modal_open

    def run(self) -> TaskResult:
        dcfg = self.cfg.get("daily", {})
        manual_codes = [str(c).strip() for c in (dcfg.get("redeem_codes") or []) if str(c).strip()]
        auto_fetch = bool(dcfg.get("redeem_auto_fetch", True))
        include_permanent = bool(dcfg.get("redeem_include_permanent", True))
        custom_url = str(dcfg.get("redeem_custom_url", "")).strip()
        auto_claim_mail = bool(dcfg.get("redeem_auto_claim_mail", True))

        ledger = GiftCodeLedger(self.nav.log_dir / "redeemed_codes.json")
        candidates, src_stats = collect_candidate_codes(
            manual_codes=manual_codes,
            auto_fetch=auto_fetch,
            custom_url=custom_url,
            include_permanent=include_permanent,
        )
        bwiki_incomplete = auto_fetch and not src_stats.get("bwiki_ok", True)
        if not candidates:
            if bwiki_incomplete:
                return TaskResult(self.display_name, "partial", "BWIKI 暂未完整核验，待网络恢复自动重试（无待兑码）")
            if auto_fetch:
                return TaskResult(self.display_name, "ok", "已核验 BWIKI 当前暂无可用兑换码")
            return TaskResult(self.display_name, "skipped", "未配置可用兑换码")

        pending = [e for e in candidates if not ledger.is_handled(e.code)]
        skipped_cnt = len(candidates) - len(pending)
        logger.info(
            "[兑换码] 汇总候选 %d 个 (BWIKI=%d / 手动=%d / 自定义=%d / 长期=%d)，跳过已处理 %d 个，待兑换 %d 个",
            len(candidates),
            src_stats["bwiki"],
            src_stats["manual"],
            src_stats["custom_url"],
            src_stats["builtin"],
            skipped_cnt,
            len(pending),
        )
        if not pending:
            if bwiki_incomplete:
                return TaskResult(
                    self.display_name,
                    "partial",
                    "BWIKI 拉取失败且本地无其他待兑码（不写今日完成标记，待网络恢复后自动重试）",
                )
            return TaskResult(
                self.display_name,
                "ok",
                f"已核对最新兑换码 {len(candidates)} 个，均已兑换/处理（本地台账自动去重，无需重复打开设置）",
            )

        # Record Home mail red-dot baseline before redeeming so we also catch mail arrival visually
        if not self.nav.return_home():
            return TaskResult(self.display_name, "error", "无法返回主界面打开设置")
        home_before = self.nav.capture(check_drift=False)
        mail_dot_before = self.nav.vision.has_red_dot_badge(
            home_before, RedDotSweepTask.HOME_RED_DOT_ROIS["mail"], threshold=0.60
        )

        if not self.nav.goto_home_entry("settings", wait=1.35, expected_pages={"settings"}):
            return TaskResult(self.display_name, "error", "无法打开设置界面")
        self.nav.human_pause(0.5, 0.9)

        ok_codes: List[str] = []
        used_codes: List[str] = []
        expired_codes: List[str] = []
        invalid_codes: List[str] = []
        unknown_codes: List[str] = []
        details: List[str] = []

        modal_failed = False
        attempted = 0
        for idx, entry in enumerate(pending):
            if not self._ensure_redeem_modal_open():
                logger.warning("[兑换码] 无法打开兑换码输入弹窗，终止后续输入。")
                modal_failed = True
                break
            attempted += 1

            self.nav.human_pause(0.4, 0.75)
            logger.info("[兑换码] (%d/%d) 输入 [%s] %s ...", idx + 1, len(pending), entry.tag, entry.code)
            if not self._input_code_into_box(entry.code):
                logger.warning("[兑换码] 无法将 '%s' 填入输入框，跳过本条。", entry.code)
                unknown_codes.append(entry.code)
                continue

            # Natural human pause after confirming text in the box before clicking yellow 确定
            self.nav.human_pause(0.5, 0.9)
            self.nav.tap(*self.BTN_YELLOW_CONFIRM, wait=0.0, jitter=7, humanize=False)

            status, toast_msg, modal_open = self._read_submit_feedback(entry.code)
            if status == "ok":
                ok_codes.append(entry.code)
                self.nav.save_shot(self.nav.capture(check_drift=False), f"redeem_ok_{entry.code[:8]}")
                logger.info("[兑换码] 「%s」 -> 兑换成功！(提示: %s)", entry.code, toast_msg)
            elif status == "used":
                used_codes.append(entry.code)
                logger.info("[兑换码] 「%s」 -> 已领取/已使用 (提示: %s)", entry.code, toast_msg)
            elif status == "expired":
                expired_codes.append(entry.code)
                logger.info("[兑换码] 「%s」 -> 已过期/已失效 (提示: %s)", entry.code, toast_msg)
            elif status == "invalid":
                invalid_codes.append(entry.code)
                logger.info("[兑换码] 「%s」 -> 无效礼包码 (提示: %s)", entry.code, toast_msg)
            else:
                unknown_codes.append(entry.code)
                logger.info("[兑换码] 「%s」 -> 未识别到明确提示 (raw=%s)", entry.code, toast_msg or "空")

            # Persist definitive outcomes immediately so future runs never retry them
            if status in GiftCodeLedger.FINAL_STATUSES:
                ledger.record(entry.code, status, toast=toast_msg, source=entry.source, tag=entry.tag)

            # Dismiss any confirmation popup if modal closed onto a dialog
            if not modal_open:
                self.nav.dismiss_reward_popups(max_clicks=2)

            if idx + 1 < len(pending):
                self.nav.human_pause(0.65, 1.15)

        # Human-like exit: close redeem modal -> pause -> tap Settings × -> back to Home
        cur_img = self.nav.capture(check_drift=False)
        if self._is_redeem_modal_open(cur_img):
            self.nav.tap(*self.BTN_MODAL_DISMISS, wait=0.75, jitter=10)
        self.nav.human_pause(0.45, 0.8)
        self.nav.tap(*self.BTN_SETTINGS_CLOSE, wait=1.0, jitter=5)
        self.nav.clear_expected_pages()
        self.nav.return_home()

        # Check Mail arrival & automatically open Mail to claim gift rewards!
        mail_claimed_msg = ""
        if auto_claim_mail:
            self.nav.human_pause(0.9, 1.4)
            home_after = self.nav.capture(check_drift=False)
            mail_dot_after = self.nav.vision.has_red_dot_badge(
                home_after, RedDotSweepTask.HOME_RED_DOT_ROIS["mail"], threshold=0.60
            )
            if ok_codes or (mail_dot_after and (not mail_dot_before or unknown_codes)):
                logger.info(
                    "[兑换码] 兑换成功 %d 个（邮箱红点=%s），自动前往邮箱一键领取奖励...",
                    len(ok_codes),
                    mail_dot_after,
                )
                mail_res = MailClaimTask(self.nav, self.cfg).run()
                mail_claimed_msg = f"已自动前往邮箱收取({mail_res.summary})"
                details.append(mail_claimed_msg)

        if ok_codes:
            details.insert(0, f"兑换成功 {len(ok_codes)} 个: {'、'.join(ok_codes)}")
        if used_codes:
            details.append(f"已领过 {len(used_codes)} 个")
        if expired_codes:
            details.append(f"已过期 {len(expired_codes)} 个")
        if invalid_codes:
            details.append(f"无效 {len(invalid_codes)} 个")
        if unknown_codes:
            details.append(f"未确认 {len(unknown_codes)} 个")
        if skipped_cnt:
            details.append(f"台账跳过 {skipped_cnt} 个")

        if modal_failed and attempted == 0:
            details.insert(0, "未能打开兑换码输入弹窗")
            return TaskResult(self.display_name, "error", "；".join(details), details=details)
        if modal_failed:
            details.append("中途无法再次打开兑换码弹窗")
        if bwiki_incomplete:
            details.append("BWIKI 未完整核验，已记录本次到账，待下轮重试")
        summary = "；".join(details) if details else f"已处理 {attempted} 个兑换码"
        final_st = "partial" if (modal_failed or unknown_codes or bwiki_incomplete) else "ok"
        return TaskResult(self.display_name, final_st, summary, details=details)


class RedDotSweepTask(BaseTask):
    """Private Chat Blessing Coin-Pouch Claimer & Clan Red-Envelope / Opportunistic Invite Helper.

    1. Opens 聊天 -> 私聊: clicks EVERY friend avatar with a red unread number badge at its top-left
       corner (zero-fling overlap scrolling + up to 2 Down/Up passes until `私聊` unread count hits 0),
       and claims all unclaimed golden coin pouches (with automatic chat scroll-up when a friend has
       an entire page or multiple pages of pouches!).
    2. Switches to 聊天 -> 家族 (zero camping!):
       - Claims any unclaimed 忍币红包 / 勾玉红包 (checks current page + scrolls up recent pages).
       - If an active, non-expired, not-full 家族 S/SS+ 悬赏令 or 家族BOSS / 师徒BOSS happens to be
         visible right on the latest page, opportunistically hops in, readies immediately, and fights!
    Strictly ignores useless red dots on 背包 / 武器 / 宝物 / 忍者 / 秘卷 / 故事.
    """

    task_id = "red_dot_sweep"
    display_name = "私聊祝福钱袋与家族红包"
    hub_key = "chat"

    # Calibrated Home screen useful red-dot ROIs (strictly ignores useless 背包/武器/宝物/忍者/秘卷!)
    HOME_RED_DOT_ROIS = {
        "mail": (1140, 10, 1188, 54),
        "chat": (50, 415, 95, 455),
        "patrol": (148, 224, 186, 260),
    }

    def detect_home_red_dots(self, home_img: np.ndarray) -> List[str]:
        """Detect actionable Home red dots (mail / chat / patrol) for 24h daemon smart polling."""
        active: List[str] = []
        for key, roi in self.HOME_RED_DOT_ROIS.items():
            if self.nav.vision.has_red_dot_badge(home_img, roi, threshold=0.58):
                active.append(key)
        return active

    # Calibrated 1280x720 coords verified on exp_rd_chat_private.png & exp_pouch_after1.png
    TAB_PRIVATE = (92, 38)
    TAB_PRIVATE_BADGE_ROI = (142, 8, 186, 36)
    CLOSE_CHAT_SKY = (1100, 460)  # 抽屉外区域，旧775在抽屉消息区内会误点卡片（2026-12-20实测）
    # Right-side private-chat friend avatar column (x=733..872, y=68..645)
    FRIEND_TAP_X = 802  # Dead-center of avatar, safely away from blue 'x' (858,86) and red block (678,108)
    FRIEND_BADGE_STRIP = (740, 68, 764, 645)  # Clean left margin where ONLY red unread pills protrude (avatars start x>=760)

    def is_enabled(self) -> bool:
        return bool(self.cfg.get("daily", {}).get("red_dot_sweep", True))

    @staticmethod
    def find_unread_friend_badges(img: np.ndarray) -> List[Tuple[int, int]]:
        """Detect EVERY red unread number badge at top-left of friend avatars in continuous Y (x=740..764, y=68..645).

        Verified on exp_rd_chat_private.png:
        - Real red unread number badges protrude into the solid blue left margin x=740..764 with:
            h=18px, red_px=281..287, white_px=145..157 (white border + white numeral).
        - Bright red/white avatar frames (e.g. Sakura, 破镜, JL大哥突然) stay inside x>=760 and have
            h<=2px, red_px<=10 -> ZERO false positives at ANY arbitrary scrolled Y offset!

        Returns list of `(badge_y1, avatar_tap_y)` sorted top-to-bottom.
        """
        x1, y1, x2, y2 = RedDotSweepTask.FRIEND_BADGE_STRIP
        strip = img[y1:y2, x1:x2]
        if strip.size == 0:
            return []
        hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
        red_mask = (
            ((hsv[:, :, 0] <= 8) | (hsv[:, :, 0] >= 172))
            & (hsv[:, :, 1] >= 160)
            & (hsv[:, :, 2] >= 150)
        )
        white_mask = (hsv[:, :, 2] >= 220) & (hsv[:, :, 1] <= 50)
        row_red = red_mask.sum(axis=1)

        badges: List[Tuple[int, int]] = []
        in_band = False
        b_start = 0
        gap = 0
        n_rows = len(row_red)

        def _commit_band(bs: int, be: int) -> None:
            height = be - bs + 1
            red_px = int(row_red[bs : be + 1].sum())
            w_lo = max(0, bs - 3)
            w_hi = min(n_rows, be + 4)
            white_px = int(white_mask[w_lo:w_hi].sum())
            if height >= 10 and red_px >= 100 and white_px >= 45:
                abs_y1 = y1 + bs
                tap_y = min(632, abs_y1 + 48)
                badges.append((abs_y1, tap_y))

        for row_i, cnt in enumerate(row_red):
            if cnt >= 4:
                if not in_band:
                    in_band = True
                    b_start = row_i
                gap = 0
            elif in_band:
                gap += 1
                if gap > 2:
                    _commit_band(b_start, row_i - gap)
                    in_band = False
        if in_band:
            _commit_band(b_start, n_rows - 1)
        return badges

    @staticmethod
    def find_golden_pouches(img: np.ndarray) -> List[Tuple[int, int]]:
        """Locate unclaimed golden coin-pouch (钱袋) click centers in Private Chat column x=485..605, y=105..635.
        Verified on exp_rd_chat_private.png: unclaimed golden pouch = ~1846 px; claimed grayscale = 0 px!
        Returns list of `(tap_x, tap_y)` sorted bottom-to-top (newest first).
        """
        x1, y1, x2, y2 = 485, 105, 605, 635
        strip = img[y1:y2, x1:x2]
        if strip.size == 0:
            return []
        hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
        gold_mask = (
            (hsv[:, :, 0] >= 8)
            & (hsv[:, :, 0] <= 32)
            & (hsv[:, :, 1] >= 75)
            & (hsv[:, :, 2] >= 90)
        )
        row_counts = gold_mask.sum(axis=1)
        # Group contiguous vertical bands where rows contain golden pouch pixels
        pouches: List[Tuple[int, int]] = []
        in_band = False
        b_start = 0
        gap = 0
        for row_i, cnt in enumerate(row_counts):
            if cnt >= 6:
                if not in_band:
                    in_band = True
                    b_start = row_i
                gap = 0
            elif in_band:
                gap += 1
                if gap > 14:
                    b_end = row_i - gap
                    total_px = int(row_counts[b_start : b_end + 1].sum())
                    if total_px >= 320 and (b_end - b_start) >= 18:
                        cy = y1 + (b_start + b_end) // 2
                        pouches.append((542, cy))
                    in_band = False
        if in_band:
            b_end = len(row_counts) - 1
            total_px = int(row_counts[b_start : b_end + 1].sum())
            if total_px >= 320 and (b_end - b_start) >= 18:
                cy = y1 + (b_start + b_end) // 2
                pouches.append((542, cy))

        pouches.reverse()
        return pouches

    def _fast_cap(self) -> np.ndarray:
        fast_fn = getattr(getattr(self.nav, "adb", None), "screencap_fast", None)
        return fast_fn() if fast_fn is not None else self.nav.capture(check_drift=False)

    def _claim_visible_pouches_once(self, initial_img: Optional[np.ndarray] = None) -> Tuple[int, bool, bool]:
        """Claim all unclaimed golden coin pouches currently visible on the active chat page.
        Returns `(claimed_count, cap_reached, had_unclaimed_failure)`.
        """
        claimed = 0
        cap_reached = False
        had_failure = False
        cur = initial_img
        for _ in range(6):
            if cur is None:
                cur = self._fast_cap() if claimed > 0 else self.nav.capture()
            pouches = [p for p in self.find_golden_pouches(cur) if 118 <= p[1] <= 622]
            if not pouches:
                break
            px, py = pouches[0]
            logger.info("[私聊钱袋] 发现未领取祝福钱袋 (%d, %d)，点击领取忍币...", px, py)
            self.nav.tap(px, py, wait=0.62, jitter=6)

            adb = getattr(self.nav, "adb", None)
            pop_fn = getattr(adb, "screencap_fast", None) or getattr(adb, "screencap", None)
            pop = pop_fn() if pop_fn is not None else self.nav.capture(check_drift=False)
            m_confirm = self.nav.vision.match_template(
                pop, "btn_confirm_yellow", roi=(480, 580, 800, 710), threshold=0.75
            )
            if m_confirm:
                # Fast path: golden pouch opened standard '恭喜获得' with yellow 确定 — verify BOTH top & mid!
                pop_top = self.nav.vision.read_text_concat(pop, roi=(340, 30, 940, 240))
                pop_mid = self.nav.vision.read_text_concat(pop, roi=(220, 180, 1060, 560))
                pop_all = f"{pop_top} {pop_mid}"
                if any(k in pop_all for k in ("上限", "已满", "今日已达", "已达上限", "达到上限", "次数已用完", "明日再来")):
                    logger.info("[私聊钱袋] 检测到今日祝福钱袋领取上限提示 (%s)，后续仅清未读红点。", pop_all[:35])
                    self.nav.dismiss_reward_popups(2)
                    cap_reached = True
                    break
                if (
                    GameNavigator.is_pure_reward_modal(pop_top,pop_mid)
                ):
                    # CRITICAL: check_drift=False prevents drift guard closing modal first and clicking through onto '发送'!
                    self.nav.tap(m_confirm[0], m_confirm[1], wait=0.45, jitter=6, check_drift=False)
                    claimed += 1
                    cur = self._fast_cap()
                    if self.nav.vision.match_template(cur, "btn_confirm_yellow", roi=(480, 580, 800, 710), threshold=0.75):
                        self.nav.dismiss_reward_popups(2)
                        cur = None
                    continue

            pop_txt = self.nav.vision.read_text_concat(pop, roi=(200, 80, 1080, 680))
            if any(k in pop_txt for k in ("上限", "已满", "今日已达", "已达上限", "达到上限", "次数已用完", "明日再来")):
                logger.info("[私聊钱袋] 检测到今日祝福钱袋领取上限提示 (%s)，后续仅清未读红点。", pop_txt[:35])
                self.nav.dismiss_reward_popups(2)
                cap_reached = True
                break

            if any(k in pop_txt for k in ("恭喜获得", "获得奖励")):
                self.nav.dismiss_reward_popups(2)
                claimed += 1
                cur = None
            else:
                # Re-check whether pouch turned gray (auto-claimed without popup)
                after = self._fast_cap()
                after_pouches = [p for p in self.find_golden_pouches(after) if 118 <= p[1] <= 622]
                if len(after_pouches) < len(pouches):
                    claimed += 1
                    cur = after
                else:
                    # Avoid infinite loop on a stubborn/capped/expired pouch
                    had_failure = True
                    break
        return claimed, cap_reached, had_failure

    def _claim_pouches_in_current_chat(self) -> Tuple[int, bool, bool]:
        """Claim ALL unclaimed golden coin pouches in the currently open friend chat,
        automatically scrolling UP through chat history whenever pouches are found (handles
        friends with an entire page + older pages full of blessing coin pouches!).

        Returns `(total_claimed, cap_reached, had_unclaimed_failure)`.
        """
        total_claimed = 0
        cap_reached = False
        had_failure = False

        # Page 0: claim all visible golden pouches at the bottom of the chat
        c0, cap_reached, fail0 = self._claim_visible_pouches_once()
        total_claimed += c0
        if fail0 and c0 == 0:
            had_failure = True

        # Only scroll UP inside chat history if this friend actually had unclaimed golden pouches!
        if c0 == 0 or cap_reached or had_failure:
            return total_claimed, cap_reached, had_failure

        # Keep scrolling UP (drag y=195 -> y=565, ~2.2 cards with ~1 card overlap) to claim stacked older pouches
        empty_pages = 0
        cur_before = self._fast_cap()
        for page_i in range(10):
            prev_chat = cur_before[110:630, 80:650].copy()
            # Swipe safely inside text column x=330 (away from pouches x=485..605 & right friend strip x=733..872)
            self.nav.swipe(330, 195, 330, 565, ms=650, wait=0.45, humanize=False)
            cur_after = self._fast_cap()
            if self.nav.vision.screen_diff(prev_chat, cur_after[110:630, 80:650]) < 1.8:
                # Reached the very top of this friend's chat history
                break

            c_page, cap_reached, fail_page = self._claim_visible_pouches_once(initial_img=cur_after)
            cur_before = self._fast_cap() if c_page > 0 else cur_after
            total_claimed += c_page
            if cap_reached:
                break
            if fail_page and c_page == 0:
                had_failure = True
                break
            if c_page > 0:
                logger.info("[私聊钱袋] 向上翻页第 %d 页继续领取 %d 个祝福钱袋。", page_i + 1, c_page)
                empty_pages = 0
            else:
                empty_pages += 1
                # If friend already yielded a full page (3+) of pouches, tolerate 1 extra empty scroll-up
                # in case claiming snapped chat back to bottom; otherwise stop after first empty page.
                max_empty = 2 if total_claimed >= 3 else 1
                if empty_pages >= max_empty:
                    break

        return total_claimed, cap_reached, had_failure

    def _has_private_tab_unread(self, img: np.ndarray) -> bool:
        """Check whether the top-left `私聊` tab still displays a red unread counter badge."""
        return self.nav.vision.has_red_dot(img, self.TAB_PRIVATE_BADGE_ROI, min_pixels=15)

    def _sweep_visible_unread(
        self,
        at_edge: bool,
        cap_reached: bool,
        consecutive_pouch_fails: int,
        friends_checked: int,
        max_friends: int,
        initial_img: Optional[np.ndarray] = None,
    ) -> Tuple[int, int, bool, int, np.ndarray]:
        """Click every friend avatar with a red unread number badge currently visible on screen.
        Returns `(delta_claimed, delta_friends, cap_reached, consecutive_pouch_fails, last_img)`.
        """
        delta_claimed = 0
        delta_friends = 0
        visited_badge_ys: List[int] = []
        cur = initial_img if initial_img is not None else self.nav.capture()

        for step in range(8):
            if friends_checked + delta_friends >= max_friends:
                break
            if step > 0:
                cur = self.nav.capture()
            if self.nav.detect_page(cur) != "chat":
                break
            badges = self.find_unread_friend_badges(cur)
            # Pick first unvisited badge; leave edge-clipped bottom badges (y1 > 610) for next scroll unless at_edge
            chosen: Optional[Tuple[int, int]] = None
            for by1, tap_y in badges:
                if (not at_edge) and by1 > 610:
                    continue
                if any(abs(by1 - vy) <= 14 for vy in visited_badge_ys):
                    continue
                chosen = (by1, tap_y)
                break
            if chosen is None:
                break

            by1, tap_y = chosen
            visited_badge_ys.append(by1)
            logger.info("[私聊清红点] 点击带红色未读数好友头像 (badge_y=%d -> tap_y=%d)...", by1, tap_y)
            self.nav.tap(self.FRIEND_TAP_X, tap_y, wait=0.50 if cap_reached else 0.68, jitter=5)
            delta_friends += 1

            if not cap_reached:
                c_now, hit_cap, failed = self._claim_pouches_in_current_chat()
                delta_claimed += c_now
                if hit_cap:
                    cap_reached = True
                elif c_now > 0:
                    consecutive_pouch_fails = 0
                elif failed:
                    consecutive_pouch_fails += 1
                    if consecutive_pouch_fails >= 3:
                        logger.info("[私聊钱袋] 连续 3 次钱袋点击后未变灰，判定已达今日领取上限，继续清理剩余未读红点。")
                        cap_reached = True

        return delta_claimed, delta_friends, cap_reached, consecutive_pouch_fails, cur

    def _sweep_clan_chat_opportunistic(self) -> Tuple[List[str], List[str]]:
        """Pass through 聊天 -> 家族 once (ZERO camping!):
        1) Claim unclaimed 忍币红包 / 勾玉红包 on the latest page.
        2) If an active, non-gray, not-full S/SS+ 悬赏令 or 家族BOSS / 师徒BOSS happens to be visible on the
           latest page right now, opportunistically join, ready immediately, and fight (max 1 quick run).
        3) Scroll UP up to 4 recent pages (extending up to 8 if envelopes found) to grab any older unclaimed
           忍币/勾玉红包 pushed up by system messages.

        Returns `(clan_red_envelope_notes, opportunistic_runs)`.
        """
        from nmd3.tasks.region_hangup import (
            RegionHangupTask,
            claim_clan_red_envelope,
            find_clan_red_envelopes,
            is_card_visually_expired_gray,
            match_clan_opportunistic_card,
        )

        envelope_notes: List[str] = []
        opp_runs: List[str] = []

        cur = self.nav.capture()
        if self.nav.detect_page(cur) != "chat":
            return [], []

        # Switch to 家族 tab (OCR-located) — also collapses 私聊 right avatar strip cleanly!
        if not self.nav.tap_text("家族", roi=(160, 6, 440, 72), wait=0.95, img=cur):
            self.nav.tap(275, 38, wait=0.95, jitter=6)
        clan_img = self.nav.capture()
        if self.nav.detect_page(clan_img) != "chat":
            return [], []

        def _claim_envelopes_on_page(img_page: np.ndarray) -> Tuple[List[str], np.ndarray]:
            claimed_notes: List[str] = []
            tried_ys: List[int] = []
            cur_p = img_page
            for _ in range(5):
                envs = find_clan_red_envelopes(cur_p, self.nav.vision)
                chosen = None
                for ex, ey, elabel in envs:
                    if any(abs(ey - ty) <= 36 for ty in tried_ys):
                        continue
                    chosen = (ex, ey, elabel)
                    break
                if chosen is None:
                    break
                ex, ey, elabel = chosen
                tried_ys.append(ey)
                ok_env, env_note = claim_clan_red_envelope(self.nav, ex, ey, elabel)
                if ok_env:
                    claimed_notes.append(env_note.replace("成功领取", ""))
                    logger.info("[家族红包] %s！", env_note)
                else:
                    logger.info("[家族红包] %s。", env_note)
                cur_p = self.nav.capture()
                if self.nav.detect_page(cur_p) != "chat":
                    break
            return claimed_notes, cur_p

        # Step 1: Claim any unclaimed 忍币/勾玉红包 visible on the latest page (Page 0)
        n0, clan_img = _claim_envelopes_on_page(clan_img)
        envelope_notes.extend(n0)

        # Step 2: One-shot glance on Page 0 ONLY for live, not-full 家族 S/SS+ 悬赏 or 家族BOSS (ZERO camping!)
        if self.nav.detect_page(clan_img) == "chat":
            cards = RegionHangupTask.extract_chat_cards(clan_img, self.nav.vision)
            for card in cards:
                if is_card_visually_expired_gray(clan_img, card.y1, card.y2):
                    continue
                matched = match_clan_opportunistic_card(card.text, self.cfg)
                if not matched:
                    continue
                _, label = matched
                logger.info("[家族顺手蹭车] 最新消息发现未满[%s] (%s)，顺手进入参战！", label, card.text[:48])
                self.nav.tap(card.tap_x, card.tap_y, wait=0.45, jitter=6)
                helper = RegionHangupTask(self.nav, self.cfg)
                outcome, note = helper._ready_and_fight_room(label, self.cfg.get("region", {}))
                if outcome == "completed":
                    opp_runs.append(label)
                    logger.info("[家族顺手蹭车] 成功完成 %s！", label)
                else:
                    logger.info("[家族顺手蹭车] 未进入战斗: %s", note)
                break  # Only 1 opportunistic join; never camp in Clan Chat!

        # Step 3: If still on 家族 chat, restore drift guard and scroll UP 4 recent pages (up to 8 if envelopes found)
        clan_img = self.nav.capture(check_drift=False)
        if self.nav.detect_page(clan_img) == "chat":
            self.nav.set_expected_pages({"chat"})
            max_hist_pages = 4
            page_i = 0
            while page_i < max_hist_pages and page_i < 8:
                prev_chat = clan_img[90:635, 95:635].copy()
                self.nav.swipe(330, 195, 330, 565, ms=700, wait=0.50, humanize=False)
                clan_img = self.nav.capture()
                if self.nav.detect_page(clan_img) != "chat":
                    break
                if self.nav.vision.screen_diff(prev_chat, clan_img[90:635, 95:635]) < 1.8:
                    break
                n_hist, clan_img = _claim_envelopes_on_page(clan_img)
                if n_hist:
                    envelope_notes.extend(n_hist)
                    max_hist_pages = min(8, page_i + 3)
                page_i += 1

        return envelope_notes, opp_runs

    def run(self) -> TaskResult:
        if not self.nav.goto_home_entry("chat", wait=1.25, expected_pages={"chat"}):
            return TaskResult(self.display_name, "error", "无法打开主界面聊天窗口")

        self.nav.human_pause(0.35, 0.65)
        chat_open = self.nav.capture()
        if not self.nav.tap_text("私聊", roi=(10, 6, 260, 72), wait=1.1, img=chat_open):
            self.nav.tap(*self.TAB_PRIVATE, wait=1.1, jitter=6)

        total_claimed = 0
        friends_checked = 0
        clan_envelope_notes: List[str] = []
        clan_opp_runs: List[str] = []
        cap_reached = False
        consecutive_pouch_fails = 0
        private_verified=False
        max_friends = 180
        max_scrolls_per_dir = 75

        try:
            # 1. Check the currently open first friend's chat right away (including chat scroll-up if pouches found!)
            c0, cap_reached, fail0 = self._claim_pouches_in_current_chat()
            total_claimed += c0
            friends_checked += 1
            if fail0 and c0 == 0:
                consecutive_pouch_fails += 1

            # 2. Up to 2 full Down + Up sweep cycles with gentle overlap drags (dy=220px / 900ms -> >2 avatars overlap)
            #    Stops IMMEDIATELY as soon as the top-left `私聊` tab red unread counter vanishes!
            cur_img = self.nav.capture()
            for cycle in range(2):
                if friends_checked >= max_friends or self.nav.detect_page(cur_img) != "chat":
                    break

                # --- Pass A: Sweep downward from current position to bottom ---
                at_bottom = False
                for _ in range(max_scrolls_per_dir):
                    if friends_checked >= max_friends:
                        break
                    dc, df, cap_reached, consecutive_pouch_fails, cur_img = self._sweep_visible_unread(
                        at_edge=at_bottom,
                        cap_reached=cap_reached,
                        consecutive_pouch_fails=consecutive_pouch_fails,
                        friends_checked=friends_checked,
                        max_friends=max_friends,
                        initial_img=cur_img,
                    )
                    total_claimed += dc
                    friends_checked += df

                    if friends_checked >= max_friends or self.nav.detect_page(cur_img) != "chat":
                        break
                    if not self._has_private_tab_unread(cur_img):
                        logger.info("[私聊清红点] 私聊页签红色未读数已全部清空！")
                        break
                    if at_bottom:
                        break

                    # Gentle 260px drag over 550ms (humanize=False for zero fling & >1.8 avatars overlap);
                    # use _fast_cap() during empty-list scrolling, full capture() only every 5 scrolls to stay drift-safe & 4x faster!
                    prev_strip = cur_img[70:645, 735:870].copy()
                    self.nav.swipe(self.FRIEND_TAP_X, 540, self.FRIEND_TAP_X, 280, ms=550, wait=0.35, humanize=False, check_drift=(_ % 5 == 0))
                    cur_img = self.nav.capture() if (_ % 5 == 4) else self._fast_cap()
                    if self.nav.vision.screen_diff(prev_strip, cur_img[70:645, 735:870]) < 1.8:
                        at_bottom = True

                if (
                    friends_checked >= max_friends
                    or self.nav.detect_page(cur_img) != "chat"
                    or not self._has_private_tab_unread(cur_img)
                ):
                    break

                # --- Pass B: Sweep back upward to catch any re-ordered or newly arrived unread badges ---
                logger.info("[私聊清红点] 第 %d 轮回扫：底部仍有未读红点，慢速向上清扫...", cycle + 1)
                at_top = False
                for _ in range(max_scrolls_per_dir):
                    if friends_checked >= max_friends or self.nav.detect_page(cur_img) != "chat":
                        break
                    if not self._has_private_tab_unread(cur_img):
                        logger.info("[私聊清红点] 私聊页签红色未读数已全部清空！")
                        break
                    prev_strip = cur_img[70:645, 735:870].copy()
                    self.nav.swipe(self.FRIEND_TAP_X, 280, self.FRIEND_TAP_X, 540, ms=550, wait=0.35, humanize=False, check_drift=(_ % 5 == 0))
                    cur_img = self.nav.capture() if (_ % 5 == 4) else self._fast_cap()
                    if self.nav.vision.screen_diff(prev_strip, cur_img[70:645, 735:870]) < 1.8:
                        at_top = True
                    dc, df, cap_reached, consecutive_pouch_fails, cur_img = self._sweep_visible_unread(
                        at_edge=True,
                        cap_reached=cap_reached,
                        consecutive_pouch_fails=consecutive_pouch_fails,
                        friends_checked=friends_checked,
                        max_friends=max_friends,
                        initial_img=cur_img,
                    )
                    total_claimed += dc
                    friends_checked += df
                    if at_top or not self._has_private_tab_unread(cur_img):
                        break

            # Note: hitting daily cap via 3x unchanged pouch sets cap_reached=True with consecutive_pouch_fails==3;
            # once cap_reached is confirmed (and unread badges swept), private chat sweep IS verified complete!
            private_verified = (
                self.nav.detect_page(cur_img) == "chat"
                and (cap_reached or (not self._has_private_tab_unread(cur_img) and not consecutive_pouch_fails))
            )
            # 3. Switch to 家族 tab once: grab unclaimed 忍币/勾玉红包 + opportunistically join live not-full 悬赏/BOSS!
            clan_envelope_notes, clan_opp_runs = self._sweep_clan_chat_opportunistic()
        finally:
            self.nav.clear_expected_pages()
            if self.stay_in_hub:
                # Seamless handoff to RegionHangupTask inside the SAME open 聊天 drawer (switch off 私聊 onto 家族 tab)
                cur_end = self.nav.capture(check_drift=False)
                if self.nav.detect_page(cur_end) == "chat":
                    logger.info("[私聊/家族] 后续立即执行地区频道挂机，保持聊天窗口开启无缝切往地区频道！")
                    self.nav.tap(275, 38, wait=0.45, jitter=6)
                else:
                    # Not in chat anymore (e.g. cap_reached popup / combat exit) -> fall back to Home!
                    self.stay_in_hub = False
                    self.nav.return_home()
            else:
                cur_end = self.nav.capture(check_drift=False)
                if self.nav.detect_page(cur_end) == "chat":
                    # Collapse 私聊 right avatar strip by tapping 家族 tab first, then tap safe blue sky
                    self.nav.tap(275, 38, wait=0.45, jitter=6)
                    self.nav.tap(*self.CLOSE_CHAT_SKY, wait=0.85, jitter=8)
                self.nav.return_home()

        cap_note = "（已达今日钱袋上限）" if cap_reached else ""
        parts = [f"已巡检私聊 {friends_checked} 位好友，领取祝福钱袋 {total_claimed} 个{cap_note}"]
        if clan_envelope_notes:
            parts.append(f"领取家族红包 {len(clan_envelope_notes)} 个({'、'.join(clan_envelope_notes)})")
        else:
            parts.append("家族频道暂无未领红包")
        if clan_opp_runs:
            parts.append(f"顺手打家族未满车 {len(clan_opp_runs)} 场({'、'.join(clan_opp_runs)})")
        if private_verified:
            parts.append("私聊领取状态已核验")
        else:
            parts.append("私聊仍有未读或钱袋未核验，保留待续做")
        summary = "；".join(parts)
        return TaskResult(self.display_name, "ok" if private_verified else "partial", summary, details=parts)
