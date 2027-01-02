"""Rotating Weekend Events task (集会所 page 2 right slot: 同屏竞速 / 多人竞速 / 忍界乱斗 / 光影忍法帖 / 忍者委托 / 讨伐鬼族)."""

from __future__ import annotations

import logging
from typing import List, Tuple

from nmd3.core.navigator import GameNavigator
from nmd3.core.squad import event_slot
from nmd3.tasks.base import BaseTask, TaskResult
from nmd3.tasks import ghost_hunt

logger = logging.getLogger("nmd3.tasks.weekend")


class WeekendEventTask(BaseTask):
    """Automatically detects whichever rotating Weekend Event is currently featured in 集会所 (page 2 right slot),
    claims all completed/settlement rewards (strictly non-jade!), and optionally runs auto-combat matches when active.
    """

    task_id = "weekend_event"
    display_name = "周末活动领奖与自动任务(轮换通用)"
    hub_key = "assembly"

    def _checkpoint_can_skip(self, record):
        # An event's current reward absence or completed settlement does not
        # prove every later time-gated reward has opened. Off-weekend absence
        # is definitive for the game day, otherwise preserve real rechecks.
        return "一至三星今日次数已满" in record.get("summary", "") or "非周末时段，集会所无周末活动" in record.get("summary", "")

    KNOWN_EVENTS = ("同屏竞速", "多人竞速", "忍界乱斗", "光影忍法帖", "忍者委托", "讨伐鬼族", "逆袭悬赏", "藏宝图", "深渊军团")
    # 排位确认文案（裸「排位模式」按钮标签不算，确认类文案才中止）
    RANKED_CONFIRM_KEYWORDS = ("排位赛", "排位匹配", "进入排位", "确认排位", "排位确认",
                               "是否参加排位", "排位模式确认", "开始排位")

    def _ranked_confirm_keyword(self, img) -> str:
        txt = self.nav.vision.read_text_concat(img, roi=(60, 60, 1265, 718))
        return next((k for k in self.RANKED_CONFIRM_KEYWORDS if k in txt), "")

    def _verify_event_frame(self, label: str, img) -> bool:
        """Require the specific event, not unrelated generic activity/task words."""
        page = self.nav.detect_page(img)
        if page in ("assembly", "home", "duel", "shop", "bounty", "mode_3v3"):
            return False
        txt = self.nav.vision.read_text_concat(img, roi=(40, 10, 1265, 718)) or ""
        if label and label != "周末活动":
            return label in txt
        return any(ev in txt for ev in self.KNOWN_EVENTS)

    def _verify_event_page(self, label: str) -> bool:
        return self._verify_event_frame(label, self.nav.capture(check_drift=False))

    squad_key = "weekend_slot"

    def is_enabled(self) -> bool:
        return bool(self.cfg.get("assembly", {}).get("weekend_events", {}).get("enabled", True))

    def _claim_visible_free_rewards(self, label: str = "") -> Tuple[int, int]:
        """返回 (已核验领取数, 未核验点击数)：点击后同位置领取按钮消失
        或出现已领取文案才计数；按钮原样还在不计数、不反复点。"""
        claimed = 0
        unverified = 0
        for _ in range(6):
            if label and not self._verify_event_page(label):
                logger.warning("[周末活动] 领取前页面复核不符（已离开活动页），停止领取扫描")
                return claimed, unverified + 1
            cur = self.nav.capture(check_drift=False)
            if label and not self._verify_event_frame(label, cur):
                return claimed, unverified + 1
            boxes = self.nav.vision.find_all_text(
                cur, ["一键领取", "领取奖励", "全部领取", "领取", "开箱"], roi=(60, 80, 1240, 700)
            )
            hit = False
            for b in boxes:
                if (b.text or "").replace(" ", "").strip() not in ("一键领取", "领取奖励", "全部领取", "领取", "开箱"):
                    continue
                if any(bad in b.text for bad in ("已领取", "己领取", "已领", "不可领取", "未领取",
                                                 "已开启", "未开启", "购买", "充值", "勾玉", "龙玉",
                                                 "前往", "解锁", "付费", "排位", "匹配", "挑战")):
                    continue
                roi = (max(0, b.x1 - 45), max(0, b.y1 - 20), min(1280, b.x2 + 45), min(720, b.y2 + 20))
                if self.nav.vision.has_paid_currency(cur, roi, is_price_strip=False):
                    continue
                if not self.nav.vision.is_safe_non_jade_roi(cur, roi, strict_no_jade=self.nav.strict_no_jade):
                    continue
                self.nav.tap(b.cx, b.cy, wait=1.1, check_drift=False)
                raw = self.nav.capture(handle_interrupts=False, check_drift=False)
                modal = self.nav.vision.read_text_concat(raw, roi=(250, 120, 1030, 620)) or ""
                if GameNavigator.looks_like_payment_request_text(modal) or any(k in modal for k in ("饭团不足", "体力不足", "是否消耗")):
                    self.nav.tap_text(["取消", "关闭", "放弃"], roi=(160,420,900,718), img=raw, wait=.8, check_drift=False)
                    return claimed, unverified + 1
                self.nav.dismiss_reward_popups(3)
                after = self.nav.capture(check_drift=False)
                if label and not self._verify_event_frame(label, after):
                    return claimed, unverified + 1
                still = [x for x in self.nav.vision.find_all_text(
                    after, ["一键领取", "领取奖励", "全部领取", "领取", "开箱", "开启"], roi=(60, 80, 1240, 700))
                    if abs(x.cx - b.cx) <= 60 and abs(x.cy - b.cy) <= 40
                    and not any(k in x.text for k in ("已领取", "己领取", "已领", "已开启", "已完成", "不可领取", "未领取"))]
                local_roi = (max(0, b.x1 - 55), max(0, b.y1 - 28), min(1280, b.x2 + 55), min(720, b.y2 + 28))
                local_txt = self.nav.vision.read_text_concat(after, roi=local_roi)
                if getattr(self.nav.vision, "last_ocr_failed", False) or (still and not any(k in local_txt for k in ("已领取", "己领取", "已开启", "领取成功"))):
                    logger.warning("[周末活动] 点击领取后按钮仍在原位，未核验到账，停止重复点击")
                    unverified += 1
                    return claimed, unverified
                claimed += 1
                hit = True
                break
            if not hit:
                break
        return claimed, unverified

    def _find_event_card(self):
        # Dynamically scan Assembly carousel BOTH left and right (hub reuse may start scrolled right!)
        matched_name = ""
        card_box = None
        is_settled = False
        has_dot = False
        img = self.nav.capture()
        def _scan_card(frame_img):
            cb = self.nav.vision.find_text(frame_img, list(self.KNOWN_EVENTS), roi=(140, 100, 1278, 695))
            if cb is None:
                cb = next((b for b in self.nav.vision.ocr(frame_img, roi=(140, 100, 1278, 274))
                           if ghost_hunt.title(b.text)), None)
            if cb is None:
                return None, "", False, False
            mn = ghost_hunt.NAME if ghost_hunt.title(cb.text) else next(
                (ev for ev in self.KNOWN_EVENTS if ev in cb.text), cb.text
            )
            c_roi = (max(140, cb.cx - 160), 100, min(1278, cb.cx + 160), 695)
            ct = self.nav.vision.read_text_concat(frame_img, roi=c_roi)
            settled = "已结算" in ct or "已结束" in ct
            dot = self.nav.vision.has_red_dot_badge(frame_img, (max(140, cb.cx + 40), 100, min(1278, cb.cx + 165), 185), threshold=0.58)
            return cb, mn, settled, dot

        for swipe_try in range(3):
            card_box, matched_name, is_settled, has_dot = _scan_card(img)
            if card_box is not None:
                break
            if swipe_try < 2:
                prev_im = img
                self.nav.swipe(1100, 360, 200, 360, ms=450, wait=0.95)
                img = self.nav.capture()
                if self.nav.vision.screen_diff(prev_im, img, roi=(150, 100, 1265, 660)) < 1.5:
                    break
        if card_box is None:
            # Swipe back right to page 1 in case prior Assembly task left carousel scrolled to the right end!
            for _back in range(2):
                prev_im = img
                self.nav.swipe(200, 360, 1100, 360, ms=450, wait=0.95)
                img = self.nav.capture()
                card_box, matched_name, is_settled, has_dot = _scan_card(img)
                if card_box is not None or self.nav.vision.screen_diff(prev_im, img, roi=(150, 100, 1265, 660)) < 1.5:
                    break

        return card_box, matched_name, is_settled, has_dot

    def run(self) -> TaskResult:
        w_cfg = self.cfg.get("assembly", {}).get("weekend_events", {})
        if not self.nav.enter_or_reuse_hub("assembly", wait=1.5, expected_pages={"assembly"}):
            return TaskResult(self.display_name, "error", "无法进入集会所")
        card_box, matched_name, is_settled, has_dot = self._find_event_card()
        if card_box is None:
            self.nav.exit_to_hub_or_home("assembly", self.stay_in_hub)
            if getattr(self.nav.vision, "last_ocr_failed", False) is True:
                return TaskResult(self.display_name, "partial", "周末活动入口识别失败")
            return TaskResult(self.display_name, "skipped", "未找到本期周末活动卡，本轮跳过")

        label = matched_name or "周末活动"
        wk_detail = self.cfg.get("parrot", {}).get("weekend_detail", {})
        detail_flag_map = {
            ghost_hunt.NAME: "taofa_guizu_enabled",
            "忍界乱斗": "luandou_enabled",
            "同屏竞速": "tongping_enabled",
            "多人竞速": "duoren_enabled",
            "光影忍法帖": "guangying_enabled",
            "忍者委托": "weituo_enabled",
        }
        flag_key = detail_flag_map.get(label)
        if flag_key and not wk_detail.get(flag_key, True):
            self.nav.exit_to_hub_or_home("assembly", self.stay_in_hub)
            return TaskResult(self.display_name, "skipped", f"本期{label}未勾选")
        slot = event_slot(self.cfg, label, "weekend_slot")
        auto_play = bool(w_cfg.get("auto_play_matches", True if label == ghost_hunt.NAME else False))
        if slot and not is_settled and auto_play:
            if blocked := self.prepare_squad(slot, label):
                return blocked
            if not self.nav.enter_or_reuse_hub("assembly", wait=1.5, expected_pages={"assembly"}):
                return TaskResult(self.display_name, "partial", "切队后未能回到集会所")
            card_box, current, is_settled, has_dot = self._find_event_card()
            if card_box is None or current != label:
                return TaskResult(self.display_name, "partial", f"切队后未核验原活动「{label}」")
        tap_x = min(1220, max(200, card_box.cx))
        tap_y = min(500, max(320, card_box.cy + 160)) if card_box.cy < 300 else min(500, max(280, card_box.cy))
        logger.info("[周末活动] 动态定位到活动卡片「%s」(%d, %d, 红点=%s, 已结算=%s)，进入检查领奖...", label, tap_x, tap_y, has_dot, is_settled)
        if label == ghost_hunt.NAME:
            self.nav.clear_expected_pages()
            self.nav.tap(tap_x, tap_y, wait=2.2, check_drift=False)
            result = ghost_hunt.GhostHunt(self).run(is_settled)
            self.nav.exit_to_hub_or_home("assembly", self.stay_in_hub)
            return result
        entered = False
        for _attempt in range(2):
            self.nav.tap(tap_x, tap_y, wait=2.2)
            self.nav.dismiss_reward_popups(3)
            if self._verify_event_page(label):
                entered = True
                break
            logger.warning("[周末活动] 点卡后未核验进入活动页，%s",
                           "重试一次" if _attempt == 0 else "中止不盲扫领取")
        if not entered:
            self.nav.exit_to_hub_or_home("assembly", self.stay_in_hub)
            return TaskResult(self.display_name, "partial",
                              f"{label}点卡后未核验进入活动页，未做领取，下次重试")

        # Rotating weekend event screens vary widely and may classify as other pages;
        # clear expected_pages and rely on explicit _verify_event_page(label) guards!
        self.nav.clear_expected_pages()

        details: List[str] = []
        claimed, claim_unverified = self._claim_visible_free_rewards(label)

        # Check common sub-buttons like 任务 / 奖励 / 排行奖励 inside weekend event screens
        cur = self.nav.capture(check_drift=False)
        for sub_kw in ("任务", "奖励", "宝箱", "排行"):
            if not self._verify_event_page(label):
                break
            sub_box = self.nav.vision.find_text(cur, sub_kw, roi=(60, 20, 1265, 220))
            if sub_box and not any(bad in sub_box.text for bad in ("已领", "已领取", "购买", "充值", "勾玉", "龙玉")):
                sub_roi = (max(0, sub_box.x1 - 30), max(0, sub_box.y1 - 25), min(1280, sub_box.x2 + 45), min(720, sub_box.y2 + 25))
                if self.nav.vision.has_paid_currency(cur, sub_roi, is_price_strip=False):
                    continue
                if self.nav.vision.has_red_dot(cur, sub_roi, min_pixels=18):
                    self.nav.tap(sub_box.cx, sub_box.cy, wait=1.2, check_drift=False)
                    sub_img = self.nav.capture(check_drift=False)
                    sub_pg = self.nav.detect_page(sub_img)
                    sub_txt = self.nav.vision.read_text_concat(sub_img, roi=(140, 40, 1140, 660))
                    sub_ok = not GameNavigator.looks_like_payment_request_text(sub_txt) and (
                        self._verify_event_frame(label, sub_img) or (
                            sub_pg in ("unknown", "reward_modal")
                            and any(k in sub_txt for k in (sub_kw, "任务", "奖励", "宝箱", "排行", "领取"))
                        )
                    )
                    if not sub_ok:
                        logger.warning("[周末活动] 点「%s」子页后页面复核不符(page=%s)，尝试关闭子弹窗后跳过", sub_kw, sub_pg)
                        claim_unverified += 1
                        fx = self.nav._find_close_x(sub_img) if hasattr(self.nav, "_find_close_x") else None
                        if fx is not None:
                            self.nav.tap(fx[0], fx[1], wait=0.8, check_drift=False)
                        cur = self.nav.capture(check_drift=False)
                        continue
                    more, unv = self._claim_visible_free_rewards(label)
                    claimed += more
                    claim_unverified += unv
                    # Close modal/sub-page cleanly (check modal X BEFORE event back-arrow (60,52); NEVER blind double-tap!)
                    sub_after = self.nav.capture(check_drift=False)
                    if self.nav.detect_page(sub_after) not in ("assembly", "home"):
                        close_btn = self.nav.vision.find_text(sub_after, ["关闭", "返回"], roi=(1020, 40, 1265, 190))
                        fx = self.nav._find_close_x(sub_after) if hasattr(self.nav, "_find_close_x") else None
                        if close_btn:
                            self.nav.tap(close_btn.cx, close_btn.cy, wait=0.9, check_drift=False)
                        elif fx is not None:
                            self.nav.tap(fx[0], fx[1], wait=0.9, check_drift=False)
                        else:
                            self.nav.tap(60, 52, wait=0.9, check_drift=False)
                    cur = self.nav.capture(check_drift=False)
                    if self.nav.detect_page(cur) in ("assembly", "home"):
                        break

        if claimed > 0:
            details.append(f"{label}领取奖励 {claimed} 项（已核验）")
        elif is_settled:
            details.append(f"{label}(已结算)无可领奖励（已检查）")
        else:
            details.append(f"{label}暂无可核验领取项")

        # Optional auto-play matches when event is LIVE (NOT settled) and auto_play_matches=True
        played = 0
        if not is_settled and not claim_unverified and w_cfg.get("auto_play_matches", False):
            max_m = max(1, min(10, int(w_cfg.get("max_matches", 4))))
            combat_mode = str(w_cfg.get("combat_mode", "auto"))
            for m_idx in range(max_m):
                if not self._verify_event_page(label):
                    details.append(f"{label}开局前页面复核不符，已停止自动打局")
                    claim_unverified += 1
                    break
                cur = self.nav.capture(check_drift=False)
                if not self._verify_event_frame(label, cur):
                    claim_unverified += 1
                    break
                ranked_kw = self._ranked_confirm_keyword(cur)
                if ranked_kw:
                    logger.warning("[周末活动] 检测到排位确认文案「%s」，中止自动打局（绝不打排位）", ranked_kw)
                    details.append(f"检测到排位确认文案「{ranked_kw}」，已中止自动打局")
                    claim_unverified += 1
                    break
                start_box = self.nav.vision.find_text(cur, ["开始匹配", "单人匹配", "开始挑战", "开始游戏", "立即挑战"], roi=(300, 480, 1255, 715))
                if not start_box:
                    break
                if "排位" in start_box.text:
                    logger.warning("[周末活动] 开始按钮含排位文案「%s」，拒绝点击", start_box.text)
                    claim_unverified += 1
                    break
                s_roi = (max(0, start_box.x1 - 50), max(0, start_box.y1 - 20), min(1280, start_box.x2 + 50), min(720, start_box.y2 + 20))
                if self.nav.vision.has_paid_currency(cur, s_roi, is_price_strip=False) or not self.nav.vision.is_safe_non_jade_roi(cur, s_roi, strict_no_jade=True):
                    claim_unverified += 1
                    break
                near_txt = self.nav.vision.read_text_concat(
                    cur, roi=(max(0, start_box.x1 - 160), max(0, start_box.y1 - 60),
                              min(1280, start_box.x2 + 160), min(720, start_box.y2 + 60)))
                if "排位" in near_txt:
                    logger.warning("[周末活动] 开始按钮邻域含排位文案，拒绝点击")
                    claim_unverified += 1
                    break
                logger.info("[周末活动] 启动「%s」第 %d/%d 局...", label, m_idx + 1, max_m)
                self.nav.tap(start_box.cx, start_box.cy, wait=3.5, check_drift=False)
                # 点开始后、进战斗前再查排位确认弹窗：有则取消，绝不确认。
                post = self.nav.capture(handle_interrupts=False, check_drift=False)
                modal = self.nav.vision.read_text_concat(post, roi=(250, 120, 1030, 620)) or ""
                if GameNavigator.looks_like_payment_request_text(modal) or any(k in modal for k in ("饭团不足", "体力不足", "是否消耗")):
                    self.nav.tap_text(["取消", "关闭", "放弃"], roi=(160,420,900,718), img=post, wait=.8, check_drift=False)
                    details.append("开始后出现付费/不足确认，安全取消")
                    claim_unverified += 1
                    break
                ranked_kw = self._ranked_confirm_keyword(post)
                if ranked_kw:
                    logger.warning("[周末活动] 开始后出现排位确认文案「%s」，取消中止", ranked_kw)
                    self.nav.tap_text(["取消", "关闭", "返回"], roi=(200, 380, 1100, 718),
                                      wait=1.0, img=post, check_drift=False)
                    details.append(f"开始后检测到排位确认文案「{ranked_kw}」，已取消")
                    claim_unverified += 1
                    break
                settled = self.combat.run_until_settled(mode=combat_mode, max_seconds=180, label=f"{label}第{m_idx + 1}局")
                if not settled:
                    details.append(f"{label}第{m_idx + 1}局未正常结算（未核验）")
                    claim_unverified += 1
                    break
                played += 1
            if played:
                claimed_after, unv_after = self._claim_visible_free_rewards(label)
                claim_unverified += unv_after
                details.append(f"自动完成{played}局（已结算）" + (f"并领奖{claimed_after}项（已核验）" if claimed_after else ""))

        self.nav.exit_to_hub_or_home("assembly", self.stay_in_hub)
        # 进了活动页却无任何已核验领取/结算证据、且非已结算无奖：不恒报 ok。
        # Playing one configured match is progress, not proof of event-wide
        # completion. Active events can unlock new rewards later the same day.
        verified_any = claimed > 0 or played > 0 or is_settled
        status = "ok" if (is_settled and not claim_unverified) else ("skipped" if verified_any and not claim_unverified else "partial")
        if claim_unverified:
            details.append(f"{claim_unverified} 次操作未核验到账/结算")
        if not verified_any:
            details.append("未核验到领取或完成证据，下次重试")
        return TaskResult(self.display_name, status, "；".join(details) or f"{label}已检查完毕", details=details)
