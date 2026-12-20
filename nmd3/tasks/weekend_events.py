"""Rotating Weekend Events task (集会所 page 2 right slot: 同屏竞速 / 多人竞速 / 忍界乱斗 / 光影忍法帖 / 忍者委托 / 讨伐鬼族)."""

from __future__ import annotations

import logging
from typing import List

from nmd3.tasks.base import BaseTask, TaskResult

logger = logging.getLogger("nmd3.tasks.weekend")


class WeekendEventTask(BaseTask):
    """Automatically detects whichever rotating Weekend Event is currently featured in 集会所 (page 2 right slot),
    claims all completed/settlement rewards (strictly non-jade!), and optionally runs auto-combat matches when active.
    """

    task_id = "weekend_event"
    display_name = "周末活动领奖与自动任务(轮换通用)"
    hub_key = "assembly"

    KNOWN_EVENTS = ("同屏竞速", "多人竞速", "忍界乱斗", "光影忍法帖", "忍者委托", "讨伐鬼族", "逆袭悬赏", "藏宝图", "深渊军团")

    def required_squad_slot(self) -> int:
        sq = self.cfg.get("squad", {})
        return int(sq.get("weekend_slot", 0)) if bool(sq.get("enabled", False)) else 0

    def is_enabled(self) -> bool:
        return bool(self.cfg.get("assembly", {}).get("weekend_events", {}).get("enabled", True))

    def _claim_visible_free_rewards(self) -> int:
        claimed = 0
        for _ in range(6):
            cur = self.nav.capture()
            boxes = self.nav.vision.find_all_text(
                cur, ["一键领取", "领取奖励", "全部领取", "领取", "开箱", "开启"], roi=(60, 80, 1240, 700)
            )
            hit = False
            for b in boxes:
                if any(bad in b.text for bad in ("已领取", "己领取", "已领", "不可领取", "未领取",
                                                 "已开启", "未开启", "购买", "充值", "勾玉", "龙玉",
                                                 "前往", "解锁", "付费")):
                    continue
                roi = (max(0, b.x1 - 45), max(0, b.y1 - 20), min(1280, b.x2 + 45), min(720, b.y2 + 20))
                if self.nav.vision.has_paid_currency(cur, roi, is_price_strip=False):
                    continue
                if not self.nav.vision.is_safe_non_jade_roi(cur, roi, strict_no_jade=self.nav.strict_no_jade):
                    continue
                self.nav.tap(b.cx, b.cy, wait=1.1)
                self.nav.dismiss_reward_popups(3)
                claimed += 1
                hit = True
                break
            if not hit:
                break
        return claimed

    def run(self) -> TaskResult:
        w_cfg = self.cfg.get("assembly", {}).get("weekend_events", {})
        self.nav.switch_squad_preset(int(self.cfg.get("squad", {}).get("weekend_slot", 0)))

        if not self.nav.enter_or_reuse_hub("assembly", wait=1.5, expected_pages={"assembly"}):
            return TaskResult(self.display_name, "error", "无法进入集会所")

        # Swipe to Assembly page 2 (far right card x=975..1265 hosts the rotating Weekend Event!) if not already there
        img = self.nav.capture()
        if not self.nav.vision.has_text(img, ["忍村试炼", "创意工坊", "已结算", "已结束"] + list(self.KNOWN_EVENTS), roi=(400, 100, 1278, 695)):
            self.nav.swipe(1100, 360, 200, 360, ms=450, wait=0.95)
            img = self.nav.capture()
        right_card_roi = (965, 100, 1278, 695)
        card_txt = self.nav.vision.read_text_concat(img, roi=right_card_roi)
        has_dot = self.nav.vision.has_red_dot_badge(img, (1210, 100, 1278, 175), threshold=0.58)
        matched_name = next((ev for ev in self.KNOWN_EVENTS if ev in card_txt), "")
        is_settled = "已结算" in card_txt or "已结束" in card_txt

        if not matched_name and not has_dot and not is_settled:
            self.nav.exit_to_hub_or_home("assembly", self.stay_in_hub)
            return TaskResult(self.display_name, "ok", "当前集会所未检测到开放/待领奖的周末活动，跳过")

        label = matched_name or "周末活动"
        logger.info("[周末活动] 发现右侧活动卡片「%s」(红点=%s, 已结算=%s)，进入检查领奖...", label, has_dot, is_settled)
        self.nav.tap(1120, 400, wait=2.2)
        self.nav.dismiss_reward_popups(3)

        details: List[str] = []
        claimed = self._claim_visible_free_rewards()

        # Check common sub-buttons like 任务 / 奖励 / 排行奖励 inside weekend event screens
        cur = self.nav.capture()
        for sub_kw in ("任务", "奖励", "宝箱", "排行"):
            sub_box = self.nav.vision.find_text(cur, sub_kw, roi=(60, 20, 1265, 220))
            if sub_box and not any(bad in sub_box.text for bad in ("已领", "已领取", "购买", "充值", "勾玉", "龙玉")):
                sub_roi = (max(0, sub_box.x1 - 30), max(0, sub_box.y1 - 25), min(1280, sub_box.x2 + 45), min(720, sub_box.y2 + 25))
                if self.nav.vision.has_paid_currency(cur, sub_roi, is_price_strip=False):
                    continue
                if self.nav.vision.has_red_dot(cur, sub_roi, min_pixels=18):
                    self.nav.tap(sub_box.cx, sub_box.cy, wait=1.2)
                    claimed += self._claim_visible_free_rewards()
                    self.nav.tap(60, 52, wait=0.9)
                    cur = self.nav.capture()

        if claimed > 0:
            details.append(f"{label}领取奖励 {claimed} 项")
        elif is_settled:
            details.append(f"{label}(已结算)已检查领奖")

        # Optional auto-play matches when event is LIVE (NOT settled) and auto_play_matches=True
        played = 0
        if not is_settled and w_cfg.get("auto_play_matches", False):
            max_m = max(1, min(10, int(w_cfg.get("max_matches", 4))))
            combat_mode = str(w_cfg.get("combat_mode", "auto"))
            for m_idx in range(max_m):
                cur = self.nav.capture()
                start_box = self.nav.vision.find_text(cur, ["开始匹配", "单人匹配", "开始挑战", "开始游戏", "立即挑战"], roi=(300, 480, 1255, 715))
                if not start_box:
                    break
                s_roi = (max(0, start_box.x1 - 50), max(0, start_box.y1 - 20), min(1280, start_box.x2 + 50), min(720, start_box.y2 + 20))
                if self.nav.vision.has_paid_currency(cur, s_roi, is_price_strip=False):
                    break
                logger.info("[周末活动] 启动「%s」第 %d/%d 局...", label, m_idx + 1, max_m)
                self.nav.tap(start_box.cx, start_box.cy, wait=3.5)
                self.combat.run_until_settled(mode=combat_mode, max_seconds=180, label=f"{label}第{m_idx + 1}局")
                played += 1
            if played:
                claimed_after = self._claim_visible_free_rewards()
                details.append(f"自动完成{played}局" + (f"并领奖{claimed_after}项" if claimed_after else ""))

        self.nav.exit_to_hub_or_home("assembly", self.stay_in_hub)
        return TaskResult(self.display_name, "ok", "；".join(details) or f"{label}已检查完毕", details=details)
