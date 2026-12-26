"""Parrot-parity gap tasks: 决胜狭路 / 雪落每日任务 / 深渊卡牌时机
/ 武道大会 / 家族联赛巡检.

2026-12-21 实机盘点记录：
集会所仅 雪落忍界/四象探秘/悬赏令/创意工坊/忍村试炼/多人竞速(已结算)；
活动页仅 每日签到/忍生纪念册；顶部限时活动左栏 雪寂寒芒现/雪临特惠/修罗之剑/
猫太酬宾礼/雪原狼影/雪原剑客行；决斗场 竞技场/3v3/赛事/天元赛/武道大会/单人训练。
故 决胜狭路当前无入口（活动未开放），防御式巡检；
武道大会入口存在但仅冠军展示页（无报名/战斗按钮）；家族大厅无家族联赛入口；
雪落忍界入口与单人/多人页已实机确认。

对照鹦鹉脚本（动物 V6.1.314）功能清单补齐本项目原先缺失/较弱的活动项。
这些活动的入口位置随版本轮换，未经实机核验固定坐标，因此统一走
「按文字找入口 → 进页关键词验证 → 只扫免费领取 → 未知页回主界面」的安全路径，
绝不盲点坐标、绝不花勾玉/龙玉、绝不进排位、绝不碰 SS+ 悬赏。

配置（由主控在 config 中补 ``parity.*``，本模块对缺失配置一律默认关闭）::

    parity:
      juesheng_xialu:    {enabled: false, auto_combat: false, max_matches: 1, max_run_seconds: 180}
      snow_realm_daily:  {enabled: false, auto_combat: false, modes: [single, multi],
                          max_matches_per_mode: 1, max_run_seconds: 240, max_total_minutes: 15}
      abyss_card_timing: {enabled: false, timing: boss, delay_seconds: 0}

``auto_combat`` 默认关：关闭时只进页巡检并领取已完成的免费奖励；
开启后才点击开始按钮，并用 ``combat.run_until_settled`` 在有上限的
时长/局数内自动战斗（不接力、不付费）。
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from nmd3.tasks.base import BaseTask, TaskResult, read_zones_safe

logger = logging.getLogger("nmd3.tasks.parrot_parity")

# 任何按钮文字/邻域出现这些词，一律不点（付费、排位、SS+、补签等）。
FORBIDDEN_WORDS = (
    "勾玉", "龙玉", "充值", "购买", "解锁", "付费", "补签", "首充",
    "排位", "SS+", "¥", "￥", "立即充值", "确认购买", "是否消耗",
)
# 已领/不可领等状态词：不是可点按钮。
DONE_WORDS = ("已领取", "己领取", "已领", "不可领取", "未领取", "已完成", "已签到", "已开启", "未开启", "前往")
CLAIM_WORDS = ("一键领取", "免费领取", "点击领取", "全部领取", "领取奖励", "可领取", "领取")
START_WORDS = ("开始挑战", "单人挑战", "开始匹配", "立即挑战", "开始游戏", "进入挑战")
# 进页验证时扫的紧裁剪区域（顶/中/底），避免全屏 OCR。
VERIFY_ROIS = ((40, 10, 1245, 220), (200, 220, 1080, 560), (40, 560, 1245, 718))


def _as_dict(value: Any) -> Dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, bool):  # 兼容 parity.xxx: true 的扁平写法
        return {"enabled": value}
    return {}


class SafeEventTask(BaseTask):
    """通用安全事件任务基类。

    子类只需声明入口关键词、进页验证关键词和要逛的入口大厅
    （``hubs``：activity=主界面「活动」、assembly=集会所、top_limited=顶部限时活动）。
    """

    parity_key: str = ""
    entry_keywords: Tuple[str, ...] = ()
    verify_keywords: Tuple[str, ...] = ()
    hubs: Tuple[str, ...] = ("activity", "assembly")
    # True 表示本任务的入口/页面尚未实机核验，结果里必须如实标注。
    unverified: bool = True
    # 实际进入的 hub（兜底 hub 与 hub_key 不同时收尾按实际 hub 处理，见 _finish）。
    _entered_hub: str = ""
    _page_drifted: bool = False

    # ---------- 配置 ----------
    def parity_cfg(self) -> Dict[str, Any]:
        parity = self.cfg.get("parity", {}) if isinstance(self.cfg, dict) else {}
        return _as_dict(parity.get(self.parity_key)) if isinstance(parity, dict) else {}

    def is_enabled(self) -> bool:
        return bool(self.parity_cfg().get("enabled", False))

    def _cfg_bool(self, key: str, default: bool = False) -> bool:
        val = self.parity_cfg().get(key, default)
        if isinstance(val, str):
            return val.strip().lower() in ("true", "yes", "on", "1")
        return bool(val)

    def _cfg_int(self, key: str, default: int, lo: int, hi: int) -> int:
        try:
            return max(lo, min(hi, int(self.parity_cfg().get(key, default))))
        except (TypeError, ValueError):
            return default

    @property
    def auto_combat(self) -> bool:
        return self._cfg_bool("auto_combat", False)

    def _claim_allowed(self) -> Tuple[bool, str]:
        """领取细项开关钩子：子类（如武道大会）覆写接线 GUI 细项。"""
        return True, ""

    # ---------- 付费/排位/SS+ 护栏 ----------
    extra_forbidden: Tuple[str, ...] = ()

    @classmethod
    def _text_forbidden(cls, text: str) -> bool:
        return any(w in (text or "") for w in FORBIDDEN_WORDS + tuple(cls.extra_forbidden))

    def _button_is_safe(self, img, box) -> bool:
        """按钮本体文字 + 邻域图标双重检查：含勾玉/龙玉/¥/排位/SS+ 一律拒绝。"""
        if self._text_forbidden(box.text) or any(w in box.text for w in DONE_WORDS):
            return False
        roi = (max(0, box.x1 - 60), max(0, box.y1 - 25),
               min(1280, box.x2 + 60), min(720, box.y2 + 25))
        vision = self.nav.vision
        if vision.has_paid_currency(img, roi, is_price_strip=False):
            return False
        return bool(vision.is_safe_non_jade_roi(img, roi, strict_no_jade=True))

    # ---------- 找入口 / 进页验证 ----------
    def _open_hub(self, hub: str) -> bool:
        if hub == "assembly":
            return bool(self.nav.enter_or_reuse_hub(
                "assembly", wait=1.5, expected_pages={"assembly", "snow_realm", "workshop", "bounty"}))
        if hub == "activity":
            return bool(self.nav.goto_home_entry("activity", wait=1.5, expected_pages={"activity"}))
        if hub == "duel":
            return bool(self.nav.enter_or_reuse_hub(
                "duel", wait=1.5, expected_pages={"duel", "mode_3v3"}))
        if hub == "clan":
            return bool(self.nav.goto_home_entry(
                "clan", wait=2.0, expected_pages={"clan", "clan_prep"}))
        if hub == "top_limited":
            if not self.nav.return_home():
                return False
            self.nav.tap(505, 52, wait=1.3, check_drift=False)  # 顶部限时活动横幅（同 LimitedEventTask）
            img = self.nav.capture(check_drift=False)
            # 收紧打开判定：非主界面不等于限时活动页（可能误入任意页），
            # 须分类为 limited_event/maotai，或强文案组合（活动时间+剩余/限时/特惠）。
            page = self.nav.detect_page(img)
            if page in ("limited_event", "maotai"):
                self.nav.set_expected_pages({"limited_event", "maotai"})
                return True
            txt = self._page_text(img)
            if page != "home" and "活动时间" in txt and any(
                    k in txt for k in ("剩余", "限时", "特惠")):
                self.nav.set_expected_pages({"limited_event", "maotai"})
                return True
            logger.warning("[%s] 顶部限时活动横幅点击后未核验进入限时活动页(page=%s)",
                           self.display_name, page)
            return False
        logger.warning("[%s] 未知入口大厅 %s，跳过", self.display_name, hub)
        return False

    def _find_entry_box(self, img):
        for kw in self.entry_keywords:
            box = self.nav.vision.find_text(img, kw, roi=(30, 60, 1265, 700))
            if box is not None and not self._text_forbidden(box.text):
                return box
        return None

    def _search_entry_in_hub(self, hub: str):
        """在当前大厅内按文字找入口；集会所翻页、活动页签上下滑各试一轮。"""
        img = self.nav.capture()
        box = self._find_entry_box(img)
        if box is not None:
            return box
        if hub in ("assembly", "duel"):
            for x1, x2 in ((1100, 250), (250, 1100)):  # 去第2页再回来
                self.nav.swipe(x1, 360, x2, 360, ms=420, wait=0.9)
                box = self._find_entry_box(self.nav.capture())
                if box is not None:
                    return box
        elif hub == "clan":
            # 家族大厅中段 -> 右厅（备战副本箭头）再找一次
            self.nav.tap(1168, 368, wait=1.8, check_drift=False)
            box = self._find_entry_box(self.nav.capture())
            if box is not None:
                return box
        elif hub in ("activity", "top_limited"):
            for y1, y2 in ((560, 200), (200, 560)):  # 左侧页签列上下滑
                self.nav.swipe(130, y1, 130, y2, ms=600, wait=0.8)
                box = self._find_entry_box(self.nav.capture())
                if box is not None:
                    return box
        return None

    def _capture_raw(self):
        """Capture without handle_global_popups swallowing paid/shortage popups (mock-safe)."""
        try:
            return self.nav.capture(handle_interrupts=False, check_drift=False)
        except TypeError:
            return self.nav.capture(check_drift=False)

    def _page_text(self, img=None) -> str:
        img = img if img is not None else self._capture_raw()
        return read_zones_safe(self.nav.vision, img, VERIFY_ROIS)

    def _verify_page(self) -> bool:
        txt = self._page_text()
        return any(k in txt for k in self.verify_keywords)

    def _enter_event(self) -> Tuple[str, List[str]]:
        """返回 (state, details)：entered / absent（各大厅均无入口，活动未开）/
        unverified（点了入口但进页验证失败）/ hub_error（大厅都进不去）。

        某 hub 点入口后验证失败不直接放弃：回主界面继续试剩余 hub，
        全部试完仍失败才报 unverified。"""
        details: List[str] = []
        hub_opened = False
        saw_unverified = False
        self._entered_hub = ""
        self._page_drifted = False
        for hub in self.hubs:
            self.nav.check_control()
            if not self._open_hub(hub):
                details.append(f"{hub}入口未能打开")
                continue
            hub_opened = True
            box = self._search_entry_in_hub(hub)
            if box is None:
                details.append(f"{hub}内未找到「{'/'.join(self.entry_keywords)}」入口")
                continue
            # 点击前用新帧复核入口仍在（防手动切页/弹窗后按旧坐标盲点）。
            fresh_box = self._find_entry_box(self.nav.capture(check_drift=False))
            if fresh_box is None:
                details.append(f"{hub}内入口点击前复核消失，跳过该入口")
                continue
            box = fresh_box
            logger.info("[%s] 在 %s 找到入口「%s」(%d,%d)，进入并验证页面...",
                        self.display_name, hub, box.text, box.cx, box.cy)
            self.nav.clear_expected_pages()  # 活动页不在已知页面表内，靠关键词验证而非漂移守卫
            self.nav.tap(box.cx, box.cy, wait=2.0, check_drift=False)
            self.nav.dismiss_reward_popups(2)
            if self._verify_page():
                self._entered_hub = hub
                return "entered", details
            saw_unverified = True
            logger.warning("[%s] 在 %s 点击入口后未验证到目标页关键词 %s，回主界面继续试剩余入口",
                           self.display_name, hub, self.verify_keywords)
            details.append(f"{hub}入口点击后进页验证失败")
            if not self.nav.return_home(max_steps=10):
                details.append("验证失败后未能回主界面，停止尝试剩余入口")
                break
        if saw_unverified:
            return "unverified", details
        return ("absent" if hub_opened else "hub_error"), details

    # ---------- 免费领取扫描 ----------
    def _claim_free_rewards(self, max_rounds: int = 6) -> Tuple[int, bool, int]:
        """只点通过付费护栏的免费领取按钮。返回 (已核验领取数, 付费弹窗, 未核验点击数)。
        核验标准：点击后同位置领取按钮消失或出现已领取/领取成功文案；
        按钮原样还在=没领到，不计数、不反复点同一按钮。"""
        claimed = 0
        unverified = 0
        paid_popup = False
        for _ in range(max(1, min(10, max_rounds))):
            self.nav.check_control()
            # 抗干扰：每轮领取前复核仍在目标活动页；被手动切页/弹窗打断
            # 后不符即停并标未核验，绝不清漂移守卫后按旧页盲点。
            if not self._verify_page():
                logger.warning("[%s] 领取前页面复核不符（已离开目标活动页），停止领取扫描", self.display_name)
                self._page_drifted = True
                return claimed, paid_popup, unverified + 1
            cur = self._capture_raw()
            txt = self._page_text(cur)
            if any(k in txt for k in ("购买饭团", "饭团不足", "确认购买", "是否消耗", "龙玉充值")):
                logger.warning("[%s] 检测到购买/消耗弹窗，拒绝确认并停止领取扫描", self.display_name)
                self.nav.tap_text(["取消", "关闭", "放弃"], roi=(160, 420, 900, 718),
                                  wait=0.9, img=cur, check_drift=False)
                paid_popup = True
                break
            tapped = False
            for box in self.nav.vision.find_all_text(cur, list(CLAIM_WORDS), roi=(60, 80, 1245, 705)):
                if not self._button_is_safe(cur, box):
                    continue
                logger.info("[%s] 领取免费奖励「%s」(%d,%d)", self.display_name, box.text, box.cx, box.cy)
                self.nav.tap(box.cx, box.cy, wait=1.1, check_drift=False)
                self.nav.dismiss_reward_popups(3)
                after = self._capture_raw()
                local_roi = (max(60, box.cx - 70), max(80, box.cy - 45), min(1245, box.cx + 70), min(705, box.cy + 45))
                still = [b for b in self.nav.vision.find_all_text(after, list(CLAIM_WORDS), roi=local_roi)
                         if not any(w in b.text for w in DONE_WORDS)]
                local_txt = self.nav.vision.read_text_concat(after, roi=local_roi)
                if still and not any(k in local_txt for k in ("已领取", "己领取", "领取成功")):
                    logger.warning("[%s] 点击领取后按钮仍在原位，未核验到账，停止重复点击", self.display_name)
                    unverified += 1
                    return claimed, paid_popup, unverified
                claimed += 1
                tapped = True
                break
            if not tapped:
                break
        return claimed, paid_popup, unverified

    def _claim_with_scroll(self) -> Tuple[int, bool, int]:
        claimed, paid, unverified = self._claim_free_rewards()
        if paid or unverified:
            return claimed, paid, unverified
        if not self._verify_page():
            self._page_drifted = True
            return claimed, paid, unverified + 1
        # 奖励列表可能在下方：下滑一屏再扫，然后滑回顶部。
        self.nav.swipe(750, 560, 750, 260, ms=600, wait=0.8, check_drift=False)
        more, paid, unverified = self._claim_free_rewards()
        if not self._page_drifted:
            self.nav.swipe(750, 260, 750, 560, ms=600, wait=0.8, check_drift=False)
        return claimed + more, paid, unverified

    # ---------- 可选自动战斗（默认关） ----------
    def _try_auto_combat(self, label: str) -> Tuple[int, bool]:
        """auto_combat 开启时才打。返回 (完成局数, 是否全部正常结算)。"""
        if not self.auto_combat:
            return 0, True
        max_matches = self._cfg_int("max_matches", 1, 1, 10)
        max_seconds = self._cfg_int("max_run_seconds", 180, 30, 600)
        played = 0
        all_settled = True
        for idx in range(max_matches):
            self.nav.check_control()
            # 抗干扰：每局开战前复核仍在目标活动页，不符停打标未结算。
            if not self._verify_page():
                logger.warning("[%s] 开战前页面复核不符（已离开目标活动页），停止自动战斗", self.display_name)
                self._page_drifted = True
                all_settled = False
                break
            cur = self.nav.capture(check_drift=False)
            start = None
            for kw in START_WORDS:
                box = self.nav.vision.find_text(cur, kw, roi=(200, 300, 1265, 718))
                if box is not None and self._button_is_safe(cur, box):
                    start = box
                    break
            if start is None:
                logger.info("[%s] 未找到安全的开始按钮（或次数已用完），停止自动战斗", self.display_name)
                if played == 0:
                    all_settled = False  # 开了自动战斗却一局没打：未核验，不报 ok
                break
            logger.info("[%s] 自动战斗第 %d/%d 局：点击「%s」", self.display_name, idx + 1, max_matches, start.text)
            self.nav.tap(start.cx, start.cy, wait=2.5, check_drift=False)
            # 开战前若弹购买/饭团确认，立即取消，绝不确认（raw 截屏避免全局弹窗吞掉）。
            pre_img = self._capture_raw()
            pre_txt = self._page_text(pre_img)
            if any(k in pre_txt for k in ("购买饭团", "饭团不足", "确认购买", "是否消耗", "消耗勾玉", "龙玉")):
                logger.warning("[%s] 开战前出现付费确认弹窗，已取消本局", self.display_name)
                self.nav.tap_text(["取消", "关闭", "放弃"], roi=(160, 420, 900, 718), wait=0.9, img=pre_img, check_drift=False)
                all_settled = False
                break
            self.nav.clear_expected_pages()
            settled = self.combat.run_until_settled(
                mode="auto", max_seconds=max_seconds,
                allow_free_relay=False, allow_paid_relay=False,
                label=f"{label}第{idx + 1}局",
            )
            if not settled:
                all_settled = False
                break
            played += 1  # 只计已正常结算的局数，未结算不虚报完成
            self.nav.dismiss_reward_popups(2)
            if not self._verify_page():
                break  # 结算后已离开活动页，不再盲目续打
        return played, all_settled

    # ---------- 主流程 ----------
    def _finish(self, status: str, details: List[str]) -> TaskResult:
        if self.unverified:
            details.append("入口/页面未经实机核验（按文字定位+关键词验证）")
        self.nav.clear_expected_pages()
        # stay 只在实际进入的 hub 与 hub_key 一致时成立：兜底 hub
        # （如决胜狭路经集会所/活动页进入）离开时回主界面并取消 stay，
        # 避免 base/runner 误以为还留在决斗场衔接。
        stay = bool(self.stay_in_hub and self.hub_key and self._entered_hub == self.hub_key)
        if self.stay_in_hub and not stay:
            self.stay_in_hub = False
        exited = (self.nav.exit_to_hub_or_home(self.hub_key, True)
                  if stay else self.nav.return_home(max_steps=10))
        if not exited and stay:
            self.stay_in_hub = False
            exited = bool(self.nav.return_home(max_steps=10))
        if not exited:
            if status == "ok":
                status = "partial"
            if "收尾未能返回主界面" not in details:
                details.append("收尾未能返回主界面")
        return TaskResult(self.display_name, status, "；".join(details), details=details)

    def run(self) -> TaskResult:
        state, details = self._enter_event()
        if state == "absent":
            # 找不到入口可能是活动未开，也可能是入口词/OCR 未命中；入口未经
            # 实机核验，不能报 ok 写 checkpoint 当天不重试——报未核验。
            return self._finish("partial", details + ["未找到活动入口（活动未开或入口未核验），未核验完成，下次重试"])
        if state == "hub_error":
            return self._finish("error", details + ["入口大厅均未能打开"])
        if state == "unverified":
            return self._finish("partial", details + ["已点击入口但进页验证失败，已恢复回主界面，未做任何领取/战斗"])

        claim_allowed, claim_note = self._claim_allowed()
        if claim_allowed:
            claimed, paid_popup, claim_unverified = self._claim_with_scroll()
        else:
            claimed, paid_popup, claim_unverified = 0, False, 0
            if claim_note:
                details.append(claim_note)
        if claimed:
            details.append(f"领取免费奖励 {claimed} 项（已核验）")
        played, settled = self._try_auto_combat(self.display_name)
        if played:
            details.append(f"自动战斗完成 {played} 局（已结算）")
            more, paid2, unv2 = (self._claim_free_rewards() if self._verify_page() else (0, False, 0))
            if more:
                details.append(f"战后补领 {more} 项（已核验）")
            paid_popup = paid_popup or paid2
            claim_unverified += unv2
        elif not self.auto_combat:
            details.append("自动战斗未开启/已禁用，仅巡检领奖")

        status = "ok"
        if claim_unverified:
            status = "partial"
            details.append(f"{claim_unverified} 次领取/页面复核未核验")
        if self._page_drifted:
            status = "partial"
            details.append("巡检途中页面偏离目标活动页，已停止盲点")
        if paid_popup:
            status = "partial"
            details.append("途中撞到付费弹窗已拒绝，未完成全部巡检")
        if self.auto_combat and not settled:
            # 开了自动战斗却一局未结算（含 played==0 没找到开始按钮）：
            # 与雪落版对齐报 partial，不写 checkpoint。
            status = "partial"
            details.append("自动战斗未正常结算（未开局/超时/付费弹窗已取消）")
        if not claimed and not played and not paid_popup:
            details.append("已进页核验，暂无可领免费奖励")
            if self.unverified:
                # 未实机核验的巡逻无领取/战斗证据：partial 不写 checkpoint。
                status = "partial"
                details.append("入口未经实机核验且无领取证据，未核验完成，下次重试")
        return self._finish(status, details)


class JueshengXialuTask(SafeEventTask):
    """决胜狭路：鹦鹉决斗页签并列模块；入口在决斗场（MR3A 导航思路：
    主页面→决斗场→决胜狭路卡，本项目按文字找入口自写实现，未用其源码/模板）。
    2026-12-21 实机决斗场卡片为竞技场/3V3/赛事/天元赛/武道大会/单人训练，
    当时无决胜狭路卡（时段/版本原因待开放验证），故决斗场优先、其余 hub 兜底。"""

    task_id = "juesheng_xialu"
    display_name = "决胜狭路(活动巡检领奖/可选自动战斗)"
    parity_key = "juesheng_xialu"
    entry_keywords = ("决胜狭路",)
    verify_keywords = ("决胜狭路",)
    hubs = ("duel", "assembly", "activity", "top_limited")
    hub_key = "duel"


class SnowRealmDailyTask(SafeEventTask):
    """雪落忍界及同类肉鸽/联机换皮活动 单人/多人每日任务（2026-12-26 实机全流程核验）。

    通用适配未来换皮活动：
    - 入口优先按名称（雪落忍界）找，若版本换皮自动兜底识别集会所带「后结束」的限时活动卡，
      进页核验「单人模式 + 多人模式」通用布局；
    - 任务弹窗：核验「每日任务 / 成就任务」弹窗后滚动领取全部已完成奖励，并解析剩余每日任务进度；
    - 多人模式：清遗留结算 → 查今日伤害进度（100万~400万）→ 进队/建房 → 战中飞剑/剑反/角色技/大招/武器
      全爆发 + 精英后绳上零下翻防卡墙 + 智能选增益避开「走火入魔」自伤卡 + 0勾玉接力拦截；
    - 单人模式：支持续跑「当前正在对局中」或自动开新局 → 开圣物宝箱并精炼加攻击（绝不覆盖用户橙色圣物）
      / 进圣物/秘籍房清怪 → 通过「右上角≡ → 左上角≡ → 暂时离开」保进度退回主页并领每日任务！
    """

    task_id = "snow_realm_daily"
    display_name = "雪落忍界单人/多人每日任务"
    parity_key = "snow_realm_daily"
    entry_keywords = ("雪落忍界",)
    verify_keywords = (
        "雪落忍界", "单人模式", "多人模式", "日常挑战", "队伍列表", "创建队伍",
        "每日任务", "成就任务", "战斗内用时", "活动剩余",
    )
    hubs = ("assembly",)
    hub_key = "assembly"
    unverified = False

    # 通用多人/单人BOSS日常活动界面坐标（1280x720，后续同类换皮活动可直接复用）
    MULTI_TASK_BTN = (1096, 72)
    MULTI_TASK_CLOSE_BTN = (1191, 110)
    MULTI_ENTRY_BTN = (868, 345)
    MULTI_DAILY_TAB = (86, 260)
    MULTI_REFRESH_BTN = (1038, 282)
    MULTI_CREATE_BTN = (956, 634)
    MULTI_BACK_BTN = (52, 54)
    MULTI_REWARD_SLOTS = ((678, 192), (778, 192), (878, 192), (978, 192), (1078, 192))
    # 常驻集会所卡片名（换皮兜底找「后结束」限时卡时严格排除）
    PERMANENT_ASSEMBLY_CARDS = ("悬赏令", "四象探秘", "创意工坊", "忍村试炼", "多人竞速", "距离悬赏令失效")

    def _find_entry_box(self, img):
        """优先按活动名查找；若未来版本换皮改名，自动兜底识别集会所带「后结束」的限时活动卡。"""
        box = super()._find_entry_box(img)
        if box is not None:
            return box
        # Reskin fallback: locate a seasonal card bearing '天XX小时后结束' / '后结束' (not 悬赏令!)
        end_boxes = self.nav.vision.find_all_text(img, ["后结束"], roi=(180, 520, 1220, 705))
        for eb in end_boxes:
            card_roi = (max(60, eb.cx - 170), 100, min(1265, eb.cx + 170), 690)
            card_txt = self.nav.vision.read_text_concat(img, roi=card_roi)
            if any(perm in card_txt for perm in self.PERMANENT_ASSEMBLY_CARDS):
                continue
            if self._text_forbidden(card_txt):
                continue
            # Return a box centered in the upper card body so tapping enters the seasonal event cleanly
            from nmd3.core.vision import TextBox
            return TextBox(card_txt[:12] or "限时活动", 0.9, eb.cx - 80, 310, eb.cx + 80, 410)
        return None

    def _modes(self) -> List[Tuple[str, str]]:
        p_cfg = self.parity_cfg()
        if "modes" not in p_cfg or p_cfg.get("modes") is None:
            return [("多人", "多人模式"), ("单人", "单人模式")]
        raw = p_cfg.get("modes")
        wanted = [str(m).strip().lower() for m in raw] if isinstance(raw, (list, tuple)) else []
        modes: List[Tuple[str, str]] = []
        # 多人模式优先（已实机核验完整流程，且与后续同类活动通用）
        if any(m in ("multi", "多人", "多人模式") for m in wanted):
            modes.append(("多人", "多人模式"))
        if any(m in ("single", "单人", "单人模式") for m in wanted):
            modes.append(("单人", "单人模式"))
        return modes

    @staticmethod
    def _parse_wan_number(text: str) -> Optional[float]:
        """解析伤害数值（如 '518万' -> 518.0, '100万' -> 100.0, '8500' -> 0.85）。保留空格避免拼接相邻数字！"""
        s = str(text or "")
        m = re.search(r"(?<!\d)(\d{1,6}(?:\.\d+)?)\s*万", s)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                return None
        m2 = re.search(r"(?<!\d)(\d{4,8})(?!\d)", s)
        if m2:
            try:
                return float(m2.group(1)) / 10000.0
            except ValueError:
                return None
        return None

    @classmethod
    def parse_multi_damage_progress(cls, current_txt: str, milestone_txt: str) -> Tuple[Optional[float], Optional[float]]:
        """解析多人模式今日伤害与最高档位目标（单位：万）。不删空格防止把上方 x100/x200 拼到 100万 前面！"""
        cur_val = cls._parse_wan_number(current_txt)
        if cur_val is None and re.search(r"\b0\b", str(current_txt or "")):
            cur_val = 0.0
        raw_vals = [float(x) for x in re.findall(r"(?<!\d)(\d{1,5}(?:\.\d+)?)\s*万", str(milestone_txt or ""))]
        milestones = [v for v in raw_vals if 10.0 <= v <= 10000.0]
        max_target = max(milestones) if milestones else None
        return cur_val, max_target

    def _is_multi_lobby(self, img) -> bool:
        txt = self._page_text(img)
        return sum(1 for k in ("多人模式", "日常挑战", "队伍列表", "创建队伍", "造成伤害") if k in txt) >= 2

    def _is_multi_room(self, img) -> bool:
        txt = self._page_text(img)
        return any(k in txt for k in ("点击邀请好友", "允许队员邀请好友", "队伍至少需要三人", "战斗部署"))

    @staticmethod
    def _parse_daily_task_progress(modal_txt: str) -> List[Tuple[str, int, int]]:
        """解析活动任务弹窗里的每日任务进度（如 '0/3 在单人模式中累计获得3个圣物' -> [('圣物', 0, 3)]）。"""
        s = str(modal_txt or "")
        # 只看「每日任务」到「成就任务」之间（避免把成就任务算进每日进度）
        daily_part = s.split("成就任务")[0] if "成就任务" in s else s
        if "每日任务" in daily_part:
            daily_part = daily_part.split("每日任务", 1)[1]
        out: List[Tuple[str, int, int]] = []
        for m in re.finditer(r"(\d+)\s*/\s*(\d+)", daily_part):
            cur_v, tgt_v = int(m.group(1)), int(m.group(2))
            if tgt_v <= 0 or tgt_v > 50:
                continue
            # Look FORWARD tightly (+24 chars) first so a claimed '圣物' row below doesn't hijack '怪物' row!
            fwd = daily_part[m.end():min(len(daily_part), m.end() + 24)]
            bwd = daily_part[max(0, m.start() - 18):m.start()]
            seg = fwd if any(k in fwd for k in ("怪物", "击杀", "首领", "怪", "圣物", "秘籍", "单人", "多人")) else bwd
            tag = (
                "怪物" if any(k in seg for k in ("击杀", "怪物", "首领", "怪"))
                else ("圣物" if "圣物" in seg else ("秘籍" if "秘籍" in seg else "每日项"))
            )
            out.append((tag, cur_v, tgt_v))
        return out

    def _claim_event_task_modal(self) -> Tuple[int, List[Tuple[str, int, int]]]:
        """进入活动主页右上角「任务」弹窗，核验打开后领取所有已完成奖励并解析每日任务进度，然后安全关闭。
        修复旧版误调用 _verify_page() 导致任务弹窗直接判漂移、一个奖励都领不到的 bug！
        """
        cur = self._capture_raw()
        t_box = self.nav.vision.find_text(cur, "任务", roi=(920, 15, 1255, 160))
        if t_box is None:
            logger.warning("[%s] 未在右上角定位到「任务」按钮，拒绝盲点固定坐标。", self.display_name)
            return 0, []
        self.nav.tap(t_box.cx, t_box.cy, wait=1.3, check_drift=False)
        chk = self._capture_raw()
        chk_txt = self.nav.vision.read_text_concat(chk, roi=(140, 80, 1180, 660))
        if not any(k in chk_txt for k in ("每日任务", "成就任务", "领取", "已领取", "前往", "进度")):
            logger.warning("[%s] 点击「任务」后未核验打开任务弹窗，安全跳过领取。", self.display_name)
            return 0, []

        daily_tasks = self._parse_daily_task_progress(chk_txt)
        claimed = 0

        def _claim_visible_modal_buttons() -> int:
            got = 0
            for _ in range(6):
                m_img = self._capture_raw()
                m_txt = self.nav.vision.read_text_concat(m_img, roi=(140, 80, 1180, 660))
                if not any(k in m_txt for k in ("每日任务", "成就任务", "领取", "已领取")):
                    break
                tapped = False
                for box in self.nav.vision.find_all_text(m_img, list(CLAIM_WORDS), roi=(760, 140, 1120, 650)):
                    if not self._button_is_safe(m_img, box):
                        continue
                    logger.info("[%s] 领取活动任务奖励「%s」(%d,%d)", self.display_name, box.text, box.cx, box.cy)
                    self.nav.tap(box.cx, box.cy, wait=1.0, check_drift=False)
                    self.nav.dismiss_reward_popups(3)
                    after_m = self._capture_raw()
                    l_roi = (max(740, box.cx - 75), max(130, box.cy - 45), min(1140, box.cx + 75), min(660, box.cy + 45))
                    still = [
                        b for b in self.nav.vision.find_all_text(after_m, list(CLAIM_WORDS), roi=l_roi)
                        if not any(w in b.text for w in DONE_WORDS)
                    ]
                    l_txt = self.nav.vision.read_text_concat(after_m, roi=l_roi)
                    if still and not any(k in l_txt for k in ("已领取", "己领取", "领取成功")):
                        logger.warning("[%s] 任务弹窗点击领取后按钮仍在，停止重复点击。", self.display_name)
                        return got
                    got += 1
                    tapped = True
                    break
                if not tapped:
                    break
            return got

        claimed += _claim_visible_modal_buttons()
        # 向下滚动一屏再扫成就/下方任务
        self.nav.swipe(640, 560, 640, 260, ms=550, wait=0.8, check_drift=False)
        claimed += _claim_visible_modal_buttons()
        # 关闭任务弹窗（视觉定位右上角 X，最多点 2 次直至回到雪落主页）
        for _ in range(2):
            pop = self._capture_raw()
            ptxt = self._page_text(pop)
            if "多人模式" in ptxt and "每日任务" not in ptxt:
                break
            x_pos = self.nav._find_close_x(pop) if hasattr(self.nav, "_find_close_x") else None
            tx, ty = x_pos or self.MULTI_TASK_CLOSE_BTN
            self.nav.tap(tx, ty, wait=1.0, check_drift=False)
        return claimed, daily_tasks

    def _exit_multi_room(self) -> None:
        """安全退出多人组队房间回到多人大厅。"""
        for _ in range(3):
            cur = self._capture_raw()
            if self._is_multi_lobby(cur):
                return
            self.nav.tap(*self.MULTI_BACK_BTN, wait=1.0, check_drift=False)
            pop = self._capture_raw()
            if self.nav.vision.find_text(pop, ["确定", "离开", "退出"], roi=(400, 350, 950, 620)):
                self.nav.tap_text(["确定", "离开", "退出"], roi=(400, 350, 950, 620), wait=1.0, img=pop, check_drift=False)

    def _exit_solo_save(self) -> bool:
        """从单人模式安全「暂时离开」（保进度退回雪落主页，绝不点「放弃本局」！）"""
        for _ in range(5):
            cur = self._capture_raw()
            txt = self.nav.vision.read_text_concat(cur)
            if "单人模式" in txt and "多人模式" in txt:
                return True
            if "拒绝" in txt and "同意" in txt:
                self.nav.tap(471, 525, wait=0.8, check_drift=False)
                continue
            if "放弃精炼" in txt:
                self.nav.tap_text(["放弃精炼"], roi=(460, 560, 820, 680), wait=0.9, img=cur, check_drift=False)
                continue
            if "暂时离开" in txt:
                self.nav.tap_text(["暂时离开"], roi=(440, 350, 840, 480), wait=1.8, img=cur, check_drift=False)
                continue
            if "已获得秘籍" in txt and "核心" in txt:
                self.nav.tap(52, 54, wait=1.1, check_drift=False)  # 左上角 ≡ 打开「菜单」
                continue
            if "战斗内用时" in txt:
                self.nav.tap(1222, 56, wait=1.1, check_drift=False)  # 右上角 ≡ 打开圣物栏
                continue
            if any(k in txt for k in ("挑战结束", "点击此处返回", "返回主页", "回到主页")):
                if not self.nav.tap_text(["点击此处返回", "返回", "确定"], roi=(300, 540, 980, 718), wait=1.5, img=cur, check_drift=False):
                    self.nav.tap(640, 660, wait=1.5, check_drift=False)
                continue
            self.nav.tap(52, 54, wait=1.1, check_drift=False)
        cur = self._capture_raw()
        txt = self._page_text(cur)
        return "单人模式" in txt and "多人模式" in txt

    def _back_to_snow_home(self) -> bool:
        for _ in range(5):
            cur = self._capture_raw()
            if hasattr(self.nav, "detect_page") and self.nav.detect_page(cur) == "home":
                return False
            txt = self.nav.vision.read_text_concat(cur)
            if "单人模式" in txt and "多人模式" in txt:
                return True
            if any(k in txt for k in ("战斗内用时", "暂时离开", "已获得秘籍", "放弃精炼")):
                if self._exit_solo_save():
                    return True
                continue
            if self._is_multi_room(cur):
                self._exit_multi_room()
                continue
            self.nav.tap(52, 54, wait=1.1, check_drift=False)
        return self._verify_page()

    def _dismiss_multi_settlement(self, img) -> bool:
        """关闭多人模式「挑战结束 / 点击此处返回」结算界面及可能紧随的奖励弹窗（最多连清 3 层）。"""
        dismissed = False
        cur = img
        for _ in range(3):
            txt = self._page_text(cur)
            if any(k in txt for k in ("挑战结束", "点击此处返回", "数据统计")):
                if not self.nav.tap_text(["点击此处返回", "点击继续", "返回"], roi=(300, 560, 980, 718), wait=1.6, img=cur, check_drift=False):
                    self.nav.tap(643, 669, wait=1.6, check_drift=False)
                self.nav.dismiss_reward_popups(2)
                dismissed = True
                cur = self._capture_raw()
                continue
            break
        return dismissed

    def _enter_multi_lobby(self, max_retries: int = 8) -> bool:
        for _retry in range(max(1, int(max_retries))):
            cur = self._capture_raw()
            if self._dismiss_multi_settlement(cur):
                cur = self._capture_raw()
            if self._is_multi_lobby(cur):
                return True
            box = self.nav.vision.find_text(cur, "多人模式", roi=(600, 120, 1200, 620))
            if box is not None and not self._text_forbidden(box.text):
                self.nav.tap(box.cx, box.cy, wait=1.8, check_drift=False)
            else:
                self.nav.tap(*self.MULTI_ENTRY_BTN, wait=1.8, check_drift=False)
            after = self._capture_raw()
            if self._dismiss_multi_settlement(after):
                after = self._capture_raw()
            if self._is_multi_lobby(after):
                return True
            # 提前退出观战后队友可能仍在打何罗神，点击多人模式会提示「请等待战斗结束」，耐心等待结算后自动进入！
            after_txt = self._page_text(after)
            if "请等待战斗结束" in after_txt or "多人模式" in after_txt:
                logger.info("[雪落多人] 上一局队友仍在结算中（请等待战斗结束），等待 12s 后重试进入多人大厅...")
                self.nav.sleep(12.0)
                continue
            break
        return False

    def _run_multi_boss_daily(self, max_matches: int, deadline: float) -> Tuple[int, bool, str]:
        """通用多人BOSS日常挑战流程：查伤害进度 -> 已满直接领奖秒退 -> 未满则进队/建房循环打满。"""
        if not self._enter_multi_lobby():
            return 0, False, "未能进入多人模式大厅"

        # 仅在当前未处于「日常挑战」（即看不到造成伤害进度）时才切左侧页签（OCR定位，不盲点！）
        lob0 = self._capture_raw()
        if "造成伤害" not in self._page_text(lob0):
            if not self.nav.tap_text(["日常挑战"], roi=(10, 120, 240, 520), wait=0.8, img=lob0, check_drift=False):
                self.nav.tap(*self.MULTI_DAILY_TAB, wait=0.8, check_drift=False)
        played = 0
        max_seconds = self._cfg_int("max_run_seconds", 360, 30, 600)
        room_wait_sec = 40
        max_attempts = max(4, max_matches * 4 + 2)

        for _attempt in range(max_attempts):
            self.nav.check_control()
            cur = self._capture_raw()
            if self._dismiss_multi_settlement(cur):
                cur = self._capture_raw()
            if not self._is_multi_lobby(cur):
                if self._is_multi_room(cur):
                    self._exit_multi_room()
                    cur = self._capture_raw()
                elif "多人模式" in self._page_text(cur):
                    # 提前退出观战结算后会落回雪落忍界主页，直接重进多人大厅复核伤害进度！
                    # 若已打满 max_matches 且队友仍在打何罗神（请等待战斗结束），短等后即可直接收尾不报错！
                    if played >= max_matches:
                        for _w in range(3):
                            if self._enter_multi_lobby(max_retries=1):
                                break
                            self.nav.sleep(10.0)
                        cur = self._capture_raw()
                        if not self._is_multi_lobby(cur):
                            return played, True, f"多人日常已完成 {played}/{max_matches} 局（队友结算中，伤害稍后自动入账）"
                    else:
                        self._enter_multi_lobby()
                        cur = self._capture_raw()
                if not self._is_multi_lobby(cur):
                    logger.warning("[雪落多人] 多人大厅页面偏离: %s", self._page_text(cur)[:120])
                    return played, False, "多人大厅页面偏离，已停止"

            cur_txt = self.nav.vision.read_text_concat(cur, roi=(490, 135, 665, 270))
            # 紧裁剪到 100万~400万 文字行(y=224..268)，彻底避开上方奖励图标里的 x100/x200 数字！
            mile_txt = self.nav.vision.read_text_concat(cur, roi=(625, 224, 1155, 268))
            cur_dmg, max_target = self.parse_multi_damage_progress(cur_txt, mile_txt)
            logger.info("[雪落多人] 今日伤害进度: %s / %s 万 (raw=%r)", cur_dmg, max_target, cur_txt[:40])

            # 只要达到任意已解锁档位（100/150/200/300/400万），顺手轻点已达标档位槽领取对应代币奖励！
            if cur_dmg is not None and cur_dmg >= 100.0:
                thresholds = (100.0, 150.0, 200.0, 300.0, 400.0)
                tapped_slot = False
                for thr, (rx, ry) in zip(thresholds, self.MULTI_REWARD_SLOTS):
                    if cur_dmg >= thr:
                        self.nav.tap(rx, ry, wait=0.35, check_drift=False)
                        tapped_slot = True
                if tapped_slot:
                    self.nav.dismiss_reward_popups(2)

            if cur_dmg is not None and max_target is not None and cur_dmg >= max_target:
                return played, True, f"多人日常伤害已达标({cur_dmg:g}万/{max_target:g}万)，共打 {played} 局"

            if not self.auto_combat:
                dmg_s = f"{cur_dmg:g}万/{max_target:g}万" if (cur_dmg is not None and max_target is not None) else "未读出"
                return played, True, f"多人自动战斗未开启，仅巡检进度({dmg_s})"

            if played >= max_matches or time.time() >= deadline:
                dmg_s = f"{cur_dmg:g}万/{max_target:g}万" if (cur_dmg is not None and max_target is not None) else "未读出"
                return played, (played >= max_matches), f"多人日常已完成 {played}/{max_matches} 局(当前进度{dmg_s})"

            # 1) 优先从「队伍列表」点 + 加入人数最多(4/5 -> 3/5 -> 2/5 -> 1/5)的未满队伍，秒开不空等！
            entered_room = False
            for attempt in range(3):
                lobby = self._capture_raw()
                if self._is_multi_room(lobby):
                    entered_room = True
                    break
                # 找含 "/5" 的队伍行，按当前人数从高到低排序，优先进 4/5、3/5 快开队
                boxes = self.nav.vision.find_all_text(lobby, ["/5"], roi=(880, 295, 1040, 580))
                candidates = []
                for b in boxes:
                    m = re.search(r"(\d+)\s*/\s*5", b.text)
                    if m:
                        cnt = int(m.group(1))
                        if 1 <= cnt < 5:
                            candidates.append((cnt, b))
                candidates.sort(key=lambda item: item[0], reverse=True)
                joined = False
                for _cnt, b in candidates:
                    self.nav.tap(1062, b.cy, wait=1.5, check_drift=False)
                    if self._is_multi_room(self._capture_raw()):
                        entered_room = True
                        joined = True
                        break
                if joined:
                    break
                if attempt < 2:
                    ref_txt = self.nav.vision.read_text_concat(lobby, roi=(880, 220, 1200, 340))
                    if "冷却中" in ref_txt:
                        self.nav.sleep(3.5)
                        lobby = self._capture_raw()
                    if not self.nav.tap_text(["刷新"], roi=(880, 220, 1200, 340), wait=1.8, img=lobby, check_drift=False):
                        self.nav.tap(*self.MULTI_REFRESH_BTN, wait=1.8, check_drift=False)
                else:
                    if not self.nav.tap_text(["创建队伍"], roi=(760, 560, 1220, 705), wait=1.8, img=lobby, check_drift=False):
                        self.nav.tap(*self.MULTI_CREATE_BTN, wait=1.8, check_drift=False)
                    if self._is_multi_room(self._capture_raw()):
                        entered_room = True

            if not entered_room:
                logger.info("[雪落多人] 未能进入任何队伍房间，下一轮重试")
                continue

            # 2) 房内：队员点「准备」，队长等满3人点「开始战斗」；超时自动退房防卡死
            room_deadline = min(deadline, time.time() + room_wait_sec)
            started_combat = False
            while time.time() < room_deadline:
                self.nav.check_control()
                rimg = self._capture_raw()
                r_all = self.nav.vision.read_text_concat(rimg)
                if "拒绝" in r_all and "同意" in r_all:
                    self.nav.tap(471, 525, wait=0.8, check_drift=False)
                    continue
                if self._is_multi_lobby(rimg):
                    break  # 被踢或房主解散，回到大厅重找
                if not self._is_multi_room(rimg):
                    if (
                        self.combat._has_bottom_run_controls(rimg)
                        or any(k in r_all for k in ("%", "载入中", "加载中", "战场效果", "选择一项增益"))
                    ):
                        started_combat = True
                        break
                    self.nav.sleep(1.0)
                    continue
                btn_roi = (920, 600, 1260, 710)
                room_mid_txt = self.nav.vision.read_text_concat(rimg, roi=(180, 120, 1180, 640))
                need_more_players = any(k in room_mid_txt for k in ("至少需要", "人数不足", "队员未准备"))
                if (not need_more_players) and self.nav.vision.find_text(rimg, ["开始战斗", "开始挑战", "开始"], roi=btn_roi):
                    self.nav.tap_text(["开始战斗", "开始挑战", "开始"], roi=btn_roi, wait=2.0, img=rimg, check_drift=False)
                    chk_s = self._capture_raw()
                    if not self._is_multi_room(chk_s) and not self._is_multi_lobby(chk_s):
                        started_combat = True
                        break
                    self.nav.sleep(1.5)
                    continue
                if self.nav.vision.find_text(rimg, ["准备"], roi=btn_roi) and not self.nav.vision.find_text(rimg, ["取消准备"], roi=btn_roi):
                    self.nav.tap_text(["准备"], roi=btn_roi, wait=1.2, img=rimg, check_drift=False)
                self.nav.sleep(1.5)

            if not started_combat:
                logger.info("[雪落多人] 房内等待超时(%ds)，自动退房换队", room_wait_sec)
                self._exit_multi_room()
                continue

            # 3) 自动战斗直至结算并返回大厅（启用季节肉鸽Boss专属爆发：飞剑+剑反+主形态全武器+零下翻+智能选增益+0勾玉接力！）
            relay_cfg = ((self.cfg.get("parrot", {}) or {}).get("relay_extra", {}) or {}).get("雪落忍界接力", {}) or {}
            allow_relay = bool(relay_cfg.get("enabled", False))
            m_slot = re.search(r"(\d)", str(relay_cfg.get("slot1", "位置1") or "位置1"))
            relay_slot = int(m_slot.group(1)) if m_slot else 1
            self.nav.clear_expected_pages()
            settled = self.combat.run_until_settled(
                mode="auto", max_seconds=max_seconds,
                allow_free_relay=allow_relay, allow_paid_relay=False,
                relay_slot=relay_slot,
                label=f"雪落多人第{played + 1}局",
                seasonal_event_combat=True,
            )
            self.nav.dismiss_reward_popups(2)
            # 若仍停在「挑战结束 / 点击此处返回」结算页，主动点返回回到多人大厅以便下一轮重检伤害进度
            post_img = self._capture_raw()
            if self._dismiss_multi_settlement(post_img):
                post_img = self._capture_raw()
            if settled:
                played += 1
                logger.info("[雪落多人] 第 %d 局结束，返回多人大厅复核今日累计伤害...", played)
            else:
                self._exit_multi_room()

        return played, True, f"多人模式完成 {played} 局"

    def _run_solo_roguelike_daily(
        self,
        max_rooms: int,
        deadline: float,
        incomplete_daily: List[Tuple[str, int, int]],
    ) -> Tuple[int, bool, str]:
        """暖雪/雪落单人肉鸽日常流程（2026-12-26 实机全流程核验）：
        - 若所有单人每日任务已满且配置为「完成每日任务」直接秒退；
        - 支持「当前正在对局中」直进庭院，或新开一局（默认选「细雪」快速做每日）；
        - 庭院优先走「圣物」传送门（兼顾获得圣物 + 杀怪），其次「秘籍/战斗/首领」；
        - 宝箱房自动点宝箱 (636,535)，掉落圣物默认走精炼加攻击（保护玩家已有橙色圣物不被覆盖，且计入获得圣物！）；
        - 结束时通过「右上角≡ → 左上角≡ → 暂时离开」保进度安全退回主页。
        """
        snow_detail = ((self.cfg.get("parrot", {}) or {}).get("snow_detail", {}) or {})
        single_policy = str(snow_detail.get("single_mode", "完成每日任务") or "完成每日任务")
        is_push_avatar_mode = "狂雪" in single_policy or "闯关" in single_policy
        if (
            (not is_push_avatar_mode)
            and incomplete_daily
            and all(cur >= tgt for _, cur, tgt in incomplete_daily)
        ):
            return 0, True, "单人每日任务已全部达标，跳过单人模式"

        if not self.auto_combat:
            return 0, True, "单人模式自动战斗未开启，跳过"

        cur = self._capture_raw()
        box = self.nav.vision.find_text(cur, "单人模式", roi=(60, 120, 680, 700))
        if box is None or self._text_forbidden(box.text):
            return 0, False, "未找到「单人模式」入口"
        self.nav.tap(box.cx, box.cy, wait=2.5, check_drift=False)

        rooms_done = 0
        relics_got = 0
        max_run_sec = self._cfg_int("max_run_seconds", 240, 30, 600)
        # 完成每日任务: max(3, max_rooms*3) 房（足够3圣物+3杀怪）；闯关拿狂雪头像: 更大推进上限
        room_budget = max(6, min(24, max_rooms * 6)) if is_push_avatar_mode else max(3, min(12, max_rooms * 3))
        stagnant = 0

        chest_taps = 0
        for _step in range(room_budget * 4):
            if rooms_done >= room_budget or time.time() >= deadline:
                break
            self.nav.check_control()
            img = self._capture_raw()
            # Ignore pure black/dark loading transition frames (do NOT burn stagnant budget!)
            if float(img.mean()) < 12.0 or float(img.std()) < 8.0:
                self.nav.sleep(1.2)
                continue
            txt = self.nav.vision.read_text_concat(img)

            # 0. Reject any stray friend bounty invite popup
            if "拒绝" in txt and "同意" in txt:
                self.nav.tap(471, 525, wait=0.8, check_drift=False)
                continue

            # 1. Active Solo Combat HUD -> fight with Warm-Snow 飞剑+剑反+零下翻!
            if self.combat._has_bottom_run_controls(img):
                stagnant = 0
                chest_taps = 0
                logger.info("[雪落单人] 进入单人战斗房间，启动飞剑/剑反/全技能自动清怪...")
                self.combat.run_until_settled(
                    mode="auto",
                    max_seconds=min(max_run_sec, max(30, int(deadline - time.time()))),
                    allow_free_relay=False,
                    allow_paid_relay=False,
                    label=f"雪落单人第{rooms_done + 1}房",
                    seasonal_event_combat=True,
                )
                rooms_done += 1
                continue

            # 2. Relic Refine attribute picker ('选择精炼圣物的属性') -> tap 攻击 (755, 380)!
            if "选择精炼圣物的属性" in txt or "放弃精炼" in txt:
                stagnant = 0
                chest_taps = 0
                logger.info("[雪落单人] 精炼圣物选择「攻击」(755, 380)（保留现有装备并+1圣物计数）...")
                self.nav.tap(755, 380, wait=1.4, check_drift=False)
                relics_got += 1
                rooms_done += 1
                continue

            # 3. Tome / Buff 3-pick screen ('选择一项增益' / '选择秘籍' / '选择')
            if any(k in txt for k in ("选择一项增益", "选择秘籍", "选择祝福")):
                stagnant = 0
                chest_taps = 0
                pick_xy, pick_desc = self.combat.pick_roguelike_buff(img, self.nav.vision)
                if pick_desc.startswith("未渲染"):
                    self.nav.sleep(0.5)
                    continue
                logger.info("[雪落单人] 检测到单人增益/秘籍三选一，智能选择 %s -> %s", pick_desc, pick_xy)
                self.nav.tap(pick_xy[0], pick_xy[1], wait=1.2, check_drift=False)
                rooms_done += 1
                continue

            # 4. Relic Equip modal opened accidentally -> close via X (1160, 108) (preserve user's orange build!)
            if "已获得秘籍" in txt and "核心" in txt:
                self.nav.tap(1160, 108, wait=1.0, check_drift=False)
                continue

            # 5. Fresh Solo run difficulty / start selection screen (not yet inside courtyard!)
            if "战斗内用时" not in txt and any(k in txt for k in ("细雪", "中雪", "大雪", "虐雪", "狂雪", "开始挑战", "开始冒险", "出战", "进入")):
                stagnant = 0
                if is_push_avatar_mode:
                    for diff_kw in ("狂雪", "虐雪", "大雪", "中雪", "细雪"):
                        if diff_kw in txt:
                            self.nav.tap_text([diff_kw], roi=(80, 120, 1200, 620), wait=0.9, img=img, check_drift=False)
                            img = self._capture_raw()
                            break
                elif "细雪" in txt:
                    self.nav.tap_text(["细雪"], roi=(80, 120, 1200, 620), wait=0.9, img=img, check_drift=False)
                    img = self._capture_raw()
                if not self.nav.tap_text(["开始挑战", "开始冒险", "开始游戏", "确认", "确定", "进入", "出发"], roi=(200, 440, 1220, 710), wait=2.0, img=img, check_drift=False):
                    self.nav.sleep(1.2)
                continue

            # 6. Solo Courtyard ('战斗内用时')
            if "战斗内用时" in txt:
                # 6a. Dynamically detect glowing ground relic + left mortar refine bubble at ANY horizontal position
                #     (live-verified on 18_solo_chest_opened.png@(505,540) AND 41_solo_chest_1.png@(625,495)!):
                import cv2 as _cv2
                import numpy as _np
                sub_drop = img[520:675, 420:840]
                if sub_drop.size > 0:
                    dhsv = _cv2.cvtColor(sub_drop, _cv2.COLOR_BGR2HSV)
                    # Orange/gold/purple glowing relic halo on white snow
                    drop_mask = (dhsv[:, :, 1] >= 95) & (dhsv[:, :, 2] >= 155)
                    dys, dxs = _np.where(drop_mask)
                    if len(dxs) >= 350:
                        drop_cx = int(dxs.mean()) + 420
                        drop_cy = int(dys.mean()) + 520
                        # Check for the dark circular mortar bubble to the upper-left of the relic drop!
                        bx1 = max(350, drop_cx - 105)
                        bx2 = max(bx1 + 60, drop_cx - 10)
                        by1 = max(430, drop_cy - 125)
                        by2 = max(by1 + 60, drop_cy - 35)
                        bub_l = img[by1:by2, bx1:bx2]
                        if bub_l.size > 0:
                            bhsv = _cv2.cvtColor(bub_l, _cv2.COLOR_BGR2HSV)
                            dark_ys, dark_xs = _np.where(bhsv[:, :, 2] <= 65)
                            if len(dark_xs) >= 900:
                                tap_bx = int(dark_xs.mean()) + bx1
                                tap_by = int(dark_ys.mean()) + by1
                                stagnant = 0
                                chest_taps = 0
                                logger.info("[雪落单人] 检测到地面掉落圣物(drop=%d,%d)与精炼气泡，点击精炼(%d,%d)加攻击...", drop_cx, drop_cy, tap_bx, tap_by)
                                self.nav.tap(tap_bx, tap_by, wait=1.5, check_drift=False)
                                continue

                # 6b. Portals visible ('圣物' preferred for daily task -> '秘籍' -> '幽冥之魂' -> '首领' -> '战斗')
                portal_box = None
                for pkw in ("圣物", "秘籍", "首领", "精英", "战斗", "幽冥之魂", "事件", "商店"):
                    pb = self.nav.vision.find_text(img, pkw, roi=(140, 220, 1265, 560))
                    if pb is not None:
                        portal_box = pb
                        break
                if portal_box is not None:
                    stagnant = 0
                    chest_taps = 0
                    logger.info("[雪落单人] 进入单人传送门「%s」(%d,%d)...", portal_box.text, portal_box.cx, portal_box.cy)
                    self.nav.tap(portal_box.cx, portal_box.cy, wait=3.0, check_drift=False)
                    continue

                # 6c. Treasure chest room (no portal text yet, golden chest centered at (636, 535); wait 3.2s for walk+open!)
                chest_taps += 1
                if chest_taps <= 3:
                    stagnant = 0
                    logger.info("[雪落单人] 检测到宝箱房/交互房(第%d次)，点击中央宝箱(636, 535)开启...", chest_taps)
                    self.nav.tap(636, 535, wait=3.2, check_drift=False)
                    continue
                break

            # 7. Solo settlement / death / back to Snow Home
            if any(k in txt for k in ("挑战结束", "点击此处返回", "通关", "挑战失败")):
                self.nav.tap_text(["点击此处返回", "返回", "确定"], roi=(300, 540, 980, 718), wait=1.6, img=img, check_drift=False)
                rooms_done += 1
                break
            if "单人模式" in txt and "多人模式" in txt:
                break

            stagnant += 1
            if stagnant >= 4:
                break
            self.nav.sleep(1.2)

        self._exit_solo_save()
        return rooms_done, (rooms_done > 0 or relics_got > 0), f"单人模式推进 {rooms_done} 房(获圣物/精炼 {relics_got})"

    def run(self) -> TaskResult:
        state, details = self._enter_event()
        if state == "absent":
            return self._finish("partial", details + ["集会所未找到雪落忍界/限时活动入口（活动未开或入口未核验），未核验完成，下次重试"])
        if state == "hub_error":
            return self._finish("error", details + ["无法进入集会所"])
        if state == "unverified":
            return self._finish("partial", details + ["已点击活动入口但进页验证失败，已恢复回主界面"])

        # 先点右上角「任务」弹窗领已完成的每日/成就奖励，并读出今日每日任务进度！
        claimed_modal, daily_progress = self._claim_event_task_modal()
        if claimed_modal:
            details.append(f"战前领任务奖 {claimed_modal} 项")
        if daily_progress:
            prog_s = "、".join(f"{t}{c}/{g}" for t, c, g in daily_progress)
            logger.info("[雪落忍界] 今日每日任务进度: %s", prog_s)

        # 同时兼容 GUI 的 parrot.snow_detail.multi_limit 与 parity.snow_realm_daily.max_total_minutes
        snow_detail = ((self.cfg.get("parrot", {}) or {}).get("snow_detail", {}) or {})
        m_lim = re.search(r"(\d+)", str(snow_detail.get("multi_limit", "") or ""))
        cfg_total_min = self._cfg_int("max_total_minutes", 15, 1, 180)
        deadline = time.time() + cfg_total_min * 60
        multi_limit_min = max(5, int(m_lim.group(1))) if m_lim else cfg_total_min
        multi_deadline = min(deadline, time.time() + multi_limit_min * 60)
        per_mode = self._cfg_int("max_matches_per_mode", 1, 1, 10)
        all_settled = True
        paid_popup = False
        claim_unverified = 0
        ran_any = False

        for mode_label, _mode_kw in self._modes():
            if time.time() >= deadline:
                details.append("已达雪落每日任务总时长上限，停止")
                all_settled = False
                break
            if mode_label == "多人":
                played, ok_multi, msg = self._run_multi_boss_daily(per_mode, multi_deadline)
                if played > 0:
                    ran_any = True
                details.append(msg)
                all_settled = all_settled and ok_multi
                self._back_to_snow_home()
                continue

            # 单人模式（完整实机适配：宝箱/圣物精炼/清怪/保进度退出）
            rooms, ok_solo, msg_s = self._run_solo_roguelike_daily(per_mode, deadline, daily_progress)
            if rooms > 0:
                ran_any = True
            details.append(msg_s)
            all_settled = all_settled and ok_solo
            self._back_to_snow_home()

        # 战后再次打开右上角「任务」弹窗领取刚完成的每日任务与成就奖励！
        if ran_any:
            post_claimed, post_prog = self._claim_event_task_modal()
            if post_claimed:
                details.append(f"战后领任务奖 {post_claimed} 项")
            if post_prog:
                details.append("每日任务:" + "、".join(f"{t}{c}/{g}" for t, c, g in post_prog))
        elif not details:
            if daily_progress:
                details.append("已巡检任务弹窗(" + "、".join(f"{t}{c}/{g}" for t, c, g in daily_progress) + ")")
            else:
                details.append("已巡检活动任务弹窗（未勾选单人/多人模式）")

        status = "ok" if (all_settled and not paid_popup and not claim_unverified) else "partial"
        return self._finish(status, details)

    def _play_mode_matches(self, mode_label: str, max_matches: int, deadline: float) -> Tuple[int, bool]:
        played = 0
        settled_all = True
        max_seconds = self._cfg_int("max_run_seconds", 240, 30, 600)
        for idx in range(max_matches):
            if time.time() >= deadline:
                settled_all = False
                break
            self.nav.check_control()
            if not self._verify_page():
                logger.warning("[雪落每日] %s模式开战前页面复核不符，停止", mode_label)
                self._page_drifted = True
                settled_all = False
                break
            cur = self.nav.capture(check_drift=False)
            start = None
            for kw in START_WORDS:
                box = self.nav.vision.find_text(cur, kw, roi=(200, 300, 1265, 718))
                if box is not None and self._button_is_safe(cur, box):
                    start = box
                    break
            if start is None:
                logger.info("[雪落每日] %s模式未找到安全的开始按钮，停止", mode_label)
                if played == 0:
                    settled_all = False
                break
            self.nav.tap(start.cx, start.cy, wait=2.5, check_drift=False)
            pre_img = self._capture_raw()
            pre_txt = self._page_text(pre_img)
            if any(k in pre_txt for k in ("购买饭团", "饭团不足", "确认购买", "是否消耗", "消耗勾玉", "龙玉")):
                logger.warning("[雪落每日] 开战前付费弹窗，已取消本局")
                self.nav.tap_text(["取消", "关闭", "放弃"], roi=(160, 420, 900, 718), wait=0.9, img=pre_img, check_drift=False)
                settled_all = False
                break
            self.nav.clear_expected_pages()
            settled = self.combat.run_until_settled(
                mode="auto", max_seconds=max_seconds,
                allow_free_relay=False, allow_paid_relay=False,
                label=f"雪落{mode_label}第{idx + 1}局",
            )
            if not settled:
                settled_all = False
                break
            played += 1
            self.nav.dismiss_reward_popups(2)
        return played, settled_all


class WudaoDahuiTask(SafeEventTask):
    """武道大会巡检（鹦鹉决斗项，原禁止勾选）。

    2026-12-21 实机：决斗场横滑第2页有「忍界第一武道大会」卡（竞技场/3v3/赛事/
    天元赛/武道大会/单人训练），内页仅天枢/天璇/天玑/天权四组冠军展示，
    无报名/战斗按钮（休赛期）。防御式实现：进页验证后只扫免费领取，
    报名/参赛/匹配一律禁用；开关 parrot.duel.wudao_dahui（默认关）。
    """

    task_id = "wudao_dahui"
    display_name = "武道大会(巡检领奖/不报名不匹配)"
    parity_key = "wudao_dahui"
    entry_keywords = ("武道大会",)
    verify_keywords = ("武道大会", "忍界第一")
    hubs = ("duel",)
    hub_key = "duel"
    extra_forbidden = ("报名", "参赛", "开始匹配", "切磋")

    @property
    def auto_combat(self) -> bool:
        return False  # 武道大会只巡检领奖，禁用自动战斗（不报名不匹配）

    def is_enabled(self) -> bool:
        # 只认鹦鹉 GUI 键 parrot.duel.wudao_dahui（删双开关源）。
        duel = (self.cfg.get("parrot", {}) or {}).get("duel", {}) or {}
        return bool(duel.get("wudao_dahui", False))

    def _claim_allowed(self) -> Tuple[bool, str]:
        duel = (self.cfg.get("parrot", {}) or {}).get("duel", {}) or {}
        if bool(duel.get("wudao_claim_rewards", True)):
            return True, ""
        return False, "武道大会领取细项（领取参赛奖励和头像）未勾选，跳过领取扫描"


class ClanLeagueTask(SafeEventTask):
    """家族联赛巡检（鹦鹉家族项，原禁止勾选）。

    2026-12-21 实机：家族大厅中段（商品/备战副本）与右厅（首领/家族战/深渊传送门）
    均无家族联赛入口。防御式实现：大厅+右厅按文字找入口，只扫免费领取；
    开关 parrot.clan.clan_league（默认关）。
    """

    task_id = "clan_league"
    display_name = "家族联赛(巡检领奖)"
    parity_key = "clan_league"
    entry_keywords = ("家族联赛",)
    verify_keywords = ("家族联赛",)
    hubs = ("clan",)
    extra_forbidden = ("报名", "参赛", "开始匹配")

    @property
    def auto_combat(self) -> bool:
        return False  # 家族联赛只巡检领奖，禁用自动战斗（不报名不匹配）

    def is_enabled(self) -> bool:
        # 只认鹦鹉 GUI 键 parrot.clan.clan_league（删双开关源）。
        clan = (self.cfg.get("parrot", {}) or {}).get("clan", {}) or {}
        return bool(clan.get("clan_league", False))


# ---------- 深渊卡牌时机判定层（纯逻辑，离线可测） ----------
# 2026-12-21 实机（周一，深渊挑战关闭态）：家族右厅蓝色传送门 -> 深渊冒险页，
# 顶部 召唤兽/深渊卡牌(761,52)/上轮成绩/个人积分/深渊积分/奖励预览；
# 备战副本「已开启」，深渊挑战「周五20:00-21:00开启」按钮 (860,568) 关闭态点击无反应。
# 深渊卡牌弹窗：6 个「未选择」槽位、右下「一键装配」(1145,385)、关闭 X (1215,45)，
# 注文「深渊卡只能在周五深渊BOSS挑战使用，每周日凌晨5点清空，每张卡只能使用一次」，
# 底部库存横滑（真·群体雷盾/真·群体风刃/群体水精灵/群体雷精灵/武器精通/回旋镖/
# 刀客·协奏/蓄势·强力/群体显象驭电/战鼓/纸人…，金/紫/白品质，带 xN 数量）。
# 仍缺实机数据：逐张点选库存卡进槽位的确认方式、百分比卡与普通卡的名称区分、
# 战斗内「扔卡」按钮位置/文案。故判定层全实现，一键装配点击已接入 clan 深渊流程
# （待周五实机验证），逐张装备与战斗内扔卡保留 TODO 不盲点。

def parse_clock_after(text: Any, default_minutes: int) -> int:
    """'20:35后' -> 1235（当日分钟数）；解析失败回默认。"""
    import re as _re
    m = _re.search(r"(\d{1,2})[:：](\d{2})", str(text or ""))
    if not m:
        return default_minutes
    return max(0, min(23, int(m.group(1)))) * 60 + max(0, min(59, int(m.group(2))))


def parse_boss_hp_threshold(text: Any) -> float:
    """鹦鹉 BOSS血条下拉 -> 装备所需最低血量比例：满血才装备=1.0，'>=70%…'=0.7。"""
    import re as _re
    t = str(text or "")
    if "满血" in t:
        return 1.0
    m = _re.search(r"(\d{1,3})\s*%", t)
    if m:
        return max(0.0, min(1.0, int(m.group(1)) / 100.0))
    return 1.0


def abyss_card_decision(cfg: Dict[str, Any], *, now_minutes: int,
                        phase: str = "prebattle",
                        boss_hp_ratio: Optional[float] = None,
                        ninja_skill_done: bool = False,
                        equipped: Sequence[str] = (),
                        thrown: Sequence[str] = (),
                        minutes_until_abyss_end: Optional[int] = None) -> Dict[str, Any]:
    """深渊卡牌判定（纯逻辑）：读 parrot.clan 卡牌细项，输出本轮动作。

    phase='prebattle'（深渊冒险页装配阶段）：只看时钟门槛，血条未知不阻塞装配；
    phase='battle'（战斗内）：装备/扔卡都要求 BOSS 血量比例 >= 阈值，
    血量未知（None）一律不动作（不盲扔）。
    百分比卡护栏（鹦鹉注文）：距深渊结束 <=15 分钟不再装百分比卡
    （原文：最后一局结束时间-百分比卡牌使用时间>15分钟才扔）。
    返回 {equip_normal, equip_pct, throw_cards, equip_method, reasons}。
    """
    clan = ((cfg.get("parrot", {}) or {}).get("clan", {}) or {}) if isinstance(cfg, dict) else {}
    reasons: List[str] = []
    equip_method = "one_click" if "一键" in str(clan.get("equip_method", "")) else "per_card"
    hp_threshold = parse_boss_hp_threshold(clan.get("boss_hp_timing", "满血才装备"))
    hp_ok = True
    if phase == "battle":
        if boss_hp_ratio is None:
            hp_ok = False
            reasons.append("BOSS血量未知，战斗内不装备/不扔卡")
        elif boss_hp_ratio < hp_threshold - 1e-9:
            hp_ok = False
            reasons.append(f"BOSS血量{boss_hp_ratio:.0%}<阈值{hp_threshold:.0%}，等待")
    equip_normal = equip_pct = False
    if "normal" not in equipped:
        if not clan.get("card_normal_enabled", True):
            reasons.append("普通卡牌未启用")
        elif now_minutes < parse_clock_after(clan.get("card_normal_time", "20:15后"), 20 * 60 + 15):
            reasons.append(f"未到普通卡牌时间{clan.get('card_normal_time', '20:15后')}")
        elif hp_ok:
            equip_normal = True
    if "pct" not in equipped:
        if not clan.get("card_pct_enabled", True):
            reasons.append("百分比卡牌未启用")
        elif now_minutes < parse_clock_after(clan.get("card_pct_time", "20:35后"), 20 * 60 + 35):
            reasons.append(f"未到百分比卡牌时间{clan.get('card_pct_time', '20:35后')}")
        elif minutes_until_abyss_end is not None and minutes_until_abyss_end <= 15:
            reasons.append(f"距深渊结束{minutes_until_abyss_end}分钟<=15，不装百分比卡")
        elif hp_ok:
            equip_pct = True
    throw_cards: List[str] = []
    throw_timing = str(clan.get("throw_timing", "开局就扔"))
    throw_ready = ("忍术" not in throw_timing) or ninja_skill_done
    if phase == "battle" and hp_ok:
        if not throw_ready:
            reasons.append("扔卡时机=忍术开完后再扔，忍术未开完")
        else:
            throw_cards = [c for c in equipped if c not in thrown]
    return {
        "equip_normal": equip_normal,
        "equip_pct": equip_pct,
        "throw_cards": throw_cards,
        "equip_method": equip_method,
        "hp_threshold": hp_threshold,
        "reasons": reasons,
    }



class AbyssCardTimingTask(BaseTask):
    """深渊卡牌装备时机：判定层 + 配置校验（实际装配点击在 clan 深渊流程）。

    判定逻辑见 ``abyss_card_decision``（百分比/普通卡时钟门槛、BOSS 血条阈值、
    扔卡时机、装备方式、距结束<=15分钟不装百分比卡），已接入 clan.py
    周五深渊流程（一键装配，待实机验证）。本独立任务只按当前时间输出判定
    计划，判定输出成功即 ok；不单独进游戏点击，避免与 clan 流程重复装配。
    TODO(未实现): 逐张装备点选方式与战斗内扔卡按钮缺实机截图（见判定层注释）。
    """

    task_id = "abyss_card_timing"
    display_name = "深渊卡牌装备时机(配置校验/判定计划)"
    parity_key = "abyss_card_timing"

    TIMING_ALIASES = {
        "immediate": "immediate", "开局": "immediate", "开局就扔": "immediate", "start": "immediate",
        "boss": "boss", "boss出现": "boss", "首领出现": "boss", "on_boss": "boss",
        "delay": "delay", "延迟": "delay", "delayed": "delay",
        "never": "never", "不用": "never", "不装备": "never", "off": "never",
    }

    def parity_cfg(self) -> Dict[str, Any]:
        # 只认 parity.abyss_card_timing（删 clan.abyss_card_timing 兜底源）。
        parity = self.cfg.get("parity", {}) if isinstance(self.cfg, dict) else {}
        return _as_dict(parity.get(self.parity_key)) if isinstance(parity, dict) else {}

    def is_enabled(self) -> bool:
        return bool(self.parity_cfg().get("enabled", False))

    def timing(self) -> str:
        raw = str(self.parity_cfg().get("timing", "boss")).strip().lower()
        return self.TIMING_ALIASES.get(raw, "boss")

    def delay_seconds(self) -> int:
        try:
            return max(0, min(600, int(self.parity_cfg().get("delay_seconds", 0))))
        except (TypeError, ValueError):
            return 0

    def run(self) -> TaskResult:
        from datetime import datetime as _dt, timedelta as _td, timezone as _tz
        timing = self.timing()
        delay = self.delay_seconds()
        desc = {"immediate": "开局立即装备", "boss": "Boss/首领出现时装备",
                "delay": f"开战后延迟 {delay} 秒装备", "never": "不装备卡牌"}[timing]
        now = _dt.now(_tz(_td(hours=8)))
        plan = abyss_card_decision(
            self.cfg if isinstance(self.cfg, dict) else {},
            now_minutes=now.hour * 60 + now.minute,
            phase="prebattle",
            minutes_until_abyss_end=(21 * 60 - (now.hour * 60 + now.minute))
            if now.weekday() == 4 else None,
        )
        logger.info("[深渊卡牌时机] timing=%s (%s) delay=%ds 判定=%s",
                    timing, desc, delay, plan)
        details = [
            f"深渊卡牌时机配置：{desc}；装配方式={'一键装配' if plan['equip_method'] == 'one_click' else '逐张装备'}",
            f"当前判定：普通卡={'装' if plan['equip_normal'] else '不装'}，"
            f"百分比卡={'装' if plan['equip_pct'] else '不装'}"
            + (f"（{'；'.join(plan['reasons'])}）" if plan["reasons"] else ""),
            "实际一键装配已接入家族深渊周五流程；逐张装备与战中手动扔卡暂未实现",
        ]
        return TaskResult(self.display_name, "ok", "；".join(details), details=details)

# 供主控注册到 runner.TASK_CLASSES 时直接引用（本文件不自行注册）。
PARITY_TASK_CLASSES: List[type] = [
    JueshengXialuTask,
    SnowRealmDailyTask,
    AbyssCardTimingTask,
    WudaoDahuiTask,
    ClanLeagueTask,
]

__all__ = [
    "SafeEventTask",
    "JueshengXialuTask",
    "SnowRealmDailyTask",
    "AbyssCardTimingTask",
    "WudaoDahuiTask",
    "ClanLeagueTask",
    "abyss_card_decision",
    "parse_boss_hp_threshold",
    "parse_clock_after",
    "PARITY_TASK_CLASSES",
]
