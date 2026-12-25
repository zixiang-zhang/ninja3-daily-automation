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
    """雪落忍界单人/多人每日任务（鹦鹉：多人 90 分钟 / 单人每日任务）。

    现有 ``snow_realm_event`` 只领任务奖励；本任务补「进单人/多人模式做每日任务」，
    但自动战斗默认关，且局数与总时长都有硬上限（不默认挂满 90 分钟）。
    """

    task_id = "snow_realm_daily"
    display_name = "雪落忍界单人/多人每日任务"
    parity_key = "snow_realm_daily"
    entry_keywords = ("雪落忍界",)
    verify_keywords = ("雪落忍界", "单人模式", "多人模式", "日常挑战", "队伍列表", "创建队伍")
    hubs = ("assembly",)
    hub_key = "assembly"
    # 2026-12-22 实机完整核验：
    # 集会所「雪落忍界」-> 主页(右上「任务」(1096,72) / 左「单人模式」 / 右「多人模式」(868,345))
    # -> 多人模式大厅(左侧「日常挑战」/「冲榜挑战」、右上「今日对BOSS造成伤害 XXX万」+ 5档进度奖励、
    #   中部「队伍列表」含 X/5 与右侧「+」加入按钮及「刷新」、右下「创建队伍」)
    # -> 组队房间(5人位、「队长」、「允许队员邀请好友」、「队伍至少需要三人」/「准备」/「开始战斗」)
    unverified = False

    # 通用多人BOSS日常活动界面坐标（1280x720，后续同类复刻活动可直接继承复用）
    MULTI_TASK_BTN = (1096, 72)
    MULTI_TASK_CLOSE_BTN = (1191, 110)
    MULTI_ENTRY_BTN = (868, 345)
    MULTI_DAILY_TAB = (86, 260)
    MULTI_REFRESH_BTN = (1038, 282)
    MULTI_CREATE_BTN = (956, 634)
    MULTI_BACK_BTN = (52, 54)
    MULTI_REWARD_SLOTS = ((678, 192), (778, 192), (878, 192), (978, 192), (1078, 192))

    def _modes(self) -> List[Tuple[str, str]]:
        raw = self.parity_cfg().get("modes", ["single", "multi"])
        wanted = [str(m).strip().lower() for m in raw] if isinstance(raw, (list, tuple)) else ["single", "multi"]
        modes: List[Tuple[str, str]] = []
        # 多人模式优先（已实机核验完整流程，且与后续同类活动通用）
        if any(m in ("multi", "多人", "多人模式") for m in wanted):
            modes.append(("多人", "多人模式"))
        if any(m in ("single", "单人", "单人模式") for m in wanted):
            modes.append(("单人", "单人模式"))
        return modes or [("多人", "多人模式")]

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

    def _claim_event_task_modal(self) -> int:
        """进入活动主页右上角「任务」弹窗，核验打开后领取所有可领奖励并关闭（绝不盲点商店）。"""
        cur = self._capture_raw()
        t_box = self.nav.vision.find_text(cur, "任务", roi=(920, 15, 1255, 150))
        if t_box is None:
            logger.warning("[%s] 未在右上角定位到「任务」按钮，拒绝盲点固定坐标。", self.display_name)
            return 0
        self.nav.tap(t_box.cx, t_box.cy, wait=1.3, check_drift=False)
        chk = self._capture_raw()
        if not self.nav.vision.has_text(chk, ["任务", "领取", "已领取", "前往", "进度"], roi=(160, 90, 1210, 680)):
            logger.warning("[%s] 点击「任务」后未核验打开任务弹窗，安全跳过领取。", self.display_name)
            return 0
        claimed, _paid, _unv = self._claim_with_scroll()
        # 关闭任务弹窗（视觉定位右上角 X，最多点 2 次直至回到雪落主页）
        for _ in range(2):
            pop = self._capture_raw()
            ptxt = self._page_text(pop)
            if "多人模式" in ptxt and "每日任务" not in ptxt:
                break
            x_pos = self.nav._find_close_x(pop) if hasattr(self.nav, "_find_close_x") else None
            tx, ty = x_pos or self.MULTI_TASK_CLOSE_BTN
            self.nav.tap(tx, ty, wait=1.0, check_drift=False)
        return claimed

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

    def _back_to_snow_home(self) -> bool:
        for _ in range(4):
            cur = self._capture_raw()
            if hasattr(self.nav, "detect_page") and self.nav.detect_page(cur) == "home":
                return False
            txt = self._page_text(cur)
            if "单人模式" in txt and "多人模式" in txt:
                return True
            if self._is_multi_room(cur):
                self._exit_multi_room()
                continue
            self.nav.tap(60, 52, wait=1.0, check_drift=False)
        return self._verify_page()

    def _dismiss_multi_settlement(self, img) -> bool:
        """关闭多人模式「挑战结束 / 点击此处返回」结算界面。"""
        txt = self._page_text(img)
        if any(k in txt for k in ("挑战结束", "点击此处返回", "数据统计")):
            if not self.nav.tap_text(["点击此处返回", "点击继续", "返回"], roi=(300, 560, 980, 718), wait=1.5, img=img, check_drift=False):
                self.nav.tap(640, 660, wait=1.5, check_drift=False)
            return True
        return False

    def _enter_multi_lobby(self) -> bool:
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
        return self._is_multi_lobby(after)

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
        room_wait_sec = 60

        for idx in range(max_matches + 1):
            self.nav.check_control()
            cur = self._capture_raw()
            if self._dismiss_multi_settlement(cur):
                cur = self._capture_raw()
            if not self._is_multi_lobby(cur):
                if self._is_multi_room(cur):
                    self._exit_multi_room()
                    cur = self._capture_raw()
                if not self._is_multi_lobby(cur):
                    logger.warning("[雪落多人] 多人大厅页面偏离: %s", self._page_text(cur)[:120])
                    return played, False, "多人大厅页面偏离，已停止"

            cur_txt = self.nav.vision.read_text_concat(cur, roi=(490, 135, 665, 270))
            # 紧裁剪到 100万~400万 文字行(y=224..268)，彻底避开上方奖励图标里的 x100/x200 数字！
            mile_txt = self.nav.vision.read_text_concat(cur, roi=(625, 224, 1155, 268))
            cur_dmg, max_target = self.parse_multi_damage_progress(cur_txt, mile_txt)
            logger.info("[雪落多人] 今日伤害进度: %s / %s 万 (raw=%r)", cur_dmg, max_target, cur_txt[:40])

            if cur_dmg is not None and max_target is not None and cur_dmg >= max_target:
                # 顺手轻点最后一档奖励确认已领（防红点残留）
                self.nav.dismiss_reward_popups(1)
                return played, True, f"多人日常伤害已达标({cur_dmg:g}万/{max_target:g}万)，共打 {played} 局"

            if not self.auto_combat:
                dmg_s = f"{cur_dmg:g}万/{max_target:g}万" if (cur_dmg is not None and max_target is not None) else "未读出"
                return played, True, f"多人自动战斗未开启，仅巡检进度({dmg_s})"

            if idx >= max_matches or time.time() >= deadline:
                dmg_s = f"{cur_dmg:g}万/{max_target:g}万" if (cur_dmg is not None and max_target is not None) else "未读出"
                return played, False, f"多人日常已达局数/时长上限({played}局，当前进度{dmg_s})"

            # 1) 优先从「队伍列表」点 + 加入现有未满队伍，其次刷新，2轮无队则自建队伍
            entered_room = False
            for attempt in range(3):
                lobby = self._capture_raw()
                if self._is_multi_room(lobby):
                    entered_room = True
                    break
                # 找含 "/5" 的队伍行，点击该行右侧 "+" 按钮 (x≈1062)
                boxes = self.nav.vision.find_all_text(lobby, ["/5"], roi=(880, 295, 1040, 580))
                joined = False
                for b in boxes:
                    m = re.search(r"(\d+)\s*/\s*5", b.text)
                    if m and int(m.group(1)) < 5:
                        self.nav.tap(1062, b.cy, wait=1.5, check_drift=False)
                        if self._is_multi_room(self._capture_raw()):
                            entered_room = True
                            joined = True
                            break
                if joined:
                    break
                if attempt < 2:
                    if not self.nav.tap_text(["刷新"], roi=(880, 220, 1200, 340), wait=3.0, img=lobby, check_drift=False):
                        self.nav.tap(*self.MULTI_REFRESH_BTN, wait=3.0, check_drift=False)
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
                if not self._is_multi_room(rimg) and not self._is_multi_lobby(rimg):
                    started_combat = True
                    break
                if self._is_multi_lobby(rimg):
                    break  # 被踢或房主解散，回到大厅重找
                btn_roi = (920, 600, 1260, 710)
                room_mid_txt = self.nav.vision.read_text_concat(rimg, roi=(180, 120, 1180, 640))
                need_more_players = any(k in room_mid_txt for k in ("至少需要", "人数不足", "队员未准备"))
                if (not need_more_players) and self.nav.vision.find_text(rimg, ["开始战斗", "开始挑战", "开始"], roi=btn_roi):
                    self.nav.tap_text(["开始战斗", "开始挑战", "开始"], roi=btn_roi, wait=2.0, img=rimg, check_drift=False)
                    if not self._is_multi_room(self._capture_raw()):
                        started_combat = True
                        break
                    self.nav.sleep(1.5)
                    continue
                if self.nav.vision.find_text(rimg, ["准备"], roi=btn_roi) and not self.nav.vision.find_text(rimg, ["取消准备"], roi=btn_roi):
                    self.nav.tap_text(["准备"], roi=btn_roi, wait=1.2, img=rimg, check_drift=False)
                time.sleep(2.0)

            if not started_combat:
                logger.info("[雪落多人] 房内等待超时(%ds)，自动退房换队", room_wait_sec)
                self._exit_multi_room()
                continue

            # 3) 自动战斗直至结算并返回大厅（默认不接力，仅在引擎设置勾选「雪落忍界接力」时启用）
            relay_cfg = ((self.cfg.get("parrot", {}) or {}).get("relay_extra", {}) or {}).get("雪落忍界接力", {}) or {}
            allow_relay = bool(relay_cfg.get("enabled", False))
            self.nav.clear_expected_pages()
            settled = self.combat.run_until_settled(
                mode="auto", max_seconds=max_seconds,
                allow_free_relay=allow_relay, allow_paid_relay=False,
                label=f"雪落多人第{played + 1}局",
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

    def run(self) -> TaskResult:
        state, details = self._enter_event()
        if state == "absent":
            return self._finish("partial", details + ["集会所未找到雪落忍界入口（活动未开或入口未核验），未核验完成，下次重试"])
        if state == "hub_error":
            return self._finish("error", details + ["无法进入集会所"])
        if state == "unverified":
            return self._finish("partial", details + ["已点击雪落入口但进页验证失败，已恢复回主界面"])

        # 先点右上角「任务」弹窗领已完成的每日/成就奖励
        claimed_modal = self._claim_event_task_modal()
        if claimed_modal:
            details.append(f"任务弹窗领奖 {claimed_modal} 项")

        deadline = time.time() + self._cfg_int("max_total_minutes", 15, 1, 90) * 60
        per_mode = self._cfg_int("max_matches_per_mode", 1, 1, 10)
        all_settled = True
        paid_popup = False
        claim_unverified = 0

        for mode_label, mode_kw in self._modes():
            if time.time() >= deadline:
                details.append("已达雪落每日任务总时长上限，停止")
                all_settled = False
                break
            if mode_label == "多人":
                played, ok_multi, msg = self._run_multi_boss_daily(per_mode, deadline)
                details.append(msg)
                all_settled = all_settled and ok_multi
                self._back_to_snow_home()
                continue

            # 单人模式（保留原有巡检/可选自动战斗）
            if not self.auto_combat:
                details.append("单人模式自动战斗未开启，跳过")
                continue
            cur = self.nav.capture(check_drift=False)
            box = self.nav.vision.find_text(cur, mode_kw, roi=(60, 120, 680, 700))
            if box is None or self._text_forbidden(box.text):
                details.append(f"未找到「{mode_kw}」入口，跳过")
                all_settled = False
                continue
            self.nav.tap(box.cx, box.cy, wait=1.8, check_drift=False)
            played, settled = self._play_mode_matches(mode_label, per_mode, deadline)
            details.append(f"{mode_label}模式自动战斗 {played} 局")
            all_settled = all_settled and settled
            self._back_to_snow_home()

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
