"""Parrot-parity gap tasks: 决胜狭路 / 每日御灵符 / 忍书奇闻 / 雪落每日任务 / 深渊卡牌时机.

对照鹦鹉脚本（动物 V6.1.314）功能清单补齐本项目原先缺失/较弱的活动项。
这些活动的入口位置随版本轮换，未经实机核验固定坐标，因此统一走
「按文字找入口 → 进页关键词验证 → 只扫免费领取 → 未知页回主界面」的安全路径，
绝不盲点坐标、绝不花勾玉/龙玉、绝不进排位、绝不碰 SS+ 悬赏。

配置（由主控在 config 中补 ``parity.*``，本模块对缺失配置一律默认关闭）::

    parity:
      juesheng_xialu:    {enabled: false, auto_combat: false, max_matches: 1, max_run_seconds: 180}
      daily_yulingfu:    {enabled: false, auto_combat: false, max_matches: 1, max_run_seconds: 180}
      ninshu_qiwen:      {enabled: false, auto_combat: false, max_matches: 1, max_run_seconds: 180}
      snow_realm_daily:  {enabled: false, auto_combat: false, modes: [single, multi],
                          max_matches_per_mode: 1, max_run_seconds: 240, max_total_minutes: 15}
      abyss_card_timing: {enabled: false, timing: boss, delay_seconds: 0}

``auto_combat`` 默认关：关闭时只进页巡检并领取已完成的免费奖励；
开启后才点击开始按钮，并用 ``combat.run_until_settled`` 在有上限的
时长/局数内自动战斗（不接力、不付费）。
"""

from __future__ import annotations

import logging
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
CLAIM_WORDS = ("一键领取", "免费领取", "点击领取", "全部领取", "领取奖励", "可领取", "领取", "签到")
START_WORDS = ("开始挑战", "单人挑战", "开始匹配", "立即挑战", "开始游戏", "进入挑战", "开始")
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

    # ---------- 付费/排位/SS+ 护栏 ----------
    @staticmethod
    def _text_forbidden(text: str) -> bool:
        return any(w in (text or "") for w in FORBIDDEN_WORDS)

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
        if hub == "top_limited":
            if not self.nav.return_home():
                return False
            self.nav.tap(505, 52, wait=1.3, check_drift=False)  # 顶部限时活动横幅（同 LimitedEventTask）
            img = self.nav.capture(check_drift=False)
            if self.nav.is_home(img):
                return False
            self.nav.set_expected_pages({"limited_event", "maotai", "activity"})
            return True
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
        if hub == "assembly":
            for x1, x2 in ((1100, 250), (250, 1100)):  # 去第2页再回来
                self.nav.swipe(x1, 360, x2, 360, ms=420, wait=0.9)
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

    def _page_text(self, img=None) -> str:
        img = img if img is not None else self.nav.capture(check_drift=False)
        return read_zones_safe(self.nav.vision, img, VERIFY_ROIS)

    def _verify_page(self) -> bool:
        txt = self._page_text()
        return any(k in txt for k in self.verify_keywords)

    def _enter_event(self) -> Tuple[str, List[str]]:
        """返回 (state, details)：entered / absent（各大厅均无入口，活动未开）/
        unverified（点了入口但进页验证失败）/ hub_error（大厅都进不去）。"""
        details: List[str] = []
        hub_opened = False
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
            logger.info("[%s] 在 %s 找到入口「%s」(%d,%d)，进入并验证页面...",
                        self.display_name, hub, box.text, box.cx, box.cy)
            self.nav.clear_expected_pages()  # 活动页不在已知页面表内，靠关键词验证而非漂移守卫
            self.nav.tap(box.cx, box.cy, wait=2.0, check_drift=False)
            self.nav.dismiss_reward_popups(2)
            if self._verify_page():
                return "entered", details
            logger.warning("[%s] 点击入口后未验证到目标页关键词 %s，按未知页恢复回主界面",
                           self.display_name, self.verify_keywords)
            self.nav.return_home(max_steps=10)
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
            cur = self.nav.capture(check_drift=False)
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
                after = self.nav.capture(check_drift=False)
                still = [b for b in self.nav.vision.find_all_text(after, list(CLAIM_WORDS), roi=(60, 80, 1245, 705))
                         if abs(b.cx - box.cx) <= 60 and abs(b.cy - box.cy) <= 40
                         and not any(w in b.text for w in DONE_WORDS)]
                after_txt = self._page_text(after)
                if still and not any(k in after_txt for k in ("已领取", "领取成功")):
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
        # 奖励列表可能在下方：下滑一屏再扫，然后滑回顶部。
        self.nav.swipe(750, 560, 750, 260, ms=600, wait=0.8, check_drift=False)
        more, paid, unverified = self._claim_free_rewards()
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
            cur = self.nav.capture(check_drift=False)
            start = None
            for kw in START_WORDS:
                box = self.nav.vision.find_text(cur, kw, roi=(200, 300, 1265, 718))
                if box is not None and self._button_is_safe(cur, box):
                    start = box
                    break
            if start is None:
                logger.info("[%s] 未找到安全的开始按钮（或次数已用完），停止自动战斗", self.display_name)
                break
            logger.info("[%s] 自动战斗第 %d/%d 局：点击「%s」", self.display_name, idx + 1, max_matches, start.text)
            self.nav.tap(start.cx, start.cy, wait=2.5, check_drift=False)
            # 开战前若弹购买/饭团确认，立即取消，绝不确认。
            pre_txt = self._page_text()
            if any(k in pre_txt for k in ("购买饭团", "饭团不足", "确认购买", "是否消耗", "消耗勾玉", "龙玉")):
                logger.warning("[%s] 开战前出现付费确认弹窗，已取消本局", self.display_name)
                self.nav.tap_text(["取消", "关闭", "放弃"], roi=(160, 420, 900, 718), wait=0.9, check_drift=False)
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
        # 与相邻集会所任务无缝衔接时只退回集会所大厅，否则回主界面。
        exited = (self.nav.exit_to_hub_or_home(self.hub_key, True)
                  if (self.stay_in_hub and self.hub_key) else self.nav.return_home(max_steps=10))
        if not exited and status == "ok":
            status = "partial"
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

        claimed, paid_popup, claim_unverified = self._claim_with_scroll()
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
            details.append("自动战斗未开启（parity 配置），仅巡检领奖")

        status = "ok"
        if claim_unverified:
            status = "partial"
            details.append(f"{claim_unverified} 次领取点击未核验到账")
        if paid_popup:
            status = "partial"
            details.append("途中撞到付费弹窗已拒绝，未完成全部巡检")
        if played and not settled:
            status = "partial"
            details.append("自动战斗未正常结算（超时/付费弹窗已取消）")
        if not claimed and not played and not paid_popup:
            details.append("已进页核验，暂无可领免费奖励")
        return self._finish(status, details)


class JueshengXialuTask(SafeEventTask):
    """决胜狭路：鹦鹉执行顺序中的活动项，本项目原先无对应模块。"""

    task_id = "juesheng_xialu"
    display_name = "决胜狭路(活动巡检领奖/可选自动战斗)"
    parity_key = "juesheng_xialu"
    entry_keywords = ("决胜狭路",)
    verify_keywords = ("决胜狭路", "狭路")
    hubs = ("assembly", "activity", "top_limited")


class DailyYulingfuTask(SafeEventTask):
    """每日御灵符：鹦鹉单次项，本项目原先无对应模块。只领免费，绝不买符。"""

    task_id = "daily_yulingfu"
    display_name = "每日御灵符(免费领取巡检)"
    parity_key = "daily_yulingfu"
    entry_keywords = ("每日御灵符", "御灵符")
    verify_keywords = ("御灵符",)
    hubs = ("activity", "top_limited", "assembly")


class NinshuQiwenTask(SafeEventTask):
    """忍书奇闻：鹦鹉单次项，本项目原先无对应模块。"""

    task_id = "ninshu_qiwen"
    display_name = "忍书奇闻(活动巡检领奖/可选自动战斗)"
    parity_key = "ninshu_qiwen"
    entry_keywords = ("忍书奇闻",)
    verify_keywords = ("忍书奇闻", "奇闻")
    hubs = ("activity", "top_limited", "assembly")


class SnowRealmDailyTask(SafeEventTask):
    """雪落忍界单人/多人每日任务（鹦鹉：多人 90 分钟 / 单人每日任务）。

    现有 ``snow_realm_event`` 只领任务奖励；本任务补「进单人/多人模式做每日任务」，
    但自动战斗默认关，且局数与总时长都有硬上限（不默认挂满 90 分钟）。
    """

    task_id = "snow_realm_daily"
    display_name = "雪落忍界单人/多人每日任务"
    parity_key = "snow_realm_daily"
    entry_keywords = ("雪落忍界", "雪落")
    verify_keywords = ("雪落忍界", "雪落", "单人模式", "多人模式")
    hubs = ("assembly",)
    hub_key = "assembly"

    def _modes(self) -> List[Tuple[str, str]]:
        raw = self.parity_cfg().get("modes", ["single", "multi"])
        wanted = [str(m).strip().lower() for m in raw] if isinstance(raw, (list, tuple)) else ["single", "multi"]
        modes: List[Tuple[str, str]] = []
        if any(m in ("single", "单人", "单人模式") for m in wanted):
            modes.append(("单人", "单人模式"))
        if any(m in ("multi", "多人", "多人模式") for m in wanted):
            modes.append(("多人", "多人模式"))
        return modes or [("单人", "单人模式")]

    def _back_to_snow_home(self) -> bool:
        for _ in range(3):
            if self._verify_page():
                txt = self._page_text()
                if "单人模式" in txt or "多人模式" in txt:
                    return True
            self.nav.tap(60, 52, wait=1.0, check_drift=False)
        return self._verify_page()

    def run(self) -> TaskResult:
        state, details = self._enter_event()
        if state == "absent":
            return self._finish("partial", details + ["集会所未找到雪落忍界入口（活动未开或入口未核验），未核验完成，下次重试"])
        if state == "hub_error":
            return self._finish("error", details + ["无法进入集会所"])
        if state == "unverified":
            return self._finish("partial", details + ["已点击雪落入口但进页验证失败，已恢复回主界面"])

        # 先领任务页已完成的免费奖励（与 snow_realm_event 互补，不重复进模式）。
        claimed, paid_popup, claim_unverified = self._claim_with_scroll()
        if claimed:
            details.append(f"领取免费奖励 {claimed} 项（已核验）")

        if not self.auto_combat:
            details.append("自动战斗未开启（parity 配置），未进单人/多人模式打每日任务，仅巡检领奖")
            return self._finish("partial" if (paid_popup or claim_unverified) else "ok", details)

        deadline = time.time() + self._cfg_int("max_total_minutes", 15, 1, 90) * 60
        per_mode = self._cfg_int("max_matches_per_mode", 1, 1, 10)
        all_settled = True
        for mode_label, mode_kw in self._modes():
            if time.time() >= deadline:
                details.append("已达雪落每日任务总时长上限，停止")
                break
            cur = self.nav.capture(check_drift=False)
            box = self.nav.vision.find_text(cur, mode_kw, roi=(60, 120, 1245, 700))
            if box is None or self._text_forbidden(box.text):
                details.append(f"未找到「{mode_kw}」入口，跳过该模式（未实机核验）")
                all_settled = False
                continue
            self.nav.tap(box.cx, box.cy, wait=1.8, check_drift=False)
            if not self._verify_page():
                details.append(f"进入{mode_label}模式后页面验证失败，已停止该模式")
                all_settled = False
                self._back_to_snow_home()
                continue
            # 复用基类自动战斗，但把局数上限换成 per_mode（临时覆盖配置读取）。
            played, settled = self._play_mode_matches(mode_label, per_mode, deadline)
            details.append(f"{mode_label}模式自动战斗 {played} 局")
            all_settled = all_settled and settled
            more, paid2, unv2 = self._claim_free_rewards() if self._verify_page() else (0, False, 0)
            if more:
                details.append(f"{mode_label}模式战后补领 {more} 项（已核验）")
            paid_popup = paid_popup or paid2
            claim_unverified += unv2
            self._back_to_snow_home()

        status = "ok" if (all_settled and not paid_popup and not claim_unverified) else "partial"
        if paid_popup:
            details.append("途中撞到付费弹窗已拒绝")
        return self._finish(status, details)

    def _play_mode_matches(self, mode_label: str, max_matches: int, deadline: float) -> Tuple[int, bool]:
        played = 0
        settled_all = True
        max_seconds = self._cfg_int("max_run_seconds", 240, 30, 600)
        for idx in range(max_matches):
            if time.time() >= deadline:
                break
            self.nav.check_control()
            cur = self.nav.capture(check_drift=False)
            start = None
            for kw in START_WORDS:
                box = self.nav.vision.find_text(cur, kw, roi=(200, 300, 1265, 718))
                if box is not None and self._button_is_safe(cur, box):
                    start = box
                    break
            if start is None:
                logger.info("[雪落每日] %s模式未找到安全的开始按钮，停止", mode_label)
                break
            self.nav.tap(start.cx, start.cy, wait=2.5, check_drift=False)
            pre_txt = self._page_text()
            if any(k in pre_txt for k in ("购买饭团", "饭团不足", "确认购买", "是否消耗", "消耗勾玉", "龙玉")):
                logger.warning("[雪落每日] 开战前付费弹窗，已取消本局")
                self.nav.tap_text(["取消", "关闭", "放弃"], roi=(160, 420, 900, 718), wait=0.9, check_drift=False)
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


class AbyssCardTimingTask(BaseTask):
    # TODO(未实现): 实际装备卡牌点击未写，缺深渊房间内卡牌按钮实机截图；现仅配置校验+日志返回 partial。
    """深渊卡牌装备时机：配置读取 + 日志 + 安全占位。

    家族深渊（周五 20:00）现有逻辑在 ``clan.py``，卡牌装备界面未经实机核验，
    本任务**不假装完成**：只校验/记录时机配置并返回 partial。
    主控后续可把 ``should_equip_now`` 接入 clan 深渊战斗循环，
    在实机确认卡牌按钮位置后再实现真正的装备点击。
    """

    task_id = "abyss_card_timing"
    display_name = "深渊卡牌装备时机(配置校验/未实机核验占位)"
    parity_key = "abyss_card_timing"

    TIMING_ALIASES = {
        "immediate": "immediate", "开局": "immediate", "开局就扔": "immediate", "start": "immediate",
        "boss": "boss", "boss出现": "boss", "首领出现": "boss", "on_boss": "boss",
        "delay": "delay", "延迟": "delay", "delayed": "delay",
        "never": "never", "不用": "never", "不装备": "never", "off": "never",
    }

    def parity_cfg(self) -> Dict[str, Any]:
        parity = self.cfg.get("parity", {}) if isinstance(self.cfg, dict) else {}
        cfg = _as_dict(parity.get(self.parity_key)) if isinstance(parity, dict) else {}
        if not cfg:  # 兼容主控把配置放 clan.abyss_card_timing 的写法
            clan = self.cfg.get("clan", {}) if isinstance(self.cfg, dict) else {}
            cfg = _as_dict(clan.get("abyss_card_timing")) if isinstance(clan, dict) else {}
        return cfg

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

    def should_equip_now(self, elapsed_sec: float, boss_seen: bool, already_equipped: bool = False) -> bool:
        """纯逻辑判定（供 clan 深渊循环接入）：到时机且未装备过才返回 True。"""
        if already_equipped or not self.is_enabled():
            return False
        timing = self.timing()
        if timing == "never":
            return False
        if timing == "immediate":
            return True
        if timing == "boss":
            return bool(boss_seen)
        return elapsed_sec >= self.delay_seconds()  # delay

    def run(self) -> TaskResult:
        timing = self.timing()
        delay = self.delay_seconds()
        desc = {"immediate": "开局立即装备", "boss": "Boss/首领出现时装备",
                "delay": f"开战后延迟 {delay} 秒装备", "never": "不装备卡牌"}[timing]
        logger.info("[深渊卡牌时机] 配置 timing=%s (%s)，delay_seconds=%d；"
                    "卡牌装备界面未经实机核验，本任务仅校验配置，不点击任何卡牌按钮。",
                    timing, desc, delay)
        details = [
            f"深渊卡牌时机配置已读取：{desc}",
            "未实机验证：卡牌装备按钮位置/时机未确认，未实际装备卡牌（安全占位，不假装完成）",
            "待主控把 should_equip_now 接入 clan 深渊循环并实机核验后再启用真实装备",
        ]
        # 占位任务不进游戏界面，避免在未知页面盲点；如实报 partial。
        return TaskResult(self.display_name, "partial", "；".join(details), details=details)


# 供主控注册到 runner.TASK_CLASSES 时直接引用（本文件不自行注册）。
PARITY_TASK_CLASSES: List[type] = [
    JueshengXialuTask,
    DailyYulingfuTask,
    NinshuQiwenTask,
    SnowRealmDailyTask,
    AbyssCardTimingTask,
]

__all__ = [
    "SafeEventTask",
    "JueshengXialuTask",
    "DailyYulingfuTask",
    "NinshuQiwenTask",
    "SnowRealmDailyTask",
    "AbyssCardTimingTask",
    "PARITY_TASK_CLASSES",
]
