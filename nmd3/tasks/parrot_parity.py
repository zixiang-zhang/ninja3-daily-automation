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
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from nmd3.tasks.base import BaseTask, TaskResult, read_zones_safe
from nmd3.core.navigator import ClanWarPreemptError, GameNavigator, KickedOfflineError, StopRequested
from nmd3.core.squad import squad_slot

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
            home=self.nav.capture(check_drift=False)
            banner=self.nav.vision.find_text(home,["月","刃间","飘雪","限时"],roi=(420,10,660,82))
            self.nav.tap(banner.cx if banner else 526, max(32,min(62,banner.cy)) if banner else 48,wait=1.8,check_drift=False)
            img=self.nav.capture(check_drift=False)
            if self.nav.is_home(img):
                self.nav.tap(545,52,wait=1.5,check_drift=False)
                img=self.nav.capture(check_drift=False)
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

    def _recover_recharge_frame(self, img):
        """Close a verified recharge interruption, then re-verify the original event."""
        detector=getattr(self.nav,"detect_page",None)
        if callable(detector) and detector(img)=="recharge_popup":
            handler=getattr(self.nav,"handle_global_popups",None)
            if callable(handler):
                return handler(img)
        return img

    def _payment_request(self, img) -> bool:
        detector=getattr(self.nav,"detect_page",None)
        if callable(detector) and detector(img)=="recharge_popup":
            return True
        center=self.nav.vision.read_text_concat(img,roi=(280,185,1000,650)) or ""
        return GameNavigator.looks_like_payment_request_text(center)

    def _verify_event_frame(self, img) -> bool:
        # The entry card itself also contains the event name. On a real
        # hub/home frame, that name is not evidence that navigation succeeded.
        detector = getattr(self.nav, "detect_page", None)
        if callable(detector) and detector(img) in {"home", "duel", "assembly", "clan", "activity", "mode_3v3", "recharge_popup"}:
            return False
        txt = self._page_text(img)
        return any(k in txt for k in self.verify_keywords)

    def _verify_page(self) -> bool:
        return self._verify_event_frame(self._capture_raw())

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
        if not hub_opened:
            return "hub_error", details
        if any("入口未能打开" in note or "复核消失" in note for note in details):
            return "unverified", details
        return "absent", details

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
            cur = self._recover_recharge_frame(self._capture_raw())
            if not self._verify_event_frame(cur):
                logger.warning("[%s] 领取前页面复核不符（已离开目标活动页），停止领取扫描", self.display_name)
                self._page_drifted = True
                return claimed, paid_popup, unverified + 1
            if self._payment_request(cur):
                logger.warning("[%s] 检测到购买/消耗弹窗，拒绝确认并停止领取扫描", self.display_name)
                self.nav.tap_text(["取消", "关闭", "放弃"], roi=(160, 420, 900, 718),
                                  wait=0.9, img=cur, check_drift=False)
                paid_popup = True
                break
            tapped = False
            for box in self.nav.vision.find_all_text(cur, list(CLAIM_WORDS), roi=(60, 80, 1245, 705)):
                if (box.text or "").replace(" ", "").strip() not in CLAIM_WORDS or not self._button_is_safe(cur, box):
                    continue
                logger.info("[%s] 领取免费奖励「%s」(%d,%d)", self.display_name, box.text, box.cx, box.cy)
                self.nav.tap(box.cx, box.cy, wait=1.1, check_drift=False)
                raw = self._capture_raw()
                if self._payment_request(raw):
                    raw = self._recover_recharge_frame(raw)
                    if self._payment_request(raw):
                        self.nav.tap_text(["取消", "关闭", "放弃"], roi=(160, 420, 900, 718), wait=.9, img=raw, check_drift=False)
                    return claimed, True, unverified + 1
                self.nav.dismiss_reward_popups(3)
                after = self._capture_raw()
                if not self._verify_event_frame(after):
                    self._page_drifted = True
                    return claimed, paid_popup, unverified + 1
                local_roi = (max(60, box.cx - 70), max(80, box.cy - 45), min(1245, box.cx + 70), min(705, box.cy + 45))
                still = [b for b in self.nav.vision.find_all_text(after, list(CLAIM_WORDS), roi=local_roi)
                         if not any(w in b.text for w in DONE_WORDS)]
                local_txt = self.nav.vision.read_text_concat(after, roi=local_roi)
                if getattr(self.nav.vision, "last_ocr_failed", False) or (still and not any(k in local_txt for k in ("已领取", "己领取", "领取成功"))):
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
            if not self._verify_event_frame(cur):
                self._page_drifted = True
                all_settled = False
                break
            start = None
            for kw in START_WORDS:
                box = self.nav.vision.find_text(cur, kw, roi=(200, 300, 1265, 718))
                if box is not None and self._button_is_safe(cur, box):
                    around = self.nav.vision.read_text_concat(cur, roi=(max(0, box.x1-120), max(0, box.y1-45), min(1280, box.x2+120), min(720, box.y2+45))) or ""
                    if "排位" not in around:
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
            if self._payment_request(pre_img) or any(k in pre_txt for k in ("排位赛", "排位匹配", "进入排位", "确认排位", "开始排位")):
                pre_img = self._recover_recharge_frame(pre_img)
                logger.warning("[%s] 开战前出现付费/排位确认弹窗，已取消本局", self.display_name)
                if self._payment_request(pre_img) or any(k in self._page_text(pre_img) for k in ("排位赛", "排位匹配", "进入排位", "确认排位", "开始排位")):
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
        if self.auto_combat and (blocked := self.prepare_squad()):
            return blocked
        state, details = self._enter_event()
        if state == "absent":
            return self._finish("skipped", details + ["未找到活动入口，本轮跳过，未核验完成"])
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
        if paid_popup or claim_unverified or self._page_drifted:
            played, settled = 0, False
        else:
            played, settled = self._try_auto_combat(self.display_name)
        if played:
            details.append(f"自动战斗完成 {played} 局（已结算）")
            more, paid2, unv2 = ((self._claim_free_rewards() if self._verify_page() else (0, False, 1))
                                  if claim_allowed else (0, False, 0))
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
    squad_key = "xialu_slot"
    checkpoint_exempt = True  # New event/league rewards may unlock later; only verified claims are acted on.
    display_name = "决胜狭路(活动巡检领奖/可选自动战斗)"
    parity_key = "juesheng_xialu"
    entry_keywords = ("决胜狭路",)
    verify_keywords = ("决胜狭路",)
    hubs = ("duel", "assembly", "activity", "top_limited")
    hub_key = "duel"


@lru_cache(maxsize=1)
def _snow_ground_templates():
    import cv2
    root = Path(__file__).resolve().parents[2] / "assets" / "templates"
    return tuple(cv2.imread(str(root / f"snow_{kind}.png"), cv2.IMREAD_GRAYSCALE) for kind in ("refine", "pickup"))


def _snow_ground_action_pair(img):
    import cv2
    templates = _snow_ground_templates()
    if any(t is None for t in templates):
        return None
    gray = cv2.cvtColor(img[390:665, 40:1240], cv2.COLOR_BGR2GRAY)
    matches = []
    for t in templates:
        score = cv2.matchTemplate(gray, t, cv2.TM_CCOEFF_NORMED)
        _, confidence, _, loc = cv2.minMaxLoc(score)
        if confidence < .68:
            return None
        matches.append((loc[0] + t.shape[1]//2 + 40, loc[1] + t.shape[0]//2 + 390))
    a, b = matches
    return (a, b) if 72 <= b[0]-a[0] <= 130 and abs(a[1]-b[1]) <= 18 else None


@lru_cache(maxsize=1)
def _snow_scroll_template():
    import cv2
    root = Path(__file__).resolve().parents[2] / "assets" / "templates"
    return tuple(cv2.imread(str(root / f"snow_{name}.png"), cv2.IMREAD_GRAYSCALE) for name in ("scroll", "book"))


def _snow_ground_scroll(img):
    """Find the glowing paper scroll lying on the ground, never a portal label."""
    import cv2
    gray = cv2.cvtColor(img[465:675, 40:1240], cv2.COLOR_BGR2GRAY)
    hits = []
    for t in _snow_scroll_template():
        if t is None:
            continue
        _, confidence, _, loc = cv2.minMaxLoc(cv2.matchTemplate(gray, t, cv2.TM_CCOEFF_NORMED))
        if confidence >= .78:
            hits.append((confidence, (loc[0] + t.shape[1]//2 + 40, loc[1] + t.shape[0]//2 + 465)))
    return max(hits)[1] if hits else None


@lru_cache(maxsize=1)
def _snow_hall_vase_template():
    import cv2
    root=Path(__file__).resolve().parents[2]/"assets"/"templates"
    return cv2.imread(str(root/"snow_hall_vase.png"),cv2.IMREAD_GRAYSCALE)


@lru_cache(maxsize=1)
def _snow_hall_altar_template():
    import cv2
    root=Path(__file__).resolve().parents[2]/"assets"/"templates"
    return cv2.imread(str(root/"snow_hall_altar.png"),cv2.IMREAD_GRAYSCALE)


class _SoloDrop:
    """A comparison only authorizes refinement of the same visible drop."""

    def __init__(self):
        self.pair = None
        self.refine = False
        self.attempts = 0
        self.missing = 0

    def compared(self, result):
        self.refine = result == "refine" and self.pair is not None
        self.missing = 0

    def act(self, nav, img, pair):
        """Return 'clear', 'wait' or 'stuck'. A tap alone never proves progress."""
        if pair is None and not self.refine:
            return "clear"
        if pair is None:
            # The bubbles fade during the inventory closing animation. Never
            # walk through a portal while waiting for the evaluated drop.
            self.missing += 1
            if self.missing <= 4:
                nav.sleep(.5)
                return "wait"
        elif self.attempts < 4:
            same = self.pair and all(abs(a-b) <= 20 for old, new in zip(self.pair, pair)
                                     for a, b in zip(old, new))
            if not same:
                self.refine = False
                self.pair = pair
            self.attempts += 1
            self.missing = 0
            target = pair[0] if self.refine else pair[1]
            logger.info("[雪落单人] 地面奖励双气泡核验，%s %s（第%d次）",
                        "精炼" if self.refine else "拾取", target, self.attempts)
            nav.tap(*target, wait=1.4, check_drift=False)
            return "wait"
        logger.warning("[雪落单人] 圣物操作未核验进展，停止重复点击，尝试保留进度。")
        nav.save_shot(img, "snow_solo_drop_stuck", subfolder="errors")
        return "stuck"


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
        "每日任务", "成就任务", "战斗内用时", "尚未开始", "活动剩余",
    )
    hubs = ("assembly",)
    hub_key = "assembly"
    unverified = False

    squad_key = "snow_slot"

    # 通用多人/单人BOSS日常活动界面坐标（1280x720，后续同类换皮活动可直接复用）
    MULTI_TASK_BTN = (1096, 72)
    MULTI_TASK_CLOSE_BTN = (1191, 110)
    MULTI_ENTRY_BTN = (868, 345)
    MULTI_DAILY_TAB = (86, 260)
    MULTI_REFRESH_BTN = (1038, 282)
    MULTI_CREATE_BTN = (956, 634)
    MULTI_BACK_BTN = (52, 54)
    MULTI_REWARD_SLOTS = ((682, 188), (781, 188), (880, 188), (980, 188), (1079, 188))
    # 常驻集会所卡片名（换皮兜底找「后结束」限时卡时严格排除）
    PERMANENT_ASSEMBLY_CARDS = ("悬赏令", "四象探秘", "创意工坊", "忍村试炼", "多人竞速", "距离悬赏令失效",
                                "拟态", "讨伐鬼族", "周末活动", "同屏竞速", "光影忍法帖", "忍者委托", "忍界乱斗")
    EVENT_ENDED_KEYWORDS = ("活动已结束", "活动已经结束", "玩法已结束", "已结束领奖", "活动结束")

    def _is_event_ended(self, img) -> bool:
        """Detect post-event redemption/display period (live-verified 2026-12-31 on snow_home_ended_live.png:
        bottom banner '活动已结束' at (641,679), both 单人模式 & 多人模式 dimmed/locked)."""
        if img is None:
            return False
        bottom_txt = ""
        try:
            bottom_txt = self.nav.vision.read_text_concat(img, roi=(300, 600, 980, 720)) or ""
        except Exception:
            bottom_txt = ""
        if any(k in bottom_txt for k in self.EVENT_ENDED_KEYWORDS):
            return True
        if isinstance(img, str):
            return any(k in img for k in self.EVENT_ENDED_KEYWORDS)
        return False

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
            if (GameNavigator.looks_like_payment_request_text(card_txt)
                    or any(k in card_txt for k in ("排位","SS+","付费解锁","付费购买","立即充值"))):
                continue
            # Return a box centered in the upper card body so tapping enters the seasonal event cleanly
            from nmd3.core.vision import TextBox
            if any(k in card_txt for k in ("忍界", "暖雪", "雪落")):
                return TextBox(card_txt[:12], 0.9, eb.cx - 80, 310, eb.cx + 80, 410)
        return None

    def _is_snow_entry_home(self, img) -> bool:
        """Require the actual two-mode activity homepage, never its Assembly card."""
        txt = self._page_text(img)
        return not any(k in txt for k in ("集会所", "四象探秘", "每日任务", "成就任务", "返回佛堂", "战斗内用时")) and "单人模式" in txt and "多人模式" in txt

    def _enter_event(self) -> Tuple[str, List[str]]:
        """Use the same verified carousel card entry as the preceding event-claim module.

        A handoff leaves the carousel animating briefly. The former generic
        path abandoned the whole module on one missing OCR frame, and tapped
        the title (y~167) instead of the actual card body (y~327).
        """
        from nmd3.tasks.assembly import find_and_tap_assembly_card
        self._entered_hub = ""
        self._page_drifted = False
        details: List[str] = []
        if not self._open_hub("assembly"):
            return "hub_error", ["assembly入口未能打开"]
        self.nav.clear_expected_pages()
        # Allow a second verified search after transient OCR/slide loss or a
        # missed first card tap; do not turn a single missed frame into absent.
        for attempt in range(2):
            landed = find_and_tap_assembly_card(
                self.nav, ["雪落忍界", "雪落"],
                verify_fn=self._is_snow_entry_home, card_label="雪落忍界",
            )
            if landed is not None:
                self._entered_hub = "assembly"
                return "entered", details
            if attempt == 0 and not self._open_hub("assembly"):
                return "unverified", ["雪落入口首轮未核验，集会所恢复失败"]
            self.nav.clear_expected_pages()

        # Future event renames may show a different non-permanent card with
        # a countdown. Preserve this fallback, but verify its current frame,
        # use the card body and require both mode labels after entry.
        if not self._open_hub("assembly"):
            return "unverified", ["雪落入口复核失败，未能恢复集会所"]
        self.nav.clear_expected_pages()
        box = self._search_entry_in_hub("assembly")
        if box is None:
            return "absent", ["assembly内未找到雪落忍界/限时活动卡"]
        fresh_box = None
        for _ in range(3):
            cur = self._capture_raw()
            if self._is_snow_entry_home(cur):
                self._entered_hub = "assembly"
                return "entered", details
            if self.nav.detect_page(cur) == "assembly":
                fresh_box = self._find_entry_box(cur)
                if fresh_box is not None:
                    break
            self.nav.sleep(.3)
        if fresh_box is None:
            return "unverified", ["限时活动卡新帧复核未通过，保留下次续做"]
        tx = min(1220, max(200, fresh_box.cx))
        ty = min(500, max(320, fresh_box.cy + 160)) if fresh_box.cy < 300 else min(520, max(280, fresh_box.cy))
        self.nav.tap(tx, ty, wait=1.8, check_drift=False)
        for _ in range(4):
            if self._is_snow_entry_home(self._capture_raw()):
                self._entered_hub = "assembly"
                return "entered", details
            self.nav.sleep(.5)
        return "unverified", ["限时活动卡已点击，但未核验单人/多人主页"]

    def _modes(self) -> List[Tuple[str, str]]:
        p_cfg = self.parity_cfg()
        if "modes" not in p_cfg or p_cfg.get("modes") is None:
            return [("多人", "多人模式"), ("单人", "单人模式")]
        raw = p_cfg.get("modes")
        wanted = [str(m).strip().strip("\"'").lower() for m in raw] if isinstance(raw, (list, tuple)) else []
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
        # When completed daily rows show '已领取' (with their '3/3' counter hidden) and no incomplete '前往' row
        # remains inside '每日任务', emit a satisfied sentinel so Solo daily mode smart-skips cleanly!
        if (
            not out
            and "圣物" in daily_part and ("怪物" in daily_part or "击杀" in daily_part)
            and sum(daily_part.count(k) for k in ("已领取", "己领取")) >= 2
            and "前往" not in daily_part
            and "领取奖励" not in daily_part
        ):
            out.append(("每日已领", 1, 1))
        return out

    def _read_solo_daily_rows(self, frame):
        out = []
        claimed_tags = set()
        for y1, y2 in ((160, 255), (265, 360)):
            row = self.nav.vision.read_text_concat(frame, roi=(285, y1, 1090, y2))
            tag = "圣物" if "圣物" in row else ("怪物" if "怪物" in row or "击杀" in row else "")
            if not tag:
                continue
            m = re.search(r"(\d+)\s*/\s*(\d+)", row)
            claimed = "已领取" in row or "己领取" in row
            ready = "领取奖励" in row and "前往" not in row
            if claimed or ready:
                # The row-local receipt/claimable button proves completion even if
                # OCR reads the obscured old ratio incorrectly or it disappears.
                out.append((tag, 3, 3))
            elif m and 0 <= int(m.group(1)) <= int(m.group(2)) and int(m.group(2)) == 3:
                out.append((tag, int(m.group(1)), int(m.group(2))))
            if claimed:
                claimed_tags.add(tag)
        self._daily_claimed_verified = claimed_tags
        return out or self._parse_daily_task_progress(self.nav.vision.read_text_concat(frame, roi=(140, 80, 1180, 660)))

    @staticmethod
    def _solo_daily_status(rows) -> str:
        """done / needs_work / unverified. Missing OCR is not a task deficit."""
        if any(t == "每日已领" and c >= g for t,c,g in rows or []):
            return "done"
        known = {t:(c,g) for t,c,g in rows or [] if t in ("圣物","怪物") and g>0 and 0<=c<=g}
        if set(known) != {"圣物","怪物"}:
            return "unverified"
        return "done" if all(c>=g for c,g in known.values()) else "needs_work"

    @staticmethod
    def _merge_solo_daily_rows(*readings):
        """Within one daily modal progress cannot decrease; preserve completed rows during reward overlay."""
        merged={}
        for rows in readings:
            for t,c,g in rows or []:
                if t == "每日已领" and c>=g:
                    return [("每日已领",1,1)]
                if t not in ("圣物","怪物") or g<=0 or not 0<=c<=g:
                    continue
                old=merged.get(t)
                if old is None or (g==old[1] and c>=old[0]):merged[t]=(c,g)
        return [(t,*merged[t]) for t in ("圣物","怪物") if t in merged]

    def _claim_event_task_modal(self) -> Tuple[int, List[Tuple[str, int, int]]]:
        """进入活动主页右上角「任务」弹窗，核验打开后领取所有已完成奖励并解析每日任务进度，然后安全关闭。
        修复旧版误调用 _verify_page() 导致任务弹窗直接判漂移、一个奖励都领不到的 bug！
        """
        self._daily_claimed_verified = set()
        cur = self._capture_raw()
        t_box = self.nav.vision.find_text(cur, "任务", roi=(920, 15, 1255, 160))
        if t_box is None:
            logger.warning("[%s] 未在右上角定位到「任务」按钮，拒绝盲点固定坐标。", self.display_name)
            return 0, []
        self.nav.tap(t_box.cx, t_box.cy, wait=1.3, check_drift=False)
        chk = self._capture_raw()
        chk_txt = self.nav.vision.read_text_concat(chk, roi=(140, 80, 1180, 660))
        if not any(k in chk_txt for k in ("每日任务", "成就任务")):
            logger.warning("[%s] 点击「任务」后未核验打开任务弹窗，安全跳过领取。", self.display_name)
            return 0, []

        self._daily_claimed_verified = set()

        daily_tasks = self._read_solo_daily_rows(chk) if "每日任务" in chk_txt else []
        verified_claimed = set(self._daily_claimed_verified)
        claimed = 0

        def _claim_visible_modal_buttons() -> int:
            got = 0
            for _ in range(6):
                m_img = self._capture_raw()
                m_txt = self.nav.vision.read_text_concat(m_img, roi=(140, 80, 1180, 660))
                if not any(k in m_txt for k in ("每日任务", "成就任务")):
                    break
                tapped = False
                for box in self.nav.vision.find_all_text(m_img, list(CLAIM_WORDS), roi=(760, 140, 1120, 650)):
                    if not self._button_is_safe(m_img, box):
                        continue
                    logger.info("[%s] 领取活动任务奖励「%s」(%d,%d)", self.display_name, box.text, box.cx, box.cy)
                    self.nav.tap(box.cx, box.cy, wait=1.0, check_drift=False)
                    self.nav.dismiss_reward_popups(3)
                    after_m = self._capture_raw()
                    after_txt = self.nav.vision.read_text_concat(after_m, roi=(140,80,1180,660))
                    if not any(k in after_txt for k in ("每日任务", "成就任务")):
                        logger.info("[%s] 领奖后任务面板未恢复，保留待复核。", self.display_name)
                        return got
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
        # Re-read daily progress if we just claimed a ready daily reward before combat!
        re_m = self._capture_raw()
        re_txt = self.nav.vision.read_text_concat(re_m, roi=(140, 80, 1180, 660))
        if "每日任务" in re_txt:
            fresh = self._read_solo_daily_rows(re_m)
            verified_claimed.update(self._daily_claimed_verified)
            daily_tasks = self._merge_solo_daily_rows(daily_tasks, fresh)
        # Rewards can finish rendering after the first screenshot; re-read the actual
        # daily header/rows, instead of blindly interpreting a transient overlay.
        if self._solo_daily_status(daily_tasks) != "done" or verified_claimed != {"圣物","怪物"}:
            self.nav.sleep(.45)
            second = self._capture_raw()
            second_txt = self.nav.vision.read_text_concat(second, roi=(140,80,1180,660))
            if "每日任务" in second_txt:
                fresh = self._read_solo_daily_rows(second)
                verified_claimed.update(self._daily_claimed_verified)
                daily_tasks = self._merge_solo_daily_rows(daily_tasks, fresh)
                re_txt = second_txt
        # Only scroll when the actual task panel is visible, not an opaque reward/statistics page.
        if "每日任务" in re_txt or "成就任务" in re_txt:
            self.nav.swipe(640, 560, 640, 260, ms=550, wait=0.8, check_drift=False)
            claimed += _claim_visible_modal_buttons()
        self._daily_claimed_verified = verified_claimed
        # 关闭任务弹窗（视觉定位右上角 X，最多点 2 次直至回到雪落主页）
        for _ in range(2):
            pop = self._capture_raw()
            ptxt = self._page_text(pop)
            if self._is_snow_entry_home(pop):
                break
            if not any(k in ptxt for k in ("每日任务", "成就任务")):
                logger.info("[%s] 任务弹窗未核验，停止盲点关闭。", self.display_name)
                break
            x_pos = self.nav._find_close_x(pop) if hasattr(self.nav, "_find_close_x") else None
            tx, ty = x_pos or self.MULTI_TASK_CLOSE_BTN
            self.nav.tap(tx, ty, wait=1.0, check_drift=False)
        return claimed, daily_tasks

    def _exit_multi_room(self) -> None:
        """安全退出已核验的多人组队房间，不能把战斗/观战当房间退出。"""
        for _ in range(3):
            cur = self._capture_raw()
            if self._is_multi_lobby(cur):
                return
            if not self._is_multi_room(cur):
                logger.warning("[雪落多人] 当前不是已核验组队房间，不点击退房。")
                return
            self.nav.tap(*self.MULTI_BACK_BTN, wait=1.0, check_drift=False)
            pop = self._capture_raw()
            if self.nav.vision.find_text(pop, ["确定", "离开", "退出"], roi=(400, 350, 950, 620)):
                self.nav.tap_text(["确定", "离开", "退出"], roi=(400, 350, 950, 620), wait=1.0, img=pop, check_drift=False)

    def _exit_solo_save(self) -> bool:
        """从单人模式（庭院或「单局 尚未开始」佛堂）安全「暂时离开」（保进度退回雪落主页，绝不点「放弃本局」！）"""
        for _ in range(8):
            cur = self._capture_raw()
            txt = self.nav.vision.read_text_concat(cur)
            if "单人模式" in txt and "多人模式" in txt:
                return True
            if "返回佛堂" in txt:
                from nmd3.core.navigator import dismiss_snow_solo_statistics
                if dismiss_snow_solo_statistics(self.nav, cur):
                    continue
                # Never blindly click a generic X on an unverified result screen.
                self.nav.sleep(.6)
                continue
            if "拒绝" in txt and "同意" in txt:
                self.nav.tap(471, 525, wait=0.8, check_drift=False)
                continue
            if "点击任意位置关闭" in txt:
                self.nav.tap(640, 360, wait=0.8, check_drift=False)
                continue
            if "重置" in txt and "返回主界面" in txt:
                if not self.nav.tap_text(["返回主界面"], roi=(600, 610, 980, 715), wait=1.8, img=cur, check_drift=False):
                    self.nav.tap(786, 667, wait=1.8, check_drift=False)
                continue
            if "确认选择流派" in txt or "未拾取的奖励" in txt:
                x_pos = self.nav._find_close_x(cur, roi=(760, 180, 960, 290)) if hasattr(self.nav, "_find_close_x") else None
                tx, ty = x_pos or (888, 226)
                self.nav.tap(tx, ty, wait=1.0, check_drift=False)
                continue
            if "挑战首领" in txt or "是否进入章节" in txt:
                if not self.nav.tap_text(["取消", "关闭"], roi=(320, 400, 660, 560), wait=0.9, img=cur, check_drift=False):
                    self.nav.tap(510, 466, wait=0.9, check_drift=False)
                continue
            if (
                any(k in txt for k in ("保留当前难度", "选择该难度", "切换难度"))
                or ("七剑修罗" in txt and ("选择" in txt or "冷血" in txt))
                or ("无外居合" in txt and "出战" in txt)
            ):
                x_pos = self.nav._find_close_x(cur) if hasattr(self.nav, "_find_close_x") else None
                tx, ty = x_pos or (1184, 106)
                self.nav.tap(tx, ty, wait=1.0, check_drift=False)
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
            if "战斗内用时" in txt or "尚未开始" in txt:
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
        for _ in range(6):
            cur = self._capture_raw()
            if hasattr(self.nav, "detect_page") and self.nav.detect_page(cur) == "home":
                return False
            txt = self.nav.vision.read_text_concat(cur)
            if self._is_snow_entry_home(cur):
                return True
            if "个人信息" in txt and any(k in txt for k in ("搭配", "作战小队", "录像收藏", "人气值")):
                x_p = self.nav._find_close_x(cur) if hasattr(self.nav, "_find_close_x") else None
                tx, ty = x_p or (1164, 92)
                self.nav.tap(tx, ty, wait=0.9, check_drift=False)
                continue
            if self._dismiss_multi_settlement(cur):
                continue
            if any(k in txt for k in ("战斗内用时", "尚未开始", "暂时离开", "已获得秘籍", "放弃精炼", "保留当前难度", "返回佛堂")):
                if self._exit_solo_save():
                    return True
                continue
            if self._is_multi_room(cur):
                self._exit_multi_room()
                continue
            from nmd3.core.navigator import snow_spectate_scoreboard_layout, dismiss_snow_spectate_board, snow_spectate_confirm_text, confirm_snow_spectate_leave
            if snow_spectate_scoreboard_layout(cur):
                dismiss_snow_spectate_board(self.nav,cur)
                continue
            if snow_spectate_confirm_text(txt):
                confirm_snow_spectate_leave(self.nav,cur,txt)
                continue
            if self._is_multi_lobby(cur):
                self.nav.tap(52,54,wait=1.1,check_drift=False)
                continue
            logger.warning("[雪落忍界] 未核验雪落主页/多人大厅/房间，等待新帧，不盲点。")
            self.nav.sleep(.7)
        return self._is_snow_entry_home(self._capture_raw())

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

    def _enter_multi_lobby(self, max_retries: int = 2) -> bool:
        """Only click a verified homepage. Pending teammate fights are deferred,
        not hammered with blind taps; run() revisits after solo dailies."""
        self._multi_pending = False
        self._event_ended = False
        for _ in range(max(1, int(max_retries))):
            cur = self._capture_raw()
            if self._dismiss_multi_settlement(cur):
                cur = self._capture_raw()
            if self._is_multi_lobby(cur):
                self._pending_multi_badge_consumed=False
                return True
            if not self._is_snow_entry_home(cur):
                return False
            if self._is_event_ended(cur):
                self._event_ended = True
                logger.info("[雪落多人] 检测到主页底部「活动已结束」，停止尝试进入多人大厅。")
                return False
            box = self.nav.vision.find_text(cur, "多人模式", roi=(600, 120, 1200, 620))
            if box is None or self._text_forbidden(box.text):
                return False
            self.nav.tap(box.cx, box.cy, wait=.45, check_drift=False)
            for _frame in range(3):
                after = self._capture_raw()
                if self._is_multi_lobby(after):
                    self._pending_multi_badge_consumed=False
                    return True
                if self._is_event_ended(after):
                    self._event_ended = True
                    logger.info("[雪落多人] 点击多人模式后核验到「活动已结束」，立即停止。")
                    return False
                after_txt = self._page_text(after)
                if "请等待战斗结束" in after_txt:
                    self._multi_pending = True
                    logger.info("[雪落多人] 队友尚未打完；暂缓多人，稍后复核累计伤害。")
                    return False
                self.nav.sleep(.45)
        after_end = self._capture_raw()
        if self._is_event_ended(after_end):
            self._event_ended = True
            logger.info("[雪落多人] 检测到「活动已结束」，不置为待复核。")
            return False
        if self._is_snow_entry_home(after_end):
            self._multi_pending=True
            logger.info("[雪落多人] 大厅入口暂未核验，保留待复核状态。")
        return False

    @staticmethod
    def _inspect_multi_milestone_slot(img, cx: int, cy: int = 188) -> Tuple[int, float]:
        """Inspect a multiplayer damage milestone icon box around (cx, cy).
        Returns (border_gold_px, core_brightness_v):
        - Claimed slot:   border_gold <= 65, core_v ~ 54  (dimmed dark snowflake)
        - Locked slot:    border_gold == 0,  core_v ~ 160 (bright snowflake, dark purple border)
        - Claimable slot: border_gold >= 600, core_v ~ 157 (bright golden glowing border!)
        """
        import cv2 as _cv2
        import numpy as _np
        if img is None or getattr(img, "size", 0) == 0:
            return 0, 0.0
        h_img, w_img = img.shape[:2]
        x1, x2 = max(0, cx - 40), min(w_img, cx + 40)
        y1, y2 = max(0, cy - 38), min(h_img, cy + 38)
        patch = img[y1:y2, x1:x2]
        if patch.shape[0] < 40 or patch.shape[1] < 40:
            return 0, 0.0
        hsv = _cv2.cvtColor(patch, _cv2.COLOR_BGR2HSV)
        ph, pw = hsv.shape[:2]
        mask = _np.ones((ph, pw), dtype=bool)
        mask[12:max(13, ph - 12), 12:max(13, pw - 12)] = False
        gold = (
            (hsv[:, :, 0] >= 12)
            & (hsv[:, :, 0] <= 38)
            & (hsv[:, :, 1] >= 70)
            & (hsv[:, :, 2] >= 180)
            & mask
        )
        core = hsv[12:max(13, ph - 12), 12:max(13, pw - 12), 2]
        return int(_np.count_nonzero(gold)), float(core.mean()) if core.size else 0.0

    def _locate_multi_milestone_slots(self, img) -> List[Tuple[float, int, int]]:
        """Locate all milestone reward slots dynamically via OCR ('100万'..'400万'), falling back to default 5 slots."""
        default_slots: List[Tuple[float, int, int]] = [
            (thr, rx, ry)
            for thr, (rx, ry) in zip((100.0, 150.0, 200.0, 300.0, 400.0), self.MULTI_REWARD_SLOTS)
        ]
        if img is None or not hasattr(self.nav.vision, "ocr"):
            return default_slots
        try:
            boxes = self.nav.vision.ocr(img, roi=(630, 215, 1145, 265))
        except Exception:
            boxes = []
        found: List[Tuple[float, int, int]] = []
        seen_thr = set()
        for b in boxes:
            m = re.search(r"(?<!\d)(\d{1,5}(?:\.\d+)?)\s*万", str(b.text or ""))
            if not m:
                continue
            val = float(m.group(1))
            if 10.0 <= val <= 10000.0 and val not in seen_thr:
                seen_thr.add(val)
                found.append((val, int(b.cx), 188))
        if len(found) >= 3:
            found.sort(key=lambda item: item[0])
            return found
        return default_slots

    def _claim_multi_milestones(self, cur_dmg: Optional[float]) -> int:
        """逐个精准领取多人模式累计伤害所有已解锁未领取档位奖励：
        - 按金框高亮 (border_gold>=240 & core_v>=95) + 伤害达标且未变暗 (cur_dmg>=thr & core_v>=95) 识别；
        - 每点一个档位立即点击居中「恭喜获得 → 确定 (640,645)」关闭弹窗，再核验该档位变暗后再领下一档，
          彻底杜绝连点 5 格时第一个弹窗挡住后续档位漏领的问题！
        """
        claimed = 0
        for _pass in range(2):
            lobby = self._capture_raw()
            if not self._is_multi_lobby(lobby):
                break
            slots = self._locate_multi_milestone_slots(lobby)
            pass_claimed = 0
            for thr, rx, ry in slots:
                cur_lob = self._capture_raw()
                if not self._is_multi_lobby(cur_lob):
                    # Close any stray reward popup before inspecting next slot
                    if not self.nav.tap_text(["确定", "确认"], roi=(100, 560, 1180, 718), wait=0.8, img=cur_lob, check_drift=False):
                        self.nav.dismiss_reward_popups(2)
                    cur_lob = self._capture_raw()
                    if not self._is_multi_lobby(cur_lob):
                        break
                gold_px, core_v = self._inspect_multi_milestone_slot(cur_lob, rx, ry)
                is_claimable = (
                    (gold_px >= 240 and core_v >= 95.0)
                    or (cur_dmg is not None and cur_dmg >= thr and core_v >= 95.0)
                )
                if not is_claimable:
                    continue
                logger.info(
                    "[雪落多人] 检测到未领取档位「%g万」(%d,%d, gold=%d, core_v=%.0f)，逐个点击领取...",
                    thr, rx, ry, gold_px, core_v,
                )
                self.nav.tap(rx, ry, wait=0.95, check_drift=False)
                after = self._capture_raw()
                after_txt = self._page_text(after)
                if "恭喜获得" in after_txt or "纯净雪花" in after_txt or not self._is_multi_lobby(after):
                    if not self.nav.tap_text(["确定", "确认"], roi=(100, 560, 1180, 718), wait=0.9, img=after, check_drift=False):
                        self.nav.tap(640, 645, wait=0.9, check_drift=False)
                    self.nav.dismiss_reward_popups(2)
                # Re-verify slot dimmed to claimed state
                chk_lob = self._capture_raw()
                after_gold, after_v = self._inspect_multi_milestone_slot(chk_lob, rx, ry)
                if after_v < 95.0 or after_gold < 180:
                    logger.info("[雪落多人] ✓ 档位「%g万」已核验领取成功 (core_v=%.0f -> %.0f)！", thr, core_v, after_v)
                    claimed += 1
                    pass_claimed += 1
                else:
                    logger.warning("[雪落多人] 档位「%g万」点击后未变暗 (gold=%d, core_v=%.0f)，稍后复核。", thr, after_gold, after_v)
            if pass_claimed == 0:
                break
        return claimed

    def _run_multi_boss_daily(self, max_matches: int, deadline: float) -> Tuple[int, bool, str]:
        """通用多人BOSS日常挑战流程：查伤害进度 -> 已满直接领奖秒退 -> 未满则进队/建房循环打满。"""
        # Persist verified counts across the pending teammate-settlement reentries.
        played = getattr(self, "_multi_played_this_run", 0)
        total_claimed_slots = getattr(self, "_multi_claimed_this_run", 0)
        if not self._enter_multi_lobby():
            return played, False, ("队友仍在战斗，等待多人伤害入账" if getattr(self, "_multi_pending", False) else "未能进入多人模式大厅")

        # 仅在当前未处于「日常挑战」（即看不到造成伤害进度）时才切左侧页签（OCR定位，不盲点！）
        lob0 = self._capture_raw()
        if "造成伤害" not in self._page_text(lob0):
            if not self.nav.tap_text(["日常挑战"], roi=(10, 120, 240, 520), wait=0.8, img=lob0, check_drift=False):
                self.nav.tap(*self.MULTI_DAILY_TAB, wait=0.8, check_drift=False)
        max_seconds = self._cfg_int("max_run_seconds", 360, 30, 600)
        room_wait_sec = 40
        while time.time() < deadline:
            self.nav.check_control()
            cur = self._capture_raw()
            # Clear any transient overlay sitting on top of Multi Lobby (accidental player 个人信息 modal,
            # delayed 挑战结束 settlement, reward popup, or friend invite) before checking lobby state!
            for _ov in range(3):
                cur_ov_txt = self._page_text(cur)
                if "拒绝" in cur_ov_txt and "同意" in cur_ov_txt:
                    self.nav.tap(471, 525, wait=0.8, check_drift=False)
                    cur = self._capture_raw()
                    continue
                if "个人信息" in cur_ov_txt and any(k in cur_ov_txt for k in ("搭配", "作战小队", "录像收藏", "人气值")):
                    x_p = self.nav._find_close_x(cur) if hasattr(self.nav, "_find_close_x") else None
                    tx, ty = x_p or (1164, 92)
                    logger.info("[雪落多人] 关闭误触的队员「个人信息」弹窗(%d,%d)...", tx, ty)
                    self.nav.tap(tx, ty, wait=0.9, check_drift=False)
                    cur = self._capture_raw()
                    continue
                if self._dismiss_multi_settlement(cur):
                    cur = self._capture_raw()
                    continue
                if any(k in cur_ov_txt for k in ("恭喜获得", "点击空白处", "点击屏幕继续")):
                    self.nav.dismiss_reward_popups(2)
                    cur = self._capture_raw()
                    continue
                break
            if not self._is_multi_lobby(cur):
                if self._is_multi_room(cur):
                    self._exit_multi_room()
                    cur = self._capture_raw()
                elif "多人模式" in self._page_text(cur):
                    # 提前退出观战结算后会落回雪落忍界主页，直接重进多人大厅复核伤害进度！
                    # 若已打满 max_matches 且队友仍在打何罗神（请等待战斗结束），短等后即可直接收尾不报错！
                    if not self._enter_multi_lobby():
                        if played > 0 and self._is_snow_entry_home(self._capture_raw()):
                            self._multi_pending = True
                        return played, False, (f"多人已结算 {played} 局，队友仍在战斗，待单人完成后复核" if getattr(self, "_multi_pending", False) else "多人大厅未核验")
                    cur = self._capture_raw()
                if not self._is_multi_lobby(cur) and hasattr(self.nav,"detect_page") and self.nav.detect_page(cur)=="home":
                    re_state,_=self._enter_event()
                    if re_state=="entered" and self._enter_multi_lobby():
                        cur=self._capture_raw()
                if not self._is_multi_lobby(cur):
                    logger.warning("[雪落多人] 多人大厅页面偏离: %s", self._page_text(cur)[:120])
                    return played, False, "多人大厅页面偏离，已停止"

            cur_txt = self.nav.vision.read_text_concat(cur, roi=(490, 135, 665, 270))
            # 紧裁剪到 100万~400万 文字行(y=224..268)，彻底避开上方奖励图标里的 x100/x200 数字！
            mile_txt = self.nav.vision.read_text_concat(cur, roi=(625, 224, 1155, 268))
            cur_dmg, max_target = self.parse_multi_damage_progress(cur_txt, mile_txt)
            logger.info("[雪落多人] 今日伤害进度: %s / %s 万 (raw=%r)", cur_dmg, max_target, cur_txt[:40])

            # 逐个精准领取所有已解锁未领的累计伤害档位奖励（每领一档立即点「确定」关闭恭喜获得并核验变暗！）
            claimed_slots = self._claim_multi_milestones(cur_dmg)
            if claimed_slots > 0:
                total_claimed_slots += claimed_slots
                self._multi_claimed_this_run = total_claimed_slots
                logger.info("[雪落多人] 本次共逐档核验领取 %d 个累计伤害奖励！", claimed_slots)

            if cur_dmg is not None and max_target is not None and cur_dmg >= max_target:
                verified = self._capture_raw()
                if not self._is_multi_lobby(verified) or any(self._inspect_multi_milestone_slot(verified, rx, ry)[1] >= 95.0 for _, rx, ry in self._locate_multi_milestone_slots(verified)):
                    logger.warning("[雪落多人] 伤害已满但仍有档位未核验变暗，继续复核领奖。")
                    self.nav.sleep(1.0)
                    continue
                claim_s = f"，逐档领奖 {total_claimed_slots} 项" if total_claimed_slots > 0 else ""
                return played, True, f"多人日常伤害已达标({cur_dmg:g}万/{max_target:g}万)，共打 {played} 局{claim_s}"

            if not self.auto_combat:
                dmg_s = f"{cur_dmg:g}万/{max_target:g}万" if (cur_dmg is not None and max_target is not None) else "未读出"
                return played, True, f"多人自动战斗未开启，仅巡检进度({dmg_s})"

            if played >= max_matches or time.time() >= deadline:
                dmg_s = f"{cur_dmg:g}万/{max_target:g}万" if (cur_dmg is not None and max_target is not None) else "未读出"
                return played, False, f"多人已结算 {played} 局，当前伤害{dmg_s}未核验达标，保留进度续做"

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
                    after_j = self._capture_raw()
                    after_j_txt = self._page_text(after_j)
                    if "个人信息" in after_j_txt and any(k in after_j_txt for k in ("搭配", "作战小队", "人气值")):
                        x_p = self.nav._find_close_x(after_j) if hasattr(self.nav, "_find_close_x") else None
                        tx, ty = x_p or (1164, 92)
                        logger.info("[雪落多人] 进队点击误触「个人信息」，关闭(%d,%d)后继续...", tx, ty)
                        self.nav.tap(tx, ty, wait=0.9, check_drift=False)
                        after_j = self._capture_raw()
                    if self._dismiss_multi_settlement(after_j):
                        after_j = self._capture_raw()
                    if self._is_multi_room(after_j):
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
            last_empty = None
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
                # Renew room wait for newly arrived teammates, not repeats of a static screen.
                empty_now = len(self.nav.vision.find_all_text(rimg, ["点击邀请好友"], roi=(260, 140, 1270, 575)))
                if last_empty is not None and empty_now < last_empty:
                    room_deadline = min(deadline, time.time() + room_wait_sec)
                last_empty = empty_now
                btn_roi = (920, 600, 1260, 710)
                gate_txt = self.nav.vision.read_text_concat(rimg, roi=btn_roi)
                need_more_players = any(k in gate_txt for k in ("至少需要", "人数不足", "队员未准备"))
                if (not need_more_players) and self.nav.vision.find_text(rimg, ["开始战斗", "开始挑战", "开始"], roi=btn_roi):
                    self.nav.tap_text(["开始战斗", "开始挑战", "开始"], roi=btn_roi, wait=2.0, img=rimg, check_drift=False)
                    chk_s = self._capture_raw()
                    if not self._is_multi_room(chk_s) and not self._is_multi_lobby(chk_s):
                        started_combat = True
                        break
                    self.nav.sleep(1.5)
                    continue
                rdy_box = self.nav.vision.find_text(rimg, ["准备"], roi=btn_roi)
                if (
                    rdy_box is not None
                    and "取消" not in (rdy_box.text or "")
                    and "已准备" not in (rdy_box.text or "")
                    and "取消准备" not in gate_txt
                ):
                    self.nav.tap(rdy_box.cx, rdy_box.cy, wait=1.2, check_drift=False)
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
            # 未核验结算时不能把战斗中的黄色按钮当奖励/退房按钮。
            # 只在确认回到已知结算或大厅后继续，不盲点游戏画面。
            if not settled:
                post_img=self._capture_raw()
                if self._dismiss_multi_settlement(post_img):
                    post_img=self._capture_raw()
                    if self._is_multi_lobby(post_img) or self._is_multi_room(post_img) or ("单人模式" in self._page_text(post_img) and "多人模式" in self._page_text(post_img)):
                        settled=True
                if not settled:
                    if self._is_multi_room(post_img):
                        self._exit_multi_room()
                    return played,False,"多人战斗未核验结算，保留进度并停止继续开局"
            self.nav.dismiss_reward_popups(2)
            # 若仍停在「挑战结束 / 点击此处返回」结算页，主动点返回回到多人大厅以便下一轮重检伤害进度
            post_img = self._capture_raw()
            if self._dismiss_multi_settlement(post_img):
                post_img = self._capture_raw()
            if settled:
                played += 1
                self._multi_played_this_run = played
                logger.info("[雪落多人] 第 %d 局结束，返回多人大厅复核今日累计伤害...", played)
        return played, False, f"多人已结算 {played} 局，伤害及累计奖励未核验完成"

    # Real talent-tree node positions and effects captured in the 2026-12-28
    # game UI; exact tooltip title and red-soul cost are rechecked before spending.
    SOLO_TALENT_PRIORITY = (
        ((762,444),"初级飞剑强化"), ((518,193),"武器强化"), ((518,77),"武器大师"),
        ((762,318),"飞剑控制专精"), ((762,77),"飞剑控制专精"),
        ((1080,193),"好运连连"), ((200,318),"中级生命强化"),
        ((200,77),"高级生命强化"), ((321,77),"防御大师"), ((321,318),"初级防御强化"),
        ((518,444),"飞镖球强化"), ((958,77),"精炼宗师"),
        ((958,444),"强效精炼"), ((1202,318),"恢复精炼"),
        ((200,444),"初级生命强化"), ((1080,318),"聚魂术"),
    )

    def _talent_soul_balance(self,img):
        txt=self.nav.vision.read_text_concat(img,roi=(1110,18,1224,68))
        m=re.search(r"\d+",txt)
        if not m:
            # Single red digit on black is too small for full-frame OCR (real 9-red-soul example).
            import cv2
            enlarged=cv2.resize(img[18:68,1110:1224],None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
            m=re.search(r"\d+",self.nav.vision.read_text_concat(enlarged))
        return int(m.group()) if m else None

    def _spend_solo_talents(self,img):
        """Spend only visible red-soul upgrades, verify balance drops exactly.
        No talent reset, no account currency, no blindly repeating taps."""
        import cv2
        import numpy as np
        count=0
        cur=img
        start=self._talent_soul_balance(cur)
        if start is None:return False
        for xy,title in self.SOLO_TALENT_PRIORITY:
            while True:
                self.nav.check_control()
                cur=self._capture_raw();before=self._talent_soul_balance(cur)
                if before is None:return False
                if before<=0:break
                page=self.nav.vision.read_text_concat(cur)
                if "重置" not in page or not any(k in page for k in ("重新开始","返回主界面")):return False
                # Dismiss tooltip and skip already-maxed nodes using the actual
                # level badge before opening the description.
                self.nav.tap(40,600,wait=.35,check_drift=False)
                cur=self._capture_raw();x,y=xy
                lev=self.nav.vision.read_text_concat(cur,roi=(x+8,y+10,min(1280,x+65),min(720,y+60)))
                lm=re.search(r"(\d+)\s*/\s*(\d+)",lev)
                if lm and int(lm.group(1))==int(lm.group(2)):break
                self.nav.tap(*xy,wait=.55,check_drift=False)
                cur=self._capture_raw();page=self.nav.vision.read_text_concat(cur)
                if title not in page or "已满级" in page:break
                btn=self.nav.vision.find_text(cur,"升级",roi=(220,130,1130,645))
                if btn is None:break
                cost_roi=(max(0,btn.cx-90),max(0,btn.cy-88),min(1280,btn.cx+90),max(1,btn.cy-22))
                cost_txt=self.nav.vision.read_text_concat(cur,roi=cost_roi)
                m=re.search(r"[xX×]\s*(\d+)",cost_txt)
                if not m:break
                cost=int(m.group(1));sub=cur[cost_roi[1]:cost_roi[3],cost_roi[0]:cost_roi[2]]
                h,s,v=cv2.split(cv2.cvtColor(sub,cv2.COLOR_BGR2HSV))
                red=np.count_nonzero(((h<12)|(h>168))&(s>100)&(v>100))
                if cost<=0 or cost>before or red<100 or self._text_forbidden(cost_txt):break
                self.nav.tap(btn.cx,btn.cy,wait=.8,check_drift=False)
                after=self._capture_raw();after_balance=self._talent_soul_balance(after)
                if after_balance is None or before-after_balance!=cost:
                    logger.warning("[雪落单人-天赋] %s升级未核验红魂扣除，停止重试",title)
                    return False
                count+=1
                logger.info("[雪落单人-天赋] %s升级核验成功，红魂 %d→%d",title,before,after_balance)
            if before==0:break
        self.nav.tap(40,600,wait=.3,check_drift=False)
        cur=self._capture_raw();left=self._talent_soul_balance(cur)
        logger.info("[雪落单人-天赋] 共升级%d次，红魂%s→%s",count,start,left)
        return left is not None

    @staticmethod
    def _hall_vase(img):
        import cv2
        # Match the distinctive golden lotus and teal vase neck, not brown scenery.
        t=_snow_hall_vase_template()
        if t is None:return None
        gray=cv2.cvtColor(img[275:480,:],cv2.COLOR_BGR2GRAY)
        _,score,_,loc=cv2.minMaxLoc(cv2.matchTemplate(gray,t,cv2.TM_CCOEFF_NORMED))
        return (loc[0]+t.shape[1]//2, min(550,loc[1]+275+t.shape[0]+55)) if score>=.74 else None

    @staticmethod
    def _hall_talent_altar(img):
        import cv2
        t=_snow_hall_altar_template()
        if t is None:return None
        gray=cv2.cvtColor(img[160:450,:],cv2.COLOR_BGR2GRAY)
        _,score,_,loc=cv2.minMaxLoc(cv2.matchTemplate(gray,t,cv2.TM_CCOEFF_NORMED))
        return (loc[0]+t.shape[1]//2,loc[1]+160+t.shape[0]//2) if score>=.80 else None

    def _select_initial_solo_relic(self,img):
        """The fresh-run 13-item initial relic chooser is not the four-slot
        compare panel. Evaluate sword-synergy candidates at their verified grid
        positions; choose one, never pay or reset talents."""
        candidates=[]
        for x,y in ((148,145),(580,145),(149,285),(443,286),(580,430),(148,576)):
            self.nav.tap(x,y,wait=.55,check_drift=False)
            cur=self._capture_raw();txt=self.nav.vision.read_text_concat(cur)
            if '选择为初始圣物' not in txt:return False
            # Right Core tab provides the effect of the initial equipped item.
            self.nav.tap(770,177,wait=.45,check_drift=False)
            cur=self._capture_raw();title=self.nav.vision.read_text_concat(cur,roi=(715,252,1150,313)).strip()
            desc=self.nav.vision.read_text_concat(cur,roi=(725,320,1140,510))
            if not title or not desc:continue
            white=desc.split('蓝色')[0]
            score=self._relic_effect_score(white,0,1.0)
            if any(k in white for k in ('飞剑','剑气','飞镖球')):score+=20
            candidates.append((score,x,y,title))
            logger.info('[雪落单人-佛堂] 初始圣物 %s 核心效果评分 %.1f',title,score)
        if not candidates:return False
        score,x,y,title=max(candidates,key=lambda a:a[0]);self.nav.tap(x,y,wait=.55,check_drift=False)
        cur=self._capture_raw();cur_txt=self.nav.vision.read_text_concat(cur)
        if '选择为初始圣物' not in cur_txt or title not in cur_txt:return False
        btn=self.nav.vision.find_text(cur,'选择为初始圣物',roi=(735,490,1140,600))
        if btn is None or self._text_forbidden(btn.text):return False
        self.nav.tap(btn.cx,btn.cy,wait=1.3,check_drift=False)
        after=self._capture_raw();success='选择为初始圣物' not in self.nav.vision.read_text_concat(after)
        if success:logger.info('[雪落单人-佛堂] 已核验选择初始圣物 %s',title)
        return success

    def _start_fresh_solo_from_buddha_hall(
        self,
        is_push_avatar_mode: bool,
        deadline: float,
    ) -> bool:
        """从单人模式新局初始房间「单局 尚未开始」（佛堂）出发进入第一幕（2026-12-26 实机全流程核验）：
        1) 关闭初始信件弹窗（点击任意位置关闭）；
        2) 沿石板地面向左行进（x=160, y=585），途经白莲神像「选择难度」：
           - 「完成每日任务」切换至最低「细雪 (1/5)」高效清怪；
           - 「闯关拿狂雪头像（一键挂机）」切换至已解锁最高难度「狂雪 (5/5)」；
        3) 继续向左至流派神像「七剑修罗」，优先选择「连击」（保留主动飞剑并缩短剑反冷却）；
        4) 走入最左侧龙纹大门「离开佛堂」正式进入第一幕（直到出现「战斗内用时」或战斗 HUD）。
        """
        diff_done = False
        sect_done = False
        diff_arrows_tried = 0
        walk_dir = "left"
        right_seek_steps = 0
        at_far_left = False
        gate_taps = 0
        prev_walk_img = None
        last_start_scroll = None
        drop = _SoloDrop()
        talent_done=False
        vase_attempted=False
        prep_seek=0
        target_diff = "狂雪" if is_push_avatar_mode else "细雪"
        sect_names = ("七剑修罗", "无量尊者", "三川苦寒", "神饮明王", "圣威怒雷", "三尸慈")

        for _step in range(72):
            if time.time() >= deadline:
                return False
            self.nav.check_control()
            img = self._capture_raw()
            if float(img.mean()) < 12.0 or float(img.std()) < 8.0:
                self.nav.sleep(1.1)
                continue
            if self.combat._has_bottom_run_controls(img):
                logger.info("[雪落单人-佛堂] 已离开佛堂并进入第一幕战斗！")
                return True
            txt = self.nav.vision.read_text_concat(img)
            if "选择为初始圣物" in txt:
                # Catalog only: do not change the user's persistent initial preference.
                self.nav.tap(1182,91,wait=.9,check_drift=False)
                continue
            if "战斗内用时" in txt:
                logger.info("[雪落单人-佛堂] 已离开佛堂并进入第一幕庭院！")
                return True
            if "单人模式" in txt and "多人模式" in txt:
                return False

            # Talent panel before the generic settlement close branch. Restart
            # returns to the birth point, so pickups/vase must be checked AGAIN.
            if "重置" in txt and ("重新开始" in txt or "返回主界面" in txt):
                ok=self._spend_solo_talents(img)
                if not ok:return False
                cur=self._capture_raw();exit_txt=self.nav.vision.read_text_concat(cur)
                if "重新开始" in exit_txt:
                    if not self.nav.tap_text(["重新开始"],roi=(670,625,925,710),wait=2.0,img=cur,check_drift=False):return False
                elif "返回主界面" in exit_txt:
                    if not self.nav.tap_text(["返回主界面"],roi=(670,625,925,710),wait=2.0,img=cur,check_drift=False):return False
                talent_done=True
                vase_attempted=False
                drop = _SoloDrop()
                prep_seek=0
                walk_dir="left"
                continue
            if "已获得秘籍" in txt and "核心" in txt:
                result=self._choose_solo_relic(img,txt)
                cur=self._capture_raw()
                if "已获得秘籍" in self.nav.vision.read_text_concat(cur):self.nav.tap(1160,108,wait=.9,check_drift=False)
                if result == "equipped":
                    drop = _SoloDrop()
                else:
                    drop.compared(result)
                if result=="unverified":return False
                continue
            if "选择精炼圣物的属性" in txt or "放弃精炼" in txt:
                self.nav.tap(755,380,wait=1.3,check_drift=False)
                after_txt = self.nav.vision.read_text_concat(self._capture_raw())
                if "选择精炼圣物的属性" in after_txt or "放弃精炼" in after_txt:
                    return False
                drop = _SoloDrop()
                continue

            # 0. Reject stray invite / close tutorial letter / close accidental Build or Character modal
            #    MUST run BEFORE "尚未开始" ground/walk loop so popups never get shadowed!
            if "拒绝" in txt and "同意" in txt:
                self.nav.tap(471, 525, wait=0.8, check_drift=False)
                continue
            if "点击任意位置关闭" in txt:
                logger.info("[雪落单人-佛堂] 关闭初始信件提示...")
                self.nav.tap(640, 360, wait=0.9, check_drift=False)
                continue
            if "重置" in txt and "返回主界面" in txt:
                logger.info("[雪落单人-佛堂] 检测到单人天赋树结算页，点击「返回主界面」(786,667)返回佛堂...")
                if not self.nav.tap_text(["返回主界面"], roi=(600, 610, 980, 715), wait=1.8, img=img, check_drift=False):
                    self.nav.tap(786, 667, wait=1.8, check_drift=False)
                continue
            if "已获得秘籍" in txt and "核心" in txt:
                self.nav.tap(1160, 108, wait=0.9, check_drift=False)
                continue
            if "无外居合" in txt and "出战" in txt:
                x_c = self.nav._find_close_x(img) if hasattr(self.nav, "_find_close_x") else None
                tx, ty = x_c or (1184, 106)
                self.nav.tap(tx, ty, wait=0.9, check_drift=False)
                continue
            if "选择秘籍" in txt and "确认领悟" in txt:
                self._select_solo_tome(img)
                continue
            if any(k in txt for k in ("选择一项增益", "选择祝福")):
                xy, desc = self.combat.pick_roguelike_buff(img, self.nav.vision)
                if not desc.startswith("未渲染"):
                    self.nav.tap(*xy, wait=1.2, check_drift=False)
                else:
                    self.nav.sleep(.5)
                continue

            # 0b. Sect confirmation popup ('确认选择流派' -> tap '确认选择' (640, 466)!)
            if "确认选择流派" in txt or ("确定选择" in txt and "不可更换流派" in txt):
                logger.info("[雪落单人-佛堂] 检测到「确认选择流派」二次确认框，点击「确认选择」(640,466)...")
                if not self.nav.tap_text(["确认选择", "确定"], roi=(420, 400, 860, 530), wait=1.5, img=img, check_drift=False):
                    self.nav.tap(640, 466, wait=1.5, check_drift=False)
                continue

            if "尚未开始" in txt:
                state = drop.act(self.nav, img, _snow_ground_action_pair(img))
                if state == "stuck":
                    return False
                if state == "wait":
                    continue
                scroll=_snow_ground_scroll(img)
                if scroll and scroll!=last_start_scroll:
                    last_start_scroll=scroll
                    self.nav.tap(*scroll,wait=1.4,check_drift=False)
                    continue
                if not vase_attempted:
                    vase=self._hall_vase(img)
                    if vase:
                        self.nav.tap(*vase,wait=1.4,check_drift=False)
                        vase_attempted=True
                        logger.info("[雪落单人-佛堂] 已点击青金花瓶收取幽冥之魂")
                        continue
                if not talent_done:
                    tb=self.nav.vision.find_text(img,"强化天赋",roi=(0,125,1280,450))
                    if tb:
                        self.nav.tap(tb.cx,tb.cy+25,wait=2.0,check_drift=False)
                        continue
                    altar=self._hall_talent_altar(img)
                    if altar:
                        self.nav.tap(altar[0],580,wait=1.3,check_drift=False)
                        continue
                    # Birth bed lies to the right of the talent altar. Walk
                    # left first; if we've reached the difficulty shrine, seek
                    # right back toward the birth room, never enter the gate.
                    if "选择难度" in txt or any(k in txt for k in sect_names):walk_dir="right"
                    prep_seek+=1
                    if prep_seek<=18:
                        self.nav.tap(1130 if walk_dir=="right" else 160,585,wait=1.5,check_drift=False)
                        continue
                    logger.warning("[雪落单人-佛堂] 天赋入口尚未核验，本次保留进度")
                    return False
                    self.nav.tap(640, 466, wait=1.5, check_drift=False)
                sect_done = True
                walk_dir = "left"
                prev_walk_img = None
                continue

            # 1. Difficulty Select Modal (白莲神像 -> 细雪/中雪/大雪/虐雪/狂雪)
            if (
                any(k in txt for k in ("保留当前难度", "选择该难度", "切换难度"))
                or (
                    any(d in txt for d in ("细雪", "中雪", "大雪", "虐雪", "狂雪"))
                    and re.search(r"[1-5]\s*/\s*5", txt)
                )
            ):
                hdr_txt = self.nav.vision.read_text_concat(img, roi=(420, 70, 860, 175))
                idx_txt = self.nav.vision.read_text_concat(img, roi=(540, 630, 740, 705))
                m_idx = re.search(r"([1-5])\s*/\s*5", idx_txt or txt)
                cur_idx = int(m_idx.group(1)) if m_idx else 0
                reached_target = (
                    (target_diff in hdr_txt)
                    or (not is_push_avatar_mode and cur_idx == 1)
                    or (is_push_avatar_mode and cur_idx == 5)
                    or diff_arrows_tried >= 5
                )
                if reached_target:
                    logger.info(
                        "[雪落单人-佛堂] 确认难度「%s」(index=%s/5)，点击下方确认按钮(641,605)...",
                        hdr_txt.strip() or target_diff,
                        cur_idx or "?",
                    )
                    if not self.nav.tap_text(
                        ["选择该难度", "切换难度", "保留当前难度", "确定", "确认"],
                        roi=(420, 540, 860, 660),
                        wait=1.1,
                        img=img,
                        check_drift=False,
                    ):
                        self.nav.tap(641, 605, wait=1.1, check_drift=False)
                    diff_done = True
                    walk_dir = "left"
                    prev_walk_img = None
                    # Close if confirm kept modal open
                    chk_d = self._capture_raw()
                    if any(k in self.nav.vision.read_text_concat(chk_d) for k in ("保留当前难度", "选择该难度", "切换难度")):
                        x_d = self.nav._find_close_x(chk_d) if hasattr(self.nav, "_find_close_x") else None
                        tx, ty = x_d or (1184, 106)
                        self.nav.tap(tx, ty, wait=0.9, check_drift=False)
                else:
                    arrow_x = 1228 if is_push_avatar_mode else 52
                    logger.info(
                        "[雪落单人-佛堂] 当前难度「%s」(%s/5)，点击%s箭头(%d,388)切向「%s」...",
                        hdr_txt.strip(),
                        cur_idx or "?",
                        "右" if is_push_avatar_mode else "左",
                        arrow_x,
                        target_diff,
                    )
                    self.nav.tap(arrow_x, 388, wait=0.9, check_drift=False)
                    diff_arrows_tried += 1
                    after_ar = self._capture_raw()
                    after_hdr = self.nav.vision.read_text_concat(after_ar, roi=(420, 70, 860, 175))
                    after_idx_txt = self.nav.vision.read_text_concat(after_ar, roi=(540, 630, 740, 705))
                    m_after_idx = re.search(r"([1-5])\s*/\s*5", after_idx_txt)
                    after_idx = int(m_after_idx.group(1)) if m_after_idx else 0
                    if after_hdr.strip() == hdr_txt.strip() and after_idx == cur_idx:
                        # Reached unlocked boundary (e.g. player hasn't unlocked 狂雪 yet -> lock highest unlocked!)
                        diff_arrows_tried = 5
                continue

            # 2. Sect Modal (流派神像「七剑修罗」: 优先上方「连击」保留主动飞剑+减剑反CD!)
            if (
                ("连击" in txt and "无影" in txt)
                or (any(sn in txt for sn in sect_names) and "选择" in txt and "尚未开始" not in txt)
                or ("被动" in txt and "选择" in txt and "尚未开始" not in txt)
            ):
                sel_boxes = self.nav.vision.find_all_text(img, ["选择"], roi=(760, 290, 1080, 620))
                sel_boxes.sort(key=lambda b: b.cy)
                if sel_boxes:
                    pick = sel_boxes[0]  # 上方分支「连击」
                    logger.info("[雪落单人-佛堂] 选择流派分支「连击」(%d,%d)...", pick.cx, pick.cy)
                    self.nav.tap(pick.cx, pick.cy, wait=1.3, check_drift=False)
                else:
                    self.nav.tap(917, 361, wait=1.3, check_drift=False)
                # Next iteration immediately catches '确认选择流派' -> '确认选择' (or if already chosen, closes)!
                chk_s = self._capture_raw()
                chk_s_txt = self.nav.vision.read_text_concat(chk_s)
                if "确认选择流派" in chk_s_txt or "确认选择" in chk_s_txt:
                    continue
                sect_done = True
                walk_dir = "left"
                if "尚未开始" not in chk_s_txt and "战斗内用时" not in chk_s_txt:
                    x_s = self.nav._find_close_x(chk_s) if hasattr(self.nav, "_find_close_x") else None
                    tx, ty = x_s or (1184, 106)
                    self.nav.tap(tx, ty, wait=0.9, check_drift=False)
                continue

            # 3. Leave-hall confirm modal (if any)
            if any(k in txt for k in ("离开佛堂", "开始冒险", "开始挑战", "出发")) and any(
                k in txt for k in ("确定", "确认", "进入", "出发")
            ) and "需要先选择" not in txt:
                self.nav.tap_text(["确定", "确认", "进入", "出发"], roi=(320, 380, 960, 660), wait=2.2, img=img, check_drift=False)
                continue

            # 4. Inside 佛堂 ('尚未开始')
            if "尚未开始" in txt:
                # 4a. White Lotus Goddess ('选择难度') visible -> open & set target difficulty
                if not diff_done:
                    db = self.nav.vision.find_text(img, "选择难度", roi=(60, 120, 1220, 480))
                    if db is not None:
                        logger.info("[雪落单人-佛堂] 发现白莲神像「选择难度」(%d,%d)，打开调整难度...", db.cx, db.cy)
                        self.nav.tap(db.cx, db.cy, wait=1.4, check_drift=False)
                        continue

                # 4a2. Spawned west of 白莲神像 (already at sect statues / far-left gate before setting difficulty!):
                #      walk RIGHT up to 6 steps to visit 白莲神像 first so daily mode ALWAYS switches down to 细雪!
                if (
                    not diff_done
                    and walk_dir == "left"
                    and right_seek_steps == 0
                    and (
                        any(sn in txt for sn in sect_names)
                        or any(k in txt for k in ("在出发前", "选择想要使用的流派", "需要先选择", "离开佛堂"))
                    )
                ):
                    logger.info("[雪落单人-佛堂] 出生在流派区/大门侧，先向右寻白莲神像确认难度「%s」...", target_diff)
                    walk_dir = "right"
                    prev_walk_img = None

                # 4b. Sect statue ('七剑修罗' or other sect statue) visible -> open & pick (once difficulty is set!)
                if diff_done and not sect_done:
                    sb = self.nav.vision.find_text(img, list(sect_names), roi=(60, 120, 1220, 480))
                    if sb is not None:
                        logger.info("[雪落单人-佛堂] 发现流派神像「%s」(%d,%d)，打开选择流派...", sb.text, sb.cx, sb.cy)
                        self.nav.tap(sb.cx, sb.cy, wait=1.4, check_drift=False)
                        continue

                # 4c. Reached far-left NPC hint WITHOUT picking sect yet (and difficulty already set)!
                if diff_done and (not sect_done) and any(k in txt for k in ("在出发前", "选择想要使用的流派", "需要先选择", "离开佛堂")):
                    logger.info("[雪落单人-佛堂] 已到最左侧大门但尚未选流派，向右退一步至七剑修罗神像(980,585)...")
                    self.nav.tap(980, 585, wait=2.2, check_drift=False)
                    at_far_left = False
                    prev_walk_img = None
                    continue

                # 4d. Sect chosen & reached far-left Dragon Gate -> tap gate/left edge to leave 佛堂!
                if sect_done and (at_far_left or any(k in txt for k in ("在出发前", "选择想要使用的流派", "离开佛堂"))):
                    gate_taps += 1
                    gx, gy = ((175, 455) if gate_taps % 2 == 1 else (60, 585))
                    logger.info("[雪落单人-佛堂] 流派已选定，尝试进入最左侧龙门出口(%d,%d)（第%d次）...", gx, gy, gate_taps)
                    self.nav.tap(gx, gy, wait=2.5, check_drift=False)
                    if gate_taps >= 6:
                        return False
                    continue

                # 4e. Walk along stone floor (right to find 白莲神像 if spawned west, otherwise left toward gate!)
                if walk_dir == "right":
                    right_seek_steps += 1
                    # If we already passed 白莲神像 into the right bed/Buddha area or tried 6 steps, resume left!
                    if right_seek_steps > 6 or any(k in txt for k in ("强化天赋", "圣物图鉴", "选择角色")):
                        walk_dir = "left"
                        prev_walk_img = None
                        if right_seek_steps > 6:
                            diff_done = True  # Give up seeking diff and proceed cleanly to sect + gate
                        continue
                    prev_walk_img = img
                    self.nav.tap(1130, 585, wait=2.1, check_drift=False)
                    continue

                if prev_walk_img is not None and self.nav.vision.screen_diff(prev_walk_img, img) < 1.2:
                    at_far_left = True
                    if not sect_done:
                        logger.info("[雪落单人-佛堂] 已抵最左端但未见流派提示，右移寻找七剑修罗神像(980,585)...")
                        self.nav.tap(980, 585, wait=2.2, check_drift=False)
                        at_far_left = False
                        prev_walk_img = None
                    continue
                prev_walk_img = img
                self.nav.tap(150, 585, wait=2.1, check_drift=False)
                continue

            self.nav.sleep(1.0)

        return False

    @staticmethod
    def _solo_tome_confirm_enabled(img):
        import cv2
        import numpy as np
        h, s, v = cv2.split(cv2.cvtColor(img[658:699,680:870],cv2.COLOR_BGR2HSV))
        return np.count_nonzero((h>=12)&(h<=40)&(s>=40)&(v>=170)) >= 1000

    def _select_solo_tome(self, img):
        """Solo uses a separate card-select, then 确认领悟. Never click 刷新候选.
        Confirm completion from a new frame, not by counting taps."""
        import cv2
        import numpy as np
        h,s,v = cv2.split(cv2.cvtColor(img[40:62,110:360],cv2.COLOR_BGR2HSV))
        hp = float(np.mean(np.any(((h<=8)|(h>=170))&(s>70)&(v>22),axis=0)))
        scored=[]
        for x in (313,640,967):
            txt=self.nav.vision.read_text_concat(img,roi=(x-145,355,x+145,525)).replace(" ", "")
            if len(re.findall(r"[一-龥]",txt))<5:
                continue
            score=0
            if any(k in txt for k in ("敌人受到的伤害", "使敌人受到", "使其受到的伤害", "易伤", "忍术能量", "忍术伤害", "攻击加成", "所有伤害")): score+=65
            if any(k in txt for k in ("飞剑", "飞镖球", "剑反")): score+=25
            if any(k in txt for k in ("回复", "恢复", "吸血", "治疗")): score+=85 if hp<.55 else 22
            if any(k in txt for k in ("护盾", "减伤")): score+=30 if hp<.55 else 10
            if any(k in txt for k in ("武器伤害", "攻击", "冷却", "暴击", "固定伤害")): score+=25
            if any(k in txt for k in ("走火入魔", "扣除生命", "损失生命", "生命上限-")): score-=300
            if "每少装备" in txt or "裸衣" in txt: score-=80  # 四槽装满的构筑不适合空槽增伤
            scored.append((score,x,txt))
        if not scored:
            return False
        score,x,txt=max(scored,key=lambda a:a[0])
        logger.info("[雪落单人] 选择秘籍(%d,380) 分=%d HP约%.0f%%: %s",x,score,hp*100,txt[:50])
        self.nav.tap(x,380,wait=.8,check_drift=False)
        cur=self._capture_raw()
        cur_txt=self.nav.vision.read_text_concat(cur)
        if "选择秘籍" not in cur_txt or "确认领悟" not in cur_txt:
            return "选择秘籍" not in cur_txt and "战斗内用时" in cur_txt
        if not self._solo_tome_confirm_enabled(cur):
            return False
        button=self.nav.vision.find_text(cur,"确认领悟",roi=(660,640,900,718))
        if button is None:
            return False
        self.nav.tap(button.cx,button.cy,wait=1.5,check_drift=False)
        after=self._capture_raw()
        after_txt=self.nav.vision.read_text_concat(after)
        success="选择秘籍" not in after_txt and ("战斗内用时" in after_txt or "恭喜获得" in after_txt)
        if success: logger.info("[雪落单人] 已核验确认领悟完成。")
        return success

    @staticmethod
    def _relic_rarity(img, x1, x2):
        import cv2
        import numpy as np
        hsv = cv2.cvtColor(img[135:188, x1:x2], cv2.COLOR_BGR2HSV)
        h, sat, v = cv2.split(hsv)
        vivid = (sat > 120) & (v > 145)
        ranks = [(h>=38)&(h<=85), (h>85)&(h<=125), (h>125)&(h<=165), (h>=5)&(h<=32)]
        counts = [int(np.count_nonzero(vivid & mask)) for mask in ranks]
        return 1+int(np.argmax(counts)) if max(counts)>50 else 0

    @staticmethod
    def _relic_self_damage_penalty(text):
        t=re.sub(r"\s+","",text)
        # Enemy vulnerability is beneficial; the same words applied to self
        # are dangerous (e.g. 憎恶之心/敏捷 white = +100% damage received).
        vals=re.findall(r"(?<!敌人)(?<!敌方)(?<!使其)受到(?:的)?伤害(?:提升|提高|增加|\+)(\d+(?:\.\d+)?)%",t)
        return max([float(v) for v in vals],default=0.)

    @staticmethod
    def _relic_effect_score(text, rank=0, hp=1.0):
        text=re.sub(r"\s+","",text)
        score=rank*12
        for words, weight in ((('敌人受到的伤害','易伤','全体敌人'),40), (('忍术能量','怒气'),38), (('飞剑','剑反'),28), (('忍术伤害','所有伤害','攻击力','攻击加成','武器伤害'),30), (('冷却','减少CD','冷却时间'),20), (('固定伤害','暴击','额外伤害'),18), (('回复','恢复','回血','吸血'),42 if hp<.55 else 13), (('护盾','减伤','受到的伤害降低'),32 if '飞剑' in text or hp<.55 else 12)):
            if any(w in text for w in words): score+=weight
        if "每0.5秒" in text and any(k in text for k in ('每枚','追加','叠加')):score+=20
        vals=[float(v) for v in re.findall(r"(\d+(?:\.\d+)?)\s*%",text)]
        if vals: score+=min(25,max(vals)*.2)
        score-=SnowRealmDailyTask._relic_self_damage_penalty(text)*(1.7 if hp<.55 else 1.2)
        if any(w in text for w in ('走火入魔','生命上限-','扣除生命','流失生命','每秒损失生命')):score-=100
        return score

    def _choose_solo_relic(self,img,txt):
        """Evaluate all four *actual* slot effects; any empty slot outranks refinement.
        Returns 'equipped', 'refine', or 'unverified'. No slot is ever unloaded."""
        cur=img
        hp_match=re.search(r"(\d+)\s*/\s*(\d+)",txt)
        hp=int(hp_match.group(1))/max(1,int(hp_match.group(2))) if hp_match else 1.
        slots=[]
        for name,y in (("核心",164),("力量",285),("敏捷",405),("功效",525)):
            self.nav.tap(155,y,wait=.65,check_drift=False)
            cur=self._capture_raw()
            page=self.nav.vision.read_text_concat(cur)
            if "已获得秘籍" not in page or "核心" not in page:
                return "unverified"
            old_title=self.nav.vision.read_text_concat(cur,roi=(300,135,650,188)).strip()
            new_title=self.nav.vision.read_text_concat(cur,roi=(725,135,1080,188)).strip()
            old_txt=self.nav.vision.read_text_concat(cur,roi=(300,130,650,560))
            new_txt=self.nav.vision.read_text_concat(cur,roi=(725,130,1080,560))
            if not new_title or "未选择" in new_title or "未装备" in new_title or "卸下" in page:
                return "unverified"
            empty="未装备" in old_title or "尚未装备圣物" in old_txt
            old_score=self._relic_effect_score(old_txt,self._relic_rarity(cur,300,650),hp)
            new_score=self._relic_effect_score(new_txt,self._relic_rarity(cur,725,1080),hp)
            danger=self._relic_self_damage_penalty(new_txt)>=50
            # An unsafe item must not become a replacement candidate just
            # because its summed positive buzzwords outweigh self-damage.
            if not danger:
                slots.append((empty,new_score if empty else new_score-old_score,name,y,new_title,old_title))
            logger.info("[雪落单人] 圣物%s槽: %s → %s，收益 %.1f，空位=%s",name,old_title,new_title,new_score if empty else new_score-old_score,empty)
        if not slots:
            return "refine"
        empty,delta,name,y,new_title,old_title=max(slots,key=lambda v:(v[0],v[1]))
        if not empty and delta<5:
            return "refine"
        self.nav.tap(155,y,wait=.65,check_drift=False)
        cur=self._capture_raw()
        current_title=self.nav.vision.read_text_concat(cur,roi=(300,135,650,188)).strip()
        candidate=self.nav.vision.read_text_concat(cur,roi=(725,135,1080,188)).strip()
        page=self.nav.vision.read_text_concat(cur)
        if candidate!=new_title or current_title!=old_title or "已获得秘籍" not in page or "卸下" in page:
            return "unverified"
        # Actual left-arrow compare panel, verified candidate and chosen slot. Gold circle is equip/replace, never unload.
        self.nav.tap(1150,547,wait=1.3,check_drift=False)
        after=self._capture_raw()
        after_txt=self.nav.vision.read_text_concat(after)
        after_title=self.nav.vision.read_text_concat(after,roi=(300,135,650,188)).strip()
        if ("已获得秘籍" in after_txt and after_title==new_title) or ("战斗内用时" in after_txt and "已获得秘籍" not in after_txt and _snow_ground_action_pair(after) is None):
            logger.info("[雪落单人] 已核验装备 %s 到%s槽（空位=%s）",new_title,name,empty)
            return "equipped"
        return "unverified"

    @staticmethod
    def _solo_ground_actions(img):
        """Find actual refine/pickup bubbles as a pair (same height, ~100px apart).
        Use local icon templates cropped from real courtyard frames; dark scenery
        and colored portals alone are never a pickup signal."""
        return _snow_ground_action_pair(img)

    @staticmethod
    def _solo_ice_portal(img):
        """Bright transparent blue portal after the healing statue (no black core).

        Live before/after frames: old dark-core count was only 1340–1437,
        so the old detector ignored it. The left cyan/white circular arc,
        contrasted against a darker interior, is the actual portal evidence.
        """
        if img is None or img.shape[0]<580 or img.shape[1]<1280:return None
        import numpy as np,cv2
        patch=img[270:580,1050:1280]
        h,s,v=cv2.split(cv2.cvtColor(patch,cv2.COLOR_BGR2HSV))
        bright=(v>=220)&((s<=80)|((h>=75)&(h<=105)&(s>=70)))
        yy,xx=np.ogrid[270:580,1050:1280]
        for cx in (1227,1215,1240):
            for cy in (420,410,430):
                rr=(xx-cx)**2+(yy-cy)**2
                ang=(np.degrees(np.arctan2(yy-cy,xx-cx))+360)%360
                arc=(rr>=118**2)&(rr<=136**2)
                # Require all four contiguous sectors on the central left arc (150..210°).
                ratios=[]
                for a in (150,165,180,195):
                    m=arc&(ang>=a)&(ang<a+15)
                    ratios.append(np.count_nonzero(bright&m)/max(1,np.count_nonzero(m)))
                inside=(rr>=93**2)&(rr<=108**2)&(ang>=150)&(ang<210)
                if min(ratios)>=.48 and np.mean(bright[inside])<=.25:
                    return (min(1245,cx),cy)
        return None

    @staticmethod
    @lru_cache(maxsize=1)
    def _solo_healing_shrine_template():
        import cv2
        return cv2.imread(str(Path(__file__).resolve().parents[2]/"assets"/"templates"/"snow_healing_shrine.png"),cv2.IMREAD_GRAYSCALE)

    @classmethod
    def _solo_healing_shrine(cls,img):
        """Actual two cyan flames statue, distinct from the gold lotus urn."""
        import cv2,numpy as np
        t=cls._solo_healing_shrine_template()
        if t is None or img is None:return None
        patch=img[270:580,600:1100]
        if patch.shape[0]<t.shape[0] or patch.shape[1]<t.shape[1]:return None
        gray=cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY)
        _,score,_,xy=cv2.minMaxLoc(cv2.matchTemplate(gray,t,cv2.TM_CCOEFF_NORMED))
        if score<.82:return None
        x,y=600+xy[0]+t.shape[1]//2,270+xy[1]+t.shape[0]//2
        return (x,min(520,y+60))

    @staticmethod
    def _solo_portal_priority(kind, has_monster, x, need_monsters, need_relics):
        """Choose the cheapest route satisfying the remaining daily deficits.

        Local successful fights/equips guide route choice only; final progress
        is re-read from the actual daily panel before marking completion.
        """
        if need_monsters and not need_relics:
            rank={"战斗":0,"精英":1,"幽冥":2,"圣物":3,"秘籍":4,"首领":5,"事件":6,"商店":7}
            return (0 if has_monster else 1,rank.get(kind,9),x)
        rank={"圣物":0,"秘籍":1,"幽冥":2,"战斗":3,"精英":4,"首领":5,"事件":6,"商店":7}
        if need_monsters and need_relics:
            return (0 if kind=="圣物" and has_monster else 1 if kind=="圣物" else 2 if has_monster else 3,rank.get(kind,9),x)
        # If only relics remain, avoid a boss attached to an otherwise available chest.
        return (rank.get(kind,9),1 if has_monster else 0,x)

    def _run_solo_roguelike_daily(
        self,
        max_rooms: int,
        deadline: float,
        incomplete_daily: List[Tuple[str, int, int]],
    ) -> Tuple[int, bool, str]:
        """暖雪/雪落单人肉鸽日常流程（2026-12-26 实机全流程核验）：
        - 若所有单人每日任务已满且配置为「完成每日任务」直接秒退；
        - 支持「当前正在对局中」直进庭院，或从「单局 尚未开始」佛堂自动选难度(细雪/狂雪)+选流派(七剑修罗·连击)+走龙门开新局；
        - 庭院按缺项智能选门：仅缺杀怪时优先「战斗/精英/首领」，否则优先「圣物/秘籍」；
        - 宝箱房自动识别中央金色宝箱，比较四槽后决定装备或精炼，精炼不计入新装备；
        - 支持右侧无文字发光传送门与「挑战首领 / 进入战斗」弹窗；
        - 结束时通过「右上角≡ → 左上角≡ → 暂时离开」保进度安全退回主页。
        """
        snow_detail = ((self.cfg.get("parrot", {}) or {}).get("snow_detail", {}) or {})
        single_policy = str(snow_detail.get("single_mode", "完成每日任务") or "完成每日任务")
        is_push_avatar_mode = "狂雪" in single_policy or "闯关" in single_policy
        if not is_push_avatar_mode:
            status = self._solo_daily_status(incomplete_daily)
            if status == "done":
                return 0, True, "单人每日任务已全部达标，跳过单人模式"
            if status != "needs_work":
                return 0, False, "单人每日两项进度未完整核验，暂不进入单人模式"

        if not self.auto_combat:
            return 0, True, "单人模式自动战斗未开启，跳过"

        cur = self._capture_raw()
        box = self.nav.vision.find_text(cur, "单人模式", roi=(60, 120, 680, 700)) if self._is_snow_entry_home(cur) else None
        if box is not None and not self._text_forbidden(box.text):
            self.nav.tap(box.cx, box.cy, wait=2.5, check_drift=False)
        else:
            # A restarted worker can already be inside the solo hall. Its
            # explicit top-left solo HUD is stronger than a missing lobby button.
            entry_hud = self.nav.vision.read_text_concat(cur, roi=(100, 0, 430, 125))
            if "单局" not in entry_hud or "尚未开始" not in entry_hud:
                return 0, False, "未找到「单人模式」入口"
            logger.info("[雪落单人] 核验佛堂单局状态，继续已有新局准备。")

        rooms_done = 0
        combat_rooms_done = 0
        relics_got = 0
        max_run_sec = self._cfg_int("max_run_seconds", 240, 30, 600)
        missing_monsters = sum(max(0, g - c) for t, c, g in incomplete_daily if t == "怪物")
        missing_relics = sum(max(0, g - c) for t, c, g in incomplete_daily if t == "圣物")
        # 完成每日任务: 足够完成剩余怪物/圣物每日项（单局首房可能是宝箱/圣物，所以给足总房预算！）
        if is_push_avatar_mode:
            room_budget = max(8, min(24, max_rooms * 6))
        else:
            room_budget = max(6, min(16, max(max_rooms * 4, missing_monsters + missing_relics + 3)))
        stagnant = 0
        chest_taps = 0
        lotus_taps = 0
        courtyard_walks = 0
        last_portal_xy = None
        same_portal_taps = 0
        portal_transition_until = 0.0
        drop = _SoloDrop()
        loot_stuck = False
        scroll_attempts = 0
        missed_reward = 0
        tome_failures = 0
        dark_since = None
        # Room budget counts actual completed rooms, never UI polling frames.
        # The old room_budget*8 cap exhausted during real 30-40s cutscenes
        # and left the next boss running unattended (live 2026-12-28).
        while rooms_done < room_budget and time.time() < deadline:
            targets_met=False
            if (not is_push_avatar_mode) and incomplete_daily:
                monsters_ok = missing_monsters<=0 or combat_rooms_done>=missing_monsters
                relics_ok = missing_relics<=0 or relics_got>=missing_relics
                targets_met=monsters_ok and relics_ok and (combat_rooms_done>0 or relics_got>0)
            self.nav.check_control()
            img = self._capture_raw()
            # Ignore loading frames, but stop an actually frozen black screen
            # after the configured continuous no-progress budget, not a tap count.
            if float(img.mean()) < 12.0 or float(img.std()) < 8.0:
                dark_since = time.time() if dark_since is None else dark_since
                if time.time() - dark_since >= max_run_sec:
                    logger.warning("[雪落单人] 连续黑屏未核验进展，保留现场。")
                    return rooms_done, False, "单人加载画面未核验进展"
                self.nav.sleep(1.2)
                continue
            dark_since = None
            # A verified portal transition and both bright combat controls prove
            # the room is live: hand off immediately, rather than first running full-page OCR.
            fast_combat = time.time() < portal_transition_until and self.combat._has_bottom_run_controls(img)
            txt = "" if fast_combat else self.nav.vision.read_text_concat(img)

            if "选择为初始圣物" in txt:
                self.nav.tap(1182,91,wait=.9,check_drift=False)
                continue

            # 0. Reject any stray friend bounty invite popup
            if "拒绝" in txt and "同意" in txt:
                self.nav.tap(471, 525, wait=0.8, check_drift=False)
                continue

            # 0b. Fresh Solo Starting Hall ('单局 尚未开始' / 佛堂) or Post-Settlement Talent Tree ('重置'+'返回主界面')
            if "重置" in txt and "返回主界面" in txt:
                stagnant = 0
                logger.info("[雪落单人] 检测到单人天赋树结算页，点击「返回主界面」(786,667)...")
                if not self.nav.tap_text(["返回主界面"], roi=(600, 610, 980, 715), wait=2.0, img=img, check_drift=False):
                    self.nav.tap(786, 667, wait=2.0, check_drift=False)
                continue
            if (
                "尚未开始" in txt
                or "确认选择流派" in txt
                or any(k in txt for k in ("保留当前难度", "选择该难度", "切换难度"))
                or ("七剑修罗" in txt and ("选择" in txt or "冷血" in txt))
            ):
                stagnant = 0
                chest_taps = 0
                logger.info("[雪落单人] 检测到新局「单局 尚未开始」佛堂，自动选难度与流派后出发...")
                if not self._start_fresh_solo_from_buddha_hall(is_push_avatar_mode, deadline):
                    logger.warning("[雪落单人] 未能从佛堂成功出发，结束本次单人探索。")
                    break
                drop = _SoloDrop()
                missed_reward = scroll_attempts = 0
                continue

            # 0c. Accidental Solo-combat pause overlay ('▶ 回到游戏' only) -> tap center to resume fight!
            if "回到游戏" in txt and not any(k in txt for k in ("放弃本局", "暂时离开", "主界面")):
                logger.info("[雪落单人] 检测到单人战斗暂停遮罩「回到游戏」，点击中央(640,360)恢复战斗...")
                self.nav.tap(640, 360, wait=1.0, check_drift=False)
                continue

            # 1. Active Solo Combat HUD (OR Boss HP bar / running score banner) -> fight with Warm-Snow 飞剑+剑反+大招!
            if (
                self.combat._has_bottom_run_controls(img)
                or "得分奖励" in txt
                or (("Lv." in txt or "Lv" in txt) and re.search(r"x\d{1,2}", txt))
            ):
                stagnant = 0
                chest_taps = 0
                lotus_taps = 0
                courtyard_walks = 0
                portal_transition_until = 0.0
                logger.info("[雪落单人] 进入单人战斗房间，启动飞剑/剑反/全技能自动清怪...")
                settled = self.combat.run_until_settled(
                    mode="auto",
                    max_seconds=max_run_sec,
                    allow_free_relay=False,
                    allow_paid_relay=False,
                    label=f"雪落单人第{rooms_done + 1}房",
                    seasonal_event_combat=True,
                )
                if not settled:
                    return rooms_done, False, "单人战斗未结算，保留现场待续做"
                combat_rooms_done += 1
                rooms_done += 1
                # A new confirmed room may legitimately use the same portal coordinates.
                last_portal_xy=None
                same_portal_taps=0
                drop = _SoloDrop()
                missed_reward = scroll_attempts = 0
                continue

            # 2. Relic Refine attribute picker ('选择精炼圣物的属性') -> tap 攻击 (755, 380)!
            if "选择精炼圣物的属性" in txt or "放弃精炼" in txt:
                stagnant = 0
                chest_taps = 0
                logger.info("[雪落单人] 精炼圣物选择「攻击」(755, 380)（保留现有装备，精炼不计新装备）...")
                self.nav.tap(755, 380, wait=1.4, check_drift=False)
                after_refine = self._capture_raw()
                after_txt = self.nav.vision.read_text_concat(after_refine)
                if "选择精炼圣物的属性" not in after_txt and "放弃精炼" not in after_txt:
                    drop = _SoloDrop()
                    missed_reward = 0
                else:
                    self.nav.save_shot(after_refine, "snow_solo_refine_stuck", subfolder="errors")
                    loot_stuck = True
                    break
                continue

            # Solo tome screen differs from multiplayer; a card tap just selects it.
            if "选择秘籍" in txt and "确认领悟" in txt:
                if self._select_solo_tome(img):
                    tome_failures=0
                    scroll_attempts = 0
                    drop = _SoloDrop()
                    missed_reward=0
                    stagnant=0
                else:
                    tome_failures+=1
                    if tome_failures>=3:
                        self.nav.save_shot(self._capture_raw(),"snow_solo_tome_unverified",subfolder="errors")
                        break
                continue
            if any(k in txt for k in ("选择一项增益", "选择祝福")):
                pick_xy,pick_desc=self.combat.pick_roguelike_buff(img,self.nav.vision)
                if not pick_desc.startswith("未渲染"):
                    self.nav.tap(*pick_xy,wait=1.2,check_drift=False)
                else:
                    self.nav.sleep(.5)
                continue

            # Scan all slots before deciding: fill any empty slot, then optimize actual slot effects.
            if "已获得秘籍" in txt and "核心" in txt:
                result=self._choose_solo_relic(img,txt)
                after=self._capture_raw()
                after_txt=self.nav.vision.read_text_concat(after)
                if "已获得秘籍" in after_txt and "核心" in after_txt:
                    self.nav.tap(1160,108,wait=1.0,check_drift=False)
                if result=="equipped":
                    relics_got+=1
                    drop = _SoloDrop()
                    missed_reward=0
                else:
                    drop.compared(result)
                    if result == "unverified":
                        stagnant += 1
                        if stagnant >= 4:
                            loot_stuck = True
                            break
                continue

            # 4b. Explicit Boss / Next-Act / Unclaimed-Reward entry confirmation (MUST run BEFORE '战斗内用时'!)
            if "未拾取的奖励" in txt:
                portal_transition_until = 0.0
                logger.info("[雪落单人] 发现未拾取奖励，取消进门，返回地面拾取。")
                if not self.nav.tap_text(["取消", "返回"], roi=(330, 405, 680, 550), wait=1.2, img=img, check_drift=False):
                    self.nav.tap(510, 466, wait=1.2, check_drift=False)
                missed_reward += 1
                if missed_reward >= 5:
                    loot_stuck = True
                    break
                continue
            if "是否进入下一个地图" in txt or "继续前往" in txt:
                portal_transition_until = time.time() + 45.0
                if not self.nav.tap_text(["继续前往", "确定", "确认"], roi=(580, 410, 940, 540), wait=2.8, img=img, check_drift=False):
                    self.nav.sleep(.7)
                continue
            if any(k in txt for k in ("挑战首领", "是否进入章节", "进入下一幕", "进入战斗")):
                stagnant = 0
                same_portal_taps = 0
                portal_transition_until = time.time() + 45.0
                logger.info("[雪落单人] 确认进入首领/下一幕战斗弹窗...")
                if not self.nav.tap_text(["进入战斗", "进入下一幕", "确定", "确认"], roi=(280, 380, 1020, 680), wait=2.2, img=img, check_drift=False):
                    self.nav.tap(641, 466, wait=2.2, check_drift=False)
                continue

            # 5. Other standalone Solo start/difficulty confirmation screen (not yet inside courtyard)
            if "战斗内用时" not in txt and any(k in txt for k in ("开始挑战", "开始冒险", "开始游戏", "出发")):
                stagnant = 0
                if not self.nav.tap_text(["开始挑战", "开始冒险", "开始游戏", "确认", "确定", "进入", "出发"], roi=(200, 440, 1220, 710), wait=2.0, img=img, check_drift=False):
                    self.nav.sleep(1.2)
                continue

            # 6. Solo Courtyard ('战斗内用时')
            if "战斗内用时" in txt:
                # 6a. Dynamically detect glowing ground relic + left mortar refine bubble at ANY horizontal position
                #     (live-verified on 18_solo_chest_opened.png@(505,540), 41_solo_chest_1.png@(625,495) & Lotus drops!):
                import cv2 as _cv2
                import numpy as _np
                state = drop.act(self.nav, img, self._solo_ground_actions(img))
                if state == "stuck":
                    loot_stuck = True
                    break
                if state == "wait":
                    continue
                scroll = _snow_ground_scroll(img)
                if scroll:
                    scroll_attempts += 1
                    if scroll_attempts > 4:
                        self.nav.save_shot(img, "snow_solo_scroll_stuck", subfolder="errors")
                        loot_stuck = True
                        break
                    logger.info("[雪落单人] 识别地面秘籍卷，前往拾取 %s", scroll)
                    self.nav.tap(*scroll, wait=1.6, check_drift=False)
                    continue
                if missed_reward:
                    # Sweep floor, not the portal labels; walking makes the
                    # contextual pickup bubbles appear when near the object.
                    x = (235, 1040, 580, 850)[(missed_reward - 1) % 4]
                    self.nav.tap(x, 610, wait=1.9, check_drift=False)
                    missed_reward += 1
                    if missed_reward >= 5:
                        loot_stuck = True
                        break
                    continue

                # 6c. Golden treasure chest at center (calibrated: chest=7477 vs empty snow=518!)
                ch_hsv = _cv2.cvtColor(img[480:575, 550:725], _cv2.COLOR_BGR2HSV)
                chest_gold = int(_np.count_nonzero((ch_hsv[:, :, 0] >= 10) & (ch_hsv[:, :, 0] <= 35) & (ch_hsv[:, :, 1] >= 45) & (ch_hsv[:, :, 2] >= 80)))
                if chest_gold >= 3000 and chest_taps < 3:
                    chest_taps += 1
                    stagnant = 0
                    courtyard_walks = 0
                    logger.info("[雪落单人] 检测到中央金色宝箱(gold=%d, 第%d次)，点击开启(636, 535)...", chest_gold, chest_taps)
                    self.nav.tap(636, 535, wait=3.2, check_drift=False)
                    continue


                if targets_met:
                    logger.info("[雪落单人] 已完成本轮目标并核验当前庭院无待拾取书籍/圣物/宝箱，保进度离开。")
                    break

                # 6b. Portals visible: inspect ALL portals & detect monster sub-labels directly beneath each portal
                #     (e.g. '幽冥之魂' + '般若王' in solo_v4_05.png -> has_monster=True, whereas bare '秘籍' is a chest room!).
                need_monsters = is_push_avatar_mode or combat_rooms_done < missing_monsters
                need_relics = relics_got < missing_relics
                portal_types = ("战斗", "精英", "首领", "圣物", "秘籍", "幽冥", "事件", "商店")
                portal_candidates = []
                for pkw in portal_types:
                    for pb in self.nav.vision.find_all_text(img, [pkw], roi=(120, 220, 1278, 520)):
                        # Check for a monster/boss name line directly beneath the portal reward type!
                        sub_roi = (max(0, pb.cx - 95), min(715, pb.y2 - 2), min(1280, pb.cx + 95), min(585, pb.y2 + 68))
                        sub_txt = self.nav.vision.read_text_concat(img, roi=sub_roi).strip()
                        sub_clean = re.sub(r"[^一-龥A-Za-z]", "", sub_txt)
                        has_monster = (
                            pkw in ("战斗", "精英", "首领")
                            or (len(sub_clean) >= 2 and sub_clean not in portal_types and not any(w in sub_clean for w in ("继续", "取消", "奖励", "拾取")))
                        )
                        prio = self._solo_portal_priority(pkw,has_monster,pb.cx,need_monsters,need_relics)
                        portal_candidates.append((prio, pb, pkw, has_monster, sub_clean))

                if portal_candidates:
                    portal_candidates.sort(key=lambda item: item[0])
                    _prio, portal_box, pkw, has_monster, sub_clean = portal_candidates[0]
                    tap_px = min(1245, max(80, portal_box.cx))
                    tap_py = min(520, max(240, portal_box.cy))
                    if last_portal_xy is not None and abs(last_portal_xy[0] - tap_px) <= 25 and abs(last_portal_xy[1] - tap_py) <= 25:
                        same_portal_taps += 1
                    else:
                        same_portal_taps = 1
                        last_portal_xy = (tap_px, tap_py)
                    if same_portal_taps <= 3:
                        stagnant = 0
                        chest_taps = 0
                        lotus_taps = 0
                        courtyard_walks = 0
                        portal_transition_until = time.time() + 45.0
                        sub_tag = f"/{sub_clean}" if sub_clean else ""
                        logger.info(
                            "[雪落单人] 进入单人传送门「%s%s」(monster=%s, %d,%d)...",
                            pkw, sub_tag, has_monster, tap_px, tap_py,
                        )
                        self.nav.tap(tap_px, tap_py, wait=3.2, check_drift=False)
                        continue
                    logger.warning("[雪落单人] 同一传送门(%d,%d)连续点击3次未跳转，改尝试备选或结束。", tap_px, tap_py)
                    if len(portal_candidates) >= 2:
                        _, alt_box, alt_kw, alt_m, alt_sub = portal_candidates[1]
                        same_portal_taps = 0
                        portal_transition_until = time.time() + 45.0
                        last_portal_xy = (min(1245, alt_box.cx), alt_box.cy)
                        logger.info("[雪落单人] 改选备选传送门「%s/%s」(%d,%d)...", alt_kw, alt_sub, last_portal_xy[0], last_portal_xy[1])
                        self.nav.tap(last_portal_xy[0], last_portal_xy[1], wait=3.2, check_drift=False)
                        continue

                # The shrine in a saved rest courtyard must be approached once to reveal
                # its ice-blue transparent portal. Detect the real ring before the statue,
                # avoiding repeated side-to-side walks on the rest screen.
                ice_portal=self._solo_ice_portal(img)
                if ice_portal is not None:
                    same=last_portal_xy is not None and abs(last_portal_xy[0]-ice_portal[0])<=25 and abs(last_portal_xy[1]-ice_portal[1])<=25
                    if same and time.time()<portal_transition_until:
                        self.nav.sleep(.6)
                        continue  # only one request while the real portal transition is underway
                    if same and same_portal_taps>=3:
                        logger.warning("[雪落单人] 冰蓝传送门多次未核验实际跳转，保留待续做。")
                        break
                    same_portal_taps=same_portal_taps+1 if same else 1
                    last_portal_xy=ice_portal
                    portal_transition_until=time.time()+45.0
                    stagnant=0;courtyard_walks=0;lotus_taps=0
                    logger.info("[雪落单人] 已核验冰蓝传送门 %s，进入下一房。",ice_portal)
                    self.nav.tap(*ice_portal,wait=1.5,check_drift=False)
                    continue
                shrine=self._solo_healing_shrine(img)
                if shrine is not None and lotus_taps<2:
                    lotus_taps+=1;stagnant=0;courtyard_walks=0
                    logger.info("[雪落单人] 核验庭院治愈雕像 %s，靠近触发传送门。",shrine)
                    self.nav.tap(*shrine,wait=1.8,check_drift=False)
                    continue

                # 6c2. Act-start Lotus Vase ('莲花炉' blocking the snow bridge at (920, 465), calibrated: teal=9749/gold=2398 vs 0!)
                lv_hsv = _cv2.cvtColor(img[310:580, 835:1010], _cv2.COLOR_BGR2HSV)
                lotus_teal = int(_np.count_nonzero((lv_hsv[:, :, 0] >= 75) & (lv_hsv[:, :, 0] <= 108) & (lv_hsv[:, :, 1] >= 85) & (lv_hsv[:, :, 2] >= 120)))
                lotus_gold = int(_np.count_nonzero((lv_hsv[:, :, 0] >= 14) & (lv_hsv[:, :, 0] <= 36) & (lv_hsv[:, :, 1] >= 75) & (lv_hsv[:, :, 2] >= 140)))
                if lotus_teal >= 2500 and lotus_gold >= 900 and lotus_taps < 3:
                    lotus_taps += 1
                    stagnant = 0
                    courtyard_walks = 0
                    logger.info("[雪落单人] 检测到起始庭院青金莲花炉(teal=%d, gold=%d, 第%d次)，点击交互(920, 465)...", lotus_teal, lotus_gold, lotus_taps)
                    self.nav.tap(920, 465, wait=3.2, check_drift=False)
                    continue

                # 6d. Textless glowing portal at right edge (live-verified on solo_live_04.png: dark=18283, glow=5405!)
                #     Match ANY bright portal ring (cyan/blue/white/red/purple V>=205) around dark portal core!
                rp_hsv = _cv2.cvtColor(img[280:540, 1110:1278], _cv2.COLOR_BGR2HSV)
                r_dark = int(_np.count_nonzero(rp_hsv[:, :, 2] <= 105))
                r_glow = int(_np.count_nonzero(rp_hsv[:, :, 2] >= 205))
                if r_dark >= 7000 and r_glow >= 1800 and stagnant < 4:
                    stagnant += 1
                    chest_taps = 0
                    lotus_taps = 0
                    courtyard_walks = 0
                    portal_transition_until = time.time() + 45.0
                    logger.info("[雪落单人] 检测到右侧无文字发光传送门(dark=%d, glow=%d)，走入下一房(1200, 420)...", r_dark, r_glow)
                    self.nav.tap(1200, 420, wait=3.5, check_drift=False)
                    continue

                # 6e. Wide scrolling courtyard or snow-bridge exit fallback
                if courtyard_walks < 4:
                    courtyard_walks += 1
                    tx, ty = ((750, 465) if courtyard_walks % 2 == 0 else (1150, 560))
                    logger.info(
                        "[雪落单人] 庭院当前画面未见传送门/宝箱，尝试行进/过桥(%d,%d)（第%d/4步, gold=%d, lotus=%d）...",
                        tx, ty, courtyard_walks, chest_gold, lotus_teal,
                    )
                    self.nav.tap(tx, ty, wait=2.4, check_drift=False)
                    after_w = self._capture_raw()
                    if self.nav.vision.screen_diff(img, after_w) >= 1.2:
                        stagnant = 0
                        continue

                stagnant += 1
                logger.info("[雪落单人] 庭院画面等待稳定(%d/4, gold=%d, r_dark=%d, r_glow=%d, txt=%s)...", stagnant, chest_gold, r_dark, r_glow, txt[:40])
                if stagnant >= 4:
                    break
                self.nav.sleep(1.2)
                continue

            # 7. Solo settlement / death / back to Buddha Hall or Snow Home
            if any(k in txt for k in ("挑战结束", "点击此处返回", "通关", "挑战失败", "累计获得幽冥之魂")):
                if not self.nav.tap_text(["点击此处返回", "返回", "确定"], roi=(300, 540, 980, 718), wait=2.2, img=img, check_drift=False):
                    self.nav.tap(640, 665, wait=2.2, check_drift=False)
                rooms_done += 1
                # If still short of monster daily target and time permits, continue into a fresh 细雪 run!
                if (
                    "佛堂" in txt
                    and (not is_push_avatar_mode)
                    and missing_monsters > 0
                    and combat_rooms_done < missing_monsters
                    and (time.time() + 100.0) < deadline
                ):
                    portal_transition_until = 0.0
                    stagnant = 0
                    logger.info("[雪落单人] 本局已返回佛堂，怪物每日尚余(%d/%d)，自动开启新一局细雪补齐...", combat_rooms_done, missing_monsters)
                    continue
                break
            if "单人模式" in txt and "多人模式" in txt:
                break

            # Wait patiently through 30-40s portal loading / Boss intro cutscenes without burning stagnant budget!
            if time.time() < portal_transition_until:
                self.nav.sleep(0.9)
                continue

            stagnant += 1
            if stagnant >= 12:
                break
            self.nav.sleep(1.2)

        # If a room was already entered at a budget boundary, finish it using
        # the live combat controller rather than passively waiting to die.
        final_img=self._capture_raw()
        if self.combat._has_bottom_run_controls(final_img):
            logger.info("[雪落单人] 已进入实际战斗，完成当前房间后再保进度退出。")
            if not self.combat.run_until_settled(mode="auto", max_seconds=max_run_sec,
                    allow_free_relay=False, allow_paid_relay=False,
                    label=f"雪落单人第{rooms_done + 1}房", seasonal_event_combat=True):
                return rooms_done, False, "单人战斗未结算，保留现场待续做"
            rooms_done += 1
            combat_rooms_done += 1
        saved = self._exit_solo_save()
        summary = f"单人模式推进 {rooms_done} 房(清怪房 {combat_rooms_done}, 已装备圣物 {relics_got})"
        if loot_stuck:
            return rooms_done, False, summary + "，地面奖励未核验，" + ("已保进度退出" if saved else "退出未核验")
        return rooms_done, saved and (rooms_done > 0 or relics_got > 0), summary

    def _wait_multi_settlement_signal(self, deadline: float, max_wait: float = 45.) -> None:
        """Poll the multiplayer entry red badge while waiting for damage to post.

        A badge merely accelerates re-entry; only lobby counters and rewards
        prove completion. Still retry periodically if the badge is absent/old.
        """
        stop = min(deadline, time.time()+max_wait)
        badge = getattr(getattr(self.nav,"vision",None),"has_red_dot_badge",None)
        if not callable(badge):
            self.nav.sleep(max(0.,stop-time.time()))
            return
        while time.time()<stop:
            self.nav.check_control()
            frame=self._capture_raw()
            visible=bool(frame is not None and badge(frame,(905,225,970,295),threshold=.60))
            if not visible:
                self._pending_multi_badge_consumed=False
            elif not getattr(self,"_pending_multi_badge_consumed",False) and self._is_snow_entry_home(frame):
                self._pending_multi_badge_consumed=True
                logger.info("[雪落多人] 检测到多人入口红点，提前复核伤害及奖励！")
                return
            self.nav.sleep(min(3.,max(0.,stop-time.time())))

    def _retry_pending_multi(self, max_matches, deadline):
        """A confirmed personal settlement may precede team damage posting by
        several minutes. Keep verifying reentry until actual progress or configured deadline."""
        while time.time()<deadline:
            self.nav.check_control()
            cur=self._capture_raw()
            if self._is_event_ended(cur):
                self._event_ended = True
                logger.info("[雪落多人] 检测到活动已结束，停止多人复核等待并安全退出。")
                return False,"雪落忍界活动已结束，停止等待多人结算"
            if not self._is_snow_entry_home(cur) and not self._is_multi_lobby(cur):
                if hasattr(self.nav,"detect_page") and self.nav.detect_page(cur)=="home":
                    state,_=self._enter_event()
                    if state!="entered":
                        self.nav.sleep(45.0);continue
                elif not self._back_to_snow_home():
                    logger.warning("[雪落多人] 结算后页面暂未核验，等待新帧后复核；不盲点。")
                    self.nav.sleep(45.0);continue
            played,ok,msg=self._run_multi_boss_daily(max_matches,deadline)
            if ok:return True,msg
            if "战斗未核验结算" in msg or "当前伤害" in msg:
                return False,msg
            # A transient OCR miss/entry animation is not sufficient evidence to stop.
            logger.info("[雪落多人] 伤害尚未核验达标（%s），等待入口红点，最长45秒后再复核。",msg)
            self._wait_multi_settlement_signal(deadline)
        return False,"多人到达配置时限，累计伤害及档位奖励待核验"

    def _finish_closed_event(self, details, frame):
        # Use the same receipt-only scan as the preceding claim module; never
        # infer receipt from the end banner, progress numbers or a failed panel.
        if not self._is_snow_entry_home(frame):
            return self._finish("partial", details + ["雪落忍界活动已结束，领奖页未核验"])
        from nmd3.tasks.assembly import SnowRealmEventTask
        self.nav.clear_expected_pages()
        verifier = SnowRealmEventTask(self.nav, self.cfg)
        verifier.stay_in_hub = bool(self.stay_in_hub and self._entered_hub == self.hub_key)
        receipt = verifier.claim_current_event(frame)
        verified = receipt.status == "ok"
        self.stay_in_hub = verifier.stay_in_hub
        details = details + [receipt.summary, "雪落忍界活动已结束，" +
                             ("任务奖励已核验无待领" if verified else "任务奖励未完整核验或仍有待领")]
        return TaskResult(self.display_name, "ok" if verified else "partial", "；".join(details),
                          details=details, write_checkpoint=verified)

    def _checkpoint_can_skip(self, record):
        summary = record.get("summary", "")
        if "活动已结束" in summary and not any(k in summary for k in (
                "任务奖励已核验无待领", "本轮任务奖励已核验，不再进场")):
            return False
        return super()._checkpoint_can_skip(record)

    def run(self) -> TaskResult:
        if getattr(self.nav, "_snow_absent_this_run", False) is True:
            return TaskResult(self.display_name, "skipped", "本轮领奖时已核验集会所没有雪落入口，跳过每日任务")
        if getattr(self.nav, "_snow_finished_this_run", False) is True:
            return TaskResult(self.display_name, "ok", "雪落忍界活动已结束，本轮任务奖励已核验，不再进场")
        if self.auto_combat and (blocked := self.prepare_squad()):
            return blocked
        state, details = self._enter_event()
        if state == "absent":
            return self._finish("skipped", details + ["集会所无对应活动，本轮跳过"])
        if state == "hub_error":
            return self._finish("error", details + ["无法进入集会所"])
        if state == "unverified":
            return self._finish("partial", details + ["已点击活动入口但进页验证失败，已恢复回主界面"])

        entry_frame = self._capture_raw()
        if self._is_event_ended(entry_frame):
            return self._finish_closed_event(details, entry_frame)

        # 先点右上角「任务」弹窗领已完成的每日/成就奖励，并读出今日每日任务进度！
        claimed_modal, daily_progress = self._claim_event_task_modal()
        if claimed_modal:
            details.append(f"战前领任务奖 {claimed_modal} 项")
        if daily_progress:
            prog_s = "、".join(f"{t}{c}/{g}" for t, c, g in daily_progress)
            logger.info("[雪落忍界] 今日每日任务进度: %s", prog_s)

        closing_frame = self._capture_raw()
        if self._is_event_ended(closing_frame):
            return self._finish_closed_event(details, closing_frame)

        # 同时兼容 GUI 的 parrot.snow_detail.multi_limit 与 parity.snow_realm_daily.max_total_minutes
        snow_detail = ((self.cfg.get("parrot", {}) or {}).get("snow_detail", {}) or {})
        m_lim = re.search(r"(\d+)", str(snow_detail.get("multi_limit", "") or ""))
        cfg_total_min = self._cfg_int("max_total_minutes", 90, 1, 180)
        multi_limit_min = max(5, min(180, int(m_lim.group(1)))) if m_lim else cfg_total_min
        effective_total_min = min(cfg_total_min, multi_limit_min) if m_lim else cfg_total_min
        deadline = time.time() + effective_total_min * 60
        multi_deadline = min(deadline, time.time() + multi_limit_min * 60)
        per_mode = self._cfg_int("max_matches_per_mode", 1, 1, 10)
        all_settled = True
        paid_popup = False
        claim_unverified = 0
        ran_any = False
        pending_multi = False
        self._multi_played_this_run = 0
        self._multi_claimed_this_run = 0
        solo_enabled = any(m == "单人" for m, _ in self._modes())

        for mode_label, _mode_kw in self._modes():
            if time.time() >= deadline:
                details.append("已达雪落每日任务总时长上限，停止")
                all_settled = False
                break
            if mode_label == "多人":
                played, ok_multi, msg = self._run_multi_boss_daily(per_mode, multi_deadline)
                if getattr(self, "_event_ended", False):
                    return self._finish_closed_event(details, self._capture_raw())
                if played > 0:
                    ran_any = True
                pending_multi = not ok_multi and (getattr(self, "_multi_pending", False) or played > 0)
                if not pending_multi:
                    details.append(msg)
                elif not getattr(self,"_multi_pending",False):
                    logger.info("[雪落多人] 已结束本人对局但大厅未核验，稍后重新进入核对伤害。")
                if pending_multi:
                    if solo_enabled and (not daily_progress or any(c < g for _, c, g in daily_progress)):
                        logger.info("[雪落忍界] 多人队友未结算，安排未完成的单人日常，随后复核多人。")
                    else:
                        logger.info("[雪落忍界] 多人队友未结算；无需再开单人，间隔复核多人。")
                else:
                    all_settled = all_settled and ok_multi
                if not self._back_to_snow_home():
                    # If the game returned Home naturally, re-enter the event
                    # once. Never start the solo mode over an unknown battle.
                    cur=self._capture_raw()
                    if hasattr(self.nav,"detect_page") and self.nav.detect_page(cur)=="home":
                        re_state,re_details=self._enter_event()
                        details.extend(re_details)
                        if re_state=="entered":
                            continue
                    details.append("雪落主页尚未核验，停止切换单人，保留待续做")
                    all_settled=False
                    return self._finish("partial", details)
                continue

            push_mode = "狂雪" in str(snow_detail.get("single_mode", "")) or "闯关" in str(snow_detail.get("single_mode", ""))
            if not push_mode:
                daily_status=self._solo_daily_status(daily_progress)
                if daily_status == "unverified" and self._is_snow_entry_home(self._capture_raw()):
                    n, reread = self._claim_event_task_modal()
                    if n:details.append(f"单人任务复核领奖 {n} 项")
                    daily_progress=self._merge_solo_daily_rows(daily_progress,reread)
                    daily_status=self._solo_daily_status(daily_progress)
                if daily_status == "done":
                    details.append("单人圣物与怪物已达标，无需进入单人模式")
                    continue
                if daily_status != "needs_work":
                    details.append("单人两项进度未完整核验，不盲目重新开局")
                    all_settled=False
                    continue
            # Verify the real daily counter after each solo segment; estimates
            # of combat rooms / refined relics are only a checkpoint hint.
            solo_stalled = 0
            while time.time() < deadline:
                rooms, ok_solo, msg_s = self._run_solo_roguelike_daily(per_mode, deadline, daily_progress)
                ran_any = ran_any or rooms > 0
                details.append(msg_s)
                if not self._back_to_snow_home():
                    details.append("单人未安全返回主页，保留现场")
                    return self._finish("partial", details)
                claimed, fresh_progress = self._claim_event_task_modal()
                if claimed:
                    details.append(f"单人任务领奖 {claimed} 项")
                if "狂雪" in str(snow_detail.get("single_mode", "")) or "闯关" in str(snow_detail.get("single_mode", "")):
                    all_settled = all_settled and ok_solo
                    break
                fresh_status=self._solo_daily_status(fresh_progress)
                if fresh_status == "done":
                    break
                if fresh_status == "unverified":
                    # Re-read rewards on the verified event homepage; never use an OCR miss
                    # to justify another solo run after a completed segment.
                    if self._is_snow_entry_home(self._capture_raw()):
                        n, reread = self._claim_event_task_modal()
                        if n:details.append(f"单人任务复核领奖 {n} 项")
                        fresh_progress=self._merge_solo_daily_rows(fresh_progress,reread)
                        fresh_status=self._solo_daily_status(fresh_progress)
                    if fresh_status == "done":break
                    if fresh_status != "needs_work":
                        details.append("单人领奖后进度未完整核验，保留待复核，不重复进图")
                        all_settled=False
                        break
                if not ok_solo or fresh_progress == daily_progress:
                    solo_stalled += 1
                else:
                    solo_stalled = 0
                daily_progress = fresh_progress
                if solo_stalled >= 2 or not fresh_progress or not self.auto_combat:
                    all_settled = False
                    break
            else:
                all_settled = False

        if pending_multi:
            ok_multi,msg=self._retry_pending_multi(per_mode,multi_deadline)
            details.append(msg)
            if getattr(self, "_event_ended", False):
                return self._finish_closed_event(details, self._capture_raw())
            all_settled=all_settled and ok_multi
            if not self._back_to_snow_home():
                details.append("多人收尾未核验到主页，保留现场")
                return self._finish("partial", details)

        # 战后再次打开右上角「任务」弹窗领取刚完成的每日任务与成就奖励！
        is_avatar_push = "狂雪" in str(snow_detail.get("single_mode", "")) or "闯关" in str(snow_detail.get("single_mode", ""))
        if self._is_snow_entry_home(self._capture_raw()):
            post_claimed, post_prog = self._claim_event_task_modal()
            if post_claimed:
                details.append(f"战后领任务奖 {post_claimed} 项")
            if post_prog:
                details.append("每日任务:" + "、".join(f"{t}{c}/{g}" for t, c, g in post_prog))
            daily_all_claimed_sentinel = any(t == "每日已领" for t, _, _ in (post_prog or []))
            if solo_enabled and not is_avatar_push and not daily_all_claimed_sentinel and (
                self._solo_daily_status(post_prog) != "done"
                or getattr(self, "_daily_claimed_verified", set()) != {"圣物", "怪物"}
            ):
                all_settled = False
        else:
            all_settled = False
            if not details and daily_progress:
                details.append("已巡检任务弹窗(" + "、".join(f"{t}{c}/{g}" for t, c, g in daily_progress) + ")")
            elif not details:
                details.append("活动主页未核验，无法确认奖励")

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
            if self._payment_request(pre_img):
                pre_img = self._recover_recharge_frame(pre_img)
                logger.warning("[雪落每日] 开战前付费弹窗，已取消本局")
                if self._payment_request(pre_img):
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
    """武道大会：按实际组别、积分赛阶段与三项奖励核验；绝不付费。

    2026-12-28 天枢乙组实机：积分赛主页、匹配成功、禁卡、决策、
    跑图/商店/Boss 均与 3V3 战场结构相同；确认分组弹窗为用户提供的
    口述（首组已确认）；2026-12-30 天璇实机核验分组后出现指定角色确认弹窗。
    """

    task_id = "wudao_dahui"
    squad_key = "wudao_slot"
    display_name = "武道大会"
    # The short scheduled voting windows must not start a points match.
    knockout_only = False
    parity_key = "wudao_dahui"
    entry_keywords = ("武道大会",)
    verify_keywords = ("武道大会", "忍界第一")
    hubs = ("duel",)
    hub_key = "duel"
    extra_forbidden = ("报名", "参赛", "开始匹配", "切磋")
    unverified = False
    GROUPS = (("天枢",30,304),("天璇",320,601),("天玑",613,895),("天权",910,1185))
    GIFTS = (("获胜",1,600,(570,468,885,519)),
             ("参加",1,712,(685,468,996,519)),
             ("参加",3,824,(797,468,1110,519)))
    DEFAULT_GUESS_PREFERRED = ("秀一", "无敌小婷婷", "左撇子", "Joe")
    GUESS_MODAL_ROI = (225, 150, 1055, 645)
    GUESS_BTN_ROI = (440, 155, 845, 380)
    GUESS_REDDOT_ROI = (770, 215, 818, 260)
    # 淘汰赛各轮竞猜时间表（北京时间，2026-12-29 实机对阵图核验）：
    # 赛前 19:30-19:59 冠军竞猜；16强 20:00-20:05；8强 20:15-20:20；
    # 4强 20:30-20:35；季军赛 20:45-20:50；决赛 21:00-21:05；赛后 21:45-22:15 领奖。
    KNOCKOUT_GUESS_WINDOWS_CN = (
        ("wudao_guess_champion", 19 * 60 + 30, 20 * 60 + 0),
        ("wudao_guess_r16", 20 * 60 + 0, 20 * 60 + 5),
        ("wudao_guess_r8", 20 * 60 + 15, 20 * 60 + 20),
        ("wudao_guess_r4", 20 * 60 + 30, 20 * 60 + 35),
        ("wudao_guess_third", 20 * 60 + 45, 20 * 60 + 50),
        ("wudao_guess_final", 21 * 60 + 0, 21 * 60 + 5),
        ("wudao_guess_settle", 21 * 60 + 45, 22 * 60 + 15),
    )
    KNOCKOUT_ROUND_TITLES = ("16强赛", "8强赛", "4强赛", "季军赛", "决赛", "冠军赛")
    KNOCKOUT_SPLASH_ROUNDS = ("季军赛", "决赛", "冠军赛")
    KNOCKOUT_ROW_YS = (170, 288, 406, 524)
    KNOCKOUT_LEFT_X = 218
    KNOCKOUT_RIGHT_X = 1066
    KNOCKOUT_SPLASH_LEFT_XY = (457, 565)
    KNOCKOUT_SPLASH_RIGHT_XY = (814, 563)
    KNOCKOUT_PREV_ARROW_XY = (439, 49)
    KNOCKOUT_NEXT_ARROW_XY = (873, 49)

    @staticmethod
    def _to_beijing_dt(dt):
        from datetime import timedelta, timezone
        cn_tz = timezone(timedelta(hours=8))
        return dt.astimezone(cn_tz) if getattr(dt, "tzinfo", None) is not None else dt.replace(tzinfo=cn_tz)

    @classmethod
    def calendar_phase(cls, now=None):
        """Verified 27th tournament dates only; unknown editions use live checks."""
        from datetime import datetime, timedelta, timezone
        cn = cls._to_beijing_dt(now or datetime.now(timezone(timedelta(hours=8))))
        day = (cn - timedelta(hours=5,minutes=5)).date().isoformat()
        if day in ("2026-12-28", "2026-12-30", "2027-01-04", "2027-01-06"):
            return "points"
        if day in ("2026-12-29", "2026-12-31", "2027-01-05", "2027-01-07"):
            return "knockout"
        if "2026-12-28" <= day <= "2027-01-07":
            return "off"
        return "unknown"

    def _checkpoint_can_skip(self, record):
        # Only a phase with actual reward completion and no later stage today
        # may seal the game day. Older phase-only records are not sufficient.
        summary = record.get("summary", "")
        return ("武道大会今日全部已核验完成" in summary and
                (not self._claim_allowed()[0] or "领奖已核验" in summary))

    @classmethod
    def knockout_guess_window_id(cls, cn_dt) -> Optional[str]:
        """Return the active Beijing-time knockout voting/reward window ID, or None outside windows."""
        dt = cls._to_beijing_dt(cn_dt)
        if cls.calendar_phase(dt) in ("points", "off"):
            return None
        mins = int(dt.hour) * 60 + int(dt.minute)
        for wid, start_m, end_m in cls.KNOCKOUT_GUESS_WINDOWS_CN:
            if start_m <= mins < end_m:
                return wid
        return None

    @classmethod
    def seconds_until_next_guess_window(cls, cn_dt, done_windows=()) -> Optional[float]:
        """Seconds until the next uncompleted knockout voting/claim window starts today (Beijing time, 19:00~22:15)."""
        dt = cls._to_beijing_dt(cn_dt)
        if cls.calendar_phase(dt) in ("points", "off"):
            return None
        done = set(done_windows or ())
        cur_sec = int(dt.hour) * 3600 + int(dt.minute) * 60 + int(dt.second)
        if cur_sec < 19 * 3600 or cur_sec >= 22 * 3600 + 15 * 60:
            return None
        for win_id, start_m, end_m in cls.KNOCKOUT_GUESS_WINDOWS_CN:
            if win_id in done:
                continue
            start_s = start_m * 60
            end_s = end_m * 60
            if start_s <= cur_sec < end_s:
                return 0.0
            if cur_sec < start_s:
                return float(start_s - cur_sec)
        return None

    def _duel_cfg(self):
        return (self.cfg.get("parrot", {}) or {}).get("duel", {}) or {}

    def is_enabled(self):
        return bool(self._duel_cfg().get("wudao_dahui", False))

    @property
    def auto_combat(self):
        return bool(self._duel_cfg().get("wudao_points", False))

    def _claim_allowed(self):
        return bool(self._duel_cfg().get("wudao_claim_rewards", True)), ""

    def _guess_enabled(self) -> bool:
        return bool(self._duel_cfg().get("wudao_guess", True))

    def _guess_screenshot_enabled(self) -> bool:
        return bool(self._duel_cfg().get("wudao_guess_screenshot", False))

    def _guess_preferred_names(self) -> Tuple[str, ...]:
        raw = self._duel_cfg().get("wudao_guess_preferred")
        if isinstance(raw, (list, tuple)):
            cleaned = tuple(str(x).strip() for x in raw if str(x).strip())
            if cleaned:
                return cleaned
        elif isinstance(raw, str) and raw.strip():
            cleaned = tuple(s.strip() for s in re.split(r"[,，、;/\s]+", raw.strip()) if s.strip())
            if cleaned:
                return cleaned
        return self.DEFAULT_GUESS_PREFERRED

    def _verify_page(self):
        return self.nav.detect_page(self._capture_raw())=="wudao"

    @staticmethod
    def group_state(text):
        text=(text or "").replace(" ","")
        if "后开始入" in text or "后开启" in text: return "countdown"
        if "开放时间" in text: return "future"
        if any(k in text for k in ("已结束", "已结算")):return "settled"
        # 冠军竞猜 is still open. A 武道会冠军 podium is a different state.
        if any(k in text for k in ("淘汰赛", "竞猜")):return "knockout"
        if "冠军" in text:return "settled"
        if any(k in text for k in ("正在进行","进行中","积分赛","入场","报名","参赛","领取")):return "active"
        return "unknown"

    def _group_states(self,img):
        # y=350..520 captures the 「武道会冠军」 badge (y≈361..441) on settled cards as well as
        # countdown / future / active / knockout labels (y≈425..520)!
        return [(name,self.group_state(t),t) for name,x1,x2 in self.GROUPS
                for t in [(self.nav.vision.read_text_concat(img,roi=(x1,350,x2,520)) or "").replace(" ","")]]

    @staticmethod
    def is_group_confirmation(text):
        # A matching-looking event rules page is not confirmation; a fee prompt
        # or selectable payment is never authorized by the grouping option.
        t=(text or "").replace(" ","")
        return (("甲组" in t or "乙组" in t)
                and any(k in t for k in ("分组","组别","所属组","划分","进入甲组","进入乙组"))
                and any(k in t for k in ("确认","确定"))
                and not GameNavigator.looks_like_payment_request_text(t)
                and not any(k in t for k in ("排位","SS+","赛事流程","积分赛规则","淘汰赛规则","请选择分组")))

    @staticmethod
    def parse_gift_progress(text,kind,goal):
        t=(text or "").replace(" ","")
        if "积分赛" not in t or kind not in t:return None
        m=re.search(r"(\d+)\s*[/／]\s*(\d+)",t)
        if not m or int(m[2])!=goal:return None
        number=int(m[1])
        if not 0<=number<=goal:return None
        return number,goal

    def _confirm_group(self,img):
        center=self.nav.vision.read_text_concat(img,roi=(170,115,1110,690)) or ""
        if not self.is_group_confirmation(center):return False
        boxes=self.nav.vision.find_all_text(img,["确认","确定"],roi=(280,380,1000,685))
        confirm=next((b for b in boxes if b.text.strip() in ("确认","确定","确认分组","确认组别")),None)
        if confirm is None or not self._button_is_safe(img,confirm):return False
        self.nav.tap(confirm.cx,confirm.cy,wait=1.2,check_drift=False)
        logger.info("[武道大会] 确认用户所属甲/乙组弹窗（非自主更换分组）")
        return True

    def _confirm_event_character(self,img,expected_group):
        """The game proposes a free eligible ninja after assigned-group confirmation."""
        body=self.nav.vision.read_text_concat(img,roi=(350,260,930,420)) or ""
        group=GameNavigator.wudao_character_prompt_group(body)
        if group!=expected_group:return False
        buttons=self.nav.vision.find_all_text(img,["确认","确定"],roi=(695,485,930,565))
        confirm=next((b for b in buttons if b.text.strip() in ("确认","确定")),None)
        if confirm is None or not self._button_is_safe(img,confirm):return False
        # The prompt names the specific character and event group; no selection
        # of another character, currency or other confirmation is permitted.
        self.nav.tap(confirm.cx,confirm.cy,wait=1.2,check_drift=False)
        self._wudao_character_changed=True
        self.nav._verified_squad_slot = None
        logger.info("[武道大会] %s组游戏指定出战忍者确认（免费，等待详情核验）",group)
        return True

    def _detail(self,img):
        if self.nav.detect_page(img)!="wudao_detail":return False
        group=self.nav.vision.read_text_concat(img,roi=(424,25,570,88)) or ""
        flow=self.nav.vision.read_text_concat(img,roi=(1150,65,1278,114)) or ""
        return ("甲组" in group or "乙组" in group) and "赛事流程" in flow

    def _bracket(self, img) -> bool:
        """Verify we are on the knockout bracket page ('对阵图', live-verified 2026-12-29 天枢组)."""
        if self.nav.detect_page(img) == "wudao_bracket":
            return True
        top = self.nav.vision.read_text_concat(img, roi=(95, 10, 420, 105)) or ""
        bar = self.nav.vision.read_text_concat(img, roi=(20, 105, 1265, 165)) or ""
        return "对阵图" in top and any(k in bar for k in ("16强", "8强", "4强", "季军赛", "决赛"))

    def _knockout(self, img) -> bool:
        """Verify we are on the knockout round voting/results page (16强赛/8强赛/4强赛/季军赛/决赛)."""
        if self.nav.detect_page(img) == "wudao_knockout":
            return True
        top = self.nav.vision.read_text_concat(img, roi=(500, 15, 820, 95)) or ""
        right = self.nav.vision.read_text_concat(img, roi=(980, 60, 1275, 140)) or ""
        return any(k in top for k in self.KNOCKOUT_ROUND_TITLES) and any(k in right for k in ("赛事对阵", "赛事流程"))

    def _enter_group(self,index):
        frame=self._capture_raw()
        if self.nav.detect_page(frame)!="wudao":return None
        state=self._group_states(frame)[index][1]
        if state not in ("active","settled","knockout"):return None
        name,x1,x2=self.GROUPS[index]
        self.nav.tap((x1+x2)//2,350,wait=1.2,check_drift=False)
        deadline=time.monotonic()+12
        confirmed=False
        character_confirmed=False
        while time.monotonic()<deadline:
            frame=self._capture_raw()
            if not confirmed and self._confirm_group(frame):
                confirmed=True
                deadline=time.monotonic()+12
                continue
            if not character_confirmed and self._confirm_event_character(frame,name):
                character_confirmed=True
                deadline=time.monotonic()+12
                continue
            if self._detail(frame) or self._bracket(frame) or self._knockout(frame):return frame
            self.nav.sleep(.35)
        return None

    def _match_button(self,frame):
        if not self._detail(frame):return None
        button=self.nav.vision.find_text(frame,"寻找对手",roi=(975,630,1268,715))
        if button is None or not self._button_is_safe(frame,button):return None
        return button

    def _gift_visual_state(self,frame,x):
        roi=(x-55,617,x+55,719)
        detect=lambda key,threshold: self.nav.vision.match_template(frame,key,roi=roi,threshold=threshold) is not None
        if detect("wudao_gift_claimed",.91):return "claimed"
        if detect("wudao_gift_ready",.91):return "ready"
        if detect("wudao_gift_unclaimed",.88):return "unclaimed"
        # The glowing background can animate out of both full-box templates.
        # The body crop is identical in the actual ready/unclaimed boxes and
        # does NOT match the smaller dark claimed box.
        if detect("wudao_gift_body",.88):return "visible"
        # Live third reward rotates while glowing, sometimes matching none
        # of the stationary templates. The fixed free gift-slot body retains
        # bright warm gold/cream pixels; claimed icon is ~105 V, zero bright
        # warm pixels versus ~200 V and >75% warm pixels on actual gifts.
        try:
            import cv2
            hsv=cv2.cvtColor(frame[647:705,x-29:x+29],cv2.COLOR_BGR2HSV)
            hue,sat,val=hsv[:,:,0],hsv[:,:,1],hsv[:,:,2]
            if (float(val.mean())>170 and float((val>200).mean())>.45
                    and float(((hue<34)&(sat>30)&(val>155)).mean())>.55):
                return "visible"
        except (AttributeError,TypeError,ValueError):pass
        return "unknown"

    @staticmethod
    def _gift_tooltip_visible(frame,roi):
        # White tooltip panel behind black text. Only used to dismiss a
        # positively observed gift tooltip whose OCR was temporarily poor.
        try:
            x1,y1,x2,y2=roi
            area=frame[y1+4:y2-4,x1+18:x2-18]
            return float((area.min(axis=2)>225).mean())>.43
        except (AttributeError,TypeError,ValueError):return False

    @staticmethod
    def _gift_summary(rewards):
        return "、".join(f"{k}{g}={c if c is not None else '未知'}/{g}"+("(已领取)" if claimed else "") for k,g,c,claimed in rewards)

    @staticmethod
    def _gifts_complete(rewards):
        return bool(rewards and len(rewards)==3 and all(c==g and claimed for _,g,c,claimed in rewards))

    @staticmethod
    def _gifts_pending(rewards):
        return bool(rewards and any(c is not None and c<g for _,g,c,_ in rewards))

    @staticmethod
    def _gift_progress_changed(before,after):
        return bool(before and after and any(
            (c is not None and old is not None and c>old) or (claimed and not was_claimed)
            for (_,_,c,claimed),(_,_,old,was_claimed) in zip(after,before)))

    @staticmethod
    def _merge_gift_observations(previous,current):
        # Same group, before another match: a later OCR miss must not erase
        # independently verified evidence from an earlier retry.
        if previous is None:return current
        if current is None:return previous
        return [(k,g,max(v for v in (old,c) if v is not None) if old is not None or c is not None else None,
                 was_claimed or claimed)
                for (k,g,old,was_claimed),(_,_,c,claimed) in zip(previous,current)]

    @staticmethod
    def _retain_verified_after_match(before,after,score_decreased):
        # Same tournament group: a previously claimed gift cannot become
        # unclaimed after another match. A score-confirmed loss also cannot
        # satisfy a previously verified missing win. Never infer a win or
        # new participation progress from a tap or from OCR failure.
        if before is None:return after
        current=after or [(k,g,None,False) for k,g,_,_ in before]
        merged=[]
        for (k,g,old,claimed),(nk,ng,c,new_claimed) in zip(before,current):
            if claimed:merged.append((k,g,g,True))
            elif c is None and k=="获胜" and old is not None and old<g and score_decreased:
                merged.append((k,g,old,False))
            else:merged.append((nk,ng,c,new_claimed))
        return merged

    def _wait_points_detail(self,seconds=4):
        deadline=time.monotonic()+seconds
        while time.monotonic()<deadline:
            self.nav.check_control()
            frame=self._capture_raw()
            if self._detail(frame):return frame
            self.nav.sleep(.30)
        return None

    def _read_gifts(self,allow_claim=True):
        """Read the three real free gifts. Retry animation/tooltip OCR;
        never treat a click or a failed image match as a claimed reward."""
        rewards=[]
        for kind,goal,x,roi in self.GIFTS:
            result=(kind,goal,None,False)
            # The bounded attempts are for one unstable OCR read, not a
            # match budget. A failed scan also triggers lobby re-entry.
            for _ in range(3):
                self.nav.check_control()
                frame=self._wait_points_detail()
                if frame is None:return None
                visual=self._gift_visual_state(frame,x)
                if visual=="claimed":
                    result=(kind,goal,goal,True);break
                if not allow_claim:
                    if visual=="ready":result=(kind,goal,goal,False)
                    break
                if visual=="unknown":
                    self.nav.sleep(.30);continue

                self.nav.tap(x,663,wait=.65,check_drift=False)
                deadline=time.monotonic()+3
                while time.monotonic()<deadline:
                    self.nav.check_control()
                    after=self._capture_raw()
                    heading=self.nav.vision.read_text_concat(after,roi=(500,75,785,150)) or ""
                    if "恭喜获得" in heading:
                        done=self.nav.vision.find_text(after,"确定",roi=(515,605,765,690))
                        if done is None or not self._button_is_safe(after,done):
                            self.nav.sleep(.25);continue
                        self.nav.tap(done.cx,done.cy,wait=.75,check_drift=False)
                        # Actual obtained dialog PLUS claimed visual or game
                        # toast are the only accepted reward success.
                        claim_deadline=time.monotonic()+4
                        while time.monotonic()<claim_deadline:
                            claimed_frame=self._capture_raw()
                            if self._detail(claimed_frame) and self._gift_visual_state(claimed_frame,x)=="claimed":
                                result=(kind,goal,goal,True)
                                logger.info("[武道大会] 免费礼包%s%d已核验领取",kind,goal)
                                self.note_progress(f"武道大会礼包{kind}{goal}",True)
                                break
                            self.nav.sleep(.30)
                        break
                    toast=self.nav.vision.read_text_concat(after,roi=(485,225,805,292)) or ""
                    if "奖励已领取" in toast:
                        result=(kind,goal,goal,True)
                        self.note_progress(f"武道大会礼包{kind}{goal}",True)
                        break
                    text=self.nav.vision.read_text_concat(after,roi=roi) or ""
                    progress=self.parse_gift_progress(text,kind,goal)
                    if progress is not None:
                        self.nav.tap(485,550,wait=.25,check_drift=False)
                        result=(kind,goal,progress[0],False);break
                    # Broaden the tooltip text zone if OCR clips its header;
                    # semantic progress parser still requires exact kind/goal.
                    if self._gift_tooltip_visible(after,roi):
                        wide=self.nav.vision.read_text_concat(after,roi=(roi[0]-12,455,min(1278,roi[2]+10),535)) or ""
                        progress=self.parse_gift_progress(wide,kind,goal)
                        if progress is not None:
                            self.nav.tap(485,550,wait=.25,check_drift=False)
                            result=(kind,goal,progress[0],False);break
                    self.nav.sleep(.25)
                if result[2] is not None:break
                # If a verified gift tooltip is still visible, dismiss it
                # before retrying. Never dismiss an unknown paid popup this way.
                after=self._capture_raw()
                if self._gift_tooltip_visible(after,roi):
                    self.nav.tap(485,550,wait=.25,check_drift=False)
                elif not self._detail(after):
                    return None
                self.nav.sleep(.30)
            rewards.append(result)
        return rewards

    def _reopen_points_detail(self,index):
        frame=self._capture_raw()
        page=self.nav.detect_page(frame)
        if page=="wudao_detail" and self._detail(frame):
            # No generic modal confirmation; only the verified lobby back arrow.
            self.nav.tap(55,53,wait=1.2,check_drift=False)
        elif page!="wudao":
            return None
        deadline=time.monotonic()+8
        while time.monotonic()<deadline:
            self.nav.check_control()
            if self.nav.detect_page(self._capture_raw())=="wudao":
                return self._enter_group(index)
            self.nav.sleep(.35)
        return None

    def _read_gifts_with_recovery(self,index,allow_claim):
        merged=None
        for attempt in range(3):
            self.nav.check_control()
            current=self._read_gifts(allow_claim)
            merged=self._merge_gift_observations(merged,current)
            if merged is not None and all(c is not None and (c<g or claimed or not allow_claim) for _,g,c,claimed in merged):
                return merged
            if not allow_claim:return merged
            if attempt<2:
                logger.info("[武道大会] 礼包部分未识别，重新进入同组详情复核（第%d次）",attempt+1)
                if self._reopen_points_detail(index) is None:break
        return merged

    def _points_score(self,frame):
        if not self._detail(frame):return None
        text=(self.nav.vision.read_text_concat(frame,roi=(365,632,500,710)) or "").replace(" ","")
        m=re.fullmatch(r"(\d{1,6})积分",text)
        return int(m[1]) if m else None

    @staticmethod
    def parse_points_remaining(text):
        """Read the in-game 1小时10分 后结束 timer; no assumed match quota."""
        t=(text or "").replace(" ", "")
        if "后结束" not in t:return None
        h=re.search(r"(\d+)小时",t);m=re.search(r"(\d+)分",t);sec=re.search(r"(\d+)秒",t)
        if not any((h,m,sec)):return None
        total=(int(h[1])*3600 if h else 0)+(int(m[1])*60 if m else 0)+(int(sec[1]) if sec else 0)
        # Rounded minute-only zero still has an unknown number of seconds.
        return total if total or sec else None

    def _points_remaining(self,frame):
        vision=getattr(self.nav,"vision",None)
        if vision is None:return None
        text=vision.read_text_concat(frame,roi=(745,24,1035,113)) or ""
        return self.parse_points_remaining(text)

    def _run_points_group(self,index,name,allow_claim,details):
        gifts=self._read_gifts_with_recovery(index,allow_claim) if allow_claim or self.auto_combat else None
        if gifts is not None:
            details.append(f"{name}组礼包:"+self._gift_summary(gifts))
            # A previous interrupted run might already have claimed the first
            # participation reward without visiting the separate top event.
            if allow_claim and len(gifts)==3 and gifts[1][3]:self._wudao_top_recheck=True
        if not allow_claim:
            if self.auto_combat:details.append(f"{name}组未启用领奖，无法安全读取礼盒进度，不自动匹配")
            return not self.auto_combat
        # No fixed match-count limit: after participation is complete, a
        # genuine loss still changes the score/settles and may be retried
        # for the required win. Only actual unverified progress or closure
        # can stop. Do not play another match if all rewards are claimed.
        verified_matches=0
        while self.auto_combat and not self._gifts_complete(gifts):
            self.nav.check_control()
            if not self._gifts_pending(gifts):
                details.append(f"{name}组没有核验到尚未完成的对局目标，停止重复匹配并等待复核")
                break
            frame=self._capture_raw()
            if self._match_button(frame) is None:
                recovered=self._reopen_points_detail(index)
                if recovered is None or self._match_button(recovered) is None:
                    details.append(f"{name}组积分赛未开放/寻找对手仍不可用")
                    break
                frame=recovered
            remaining=self._points_remaining(frame)
            if remaining is not None:
                if remaining<=0:
                    details.append(f"{name}组实际活动倒计时结束，停止新开局")
                    break
                logger.info("[武道大会] %s组实际倒计时约%d分%02d秒，三项礼包未全部领取，继续匹配",name,remaining//60,remaining%60)
            before_score=self._points_score(frame)
            before=gifts
            settled=self._play_points_match(frame)
            after_frame=self._capture_raw()
            if not self._detail(after_frame):
                after_frame=self._reopen_points_detail(index)
            if after_frame is None or not self._detail(after_frame):
                details.append(f"{name}组对局后大厅未核验（断线/赛事关闭），安全退出")
                break
            after_score=self._points_score(after_frame)
            gifts=self._read_gifts_with_recovery(index,allow_claim)
            score_changed=(before_score is not None and after_score is not None and before_score!=after_score)
            gifts=self._retain_verified_after_match(before,gifts,score_changed and after_score<before_score)
            progress=self._gift_progress_changed(before,gifts)
            if before and gifts and before[1][2]!=1 and gifts[1][2]==1:
                self._wudao_top_recheck=True
            details.append(f"{name}组战后进度:"+self._gift_summary(gifts or [])+
                           f"；积分{before_score if before_score is not None else '未知'}→{after_score if after_score is not None else '未知'}")
            if settled or score_changed or progress:
                verified_matches+=1
                self.note_progress(f"武道大会{name}组真实结算",verified_matches)
                if score_changed:self.note_progress(f"武道大会{name}组积分",after_score)
                if progress:self.note_progress(f"武道大会{name}组礼包状态",tuple(gifts or ()))
            if self._gifts_complete(gifts):return True
            if not (settled or score_changed or progress):
                # Match did not reach any independently verified completed
                # settlement, score movement or reward progress.
                details.append(f"{name}组未核验到真实对局结算/积分/奖励进展，停止盲目续打")
                break
            logger.info("[武道大会] %s组已核验真实对局进展（结算=%s、积分变化=%s、礼包变化=%s），仍有待完成奖励，继续",name,settled,score_changed,progress)
        return self._gifts_complete(gifts)

    def _play_points_match(self,frame):
        button=self._match_button(frame)
        if button is None:return False
        self.nav.tap(button.cx,button.cy,wait=.4,check_drift=False)
        return self._watch_points_match()

    def _watch_points_match(self, already_matched=False):
        """Watch the verified Wudao match after the search button was clicked."""
        self.nav.clear_expected_pages()
        from nmd3.tasks.duel_arena import Mode3v3Task
        pvp=Mode3v3Task(self.nav,self.cfg)
        route_key=None
        prepared_routes={}
        last_state=time.monotonic()
        match_confirmed=bool(already_matched)
        highest_stage=-1
        countdowns={}
        prev_loading=None
        # Match progress is bounded only by lack of actual stage transition.
        prep_clicked=False
        saw_prepare=False
        ban_checked=False
        prep_card_checked=False
        prep_card_tries=0
        want_card_group=pvp.parse_card_group((self.cfg.get("duel",{}).get("mode_3v3",{}) or {}).get("card_group","卡组4"))
        queue_started=time.monotonic()
        # 100s is only for an unconfirmed queue. Once actually matched,
        # a normal countdown/late VS loading can exceed it (live 12/28
        # matched and entered HUD shortly after the original timeout).
        # Use a longer no-progress watchdog, not a total match duration.
        while time.monotonic()-last_state<(240 if match_confirmed else 100):
            self.nav.check_control()
            cap_a=time.perf_counter()
            frame=(self.nav.adb.screencap_route() if prep_clicked and hasattr(self.nav.adb,"screencap_route")
                   else self._capture_raw())
            cap_b=time.perf_counter()
            if (match_confirmed or prep_clicked or saw_prepare) and self.combat.is_3v3_route_start_hud(frame):
                def play_selected(seg,t0):
                    if route_key is None or seg not in ("first","second"):return False
                    # Preflight only; never re-resolve a route without the
                    # verified actual match's effects at combat time.
                    return pvp._play_route_segment(route_key[0],route_key[1],seg,t0,
                                                   prepared_routes.get(seg,(None,None)))
                settled=self.combat.run_3v3_until_settled(
                    max_seconds=600,label="武道大会积分赛",allow_relay=False,auto_like=False,
                    on_segment_start=play_selected,
                    custom_second_route=bool(prepared_routes.get("second",(None,None))[0]),
                    initial_frame=frame,initial_t0=(cap_a+cap_b)/2)
                # The reused 3V3 settlement cleaner may return False only
                # because Wudao has a different lobby. Require its real lobby;
                # caller separately verifies reward counters progressed.
                deadline=time.monotonic()+8
                while time.monotonic()<deadline:
                    self.nav.check_control()
                    after=self._capture_raw()
                    if self._detail(after):return bool(settled)
                    self.nav.sleep(.35)
                return False
            top=self.nav.vision.read_text_concat(frame,roi=(0,0,1280,115)) or ""
            detector=getattr(self.nav,"detect_page",None)
            if callable(detector) and detector(frame)=="recharge_popup":
                recovered=self._recover_recharge_frame(frame)
                if detector(recovered)=="recharge_popup":return False
                continue
            if self._payment_request(frame):
                self.nav.tap_text(["取消","关闭","放弃"],roi=(160,420,900,718),wait=.8,img=frame,check_drift=False)
                return False
            center=self.nav.vision.read_text_concat(frame,roi=(360,220,940,540)) or ""
            if any(k in center for k in ("匹配取消","匹配失败","对局取消","对局已取消","网络异常","连接断开","重新连接","连接失败")):
                logger.warning("[武道大会] 匹配/加载已明确取消或断线，停止等待，不盲点")
                return False
            if "匹配成功" in center and not match_confirmed:
                match_confirmed=True;last_state=time.monotonic()
            if "禁卡时间" in top:
                state="ban"
                if not match_confirmed:last_state=time.monotonic()
                match_confirmed=True
                saw_prepare=True
                if not ban_checked:
                    banned=pvp._ban_cards_in_prep(frame)
                    logger.info("[武道大会] 实际已核验禁卡 %d 项：%s",len(banned),"、".join(banned))
                    ban_checked=True
            elif "决策时间" in top:
                state="prep"
                if not match_confirmed:last_state=time.monotonic()
                match_confirmed=True
                saw_prepare=True
                # The selector may legitimately consume several seconds;
                # mark this verified stage before the early continue below.
                if highest_stage<2:
                    highest_stage=2;last_state=time.monotonic()
                # If the card editor is still open it retains the decision
                # countdown but hides 完成. Close only the verified overlay.
                if pvp._prep_card_panel_open(self.nav.vision.read_text_concat(frame) or ""):
                    self.nav.tap(56,46,wait=1.0,check_drift=False)
                    continue
                key=pvp._read_pvp_prep_context(frame)
                if key[0] and key[1] and key!=route_key:
                    route_key=key
                    prepared_routes=pvp._prepare_pvp_routes(*key)
                    logger.info("[武道大会] 本局实际战场=%s-%s，效果=%s；匹配路线=%s",key[0],key[1],key[2] or "未识别",
                                "、".join(seg for seg,val in prepared_routes.items() if val[0]) or "无，不盲放")
                if not prep_clicked and not prep_card_checked:
                    timer=re.search(r"\d+",self.nav.vision.read_text_concat(frame,roi=(550,0,730,78)) or "")
                    remaining=int(timer.group()) if timer else 60
                    blue=self.nav.vision.read_text_concat(frame,roi=(585,450,1268,620)) or ""
                    if remaining>10 and "我的卡牌" not in blue:
                        # The decision countdown appears before the actual
                        # card bar fades in. Wait for that real panel.
                        self.nav.sleep(.35)
                    elif remaining>10 and "我的卡牌" in blue:
                        prep_card_tries+=1
                        prep_card_checked=pvp._select_card_group_in_prep(frame,want_card_group)
                        if prep_card_checked:logger.info("[武道大会] 已实机核验战前卡组%d",want_card_group)
                        elif prep_card_tries>=2:prep_card_checked=True
                        # Return from the card panel; never use stale prep coordinates.
                        continue
                    elif remaining<=10:
                        prep_card_checked=True
                done=self.nav.vision.find_text(frame,"完成",roi=(975,625,1268,715))
                if not prep_clicked and prep_card_checked and done and self._button_is_safe(frame,done):
                    self.nav.tap(done.cx,done.cy,wait=.45,check_drift=False)
                    prep_clicked=True
                    logger.info("[武道大会] 战前已点击完成，等待对手及真实战斗加载")
            elif self._detail(frame):
                state="queue"
                # Once back to a free searchable lobby, this match did not enter.
                if self._match_button(frame) and time.monotonic()-queue_started>8:return False
            else:
                state="loading" if match_confirmed else "unknown"
            stage_rank={"queue":0,"ban":1,"prep":2,"loading":3}.get(state,-1)
            if stage_rank>highest_stage:
                highest_stage=stage_rank;last_state=time.monotonic()
            if state in ("ban","prep"):
                timer_text=self.nav.vision.read_text_concat(frame,roi=(575,0,710,78)) or ""
                timer=re.search(r"(\d{1,3})",timer_text)
                if timer:
                    value=int(timer[1])
                    previous=countdowns.get(state)
                    if previous is None or value<previous:
                        countdowns[state]=value;last_state=time.monotonic()
            elif state=="loading":
                loading=self.nav.vision.read_text_concat(frame,roi=(360,500,930,630)) or ""
                values=tuple(int(n) for n in re.findall(r"(\d{1,3})\s*%",loading))
                if values and all(0<=n<=100 for n in values) and (prev_loading is None or (len(values)==len(prev_loading) and sum(values)>sum(prev_loading))):
                    prev_loading=values;last_state=time.monotonic()
            self.nav.sleep(.45)
        logger.warning("[武道大会] %s阶段连续无已核验进展超过%ds，安全停止等待",
                       "已确认匹配" if match_confirmed else "未确认匹配",240 if match_confirmed else 100)
        return False

    # ---------- 淘汰赛对阵图 & 冠军竞猜（2026-12-29 天枢组实机核验，四组通用） ----------
    def _champion_guess_button(self, img) -> Optional[Tuple[int, int]]:
        """Locate the top-center golden calligraphy 「冠军竞猜」 button on 对阵图 via template + OCR fallback."""
        m = self.nav.vision.match_template(img, "wudao_champion_guess_btn", roi=self.GUESS_BTN_ROI, threshold=0.78)
        if m is not None:
            # Live-verified: clicking slightly right of center (cx+35, cy) hits solid 军竞 letters cleanly!
            return (min(760, int(m[0]) + 35), int(m[1]))
        box = self.nav.vision.find_text(img, ["冠军竞猜", "军竞猜", "竞猜"], roi=self.GUESS_BTN_ROI)
        if box is not None and not self._text_forbidden(box.text):
            return (int(box.cx), int(box.cy))
        return None

    @classmethod
    def guess_button_has_red_dot(cls, img) -> bool:
        """Check top-right red dot next to 「冠军竞猜」 (live-calibrated: 125px unvoted vs 0px voted)."""
        try:
            import cv2
            import numpy as np
            x1, y1, x2, y2 = cls.GUESS_REDDOT_ROI
            if img is None or img.shape[0] < y2 or img.shape[1] < x2:
                return False
            hsv = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
            red = int(
                np.count_nonzero(
                    ((hsv[:, :, 0] <= 8) | (hsv[:, :, 0] >= 172)) & (hsv[:, :, 1] >= 150) & (hsv[:, :, 2] >= 150)
                )
            )
            return red >= 55
        except Exception:
            return False

    def _is_guess_confirm_modal(self, img) -> bool:
        txt = (self.nav.vision.read_text_concat(img, roi=(340, 240, 960, 590)) or "").replace(" ", "")
        return ("确认预测" in txt or "不可更改预测" in txt) and ("确认投票" in txt or "取消" in txt)

    def _is_guess_modal(self, img) -> bool:
        if self._is_guess_confirm_modal(img):
            return True
        txt = (self.nav.vision.read_text_concat(img, roi=self.GUESS_MODAL_ROI) or "").replace(" ", "")
        if any(k in txt for k in ("选择你预测的冠军", "预测的冠军", "竞猜奖励", "已选择", "已投票", "已支持", "已预测")):
            return True
        picks = [
            b for b in self.nav.vision.find_all_text(img, ["选择"], roi=(260, 220, 1020, 635))
            if (b.text or "").replace(" ", "").strip() == "选择"
        ]
        return len(picks) >= 1

    def _close_guess_modal(self) -> None:
        for _ in range(3):
            cur = self._capture_raw()
            if not self._is_guess_modal(cur):
                return
            if self._is_guess_confirm_modal(cur):
                cancel = self.nav.vision.find_text(cur, ["取消"], roi=(460, 460, 840, 600))
                if cancel is not None:
                    self.nav.tap(cancel.cx, cancel.cy, wait=0.8, check_drift=False)
                    continue
            # Live-verified: tapping outside the modal right edge (1150, 360) cleanly dismisses it back to 对阵图!
            self.nav.tap(1150, 360, wait=0.9, check_drift=False)

    @staticmethod
    def _match_preferred_rank(candidate_name: str, preferred_names: Sequence[str]) -> Optional[int]:
        """Match candidate name against preferred list (tolerating RapidOCR reading '秀一' as '秀' in small grid)."""
        clean = re.sub(r"\s+", "", candidate_name or "")
        if not clean:
            return None
        low = clean.lower()
        for idx, pref in enumerate(preferred_names):
            p = re.sub(r"\s+", "", pref or "")
            if not p:
                continue
            pl = p.lower()
            if pl == low or pl in low or (len(low) >= 2 and low in pl):
                return idx
            # Live-verified 2026-12-29: thin stroke '一' in '秀一' is read as '秀' in the compact 4-col grid
            if p == "秀一" and clean == "秀":
                return idx
        return None

    def _read_guess_modal_state(self, img) -> Tuple[List[Tuple[str, Any]], Optional[str], Optional[Any]]:
        """Parse current visible 冠军竞猜 modal frame:
        Returns (pickable_candidates[(name, select_btn_box)], voted_name_or_None, free_claim_box_or_None).
        """
        boxes = self.nav.vision.ocr(img, roi=self.GUESS_MODAL_ROI)
        select_btns = []
        voted_box = None
        claim_box = None
        name_boxes = []
        for b in boxes:
            t = (b.text or "").replace(" ", "").strip()
            if not t:
                continue
            if t in ("已选择", "已投票", "已支持", "已预测"):
                voted_box = b
            elif t == "选择" and 250 <= b.cy <= 635:
                if self._button_is_safe(img, b):
                    select_btns.append(b)
            elif t in CLAIM_WORDS and 220 <= b.cy <= 635:
                if self._button_is_safe(img, b):
                    claim_box = b
            elif b.cy >= 230 and not any(k in t for k in ("冠军竞猜", "选择你预测", "预测的冠军", "确认")):
                name_boxes.append(b)

        def _name_above(btn) -> str:
            cands = [
                nb for nb in name_boxes
                if abs(nb.cx - btn.cx) <= 75 and 12 <= (btn.cy - nb.cy) <= 58
            ]
            if not cands:
                return ""
            best = min(cands, key=lambda nb: abs(nb.cx - btn.cx) + abs((btn.cy - nb.cy) - 28))
            return (best.text or "").strip()

        voted_name = None
        if voted_box is not None:
            voted_name = _name_above(voted_box) or "已选选手"

        select_btns.sort(key=lambda b: (b.cy // 120, b.cx))
        candidates = [(_name_above(btn), btn) for btn in select_btns]
        return candidates, voted_name, claim_box

    def _confirm_and_verify_guess_vote(self, btn_box, picked_name: str, group_name: str, details: List[str]) -> bool:
        """Tap candidate's 「选择」 -> verify 「确认预测的冠军是 ... / 确认投票」 -> tap & verify 「已选择」."""
        self.nav.tap(btn_box.cx, btn_box.cy, wait=1.1, check_drift=False)
        confirm_img = self._capture_raw()
        if self._payment_request(confirm_img):
            logger.warning("[武道大会] %s组竞猜出现异常付费弹窗，取消投票！", group_name)
            self.nav.tap_text(["取消", "关闭", "放弃"], roi=(160, 420, 900, 718), wait=0.8, img=confirm_img, check_drift=False)
            return False
        if not self._is_guess_confirm_modal(confirm_img):
            logger.warning("[武道大会] %s组点击「选择」(%s)后未出现确认投票弹窗", group_name, picked_name or "选手")
            return False
        # Re-read the large clear player name from the confirmation modal (e.g. '秀' -> '秀一'!)
        conf_name_txt = (self.nav.vision.read_text_concat(confirm_img, roi=(640, 275, 860, 345)) or "").strip()
        final_name = re.sub(r"[?？\s]+$", "", conf_name_txt) or picked_name or "首位选手"
        confirm_btn = self.nav.vision.find_text(confirm_img, ["确认投票", "确认"], roi=(460, 385, 840, 505))
        if confirm_btn is None or not self._button_is_safe(confirm_img, confirm_btn):
            logger.warning("[武道大会] %s组未核验到安全的「确认投票」按钮，取消！", group_name)
            self._close_guess_modal()
            return False
        logger.info("[武道大会] %s组冠军竞猜确认投票给「%s」(%d,%d)...", group_name, final_name, confirm_btn.cx, confirm_btn.cy)
        self.nav.tap(confirm_btn.cx, confirm_btn.cy, wait=1.5, check_drift=False)
        after = self._capture_raw()
        if self._payment_request(after):
            self.nav.tap_text(["取消", "关闭", "放弃"], roi=(160, 420, 900, 718), wait=0.8, img=after, check_drift=False)
            return False
        cands_after, voted_after, _ = self._read_guess_modal_state(after)
        verified = (voted_after is not None and not cands_after) or (
            not self._is_guess_modal(after) and self._bracket(after) and not self.guess_button_has_red_dot(after)
        )
        if not verified:
            # Wait briefly once in case confirmation animation is still settling
            self.nav.sleep(0.8)
            after = self._capture_raw()
            cands_after, voted_after, _ = self._read_guess_modal_state(after)
            verified = (voted_after is not None and not cands_after) or (
                not self._is_guess_modal(after) and self._bracket(after) and not self.guess_button_has_red_dot(after)
            )
        if not verified:
            logger.warning("[武道大会] %s组点击「确认投票」后未核验到「已选择」状态", group_name)
            return False
        if self._guess_screenshot_enabled() and hasattr(self.nav, "save_shot"):
            self.nav.save_shot(after, f"wudao_guess_voted_{group_name}", subfolder="rewards")
        self.note_progress(f"武道大会{group_name}组冠军竞猜", final_name)
        details.append(f"{group_name}组冠军竞猜已投票({final_name}，已核验)")
        return True

    def _run_bracket_group(self, name: str, allow_claim: bool, details: List[str]) -> bool:
        """Handle knockout bracket ('对阵图') for ANY group (天枢/天璇/天玑/天权):
        1. Open 「冠军竞猜」 button;
        2. Claim free guess reward if claimable (and save screenshot if wudao_guess_screenshot is enabled);
        3. If already voted ('已选择'), record verified and close;
        4. If open for voting ('选择' buttons) and wudao_guess enabled:
           scroll cleanly across the 16-player grid to prioritize preferred players (e.g. 秀一),
           falling back to the top-left #1 seed if none of the preferred players qualified in this group,
           confirm via 「确认投票」, verify 「已选择」, and close modal back to 对阵图!
        """
        guess_enabled = self._guess_enabled()
        if not guess_enabled and not allow_claim:
            details.append(f"{name}组处于淘汰赛对阵图（未开启竞猜与领奖，跳过）")
            return True

        frame = self._capture_raw()
        if not self._bracket(frame):
            details.append(f"{name}组对阵图未核验")
            return False

        btn_xy = self._champion_guess_button(frame)
        if btn_xy is None:
            details.append(f"{name}组对阵图未见冠军竞猜入口（可能已结算或暂未开放）")
            return False

        opened = False
        for attempt in range(2):
            self.nav.check_control()
            tx = btn_xy[0] if attempt == 0 else min(760, btn_xy[0] + 25)
            self.nav.tap(tx, btn_xy[1], wait=1.5, check_drift=False)
            cur = self._capture_raw()
            if self._is_guess_modal(cur):
                opened = True
                break
            # Maybe tapping 冠军竞猜 directly popped a free reward popup after finals!
            head = self.nav.vision.read_text_concat(cur, roi=(460, 70, 820, 175)) or ""
            if allow_claim and "恭喜获得" in head:
                if self._guess_screenshot_enabled() and hasattr(self.nav, "save_shot"):
                    self.nav.save_shot(cur, f"wudao_guess_reward_{name}", subfolder="rewards")
                self.nav.dismiss_reward_popups(2)
                details.append(f"{name}组竞猜奖励已领取（已核验）")
                self.note_progress(f"武道大会{name}组竞猜奖励", True)
                return True
        if not opened:
            details.append(f"{name}组点击冠军竞猜后未核验弹窗")
            return False

        try:
            # Step 1: Scroll to the top of the 4-col candidate grid so scanning is deterministic across all groups!
            cur = self._capture_raw()
            if self._is_guess_confirm_modal(cur):
                self._close_guess_modal()
                return False

            # Check immediate reward / already-voted on current view first
            cands, voted_name, claim_box = self._read_guess_modal_state(cur)
            if allow_claim and claim_box is not None:
                self.nav.tap(claim_box.cx, claim_box.cy, wait=1.3, check_drift=False)
                rew = self._capture_raw()
                if self._payment_request(rew):
                    self.nav.tap_text(["取消", "关闭", "放弃"], roi=(160, 420, 900, 718), wait=0.8, img=rew, check_drift=False)
                    details.append(f"{name}组竞猜领取遇到付费弹窗，已安全跳过")
                    return False
                if self._guess_screenshot_enabled() and hasattr(self.nav, "save_shot"):
                    self.nav.save_shot(rew, f"wudao_guess_reward_{name}", subfolder="rewards")
                self.nav.dismiss_reward_popups(2)
                details.append(f"{name}组竞猜奖励已领取（已核验）")
                self.note_progress(f"武道大会{name}组竞猜奖励", True)
                return True

            if voted_name is not None and not cands:
                logger.info("[武道大会] %s组冠军竞猜已投票（已选择：%s），无需重复投票。", name, voted_name)
                details.append(f"{name}组冠军竞猜已投票({voted_name}，已核验)")
                return True

            # Scroll up to top (up to 2 down-drags) so we always inspect from Row 1 (#1 seed) downward!
            for _ in range(2):
                prev = cur
                self.nav.swipe(640, 290, 640, 600, ms=420, wait=0.75, check_drift=False)
                cur = self._capture_raw()
                if not self._is_guess_modal(cur):
                    details.append(f"{name}组竞猜弹窗滚动中意外关闭")
                    return False
                if self.nav.vision.screen_diff(prev, cur, roi=(250, 220, 1020, 620)) < 1.5:
                    break

            preferred = self._guess_preferred_names()
            best_pref: Optional[Tuple[int, int, str]] = None  # (pref_rank, scroll_page, name)
            saw_any_select = False

            # Scan up to 4 vertical scroll views (covers all 16 players cleanly!)
            for page_idx in range(4):
                self.nav.check_control()
                cands, voted_name, claim_box = self._read_guess_modal_state(cur)
                if allow_claim and claim_box is not None:
                    self.nav.tap(claim_box.cx, claim_box.cy, wait=1.3, check_drift=False)
                    rew = self._capture_raw()
                    if self._guess_screenshot_enabled() and hasattr(self.nav, "save_shot"):
                        self.nav.save_shot(rew, f"wudao_guess_reward_{name}", subfolder="rewards")
                    self.nav.dismiss_reward_popups(2)
                    details.append(f"{name}组竞猜奖励已领取（已核验）")
                    return True
                if voted_name is not None and not cands:
                    logger.info("[武道大会] %s组冠军竞猜已投票（已选择：%s），无需重复投票。", name, voted_name)
                    details.append(f"{name}组冠军竞猜已投票({voted_name}，已核验)")
                    return True
                if cands:
                    saw_any_select = True
                    if not guess_enabled:
                        details.append(f"{name}组冠军竞猜开放中，未勾选武道会竞猜，跳过")
                        return True
                    # Check if any visible candidate matches our preferred list!
                    page_best = None
                    for cand_name, btn in cands:
                        rank = self._match_preferred_rank(cand_name, preferred)
                        if rank is not None and (page_best is None or rank < page_best[0]):
                            page_best = (rank, cand_name, btn)
                    # Top #1 preferred player (e.g. 秀一) found right here -> vote immediately!
                    if page_best is not None and page_best[0] == 0:
                        return self._confirm_and_verify_guess_vote(page_best[2], page_best[1], name, details)
                    if page_best is not None and (best_pref is None or page_best[0] < best_pref[0]):
                        best_pref = (page_best[0], page_idx, page_best[1])

                if page_idx == 3:
                    break
                prev = cur
                self.nav.swipe(640, 560, 640, 270, ms=420, wait=0.75, check_drift=False)
                cur = self._capture_raw()
                if not self._is_guess_modal(cur):
                    details.append(f"{name}组竞猜弹窗滚动中意外关闭")
                    return False
                if self.nav.vision.screen_diff(prev, cur, roi=(250, 220, 1020, 620)) < 1.5:
                    break

            if not saw_any_select:
                # Scanned all 16 players: neither '选择' nor '已选择' found -> voting window likely closed/in-progress
                details.append(f"{name}组冠军竞猜当前不可投票或已截止（已核验）")
                return True

            # Scroll back to top and vote for best preferred player seen (or #1 seed top-left fallback!)
            for _ in range(3):
                prev = cur
                self.nav.swipe(640, 290, 640, 600, ms=420, wait=0.7, check_drift=False)
                cur = self._capture_raw()
                if not self._is_guess_modal(cur):
                    return False
                if self.nav.vision.screen_diff(prev, cur, roi=(250, 220, 1020, 620)) < 1.5:
                    break

            if best_pref is not None:
                target_rank = best_pref[0]
                for _ in range(4):
                    cands, _, _ = self._read_guess_modal_state(cur)
                    for cand_name, btn in cands:
                        if self._match_preferred_rank(cand_name, preferred) == target_rank:
                            return self._confirm_and_verify_guess_vote(btn, cand_name, name, details)
                    prev = cur
                    self.nav.swipe(640, 560, 640, 270, ms=420, wait=0.7, check_drift=False)
                    cur = self._capture_raw()
                    if not self._is_guess_modal(cur) or self.nav.vision.screen_diff(prev, cur, roi=(250, 220, 1020, 620)) < 1.5:
                        break

            # Fallback: no preferred player qualified in this group -> pick the #1 seed (first verified 「选择」)!
            cands, _, _ = self._read_guess_modal_state(cur)
            if cands:
                pick_name, pick_btn = cands[0]
                return self._confirm_and_verify_guess_vote(pick_btn, pick_name, name, details)
            details.append(f"{name}组冠军竞猜未定位到可点选择按钮")
            return False
        finally:
            self._close_guess_modal()

    # ---------- 淘汰赛单轮跟风投票 & 获胜领奖（16强/8强/4强/季军赛/决赛，2026-12-29 实机核验） ----------
    @staticmethod
    def _parse_vote_pct(text: str) -> Optional[float]:
        m = re.search(r"(\d{1,3}(?:\.\d+)?)\s*%", str(text or ""))
        if not m:
            return None
        try:
            val = float(m.group(1))
            return val if 0.0 <= val <= 100.0 else None
        except ValueError:
            return None

    @staticmethod
    def _knockout_btn_is_active(img, x: int, y: int) -> bool:
        """Live-calibrated HSV test on 淘汰赛 vote buttons (works for BOTH list-layout red buttons
        and 季军赛/冠军赛 splash-layout blue/red buttons!):
        - Active red 投票/已投票: sat_mean ≈ 129..134, colored_px ≈ 1850..2240
        - Active blue 投票/已投票 (季军赛/冠军赛 left): sat_mean ≈ 148.9, colored_px ≈ 2166
        - Disabled gray 投票 (after voting opposite side): sat_mean ≈ 2.6..16, colored_px = 0
        """
        try:
            import cv2
            import numpy as np
            if img is None or img.shape[0] < y + 18 or img.shape[1] < x + 46 or y < 18 or x < 46:
                return False
            patch = img[y - 16 : y + 16, x - 45 : x + 45]
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            colored_px = int(np.count_nonzero((hsv[:, :, 1] >= 60) & (hsv[:, :, 2] >= 75)))
            return colored_px >= 900 and float(hsv[:, :, 1].mean()) >= 55.0
        except Exception:
            return False

    @classmethod
    def _knockout_btn_is_red(cls, img, x: int, y: int) -> bool:
        return cls._knockout_btn_is_active(img, x, y)

    @classmethod
    def _is_knockout_splash_round(cls, round_title: str) -> bool:
        return any(k in (round_title or "") for k in cls.KNOCKOUT_SPLASH_ROUNDS)

    @classmethod
    def _knockout_match_pairs(cls, round_title: str) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
        """Return [(left_btn_xy, right_btn_xy), ...] for the current round's layout:
        - 16强赛/8强赛/4强赛: 4-row list layout at x=218/1066, y=170/288/406/524
        - 季军赛/决赛/冠军赛: full-screen blue-vs-red splash layout at bottom bar (457,565)/(814,563)
        """
        if cls._is_knockout_splash_round(round_title):
            return [(cls.KNOCKOUT_SPLASH_LEFT_XY, cls.KNOCKOUT_SPLASH_RIGHT_XY)]
        return [((cls.KNOCKOUT_LEFT_X, y), (cls.KNOCKOUT_RIGHT_X, y)) for y in cls.KNOCKOUT_ROW_YS]

    @staticmethod
    def _knockout_arrow_visible(img, x: int, y: int) -> bool:
        """Detect bright white ◀ (430,58) or ▶ (860,58) round-switcher triangle."""
        try:
            import cv2
            import numpy as np
            if img is None or img.shape[0] < y + 24 or img.shape[1] < x + 24:
                return False
            patch = img[y - 22 : y + 22, x - 22 : x + 22]
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            white_px = int(np.count_nonzero((hsv[:, :, 2] >= 220) & (hsv[:, :, 1] <= 45)))
            return white_px >= 180
        except Exception:
            return False

    def _dismiss_player_profile_modal(self, img) -> bool:
        """Defensively close 「个人信息 / 搭配」 modal via its top-right X (1130, 118) if ever accidentally opened."""
        top = self.nav.vision.read_text_concat(img, roi=(100, 45, 520, 140)) or ""
        if "个人信息" in top and "搭配" in top:
            self.nav.tap(1130, 118, wait=0.8, check_drift=False)
            return True
        return False

    def _read_knockout_round_header(self, img) -> Tuple[str, str]:
        title = (self.nav.vision.read_text_concat(img, roi=(500, 15, 820, 90)) or "").replace(" ", "")
        sub = (self.nav.vision.read_text_concat(img, roi=(420, 80, 900, 125)) or "").replace(" ", "")
        if "半决赛" in title:
            return "4强赛", sub
        matched_title = next((k for k in self.KNOCKOUT_ROUND_TITLES if k in title), title[:8] or "淘汰赛")
        return matched_title, sub

    def _inspect_knockout_pair(self, img, lxy: Tuple[int, int], rxy: Tuple[int, int]) -> Dict[str, Any]:
        """Inspect one match pair at (lxy, rxy) (works for BOTH list rows and 季军赛/冠军赛 bottom bar!)."""
        lx, ly = lxy
        rx, ry = rxy
        l_txt = (self.nav.vision.read_text_concat(img, roi=(lx - 65, ly - 26, lx + 65, ly + 22)) or "").replace(" ", "")
        r_txt = (self.nav.vision.read_text_concat(img, roi=(rx - 65, ry - 26, rx + 65, ry + 22)) or "").replace(" ", "")
        l_pct_txt = self.nav.vision.read_text_concat(img, roi=(lx - 65, ly + 12, lx + 65, min(715, ly + 56))) or ""
        r_pct_txt = self.nav.vision.read_text_concat(img, roi=(rx - 65, ry + 12, rx + 65, min(715, ry + 56))) or ""
        l_pct = self._parse_vote_pct(l_pct_txt)
        r_pct = self._parse_vote_pct(r_pct_txt)
        l_act = self._knockout_btn_is_active(img, lx, ly)
        r_act = self._knockout_btn_is_active(img, rx, ry)
        return {
            "y": ly,
            "lxy": lxy,
            "rxy": rxy,
            "l_txt": l_txt,
            "r_txt": r_txt,
            "l_pct": l_pct,
            "r_pct": r_pct,
            "l_red": l_act,
            "r_red": r_act,
        }

    def _inspect_knockout_row(self, img, y: int) -> Dict[str, Any]:
        """Inspect one list-layout match row at vertical center `y` (never touches player avatars!)."""
        return self._inspect_knockout_pair(img, (self.KNOCKOUT_LEFT_X, y), (self.KNOCKOUT_RIGHT_X, y))

    def _find_knockout_gift_slot(self, img, round_title: str = "") -> Optional[Tuple[int, int, Tuple[int, int, int, int]]]:
        """Locate the glowing winning-vote gift box on EITHER list rounds (16强/8强/4强, x≈119 / 1165)
        OR full-screen splash rounds (季军赛/决赛/冠军赛, full match body scan)!
        Live-calibrated 2026-12-29: template wudao_ko_gift_ready scores 0.86–1.00 when claimable
        and <0.45 once claimed (gift box disappears completely).
        """
        if not self._is_knockout_splash_round(round_title):
            for y in self.KNOCKOUT_ROW_YS:
                for rx1, rx2 in ((65, 180), (1105, 1220)):
                    slot_roi = (rx1, max(120, y - 52), rx2, min(615, y + 52))
                    hit = self.nav.vision.match_template(img, "wudao_ko_gift_ready", roi=slot_roi, threshold=0.72)
                    if hit is not None:
                        return int(hit[0]), int(hit[1]), slot_roi
        if not round_title or self._is_knockout_splash_round(round_title):
            hit = self.nav.vision.match_template(img, "wudao_ko_gift_ready", roi=(40, 120, 1240, 635), threshold=0.74)
            if hit is not None:
                cx, cy = int(hit[0]), int(hit[1])
                slot_roi = (max(40, cx - 55), max(120, cy - 55), min(1240, cx + 55), min(635, cy + 55))
                return cx, cy, slot_roi
        return None

    def _claim_knockout_rewards_in_current_view(self, group_name: str, round_title: str) -> int:
        """Scan current knockout round screen for winning-vote glowing gift boxes (or free 「领取」 buttons)
        and verify each disappears after 「恭喜获得」 -> 「确定」."""
        claimed = 0
        for _ in range(8):
            self.nav.check_control()
            cur = self._capture_raw()
            if self._dismiss_player_profile_modal(cur):
                continue
            if not self._knockout(cur):
                break

            gift = self._find_knockout_gift_slot(cur, round_title)
            hit_btn = None
            slot_roi = None
            if gift is not None:
                tx, ty, slot_roi = gift
                label = "获胜礼盒"
            else:
                for b in self.nav.vision.find_all_text(cur, list(CLAIM_WORDS) + ["领奖"], roi=(100, 125, 1185, 615)):
                    t = (b.text or "").replace(" ", "").strip()
                    if not any(w in t for w in ("领取", "领奖")) or any(d in t for d in DONE_WORDS):
                        continue
                    if self._button_is_safe(cur, b):
                        hit_btn = b
                        tx, ty = b.cx, b.cy
                        label = b.text
                        break
                if hit_btn is None:
                    break

            logger.info("[武道大会] %s组%s检测到可领竞猜奖励「%s」(%d,%d)，点击领取...",
                        group_name, round_title, label, tx, ty)
            self.nav.tap(tx, ty, wait=1.2, check_drift=False)
            raw = self._capture_raw()
            if self._payment_request(raw):
                self.nav.tap_text(["取消", "关闭", "放弃"], roi=(160, 420, 900, 718), wait=0.8, img=raw, check_drift=False)
                break
            head = self.nav.vision.read_text_concat(raw, roi=(460, 70, 820, 180)) or ""
            if "恭喜获得" in head:
                if self._guess_screenshot_enabled() and hasattr(self.nav, "save_shot"):
                    self.nav.save_shot(raw, f"wudao_guess_reward_{group_name}_{round_title}", subfolder="rewards")
                if not self.nav.tap_text(["确定"], roi=(460, 575, 820, 705), wait=1.0, img=raw, check_drift=False):
                    self.nav.dismiss_reward_popups(2)
            else:
                self.nav.dismiss_reward_popups(2)

            after = self._capture_raw()
            if slot_roi is not None:
                if self.nav.vision.match_template(after, "wudao_ko_gift_ready", roi=slot_roi, threshold=0.70) is not None:
                    logger.warning("[武道大会] %s组%s点击获胜礼盒后图标仍在原位，停止重复点击", group_name, round_title)
                    break
            else:
                still = self.nav.vision.find_text(
                    after, ["领取奖励", "领取", "领奖"],
                    roi=(max(80, tx - 65), max(125, ty - 35), min(1200, tx + 65), min(615, ty + 35)),
                )
                if still is not None and not any(d in still.text for d in DONE_WORDS):
                    logger.warning("[武道大会] %s组%s点击领奖后按钮仍在原位，停止重复点击", group_name, round_title)
                    break
            claimed += 1
            self.note_progress(f"武道大会{group_name}组{round_title}领奖", claimed)
        return claimed

    def _is_knockout_vote_confirm(self, img) -> bool:
        """Detect the live-verified knockout vote confirmation banner:
        「提示 / 感谢你支持该玩家，本次投票后将不能修改，确定投票吗？ [取消] [确定]」.
        Note: top header (4强赛/赛事对阵) stays visible above this translucent modal!
        """
        body = (self.nav.vision.read_text_concat(img, roi=(220, 245, 1060, 465)) or "").replace(" ", "")
        return ("确定投票" in body or ("本次投票后" in body and "不能修改" in body)) and not self._payment_request(img)

    def _confirm_knockout_vote_modal(self, img) -> bool:
        """Confirm 「确定投票吗？」 via yellow 「确定」 button (≈810,525) and verify the banner closes."""
        if not self._is_knockout_vote_confirm(img):
            return False
        btn = self.nav.vision.find_text(img, ["确定", "确认投票", "确认"], roi=(640, 470, 980, 595))
        if btn is None or not self._button_is_safe(img, btn):
            return False
        self.nav.tap(btn.cx, btn.cy, wait=0.9, check_drift=False)
        return True

    def _vote_knockout_current_round(
        self,
        group_name: str,
        details: List[str],
        group_index: Optional[int] = None,
    ) -> Tuple[int, int, str]:
        """Follow-the-crowd voting on the currently displayed knockout round (scrolls for 16强赛's 8 matches!).
        Strictly picks whichever side has higher vote percentage; NEVER taps player avatars or 「观战」.
        Returns (newly_voted_count, already_voted_count, round_title).
        """
        cur = self._capture_raw()
        # If a vote-confirm dialog was already open (e.g. from an interrupted run), dismiss via 取消 so we re-evaluate cleanly.
        if self._is_knockout_vote_confirm(cur):
            cancel = self.nav.vision.find_text(cur, ["取消"], roi=(300, 470, 630, 595))
            if cancel is not None:
                self.nav.tap(cancel.cx, cancel.cy, wait=0.8, check_drift=False)
                cur = self._capture_raw()
        round_title, sub_txt = self._read_knockout_round_header(cur)
        voted_now = 0
        already_voted = 0
        waited_for_crowd = False

        # Scroll up to top first if needed (for 16强赛's 8-match scrollable list)
        max_pages = 3 if "16强" in round_title else 1
        for page_idx in range(max_pages):
            self.nav.check_control()
            cur = self._capture_raw()
            if self._dismiss_player_profile_modal(cur):
                cur = self._capture_raw()
            if not self._knockout(cur):
                break

            for lxy, rxy in self._knockout_match_pairs(round_title):
                row = self._inspect_knockout_pair(cur, lxy, rxy)
                l_txt, r_txt = row["l_txt"], row["r_txt"]
                # Skip rows in progress ('观战'), finished ('胜利'), or empty rows
                if "观战" in l_txt or "观战" in r_txt or "胜利" in l_txt or "胜利" in r_txt:
                    continue
                if "已投票" in l_txt or "已投票" in r_txt:
                    already_voted += 1
                    continue
                # Both buttons must be active colored 「投票」 (disabled gray button means already voted or locked!)
                if not ("投票" in l_txt and "投票" in r_txt and row["l_red"] and row["r_red"]):
                    continue

                l_pct, r_pct = row["l_pct"], row["r_pct"]
                # Live-verified 2026-12-29: when sitting on the page as a new round opens, percentages stay
                # 0.0% vs 0.0% until exiting (←) and re-entering the group from the overview!
                if (
                    not waited_for_crowd
                    and (l_pct is None or l_pct == 0.0)
                    and (r_pct is None or r_pct == 0.0)
                    and any(k in sub_txt for k in ("分钟", "后比赛开始"))
                    and not sub_txt.startswith("0分钟")
                ):
                    waited_for_crowd = True
                    logger.info("[武道大会] %s组%s投票比例暂为0.0%%，等待10秒并刷新拉取大众跟风比例...", group_name, round_title)
                    self.nav.sleep(10.0)
                    if group_index is not None:
                        self.nav.tap(55, 53, wait=1.2, check_drift=False)
                        reentered = self._enter_group(group_index)
                        if reentered is not None and self._knockout(reentered):
                            cur = reentered
                        else:
                            break
                    else:
                        cur = self._capture_raw()
                    if not self._knockout(cur):
                        break
                    row = self._inspect_knockout_pair(cur, lxy, rxy)
                    l_pct, r_pct = row["l_pct"], row["r_pct"]

                # Follow the higher crowd percentage (tie -> left higher seed)
                lp = l_pct if l_pct is not None else 0.0
                rp = r_pct if r_pct is not None else 0.0
                pick_right = rp > lp
                tap_x, tap_y = rxy if pick_right else lxy
                side_lbl = f"右侧({rp:.1f}% vs {lp:.1f}%)" if pick_right else f"左侧({lp:.1f}% vs {rp:.1f}%)"
                logger.info("[武道大会] %s组%s跟风投票 -> %s (%d,%d)...",
                            group_name, round_title, side_lbl, tap_x, tap_y)
                self.nav.tap(tap_x, tap_y, wait=0.9, check_drift=False)
                after = self._capture_raw()
                if self._payment_request(after):
                    self.nav.tap_text(["取消", "关闭", "放弃"], roi=(160, 420, 900, 718), wait=0.8, img=after, check_drift=False)
                    break
                if self._dismiss_player_profile_modal(after):
                    cur = self._capture_raw()
                    continue
                if self._is_knockout_vote_confirm(after):
                    if self._confirm_knockout_vote_modal(after):
                        after = self._capture_raw()
                    else:
                        logger.warning("[武道大会] %s组%s投票确认弹窗未核验确定按钮，安全取消", group_name, round_title)
                        self.nav.tap_text(["取消"], roi=(300, 470, 630, 595), wait=0.8, img=after, check_drift=False)
                        cur = self._capture_raw()
                        continue
                # Verify row transitioned to 已投票 (or opposite side turned gray)
                chk = self._inspect_knockout_pair(after, lxy, rxy)
                if "已投票" in chk["l_txt"] or "已投票" in chk["r_txt"] or (chk["l_red"] != chk["r_red"]):
                    voted_now += 1
                    self.note_progress(f"武道大会{group_name}组{round_title}投票", voted_now)
                cur = after

            if page_idx >= max_pages - 1:
                break
            prev = cur
            self.nav.swipe(640, 540, 640, 190, ms=420, wait=0.8, check_drift=False)
            nxt = self._capture_raw()
            if not self._knockout(nxt) or self.nav.vision.screen_diff(prev, nxt, roi=(140, 140, 1140, 590)) < 1.5:
                break

        if voted_now or already_voted:
            details.append(f"{group_name}组{round_title}跟风投票:本次{voted_now}场/已投{already_voted}场(已核验)")
        elif "进行中" in sub_txt:
            details.append(f"{group_name}组{round_title}进行中({sub_txt[:18]})")
        elif "已结束" in sub_txt:
            details.append(f"{group_name}组{round_title}已结束")
        return voted_now, already_voted, round_title

    def _run_knockout_rounds_group(
        self,
        name: str,
        allow_claim: bool,
        details: List[str],
        group_index: Optional[int] = None,
    ) -> bool:
        """Handle live knockout rounds screen (16强赛/8强赛/4强赛/季军赛/决赛):
        1. Claim any free guess rewards on the current round;
        2. If wudao_guess enabled, follow-the-crowd vote all open matches on the current round;
        3. If allow_claim enabled, step back through previous finished rounds via ◀ (430,58) to claim any
           winning-vote rewards, then return to the current round via ▶ (860,58).
        """
        guess_enabled = self._guess_enabled()
        if not guess_enabled and not allow_claim:
            details.append(f"{name}组处于淘汰赛轮次页（未开启竞猜与领奖，跳过）")
            return True

        frame = self._capture_raw()
        if not self._knockout(frame):
            details.append(f"{name}组淘汰赛页未核验")
            return False

        # Step right ▶ to the latest open round first (in case the screen stayed on a finished earlier round!)
        for _ in range(4):
            cur = self._capture_raw()
            if not self._knockout(cur) or not self._knockout_arrow_visible(cur, *self.KNOCKOUT_NEXT_ARROW_XY):
                break
            prev_title, _ = self._read_knockout_round_header(cur)
            self.nav.tap(self.KNOCKOUT_NEXT_ARROW_XY[0], self.KNOCKOUT_NEXT_ARROW_XY[1], wait=1.0, check_drift=False)
            nxt = self._capture_raw()
            if not self._knockout(nxt):
                break
            cur_title, _ = self._read_knockout_round_header(nxt)
            if cur_title == prev_title:
                break

        total_claimed = 0
        frame = self._capture_raw()
        round_title, _ = self._read_knockout_round_header(frame)
        if allow_claim:
            total_claimed += self._claim_knockout_rewards_in_current_view(name, round_title)

        if guess_enabled:
            self._vote_knockout_current_round(name, details, group_index=group_index)

        # Also step left ◀ across previous finished rounds to sweep any winning-vote rewards!
        if allow_claim:
            steps_left = 0
            for _ in range(4):
                cur = self._capture_raw()
                if not self._knockout(cur) or not self._knockout_arrow_visible(cur, *self.KNOCKOUT_PREV_ARROW_XY):
                    break
                prev_title, _ = self._read_knockout_round_header(cur)
                self.nav.tap(self.KNOCKOUT_PREV_ARROW_XY[0], self.KNOCKOUT_PREV_ARROW_XY[1], wait=1.0, check_drift=False)
                nxt = self._capture_raw()
                if not self._knockout(nxt):
                    break
                cur_title, _ = self._read_knockout_round_header(nxt)
                if cur_title == prev_title:
                    break
                steps_left += 1
                total_claimed += self._claim_knockout_rewards_in_current_view(name, cur_title)
                if "16强" in cur_title:
                    # 16强赛 has 8 matches across 2 scroll screens
                    self.nav.swipe(640, 540, 640, 190, ms=420, wait=0.8, check_drift=False)
                    total_claimed += self._claim_knockout_rewards_in_current_view(name, cur_title)
            for _ in range(steps_left):
                cur = self._capture_raw()
                if not self._knockout(cur) or not self._knockout_arrow_visible(cur, *self.KNOCKOUT_NEXT_ARROW_XY):
                    break
                self.nav.tap(self.KNOCKOUT_NEXT_ARROW_XY[0], self.KNOCKOUT_NEXT_ARROW_XY[1], wait=0.9, check_drift=False)

        if total_claimed > 0:
            details.append(f"{name}组淘汰赛竞猜领奖 {total_claimed} 项（已核验）")
        return True

    def _sweep_previous_knockout_rewards(self, name: str) -> int:
        """Step left ◀ across all previous finished knockout rounds to claim glowing gift boxes,
        then step right ▶ back to the latest round."""
        claimed = 0
        steps_left = 0
        for _ in range(4):
            cur = self._capture_raw()
            if not self._knockout(cur) or not self._knockout_arrow_visible(cur, *self.KNOCKOUT_PREV_ARROW_XY):
                break
            prev_title, _ = self._read_knockout_round_header(cur)
            self.nav.tap(self.KNOCKOUT_PREV_ARROW_XY[0], self.KNOCKOUT_PREV_ARROW_XY[1], wait=1.0, check_drift=False)
            nxt = self._capture_raw()
            if not self._knockout(nxt):
                break
            cur_title, _ = self._read_knockout_round_header(nxt)
            if cur_title == prev_title:
                break
            steps_left += 1
            claimed += self._claim_knockout_rewards_in_current_view(name, cur_title)
            if "16强" in cur_title:
                self.nav.swipe(640, 540, 640, 190, ms=420, wait=0.8, check_drift=False)
                claimed += self._claim_knockout_rewards_in_current_view(name, cur_title)
        for _ in range(steps_left):
            cur = self._capture_raw()
            if not self._knockout(cur) or not self._knockout_arrow_visible(cur, *self.KNOCKOUT_NEXT_ARROW_XY):
                break
            self.nav.tap(self.KNOCKOUT_NEXT_ARROW_XY[0], self.KNOCKOUT_NEXT_ARROW_XY[1], wait=0.9, check_drift=False)
        return claimed

    def _knockout_has_open_vote(self, img, round_title: str = "") -> Tuple[bool, bool]:
        """Return (has_open_colored_vote, all_zero_pct) across visible match pairs (list OR splash!)."""
        has_open = False
        all_zero = True
        for lxy, rxy in self._knockout_match_pairs(round_title):
            row = self._inspect_knockout_pair(img, lxy, rxy)
            lt, rt = row["l_txt"], row["r_txt"]
            if "观战" in lt or "观战" in rt or "胜利" in lt or "胜利" in rt or "已投票" in lt or "已投票" in rt:
                continue
            if "投票" in lt and "投票" in rt and row["l_red"] and row["r_red"]:
                has_open = True
                if (row["l_pct"] or 0.0) > 0.0 or (row["r_pct"] or 0.0) > 0.0:
                    all_zero = False
        return has_open, all_zero

    def _knockout_round_is_finished(self, img, sub_txt: str, round_title: str = "") -> bool:
        """True when visible matches are finished (list: 「胜利」 & no 「观战」/「投票」;
        splash: 「已结束」 in subtitle and no 「观战」 button)."""
        subtitle = re.sub(r"\s+", "", sub_txt or "")
        if any(k in subtitle for k in ("后比赛开始", "进行中", "后开始")):
            return False
        if self._is_knockout_splash_round(round_title):
            if "已结束" not in subtitle:
                return False
            bot = self.nav.vision.read_text_concat(img, roi=(380, 520, 900, 625)) or ""
            return "观战" not in bot
        if "已结束" in subtitle:
            return True
        saw_win = False
        for y in self.KNOCKOUT_ROW_YS:
            row = self._inspect_knockout_row(img, y)
            lt, rt = row["l_txt"], row["r_txt"]
            if "观战" in lt or "观战" in rt or ("投票" in lt and row["l_red"]) or ("投票" in rt and row["r_red"]):
                return False
            if "胜利" in lt or "胜利" in rt:
                saw_win = True
        return saw_win

    def _camp_sleep_with_invite_reject(self, seconds: float) -> None:
        end = time.time() + max(0.5, float(seconds))
        while time.time() < end:
            self.nav.check_control()
            self.nav.sleep(min(3.0, max(0.2, end - time.time())))
            inv_fn = getattr(self.nav, "handle_invite_overlay", None)
            if callable(inv_fn) and getattr(self.nav, "adb", None) is not None:
                try:
                    peek = self.nav.adb.screencap_fast()
                    if peek is not None and peek.size > 0 and self.nav.vision.match_template(
                        peek, "btn_reject", roi=(340, 470, 610, 590), threshold=0.78
                    ):
                        inv_fn(peek, force_reject=True, check_ocr_fallback=True)
                except (StopRequested, KickedOfflineError, ClanWarPreemptError):
                    raise
                except Exception:
                    pass

    def _reenter_knockout_group(self, index: int):
        """Exit current knockout/bracket screen (← 55,53) back to wudao overview and re-enter group `index`
        to force the game client to refresh round transition & live crowd vote percentages!"""
        cur = self._capture_raw()
        if self._knockout(cur) or self._bracket(cur) or self.nav.detect_page(cur) in ("wudao_knockout", "wudao_bracket"):
            self.nav.tap(55, 53, wait=1.2, check_drift=False)
        return self._enter_group(index)

    def run_knockout_camp(self, phase: str = "knockout") -> TaskResult:
        """Clan-War-style highest-priority Wudao knockout camp (19:30 champion / 19:58-21:55 knockout rounds):
        - On non-knockout days, verifies in ~6s that no group is in knockout and returns cleanly so dailies resume.
        - On knockout days (天枢/天璇/天玑/天权), STAYS INSIDE 武道大会淘汰赛 camping every 5-minute voting
          window (auto-refreshing crowd % + follow-the-crowd voting) and claiming all glowing winning gift boxes
          until 决赛 finishes and every round's rewards are claimed!
        """
        from datetime import datetime, timedelta, timezone
        cn_tz = timezone(timedelta(hours=8))
        allow_claim, _ = self._claim_allowed()
        guess_enabled = self._guess_enabled()
        details: List[str] = []

        # Reuse current page if already inside wudao / wudao_bracket / wudao_knockout!
        cur0 = self._capture_raw()
        p0 = self.nav.detect_page(cur0)
        if p0 in ("wudao_knockout", "wudao_bracket") or self._knockout(cur0) or self._bracket(cur0):
            # Step back once to overview so we know exact group index & name cleanly
            self.nav.tap(55, 53, wait=1.2, check_drift=False)
            cur0 = self._capture_raw()
            p0 = self.nav.detect_page(cur0)
        if p0 != "wudao":
            state, ent_details = self._enter_event()
            details.extend(ent_details)
            if state != "entered":
                return super()._finish("partial", details + ["武道大会总览未核验，稍后重试"])

        states = self._group_states(self._capture_raw())
        details.append("四组状态:" + "、".join(f"{n}:{t or '未识别'}" for n, _, t in states))
        ko_indices = [i for i, (_, st, _) in enumerate(states) if st == "knockout"]
        if not ko_indices:
            home = self.nav.return_home(max_steps=6)
            if len(states) != len(self.GROUPS) or any(s == "unknown" for _, s, _ in states):
                return TaskResult(self.display_name, "partial", "武道大会分组状态未识别完整，稍后重试", details=details)
            if not home:
                return TaskResult(self.display_name, "partial", "武道大会退出未核验，稍后重试", details=details)
            return TaskResult(
                self.display_name,
                "ok",
                "今日无进行中的武道大会淘汰赛（已核验退出，恢复日常）",
                details=details + ["今日无进行中的武道大会淘汰赛（已核验退出）"],
            )

        index = ko_indices[0]
        name = states[index][0]
        frame = self._enter_group(index)
        if frame is None:
            self.nav.return_home(max_steps=6)
            return TaskResult(self.display_name, "partial", f"{name}组淘汰赛入口未核验", details=details)

        # Phase A (19:30~19:55): one-shot champion guess on 对阵图, then immediately return to dailies!
        if phase == "champion":
            if self._bracket(frame):
                ok_b = self._run_bracket_group(name, allow_claim, details)
                self.nav.tap(55, 53, wait=1.2, check_drift=False)
                home = self.nav.return_home(max_steps=6)
                ok_b = bool(ok_b and home)
                return TaskResult(
                    self.display_name,
                    "ok" if ok_b else "partial",
                    f"{name}组冠军竞猜已完成（已核验）" if ok_b else f"{name}组冠军竞猜未核验",
                    details=details,
                )
            # Already past champion phase into knockout rounds -> fall through to knockout camp!

        if not self._bracket(frame) and not self._knockout(frame):
            self.nav.return_home(max_steps=6)
            return TaskResult(self.display_name, "partial", f"{name}组对阵图和淘汰赛均未核验", details=details)

        # Phase B (19:58~21:55): CAMP RIGHT INSIDE 武道大会淘汰赛 until 决赛 ends & all rewards claimed!
        logger.info("[武道大会蹲守] 已进入「%s组」淘汰赛，开始全程驻守竞猜与领奖（直至决赛结束并扫完所有礼盒）...", name)
        total_claimed = 0
        total_voted = 0
        swept_rounds: set = set()
        champion_done_here = False
        last_refresh_slot: Optional[int] = None
        completed = False
        end_at = datetime.now(cn_tz).replace(hour=21, minute=55, second=0, microsecond=0)

        # Camping inside 武道大会淘汰赛 naturally shows a mostly-static countdown screen;
        # inhibit freeze_auto_restart for the entire camp so it NEVER force-kills the game mid-round!
        prev_freeze_inh = bool(getattr(self.nav, "_freeze_inhibited", False))
        setattr(self.nav, "_freeze_inhibited", True)
        try:
            while True:
                self.nav.check_control()
                cn_now = datetime.now(cn_tz)
                cn_mins = cn_now.hour * 60 + cn_now.minute
                if cn_now >= end_at:
                    details.append("到达21:55截止时间，未核验决赛结束")
                    logger.info("[武道大会蹲守] 已过北京时间 21:55，执行收尾扫箱后退出蹲守。")
                    if allow_claim and self._knockout(self._capture_raw()):
                        total_claimed += self._claim_knockout_rewards_in_current_view(name, "收尾")
                        total_claimed += self._sweep_previous_knockout_rewards(name)
                    break

                cur = self._capture_raw()
                if self._dismiss_player_profile_modal(cur):
                    continue

                # Still on 对阵图 just before 20:00 (e.g. 19:58): finish champion guess, wait for 20:00:15, then re-enter!
                if self._bracket(cur):
                    if not champion_done_here:
                        self._run_bracket_group(name, allow_claim, details)
                        champion_done_here = True
                    if cn_mins >= 20 * 60:
                        logger.info("[武道大会蹲守] 已到 20:00 淘汰赛开赛时间，退回总览重进「%s组」加载16强赛...", name)
                        self._camp_sleep_with_invite_reject(15.0)
                        re_f = self._reenter_knockout_group(index)
                        if re_f is None:
                            details.append("对阵图重进失败")
                            break
                    else:
                        wait_to_20 = max(5.0, min(20.0, (20 * 60 - cn_mins) * 60 - cn_now.second + 5.0))
                        logger.info("[武道大会蹲守] 当前在「%s组」对阵图，等待 20:00 16强赛开启 (%.0fs)...", name, wait_to_20)
                        self._camp_sleep_with_invite_reject(wait_to_20)
                    continue

                # Kicked back to overview (e.g. tournament just settled or reconnect)
                if self.nav.detect_page(cur) == "wudao":
                    st_now = self._group_states(cur)[index][1]
                    if st_now == "settled":
                        completed = True
                        logger.info("[武道大会蹲守] 「%s组」已变为已结束状态，蹲守圆满结束！", name)
                        break
                    re_f = self._enter_group(index)
                    if re_f is None:
                        self._camp_sleep_with_invite_reject(10.0)
                    continue

                if not self._knockout(cur):
                    # Recover back into wudao -> group if drifted (e.g. network hiccup)
                    self.nav.return_home(max_steps=8)
                    st_ent, _ = self._enter_event()
                    if st_ent != "entered":
                        return TaskResult(self.display_name, "partial", "武道大会蹲守中断且未能重进", details=details)
                    if self._enter_group(index) is None:
                        details.append("重连后未能回到淘汰赛分组")
                        break
                    continue

                # Step right ▶ to latest open round if needed
                for _ in range(4):
                    c_ar = self._capture_raw()
                    if not self._knockout(c_ar) or not self._knockout_arrow_visible(c_ar, *self.KNOCKOUT_NEXT_ARROW_XY):
                        break
                    pt, _ = self._read_knockout_round_header(c_ar)
                    self.nav.tap(self.KNOCKOUT_NEXT_ARROW_XY[0], self.KNOCKOUT_NEXT_ARROW_XY[1], wait=1.0, check_drift=False)
                    nt, _ = self._read_knockout_round_header(self._capture_raw())
                    if nt == pt:
                        break

                cur = self._capture_raw()
                round_title, sub_txt = self._read_knockout_round_header(cur)

                # 1) Claim any glowing winning gift boxes visible on the current round immediately!
                if allow_claim:
                    c_now = self._claim_knockout_rewards_in_current_view(name, round_title)
                    total_claimed += c_now
                    if "16强" in round_title and c_now > 0:
                        self.nav.swipe(640, 540, 640, 190, ms=420, wait=0.8, check_drift=False)
                        total_claimed += self._claim_knockout_rewards_in_current_view(name, round_title)
                        self.nav.swipe(640, 190, 640, 540, ms=420, wait=0.8, check_drift=False)
                    # Sweep ◀ previous rounds once every time we land on a new round (claims finished prev-round boxes!)
                    if round_title not in swept_rounds:
                        total_claimed += self._sweep_previous_knockout_rewards(name)
                        swept_rounds.add(round_title)
                        cur = self._capture_raw()
                        round_title, sub_txt = self._read_knockout_round_header(cur)

                # 2) If voting is open on this round -> wait ~35s + re-enter if 0.0%, then follow-the-crowd vote!
                if guess_enabled:
                    has_open, all_zero = self._knockout_has_open_vote(cur, round_title)
                    if has_open:
                        if all_zero and any(k in sub_txt for k in ("分钟", "后比赛开始")) and not sub_txt.startswith("0分钟"):
                            logger.info("[武道大会蹲守] %s组%s刚开票(0.0%%)，等待35秒后重进拉取大众跟风比例...", name, round_title)
                            self._camp_sleep_with_invite_reject(35.0)
                            re_f = self._reenter_knockout_group(index)
                            if re_f is None or not self._knockout(re_f):
                                continue
                        v_now, _, _ = self._vote_knockout_current_round(name, details, group_index=index)
                        total_voted += v_now
                        # After voting a newly-opened round, sweep ◀ once more in case previous round just finished!
                        if allow_claim and v_now > 0:
                            total_claimed += self._sweep_previous_knockout_rewards(name)
                        continue

                # 3) Check if 决赛 / 冠军赛 (Bo3: 3局两胜!) has genuinely finished -> final full sweep across all rounds & 对阵图!
                #    During Bo3 Game 2/3 intermission, subtitle shows 「X分钟XX秒后比赛开始」 (NOT 「已结束」),
                #    so we NEVER exit early between games of a Bo3!
                is_final_round = round_title in ("决赛", "冠军赛")
                if is_final_round and self._knockout_round_is_finished(cur, sub_txt, round_title):
                    completed = True
                    logger.info("[武道大会蹲守] %s组%s已结束，等待2.5秒后执行全轮次收尾领箱核验...", name, round_title)
                    self._camp_sleep_with_invite_reject(2.5)
                    if allow_claim:
                        total_claimed += self._claim_knockout_rewards_in_current_view(name, round_title)
                        total_claimed += self._sweep_previous_knockout_rewards(name)
                        # Also check 赛事对阵 (1214,109) -> 对阵图「冠军竞猜」 red dot in case champion-guess reward unlocked!
                        cur_f = self._capture_raw()
                        if self._knockout(cur_f):
                            br_btn = self.nav.vision.find_text(cur_f, "赛事对阵", roi=(1135, 70, 1275, 140))
                            if br_btn is not None:
                                self.nav.tap(br_btn.cx, br_btn.cy, wait=1.3, check_drift=False)
                                br_img = self._capture_raw()
                                if self._bracket(br_img) and self.guess_button_has_red_dot(br_img):
                                    logger.info("[武道大会蹲守] 对阵图「冠军竞猜」检测到红点，进入核验领取冠军竞猜奖励...")
                                    self._run_bracket_group(name, allow_claim=True, details=details)
                                if self._bracket(self._capture_raw()):
                                    self.nav.tap(55, 53, wait=1.0, check_drift=False)
                    logger.info("[武道大会蹲守] ✓ %s组淘汰赛全部轮次蹲守完成（累计跟风投票%d场，领取获胜礼盒%d个）！",
                                name, total_voted, total_claimed)
                    break

                # 4) Refresh client view right after each round boundary (:00/:15/:30/:45 + 35s) in case the
                #    screen stayed cached on the old finished round or 0.0%!
                cur_slot = cn_mins // 15
                if (cn_mins % 15 == 0 and cn_now.second >= 35) and last_refresh_slot != cur_slot:
                    last_refresh_slot = cur_slot
                    logger.info("[武道大会蹲守] 已过整点开票窗口(%02d:%02d:%02d)，刷新重进「%s组」读取新一轮与大众比例...",
                                cn_now.hour, cn_now.minute, cn_now.second, name)
                    self._reenter_knockout_group(index)
                    continue

                logger.info("[武道大会蹲守] 驻守「%s组·%s」等待下一轮开票/开箱 (%s，累计投%d场/领%d箱)...",
                            name, round_title, sub_txt[:22] or "进行中", total_voted, total_claimed)
                self._camp_sleep_with_invite_reject(15.0)
        finally:
            setattr(self.nav, "_freeze_inhibited", prev_freeze_inh)
            setattr(self.nav, "_last_change_ts", time.time())

        # Cleanly exit back to Home!
        for _ in range(2):
            c_ex = self._capture_raw()
            if self.nav.detect_page(c_ex) in ("wudao_knockout", "wudao_bracket", "wudao") or self._knockout(c_ex) or self._bracket(c_ex):
                self.nav.tap(55, 53, wait=1.2, check_drift=False)
        home = self.nav.return_home(max_steps=6)
        if not completed or not home:
            reason = "未核验决赛结束" if not completed else "退出未核验"
            summary = f"武道大会{name}组{reason}（投票{total_voted}场，领奖{total_claimed}项），保留待复核"
            return TaskResult(self.display_name, "partial", summary, details=details + [summary])
        summary = f"武道大会{name}组淘汰赛蹲守完成（跟风投票{total_voted}场，领奖{total_claimed}项，已核验）"
        details.append(summary)
        return TaskResult(self.display_name, "ok", summary, details=details)

    def run(self):
        self._wudao_top_recheck=False
        self._wudao_character_changed=False
        playing = self.auto_combat and not self.knockout_only
        if playing and (blocked := self.prepare_squad()):
            return blocked
        state,details=self._enter_event()
        if state!="entered":
            return super()._finish("error" if state=="hub_error" else "partial",
                                    details+["武道大会总览未核验"])
        states=self._group_states(self._capture_raw())
        details.append("四组状态:"+"、".join(f"{n}:{t or '未识别'}" for n,_,t in states))
        incomplete=len(states) != len(self.GROUPS) or any(s=="unknown" for _,s,_ in states)
        allow_claim,_=self._claim_allowed()
        points_entered=False
        # A past group's unavailable knockout/settled screen must never
        # block the currently open points/knockout group.
        order=sorted(range(len(states)),key=lambda i: states[i][1] not in ("active","knockout"))
        for index in order:
            name,state,_=states[index]
            if state not in ("active", "knockout"):
                continue
            if self.knockout_only and state != "knockout":
                continue
            frame=self._enter_group(index)
            if frame is None:
                incomplete = True
                details.append(f"{name}组详情未核验")
                if self.nav.detect_page(self._capture_raw())=="wudao":continue
                break
            if self._knockout(frame):
                if not self._run_knockout_rounds_group(name,allow_claim,details,group_index=index):incomplete=True
            elif self._bracket(frame):
                if not self._run_bracket_group(name,allow_claim,details):incomplete=True
            elif self._detail(frame) and state=="active":
                points_entered=True
                if not self._run_points_group(index,name,allow_claim,details):incomplete=True
            else:
                incomplete=True
                details.append(f"{name}组{state}阶段奖励/竞猜尚未核验")
            frame=self._capture_raw()
            if self.nav.detect_page(frame) in ("wudao_detail","wudao_bracket","wudao_knockout") or self._bracket(frame) or self._knockout(frame):
                self.nav.tap(55,53,wait=1.2,check_drift=False)
            if self.nav.detect_page(self._capture_raw())!="wudao":
                details.append("未回到武道大会总览，剩余分组待复核")
                incomplete=True
                break
        from datetime import datetime, timedelta, timezone
        cn_now = datetime.now(timezone(timedelta(hours=8)))
        phase = self.calendar_phase(cn_now)
        # A final camp receipt plus a final post-window scan is required to
        # seal a knockout day; a single successful vote is not day completion.
        final_camp_verified = False
        if phase == "knockout" and (cn_now.hour*60+cn_now.minute >= 22*60+15 or cn_now.hour < 5):
            try:
                final_rec = self._checkpoint_store().get_record("_wudao_knockout_done",day=self._game_day(cn_now))
                final_camp_verified = bool(final_rec and "淘汰赛蹲守完成" in final_rec.get("summary", "") and "已核验" in final_rec.get("summary", ""))
            except Exception:
                pass
        top_status,top_summary="absent",""
        earlier = getattr(self.nav, "_wudao_top_this_run", None)
        off_check = phase == "off" and not self.knockout_only and not any(
            state in ("active", "knockout", "unknown") for _, state, _ in states
        )
        if allow_claim and off_check and isinstance(earlier, tuple) and earlier[0] == self._game_day(cn_now):
            top_status, top_summary = "ok", earlier[1]
            details.append("休赛日复用本轮已核验的顶部武道奖励")
        elif allow_claim and (self._wudao_top_recheck or off_check or final_camp_verified):
            from nmd3.tasks.basic_daily import LimitedEventTask
            top_status,top_summary,_=LimitedEventTask.claim_wudao_top_from_home(self.nav)
            details.append(top_summary)
            if top_status=="partial":incomplete=True
        # Today's points and tomorrow's knockout are distinct, as is the
        # next group. Only seal a day when there is no further stage today.
        top_verified = (not allow_claim or (self._wudao_top_recheck and
                        top_status == "ok" and all(f"{name}已领取" in top_summary
                        for name, state, _ in states if state == "active")))
        points_done = (phase == "points" and points_entered and not incomplete
                       and top_verified and not self.knockout_only
                       and not any(state in ("unknown", "knockout", "countdown") for _, state, _ in states))
        off_done = (phase == "off" and not incomplete and (not allow_claim or top_status=="ok")
                    and not any(state in ("active", "knockout") for _, state, _ in states))
        knockout_done = (final_camp_verified and not incomplete and (not allow_claim or top_status=="ok")
                         and not any(state in ("active", "knockout", "unknown") for _,state,_ in states))
        if points_done or off_done or knockout_done:
            result=super()._finish("ok", ["武道大会今日全部已核验完成" + ("；领奖已核验" if allow_claim else "；领奖未启用")]+details)
        else:
            result=super()._finish("partial" if incomplete else "skipped",
                                    details+["待后续赛事阶段或时间窗口复核"])
        default_slot = squad_slot(self.cfg)
        if (self._wudao_character_changed or (playing and self.required_squad_slot() != default_slot)) and default_slot > 0:
            # Wudao chooses a temporary required ninja. Restore the user's
            # saved daily squad before handing control to the next module.
            if self.nav.switch_squad_preset(default_slot):
                note=f"武道结束已核验恢复默认小队方案{default_slot}"
            else:
                note=f"武道结束默认小队方案{default_slot}未核验恢复"
                result.status="partial"
            result.details.append(note);result.summary+="；"+note
        return result

class ClanLeagueTask(SafeEventTask):
    """家族联赛巡检（鹦鹉家族项，原禁止勾选）。

    2026-12-21 实机：家族大厅中段（商品/备战副本）与右厅（首领/家族战/深渊传送门）
    均无家族联赛入口。防御式实现：大厅+右厅按文字找入口，只扫免费领取；
    开关 parrot.clan.clan_league（默认关）。
    """

    task_id = "clan_league"
    checkpoint_exempt = True  # New event/league rewards may unlock later; only verified claims are acted on.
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
