"""Shop & Summon daily tasks: Shenlong Contract, Mystery Shop, Bounty C/D Books, Free Gold/Silver Summons & 10-Day Sign-in."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from nmd3.tasks.base import BaseTask, TaskResult, read_zones_safe
from nmd3.core.navigator import GameNavigator

logger = logging.getLogger("nmd3.tasks.shop_summon")
CN_TZ = timezone(timedelta(hours=8))

SHOP_BOTTOM_BAR_ROI = (100, 645, 1265, 720)
SHOP_BOTTOM_TAB_NAMES = ("超值特惠", "外观商店", "限购商店", "神秘商店")
LIMIT_SHOP_RIGHT_TAB_ROI = (1050, 95, 1278, 655)


def _shop_shortage_or_topup(text: str) -> bool:
    """Actual shortage/top-up cues, not ordinary item descriptions."""
    t = re.sub(r"\s+", "", text or "")
    if any(k in t for k in ("忍币不足", "勾玉不足", "龙玉不足", "饭团不足", "余额不足", "资源不足", "材料不足", "货币不足", "数量不足", "神龙之血不足", "龙血不足", "钥匙不足", "银钥匙不足", "金币不足", "余额不够", "不足以", "是否充值", "确认充值", "充值确认", "确认支付", "支付订单")):
        return True
    return "龙玉充值" in t and any(k in t for k in ("一个龙玉", "一小串龙玉", "一大串龙玉", "一袋龙玉", "一箱龙玉", "首充双倍"))


def _shop_currency_spend(text: str, currencies=("勾玉", "龙玉")) -> bool:
    """Spend instruction paired with currency, not a balance/description."""
    t = re.sub(r"\s+", "", text or "")
    t = re.sub(r"(?:不|无需|无须|不会|未|免)(?:再)?(?:消耗|花费|扣除|支付)(?:[0-9,，]+)?(?:个|枚|点)?(?:勾玉|龙玉)", "", t)
    for currency in currencies:
        c = re.escape(currency)
        if re.search(r"(?:消耗|花费|支付|扣除)(?:[0-9,，.]+)?(?:个|枚|点)?"+c,t) or re.search(r"(?:是否使用|确认使用|购买所需|需要)[0-9,，.]+(?:个|枚|点)?"+c,t):
            return True
        if re.search(r"(?:消耗|花费|支付|扣除)"+c+r"[0-9,，.]+",t):
            return True
    return False


def _unexpected_shop_payment(text: str) -> bool:
    t = re.sub(r"\s+", "", text or "")
    return _shop_shortage_or_topup(t) or _shop_currency_spend(t) or GameNavigator.looks_like_payment_request_text(t)


def _cancel_shop_payment(nav, img, roi=(200,420,1000,710), wait=.8):
    """Only cancel recognized payment/shortage; never guess confirmation coordinates."""
    if nav.tap_text(["取消", "关闭", "放弃", "返回"], roi=roi, wait=wait, img=img, check_drift=False):
        return True
    find_x = getattr(nav, "_find_close_x", None)
    xy = find_x(img,roi=(850,35,1275,245),threshold=.82) if callable(find_x) else None
    if isinstance(xy,tuple) and len(xy)==2 and all(isinstance(n,(int,float)) for n in xy):
        nav.tap(int(xy[0]),int(xy[1]),wait=wait,check_drift=False)
        return True
    return False


def _tap_shop_bottom_tab(
    nav,
    keywords: List[str],
    verify_fn=None,
    fallback_xy: Optional[Tuple[int, int]] = None,
    wait: float = 1.1,
) -> Tuple[bool, object]:
    """OCR-locate a bottom Shop navigation tab (超值特惠 / 限购商店 / 神秘商店) before tapping.
    Never blindly clicks shifted fixed coordinates when other bottom tabs are readable; verifies landing via verify_fn.
    """
    last_img = None
    for attempt in range(3):
        cur = nav.capture()
        last_img = cur
        if verify_fn is not None and verify_fn(cur):
            return True, cur
        # Close 神龙契约 overlay if still covering bottom tabs
        if nav.vision.has_text(
            cur,
            ["今日已领取", "总计可领取", "每30次额外领取", "专属头框", "专属头像框", "限购商店购买次数"],
            roi=(240, 180, 1275, 620),
        ):
            nav.tap(640, 35, wait=0.8, check_drift=False)
            continue
        box = (
            nav.vision.find_text(cur, keywords, roi=SHOP_BOTTOM_BAR_ROI)
            if hasattr(nav.vision, "find_text")
            else None
        )
        if box is not None and any(k in (box.text or "") for k in keywords) and box.cy >= SHOP_BOTTOM_BAR_ROI[1]:
            nav.tap(box.cx, box.cy, wait=wait)
        else:
            bot_txt = nav.vision.read_text_concat(cur, roi=SHOP_BOTTOM_BAR_ROI)
            if any(t in bot_txt for t in SHOP_BOTTOM_TAB_NAMES):
                logger.warning("[商店] 底部导航栏(%s)未找到目标页签 %s，拒绝盲点固定坐标。", bot_txt[:40], keywords)
                return False, cur
            if fallback_xy is not None:
                nav.tap(fallback_xy[0], fallback_xy[1], wait=wait)
            else:
                return False, cur
        after = nav.capture()
        last_img = after
        if verify_fn is None or verify_fn(after):
            return True, after
    return False, last_img


def _tap_limit_shop_subtab(
    nav,
    keywords: List[str],
    verify_keywords: List[str],
    verify_roi: Tuple[int, int, int, int] = (10, 105, 1095, 645),
    wait: float = 1.1,
) -> Tuple[bool, object]:
    """OCR-locate & scroll (if needed) a right-sidebar sub-tab inside 限购商店 (每周特惠/悬赏商店/宝物养成),
    tap its OCR box, and strictly verify the right-hand product area switched before interacting!
    """
    last_img = None
    for scroll_step in range(3):
        cur = nav.capture()
        last_img = cur
        if verify_keywords and hasattr(nav.vision, "has_text") and nav.vision.has_text(cur, verify_keywords, roi=verify_roi):
            return True, cur
        box = (
            nav.vision.find_text(cur, keywords, roi=LIMIT_SHOP_RIGHT_TAB_ROI)
            if hasattr(nav.vision, "find_text")
            else None
        )
        if box is not None and any(k in (box.text or "") for k in keywords) and box.cx >= LIMIT_SHOP_RIGHT_TAB_ROI[0]:
            for _tap_try in range(2):
                nav.tap(box.cx, box.cy, wait=wait)
                after = nav.capture()
                last_img = after
                if not verify_keywords or (hasattr(nav.vision, "has_text") and nav.vision.has_text(after, verify_keywords, roi=verify_roi)):
                    return True, after
            return False, last_img
        if scroll_step == 0:
            nav.swipe(1192, 540, 1192, 180, ms=420, wait=0.7)
        elif scroll_step == 1:
            nav.swipe(1192, 180, 1192, 540, ms=420, wait=0.7)
    logger.warning("[限购商店] 右侧栏未定位到子页签 %s，拒绝盲点固定坐标！", keywords)
    return False, last_img


class ShenlongContractTask(BaseTask):
    task_id = "shenlong_contract"
    display_name = "神龙契约每日领取"

    def __init__(self, nav, cfg):
        super().__init__(nav, cfg)
        # Set True by DailyRunner when MysteryShopTask runs immediately after, avoiding exit+re-enter of 商店!
        self.stay_in_shop: bool = False

    def is_enabled(self) -> bool:
        return bool(self.cfg.get("daily", {}).get("shenlong_contract", True))

    def _checkpoint_can_skip(self,record):
        summary=record.get("summary","")
        return "续费提示态" not in summary and super()._checkpoint_can_skip(record) and ("未开通神龙契约" in summary or "神龙累计奖励进度" in summary or "神龙累计30次额外奖励已领取" in summary)

    def _enter_shop_or_reuse(self) -> bool:
        cur = self.nav.capture(check_drift=False)
        if self.nav.detect_page(cur) == "shop":
            self.nav.set_expected_pages({"shop"})
            return True
        return self.nav.goto_home_entry("shop", wait=1.6, expected_pages={"shop"})

    def _is_contract_modal_open(self, img) -> bool:
        """True if the 月卡·神龙契约 overlay is currently visible.
        IMPORTANT: NEVER match '神龙契约' itself because the underlying 超值特惠 card also displays '神龙契约'!
        """
        modal_txt = self.nav.vision.read_text_concat(img, roi=(240, 180, 1265, 560))
        return any(
            k in modal_txt
            for k in ("总计可领取", "每30次额外领取", "专属头框", "专属头像框", "限购商店购买次数", "今日已领取")
        )

    def _close_contract_popup_stay_in_shop(self) -> None:
        """Close the 神龙契约 overlay cleanly while staying inside 商店 (taps safe dark margins ONLY — NEVER ← back arrow!)."""
        for attempt in range(4):
            # Safe empty top dark margin (640, 35) / bottom-left margin (120, 680) closes ONLY the modal, never exits 商店!
            if attempt % 2 == 0:
                self.nav.tap(640, 35, wait=0.75, check_drift=False)
            else:
                self.nav.tap(120, 680, wait=0.75, check_drift=False)
            cur = self.nav.capture(check_drift=False)
            bot_txt = self.nav.vision.read_text_concat(cur, roi=(150, 645, 1180, 718))
            if any(k in bot_txt for k in ("限购商店", "神秘商店", "外观商店", "超值特惠")) and not self._is_contract_modal_open(cur):
                return

    def _find_shenlong_card(self, img):
        """Locate the 神龙契约 card on 超值特惠 without false-matching any paid 神龙礼包/神龙之血 card."""
        roi = (0, 120, 1280, 620)
        box = self.nav.vision.find_text(img, ["神龙契约", "神龙契"], roi=roi)
        if box:
            return box
        for b in self.nav.vision.ocr(img, roi=roi):
            if "神龙" in b.text and not any(bad in b.text for bad in ("礼包", "之血", "龙血")):
                return b
        return None

    def _contract_milestone_progress(self, img):
        text = self.nav.vision.read_text_concat(img, roi=(20,545,220,605)) or ""
        m = re.search(r"(?:已领取|己领取)\s*(\d+)\s*次", text)
        return int(m.group(1)) if m else None

    @staticmethod
    def _contract_milestone_glowing(img) -> bool:
        # Live 30/30 showed a large white-gold glow, not a small red badge.
        patch=img[510:605,1150:1268]
        if patch.size == 0:return False
        hsv=cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)
        return float(((hsv[:,:,2]>=245)&(hsv[:,:,1]<=55)).mean()) > .20

    def _claim_contract_milestone(self, img):
        if not self._is_contract_modal_open(img):
            return False,"神龙累计30次奖励页面未核验"
        count=self._contract_milestone_progress(img)
        if count is None:
            return False,"神龙累计30次进度未核验"
        if count < 30:
            return True,f"神龙累计奖励进度{count}/30(未到领取条件)"
        marker=(self.nav.vision.read_text_concat(img,roi=(1150,598,1260,640)) or "").replace(" ","")
        if "30次" not in marker or not self._contract_milestone_glowing(img):
            return False,f"神龙累计{count}/30但奖励入口未核验，不盲点"
        self.nav.tap(1210,560,wait=1.2,check_drift=False)
        self.nav.dismiss_reward_popups(3)
        for _ in range(3):
            after=self.nav.capture(check_drift=False)
            if self._is_contract_modal_open(after):
                new_count=self._contract_milestone_progress(after)
                if new_count is not None and new_count <= count-30 and not self._contract_milestone_glowing(after):
                    return True,f"神龙累计30次额外奖励已领取(进度{count}→{new_count}，已核验)"
            self.nav.sleep(.5)
        return False,"神龙累计30次奖励点击后未核验进度归零，禁止重复点击"

    def run(self) -> TaskResult:
        if not self._enter_shop_or_reuse():
            return TaskResult(self.display_name, "error", "无法打开商店")

        # OCR-locate 超值特惠 bottom tab (never blind-tap shifted coordinates!) then locate 神龙契约 card
        _tap_shop_bottom_tab(self.nav, ["超值特惠", "超值"], fallback_xy=(313, 693), wait=1.0)
        box = None
        prev_img = None
        for swipe_try in range(4):
            img = self.nav.capture()
            box = self._find_shenlong_card(img)
            if box:
                break
            if prev_img is not None and self.nav.vision.screen_diff(prev_img, img, roi=(40, 120, 1240, 630)) < 1.5:
                break
            prev_img = img
            if swipe_try < 3:
                self.nav.swipe(1050, 400, 200, 400, ms=450, wait=0.9)

        if not box:
            # Fallback in case 超值特惠 was reused while already scrolled to the far right
            for _ in range(2):
                self.nav.swipe(200, 400, 1050, 400, ms=450, wait=0.9)
                img = self.nav.capture()
                box = self._find_shenlong_card(img)
                if box:
                    break

        if not box:
            if not self.stay_in_shop:
                self.nav.return_home()
            return TaskResult(self.display_name, "error", "未在商店超值特惠中定位到「神龙契约」入口，无法确认是否已领")

        self.nav.tap(box.cx, box.cy + 40, wait=1.3)
        img = self.nav.capture()
        if not self._is_contract_modal_open(img):
            # Retry opening once in case the first tap was absorbed by animation
            self.nav.tap(box.cx, box.cy + 40, wait=1.4)
            img = self.nav.capture()
        if not self._is_contract_modal_open(img):
            if self.stay_in_shop:
                self._close_contract_popup_stay_in_shop()
            else:
                self.nav.return_home()
            return TaskResult(self.display_name, "error", "点击神龙契约卡片后未核验打开契约弹窗，无法确认状态")
        return self._claim_contract_from_modal(img)

    def claim_home_offer(self, home) -> TaskResult:
        """动态入口可能换成武道会，只认主界面神龙契约文字和独立弹窗。"""
        entry = self.nav.vision.find_text(home, ["神龙契约"], roi=(82, 373, 206, 421))
        if not entry or not self.nav.is_home(home):
            return TaskResult(self.display_name, "skipped", "主界面无神龙契约入口")
        self.nav.tap(entry.cx, entry.cy - 22, wait=1.5, check_drift=False)
        img = self.nav.capture(handle_interrupts=False, check_drift=False)
        if not self._is_contract_modal_open(img):
            self.nav.return_home()
            return TaskResult(self.display_name, "partial", "神龙契约直达弹窗未核验")
        return self._claim_contract_from_modal(img)

    def _claim_contract_from_modal(self, img) -> TaskResult:
        right_roi = (1020, 250, 1265, 500)
        right_txt = self.nav.vision.read_text_concat(img, roi=right_roi)
        left_txt = self.nav.vision.read_text_concat(img, roi=(30, 450, 280, 560))
        prog_txt = self.nav.vision.read_text_concat(img, roi=(20, 545, 220, 605))
        count_before = self._contract_milestone_progress(img)
        claimed = False
        already = any(k in right_txt for k in ("今日已领取", "今日已领", "已领取"))
        owned = ("剩余" in left_txt) or ("已领取" in prog_txt)
        is_unowned_buy = (
            "购买" in right_txt
            or "开通" in right_txt or "续费" in right_txt
            or self.nav.vision.has_rmb_symbol(img, roi=(1000, 250, 1270, 500))
            or self.nav.vision.has_longyu_icon(img, roi=(1000, 250, 1270, 500), check_gold_pixels=False)
        )
        # 必须同时有已开通证据（剩余天数/进度已领取）且 OCR 到领取按钮才点，
        # 删除盲点 fallback，防未开通促销页误开购买（2026-12-20 审查）。
        owned_strong = ("剩余" in left_txt and "天" in left_txt) or ("已领取" in prog_txt)
        # Live-verified 2026-12-31 (shenlong_renewal_2days_live.png): when <=3 days remain AND today's bag
        # is already claimed, the right panel replaces 「今日已领取」 with 「月卡 ¥18 续费 / 季卡 ￥45 续费」!
        # NEVER tap those RMB renewal buttons; still verify the independent free 30-day cumulative pouch.
        is_renewal_prompt = (
            owned_strong
            and "续费" in right_txt
            and not any(k in right_txt for k in ("领取", "可领取"))
        )
        if not already and owned_strong and not is_unowned_buy and not is_renewal_prompt:
            claim_box = self.nav.vision.find_text(img, ["领取"], roi=right_roi)
            if claim_box and claim_box.text.strip() in ("领取", "点击领取", "立即领取"):
                self.nav.tap(claim_box.cx, claim_box.cy, wait=1.2)
                self.nav.dismiss_reward_popups(2)
                claimed = True

        # Daily and cumulative milestone are independent, even when today's daily bag was claimed earlier
        # or replaced by the <=3-day RMB renewal card.
        verify_img = self.nav.capture() if claimed else img
        verify_right = self.nav.vision.read_text_concat(verify_img, roi=right_roi) if claimed else right_txt
        count_after = self._contract_milestone_progress(verify_img) if claimed else None
        progressed = claimed and count_before is not None and count_after == count_before + 1
        milestone_ok, milestone_msg = True, ""
        if owned_strong and (not is_unowned_buy or is_renewal_prompt):
            milestone_ok, milestone_msg = self._claim_contract_milestone(verify_img)

        if self.stay_in_shop:
            logger.info("[神龙契约] 后续留在商店内继续执行，关闭契约弹窗无缝切换...")
            self._close_contract_popup_stay_in_shop()
        else:
            self.nav.return_home()
        if progressed or any(k in verify_right for k in ("今日已领取", "今日已领", "已领取")):
            daily_msg = "已领取神龙契约每日奖励(已核验)" if claimed else "神龙契约今日已领取(已核验)"
            return TaskResult(self.display_name, "ok" if milestone_ok else "partial", "；".join(x for x in (daily_msg,milestone_msg) if x))
        if owned_strong and "续费" in verify_right and not any(k in verify_right for k in ("领取", "可领取")):
            rem_tag = left_txt.strip() if "剩余" in left_txt else "临期"
            daily_msg = f"神龙契约续费提示态({rem_tag})，未核验今日领取，已跳过续费"
            return TaskResult(self.display_name, "partial", "；".join(x for x in (daily_msg, milestone_msg) if x))
        if "购买" in verify_right or "开通" in verify_right or (not owned and is_unowned_buy):
            return TaskResult(self.display_name, "ok", "当前未开通神龙契约，安全跳过")
        return TaskResult(self.display_name, "error", f"未能核验神龙契约领取状态 (右侧文字={verify_right})")


class MysteryShopTask(BaseTask):
    idempotent = False  # spends currency; never replay whole task after an error
    task_id = "mystery_shop"
    display_name = "神秘商店忍币自动扫货"
    expectations = (
        "只买配置勾选的忍币区商品，未勾选的勾玉/龙玉项绝不购买",
        "勾玉刷新次数严格按配置（默认 0 次不刷新）",
    )

    # Exact 8-card layout in 1280x720 (verified against e07c_shop_mystery.png)
    # Each tuple: (card_roi, title_roi, count_roi, price_roi)
    SLOTS: List[Tuple[Tuple[int, int, int, int], ...]] = []
    for _row_y1, _row_y2 in [(112, 368), (378, 632)]:
        for _col_x1, _col_x2 in [(18, 245), (253, 480), (488, 715), (723, 950)]:
            SLOTS.append(
                (
                    (_col_x1, _row_y1, _col_x2, _row_y2),
                    (_col_x1 + 5, _row_y1 + 2, _col_x2 - 5, _row_y1 + 42),
                    (_col_x1 + 5, _row_y1 + 42, _col_x2 - 5, _row_y1 + 82),
                    (_col_x1 + 5, _row_y2 - 54, _col_x2 - 5, _row_y2 - 2),
                )
            )

    # Mystery Shop daily paid (Jade) refresh limit in-game ('剩余 10 次')
    DAILY_JADE_REFRESH_CAP: int = 10

    @staticmethod
    def parse_refresh_remaining(txt: str) -> Optional[int]:
        """Parse remaining paid refresh count (e.g. '20刷新 剩余10次' -> 10)."""
        if not txt:
            return None
        m = re.search(r"剩余[^\d]*(\d+)", txt)
        if m:
            val = int(m.group(1))
            if 0 <= val <= 20:
                return val
        return None

    def is_enabled(self) -> bool:
        ms = self.cfg.get("daily", {}).get("mystery_shop", {})
        if not bool(ms.get("enabled", True)):
            return False
        buy_items = ms.get("buy_items") or {}
        jade_buy_items = self._effective_jade_buy_cfg(ms)
        jade_frags = self._effective_jade_frag_cfg(ms)
        try:
            refresh_enabled = int(ms.get("jade_refresh_count", 0)) > 0
        except (TypeError,ValueError):
            refresh_enabled = False
        return (
            any(bool(v) for v in buy_items.values())
            or any(bool(v) for v in jade_buy_items.values())
            or any(bool(v) for v in jade_frags.values())
            or refresh_enabled
        )

    def _should_buy_title(self, title: str, buy_cfg: Dict[str, bool]) -> bool:
        t = title.strip()
        if not t:
            return False
        # Keyword family mapping (matches reference script's 11+ categories)
        mapping = [
            ("属性石", ["纹石", "属性石", "风石", "火石", "雷石", "水石", "随机石"]),
            ("悬赏奖册", ["奖册"]),
            ("悬赏令", ["悬赏令", "悬赏"]),
            ("图卷", ["图卷", "残卷"]),
            ("宝物", ["宝物"]),
            ("锤子", ["锤"]),
            ("外观券", ["外观券"]),
            ("银钥匙", ["银钥匙"]),
            ("金钥匙", ["金钥匙"]),
            ("复活人偶", ["复活人偶", "人偶"]),
            ("神龙之血", ["神龙之血", "龙血"]),
            ("经验点", ["经验"]),
            ("鱼子酱", ["鱼子酱"]),
            ("肥美羊腿", ["羊腿"]),
            ("炭烧牛排", ["牛排"]),
            ("牛奶", ["牛奶"]),
        ]
        for key, aliases in mapping:
            if any(a in t for a in aliases):
                return bool(buy_cfg.get(key, False))
        return False

    @staticmethod
    def _matches_jade_ninja_fragment(title: str, frag_cfg: Dict[str, bool]) -> bool:
        """True if title matches one of the ninja fragments opted in for 勾玉 purchase."""
        if not title or not frag_cfg:
            return False
        t = title.replace("·", "").replace(" ", "")
        for ninja_name, enabled in frag_cfg.items():
            if not enabled:
                continue
            n_clean = ninja_name.replace("·", "").replace(" ", "")
            if n_clean in t or (len(n_clean) >= 3 and n_clean[:2] in t and n_clean[-2:] in t and "碎片" in t):
                return True
        return False

    def _effective_jade_buy_cfg(self, ms_cfg: Dict) -> Dict[str, bool]:
        """Per-item Jade regular-item switches (with graceful fallback for legacy allow_jade_items=True)."""
        jade_buy_cfg = ms_cfg.get("jade_buy_items") or {}
        if any(bool(v) for v in jade_buy_cfg.values()):
            return jade_buy_cfg
        if bool(ms_cfg.get("allow_jade_items", False)):
            return ms_cfg.get("buy_items") or {}
        return jade_buy_cfg

    @staticmethod
    def _effective_jade_frag_cfg(ms_cfg: Dict) -> Dict[str, bool]:
        """Combine checked preset ninja fragments with user-supplied custom_jade_fragments."""
        merged: Dict[str, bool] = dict(ms_cfg.get("jade_ninja_fragments") or {})
        raw_custom = ms_cfg.get("custom_jade_fragments") or []
        if isinstance(raw_custom, str):
            raw_custom = [x.strip() for x in raw_custom.replace("，", ",").split(",") if x.strip()]
        for name in raw_custom:
            clean = str(name).strip().replace("碎片", "")
            if clean:
                merged[clean] = True
        return merged

    def should_buy_slot(self, title_txt: str, has_jade: bool, ms_cfg: Dict) -> bool:
        """Exact per-item currency decision engine:
        - Jade-priced slots check `jade_ninja_fragments` + `custom_jade_fragments` OR per-item `jade_buy_items`.
        - Non-Jade (Ninbi / Rice-Ball) slots check `buy_items`.
        """
        if has_jade:
            frag_cfg = self._effective_jade_frag_cfg(ms_cfg)
            jade_buy_cfg = self._effective_jade_buy_cfg(ms_cfg)
            return self._matches_jade_ninja_fragment(title_txt, frag_cfg) or self._should_buy_title(title_txt, jade_buy_cfg)
        buy_cfg = ms_cfg.get("buy_items") or {}
        return self._should_buy_title(title_txt, buy_cfg)

    def run_in_open_shop(self) -> TaskResult:
        """Execute Mystery Shop sweep assuming 商店 is already open (does NOT exit 商店)."""
        return self._run_core(return_home_at_end=False)

    def run(self) -> TaskResult:
        return self._run_core(return_home_at_end=True)

    @staticmethod
    def parse_slot_remaining(txt: str) -> Optional[int]:
        t=(txt or "").replace(" ","")
        if any(k in t for k in ("已售罄","售罄","已售完","已售")):
            return 0
        pair=re.search(r"(\d+)\s*/\s*(\d+)",t)
        if pair:
            count,cap=map(int,pair.groups())
            if 0 <= count <= cap and cap>0:
                return count
            return None
        single=re.search(r"剩余[^\d]*(\d+)",t)
        if single and 0 <= int(single.group(1)) <= 10:
            return int(single.group(1))
        return None

    def _purchase_button_status(self, img, button, body, title, price, quantity, allow_jade):
        """Check the full confirmation strip, even if OCR split off the currency icon."""
        if not button:
            return "购买按钮未核验"
        label = re.sub(r"\s+", "", button.text)
        if label not in ("购买", "确定", "兑换"):
            # RapidOCR can return one box for the total and action, e.g. 15000购买.
            # Only accept this form for the selected item at the expected total.
            merged = re.fullmatch(r"([1-9]\d{0,8})购买", label)
            unit_price = re.sub(r"\s+", "", price)
            if allow_jade:
                unit_price = unit_price.replace("勾玉", "")
            if (not merged or not re.fullmatch(r"[1-9]\d{0,8}", unit_price)
                    or int(merged.group(1)) != int(unit_price) * quantity
                    or not title or title not in body):
                return "购买按钮未核验"

        # On the 1280x720 dialog, the coin is around x=570 and the word
        # 购买 around x=745. Cropping from the word alone misses the icon.
        roi = (max(0, min(520, button.x1 - 80)), max(0, button.y1 - 20),
               min(1280, max(816, button.x2 + 40)), min(720, button.y2 + 20))
        vision = self.nav.vision
        price_strip = vision.read_text_concat(img, roi=roi) or ""
        if ("龙玉" in price_strip or any(k in price_strip for k in ("¥", "￥")) or re.search(r"\d+\s*元",price_strip)
                or vision.has_longyu_icon(img, roi, check_gold_pixels=False)
                or vision.has_rmb_symbol(img, roi)
                or _shop_shortage_or_topup(body)
                or _shop_currency_spend(body,("龙玉",))
                or (not allow_jade and (_shop_currency_spend(body,("勾玉",)) or "是否消耗" in body or vision.has_paid_currency(img, roi, is_price_strip=False)))):
            return "确认框安全性未核验"
        if allow_jade:
            expected = re.fullmatch(r"(?:勾玉)?([1-9]\d{0,8})(?:勾玉)?", re.sub(r"\s+", "",price or ""))
            expected_total = int(expected.group(1))*quantity if expected else None
            if not title or title not in body or expected_total is None:
                return "勾玉商品和价格未核验"
            local_amounts = {int(n) for n in re.findall(r"\d+", label + " " + price_strip)}
            if local_amounts and expected_total not in local_amounts:
                return "勾玉确认按钮金额未核验"
            if "是否消耗" in body or _shop_currency_spend(body,("勾玉",)):
                actual = re.search(r"(?:消耗|花费|使用|支付|扣除|需要)(?:勾玉(\d+)|(\d+)勾玉)", re.sub(r"\s+", "", body))
                actual_count = int(actual.group(1) or actual.group(2)) if actual else None
                if actual_count != expected_total:
                    return "勾玉消耗金额未核验"
            elif expected_total not in local_amounts:
                return "勾玉确认按钮金额未核验"
        return ""

    # This strip below both rows stays bright even with every item sold out.
    _GRID_STRIP = (270, 638, 860, 654)

    def _close_mystery_dialog(self, img):
        """Recover the shop grid before using the next slot's coordinates."""
        body = self.nav.vision.read_text_concat(img, roi=(220,160,1060,580))
        if _unexpected_shop_payment(body):
            _cancel_shop_payment(self.nav,img,wait=.6)
        elif not self.nav.tap_text(["取消", "关闭"], roi=(220, 420, 740, 640), img=img, wait=0.6):
            if (self.nav.vision.mean_brightness(img, self._GRID_STRIP) < 170
                    and self.nav.vision.has_text(img, ["限购数量", "MAX"], roi=(480, 250, 1040, 590))):
                self.nav.tap(450, 50, wait=0.7)  # verified quantity modal only
        grid = self.nav.capture()
        if self.nav.vision.mean_brightness(grid, self._GRID_STRIP) < 170 or self.nav.detect_page(grid) != "shop":
            return None
        return grid

    def _run_core(self, return_home_at_end: bool = True) -> TaskResult:
        ms_cfg = self.cfg.get("daily", {}).get("mystery_shop", {})
        frag_cfg = self._effective_jade_frag_cfg(ms_cfg)
        jade_buy_cfg = self._effective_jade_buy_cfg(ms_cfg)
        has_any_jade_frag = any(bool(v) for v in frag_cfg.values())
        has_any_jade_item = any(bool(v) for v in jade_buy_cfg.values())

        # Reuse already-open 商店 seamlessly when coming directly from 神龙契约 / 商店一站式!
        if (
            getattr(self.nav, "_last_img", None) is not None
            and self.nav.detect_page(self.nav._last_img) == "shop"
        ):
            cur_shop = self.nav._last_img
        else:
            cur_shop = self.nav.capture(check_drift=False)
        if self.nav.detect_page(cur_shop) == "shop":
            logger.info("[神秘商店] 已在商店界面内，直接切往「神秘商店」无需退回主界面重进！")
            cur_txt = read_zones_safe(self.nav.vision, cur_shop, ((20, 420, 1265, 610), (260, 90, 1020, 260)))
            if (
                ("月卡" in cur_txt and "神龙契约" in cur_txt and "每日领取" in cur_txt)
                or any(k in cur_txt for k in ("总计可领取", "专属头框", "专属头像框", "每30次额外领取"))
            ):
                self.nav.tap(640, 35, wait=0.75, check_drift=False)
            self.nav.set_expected_pages({"shop"})
        else:
            if not self.nav.goto_home_entry("shop", wait=1.6, expected_pages={"shop"}):
                return TaskResult(self.display_name, "error", "无法打开商店")

        # OCR-locate 神秘商店 bottom tab and strictly verify we landed on Mystery Shop
        on_mystery, chk = _tap_shop_bottom_tab(
            self.nav,
            ["神秘商店", "神秘"],
            verify_fn=lambda im: self.nav.vision.has_text(im, ["距离自动刷新", "神秘商店", "刷新"], roi=(350, 0, 1275, 640)),
            fallback_xy=(1018, 694),
            wait=1.2,
        )
        if not on_mystery:
            if return_home_at_end:
                self.nav.return_home()
            return TaskResult(self.display_name, "error", "未能切入神秘商店页面，未敢标记完成")
        bought: List[str] = []
        unverified: List[str] = []
        skipped_jade = 0
        # Direct per-item opt-in: every checked Ninbi item, Jade regular item, Jade ninja fragment, or Jade refresh
        # works independently & immediately, while ALL unchecked Jade/Longyu slots remain strictly blocked!
        allow_jade_any = has_any_jade_item or has_any_jade_frag
        jade_refreshes_target = max(0, min(5, int(ms_cfg.get("jade_refresh_count", 0))))
        jade_refreshes_done = 0

        for _round in range(1 + jade_refreshes_target):
            img = chk if (_round == 0 and chk is not None) else self.nav.capture()
            for idx, (card_roi, title_roi, count_roi, price_roi) in enumerate(self.SLOTS):
                # 0. Ultra-fast <1ms pixel guards BEFORE any OCR:
                #    (a) Block 龙玉 icon immediately; (b) skip jade slots when no jade opt-in active; (c) skip dimmed sold-out cards!
                if self.nav.vision.has_longyu_icon(img, price_roi, check_gold_pixels=True):
                    skipped_jade += 1
                    continue

                has_jade_px = self.nav.vision.has_jade_icon(img, price_roi, min_pixels=70)
                if has_jade_px and not allow_jade_any:
                    skipped_jade += 1
                    continue

                bg_bright = self.nav.vision.mean_brightness(img, count_roi)
                if bg_bright < 158:
                    continue

                # 1. Check item title first (1 OCR) so unchecked items like 经验点/牛奶 skip price+count OCR completely!
                title_txt = self.nav.vision.read_text_concat(img, roi=title_roi)
                if not (self.should_buy_slot(title_txt, has_jade_px, ms_cfg) or
                        (not has_jade_px and allow_jade_any and self.should_buy_slot(title_txt,True,ms_cfg))):
                    if has_jade_px:
                        skipped_jade += 1
                    continue

                # 2. Strict OCR currency & remaining-count verification ONLY on wanted live items!
                price_txt = self.nav.vision.read_text_concat(img, roi=price_roi)
                if self.nav.vision._has_rmb_price_text(price_txt):
                    skipped_jade += 1
                    continue

                has_jade = has_jade_px or ("勾玉" in price_txt)
                # The price OCR can reveal a jade slot even if the icon
                # classifier missed it. Check the actual currency after OCR.
                if not self.should_buy_slot(title_txt,has_jade,ms_cfg):
                    if has_jade:skipped_jade += 1
                    continue

                count_txt = self.nav.vision.read_text_concat(img, roi=count_roi)
                if self.parse_slot_remaining(count_txt) == 0:
                    continue

                # Double-check price text has no ¥ RMB
                if any(bad in price_txt for bad in ("¥", "￥")):
                    skipped_jade += 1
                    continue
                slot_allow_jade = has_jade

                # Determine how many remaining (e.g. 3/3 or 2/3); also tolerate clipped trailing '/1' ('剩余次数：1/')
                rem = self.parse_slot_remaining(count_txt)
                if rem is None:
                    logger.warning("[神秘商店] 「%s」剩余次数读不到(%s)，跳过该格。", title_txt, count_txt)
                    unverified.append(f"{title_txt}剩余次数未核验")
                    continue
                max_limit = int(ms_cfg.get("max_buy_per_slot", 0))
                target_buys = min(rem, max_limit) if max_limit > 0 else rem

                cx = (card_roi[0] + card_roi[2]) // 2
                cy = (card_roi[1] + card_roi[3]) // 2
                logger.info(
                    "[神秘商店] 发现%s #%d 「%s」 (%s, 价格=%s)，计划购买 %d 次...",
                    "已勾选勾玉商品" if slot_allow_jade else "忍币商品",
                    idx + 1,
                    title_txt,
                    count_txt,
                    price_txt,
                    target_buys,
                )

                slot_bought = 0
                for _ in range(max(1, min(target_buys, 10))):
                    # Re-verify card isn't already sold out or disallowed paid currency before every tap
                    if self.nav.vision.has_longyu_icon(img, price_roi, check_gold_pixels=True) or (
                        not slot_allow_jade and self.nav.vision.has_paid_currency(img, price_roi, is_price_strip=True)
                    ):
                        break
                    cur_cnt = self.nav.vision.read_text_concat(img, roi=count_roi)
                    rem_before=self.parse_slot_remaining(cur_cnt)
                    if rem_before == 0:
                        break
                    if rem_before is None or self.nav.vision.mean_brightness(img,count_roi)<158:
                        unverified.append(f"{title_txt}购买前剩余次数未核验")
                        break

                    self.nav.tap(cx, cy, wait=0.9)
                    pop = self.nav.capture()
                    pop_body = self.nav.vision.read_text_concat(pop, roi=(220, 160, 1060, 580))
                    used_max = False
                    button_roi = (420, 420, 860, 710)
                    actions = ["购买", "确定", "兑换"]
                    btn_box = self.nav.vision.find_text(pop, actions, roi=button_roi)
                    reason = ""
                    if _shop_shortage_or_topup(pop_body):
                        reason = "购买受资源不足/安全保护限制"
                    elif btn_box:
                        reason = self._purchase_button_status(
                            pop, btn_box, pop_body, title_txt, price_txt, 1, slot_allow_jade
                        )
                        if not reason and max_limit == 0 and self.nav.tap_text(
                            "MAX", roi=(720, 400, 960, 510), wait=0.3, img=pop
                        ):
                            used_max = True
                            pop = self.nav.capture()
                            btn_box = self.nav.vision.find_text(pop, actions, roi=button_roi)
                            max_text = self.nav.vision.read_text_concat(pop, roi=(220, 160, 1060, 580))
                            reason = self._purchase_button_status(
                                pop, btn_box, max_text, title_txt, price_txt, rem_before, slot_allow_jade
                            )
                            if reason:
                                reason = "MAX后" + reason
                    elif "限购数量" in pop_body or "购买" in pop_body:
                        reason = "购买按钮未核验"

                    if reason:
                        logger.warning("[神秘商店] %s%s，不点击确认。", title_txt, reason)
                        unverified.append(title_txt + reason)
                        img = self._close_mystery_dialog(pop)
                        break

                    if btn_box:
                        self.nav.tap(btn_box.cx, btn_box.cy, wait=1.0)
                        # Inspect raw post-tap modal BEFORE dismiss_reward_popups so '忍币不足/勾玉不足' never leaves dimmed scrim!
                        raw_after = self.nav.adb.screencap() if getattr(self.nav, "adb", None) is not None else self.nav.capture(check_drift=False)
                        raw_body = self.nav.vision.read_text_concat(raw_after, roi=(220, 160, 1060, 580))
                        if _unexpected_shop_payment(raw_body):
                            logger.warning("[神秘商店] 点击购买后提示资源不足/充值(%s)，取消并停止该商品！", raw_body[:40])
                            unverified.append(f"{title_txt}购买受资源不足/安全保护限制")
                            img = self._close_mystery_dialog(raw_after)
                            break
                        else:
                            self.nav.dismiss_reward_popups(2)
                    else:
                        # Direct single-tap purchase with reward toast/popup
                        self.nav.dismiss_reward_popups(2)

                    # Dismiss any lingering buy modal BEFORE measuring count_roi brightness (prevents dimmed false-sold!)
                    img = self.nav.capture()
                    if (self.nav.vision.mean_brightness(img, self._GRID_STRIP) < 170
                            or self.nav.vision.has_text(img, ["购买"], roi=button_roi)):
                        img = self._close_mystery_dialog(img)
                        if img is None:
                            break
                    after_cnt = self.nav.vision.read_text_concat(img, roi=count_roi)
                    rem_after = self.parse_slot_remaining(after_cnt)
                    # A dim screenshot or unreadable OCR is not proof of sold out.
                    if rem_after is None:
                        unverified.append(f"{title_txt}购买后剩余次数未核验")
                        logger.warning("[神秘商店] 「%s」购买后无法核验剩余次数，拒绝盲点续购。",title_txt)
                        break
                    sold_now=rem_after==0

                    if rem_after < rem_before:
                        delta = rem_before - rem_after
                        slot_bought += delta
                        bought.extend([title_txt] * delta)
                        if used_max or sold_now:
                            break
                    else:
                        logger.warning("[神秘商店] 「%s」点击购买后剩余次数未减少 (%s -> %s)，不计入已购、不重复确认。", title_txt, cur_cnt, after_cnt)
                        unverified.append(f"{title_txt}购买后次数未减少")
                        break

                if slot_bought > 1:
                    logger.info("[神秘商店] 商品「%s」已连续购入 %d 次。", title_txt, slot_bought)

                if img is None:
                    unverified.append("未能确认返回商品列表，停止后续购买和刷新")
                    break

            if img is None:
                break

            # Optional opt-in 勾玉 refresh ONLY (Mystery Shop has no free refresh; respects daily cap 10 -> target remaining = 10 - N!)
            # Widen y2 to 645 so '剩余 10 次' below the refresh lantern is NEVER clipped!
            if jade_refreshes_target > 0 and jade_refreshes_done < jade_refreshes_target:
                refresh_roi = (1010, 490, 1265, 645)
                ref_txt = self.nav.vision.read_text_concat(img, roi=refresh_roi)
                rem_paid = self.parse_refresh_remaining(ref_txt)
                min_remaining = max(0, self.DAILY_JADE_REFRESH_CAP - jade_refreshes_target)
                if rem_paid is None:
                    logger.warning("[神秘商店] 勾玉刷新剩余次数读不到，安全停止刷新（防突破目标上限）。")
                    unverified.append("刷新剩余次数未核验")
                    break
                if rem_paid <= min_remaining:
                    logger.info(
                        "[神秘商店] 今日勾玉刷新已达目标上限 (当前剩余 %d 次 <= 目标剩余 %d 次，上限 %d 次)，停止刷新！",
                        rem_paid,
                        min_remaining,
                        jade_refreshes_target,
                    )
                    break
                used_today = (self.DAILY_JADE_REFRESH_CAP - rem_paid) if rem_paid is not None else jade_refreshes_done
                logger.info(
                    "[神秘商店] 按用户配置执行勾玉刷新 (今日第 %d/%d 次，当前剩余=%s -> 目标剩余=%d)...",
                    used_today + 1,
                    jade_refreshes_target,
                    rem_paid if rem_paid is not None else "未知",
                    min_remaining,
                )
                self.nav.tap(1135, 540, wait=1.1)
                c_pop = self.nav.capture()
                pop_txt = self.nav.vision.read_text_concat(c_pop, roi=(320, 180, 960, 620))
                if ("刷新" not in pop_txt or _shop_shortage_or_topup(pop_txt)
                        or _shop_currency_spend(pop_txt,("龙玉",))
                        or "龙玉" in self.nav.vision.read_text_concat(c_pop,roi=(520,440,960,620))
                        or self.nav.vision.has_longyu_icon(c_pop,(520,440,960,620),check_gold_pixels=False)
                        or self.nav.vision.has_rmb_symbol(c_pop,(520,440,960,620))):
                    logger.warning("[神秘商店] 勾玉刷新弹窗未确认(%s)，不点确定、不计数。", pop_txt[:40])
                    self.nav.tap_text(["取消", "关闭"], roi=(320, 440, 960, 620), wait=0.8, img=c_pop)
                    unverified.append("刷新弹窗未核验")
                    break
                if self.nav.tap_text(["确定", "确认"], roi=(520, 440, 960, 620), wait=1.2, img=c_pop):
                    # Verify post-confirm didn't pop '勾玉不足/充值' and remaining refresh count actually dropped!
                    after_ref = self.nav.adb.screencap() if getattr(self.nav, "adb", None) is not None else self.nav.capture(check_drift=False)
                    after_ref_body = self.nav.vision.read_text_concat(after_ref, roi=(220, 160, 1060, 600))
                    if _unexpected_shop_payment(after_ref_body):
                        logger.warning("[神秘商店] 勾玉刷新提示勾玉不足/充值(%s)，取消并停止刷新！", after_ref_body[:40])
                        _cancel_shop_payment(self.nav, after_ref)
                        unverified.append("刷新资源不足/未核验")
                        break
                    after_remaining=self.parse_refresh_remaining(self.nav.vision.read_text_concat(after_ref,roi=refresh_roi))
                    if after_remaining is None or after_remaining >= rem_paid:
                        unverified.append("刷新后剩余次数未减少")
                        logger.warning("[神秘商店] 刷新后次数未核验，停止重复刷新。")
                        break
                    jade_refreshes_done += rem_paid-after_remaining
                else:
                    unverified.append("刷新确认未核验")
                    break
                continue
            break

        if return_home_at_end:
            self.nav.return_home()
        if bought:
            counts = Counter(bought)
            itemized = [f"{name}×{cnt}" for name, cnt in counts.items()]
            summary = f"购入 {len(bought)} 件({('、'.join(itemized))})，安全跳过 {skipped_jade} 件未勾选勾玉/龙玉项"
            details = itemized
        else:
            summary = f"无新可买商品，安全跳过 {skipped_jade} 件未勾选勾玉/龙玉项"
            details = []
        if unverified:
            notes=list(dict.fromkeys(unverified))
            summary += "；待复核：" + "、".join(notes)
            details += notes
        return TaskResult(self.display_name, "partial" if unverified else "ok", summary, details=details)


class BountyShopBooksTask(BaseTask):
    idempotent = False  # spends currency; never replay whole task after an error
    task_id = "bounty_shop_books"
    display_name = "悬赏商店忍币购买C/D奖册"

    def is_enabled(self) -> bool:
        b = self.cfg.get("assembly", {}).get("bounty", {})
        return bool(b.get("enabled", True) and b.get("buy_cd_books_ninbi", True))

    def _find_book_card(
        self, img, target_name: str, x_min: int = 360, x_max: int = 1275, title_y: Tuple[int, int] = (145, 240)
    ):
        # Match flexibly & case-insensitively against OCR variations (e.g. "c级鼍赏奖册", "D级悬赏奖册")
        grade = target_name[0].upper()  # "D" or "C"
        boxes = self.nav.vision.ocr(img, roi=(x_min, title_y[0], x_max, title_y[1]))
        for b in boxes:
            t_up = b.text.upper()
            if target_name.upper() in t_up or (
                f"{grade}级" in t_up and any(k in t_up for k in ("奖册", "悬赏", "赏奖"))
            ):
                return b
        return None

    def _check_card_state(
        self,
        img,
        cx: int,
        x_min: int = 360,
        x_max: int = 1275,
        rem_y: Tuple[int, int] = (552, 604),
        price_y: Tuple[int, int] = (604, 658),
    ) -> Tuple[str, int]:
        """Return (state, remaining): state in ('sold_out', 'buyable', 'paid_blocked', 'unknown')."""
        x1 = max(x_min, cx - 115)
        x2 = min(x_max, cx + 115)
        rem_roi = (x1, rem_y[0], x2, rem_y[1])
        price_roi = (x1, price_y[0], x2, price_y[1])
        rem_txt = self.nav.vision.read_text_concat(img, roi=rem_roi)
        price_txt = self.nav.vision.read_text_concat(img, roi=price_roi)
        both_txt = f"{rem_txt} {price_txt}"

        if any(k in both_txt for k in ("已购买", "己购买", "已售", "已买")) or re.search(r"剩余[^\d]{0,4}0(?!\d)", both_txt):
            return "sold_out", 0
        if self.nav.vision.has_paid_currency(img, price_roi, is_price_strip=True):
            return "paid_blocked", 0
        m = re.search(r"剩余[^\d]{0,4}(\d+)", both_txt)
        if m:
            rem = int(m.group(1))
            return ("sold_out", 0) if rem == 0 else ("buyable", rem)
        # If numeric Ninbi price is visible (e.g. 3000 / 10000) without sold_out -> buyable
        if re.search(r"\d{3,6}", price_txt):
            return "buyable", 1
        return "unknown", 0

    def buy_books_in_current_view(
        self,
        x_min: int = 360,
        x_max: int = 1275,
        title_y: Tuple[int, int] = (145, 240),
        rem_y: Tuple[int, int] = (552, 604),
        price_y: Tuple[int, int] = (604, 658),
        swipe_from: int = 1150,
        swipe_to: int = 420,
        exit_back: bool = True,
    ) -> Tuple[bool, str, List[str]]:
        """Core C/D book Ninbi buyer shared by BOTH standalone 悬赏令商店 and 商店→限购商店→悬赏商店."""
        targets = ["D级悬赏奖册", "C级悬赏奖册"]
        verified_done: Dict[str, bool] = {t: False for t in targets}
        bought_counts: Dict[str, int] = {t: 0 for t in targets}

        for page_idx in range(5):
            if all(verified_done.values()):
                break

            img = self.nav.capture()
            for _round in range(8):
                progressed = False
                for target_name in targets:
                    if verified_done[target_name]:
                        continue
                    box = self._find_book_card(img, target_name, x_min=x_min, x_max=x_max, title_y=title_y)
                    if not box:
                        continue
                    state, rem = self._check_card_state(
                        img, box.cx, x_min=x_min, x_max=x_max, rem_y=rem_y, price_y=price_y
                    )
                    if state == "sold_out":
                        verified_done[target_name] = True
                        logger.info("[悬赏商店] 已核验 %s 为「已购买 / 今日剩余0次」。", target_name)
                        continue
                    if state == "paid_blocked":
                        logger.warning("[安全拦截] %s 显示非忍币价格，拒绝购买。", target_name)
                        continue
                    if state == "buyable":
                        logger.info("[悬赏商店] 发现 %s (剩余%d次)，点击卡片打开购买弹窗...", target_name, rem)
                        self.nav.tap(box.cx, 410, wait=1.0)
                        pop = self.nav.capture()
                        btn = self.nav.vision.find_text(pop, ["购买", "确定", "兑换"], roi=(420, 480, 860, 718))
                        if not btn:
                            self.nav.tap(box.cx, (price_y[0] + price_y[1]) // 2, wait=1.0)
                            pop = self.nav.capture()
                            btn = self.nav.vision.find_text(pop, ["购买", "确定", "兑换"], roi=(420, 480, 860, 718))

                        if btn:
                            pop_body = self.nav.vision.read_text_concat(pop, roi=(220, 160, 1060, 580))
                            btn_roi = (max(0, min(520, btn.x1 - 80)), max(460, btn.y1 - 20), min(1280, max(816, btn.x2 + 40)), min(718, btn.y2 + 20))
                            if (self.nav.vision.has_paid_currency(pop, btn_roi, is_price_strip=False)
                                    or _shop_shortage_or_topup(pop_body) or _shop_currency_spend(pop_body)
                                    or "是否消耗" in pop_body):
                                logger.warning("[安全拦截] 悬赏商店确认框出现勾玉/龙玉/不足/充值(%s)，立即取消！", pop_body[:40])
                                _cancel_shop_payment(self.nav, pop)
                                break
                            logger.info("[悬赏商店] 点击确认购买按钮「%s」(%d, %d)...", btn.text, btn.cx, btn.cy)
                            self.nav.tap(btn.cx, btn.cy, wait=1.3)
                            # Check raw post-tap screen BEFORE dismiss_reward_popups to catch '忍币不足，是否消耗XX勾玉兑换'
                            raw_post = self.nav.adb.screencap() if getattr(self.nav, "adb", None) is not None else self.nav.capture(check_drift=False)
                            raw_post_body = self.nav.vision.read_text_concat(raw_post, roi=(220, 160, 1060, 580))
                            if _unexpected_shop_payment(raw_post_body):
                                logger.warning("[悬赏商店] 点击购买后提示忍币不足/消耗勾玉(%s)，取消并停止购买！", raw_post_body[:40])
                                _cancel_shop_payment(self.nav, raw_post)
                                img = self.nav.capture()
                                break
                            self.nav.dismiss_reward_popups(3)
                            img = self.nav.capture()
                            if self.nav.vision.has_text(img, ["购买"], roi=(450, 580, 840, 718)):
                                self.nav.tap(150, 150, wait=0.7)
                                img = self.nav.capture()

                            box_after = self._find_book_card(img, target_name, x_min=x_min, x_max=x_max, title_y=title_y)
                            if box_after is None:
                                bought_counts[target_name] += 1
                                progressed = True
                                logger.info("[悬赏商店] %s 已购入并移至右侧售罄区。", target_name)
                            else:
                                st2, rem2 = self._check_card_state(
                                    img, box_after.cx, x_min=x_min, x_max=x_max, rem_y=rem_y, price_y=price_y
                                )
                                if st2 == "sold_out":
                                    bought_counts[target_name] += 1
                                    verified_done[target_name] = True
                                    progressed = True
                                    logger.info("[悬赏商店] %s 已购入并核验售罄。", target_name)
                                elif st2 == "buyable" and rem2 < rem:
                                    bought_counts[target_name] += 1
                                    progressed = True
                                    logger.info("[悬赏商店] %s 购入成功 (剩余 %d -> %d)。", target_name, rem, rem2)
                                else:
                                    logger.warning("[悬赏商店] 点击购买后 %s 剩余次数未变化 (%s, %d)，停止重复假报。", target_name, st2, rem2)
                        else:
                            logger.warning("[悬赏商店] 点击 %s 后未识别到「购买」按钮，关闭可能弹窗并跳过。", target_name)
                            self.nav.tap(150, 150, wait=0.6)
                            img = self.nav.capture()

                        break

                if not progressed:
                    break

            if not all(verified_done.values()) and page_idx < 4:
                prev_img = img
                self.nav.swipe(swipe_from, 400, swipe_to, 400, ms=480, wait=0.9)
                next_img = self.nav.capture()
                if self.nav.vision.screen_diff(prev_img, next_img) < 1.5:
                    for target_name in targets:
                        if not verified_done[target_name]:
                            b = self._find_book_card(next_img, target_name, x_min=x_min, x_max=x_max, title_y=title_y)
                            if b and self._check_card_state(next_img, b.cx, x_min=x_min, x_max=x_max, rem_y=rem_y, price_y=price_y)[0] == "sold_out":
                                verified_done[target_name] = True
                    break

        if exit_back:
            self.nav.tap(60, 52, wait=1.4)

        missing = [t for t, ok in verified_done.items() if not ok]
        bought_parts = [f"{t}×{c}" for t, c in bought_counts.items() if c > 0]
        if missing:
            detail_msg = f"C/D奖册未核验: {'、'.join(missing)}" + (f" (已购: {'、'.join(bought_parts)})" if bought_parts else "")
            return False, detail_msg, bought_parts + [f"未核验:{m}" for m in missing]

        if bought_parts:
            return True, f"C/D奖册已买空并核验({'、'.join(bought_parts)})", bought_parts
        return True, "C/D奖册今日均已买完(0次)", []

    def buy_books_in_limit_shop(self) -> Tuple[bool, str, List[str]]:
        """Buy C/D Bounty Books directly inside 商店→限购商店→悬赏商店 (leaves Shop open!)."""
        return self.buy_books_in_current_view(
            x_min=20,
            x_max=1085,
            title_y=(120, 210),
            rem_y=(520, 588),
            price_y=(575, 648),
            swipe_from=960,
            swipe_to=180,
            exit_back=False,
        )

    def buy_books_in_current_bounty(self) -> Tuple[bool, str, List[str]]:
        """Execute C/D book purchase & strict sold-out verification starting from inside 悬赏令 / 每日悬赏.
        Leaves the game back on the previous 悬赏令 screen. Returns (ok, summary, details).
        """
        in_shop = False
        for _ in range(2):
            cur_b = self.nav.capture()
            shop_box = self.nav.vision.find_text(cur_b, ["商店"], roi=(1120, 10, 1278, 130))
            if shop_box is not None:
                self.nav.tap(shop_box.cx, shop_box.cy, wait=1.8)
            else:
                self.nav.tap(1215, 68, wait=1.8)
            chk = self.nav.capture()
            if self.nav.vision.has_text(chk, ["悬赏令商", "悬赏奖册", "赏奖册", "神龙之血"], roi=(30, 0, 1275, 260)):
                in_shop = True
                break
        if not in_shop:
            return False, "未能进入悬赏令商店，无法核验C/D奖册", []
        return self.buy_books_in_current_view(exit_back=True)

    def run(self) -> TaskResult:
        if not self.nav.goto_home_entry("assembly", wait=1.5, expected_pages={"assembly", "bounty"}):
            return TaskResult(self.display_name, "error", "无法进入集会所")
        from nmd3.tasks.assembly import BountyDailyTask
        hall_img = BountyDailyTask(self.nav, self.cfg)._enter_bounty_hall()
        if hall_img is None:
            self.nav.return_home()
            return TaskResult(self.display_name, "error", "未能进入悬赏令大厅，无法购买C/D奖册")
        ok, summary, details = self.buy_books_in_current_bounty()
        self.nav.return_home()
        return TaskResult(self.display_name, "ok" if ok else "error", summary, details=details)


class SummonFreeTask(BaseTask):
    idempotent = False  # spends currency; never replay whole task after an error
    task_id = "summon_free"
    display_name = "召唤一站式(十日签到/咒印炼化/银钥匙)"
    expectations = (
        "只做免费炼化与配置档位内的银钥匙抽取，绝不花勾玉/龙玉召唤",
        "十日签到仅在勾选时领取，不进入缘结神宫",
    )

    def is_enabled(self) -> bool:
        d = self.cfg.get("daily", {})
        return bool(
            d.get("summon_free_silver", True)
            or d.get("summon_free_seal_refine", True)
            or d.get("summon_10day_signin", False)
        )

    @staticmethod
    def _10day_card_gold_pixels(frame: np.ndarray, cx: int, ry: int) -> int:
        """Count bright warm yellow-gold pixels in a 10-day sign-in card header bar.
        Live-verified on BOTH Red theme (极刃·血影UP: Day2=3724 vs all other 9=0)
        AND Blue theme (夜叉·隼白UP: Day1=1905 vs all other 9=0)!
        """
        if frame is None or frame.size == 0:
            return 0
        h, w = frame.shape[:2]
        y1, y2 = max(0, ry - 82), min(h, ry - 45)
        x1, x2 = max(0, cx - 72), min(w, cx + 72)
        bar = frame[y1:y2, x1:x2]
        if bar.size == 0:
            return 0
        hsv = cv2.cvtColor(bar, cv2.COLOR_BGR2HSV)
        return int(
            np.count_nonzero(
                (hsv[:, :, 0] >= 12)
                & (hsv[:, :, 0] <= 34)
                & (hsv[:, :, 1] >= 100)
                & (hsv[:, :, 2] >= 185)
            )
        )

    def _claim_10day_signin(self) -> Tuple[str, int]:
        """当前选中 UP 卡池的十日签到：返回 (state, claimed)，state ∈
        absent（无入口，活动未开）/ already（今日已签，已核验）/
        claimed（本次领取并核验）/ unverified（点了但未核验/弹窗关不掉）。

        兼容红卡（如极刃·血影UP）、蓝卡（如返场夜叉·隼白UP）等任意皮肤主题：
        今日可领卡的顶部条唯一呈亮金黄色（gold_px >= 1200，已签灰卡与未解锁红/蓝卡均为 0）；
        点前严检邻域无补签/勾玉文案，点后核验奖励弹窗或金条熄灭。
        """
        # 入口只认「十日签到」（不用裸「签到」，防误点其它签到入口；先排掉武器池的祈愿武器/魂匣商店！）。
        btn = None
        for attempt in range(2):
            img = self.nav.capture(handle_interrupts=False)
            if self.nav.vision.has_text(img, ["祈愿武器", "魂匣商店", "已祈愿武器"], roi=(180, 90, 1120, 718)):
                return "absent", 0
            btn = self.nav.vision.find_text(img, ["十日签到"], roi=(200, 595, 345, 718))
            if not btn:
                btn = self.nav.vision.find_text(img, ["十日签到"], roi=(130, 595, 345, 718))
            if btn:
                break
            if attempt == 0:
                self.nav.sleep(0.5)
        if not btn:
            return "absent", 0
        # Only shift right when '兑换商店' is merged into the same OCR box (on alt accounts without 兑换商店,
        # 十日签到 sits cleanly at x≈168!).
        tap_x = max(258, btn.cx) if ("兑换" in (getattr(btn, "text", "") or "") and getattr(btn, "x1", 200) < 200) else btn.cx
        self.nav.tap(tap_x, btn.cy, wait=1.35)
        # CRITICAL: use handle_interrupts=False so _handle_global_popups_inner() never steals & closes our 10-day popup!
        pop = self.nav.capture(handle_interrupts=False)
        if not self.nav.vision.has_text(
            pop, ["连续登录", "限定十抽", "限定十轴", "UP限定专属", "十日"], roi=(100, 20, 1100, 300)
        ):
            # If an unexpected modal (e.g. 祈愿武器) opened, close its X immediately so Summon sidebar isn't blocked!
            x_fn = getattr(self.nav, "_find_close_x", None)
            x_pos = x_fn(pop) if callable(x_fn) else None
            if x_pos is not None:
                self.nav.tap(x_pos[0], x_pos[1], wait=0.9, check_drift=False)
            return "unverified", 0

        cols = [245, 440, 635, 830, 1025]
        rows = [370, 560]
        cards = [(cx, ry) for ry in rows for cx in cols]

        def _close_popup() -> bool:
            for _ in range(3):
                self.nav.tap(35, 360, wait=0.8)
                chk = self.nav.capture(handle_interrupts=False)
                if not self.nav.vision.has_text(
                    chk, ["连续登录", "限定十抽", "限定十轴", "UP限定专属", "结神符"], roi=(150, 70, 1100, 650)
                ):
                    return True
            return False

        gold_scores = [self._10day_card_gold_pixels(pop, cx, ry) for cx, ry in cards]
        glowing_indices = [i for i, px in enumerate(gold_scores) if px >= 1200]
        if not glowing_indices:
            return ("already", 0) if _close_popup() else ("unverified", 0)
        if len(glowing_indices) > 2:
            logger.warning("[十日签到] 检测到异常多张亮金卡 %s，保守跳过防误点。", glowing_indices)
            _close_popup()
            return "unverified", 0

        target_idx = glowing_indices[0]
        cx, ry = cards[target_idx]
        gold_before = gold_scores[target_idx]

        card_txt = self.nav.vision.read_text_concat(
            pop, roi=(max(0, cx - 95), max(0, ry - 95), min(1280, cx + 95), min(720, ry + 100))
        )
        if any(k in card_txt for k in ("补签", "勾玉", "消耗", "¥", "￥", "已领")):
            logger.warning("[十日签到] 第%d天卡邻域含补签/付费文案(%s)，放弃点击。", target_idx + 1, card_txt[:40])
            _close_popup()
            return "unverified", 0

        reward_before = self.nav.vision.has_text(
            pop, ["恭喜获得", "获得奖励", "签到成功"], roi=(320, 20, 960, 220)
        )
        logger.info("[十日签到] 定位到今日可领第%d天亮金卡 (%d, %d, gold=%d)，点击领取...", target_idx + 1, cx, ry, gold_before)
        self.nav.tap(cx, ry, wait=1.15)
        after_tap = self.nav.adb.screencap()
        after_txt = self.nav.vision.read_text_concat(after_tap, roi=(240, 120, 1040, 620))
        if any(k in after_txt for k in ("补签", "是否消耗", "确认购买", "勾玉不足")) and not any(
            k in after_txt for k in ("恭喜获得", "获得奖励", "签到成功")
        ):
            logger.warning("[十日签到] 点击后出现补签/消耗确认，取消并放弃。")
            self.nav.tap_text(["取消", "关闭", "放弃"], roi=(160, 420, 900, 718),
                              wait=0.9, img=after_tap, check_drift=False)
            _close_popup()
            return "unverified", 0
        got_reward = (not reward_before) and self.nav.vision.has_text(
            after_tap, ["恭喜获得", "获得奖励", "签到成功"], roi=(320, 20, 960, 220)
        )
        self.nav.dismiss_reward_popups(3)
        pop = self.nav.capture(handle_interrupts=False)
        gold_after = self._10day_card_gold_pixels(pop, cx, ry)
        dimmed = gold_after < 600 and (gold_before - gold_after) >= 800
        claimed = 1 if (got_reward or dimmed) else 0
        closed = _close_popup()
        if claimed and closed:
            return "claimed", claimed
        if claimed and not closed:
            return "unverified", claimed
        return "unverified", 0

    def _claim_all_up_10day_signins(self) -> Tuple[str, int, str]:
        """遍历左侧栏所有「概率UP」限定/返场卡池（新忍者UP + 老忍者返场UP等，绝不点缘结神宫！），
        逐一检查并领取每个带「十日签到」入口的卡池，天然兼容 1个/2个/3个及以上返场并存。
        Returns (overall_state, total_claimed, detail_desc).
        """
        left_roi = (10, 80, 275, 600)
        init_img = self.nav.capture()

        # Find top permanent banner ('缘结神宫' / '金钥宝库' / '白银武库') as hard lower boundary
        perm_boxes = self.nav.vision.find_all_text(
            init_img, ["缘结神宫", "缘结", "金钥宝库", "金钥", "白银武库", "白银"], roi=left_roi
        )
        stop_y = min((b.y1 for b in perm_boxes), default=420) - 10

        # Discover ALL limited-time UP cards (marked with '概率UP' OR countdown 'X天X小时') above permanent banners
        left_boxes = self.nav.vision.ocr(init_img, roi=(10, 85, 265, max(180, stop_y)))
        up_boxes = [
            b for b in left_boxes
            if any(k in (b.text or "") for k in ("概率UP", "概率U", "UP"))
            or re.search(r"\d+\s*天|\d+\s*小时", b.text or "")
        ]
        up_cards: List[Tuple[int, int]] = []
        for b in sorted(up_boxes, key=lambda x: x.cy):
            card_y = max(110, b.cy - 24)
            if card_y >= stop_y:
                continue
            if any(abs(card_y - prev_y) < 65 for _, prev_y in up_cards):
                continue
            up_cards.append((105, card_y))

        total_claimed = 0
        already_cnt = 0
        unverified_cnt = 0
        checked_pools = 0

        # 1) Check currently selected top banner FIRST (Banner #1, e.g. 历战成锋)
        st0, c0 = self._claim_10day_signin()
        if st0 == "claimed":
            total_claimed += c0
            checked_pools += 1
        elif st0 == "already":
            already_cnt += 1
            checked_pools += 1
        elif st0 == "unverified":
            unverified_cnt += 1
            checked_pools += 1

        # 2) Scan every remaining UP banner card (Banner #2 返场如千夜疾风, Banner #3, ...), strictly skipping 缘结神宫!
        for idx, (cx, cy) in enumerate(up_cards[1:5], start=2):
            cur = self.nav.capture(handle_interrupts=False)
            strip_txt = self.nav.vision.read_text_concat(cur, roi=(15, max(80, cy - 42), 265, min(600, cy + 45)))
            if any(bad in strip_txt for bad in ("缘结神宫", "缘结", "金钥宝库", "白银武库")):
                continue
            logger.info("[十日签到] 切换检查第%d个UP/返场卡池 (%d, %d, %s)...", idx, cx, cy, strip_txt[:16])
            self.nav.tap(cx, cy, wait=1.5)
            after_sw = self.nav.capture(handle_interrupts=False)
            # Weapon UP pools show '祈愿武器' / '魂匣商店' at bottom-left instead of '十日签到' -> skip cleanly!
            if self.nav.vision.has_text(after_sw, ["祈愿武器", "魂匣商店"], roi=(180, 610, 460, 718)):
                logger.info("[十日签到] 第%d个UP池为武器UP池(无十日签到入口)，跳过。", idx)
                continue
            st_i, c_i = self._claim_10day_signin()
            if st_i == "claimed":
                total_claimed += c_i
                checked_pools += 1
            elif st_i == "already":
                already_cnt += 1
                checked_pools += 1
            elif st_i == "unverified":
                unverified_cnt += 1
                checked_pools += 1

        if unverified_cnt > 0:
            return "unverified", total_claimed, f"扫描{max(1, len(up_cards))}个UP池(已领{total_claimed}/已签{already_cnt}/未核验{unverified_cnt})"
        if total_claimed > 0:
            extra = f"，另{already_cnt}池今日已签" if already_cnt > 0 else ""
            return "claimed", total_claimed, f"十日签到领取{total_claimed}次{extra}（已核验）"
        if already_cnt > 0:
            return "already", 0, f"十日签到共{already_cnt}个UP池今日均已签（已核验）"
        return "absent", 0, "十日签到无入口（活动未开）"

    def _dismiss_summon_result(self) -> bool:
        """Dismiss summon animation & result screen safely (NEVER touches top-right + recharge icons or 再抽!).
        Returns False if a paid/shortage confirmation modal was intercepted and cancelled.
        """
        for _ in range(8):
            # Capture raw first (handle_interrupts=False) so shortage/jade modals are inspected BEFORE anything else!
            try:
                cur = self.nav.capture(handle_interrupts=False, check_drift=False)
            except TypeError:
                cur = self.nav.capture(check_drift=False)
            # Fail-closed guard MUST run BEFORE "back on summon main screen" check because centered shortage modals
            # ('忍币不足，是否消耗XX勾玉') leave '白银武库' & '召唤一次' visible behind the scrim!
            modal_txt = self.nav.vision.read_text_concat(cur, roi=(240, 140, 1040, 620))
            if _unexpected_shop_payment(modal_txt):
                logger.warning("[安全拦截] 召唤过程中检测到消耗/不足弹窗(%s)，取消并停止！", modal_txt[:40])
                _cancel_shop_payment(self.nav, cur, roi=(260,420,720,660),wait=.9)
                return False
            # Back on summon main screen?
            if self.nav.vision.has_text(cur, ["白银武库", "金钥宝库"], roi=(780, 80, 1265, 300)):
                if self.nav.vision.has_text(cur, ["召唤一次", "召唤十次", "下次免费"], roi=(560, 550, 1265, 715)):
                    return True
            # Optional 10-pull animation top-right '跳过' button (strictly text match, never taps '+'!)
            if self.nav.tap_text("跳过", roi=(1020, 15, 1265, 115), wait=1.0, img=cur, check_drift=False):
                continue
            # Restrict '确定'/'确认' to left/center bottom (x<=700) so right-side '再抽一次/十次' is NEVER touched!
            if self.nav.tap_text(["确定", "确认", "跳过", "继续", "返回"], roi=(100, 480, 700, 715), wait=1.1, img=cur, check_drift=False):
                continue
            # Safe empty bottom-left-center tap (x=420 avoids BOTH 召唤一次[605..945] and top-right '+'!)
            self.nav.tap(420, 660, wait=1.0, check_drift=False)
        # 8 次仍未确认回到召唤主页：返回 False 停手，绝不假装成功继续点
        # 下一轮按钮（可能点到再抽/购买，2026-12-20 全量审查）。
        logger.warning("[召唤] 结果页关闭未核验，停止后续抽取。")
        return False

    def _try_free_seal_refine(self, initial_img=None) -> str:
        """Open 咒印炼化 from 金钥宝库 and perform daily 免费 炼化1次 ONLY (strictly blocks 勾玉!).
        Returns state: 'refined' | 'already' | 'entry_failed' | 'aborted'.
        """
        img = initial_img if initial_img is not None else self.nav.capture()
        # OCR-locate '咒印炼化' in widened right-side ROI; NEVER blind-tap fixed coordinates if missing!
        # Note: the clickable blue diamond icon sits ~32px ABOVE the '咒印炼化' text label!
        cur = None
        entered = False
        seal_zones = ((60, 10, 520, 125), (860, 70, 1278, 220), (260, 575, 1220, 710))
        seal_verify_kws = ("咒印炼化", "咒沛炼化", "勾玉炼化", "炼化次数", "炼化1次", "炼化10次")
        for attempt in range(2):
            src = img if attempt == 0 else self.nav.capture()
            seal_box = self.nav.vision.find_text(src, ["咒印炼化", "炼化"], roi=(1020, 220, 1278, 520))
            if seal_box is None:
                if attempt == 0:
                    self.nav.sleep(0.5)
                    continue
                logger.warning("[咒印炼化] 金钥宝库右侧未识别到「咒印炼化」入口，拒绝盲点固定坐标。")
                return "entry_failed"
            # Attempt 0: tap dead-center of glowing blue diamond icon above label; Attempt 1: tap label center
            tx = seal_box.cx
            ty = max(240, seal_box.cy - 32) if attempt == 0 else seal_box.cy
            self.nav.tap(tx, ty, wait=1.6)
            cur = self.nav.capture()
            seal_txt = read_zones_safe(self.nav.vision, cur, seal_zones)
            if any(k in seal_txt for k in seal_verify_kws):
                entered = True
                break
        if not entered or cur is None:
            logger.warning("[咒印炼化] 未能进入咒印炼化界面。")
            return "entry_failed"

        # Left single-refine button ROI around (290, 585, 585, 695)
        btn_roi = (290, 585, 585, 695)
        btn_txt = self.nav.vision.read_text_concat(cur, roi=btn_roi)
        state = "already"
        if (
            "免费" in btn_txt
            and not any(k in btn_txt for k in ("下次", "下免", "小时", "分钟", "后免费", "60", "勾玉"))
            and not self.nav.vision.has_paid_currency(cur, btn_roi, is_price_strip=False)
        ):
            free_box = self.nav.vision.find_text(cur, ["免费", "炼化1次"], roi=btn_roi)
            tx, ty = (free_box.cx, free_box.cy) if free_box is not None else (435, 635)
            logger.info("[咒印炼化] 检测到每日免费炼化 (%s)，点击 (%d, %d) 执行免费炼化1次...", btn_txt, tx, ty)
            self.nav.tap(tx, ty, wait=3.2)
            # Dismiss reward popup with check_drift=False so refined seal stats (攻击力/得分加成) NEVER trigger false ninja_gear drift!
            aborted_paid = False
            for _ in range(5):
                r_img = self.nav.capture(check_drift=False)
                mid_txt = self.nav.vision.read_text_concat(r_img, roi=(220, 120, 1060, 620))
                if _unexpected_shop_payment(mid_txt):
                    logger.warning("[安全拦截] 咒印炼化后出现付费/消耗弹窗(%s)，立即取消！", mid_txt[:40])
                    _cancel_shop_payment(self.nav, r_img, roi=(220,440,900,712),wait=.9)
                    aborted_paid = True
                    break
                if self.nav.vision.has_text(r_img, ["本周勾玉炼化", "炼化10次"], roi=(700, 100, 1265, 700)):
                    # Verify no confirm overlay (left or center) still sitting on screen
                    if not self.nav.vision.match_template(r_img, "btn_confirm_yellow", roi=(120, 560, 620, 712), threshold=0.80):
                        break
                if self.nav.tap_text(["确定", "确认", "跳过", "继续"], roi=(100, 500, 620, 712), wait=1.1, img=r_img, check_drift=False):
                    continue
                self.nav.tap(160, 640, wait=1.0, check_drift=False)
            if aborted_paid:
                state = "aborted"
            else:
                after_seal = self.nav.capture(check_drift=False)
                after_btn = self.nav.vision.read_text_concat(after_seal, roi=btn_roi)
                still_free = (
                    "免费" in after_btn
                    and not any(k in after_btn for k in ("下次", "下免", "小时", "分钟", "后免费", "60", "勾玉"))
                )
                state = "aborted" if still_free else "refined"
        else:
            logger.info("[咒印炼化] 今日免费炼化已用完或需勾玉 (按钮文字=%s)，安全跳过。", btn_txt)

        # Return to 金钥宝库 via top-left circular back arrow (60, 52) and STRICTLY VERIFY we exited 咒印炼化!
        for _ in range(4):
            self.nav.tap(60, 52, wait=1.2, check_drift=False)
            chk = self.nav.capture(check_drift=False)
            chk_txt = read_zones_safe(self.nav.vision, chk, ((60, 10, 560, 125), (100, 560, 1265, 718)))
            if any(k in chk_txt for k in ("再炼化", "再抽一", "再抽十")):
                if not self.nav.tap_text(["确定", "确认"], roi=(100, 500, 620, 718), wait=1.0, img=chk, check_drift=False):
                    self.nav.tap(330, 650, wait=1.0, check_drift=False)
                continue
            # Confirmed back on main Summon screen when banner/shop icons appear and 炼化10次 is gone
            if not any(k in chk_txt for k in ("炼化10次", "本周勾玉炼化", "炼化1次")) and any(
                k in chk_txt for k in ("金钥宝库", "白银武库", "武器回收", "兑换商店", "召唤一次", "召唤十次", "每日首次免费")
            ):
                self.nav.sleep(0.35)
                break
        return state

    @staticmethod
    def is_verified_silver_armory_screen(img, vision) -> bool:
        """Fail-closed check confirming the active banner is strictly 白银武库 (NEVER 金钥宝库 or 缘结神宫!)."""
        panel_txt = vision.read_text_concat(img, roi=(520, 60, 1275, 580))
        if any(bad in panel_txt for bad in ("金钥宝库", "金钥匙", "咒印炼化", "缘结神宫", "结神符", "SSR", "绝品")):
            return False
        return any(ok in panel_txt for ok in ("白银武库", "送铁锤"))

    @staticmethod
    def parse_silver_key_count(btn1_txt: str, btn10_txt: str = "") -> Optional[int]:
        """Parse held silver-key count from 白银武库 buttons (tolerant to RapidOCR dropping thin '1' in '3/1' -> '3/召唤一次')."""
        if "/" not in (btn1_txt or ""):
            return None
        m = re.search(r"(\d+)\s*/\s*[1Il|](?!\d)", btn1_txt)
        if m:
            return int(m.group(1))
        # RapidOCR often drops the thin '1' between '/' and '召唤一次' (live log: '3/召唤一次' while btn10 is '3/10召唤十次')
        m2 = re.search(r"(\d+)\s*/\s*(?=召唤)", btn1_txt)
        if m2:
            return int(m2.group(1))
        if btn10_txt:
            m10 = re.search(r"(\d+)\s*/\s*10(?!\d)", btn10_txt)
            if m10:
                return int(m10.group(1))
        return None

    def _try_silver_daily_draws(self, initial_img=None) -> List[str]:
        """Perform daily 白银武库 draws according to policy: free_only / free_4000 / free_4000_8000.
        In-game rule: 4000/8000 Ninbi draw buttons ONLY appear after all held 银钥匙 (N/1) are drawn to 0!
        - free_only: draw daily free ONLY; never spend silver keys or Ninbi.
        - free_4000 / free_4000_8000: draw daily free, then drain 白银武库 silver keys (10-pull when >=10,
          single-pull when 1..9, strictly verified on 白银武库 so 金钥匙/结神符 can NEVER be touched),
          then draw 4000 (and 8000) Ninbi draws!
        """
        policy = str(self.cfg.get("daily", {}).get("daily_silver_key_policy", "free_4000_8000"))
        want_ninbi = policy in ("free_4000", "free_4000_8000")
        done: List[str] = []
        self._silver_aborted: bool = False
        oneshot_attempts: Dict[str, int] = {}
        silver_keys_spent = 0
        btn_roi = (605, 610, 945, 702)
        btn10_roi = (955, 610, 1265, 702)
        last_key_count: Optional[int] = None
        stagnant_key_iters = 0

        for i in range(40):
            img = initial_img if (i == 0 and initial_img is not None) else self.nav.capture()
            # 每轮抽取前统一核验白银武库（免费/忍币抽同样适用，切错卡池
            # 绝不点按钮，2026-12-20 全量审查）。
            if not self.is_verified_silver_armory_screen(img, self.nav.vision):
                logger.warning("[安全拦截] 未确认停留在「白银武库」页签，停止抽取。")
                self._silver_aborted = True
                break
            btn_txt = self.nav.vision.read_text_concat(img, roi=btn_roi)

            # Hard safety: never touch jade, longyu, RMB, gold keys, or amulets
            if self.nav.vision.has_paid_currency(img, btn_roi, is_price_strip=False) or any(
                bad in btn_txt for bad in ("勾玉", "金钥匙", "结神符", "¥", "￥")
            ):
                logger.info("[召唤] 白银武库 检测到付费/高价值货币标识 (按钮文字=%s)，停止。", btn_txt)
                break

            # 1. Daily free draw (always allowed for all policies; strictly exclude countdown '下次免费：XX小时XX分'!)
            if "免费" in btn_txt and not any(k in btn_txt for k in ("下次", "下免", "小时", "分钟", "/", "4000", "8000")):
                if oneshot_attempts.get("白银免费抽", 0) >= 2:
                    logger.warning("[召唤] 白银免费抽按钮连续未变化，停止防死循环。")
                    self._silver_aborted = True
                    break
                oneshot_attempts["白银免费抽"] = oneshot_attempts.get("白银免费抽", 0) + 1
                logger.info("[召唤] 白银武库 执行「白银免费抽」 (按钮文字=%s)...", btn_txt)
                self.nav.tap(775, 655, wait=3.2)
                if not self._dismiss_summon_result():
                    self._silver_aborted = True
                    break
                done.append("白银免费抽")
                continue

            # 2. Silver keys holding ('N/1 召唤一次', e.g. '乎1/1召唤一次' or RapidOCR '3/召唤一次'):
            #    Game hides 4000/8000 Ninbi draws until ALL silver keys are spent!
            if "/" in btn_txt:
                if not want_ninbi:
                    logger.info("[召唤] 白银武库 策略为「仅免费」，当前显示银钥匙(%s)，不消耗银钥匙并停止。", btn_txt)
                    break
                btn10_txt = self.nav.vision.read_text_concat(img, roi=btn10_roi)
                parsed_keys = self.parse_silver_key_count(btn_txt, btn10_txt)
                have_keys = parsed_keys if parsed_keys is not None else 0
                if have_keys <= 0:
                    logger.info("[召唤] 白银武库 银钥匙数量为0或不可读(%s)，安全停止。", btn_txt)
                    break
                if not self.is_verified_silver_armory_screen(img, self.nav.vision):
                    logger.warning("[安全拦截] 未确认停留在「白银武库」页签，拒绝点击钥匙按钮(%s)！", btn_txt)
                    self._silver_aborted = True
                    break
                if last_key_count is not None and have_keys >= last_key_count:
                    stagnant_key_iters += 1
                    if stagnant_key_iters >= 2:
                        logger.warning("[召唤] 白银武库 银钥匙数量连续未减少(%d)，安全停止防死循环。", have_keys)
                        self._silver_aborted = True
                        break
                else:
                    stagnant_key_iters = 0
                last_key_count = have_keys

                # Use 10-pull when holding >=10 silver keys AND right button explicitly confirms M/10 (M>=10, non-paid)
                use_ten = False
                if have_keys >= 10:
                    m10 = re.search(r"(\d+)\s*/\s*10(?!\d)", btn10_txt)
                    if (
                        m10
                        and int(m10.group(1)) >= 10
                        and not self.nav.vision.has_paid_currency(img, btn10_roi, is_price_strip=False)
                        and not any(bad in btn10_txt for bad in ("4000", "8000", "勾玉", "金钥匙", "结神符", "¥", "￥"))
                    ):
                        use_ten = True

                if use_ten:
                    logger.info("[召唤] 白银武库 持有银钥匙 %d 把(≥10)，先执行「银钥匙十连」以解锁忍币抽...", have_keys)
                    self.nav.tap(1110, 655, wait=3.5)
                    if not self._dismiss_summon_result():
                        self._silver_aborted = True
                        break
                    silver_keys_spent += 10
                else:
                    logger.info("[召唤] 白银武库 持有银钥匙 %d 把 (%s)，先抽干银钥匙以解锁忍币抽...", have_keys, btn_txt)
                    self.nav.tap(775, 655, wait=3.2)
                    if not self._dismiss_summon_result():
                        self._silver_aborted = True
                        break
                    silver_keys_spent += 1
                continue

            # 3. Ninbi draws (strict boundary match so '40000' never matches '4000'!)
            label = ""
            if re.search(r"(?<!\d)4000(?!\d)", btn_txt) and policy in ("free_4000", "free_4000_8000"):
                label = "白银4000忍币抽"
            elif re.search(r"(?<!\d)8000(?!\d)", btn_txt) and policy == "free_4000_8000":
                label = "白银8000忍币抽"
            else:
                logger.info("[召唤] 白银武库 当前按钮(%s)不在策略(%s)范围内，停止。", btn_txt, policy)
                break

            if oneshot_attempts.get(label, 0) >= 2:
                logger.warning("[召唤] %s 按钮连续未变化，停止防死循环。", label)
                self._silver_aborted = True
                break
            oneshot_attempts[label] = oneshot_attempts.get(label, 0) + 1
            logger.info("[召唤] 白银武库 执行「%s」 (按钮文字=%s)...", label, btn_txt)
            self.nav.tap(775, 655, wait=3.2)
            if not self._dismiss_summon_result():
                self._silver_aborted = True
                break
            if label not in done:
                done.append(label)
        else:
            logger.warning("[召唤] 白银武库 达到单轮最大抽取迭代上限(40)，安全停止（未核验是否抽完）。")
            self._silver_aborted = True

        if silver_keys_spent > 0:
            # Place silver-key summary right after free draw (or first) for clean readable logs
            insert_pos = 1 if (done and done[0] == "白银免费抽") else 0
            done.insert(insert_pos, f"清银钥匙×{silver_keys_spent}")
        return done

    def _find_and_select_banner(
        self,
        tab_keywords: List[str],
        verify_keywords: List[str],
        verify_roi: Tuple[int, int, int, int],
        strict_verify_fn=None,
    ):
        """Dynamically locate a left-side summon pool tab via OCR + sidebar scroll, click its real OCR center,
        and strictly verify the right panel switched before returning the frame.
        Immune to version updates adding/removing UP pools (e.g. 历战成锋 shifting 金钥宝库 & 白银武库 down/off-screen!).
        """
        left_roi = (10, 80, 275, 625)

        def _is_verified(frame) -> bool:
            if not self.nav.vision.has_text(frame, verify_keywords, roi=verify_roi):
                return False
            if strict_verify_fn is not None and not strict_verify_fn(frame, self.nav.vision):
                return False
            return True

        def _clear_blocking_subscreen(frame) -> bool:
            if self.nav.vision.has_text(frame, ["炼化10次", "本周勾玉炼化", "咒印炼化"], roi=(250, 40, 1275, 700)):
                if not self.nav.vision.has_text(frame, ["武器回收", "兑换商店", "召唤一次", "召唤十次"], roi=(10, 580, 1275, 718)):
                    self.nav.tap(60, 52, wait=1.2, check_drift=False)
                    return True
            if self.nav.vision.has_text(frame, ["限定十抽", "连续登录"], roi=(120, 20, 900, 250)):
                self.nav.tap(35, 360, wait=0.7, check_drift=False)
                return True
            return False

        # 0. Already viewing the target banner?
        cur = self.nav.capture()
        if _clear_blocking_subscreen(cur):
            cur = self.nav.capture()
        if _is_verified(cur):
            return cur

        # 1. Scan current view -> scroll DOWN (up to 4x) -> scroll UP (up to 4x) to find target tab by OCR!
        scroll_plan = [None, "down", "down", "down", "down", "up", "up", "up", "up"]
        prev_dir = None
        prev_img = None
        for step_dir in scroll_plan:
            if step_dir is not None:
                if prev_dir == step_dir and prev_img is not None:
                    if self.nav.vision.screen_diff(prev_img, cur, roi=left_roi) < 1.5:
                        continue  # Reached end of sidebar in this direction -> skip to opposite direction
                prev_img = cur
                prev_dir = step_dir
                if step_dir == "down":
                    self.nav.swipe(110, 500, 110, 190, ms=480, wait=0.85)
                else:
                    self.nav.swipe(110, 190, 110, 500, ms=480, wait=0.85)
                cur = self.nav.capture()
                if _clear_blocking_subscreen(cur):
                    cur = self.nav.capture()
                if _is_verified(cur):
                    return cur

            tab_box = self.nav.vision.find_text(cur, tab_keywords, roi=left_roi)
            if tab_box is None:
                continue

            logger.info("[召唤] 左侧栏动态定位到页签「%s」(%d, %d)，点击切换并核验...", tab_box.text, tab_box.cx, tab_box.cy)
            for _tap_try in range(3):
                self.nav.tap(tab_box.cx, tab_box.cy, wait=1.2)
                after = self.nav.capture()
                if _is_verified(after):
                    return after
                if _clear_blocking_subscreen(after):
                    continue
                # Re-read tab location in case a slight list bounce shifted it
                refreshed_box = self.nav.vision.find_text(after, tab_keywords, roi=left_roi)
                if refreshed_box is not None:
                    tab_box = refreshed_box
            logger.warning("[召唤] 点击「%s」后右侧卡池未通过核验，停止盲点。", tab_keywords[0])
            return None

        logger.warning("[召唤] 滚动遍历左侧栏仍未定位到卡池 %s，安全跳过绝不盲点固定坐标！", tab_keywords)
        return None

    def _select_banner(self, tap_xy: Tuple[int, int], verify_keywords: List[str], verify_roi: Tuple[int, int, int, int]):
        """Backward-compatible wrapper: prefer dynamic OCR tab discovery via _find_and_select_banner."""
        return self._find_and_select_banner(verify_keywords[:1], verify_keywords, verify_roi)

    def run(self) -> TaskResult:
        if not self.nav.goto_home_entry("summon", wait=1.6, expected_pages={"summon"}):
            return TaskResult(self.display_name, "error", "无法打开召唤界面")

        logger.info("[召唤一站式] 已进入召唤大厅，按勾选依次扫描：①十日签到(返场) → ②咒印炼化(金钥宝库) → ③白银武库(银钥匙)...")
        d = self.cfg.get("daily", {})
        details = []

        partial_parts = []
        if d.get("summon_10day_signin", False):
            signin_state, c, signin_desc = self._claim_all_up_10day_signins()
            if signin_state == "claimed":
                logger.info("[召唤一站式] ① 十日签到(全UP/返场)：%s", signin_desc)
                details.append(signin_desc)
            elif signin_state == "already":
                logger.info("[召唤一站式] ① 十日签到(全UP/返场)：%s，跳过。", signin_desc)
                details.append(signin_desc)
            elif signin_state == "absent":
                logger.info("[召唤一站式] ① 十日签到(全UP/返场)：%s，跳过。", signin_desc)
                details.append(signin_desc)
            else:
                logger.warning("[召唤一站式] ① 十日签到(全UP/返场)：%s，下次重试。", signin_desc)
                partial_parts.append(f"十日签到未核验完成({signin_desc})")
        else:
            logger.info("[召唤一站式] ① 十日签到(全UP/返场)：未勾选，跳过。")

        failed_parts = []
        # 缘结神宫无需进入；金钥宝库仅进入执行每日免费的「咒印炼化」1次（动态OCR+滚动找页签，不再盲点固定坐标！）
        if d.get("summon_free_seal_refine", True):
            img_gold = self._find_and_select_banner(
                ["金钥宝库", "金钥", "钥宝库", "宝库"],
                ["金钥宝库", "咒印炼化", "送火锤", "送水锤"],
                (750, 100, 1275, 620),
            )
            if img_gold is not None:
                seal_st = self._try_free_seal_refine(initial_img=img_gold)
                if seal_st == "refined":
                    logger.info("[召唤一站式] ② 金钥宝库咒印炼化：免费炼化已完成×1！")
                    details.append("咒印免费炼化×1")
                elif seal_st == "already":
                    logger.info("[召唤一站式] ② 金钥宝库咒印炼化：今日免费次数已用完，跳过。")
                elif seal_st == "entry_failed":
                    partial_parts.append("未能进入咒印炼化界面")
                else:
                    partial_parts.append("咒印免费炼化未核验完成或已安全中止")
            else:
                failed_parts.append("未能切入金钥宝库执行咒印炼化")

        if d.get("summon_free_silver", True):
            img_silv = self._find_and_select_banner(
                ["白银武库", "白银武店", "白银", "银武库", "银武店", "银武", "武库"],
                ["白银武库", "送铁锤", "下次免费", "每日首次免费", "每次召唤必得"],
                (560, 100, 1275, 712),
                strict_verify_fn=self.is_verified_silver_armory_screen,
            )
            if img_silv is not None:
                silver_done = self._try_silver_daily_draws(initial_img=img_silv)
                if silver_done:
                    logger.info("[召唤一站式] ③ 白银武库：%s", "、".join(silver_done))
                else:
                    logger.info("[召唤一站式] ③ 白银武库：今日免费/忍币次数已用完，跳过。")
                details.extend(silver_done)
                if getattr(self, "_silver_aborted", False):
                    partial_parts.append("白银武库抽取中途异常中止，未完全核验")
            else:
                failed_parts.append("未能切入白银武库")

        self.nav.return_home()
        if failed_parts:
            return TaskResult(self.display_name, "error", "；".join(failed_parts + partial_parts + details),
                              details=details + partial_parts + failed_parts)
        if partial_parts:
            return TaskResult(self.display_name, "partial", "；".join(partial_parts + details),
                              details=details + partial_parts)
        summary_s = "、".join(details) if details else "已核验今日召唤免费/忍币次数均已用完，直接退出"
        logger.info("[召唤一站式] ✓ 全部检查完成：%s", summary_s)
        return TaskResult(self.display_name, "ok", summary_s, details=details)


class MaotaiGiftTask(BaseTask):
    """Opt-in top limited event weekly FREE 猫太 surprise; never purchase."""
    idempotent = False  # never replay a claim with an unverified result

    task_id = "maotai_daily_gift"
    display_name = "限时活动·猫太酬宾礼(免费每周惊喜)"

    def is_enabled(self) -> bool:
        return bool(self.cfg.get("daily", {}).get("maotai_daily_gift", False))

    def _find_home_maotai_icon(self, home) -> Optional[Tuple[int, int]]:
        """Locate the 猫太酬宾礼 lucky-cat icon on the Home left columns (2-col OR returning-account 3-col layout!)."""
        if hasattr(self.nav.vision, "match_template"):
            m_cat = self.nav.vision.match_template(home, "home_maotai", roi=(90, 140, 275, 560), threshold=0.78)
            if m_cat:
                return int(m_cat[0]), int(m_cat[1])
        mb = self.nav.vision.find_text(home, ["猫太酬宾", "猫太", "猫酬", "酬宾"], roi=(20, 140, 275, 580))
        if mb:
            # Full-width row OCR may merge '好友'+'猫太酬宾礼' OR '忍者小屋'+'猫太酬宾礼';
            # shift tap onto the right icon column when merged!
            x1 = getattr(mb, "x1", 95)
            x2 = getattr(mb, "x2", mb.cx + 28)
            merged = any(k in (getattr(mb, "text", "") or "") for k in ("好友", "忍者小屋", "小屋", "活动"))
            tap_x = max(140, x2 - 34) if (merged or x1 < 85) else mb.cx
            return int(tap_x), int(max(165, mb.cy - 18))
        return None

    WEEKLY_ROI = (750, 200, 990, 285)
    WEEKLY_DOT_ROI = (935, 200, 980, 241)
    SIDEBAR_ROI = (10, 95, 245, 705)

    @staticmethod
    def _is_selected_top_maotai(nav, img) -> bool:
        # Distinguish the top event tab from the Home lucky-cat paid-only overlay.
        if nav.detect_page(img) != "limited_event":
            return False
        header = nav.vision.read_text_concat(img, roi=(245, 10, 1255, 195))
        return ("猫太" in header or "酬宾礼" in header) and "活动时间" in header

    @classmethod
    def claim_weekly_in_hub(cls, nav, img) -> tuple[str, str]:
        """Shared by standalone and limited-event sweep; never touches paid card.
        Live verified: x=880,y=245, red dot x=959,y=219; after claim both vanish.
        """
        if nav.detect_page(img) != "limited_event":
            return "partial", "顶部限时活动页面未核验"
        tab = None
        for attempt in range(3):
            tab = nav.vision.find_text(img, ["猫太酬宾礼", "猫太", "酬宾礼"], roi=cls.SIDEBAR_ROI)
            if tab is not None:
                break
            if attempt < 2:
                nav.swipe(115, 190 if attempt == 0 else 580, 115, 595 if attempt == 0 else 190, ms=450, wait=0.85)
                img = nav.capture(check_drift=False)
        if tab is None:
            return "skipped", "顶部限时活动未找到猫太页签，本次无可领入口"
        sidebar_dot = (195, max(90, tab.cy - 65), 245, min(710, tab.cy + 18))
        if not cls._is_selected_top_maotai(nav, img):
            nav.tap(tab.cx, tab.cy, wait=1.5)
            img = nav.capture(check_drift=False)
        if not cls._is_selected_top_maotai(nav, img):
            return "partial", "猫太页签切换后未核验"
        wk_box = nav.vision.find_text(img, ["每周惊喜"], roi=cls.WEEKLY_ROI)
        has_dot = nav.vision.has_red_dot_badge(img, cls.WEEKLY_DOT_ROI, threshold=0.52)
        if wk_box is None:
            if not has_dot and not nav.vision.has_red_dot_badge(img, sidebar_dot, threshold=0.55):
                return "skipped", "猫太每周惊喜按钮及红点均不存在，本周当前无可领取奖励"
            return "partial", "猫太仍有红点但未核验到每周惊喜，安全跳过"
        if not has_dot:
            return "skipped", "猫太每周惊喜无红点，本次不重复领取"
        if not nav.vision.is_safe_non_jade_roi(img, cls.WEEKLY_ROI, strict_no_jade=True):
            return "partial", "每周惊喜按钮未核验为免费，禁止点击"
        if not (750 <= wk_box.cx <= 990 and 200 <= wk_box.cy <= 285):
            return "partial", "每周惊喜按钮坐标超出实测区域，禁止点击"
        nav.tap(wk_box.cx, wk_box.cy, wait=1.5)
        reward = nav.capture(check_drift=False)
        reward_txt = nav.vision.read_text_concat(reward, roi=(350, 60, 915, 575))
        if "恭喜获得" in reward_txt:
            nav.dismiss_reward_popups(3)
        after = nav.capture(check_drift=False)
        if cls._is_selected_top_maotai(nav, after):
            remaining = nav.vision.find_text(after, ["每周惊喜"], roi=cls.WEEKLY_ROI)
            if remaining is None and not nav.vision.has_red_dot_badge(after, cls.WEEKLY_DOT_ROI, threshold=0.52):
                return "ok", "已领取并核验猫太每周惊喜免费礼包"
        return "partial", "每周惊喜点击后未核验按钮消失，禁止重复点击"

    def run(self) -> TaskResult:
        if not self.nav.return_home():
            return TaskResult(self.display_name, "error", "无法返回主界面")
        home = self.nav.capture(check_drift=False)
        banner = self.nav.vision.find_text(home, ["刃间", "飘雪", "限时"], roi=(420, 10, 660, 82))
        self.nav.tap(banner.cx if banner else 505, 52, wait=2.2)
        img = self.nav.capture(check_drift=False)
        if self.nav.is_home(img):
            self.nav.tap(505, 52, wait=2.2)
            img = self.nav.capture(check_drift=False)
        if self.nav.detect_page(img) != "limited_event":
            self.nav.return_home()
            return TaskResult(self.display_name, "partial", "顶部限时活动入口未核验")
        self.nav.set_expected_pages({"limited_event", "maotai", "reward_modal"})
        status, summary = self.claim_weekly_in_hub(self.nav, img)
        self.nav.return_home()
        return TaskResult(self.display_name, status, summary)


class ShopAllInOneTask(BaseTask):
    idempotent = False  # spends currency; never replay whole task after an error
    """Unified Shop Hub: enters 商店 ONCE and completes ALL shop-related daily/weekly actions seamlessly:
    1. 超值特惠 → 神龙契约每日领取 (if owned; safely skipped if not purchased)
    2. 限购商店 → 每周特惠「每周免费福利」(1万忍币袋，严格0勾玉/0龙玉/0真钱!)
    3. 限购商店 → 悬赏商店 忍币购买 C/D 悬赏奖册
    4. 限购商店 → 宝物养成 追梦 2000神龙之血换随机SS未鉴定图卷 (optional, normal 1x / 神龙 2x)
    5. 神秘商店 → 勾玉刷新(按需) + 常规道具逐件忍币/勾玉扫货 + 指定/自定义忍者勾玉碎片
    """

    task_id = "shop_all"
    display_name = "商店一站式(神龙/限购免费/SS图卷/悬赏册/神秘商店)"

    # 4 card X-ranges in 限购商店→宝物养成 (verified on 1280x720 live screenshot):
    # Unbought SS级未鉴定图卷 may sit in ANY column (0..3), while sold-out cards shift to the right!
    TREASURE_CARD_XS: Tuple[Tuple[int, int], ...] = (
        (28, 274),
        (284, 530),
        (540, 786),
        (796, 1042),
    )

    def _checkpoint_can_skip(self,record):
        if not super()._checkpoint_can_skip(record):return False
        if self.cfg.get("daily",{}).get("shenlong_contract",True):
            summary=record.get("summary","")
            return any(k in summary for k in ("未开通神龙契约","神龙累计奖励进度","神龙累计30次额外奖励已领取"))
        return True

    def is_enabled(self) -> bool:
        d = self.cfg.get("daily", {})
        b = self.cfg.get("assembly", {}).get("bounty", {})
        return bool(
            d.get("shenlong_contract", True)
            or d.get("limit_shop_free_claim", True)
            or d.get("limit_shop_ss_scroll_blood", False)
            or (b.get("enabled", True) and b.get("buy_cd_books_ninbi", True))
            or MysteryShopTask(self.nav, self.cfg).is_enabled()
        )

    @staticmethod
    def _parse_balance_text(txt: str) -> Optional[int]:
        """Parse integer balance from OCR string (supports '2541', '1.2万', and ignores leading icon '0' in '0 2541')."""
        clean = txt.replace(",", "").strip()
        if not clean:
            return None
        m_wan = re.search(r"(\d+(?:\.\d+)?)\s*万", clean)
        if m_wan:
            return int(round(float(m_wan.group(1)) * 10000))
        nums = re.findall(r"\d+", clean)
        if not nums:
            return None
        # If icon artifact produced a leading '0' before the real number (e.g. '0 2541'), take the trailing real balance!
        if len(nums) >= 2 and nums[0] == "0":
            return int(nums[-1])
        return int(nums[-1])

    @classmethod
    def parse_dragon_blood_balance(cls, img, vision) -> Optional[int]:
        """Read current 神龙之血 balance from the top bar inside 限购商店.
        Calibrated on 1280x720 live screen: bamboo icon ends at x=896, digits sit at x=902..972, '+' starts at x=976.
        """
        txt = vision.read_text_concat(img, roi=(902, 12, 972, 56))
        val = cls._parse_balance_text(txt)
        if val is not None:
            return val
        if hasattr(vision, "read_framed_int"):
            fval = vision.read_framed_int(img, (902, 14, 972, 54))
            if fval is not None and fval >= 0:
                return fval
        # Last-resort wider ROI (guards against icon '0' artifact via _parse_balance_text)
        return cls._parse_balance_text(vision.read_text_concat(img, roi=(850, 8, 975, 62)))

    @classmethod
    def find_limit_ss_scroll_card(cls, img, vision) -> Tuple[str, str, Optional[Tuple[int, int]]]:
        """Locate and inspect 'SS级未鉴定图卷' across ALL 4 slots in 限购商店→宝物养成.
        - Scans each card column independently so unbought SS scroll in Slot 1/2/3 OR sold-out in Slot 4 is ALWAYS found!
        - Uses check_gold_pixels=False for 龙玉 check because the 神龙之血 bamboo icon itself has ~140 gold pixels!
        Returns (state, info, tap_xy) where state in ('sold_out', 'buyable', 'paid_blocked', 'not_found').
        """
        seen_titles: List[str] = []
        for x1, x2 in cls.TREASURE_CARD_XS:
            title_txt = vision.read_text_concat(img, roi=(x1, 118, x2, 195)).upper()
            if title_txt:
                seen_titles.append(title_txt)
            if "SS" not in title_txt:
                continue

            cx = (x1 + x2) // 2
            body_bright = vision.mean_brightness(img, (x1 + 20, 220, x2 - 20, 480))
            bottom_txt = vision.read_text_concat(img, roi=(x1, 515, x2, 625))
            if (
                body_bright < 140
                or any(k in bottom_txt for k in ("已购买", "己购买", "已售", "已买"))
                or re.search(r"剩余[^\d]*0(?!\d)", bottom_txt)
            ):
                return "sold_out", f"bright={body_bright:.0f}", (cx, 390)

            price_roi = (x1 + 3, 520, x2 - 3, 622)
            # CRITICAL: check_gold_pixels MUST be False here because 神龙之血 bamboo icon has ~140 gold pixels!
            if (
                vision.has_jade_icon(img, price_roi, min_pixels=55)
                or vision.has_rmb_symbol(img, price_roi)
                or vision.has_longyu_icon(img, price_roi, check_gold_pixels=False)
            ):
                return "paid_blocked", bottom_txt, (cx, 390)
            return "buyable", bottom_txt, (cx, 390)

        return "not_found", " | ".join(seen_titles), None

    @classmethod
    def inspect_limit_ss_scroll_card(cls, img, vision) -> Tuple[str, str]:
        """Inspect 'SS级未鉴定图卷' in 限购商店→宝物养成 across all 4 slots. Returns (state, info)."""
        state, info, _ = cls.find_limit_ss_scroll_card(img, vision)
        return state, info

    @staticmethod
    def inspect_weekly_free_card(img, vision) -> Tuple[str, Optional[Tuple[int, int]]]:
        """Inspect '每周免费福利' (1w Ninbi bag) in 限购商店→每周特惠:
        - When UNCLAIMED: sits on the FAR LEFT (page 0), bright beige card (covers both top & bottom rows!).
        - When CLAIMED: shifts to the FAR RIGHT as a dimmed dark card (brightness ~75.3 & '已购买').
        Returns (state, tap_xy) where state in ('sold_out', 'claimable', 'not_found').
        """
        title_box = vision.find_text(img, ["每周免费福利", "每周免费", "免费福利"], roi=(10, 110, 1098, 520))
        if not title_box:
            return "not_found", None
        x1 = max(10, title_box.cx - 102)
        x2 = min(1098, title_box.cx + 102)
        y1 = max(110, title_box.y1 - 12)
        y2 = min(635, y1 + 250)
        body_bright = vision.mean_brightness(img, (x1 + 15, y1 + 55, x2 - 15, min(y2 - 55, y1 + 185)))
        bot_roi = (x1, max(y1 + 140, y2 - 75), x2, y2)
        bot_txt = vision.read_text_concat(img, roi=bot_roi)
        if body_bright < 140 or any(k in bot_txt for k in ("已购买", "己购买", "已领取", "已售")):
            return "sold_out", None
        # Avoid check_gold_pixels=True false-positives on yellow '免费' text/bag ribbon while strictly blocking 勾玉/龙玉/¥/non-zero prices!
        if (
            vision.has_jade_icon(img, bot_roi, min_pixels=55)
            or vision.has_longyu_icon(img, bot_roi, check_gold_pixels=False)
            or vision._has_rmb_price_text(bot_txt)
            or "勾玉" in bot_txt
            or ("免费" not in bot_txt and re.search(r"[1-9]\d*", bot_txt) is not None)
        ):
            return "not_found", None
        return "claimable", (title_box.cx, (y1 + y2) // 2)

    def _claim_limit_shop_free_gifts(self) -> str:
        """Inside 限购商店→每周特惠 (OCR-located right tab, never blind-tapped!):
        1. Check PAGE 0 (far-left initial view) FIRST — unclaimed '每周免费福利' (1w Ninbi bag) sits bright on the left!
        2. Swipe left (up to 2 pages, early-stopping when scroll hits end) to verify if it already moved right as dark '已购买'.
        3. Fallback right swipe if the list was pre-scrolled before entry.
        (Skips 每日特惠 completely since it has no free items.)
        """
        ok_tab, _ = _tap_limit_shop_subtab(
            self.nav,
            ["每周特惠"],
            verify_keywords=[],
            wait=1.0,
        )
        if not ok_tab:
            return "限购每周免费福利未核验（未定位到每周特惠页签）"

        def _try_claim_on_frame(img_wk, page_label: str) -> Optional[str]:
            wk_state, wk_xy = self.inspect_weekly_free_card(img_wk, self.nav.vision)
            if wk_state == "claimable" and wk_xy:
                logger.info("[限购商店] %s发现亮起「每周免费福利」(%d, %d)，安全领取...", page_label, wk_xy[0], wk_xy[1])
                self.nav.tap(wk_xy[0], wk_xy[1], wait=1.0)
                pop = self.nav.capture()
                btn = self.nav.vision.find_text(pop, ["免费", "购买", "领取", "确定"], roi=(420, 440, 860, 715))
                if btn:
                    b_roi = (max(0, min(520, btn.x1 - 80)), max(420, btn.y1 - 20), min(1280, max(816, btn.x2 + 45)), min(718, btn.y2 + 20))
                    if not self.nav.vision.has_paid_currency(pop, b_roi, is_price_strip=False):
                        self.nav.tap(btn.cx, btn.cy, wait=1.2)
                        self.nav.dismiss_reward_popups(3)
                        after = self.nav.capture()
                        st_after = self.inspect_weekly_free_card(after, self.nav.vision)[0]
                        if st_after == "sold_out":
                            return "已领取每周免费福利(1万忍币，已核验售罄)"
                        if st_after != "claimable":
                            return "已领取每周免费福利(1万忍币)"
                        return "每周免费福利点击后未核验领取"
                    logger.warning("[安全拦截] 每周免费福利确认框出现非免费标识，已取消！")
                    self.nav.tap(150, 150, wait=0.6)
                    return "每周免费福利拦截跳过（未核验领取）"
                self.nav.dismiss_reward_popups(3)
                after = self.nav.capture()
                st_after = self.inspect_weekly_free_card(after, self.nav.vision)[0]
                if st_after == "sold_out":
                    return "已领取每周免费福利(1万忍币，已核验售罄)"
                # 卡片消失(not_found)不是领取证据，可能只是页面变化。
                return "每周免费福利点击后未核验领取"
            if wk_state == "sold_out":
                return "限购每周免费福利本周已领"
            return None

        prev_img = None
        for page_idx in range(3):
            img_wk = self.nav.capture()
            res = _try_claim_on_frame(img_wk, f"第{page_idx}页")
            if res is not None:
                return res
            if prev_img is not None and self.nav.vision.screen_diff(prev_img, img_wk, roi=(20, 115, 1095, 635)) < 1.5:
                break
            prev_img = img_wk
            if page_idx < 2:
                self.nav.swipe(960, 380, 150, 380, ms=420, wait=0.7)

        # Fallback: if 每周特惠 was pre-scrolled right before entry, swipe back right once to check far left
        self.nav.swipe(150, 380, 960, 380, ms=420, wait=0.7)
        res_back = _try_claim_on_frame(self.nav.capture(), "回扫左侧")
        if res_back is not None:
            return res_back
        # 全程未找到免费福利卡：不能报已检查成功，降级未核验下次重试。
        return "限购每周免费福利未核验（未找到卡片）"

    @staticmethod
    def _ss_scroll_week_key(now: Optional[datetime] = None) -> str:
        """Weekly reset is Sunday 05:00 China time (05:05 safe buffer).
        Keep the legacy ISO-week format: shifting the Sunday boundary to the
        Monday label preserves existing Mon-Sat ledgers within the same week.
        """
        dt = now if now is not None else datetime.now(CN_TZ)
        dt = dt.replace(tzinfo=CN_TZ) if dt.tzinfo is None else dt.astimezone(CN_TZ)
        return (dt - timedelta(hours=5,minutes=5) + timedelta(days=1)).strftime("%G-W%V")

    def _ss_scroll_state_path(self) -> Optional[Path]:
        log_dir = getattr(self.nav, "log_dir", None)
        if not log_dir:
            return None
        return Path(log_dir) / "shop_weekly_state.json"

    def _load_ss_scroll_week_state(self, week_key: str) -> Dict[str, int]:
        path = self._ss_scroll_state_path()
        if path is None or not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("week") == week_key:
                return {
                    "bought": max(0, int(data.get("ss_scroll_bought", 0))),
                    "cap": max(0, int(data.get("ss_scroll_cap", 0))),
                }
        except Exception:
            pass
        return {}

    def _save_ss_scroll_week_state(self, week_key: str, bought: int, cap: int = 0) -> None:
        path = self._ss_scroll_state_path()
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "week": week_key,
                "ss_scroll_bought": max(0, int(bought)),
                "ss_scroll_cap": max(0, int(cap)),
            }
            path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    def _buy_limit_ss_scroll_with_blood(self, has_shenlong: Optional[bool] = None) -> str:
        """Inside 限购商店→宝物养成 (1192, 532): dream-chase 2000 神龙之血 → 随机SS未鉴定图卷.

        Supports configurable weekly target `daily.limit_shop_ss_scroll_count`:
          - 1: 仅换 1 次（即使开通神龙上限 2 次，本周也只换 1 次并保留第 2 次；跨次运行自动去重）
          - 2: 全部换完（未开神龙上限 1 次自动买满停，开神龙上限 2 次买满 2 张停）
        """
        raw_target = self.cfg.get("daily", {}).get("limit_shop_ss_scroll_count", 2)
        try:
            target_count = int(raw_target)
        except (TypeError, ValueError):
            target_count = 2
        if target_count <= 0:
            return "追梦SS图卷本周兑换次数设为0，跳过"
        target_count = min(2, target_count)

        ok_tab, _ = _tap_limit_shop_subtab(
            self.nav,
            ["宝物养成"],
            verify_keywords=["未鉴定图卷", "龙血礼包", "随机宝", "宝物"],
            verify_roi=(20, 110, 1085, 220),
            wait=1.1,
        )
        if not ok_tab:
            return "追梦SS图卷未核验（未能切入宝物养成页签）"

        week_key = self._ss_scroll_week_key()
        wk_state = self._load_ss_scroll_week_state(week_key)
        ledger_bought = wk_state.get("bought", 0)
        known_cap = wk_state.get("cap", 0)
        if has_shenlong is True:
            known_cap = 2
        elif has_shenlong is False and known_cap == 0:
            known_cap = 1

        bought = 0
        for _ in range(target_count):
            img = self.nav.capture()
            state, info, card_xy = self.find_limit_ss_scroll_card(img, self.nav.vision)
            if state == "not_found":
                # Fallback in case an event added extra cards on the right
                self.nav.swipe(960, 380, 150, 380, ms=420, wait=0.8)
                img = self.nav.capture()
                state, info, card_xy = self.find_limit_ss_scroll_card(img, self.nav.vision)
            if state == "sold_out":
                return f"追梦SS图卷买满({bought}张，已核验)" if bought else "追梦SS未鉴定图卷本周已买完（已核验售罄）"
            if state != "buyable" or card_xy is None:
                # not_found/paid_blocked 不是完成证据，降级未核验。
                return (f"追梦SS图卷×{bought}（已核验），后续未核验({state})" if bought
                        else f"追梦SS图卷未核验({state})")

            m_rem_before = re.search(r"剩余[^\d]*(\d+)", info)
            rem_before = int(m_rem_before.group(1)) if m_rem_before else None
            if rem_before is not None and rem_before >= 2:
                known_cap = 2

            # Cross-run + manual-buy weekly quota guard (prevents buying 2nd scroll when target_count == 1!)
            screen_bought = max(0, known_cap - rem_before) if (known_cap > 0 and rem_before is not None) else 0
            already_bought = max(ledger_bought, screen_bought)
            if already_bought >= target_count:
                if known_cap > 0 or ledger_bought > 0:
                    self._save_ss_scroll_week_state(week_key, already_bought, known_cap)
                rem_note = f"保留剩余{rem_before}次" if rem_before is not None else "保留剩余次数"
                if bought > 0:
                    return f"追梦2000龙血换SS图卷×{bought}（已达本周上限{target_count}次，{rem_note}，已核验）"
                return f"追梦SS图卷本周已达设定上限{already_bought}/{target_count}次（{rem_note}，跳过）"

            blood = self.parse_dragon_blood_balance(img, self.nav.vision)
            if blood is not None and blood < 2000:
                msg = f"龙血不足2000(当前{blood})，跳过SS图卷"
                return f"追梦SS图卷×{bought}，{msg}" if bought else msg

            logger.info(
                "[限购商店] 追梦2000龙血换「SS级未鉴定图卷」(%d,%d, 当前龙血=%s, 本周目标=%d/%d)...",
                card_xy[0], card_xy[1], blood, already_bought + 1, target_count,
            )
            self.nav.tap(card_xy[0], card_xy[1], wait=1.1)
            pop = self.nav.capture()
            btn = self.nav.vision.find_text(pop, ["购买", "确定", "兑换"], roi=(420, 440, 860, 718))
            if not btn:
                self.nav.tap(150, 150, wait=0.6)
                break
            b_roi = (max(0, min(520, btn.x1 - 80)), max(420, btn.y1 - 20), min(1280, max(816, btn.x2 + 45)), min(718, btn.y2 + 20))
            # CRITICAL: check_gold_pixels=False so yellow confirm button & 神龙之血 icon are NEVER misclassified as 龙玉!
            if (
                self.nav.vision.has_jade_icon(pop, b_roi, min_pixels=55)
                or self.nav.vision.has_rmb_symbol(pop, b_roi)
                or self.nav.vision.has_longyu_icon(pop, b_roi, check_gold_pixels=False)
            ):
                logger.warning("[安全拦截] SS图卷弹窗检测到勾玉/龙玉/充值，立即取消！")
                self.nav.tap(150, 150, wait=0.6)
                break

            self.nav.tap(btn.cx, btn.cy, wait=1.3)
            after_tap = self.nav.adb.screencap()
            after_body = self.nav.vision.read_text_concat(after_tap, roi=(240, 180, 1040, 540))
            if _unexpected_shop_payment(after_body):
                _cancel_shop_payment(self.nav,after_tap,wait=.6)
                if any(k in after_body for k in ("神龙之血不足","龙血不足")):
                    return (f"追梦2000龙血换SS图卷×{bought}（神龙之血不足，已停止）" if bought else "神龙之血不足，跳过追梦SS图卷")
                return f"追梦SS图卷×{bought}（付款请求已拦截，购买未核验）"
            self.nav.dismiss_reward_popups(3)

            # Strictly verify purchase took effect (card sold out, remaining count dropped, or dragon blood decreased)
            post = self.nav.capture()
            st_after, info_after, _ = self.find_limit_ss_scroll_card(post, self.nav.vision)
            blood_after = self.parse_dragon_blood_balance(post, self.nav.vision)
            m_rem_after = re.search(r"剩余[^\d]*(\d+)", info_after)
            rem_after = int(m_rem_after.group(1)) if m_rem_after else None
            verified = (
                st_after == "sold_out"
                or (rem_before is not None and rem_after is not None and rem_after < rem_before)
                or (blood is not None and blood_after is not None and blood_after < blood)
            )
            if verified:
                bought += 1
                ledger_bought = max(ledger_bought + 1, already_bought + 1)
                if st_after == "sold_out" and known_cap == 0 and rem_before == 1:
                    known_cap = ledger_bought
                self._save_ss_scroll_week_state(week_key, ledger_bought, known_cap)
                if st_after == "sold_out":
                    return f"追梦SS图卷买满({bought}张，已核验)"
                if ledger_bought >= target_count:
                    rem_note = f"，保留剩余{rem_after}次" if rem_after is not None and rem_after > 0 else ""
                    return f"追梦2000龙血换SS图卷×{bought}（已达本周上限{target_count}次{rem_note}，已核验）"
            else:
                logger.warning("[限购商店] 点击购买SS图卷后未核验到次数或龙血变化，停止重复尝试。")
                break

        return (f"追梦2000龙血换SS图卷×{bought}（已核验）" if bought
                else "追梦SS图卷未核验购买（点击后无次数/龙血变化证据）")

    def _ensure_limit_shop_open(self) -> bool:
        """Switch to 限购商店 via bottom-bar OCR inside 商店 and strictly verify right-side sub-tabs loaded."""
        ok, _ = _tap_shop_bottom_tab(
            self.nav,
            ["限购商店", "限购"],
            verify_fn=lambda cur: any(
                k in self.nav.vision.read_text_concat(cur, roi=(1050, 95, 1278, 650))
                for k in ("每日特惠", "每周特惠", "忍者养成", "悬赏商店", "宝物养成")
            ),
            fallback_xy=(783, 694),
            wait=1.1,
        )
        return ok

    def run(self) -> TaskResult:
        if not self.nav.goto_home_entry("shop", wait=1.7, expected_pages={"shop"}):
            return TaskResult(self.display_name, "error", "无法打开商店")

        logger.info("[商店一站式] 已进入商店，开始逐项扫描：①神龙契约 → ②限购免费/悬赏奖册/SS图卷 → ③神秘商店...")
        d = self.cfg.get("daily", {})
        b = self.cfg.get("assembly", {}).get("bounty", {})
        details: List[str] = []
        has_partial = False

        # 1. 超值特惠 → 神龙契约 (if enabled; stays in 商店!)
        has_shenlong: Optional[bool] = None
        if d.get("shenlong_contract", True):
            sh = ShenlongContractTask(self.nav, self.cfg)
            sh.stay_in_shop = True
            res_sh = sh.run()
            logger.info("[商店一站式] ① 神龙契约：%s", res_sh.summary)
            details.append(res_sh.summary)
            if res_sh.status != "ok":
                has_partial = True
            elif "未开通神龙契约" in res_sh.summary:
                has_shenlong = False
            elif "神龙契约" in res_sh.summary:
                has_shenlong = True

        # 2. 限购商店 (784, 693) → 免费福利 + C/D悬赏奖册 + 追梦2000龙血SS图卷
        want_free = bool(d.get("limit_shop_free_claim", True))
        want_cd_books = bool(b.get("enabled", True) and b.get("buy_cd_books_ninbi", True))
        want_ss_scroll = bool(d.get("limit_shop_ss_scroll_blood", False))
        if want_free or want_cd_books or want_ss_scroll:
            if self._ensure_limit_shop_open():
                if want_free:
                    msg_free = self._claim_limit_shop_free_gifts()
                    logger.info("[商店一站式] ②-1 限购每周免费福利：%s", msg_free)
                    details.append(msg_free)
                    if "未核验" in msg_free:
                        has_partial = True
                if want_cd_books:
                    ok_bsub, _ = _tap_limit_shop_subtab(
                        self.nav,
                        ["悬赏商店"],
                        verify_keywords=["悬赏奖册", "赏奖册", "悬赏令", "悬赏"],
                        verify_roi=(20, 110, 1085, 230),
                        wait=1.1,
                    )
                    if ok_bsub:
                        ok_bk, msg_bk, _ = BountyShopBooksTask(self.nav, self.cfg).buy_books_in_limit_shop()
                    else:
                        ok_bk, msg_bk = False, "未能切入限购→悬赏商店页签(未核验)"
                    logger.info("[商店一站式] ②-2 限购C/D悬赏奖册：%s", msg_bk)
                    details.append(msg_bk)
                    if ok_bk:
                        setattr(self.nav, "_cd_books_verified_in_run", True)
                    else:
                        has_partial = True
                if want_ss_scroll:
                    msg_ss = self._buy_limit_ss_scroll_with_blood(has_shenlong=has_shenlong)
                    logger.info("[商店一站式] ②-3 追梦2000龙血SS图卷：%s", msg_ss)
                    details.append(msg_ss)
                    if "未核验" in msg_ss:
                        has_partial = True
            else:
                details.append("未能切入限购商店")
                has_partial = True

        # 3. 神秘商店 (1018, 693) — stays inside the SAME 商店 session!
        ms_task = MysteryShopTask(self.nav, self.cfg)
        if ms_task.is_enabled():
            res_ms = ms_task.run_in_open_shop()
            logger.info("[商店一站式] ③ 神秘商店：%s", res_ms.summary)
            details.append(res_ms.summary)
            if res_ms.status != "ok":
                has_partial = True

        self.nav.return_home()
        status = "partial" if has_partial else "ok"
        if status == "ok":
            logger.info("[商店一站式] ✓ 商店一站式全部扫描与核验完成！")
        return TaskResult(self.display_name, status, "；".join(details) or "商店一站式完成", details=details)
