"""Ninja Cabin training & Spirit Beast Patrol tasks."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from nmd3.core.vision import imread_unicode, imwrite_unicode
from nmd3.tasks.base import BaseTask, TaskResult, read_zones_safe

logger = logging.getLogger("nmd3.tasks.cabin_patrol")


class NinjaCabinTrainingTask(BaseTask):
    task_id = "ninja_cabin_training"
    display_name = "忍者小屋碎片修炼"

    # Calibrated 1280x720 ROIs verified on e04_cabin.png ('19小时28分'), dbg_cabin_stuck_now.png ('22小时59分'), & dbg_cabin_now.png
    TIMER_ROI = (245, 668, 398, 715)  # Starts at x=245 so '问' stays a full CJK char (never sliced into '1') & 2-digit hours never clip!
    ICON_RED_DOT_ROI = (322, 600, 376, 652)
    ICON_PORTRAIT_ROI = (292, 632, 338, 676)  # 46x44 inner headshot safely away from top-right red dot!
    NINJA_BAR_ROI = (20, 568, 900, 712)  # Bottom ninja selection bar inside '选择忍者' modal

    def is_enabled(self) -> bool:
        return bool(self.cfg.get("daily", {}).get("ninja_cabin_training", True))

    @staticmethod
    def is_dispatch_modal_open(img: np.ndarray, vision) -> bool:
        """Reliably detect the bottom '选择忍者 / 🍙5 开始修炼' dispatch bar (verified on dbg_cabin_modal.png)."""
        if vision.find_text(img, ["开始修炼", "立即修炼"], roi=(980, 625, 1265, 710)) is not None:
            return True
        bot_txt = vision.read_text_concat(img, roi=(0, 480, 1280, 720))
        return any(k in bot_txt for k in ("选择忍者", "选樨忍者", "开始修炼", "立即修炼", "修炼完", "可获得"))

    def _memory_paths(self) -> Tuple[Path, Path]:
        base = Path(__file__).resolve().parents[2] / "logs"
        base.mkdir(parents=True, exist_ok=True)
        return base / "cabin_last_ninja.png", base / "cabin_last_ninja.json"

    def _save_trained_ninja_memory(
        self,
        portrait: Optional[np.ndarray] = None,
        fragment_name: str = "",
    ) -> None:
        """Persist trained ninja headshot crop & claimed fragment name so next round ALWAYS selects the exact same ninja."""
        png_path, json_path = self._memory_paths()
        if portrait is not None and portrait.size > 0:
            imwrite_unicode(png_path, portrait)
        meta = {}
        if json_path.exists():
            try:
                meta = json.loads(json_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        if fragment_name:
            meta["fragment_name"] = fragment_name
        meta["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        try:
            json_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    def _load_trained_ninja_memory(self) -> Tuple[Optional[np.ndarray], str]:
        png_path, json_path = self._memory_paths()
        portrait = imread_unicode(png_path) if png_path.exists() else None
        frag_name = ""
        if json_path.exists():
            try:
                frag_name = str(json.loads(json_path.read_text(encoding="utf-8")).get("fragment_name", ""))
            except Exception:
                frag_name = ""
        return portrait, frag_name

    @staticmethod
    def extract_icon_portrait(cabin_img: np.ndarray) -> Optional[np.ndarray]:
        """Crop the 48x48 inner ninja headshot from the bottom-left 忍者修炼 icon."""
        x1, y1, x2, y2 = NinjaCabinTrainingTask.ICON_PORTRAIT_ROI
        crop = cabin_img[y1:y2, x1:x2]
        return crop.copy() if crop.size > 0 else None

    @staticmethod
    def match_ninja_in_select_bar(
        modal_img: np.ndarray,
        portrait_icon: np.ndarray,
        threshold: float = 0.65,
    ) -> Optional[Tuple[int, int, float]]:
        """Locate the previously trained ninja inside the '选择忍者' bar (scale ~1.6x, verified 0.888 vs <=0.30!).

        Returns `(tap_x, tap_y, score)` or `None` if not visible on the current bar page.
        """
        if portrait_icon is None or portrait_icon.size == 0:
            return None
        bx1, by1, bx2, by2 = NinjaCabinTrainingTask.NINJA_BAR_ROI
        bar = modal_img[by1:by2, bx1:bx2]
        if bar.size == 0:
            return None
        best_score = -1.0
        best_pt: Optional[Tuple[int, int]] = None
        for scale in (1.55, 1.60, 1.65):
            tpl = cv2.resize(portrait_icon, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            if tpl.shape[0] >= bar.shape[0] or tpl.shape[1] >= bar.shape[1]:
                continue
            res = cv2.matchTemplate(bar, tpl, cv2.TM_CCOEFF_NORMED)
            _, mx, _, loc = cv2.minMaxLoc(res)
            if float(mx) > best_score:
                best_score = float(mx)
                cx = bx1 + loc[0] + tpl.shape[1] // 2
                cy = by1 + loc[1] + tpl.shape[0] // 2
                best_pt = (cx, cy)
        if best_pt is not None and best_score >= threshold:
            return best_pt[0], best_pt[1], best_score
        return None

    @staticmethod
    def parse_claimed_fragment_name(popup_img: np.ndarray, vision) -> str:
        """Extract claimed ninja fragment name (e.g. '极刃·血影碎片') from the 恭喜获得 reward popup."""
        txt = vision.read_text_concat(popup_img, roi=(260, 210, 1020, 560))
        m = re.search(r"([\u4e00-\u9fa5A-Za-z0-9·]{2,12}碎片)", re.sub(r"\s+", "", txt or ""))
        return m.group(1) if m else ""

    @staticmethod
    def read_cabin_training_status(img: np.ndarray, vision) -> Tuple[bool, bool, str]:
        """Accurately read Ninja Cabin bottom-left training status using 3x white-text mask OCR + red-dot badge.

        Verified on real screenshots:
        - e04_cabin.png (active):    returns `(True, False, '19小时28分')` (fixes raw OCR 'i司四小时28')
        - dbg_cabin_now.png (idle):  returns `(False, True, '忍者修炼')`
        """
        has_dot = vision.has_red_dot_badge(img, NinjaCabinTrainingTask.ICON_RED_DOT_ROI, threshold=0.55)

        x1, y1, x2, y2 = NinjaCabinTrainingTask.TIMER_ROI
        crop = img[y1:y2, x1:x2]
        clean_txt = ""
        if crop.size > 0:
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            # Extract bright white UI font pixels over busy cabin tatami floor & invert to black-on-white 3x
            mask = ((hsv[:, :, 2] >= 200) & (hsv[:, :, 1] <= 75)).astype(np.uint8) * 255
            inv = cv2.resize(255 - mask, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
            clean_txt = vision.read_text_concat(cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR))

        raw_txt = vision.read_text_concat(img, roi=NinjaCabinTrainingTask.TIMER_ROI)
        candidates = [re.sub(r"\s+", "", c or "") for c in (clean_txt, raw_txt) if c]
        # Prefer full 'X小时Y分' across ALL candidates first before falling back to partial 'X小时' or 'Y分'!
        for s in candidates:
            m_hm = re.search(r"(\d{1,2})[小时肘][\.·．,，时肘]{0,2}(\d{1,2})分?", s)
            if m_hm:
                h, m = int(m_hm.group(1)), int(m_hm.group(2))
                if 0 <= h <= 24 and 0 <= m <= 59:
                    # 0小时0分=已完成可领取，不是修炼中（2026-12-20审查）
                    return (h * 60 + m) > 0, has_dot, f"{h}小时{m}分"
            m_col = re.search(r"(\d{1,2}):(\d{2})", s)
            if m_col and 0 <= int(m_col.group(1)) <= 24 and 0 <= int(m_col.group(2)) <= 59:
                return (int(m_col.group(1)) * 60 + int(m_col.group(2))) > 0, has_dot, f"{int(m_col.group(1))}小时{int(m_col.group(2))}分"
        for s in candidates:
            m_h = re.search(r"(\d{1,2})小[时肘]?", s)
            if m_h and 0 <= int(m_h.group(1)) <= 24:
                return int(m_h.group(1)) > 0, has_dot, f"{int(m_h.group(1))}小时"
            m_ms = re.search(r"(\d{1,2})分(\d{1,2})秒", s)
            if m_ms and 0 <= int(m_ms.group(1)) <= 59:
                return True, has_dot, f"{int(m_ms.group(1))}分{int(m_ms.group(2))}秒"
            m_m = re.search(r"(\d{1,2})分钟?", s)
            if m_m and 0 <= int(m_m.group(1)) <= 59:
                return int(m_m.group(1)) > 0, has_dot, f"{int(m_m.group(1))}分"
            m_sec = re.search(r"(\d{1,2})秒", s)
            if m_sec and 0 <= int(m_sec.group(1)) <= 59:
                return True, has_dot, f"{int(m_sec.group(1))}秒"

        # If no red dot and raw text still contains time units/digits, stay conservative (never cancel active training!)
        combined = f"{clean_txt} {raw_txt}".strip()
        if (not has_dot) and (
            any(u in combined for u in ("小时", "分钟", "秒"))
            or bool(re.search(r"\d+\s*[:时分]", combined))
        ):
            return True, has_dot, (clean_txt or raw_txt)

        label = "可领取/可修炼" if has_dot else (raw_txt or clean_txt or "空闲")
        return False, has_dot, label

    def run(self) -> TaskResult:
        if not self.nav.goto_home_entry("cabin", wait=2.6, expected_pages={"cabin"}):
            return TaskResult(self.display_name, "error", "无法进入忍者小屋")

        img = self.nav.capture()
        is_running, has_dot, timer_txt = self.read_cabin_training_status(img, self.nav.vision)
        # Only snapshot/overwrite remembered ninja portrait when an active or finished character is shown!
        # When cabin is completely idle (not is_running and not has_dot), preserve saved_portrait!
        saved_portrait, saved_frag = self._load_trained_ninja_memory()
        cur_portrait = self.extract_icon_portrait(img) if (is_running or has_dot) else None
        if cur_portrait is not None:
            self._save_trained_ninja_memory(portrait=cur_portrait)
            target_portrait = cur_portrait
        else:
            target_portrait = saved_portrait

        if is_running:
            logger.info("[忍者小屋] 当前修炼进行中 (%s)，已记住当前修炼角色并严格保护进度不点击！", timer_txt)
            self.nav.return_home()
            return TaskResult(self.display_name, "ok", f"修炼进行中({timer_txt})，无需操作")

        # Training is finished or idle -> tap training icon at (320, 650)
        logger.info("[忍者小屋] 检测到修炼已完成或空闲 (%s, 红点=%s)，记录原角色并尝试领取碎片...", timer_txt, has_dot)
        self.nav.tap(320, 650, wait=1.3)
        pop = self.nav.capture(handle_interrupts=False)
        claimed_frag = False
        claimed_frag_name = ""

        # Double safety check: NEVER cancel active training!
        def _is_cancel_training_modal(txt: str) -> bool:
            return "取消修炼" in txt or (
                "修炼" in txt and any(k in txt for k in ("取消", "放弃", "中断", "终止", "正在"))
            )

        mid_txt = self.nav.vision.read_text_concat(pop, roi=(200, 240, 1080, 460))
        if _is_cancel_training_modal(mid_txt):
            logger.warning("[安全保护] 弹出取消修炼提示，立即点取消！")
            self.nav.tap(470, 528, wait=0.8, check_drift=False)
            self.nav.return_home()
            return TaskResult(self.display_name, "ok", "修炼进行中，已保护取消")

        # Record exact claimed fragment name from 恭喜获得 popup BEFORE dismissing!
        rew_txt = read_zones_safe(self.nav.vision, pop, ((340, 25, 940, 195), (360, 560, 920, 715)))
        if any(k in rew_txt for k in ("恭喜获得", "获得奖励", "确定")):
            claimed_frag = True
            claimed_frag_name = self.parse_claimed_fragment_name(pop, self.nav.vision)
            if claimed_frag_name:
                logger.info("[忍者小屋] 已记录本次领取的角色碎片: 「%s」", claimed_frag_name)
                self._save_trained_ninja_memory(portrait=target_portrait, fragment_name=claimed_frag_name)
        self.nav.dismiss_reward_popups(3)
        pop = self.nav.capture()

        # If back in cabin without training dispatch modal, tap (320, 650) once more to open dispatch dialog
        if not self.is_dispatch_modal_open(pop, self.nav.vision):
            running_mid, _, mid_timer = self.read_cabin_training_status(pop, self.nav.vision)
            if running_mid:
                self.nav.return_home()
                return TaskResult(self.display_name, "ok", f"修炼进行中({mid_timer})，无需操作")
            self.nav.tap(320, 650, wait=1.3)
            pop = self.nav.capture(handle_interrupts=False)
            mid_txt2 = self.nav.vision.read_text_concat(pop, roi=(200, 240, 1080, 460))
            if _is_cancel_training_modal(mid_txt2):
                logger.warning("[安全保护] 二次点击弹出取消修炼提示，立即点取消！")
                self.nav.tap(470, 528, wait=0.8, check_drift=False)
                self.nav.return_home()
                return TaskResult(self.display_name, "ok", "修炼进行中，已保护取消")

        # Explicitly match & re-select our previously trained ninja in the '选择忍者' bar (scrolls if needed!)
        if target_portrait is not None and self.is_dispatch_modal_open(pop, self.nav.vision):
            matched_slot = None
            for scroll_i in range(4):
                m = self.match_ninja_in_select_bar(pop, target_portrait, threshold=0.65)
                if m is not None:
                    matched_slot = m
                    break
                if scroll_i < 3:
                    # Slide bottom ninja list right-to-left to search further ninja slots
                    self.nav.swipe(800, 640, 220, 640, ms=650, wait=0.6, humanize=False)
                    pop = self.nav.capture(handle_interrupts=False)
            if matched_slot is not None:
                mx, my, mscore = matched_slot
                logger.info(
                    "[忍者小屋] 已精准定位原修炼角色(%s)于 (%d, %d) [相似度=%.2f]，点击选中...",
                    claimed_frag_name or saved_frag or "已记忆头像",
                    mx,
                    my,
                    mscore,
                )
                self.nav.tap(mx, my, wait=0.6, jitter=4)
                pop = self.nav.capture(handle_interrupts=False)

        # On training dispatch screen (dbg_cabin_modal.png): tap 🍙5 开始修炼
        # NOTE: NEVER match the static label '修炼完成后可获得' at y=592..614! Yellow button sits strictly in y=628..708!
        started = False
        low_rice = False
        btn = self.nav.vision.find_text(pop, ["开始修炼", "立即修炼"], roi=(980, 625, 1265, 710))
        tap_start_xy = None
        if btn and "取消" not in btn.text and "完成后" not in btn.text:
            tap_start_xy = (btn.cx, btn.cy)
        elif self.is_dispatch_modal_open(pop, self.nav.vision):
            # Exact calibrated center of the yellow '🍙5 开始修炼' button verified on dbg_cabin_modal.png
            tap_start_xy = (1118, 665)

        if tap_start_xy is not None:
            # Check only the text label region (avoiding the green rice-ball leaf on the left!) for paid/RMB safety
            safe_roi = (1035, 635, 1225, 700)
            if self.nav.vision.is_safe_non_jade_roi(pop, safe_roi, strict_no_jade=self.nav.strict_no_jade):
                logger.info("[忍者小屋] 点击「开始修炼」%s（沿用原角色）...", tap_start_xy)
                self.nav.tap(tap_start_xy[0], tap_start_xy[1], wait=1.4, jitter=6)
                # Inspect BEFORE global popup handler swallows '饭团不足' so we report the exact reason cleanly!
                check_pop = self.nav.capture(handle_interrupts=False, check_drift=False)
                check_txt = self.nav.vision.read_text_concat(check_pop, roi=(260, 210, 1020, 540))
                if any(k in check_txt for k in ("饭团不足", "购买饭团", "体力不足")):
                    logger.info("[忍者小屋] 饭团不足(需5饭团)，自动点取消跳过开启新一轮修炼（绝不花勾玉买饭团）！")
                    self.nav.tap(470, 528, wait=0.8, check_drift=False)
                    # Close the underlying 选择忍者 modal cleanly before returning home
                    self.nav.tap(640, 300, wait=0.6, check_drift=False)
                    low_rice = True
                else:
                    self.nav.dismiss_reward_popups(2)
                    started = True

        frag_label = f"「{claimed_frag_name or saved_frag}」" if (claimed_frag_name or saved_frag) else "原角色"
        if low_rice:
            self.nav.return_home()
            prefix = f"已领取{frag_label}；" if claimed_frag else ""
            return TaskResult(
                self.display_name,
                "ok",
                f"{prefix}饭团不足(需5饭团)，已安全跳过开启新一轮修炼(不花勾玉)",
            )

        # Post-verify active countdown timer in cabin with exact 3x white-mask OCR!
        after_img = self.nav.capture()
        if self.is_dispatch_modal_open(after_img, self.nav.vision):
            # Dismiss dispatch overlay so we can read the underlying cabin timer & cleanly tap back arrow
            self.nav.tap(640, 300, wait=0.7)
            after_img = self.nav.capture()
        timer_running, _, after_timer = self.read_cabin_training_status(after_img, self.nav.vision)
        self.nav.return_home()
        if started and timer_running:
            prefix = f"已领取{frag_label}并" if claimed_frag else "已"
            return TaskResult(self.display_name, "ok", f"{prefix}继续修炼{frag_label}({after_timer})")
        if timer_running:
            return TaskResult(self.display_name, "ok", f"修炼进行中({after_timer})，无需操作")
        prefix = f"已领取{frag_label}，但" if claimed_frag else ""
        return TaskResult(self.display_name, "partial", f"{prefix}未能核验新一轮修炼倒计时(当前:{after_timer or '空'})")


class BeastPatrolTask(BaseTask):
    task_id = "beast_patrol"
    display_name = "通灵兽巡逻(喂龙)"

    # Known patrol rows on top screen (verified against e10e_patrol_popup.png)
    DEFAULT_ROWS = {
        "忍村": (300, 210),
        "忍之谷": (300, 370),
        "竹叶寨": (300, 505),
    }

    def is_enabled(self) -> bool:
        return bool(self.cfg.get("daily", {}).get("beast_patrol", {}).get("enabled", True))

    def _is_patrolling_now(self, img) -> Tuple[bool, str]:
        """Check bottom-right timer ('1小时 59分 后巡逻结束') + '取消' button at (780, 625, 1270, 718)."""
        timer_txt = self.nav.vision.read_text_concat(img, roi=(780, 625, 1055, 718))
        right_btn = self.nav.vision.read_text_concat(img, roi=(1040, 625, 1270, 718))
        combined = f"{timer_txt} {right_btn}".strip()
        if any(u in combined for u in ("巡逻中", "小时", "分", "秒", "后巡", "巡逻结束")) or re.search(r"\d+\s*[:时分]", combined):
            clean = re.sub(r"\s+", "", timer_txt or combined)
            m_t = re.search(r"(\d+\s*小时\s*\d+\s*分|\d+\s*小时|\d+\s*分\s*\d+\s*秒|\d+\s*分)", clean)
            pretty = f"{m_t.group(1)}后巡逻结束" if m_t else (timer_txt or combined)
            return True, pretty
        if "取消" in right_btn and "开始巡逻" not in right_btn:
            return True, (timer_txt or "巡逻进行中")
        return False, right_btn or timer_txt

    def _is_patrol_select_page(self, img) -> bool:
        txt = read_zones_safe(self.nav.vision, img, ((60, 15, 480, 125), (540, 160, 1265, 705)))
        return any(k in txt for k in ("开始巡逻", "普通巡逻", "夜间巡逻", "额外食物", "通灵兽巡逻"))

    def run(self) -> TaskResult:
        p_cfg = self.cfg.get("daily", {}).get("beast_patrol", {})
        target_loc = str(p_cfg.get("location", "忍村"))

        if not self.nav.goto_home_entry("patrol", wait=1.8, expected_pages={"patrol"}):
            return TaskResult(self.display_name, "error", "无法进入通灵兽界面")

        details = []
        img = self.nav.capture()
        btn_roi = (780, 625, 1270, 718)

        # 1. Check if already patrolling (timer '1小时59分 后巡逻结束' + '取消' button)
        running_now, run_txt = self._is_patrolling_now(img)
        if running_now:
            details.append(f"当前巡逻中({run_txt})")
            self.nav.return_home()
            return TaskResult(self.display_name, "ok", "；".join(details), details=details)

        # 2. Tap bottom-right button (may claim finished patrol reward FIRST, then need a 2nd tap to open 巡逻 list!)
        opened_select = False
        for tap_round in range(5):
            cur = self.nav.capture()
            if self._is_patrol_select_page(cur):
                opened_select = True
                break
            running_now, run_txt = self._is_patrolling_now(cur)
            if running_now:
                details.append(f"当前巡逻中({run_txt})")
                self.nav.return_home()
                return TaskResult(self.display_name, "ok", "；".join(details), details=details)

            cur_btn = self.nav.vision.read_text_concat(cur, roi=btn_roi)
            if any(k in cur_btn for k in ("领取", "完成", "奖励")) and "已领取巡逻奖励" not in details:
                logger.info("[通灵兽] 检测到巡逻奖励可领取 (%s)，点击领取...", cur_btn)
                claim_box = self.nav.vision.find_text(cur, ["领取巡逻奖励", "领取奖励", "领取"], roi=btn_roi)
                if claim_box:
                    self.nav.tap(claim_box.cx, claim_box.cy, wait=1.5)
                else:
                    self.nav.tap(1045, 670, wait=1.5)
                self.nav.dismiss_reward_popups(3)
                details.append("已领取巡逻奖励")
                continue

            if "巡逻" in cur_btn or tap_round == 0:
                logger.info("[通灵兽] 点击「巡逻」按钮 (%s)...", cur_btn or "1045,670")
                self.nav.tap(1045, 670, wait=1.4)
                self.nav.dismiss_reward_popups(3)
                after_tap = self.nav.capture()
                if self._is_patrol_select_page(after_tap):
                    opened_select = True
                    break
                # If that tap actually claimed a hidden finished patrol reward -> loop will tap 巡逻 again!
                if "已领取巡逻奖励" not in details and self.nav.vision.screen_diff(cur, after_tap) > 2.0:
                    details.append("已领取巡逻奖励")
            else:
                break

        if not opened_select:
            self.nav.return_home()
            return TaskResult(self.display_name, "error", "未能打开通灵兽巡逻地点选择界面")

        # 3. Inside 通灵兽巡逻 selection list -> choose location (default: 忍村 = 2小时) and tap 开始巡逻
        pop = self.nav.capture()
        found_loc = False
        for scroll_try in range(3):
            box = self.nav.vision.find_text(pop, target_loc, roi=(0, 110, 420, 580))
            if box:
                self.nav.tap(max(260, box.cx + 180), box.cy, wait=0.7)
                found_loc = True
                break
            if scroll_try == 0 and target_loc in self.DEFAULT_ROWS:
                rx, ry = self.DEFAULT_ROWS[target_loc]
                self.nav.tap(rx, ry, wait=0.7)
                found_loc = True
                break
            if scroll_try < 2:
                self.nav.swipe(240, 520, 240, 200, ms=400, wait=0.8)
                pop = self.nav.capture()

        if not found_loc:
            self.nav.tap(300, 210, wait=0.6)
            target_loc = "忍村(默认2小时)"

        # Respect duration_hours (2h 普通巡逻 vs 8h 夜间巡逻) and optional extra_food (strictly non-jade!)
        pop = self.nav.capture()
        duration_hours = int(p_cfg.get("duration_hours", 2))
        if duration_hours >= 8:
            if self.nav.tap_text("夜间巡逻", roi=(420, 100, 1265, 580), wait=0.6, img=pop):
                logger.info("[通灵兽] 按配置切换为「夜间巡逻(8小时)」。")
                pop = self.nav.capture()
        else:
            if self.nav.vision.has_text(pop, ["普通巡逻"], roi=(420, 100, 1265, 580)):
                self.nav.tap_text("普通巡逻", roi=(420, 100, 1265, 580), wait=0.5, img=pop)
                pop = self.nav.capture()

        if bool(p_cfg.get("extra_food", False)):
            ef_box = self.nav.vision.find_text(pop, ["额外食物", "添加食物"], roi=(420, 350, 1265, 620))
            if ef_box and not self.nav.vision.has_paid_currency(
                pop, (max(0, ef_box.x1 - 50), max(0, ef_box.y1 - 20), min(1280, ef_box.x2 + 80), min(720, ef_box.y2 + 20))
            ):
                logger.info("[通灵兽] 按配置勾选「额外食物」。")
                self.nav.tap(ef_box.cx, ef_box.cy, wait=0.6)
                pop = self.nav.capture()

        # Tap 开始巡逻 at (1120, 650)
        if not self.nav.tap_text("开始巡逻", roi=(950, 595, 1265, 705), wait=1.6, img=pop):
            self.nav.tap(1120, 650, wait=1.6)
        self.nav.dismiss_reward_popups(2)

        # 4. Strict post-check: verify we exited selection list AND patrol timer ('1小时59分' / '取消') is running!
        after_img = self.nav.capture()
        running_after, after_txt = self._is_patrolling_now(after_img)
        self.nav.return_home()
        if running_after and not self._is_patrol_select_page(after_img):
            details.append(f"已派遣巡逻并核验: {target_loc} ({after_txt})")
            return TaskResult(self.display_name, "ok", "；".join(details), details=details)
        details.append(f"派遣巡逻未核验成功(当前状态: {after_txt}，可能食物不足)")
        return TaskResult(self.display_name, "error", "；".join(details), details=details)
