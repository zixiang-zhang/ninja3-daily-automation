"""Ninja Cabin training & Spirit Beast Patrol tasks."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from nmd3.core.navigator import GameNavigator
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
    NINJA_BAR_ROI = (20, 560, 960, 712)  # Bottom ninja selection bar inside '选择忍者' modal

    def _checkpoint_can_skip(self,record):
        summary=record.get("summary","")
        return (any(k in summary for k in ("修炼进行中","继续修炼")) and
                self._checkpoint_timer_still_running(record) and self._home_badge_absent((130,145,196,215)))

    def is_enabled(self) -> bool:
        return bool(self.cfg.get("daily", {}).get("ninja_cabin_training", True))

    @staticmethod
    def normalize_training_target(name: str) -> str:
        return re.sub(r"[·・\s]", "", (name or "").replace("碎片", ""))

    def locked_training_target(self) -> str:
        return str((self.cfg.get("daily",{}) or {}).get("ninja_cabin_training_target","") or "").strip()

    @classmethod
    def target_memory_verified(cls,target,portrait,fragment):
        return bool(portrait is not None and portrait.size>0 and
                    (not target or cls.normalize_training_target(target)==cls.normalize_training_target(fragment)))

    @staticmethod
    def is_dispatch_modal_open(img: np.ndarray, vision) -> bool:
        """Reliably detect the bottom '选择忍者 / 🍙5 开始修炼' dispatch bar (verified on dbg_cabin_modal.png)."""
        if vision.find_text(img, ["开始修炼", "立即修炼"], roi=(980, 625, 1265, 710)) is not None:
            return True
        # Never confuse the centered '是否消耗5饭团继续进行修炼？' confirm dialog or the idle '修炼完成' icon with dispatch bar!
        mid_txt = vision.read_text_concat(img, roi=(220, 210, 1060, 460))
        if "继续进行修炼" in mid_txt or ("消耗" in mid_txt and "饭团" in mid_txt and "修炼" in mid_txt):
            return False
        bot_txt = vision.read_text_concat(img, roi=(0, 480, 1280, 720))
        return any(k in bot_txt for k in ("选择忍者", "选樨忍者", "开始修炼", "立即修炼", "修炼完成后", "可获得"))

    @staticmethod
    def is_continue_training_rice_modal(txt: str) -> bool:
        """Detect the safe rice-ball confirm popup ('是否消耗5饭团继续进行修炼？' / '消耗5饭团...修炼')."""
        return (
            ("继续进行修炼" in txt or ("消耗" in txt and "饭团" in txt and "修炼" in txt))
            and not any(k in txt for k in ("勾玉", "龙玉", "充值", "购买", "不足", "取消修炼"))
        )

    @staticmethod
    def find_confirm_button_xy(img: np.ndarray, vision) -> Tuple[int, int]:
        """Dynamically locate the '确定' button on cabin confirmation popups (handles both banner & compact boxes)."""
        box = vision.find_text(img, ["确定", "确认"], roi=(540, 340, 1120, 660))
        if box is not None:
            return (box.cx, box.cy)
        m = vision.match_template(img, "btn_confirm_yellow", roi=(560, 360, 1080, 660), threshold=0.75)
        if m is not None:
            return (int(m[0]), int(m[1]))
        return (809, 530)

    def _confirm_rice_training_modal(self, img: np.ndarray) -> Tuple[bool, np.ndarray]:
        """If the 5-rice-ball confirmation dialog is visible, OCR-locate '确定' and tap it until dismissed."""
        cur = img
        confirmed = False
        for attempt in range(3):
            txt = self.nav.vision.read_text_concat(cur, roi=(200, 180, 1080, 560))
            if not self.is_continue_training_rice_modal(txt):
                break
            cx, cy = self.find_confirm_button_xy(cur, self.nav.vision)
            logger.info(
                "[忍者小屋] 检测到续练确认弹窗 (%s)，点击「确定」(%d, %d) [第%d次]...",
                txt[:36], cx, cy, attempt + 1,
            )
            self.nav.tap(cx, cy, wait=1.3, jitter=3, check_drift=False)
            confirmed = True
            cur = self.nav.capture(handle_interrupts=False, check_drift=False)
        return confirmed, cur

    def _memory_paths(self) -> Tuple[Path, Path]:
        base = Path(__file__).resolve().parents[2] / "logs"
        base.mkdir(parents=True, exist_ok=True)
        return base / "cabin_last_ninja.png", base / "cabin_last_ninja.json"

    def _save_trained_ninja_memory(
        self,
        portrait: Optional[np.ndarray] = None,
        fragment_name: str = "",
        clear_fragment_name: bool = False,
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
        if clear_fragment_name:
            meta.pop("fragment_name", None)
        if fragment_name:
            meta["fragment_name"] = fragment_name
        meta["updated_at"] = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")
        try:
            json_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    @staticmethod
    def portraits_match(p1: Optional[np.ndarray], p2: Optional[np.ndarray], threshold: float = 0.72) -> bool:
        """Return True if two 46x44 cabin icon portraits depict the same ninja."""
        if p1 is None or p2 is None or p1.size == 0 or p2.size == 0:
            return False
        if p1.shape != p2.shape:
            p2 = cv2.resize(p2, (p1.shape[1], p1.shape[0]), interpolation=cv2.INTER_AREA)
        res = cv2.matchTemplate(p1, p2, cv2.TM_CCOEFF_NORMED)
        return float(res[0, 0]) >= threshold

    @staticmethod
    def should_update_trained_portrait(
        img: np.ndarray,
        vision,
        is_running: bool,
        has_dot: bool,
    ) -> bool:
        """Return True ONLY when the bottom-left icon genuinely depicts the actively training or just-finished ninja.

        CRITICAL: When training is IDLE (e.g. user cancelled '是否消耗5饭团继续进行修炼？'), the icon shows
        '忍者修炼' + a red dot with Slot #1's default portrait (NOT the previously trained ninja!).
        Overwriting memory in that state would erase the remembered character!
        """
        # Never snapshot through a dimmed center popup ('是否消耗5饭团继续进行修炼？' / etc.)
        mid_txt = vision.read_text_concat(img, roi=(200, 180, 1080, 560))
        if NinjaCabinTrainingTask.is_continue_training_rice_modal(mid_txt):
            return False
        if is_running:
            return True
        if not has_dot:
            return False
        x1, y1, x2, y2 = NinjaCabinTrainingTask.TIMER_ROI
        raw_lbl = re.sub(r"\s+", "", vision.read_text_concat(img, roi=(x1, y1, x2, y2)) or "")
        clean_lbl = ""
        crop = img[y1:y2, x1:x2]
        if crop.size > 0:
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            mask = ((hsv[:, :, 2] >= 200) & (hsv[:, :, 1] <= 75)).astype(np.uint8) * 255
            inv = cv2.resize(255 - mask, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
            clean_lbl = re.sub(r"\s+", "", vision.read_text_concat(cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR)) or "")
        lbl = f"{raw_lbl} {clean_lbl}"
        # Idle default icon reads '忍者修炼' -> MUST NOT overwrite saved ninja!
        if "忍者修炼" in lbl:
            return False
        # Only snapshot on '修炼完成' / '可领取' (genuinely depicts the just-finished ninja)
        return any(k in lbl for k in ("修炼完", "完成", "领取"))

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
        scales=(1.25,1.30,1.35,1.40,1.55,1.60,1.65),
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
        for scale in scales:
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
    def selected_target_verified(frame,portrait,expected_xy,preview=None):
        # The live selected card is visibly enlarged (1.55–1.65x), while
        # unselected dark cards are ~1.30x. Verify the same clicked slot.
        matched=NinjaCabinTrainingTask.match_ninja_in_select_bar(frame,portrait,threshold=.86,scales=(1.55,1.60,1.65))
        if matched is None or abs(matched[0]-expected_xy[0])>48 or abs(matched[1]-expected_xy[1])>40:return False
        if preview is None:return True
        actual=frame[575:635,1140:1206]
        if actual.shape!=preview.shape:return False
        score=float(cv2.matchTemplate(actual,preview,cv2.TM_CCOEFF_NORMED)[0,0])
        return score>=.85

    def _locked_target_preview(self,target):
        root=self._memory_paths()[0].parent
        try:
            meta=json.loads((root/"cabin_target_fragment.json").read_text(encoding="utf-8"))
            if self.normalize_training_target(meta.get("target",""))==self.normalize_training_target(target):
                return imread_unicode(root/"cabin_target_fragment.png")
        except (OSError,ValueError,TypeError):pass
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

        # If no red dot and raw text still contains time units/digits, OR OCR failed / shows no idle/finished cue,
        # fail CLOSED as running so we NEVER tap active training and trigger the cancel-training prompt!
        combined = f"{clean_txt} {raw_txt}".strip()
        if (not has_dot) and (
            any(u in combined for u in ("小时", "分钟", "秒"))
            or bool(re.search(r"\d+\s*[:时分]", combined))
            or bool(getattr(vision, "last_ocr_failed", False))
            or (not combined)
            or (not any(idle_k in combined for idle_k in ("忍者修炼", "修炼完", "完成", "领取", "空闲")))
        ):
            return True, has_dot, (clean_txt or raw_txt or "倒计时未读出-保守保护")

        label = "可领取/可修炼" if has_dot else (raw_txt or clean_txt or "空闲")
        return False, has_dot, label

    def run(self) -> TaskResult:
        if not self.nav.goto_home_entry("cabin", wait=2.6, expected_pages={"cabin"}):
            return TaskResult(self.display_name, "error", "无法进入忍者小屋")

        img = self.nav.capture()
        is_running, has_dot, timer_txt = self.read_cabin_training_status(img, self.nav.vision)
        # ONLY snapshot/overwrite remembered ninja portrait when the bottom-left icon genuinely shows an active
        # ('XX小时YY分') or just-finished ('修炼完成') character!
        # When cabin is IDLE ('忍者修炼' + red dot, e.g. after declining '是否消耗5饭团继续进行修炼？'),
        # the icon displays Slot #1's default ninja, so we MUST preserve saved_portrait!
        saved_portrait, saved_frag = self._load_trained_ninja_memory()
        locked_target=self.locked_training_target()
        # Self-heal missing portrait PNG (e.g. first run or cleaned file) when training is actively
        # running and the saved fragment metadata already confirms the locked target!
        if (
            locked_target
            and is_running
            and (saved_portrait is None or saved_portrait.size == 0)
            and saved_frag
            and self.normalize_training_target(locked_target) == self.normalize_training_target(saved_frag)
        ):
            cur_portrait = self.extract_icon_portrait(img)
            if cur_portrait is not None and cur_portrait.size > 0:
                self._save_trained_ninja_memory(portrait=cur_portrait, fragment_name=saved_frag)
                saved_portrait = cur_portrait
                logger.info(
                    "[忍者小屋] 检测到锁定角色「%s」正在修炼(%s)且本地碎片记录一致，已自动补全记忆头像！",
                    locked_target, timer_txt,
                )
        if locked_target and not self.target_memory_verified(locked_target,saved_portrait,saved_frag):
            self.nav.return_home()
            return TaskResult(self.display_name,"partial",f"锁定角色「{locked_target}」的头像或碎片记录未核验，拒绝盲选，保留当前修炼")
        if locked_target:
            # Never replace a pinned character with the first/default slot or a different active ninja.
            target_portrait=saved_portrait
        elif self.should_update_trained_portrait(img, self.nav.vision, is_running, has_dot):
            cur_portrait = self.extract_icon_portrait(img)
            if cur_portrait is not None:
                changed_ninja = saved_portrait is not None and not self.portraits_match(cur_portrait, saved_portrait)
                if changed_ninja:
                    logger.info("[忍者小屋] 检测到当前修炼角色已变更为新角色，更新本地记忆头像。")
                    saved_frag = ""
                self._save_trained_ninja_memory(portrait=cur_portrait, clear_fragment_name=changed_ninja)
                target_portrait = cur_portrait
            else:
                target_portrait = saved_portrait
        else:
            target_portrait = saved_portrait
            if saved_portrait is not None:
                logger.info(
                    "[忍者小屋] 当前为空闲/待选状态(%s)，保留已记忆的原修炼角色(%s)准备在列表自动找回。",
                    timer_txt,
                    saved_frag or "已记忆头像",
                )

        # If we entered cabin while '是否消耗5饭团继续进行修炼？' is already open, confirm it right away!
        pre_confirmed=False
        if locked_target:
            mid=self.nav.vision.read_text_concat(img,roi=(200,180,1080,560)) or ""
            if self.is_continue_training_rice_modal(mid):
                # A pre-existing confirmation has no character identity; cancel it,
                # then select and verify the pinned target instead.
                self.nav.tap(470,528,wait=.8,check_drift=False)
                img=self.nav.capture()
        else:
            pre_confirmed, img = self._confirm_rice_training_modal(img)
        if pre_confirmed:
            self.nav.dismiss_reward_popups(2)
            img = self.nav.capture()
            is_running, has_dot, timer_txt = self.read_cabin_training_status(img, self.nav.vision)

        if is_running:
            if locked_target and not self.portraits_match(self.extract_icon_portrait(img),target_portrait):
                self.nav.return_home()
                return TaskResult(self.display_name,"partial",f"已有其他或未核验角色修炼进行中({timer_txt})；不取消，完成后再锁定「{locked_target}」")
            logger.info("[忍者小屋] 当前修炼进行中 (%s)，已记住当前修炼角色并严格保护进度不点击！", timer_txt)
            self.nav.return_home()
            return TaskResult(self.display_name, "ok", f"修炼进行中({timer_txt})，无需操作")

        # Training is finished or idle -> tap training icon at (320, 650)
        logger.info("[忍者小屋] 检测到修炼已完成或空闲 (%s, 红点=%s)，记录原角色并尝试领取碎片...", timer_txt, has_dot)
        self.nav.tap(320, 650, wait=1.3)
        pop = self.nav.capture(handle_interrupts=False)
        claimed_frag = False
        claimed_frag_name = ""
        identity_verified=not bool(locked_target)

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
                if not locked_target or self.normalize_training_target(locked_target)==self.normalize_training_target(claimed_frag_name):
                    identity_verified=True
                    self._save_trained_ninja_memory(portrait=target_portrait, fragment_name=claimed_frag_name)
        self.nav.dismiss_reward_popups(3)
        pop = self.nav.capture()
        if locked_target and claimed_frag_name and self.normalize_training_target(locked_target)!=self.normalize_training_target(claimed_frag_name):
            mid=self.nav.vision.read_text_concat(pop,roi=(200,180,1080,560)) or ""
            if self.is_continue_training_rice_modal(mid):
                self.nav.tap(470,528,wait=.8,check_drift=False)
            self.nav.return_home()
            return TaskResult(self.display_name,"partial",f"领取了其他角色碎片「{claimed_frag_name}」，未继续其修炼；锁定「{locked_target}」待下一次核验")

        # Helper: check if confirming 5-rice-ball modal popped '饭团不足 / 购买饭团' -> cancel immediately!
        def _handle_low_rice_modal(frame_img: np.ndarray) -> bool:
            c_txt = self.nav.vision.read_text_concat(frame_img, roi=(200, 180, 1080, 560))
            if any(k in c_txt for k in ("饭团不足", "购买饭团", "体力不足")):
                logger.info("[忍者小屋] 饭团不足(需5饭团)，自动点取消跳过开启新一轮修炼（绝不花勾玉买饭团）！")
                cancel_box = self.nav.vision.find_text(frame_img, ["取消"], roi=(280, 380, 650, 640))
                if cancel_box is not None:
                    self.nav.tap(cancel_box.cx, cancel_box.cy, wait=0.8, check_drift=False)
                else:
                    self.nav.tap(470, 528, wait=0.8, check_drift=False)
                self.nav.tap(640, 300, wait=0.6, check_drift=False)
                return True
            return False

        # If back in cabin without training dispatch modal, check confirm popup or tap (320, 650) once more
        started = False
        low_rice = False
        confirmed_early=False
        if locked_target and not (claimed_frag_name and self.normalize_training_target(locked_target)==self.normalize_training_target(claimed_frag_name)):
            mid=self.nav.vision.read_text_concat(pop,roi=(200,180,1080,560)) or ""
            if self.is_continue_training_rice_modal(mid):
                self.nav.tap(470,528,wait=.8,check_drift=False)
                pop=self.nav.capture()
        else:
            confirmed_early, pop = self._confirm_rice_training_modal(pop)
        if confirmed_early:
            if _handle_low_rice_modal(pop):
                low_rice = True
            else:
                started = True
        elif not self.is_dispatch_modal_open(pop, self.nav.vision):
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
            confirmed_2=False
            if locked_target and not (claimed_frag_name and self.normalize_training_target(locked_target)==self.normalize_training_target(claimed_frag_name)):
                if self.is_continue_training_rice_modal(mid_txt2):
                    self.nav.tap(470,528,wait=.8,check_drift=False)
                    self.nav.return_home()
                    return TaskResult(self.display_name,"partial",f"锁定「{locked_target}」需要重新核验选中角色，拒绝未知续练确认")
            else:
                confirmed_2, pop = self._confirm_rice_training_modal(pop)
            if confirmed_2:
                if _handle_low_rice_modal(pop):
                    low_rice = True
                else:
                    started = True

        # Explicitly match & re-select our previously trained ninja in the '选择忍者' bar (scrolls all pages until end!)
        select_mismatch = False
        if (not started) and (not low_rice) and target_portrait is not None and self.is_dispatch_modal_open(pop, self.nav.vision):
            matched_slot = None
            bx1, by1, bx2, by2 = self.NINJA_BAR_ROI
            for scroll_i in range(10):
                m = self.match_ninja_in_select_bar(pop, target_portrait, threshold=0.82 if locked_target else 0.65)
                if m is not None:
                    matched_slot = m
                    break
                if scroll_i < 9:
                    prev_bar = pop[by1:by2, bx1:bx2].copy()
                    # Slide bottom ninja list right-to-left to search further ninja slots (supports 30+ ninjas)
                    self.nav.swipe(800, 640, 220, 640, ms=650, wait=0.6, humanize=False)
                    pop = self.nav.capture(handle_interrupts=False)
                    cur_bar = pop[by1:by2, bx1:bx2]
                    if prev_bar.size > 0 and cur_bar.shape == prev_bar.shape:
                        if float(np.mean(cv2.absdiff(prev_bar, cur_bar))) < 1.5:
                            break
            if matched_slot is not None:
                mx, my, mscore = matched_slot
                logger.info(
                    "[忍者小屋] 已精准定位原修炼角色(%s)于 (%d, %d) [相似度=%.2f]，点击选中...",
                    claimed_frag_name or saved_frag or "已记忆头像",
                    mx,
                    my,
                    mscore,
                )
                self.nav.tap(mx, my, wait=0.8, jitter=4)
                pop = self.nav.capture(handle_interrupts=False)
                if locked_target:
                    verified=self.selected_target_verified(pop,target_portrait,(mx,my),self._locked_target_preview(locked_target))
                    if not verified:
                        self.nav.tap(470,528,wait=.6,check_drift=False) if self.is_continue_training_rice_modal(self.nav.vision.read_text_concat(pop,roi=(200,180,1080,560)) or "") else self.nav.tap(640,300,wait=.6,check_drift=False)
                        self.nav.return_home()
                        return TaskResult(self.display_name,"partial",f"选中「{locked_target}」的高亮头像/碎片预览未核验，拒绝开始修炼")
                    identity_verified=True
                    logger.info("[忍者小屋] 锁定角色「%s」选中后头像与本地碎片预览核验通过",locked_target)
                # Some versions pop a small confirm dialog directly after selecting a character
                confirmed_sel, pop = self._confirm_rice_training_modal(pop)
                if confirmed_sel:
                    if _handle_low_rice_modal(pop):
                        low_rice = True
                    else:
                        started = True
            else:
                # We HAVE a remembered character, but couldn't find them in the entire list -> NEVER blindly train Slot #1!
                select_mismatch = True
                logger.warning(
                    "[忍者小屋] 翻遍忍者列表未匹配到已记忆的原修炼角色(%s)，为防误练其他角色已安全中止！",
                    claimed_frag_name or saved_frag or "已记忆头像",
                )
                self.nav.tap(640, 300, wait=0.6, check_drift=False)

        if select_mismatch:
            frag_label = f"「{claimed_frag_name or saved_frag}」" if (claimed_frag_name or saved_frag) else "原角色"
            self.nav.return_home()
            prefix = f"已领取{frag_label}，但" if claimed_frag else ""
            return TaskResult(
                self.display_name,
                "partial",
                f"{prefix}未在忍者列表中找到已记忆的{frag_label}，已中止以避免误练其他忍者",
            )

        # On training dispatch screen (dbg_cabin_modal.png): tap 🍙5 开始修炼
        # NOTE: NEVER match the static label '修炼完成后可获得' at y=592..614! Yellow button sits strictly in y=628..708!
        if (not started) and (not low_rice) and identity_verified:
            btn = self.nav.vision.find_text(pop, ["开始修炼", "立即修炼"], roi=(980, 625, 1265, 710))
            tap_start_xy = None
            if btn and "取消" not in btn.text and "完成后" not in btn.text:
                tap_start_xy = (btn.cx, btn.cy)
            elif not locked_target and self.is_dispatch_modal_open(pop, self.nav.vision):
                # Exact calibrated center of the yellow '🍙5 开始修炼' button verified on dbg_cabin_modal.png
                tap_start_xy = (1118, 665)

            if tap_start_xy is not None:
                # Check only the text label region (avoiding the green rice-ball leaf on the left!) for paid/RMB safety
                safe_roi = (1035, 635, 1225, 700)
                if self.nav.vision.is_safe_non_jade_roi(pop, safe_roi, strict_no_jade=self.nav.strict_no_jade):
                    logger.info("[忍者小屋] 点击「开始修炼」%s（沿用原角色）...", tap_start_xy)
                    self.nav.tap(tap_start_xy[0], tap_start_xy[1], wait=1.4, jitter=6)
                    # Inspect BEFORE global popup handler swallows '饭团不足' or '是否消耗5饭团继续进行修炼？'!
                    check_pop = self.nav.capture(handle_interrupts=False, check_drift=False)
                    _, check_pop = self._confirm_rice_training_modal(check_pop)
                    check_txt = self.nav.vision.read_text_concat(check_pop, roi=(200, 180, 1080, 560))
                    if any(k in check_txt for k in ("饭团不足", "购买饭团", "体力不足")):
                        logger.info("[忍者小屋] 饭团不足(需5饭团)，自动点取消跳过开启新一轮修炼（绝不花勾玉买饭团）！")
                        cancel_box = self.nav.vision.find_text(check_pop, ["取消"], roi=(280, 380, 650, 640))
                        if cancel_box is not None:
                            self.nav.tap(cancel_box.cx, cancel_box.cy, wait=0.8, check_drift=False)
                        else:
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
                "partial",
                f"{prefix}饭团不足(需5饭团)，等待饭团恢复后继续原角色修炼(不花勾玉)",
                needs_rice_ball_retry=True,
            )

        # Post-verify active countdown timer in cabin (retry up to 3x in case UI animates or a late confirm box pops!)
        timer_running = False
        after_timer = ""
        for verify_i in range(3):
            after_img = self.nav.capture(handle_interrupts=False, check_drift=False)
            late_confirmed=False
            if identity_verified:
                late_confirmed, after_img = self._confirm_rice_training_modal(after_img)
            if late_confirmed:
                started = True
            if self.is_dispatch_modal_open(after_img, self.nav.vision):
                # Dismiss dispatch overlay so we can read the underlying cabin timer & cleanly tap back arrow
                self.nav.tap(640, 300, wait=0.7, check_drift=False)
                after_img = self.nav.capture(handle_interrupts=False, check_drift=False)
            timer_running, _, after_timer = self.read_cabin_training_status(after_img, self.nav.vision)
            if timer_running:
                if locked_target and not self.portraits_match(self.extract_icon_portrait(after_img),target_portrait):
                    self.nav.return_home()
                    return TaskResult(self.display_name,"partial",f"新修炼倒计时已出现，但锁定角色「{locked_target}」头像未核验，保护现场不取消")
                # Persist newly started character's portrait if we had no prior memory yet
                if target_portrait is None:
                    new_p = self.extract_icon_portrait(after_img)
                    if new_p is not None:
                        self._save_trained_ninja_memory(portrait=new_p)
                break
            if verify_i < 2:
                self.nav.sleep(0.8)

        self.nav.return_home()
        if started and timer_running:
            prefix = f"已领取{frag_label}并" if claimed_frag else "已"
            return TaskResult(self.display_name, "ok", f"{prefix}继续修炼{frag_label}({after_timer})")
        if timer_running:
            return TaskResult(self.display_name, "ok", f"修炼进行中({after_timer})，无需操作")
        prefix = f"已领取{frag_label}，但" if claimed_frag else ""
        return TaskResult(self.display_name, "partial", f"{prefix}未能核验新一轮修炼倒计时(当前:{after_timer or '空'})")


class BeastPatrolTask(BaseTask):
    @staticmethod
    def _patrol_payment_request(txt: str) -> bool:
        return GameNavigator.looks_like_payment_request_text(txt) or any(
            k in (txt or "") for k in ("兽粮不足", "食物不足", "库存不足")
        )

    task_id = "beast_patrol"
    display_name = "通灵兽巡逻(喂龙)"

    # Real patrol locations, fixed durations, rewards & unlock/time fallbacks (verified on live screenshots):
    # - 忍村: 2h · 普通兽粮x2 · 忍币(x4500) + 技能点 + 家具币
    # - 忍之谷: 4h · 普通兽粮x4 · 忍币(x7500) + 技能点 + 家具币
    # - 竹叶寨: 8h夜间(仅21:00-次日02:00开放) · 普通兽粮x8 · 忍币(x12000) + 技能点 + 家具币
    # - 雾之湖: 2h · 普通兽粮x2 · 经验点(x9000) + 技能点 + 家具币
    # - 雷王山: 4h · 普通兽粮x4 · 锤子 (需通灵兽雷龙解锁)
    # - 云之国: 经验点 (需通灵兽云狐解锁)
    LOCATION_HOURS: Dict[str, int] = {
        "忍村": 2,
        "雾之湖": 2,
        "忍之谷": 4,
        "雷王山": 4,
        "竹叶寨": 8,
        "云之国": 8,
    }
    LOCATION_FALLBACK: Dict[str, str] = {
        "竹叶寨": "忍之谷",  # 非夜间(02:00-21:00)自动改派同为忍币的忍之谷(4h)
        "雷王山": "忍之谷",  # 未解锁雷龙时回退同为4h的忍之谷
        "云之国": "雾之湖",  # 未解锁云狐时回退同为经验点的雾之湖(2h)
    }
    DURATION_DEFAULT_LOC: Dict[int, str] = {
        2: "忍村",
        4: "忍之谷",
        8: "竹叶寨",
    }
    DEFAULT_ROWS = {
        "忍村": (300, 210),
        "忍之谷": (300, 370),
        "竹叶寨": (300, 505),
    }
    # Top-right extra food inventory bar ROIs verified on p04_select_8h.png (1280x720)
    EXTRA_FOOD_INV_ROIS: Dict[str, Tuple[int, int, int, int]] = {
        "炭烧牛排": (715, 22, 800, 62),
        "肥美羊腿": (875, 22, 960, 62),
        "牛奶": (1030, 22, 1115, 62),
    }
    EXTRA_FOOD_PRIORITY = ("鱼子酱", "炭烧牛排", "肥美羊腿", "牛奶")

    def _checkpoint_can_skip(self,record):
        summary=record.get("summary","")
        return (any(k in summary for k in ("当前巡逻中","已派遣巡逻并核验")) and
                self._checkpoint_timer_still_running(record) and self._home_badge_absent((148,224,186,260)))

    def is_enabled(self) -> bool:
        return bool(self.cfg.get("daily", {}).get("beast_patrol", {}).get("enabled", True))

    @classmethod
    def resolve_target_location(cls, location: str) -> Tuple[str, int]:
        """Map a patrol location to its real in-game fixed duration.

        In NMD3 each patrol location has a fixed duration & normal-food cost (not separate toggles):
        - 忍村 / 雾之湖: 2小时 (普通兽粮x2)
        - 忍之谷 / 雷王山: 4小时 (普通兽粮x4)
        - 竹叶寨: 8小时夜间巡逻 (普通兽粮x8)
        - 云之国: 需解锁云狐 (8小时，未解锁自动回退竹叶寨)
        """
        raw = str(location or "忍村").strip()
        # Strip optional display suffix such as '竹叶寨 (8小时夜间·兽粮x8)'
        for known in cls.LOCATION_HOURS:
            if raw.startswith(known):
                return known, cls.LOCATION_HOURS[known]
        return "忍村", 2

    @staticmethod
    def parse_patrol_remaining_minutes(text: str) -> Optional[int]:
        """Parse remaining patrol duration in minutes from strings like '7小时59分后巡逻结束' or '1小时59分'."""
        clean = re.sub(r"\s+", "", text or "")
        m_hm = re.search(r"(\d{1,2})小时(\d{1,2})分", clean)
        if m_hm:
            return int(m_hm.group(1)) * 60 + int(m_hm.group(2))
        m_h = re.search(r"(\d{1,2})小时", clean)
        if m_h:
            return int(m_h.group(1)) * 60
        m_m = re.search(r"(\d{1,2})分", clean)
        if m_m:
            return int(m_m.group(1))
        return None

    def _read_extra_food_inventory(self, img: np.ndarray) -> Dict[str, Optional[int]]:
        """Read top-right extra food counts (炭烧牛排 / 肥美羊腿 / 牛奶) using 3x white-text mask OCR."""
        counts: Dict[str, Optional[int]] = {}
        for name, (x1, y1, x2, y2) in self.EXTRA_FOOD_INV_ROIS.items():
            sub = img[y1:y2, x1:x2]
            if sub.size == 0:
                counts[name] = None
                continue
            hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
            wmask = ((hsv[:, :, 2] >= 180) & (hsv[:, :, 1] <= 65)).astype(np.uint8) * 255
            inv = cv2.resize(255 - wmask, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
            pad = cv2.copyMakeBorder(inv, 24, 24, 36, 36, cv2.BORDER_CONSTANT, value=255)
            txt = self.nav.vision.read_text_concat(cv2.cvtColor(pad, cv2.COLOR_GRAY2BGR))
            m = re.search(r"(\d+)", txt or "")
            counts[name] = int(m.group(1)) if m else None
        return counts

    def _is_patrolling_now(self, img) -> Tuple[bool, str]:
        """Check bottom-right timer ('7小时59分 后巡逻结束') + '取消' button at (780, 625, 1270, 718)."""
        timer_txt = self.nav.vision.read_text_concat(img, roi=(780, 625, 1055, 718))
        right_btn = self.nav.vision.read_text_concat(img, roi=(1040, 625, 1270, 718))
        combined = f"{timer_txt} {right_btn}".strip()
        if any(u in combined for u in ("巡逻中", "小时", "分", "秒", "后巡", "巡逻结束")) or re.search(r"\d+\s*[:时分]", combined):
            clean = re.sub(r"\s+", "", timer_txt or combined)
            # Treat explicit 0小时0分 / 0分0秒 / 0分 as finished (NOT still patrolling!)
            m_hm = re.search(r"(\d+)\s*小时\s*(\d+)\s*分", clean)
            m_ms = re.search(r"(\d+)\s*分\s*(\d+)\s*秒", clean)
            m_h = re.search(r"(\d+)\s*小时", clean)
            m_m = re.search(r"(\d+)\s*分", clean)
            if m_hm and int(m_hm.group(1)) == 0 and int(m_hm.group(2)) == 0:
                return False, right_btn or timer_txt
            if m_ms and int(m_ms.group(1)) == 0 and int(m_ms.group(2)) == 0:
                return False, right_btn or timer_txt
            if (not m_hm) and (not m_ms) and m_m and not m_h and int(m_m.group(1)) == 0:
                return False, right_btn or timer_txt
            m_t = re.search(r"(\d+\s*小时\s*\d+\s*分|\d+\s*小时|\d+\s*分\s*\d+\s*秒|\d+\s*分)", clean)
            pretty = f"{m_t.group(1)}后巡逻结束" if m_t else (timer_txt or combined)
            return True, pretty
        if "取消" in right_btn and "开始巡逻" not in right_btn:
            return True, (timer_txt or "巡逻进行中")
        return False, right_btn or timer_txt

    def _is_patrol_select_page(self, img) -> bool:
        txt = read_zones_safe(self.nav.vision, img, ((60, 15, 480, 125), (540, 160, 1265, 705)))
        return any(k in txt for k in ("开始巡逻", "普通巡逻", "夜间巡逻", "额外食物", "通灵兽巡逻"))

    def _selected_row_matches_target(
        self, pop: np.ndarray, expected_loc: str, expected_hours: int
    ) -> Tuple[bool, Optional[object]]:
        """Verify the currently highlighted row (identified by '额外食物') matches the chosen location & duration."""
        ef = self.nav.vision.find_text(pop, ["额外食物", "添加食物"], roi=(1060, 105, 1275, 585))
        if ef is None:
            return False, None
        row_y1 = max(105, ef.cy - 10)
        row_y2 = min(595, ef.cy + 110)
        row_txt = self.nav.vision.read_text_concat(pop, roi=(0, row_y1, 760, row_y2))
        if expected_loc:
            if expected_loc in row_txt:
                return True, ef
            # Reject if another known location name is highlighted (e.g. 忍之谷 vs 雷王山 both 4h!)
            if any(other != expected_loc and other in row_txt for other in self.LOCATION_HOURS):
                return False, ef
        if f"{expected_hours}小时" in row_txt:
            return True, ef
        if expected_hours >= 8 and "夜间巡逻" in row_txt:
            return True, ef
        return False, ef

    def _selected_row_matches_hours(self, pop: np.ndarray, expected_hours: int) -> Tuple[bool, Optional[object]]:
        return self._selected_row_matches_target(pop, "", expected_hours)

    def _select_patrol_row(self, target_loc: str, expected_hours: int) -> Tuple[str, int, np.ndarray, str]:
        """Locate and select the requested patrol location row, falling back cleanly if locked or outside night hours."""
        pop = self.nav.capture()
        candidates_to_try: List[str] = [target_loc]
        fb1 = self.LOCATION_FALLBACK.get(target_loc) or self.DURATION_DEFAULT_LOC.get(expected_hours, "忍村")
        if fb1 not in candidates_to_try:
            candidates_to_try.append(fb1)
        if "忍村" not in candidates_to_try:
            candidates_to_try.append("忍村")

        fallback_note = ""
        for cand_loc in candidates_to_try:
            cand_hours = self.LOCATION_HOURS.get(cand_loc, 2)
            # Always reset scroll to the top of the list if '忍村' isn't visible yet (game remembers prior scroll!)
            if self.nav.vision.find_text(pop, "忍村", roi=(0, 105, 260, 260)) is None:
                self.nav.swipe(300, 180, 300, 560, ms=420, wait=0.7)
                pop = self.nav.capture()

            for scroll_try in range(3):
                box = self.nav.vision.find_text(pop, cand_loc, roi=(0, 110, 340, 585))
                tap_xy = None
                row_y = 0
                if box is not None:
                    tap_xy = (max(260, box.cx + 220), box.cy + 15)
                    row_y = box.cy
                elif (
                    scroll_try == 0
                    and cand_loc in self.DEFAULT_ROWS
                    and self.nav.vision.find_text(pop, "忍村", roi=(0, 105, 260, 260)) is not None
                ):
                    tap_xy = self.DEFAULT_ROWS[cand_loc]
                    row_y = tap_xy[1]

                if tap_xy is not None:
                    # Check if this location row is locked (e.g. 雷王山/云之国: '获得通灵兽...后解锁')
                    lock_txt = self.nav.vision.read_text_concat(
                        pop, roi=(680, max(105, row_y - 45), 1265, min(595, row_y + 65))
                    )
                    if "解锁" in lock_txt or "未解锁" in lock_txt:
                        logger.warning("[通灵兽] 地点「%s」尚未解锁(%s)，尝试回退下一候选地点...", cand_loc, lock_txt)
                        fallback_note = f"「{cand_loc}」未解锁，自动回退"
                        break

                    logger.info("[通灵兽] 选择巡逻地点「%s」(%d小时) %s...", cand_loc, cand_hours, tap_xy)
                    self.nav.tap(tap_xy[0], tap_xy[1], wait=0.8, jitter=4)
                    pop = self.nav.capture()
                    ok_sel, _ = self._selected_row_matches_target(pop, cand_loc, cand_hours)
                    if not ok_sel:
                        box2 = self.nav.vision.find_text(pop, cand_loc, roi=(0, 110, 340, 585))
                        if box2 is not None:
                            self.nav.tap(max(260, box2.cx + 220), box2.cy + 15, wait=0.8, jitter=4)
                            pop = self.nav.capture()
                            ok_sel, _ = self._selected_row_matches_target(pop, cand_loc, cand_hours)

                    # Widen bottom bar check to x=460..1272 so wide '夜间巡逻开放时间：21:00至次日2:00' / '未解锁' is never clipped!
                    wide_act = self.nav.vision.read_text_concat(pop, roi=(460, 595, 1272, 710))
                    act_txt = self.nav.vision.read_text_concat(pop, roi=(940, 595, 1272, 710))
                    if "未解锁" in wide_act or "解锁" in act_txt:
                        logger.warning("[通灵兽] 选中「%s」后按钮显示未解锁，尝试回退下一候选地点...", cand_loc)
                        fallback_note = f"「{cand_loc}」未解锁，自动回退"
                        break
                    if any(k in wide_act for k in ("开放时间", "21:00", "21：00", "次日2", "夜间巡逻开放", "未开放")):
                        logger.info(
                            "[通灵兽] 「%s」夜间巡逻当前未开放(%s)，白天自动回退下一候选地点！",
                            cand_loc,
                            wide_act,
                        )
                        fallback_note = f"「{cand_loc}」非夜间时段(21:00-2:00)，白天自动改派"
                        break
                    # If tapping a locked/closed row failed to move highlight off default 忍村 (2h), fallback cleanly!
                    if not ok_sel:
                        logger.warning("[通灵兽] 点击「%s」后选中行未切换(可能未解锁/未开放)，回退下一候选地点...", cand_loc)
                        fallback_note = f"「{cand_loc}」不可选，自动回退"
                        break
                    if "开始巡逻" not in act_txt:
                        logger.warning("[通灵兽] 选中「%s」后右下角未见「开始巡逻」(%s)，回退下一候选地点...", cand_loc, act_txt[:30])
                        fallback_note = f"「{cand_loc}」当前不可派遣，自动回退"
                        break
                    return cand_loc, cand_hours, pop, fallback_note

                if scroll_try < 2:
                    self.nav.swipe(300, 530, 300, 170, ms=420, wait=0.8)
                    pop = self.nav.capture()

        # Do NOT blindly tap (300, 210) if zero known locations matched OCR — return empty so caller aborts safely!
        logger.warning("[通灵兽] 未在巡逻列表定位到任何候选地点，放弃盲点固定坐标。")
        return "", 0, pop, fallback_note

    def _select_extra_food(self, pop: np.ndarray) -> Tuple[Optional[str], str, np.ndarray]:
        """Open the selected row's '+' extra-food popover and pick an in-stock non-jade extra food item.

        Verified on live p04/p05 screenshots:
        - '额外食物' label sits at x≈1206 on the active row; the '+' button sits ~58px directly below it.
        - Tapping '+' opens a floating card listing 牛奶(x2) / 肥美羊腿 / 炭烧牛排 (greyscale when bag count < required).
        - NEVER clicks unavailable greyscale items (avoids jade purchase prompts) and dismisses the popover before 开始巡逻.
        """
        inv = self._read_extra_food_inventory(pop)
        inv_str = "/".join(f"{k}:{inv[k] if inv[k] is not None else '?'}" for k in ("炭烧牛排", "肥美羊腿", "牛奶"))
        ef_box = self.nav.vision.find_text(pop, ["额外食物", "添加食物"], roi=(1060, 105, 1275, 585))
        if ef_box is None:
            # Selected row may have scrolled partially off-screen -> scroll back up once and re-check
            self.nav.swipe(300, 200, 300, 540, ms=400, wait=0.7)
            pop = self.nav.capture()
            ef_box = self.nav.vision.find_text(pop, ["额外食物", "添加食物"], roi=(1060, 105, 1275, 585))
        if ef_box is None:
            logger.warning("[通灵兽] 未找到当前行的「额外食物」入口，按普通兽粮派遣。")
            return None, f"未定位额外食物入口({inv_str})", pop

        plus_x = ef_box.cx
        plus_y = min(578, ef_box.cy + 58)
        slot_roi = (max(0, plus_x - 36), max(0, plus_y - 36), min(1280, plus_x + 36), min(720, plus_y + 36))
        slot_before = pop[slot_roi[1]:slot_roi[3], slot_roi[0]:slot_roi[2]].copy()

        logger.info("[通灵兽] 点击「额外食物 +」(%d, %d)，当前库存(%s)...", plus_x, plus_y, inv_str)
        self.nav.tap(plus_x, plus_y, wait=0.9, jitter=3)
        ef_pop = self.nav.capture(handle_interrupts=False)

        # Scan floating popover around '+' for food labels
        pop_roi = (max(0, ef_box.cx - 380), max(80, ef_box.cy - 140), 1278, min(705, ef_box.cy + 255))
        boxes = self.nav.vision.ocr(ef_pop, roi=pop_roi)

        found_items: Dict[str, Tuple[object, int, float]] = {}
        for b in boxes:
            clean_t = re.sub(r"\s+", "", b.text or "")
            for fname in self.EXTRA_FOOD_PRIORITY:
                if fname in clean_t:
                    m_req = re.search(r"[xX×](\d+)", clean_t)
                    req_qty = int(m_req.group(1)) if m_req else 1
                    ix1, ix2 = max(0, b.cx - 38), min(1280, b.cx + 38)
                    iy1, iy2 = max(0, b.cy - 82), max(1, b.cy - 16)
                    patch = ef_pop[iy1:iy2, ix1:ix2]
                    p95_sat = 0.0
                    if patch.size > 0:
                        phsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
                        p95_sat = float(np.percentile(phsv[:, :, 1], 95))
                    found_items[fname] = (b, req_qty, p95_sat)
                    break

        chosen: Optional[Tuple[str, object, int]] = None
        for fname in self.EXTRA_FOOD_PRIORITY:
            if fname not in found_items:
                continue
            b, req_qty, p95_sat = found_items[fname]
            bag_qty = inv.get(fname)
            if bag_qty is not None:
                if bag_qty >= req_qty and p95_sat >= 8.0:
                    chosen = (fname, b, req_qty)
                    break
            elif p95_sat >= 22.0:
                chosen = (fname, b, req_qty)
                break

        if chosen is None:
            logger.info("[通灵兽] 背包无可用额外食物 (%s)，关闭额外食物浮层并按普通兽粮派遣。", inv_str)
            # Tap empty dark space on the currently selected row to dismiss popover without changing row or tapping 开始巡逻
            self.nav.tap(640, max(140, ef_box.cy + 30), wait=0.6, jitter=4)
            return None, f"背包无可用额外食物({inv_str})，按普通兽粮派遣", self.nav.capture()

        fname, fbox, req_qty = chosen
        tap_fx, tap_fy = fbox.cx, max(100, fbox.cy - 44)
        logger.info("[通灵兽] 选择额外食物「%s」(需x%d, 点击 %d,%d)...", fname, req_qty, tap_fx, tap_fy)
        self.nav.tap(tap_fx, tap_fy, wait=0.8, jitter=4)
        after_pick = self.nav.capture(handle_interrupts=False)

        # Safety guard: NEVER spend jade if an unexpected purchase/insufficient prompt appeared
        guard_txt = self.nav.vision.read_text_concat(after_pick, roi=(220, 200, 1060, 560))
        if self._patrol_payment_request(guard_txt):
            logger.warning("[安全保护] 选择额外食物触发购买/不足弹窗 (%s)，立即取消！", guard_txt[:40])
            cancel_b = self.nav.vision.find_text(after_pick, ["取消"], roi=(280, 380, 650, 640))
            if cancel_b is None or (cancel_b.text or "").strip() != "取消":
                return None, "额外食物出现购买确认，未核验取消", after_pick
            self.nav.tap(cancel_b.cx, cancel_b.cy, wait=0.7, check_drift=False)
            return None, f"额外食物「{fname}」库存不足已尝试取消", self.nav.capture(handle_interrupts=False)

        # Verify the '+' square changed (icon placed) and ensure popover is dismissed so 开始巡逻 isn't obscured
        slot_after = after_pick[slot_roi[1]:slot_roi[3], slot_roi[0]:slot_roi[2]]
        changed = slot_before.size > 0 and slot_after.shape == slot_before.shape and (
            float(np.mean(cv2.absdiff(slot_before, slot_after))) > 5.0
        )
        # If popover still visible covering 开始巡逻, tap selected row blank area to dismiss
        still_pop = self.nav.vision.find_text(after_pick, list(self.EXTRA_FOOD_PRIORITY), roi=pop_roi)
        if still_pop is not None:
            self.nav.tap(640, max(140, ef_box.cy + 30), wait=0.5, jitter=4)
            after_pick = self.nav.capture()

        if changed:
            return fname, f"已喂额外食物:{fname}", after_pick
        return fname, f"已尝试添加额外食物:{fname}", after_pick

    def run(self) -> TaskResult:
        p_cfg = self.cfg.get("daily", {}).get("beast_patrol", {})
        raw_loc = str(p_cfg.get("location", "忍村"))
        target_loc, expected_hours = self.resolve_target_location(raw_loc)

        if not self.nav.goto_home_entry("patrol", wait=1.8, expected_pages={"patrol"}):
            return TaskResult(self.display_name, "error", "无法进入通灵兽界面")

        details: List[str] = []
        img = self.nav.capture()
        btn_roi = (780, 625, 1270, 718)

        # 1. Check if already patrolling (timer '7小时59分 后巡逻结束' + '取消' button)
        running_now, run_txt = self._is_patrolling_now(img)
        if running_now:
            details.append(f"当前巡逻中({run_txt})")
            self.nav.return_home()
            return TaskResult(self.display_name, "ok", "；".join(details), details=details)

        # 2. Tap bottom-right button (may claim finished patrol reward FIRST, then need a 2nd tap to open 巡逻 list!)
        opened_select = False
        claim_taps = 0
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
            if any(k in cur_btn for k in ("领取", "完成", "奖励")) and claim_taps < 2:
                logger.info("[通灵兽] 检测到巡逻奖励可领取 (%s)，点击领取...", cur_btn)
                claim_taps += 1
                claim_box = self.nav.vision.find_text(cur, ["领取巡逻奖励", "领取奖励", "领取"], roi=btn_roi)
                if claim_box:
                    self.nav.tap(claim_box.cx, claim_box.cy, wait=1.5)
                else:
                    self.nav.tap(1045, 670, wait=1.5)
                self.nav.dismiss_reward_popups(3)
                if "已领取巡逻奖励" not in details:
                    details.append("已领取巡逻奖励")
                continue

            if "巡逻" in cur_btn:
                pat_box = self.nav.vision.find_text(cur, ["巡逻"], roi=btn_roi)
                px, py = (pat_box.cx, pat_box.cy) if pat_box is not None else (1045, 670)
                logger.info("[通灵兽] 点击「巡逻」按钮 (%s at %d,%d)...", cur_btn, px, py)
                self.nav.tap(px, py, wait=1.4)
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

        # 3. Inside 通灵兽巡逻 selection list -> choose exact location row (auto-fallback if locked or non-night hours!)
        chosen_loc, chosen_hours, pop, fallback_note = self._select_patrol_row(target_loc, expected_hours)
        if not chosen_loc:
            self.nav.return_home()
            return TaskResult(self.display_name, "error", "未在通灵兽巡逻列表定位到可用地点(未盲点)")
        if fallback_note:
            details.append(f"{fallback_note}至「{chosen_loc}」")

        # Optional extra food feeding (strictly checks bag inventory > 0 & icon color, NEVER spends jade!)
        if bool(p_cfg.get("extra_food", False)):
            _, ef_note, pop = self._select_extra_food(pop)
            if ef_note:
                details.append(ef_note)
            if "未核验取消" in (ef_note or "") or self._patrol_payment_request(
                self.nav.vision.read_text_concat(pop, roi=(220, 200, 1060, 560))
            ):
                return TaskResult(self.display_name, "partial", "；".join(details + ["购买确认未核验关闭，停止派遣"]), details=details)

        # Require OCR 「开始巡逻」 before tapping (never blind-tap greyed-out/locked button!)
        if not self.nav.tap_text("开始巡逻", roi=(950, 595, 1265, 705), wait=1.6, img=pop):
            self.nav.return_home()
            details.append(f"选中「{chosen_loc}」后未找到「开始巡逻」按钮，放弃盲点")
            return TaskResult(self.display_name, "partial", "；".join(details), details=details)
        # Guard against insufficient-food jade purchase prompt before dismissing rewards
        chk_disp = self.nav.capture(handle_interrupts=False, check_drift=False)
        chk_disp_txt = self.nav.vision.read_text_concat(chk_disp, roi=(220, 200, 1060, 560))
        if self._patrol_payment_request(chk_disp_txt):
            logger.warning("[安全保护] 派遣巡逻触发兽粮不足/购买弹窗 (%s)，立即取消！", chk_disp_txt[:40])
            cancel_d = self.nav.vision.find_text(chk_disp, ["取消"], roi=(280, 380, 650, 640))
            if cancel_d is not None and (cancel_d.text or "").strip() == "取消":
                self.nav.tap(cancel_d.cx, cancel_d.cy, wait=0.7, check_drift=False)
                after_cancel = self.nav.capture(handle_interrupts=False, check_drift=False)
                if not self._patrol_payment_request(self.nav.vision.read_text_concat(after_cancel, roi=(220,200,1060,560))):
                    self.nav.return_home()
            details.append("兽粮不足或购买确认，未继续派遣(绝不花勾玉)")
            return TaskResult(self.display_name, "partial", "；".join(details), details=details)
        self.nav.dismiss_reward_popups(2)

        # 4. Strict post-check: verify we exited selection list AND patrol timer matches expected duration!
        after_img = self.nav.capture()
        running_after, after_txt = self._is_patrolling_now(after_img)
        self.nav.return_home()
        if running_after and not self._is_patrol_select_page(after_img):
            rem_mins = self.parse_patrol_remaining_minutes(after_txt)
            # Honest duration check: if user asked for 8h but timer is <6h (or 4h but <3h), flag partial!
            min_expect_mins = (chosen_hours - 1) * 60 - 15 if chosen_hours >= 4 else 60
            if rem_mins is not None and rem_mins < min_expect_mins:
                details.append(f"派遣时长不符预期(预期{chosen_hours}小时，实际:{after_txt})")
                return TaskResult(self.display_name, "partial", "；".join(details), details=details)
            details.append(f"已派遣巡逻并核验: {chosen_loc}({chosen_hours}小时, {after_txt})")
            return TaskResult(self.display_name, "ok", "；".join(details), details=details)
        details.append(f"派遣巡逻未核验成功(当前状态: {after_txt}，可能兽粮不足)")
        return TaskResult(self.display_name, "error", "；".join(details), details=details)
