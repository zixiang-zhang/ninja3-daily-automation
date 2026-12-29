"""Village Trial (忍村试炼) resource-priority sweep-only task (dynamic scroll-invariant card detection, NEVER enters combat)."""

from __future__ import annotations

import logging
import re
from typing import List, Optional, Tuple

import cv2
import numpy as np

from nmd3.tasks.base import BaseTask, TaskResult, read_zones_safe
from nmd3.core.navigator import GameNavigator

logger = logging.getLogger("nmd3.tasks.village_trial")


class VillageTrialTask(BaseTask):
    task_id = "village_trial"
    display_name = "忍村试炼资源优先级扫荡"
    hub_key = "assembly"

    RESOURCE_TEMPLATES = {
        "忍币": "vt_ninbi",
        "随机纹石": "vt_stone",
        "锤子": "vt_hammer",
    }

    # Strictly bounded Sweep ('扫荡') button region — NEVER overlaps '出发' (x >= 1015)!
    SWEEP_OCR_ROI = (760, 595, 1005, 695)
    SWEEP_YELLOW_ROI = (795, 612, 980, 670)
    SWEEP_FALLBACK_XY = (888, 642)

    def is_enabled(self) -> bool:
        return bool(self.cfg.get("daily", {}).get("village_trial", {}).get("enabled", True))

    def required_sweep_balance(self) -> int:
        """Sweep costs five; keep another five for the higher-priority cabin
        whenever cabin training is enabled (requested 2026-12-28)."""
        return 5 + (5 if self.cfg.get("daily", {}).get("ninja_cabin_training", True) else 0)

    def _rice_shortage_note(self, observed: Optional[int]) -> str:
        required = self.required_sweep_balance()
        balance = "未核验" if observed is None else str(observed)
        suffix = "，预留5饭团给小屋" if required > 5 else ""
        return f"饭团不足({balance}<需{required}){suffix}，待恢复续扫"

    @staticmethod
    def _vote_rice(candidates: List[int]) -> Optional[int]:
        """Vote among rice readings. A truncated read (13 -> 1) is a digit
        prefix of the true value, so prefer the longer consistent value."""
        vals = [v for v in candidates if v is not None and 0 <= v <= 999]
        if not vals:
            return None
        if len(set(vals)) == 1:
            return vals[0]
        for v in sorted(vals, reverse=True):
            if any(str(o) == str(v)[:len(str(o))] and o != v for o in vals):
                return v
        vals_sorted = sorted(vals)
        return vals_sorted[len(vals_sorted) // 2]

    def _read_rice_balls(self, img: np.ndarray) -> Optional[int]:
        """Read top-right rice-ball balance with multi-ROI voting.
        2026-12-17: single narrow ROI read 13 as 1 and wrongly skipped sweep."""
        candidates: List[int] = []
        for roi in ((1145, 16, 1218, 58), (1128, 12, 1232, 62), (1110, 10, 1245, 64)):
            val = self.nav.vision.read_framed_int(img, roi)
            if val is not None:
                candidates.append(val)
        sub = img[10:64, 1110:1245]
        if sub.size:
            big = cv2.resize(sub, (0, 0), fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
            padded = cv2.copyMakeBorder(big, 32, 32, 48, 48, cv2.BORDER_CONSTANT, value=(15, 15, 15))
            txt = self.nav.vision.read_text_concat(padded)
            m = re.search(r"(\d+)", txt)
            if m:
                candidates.append(int(m.group(1)))
        result = self._vote_rice(candidates)
        if len(set(candidates)) > 1:
            logger.info("[忍村试炼] 饭团读数候选=%s，投票结果=%s", candidates, result)
        return result

    def _find_visible_cards(self, img: np.ndarray, target_res: str) -> List[Tuple[int, int, int, float]]:
        """Dynamically locate ALL visible floor cards matching target_res across the full reward-icon strip.
        Immune to scroll offset and orange selected-card glow!
        Returns list of (cx, x1, x2, score) sorted rightmost-first (highest floor first).
        """
        tpl_name = self.RESOURCE_TEMPLATES.get(target_res)
        if not tpl_name:
            return []
        tpl_full = self.nav.vision._load_template(tpl_name)
        if tpl_full is None:
            return []
        # Trim 6px outer card background margin so selected orange cards match just as cleanly as unselected cards!
        th, tw = tpl_full.shape[:2]
        if th > 20 and tw > 20:
            tpl = tpl_full[6:-6, 6:-6]
        else:
            tpl = tpl_full
        h_t, w_t = tpl.shape[:2]

        strip_y1, strip_y2 = 355, 485
        strip = img[strip_y1:strip_y2, :]
        if strip.shape[0] < h_t or strip.shape[1] < w_t:
            return []

        res = cv2.matchTemplate(strip, tpl, cv2.TM_CCOEFF_NORMED)
        # Collect candidate peaks above threshold 0.68 and apply 1D non-maximum suppression (card width ~230px)
        ys, xs = np.where(res >= 0.68)
        candidates = [(float(res[y, x]), int(x + w_t // 2)) for y, x in zip(ys, xs)]
        candidates.sort(key=lambda item: item[0], reverse=True)

        peaks: List[Tuple[int, int, int, float]] = []
        for score, cx in candidates:
            if any(abs(cx - existing[0]) < 155 for existing in peaks):
                continue
            # Skip heavily clipped edge cards whose text/buttons are off-screen
            if cx < 75 or cx > 1230:
                continue
            x1 = max(0, cx - 115)
            x2 = min(1279, cx + 115)
            peaks.append((cx, x1, x2, score))

        # Highest floor sits on the right -> sort cx descending!
        peaks.sort(key=lambda item: item[0], reverse=True)
        return peaks

    def _read_card_remaining(self, img: np.ndarray, x1: int, x2: int) -> Optional[int]:
        """Read '剩余次数:N' on a card footer. Returns None when OCR fails (never faking 0!)."""
        txt = self.nav.vision.read_text_concat(img, roi=(x1, 495, x2, 578))
        m = re.search(r"(\d+)", txt)
        if m:
            return int(m.group(1))
        if re.search(r"次数[:：]?\s*[lI|]", txt):
            return 1
        # White-outlined text extraction fallback (handles orange glowing selected cards cleanly!)
        sub = img[495:578, max(0, x1):min(img.shape[1], x2)]
        if sub.size > 0:
            big = cv2.resize(sub, (0, 0), fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            hsv = cv2.cvtColor(big, cv2.COLOR_BGR2HSV)
            wmask = ((hsv[:, :, 2] >= 210) & (hsv[:, :, 1] <= 55)).astype(np.uint8) * 255
            inv = cv2.cvtColor(255 - wmask, cv2.COLOR_GRAY2BGR)
            txt2 = self.nav.vision.read_text_concat(inv)
            m2 = re.search(r"(\d+)", txt2)
            if m2:
                return int(m2.group(1))
        return None

    def _read_selected_remaining(self, img: np.ndarray) -> Optional[int]:
        """Read only the selected floor's 剩余挑战次数 pill, above the rice cost."""
        # The bottom of the glyphs is below y=608 on the current 720p layout.
        txt = self.nav.vision.read_text_concat(img, roi=(1010, 565, 1275, 625))
        m = re.search(r"次数[:：]?([0-9]+|[lI|])", re.sub(r"\s+", "", txt or ""))
        if not m:
            return None
        return int(m[1]) if m[1].isdigit() else 1

    def _read_card_floor_name(self, img: np.ndarray, x1: int, x2: int) -> str:
        raw = self.nav.vision.read_text_concat(img, roi=(x1 + 10, 200, x2 - 10, 265))
        m = re.search(r"第?\s*(\d+)\s*关", raw)
        if m:
            return f"第{m.group(1)}关"
        return raw or f"x={x1}"

    def _find_sweep_button_xy(self, img: np.ndarray) -> Optional[Tuple[int, int]]:
        """Locate the active yellow '扫荡' button (strictly x < 1005). Returns None if not sweepable (NEVER taps '出发'!)."""
        x1, y1, x2, y2 = self.SWEEP_YELLOW_ROI
        patch = img[y1:y2, x1:x2]
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        yellow_mask = (
            (hsv[:, :, 0] >= 14)
            & (hsv[:, :, 0] <= 40)
            & (hsv[:, :, 1] >= 75)
            & (hsv[:, :, 2] >= 165)
        )
        yellow_px = int(np.count_nonzero(yellow_mask))

        box = self.nav.vision.find_text(img, ["扫荡", "扫"], roi=self.SWEEP_OCR_ROI)
        if box and box.cx < 1000 and yellow_px >= 900:
            return (min(max(box.cx, 815), 965), min(max(box.cy, 620), 664))
        # 黄色像素 fallback 必须同时 OCR 到「扫荡」才盲点固定坐标，
        # 否则布局漂移时可能点到「出发」进战斗（2026-12-20 全量审查）。
        if yellow_px >= 1800 and self.nav.vision.has_text(img, ["扫荡"], roi=self.SWEEP_OCR_ROI):
            return self.SWEEP_FALLBACK_XY
        return None

    def run(self) -> TaskResult:
        vt_cfg = self.cfg.get("daily", {}).get("village_trial", {})
        priority: List[str] = list(
            vt_cfg.get("resource_priority", ["忍币", "随机纹石", "忍币", "随机纹石", "锤子", "锤子"])
        )

        required_rice = self.required_sweep_balance()
        # Home shows the current rice-ball balance: if insufficient, avoid
        # opening the entire Assembly/Village sequence. This is temporary, not
        # a completed daily ledger entry; later recovery can retry normally.
        try:
            home=self.nav.capture(handle_interrupts=False,check_drift=False)
            if self.nav.is_home(home):
                balance=self.nav.vision.read_rice_balls(home)
                if balance is not None and balance < required_rice:
                    self.stay_in_hub = False
                    return TaskResult(self.display_name, "partial", "主界面已核验" + self._rice_shortage_note(balance), needs_rice_ball_retry=True)
        except (AttributeError,TypeError):
            pass

        if not self.nav.enter_or_reuse_hub("assembly", wait=1.5, expected_pages={"assembly", "village_trial"}):
            return TaskResult(self.display_name, "error", "无法进入集会所")

        # Dynamically OCR-locate 「忍村试炼」 across Assembly carousel (never blind-tap fixed X!)
        from nmd3.tasks.assembly import find_and_tap_assembly_card

        def _is_vt_page(frame) -> bool:
            page = self.nav.detect_page(frame)
            if page == "village_trial":
                return True
            if page == "assembly":
                return False  # carousel's card title is NOT the entered page
            vt_txt = read_zones_safe(
                self.nav.vision, frame, ((60, 10, 700, 140), (40, 200, 1245, 500), (40, 560, 1245, 712))
            )
            return "忍村试炼" in vt_txt and any(k in vt_txt for k in ("关卡列表", "战斗部署", "剩余挑战", "扫荡"))

        img = find_and_tap_assembly_card(
            self.nav,
            ["忍村试炼"],
            verify_fn=_is_vt_page,
            card_label="忍村试炼",
            swipe_left_first=True,
        )
        if img is None:
            self.nav.exit_to_hub_or_home("assembly", self.stay_in_hub)
            return TaskResult(self.display_name, "error", "未能进入忍村试炼界面（动态查找卡片未落点）")
        self.nav.set_expected_pages({"assembly", "village_trial"})

        rice = self._read_rice_balls(img)
        logger.info("[忍村试炼] 已进入试炼大厅，扫描当前饭团=%s，目标资源队列=%s...", rice if rice is not None else "?", priority)
        if rice is not None and rice < required_rice:
            logger.info("[忍村试炼] %s，安全退出。", self._rice_shortage_note(rice))
            self.nav.exit_to_hub_or_home("assembly", self.stay_in_hub)
            return TaskResult(self.display_name, "partial", self._rice_shortage_note(rice), needs_rice_ball_retry=True)

        swept_log: List[str] = []
        stop_note = ""
        skipped_unsweepable = 0
        stop_out_of_rice = False
        progress_unverified = False
        exhausted_resources = set()

        for target_res in priority:
            if stop_out_of_rice or progress_unverified:
                break
            if target_res in exhausted_resources:
                continue

            img = self.nav.capture()
            rice = self._read_rice_balls(img)
            if rice is None:
                progress_unverified = True
                stop_note = "真实饭团余额未核验，停止扫荡防止耗尽小屋预留"
                break
            if rice < required_rice:
                stop_out_of_rice = True
                stop_note = self._rice_shortage_note(rice)
                break

            # Search up to 2 pages (highest floors first, only swipe left if not found on page 0!)
            found_floor = False
            did_swipe_left = False
            for page in range(2):
                cur = self.nav.capture()
                cards = self._find_visible_cards(cur, target_res)
                for cx, x1, x2, score in cards:
                    card_rem = self._read_card_remaining(cur, x1, x2)
                    if card_rem is not None and card_rem <= 0:
                        continue

                    floor_name = self._read_card_floor_name(cur, x1, x2)
                    logger.info(
                        "[忍村试炼] 命中目标资源「%s」-> %s (cx=%d, 相似度=%.2f, 剩余次数=%s)",
                        target_res,
                        floor_name,
                        cx,
                        score,
                        card_rem if card_rem is not None else "?",
                    )
                    # Select floor card cleanly at its dynamic center cx
                    self.nav.tap(cx, 360, wait=1.0)
                    sel_img = self.nav.capture()

                    # Verify this floor actually has an active yellow '扫荡' button — NEVER tap '出发'!
                    if self._find_sweep_button_xy(sel_img) is None:
                        logger.info("[忍村试炼] %s 当前无可用「扫荡」按钮，安全跳过（绝不进入战斗）。", floor_name)
                        skipped_unsweepable += 1
                        continue

                    # Sweep ALL remaining attempts on this BOSS floor using '扫荡' ONLY!
                    sweeps_done = 0
                    stagnant_tries = 0
                    # Actual remaining attempts drive the loop; the first OCR
                    # reading is not a reliable maximum.
                    while True:
                        rice_before = self._read_rice_balls(sel_img)
                        if rice_before is None:
                            progress_unverified = True
                            stop_note = "扫荡前真实饭团余额未核验，停止扫荡防止耗尽小屋预留"
                            break
                        if rice_before < required_rice:
                            stop_out_of_rice = True
                            stop_note = self._rice_shortage_note(rice_before)
                            break

                        rem_before = self._read_selected_remaining(sel_img)
                        if rem_before is None:
                            rem_before = self._read_card_remaining(sel_img, x1, x2)
                        if rem_before is None:
                            progress_unverified = True
                            stop_note = "扫荡剩余次数未核验，暂退"
                            break
                        if rem_before <= 0:
                            break

                        sweep_xy = self._find_sweep_button_xy(sel_img)
                        if not sweep_xy:
                            break

                        logger.info(
                            "[忍村试炼] 点击「扫荡」(%d, %d) 扫荡 %s (剩余=%d, 饭团=%s)...",
                            sweep_xy[0],
                            sweep_xy[1],
                            floor_name,
                            rem_before,
                            rice_before,
                        )
                        self.nav.tap(sweep_xy[0], sweep_xy[1], wait=1.3)
                        after_tap = self.nav.adb.screencap()
                        after_txt = self.nav.vision.read_text_concat(after_tap, roi=(260, 210, 1020, 540)) or ""

                        # A green resource icon or generic purchase label is NOT a paid popup.
                        # Require actual shortage/payment text; never press a guessed cancel XY.
                        rice_shortage = any(k in after_txt for k in ("饭团不足", "体力不足", "饭团不够"))
                        if rice_shortage or GameNavigator.looks_like_payment_request_text(after_txt):
                            logger.warning("[安全保护] 忍村试炼实际资源不足或付费请求，只取消/关闭，不确认。")
                            if GameNavigator.looks_like_recharge_shop_text(after_txt):
                                self.nav.close_verified_recharge_page(after_tap,after_txt)
                            else:
                                self.nav.tap_text(["取消", "关闭", "返回"],roi=(260,420,960,640),wait=.8,img=after_tap,exact=True,check_drift=False)
                            stop_out_of_rice = rice_shortage
                            progress_unverified = not rice_shortage
                            stop_note = self._rice_shortage_note(None) if rice_shortage else "扫荡出现未授权付费提示，已停止确认(未核验)"
                            break

                        # Dismiss sweep reward dialog cleanly (strictly centered, never near '出发')
                        self.nav.dismiss_reward_popups(4)
                        sel_img = self.nav.capture()

                        # Strict post-sweep verification: confirm remaining attempts decreased!
                        rem_after = self._read_selected_remaining(sel_img)
                        if rem_after is None:
                            rem_after = self._read_card_remaining(sel_img, x1, x2)
                        rice_after = self._read_rice_balls(sel_img)

                        verified_decrement = rem_after is not None and rem_after < rem_before
                        if verified_decrement:
                            sweeps_done += 1
                            stagnant_tries = 0
                            self.note_progress("village_sweep",(floor_name,target_res,rem_after,rice_after))
                            logger.info(
                                "[忍村试炼] %s 扫荡核验成功 (剩余 %d -> %s, 饭团 %s -> %s)。",
                                floor_name,
                                rem_before,
                                rem_after,
                                rice_before,
                                rice_after,
                            )
                            if rem_after is not None and rem_after <= 0:
                                break
                            if rice_after is None:
                                progress_unverified = True
                                stop_note = "扫荡后真实饭团余额未核验，暂停续扫"
                                break
                            if rice_after < required_rice:
                                stop_out_of_rice = True
                                stop_note = self._rice_shortage_note(rice_after)
                                break
                        elif rice_before is not None and rice_after is not None and rice_after < rice_before:
                            # A debit is NOT proof of a successful sweep. Avoid another
                            # click while the actual remaining attempts are unknown.
                            progress_unverified = True
                            stop_note = "扫荡扣除饭团但剩余次数未核验减少，暂退"
                            break
                        else:
                            stagnant_tries += 1
                            logger.warning(
                                "[忍村试炼] 点击扫荡后次数未变化 (剩余=%s, 重试 %d/2)...",
                                rem_after,
                                stagnant_tries,
                            )
                            reward_title = self.nav.vision.read_text_concat(sel_img,roi=(340,25,940,195)) or ""
                            reward_body = self.nav.vision.read_text_concat(sel_img,roi=(250,195,1030,715)) or ""
                            if GameNavigator.is_pure_reward_modal(reward_title,reward_body):
                                self.nav.dismiss_reward_popups(2)
                                sel_img = self.nav.capture()
                            if stagnant_tries >= 2:
                                progress_unverified = True
                                stop_note = "扫荡连续两次未核验进展，暂退"
                                break

                    if sweeps_done > 0:
                        swept_log.append(f"{floor_name}({target_res})×{sweeps_done}")
                    found_floor = True
                    break

                if found_floor or stop_out_of_rice or progress_unverified:
                    break
                if page == 0:
                    # Only swipe left if target_res was NOT available on the highest floors (page 0)
                    self.nav.swipe(260, 360, 1080, 360, ms=450, wait=0.9)
                    did_swipe_left = True

            if not found_floor and not stop_out_of_rice and not progress_unverified:
                exhausted_resources.add(target_res)
                logger.info("[忍村试炼] 资源「%s」在当前高阶层已无剩余可扫次数，跳过后续重复项。", target_res)

            # ONLY swipe back right if we actually swiped left during this slot!
            if did_swipe_left and not stop_out_of_rice and not progress_unverified:
                self.nav.swipe(1080, 360, 260, 360, ms=400, wait=0.7)

        exited = bool(self.nav.exit_to_hub_or_home("assembly", self.stay_in_hub))
        if not exited and self.stay_in_hub:
            self.stay_in_hub = False
            exited = bool(self.nav.return_home(max_steps=8))
        if swept_log:
            summary = "已扫荡并核验: " + "、".join(swept_log) + (f" ({stop_note})" if stop_note else "")
        elif stop_note:
            summary = f"{stop_note}，安全跳过忍村试炼"
        elif skipped_unsweepable > 0:
            summary = f"无可用扫荡关卡（已安全跳过 {skipped_unsweepable} 个未解锁扫荡关卡，绝不进图）"
        else:
            summary = "今日可扫荡试炼次数已用完或无匹配关卡"
        if not exited:
            return TaskResult(
                self.display_name,
                "partial",
                f"{summary}；收尾未能退出回主界面",
                details=swept_log + ([stop_note] if stop_note else []) + ["收尾未能退出回主界面"],
                needs_rice_ball_retry=stop_out_of_rice and not progress_unverified,
            )
        # Partial rice-shortage completion is queued at the five-rice threshold;
        # never record an OK daily checkpoint for temporarily interrupted work.
        return TaskResult(self.display_name, "partial" if progress_unverified or stop_out_of_rice else "ok", summary,
                          details=swept_log + ([stop_note] if stop_note else []),
                          needs_rice_ball_retry=stop_out_of_rice and not progress_unverified)
