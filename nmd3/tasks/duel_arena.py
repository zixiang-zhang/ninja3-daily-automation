"""Duel & Arena daily tasks: Settlement, Weekly Challenge, Boss Lady Quiz (Full DB + Self-Learning), optional Cat Lottery, Arena Run, 3V3 Rewards."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from nmd3.tasks.base import BaseTask, TaskResult, read_zones_safe

logger = logging.getLogger("nmd3.tasks.duel")


class ArenaDailyTask(BaseTask):
    task_id = "arena_daily"
    display_name = "竞技场一站式(结算/问答/清周常跑图)"
    hub_key = "duel"
    idempotent = False

    def required_squad_slot(self) -> int:
        sq = self.cfg.get("squad", {})
        return int(sq.get("arena_slot", 0)) if bool(sq.get("enabled", False)) else 0

    # Right-side 周常挑战 3 rows on Arena main screen (calibrated on exp_hub2_arena_inner.png)
    WEEKLY_ROW_BANDS = [(170, 260), (265, 355), (360, 450)]
    # Bottom-right 3 weekly cumulative chests in 老板娘问答: (slot_idx, halo_roi_above_bar, tap_xy)
    QUIZ_CHEST_SLOTS: List[Tuple[int, Tuple[int, int, int, int], Tuple[int, int]]] = [
        (1, (760, 550, 920, 662), (839, 642)),
        (2, (930, 550, 1095, 662), (1011, 642)),
        (3, (1110, 550, 1265, 662), (1187, 642)),
    ]

    # Exact verified 1280x720 regions for Boss Lady Quiz (老板娘问答)
    QUIZ_BUBBLE_ROI = (395, 85, 1245, 305)
    QUIZ_OPTION_BANDS: List[Tuple[int, int, int, int, Tuple[int, int]]] = [
        (600, 324, 1220, 405, (910, 366)),  # Option A
        (600, 407, 1220, 488, (910, 448)),  # Option B
        (600, 490, 1220, 572, (910, 532)),  # Option C
    ]
    # Tight inner fill rectangles for option color feedback (green ✓ = ~30,000 px, unselected beige = 0 px)
    # Widened beyond the option card so the green FRAME drawn around the
    # correct option after a wrong pick is inside the measured band.
    QUIZ_COLOR_BANDS: List[Tuple[int, int, int, int]] = [
        (600, 328, 1220, 408),
        (600, 410, 1220, 490),
        (600, 492, 1220, 572),
    ]
    QUIZ_DONE_KEYWORDS = (
        "全部答完了",
        "答完了",
        "明天再来",
        "明日再来",
        "再来哦",
        "已答完",
        "本周累计答对",
        "今日答题已",
        "今日问答已",
    )

    def __init__(self, nav, cfg):
        super().__init__(nav, cfg)
        assets_dir = Path(__file__).resolve().parents[2] / "assets"
        self._quiz_db_path = assets_dir / "quiz_db.json"
        self._quiz_learned_path = assets_dir / "quiz_learned.json"
        self._quiz_entries: List[Dict] = self._load_quiz_db()
        self._learned_entries: List[Dict] = self._load_learned_db()

    def _load_quiz_db(self) -> List[Dict]:
        if not self._quiz_db_path.exists():
            return []
        try:
            data = json.loads(self._quiz_db_path.read_text(encoding="utf-8"))
            return data.get("entries", [])
        except Exception as e:
            logger.warning("加载老板娘题库失败: %s", e)
            return []

    def _load_learned_db(self) -> List[Dict]:
        if not self._quiz_learned_path.exists():
            return []
        try:
            data = json.loads(self._quiz_learned_path.read_text(encoding="utf-8"))
            return data.get("learned", [])
        except Exception as e:
            logger.warning("加载老板娘自学习题库失败: %s", e)
            return []

    def _save_learned_db(self) -> None:
        try:
            self._quiz_learned_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "description": "老板娘问答自动学习题库 (脚本根据游戏绿色✓/红色✗反馈自动沉淀，越答越准)",
                "learned": self._learned_entries,
            }
            self._quiz_learned_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as e:
            logger.warning("保存老板娘自学习题库失败: %s", e)

    @staticmethod
    def _normalize_quiz_question(text: str) -> str:
        """Strip '第3/10问:' prefix and OCR punctuation noise for clean fuzzy matching."""
        s = re.sub(r"^第\s*\d+\s*/\s*\d+\s*[问向题題厑同]?\s*[:：]?", "", text.strip())
        s = re.sub(r"[\s，。？！、：:；;“”\"'‘’【】\[\]（）()·•\.\-—~]", "", s)
        return s.upper()

    @staticmethod
    def _normalize_quiz_option(text: str) -> str:
        """Strip leading 'A.' / 'B、' / 'c·' option letters so learned answers survive A/B/C shuffling."""
        s = re.sub(r"^[A-Da-d]\s*[\.\、\·\•\:：\s]+", "", text.strip())
        s = re.sub(r"[\s，。？！、：:；;“”\"'‘’【】\[\]（）()·•]", "", s)
        return s.upper()

    @staticmethod
    def _text_similarity(a: str, b: str) -> float:
        if not a or not b:
            return 0.0
        if a == b:
            return 1.0
        if len(a) >= 6 and len(b) >= 6 and (a in b or b in a):
            return 0.90
        return SequenceMatcher(None, a, b).ratio()

    def _find_learned_record(self, q_norm: str) -> Optional[Dict]:
        best_rec: Optional[Dict] = None
        # 0.85, not 0.72: template questions differing only in the named
        # character (雷兽·阿力专属 vs 苍牙专属) score ~0.85 against each other
        # and must never inherit each other's answer (2026-12-17 quiz).
        best_sim = 0.85
        for rec in self._learned_entries:
            rec_q = self._normalize_quiz_question(str(rec.get("q", "")))
            sim = self._text_similarity(q_norm, rec_q)
            if sim > best_sim:
                best_sim = sim
                best_rec = rec
        return best_rec

    def _match_option_index(self, target_clean: str, options: List[str]) -> Optional[int]:
        if not target_clean:
            return None
        best_idx: Optional[int] = None
        best_sim = 0.70
        for idx, opt in enumerate(options):
            opt_clean = self._normalize_quiz_option(opt)
            if not opt_clean:
                continue
            if target_clean == opt_clean or (len(target_clean) >= 2 and (target_clean in opt_clean or opt_clean in target_clean)):
                return idx
            sim = SequenceMatcher(None, target_clean, opt_clean).ratio()
            if sim > best_sim:
                best_sim = sim
                best_idx = idx
        return best_idx

    def _record_quiz_learning(
        self,
        question: str,
        correct_opt: Optional[str] = None,
        wrong_opt: Optional[str] = None,
    ) -> bool:
        """Persist a newly discovered correct answer (green ✓) or eliminated wrong answer (red ✗)."""
        q_norm = self._normalize_quiz_question(question)
        if len(q_norm) < 4:
            return False

        ans_clean = self._normalize_quiz_option(correct_opt) if correct_opt else ""
        wrong_clean = self._normalize_quiz_option(wrong_opt) if wrong_opt else ""
        if not ans_clean and not wrong_clean:
            return False

        rec = self._find_learned_record(q_norm)
        changed = False
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        if rec is None:
            rec = {
                "q": q_norm,
                "answer": ans_clean,
                "wrong": [wrong_clean] if (wrong_clean and wrong_clean != ans_clean) else [],
                "updated_at": now_str,
            }
            self._learned_entries.append(rec)
            changed = True
        else:
            if ans_clean and rec.get("answer") != ans_clean:
                rec["answer"] = ans_clean
                # Remove from wrong list if previously misrecorded
                rec["wrong"] = [w for w in rec.get("wrong", []) if w != ans_clean]
                rec["updated_at"] = now_str
                changed = True
            if wrong_clean and wrong_clean != rec.get("answer") and wrong_clean not in rec.get("wrong", []):
                rec.setdefault("wrong", []).append(wrong_clean)
                rec["updated_at"] = now_str
                changed = True

        if changed:
            self._save_learned_db()
        return changed

    @classmethod
    def _feedback_color_counts(cls, img: np.ndarray, num_opts: int = 3) -> List[Tuple[int, int]]:
        """Per-option (green_px, red_px) in the feedback bands."""
        counts: List[Tuple[int, int]] = []
        for x1, y1, x2, y2 in cls.QUIZ_COLOR_BANDS[:num_opts]:
            patch = img[y1:y2, x1:x2]
            if patch.size == 0:
                counts.append((0, 0))
                continue
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            g_px = int(np.count_nonzero(
                (hsv[:, :, 0] >= 25) & (hsv[:, :, 0] <= 90)
                & (hsv[:, :, 1] >= 50) & (hsv[:, :, 2] >= 90)
            ))
            r_px = int(np.count_nonzero(
                ((hsv[:, :, 0] <= 12) | (hsv[:, :, 0] >= 165))
                & (hsv[:, :, 1] >= 80) & (hsv[:, :, 2] >= 120)
            ))
            counts.append((g_px, r_px))
        return counts

    @classmethod
    def _detect_feedback_colors(cls, img: np.ndarray, num_opts: int = 3) -> Tuple[Optional[int], Optional[int]]:
        """Detect which option turned GREEN (correct) or RED (wrong) after tapping.

        Correct pick: the whole bar fills green (~30k px). WRONG pick: our bar
        fills red and the correct option only gains a green CHECKMARK icon (far fewer
        green px) — the old 3500px green threshold missed that icon, so
        wrong answers were only recorded as eliminations and the correct
        answer was never learned (2026-12-17 quiz log). Green threshold is
        therefore low (400px) and the argmax band must clearly beat the rest.
        """
        counts = cls._feedback_color_counts(img, num_opts)
        # Actual feedback (2026-12-17 screenshot): wrong pick fills ORANGE-RED
        # with a red X icon; the correct option stays beige and only gains a
        # green CHECKMARK icon at its left end. So green is a small icon, not
        # a frame/fill: measure green in the left icon zone of each band with
        # a low threshold, full-band green as a secondary signal.
        green_idx: Optional[int] = None
        green_best = 120
        red_idx: Optional[int] = None
        red_best = 1500
        for idx, (x1, y1, x2, y2) in enumerate(cls.QUIZ_COLOR_BANDS[:num_opts]):
            icon = img[y1:y2, x1:x1 + 200]
            if icon.size:
                hsv = cv2.cvtColor(icon, cv2.COLOR_BGR2HSV)
                g_icon = int(np.count_nonzero(
                    (hsv[:, :, 0] >= 25) & (hsv[:, :, 0] <= 90)
                    & (hsv[:, :, 1] >= 60) & (hsv[:, :, 2] >= 80)
                ))
            else:
                g_icon = 0
            g_px, r_px = counts[idx]
            g_score = max(g_icon, g_px // 4)
            if g_score > green_best:
                green_best = g_score
                green_idx = idx
            if r_px > red_best:
                red_best = r_px
                red_idx = idx
        # A band cannot be both: filled red bar may contain green-ish noise.
        if green_idx is not None and green_idx == red_idx:
            green_idx = None
        return green_idx, red_idx

    def is_enabled(self) -> bool:
        a = self.cfg.get("duel", {}).get("arena", {})
        if not bool(a.get("enabled", True)):
            return False
        return bool(
            a.get("claim_daily_rank_reward", True)
            or a.get("claim_weekly_challenge", True)
            or a.get("boss_lady_quiz", True)
            or a.get("cat_lottery_enabled", False)
            or a.get("cat_lottery_claim_chests", False)
            or a.get("first_group_entry", True)
            or a.get("run_until_weekly_done", True)
            or a.get("run_arena_enabled", False)
        )

    @staticmethod
    def is_pre_group_splash(img: np.ndarray, vision) -> bool:
        """True when Arena is on the weekly-reset pre-group splash screen (Figure 1: no leaderboard/weekly panel yet;
        must run 1 match to join a 50-player group before Figure 2 leaderboard/weekly challenges unlock!).
        """
        full_txt = vision.read_text_concat(img, roi=(60, 40, 1265, 710)) or ""
        if any(k in full_txt for k in ("组别榜", "好友榜", "周常挑战", "当前排名奖励", "距离奖杯结算")):
            return False
        if any(k in full_txt for k in ("忍王之旅", "参加小组赛", "小组赛", "赢取荣誉和奖励", "未进组", "尚未进组")):
            return True
        return False

    @classmethod
    def check_weekly_group_state(cls, img: np.ndarray, vision) -> str:
        """Classify weekly group status on an Arena screen: 'in_group' | 'not_in_group' | 'unknown'.

        Verified against BOTH real Arena states (2026-12-25 user screenshots):
        - Figure 1 (not_in_group): weekly-reset splash ('忍王之旅'/'参加小组赛'/'未进组', no 组别榜/周常挑战).
        - Figure 2 (in_group): full Arena lobby with '组别榜'/'好友榜', '周常挑战', '当前排名奖励', '距离奖杯结算'.
        - Transition/unloaded frames return 'unknown' so we NEVER falsely run 首次进组 on a loading screen!
        """
        if cls.is_pre_group_splash(img, vision):
            return "not_in_group"
        roi = (105, 170, 685, 640)
        txt = vision.read_text_concat(img, roi=roi) or ""
        if any(k in txt for k in ("当前排名奖励", "排名奖励")):
            return "in_group"
        if any(k in txt for k in ("未进组", "尚未进组", "暂无排名", "加入分组", "参与竞技场")):
            return "not_in_group"
        sub = img[roi[1]:roi[3], roi[0]:roi[2]]
        if sub.size > 0:
            hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
            orange_px = int(
                np.count_nonzero(
                    (hsv[:, :, 0] >= 10)
                    & (hsv[:, :, 0] <= 26)
                    & (hsv[:, :, 1] >= 150)
                    & (hsv[:, :, 2] >= 180)
                )
            )
            if orange_px >= 6000:
                return "in_group"
        # Full Figure-2 lobby chrome (组别榜 / 好友榜 / 周常挑战 / 距离奖杯结算) ONLY unlocks after entering group!
        lobby_txt = vision.read_text_concat(img, roi=(0, 80, 1265, 715)) or ""
        if any(k in lobby_txt for k in ("组别榜", "好友榜", "周常挑战", "距离奖杯结算", "当前排名奖励")):
            return "in_group"
        return "unknown"

    @classmethod
    def is_already_in_weekly_group(cls, img: np.ndarray, vision) -> bool:
        """True if the account is already in this week's Arena leaderboard group (Figure 2)."""
        return cls.check_weekly_group_state(img, vision) == "in_group"

    def _pick_quiz_answer_ex(self, question: str, options: List[str]) -> Tuple[int, str]:
        """3-Tier Answer Engine:
        Tier 1: Self-learned verified answer (quiz_learned.json)
        Tier 2: Built-in official DB (quiz_db.json: exact_q fuzzy + keyword rules)
        Tier 3: Wrong-answer elimination filter (skip previously red ✗ options)
        Returns (best_option_index, match_source_tag).
        """
        q_norm = self._normalize_quiz_question(question)
        q_clean = question.replace(" ", "").upper()

        # Tier 1: Self-learned verified answer
        learned_rec = self._find_learned_record(q_norm)
        if learned_rec and learned_rec.get("answer"):
            l_idx = self._match_option_index(str(learned_rec["answer"]), options)
            if l_idx is not None:
                return l_idx, "自学习命中"

        # Tier 2: Built-in official quiz_db.json (exact_q fuzzy + keyword rules)
        best_idx = 0
        best_score = 0.0

        for entry in self._quiz_entries:
            a_kws = [self._normalize_quiz_option(k) for k in entry.get("a", []) if k]
            if not a_kws:
                continue

            # Check exact_q fuzzy similarity first
            exact_q = self._normalize_quiz_question(str(entry.get("exact_q", "")))
            exact_sim = self._text_similarity(q_norm, exact_q) if exact_q else 0.0

            # Check keyword rules
            q_kws = [k.upper() for k in entry.get("q", []) if k]
            kw_score = 0.0
            if q_kws and q_kws[0] in q_clean:
                q_hits = sum(1 for kw in q_kws if kw in q_clean)
                # ALL keywords must hit: partial hits let '宝物+苍牙专属' answer
                # a 雷兽·阿力 question and '最多装备几个宝物' answer an SSR咒印
                # question (2026-12-17: 2 wrong answers tagged 题库命中).
                if q_hits == len(q_kws):
                    kw_score = 40.0 + 30.0 + q_hits * 10.0

            # exact_q similarity alone needs >=0.88 for the same reason:
            # same-template questions about different characters sit ~0.80-0.87.
            if exact_sim < 0.88 and kw_score <= 0.0:
                continue

            q_base = (exact_sim * 120.0 if exact_sim >= 0.88 else 0.0) + kw_score

            for idx, opt in enumerate(options):
                opt_clean = self._normalize_quiz_option(opt)
                a_hits = sum(1 for ak in a_kws if ak and (ak in opt_clean or opt_clean in ak))
                if a_hits > 0:
                    score = q_base + a_hits * 12.0
                    if score > best_score:
                        best_score = score
                        best_idx = idx

        if best_score > 0.0:
            return best_idx, "题库命中"

        # Tier 3: Smart wrong-answer elimination (avoid any option that previously turned RED ✗)
        if learned_rec and learned_rec.get("wrong"):
            wrong_list = [str(w) for w in learned_rec.get("wrong", [])]
            for idx, opt in enumerate(options):
                if not opt.strip():
                    continue
                opt_clean = self._normalize_quiz_option(opt)
                is_known_wrong = any(
                    w == opt_clean or (len(w) >= 2 and (w in opt_clean or opt_clean in w))
                    for w in wrong_list
                )
                if not is_known_wrong:
                    return idx, "错题排除"

        first_non_empty = next((i for i, o in enumerate(options) if o.strip()), 0)
        return first_non_empty, "新题探索"

    def _pick_quiz_answer(self, question: str, options: List[str]) -> int:
        """Backward-compatible wrapper returning the best option index (0-based)."""
        idx, _ = self._pick_quiz_answer_ex(question, options)
        return idx

    def _read_quiz_bubble(self, img) -> str:
        """Read Boss Lady question bubble with orange-to-black ink enhancement + 2x upscale (fixes '3/10' OCR)."""
        x1, y1, x2, y2 = self.QUIZ_BUBBLE_ROI
        sub = img[y1:y2, x1:x2].copy()
        # Orange text like '3/10' has high R and low B -> darken to crisp black ink on white bubble
        orange_mask = (sub[:, :, 2] > 140) & (sub[:, :, 0] < 120)
        sub[orange_mask] = (30, 30, 30)
        big = cv2.resize(sub, (0, 0), fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        return self.nav.vision.read_text_concat(big)

    def _parse_question_number(self, bubble_txt: str) -> Optional[Tuple[int, int]]:
        """Parse '第2/10问' (or OCR '第2/10向') -> (2, 10)."""
        m = re.search(r"第\s*(\d+)\s*/\s*(\d+)", bubble_txt)
        if m:
            return int(m.group(1)), int(m.group(2))
        return None

    def _read_option_bands(self, img) -> List[Tuple[str, Tuple[int, int]]]:
        """Read the 3 clean horizontal option slots (A / B / C) from the white options card."""
        # Keep ALL bands (empty string when OCR reads nothing) so option
        # indices stay aligned with the fixed green/red feedback bands;
        # dropping an empty band shifts every later index by one and the
        # self-learning DB records feedback against the wrong option.
        opts: List[Tuple[str, Tuple[int, int]]] = []
        for x1, y1, x2, y2, tap_xy in self.QUIZ_OPTION_BANDS:
            txt = self.nav.vision.read_text_concat(img, roi=(x1, y1, x2, y2)).strip()
            opts.append((txt, tap_xy))
        return opts

    @classmethod
    def find_glowing_quiz_chests(cls, img: np.ndarray) -> List[Tuple[int, int, int]]:
        """Detect which of the 3 weekly cumulative quiz chests are glowing golden-white (ready to claim).
        Measured on real 1280x720 screenshot: glowing chest halo_px=6237 / bright_gold=4605 vs open=6/8 & locked=131/157.
        Returns [(slot_idx, tap_x, tap_y), ...].
        """
        ready: List[Tuple[int, int, int]] = []
        if img is None or img.size == 0:
            return ready
        for slot_idx, (x1, y1, x2, y2), (tx, ty) in cls.QUIZ_CHEST_SLOTS:
            patch = img[y1:y2, x1:x2]
            if patch.size == 0:
                continue
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            halo_px = int(
                np.count_nonzero(
                    (hsv[:, :, 2] >= 230)
                    & ((hsv[:, :, 1] <= 120) | ((hsv[:, :, 0] >= 12) & (hsv[:, :, 0] <= 38)))
                )
            )
            top_hsv = hsv[: min(80, hsv.shape[0]), :]
            bright_gold_px = int(
                np.count_nonzero(
                    (top_hsv[:, :, 2] >= 220) & (top_hsv[:, :, 0] >= 10) & (top_hsv[:, :, 0] <= 40)
                )
            )
            if halo_px >= 1200 and bright_gold_px >= 600:
                ready.append((slot_idx, tx, ty))
        return ready

    @classmethod
    def find_daily_rank_reward_bar(cls, img: np.ndarray, vision) -> Optional[Tuple[int, int]]:
        """Locate the claimable bright orange-gold '当前排名奖励 [宝箱] 现在点击领取!' bar anywhere in the Arena leaderboard.
        Uses HSV orange-bar detection first (immune to WinRT OCR garbling white-on-orange '现在点击领取!' -> '以生点击葫脚',
        and works at ANY leaderboard rank row y=190..640!), with full-board OCR fallback.
        """
        if img is not None and img.size > 0:
            board = img[190:640, 145:875]
            if board.size > 0:
                hsv = cv2.cvtColor(board, cv2.COLOR_BGR2HSV)
                orange = (
                    (hsv[:, :, 0] >= 12)
                    & (hsv[:, :, 0] <= 28)
                    & (hsv[:, :, 1] >= 150)
                    & (hsv[:, :, 2] >= 180)
                )
                row_frac = orange.mean(axis=1)
                # Find contiguous orange horizontal bands (>= 22px tall, >= 45% wide)
                best_run: Optional[Tuple[int, int]] = None
                run_start: Optional[int] = None
                for ry, frac in enumerate(row_frac):
                    if frac >= 0.45:
                        if run_start is None:
                            run_start = ry
                    else:
                        if run_start is not None:
                            if (ry - run_start) >= 22 and (best_run is None or (ry - run_start) > (best_run[1] - best_run[0])):
                                best_run = (run_start, ry - 1)
                            run_start = None
                if run_start is not None:
                    ry = len(row_frac)
                    if (ry - run_start) >= 22 and (best_run is None or (ry - run_start) > (best_run[1] - best_run[0])):
                        best_run = (run_start, ry - 1)

                if best_run is not None:
                    y1 = 190 + best_run[0]
                    y2 = 190 + best_run[1]
                    # Reject pre-21:00 countdown bar via its blue clock icon (x=630..760) AND countdown OCR ('10小时08分' / '45分' / '30秒')!
                    clock_patch = img[y1:y2, 620:770]
                    has_blue_clock = False
                    if clock_patch.size > 0:
                        chsv = cv2.cvtColor(clock_patch, cv2.COLOR_BGR2HSV)
                        blue_px = int(
                            np.count_nonzero(
                                (chsv[:, :, 0] >= 95)
                                & (chsv[:, :, 0] <= 130)
                                & (chsv[:, :, 1] >= 110)
                                & (chsv[:, :, 2] >= 130)
                            )
                        )
                        has_blue_clock = blue_px >= 260
                    band_txt = vision.read_text_concat(
                        img, roi=(145, max(180, y1 - 4), 875, min(650, y2 + 4))
                    )
                    is_countdown = bool(re.search(r"\d+\s*(?:小时|分钟|分|秒)", band_txt)) or any(
                        bad in band_txt for bad in ("小时", "分钟", "已领取", "己领取")
                    )
                    if not has_blue_clock and not is_countdown:
                        if any(ok in band_txt for ok in ("排名奖励", "当前排名", "领取", "点击", "结算")) or not band_txt.strip():
                            return (510, (y1 + y2) // 2)

        # Fallback: full-leaderboard OCR search (excluding claimed / countdown text)
        boxes = vision.find_all_text(img, ["现在点击领取", "点击领取", "领取", "结算"], roi=(145, 190, 880, 645))
        for b in boxes:
            if not re.search(r"\d+\s*(?:小时|分钟|分|秒)", b.text) and not any(
                bad in b.text for bad in ("已领取", "己领取", "距离", "小时", "分钟")
            ):
                return (b.cx, b.cy)
        return None

    def _is_quiz_done_screen(self, img, bubble_txt: str) -> bool:
        if any(k in bubble_txt for k in self.QUIZ_DONE_KEYWORDS):
            return True
        bot_txt = self.nav.vision.read_text_concat(img, roi=(380, 560, 1260, 715))
        if any(k in bot_txt for k in ("本周累计答对", "累计答对", "每周一")):
            if self._parse_question_number(bubble_txt) is None and not any(t for t, _ in self._read_option_bands(img)):
                return True
        return False

    def _do_boss_lady_quiz(self) -> Tuple[str, bool]:
        """Complete ALL daily Boss Lady Quiz questions (typically 10/10), auto-learn from green/red feedback,
        verify completion, and claim weekly chests. Returns (summary_msg, verified_complete).
        """
        # Tap 老板娘问答 top-right at (1090, 58) and STRICTLY verify we left Arena lobby into quiz!
        def _is_in_quiz(frame) -> bool:
            if self.nav.detect_page(frame) == "arena_quiz":
                return True
            txt = self.nav.vision.read_text_concat(frame, roi=(40, 0, 1260, 700)) or ""
            if any(k in txt for k in ("周常挑战", "经典模式", "组别榜")):
                return False
            if self._parse_question_number(txt) is not None:
                return True
            return any(
                k in txt
                for k in ("准备好了", "累计答对", "全部答完了", "开始答题", "进入问答", "明天再来", "问题已经")
            )

        # OCR-locate 老板娘问答 top-right (falling back to calibrated (1090, 58) only if Arena lobby verified)
        pre_q = self.nav.capture()
        q_btn = self.nav.vision.find_text(pre_q, ["老板娘问答", "问答"], roi=(920, 0, 1275, 130))
        q_xy = (q_btn.cx, q_btn.cy) if q_btn is not None else (1090, 58)
        self.nav.tap(q_xy[0], q_xy[1], wait=1.6)
        img = self.nav.capture()
        if not _is_in_quiz(img):
            self.nav.tap(q_xy[0], q_xy[1], wait=1.6)
            img = self.nav.capture()
        if not _is_in_quiz(img):
            return "未能进入老板娘问答页面(未核验)", False

        answered = 0
        learned_new = 0
        total_expected: Optional[int] = None
        last_q_num: Optional[int] = None
        verified_done = False
        empty_polls = 0

        # Up to 30 iterations: handles intro ("准备好了"), all 10 questions, reward claim, and transitions
        for iter_idx in range(30):
            if iter_idx > 0:
                img = self.nav.capture()
            bubble_txt = self._read_quiz_bubble(img)

            # 1. Check explicit completion screen FIRST
            if self._is_quiz_done_screen(img, bubble_txt):
                verified_done = True
                logger.info("[老板娘问答] 已核验今日问答全部答完 (%s)。", bubble_txt[:40])
                break

            # 2. Handle intro prompt ("准备好了吗？" / "准备好了" / "开始答题") — NEVER count as an answered question!
            intro_box = self.nav.vision.find_text(img, ["准备好了", "开始答题", "进入问答"], roi=(550, 310, 1250, 620))
            if intro_box and self._parse_question_number(bubble_txt) is None:
                logger.info("[老板娘问答] 点击开始按钮「%s」进入答题...", intro_box.text)
                self.nav.tap(intro_box.cx, intro_box.cy, wait=1.6)
                empty_polls = 0
                continue

            # 3. Read current question number and A/B/C options
            q_info = self._parse_question_number(bubble_txt)
            q_num = q_info[0] if q_info else None
            if q_info:
                total_expected = q_info[1]

            # If still displaying the green/red feedback of the question we JUST answered, wait for transition!
            if q_num is not None and last_q_num is not None and q_num == last_q_num:
                empty_polls += 1
                if empty_polls <= 6:
                    self.nav.sleep(0.7)
                    continue

            opts = self._read_option_bands(img)
            if not any(t for t, _ in opts):
                self.nav.dismiss_reward_popups(2)
                empty_polls += 1
                if empty_polls >= 5:
                    chk = self.nav.capture()
                    chk_bubble = self._read_quiz_bubble(chk)
                    if self._is_quiz_done_screen(chk, chk_bubble):
                        verified_done = True
                    break
                self.nav.sleep(0.8)
                continue

            # Guard against non-question single button like "准备好了" / "继续" / "领取奖励"
            non_empty_opts = [(t, xy) for t, xy in opts if t]
            if len(non_empty_opts) == 1 and any(k in non_empty_opts[0][0] for k in ("准备好了", "开始", "继续", "下一题", "确定", "领取奖励", "领奖")):
                logger.info("[老板娘问答] 点击流程/领奖按钮「%s」...", non_empty_opts[0][0])
                self.nav.tap(non_empty_opts[0][1][0], non_empty_opts[0][1][1], wait=1.5)
                self.nav.dismiss_reward_popups(3)
                empty_polls = 0
                continue

            empty_polls = 0
            opt_texts = [t for t, _ in opts]
            chosen_idx, tag = self._pick_quiz_answer_ex(bubble_txt, opt_texts)
            chosen_txt, chosen_xy = opts[chosen_idx]
            logger.info(
                "[老板娘问答] %s (%s) -> 选择「%s」(%d, %d)",
                bubble_txt[:55],
                tag,
                chosen_txt,
                chosen_xy[0],
                chosen_xy[1],
            )
            # Tap chosen option, then wait 0.75s right into the green ✓ / red ✗ feedback window to auto-learn!
            self.nav.tap(chosen_xy[0], chosen_xy[1], wait=0.75)
            answered += 1
            if q_num is not None:
                last_q_num = q_num

            # SELF-LEARNING FEEDBACK CAPTURE: inspect which option turned GREEN ✓ or RED ✗.
            # Poll a few frames: the green frame around the correct option can
            # appear a beat after our red bar. Merge green/red across frames so
            # a wrong pick still records the CORRECT answer, not just elimination.
            try:
                g_idx = r_idx = None
                fb_counts = None
                for _fb in range(3):
                    fb_img = self.nav.adb.screencap()
                    fb_counts = self._feedback_color_counts(fb_img, num_opts=len(opts))
                    _g, _r = self._detect_feedback_colors(fb_img, num_opts=len(opts))
                    if _g is not None:
                        g_idx = _g
                    if _r is not None:
                        r_idx = _r
                    if g_idx is not None:
                        break
                    self.nav.sleep(0.45)
                if r_idx is not None and g_idx is None:
                    logger.info("[老板娘自学习] 答错但未检出绿色对勾，各选项绿/红像素=%s", fb_counts)
                correct_txt = opt_texts[g_idx] if (g_idx is not None and g_idx < len(opt_texts)) else None
                wrong_txt = opt_texts[r_idx] if (r_idx is not None and r_idx < len(opt_texts)) else None
                # Inference: with 3 options, if this wrong pick plus previously
                # learned wrong options eliminate 2, the remaining one IS correct.
                if correct_txt is None and wrong_txt:
                    rec = self._find_learned_record(self._normalize_quiz_question(bubble_txt))
                    known_wrong = {self._normalize_quiz_option(w) for w in (rec or {}).get("wrong", [])}
                    known_wrong.add(self._normalize_quiz_option(wrong_txt))
                    remaining = [t for t in opt_texts
                                 if t and self._normalize_quiz_option(t) not in known_wrong]
                    if len(remaining) == 1:
                        correct_txt = remaining[0]
                        logger.info("[老板娘自学习] 排除法推理正确答案: 「%s」", self._normalize_quiz_option(correct_txt))
                if correct_txt or wrong_txt:
                    if self._record_quiz_learning(bubble_txt, correct_opt=correct_txt, wrong_opt=wrong_txt):
                        learned_new += 1
                        if correct_txt:
                            logger.info(
                                "[老板娘自学习] 沉淀正确答案: 「%s」 -> 「%s」",
                                self._normalize_quiz_question(bubble_txt)[:30],
                                self._normalize_quiz_option(correct_txt),
                            )
                        elif wrong_txt:
                            logger.info(
                                "[老板娘自学习] 记录错项避坑: 「%s」 排除「%s」",
                                self._normalize_quiz_question(bubble_txt)[:30],
                                self._normalize_quiz_option(wrong_txt),
                            )
            except Exception as e:
                logger.debug("自学习反馈识别跳过: %s", e)

            # Wait up to 3.6s for the game to finish the ✓/✗ feedback animation and advance to next question or done
            for _w in range(6):
                self.nav.sleep(0.6)
                nxt = self.nav.capture()
                nxt_bubble = self._read_quiz_bubble(nxt)
                if self._is_quiz_done_screen(nxt, nxt_bubble):
                    verified_done = True
                    break
                nxt_info = self._parse_question_number(nxt_bubble)
                if nxt_info and q_num is not None and nxt_info[0] != q_num:
                    break
                if self.nav.vision.has_text(nxt, ["恭喜获得", "获得奖励"], roi=(380, 30, 900, 200)):
                    self.nav.dismiss_reward_popups(2)
                    break

            if verified_done:
                break

        # Claim glowing weekly cumulative chests along the bottom (works whether answered > 0 OR answered == 0!).
        # NEVER blindly tap already-opened or locked chests — their preview tooltip swallows the next chest's tap!
        chests_claimed = 0
        chest_img = self.nav.capture(check_drift=False)
        failed_slots: set[int] = set()
        for _ in range(6):
            glowing = [c for c in self.find_glowing_quiz_chests(chest_img) if c[0] not in failed_slots]
            if not glowing:
                break
            slot_idx, cx, cy = glowing[0]
            claimed_this = False
            for _try in range(2):
                logger.info("[老板娘问答] 检测到本周累计答题宝箱 #%d 发光可领 (%d, %d)，点击领取...", slot_idx, cx, cy)
                self.nav.tap(cx, cy, wait=1.0, check_drift=False)
                pop = self.nav.capture(check_drift=False)
                claim_btn = self.nav.vision.find_text(pop, ["领取奖励", "领取"], roi=(320, 360, 960, 680))
                if claim_btn and not any(bad in claim_btn.text for bad in ("已领取", "己领取")):
                    self.nav.tap(claim_btn.cx, claim_btn.cy, wait=0.9, check_drift=False)
                self.nav.dismiss_reward_popups(3)
                chest_img = self.nav.capture(check_drift=False)
                if not any(c[0] == slot_idx for c in self.find_glowing_quiz_chests(chest_img)):
                    claimed_this = True
                    chests_claimed += 1
                    logger.info("[老板娘问答] ✓ 本周累计答题宝箱 #%d 领取并核验成功！", slot_idx)
                    break
                # Dismiss any stray tooltip cleanly on upper-dark background, then recheck before retrying
                self.nav.tap(500, 110, wait=0.6, check_drift=False)
                chest_img = self.nav.capture(check_drift=False)
                if not any(c[0] == slot_idx for c in self.find_glowing_quiz_chests(chest_img)):
                    claimed_this = True
                    chests_claimed += 1
                    logger.info("[老板娘问答] ✓ 本周累计答题宝箱 #%d 领取并核验成功！", slot_idx)
                    break
            if not claimed_this:
                logger.warning("[老板娘问答] 宝箱 #%d 点击2次后仍发光，跳过避免死循环。", slot_idx)
                failed_slots.add(slot_idx)

        # Back to Arena main screen and STRICTLY verify we exited 老板娘问答 (1st tap may close chest tooltip!)
        # NB: Do NOT match "老板娘问答" here — that's the quiz screen's own title header!
        exited_to_arena = False
        for _ in range(4):
            self.nav.tap(60, 52, wait=1.1, check_drift=False)
            cur_back = self.nav.capture(check_drift=False)
            if self.nav.detect_page(cur_back) == "arena" or self.nav.vision.has_text(
                cur_back, ["周常挑战", "经典模式", "组别榜"], roi=(0, 50, 1280, 718)
            ):
                exited_to_arena = True
                break
        if not exited_to_arena:
            self.nav.wait_stable(timeout=2.0, interval=0.30)

        learn_note = f"，自学习沉淀{learned_new}题" if learned_new > 0 else ""
        chest_note = f"，领累计宝箱x{chests_claimed}" if chests_claimed > 0 else ""
        if verified_done:
            if answered > 0:
                tot = f"/{total_expected}" if total_expected else ""
                return f"问答已全部答完并核验(本次答{answered}{tot}题{learn_note}{chest_note})", True
            return f"今日问答已核验全部答完{chest_note}", True
        return f"问答未核验全部答完(本次仅答{answered}题{learn_note}{chest_note})", False

    def _do_cat_lottery(self, claim_chests: bool) -> str:
        """竞技场商店猫猫抽奖: 200币抽1次 (verified layout 2026-12-17:
        blue 200抽1次 button ~(1026,322), coin balance bottom-right,
        一键领取 cumulative chests ~(1180,575)). Only runs when the user
        explicitly checks 猫猫抽奖 in the GUI (default off, spends arena coins).
        Each draw is verified by the coin balance dropping by 200."""
        pre_s = self.nav.capture()
        s_btn = self.nav.vision.find_text(pre_s, ["竞技商店", "商店"], roi=(1050, 0, 1275, 130))
        s_xy = (s_btn.cx, s_btn.cy) if s_btn is not None else (1216, 58)
        self.nav.tap(s_xy[0], s_xy[1], wait=1.8)  # 竞技商店 entry in arena lobby
        img = self.nav.capture()
        shop_txt = read_zones_safe(self.nav.vision, img, ((60, 10, 560, 125), (860, 160, 1200, 365)))
        if not any(k in shop_txt for k in ("猫猫抽奖", "抽1次", "竞技场商店")):
            self.nav.tap(s_xy[0], s_xy[1], wait=1.8)
            img = self.nav.capture()
            shop_txt = read_zones_safe(self.nav.vision, img, ((60, 10, 560, 125), (860, 160, 1200, 365)))
            if not any(k in shop_txt for k in ("猫猫抽奖", "抽1次", "竞技场商店")):
                logger.warning("[猫猫抽奖] 未能进入竞技场商店，跳过。")
                return "猫猫抽奖未能进入竞技场商店(未核验)"

        def read_coins(frame) -> int:
            txt = self.nav.vision.read_text_concat(frame, roi=(1000, 650, 1220, 718))
            m = re.search(r"(\d+)", txt)
            return int(m.group(1)) if m else -1

        coins = read_coins(img)
        done = 0
        # Spend ALL arena coins (user choice 2026-12-17): draw until the
        # balance is verified < 200. Prefer the 1000-coin 抽5次 button,
        # fall back to 200-coin 抽1次. Every draw verified by balance drop.
        logger.info("[猫猫抽奖] 按用户要求抽光竞技币（余额核验<200才算抽完）。")
        for _ in range(60):
            if coins < 200:
                if coins >= 0:
                    logger.info("[猫猫抽奖] 竞技币已抽完（剩余%d，不足200）。", coins)
                break
            if coins >= 1000:
                btn = self.nav.vision.find_text(img, ["抽5次"], roi=(840, 340, 1220, 490))
                if btn is None:
                    logger.warning("[猫猫抽奖] 未定位到「抽5次」按钮，停止盲点。")
                    break
                tap_xy = (btn.cx, btn.cy)
                cost, label = 1000, "抽5次"
            else:
                btn = self.nav.vision.find_text(img, ["抽1次"], roi=(840, 250, 1220, 385))
                if btn is None:
                    logger.warning("[猫猫抽奖] 未定位到「抽1次」按钮，停止盲点。")
                    break
                tap_xy = (btn.cx, btn.cy)
                cost, label = 200, "抽1次"
            before = coins
            self.nav.tap(tap_xy[0], tap_xy[1], wait=2.2)
            # Draw settlement popup can appear AFTER the first dismiss pass
            # and covers the coin balance (2026-12-17: read -1, stopped after
            # one 抽5次). Keep closing popups until back on the shop page
            # with a readable balance.
            img = self.nav.capture()
            coins = read_coins(img)
            for _settle in range(6):
                if coins >= 0 and self.nav.vision.has_text(img, ["抽5次", "抽1次"], roi=(860, 260, 1200, 480)):
                    break
                self.nav.dismiss_reward_popups(2)
                if self.nav.tap_text(["确定", "确认"], roi=(100, 540, 700, 718), wait=0.9, img=img, check_drift=False):
                    pass
                else:
                    self.nav.sleep(0.8)
                img = self.nav.capture()
                coins = read_coins(img)
            if coins >= 0 and coins <= before - cost:
                done += 5 if cost == 1000 else 1
                logger.info("[猫猫抽奖] %s完成，竞技币 %d -> %d（累计抽%d次）。", label, before, coins, done)
            elif coins == before:
                logger.warning("[猫猫抽奖] 点击%s后竞技币未减少（%d），停止以免误点。", label, coins)
                break
            else:
                logger.warning("[猫猫抽奖] 币读数异常 %d -> %d，停止抽奖。", before, coins)
                break

        chest_msg = ""
        if claim_chests:
            img = self.nav.capture()
            claim_btn = self.nav.vision.find_text(img, ["一键领取"], roi=(1050, 520, 1270, 640))
            if claim_btn:
                self.nav.tap(claim_btn.cx, claim_btn.cy, wait=1.2)
                self.nav.dismiss_reward_popups(2)
                chest_msg = "；已点累计箱一键领取"
            else:
                chest_msg = "；累计箱无可领"

        # Back to Arena lobby and STRICTLY verify we exited 竞技商店 (prevents stale shop/loading frame leaking to Step 5!)
        for _ in range(4):
            self.nav.tap(60, 52, wait=1.2, check_drift=False)
            cur_back = self.nav.capture(check_drift=False)
            if self.nav.detect_page(cur_back) == "arena" or self.nav.vision.has_text(
                cur_back, ["周常挑战", "经典模式", "组别榜", "距离奖杯结算"], roi=(0, 50, 1280, 718)
            ):
                break
        # Only a readable balance < 200 proves the coins are spent. An
        # unreadable balance (-1), a no-drop/anomaly stop, or exhausting
        # the 60-round cap with >= 200 left is 未核验, never 已抽完.
        if 0 <= coins < 200:
            return f"猫猫抽奖共{done}次，竞技币已抽完(剩余{coins}){chest_msg}"
        logger.warning("[猫猫抽奖] 未抽完或余额未核验（剩余=%s，已抽%d次），标未核验。", coins if coins >= 0 else "读不到", done)
        return f"猫猫抽奖共{done}次，竞技币未抽完/余额未核验(剩余{coins if coins >= 0 else '读不到'})(未核验){chest_msg}"

    @classmethod
    def inspect_weekly_challenges(cls, img: np.ndarray, vision) -> Tuple[int, List[int], List[str]]:
        """Inspect the 3 right-side 周常挑战 rows on the Arena main screen.
        Calibrated on exp_hub2_arena_inner.png: red '已完成' stamp has ~2,770..2,803 red pixels (>= 900 threshold).
        Returns (completed_count, claimable_row_ys, incomplete_titles).
        """
        completed = 0
        claimable_ys: List[int] = []
        incomplete: List[str] = []

        for idx, (y1, y2) in enumerate(cls.WEEKLY_ROW_BANDS):
            patch = img[y1:y2, 1115:1255]
            red_px = 0
            if patch.size > 0:
                hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
                red_px = int(
                    (
                        ((hsv[:, :, 0] <= 10) | (hsv[:, :, 0] >= 170))
                        & (hsv[:, :, 1] >= 120)
                        & (hsv[:, :, 2] >= 130)
                    ).sum()
                )
            # Fast <0.2ms pixel path: red '已完成' stamp skips both ROI OCR calls!
            if red_px >= 900:
                completed += 1
                continue
            right_txt = vision.read_text_concat(img, roi=(1115, y1, 1260, y2))
            # "未完成" / "完成0/3" contain 完成 but are NOT completed.
            if "未完成" in right_txt or re.search(r"完成\s*\d+\s*/", right_txt):
                left_txt = vision.read_text_concat(img, roi=(895, y1, 1135, y2))
                incomplete.append(left_txt[:22] if left_txt else f"周常{idx + 1}")
            elif "已领取" in right_txt or "已完成" in right_txt:
                completed += 1
            elif any(k in right_txt for k in ("领取", "可领")):
                claimable_ys.append((y1 + y2) // 2)
            else:
                left_txt = vision.read_text_concat(img, roi=(895, y1, 1135, y2))
                incomplete.append(left_txt[:22] if left_txt else f"周常{idx + 1}")
        return completed, claimable_ys, incomplete

    def _claim_weekly_panel_rewards(self, initial_img=None) -> Tuple[int, int, List[str]]:
        """Claim all ready 周常挑战 rewards on the right panel & return (claimed_now, done_total, incomplete_list)."""
        claimed = 0
        done_cnt = 0
        incomplete: List[str] = []
        for i in range(4):
            cur = initial_img if (i == 0 and initial_img is not None) else self.nav.capture()
            done_cnt, claimable_ys, incomplete = self.inspect_weekly_challenges(cur, self.nav.vision)
            if claimable_ys:
                self.nav.tap(1188, claimable_ys[0], wait=1.0)
                self.nav.dismiss_reward_popups(2)
                claimed += 1
                continue
            if done_cnt >= 3:
                break
            boxes = self.nav.vision.find_all_text(cur, ["领取"], roi=(1100, 165, 1270, 465))
            box = next(
                (b for b in boxes if not any(bad in b.text for bad in ("已领取", "己领取", "已完成", "前往"))),
                None,
            )
            if box:
                self.nav.tap(box.cx, box.cy, wait=1.0)
                self.nav.dismiss_reward_popups(2)
                claimed += 1
                continue
            break
        return claimed, done_cnt, incomplete

    @staticmethod
    def _is_prep_item_checked(img: np.ndarray, row_y1: int, row_y2: int) -> bool:
        """Check white checkmark '✓' beside owned prep item (x=1040..1095) calibrated on arena_exp_02_prep.png."""
        patch = img[row_y1 + 10 : row_y2 - 10, 1040:1095]
        if patch.size == 0:
            return False
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        white_px = int(np.count_nonzero((hsv[:, :, 2] >= 220) & (hsv[:, :, 1] <= 45)))
        return white_px >= 90

    @classmethod
    def run_single_arena_match(
        cls,
        nav,
        combat,
        a_cfg: dict,
        difficulty: str,
        run_label: str,
        priority_ult: bool = False,
        already_in_prep: bool = False,
    ) -> str:
        """Execute a single Arena match (lobby -> prep -> free blessing -> optional owned buffs -> start -> Auto-Combat).
        Reused by BOTH ArenaDailyTask (weekly clearing) AND RankPrestigeTask (daily Arena rank quest)!
        Returns 'ok', 'no_ticket', 'jade_blocked', or 'not_started'.
        """
        if not already_in_prep:
            cur_lobby = nav.capture(check_drift=False)
            pre_group_view = cls.is_pre_group_splash(cur_lobby, nav.vision)
            # Search FULL bottom half (x=200..1265, y=420..715) so BOTH Figure-1 pre-group centered buttons
            # AND Figure-2 lobby bottom-right buttons are OCR-located accurately!
            # Note: RapidOCR frequently misreads calligraphy '疾风' as '派风'/'临风', while '得分翻倍' is 99% clear.
            mode_kws = ["疾风模式", "疾风", "得分翻倍"] if difficulty == "疾风模式" else ["经典模式", "经典"]
            mode_box = nav.vision.find_text(cur_lobby, mode_kws, roi=(200, 420, 1265, 715))
            if mode_box is not None:
                tx = max(220, mode_box.cx - 45) if "得分翻倍" in mode_box.text else mode_box.cx
                nav.tap(tx, mode_box.cy, wait=1.8)
            elif pre_group_view:
                # Calibrated Figure-1 centered buttons (media_1798166674754_514f843a.jpg)
                nav.tap(665, 550 if difficulty == "疾风模式" else 602, wait=1.8)
            elif difficulty == "疾风模式":
                nav.tap(1085, 562, wait=1.8)
            else:
                nav.tap(1085, 635, wait=1.8)

        prep = nav.capture()
        prep_right_roi = (740, 95, 1265, 710)
        prep_kws = ["开始游戏", "开始游", "备战道具", "饭团选择", "随机祝福"]
        # Weekly-reset pre-group entry: handle optional intermediate group/tier picker or join-confirm modal
        # (e.g. 选择组别/选择小组/确认进组/初阶/中阶/高阶/确定) before Prep screen opens.
        for _pre_step in range(2):
            if nav.vision.has_text(prep, prep_kws, roi=prep_right_roi):
                break
            mid_txt = nav.vision.read_text_concat(prep, roi=(140, 100, 1140, 680))
            if any(bad in mid_txt for bad in ("饭团不足", "购买饭团", "勾玉购买", "体力不足")):
                logger.warning("[安全保护] 竞技场进组前检测到饭团不足，取消购买暂退！")
                if not nav.tap_text(["取消", "关闭"], roi=(320, 440, 660, 620), wait=0.9, img=prep, check_drift=False):
                    nav.tap(470, 528, wait=0.9, check_drift=False)
                return "no_ticket"
            # Pick a group/confirm button strictly without paid currency
            pick_btn = nav.vision.find_text(
                prep,
                ["确认进组", "加入小组", "进入小组", "开始挑战", "确定", "确认", "进入", "高阶", "中阶", "初阶", "经典模式", "经典"],
                roi=(180, 220, 1120, 680),
            )
            if pick_btn is None:
                break
            p_roi = (max(0, pick_btn.x1 - 70), max(0, pick_btn.y1 - 25), min(1279, pick_btn.x2 + 70), min(719, pick_btn.y2 + 25))
            if nav.vision.has_paid_currency(prep, p_roi, is_price_strip=False):
                logger.warning("[安全拦截] 竞技场进组选择弹窗含付费标识(%s)，停止盲点！", pick_btn.text)
                return "jade_blocked"
            logger.info("[竞技场进组] 检测到中间选择/确认页，点击「%s」(%d, %d)继续进入备战...", pick_btn.text, pick_btn.cx, pick_btn.cy)
            nav.tap(pick_btn.cx, pick_btn.cy, wait=1.5)
            prep = nav.capture()

        if not nav.vision.has_text(prep, prep_kws, roi=prep_right_roi):
            return "not_started"

        # Fast pre-check: if top-right 饭团 counter explicitly reads 0, exit Prep cleanly right away (0 Jade risk!)
        prep_rb = nav.vision.read_rice_balls(prep, on_prep_screen=True)
        if prep_rb == 0:
            logger.warning("[安全保护] 竞技场备战页检测到当前饭团=0，先暂退让其他任务补充饭团！")
            nav.tap(60, 52, wait=1.1)
            return "no_ticket"

        if a_cfg.get("free_blessing", True):
            fb = nav.vision.find_text(prep, ["本次免费", "免费祝福", "免费"], roi=(1020, 120, 1265, 220))
            if fb:
                broi = (max(0, fb.x1 - 45), max(0, fb.y1 - 25), min(1279, fb.x2 + 45), min(719, fb.y2 + 25))
                if not nav.vision.has_jade_icon(prep, broi, min_pixels=50):
                    logger.info("[竞技场] 领取「随机祝福 - 本次免费」(%d, %d)...", fb.cx, fb.cy)
                    nav.tap(fb.cx, fb.cy, wait=1.2)
                    nav.dismiss_reward_popups(2)
                    prep = nav.capture()

        # Toggle owned prep items ONLY when explicitly opted in & NOT already checked — tap LEFT row (920, cy),
        # NEVER blindly tap the right yellow Ninbi BUY button (1168, cy)!
        for opt_key, kw_label, row_roi in (
            ("use_opening_sprint", "开场冲刺", (760, 220, 1110, 315)),
            ("use_substitute_scroll", "替身卷轴", (760, 320, 1110, 415)),
            ("use_resurrection_doll", "复活人偶", (760, 420, 1110, 520)),
        ):
            if a_cfg.get(opt_key, False):
                if nav.vision.has_text(prep, kw_label, roi=row_roi) and not cls._is_prep_item_checked(
                    prep, row_roi[1], row_roi[3]
                ):
                    logger.info("[竞技场] 勾选自有备战道具「%s」...", kw_label)
                    nav.tap(920, (row_roi[1] + row_roi[3]) // 2, wait=0.7)
                    prep = nav.capture()

        start_btn = nav.vision.find_text(prep, ["开始游戏", "开始游", "出发", "开始"], roi=(820, 560, 1245, 705))
        if not (start_btn or nav.vision.has_text(prep, ["备战道具", "饭团选择"], roi=prep_right_roi)):
            return "not_started"

        sx, sy = (start_btn.cx, start_btn.cy) if start_btn else (995, 628)
        s_roi = (max(0, sx - 90), max(0, sy - 35), min(1279, sx + 90), min(719, sy + 35))
        if nav.vision.has_paid_currency(prep, s_roi, is_price_strip=False):
            logger.warning("[安全拦截] 竞技场开始按钮区域检测到勾玉/付费标识，停止跑图！")
            nav.tap(60, 52, wait=1.0)
            return "jade_blocked"

        nav.tap(sx, sy, wait=2.2)
        after_start = nav.adb.screencap_fast()
        after_s_txt = nav.vision.read_text_concat(after_start, roi=(260, 210, 1020, 540))
        if any(k in after_s_txt for k in ("饭团不足", "购买饭团", "体力不足", "门票不足", "勾玉购买", "是否消耗")):
            logger.warning("[安全保护] 竞技场饭团不足，取消购买并退出备战页（稍后饭团恢复再来续跑）！")
            if not nav.tap_text(["取消", "关闭"], roi=(320, 440, 660, 620), wait=0.9, img=after_start, check_drift=False):
                nav.tap(470, 528, wait=0.9, check_drift=False)
            nav.tap(60, 52, wait=1.1, check_drift=False)
            return "no_ticket"

        nav.sleep(1.5)
        # Loose 900s cap (was 0 = unbounded): Arena runs should finish
        # naturally on character death/settlement (pause-quitting forfeits
        # the run), but a stuck screen must not hang the whole daily run.
        settled = combat.run_until_settled(
            mode=str(a_cfg.get("combat_mode", "auto")),
            max_seconds=900,
            allow_free_relay=bool(a_cfg.get("free_relay", True)),
            allow_paid_relay=bool(a_cfg.get("allow_paid_relay", False)),
            relay_slot=int(a_cfg.get("relay_slot", 1)),
            label=run_label,
            is_arena=True,
            priority_ult=priority_ult,
        )
        # Ensure we are back on Arena main lobby (or Home after timeout quit)
        for _ in range(5):
            back_img = nav.capture(check_drift=False)
            pg_back = nav.detect_page(back_img)
            if pg_back in ("arena", "home"):
                nav.dismiss_reward_popups(2)
                break
            b_txt = read_zones_safe(nav.vision, back_img, ((260, 20, 1020, 195), (120, 540, 1265, 718)))
            if "载入中" in b_txt:
                nav.sleep(0.8)
                continue
            if "本局获得宝箱" in b_txt:
                nav.tap(640, 595, wait=1.2, check_drift=False)
                continue
            if "分享和收藏" in b_txt or ("最高分" in b_txt and "距离" in b_txt):
                nav.tap(1065, 658, wait=1.3, check_drift=False)
                continue
            if nav.tap_text(["确定", "继续", "返回"], roi=(200, 500, 1250, 718), wait=1.1, img=back_img, check_drift=False):
                continue
            nav.tap(640, 665, wait=0.9, check_drift=False)
        return "ok" if settled else "timeout"

    def _run_one_arena_match(
        self, a_cfg: dict, difficulty: str, run_label: str, priority_ult: bool = False
    ) -> str:
        """Instance wrapper delegating to reusable run_single_arena_match."""
        return self.run_single_arena_match(
            self.nav,
            self.combat,
            a_cfg,
            difficulty,
            run_label,
            priority_ult=priority_ult,
        )

    def run(self) -> TaskResult:
        a_cfg = self.cfg.get("duel", {}).get("arena", {})
        self.nav.switch_squad_preset(self.required_squad_slot())  # 尊重小队总开关
        if not self.nav.enter_or_reuse_hub("duel", wait=1.5, expected_pages={"duel", "arena", "arena_quiz", "arena_shop"}):
            return TaskResult(self.display_name, "error", "无法进入决斗场")

        # OCR-locate 竞技场 on Duel Hub (also check if Duel card already shows 当前排名第X名 -> already in group!)
        duel_hint_in_group = False
        entered_arena = False
        img = None
        for _attempt in range(2):
            duel_img = self.nav.capture(check_drift=False)
            duel_txt = self.nav.vision.read_text_concat(duel_img, roi=(140, 100, 1180, 700))
            if "当前排名第" in duel_txt:
                duel_hint_in_group = True
            a_card = self.nav.vision.find_text(duel_img, ["竞技场"], roi=(100, 100, 900, 680))
            if a_card is not None:
                self.nav.tap(a_card.cx, min(460, max(240, a_card.cy + 160)), wait=2.0)
            else:
                self.nav.tap(430, 400, wait=2.0)
            # Clear any Monday weekly settlement / daily rank reward popup
            self.nav.dismiss_reward_popups(3)
            img = self.nav.capture(check_drift=False)
            page = self.nav.detect_page(img)
            arena_txt = self.nav.vision.read_text_concat(img, roi=(60, 10, 1265, 700))
            if page in ("arena", "arena_quiz", "arena_shop") or any(
                k in arena_txt for k in ("周常挑战", "当前排名奖励", "组别榜", "经典模式", "忍王之旅", "参加小组赛")
            ):
                entered_arena = True
                break
            logger.warning("[竞技场一站式] 点击竞技场卡后未核验进页(page=%s)，%s",
                           page, "重试一次" if _attempt == 0 else "中止")
        if not entered_arena:
            self.nav.exit_to_hub_or_home("duel", self.stay_in_hub)
            return TaskResult(self.display_name, "error",
                              "未能进入竞技场大厅（进页未核验），已中止未盲点")

        details = []
        has_unverified = False
        rice_ball_shortage = False
        first_group_on = bool(a_cfg.get("first_group_entry", True))
        difficulty = str(a_cfg.get("difficulty", "经典模式"))

        # 0. Handle weekly-reset Pre-Group Splash (Figure 1: no 组别榜/周常挑战 yet, though 老板娘问答 & 竞技商店 ARE visible!)
        still_pre_group = False
        if self.is_pre_group_splash(img, self.nav.vision):
            if not first_group_on:
                still_pre_group = True
                logger.info("[竞技场一站式] 检测到本周尚未进组（新周期重置页）且未勾选「首次进组」，跳过排行榜/周常，照常检查问答与猫猫抽奖。")
                details.append("本周尚未进组(未勾选首次进组)")
            else:
                logger.info("[竞技场一站式] 检测到本周尚未进组（新周期重置页），选择「%s」跑 1 局进组以开启排行榜与周常...", difficulty)
                res_fg0 = self._run_one_arena_match(a_cfg, difficulty, "竞技场首次进组")
                if res_fg0 == "ok":
                    details.append("已完成首次进组跑图x1")
                    self.nav.dismiss_reward_popups(3)
                    img = self.nav.capture(check_drift=False)
                    # Clear any post-join group welcome prompt ('加入小组' / '确定') before scanning leaderboard
                    if self.nav.vision.has_text(img, ["确定", "继续"], roi=(320, 440, 960, 680)) and not self.nav.vision.has_text(
                        img, ["组别榜", "周常挑战"], roi=(0, 80, 1265, 520)
                    ):
                        self.nav.tap_text(["确定", "继续"], roi=(320, 440, 960, 680), wait=1.2, img=img, check_drift=False)
                        img = self.nav.capture(check_drift=False)
                elif res_fg0 == "no_ticket":
                    # Rice balls temporarily 0: still complete zero-cost Quiz & Cat Lottery on Figure 1, then retry later!
                    still_pre_group = True
                    rice_ball_shortage = True
                    details.append("本周尚未进组(饭团不足暂退，待饭团恢复再来进组)")
                    logger.info("[竞技场一站式] 本周尚未进组且饭团不足，先完成0消耗的问答/猫猫抽奖，待饭团恢复再来进组。")
                else:
                    still_pre_group = True
                    has_unverified = True
                    details.append(f"本周首次进组未完成({res_fg0})")
                    logger.warning("[竞技场一站式] 本周首次进组未完成(%s)，继续检查问答与猫猫抽奖后退出。", res_fg0)

        # Record proven in-group state IMMEDIATELY on initial verified Figure-2 lobby (before Quiz/Cat Lottery!)
        already_in_group = (not still_pre_group) and (
            duel_hint_in_group or (self.check_weekly_group_state(img, self.nav.vision) == "in_group")
        )
        logger.info(
            "[竞技场一站式] 已核验进入竞技场大厅(本周已进组=%s)，开始逐项扫描：排行榜 → 周常挑战 → 老板娘问答 → 周常跑图...",
            already_in_group,
        )

        # 1. Claim daily rank reward bar ('当前排名奖励 [宝箱] 现在点击领取!') anywhere in the leaderboard
        #    (Available daily starting at 21:00 China time; before 21:00 shows countdown & opens '排名奖励规则' if clicked.)
        if a_cfg.get("claim_daily_rank_reward", True) and not still_pre_group:
            rank_xy = self.find_daily_rank_reward_bar(img, self.nav.vision)
            if rank_xy is not None:
                already_in_group = True  # Presence of 当前排名奖励 proves 100% we are in weekly group!
                claimed_rank = False
                opened_rules_popup = False
                for _attempt in range(2):
                    logger.info("[竞技场一站式] ① 检测到橙色「当前排名奖励」可领取 (%d, %d)，点击领取...", rank_xy[0], rank_xy[1])
                    self.nav.tap(rank_xy[0], rank_xy[1], wait=1.2)
                    after_rank = self.nav.capture(check_drift=False)
                    rules_txt = self.nav.vision.read_text_concat(after_rank, roi=(500, 120, 1120, 460))
                    if any(k in rules_txt for k in ("排名奖励规则", "晚上9点", "根据你的排名发放")):
                        logger.info("[竞技场一站式] ① 未到每晚21:00领奖时间（弹出排名奖励规则），关闭规则弹窗跳过。")
                        self.nav.tap(90, 360, wait=0.9, check_drift=False)
                        img = self.nav.capture(check_drift=False)
                        opened_rules_popup = True
                        break
                    self.nav.dismiss_reward_popups(3)
                    img = self.nav.capture()
                    next_xy = self.find_daily_rank_reward_bar(img, self.nav.vision)
                    if next_xy is None:
                        claimed_rank = True
                        break
                    rank_xy = next_xy
                if opened_rules_popup:
                    pass
                elif claimed_rank:
                    logger.info("[竞技场一站式] ① 排行榜每日奖励：已领取并核验！")
                    details.append("已领排行榜奖励")
                else:
                    logger.warning("[竞技场一站式] ① 排行榜每日奖励：点击后橙色领奖条仍在，未核验。")
                    has_unverified = True
                    details.append("排行榜奖励点击后仍在（未核验）")
            else:
                logger.info("[竞技场一站式] ① 排行榜每日奖励：未到每晚21:00领奖时间或今日已领，跳过。")

        # 2. Claim completed Weekly Challenge rewards on right panel (900, 170, 1255, 465)
        weekly_checked = False
        weekly_done_now = 0
        weekly_incomplete: List[str] = []
        if a_cfg.get("claim_weekly_challenge", True) and not still_pre_group:
            wc_claimed, weekly_done_now, weekly_incomplete = self._claim_weekly_panel_rewards(initial_img=img)
            weekly_checked = True
            if wc_claimed:
                details.append(f"周常领奖x{wc_claimed}")
            if weekly_done_now >= 3:
                logger.info("[竞技场一站式] ② 每周挑战(周常)扫描：3/3 已全部完成%s！", f"（顺手领奖x{wc_claimed}）" if wc_claimed else "")
            else:
                logger.info(
                    "[竞技场一站式] ② 每周挑战(周常)扫描：%d/3 未完成 [%s]%s。",
                    weekly_done_now,
                    "、".join(weekly_incomplete) or "进行中",
                    f"（已先领奖x{wc_claimed}）" if wc_claimed else "",
                )

        # 3. Boss Lady Quiz (must finish ALL 10/10 questions, auto-learn, and verify completion!)
        #    Skip re-entering on same-day rice-ball recovery retries if 10/10 was already verified today!
        if a_cfg.get("boss_lady_quiz", True):
            today_key = self._game_day()
            if getattr(self.nav, "_arena_quiz_done_day", None) == today_key:
                logger.info("[竞技场一站式] ③ 老板娘每日问答：今日已核验 10/10，饭团续跑直接跳过。")
            else:
                logger.info("[竞技场一站式] ③ 老板娘每日问答：进入核验今日答题进度...")
                quiz_msg, quiz_ok = self._do_boss_lady_quiz()
                logger.info("[竞技场一站式] ③ 老板娘每日问答：%s", quiz_msg)
                details.append(quiz_msg)
                if quiz_ok:
                    setattr(self.nav, "_arena_quiz_done_day", today_key)
                else:
                    has_unverified = True

        # 4. Cat Lottery (DEFAULT OFF — never spend Arena coins unless explicitly enabled!)
        if not a_cfg.get("cat_lottery_enabled", False):
            logger.info("[竞技场一站式] ④ 竞技商店猫猫抽奖：未勾选，跳过（勾选后抽光竞技币）。")
        if a_cfg.get("cat_lottery_enabled", False):
            logger.info("[竞技场一站式] ④ 竞技商店猫猫抽奖：开始执行（抽光竞技币）...")
            cat_msg = self._do_cat_lottery(
                bool(a_cfg.get("cat_lottery_claim_chests", False)),
            )
            details.append(cat_msg)
            if "未核验" in cat_msg:
                has_unverified = True

        # 5. Goal-driven Arena Running (按需跑图，跑满为止；饭团不足立即暂退做其他事，恢复后自动续跑!):
        #    ① 首次进组 (first_group_entry): ONLY run if NOT already in weekly group (already_in_group=False & confirmed!)
        #    ② 清完周常挑战 (run_until_weekly_done): loop until ALL 3/3 weekly challenges claimed (no manual run cap!)
        run_until_weekly = bool(a_cfg.get("run_until_weekly_done", True))
        runs_done = 0
        stopped_reason = ""
        fatal_stop = False

        if (first_group_on or run_until_weekly) and not still_pre_group:
            lobby_img = self.nav.capture()

            # 5a. 首次进组: skip if already in group (proven at entry/Step 1 OR Figure-2 lobby chrome visible!)
            if first_group_on:
                grp_state = "in_group" if already_in_group else self.check_weekly_group_state(lobby_img, self.nav.vision)
                if grp_state == "in_group":
                    logger.info("[竞技场一站式] ⑤ 首次进组：本周已进组（已核验排行榜/组别榜），无需补跑。")
                    details.append("本周已进组")
                elif grp_state == "not_in_group":
                    logger.info("[竞技场一站式] ⑤ 首次进组：检测到尚未进组，启动 1 局进组跑图 (%s)...", difficulty)
                    res_fg = self._run_one_arena_match(a_cfg, difficulty, "竞技场首次进组")
                    if res_fg == "ok":
                        runs_done += 1
                        already_in_group = True
                        details.append("已完成首次进组跑图x1")
                        if a_cfg.get("claim_weekly_challenge", True) or run_until_weekly:
                            wc_fg, weekly_done_now, weekly_incomplete = self._claim_weekly_panel_rewards()
                            weekly_checked = True
                            if wc_fg:
                                details.append(f"周常领奖x{wc_fg}")
                    elif res_fg == "no_ticket":
                        rice_ball_shortage = True
                        stopped_reason = "饭团不足暂退，先做其他任务待饭团恢复再来续跑"
                    elif res_fg == "jade_blocked":
                        fatal_stop = True
                        stopped_reason = "检测到勾玉拦截停止"
                    else:
                        fatal_stop = True
                        stopped_reason = "首次进组未能正常开局/结算"
                else:
                    logger.warning("[竞技场一站式] ⑤ 首次进组：未能确认当前是否已进组(大厅未加载完)，保守跳过不盲跑。")

            # 5b. 清完周常挑战 (3/3): run until all 3 done & claimed (only pauses on rice-ball shortage or abnormal safety fuse!)
            if run_until_weekly and not rice_ball_shortage and not fatal_stop:
                safety_fuse = 50  # Internal anti-hang circuit breaker only; normal flow runs until 3/3 or rice=0!
                weekly_runs_done = 0
                if not weekly_checked:
                    wc_pre, weekly_done_now, weekly_incomplete = self._claim_weekly_panel_rewards()
                    weekly_checked = True
                    if wc_pre:
                        details.append(f"周常领奖x{wc_pre}")
                if weekly_done_now >= 3:
                    logger.info("[竞技场一站式] ⑤ 自动跑图：本周周常已满 3/3，直接跳过不消耗饭团！")
                else:
                    logger.info("[竞技场一站式] ⑤ 自动跑图：周常未满 (%d/3)，持续跑图直至跑满 3/3（饭团不足自动暂退稍后续跑）...", weekly_done_now)
                    for r in range(safety_fuse):
                        wc_c, weekly_done_now, weekly_incomplete = self._claim_weekly_panel_rewards()
                        if wc_c:
                            details.append(f"周常领奖x{wc_c}")
                        if weekly_done_now >= 3:
                            break
                        priority_ult = any("忍术" in t or "大招" in t for t in weekly_incomplete)
                        logger.info(
                            "[竞技场] 周常进度 %d/3 (未完成: %s%s)，启动第 %d 局自动跑图...",
                            weekly_done_now,
                            "、".join(weekly_incomplete) or "进行中",
                            "，忍术优先" if priority_ult else "",
                            r + 1,
                        )
                        res_run = self._run_one_arena_match(
                            a_cfg, difficulty, f"竞技场清周常第{r + 1}局", priority_ult=priority_ult
                        )
                        if res_run == "ok":
                            runs_done += 1
                            weekly_runs_done += 1
                        elif res_run == "no_ticket":
                            rice_ball_shortage = True
                            stopped_reason = "饭团不足暂退，先做其他任务待饭团恢复再来续跑"
                            break
                        elif res_run == "jade_blocked":
                            fatal_stop = True
                            stopped_reason = "检测到勾玉拦截停止"
                            break
                        elif res_run == "timeout":
                            fatal_stop = True
                            stopped_reason = "本局跑图未正常结算/超时"
                            break
                        else:
                            fatal_stop = True
                            stopped_reason = "未能进入备战界面"
                            break

                    if weekly_runs_done > 0:
                        wc_c2, weekly_done_now, weekly_incomplete = self._claim_weekly_panel_rewards()
                        if wc_c2:
                            details.append(f"周常领奖x{wc_c2}")
                if weekly_done_now >= 3:
                    if weekly_runs_done > 0:
                        details.append(f"清周常跑图x{weekly_runs_done}，周常挑战已全完成并领奖(3/3)")
                    else:
                        details.append("竞技场周常挑战已全完成(3/3)，无需跑图")
                else:
                    has_unverified = True
                    note = f"竞技场跑图x{weekly_runs_done}(周常进度{weekly_done_now}/3)"
                    if stopped_reason:
                        note += f"({stopped_reason})"
                    details.append(note)

            if fatal_stop and stopped_reason and not any(stopped_reason in d for d in details):
                has_unverified = True
                details.append(stopped_reason)

        self.nav.exit_to_hub_or_home("duel", self.stay_in_hub)
        status = "partial" if (has_unverified or rice_ball_shortage) else "ok"
        if status == "ok":
            logger.info("[竞技场一站式] ✓ 全部检查项已完成，退出竞技场大厅！")
        return TaskResult(
            self.display_name,
            status,
            "；".join(details) or "竞技场日常完成",
            details=details,
            needs_rice_ball_retry=rice_ball_shortage,
        )


class Mode3v3Task(BaseTask):
    """3V3: claim rewards/season chests, optionally auto-match (匹配模式 only,
    NEVER 排位) replaying the selected route on the fixed map + auto-combat
    at the boss, looping until the 每日任务 panel is fully complete:
    参加3场 / 击杀4个boss / 收集3000金鱼币 / BOSS伤害60万 / 组队参加1场."""

    task_id = "mode_3v3"
    display_name = "3V3奖励领取"
    hub_key = "duel"
    idempotent = False
    expectations = (
        "绝不进入排位；自动匹配仅在手动开启时走匹配模式",
        "默认只领活动/赛季充电站奖励",
    )

    # (keyword in task row, target) from the 每日任务 panel (2026-12-17 screenshot)
    DAILY_TARGETS = (
        ("参加3场", 3), ("击杀", 4), ("金鱼币", 3000), ("伤害", 600000), ("组队参加", 1),
    )

    def is_enabled(self) -> bool:
        m3 = self.cfg.get("duel", {}).get("mode_3v3", {})
        return bool(m3.get("enabled", False))

    @classmethod
    def parse_daily_progress(cls, text: str) -> dict:
        """Parse 'x/y' progress per daily-task keyword from panel OCR text."""
        out = {}
        flat = (text or "").replace(" ", "")
        for kw, target in cls.DAILY_TARGETS:
            idx = flat.find(kw)
            if idx < 0:
                continue
            # Denominator must equal the known target: OCR rows run together
            # ("0/3" + next row "3v3..." reads as 0/33), so anchor on target.
            m = re.search(r"(\d+)/" + str(target), flat[idx:idx + 80])
            if m:
                out[kw] = (int(m.group(1)), target)
        return out

    # Top icon row on 3V3决斗场 main screen (2026-12-17 screenshot, 1280x720)
    TOP_ICONS = {
        "赛季充电站": (590, 110), "赛季效果": (660, 110), "限定活动": (730, 110),
        "每日任务": (800, 110), "3V3商店": (875, 110), "个人数据": (1045, 110),
        "排行榜": (1120, 110), "战斗卡牌": (1195, 110),
    }
    MATCH_MODE_XY = (770, 500)  # 匹配模式 (排位模式 is the right button, never tap)

    # ---------- 鹦鹉四下拉接线（2026-12-21） ----------
    @staticmethod
    def parse_task_count(raw) -> int:
        """任务数量下拉 -> 目标完成每日任务条数（1~5，默认5）。"""
        import re as _re
        m = _re.search(r"(\d+)", str(raw or ""))
        return max(1, min(5, int(m.group(1)))) if m else 5

    @staticmethod
    def parse_time_limit_minutes(raw) -> int:
        """任务限时下拉 -> 分钟上限；不限时/解析失败=0（无上限）。"""
        import re as _re
        t = str(raw or "")
        if "不限" in t:
            return 0
        m = _re.search(r"(\d+)", t)
        return max(0, int(m.group(1))) if m else 0

    @staticmethod
    def parse_card_group(raw) -> int:
        """卡组选择下拉 -> 卡组号 1~7（默认4）。"""
        import re as _re
        m = _re.search(r"(\d+)", str(raw or ""))
        return max(1, min(7, int(m.group(1)))) if m else 4

    @classmethod
    def daily_target_met(cls, progress: dict, task_count: int) -> bool:
        """已完成每日任务条数 >= 任务数量下拉目标即停（不必全满5条）。"""
        done = sum(1 for cur, tgt in (progress or {}).values() if cur >= tgt)
        return done >= max(1, min(5, int(task_count)))

    def _device_profile(self) -> str:
        return str(self.cfg.get("duel", {}).get("mode_3v3", {}).get("device_profile", "高配电脑"))

    def _ensure_card_group(self, m3: dict) -> str:
        """卡组选择：战斗卡牌页左上角数字为当前卡组（2026-12-21 实机显示 7）。
        一致则核验通过；不一致时只找「卡组N」文字按钮点，找不到不盲点数字
        （点选/切换方式未实机核验），返回说明供汇总如实标注。"""
        want = self.parse_card_group(m3.get("card_group", "卡组4"))
        if not self._tap_top_icon("战斗卡牌"):
            return f"卡组{want}未核验（战斗卡牌页未打开）"
        img = self.nav.capture(check_drift=False)
        head = self.nav.vision.read_text_concat(img, roi=(70, 10, 260, 110))
        import re as _re
        m = _re.search(r"(\d)", head or "")
        cur = int(m.group(1)) if m else None
        note = ""
        if cur == want:
            note = f"卡组{want}已核验（当前卡组一致）"
        elif self.nav.tap_text([f"卡组{want}"], roi=(0, 0, 1280, 300), wait=1.0, img=img, check_drift=False):
            after = self.nav.capture(check_drift=False)
            head2 = self.nav.vision.read_text_concat(after, roi=(70, 10, 260, 110))
            note = (f"卡组已切换为{want}（核验）" if str(want) in (head2 or "")
                    else f"卡组{want}切换未核验（当前{cur}）")
        else:
            note = f"卡组{want}未切换（当前{cur}，切换方式待实机验证，未盲点）"
        self.nav.tap(35, 38, wait=1.0, check_drift=False)  # 返回3V3主界面
        return note


    def _is_3v3_main(self, img) -> bool:
        """Verify the 3V3 main screen: title contains 3V3, or the top icon
        row / 匹配+排位 mode buttons are visible. The duel hub (where the
        3V3 card itself sits) must not pass this check."""
        title = self.nav.vision.read_text_concat(img, roi=(60, 20, 460, 140)).upper()
        if "3V3" in title:
            return True
        top = self.nav.vision.read_text_concat(img, roi=(520, 40, 1280, 180))
        icon_hits = sum(1 for k in ("赛季充电站", "赛季效果", "限定活动", "3V3商店", "战斗卡牌") if k in top)
        if icon_hits >= 2 or "3V3商店" in top:
            return True
        body = self.nav.vision.read_text_concat(img, roi=(520, 400, 1250, 610))
        return "匹配模式" in body and "排位模式" in body

    def _tap_top_icon(self, label: str) -> bool:
        img = self.nav.capture(check_drift=False)
        btn = self.nav.vision.find_text(img, [label], roi=(500, 35, 1280, 185))
        if btn is not None:
            self.nav.tap(btn.cx, btn.cy, wait=1.4, check_drift=False)
            return True
        # NEVER blindly tap a dense top-icon slot and accept screen_diff > 4.0 as proof (could open 3V3商店!):
        # only accept if the opened panel actually displays the target label text!
        xy = self.TOP_ICONS.get(label)
        if not xy:
            return False
        self.nav.tap(xy[0], xy[1], wait=1.4, check_drift=False)
        after = self.nav.capture(check_drift=False)
        if label in self.nav.vision.read_text_concat(after):
            return True
        logger.warning("[3V3] 顶部图标「%s」未核验到目标面板打开（拒绝按画面变动盲判），按未打开处理。", label)
        return False

    def _claim_rewards_and_chests(self) -> int:
        """Claim 活动奖励/赛季宝箱 rows that show 领取 (free chests only).
        Explicitly excludes 已领取/已领 states and any paid-currency row."""
        claimed = 0
        for _ in range(6):
            cur = self.nav.capture(check_drift=False)
            boxes = self.nav.vision.find_all_text(cur, ["一键领取", "领取"], roi=(50, 100, 1230, 680))
            tapped = False
            for b in boxes:
                if any(bad in b.text for bad in ("已领取", "己领取", "已领", "不可领取", "未领取",
                                                 "赛季结束后", "结束后领取", "活动结束后",
                                                 "购买", "充值", "勾玉", "龙玉", "解锁", "前往")):
                    continue
                roi = (max(0, b.x1 - 60), max(0, b.y1 - 25), min(1280, b.x2 + 60), min(720, b.y2 + 25))
                if self.nav.vision.has_paid_currency(cur, roi, is_price_strip=False):
                    logger.warning("[3V3领奖] 「%s」旁检测到付费货币，跳过。", b.text)
                    continue
                if not self.nav.vision.is_safe_non_jade_roi(cur, roi, strict_no_jade=self.nav.strict_no_jade):
                    continue
                self.nav.tap(b.cx, b.cy, wait=1.2, check_drift=False)
                self.nav.dismiss_reward_popups(2)
                after = self.nav.capture(check_drift=False)
                still = [
                    x for x in self.nav.vision.find_all_text(after, ["一键领取", "领取"], roi=(50, 100, 1230, 680))
                    if abs(x.cx - b.cx) <= 60 and abs(x.cy - b.cy) <= 40
                    and not any(bad in x.text for bad in ("已领取", "己领取", "已领", "不可领取", "未领取"))
                ]
                local_roi = (max(0, b.x1 - 55), max(0, b.y1 - 28), min(1280, b.x2 + 55), min(720, b.y2 + 28))
                local_txt = self.nav.vision.read_text_concat(after, roi=local_roi)
                if still and not any(k in local_txt for k in ("已领取", "己领取", "领取成功")):
                    logger.warning("[3V3领奖] 点击「%s」后按钮仍在原位，未核验到账，停止重复点击。", b.text)
                    break
                claimed += 1
                tapped = True
                break
            if not tapped:
                break
        return claimed

    def _read_daily_progress(self) -> dict:
        if self._tap_top_icon("每日任务"):
            panel = self.nav.capture(check_drift=False)
            progress = self.parse_daily_progress(self.nav.vision.read_text_concat(panel))
            self.nav.tap(1245, 35, wait=0.8, check_drift=False)  # panel X
            return progress
        return {}

    def _select_difficulty_if_needed(self) -> None:
        """Lobby shows 当前选择：X with 难度选择 button (2026-12-17 screenshots).
        Switch to the configured difficulty when it differs; rows that say
        当前段位无法选择 are never tapped."""
        want = str(self.cfg.get("duel", {}).get("mode_3v3", {}).get("difficulty", "") or "").strip()
        if not want:
            return
        img = self.nav.capture(check_drift=False)
        txt = self.nav.vision.read_text_concat(img, roi=(200, 600, 700, 720))
        if "难度选择" not in txt:
            return
        if f"当前选择:{want}" in txt.replace(" ", "") or f"当前选择：{want}" in txt:
            logger.info("[3V3] 当前难度已是「%s」。", want)
            return
        if not self.nav.tap_text(["难度选择"], roi=(200, 620, 500, 720), wait=1.2, img=img, check_drift=False):
            self.nav.tap(285, 676, wait=1.2, check_drift=False)
        popup = self.nav.capture(check_drift=False)
        ptxt = self.nav.vision.read_text_concat(popup, roi=(350, 100, 900, 620))
        if want not in ptxt:
            logger.warning("[3V3] 难度弹窗里没找到「%s」，保持当前难度。", want)
            self.nav.tap_text(["确定"], roi=(450, 600, 850, 720), wait=1.0, img=popup, check_drift=False)
            return
        # Tap the difficulty row (left label), avoiding 无法选择 rows.
        btn = self.nav.vision.find_text(popup, [want], roi=(350, 120, 700, 620))
        if btn:
            row_txt = self.nav.vision.read_text_concat(
                popup, roi=(350, max(100, btn.cy - 35), 980, min(640, btn.cy + 35))
            )
            if "无法选择" in row_txt:
                logger.warning("[3V3] 难度「%s」当前段位无法选择，保持当前难度。", want)
                self.nav.tap_text(["确定"], roi=(450, 600, 850, 720), wait=1.0, img=popup, check_drift=False)
                return
            self.nav.tap(640, btn.cy, wait=0.8, check_drift=False)
        self.nav.tap_text(["确定"], roi=(450, 600, 850, 720), wait=1.2, check_drift=False)
        logger.info("[3V3] 已切换难度为「%s」。", want)

    # Ranked-confirmation wording: seeing any of these means we are NOT in
    # casual 匹配模式 — abort immediately, never tap 确认/准备. (Bare
    # 「排位模式」is the main-screen button label and is NOT in this list.)
    RANKED_CONFIRM_KEYWORDS = ("排位赛", "排位匹配", "进入排位", "确认排位", "排位确认",
                               "是否参加排位", "排位模式确认", "开始排位")

    def _ranked_confirm_text(self, img) -> str:
        txt = self.nav.vision.read_text_concat(img)
        return next((k for k in self.RANKED_CONFIRM_KEYWORDS if k in txt), "")

    def _abort_ranked(self, keyword: str) -> bool:
        logger.warning("[3V3] 检测到排位确认相关文案「%s」，立即中止并退出（绝不打排位）。", keyword)
        img = self.nav.capture(check_drift=False)
        if not self.nav.tap_text(["取消", "关闭", "返回"], roi=(200, 380, 1100, 718), wait=1.0, img=img, check_drift=False):
            self.nav.tap(60, 52, wait=1.0, check_drift=False)
        return False

    def _in_match_mode_lobby(self, img) -> bool:
        """Confirmed inside casual 匹配模式 flow (lobby / queue / ready room),
        as opposed to still sitting on the 3V3 main screen."""
        txt = self.nav.vision.read_text_concat(img)
        # NB: 当前选择/难度选择 may also show on the main screen, so they
        # do NOT count as lobby confirmation.
        return any(k in txt for k in ("单人匹配", "创建队伍", "匹配中", "取消匹配", "取消准备"))

    def _tap_match_loop_button(self, img) -> bool:
        """Tap one match-flow button, explicitly excluding 取消准备/已准备
        (tapping those would cancel readiness) and any 排位 button."""
        boxes = self.nav.vision.find_all_text(
            img, ["单人匹配", "开始匹配", "确认", "接受", "准备"], roi=(380, 420, 1220, 715))
        for kw in ("单人匹配", "开始匹配", "确认", "接受", "准备"):
            for b in boxes:
                if kw not in b.text:
                    continue
                if any(bad in b.text for bad in ("取消", "已准备", "排位")):
                    continue
                self.nav.tap(b.cx, b.cy, wait=1.5, check_drift=False)
                return True
        return False

    def _play_one_match(self) -> bool:
        """Enter 匹配模式 (never 排位), replay route, auto-combat boss."""
        img = self.nav.capture(check_drift=False)
        ranked_kw = self._ranked_confirm_text(img)
        if ranked_kw:
            return self._abort_ranked(ranked_kw)
        m_btn = self.nav.vision.find_text(img, ["匹配模式", "开始匹配", "快速匹配"], roi=(520, 400, 980, 610))
        if m_btn and "排位" not in m_btn.text:
            self.nav.tap(m_btn.cx, m_btn.cy, wait=2.0, check_drift=False)
        else:
            logger.warning("[3V3] 未识别到「匹配模式」按钮，拒绝盲点固定坐标（防误触相邻排位模式）。")
            return False
        # Verify we actually entered 匹配模式 before touching 确认/准备.
        chk = self.nav.capture(check_drift=False)
        ranked_kw = self._ranked_confirm_text(chk)
        if ranked_kw:
            return self._abort_ranked(ranked_kw)
        if not self._in_match_mode_lobby(chk):
            logger.warning("[3V3] 点击匹配模式后未核验进入匹配大厅，中止本场（不点确认/准备）。")
            return False
        self._select_difficulty_if_needed()
        for _ in range(15):
            chk = self.nav.capture(check_drift=False)
            ranked_kw = self._ranked_confirm_text(chk)
            if ranked_kw:
                return self._abort_ranked(ranked_kw)
            if self._tap_match_loop_button(chk):
                continue
            page = self.nav.detect_page(chk)
            if page == "home":
                logger.warning("[3V3] 匹配等待期间已退回主界面，中止本场。")
                return False
            if page not in ("duel", "mode_3v3", "home"):
                break
            self.nav.sleep(2.0)
        else:
            logger.warning("[3V3] 匹配超时未离开匹配大厅，中止本场。")
            return False
        self._replay_route_if_selected()
        return self.combat.run_until_settled(mode="auto", max_seconds=300, label="3V3匹配")

    def _replay_route_if_selected(self) -> None:
        if "高配" not in self._device_profile():
            # 鹦鹉注文：滑步匹配只限高配；中/低配跳过跑法回放，纯自动战斗防卡顿误触
            logger.info("[3V3] 跑图设备=%s（非高配），跳过跑法回放，纯自动战斗。", self._device_profile())
            return
        route_name = str(self.cfg.get("duel", {}).get("route_3v3", "") or "").strip()
        if route_name in ("", "不使用跑法"):
            return
        from nmd3.core.route import Route, RoutePlayer, detect_difficulty, detect_map_name, resolve_route, routes_dir

        if route_name == "自动识别地图":
            map_name = ""
            difficulty = ""
            for _ in range(40):
                self.nav.check_control()
                frame = self.nav.capture(check_drift=False)
                _txt = self.nav.vision.read_text_concat(frame)
                map_name = detect_map_name(_txt) or map_name
                difficulty = detect_difficulty(_txt) or difficulty
                if map_name or self.combat._looks_like_active_combat_hud(frame):
                    break
                self.nav.sleep(0.8)
            if not difficulty:
                difficulty = str(self.cfg.get("duel", {}).get("mode_3v3", {}).get("difficulty", "") or "").strip()
            _per_map = (self.cfg.get("duel", {}).get("route_map_styles", {}) or {}).get(f"{difficulty}-{map_name}", "默认跑法")

            _owner_pref = "default" if _per_map == "默认跑法" else ""
            _style_map = {
                "无伤": "no_damage", "no_damage": "no_damage",
                "一速": "speed", "speed": "speed",
                "金币": "coins", "coins": "coins",
                "自定义": "custom", "custom": "custom",
            }
            _named_route = None
            if _per_map not in ("默认跑法",) and _per_map not in _style_map:
                from nmd3.core.route import Route as _R, list_routes as _lr
                for _p in _lr("3v3"):
                    try:
                        _r = _R.load(_p)
                    except Exception:
                        continue
                    if (
                        not _r.is_template
                        and str(_r.segment or "").strip().lower() in ("", "first")
                        and _r.name == _per_map
                        and _r.difficulty == difficulty
                        and _r.map_name == map_name
                    ):
                        _named_route = _p
                        break

            if _per_map in _style_map:
                style = _style_map[_per_map]
            else:
                raw_style = str(self.cfg.get("duel", {}).get("route_3v3_style", "") or "").strip()
                style = _style_map.get(raw_style, "")
            resolved = _named_route or resolve_route("3v3", map_name, style, difficulty=difficulty, owner_pref=_owner_pref)
            if resolved is None:
                logger.warning("[跑法] 地图「%s」暂无可用跑法，纯自动战斗。", map_name or "未识别")
                return
            logger.info("[跑法] 识别到地图「%s」，选用 %s。", map_name or "通用", resolved.name)
            route_name = resolved.name
        path = routes_dir() / route_name
        if not path.exists():
            logger.warning("[跑法] 路线不存在：%s，纯自动战斗。", route_name)
            return
        try:
            route = Route.load(path)
        except Exception as exc:
            logger.warning("[跑法] 路线读取失败（%s），纯自动战斗。", exc)
            return
        if route.is_template:
            logger.warning("[跑法] 「%s」还是模板未录制，纯自动战斗。", route.name)
            return
        import time as _time

        deadline = _time.time() + 30
        combat_started_at = None
        while _time.time() < deadline:
            self.nav.check_control()
            capture_started_at = _time.monotonic()
            img = self.nav.adb.screencap_fast()
            capture_finished_at = _time.monotonic()
            if self.combat._looks_like_active_combat_hud(img):
                combat_started_at = (capture_started_at + capture_finished_at) / 2
                break
            self.nav.sleep(0.5)
        else:
            return

        def should_stop() -> str:
            self.nav.check_control()
            frame = self.nav.adb.screencap_fast()
            if route.stop_on_boss and self.combat.has_boss_hp_bar(frame):
                return "boss"
            if not self.combat._looks_like_active_combat_hud(frame):
                return "settlement"
            return ""

        RoutePlayer(
            route,
            tap=lambda x, y: self.nav.adb.tap(x, y, jitter=2, delay_after=0.0),
            swipe=lambda x, y, x2, y2, d: self.nav.adb.swipe(x, y, x2, y2, duration_ms=d),
            should_stop=should_stop,
            touch_frame=self.nav.adb.inject_touch_frame,
            release_touches=self.nav.adb.release_route_touches,
        ).play(t0=combat_started_at)

    @staticmethod
    def parse_reputation(text: str, today: str) -> dict:
        """Parse 信誉分 panel OCR: score + today's match rows.

        Rows look like: 匹配赛 12-16 17:27 +0 +105 正常比赛结算
        消极 rows carry 消极比赛 in the reason column.
        """
        flat = (text or "").replace(" ", "")
        score = None
        m = re.search(r"信誉分[:：]?(\d+)", flat)
        if m:
            score = int(m.group(1))
        rows = []
        for m in re.finditer(r"(匹配赛|排位赛)(\d{2}-\d{2})(\d{2}:\d{2})([+-]?\d+)([+-]?\d+)(正常比赛结算|消极比赛)", flat):
            if m.group(2) == today:
                rows.append({
                    "type": m.group(1), "date": m.group(2), "time": m.group(3),
                    "score_delta": int(m.group(4)), "exp_delta": int(m.group(5)),
                    "reason": m.group(6),
                })
        return {
            "score": score,
            "today_matches": len(rows),
            "today_passive": sum(1 for r in rows if "消极" in r["reason"]),
            "today_score_delta": sum(r["score_delta"] for r in rows),
            "rows": rows,
        }

    def _record_reputation(self) -> dict:
        """Open 信誉分 panel if reachable, parse + persist today's record."""
        if not self._tap_top_icon("个人数据"):
            return {}
        img = self.nav.capture(check_drift=False)
        self.nav.tap_text(["信誉分"], roi=(400, 80, 1000, 220), wait=1.2, img=img, check_drift=False)
        panel = self.nav.capture(check_drift=False)
        rep = self.parse_reputation(
            self.nav.vision.read_text_concat(panel), datetime.now().strftime("%m-%d"))
        self.nav.tap(1005, 135, wait=0.8, check_drift=False)  # panel X
        if rep.get("score") is not None:
            logger.info(
                "[3V3信誉] 信誉分 %s，今日 %d 场，消极 %d 场，信誉分变化 %+d。",
                rep["score"], rep["today_matches"], rep["today_passive"], rep["today_score_delta"])
            try:
                import json as _json
                log_base = Path(getattr(self.nav, "log_dir", None) or "logs")
                log_path = log_base / "3v3_reputation.json"
                log_path.parent.mkdir(parents=True, exist_ok=True)
                history = []
                if log_path.exists():
                    history = _json.loads(log_path.read_text(encoding="utf-8"))
                history.append({"date": datetime.now().strftime("%Y-%m-%d %H:%M"), **rep})
                log_path.write_text(_json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception as exc:
                logger.warning("[3V3信誉] 记录保存失败：%s", exc)
        return rep

    def run(self) -> TaskResult:
        m3 = self.cfg.get("duel", {}).get("mode_3v3", {})
        if not self.nav.enter_or_reuse_hub("duel", wait=1.5, expected_pages={"duel", "mode_3v3"}):
            return TaskResult(self.display_name, "error", "无法进入决斗场")
        img = self.nav.capture()
        if not self._is_3v3_main(img):
            # On the duel hub: tap the 3V3 card centre (~785,400) and VERIFY
            # entry. NOTE (2026-12-21 live): the card AND main screen show
            # 「下次开启时间12:00~00:00」even while open — that text alone must
            # NOT be treated as closed; only failed entry + that text = closed.
            entered = False
            for _attempt in range(2):
                cur_d = self.nav.capture(check_drift=False)
                c3 = self.nav.vision.find_text(cur_d, ["3V3", "3v3"], roi=(460, 90, 1180, 680))
                if c3 is not None:
                    self.nav.tap(c3.cx, min(460, max(260, c3.cy + 160)), wait=2.0)
                else:
                    self.nav.tap(785, 400, wait=2.0)
                self.nav.dismiss_reward_popups(2)
                img = self.nav.capture(check_drift=False)
                if self._is_3v3_main(img):
                    entered = True
                    break
            if not entered and "下次开启时间" in self.nav.vision.read_text_concat(
                    img, roi=(540, 480, 1020, 708)):
                self.nav.exit_to_hub_or_home("duel", self.stay_in_hub)
                return TaskResult(self.display_name, "ok", "3V3当前未开放（点击未进入且显示下次开启时间），跳过")
            if not entered:
                logger.warning("[3V3] 点击3V3卡片后未核验进入3V3主界面，中止（不报领取0项）。")
                self.nav.exit_to_hub_or_home("duel", self.stay_in_hub)
                return TaskResult(self.display_name, "error", "未能进入3V3主界面(未核验)，已中止")
        claimed = 0
        claim_unverified = False
        for cfg_key, icon_label in (("claim_limited", "限定活动"), ("claim_charging", "赛季充电站")):
            if not m3.get(cfg_key, True):
                continue
            if self._tap_top_icon(icon_label):
                claimed += self._claim_rewards_and_chests()
                self.nav.tap(1245, 120, wait=0.8, check_drift=False)  # close panel X
            else:
                claim_unverified = True

        # claim_rewards_only（仅领奖）与 auto_match_enabled 同时开时以仅领奖为准
        claim_only = bool(m3.get("claim_rewards_only", False))
        if not m3.get("auto_match_enabled", False) or claim_only:
            self.nav.exit_to_hub_or_home("duel", self.stay_in_hub)
            status = "partial" if claim_unverified else "ok"
            suffix = "（部分领奖面板未核验打开）" if claim_unverified else ""
            why = "仅领奖模式" if claim_only and m3.get("auto_match_enabled", False) else "未开启自动匹配"
            return TaskResult(self.display_name, status, f"3V3奖励/宝箱领取 {claimed} 项（{why}）{suffix}")

        card_note = self._ensure_card_group(m3)
        logger.info("[3V3] %s；跑图设备=%s", card_note, self._device_profile())
        task_count = self.parse_task_count(m3.get("task_count", "5"))
        limit_min = self.parse_time_limit_minutes(m3.get("time_limit", "90分钟"))
        import time as _time
        deadline = _time.time() + limit_min * 60 if limit_min > 0 else None
        try:
            max_matches = max(1, min(20, int(m3.get("max_matches", 8))))
        except (TypeError, ValueError):
            max_matches = 8
        played = 0
        while played < max_matches:
            if deadline is not None and _time.time() >= deadline:
                logger.info("[3V3每日] 已达任务限时%d分钟，停止匹配。", limit_min)
                break
            progress = self._read_daily_progress()
            if progress:
                logger.info("[3V3每日] 当前进度 %s", progress)
                if self.daily_target_met(progress, task_count):
                    break
            if not self._play_one_match():
                logger.warning("[3V3每日] 未能进入匹配模式，停止循环。")
                break
            played += 1
            claimed += self._claim_rewards_and_chests()
        progress = self._read_daily_progress()
        done = self.daily_target_met(progress, task_count) if progress else False
        rep = self._record_reputation()
        rep_txt = ""
        if rep.get("score") is not None:
            rep_txt = (f"；信誉分{rep['score']}，今日共{rep['today_matches']}场，"
                       f"消极{rep['today_passive']}场，信誉变化{rep['today_score_delta']:+d}")
        self.nav.exit_to_hub_or_home("duel", self.stay_in_hub)
        # Empty progress = unread (None-like): never report 已打完.
        status = "ok" if (done and not claim_unverified) else "partial"
        progress_txt = "已全部完成" if done else (f"未全满 {progress}" if progress else "进度未核验")
        return TaskResult(
            self.display_name, status,
            f"3V3打了{played}场，领奖/宝箱{claimed}项，每日任务{progress_txt}（目标{task_count}条）；{card_note}{rep_txt}",
        )
