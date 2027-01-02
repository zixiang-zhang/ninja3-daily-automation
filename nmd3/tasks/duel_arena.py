"""Duel & Arena daily tasks: Settlement, Weekly Challenge, Boss Lady Quiz (Full DB + Self-Learning), optional Cat Lottery, Arena Run, 3V3 Rewards."""

from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime, timezone, timedelta
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from nmd3.tasks.base import BaseTask, TaskResult, read_zones_safe
from nmd3.core.navigator import (
    ClanWarPreemptError,
    GameNavigator,
    KickedOfflineError,
    StopRequested,
    arena_rank_rise_text,
    arena_settlement_lockout_text,
    handle_arena_rank_rise,
    handle_arena_weekly_settle,
)

logger = logging.getLogger("nmd3.tasks.duel")


class ArenaDailyTask(BaseTask):
    task_id = "arena_daily"
    display_name = "竞技场一站式(结算/问答/清周常跑图)"
    hub_key = "duel"
    idempotent = False

    @staticmethod
    def rank_reward_window(now=None) -> bool:
        """The game uses Beijing time: leaderboard grants at 21:00, reset at 05:00."""
        cn = timezone(timedelta(hours=8))
        now = datetime.now(cn) if now is None else (now.astimezone(cn) if now.tzinfo else now.replace(tzinfo=cn))
        return now.hour >= 21 or now.hour < 5

    @staticmethod
    def rank_reward_claimed_text(text: str) -> bool:
        """Recognize either explicit 「已领取」 OR the real post-claim 16~24h countdown to tomorrow's 21:00 grant
        (live-verified 2026-12-30 on Arena lobby: 「当前排名奖励 x 1330 21小时23分」 right after claiming!).
        Daytime countdowns (<16h, e.g. 2小时15分) or 「点击领取」 return False."""
        t = (text or "").replace(" ", "")
        if "点击领取" in t or "可领取" in t:
            return False
        if re.search(r"当前排名奖励.{0,32}(?:今日已领取|已领取|己领取)", t):
            return True
        m = re.search(r"当前排名奖励.{0,32}?(?<!\d)(\d{1,2})\s*小时", text or "")
        return bool(m and 16 <= int(m.group(1)) <= 24 and not any(w in t for w in ("可领取", "点击领取")))

    def _checkpoint_can_skip(self,record):
        if not super()._checkpoint_can_skip(record):return False
        a=self.cfg.get("duel",{}).get("arena",{})
        summary=record.get("summary","")
        if (a.get("claim_daily_rank_reward", True) and self.rank_reward_window()
                and not any(k in summary for k in ("已领排行榜奖励", "排行榜奖励今日已领(已核验)"))):
            # The narrow evening hook records its own verified reward. Once it
            # is done, a daytime checkpoint remains valid without reentering.
            rank = self._checkpoint_store().get_record("_scheduled_arena_rank_reward", day=self._game_day())
            if not rank or not any(k in rank.get("summary", "") for k in ("已领排行榜奖励", "排行榜奖励今日已领(已核验)")):
                return False
        if a.get("cat_lottery_claim_chests",False) and not any(k in summary for k in ("已领累计箱(已核验","累计箱已无待领(按钮已灰置)")):
            return False
        if a.get("cat_lottery_enabled",False) and "竞技币已抽完" not in summary:return False
        if a.get("boss_lady_quiz",True) and not any(k in summary for k in ("问答已全部答完", "今日问答已答完", "今日问答已核验全部答完", "老板娘问答已全部")):
            return False
        if a.get("weekly_auto_run",True) and not any(k in summary for k in ("3/3", "周常挑战已全完成", "本周周常已满")):
            return False
        return True

    squad_key = "arena_slot"

    def required_squad_slot(self) -> int:
        arena = self.cfg.get("duel", {}).get("arena", {})
        if arena.get("first_group_entry", True) or arena.get("run_until_weekly_done", True):
            return super().required_squad_slot()
        return 0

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
        "今日答题已完成",
        "今日问答已完成",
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
    def is_verified_arena_lobby(cls, img: np.ndarray, vision) -> bool:
        """Require independent lobby text, never a transient page label alone."""
        txt = vision.read_text_concat(img, roi=(0, 0, 1275, 718)) or ""
        if arena_rank_rise_text(txt) or any(k in txt for k in ("选择忍者接力", "本局获得宝箱", "点击任意", "挑战结束",
                                  "分享和收藏", "开始游戏", "确认进组", "备战道具")):
            return False
        in_group = any(k in txt for k in ("组别榜", "好友榜", "周常挑战", "当前排名奖励", "距离奖杯结算"))
        pre_group = any(k in txt for k in ("忍王之旅", "参加小组赛", "未进组", "尚未进组"))
        chrome = any(k in txt for k in ("经典模式", "疾风模式", "老板娘问答", "竞技商店", "经典 模式", "得分翻倍"))
        return (in_group or pre_group) and chrome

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
                        if any(ok in band_txt for ok in ("排名奖励", "当前排名")):
                            return (793, (y1 + y2) // 2)

        # Fallback: full-leaderboard OCR search (excluding claimed / countdown text)
        boxes = vision.find_all_text(img, ["现在点击领取", "点击领取", "领取", "结算"], roi=(145, 190, 880, 645))
        for b in boxes:
            if not re.search(r"\d+\s*(?:小时|分钟|分|秒)", b.text) and not any(
                bad in b.text for bad in ("已领取", "己领取", "距离", "小时", "分钟", "不可领取", "未领取")
            ):
                row_txt = vision.read_text_concat(img, roi=(145,max(190,b.cy-35),880,min(645,b.cy+35))) or ""
                if any(k in row_txt for k in ("当前排名", "排名奖励")) and not any(k in row_txt for k in ("已领取", "己领取", "距离领取")):
                    return (b.cx, b.cy)
        return None

    def _is_quiz_done_screen(self, img, bubble_txt: str) -> bool:
        # 开始页同样显示本周累计答对，选项暂时为空也不能证明今日完成。
        if self._parse_question_number(bubble_txt) or any(k in bubble_txt for k in ("准备好了", "开始答题", "进入问答")):
            return False
        return any(k in bubble_txt for k in self.QUIZ_DONE_KEYWORDS)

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
        last_bubble_norm: str = ""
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
            cur_bubble_norm = self._normalize_quiz_question(bubble_txt)
            same_q = (
                (q_num is not None and last_q_num is not None and q_num == last_q_num)
                or (q_num is None and bool(last_bubble_norm) and cur_bubble_norm == last_bubble_norm)
            )
            if same_q:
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
            if cur_bubble_norm:
                last_bubble_norm = cur_bubble_norm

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
                # Inference: ONLY when ALL 3 option texts were read cleanly (non-empty) — prevents a missed
                # OCR option from mis-eliminating the wrong choice and poisoning quiz_learned.json!
                if correct_txt is None and wrong_txt and len(opt_texts) >= 3 and all(bool(t and t.strip()) for t in opt_texts):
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
            except (StopRequested, KickedOfflineError, ClanWarPreemptError):
                raise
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
        if _is_in_quiz(chest_img):
            for _ in range(6):
                if not _is_in_quiz(chest_img):
                    break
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
        fail_chest_note = f"，{len(failed_slots)}个发光宝箱未领(未核验)" if failed_slots else ""
        if verified_done and not failed_slots:
            if answered > 0:
                tot = f"/{total_expected}" if total_expected else ""
                return f"问答已全部答完并核验(本次答{answered}{tot}题{learn_note}{chest_note})", True
            return f"今日问答已核验全部答完{chest_note}", True
        return f"问答未核验全部完成(本次答{answered}题{learn_note}{chest_note}{fail_chest_note})", False

    @staticmethod
    def _cat_chest_button_disabled(img, box, vision) -> bool:
        """Actual disabled gold button remains saturated (S≈168) but dark (V≈97).
        Require the verified text/geometry and a dark interior with no red dot.
        Unknown or bright states are not deemed claimed.
        """
        if box is None or not (1100 <= box.cx <= 1260 and 540 <= box.cy <= 610):
            return False
        roi = (max(1100, box.x1-15), max(545,box.y1-8), min(1267,box.x2+15), min(603,box.y2+8))
        patch = img[roi[1]:roi[3],roi[0]:roi[2]]
        if patch.size == 0:
            return False
        hsv = cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)
        values = hsv[:,:,2]
        gold=((hsv[:,:,0]>=12)&(hsv[:,:,0]<=40)&(hsv[:,:,1]>=65)&(values>=35))
        return (float(gold.mean())>.45 and float(np.percentile(values,90))<125
                and hasattr(vision,"has_red_dot") and not vision.has_red_dot(img,roi))

    def _do_cat_lottery(self, claim_chests: bool, draw_enabled: bool = True) -> str:
        """竞技场商店猫猫抽奖: 200币抽1次 / 1000币抽5次；支持仅领累计宝箱(draw_enabled=False)。
        Only spends coins when draw_enabled=True (user explicitly enabled 猫猫抽奖)."""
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
            txt = (self.nav.vision.read_text_concat(frame, roi=(1000, 650, 1220, 718)) or "").replace(",", "").replace("，", "")
            m_wan = re.search(r"(\d+(?:\.\d+)?)\s*万", txt)
            if m_wan:
                return int(float(m_wan.group(1)) * 10000)
            m = re.search(r"(\d+)", txt)
            return int(m.group(1)) if m else -1

        coins = read_coins(img)
        done = 0
        wan_same_streak = 0
        if draw_enabled:
            # Spend ALL arena coins (user choice 2026-12-17): draw until the
            # balance is verified < 200. Prefer 1000-coin 抽5次, fall back to
            # 200-coin 抽1次. Accept any verified coin drop (handles coin rebates!),
            # and tolerate rounded '万' displays (>=100000) when reward popup is confirmed!
            logger.info("[猫猫抽奖] 按用户要求抽光竞技币（余额核验<200才算抽完）。")
            for _ in range(60):
                if coins < 200:
                    if coins >= 0:
                        logger.info("[猫猫抽奖] 竞技币已抽完（剩余%d，不足200）。", coins)
                    break
                btn = None
                cost, label = 200, "抽1次"
                if coins >= 1000:
                    btn = self.nav.vision.find_text(img, ["抽5次"], roi=(840, 340, 1220, 490))
                    if btn is not None:
                        cost, label = 1000, "抽5次"
                if btn is None:
                    btn = self.nav.vision.find_text(img, ["抽1次"], roi=(840, 250, 1220, 385))
                    cost, label = 200, "抽1次"
                if btn is None:
                    logger.warning("[猫猫抽奖] 未定位到「抽5次/抽1次」按钮，停止盲点。")
                    break
                tap_xy = (btn.cx, btn.cy)
                before = coins
                self.nav.tap(tap_xy[0], tap_xy[1], wait=2.2)
                img = self.nav.capture()
                coins = read_coins(img)
                dismissed_any = False
                for _settle in range(6):
                    if coins >= 0 and self.nav.vision.has_text(img, ["抽5次", "抽1次"], roi=(860, 260, 1200, 480)):
                        break
                    if self.nav.dismiss_reward_popups(2):
                        dismissed_any = True
                    if self.nav.tap_text(["确定", "确认"], roi=(100, 540, 700, 718), wait=0.9, img=img, check_drift=False):
                        dismissed_any = True
                    else:
                        self.nav.sleep(0.8)
                    img = self.nav.capture()
                    coins = read_coins(img)
                if 0 <= coins < before:
                    wan_same_streak = 0
                    done += 5 if cost == 1000 else 1
                    logger.info("[猫猫抽奖] %s完成，竞技币 %d -> %d（累计抽%d次）。", label, before, coins, done)
                elif coins == before and coins >= 100000 and dismissed_any and wan_same_streak < 10:
                    wan_same_streak += 1
                    done += 5 if cost == 1000 else 1
                    logger.info("[猫猫抽奖] %s完成（大额万位四舍五入显示仍为 %d，已核验领奖弹窗，累计抽%d次）。", label, coins, done)
                elif coins == before:
                    logger.warning("[猫猫抽奖] 点击%s后竞技币未减少（%d），停止以免误点。", label, coins)
                    break
                else:
                    logger.warning("[猫猫抽奖] 币读数异常 %d -> %d，停止抽奖。", before, coins)
                    break

        chest_msg = ""
        if claim_chests:
            img = self.nav.capture()
            claim_roi = (1050,520,1270,640)
            claim_btn = self.nav.vision.find_text(img,["一键领取"],roi=claim_roi)
            if self._cat_chest_button_disabled(img,claim_btn,self.nav.vision):
                chest_msg = "；累计箱已无待领(按钮已灰置)"
            elif claim_btn:
                self.nav.tap(claim_btn.cx,claim_btn.cy,wait=1.2)
                dismissed_c = int(self.nav.dismiss_reward_popups(2) or 0)
                for _ in range(3):
                    after_c = self.nav.capture()
                    still_btn = self.nav.vision.find_text(after_c,["一键领取"],roi=claim_roi)
                    if self._cat_chest_button_disabled(after_c,still_btn,self.nav.vision):
                        chest_msg = "；已领累计箱(已核验灰置)"
                        break
                    # Verify the shop page before treating a disappeared button as evidence.
                    shop_visible = self.nav.vision.has_text(after_c,["抽1次","抽5次"],roi=(860,260,1200,480))
                    if dismissed_c > 0 and shop_visible:
                        chest_msg = "；已领累计箱(已核验弹窗)"
                        break
                    if still_btn is None and shop_visible:
                        chest_msg = "；已领累计箱(已核验)"
                        break
                    self.nav.sleep(.6)
                if not chest_msg:
                    chest_msg = "；累计箱一键领取后按钮仍在(未核验)"
            else:
                chest_msg = "；累计箱无可领入口(未核验)"

        # Back to Arena lobby and STRICTLY verify we exited 竞技商店 (prevents stale shop/loading frame leaking to Step 5!)
        for _ in range(4):
            self.nav.tap(60, 52, wait=1.2, check_drift=False)
            cur_back = self.nav.capture(check_drift=False)
            if self.nav.detect_page(cur_back) == "arena" or self.nav.vision.has_text(
                cur_back, ["周常挑战", "经典模式", "组别榜", "距离奖杯结算"], roi=(0, 50, 1280, 718)
            ):
                break
        if not draw_enabled:
            return f"竞技商店累计箱检查完成{chest_msg}"
        # Only a readable balance < 200 proves the coins are spent. An
        # unreadable balance (-1), a no-drop/anomaly stop, or exhausting
        # the 60-round cap with >= 200 left is 未核验, never 已抽完.
        if 0 <= coins < 200:
            return f"猫猫抽奖共{done}次，竞技币已抽完(剩余{coins}){chest_msg}"
        logger.warning("[猫猫抽奖] 未抽完或余额未核验（剩余=%s，已抽%d次），标未核验。", coins if coins >= 0 else "读不到", done)
        return f"猫猫抽奖共{done}次，竞技币未抽完/余额未核验(剩余{coins if coins >= 0 else '读不到'})(未核验){chest_msg}"

    @classmethod
    def _weekly_bulk_claim_available(cls, img, vision) -> bool:
        # Real one-click button is above the rows, not inside reward icons.
        patch = img[132:162, 1125:1225]
        if not patch.size:
            return False
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        if float(((hsv[:,:,0]>=12)&(hsv[:,:,0]<=43)&(hsv[:,:,1]>=110)&(hsv[:,:,2]>=200)).mean()) <= .48:
            return False
        txt = vision.read_text_concat(img, roi=(1105,120,1254,170)) or ""
        if "键领取" in txt.replace(" ", ""):
            return True
        match = getattr(vision,"match_template",None)
        return bool(match and match(img,"arena_weekly_bulk_claim",roi=(1105,120,1254,170),threshold=.83))

    @classmethod
    def inspect_weekly_challenges(cls, img: np.ndarray, vision) -> Tuple[int, List[int], List[str]]:
        """Terminal red stamps are distinct from full but unclaimed tier progress."""
        completed = 0
        claimable_ys: List[int] = []
        incomplete: List[str] = []
        for idx,(y1,y2) in enumerate(cls.WEEKLY_ROW_BANDS):
            patch = img[y1:y2,1115:1255]
            red_px = 0
            if patch.size:
                hsv=cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)
                red_px=int((((hsv[:,:,0]<=10)|(hsv[:,:,0]>=170))&(hsv[:,:,1]>=120)&(hsv[:,:,2]>=130)).sum())
            if red_px>=900:
                completed+=1
                continue
            right=vision.read_text_concat(img,roi=(1140,y1,1260,y2)) or ""
            if ("已领取" in right or "已完成" in right) and "未完成" not in right:
                completed+=1
                continue
            left=vision.read_text_concat(img,roi=(899,y1,1135,y2)) or ""
            ratios=re.findall(r"(\d+)\s*[/／]\s*(\d+)",left)
            ratio=next(((int(a),int(b)) for a,b in reversed(ratios) if int(b)>0),None)
            bar=img[y2-16:y2-9,912:1128]
            fill=0.
            if bar.size:
                hsv=cv2.cvtColor(bar,cv2.COLOR_BGR2HSV)
                gold=((hsv[:,:,0]>=12)&(hsv[:,:,0]<=43)&(hsv[:,:,1]>=100)&(hsv[:,:,2]>=160))
                fill=float((gold.mean(axis=0)>.45).mean())
            if (ratio and ratio[0]>=ratio[1]) or fill>=.94 or (
                    any(k in right for k in ("领取","可领")) and "未完成" not in right):
                claimable_ys.append((y1+y2)//2)
                continue
            title=left[:36] or f"周常{idx+1}"
            if ratio is not None:
                title+=f" [{ratio[0]}/{ratio[1]}]"
            elif fill>=.02 or "未完成" in right or "未完成" in left:
                title+=f" [进度条{int(fill*100)}%]"
            else:
                title+="（进度未核验）"
            incomplete.append(title)
        return completed,claimable_ys,incomplete

    @staticmethod
    def _weekly_progress_key(done, incomplete):
        # Ignore OCR spelling/spacing wobble. Compare actual counters or
        # visual progress in coarse 5% buckets, ordered by the visible rows.
        counters = []
        for row in incomplete:
            ratios = re.findall(r"(\d+)\s*[/／]\s*(\d+)", row)
            if ratios:
                counters.append(tuple(map(int, ratios[-1])))
            else:
                bar = re.search(r"进度条(\d+)%", row)
                counters.append(("bar", int(bar.group(1)) // 5) if bar else ("unknown",))
        return done, tuple(counters)

    def _weekly_claim_key(self, img, done, pending, incomplete, bulk):
        # Pending rows are omitted from incomplete; retain their tier target
        # so successive fully-completed tiers (4/4 -> 6/6) remain distinct.
        tiers = []
        for y in pending:
            band = next(((a,b) for a,b in self.WEEKLY_ROW_BANDS if a <= y < b), None)
            if band is None:
                continue
            text = self.nav.vision.read_text_concat(img,roi=(899,band[0],1135,band[1])) or ""
            ratios = re.findall(r"(\d+)\s*[/／]\s*(\d+)",text)
            tiers.append((y, tuple(map(int, ratios[-1])) if ratios else ("unknown",)))
        return self._weekly_progress_key(done,incomplete),tuple(tiers),bulk

    def _claim_weekly_panel_rewards(self, initial_img=None) -> Tuple[int,int,List[str]]:
        """Claim bulk reward first; verify newly unlocked tiers before running."""
        claimed=0
        cur=initial_img if initial_img is not None else self.nav.capture()
        seen = set()
        while True:
            if not self.is_verified_arena_lobby(cur,self.nav.vision):
                self.nav.sleep(.5)
                cur=self.nav.capture()
                if not self.is_verified_arena_lobby(cur,self.nav.vision):
                    return claimed,0,["竞技场周常大厅未核验"]
            done,pending,incomplete=self.inspect_weekly_challenges(cur,self.nav.vision)
            bulk=self._weekly_bulk_claim_available(cur,self.nav.vision)
            key=self._weekly_claim_key(cur,done,pending,incomplete,bulk)
            if key in seen:
                return claimed,done,incomplete+["领奖状态重复（未核验）"]
            seen.add(key)
            if not any("未核验" in t for t in incomplete):
                self.note_progress("arena_weekly",key)
            if bulk:
                logger.info("[竞技场周常] 顶部一键领取可用，优先领奖并复查下一档。")
                self.nav.tap(1180,146,wait=1.0,check_drift=False)
            elif pending:
                box=self.nav.vision.find_text(cur,"领取",roi=(1140,170,1260,450))
                if box is None or any(k in box.text for k in ("已领取","未领取","已完成","前往")):
                    return claimed,done,incomplete+["存在满档奖励但领取入口未核验"]
                self.nav.tap(box.cx,box.cy,wait=1.0,check_drift=False)
            else:
                return claimed,done,incomplete
            self.nav.dismiss_reward_popups(3)
            after=self.nav.capture()
            if not self.is_verified_arena_lobby(after,self.nav.vision):
                return claimed,done,["领奖后大厅未核验"]
            nd,npending,ni=self.inspect_weekly_challenges(after,self.nav.vision)
            nb=self._weekly_bulk_claim_available(after,self.nav.vision)
            if self._weekly_claim_key(after,nd,npending,ni,nb)==key:
                return claimed,nd,ni+["一键领取后无状态进展（未核验）"]
            claimed+=1
            logger.info("[竞技场周常] 领取核验：终档 %d/3，待领%d项，未满=%s",nd,len(npending),ni)
            cur=after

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
            # Check bottom settlement status strip before tapping classic/gale mode:
            # during pre-settlement freeze ('排位结算中 / 封榜'), no new runs can start!
            settle_bar_txt = nav.vision.read_text_concat(cur_lobby, roi=(120, 615, 920, 718)) or ""
            if arena_settlement_lockout_text(settle_bar_txt):
                logger.info("[竞技场] 底部状态栏显示排位结算/封榜中(%s)，暂不开跑！", settle_bar_txt[:40])
                return "settlement_lockout"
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
            if arena_settlement_lockout_text(mid_txt):
                logger.info("[竞技场] 点击模式后检测到排位结算/封榜禁入提示(%s)，暂不开跑！", mid_txt[:45])
                if not nav.vision.has_paid_currency(prep, (300, 420, 980, 680), is_price_strip=False):
                    nav.tap_text(["确定", "知道了", "关闭"], roi=(320, 440, 960, 660), wait=0.8, img=prep, check_drift=False)
                return "settlement_lockout"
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
        if arena_settlement_lockout_text(after_s_txt):
            logger.info("[竞技场] 开始游戏时检测到排位结算/封榜禁入(%s)，安全退出备战页！", after_s_txt[:45])
            if not nav.vision.has_paid_currency(after_start, (300, 420, 980, 660), is_price_strip=False):
                nav.tap_text(["确定", "知道了", "关闭"], roi=(320, 440, 960, 640), wait=0.8, img=after_start, check_drift=False)
            nav.tap(60, 52, wait=1.1, check_drift=False)
            return "settlement_lockout"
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
        # The classifier can briefly say arena before the score / chest overlay renders.
        # Require two fresh confirmed lobby frames; a Home frame is not a completed Arena run.
        stable = 0
        for _ in range(18):
            back_img = nav.capture(check_drift=False)
            pg_back = nav.detect_page(back_img)
            if pg_back == "arena" and ArenaDailyTask.is_verified_arena_lobby(back_img, nav.vision):
                stable += 1
                if stable >= 2:
                    return "ok" if settled else "timeout"
                nav.sleep(1.0)
                continue
            stable = 0
            b_txt = read_zones_safe(nav.vision, back_img, ((0, 20, 1275, 245), (260, 220, 1020, 560), (0, 520, 1275, 718)))
            rank_result=handle_arena_rank_rise(nav,back_img,b_txt)
            if rank_result is not None:
                if not rank_result:nav.sleep(.5)
                continue
            if pg_back == "home":
                break
            if any(k in b_txt for k in ("载入中", "加载中", "连接中")):
                nav.sleep(1.0)
                continue
            if "本局获得宝箱" in b_txt:
                nav.tap(640, 595, wait=1.3, check_drift=False)
                continue
            if "分享和收藏" in b_txt or (any(k in b_txt for k in ("最高分","本轮最佳")) and "距离" in b_txt):
                nav.tap(1065, 658, wait=1.3, check_drift=False)
                continue
            if any(k in b_txt for k in ("选择忍者接力", "挑战结束", "点击任意", "恭喜获得")):
                if "选择忍者接力" in b_txt:
                    nav.tap_text(["跳过"], roi=(420, 580, 860, 718), wait=1.3, img=back_img, check_drift=False)
                elif "点击任意" in b_txt:
                    nav.tap(640, 665, wait=1.3, check_drift=False)
                else:
                    nav.dismiss_reward_popups(2)
                continue
            # No blind click on an indistinct frame, particularly after a paid/relay dialog.
            nav.sleep(1.0)
        logger.warning("[%s] 结算后未核验稳定竞技场大厅，禁止继续问答/周常。", run_label)
        nav.save_shot(back_img, "arena_settlement_unverified", subfolder="errors")
        return "unverified_settlement"

    def _run_one_arena_match(
        self, a_cfg: dict, difficulty: str, run_label: str, priority_ult: bool = False
    ) -> str:
        """The match has its own settlement timeout; verified progress renews the global inactivity watchdog."""
        return self.run_single_arena_match(
            self.nav,
            self.combat,
            a_cfg,
            difficulty,
            run_label,
            priority_ult=priority_ult,
        )

    def _enter_arena_lobby(self):
        """Shared entry only, no squad change or battle; returns frame, group hint and failure reason."""
        if not self.nav.enter_or_reuse_hub(
            "duel", wait=1.5, expected_pages={"duel", "arena", "arena_quiz", "arena_shop", "arena_weekly_settle", "reward_modal"}
        ):
            return None, False, "无法进入决斗场"

        # OCR-locate 竞技场 on Duel Hub (also check if Duel card already shows 当前排名第X名 -> already in group!)
        duel_hint_in_group = False
        entered_arena = False
        img = None
        for _attempt in range(2):
            duel_img = self.nav.capture(check_drift=False)
            duel_page = self.nav.detect_page(duel_img)
            if duel_page == "arena" and self.is_verified_arena_lobby(duel_img, self.nav.vision):
                img = duel_img
                entered_arena = True
                break
            if duel_page == "arena_weekly_settle" or handle_arena_weekly_settle(self.nav, duel_img) is True:
                logger.info("[竞技场一站式] 进入前发现每周结算弹窗，已点击确定继续...")
                self.nav.sleep(1.0)
                continue
            if duel_page != "duel":
                # An unrendered Arena or combat frame must not receive a second card tap.
                self.nav.sleep(1.0)
                continue
            arena_card_txt = self.nav.vision.read_text_concat(duel_img, roi=(210, 480, 600, 705)) or ""
            if arena_settlement_lockout_text(arena_card_txt):
                logger.info("[竞技场一站式] 决斗场卡片显示排位结算/封榜中(%s)，暂不可进入，待结算结束后重试。", arena_card_txt[:40])
                return None, False, "竞技场排位结算/封榜中，暂不可进入，待结算结束后重试"
            duel_txt = self.nav.vision.read_text_concat(duel_img, roi=(140, 100, 1180, 700))
            if re.search(r"当前排名\s*第\s*\d+", duel_txt):
                duel_hint_in_group = True
            # Actual first card is x=283..574; never use an OCR hit outside that card.
            self.nav.tap(430, 335, wait=2.0)
            # Allow weekly settlement modals ('上次成绩' -> '奖杯结算'), optional reward popup,
            # and the ~4.5s new-week transition cutscene to finish cleanly!
            for _ in range(16):
                img = self.nav.capture(check_drift=False)
                page = self.nav.detect_page(img)
                if page == "arena" and self.is_verified_arena_lobby(img, self.nav.vision):
                    entered_arena = True
                    break
                if page == "arena_weekly_settle" or handle_arena_weekly_settle(self.nav, img) is True:
                    logger.info("[竞技场一站式] 已确认竞技场每周结算弹窗，等待进入新一周竞技场大厅...")
                    self.nav.sleep(0.8)
                    continue
                if page == "reward_modal":
                    self.nav.dismiss_reward_popups(2)
                elif page == "duel":
                    lock_txt = self.nav.vision.read_text_concat(img, roi=(200, 180, 1080, 620)) or ""
                    if arena_settlement_lockout_text(lock_txt):
                        logger.info("[竞技场一站式] 点击竞技场后弹出排位结算/封榜提示(%s)，暂不重试。", lock_txt[:45])
                        if not self.nav.vision.has_paid_currency(img, (300, 420, 980, 660), is_price_strip=False):
                            self.nav.tap_text(["确定", "知道了", "关闭"], roi=(320, 440, 960, 660), wait=0.8, img=img, check_drift=False)
                        return None, duel_hint_in_group, "竞技场排位结算/封榜中，暂不可进入，待结算结束后重试"
                elif page.startswith("combat"):
                    break
                self.nav.sleep(0.8)
            if entered_arena:
                break
            logger.warning("[竞技场一站式] 点击竞技场卡后未核验进页(page=%s)，仅在决斗大厅才允许重试", page)
        if not entered_arena:
            return None, duel_hint_in_group, "未能进入竞技场大厅（进页未核验），已中止未盲点"
        return img, duel_hint_in_group, ""


    def _claim_rank_reward_from_lobby(self, img):
        """Return (fresh frame, specific status, evidence message). Only touches the daily rank reward."""
        evening = self.rank_reward_window()
        waiting = "等待北京时间21:00排行榜奖励"
        if not self.is_verified_arena_lobby(img, self.nav.vision):
            return img, "partial", "排行榜领奖大厅未核验，拒绝点击"
        if self.is_pre_group_splash(img, self.nav.vision):
            return img, "partial", "本周尚未进组，排行榜奖励未核验（不自动组队/跑图）"
        def already_claimed(frame):
            rank_board = self.nav.vision.read_text_concat(frame, roi=(130,185,880,640)) or ""
            return self.rank_reward_claimed_text(rank_board)
        # The arena frame and weekly quests can render before the leaderboard.
        # Re-read once without tapping or relying on the previous frame's controls.
        for scan in range(2):
            if evening and already_claimed(img):
                return img, "already", "排行榜奖励今日已领(已核验)"
            rank_xy = self.find_daily_rank_reward_bar(img, self.nav.vision)
            if rank_xy is not None:
                break
            if scan:
                if not evening:
                    return img, "wait", waiting
                return img, "partial", "北京时间领奖窗口内，排行榜奖励尚未核验已领（待重试）"
            self.nav.sleep(1.0)
            img = self.nav.capture(handle_interrupts=False, check_drift=False)
            if self.rank_reward_window() != evening:
                return img, "wait", "游戏日已刷新，等待下一次北京时间21:00排行榜奖励"
            if not self.is_verified_arena_lobby(img, self.nav.vision) or self.is_pre_group_splash(img, self.nav.vision):
                return img, "partial", "排行榜加载后未能核验竞技场大厅，拒绝点击"
        for _attempt in range(2):
            if self.rank_reward_window() != evening:
                return img, "wait", "游戏日已刷新，等待下一次北京时间21:00排行榜奖励"
            # Confirm the exact same lobby on every initial/retry tap, and do not
            # enter ranked play or paid dialogs even if the OCR locator misfires.
            if not self.is_verified_arena_lobby(img, self.nav.vision):
                break
            if not evening:
                y = rank_xy[1]
                row = self.nav.vision.read_text_concat(img, roi=(145, y-35, 880, y+35)) or ""
                if "当前排名奖励" not in row or "点击领取" not in row or any(
                    k in row for k in ("小时", "分钟", "秒", "不可", "已领取", "距离")
                ):
                    return img, "wait", waiting
            roi=(max(0,rank_xy[0]-110),max(0,rank_xy[1]-30),min(1280,rank_xy[0]+110),min(720,rank_xy[1]+30))
            if self.nav.vision.has_paid_currency(img, roi, is_price_strip=False) or not self.nav.vision.is_safe_non_jade_roi(img, roi, strict_no_jade=True):
                return img, "partial", "排行榜奖励按钮付费风险未排除，未点击"
            logger.info("[竞技场排行] 检测到当前排名奖励可领取 (%d,%d)，点击领取",*rank_xy)
            self.nav.tap(rank_xy[0],rank_xy[1],wait=1.2)
            after_rank = self.nav.capture(handle_interrupts=False,check_drift=False)
            rules_txt = self.nav.vision.read_text_concat(after_rank, roi=(500,120,1120,460)) or ""
            if any(k in rules_txt for k in ("排名奖励规则","晚上9点","根据你的排名发放")):
                self.nav.tap(90,360,wait=.9,check_drift=False)
                img=self.nav.capture(check_drift=False)
                return img, "partial", "北京时间已进入领奖窗口但排行榜仍显示规则/未开放（未核验，待重试）"
            modal = self.nav.vision.read_text_concat(after_rank,roi=(250,120,1030,620)) or ""
            if any(k in modal for k in ("确认购买","是否消耗","购买饭团","饭团不足","充值确认")):
                self.nav.tap_text(["取消","关闭","放弃"], roi=(160,420,900,718), wait=.8,img=after_rank,check_drift=False)
                return self.nav.capture(check_drift=False), "partial", "排行榜奖励出现消耗/购买提示，安全取消"
            # The yellow ranking strip only opens the daily reward confirmation.
            # Verify its exact title, daily-rank prize body and yellow claim button
            # before submitting. Never confuse an offered prize with a receipt.
            claim_roi = (515,540,815,620)
            prize_title = self.nav.vision.read_text_concat(after_rank,roi=(350,0,950,220)) or ""
            prize_button = self.nav.vision.read_text_concat(after_rank,roi=claim_roi) or ""
            is_rank_prize = (
                "排名奖励" in prize_title
                and bool(re.search(r"名排名奖励[！!]?.{0,18}[xX×]\s*\d+", prize_title))
                and bool(re.fullmatch(r"领取\s*[xX×]\s*\d+", prize_button.strip()))
            )
            if is_rank_prize:
                if self.rank_reward_window() != evening:
                    return after_rank, "wait", "游戏日期刷新，未提交排行榜奖励"
                if self.nav.vision.has_paid_currency(after_rank, claim_roi, is_price_strip=False) or not self.nav.vision.is_safe_non_jade_roi(after_rank, claim_roi, strict_no_jade=True):
                    return after_rank, "partial", "排行榜领取按钮付费风险未排除，未点击"
                logger.info("[竞技场奖励] 已核验免费排名奖励弹窗，点击领取")
                self.nav.tap(660,580,wait=1.2,check_drift=False)
                after_rank = self.nav.capture(handle_interrupts=False,check_drift=False)
                modal = self.nav.vision.read_text_concat(after_rank,roi=(250,120,1030,620)) or ""
                if any(k in modal for k in ("确认购买","是否购买","购买后","勾玉不足","充值确认")):
                    self.nav.tap_text(["取消","关闭","返回"], roi=(160,420,900,718), wait=.8,img=after_rank,check_drift=False)
                    return self.nav.capture(check_drift=False), "partial", "排行榜领取出现付费提示，安全取消"
                # Still-open prize modal is not proof of a successful grant.
                if re.fullmatch(r"领取\s*[xX×]\s*\d+", (self.nav.vision.read_text_concat(after_rank,roi=claim_roi) or "").strip()):
                    return after_rank, "partial", "排行榜奖励弹窗未确认领取，请稍后重试"
            reward_title = self.nav.vision.read_text_concat(after_rank,roi=(340,25,940,200)) or ""
            got_reward = any(k in reward_title for k in ("恭喜获得","领取成功","获得奖励"))
            self.nav.dismiss_reward_popups(3)
            img = self.nav.capture(check_drift=False)
            next_xy = self.find_daily_rank_reward_bar(img, self.nav.vision)
            if not evening and self.is_verified_arena_lobby(img, self.nav.vision) and next_xy is None:
                row = self.nav.vision.read_text_concat(img, roi=(145, y-35, 880, y+35)) or ""
                if got_reward or (is_rank_prize and "当前排名奖励" in row and re.search(r"已领取|\d+(?:小时|分|秒)", row)):
                    return img, "claimed", "昨日排行榜奖励已补领(已核验)"
            if evening and self.is_verified_arena_lobby(img,self.nav.vision) and (already_claimed(img) or (got_reward and next_xy is None)):
                return img, "claimed", "已领排行榜奖励"
            if next_xy is None or not self.is_verified_arena_lobby(img,self.nav.vision):
                break
            rank_xy = next_xy
        return img, "partial", "排行榜奖励点击后未核验领取（待重试）"

    def recheck_daily_rewards(self, *, quiz: bool, rank: bool) -> TaskResult:
        """仅复核问答和排行榜。不能复跑匹配、猫猫抽奖或消费。"""
        img, _, error = self._enter_arena_lobby()
        if img is None:
            return TaskResult(self.display_name, "partial", error)
        details = []
        ok = True
        if rank:
            rank_rec = None
            try:
                rank_rec = self._checkpoint_store().get_record("_scheduled_arena_rank_reward", day=self._game_day())
            except Exception:
                pass
            if rank_rec and any(k in rank_rec.get("summary", "") for k in ("已领排行榜奖励", "排行榜奖励今日已领(已核验)")):
                details.append("排行榜奖励今日已领(已核验)")
            else:
                img, status, msg = self._claim_rank_reward_from_lobby(img)
                details.append(msg)
                ok = status != "partial"
        if quiz:
            if not self.is_verified_arena_lobby(img, self.nav.vision):
                return TaskResult(self.display_name, "partial", "大厅未核验，问答未复查", details=details)
            msg, done = self._do_boss_lady_quiz()
            self.nav._arena_quiz_done_day = self._game_day() if done else None
            details.append(msg)
            ok = ok and done
        return TaskResult(self.display_name, "ok" if ok else "partial", "；".join(details), details=details)

    def run_rank_reward_only(self) -> TaskResult:
        """21:00–05:00 Beijing scheduler hook; never runs quiz, lottery, squad changes or matches."""
        a_cfg = self.cfg.get("duel", {}).get("arena", {})
        if not a_cfg.get("enabled", True) or not a_cfg.get("claim_daily_rank_reward", True):
            return TaskResult(self.display_name,"skipped","排行榜每日奖励已关闭")
        if not self.rank_reward_window():
            return TaskResult(self.display_name,"skipped","未到北京时间21:00排行榜领奖时间")
        result_status = "partial"
        msg = "未核验竞技场排行奖励"
        try:
            img, _hint, error = self._enter_arena_lobby()
            if img is None:
                msg = error
            else:
                _fresh, rank_status, msg = self._claim_rank_reward_from_lobby(img)
                result_status = "ok" if rank_status in ("claimed","already") else ("skipped" if rank_status=="wait" else "partial")
        finally:
            self.nav.clear_expected_pages()
            home_ok = self.nav.return_home(max_steps=8)
        details = [msg]
        if not home_ok:
            result_status = "partial"
            details.append("排行领奖收尾未核验返回主界面")
        return TaskResult(self.display_name,result_status,"；".join(details),details=details)

    def run(self) -> TaskResult:
        a_cfg = self.cfg.get("duel", {}).get("arena", {})
        if blocked := self.prepare_squad():
            return blocked
        img, duel_hint_in_group, error = self._enter_arena_lobby()
        if img is None:
            self.nav.exit_to_hub_or_home("duel", self.stay_in_hub)
            return TaskResult(self.display_name,"error",error)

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
                    img = self.nav.capture(check_drift=False)
                    # Clear any post-join group welcome prompt ('加入小组' / '确定') BEFORE verifying lobby!
                    if self.nav.vision.has_text(img, ["确定", "继续"], roi=(320, 440, 960, 680)) and not self.nav.vision.has_text(
                        img, ["组别榜", "周常挑战"], roi=(0, 80, 1265, 520)
                    ):
                        self.nav.tap_text(["确定", "继续"], roi=(320, 440, 960, 680), wait=1.2, img=img, check_drift=False)
                        img = self.nav.capture(check_drift=False)
                    if not self.is_verified_arena_lobby(img, self.nav.vision):
                        self.nav.save_shot(img, "arena_first_group_unverified", subfolder="errors")
                        return TaskResult(self.display_name, "partial", "首次进组结算后大厅未核验，停止后续操作")
                    if self.check_weekly_group_state(img, self.nav.vision) != "in_group":
                        return TaskResult(self.display_name, "partial", "首次进组已结算但分组未核验，停止后续操作")
                    details.append("已完成首次进组跑图x1")
                elif res_fg0 == "settlement_lockout":
                    still_pre_group = True
                    has_unverified = True
                    details.append("竞技场排位结算/封榜中，暂不可开跑，先完成问答/抽奖待结算后重试")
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
                    chk_fg = self.nav.capture(check_drift=False)
                    if not self.is_verified_arena_lobby(chk_fg, self.nav.vision):
                        logger.warning("[竞技场一站式] 首次进组异常后大厅未核验，停止后续子步骤。")
                        return TaskResult(self.display_name, "partial", "；".join(details), details=details)
                    img = chk_fg
                    logger.warning("[竞技场一站式] 本周首次进组未完成(%s)，仅在已核验大厅继续免费子步骤。", res_fg0)

        # Record proven in-group state IMMEDIATELY on initial verified Figure-2 lobby (before Quiz/Cat Lottery!)
        already_in_group = (not still_pre_group) and (
            duel_hint_in_group or (self.check_weekly_group_state(img, self.nav.vision) == "in_group")
        )
        logger.info(
            "[竞技场一站式] 已核验进入竞技场大厅(本周已进组=%s)，开始逐项扫描：排行榜 → 周常挑战 → 老板娘问答 → 周常跑图...",
            already_in_group,
        )

        # Daily rank check shares the dedicated 21:00 scheduler entry.
        if a_cfg.get("claim_daily_rank_reward", True) and not still_pre_group:
            rank_record = self._checkpoint_store().get_record("_scheduled_arena_rank_reward", day=self._game_day())
            if rank_record and any(k in rank_record.get("summary", "") for k in ("已领排行榜奖励", "排行榜奖励今日已领(已核验)")):
                rank_status, rank_msg = "already", "排行榜奖励今日已领(已核验)"
            else:
                img, rank_status, rank_msg = self._claim_rank_reward_from_lobby(img)
            details.append(rank_msg)
            if rank_status in ("claimed", "already"):
                already_in_group = True
            elif rank_status == "partial":
                has_unverified = True

        # 2. Claim completed Weekly Challenge rewards on right panel (900, 170, 1255, 465)
        weekly_checked = False
        weekly_done_now = 0
        weekly_incomplete: List[str] = []
        if a_cfg.get("claim_weekly_challenge", True) and not still_pre_group:
            wc_claimed, weekly_done_now, weekly_incomplete = self._claim_weekly_panel_rewards(initial_img=img)
            weekly_checked = True
            if wc_claimed:
                details.append(f"周常领奖x{wc_claimed}")
            if any("未核验" in t for t in weekly_incomplete) and not a_cfg.get("run_until_weekly_done",True):
                has_unverified = True
                details.append("周常领奖/进度未核验")
            if weekly_done_now >= 3 and not any("未核验" in t for t in weekly_incomplete):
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
                details.append("今日问答已核验全部答完(本轮已核验)")
            else:
                logger.info("[竞技场一站式] ③ 老板娘每日问答：进入核验今日答题进度...")
                quiz_msg, quiz_ok = self._do_boss_lady_quiz()
                logger.info("[竞技场一站式] ③ 老板娘每日问答：%s", quiz_msg)
                details.append(quiz_msg)
                if quiz_ok:
                    setattr(self.nav, "_arena_quiz_done_day", today_key)
                else:
                    has_unverified = True

        # 4. Cat Lottery & Cumulative Chests (supports chests-only mode when draw is unchecked!)
        cat_draw_on = bool(a_cfg.get("cat_lottery_enabled", False))
        cat_chests_on = bool(a_cfg.get("cat_lottery_claim_chests", False))
        if not (cat_draw_on or cat_chests_on):
            logger.info("[竞技场一站式] ④ 竞技商店猫猫抽奖：未勾选，跳过（勾选后抽光竞技币）。")
        else:
            logger.info("[竞技场一站式] ④ 竞技商店猫猫抽奖：开始执行（抽奖=%s，领累计箱=%s）...", cat_draw_on, cat_chests_on)
            cat_msg = self._do_cat_lottery(cat_chests_on, draw_enabled=cat_draw_on)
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
                    elif res_fg == "settlement_lockout":
                        fatal_stop = True
                        stopped_reason = "竞技场排位结算/封榜中，暂不可开跑，待结算结束后重试"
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
                weekly_runs_done = 0
                wc_pre, weekly_done_now, weekly_incomplete = self._claim_weekly_panel_rewards()
                weekly_checked = True
                if wc_pre:
                    details.append(f"周常领奖x{wc_pre}")
                if weekly_done_now >= 3 and not any("未核验" in t for t in weekly_incomplete):
                    logger.info("[竞技场一站式] ⑤ 自动跑图：本周周常已满 3/3，直接跳过不消耗饭团！")
                else:
                    logger.info("[竞技场一站式] ⑤ 自动跑图：周常未满 (%d/3)，持续跑图直至跑满 3/3（饭团不足自动暂退稍后续跑）...", weekly_done_now)
                    stagnant_rounds = 0
                    seen_progress = set()
                    while True:
                        wc_c, weekly_done_now, weekly_incomplete = self._claim_weekly_panel_rewards()
                        if wc_c:
                            details.append(f"周常领奖x{wc_c}")
                        if weekly_done_now >= 3 and not any("未核验" in t for t in weekly_incomplete):
                            break
                        if any("未核验" in t for t in weekly_incomplete) or not weekly_incomplete:
                            fatal_stop = True
                            stopped_reason = "周常领奖/进度未核验，禁止继续盲跑"
                            break
                        progress = self._weekly_progress_key(weekly_done_now, weekly_incomplete)
                        stagnant_rounds = stagnant_rounds + 1 if progress in seen_progress and not wc_c else 0
                        seen_progress.add(progress)
                        self.note_progress("arena_weekly_round",progress)
                        if stagnant_rounds >= 2:
                            fatal_stop = True
                            stopped_reason = "周常连续两局无进展（未核验），停止重复跑图"
                            break
                        priority_ult = any("忍术" in t or "大招" in t for t in weekly_incomplete)
                        logger.info(
                            "[竞技场] 周常进度 %d/3 (未完成: %s%s)，启动第 %d 局自动跑图...",
                            weekly_done_now,
                            "、".join(weekly_incomplete) or "进行中",
                            "，忍术优先" if priority_ult else "",
                            weekly_runs_done + 1,
                        )
                        res_run = self._run_one_arena_match(
                            a_cfg, difficulty, f"竞技场清周常第{weekly_runs_done + 1}局", priority_ult=priority_ult
                        )
                        if res_run == "ok":
                            runs_done += 1
                            weekly_runs_done += 1
                        elif res_run == "settlement_lockout":
                            fatal_stop = True
                            stopped_reason = "竞技场排位结算/封榜中，暂不可开跑，待结算结束后重试"
                            break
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

                    if weekly_runs_done > 0 and not fatal_stop and self.nav.detect_page(self.nav.capture(check_drift=False)) != "home":
                        wc_c2, weekly_done_now, weekly_incomplete = self._claim_weekly_panel_rewards()
                        if wc_c2:
                            details.append(f"周常领奖x{wc_c2}")
                if weekly_done_now >= 3 and not any("未核验" in t for t in weekly_incomplete):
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
    """3V3 Casual Match (匹配模式 ONLY, NEVER 排位):
    Full live-verified lifecycle (2026-12-25):
      1. Enter 3V3 -> dismiss 赛季效果介绍 modal if shown.
      2. Claim 限定活动 (3 tabs) & 赛季充电站 (expand red-dot rows) & 每日任务.
      3. Enter 匹配模式 / 返回队伍 (NEVER 排位) -> select difficulty -> 单人匹配 -> clean queue wait.
      4. Pre-match 决策时间: read map+difficulty from 战场信息 -> switch configured 卡组 -> tap 完成
         -> wait cleanly through 5-4-3-2-1 countdown & loading bar.
      5. In-match:
         - Running segments (Segment 1 & Segment 2): ZERO interference (no Ult/weapons/random jumps);
           calls the user's Route Hook / recorded or imported delay-tap route for (difficulty, map, segment).
         - Mid-match 卡片商店 (5s): auto-buys best affordable non-banned card.
         - True Boss battlefield ONLY: casts Primary Weapon + Season Weapon + Bought Card + Summon Beast
           + Ultimate (63,218) + active Boss dodge.
         - 4-screen settlement -> back to 3V3决斗场 -> claim & re-check 每日任务 -> loop until full!
      6. Record 信誉分 + 信誉分记录 (today's 今天HH:MM & MM-DD rows) and exit cleanly to Duel/Home.
    """

    task_id = "mode_3v3"
    squad_key = "mode_3v3_slot"
    display_name = "3V3奖励领取"
    hub_key = "duel"
    idempotent = False
    expectations = (
        "绝不进入排位；自动匹配仅在手动开启时走匹配模式",
        "跑图段零干扰（开放跑法接口），仅真Boss登场释放大招与武器，自动打满每日任务并核验信誉分",
    )

    # Canonical daily task keywords (targets scale by tier: e.g. 初心=2 boss/2000 coins/10万 dmg vs 高段=4/3000/60万)
    DAILY_KEYWORDS = (
        ("参加3场", ("参加3场", "参加3V3", "参加3v3")),
        ("击杀", ("击杀", "boss", "BOSS")),
        ("金鱼币", ("金鱼币",)),
        ("伤害", ("伤害", "造成")),
        ("组队参加", ("组队参加",)),
    )
    # Backward-compatible tuple kept for callers/tests inspecting DAILY_TARGETS
    DAILY_TARGETS = (
        ("参加3场", 3), ("击杀", 4), ("金鱼币", 3000), ("伤害", 600000), ("组队参加", 1),
    )

    # Live-verified 1280x720 top icon centers on 3V3决斗场 (2026-12-25)
    TOP_ICONS = {
        "赛季充电站": (640, 60),
        "赛季效果": (722, 60),
        "限定活动": (805, 60),
        "每日任务": (888, 60),
        "3V3商店": (970, 60),
        "个人数据": (1054, 60),
        "排行榜": (1138, 60),
        "战斗卡牌": (1222, 60),
    }
    PANEL_CLOSE_X = {
        "每日任务": (1165, 131),
        "个人数据": (1009, 112),
        "限定活动": (1245, 98),
        "赛季充电站": (1193, 110),
    }
    # Live-verified 1280x720 card-group tabs 1..7 on 战斗卡牌 sky-ship bar (2026-12-25, spacing 124px at y=46)
    CARD_GROUP_TAB_XS = (166, 290, 414, 538, 662, 786, 910)
    CARD_GROUP_TAB_Y = 46
    MATCH_MODE_XY = (805, 492)  # 匹配模式 / 返回队伍 (排位模式 is at x=1040, NEVER tap!)

    # Calligraphy OCR aliases in 选择战场难度 popup (2026-12-25 live verified)
    DIFFICULTY_OCR_ALIASES = {
        "新手": ("新手", "新争"),
        "普通": ("普通", "音通"),
        "精锐": ("精锐",),
        "困难": ("困难", "品难", "品"),
        "危险": ("危险",),
        "噩梦": ("噩梦",),
        "无双": ("无双",),
        "天元": ("天元",),
    }

    def is_enabled(self) -> bool:
        m3 = self.cfg.get("duel", {}).get("mode_3v3", {})
        return bool(m3.get("enabled", False))

    @classmethod
    def _match_daily_key(cls, text: str) -> str:
        s = (text or "").strip()
        if not s:
            return ""
        # Check specific keys before generic ones (e.g. 伤害 before 击杀 because both contain BOSS!)
        if "组队" in s:
            return "组队参加"
        if "参加" in s and ("3V3" in s.upper() or "比赛" in s):
            return "参加3场"
        if "金鱼币" in s:
            return "金鱼币"
        if "伤害" in s:
            return "伤害"
        if "击杀" in s:
            return "击杀"
        return ""

    @classmethod
    def parse_daily_progress_boxes(cls, boxes) -> dict:
        """Parse 3V3 每日任务 rows dynamically from OCR boxes (tier-agnostic: 初心 & 高段位 alike).
        Completed rows show gold 「领取」 or bottom 「已领取」 instead of x/y; both count as completed (1, 1)!
        """
        out: dict = {}
        task_rows = []
        for b in boxes or ():
            if not (150 <= b.cy <= 595 and 350 <= b.cx <= 920):
                continue
            key = cls._match_daily_key(b.text)
            if key:
                task_rows.append((key, b))

        for key, row_b in task_rows:
            # Find progress / claim box on the right side of the same horizontal row (x >= 920, |dy| <= 45)
            row_right = [
                x for x in boxes
                if x.cx >= 920 and abs(x.cy - row_b.cy) <= 45
            ]
            parsed = None
            for rb in row_right:
                t = (rb.text or "").replace(" ", "")
                # OCR may show 不可领取/未领取 on an incomplete row. A substring
                # match on 领取 would incorrectly count it as complete.
                if any(k in t for k in ("不可领取", "未领取", "未完成", "未达成")):
                    continue
                m = re.search(r"(\d+)/(\d+)", t)
                if m and int(m.group(2)) > 0:
                    parsed = (int(m.group(1)), int(m.group(2)))
                    break
                if t in ("已领取", "己领取", "已完成", "领取", "可领取"):
                    parsed = (1, 1)
                    break
            if parsed is not None:
                out[key] = parsed
        return out

    @classmethod
    def parse_daily_progress(cls, text: str) -> dict:
        """Parse 'x/y' or '领取/已领取' progress per daily-task keyword from flat OCR text (tier-agnostic)."""
        out = {}
        flat = (text or "").replace(" ", "")
        # Anchor known targets first, then fall back to any reasonable cur/tgt pair on the same slice
        default_targets = dict(cls.DAILY_TARGETS)
        for kw, _default_tgt in cls.DAILY_TARGETS:
            idx = flat.find(kw)
            if idx < 0:
                continue
            window = flat[idx:idx + 72]
            # Stop window before the next quest keyword so adjacent rows never bleed
            for other_kw, _ in cls.DAILY_TARGETS:
                if other_kw == kw:
                    continue
                oi = window.find(other_kw, len(kw))
                if oi > 0:
                    window = window[:oi]
            if (not any(k in window for k in ("不可领取", "未领取", "未完成", "未达成"))
                    and any(k in window for k in ("已领取", "己领取", "已完成", "领取"))
                    and not re.search(r"\d+/\d+", window)):
                out[kw] = (1, 1)
                continue
            tgt = default_targets[kw]
            m = re.search(r"(\d+)/" + str(tgt) + r"(?!\d)", window)
            if m:
                out[kw] = (int(m.group(1)), tgt)
                continue
            # Tier-agnostic fallback (e.g. 0/2, 1020/2000, 0/100000)
            m2 = re.search(r"(\d+)/(\d+)", window)
            if m2:
                out[kw] = (int(m2.group(1)), int(m2.group(2)))
        return out

    # ---------- 鹦鹉四下拉接线（2026-12-21） ----------
    @staticmethod
    def parse_task_count(raw) -> int:
        """任务数量下拉 -> 目标完成每日任务条数（1~5，默认5）。"""
        m = re.search(r"(\d+)", str(raw or ""))
        return max(1, min(5, int(m.group(1)))) if m else 5

    @staticmethod
    def parse_time_limit_minutes(raw) -> int:
        """任务限时下拉 -> 分钟上限；不限时/解析失败=0（无上限）。"""
        t = str(raw or "")
        if "不限" in t:
            return 0
        m = re.search(r"(\d+)", t)
        return max(0, int(m.group(1))) if m else 0

    @staticmethod
    def parse_card_group(raw) -> int:
        """卡组选择下拉 -> 卡组号 1~7（默认4）。"""
        m = re.search(r"(\d+)", str(raw or ""))
        return max(1, min(7, int(m.group(1)))) if m else 4

    @classmethod
    def daily_target_met(cls, progress: dict, task_count: int, solo_mode: bool = False) -> bool:
        """已完成每日任务条数 >= 任务数量目标即停。
        当 solo_mode=True（单人匹配）时，如果界面仅显示4条任务（如初心段位）或仅剩无法单人完成的
        「组队参加」，单人可完成条数全满即视为达标，绝不死循环。"""
        if not progress:
            return False
        want = max(1, min(5, int(task_count)))
        if solo_mode:
            solo_items = {k: v for k, v in progress.items() if k != "组队参加"}
            if solo_items:
                # Four distinct solo quests are visible on the real daily pane;
                # a missing OCR row is NOT proof that fewer quests exist.
                canonical = {key for key, *_ in cls.DAILY_KEYWORDS if key != "组队参加"}
                effective_want = min(want, len(canonical))
                solo_done = sum(1 for key, (cur, tgt) in solo_items.items()
                                if key in canonical and tgt > 0 and cur >= tgt)
                if solo_done >= effective_want:
                    return True
        done = sum(1 for key, (cur, tgt) in progress.items()
                   if key in dict(cls.DAILY_TARGETS) and tgt > 0 and cur >= tgt)
        return done >= want

    def _device_profile(self) -> str:
        return str(self.cfg.get("duel", {}).get("mode_3v3", {}).get("device_profile", "高配电脑"))

    def _dismiss_3v3_intro_popups(self) -> None:
        """Dismiss returning/new-season overlays on 3V3 entry (e.g. 赛季效果介绍 has no X, closes via (100,360))
        and accidental bottom reward tooltips (头像·萌界历险)."""
        for _ in range(3):
            img = self.nav.capture(check_drift=False)
            txt = self.nav.vision.read_text_concat(img)
            if "赛季效果介绍" in txt or "解锁条件：S" in txt or "解锁条件:S" in txt:
                logger.info("[3V3] 关闭浮层弹窗/说明卡 (30, 360)...")
                self.nav.tap(30, 360, wait=1.0, check_drift=False)
                continue
            if any(k in txt for k in ("恭喜获得", "点击空白处", "点击任意位置")):
                self.nav.dismiss_reward_popups(2)
                continue
            break

    def _is_3v3_main(self, img) -> bool:
        """Verify the 3V3决斗场 main screen (accepts BOTH 匹配模式 and post-match 返回队伍!)."""
        title = self.nav.vision.read_text_concat(img, roi=(60, 12, 460, 110)).upper()
        if "3V3" in title:
            return True
        top = self.nav.vision.read_text_concat(img, roi=(560, 45, 1280, 130))
        icon_hits = sum(1 for k in ("赛季充电站", "赛季效果", "限定活动", "3V3商店", "战斗卡牌", "排行榜") if k in top)
        if icon_hits >= 2 or "3V3商店" in top:
            return True
        body = self.nav.vision.read_text_concat(img, roi=(620, 430, 1220, 560))
        return ("匹配模式" in body or "返回队伍" in body) and "排位模式" in body

    def _close_3v3_panel(self, label: str) -> None:
        """Close an open 3V3 modal/subpage cleanly back to 3V3决斗场 main screen."""
        for attempt in range(3):
            cur = self.nav.capture(check_drift=False)
            if label == "战斗卡牌":
                if self._is_3v3_main(cur):
                    return
                self.nav.tap(56, 46, wait=1.2, check_drift=False)
                continue
            # Check if modal text is already gone and main buttons visible
            body = self.nav.vision.read_text_concat(cur, roi=(650, 440, 1160, 540))
            if ("匹配模式" in body or "返回队伍" in body) and "排位模式" in body:
                # Also make sure modal title isn't still overlaid
                mid_title = self.nav.vision.read_text_concat(cur, roi=(420, 80, 920, 200))
                if not any(k in mid_title for k in ("每日任务", "赛季充电站", "限定活动", "基本资料", "信誉分")):
                    return
            xb = self.nav.vision.find_close_x_button(cur, roi=(720, 40, 1270, 260))
            if xb:
                self.nav.tap(xb[0], xb[1], wait=1.0, check_drift=False)
            elif label in self.PANEL_CLOSE_X and attempt == 0:
                cx, cy = self.PANEL_CLOSE_X[label]
                self.nav.tap(cx, cy, wait=1.0, check_drift=False)
            else:
                self.nav.tap(30, 360, wait=1.0, check_drift=False)

    def _3v3_panel_verified(self, label: str, img) -> bool:
        """Panel-specific proof from Dec 25 live screenshots, never main icon names."""
        read = self.nav.vision.read_text_concat
        regions = {
            "每日任务": ((400, 113, 880, 189), ("每日任务",)),
            "限定活动": ((490, 118, 1160, 190), ("活动奖励", "本周任务", "赛季任务")),
            "赛季充电站": ((490, 145, 1160, 600), ("生存任务", "击杀任务", "收集任务", "评分任务", "完成所有任务后可获得")),
            "个人数据": ((270, 101, 920, 158), ("基本资料", "历史战绩", "信誉分")),
            "战斗卡牌": ((0, 105, 1280, 718), ("战斗技能", "被动技能", "按花费排序", "已收集")),
            "赛季效果": ((300, 110, 1150, 640), ("赛季效果",)),
        }
        roi, keywords = regions.get(label, ((300, 110, 1150, 640), (label,)))
        txt = (read(img, roi=roi) or "").replace(" ", "")
        hits = sum(k in txt for k in keywords)
        if label in ("限定活动", "个人数据"):
            return hits >= 2
        if label == "赛季充电站":
            # Real charging panel body retains reward header and category even
            # when the calligraphic title OCR is clipped/missed.
            return hits >= 2 and "完成所有任务后可获得" in txt
        if label == "战斗卡牌":
            # Existing visual card-group selector is also independent of OCR.
            return hits >= 1 or self.detect_active_card_group(img) is not None and not self._is_3v3_main(img)
        return hits >= 1

    def _tap_top_icon(self, label: str) -> bool:
        """Tap one 3V3 top bar icon reliably (immune to RapidOCR merging adjacent icon labels!)."""
        xy = self.TOP_ICONS.get(label)
        if not xy:
            return False
        self._dismiss_3v3_intro_popups()
        for attempt in range(2):
            before = self.nav.capture(check_drift=False)
            if self._3v3_panel_verified(label, before):
                return True
            if not self._is_3v3_main(before):
                logger.warning("[3V3] 未核验在3V3主界面，拒绝点击顶部图标「%s」。", label)
                break
            self.nav.tap(xy[0], xy[1], wait=1.5, check_drift=False)
            after = self.nav.capture(check_drift=False)
            if self._3v3_panel_verified(label, after):
                return True
            # First tap may have dismissed a tooltip (e.g. 头像·萌界历险); retry once
            if attempt == 0:
                self.nav.sleep(0.4)
        logger.warning("[3V3] 顶部图标「%s」(%d,%d) 未核验到目标面板打开。", label, xy[0], xy[1])
        return False

    @classmethod
    def detect_active_card_group(cls, img: np.ndarray) -> Optional[int]:
        """Detect which card-group tab (1..7) is highlighted bright golden-yellow on 战斗卡牌 (y=24..68)."""
        if img is None or img.size == 0 or img.shape[0] < 80 or img.shape[1] < 960:
            return None
        best_idx = None
        best_gold = 0
        for idx, cx in enumerate(cls.CARD_GROUP_TAB_XS, start=1):
            patch = img[24:68, cx - 42 : cx + 42]
            if patch.size == 0:
                continue
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            gold_px = int(
                np.count_nonzero(
                    (hsv[:, :, 0] >= 14)
                    & (hsv[:, :, 0] <= 38)
                    & (hsv[:, :, 1] >= 110)
                    & (hsv[:, :, 2] >= 190)
                )
            )
            if gold_px > best_gold:
                best_gold = gold_px
                best_idx = idx
        return best_idx if best_gold >= 700 else None

    def _switch_card_group_on_cards_screen(self, want: int) -> Tuple[bool, Optional[int]]:
        """Wait for the sky-ship deck bar (tabs 1..7) to slide in (~2.5s), detect active tab,
        tap tab ``want`` if different, and visually verify it lights up bright golden-yellow."""
        cur_tab = None
        for _ in range(8):
            img = self.nav.capture(check_drift=False)
            cur_tab = self.detect_active_card_group(img)
            if cur_tab is not None:
                break
            self.nav.sleep(0.5)
        if cur_tab is None:
            return False, None
        if cur_tab == want:
            return True, cur_tab
        tx = self.CARD_GROUP_TAB_XS[max(1, min(7, want)) - 1]
        logger.info("[3V3卡组] 当前卡组=%d，点击切换至卡组%d (%d, %d)...", cur_tab, want, tx, self.CARD_GROUP_TAB_Y)
        self.nav.tap(tx, self.CARD_GROUP_TAB_Y, wait=0.9, check_drift=False)
        after = self.nav.capture(check_drift=False)
        new_tab = self.detect_active_card_group(after)
        return (new_tab == want), (new_tab if new_tab is not None else cur_tab)

    def _ensure_card_group(self, m3: dict) -> Tuple[str, bool]:
        """Switch to configured card group (卡组1..7) in 战斗卡牌 on 3V3决斗场 before matching.
        Returns (human_note, verified_ok). Waits for sky-ship animation (~2.5s) and visually verifies gold tab."""
        want = self.parse_card_group(m3.get("card_group", "卡组4"))
        if not self._tap_top_icon("战斗卡牌"):
            return f"卡组{want}待战前核验（战斗卡牌页未打开）", False
        ok, active = self._switch_card_group_on_cards_screen(want)
        self._close_3v3_panel("战斗卡牌")
        if ok:
            logger.info("[3V3卡组] ✓ 已核验当前出战卡组为「卡组%d」！", want)
            return f"卡组{want}已核验", True
        return f"卡组{want}未确认切换（当前={active}，将在战前决策页复核）", False

    DEFAULT_PVP_BANS=("群体诅咒盾","四象封印","群体虚弱")

    def _ban_cards_in_prep(self,frame,names=None):
        """Shared verified 1V1/3V3 ban flow: card -> exact detail ->
        free '禁用' confirmation -> name appears in own upper blue slot.
        Never touches paid currency, pin/favorite, or any unrelated button."""
        if names is None:
            names=(self.cfg.get("duel",{}).get("mode_3v3",{}) or {}).get("ban_cards",self.DEFAULT_PVP_BANS)
        if not isinstance(names,(list,tuple)):return []
        chosen=[]
        for name in list(dict.fromkeys(str(n).strip() for n in names if str(n).strip()))[:3]:
            self.nav.check_control()
            frame=self.nav.capture(check_drift=False)
            top=self.nav.vision.read_text_concat(frame,roi=(550,0,730,78)) or ""
            timer=re.search(r"\d+",top)
            if "禁卡时间" not in top or not timer or int(timer.group())<4:break
            own=self.nav.vision.read_text_concat(frame,roi=(0,80,510,290)) or ""
            if "未选择" not in own:break
            if name in own:
                chosen.append(name);continue
            card=self.nav.vision.find_text(frame,name,roi=(85,355,1225,705))
            if card is None or card.text.strip()!=name:continue
            # An opponent may already have forbidden this specific card.
            card_roi=(max(0,card.cx-74),max(345,card.cy-155),min(1280,card.cx+74),min(720,card.cy+20))
            if "已禁用" in (self.nav.vision.read_text_concat(frame,roi=card_roi) or ""):continue
            self.nav.tap(card.cx,card.cy,wait=.35,check_drift=False)
            dialog=self.nav.capture(check_drift=False)
            title=self.nav.vision.read_text_concat(dialog,roi=(510,145,790,240)) or ""
            button=self.nav.vision.find_text(dialog,"禁用",roi=(790,525,1060,615))
            if name not in title or button is None or button.text.strip()!="禁用":break
            nearby=(max(0,button.x1-35),max(0,button.y1-20),min(1280,button.x2+35),min(720,button.y2+20))
            if not self.nav.vision.is_safe_non_jade_roi(dialog,nearby,strict_no_jade=True):break
            self.nav.tap(button.cx,button.cy,wait=.35,check_drift=False)
            verified=False
            for _ in range(3):
                after=self.nav.capture(check_drift=False)
                own_after=self.nav.vision.read_text_concat(after,roi=(0,80,510,290)) or ""
                if name in own_after and name not in own:
                    verified=True;break
                # The animation can hide the newly filled card name for a
                # moment. A strictly reduced OWN empty-slot count plus this
                # exact card's disabled badge independently confirms the tap.
                if (own_after.count("未选择")<own.count("未选择") and own_after
                        and "已禁用" in (self.nav.vision.read_text_concat(after,roi=card_roi) or "")):
                    verified=True;break
                self.nav.sleep(.25)
            if verified:
                chosen.append(name)
                logger.info("[决斗禁卡] 已核验己方禁用：%s",name)
            else:
                logger.warning("[决斗禁卡] %s未核验进入己方禁卡槽，不重复盲点",name)
                break
        return chosen

    @staticmethod
    def _prep_card_panel_open(text: str) -> bool:
        """The deck editor can retain the underlying 决策时间 countdown."""
        t=(text or "").replace(" ", "")
        return ("战斗卡牌" in t or ("已收集" in t and any(k in t for k in
                ("战斗技能", "被动技能", "按花费排序", "筛选"))))

    @staticmethod
    def _prep_deck_choices(boxes):
        """Return explicitly disabled equipped cards and usable first-row pool cards.

        The lower row may contain many disabled cards that are NOT equipped;
        only an upper-slot badge is a reason to make any changes.
        """
        banned_labels=("已禁用","被禁用")
        top=[b for b in boxes if 85<b.cx<940 and 115<b.cy<345]
        banned=[b for b in top if any(k in b.text for k in banned_labels)]
        equipped={b.text.strip() for b in top if 270<b.cy<345 and re.fullmatch(r"[\u4e00-\u9fff·]{2,12}",b.text.strip())}
        candidates=[]
        for name in boxes:
            label=name.text.strip()
            if not (20<name.cx<1260 and 565<name.cy<630 and re.fullmatch(r"[\u4e00-\u9fff·]{2,12}",label)):
                continue
            if label in equipped or any(k in label for k in ("禁用","置顶","选择","筛选","装备","等级","已收集","未解锁")):
                continue
            cell=[b.text for b in boxes if abs(b.cx-name.cx)<77 and 405<b.cy<660]
            if any(any(k in t for k in (*banned_labels,"未解锁","已装备","已选择")) for t in cell):
                continue
            candidates.append(name)
        return banned,candidates

    def _replace_banned_prep_cards(self,frame):
        """Best-effort replacement only for an explicitly disabled equipped slot.

        Free card changes are verified on the actual upper deck; an unknown
        editor/dialog is not grounds for random extra taps. Preserve time for 完成.
        """
        boxes=self.nav.vision.ocr(frame)
        banned,candidates=self._prep_deck_choices(boxes)
        if not banned:
            logger.info("[3V3战前] 上排卡组未识别到禁牌，直接退出卡牌页")
            return
        if not candidates:
            logger.warning("[3V3战前] 上排有禁牌但无可核验候选，立即返回决策")
            return
        used=set()
        while banned:
            self.nav.check_control()
            timer=self.nav.vision.read_text_concat(frame,roi=(960,0,1180,105)) or ""
            m=re.search(r"\d{1,3}",timer)
            if not m or int(m.group())<=12:break
            candidate=next((b for b in candidates if b.text not in used),None)
            if candidate is None:break
            used.add(candidate.text);target=banned[0]
            old_count=len(banned)
            # Click the verified readable candidate name, not its star/upgrade.
            self.nav.tap(candidate.cx,candidate.cy,wait=.35,check_drift=False)
            after=self.nav.capture(handle_interrupts=False,check_drift=False)
            text=self.nav.vision.read_text_concat(after) or ""
            if GameNavigator.looks_like_payment_request_text(text):
                self.nav.tap_text(["取消","关闭"],roi=(200,390,1080,700),img=after,exact=True,check_drift=False)
                break
            if candidate.text in text:
                button=self.nav.vision.find_text(after,["替换","更换","装备","加入卡组","选择"],roi=(735,450,1120,670),exact=True)
                # A card detail must explicitly identify the candidate and the
                # exact free action; do not click a grid label or paid upgrade.
                title=self.nav.vision.read_text_concat(after,roi=(430,110,865,275)) or ""
                if button is not None and candidate.text in title and button.text.strip() in ("替换","更换","装备","加入卡组","选择"):
                    roi=(max(0,button.x1-30),max(0,button.y1-16),min(1280,button.x2+30),min(720,button.y2+16))
                    if self.nav.vision.is_safe_non_jade_roi(after,roi,strict_no_jade=True):
                        self.nav.tap(button.cx,button.cy,wait=.35,check_drift=False)
                        after=self.nav.capture(handle_interrupts=False,check_drift=False)
                        text=self.nav.vision.read_text_concat(after) or ""
            # Some editor versions ask which equipped card to replace. Only
            # select the still-explicit disabled target slot, never a good card.
            if any(q in text for q in ("选择要替换的卡牌","请选择替换卡牌","选择替换卡牌","请选择要替换的卡牌")):
                current_banned,_=self._prep_deck_choices(self.nav.vision.ocr(after))
                match=next((b for b in current_banned if abs(b.cx-target.cx)<75),None)
                if match is not None and not GameNavigator.looks_like_payment_request_text(text):
                    self.nav.tap(match.cx,match.cy,wait=.35,check_drift=False)
                    after=self.nav.capture(handle_interrupts=False,check_drift=False)
                    text=self.nav.vision.read_text_concat(after) or ""
            if not self._prep_card_panel_open(text):
                # Close an unrecognized detail if it has an exact cancel/close;
                # failure is not a reason to blindly try other cards.
                self.nav.tap_text(["取消","关闭"],roi=(200,390,1080,700),img=after,exact=True,check_drift=False)
                break
            new_boxes=self.nav.vision.ocr(after)
            new_banned,new_candidates=self._prep_deck_choices(new_boxes)
            top_names=[b.text.strip() for b in new_boxes if 85<b.cx<940 and 115<b.cy<345]
            if len(new_banned)>=old_count or candidate.text not in top_names:
                logger.warning("[3V3战前] 禁牌替换未核验，不继续盲选，立即返回决策")
                break
            logger.info("[3V3战前] 已核验禁牌替换：%s，上排剩余禁牌%d",candidate.text,len(new_banned))
            frame,banned,candidates=after,new_banned,new_candidates

    def _select_card_group_in_prep(self, prep_img, want: int) -> bool:
        """Inside pre-match 决策时间 room, wait until 我的卡牌 blue bar is visible, tap the white '>' arrow
        at (1205, 528), wait for sky-ship tabs 1..7, switch to configured 卡组{want}, verify bright gold
        highlight, and return cleanly to 决策时间 via top-left back arrow (56, 46)."""
        txt = self.nav.vision.read_text_concat(prep_img)
        if "我的卡牌" not in txt:
            return False
        logger.info("[3V3战前] 点击「我的卡牌」右侧白色箭头 > (1205, 528)，切换并核验卡组%d...", want)
        self.nav.tap(1205, 528, wait=2.2, check_drift=False)
        ok, active = self._switch_card_group_on_cards_screen(want)
        if ok:
            logger.info("[3V3战前] ✓ 战前决策页已视觉核验选中「卡组%d」！", want)
        else:
            logger.warning("[3V3战前] 卡组切换未核验: 目标=%d, 当前=%s", want, active)
        # Check the actual equipped deck only once. Disabled pool cards are
        # irrelevant unless an equipped slot itself is disabled.
        if ok:
            current=self.nav.capture(check_drift=False)
            if self._prep_card_panel_open(self.nav.vision.read_text_concat(current) or ""):
                self._replace_banned_prep_cards(current)
        # Return from 战斗卡牌 back to 决策时间 via top-left back arrow (56, 46)
        # Guard against bounced screens (Home / 3V3 Main / Match Lobby) so back-taps never exit 3V3!
        for _ in range(3):
            cur = self.nav.capture(check_drift=False)
            cur_t = self.nav.vision.read_text_concat(cur) or ""
            # Verify the overlay FIRST: live Wudao shows 「决策时间」 even
            # while the deck editor covers the actual 完成 button.
            if self._prep_card_panel_open(cur_t):
                self.nav.tap(56,46,wait=1.0,check_drift=False)
                continue
            if (any(k in cur_t for k in ("战场信息", "决策时间", "单人匹配", "匹配中", "3V3决斗场", "返回队伍"))
                    or self.nav.detect_page(cur) == "home" or self.combat._has_bottom_run_controls(cur)):
                return ok
            if self.detect_active_card_group(cur) is not None:
                # Only known deck-tab geometry, on a non-prep/non-combat frame.
                self.nav.tap(56,46,wait=1.0,check_drift=False)
                continue
            break
        logger.warning("[3V3战前] 卡组已选择=%s，但未核验退出卡牌编辑页。",ok)
        return False

    def _claim_rewards_and_chests(self, max_clicks: int = 8, *, panel: str = "") -> int:
        """Claim free 领取 / 一键领取 buttons inside an open 3V3 panel (strictly skips paid/已领取)."""
        claimed = 0
        for _ in range(max_clicks):
            cur = self.nav.capture(check_drift=False)
            if panel and not self._3v3_panel_verified(panel, cur):
                self._claim_scan_unverified = True
                break
            boxes = self.nav.vision.find_all_text(cur, ["一键领取", "键领取", "领取"], roi=(50, 120, 1240, 710))
            tapped = False
            # Prefer 一键领取 first
            boxes.sort(key=lambda b: 0 if "键领取" in b.text else 1)
            for b in boxes:
                if (b.text or "").replace(" ", "").strip() not in ("一键领取", "键领取", "领取", "可领取"):
                    continue
                if any(bad in b.text for bad in ("已领取", "己领取", "已领", "不可领取", "未领取",
                                                 "赛季结束后", "结束后领取", "活动结束后",
                                                 "当前有可领取", "可领取的",
                                                 "购买", "充值", "勾玉", "龙玉", "解锁", "前往")):
                    continue
                roi = (max(0, b.x1 - 60), max(0, b.y1 - 25), min(1280, b.x2 + 60), min(720, b.y2 + 25))
                if self.nav.vision.has_paid_currency(cur, roi, is_price_strip=False):
                    logger.warning("[3V3领奖] 「%s」旁检测到付费货币，跳过。", b.text)
                    continue
                if not self.nav.vision.is_safe_non_jade_roi(cur, roi, strict_no_jade=self.nav.strict_no_jade):
                    continue
                self.nav.tap(b.cx, b.cy, wait=1.2, check_drift=False)
                # Read the modal before generic popup dismissal can hide a refusal.
                raw = self.nav.capture(handle_interrupts=False, check_drift=False)
                modal = self.nav.vision.read_text_concat(raw, roi=(250, 120, 1030, 620)) or ""
                detector=getattr(self.nav,"detect_page",None)
                if callable(detector) and detector(raw)=="recharge_popup":
                    self.nav.handle_global_popups(raw)
                    self._claim_scan_unverified=True
                    break
                if GameNavigator.looks_like_payment_request_text(modal):
                    self._claim_scan_unverified = True
                    self.nav.tap_text(["取消", "关闭", "放弃"], roi=(160, 420, 900, 718), wait=.8, img=raw, check_drift=False)
                    break
                self.nav.dismiss_reward_popups(3)
                self.nav.sleep(0.5)
                after = self.nav.capture(check_drift=False)
                if panel and not self._3v3_panel_verified(panel, after):
                    logger.warning("[3V3领奖] 点击后未核验返回原领奖面板，不能将按钮消失计为到账。")
                    self._claim_scan_unverified = True
                    break
                still = [
                    x for x in self.nav.vision.find_all_text(after, ["一键领取", "键领取", "领取"], roi=(50, 120, 1240, 710))
                    if abs(x.cx - b.cx) <= 60 and abs(x.cy - b.cy) <= 40
                    and not any(bad in x.text for bad in ("已领取", "己领取", "已领", "不可领取", "未领取", "当前有可领取"))
                ]
                local_roi = (max(0, b.x1 - 55), max(0, b.y1 - 28), min(1280, b.x2 + 55), min(720, b.y2 + 28))
                local_txt = self.nav.vision.read_text_concat(after, roi=local_roi)
                if getattr(self.nav.vision, "last_ocr_failed", False) or (still and not any(k in local_txt for k in ("已领取", "己领取", "领取成功"))):
                    logger.warning("[3V3领奖] 点击「%s」后未核验到账，停止重复点击。", b.text)
                    self._claim_scan_unverified = True
                    break
                claimed += 1
                tapped = True
                break
            if not tapped:
                break
        return claimed

    def _claim_limited_activity(self) -> Tuple[int, bool]:
        """Open 限定活动 (805, 60), scan all 3 tabs (活动奖励 / 本周任务 / 赛季任务), claim free rewards, close."""
        if not self._tap_top_icon("限定活动"):
            return 0, False
        claimed = 0
        self._claim_scan_unverified = False
        for tab_name, tab_xy in (("活动奖励", (635, 160)), ("本周任务", (848, 161)), ("赛季任务", (1061, 161))):
            if not self._3v3_panel_verified("限定活动", self.nav.capture(check_drift=False)):
                self._claim_scan_unverified = True
                break
            self.nav.tap(tab_xy[0], tab_xy[1], wait=0.9, check_drift=False)
            c = self._claim_rewards_and_chests(max_clicks=4, panel="限定活动")
            if c > 0:
                logger.info("[3V3限定活动] 「%s」领取 %d 项。", tab_name, c)
                claimed += c
            if self._claim_scan_unverified:
                break
        self._close_3v3_panel("限定活动")
        return claimed, not self._claim_scan_unverified

    def _claim_season_charging(self) -> Tuple[int, bool]:
        """Open 赛季充电站 (640, 60), expand any red-dotted category row (生存/每日/击杀/收集/评分任务),
        claim unlocked sub-row 领取 rewards, then close cleanly."""
        if not self._tap_top_icon("赛季充电站"):
            return 0, False
        claimed = 0
        self._claim_scan_unverified = False
        # Claim any top-level 领取 first (e.g. final x10 chest)
        claimed += self._claim_rewards_and_chests(max_clicks=3, panel="赛季充电站")
        categories = ("生存任务", "每日任务", "击杀任务", "收集任务", "评分任务")
        for cat in categories:
            if self._claim_scan_unverified:
                break
            cur = self.nav.capture(check_drift=False)
            if not self._3v3_panel_verified("赛季充电站", cur):
                self._claim_scan_unverified = True
                break
            b = self.nav.vision.find_text(cur, [cat], roi=(470, 220, 760, 600))
            if b is None:
                continue
            # Check red dot on the right side of this category header bar (x=1080..1175, cy-28..cy+10)
            dot_roi = (1080, max(0, b.cy - 28), 1175, min(720, b.cy + 14))
            if not self.nav.vision.has_red_dot(cur, roi=dot_roi, min_pixels=8):
                continue
            logger.info("[3V3赛季充电站] 「%s」有红点，展开领取奖励...", cat)
            self.nav.tap(820, b.cy, wait=1.1, check_drift=False)
            c = self._claim_rewards_and_chests(max_clicks=5, panel="赛季充电站")
            claimed += c
            if self._claim_scan_unverified:
                break
            # Collapse back so subsequent rows stay visible
            self.nav.tap(820, b.cy, wait=0.7, check_drift=False)
        self._close_3v3_panel("赛季充电站")
        return claimed, not self._claim_scan_unverified

    def _read_daily_progress(self, claim: bool = True) -> Tuple[dict, int]:
        """Open 每日任务 (888, 60), optionally claim any completed quests via 一键领取/领取,
        parse all rows (including scrolling down for a 5th row if present), and close via X (1165, 131)."""
        self._claim_scan_unverified = False
        if not self._tap_top_icon("每日任务"):
            self._claim_scan_unverified = True
            return {}, 0
        claimed = 0
        if claim:
            claimed += self._claim_rewards_and_chests(max_clicks=5, panel="每日任务")
        panel = self.nav.capture(check_drift=False)
        if not self._3v3_panel_verified("每日任务", panel):
            self._claim_scan_unverified = True
            return {}, claimed
        boxes = self.nav.vision.ocr(panel)
        progress = self.parse_daily_progress_boxes(boxes)
        if not progress:
            progress = self.parse_daily_progress("".join(b.text for b in boxes))
        # Scroll down once inside the quest list to catch any 5th quest (e.g. 组队参加1场 on higher tiers)
        self.nav.adb.swipe(640, 520, 640, 260, duration_ms=320, delay_after=0.9)
        panel2 = self.nav.capture(check_drift=False)
        if not self._3v3_panel_verified("每日任务", panel2):
            self._claim_scan_unverified = True
            return {}, claimed
        if claim and not self._claim_scan_unverified:
            claimed += self._claim_rewards_and_chests(max_clicks=5, panel="每日任务")
            panel2 = self.nav.capture(check_drift=False)
            if not self._3v3_panel_verified("每日任务", panel2):
                self._claim_scan_unverified = True
                return {}, claimed
        boxes2 = self.nav.vision.ocr(panel2)
        p2 = self.parse_daily_progress_boxes(boxes2) or self.parse_daily_progress("".join(b.text for b in boxes2))
        for k, v in p2.items():
            if k not in progress:
                progress[k] = v
        self._close_3v3_panel("每日任务")
        if not progress:
            self._claim_scan_unverified = True
        return progress, claimed

    @classmethod
    def _selected_difficulty(cls, text: str) -> str:
        # Match only the selected value. Map tooltips and the list of locked
        # difficulties can be visible in the same screenshot.
        t = re.sub(r"\s+", "", text or "")
        choice = re.search(r"(?:当前选择|已选难度)[:：]?", t)
        if not choice:
            return ""
        value = t[choice.end():]
        for difficulty, aliases in cls.DIFFICULTY_OCR_ALIASES.items():
            if any(value.startswith(alias) for alias in aliases if len(alias) > 1):
                return difficulty
        return "困难" if value in ("品", "品难度选择") else ""

    def _read_current_difficulty(self, img) -> str:
        text = self.nav.vision.read_text_concat(img, roi=(220, 595, 620, 720))
        return self._selected_difficulty(text)

    def _select_difficulty_if_needed(self) -> str:
        """In 匹配 lobby, check 当前选择：X and switch to configured difficulty if unlocked.
        Handles calligraphy OCR aliases (新争->新手, 音通->普通, 品->困难) and skips 无法选择 rows.
        Returns the active difficulty string."""
        want = str(self.cfg.get("duel", {}).get("mode_3v3", {}).get("difficulty", "") or "").strip()
        img = self.nav.capture(check_drift=False)
        txt = self.nav.vision.read_text_concat(img, roi=(220, 595, 620, 720))
        cur_diff = self._selected_difficulty(txt)
        if want not in self.DIFFICULTY_OCR_ALIASES or "难度选择" not in txt:
            return cur_diff
        if cur_diff == want:
            logger.info("[3V3] 当前难度已是「%s」。", want)
            return cur_diff
        if not self.nav.tap_text(["难度选择"], roi=(220, 635, 500, 718), wait=1.2, img=img, check_drift=False):
            self.nav.tap(367, 679, wait=1.2, check_drift=False)
        # Live-verified 8-difficulty layout in 选择战场难度 (row pitch = 85px):
        #   View 1 (top):    新手(139), 普通(224), 精锐(309), 困难(394), 危险(477)
        #   View 2 (bottom): 危险(255), 噩梦(340), 无双(425), 天元(507)
        # Calligraphy 困难 / 噩梦 / 无双 can fail OCR completely — anchor geometrically off 危险 / 精锐 / 天元!
        aliases = self.DIFFICULTY_OCR_ALIASES.get(want, (want,))
        popup = self.nav.capture(check_drift=False)
        title = self.nav.vision.read_text_concat(popup, roi=(330, 28, 910, 114))
        if "选择战场难度" not in re.sub(r"\s+", "", title or ""):
            logger.warning("[3V3] 未核验选择战场难度弹窗，不点击难度行。")
            return ""
        row_cy: Optional[int] = None
        if want in ("噩梦", "无双", "天元"):
            self.nav.adb.swipe(640, 500, 640, 140, duration_ms=420, delay_after=1.0)
            popup = self.nav.capture(check_drift=False)
            btn = self.nav.vision.find_text(popup, list(aliases), roi=(350, 90, 560, 560))
            if btn is not None:
                row_cy = btn.cy
            else:
                b_danger = self.nav.vision.find_text(popup, ["危险"], roi=(350, 180, 560, 320))
                b_ty = self.nav.vision.find_text(popup, ["天元"], roi=(350, 440, 560, 560))
                if b_danger is not None:
                    offset = {"噩梦": 85, "无双": 170, "天元": 252}[want]
                    row_cy = min(545, b_danger.cy + offset)
                elif b_ty is not None:
                    offset = {"噩梦": -168, "无双": -84, "天元": 0}[want]
                    row_cy = max(120, b_ty.cy + offset)
        else:
            btn = self.nav.vision.find_text(popup, list(aliases), roi=(350, 90, 560, 560))
            if btn is not None:
                row_cy = btn.cy
            else:
                b_jr = self.nav.vision.find_text(popup, ["精锐"], roi=(350, 240, 560, 365))
                b_danger = self.nav.vision.find_text(popup, ["危险"], roi=(350, 415, 560, 540))
                top_idx = {"新手": 0, "普通": 1, "精锐": 2, "困难": 3, "危险": 4}.get(want)
                if top_idx is not None and b_jr is not None:
                    row_cy = max(110, min(540, b_jr.cy + (top_idx - 2) * 85))
                elif top_idx is not None and b_danger is not None:
                    row_cy = max(110, min(540, b_danger.cy + (top_idx - 4) * 85))

        if row_cy is None:
            logger.warning("[3V3] 难度弹窗里未定位到「%s」，保持当前难度「%s」。", want, cur_diff or "默认")
            self.nav.tap_text(["确定"], roi=(500, 600, 780, 710), wait=1.0, img=popup, check_drift=False)
            return cur_diff
        row_txt = self.nav.vision.read_text_concat(
            popup, roi=(500, max(90, row_cy - 38), 860, min(585, row_cy + 38))
        )
        if "无法选择" in row_txt:
            logger.info("[3V3] 难度「%s」(y=%d) 当前段位无法选择，保持当前可用难度「%s」。", want, row_cy, cur_diff or "新手")
            self.nav.tap_text(["确定"], roi=(500, 600, 780, 710), wait=1.0, img=popup, check_drift=False)
            return cur_diff
        self.nav.tap(640, row_cy, wait=0.7, check_drift=False)
        selected = self.nav.capture(check_drift=False)
        self.nav.tap_text(["确定"], roi=(500, 600, 780, 710), wait=1.1, img=selected, check_drift=False)
        after_diff = self._read_current_difficulty(self.nav.capture(check_drift=False))
        if after_diff == want:
            logger.info("[3V3] 已核验当前难度「%s」(y=%d)。", want, row_cy)
        else:
            logger.warning("[3V3] 难度切换未核验(期望=%s, 当前=%s)，以战场信息为准。", want, after_diff or "未知")
        return after_diff

    # Ranked-confirmation wording: seeing any of these means we are NOT in
    # casual 匹配模式 — abort immediately, never tap 确认/准备. (Bare
    # 「排位模式」is the main-screen button label and is NOT in this list.)
    RANKED_CONFIRM_KEYWORDS = ("排位赛", "排位匹配", "进入排位", "确认排位", "排位确认",
                               "是否参加排位", "排位模式确认", "开始排位")

    def _ranked_confirm_text(self, img) -> str:
        # Exclude the bottom S29 season reward strip ('排位赛胜利5场 0/5' at y>=630 on 3V3决斗场 main screen!)
        txt = self.nav.vision.read_text_concat(img, roi=(0, 0, 1280, 620))
        return next((k for k in self.RANKED_CONFIRM_KEYWORDS if k in txt), "")

    def _abort_ranked(self, keyword: str) -> bool:
        logger.warning("[3V3] 检测到排位确认相关文案「%s」，立即中止并退出（绝不打排位）。", keyword)
        img = self.nav.capture(check_drift=False)
        if not self.nav.tap_text(["取消", "关闭", "返回"], roi=(200, 380, 1100, 718), wait=1.0, img=img, check_drift=False):
            self.nav.tap(56, 46, wait=1.0, check_drift=False)
        return False

    def _in_match_mode_lobby(self, img) -> bool:
        """Confirmed inside casual 匹配模式 lobby / queue (as opposed to 3V3 main screen)."""
        txt = self.nav.vision.read_text_concat(img)
        return any(k in txt for k in ("单人匹配", "创建队伍", "匹配中", "取消匹配", "取消准备", "预计时间", "已选难度"))

    def _tap_queue_reconnect(self, img) -> bool:
        """Reconnect only on the actual prompt; ordinary wallet labels are fine."""
        v=self.nav.vision
        center=v.read_text_concat(img,roi=(300,180,1000,640)) or ""
        if not any(k in center for k in ("重新连接","网络异常","连接断开")):
            return False
        if GameNavigator.looks_like_payment_request_text(center):
            return False
        for box in v.find_all_text(img,["重新连接","重连","确定","重试"],roi=(340,380,940,620)):
            if (box.text or "").strip() not in ("重新连接","重连","确定","重试"):
                continue
            roi=(max(340,box.x1-35),max(380,box.y1-20),min(940,box.x2+35),min(620,box.y2+20))
            if v.has_paid_currency(img,roi,is_price_strip=False) or not v.is_safe_non_jade_roi(img,roi,strict_no_jade=True):
                continue
            self.nav.tap(box.cx,box.cy,wait=1.5,check_drift=False)
            return True
        return False

    def _tap_match_loop_button(self, img) -> bool:
        """Tap one match-flow button (单人匹配 / 接受 / 确认 / 准备), strictly excluding 取消/已准备/排位."""
        boxes = self.nav.vision.find_all_text(
            img, ["单人匹配", "开始匹配", "接受", "进入战场", "确认", "准备"], roi=(380, 420, 1220, 715)
        )
        for kw in ("单人匹配", "开始匹配", "接受", "进入战场", "确认", "准备"):
            for b in boxes:
                # Substring matches also include 确认购买, 未准备 and 取消匹配.
                label = re.sub(r"\s+", "", b.text or "")
                if not re.fullmatch(re.escape(kw) + r"(?:[（(]?\d{1,2}[秒s]?[）)]?)?", label):
                    continue
                if kw in ("单人匹配", "开始匹配") and not self.can_start_new_match():
                    return False
                self.nav.tap(b.cx, b.cy, wait=1.4, check_drift=False)
                return True
        return False

    def _resolve_route_for_segment(self, difficulty: str, map_name: str, segment: str, context_text=None):
        """Standard 3V3 Route Hook: resolves a Route for (difficulty, map_name, segment='first'|'second').

        Resolution order:
          1. External Python callback registered via ``register_3v3_route_provider(...)``
          2. Manual ``duel.route_3v3`` filename (when not '自动识别地图' / '不使用跑法')
          3. Auto-resolved from ``routes/`` directory (user's per-map selection -> custom -> default)
        Returns ``Route | None``.
        """
        if "高配" not in self._device_profile():
            logger.info("[3V3跑法] 跑图设备=%s（非高配），跳过跑法回放。", self._device_profile())
            return None
        from nmd3.core.route import Route, get_3v3_route_provider, eligible_match_route, select_match_route, AUTHOR_DEFAULT_CHOICE, DEFAULT_CHOICES
        seg=str(segment or "first").strip().lower()
        duel=self.cfg.get("duel",{})
        route_cfg=str(duel.get("route_3v3","") or "").strip()
        if route_cfg=="不使用跑法":return None
        choices=(duel.get("route_map_segments",{}) or {}).get(f"{difficulty}-{map_name}",{}) or {}
        choice=choices.get(seg,AUTHOR_DEFAULT_CHOICE)
        if choice=="不使用":return None
        if route_cfg not in ("","自动识别地图",*DEFAULT_CHOICES):
            choice=route_cfg
        elif seg not in choices:
            legacy=(duel.get("route_map_styles",{}) or {}).get(f"{difficulty}-{map_name}","默认跑法")
            if legacy not in ("默认跑法","无伤","一速","金币","自定义"):choice=legacy
        provider=get_3v3_route_provider()
        if provider is not None and choice=="自定义接口":
            try:
                provided=provider(difficulty,map_name,seg)
                if isinstance(provided,(str,Path)):provided=Route.load(Path(provided))
                if isinstance(provided,Route) and eligible_match_route(provided,difficulty,map_name,seg) and (context_text is None or all(not e or e in context_text for e in (provided.battle_effect,provided.season_effect))):return provided
            except Exception as exc:logger.warning("[3V3跑法] 自定义接口失败：%s",exc)
        return select_match_route(difficulty,map_name,seg,choice,context_text=context_text)

    def _prepare_pvp_routes(self,difficulty,map_name,context_text):
        """Shared 3V3/Wudao route preflight. Never resolve a different map,
        difficulty or an effect-specific route from unverified context."""
        if not difficulty or not map_name:return {}
        from nmd3.core.route_sync import load_route_trace
        prepared={}
        for seg in ("first","second"):
            route=self._resolve_route_for_segment(difficulty,map_name,seg,context_text=context_text or "")
            sync=load_route_trace(route,Path(__file__).resolve().parents[2]) if route and getattr(route,"clock_mode","absolute") in ("adaptive", "sections") else None
            if route and getattr(route, "clock_mode", "") == "sections" and sync is None:
                logger.warning("[决斗跑法] 缺少已验证的分段地标，跳过该跑法")
                route = None
            if route:
                try:route=self.nav.adb.prepare_background_route(route)
                except Exception as exc:
                    logger.warning("[决斗跑法] 后台触控无法预备：%s",exc);route=None;sync=None
            prepared[seg]=(route,sync)
            if route:logger.info("[决斗跑法] %s-%s %s 已准备：%s",difficulty,map_name,seg,route.name)
        return prepared

    def _read_pvp_prep_context(self,frame):
        """The real decision-room information panel is shared by Wudao
        and ordinary 3V3. Read exact map/difficulty and visible effect names."""
        from nmd3.core.route import detect_difficulty,detect_map_name
        from nmd3.core.route_sync import normalize_effects
        info=self.nav.vision.read_text_concat(frame,roi=(570,135,1250,307)) or ""
        name=detect_map_name(info)
        difficulty=detect_difficulty(info)
        effects=("优惠","弱火","弱雷","禁锢","混乱","死穴","幸运","弱水","弱风","绝境","独行","镜像","统一","手雷","过载","咒盾","魑魅","盾墙","饲敌","强化","掣浪逐邪","墨龙缭舞","唤潮","灵愿之狩","舞霜裂冰","灼热利器")
        normalized=normalize_effects(info)
        context=" ".join(e for e in effects if e in normalized)
        return difficulty,name,context

    def _play_route_segment(self, difficulty: str, map_name: str, segment: str, t0: float, prepared=None) -> bool:
        """Play one route segment ('first' | 'second') with zero-jitter async stop-watcher.
        Returns True if a real route was loaded and executed, False if no route was available.
        Stops immediately on: true Boss, 卡片商店, 选择忍者接力/跳过/观战 (death!), or settlement!
        """
        from nmd3.core.route_sync import load_route_trace, observed_marker, FullRouteGuard, load_progress_guard
        if prepared is not None:
            route,sync=prepared
        else:
            route=self._resolve_route_for_segment(difficulty,map_name,segment)
            sync=load_route_trace(route,Path(__file__).resolve().parents[2]) if route and getattr(route,"clock_mode","absolute") in ("adaptive", "sections") else None
        if route and getattr(route, "clock_mode", "") == "sections" and sync is None:
            return False
        if route is None:
            return False
        if getattr(route,"legacy_menu_preamble",lambda:False)():
            logger.warning("[3V3跑法] 旧录制包含非跑图菜单前缀，拒绝错时回放；保留原文件等待重新训练录制。")
            return False
        from nmd3.core.route import RoutePlayer
        from nmd3.core.host_pointer import HOST_POINTER_EVENT
        from nmd3.tasks.base import read_zones_safe
        if prepared is None:
            try:route=self.nav.adb.prepare_background_route(route)
            except Exception as exc:logger.warning("[3V3跑法] 后台触控失败，不抢鼠标：%s",exc);return False

        no_hud_streak = [0]
        progress_guard=load_progress_guard(route,Path(__file__).resolve().parents[2])
        full=route.segment=="full"
        guard=FullRouteGuard(route) if full else None
        from nmd3.core.route_spatial import SpatialJumpGate
        slides = getattr(route, "slide_transitions", ())
        spatial=SpatialJumpGate(route.spatial_anchors,route.rope_entry_t,sync,slides) if getattr(route,"spatial_anchors",None) or getattr(route,"rope_entry_t",None) is not None or slides else None

        if spatial and spatial.anchors and sync is not None:sync.spatial_priority=True
        def should_stop() -> str:
            self.nav.check_control()
            a=time.perf_counter();frame = self.nav.adb.screencap_route();elapsed=(a+time.perf_counter())/2-t0
            if spatial:
                spatial.observe(elapsed,frame)
                if spatial.actual_rope is not None and not spatial.branch_ok():return "spatial_mismatch"
            if self.combat.looks_like_relay_overlay(frame):return "relay"
            if progress_guard and self.combat._has_bottom_run_controls(frame) and not self.combat.is_3v3_boss_battle(frame):
                bad=progress_guard.observe(elapsed,frame)
                if bad:return bad
            if sync and self.combat._has_bottom_run_controls(frame) and not self.combat.is_3v3_boss_battle(frame):
                outcome=sync.observe(elapsed,frame)
                if outcome:return outcome
            if full:
                marker=observed_marker(frame,self.combat,self.nav.vision,full=True)
                if marker in ("relay","unsafe","interrupted","complete"):return marker
                guard.observe(elapsed,marker if marker in ("boss","shop") else ("run" if self.combat._has_bottom_run_controls(frame) else ""))
                if marker in ("boss","shop") or self.combat._looks_like_active_combat_hud(frame):
                    no_hud_streak[0]=0
                    return ""
                no_hud_streak[0]+=1
                return "no_hud" if no_hud_streak[0]>=5 else ""
            if self.combat.is_3v3_boss_battle(frame):
                # Secondary tight-ROI OCR verification so pitch-black/lava maps NEVER falsely abort a route!
                if self.combat.is_3v3_boss_battle(frame, vision=self.nav.vision):
                    return "boss"
            # Stop immediately on 卡片商店, 选择忍者接力/跳过 (death!), 观战, or settlement (HUD gone)
            if not self.combat._has_bottom_run_controls(frame) and not self.combat.is_dragon_ride(frame):
                no_hud_streak[0] += 1
                zone_txt = read_zones_safe(
                    self.nav.vision, frame, ((320, 15, 960, 245), (420, 560, 860, 718))
                )
                if "卡片商店" in zone_txt:
                    return "shop"
                if any(k in zone_txt for k in ("选择忍者接力", "忍者接力", "跳过")):
                    return "relay"
                if any(k in zone_txt for k in ("观战", "复活")):
                    return "dead"
                if any(k in zone_txt for k in ("胜利", "失败", "结算", "表现评分", "MVP", "点击任意位置继续")):
                    return "settlement"
                if no_hud_streak[0] >= 5:
                    return "no_hud"
            else:
                no_hud_streak[0] = 0
            return ""

        result=RoutePlayer(
            route,
            tap=lambda x, y: self.nav.adb.tap(x, y, jitter=0, delay_after=0.0),
            swipe=lambda x, y, x2, y2, d: self.nav.adb.swipe(x, y, x2, y2, duration_ms=d, delay_after=0.0, humanize=False),
            should_stop=should_stop,
            touch_frame=self.nav.adb.inject_touch_frame,
            release_touches=self.nav.adb.release_route_touches,
            async_stop_watcher=True,
            stop_check_interval=0.12, visual_sync=sync, input_guard=guard.allow if guard else None, spatial_gate=spatial,
        ).play(t0=t0)
        logger.info("[3V3跑法] %s 结束原因=%s",route.name,result)
        return True

    def _play_one_match(self, m3: Optional[dict] = None, card_group_verified: bool = False) -> bool:
        """Full 3V3 casual match flow:
        匹配模式/返回队伍 -> 难度选择 -> 单人匹配 -> 队列等待(不点头像) -> 决策时间(识图/核验卡组/点完成)
        -> 5-4-3-2-1读条进图 -> run_3v3_until_settled(跑法钩子/卡片商店/真Boss爆发/4步结算)。
        In-flight matches (after match pop into ban/prep/combat) inhibit ClanWar/Wudao preemption
        until settlement so a live 3V3 game is never abandoned mid-match (no AFK/escape credit penalty).
        """
        prev_preempt_inh = bool(getattr(self.nav, "_preempt_inhibited", False))
        try:
            return self._play_one_match_inner(
                m3=m3,
                card_group_verified=card_group_verified,
                prev_preempt_inh=prev_preempt_inh,
            )
        finally:
            setattr(self.nav, "_preempt_inhibited", prev_preempt_inh)

    def _play_one_match_inner(
        self,
        m3: Optional[dict] = None,
        card_group_verified: bool = False,
        prev_preempt_inh: bool = False,
    ) -> bool:
        m3 = m3 or self.cfg.get("duel", {}).get("mode_3v3", {})
        want_card_group = self.parse_card_group(m3.get("card_group", "卡组4"))

        self._dismiss_3v3_intro_popups()
        img = self.nav.capture(check_drift=False)
        ranked_kw = self._ranked_confirm_text(img)
        if ranked_kw:
            return self._abort_ranked(ranked_kw)

        # Enter 匹配模式 (Match #1) OR 返回队伍 (Match #2+) — NEVER 排位模式!
        if not self._in_match_mode_lobby(img):
            m_btn = self.nav.vision.find_text(img, ["匹配模式", "返回队伍", "开始匹配", "快速匹配"], roi=(620, 420, 940, 560))
            if m_btn and "排位" not in m_btn.text:
                logger.info("[3V3] 点击「%s」(%d, %d) 进入匹配大厅...", m_btn.text, m_btn.cx, m_btn.cy)
                self.nav.tap(m_btn.cx, m_btn.cy, wait=2.0, check_drift=False)
            else:
                logger.warning("[3V3] 未识别到「匹配模式/返回队伍」按钮，拒绝盲点固定坐标（防误触排位模式）。")
                return False

        chk = self.nav.capture(check_drift=False)
        ranked_kw = self._ranked_confirm_text(chk)
        if ranked_kw:
            return self._abort_ranked(ranked_kw)
        if not self._in_match_mode_lobby(chk):
            logger.warning("[3V3] 点击匹配模式后未核验进入匹配大厅，中止本场。")
            return False

        active_difficulty = self._select_difficulty_if_needed()

        # Queue -> Match Found -> Pre-match 决策时间 -> 5-4-3-2-1 Countdown & Loading -> Real Combat HUD!
        from nmd3.core.route import detect_difficulty, detect_map_name

        match_map_name = ""
        match_difficulty = active_difficulty
        prep_done_clicked = False
        prep_loading_extended = False
        # ALWAYS tap white '>' arrow (1205, 528) inside 决策时间 BEFORE clicking 完成 so the chosen 卡组N
        # actually enters this match (clicking 完成 hides the white '>' arrow!).
        prep_card_checked = False
        prep_card_tries = 0
        ban_checked=False
        countdown_seen=None
        queue_start = time.time()
        queue_timeout_sec = 210.0  # up to 3.5 min queue + 90s prep + loading
        prepared_routes={}
        prepared_key=None
        match_context=""
        initial_frame=None
        initial_t0=None
        last_loading_ocr=0.
        def prepare_routes():
            nonlocal prepared_key,prepared_routes
            key=(match_difficulty or active_difficulty,match_map_name,match_context)
            if not all(key[:2]) or key==prepared_key:return
            prepared_routes=self._prepare_pvp_routes(*key)
            prepared_key=key

        while (time.time() - queue_start) < queue_timeout_sec:
            self.nav.check_control()
            cap_a=time.perf_counter();frame = self.nav.adb.screencap_route() if prep_done_clicked else self.nav.adb.screencap_fast();cap_b=time.perf_counter()

            # Fast-path: did TRUE 3V3 combat HUD appear after loading bar?
            # STRICT: must have bottom Flip+Jump controls AND zero non-combat text!
            if prep_done_clicked and self.combat.is_3v3_route_start_hud(frame):
                setattr(self.nav, "_preempt_inhibited", True)
                initial_frame=frame;initial_t0=(cap_a+cap_b)/2
                break
            if self.combat._has_bottom_run_controls(frame):
                chk_txt = self.nav.vision.read_text_concat(frame, roi=(0, 0, 1280, 220))
                if not any(
                    bad in chk_txt
                    for bad in ("决策时间", "战场信息", "队友卡牌", "个人信息", "搭配", "好友", "最近", "匹配中", "3V3决斗场")
                ):
                    setattr(self.nav, "_preempt_inhibited", True)
                    logger.info(
                        "[3V3] ✓ 读条结束，正式进入战斗画面！(地图=%s, 难度=%s)",
                        match_map_name or "未识别", match_difficulty or "未知",
                    )
                    initial_frame=frame;initial_t0=(cap_a+cap_b)/2
                    break

            if prep_done_clicked and time.perf_counter()-last_loading_ocr<.7:
                self.nav.sleep(.025);continue
            last_loading_ocr=time.perf_counter()
            boxes = self.nav.vision.ocr(frame)
            flat = "".join(b.text for b in boxes)

            # Hard anti-ranked guard at every pre-match frame
            ranked_kw = next((k for k in self.RANKED_CONFIRM_KEYWORDS if k in flat), "")
            if ranked_kw:
                return self._abort_ranked(ranked_kw)

            # Never let accidental 个人信息 overlay block prep/queue (close via X (1165, 92)!)
            if "个人信息" in flat and ("搭配" in flat or "作战小队" in flat):
                logger.info("[3V3] 检测到个人信息浮层，立即点 X (1165, 92) 关闭...")
                self.nav.tap(1165, 92, wait=0.8, check_drift=False)
                continue

            # A confirmed recharge screen is an interruption, not a failure of
            # an ordinary page merely showing a wallet balance.
            page = self.nav.detect_page(frame)
            if page == "recharge_popup":
                recovered = self.nav.handle_global_popups(frame)
                if self.nav.detect_page(recovered) == "recharge_popup":
                    return False
                continue
            if GameNavigator.looks_like_payment_request_text(self.nav.vision.read_text_concat(frame, roi=(300,180,1000,640)) or ""):
                self.nav.tap_text(["取消","关闭","放弃"], roi=(160,420,900,718), wait=.8, img=frame, check_drift=False)
                return False
            # Handle a genuine reconnect prompt even with the underlying queue
            # or preparation text still visible.
            if self._tap_queue_reconnect(frame):
                continue

            # Back on Home unexpectedly?
            if page == "home":
                logger.warning("[3V3] 匹配等待期间已退回主界面，中止本场。")
                return False

            # Detect closed / off-hours modal or toast immediately (don't stall 210s after 20:00/23:00 close!)
            if any(k in flat for k in ("不在开放时间", "匹配已关闭", "暂未开放", "未到开放时间", "休赛期")):
                logger.info("[3V3] 检测到匹配关闭/非开放时段提示，立即取消排队并退出本场。")
                if "匹配中" in flat:
                    self.nav.tap(1234, 691, wait=1.0, check_drift=False)
                return False

            if "禁卡时间" in flat or "决策时间" in flat:
                # Match popped: protect active game from mid-match preemption (avoids escape credit penalty!)
                setattr(self.nav, "_preempt_inhibited", True)
                stage="ban" if "禁卡时间" in flat else "prep"
                timer=re.search(r"\d+",self.nav.vision.read_text_concat(frame,roi=(550,0,730,78)) or "")
                value=int(timer.group()) if timer else None
                if value is not None and (countdown_seen is None or stage!=countdown_seen[0] or value<countdown_seen[1]):
                    countdown_seen=(stage,value);queue_start=time.time()
                if stage=="ban":
                    if not ban_checked:
                        self._ban_cards_in_prep(frame)
                        ban_checked=True
                    self.nav.sleep(.2)
                    continue
            # Pre-match 决策时间 prep room!
            if any(k in flat for k in ("决策时间", "战场信息", "队友卡牌", "我的卡牌")):
                if not match_map_name:
                    info_txt = self.nav.vision.read_text_concat(frame, roi=(720, 130, 1120, 220))
                    match_map_name = detect_map_name(info_txt) or detect_map_name(flat) or match_map_name
                    match_difficulty = detect_difficulty(info_txt) or detect_difficulty(flat) or match_difficulty
                    if match_map_name:
                        logger.info("[3V3战前] 识别到本局战场：%s (%s)！", match_map_name, match_difficulty or active_difficulty)
                # Keep only named effects from the battlefield-effect panel (not full-screen card names like 群体诅咒盾!).
                effect_names=("优惠","弱火","弱雷","禁锢","混乱","死穴","幸运","弱水","弱风","绝境","独行","镜像","统一","手雷","过载","咒盾","魑魅","盾墙","饲敌","强化","灼热利器","掣浪逐邪","墨龙缭舞","唤潮","灵愿之狩","舞霜裂冰")
                from nmd3.core.route_sync import normalize_effects
                eff_panel = self.nav.vision.read_text_concat(frame, roi=(570, 135, 1250, 315)) or ""
                current_effects=" ".join(e for e in effect_names if e in normalize_effects(eff_panel))
                if current_effects:match_context=current_effects
                prepare_routes()
                # Read remaining prep countdown (top-center x=580..700, y=5..60)
                cd_txt = self.nav.vision.read_text_concat(frame, roi=(580, 5, 700, 62))
                m_cd = re.search(r"(\d+)", cd_txt or "")
                cd_sec = int(m_cd.group(1)) if m_cd else 60
                # NEVER blindly click 完成 before 我的卡牌 fades in and configured 卡组N is verified!
                if not prep_card_checked:
                    if "我的卡牌" not in flat:
                        if cd_sec > 10:
                            logger.info("[3V3战前] 等待「我的卡牌」蓝条与白色箭头淡入完成(剩余%ds)...", cd_sec)
                            self.nav.sleep(0.8)
                            continue
                        prep_card_checked = True
                    else:
                        prep_card_tries += 1
                        if self._select_card_group_in_prep(frame, want_card_group):
                            prep_card_checked = True
                        elif prep_card_tries >= 3 or cd_sec <= 10:
                            logger.warning("[3V3战前] 卡组%d切换尝试%d次仍未核验，继续准备防超时。", want_card_group, prep_card_tries)
                            prep_card_checked = True
                        continue
                if not prep_done_clicked:
                    b_done = self.nav.vision.find_text(frame, ["完成"], roi=(920, 580, 1260, 718))
                    if b_done is not None:
                        logger.info("[3V3战前] 卡组核验完毕，点击「完成」(%d, %d)，等待 5-4-3-2-1 倒计时与读条进图...", b_done.cx, b_done.cy)
                        self.nav.tap(b_done.cx, b_done.cy, wait=1.0, check_drift=False)
                        prep_done_clicked = True
                        if not prep_loading_extended:
                            queue_timeout_sec += 60.0  # Never abandon a match mid-countdown/loading (prevents AFK penalty!)
                            prep_loading_extended = True
                        continue
                self.nav.sleep(0.12 if prep_done_clicked else 0.5)
                continue

            # Bounced all the way back to 3V3 Main ('返回队伍' / '匹配模式') after room dissolve/dodge? Re-enter Match Lobby!
            if "3V3决斗场" in flat and any(k in flat for k in ("返回队伍", "匹配模式")):
                setattr(self.nav, "_preempt_inhibited", prev_preempt_inh)
                logger.info("[3V3] 等待期间退回3V3主界面，重新点击匹配入口返回大厅...")
                prep_done_clicked = False
                prep_card_checked = False
                prep_card_tries = 0
                ban_checked=False;countdown_seen=None
                match_map_name = ""
                match_difficulty = active_difficulty
                match_context = ""
                prepared_key = None
                prepared_routes = {}
                queue_start = time.time()
                if not self.nav.tap_text(["返回队伍", "匹配模式"], roi=(460, 360, 1250, 580), wait=1.6, img=frame, check_drift=False):
                    logger.warning("[3V3] 3V3主界面未识别到「返回队伍/匹配模式」按钮，停止盲点。")
                    return False
                continue

            # The outer time check predates lobby setup. A dodge or a slow
            # transition can also return us here after the last safe start.
            if "选择战场难度" in flat:
                logger.warning("[3V3] 难度弹窗未关闭，停止排队。")
                return False
            if (any(k in flat for k in ("单人匹配", "开始匹配"))
                    and not any(k in flat for k in ("匹配中", "预计时间"))
                    and not self.can_start_new_match()):
                logger.info("[3V3] 已进入关场保护时段，不再发起匹配。")
                return False

            # Still in idle Match Lobby (not queued yet)? Click 单人匹配!
            # Non-ideal guard: if another player dodged during 决策时间 and bounced us back to Lobby/Queue,
            # reset prep_done_clicked / prep_card_checked / queue_start so re-matched room STILL switches deck & clicks 完成!
            if "单人匹配" in flat and "匹配中" not in flat and "预计时间" not in flat:
                setattr(self.nav, "_preempt_inhibited", prev_preempt_inh)
                if prep_done_clicked or prep_card_checked or match_map_name:
                    logger.info("[3V3] 检测到对局流局/退回匹配大厅，重置战前卡组与准备状态后重新匹配。")
                    prep_done_clicked = False
                    prep_card_checked = False
                    prep_card_tries = 0
                    ban_checked=False;countdown_seen=None
                    match_map_name = ""
                    match_difficulty = active_difficulty
                    match_context = ""
                    prepared_key = None
                    prepared_routes = {}
                    queue_start = time.time()
                b_solo = self.nav.vision.find_text(frame, ["单人匹配", "开始匹配"], roi=(450, 600, 880, 718))
                if b_solo and re.sub(r"\s+", "", b_solo.text) in ("单人匹配", "开始匹配"):
                    if not self.can_start_new_match():
                        return False
                    logger.info("[3V3] 点击「%s」(%d, %d) 开始排队...", b_solo.text, b_solo.cx, b_solo.cy)
                    self.nav.tap(b_solo.cx, b_solo.cy, wait=1.5, check_drift=False)
                    continue

            # Queued and waiting cleanly — DO NOT tap anything while 匹配中!
            if "匹配中" in flat or "预计时间" in flat:
                setattr(self.nav, "_preempt_inhibited", prev_preempt_inh)
                if prep_done_clicked or prep_card_checked or match_map_name:
                    logger.info("[3V3] 检测到战前流局重新回到匹配队列，重置战前卡组与准备状态。")
                    prep_done_clicked = False
                    prep_card_checked = False
                    prep_card_tries = 0
                    ban_checked=False;countdown_seen=None
                    match_map_name = ""
                    match_difficulty = active_difficulty
                    match_context = ""
                    prepared_key = None
                    prepared_routes = {}
                    queue_start = time.time()
                self.nav.sleep(1.0)
                continue

            # Match-found confirm / accept popup (strictly NEVER 取消 / 拒绝 / 排位!)
            if self._tap_match_loop_button(frame):
                continue

            # Loading progress bar / 5-4-3-2-1 screen: grab map name if not yet seen, wait cleanly!
            if not match_map_name:
                m_try = detect_map_name(flat)
                if m_try:
                    match_map_name = m_try
                    match_difficulty = detect_difficulty(flat) or match_difficulty
                    prepare_routes()
            self.nav.sleep(0.12 if prep_done_clicked else 0.45)
        else:
            logger.warning("[3V3] 匹配/备战超时 (%.0fs) 未进入战斗，取消匹配并中止本场。", queue_timeout_sec)
            end_f = self.nav.capture(check_drift=False)
            if "匹配中" in self.nav.vision.read_text_concat(end_f):
                self.nav.tap(1234, 691, wait=1.0, check_drift=False)  # red cancel-queue X
            return False

        # Live 3V3 match: Segment 1 & Segment 2 route hooks + 卡片商店 + strict Boss-only burst + 4-screen settlement!
        final_diff = match_difficulty or active_difficulty
        allow_relay = bool(m3.get("relay_enabled", False))
        auto_like = bool(m3.get("auto_like_teammates", False))
        def play_selected(seg,t0):
            if prepared_key is None or prepared_key[:2]!=(final_diff,match_map_name):return False
            if seg not in ("first","second"):return False
            return self._play_route_segment(final_diff,match_map_name,seg,t0,prepared_routes.get(seg,(None,None)))
        return self.combat.run_3v3_until_settled(
            max_seconds=360,
            label="3V3匹配",
            save_settlement=True,
            on_segment_start=play_selected,
            initial_frame=initial_frame, initial_t0=initial_t0,
            custom_second_route=bool(prepared_key and prepared_key[:2]==(final_diff,match_map_name) and prepared_routes.get("second",(None,None))[0]),
            allow_relay=allow_relay,
            auto_like=auto_like,
        )

    @staticmethod
    def parse_reputation(text: str, today: str, *, cn_now=None) -> dict:
        """Parse 信誉分 & 信誉分记录 OCR (supports BOTH '今天HH:MM' and 'MM-DD HH:MM', plus standalone 100).
        Optional cn_now filters the actual game day (05:00 Beijing time to now).
        Without cn_now calendar-day parsing is retained for existing callers.
        """
        flat = (text or "").replace(" ", "")
        score = None
        m = re.search(r"信誉分[:：](\d{1,3})", flat)
        if m:
            score = int(m.group(1))
        else:
            m_alt = re.search(r"信誉分已满.*?(\d{2,3})", flat)
            if m_alt:
                score = int(m_alt.group(1))
        rows = []
        has_older_date = False
        pattern = r"(匹配赛|排位赛)(今天|\d{2}-\d{2})(\d{2}:\d{2})([+-]?\d+)([+-]?\d+)(正常比赛结算|消极比赛(?:[（(][^）)]*[）)])?|中途退出|逃跑|挂机|违规)"
        if cn_now is not None:
            cn = timezone(timedelta(hours=8))
            cn_now = cn_now.astimezone(cn) if cn_now.tzinfo else cn_now.replace(tzinfo=cn)
            day_start = (cn_now - timedelta(hours=5)).replace(hour=5, minute=0, second=0, microsecond=0)
            today = cn_now.strftime("%m-%d")
        for m in re.finditer(pattern, flat):
            day_tag = m.group(2)
            row_date = today if day_tag == "今天" else day_tag
            within = row_date == today
            if cn_now is not None:
                # Use the actual date within both calendar dates spanning the reset,
                # including a year rollover; unknown/stale date must not count.
                possible = {d.strftime("%m-%d"): d for d in (cn_now.date(), day_start.date())}
                date_obj = possible.get(row_date)
                within = False
                if date_obj is not None:
                    hour, minute = map(int, m.group(3).split(":"))
                    if 0 <= hour < 24 and 0 <= minute < 60:
                        row_time = datetime(date_obj.year, date_obj.month, date_obj.day, hour, minute, tzinfo=cn_now.tzinfo)
                        within = day_start <= row_time <= cn_now
                        if row_time > cn_now:
                            continue  # Future/misread time is not an older-row boundary.
            if within:
                rows.append({
                    "type": m.group(1),
                    "date": row_date,
                    "time": m.group(3),
                    "score_delta": int(m.group(4)),
                    "exp_delta": int(m.group(5)),
                    "reason": m.group(6),
                })
            else:
                has_older_date = True
        today_passive = sum(1 for r in rows if r["reason"] != "正常比赛结算")
        return {
            "score": score,
            "today_matches": len(rows),
            "today_normal": len(rows) - today_passive,
            "today_passive": today_passive,
            "today_score_delta": sum(r["score_delta"] for r in rows),
            "today_exp_delta": sum(r["exp_delta"] for r in rows),
            "has_older_date": has_older_date,
            "rows": rows,
        }

    def _record_reputation(self) -> dict:
        """Open 个人数据 (1054,60) -> 信誉分 -> 信誉分记录 ONCE after daily tasks finish;
        auto-scroll through the log table until a non-today row appears so ALL of today's matches are reported!
        """
        if not self._tap_top_icon("个人数据"):
            return {}
        img = self.nav.capture(check_drift=False)
        self.nav.tap_text(["信誉分"], roi=(600, 80, 960, 180), wait=1.3, img=img, check_drift=False)
        panel = self.nav.capture(check_drift=False)
        cn_now = datetime.now(timezone(timedelta(hours=8)))
        today_str = cn_now.strftime("%m-%d")
        # Click 信誉分记录 (797, 351) so we get both score ('信誉分：100') AND ALL today's match rows!
        b_rec = self.nav.vision.find_text(panel, ["信誉分记录"], roi=(620, 290, 940, 410))
        if b_rec:
            self.nav.tap(b_rec.cx, b_rec.cy, wait=1.3, check_drift=False)
            seen_keys = set()
            all_rows: List[Dict[str, Any]] = []
            score = None
            for scroll_i in range(12):
                log_img = self.nav.capture(check_drift=False)
                # Crop to the centered 信誉分记录 modal table ROI to keep background text out
                log_txt = self.nav.vision.read_text_concat(log_img, roi=(200, 145, 1085, 665))
                page_rep = self.parse_reputation(log_txt, today_str, cn_now=cn_now)
                if scroll_i == 0 and not page_rep.get("rows") and not page_rep.get("has_older_date"):
                    self.nav.sleep(0.8)
                    log_img = self.nav.capture(check_drift=False)
                    log_txt = self.nav.vision.read_text_concat(log_img, roi=(200, 145, 1085, 665))
                    page_rep = self.parse_reputation(log_txt, today_str, cn_now=cn_now)
                if score is None and page_rep.get("score") is not None:
                    score = page_rep["score"]
                added = 0
                for r in page_rep.get("rows", []):
                    key = (r["type"], r["date"], r["time"], r["score_delta"], r["exp_delta"], r["reason"])
                    if key not in seen_keys:
                        seen_keys.add(key)
                        all_rows.append(r)
                        added += 1
                # Stop scrolling once an older date (non-today) appears OR scrolling produced no new today rows
                if page_rep.get("has_older_date") or (scroll_i > 0 and added == 0) or (scroll_i == 0 and added == 0):
                    break
                # Slow inertia-free drag (~2 rows per step with 1+ row overlap) so zero today matches are skipped!
                self.nav.adb.swipe(620, 555, 620, 370, duration_ms=700, delay_after=0.8)
            today_passive = sum(1 for r in all_rows if r["reason"] != "正常比赛结算")
            rep = {
                "score": score,
                "today_matches": len(all_rows),
                "today_normal": len(all_rows) - today_passive,
                "today_passive": today_passive,
                "today_score_delta": sum(r["score_delta"] for r in all_rows),
                "today_exp_delta": sum(r["exp_delta"] for r in all_rows),
                "rows": all_rows,
            }
            self._close_3v3_panel("个人数据")
        else:
            # Fallback: extract large score number from main 信誉分 banner (340..530, 190..300)
            rep = self.parse_reputation(self.nav.vision.read_text_concat(panel), today_str, cn_now=cn_now)
            rep.pop("has_older_date", None)
            if rep.get("score") is None:
                sc_txt = self.nav.vision.read_text_concat(panel, roi=(350, 200, 520, 305))
                ms = re.search(r"(\d{2,3})", sc_txt or "")
                if ms:
                    rep["score"] = int(ms.group(1))
        self._close_3v3_panel("个人数据")

        if rep.get("score") is not None:
            log_fn = logger.warning if (rep.get("today_passive", 0) > 0 or rep.get("today_score_delta", 0) < 0) else logger.info
            row_briefs = [
                f"{r['time']}({r['type']},{r['score_delta']:+d}/{r['exp_delta']:+d},{r['reason']})"
                for r in rep.get("rows", [])
            ]
            log_fn(
                "[3V3每日信誉汇报] 当前信誉分=%s | 今日全部场次=%d场（正常%d / 消极%d）| 信誉分变化=%+d | 信誉经验变化=%+d%s",
                rep["score"],
                rep["today_matches"],
                rep.get("today_normal", rep["today_matches"] - rep["today_passive"]),
                rep["today_passive"],
                rep["today_score_delta"],
                rep.get("today_exp_delta", 0),
                f" | 明细: {'、'.join(row_briefs)}" if row_briefs else "",
            )
            try:
                import json as _json
                log_base = Path(getattr(self.nav, "log_dir", None) or "logs")
                log_path = log_base / "3v3_reputation.json"
                log_path.parent.mkdir(parents=True, exist_ok=True)
                history = []
                if log_path.exists():
                    history = _json.loads(log_path.read_text(encoding="utf-8"))
                history.append({"date": datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M"), **rep})
                log_path.write_text(_json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception as exc:
                logger.warning("[3V3信誉] 记录保存失败：%s", exc)
        return rep

    def _ensure_on_3v3_main(self) -> bool:
        """If inside Match Lobby or a sub-panel, return cleanly to 3V3决斗场 main screen."""
        for _ in range(4):
            self._dismiss_3v3_intro_popups()
            cur = self.nav.capture(check_drift=False)
            if self._is_3v3_main(cur):
                return True
            pg = self.nav.detect_page(cur)
            if pg in ("home", "duel"):
                # Already left 3V3 completely — NEVER tap (56, 46) onto Home's 绝忍/忍阶 avatar!
                return False
            if self._in_match_mode_lobby(cur):
                if "匹配中" in self.nav.vision.read_text_concat(cur):
                    self.nav.tap(1234, 691, wait=1.0, check_drift=False)
                self.nav.tap(56, 46, wait=1.4, check_drift=False)
                continue
            xb = self.nav.vision.find_close_x_button(cur, roi=(720, 40, 1270, 260))
            if xb:
                self.nav.tap(xb[0], xb[1], wait=1.0, check_drift=False)
            else:
                self.nav.tap(56, 46, wait=1.2, check_drift=False)
        return self._is_3v3_main(self.nav.capture(check_drift=False))

    @staticmethod
    def _cn_now(now=None) -> datetime:
        tz = timezone(timedelta(hours=8))
        return datetime.now(tz) if now is None else (now.astimezone(tz) if now.tzinfo else now.replace(tzinfo=tz))

    @classmethod
    def close_hour_cn(cls, now=None) -> int:
        """Official 3V3 matching close hour in Beijing Time: 20:00 on Sat/Sun, 23:00 on Mon~Fri."""
        cn = cls._cn_now(now)
        return 20 if cn.weekday() >= 5 else 23

    @classmethod
    def daily_open_window(cls, now=None) -> bool:
        """Official 3V3 matching open window in China time (UTC+8, live-verified 2026-12-30 from 3V3「规则说明」):
        - Mon~Fri (weekday 0..4): 11:00~23:00 Beijing Time
        - Sat~Sun (weekday 5..6): 11:00~20:00 Beijing Time
        (Ranked is 11:00~14:00 & 19:00~23:00 Mon~Fri, 11:00~20:00 Sat~Sun; automation only plays matching.)
        """
        cn = cls._cn_now(now)
        return 11 <= cn.hour < cls.close_hour_cn(cn)

    @classmethod
    def remaining_open_minutes(cls, now=None) -> float:
        """Minutes remaining before today's Beijing Time 3V3 closing (0.0 when closed)."""
        cn = cls._cn_now(now)
        close_h = cls.close_hour_cn(cn)
        if not (11 <= cn.hour < close_h):
            return 0.0
        close_dt = cn.replace(hour=close_h, minute=0, second=0, microsecond=0)
        return max(0.0, (close_dt - cn).total_seconds() / 60.0)

    @classmethod
    def can_start_new_match(cls, now=None, min_margin_minutes: int = 10) -> bool:
        """True only while 3V3 is open AND at least ``min_margin_minutes`` remain before closing,
        preventing a new queue right before 20:00 (Sat/Sun) or 23:00 (Mon~Fri) from timing out or colliding with Clan War."""
        cn = cls._cn_now(now)
        return cls.daily_open_window(cn) and cls.remaining_open_minutes(cn) >= float(min_margin_minutes)

    @classmethod
    def seconds_until_open(cls, now=None) -> Optional[float]:
        """When Beijing time is after daily reset (05:00) and before 11:00 open, return seconds until 11:00."""
        cn = cls._cn_now(now)
        if 5 <= cn.hour < 11:
            open_dt = cn.replace(hour=11, minute=0, second=0, microsecond=0)
            return max(0.0, (open_dt - cn).total_seconds())
        return None

    @classmethod
    def should_prioritize_before_close(cls, cfg: dict, now=None, lead_minutes: int = 180) -> bool:
        """Promote 3V3 to the front of daily runs when 3V3 is enabled, currently open, and closing
        is within ``lead_minutes`` (default 3h: Sat/Sun 17:00~19:59, Mon~Fri 20:00~22:59 Beijing Time)
        so non-closing dailies (Mail/Shop/Clan/Arena) never push 3V3 past evening closing time."""
        m3 = ((cfg.get("duel", {}) or {}).get("mode_3v3", {}) or {}) if isinstance(cfg, dict) else {}
        if not bool(m3.get("enabled", False)):
            return False
        cn = cls._cn_now(now)
        if not cls.daily_open_window(cn):
            return False
        limit_m = cls.parse_time_limit_minutes(m3.get("time_limit", "90分钟"))
        eff_lead = min(240, max(int(lead_minutes), (limit_m + 60) if limit_m > 0 else int(lead_minutes)))
        return cls.remaining_open_minutes(cn) <= float(eff_lead)

    @classmethod
    def verified_daily_summary(cls, summary, cfg) -> bool:
        """Recheck the task pane when the user enables matching or raises the goal."""
        m3 = cfg.get("duel", {}).get("mode_3v3", {})
        text = str(summary or "")
        if "每日任务已全部完成" in text and text.startswith("3V3打了"):
            target = re.search(r"目标\s*([1-5])\s*条", text)
            if not target or "未核验" in text:
                return False
            return int(target[1]) >= cls.parse_task_count(m3.get("task_count", "5"))
        if m3.get("auto_match_enabled", False) and not m3.get("claim_rewards_only", False):
            return False
        return text.startswith("3V3奖励/宝箱领取 ") and any(k in text for k in ("仅领奖模式", "未开启自动匹配")) and "未核验" not in text

    def _checkpoint_can_skip(self, record) -> bool:
        return super()._checkpoint_can_skip(record) and self.verified_daily_summary(record.get("summary", ""), self.cfg)

    def run(self) -> TaskResult:
        m3 = self.cfg.get("duel", {}).get("mode_3v3", {})
        if not self.daily_open_window():
            return TaskResult(
                self.display_name,
                "skipped",
                "3V3匹配赛当前未开放（北京时间：周一至周五11:00-23:00、周六至周日11:00-20:00）；待开放后定时补做",
            )
        if m3.get("auto_match_enabled", False) and not m3.get("claim_rewards_only", False):
            if blocked := self.prepare_squad(label="3V3匹配"):
                return blocked
        if not self.nav.enter_or_reuse_hub("duel", wait=1.5, expected_pages={"duel", "mode_3v3"}):
            return TaskResult(self.display_name, "error", "无法进入决斗场")
        img = self.nav.capture()
        self._dismiss_3v3_intro_popups()
        img = self.nav.capture(check_drift=False)
        if not self._is_3v3_main(img):
            entered = False
            for _attempt in range(2):
                cur_d = self.nav.capture(check_drift=False)
                c3 = self.nav.vision.find_text(cur_d, ["3V3", "3v3"], roi=(460, 90, 1180, 680))
                if c3 is not None:
                    self.nav.tap(c3.cx, min(460, max(260, c3.cy + 160)), wait=2.2)
                else:
                    self.nav.tap(785, 360, wait=2.2)
                self._dismiss_3v3_intro_popups()
                img = self.nav.capture(check_drift=False)
                if self._is_3v3_main(img):
                    entered = True
                    break
            if not entered and any(
                k in self.nav.vision.read_text_concat(img, roi=(340, 320, 1080, 708))
                for k in ("下次开启时间", "休赛期", "赛季结算中", "暂未开放", "未开放", "开启倒计时")
            ):
                self.nav.exit_to_hub_or_home("duel", self.stay_in_hub)
                return TaskResult(self.display_name, "partial", "3V3当前未开放/开启倒计时中，暂跳过待开放后重试")
            if not entered:
                logger.warning("[3V3] 点击3V3卡片后未核验进入3V3主界面，中止（不报领取0项）。")
                self.nav.exit_to_hub_or_home("duel", self.stay_in_hub)
                return TaskResult(self.display_name, "error", "未能进入3V3主界面(未核验)，已中止")

        claimed = 0
        claim_unverified = False
        claim_only = bool(m3.get("claim_rewards_only", False))
        # Fast startup: tighten red-dot ROIs to ONLY the top-right badge corner of each icon
        # (avoids red/pink anime character artwork behind 限定活动!).
        main_img = self.nav.capture(check_drift=False)
        if m3.get("claim_limited", True):
            lim_dot = self.nav.vision.has_red_dot(main_img, roi=(822, 12, 860, 48), min_pixels=8)
            if claim_only or lim_dot:
                c, ok = self._claim_limited_activity()
                claimed += c
                if not ok:
                    claim_unverified = True
        if m3.get("claim_charging", True):
            chg_dot = self.nav.vision.has_red_dot(main_img, roi=(658, 12, 696, 48), min_pixels=8)
            if claim_only or chg_dot:
                c, ok = self._claim_season_charging()
                claimed += c
                if not ok:
                    claim_unverified = True

        # Always claim any already-completed 每日任务 rewards on entry
        progress, daily_claimed = self._read_daily_progress(claim=True)
        daily_verified = not getattr(self, "_claim_scan_unverified", False)
        claim_unverified = claim_unverified or not daily_verified
        claimed += daily_claimed
        if progress:
            self.note_progress("3v3_daily",tuple(sorted(progress.items())))

        if not m3.get("auto_match_enabled", False) or claim_only:
            self._ensure_on_3v3_main()
            self.nav.exit_to_hub_or_home("duel", self.stay_in_hub)
            status = "partial" if claim_unverified else "ok"
            suffix = "（部分领奖面板未核验打开）" if claim_unverified else ""
            why = "仅领奖模式" if claim_only else "未开启自动匹配"
            return TaskResult(self.display_name, status, f"3V3奖励/宝箱领取 {claimed} 项（{why}）{suffix}")

        want_cg = self.parse_card_group(m3.get("card_group", "卡组4"))
        card_note = f"战前决策页切换至卡组{want_cg}"
        logger.info("[3V3] %s；跑图设备=%s", card_note, self._device_profile())
        task_count = self.parse_task_count(m3.get("task_count", "5"))
        limit_min = self.parse_time_limit_minutes(m3.get("time_limit", "90分钟"))
        deadline = time.time() + limit_min * 60 if limit_min > 0 else None
        # Stopped cleanly by daily task_count / time_limit / closing window; 60 is only an internal runaway guard.
        safety_loop_cap = 60

        played = 0
        while played < safety_loop_cap:
            # Missing/failed daily pane OCR is not proof of unfinished work.
            # Do not enter another real match until at least one task read succeeds.
            if not daily_verified or not progress:
                logger.warning("[3V3每日] 每日任务面板/领奖未核验，停止本轮重复匹配，稍后复核。")
                break
            if deadline is not None and time.time() >= deadline:
                logger.info("[3V3每日] 已达任务限时%d分钟，停止匹配。", limit_min)
                break
            if progress:
                logger.info("[3V3每日] 当前进度 %s", progress)
                if self.daily_target_met(progress, task_count, solo_mode=True):
                    logger.info("[3V3每日] ✓ 单人可完成的每日任务已达标（目标%d条），收工！", task_count)
                    break
            if not {"参加3场", "击杀", "金鱼币", "伤害"}.issubset(progress):
                logger.warning("[3V3每日] 每日任务OCR缺少已知单人条目，无法确定仍需匹配；保留待复核。")
                claim_unverified = True
                break
            if not self.can_start_new_match():
                rem_m = self.remaining_open_minutes()
                if rem_m > 0:
                    logger.info(
                        "[3V3每日] 距北京时间3V3匹配关闭仅剩 %.1f 分钟（不足10分钟安全余量，周一至周五23:00、周六至周日20:00关闭），不启动新匹配以防超时或冲突。",
                        rem_m,
                    )
                else:
                    logger.info("[3V3每日] 已超出北京时间匹配赛开放时段（周一至周五11:00-23:00、周六至周日11:00-20:00），不启动新匹配。")
                break
            if not self._ensure_on_3v3_main():
                logger.warning("[3V3每日] 无法回到3V3主界面，停止循环。")
                break
            if not self._play_one_match(m3, card_group_verified=False):
                logger.warning("[3V3每日] 本场未能正常完成，停止循环。")
                break
            played += 1
            self._ensure_on_3v3_main()
            progress, c_daily = self._read_daily_progress(claim=True)
            daily_verified = not getattr(self, "_claim_scan_unverified", False)
            claim_unverified = claim_unverified or not daily_verified
            claimed += c_daily
            if progress:
                self.note_progress("3v3_daily",tuple(sorted(progress.items())))

        # Post-loop final claim of 限定活动 & 赛季充电站 if red dots appeared after playing!
        if played > 0:
            post_img = self.nav.capture(check_drift=False)
            if m3.get("claim_limited", True) and self.nav.vision.has_red_dot(post_img, roi=(822, 12, 860, 48), min_pixels=8):
                c, ok = self._claim_limited_activity()
                claim_unverified = claim_unverified or not ok
                claimed += c
            if m3.get("claim_charging", True) and self.nav.vision.has_red_dot(post_img, roi=(658, 12, 696, 48), min_pixels=8):
                c, ok = self._claim_season_charging()
                claim_unverified = claim_unverified or not ok
                claimed += c

        done = self.daily_target_met(progress, task_count, solo_mode=True) if progress else False
        # 仅在每日任务全部完成（或打完收工）时统一查一次今日全部场次信誉分，绝不每局结束重复查！
        rep = self._record_reputation() if (done or played > 0) else {}
        rep_txt = ""
        if rep.get("score") is not None:
            rep_txt = (
                f"；今日信誉汇报：信誉分{rep['score']}，今日共{rep['today_matches']}场"
                f"（正常{rep.get('today_normal', rep['today_matches'] - rep['today_passive'])}/消极{rep['today_passive']}），"
                f"信誉{rep['today_score_delta']:+d}/经验{rep.get('today_exp_delta', 0):+d}"
            )
        self._ensure_on_3v3_main()
        self.nav.exit_to_hub_or_home("duel", self.stay_in_hub)
        status = "ok" if (done and not claim_unverified) else "partial"
        progress_txt = "已全部完成" if done else (f"未全满 {progress}" if progress else "进度未核验")
        return TaskResult(
            self.display_name,
            status,
            f"3V3打了{played}场，领奖/宝箱{claimed}项，每日任务{progress_txt}（目标{task_count}条）；{card_note}{rep_txt}",
        )
