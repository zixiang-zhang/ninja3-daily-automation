"""Global screen navigator, page classifier, mid-task drift guard, universal escape, and safety guardrails."""

from __future__ import annotations

import logging
import random
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterable, Optional, Set, Tuple

import cv2
import numpy as np

from .adb_client import AdbClient
from .squad import squad_slot, event_slot
from .vision import ROI, VisionEngine, imwrite_unicode

logger = logging.getLogger("nmd3.nav")


def arena_rank_rise_text(text: str) -> bool:
    """Recognize the specific Arena rank-up overlay, not a generic score."""
    return "排名上升" in re.sub(r"\s+", "",text or "")


def arena_rank_rise_layout(img) -> bool:
    """The submitted 1280x720 popup has two distinct yellow/blue buttons.
    This is only a candidate cue; the rank-up title must also be verified.
    """
    if not isinstance(img,np.ndarray) or img.ndim!=3 or img.shape[:2]!=(720,1280):
        return False
    left=cv2.cvtColor(img[620:684,345:590],cv2.COLOR_BGR2HSV)
    right=cv2.cvtColor(img[620:684,715:945],cv2.COLOR_BGR2HSV)
    yellow=(left[:,:,0]>=12)&(left[:,:,0]<=43)&(left[:,:,1]>=85)&(left[:,:,2]>=170)
    blue=(right[:,:,0]>=82)&(right[:,:,0]<=115)&(right[:,:,1]>=75)&(right[:,:,2]>=135)
    return float(yellow.mean())>=.45 and float(blue.mean())>=.40


def handle_arena_rank_rise(nav, img, observed_text: str = "") -> Optional[bool]:
    """None: other screen, True: tapped verified left Confirm, False:
    rank-up recognized but not safe to tap (caller must wait/re-read).
    Never touch the blue Share button or the underlying score screen.
    """
    layout=arena_rank_rise_layout(img)
    if not arena_rank_rise_text(observed_text) and not layout:
        return None
    title=nav.vision.read_text_concat(img,roi=(455,25,825,112)) or ""
    if not arena_rank_rise_text(title):
        return False if arena_rank_rise_text(observed_text) else None
    if not layout:
        logger.warning("[竞技场] 排名上升弹窗按钮尚未核验，等待渲染，不点分享。")
        return False
    left=nav.vision.find_text(img,["确定","确认"],roi=(330,610,610,695))
    # With exact title + paired colored buttons, fallback stays at the
    # verified yellow button center even if OCR misses its glyphs.
    x,y=(left.cx,left.cy) if left and re.sub(r"\s+","",left.text) in ("确定","确认") else (467,651)
    logger.info("[竞技场] 排名上升弹窗，点击左侧黄色确定(%d,%d)，不分享。",x,y)
    nav.tap(x,y,wait=.8,check_drift=False)
    return True


def arena_weekly_settle_text(text: str) -> bool:
    """Detect Arena weekly settlement modals ('上次成绩' ranking board & '奖杯结算' delta screen).
    Strictly excludes normal Arena lobby countdown ('距离奖杯结算') and any purchase/payment dialog.
    """
    flat = re.sub(r"\s+", "", text or "")
    if not flat or any(
        bad in flat for bad in ("购买", "消耗", "勾玉", "龙玉", "充值", "支付", "补签", "￥", "¥")
    ):
        return False
    if "上次成绩" in flat:
        return True
    cleaned = flat.replace("距离奖杯结算", "")
    return "奖杯结算" in cleaned


def arena_settlement_lockout_text(text: str) -> bool:
    """Detect pre-settlement Arena freeze / lockout ('封榜 / 排位结算中 / 奖杯结算中') where
    no new Arena matches can be started until weekly settlement completes.
    Strictly excludes normal Arena lobby countdown ('距离奖杯结算 01小时49分').
    """
    flat = re.sub(r"\s+", "", text or "").replace("距离奖杯结算", "")
    if not flat:
        return False
    return any(
        k in flat
        for k in (
            "排位结算中",
            "奖杯结算中",
            "排行结算中",
            "排行榜结算中",
            "赛季结算中",
            "正在结算",
            "结算中",
            "已封榜",
            "封榜中",
            "封榜期间",
            "结算期间",
            "暂不可进入",
            "暂时无法进入",
            "无法进入竞技场",
            "暂不可开始",
            "本期已结束",
        )
    )


def arena_weekly_settle_layout(img) -> bool:
    """Fast (<1ms) visual pre-filter calibrated on live 00_cur.png (上次成绩, y=642..695 yellow=0.881)
    and 01_after_arena_weekly.png (奖杯结算, y=592..645 yellow=0.879) with dark outer black sidebars."""
    if not isinstance(img, np.ndarray) or img.ndim != 3 or img.shape[:2] != (720, 1280):
        return False
    left_dark = float((img[160:560, 10:120].max(axis=2) < 35).mean()) >= 0.80
    right_dark = float((img[160:560, 1160:1270].max(axis=2) < 35).mean()) >= 0.80
    if not (left_dark and right_dark):
        return False
    for y1, y2 in ((642, 695), (592, 645)):
        btn = cv2.cvtColor(img[y1:y2, 555:725], cv2.COLOR_BGR2HSV)
        yel = float(((btn[:, :, 0] >= 12) & (btn[:, :, 0] <= 42) & (btn[:, :, 1] >= 85) & (btn[:, :, 2] >= 150)).mean())
        if yel >= 0.60:
            return True
    return False


def handle_arena_weekly_settle(nav, img, observed_text: str = "") -> Optional[bool]:
    """Dismiss Arena weekly settlement modals safely ('上次成绩' -> '奖杯结算').
    Returns None if not a weekly settlement screen, True if tapped verified '确定',
    False if recognized but not yet safe to tap (caller should wait/re-read).
    """
    layout = arena_weekly_settle_layout(img)
    if not arena_weekly_settle_text(observed_text) and not layout:
        return None
    top_txt = nav.vision.read_text_concat(img, roi=(150, 30, 1100, 155)) or ""
    mid_txt = nav.vision.read_text_concat(img, roi=(280, 190, 1000, 475)) or ""
    bot_txt = nav.vision.read_text_concat(img, roi=(420, 560, 860, 718)) or ""
    combined = f"{top_txt} {mid_txt} {bot_txt}"
    if any(bad in combined for bad in ("购买", "消耗", "勾玉", "龙玉", "充值", "支付", "补签", "￥", "¥")):
        return None
    is_last_score = "上次成绩" in top_txt
    is_trophy_settle = "奖杯结算" in mid_txt.replace("距离奖杯结算", "")
    if not (is_last_score or is_trophy_settle):
        return False if arena_weekly_settle_text(observed_text) else None
    btn_roi = (460, 615, 820, 718) if is_last_score else (460, 560, 820, 685)
    btn = nav.vision.find_text(img, ["确定", "确认"], roi=btn_roi)
    if btn is None or re.sub(r"\s+", "", btn.text) not in ("确定", "确认"):
        return False
    safe_roi = (max(0, btn.x1 - 60), max(0, btn.y1 - 25), min(1279, btn.x2 + 60), min(719, btn.y2 + 25))
    if nav.vision.has_paid_currency(img, safe_roi, is_price_strip=False):
        logger.warning("[竞技场周结算] 确定按钮附近检出付费标识，拒绝点击。")
        return False
    label = "上次成绩" if is_last_score else "奖杯结算"
    logger.info("[竞技场周结算] 识别到「%s」结算弹窗，点击黄色确定(%d,%d)...", label, btn.cx, btn.cy)
    nav.tap(btn.cx, btn.cy, wait=1.4, check_drift=False)
    return True


def snow_spectate_scoreboard_layout(img, *, mimic=False) -> bool:
    """Real multiplayer post-death board: black side panels, five blue/gray
    damage rows, and a centered yellow 返回 button (08_combat_154s/31_resume).
    Fast reject active colorful combat; never infer death from monochrome alone.
    """
    if not isinstance(img,np.ndarray) or img.ndim!=3 or img.shape[:2]!=(720,1280):
        return False
    btn=cv2.cvtColor(img[646:689,545:735],cv2.COLOR_BGR2HSV)
    if float(((btn[:,:,0]>=12)&(btn[:,:,0]<=42)&(btn[:,:,1]>=85)&(btn[:,:,2]>=150)).mean())<.50:
        return False
    for side in (img[270:560,280:390],img[270:560,900:1050]):
        if float((side.max(axis=2)<28).mean())<.82:
            return False
    def is_score_row(y):
        h=cv2.cvtColor(img[y-22:y+22,420:875],cv2.COLOR_BGR2HSV)
        band=((h[:,:,0]>=88)&(h[:,:,0]<=126)&(h[:,:,1]>=65)&(h[:,:,2]>=80))|((h[:,:,1]<=45)&(h[:,:,2]>=65)&(h[:,:,2]<=200))
        return float(band.mean()) >= .63
    if mimic:
        # 拟态 2-5 人伤害榜居中。偶数队伍核验中间两行，奇数队伍核验中间三行。
        return all(map(is_score_row, (376, 438))) or all(map(is_score_row, (345, 407, 469)))
    return sum(map(is_score_row, (283,346,407,468,530))) >= 4


def snow_spectate_confirm_text(text: str) -> bool:
    flat=re.sub(r"\s+","",text or "")
    return ("确认离开队伍" in flat or "离开以后将不能返回队伍" in flat) and not any(
        k in flat for k in ("购买","勾玉","龙玉","消耗","充值"))


def confirm_snow_spectate_leave(nav,img,text="") -> bool:
    """Only confirm the explicit post-death leave-team prompt."""
    if not snow_spectate_confirm_text(text):
        text=nav.vision.read_text_concat(img,roi=(330,320,965,420)) or ""
    if not snow_spectate_confirm_text(text):
        return False
    b=nav.vision.find_text(img,["确定","确认"],roi=(690,485,930,575))
    if b and re.sub(r"\s+","",b.text) in ("确定","确认"):
        nav.tap(b.cx,b.cy,wait=1.1,check_drift=False)
        return True
    if isinstance(img,np.ndarray) and img.shape[:2]==(720,1280):
        h=cv2.cvtColor(img[502:550,715:900],cv2.COLOR_BGR2HSV)
        yellow=(h[:,:,0]>=12)&(h[:,:,0]<=43)&(h[:,:,1]>=85)&(h[:,:,2]>=150)
        if float(yellow.mean())>=.55:
            nav.tap(809,530,wait=1.1,check_drift=False)
            return True
    return False


def dismiss_snow_solo_statistics(nav, img) -> bool:
    """Actual snow solo death/clear statistics; only return to Buddha Hall
    through the verified bottom prompt, never a generic X near the equipment.
    """
    prompt = re.sub(r"\s+", "", nav.vision.read_text_concat(img, roi=(420,640,860,710)) or "")
    if "返回佛堂" not in prompt:
        return False
    detail = nav.vision.read_text_concat(img, roi=(200,95,1120,620)) or ""
    if sum(k in detail for k in ("关卡用时", "圣物装备", "累计获得圣物", "累计获得幽冥之魂")) < 2:
        return False
    logger.info("[雪落单人] 已核验数据统计与返回佛堂按钮，安全结束当前局。")
    if not nav.tap_text(["返回佛堂"], roi=(420,640,860,710), wait=1.6, img=img, check_drift=False):
        nav.tap(640,669,wait=1.6,check_drift=False)
    return True


def dismiss_snow_spectate_board(nav,img) -> bool:
    if not snow_spectate_scoreboard_layout(img):
        return False
    # Strong visual evidence + exact return label; if the label is missed,
    # the known boss name supports the verified yellow button position.
    b=nav.vision.find_text(img,"返回",roi=(525,625,755,707))
    boss=nav.vision.read_text_concat(img,roi=(285,147,530,232)) or ""
    if b and re.sub(r"\s+","",b.text)=="返回":
        xy=(b.cx,b.cy)
    elif "何罗神" in boss:
        xy=(640,667)
    else:
        logger.warning("[雪落多人] 观战榜返回入口未核验，等待稳定。")
        return False
    logger.info("[雪落多人] 已核验阵亡观战五人计分板，点击返回结算本人伤害。")
    nav.tap(*xy,wait=.9,check_drift=False)
    after=nav.adb.screencap_fast()
    confirm_snow_spectate_leave(nav,after)
    return True


class StopRequested(Exception):
    """Raised cleanly when user clicks Stop / Pause."""


class SkipTaskRequested(StopRequested):
    """Raised cleanly when user clicks Skip on the currently running module in the GUI.
    Inherits from StopRequested so inner module/combat exception handlers always propagate it
    without swallowing, while DailyRunner catches SkipTaskRequested before StopRequested to
    safely return Home, mark only that module skipped, and continue the remaining queue!
    """


class KickedOfflineError(Exception):
    """Raised when another device logged into the account (顶号)."""


class ClanWarPreemptError(Exception):
    """Raised at Sat/Sun 20:00 (China Time) to preempt all running tasks and jump straight into Clan War."""


class WudaoKnockoutPreemptError(ClanWarPreemptError):
    """Raised at Beijing 19:30 (champion guess) / 19:58-21:55 (knockout rounds) to preempt all tasks
    and jump straight into 武道大会 to camp voting & winning gift-box claims until finals finish."""

    def __init__(self, message: str = "", phase: str = "knockout"):
        super().__init__(message)
        self.phase = phase


class TaskTimeoutError(Exception):
    """Raised when a task has no new verified progress for safety.task_timeout_sec.

    check_control() 在每次 sleep/capture/tap 前检查任务 deadline，超时即抛
    本异常打断卡死/无限循环的模块；BaseTask.execute 捕获后退回主界面并
    返回 partial（不写 checkpoint），下次重跑从断点续做。
    """

    def __init__(self, label: str = "", timeout_sec: float = 0.0):
        self.label = label
        self.timeout_sec = timeout_sec
        super().__init__(f"任务「{label}」连续 {timeout_sec:g}s 无已核验进展")


class PageDriftError(Exception):
    """Raised when current screen unexpectedly drifted away from the active task's expected page(s)."""

    def __init__(self, expected: Set[str], actual: str, note: str = "", by_invite: bool = False):
        self.expected = set(expected)
        self.actual = actual
        self.by_invite = bool(by_invite)
        msg = f"检测到页面偏离 (期望={sorted(self.expected)}, 当前={actual})"
        if note:
            msg += f" {note}"
        super().__init__(msg)


class GameNavigator:
    """High-level safe interaction layer on top of AdbClient + VisionEngine.

    Features:
    - Real-time page classifier (`detect_page`) across all 25+ Ninja Must Die 3 screens.
    - Mid-task page-drift guard (`set_expected_pages` / `assert_page`): if user switches to
      Friends/Backpack/Home/any wrong screen mid-task, immediately aborts blind clicks and
      triggers automatic return-home + task checkpoint resume!
    - Universal `return_home()` capable of escaping ANY screen, modal, combat pause, or stuck overlay.
    - Hard resource safety guards (strict no 勾玉, no RMB, no cancelling cabin training, reject invites).
    """

    HOME_COORDS = {
        "rank": (55, 65),
        "battlepass": (55, 200),
        "cabin": (140, 200),
        "activity": (55, 285),
        "patrol": (140, 285),
        "friends": (55, 365),
        "chat": (55, 450),
        "backpack": (55, 535),
        "maotai": (140, 365),  # Dynamically located on Home left panel (row 3 or row 4) via home_maotai template
        "top_limited": (505, 52),
        "mail": (1148, 42),
        "settings": (1250, 42),
        "ninja": (55, 650),
        "squad": (152, 650),
        "weapon": (255, 650),
        "treasure": (360, 650),
        "scroll": (465, 650),
        "shop": (574, 650),
        "summon": (678, 650),
        "right_limited": (995, 160),
        "story": (980, 300),
        "clan": (1035, 455),
        "assembly": (865, 595),
        "duel": (1115, 610),
    }

    SPEED_PROFILES = {
        "fast": {"wait_mult": 0.66, "min_wait": 0.22, "jitter_lo": 0.92, "jitter_hi": 1.04, "extra_cap": 0.04},
        "normal": {"wait_mult": 0.74, "min_wait": 0.24, "jitter_lo": 0.94, "jitter_hi": 1.08, "extra_cap": 0.08},
        "safe": {"wait_mult": 1.00, "min_wait": 0.30, "jitter_lo": 0.95, "jitter_hi": 1.15, "extra_cap": 0.16},
    }

    def __init__(
        self,
        adb: AdbClient,
        vision: VisionEngine,
        cfg: dict,
        stop_check: Optional[Callable[[], bool]] = None,
        pause_check: Optional[Callable[[], bool]] = None,
        on_screenshot: Optional[Callable[[np.ndarray], None]] = None,
        skip_check: Optional[Callable[[], bool]] = None,
    ):
        self.adb = adb
        self.vision = vision
        self.cfg = cfg
        self.safety = cfg.get("safety", {})
        self.auto_launch_game = bool(cfg.get("emulator", {}).get("auto_launch_game", True))
        # Non-opt-in screens ALWAYS enforce strict Jade/Longyu guards; opt-in items (ninja fragments,
        # jade refresh, maotai gift, extra clan pray, paid relay) take effect directly when checked!
        self.strict_no_jade: bool = True
        self.strict_no_rmb: bool = bool(self.safety.get("strict_no_rmb", True))
        self.auto_accept_clan_bounty_invite: bool = bool(
            self.safety.get("auto_accept_clan_bounty_invite", True)
        )
        self.auto_reject_invite: bool = bool(self.safety.get("auto_reject_invite", True))
        self._in_invite_battle: bool = False
        self._verified_squad_slot = None
        self._switching_squad = False
        self._invite_interrupted_task: bool = False
        prof_name = str(self.safety.get("speed_profile", "normal")).strip().lower()
        self.speed_profile: str = prof_name if prof_name in self.SPEED_PROFILES else "normal"
        self._speed_cfg = self.SPEED_PROFILES[self.speed_profile]

        self._stop_check = stop_check
        self._pause_check = pause_check
        self._skip_check = skip_check
        self._skip_inhibited: bool = False
        self._on_screenshot = on_screenshot

        log_cfg = cfg.get("logging", {})
        self.log_dir = Path(log_cfg.get("log_dir", "logs"))
        self.save_rewards = bool(log_cfg.get("save_reward_screenshots", True))
        self.save_errors = bool(log_cfg.get("save_error_screenshots", True))
        self.auto_clean_screenshots = bool(log_cfg.get("auto_clean_screenshots", True))
        self._shots_saved_count: int = 0

        self._last_img: Optional[np.ndarray] = None
        self._last_capture_ts: float = 0.0
        self._last_drift_verified_img: Optional[np.ndarray] = None
        self._last_drift_verified_ts: float = 0.0
        self._last_fg_check_ts: float = 0.0
        self._fg_check_interval: float = 10.0
        self._last_change_ts: float = time.time()
        self._freeze_inhibited: bool = False
        self._promo_fallback_idx: int = 0
        self._expected_pages: Optional[Set[str]] = None
        # 抗干扰状态：上一模块是否结束在主界面 / 是否留在共享 hub 等下一模块衔接
        # （hub_key 如 "assembly"/"duel"/"chat"，空 = 无衔接）。BaseTask 维护，
        # execute 开始前据此决定跳过强制回主界面（无缝衔接）还是先恢复自愈。
        self._last_task_ended_home: bool = True
        self._hub_handoff_key: str = ""
        # 全局看门狗：BaseTask.execute 设置的任务 deadline（time.time() 时间戳），
        # None = 未启用/已豁免。check_control 超时抛 TaskTimeoutError。
        self._task_deadline: Optional[float] = None
        self._task_deadline_label: str = ""
        self._task_timeout_sec: float = 0.0
        self._task_progress_seen: set = set()
        # 最高优先级定时抢占钩子（周六/周日北京时间20:00家族战）：非空返回触发原因时立即抛 ClanWarPreemptError。
        self._preempt_check: Optional[Callable[[], Optional[str]]] = None
        self._preempt_inhibited: bool = False
        self._in_clan_war: bool = False

    # ---------- Cooperative control & expected-page drift guard ----------

    def set_expected_pages(self, pages: Iterable[str]) -> None:
        self._expected_pages = set(pages)
        # Always require a fresh verification after changing expected pages
        self._last_drift_verified_ts = 0.0
        self._last_drift_verified_img = None

    def clear_expected_pages(self) -> None:
        self._expected_pages = None
        self._last_drift_verified_ts = 0.0
        self._last_drift_verified_img = None

    def set_task_deadline(self, timeout_sec: float, label: str = "") -> None:
        """启动无进展看门狗：连续 timeout_sec 秒无已核验进展才抛 TaskTimeoutError。
        timeout_sec <= 0 表示关闭（长蹲守类任务由 BaseTask 豁免，不调用本方法）。"""
        if timeout_sec and float(timeout_sec) > 0:
            self._task_progress_seen.clear()
            self._task_timeout_sec = float(timeout_sec)
            self._task_deadline = time.time() + float(timeout_sec)
            self._task_deadline_label = label
        else:
            self.clear_task_deadline()

    def clear_task_deadline(self) -> None:
        self._task_deadline = None
        self._task_deadline_label = ""
        self._task_timeout_sec = 0.0
        self._task_progress_seen.clear()

    def note_task_progress(self, milestone: str, state) -> bool:
        """Renew the inactivity deadline only for new, verified semantic milestones.

        A repeated frame, animation, button click, or A/B page oscillation is
        not progress. Callers must pass a hashable, verified state (e.g.
        quest counters or a claimed tier). The set is scoped to this task.
        """
        if self._task_deadline is None:
            return False
        token = (milestone, state)
        if token in self._task_progress_seen:
            return False
        self.check_control()
        self._task_progress_seen.add(token)
        self._task_deadline = time.time() + self._task_timeout_sec
        logger.debug("[看门狗] 已核验新进展 %s=%s，重新计算无进展计时", milestone, state)
        return True

    def check_control(self) -> None:
        if self._stop_check and self._stop_check():
            raise StopRequested("用户请求停止任务")
        if (not getattr(self, "_skip_inhibited", False)) and self._skip_check and self._skip_check():
            raise SkipTaskRequested("用户手动跳过当前模块")
        if self._pause_check and self._pause_check():
            # 用户暂停期间不计看门狗时间：恢复后 deadline 顺延暂停时长，
            # 避免「暂停一会儿回来任务被判超时」。
            pause_started = time.time()
            while self._pause_check():
                if self._stop_check and self._stop_check():
                    raise StopRequested("用户请求停止任务")
                if (not getattr(self, "_skip_inhibited", False)) and self._skip_check and self._skip_check():
                    raise SkipTaskRequested("用户手动跳过当前模块")
                time.sleep(0.3)
            # Re-check stop immediately after pause clears (GUI stop sets stop_event then clears pause_event!)
            if self._stop_check and self._stop_check():
                raise StopRequested("用户请求停止任务")
            if (not getattr(self, "_skip_inhibited", False)) and self._skip_check and self._skip_check():
                raise SkipTaskRequested("用户手动跳过当前模块")
            self._verified_squad_slot = None  # 暂停期间可能手动换队
            paused_dur = time.time() - pause_started
            if self._task_deadline is not None:
                self._task_deadline += paused_dur
            # Shift freeze detector anchor so resuming after >=3min pause never false-kills the game!
            self._last_change_ts += paused_dur
        if (not getattr(self, "_preempt_inhibited", False)) and getattr(self, "_preempt_check", None) is not None:
            preempt_reason = self._preempt_check()
            if preempt_reason:
                if isinstance(preempt_reason, ClanWarPreemptError):
                    raise preempt_reason
                raise ClanWarPreemptError(preempt_reason)
        if self._task_deadline is not None and time.time() >= self._task_deadline:
            raise TaskTimeoutError(self._task_deadline_label, self._task_timeout_sec)

    def sleep(self, seconds: float) -> None:
        end = time.time() + seconds
        while time.time() < end:
            self.check_control()
            time.sleep(min(0.25, max(0.0, end - time.time())))

    def _scale_wait(self, wait: float, with_extra: bool = True) -> float:
        """Apply speed_profile scaling + natural light jitter to UI navigation waits."""
        sc = self._speed_cfg
        scaled = wait * sc["wait_mult"] * random.uniform(sc["jitter_lo"], sc["jitter_hi"])
        if with_extra and self.adb is not None:
            base_extra = min(sc["extra_cap"], max(0.0, getattr(self.adb, "action_delay_ms", 120) / 1000.0) * 0.35)
            scaled += random.uniform(0.0, base_extra)
        return max(min(wait, sc["min_wait"]), scaled)

    def human_pause(self, min_s: float = 0.35, max_s: float = 0.85) -> None:
        """Natural randomized human reaction/reading pause (interruptible via stop/pause)."""
        mult = self._speed_cfg["wait_mult"]
        lo = max(0.05, min(min_s, max_s) * mult)
        hi = max(lo, max_s * mult)
        self.sleep(random.uniform(lo, hi))

    # Canonical tight UI zone ROIs (1280x720) — avoids expensive full-screen OCR on dense leaderboards/shops/chat!
    TOP_ZONE_ROI: ROI = (0, 0, 1280, 125)
    BOT_ZONE_ROI: ROI = (0, 585, 1280, 720)
    MODAL_TITLE_ROI: ROI = (300, 115, 980, 230)
    DIALOG_BTN_ROI: ROI = (260, 455, 1020, 625)
    DIALOG_MSG_ROI: ROI = (240, 215, 1040, 470)
    CENTER_BODY_ROI: ROI = (80, 125, 1200, 590)

    def _ocr_zones(self, img: np.ndarray, rois: tuple[ROI, ...]) -> list:
        if hasattr(self.vision, "ocr_multi_roi"):
            return self.vision.ocr_multi_roi(img, rois)
        if hasattr(self.vision, "ocr"):
            out = []
            for r in rois:
                out.extend(self.vision.ocr(img, roi=r))
            return out
        return []

    def _read_zones(self, img: np.ndarray, rois: tuple[ROI, ...]) -> str:
        if hasattr(self.vision, "read_text_zones"):
            return self.vision.read_text_zones(img, rois)
        return " ".join(self.vision.read_text_concat(img, roi=r) for r in rois)

    @staticmethod
    def _looks_like_combat_hud(img: np.ndarray) -> bool:
        """<1ms pixel check for active combat Flip (bottom-left) & Jump (bottom-right) HUD discs.
        Requires BOTH bright white icon pixels AND dark translucent circular discs so bright white/gold
        banners (e.g. 武道大会 champion showcase) NEVER false-trigger Android BACK game exits!
        """
        if img is None or img.size == 0 or img.shape[0] < 700 or img.shape[1] < 1200:
            return False
        left_p = img[577:667, 145:235]
        right_p = img[577:667, 1045:1135]
        lh = cv2.cvtColor(left_p, cv2.COLOR_BGR2HSV)
        rh = cv2.cvtColor(right_p, cv2.COLOR_BGR2HSV)
        lw = int(np.count_nonzero((lh[:, :, 2] >= 210) & (lh[:, :, 1] <= 55)))
        rw = int(np.count_nonzero((rh[:, :, 2] >= 210) & (rh[:, :, 1] <= 55)))
        ld = int(np.count_nonzero(lh[:, :, 2] <= 90))
        rd = int(np.count_nonzero(rh[:, :, 2] <= 90))
        return lw >= 550 and rw >= 550 and ld >= 2200 and rd >= 2200

    @staticmethod
    def _looks_like_team_loading_screen(
        img: Optional[np.ndarray],
        txt: str = "",
        allow_black_fade: bool = False,
    ) -> bool:
        """Detect co-op Boss/Bounty/Clan Boss loading transition screens (e.g. black background with
        player cards showing '0% 0%'..'100% 100%' and bottom-left smiling ninja face, live-captured
        in 20261226_200852_clan_boss_room_unknown.png) so neither room loops nor return_home()
        ever mistake loading cards for an unknown/stuck screen!
        """
        t = re.sub(r"\s+", "", txt or "")
        if any(k in t for k in ("载入中", "加载中", "连接中", "重连中")):
            return True
        if img is None or img.size == 0 or img.shape[0] < 600 or img.shape[1] < 1000:
            return False
        top_dark = float(img[:80, :].mean()) < 15.0
        right_dark = float(img[:, 1100:].mean()) < 15.0
        # NOTE: Clan War list cards permanently display '战场效果：弱火/禁锢' on bright backgrounds!
        # Only treat '战场效果' as a loading transition when accompanied by dark margins or a '%' progress bar.
        if "战场效果" in t and (
            (top_dark and right_dark)
            or (
                re.search(r"\d{1,3}%", t)
                and not any(
                    k in t
                    for k in ("先锋战", "副将战", "主将战", "团队战", "王牌对战", "终极头目战", "胜者获得", "进入战场", "查看战报", "剩余时间")
                )
            )
        ):
            return True
        if top_dark and right_dark and re.search(r"\d{1,3}%", t):
            return True
        # Pure black scene-transition fade frame ONLY when explicitly allowed (e.g. right after Start tap)
        if allow_black_fade and float(img.mean()) < 10.0 and not t:
            return True
        return False

    def _is_home_fast(self, img: Optional[np.ndarray]) -> bool:
        """Pure-template <4ms Home screen check (ZERO OCR!). Used right before any top-left back tap
        (x<=120, y<=100) so a slow-unloading page (e.g. Cabin) that JUST finished returning to Home during
        OCR NEVER gets a stale tap straight onto Home's 绝忍/忍阶 icon at (55, 65)!"""
        if img is None or img.size == 0:
            return False
        m_shop = self.vision.match_template(img, "home_shop", roi=(500, 590, 640, 710), threshold=0.82)
        m_summon = self.vision.match_template(img, "home_summon", roi=(610, 590, 745, 710), threshold=0.80)
        if m_shop and m_summon:
            m_mail = self.vision.match_template(img, "home_mail", roi=(1110, 10, 1185, 75), threshold=0.65)
            bot_bright = self.vision.mean_brightness(img, (520, 600, 720, 700))
            top_bright = self.vision.mean_brightness(img, (1110, 10, 1185, 75))
            if (m_mail and bot_bright >= 72.0) or (bot_bright >= 76.0 and top_bright >= 100.0):
                return True
        return False

    def _home_before_back(self) -> bool:
        """A slow transition may have reached Home during OCR of the previous page."""
        adb = getattr(self, "adb", None)
        capture = getattr(adb, "screencap_fast", None) or getattr(adb, "screencap", None)
        if capture is None:
            return False
        fresh = capture()
        if not self._is_home_fast(fresh):
            return False
        self._last_img = fresh
        self._last_capture_ts = time.time()
        return True

    def detect_page(self, img: np.ndarray) -> str:
        """3-Layer Zone-First Hybrid Page Classifier:
        Layer 1 (<6ms): Visual icon/button templates (Home 3-icon anchor, Call Bounty gold button).
        Layer 2 (Tight 3-strip ROI scan: top bar + bottom bar + modal title ONLY):
            Identifies 90%+ of screens & modal headers WITHOUT scanning dense 40-row leaderboards/shops/chat!
        Layer 3 (Coarse-to-fine fallback): Only scans CENTER_BODY_ROI when Layer 2 is inconclusive,
            merging with cached Layer 2 strips for 100% full-screen classification accuracy!
        """
        # ===== Layer 1: Fast Visual Templates (<6ms, zero OCR!) =====
        if self._is_home_fast(img):
            return "home"
        # Real 武道大会 top title: champion/group artwork can imitate combat discs.
        if self.vision.match_template(img,"wudao_title",roi=(95,0,660,135),threshold=.87) is not None:
            return "wudao"
        # Wudao's separate group lobby/detail title differs from its overview.
        if self.vision.match_template(img,"wudao_detail_title",roi=(95,0,440,115),threshold=.85) is not None:
            return "wudao_detail"
        # Wudao knockout bracket ('对阵图', live-verified 2026-12-29 天枢组).
        if self.vision.match_template(img,"wudao_bracket_title",roi=(95,0,380,115),threshold=.85) is not None:
            return "wudao_bracket"
        # Verified card overlay has six slots and a uniquely worded equip button.
        if self.vision.match_template(img,"abyss_card_equip_btn",roi=(1030,320,1265,413),threshold=.88) is not None:
            text=self.vision.read_text_concat(img,roi=(160,400,1150,450)) or ""
            if "深渊卡" in text and "周五" in text:return "abyss_cards"
        # 1b. Call Bounty scroll gold '我的召令悬赏' button template (<2ms)
        if self.vision.match_template(img, "call_my_btn", roi=(960, 610, 1270, 718), threshold=0.82) is not None:
            return "bounty"

        # ===== Layer 2: Tight Top + Bottom + Modal-Title Strips (never scans dense middle body!) =====
        layer2_rois = (self.TOP_ZONE_ROI, self.BOT_ZONE_ROI, self.MODAL_TITLE_ROI)
        boxes = self._ocr_zones(img, layer2_rois)
        zone_txt = "".join(b.text for b in boxes) if boxes else self._read_zones(img, layer2_rois)

        top_left = "".join(b.text for b in boxes if b.cy <= 84 and b.cx <= 540) if boxes else ""
        top_bar = "".join(b.text for b in boxes if b.cy <= 125) if boxes else ""
        bot_bar = "".join(b.text for b in boxes if b.cy >= 585) if boxes else ""
        modal_hdr = "".join(b.text for b in boxes if 115 <= b.cy <= 230 and 300 <= b.cx <= 980) if boxes else ""

        # Actual single-player Training pages: never treat map/lineup selectors as combat.
        if "选择战场" in zone_txt and ("随机战场" in zone_txt or "地图选择" in zone_txt):
            return "training_maps"
        if "单人训练" in zone_txt:
            if "进入战场" in zone_txt or "进入训练场" in zone_txt:return "training_detail"
            if "常规训练模式" in zone_txt or "地图第二部分" in zone_txt:return "training_setup"
        if "训练场" in top_bar and "历史战绩" in top_bar:return "training_hub"

        if "深渊冒险" in zone_txt and "深渊卡牌" in zone_txt:
            return "abyss_home"

        # Wudao knockout per-round voting/match list (16强赛/8强赛/4强赛/季军赛/决赛, live-verified 2026-12-29).
        if (
            any(k in top_bar for k in ("16强赛", "8强赛", "4强赛", "季军赛", "决赛", "冠军赛"))
            and any(k in f"{top_bar} {bot_bar}" for k in ("赛事对阵", "赛事流程", "查看竞猜规则", "赛事直播"))
        ):
            return "wudao_knockout"

        # Holiday / Promo / Update gift modal overlaid on dimmed Home (e.g. 万事顺意礼包 / 圣诞礼包 / 限购一次):
        # MUST be classified BEFORE top_left checks, EXCEPT never hijack Chat drawer if Chat top tabs are visible!
        is_chat_top = "私聊" in top_bar and any(k in top_bar for k in ("家族", "竞技场", "世界", "综合"))
        if (not is_chat_top) and self._looks_like_promo_gift_popup(zone_txt, bot_bar):
            return "promo_popup"

        # High-priority overlays/modals already visible in Top/Bot/Modal-Title strips
        # Exclude Warm-Snow Solo Talent Tree ('重置' + '返回主界面') from combat_confirm_exit!
        if "重置" in zone_txt and "返回主界面" in zone_txt:
            return "snow_realm"
        if (
            any(k in zone_txt for k in ("确定返回", "回到主界面", "放弃本次", "退出本局", "退出战斗", "结束本局", "返回主界面", "确认退出"))
            and not self.looks_like_payment_request_text(zone_txt)
        ):
            return "combat_confirm_exit"
        if any(k in zone_txt for k in ("回到游戏", "继续游戏")) and "暂时离开" not in zone_txt and any(
            k in zone_txt for k in ("关卡选择", "主界面", "重新开始", "退出", "放弃", "结束")
        ):
            return "combat_pause"
        if "选择忍者接力" in zone_txt:
            return "combat_relay"
        if (
            "失败不消耗饭团" in zone_txt
            or (any(k in zone_txt for k in ("再来一次", "再来一局")) and any(k in zone_txt for k in ("失败", "成功", "返回", "最高排名", "本次收集")))
            or (any(k in zone_txt for k in ("胜利", "失败")) and any(k in zone_txt for k in ("继续", "出发点", "出癸点", "表现评分", "战场进度", "获得金鱼币", "总伤害量", "MVP", "点击任意位置继续", "敌方挑战超时")))
        ):
            return "combat_result"
        if (
            arena_weekly_settle_text(zone_txt)
            and any(k in bot_bar for k in ("确定", "确认"))
            and not self.looks_like_purchase_dialog(zone_txt)
            and not self.looks_like_payment_request_text(zone_txt)
        ):
            return "arena_weekly_settle"
        if (
            arena_rank_rise_text(zone_txt)
            or "本局获得宝箱" in zone_txt
            or (
                "分享和收藏" in zone_txt
                and any(k in zone_txt for k in ("最高分", "经典模式", "疾风模式", "确定", "伤害排行", "每日悬赏", "召令悬赏"))
            )
            or (
                any(k in zone_txt for k in ("挑战成功", "挑战失败", "战斗胜利", "战斗失败", "挑战结束"))
                and any(k in bot_bar for k in ("确定", "确认", "点击此处返回", "点击继续", "点击任意位置继续", "点击任意"))
                and not self.looks_like_purchase_dialog(zone_txt)
            )
        ):
            return "combat_settle"
        if any(k in zone_txt for k in ("再抽一", "再抽十", "再抽", "再炼化", "再炼")) or (
            "恭喜获得" in zone_txt and "确定" in zone_txt
        ):
            return "reward_modal"
        if self.looks_like_recharge_shop_text(zone_txt):
            return "recharge_popup"
        if any(k in zone_txt for k in ("本周累计答对", "全部答完了")) or (
            any(k in top_bar for k in ("老板娘问答", "娘问答"))
            and not any(k in zone_txt for k in ("组别榜", "周常挑战", "经典模式", "竞技商店"))
        ):
            return "arena_quiz"
        if "删除已读" in zone_txt and "一键领取" in zone_txt:
            return "mail"

        # Spatial Header / Tab / Bottom-Bar Zone Anchors (immune to body-text collisions & skips dense middle body!)
        has_modal_hdr_cue = (self.looks_like_payment_request_text(modal_hdr) or self.looks_like_recharge_shop_text(zone_txt)
                             or any(k in modal_hdr for k in ("恭喜获得", "提示", "下线", "断开")))
        if boxes and not has_modal_hdr_cue:
            # Chat drawer top tabs (世界/家族/竞技场/地区/私聊) — never fooled by player messages in chat body!
            if "私聊" in top_bar and any(k in top_bar for k in ("家族", "竞技场", "世界", "综合")):
                return "chat"
            # Shop top-left title or bottom navigation bar (超值特惠/外观商店/限购商店/神秘商店)
            if any(k in top_left for k in ("限购商店", "煜购商", "神秘商店", "抻樘商", "推荐商店", "辊荐商", "抗荐商")) or (
                sum(1 for k in ("超值特惠", "外观商店", "限购商店", "神秘商店") if k in bot_bar) >= 2
            ):
                return "shop"
            # Bounty top-left title (每日悬赏/召令悬赏/悬赏令商店/悬赏令) — immune to '获取途径: 神秘商店'!
            if any(k in top_left for k in ("每日悬赏", "召令悬赏", "悬赏令商", "悬赏令")):
                return "bounty"
            # Battle Pass top navigation tabs (试炼奖励/月度试炼/每日试炼) — immune to quest body text!
            if any(k in top_bar for k in ("试炼奖励", "月度试炼", "每日试炼", "进阶战令")):
                return "battlepass"
            # Arena main lobby (top-right 老板娘问答 + 竞技商店 OR bottom 距离奖杯结算 + 经典模式)
            if ("老板娘问答" in top_bar and "竞技商店" in top_bar) or (
                "距离奖杯结算" in bot_bar and any(k in bot_bar for k in ("经典模式", "疾风模式"))
            ):
                return "arena"
            # Clan sub-screen titles FIRST: clan screens mention 召唤 (summoning the clan
            # boss / pray rewards), so the summon bottom-bar cue below must never win here
            # (2026-12-17 log: clan hall repeatedly misread as "summon", 5 drift retries).
            if "家族首领" in top_left:
                return "clan_boss"
            if any(k in top_left for k in ("深渊冒险", "备战副")):
                return "clan_prep"
            if "家族祈福" in top_left:
                return "clan_pray"
            # Summon screens (bottom 召唤一次/召唤十次/每日首次免费/炼化1次/炼化10次)
            if any(k in bot_bar for k in ("召唤一次", "召唤十次", "每日首次免费", "炼化1次", "炼化10次")):
                return "summon"
            # Patrol / Assembly / Workshop / Village Trial / Arena Shop / Squad titles
            # Exclude Home's top-left rank-quest tracker ('通灵兽巡逻2次' / '忍村试炼中通关1次')!
            if (
                any(k in top_left for k in ("通灵兽巡逻", "通灵兽", "巡逻"))
                and not re.search(r"巡逻\s*\d+\s*次|还差", top_left)
            ):
                return "patrol"
            if "集会所" in top_left:
                return "assembly"
            if any(k in top_left for k in ("讨伐鬼族", "讨代鬼族", "讨代魂族", "付代电旅")):
                return "weekend_event"
            if any(k in top_left for k in ("创意工坊", "创意工")):
                return "workshop"
            if "忍村试炼" in top_left and not re.search(r"通关\s*\d+\s*次|还差", top_left):
                return "village_trial"
            if any(k in top_left for k in ("竞技场商店", "竞技师嘀")):
                return "arena_shop"
            if "小队搭配" in top_left:
                return "squad"

        # ===== Layer 3: Coarse-to-Fine Center Body Fallback (ONLY runs when Layer 2 didn't classify!) =====
        center_boxes = self._ocr_zones(img, (self.CENTER_BODY_ROI,))
        center_txt = "".join(b.text for b in center_boxes) if center_boxes else self.vision.read_text_concat(img, roi=self.CENTER_BODY_ROI)
        txt = f"{zone_txt}{center_txt}"
        if not txt:
            return "unknown"

        # The new group banner leaves every Home icon readable underneath.
        if self._wudao_notice_close(img, txt):
            return "promo_popup"

        # Re-check centered overlays/modals that live strictly inside CENTER_BODY_ROI
        if "重置" in txt and "返回主界面" in txt:
            return "snow_realm"
        if (
            any(k in txt for k in ("确定返回", "回到主界面", "放弃本次", "退出本局", "退出战斗", "结束本局", "返回主界面", "确认退出"))
            and not self.looks_like_payment_request_text(txt)
        ):
            return "combat_confirm_exit"
        if any(k in txt for k in ("回到游戏", "继续游戏")) and "暂时离开" not in txt and any(
            k in txt for k in ("关卡选择", "主界面", "重新开始", "退出", "放弃", "结束")
        ):
            return "combat_pause"
        if "选择忍者接力" in txt:
            return "combat_relay"
        if (
            "失败不消耗饭团" in txt
            or (any(k in txt for k in ("再来一次", "再来一局")) and any(k in txt for k in ("失败", "成功", "返回", "最高排名", "本次收集")))
            or (("挑战失败" in txt or "挑战成功" in txt) and "返回" in txt)
        ):
            return "combat_result"
        if (
            arena_rank_rise_text(txt)
            or "本局获得宝箱" in txt
            or (
                "分享和收藏" in txt
                and any(k in txt for k in ("最高分", "经典模式", "疾风模式", "确定", "伤害排行", "每日悬赏", "召令悬赏"))
            )
            or (
                any(k in txt for k in ("挑战成功", "挑战失败", "战斗胜利", "战斗失败", "挑战结束"))
                and any(k in bot_bar for k in ("确定", "确认", "点击此处返回", "点击继续", "点击任意位置继续", "点击任意"))
                and not self.looks_like_purchase_dialog(txt)
            )
            or (
                any(k in txt for k in ("胜利", "失败"))
                and "获得奖励" in txt
                and "确定" in txt
                and not self.looks_like_purchase_dialog(txt)
            )
        ):
            return "combat_settle"
        if any(k in txt for k in ("再抽一", "再抽十", "再抽", "再炼化", "再炼")) or (
            "恭喜获得" in txt and "确定" in txt
        ):
            return "reward_modal"
        if self.looks_like_recharge_shop_text(txt):
            return "recharge_popup"
        if any(k in txt for k in ("本周累计答对", "全部答完了")) or (
            any(k in txt for k in ("老板娘问答", "娘问答"))
            and not any(k in txt for k in ("组别榜", "周常挑战", "经典模式"))
        ):
            return "arena_quiz"
        if "删除已读" in txt and "一键领取" in txt:
            return "mail"
        # Chat Drawer MUST be checked before promo_popup / Activity / Friends / Settings / Bounty / Shop / Summon,
        # because players & system broadcasts inside Chat frequently mention 活动公告/圣诞礼包/每日签到/兑换码/悬赏令!
        if (
            any(k in txt for k in ("世界频道", "综合频道", "50个字符", "已开启筛选"))
            or ("私聊" in txt and ("发送" in txt or "家族" in txt or "竞技场" in txt or "世界" in txt))
            or ("发送" in txt and "世界" in txt and "家族" in txt)
        ):
            return "chat"
        if self._looks_like_promo_gift_popup(txt, bot_bar):
            return "promo_popup"

        # Rank & Battle Pass MUST be checked before Activity / Friends, because daily/monthly quest lists
        # mention 每日签到 / 收取饭团 / 悬赏令 / 家族祈福 / 3V3!
        if any(k in txt for k in ("忍阶宝箱", "当前忍阶", "特殊忍阶", "忍阶预览")) or (
            "下一忍阶" in txt and "下一忍阶目标" not in txt
        ):
            return "rank"
        if any(k in txt for k in ("试炼奖励", "月度试炼", "每日试炼", "进阶战令", "进阶黄金战令", "今日试炼进度")):
            return "battlepass"

        if "每日签到" in txt or "本月累计签到" in txt or "忍生纪念册" in txt:
            return "activity"
        # Check limited_event BEFORE maotai & duel because the top limited-event hub contains
        # 猫太酬宾礼, 武道大会, 雪原剑客行, 雪原狼影, 修罗之剑, 雪临特惠 tabs — even when scrolled down!
        if (
            any(k in txt for k in ("雪临特惠", "修罗之剑", "武器魂匣商店", "祈愿武器", "金钥匙特惠", "雪原剑客行", "雪原狼影", "参加天枢组", "参加天璇组", "参加天玑组", "参加天权组"))
            or ("雪寂寒芒现" in txt and ("活动时间" in txt or "抽一次" in txt))
            or ("活动时间" in txt and any(k in txt for k in ("猫太酬宾礼", "每周惊喜", "参加武道大会", "忍界秘闻", "惊喜的礼物", "每日限购1个礼包")))
        ):
            return "limited_event"
        # Settings & Notice are centered modals overlaid on dimmed Home (where background 商店/召唤/家族
        # can still be OCR'd), so they MUST be checked before the generic Home keyword fallback!
        if any(k in txt for k in ("游戏画质", "特效细节", "角色语音", "动态画质加载", "兑换码", "二级密码")):
            return "settings"
        if "不停服维护公告" in txt or "防沉迷系统公告" in txt or "维护游戏公平声明" in txt:
            return "notice"
        # Home itself can display the 猫太酬宾礼 sidebar entry; classify the
        # surrounding Home navigation before that keyword to avoid a false maotai page.
        if "商店" in txt and "召唤" in txt and any(k in txt for k in ("故事", "家族", "集会所", "决斗场")):
            return "home"
        if any(k in txt for k in ("猫太酬宾礼", "喵呜·首日礼", "喵呜·次日礼", "每日限购1个礼包")):
            return "maotai"

        # Profile & Friends & Backpack
        if "个人信息" in txt and ("搭配" in txt or "录像收藏" in txt or "人气值" in txt):
            return "profile"
        if any(k in txt for k in ("好友列表", "添加好友", "收取饭团", "拜师请求", "好友请求")):
            return "friends"
        if "礼包" in txt and "碎片" in txt and ("货币" in txt or "全部" in txt or "道具" in txt):
            return "backpack"

        # Cabin & Patrol
        if any(k in txt for k in ("小屋商店", "小屋图鉴", "管理家具", "家具", "随机访问", "的小屋", "选择忍者", "选樨忍者", "开始修炼")):
            return "cabin"
        if any(k in txt for k in ("通灵兽巡逻", "领取巡逻奖励", "开始巡逻", "更换皮肤", "后巡逻结束", "巡逻中")):
            return "patrol"

        # Clan War hall/list (2026-12-20 live): strong combos only, chat
        # mentions of clan war alone must not hijack other pages.
        if (
            "家族战大厅" in txt
            or ("奖励预览" in txt and "详细规则" in txt)
            or ("领取倒计时" in txt and "本场积分" in txt)
            or ("胜者获得" in txt and "积分" in txt)
            or ("成绩总和" in txt and ("已参战" in txt or "剩余可参战时间" in txt or "团队战" in txt))
            or ("全员参战" in txt and "进入战场" in txt)
            or any(
                k in txt
                for k in (
                    "上方有战场正在进行", "下方有战场正在进行", "参与家族战即可领取",
                    "先锋战", "副将战", "主将战", "王牌对战", "终极头目战",
                )
            )
        ):
            return "clan_war"

        # Seasonal Roguelike / Warm-Snow Multi & Solo screens (BEFORE bounty/village_trial/ninja_gear because
        # Multi Lobby has '创建队伍', Multi Room has '战斗部署', Loading has 'BOSS攻击力提升', and Solo has '核心/力量'!):
        if (
            ("雪落忍界" in txt and any(k in txt for k in ("单人模式", "多人模式", "活动剩余")))
            or ("单人模式" in txt and "多人模式" in txt and "活动剩余" in txt)
            or ("多人模式" in txt and any(k in txt for k in ("日常挑战", "冲榜挑战", "队伍列表", "造成伤害", "暂无公开房间", "战斗加成")))
            or ("日常挑战" in txt and any(k in txt for k in ("点击邀请好友", "允许队员邀请好友", "队伍至少需要", "战斗部署")))
            or (
                "点击邀请好友" in txt
                and "战斗部署" in txt
                and not any(b in txt for b in ("悬赏", "家族首领", "最大接力次数", "拟态特训", "使用体验忍者"))
                and any(s in txt for s in ("日常挑战", "冲榜挑战", "允许队员邀请好友", "队伍至少需要", "何罗神", "雪落"))
            )
            or ("每日任务" in txt and "成就任务" in txt and "活动剩余" in txt)
            or ("战斗内用时" in txt)
            or ("确认选择流派" in txt)
            or ("未拾取的奖励" in txt)
            or ("尚未开始" in txt and any(k in txt for k in ("单局", "强化天赋", "选择角色", "圣物图鉴", "选择难度", "保留当前难度", "选择该难度", "七剑修罗", "离开佛堂", "细雪", "中雪", "大雪", "虐雪", "狂雪")))
            or (any(k in txt for k in ("保留当前难度", "选择该难度", "切换难度")) and any(k in txt for k in ("细雪", "中雪", "大雪", "虐雪", "狂雪")))
            or ("七剑修罗" in txt and any(k in txt for k in ("连击", "无影", "冷血", "确认选择")))
            or ("已获得秘籍" in txt and "核心" in txt and "力量" in txt)
            or ("暂时离开" in txt and "放弃本局" in txt)
        ):
            return "snow_realm"

        # 拟态特训 (BEFORE bounty & village_trial because lobby has '创建队伍/组队中' and room/preview has '战斗部署'!
        # Exclude 5-player post-death spectate board 'Lv.100 拟态特训-精英' + yellow '返回' so combat waits for teammates!):
        if (
            not snow_spectate_scoreboard_layout(img, mimic=True)
            and (
                (
                    "拟态特训" in txt
                    and "集会所" not in txt
                    and "Lv." not in txt
                    and any(
                        k in txt
                        for k in (
                            "普通模式", "挑战模式", "特训点", "环境生成中", "环境已生成",
                            "每日目标", "入门", "标准", "精英", "使用体验忍者", "组队中",
                        )
                    )
                )
                or ("战斗将在" in txt and "特性" in txt and any(k in txt for k in ("准备", "已准备", "战斗部署")))
            )
        ):
            return "mimic_training"

        # Check Bounty screens BEFORE Shop/Workshop/Duel because 我的召令悬赏 empty-state tip says
        # '召令悬赏获取途径：竞技场抽奖，神秘商店，悬赏令商店，创意工坊商店'!
        # Also exclude 3V3 match lobby ('单人匹配'/'3V3'/'排位') from the '创建队伍' cue.
        if not any(
            s in txt for s in ("超值特惠", "外观商店", "推荐商店", "距离自动刷新", "每周特惠", "限购商店", "煜购商",
                               "家族首领", "家族祈福", "备战副本", "深渊冒险")
        ) and (
            any(
                k in txt
                for k in (
                    "每日悬赏",
                    "召令悬赏",
                    "我的召令悬赏",
                    "我的召令",
                    "当前还未获得",
                    "还未获得悬赏",
                    "悬赏获取途径",
                    "赏获取途径",
                    "当前没有队伍",
                    "残卷兑换",
                    "悬赏令商店",
                    "悬赏令商",
                    "与好友组队",
                    "购买奖励次数",
                    "快捷加入",
                    "寻找队伍",
                    "寻我队伍",
                )
            )
            or ("创建队伍" in txt and not any(v in txt for v in ("单人匹配", "3V3", "3v3", "排位")))
        ):
            return "bounty"

        # Clan BEFORE Shop/Summon: clan hall/boss/pray screens contain 召唤/金钥匙 wording
        # that otherwise misclassifies as "summon" (2026-12-17 clan drift loop).
        # Exclude unjoined clan-recruitment list ('加入家族'/'创建家族'/'一键申请').
        if any(k in txt for k in ("家族祈福", "今日已祈福")):
            return "clan_pray"
        if any(k in txt for k in ("家族首领", "首领击杀")):
            return "clan_boss"
        if not any(no_c in txt for no_c in ("加入家族", "创建家族", "申请加入", "一键申请", "推荐家族")) and (
            any(k in txt for k in ("在线成员", "在线咸员", "家族换装", "家族荣誉", "家族荣老", "家族秧", "家族商店"))
            or ("声望" in txt and any(k in txt for k in ("副本", "已刷新", "巳刷新", "公告")))
        ):
            return "clan"
        if "小队更换" in txt and ("默认小队位置" in txt or "备战副本位置" in txt):
            return "unknown"  # 外部工具的“备战副本位置”不是游戏家族大厅
        if any(k in txt for k in ("备战副本", "深渊冒险", "全族进度", "个人累计进度")):
            return "clan_prep"

        # Mid-battle Roguelike buff picker (e.g. 雪落忍界「选择一项增益」) — MUST run BEFORE ninja_gear!
        if "选择一项增益" in txt:
            return "combat_buff_pick"

        # Shop, Summon, Arena (BEFORE ninja_gear because Arena Prep displays 攻击力/得分加成 on the left!)
        if any(k in txt for k in ("神龙契约", "神秘商店", "超值特惠", "限购商店", "外观商店", "推荐商店", "距离自动刷新")):
            return "shop"
        if any(k in txt for k in ("金钥宝库", "白银武库", "缘结神宫", "限定十抽", "十日签到", "结神符", "召唤一次", "召唤十次", "咒印炼化", "勾玉炼化")):
            return "summon"
        if any(k in txt for k in ("猫猫抽奖", "竞技场商店", "升组奖励")):
            return "arena_shop"
        if any(k in txt for k in ("组别榜", "周常挑战", "经典模式", "当前排名奖励", "备战道具", "备战遒具", "随机祝福", "饭团选择", "忍王之旅", "参加小组赛", "赢取荣誉和奖励")):
            return "arena"
        if (
            "购买" not in txt
            and "战场效果" not in txt
            and not any(s in txt for s in ("恭喜获得", "再炼", "再抽", "咒印炼化", "勾玉炼化"))
            and any(
                k in txt
                for k in (
                    "武器炼化",
                    "武器等级",
                    "主武器",
                    "副武器",
                    "攻击力",
                    "得分加成",
                    "已锁定",
                    "宝物强化",
                    "宝物合成",
                    "秘卷装配",
                    "切换流派",
                    "忍者属性",
                )
            )
        ):
            return "ninja_gear"

        # Assembly & Sub-screens
        if any(k in txt for k in ("悬赏奖册", "赏奖册")):
            return "bounty"
        # 讨伐鬼族活动地图与组队房（美术字 OCR 常见 讨代电旅/讨代鬼旅/付代电旅 等），必须在 village_trial 之前识别！
        if (
            bool(re.search(r"[讨付][伐代][鬼魂电][族旅]", txt))
            or ("个人贡献点" in txt and any(k in txt for k in ("全国排名", "活动商店", "刷新挑战次数")))
        ) and any(
            k in txt for k in ("贡献度", "个人贡献点", "今日奖励次数", "活动商店", "战斗部署", "全国排名", "允许队员", "刷新挑战次数")
        ):
            return "weekend_event"
        if any(k in txt for k in ("忍村试炼", "关卡列表", "剩余挑战次数")) or (
            "战斗部署" in txt and not any(g in txt for g in ("讨伐鬼族", "鬼族", "贡献度", "允许队员", "点击邀请好友", "队长"))
        ):
            return "village_trial"
        if any(k in txt for k in ("地图作品", "工坊挑战", "工坊赏金")) or ("创意工坊" in txt and "集会所" not in txt):
            return "workshop"
        if "雪落忍界" in txt and ("单人模式" in txt or "多人模式" in txt):
            return "snow_realm"
        if any(k in txt for k in ("集会所", "四象探秘")):
            return "assembly"

        # Duel & 3V3 Sub-screens (require 3V3/排位/卡包/单人匹配/决策时间 cues — never hijack generic weekend 难度选择!)
        if any(k in txt for k in ("3V3决斗场", "排位模式", "卡包商店", "单人匹配", "赛季效果介绍")) or (
            "决策时间" in txt and any(v in txt for v in ("战场信息", "队友卡牌", "我的卡牌", "金鱼币总量"))
        ) or (
            "返回队伍" in txt and ("排位" in txt or "卡包" in txt or "3V3" in txt.upper())
        ) or (
            "匹配模式" in txt and not any(w in txt for w in ("雪落忍界", "创意工坊", "竞速", "乱斗"))
        ) or ("难度选择" in txt and any(v in txt for v in ("宗师", "炼狱", "修罗", "邀请", "匹配中"))):
            return "mode_3v3"
        if (
            "决斗场" in txt
            or ("竞技场" in txt and "赛事" in txt)
            or ("当前排名第" in txt and "赛事" in txt)
            or any(k in txt for k in ("忍界第一武道大会", "武道大会"))
            or ("天枢" in txt and "天璇" in txt)
        ):
            return "duel"

        if (
            arena_weekly_settle_text(txt)
            and any(k in bot_bar for k in ("确定", "确认"))
            and not self.looks_like_purchase_dialog(txt)
            and not self.looks_like_payment_request_text(txt)
        ):
            return "arena_weekly_settle"

        # The scroll inventory shares "方案" with the squad editor. Require
        # inventory actions as well as the page name before accepting it.
        if "秘卷" in txt and "套装" in txt and any(k in txt for k in ("查看总览", "洗炼", "分解")):
            return "scroll"

        # Story & Squad screens
        if any(k in txt for k in ("小队搭配", "方案列表", "一键上阵", "设为出战", "创建方案")):
            return "squad"
        if any(k in txt for k in ("普通关卡", "忍者之书", "训练所")):
            return "story"

        return "unknown"

    def assert_page(self, expected_pages: Iterable[str], img: Optional[np.ndarray] = None) -> np.ndarray:
        """Verify current screen belongs to expected_pages; raise PageDriftError if drifted to another known page."""
        if img is None:
            img = self.capture(handle_interrupts=True, check_drift=False)
        exp_set = set(expected_pages)
        actual = self.detect_page(img)
        if actual != "unknown" and actual not in exp_set:
            raise PageDriftError(exp_set, actual)
        if actual in exp_set and actual not in ("home", "unknown", "reward_modal", "combat_active"):
            self.note_task_progress("verified_page", actual)
        return img

    def capture(self, handle_interrupts: bool = True, check_drift: bool = True) -> np.ndarray:
        """Capture current screen, clear global popups, and enforce expected-page drift guard."""
        self.check_control()
        now = time.time()
        if self.safety.get("crash_auto_restart", True) and (
            self._last_fg_check_ts == 0.0 or (now - self._last_fg_check_ts) >= self._fg_check_interval
        ):
            self._last_fg_check_ts = now
            if not self.adb.is_game_foreground():
                self._verified_squad_slot = None
                if not self.auto_launch_game:
                    logger.warning("游戏不在前台且 auto_launch_game=False，不自动启动")
                else:
                    logger.warning("检测到游戏不在前台，尝试切回/启动游戏...")
                    self.adb.launch_game()
                self._last_fg_check_ts = 0.0
                self.sleep(4.0)

        img = self.adb.screencap()
        if self._on_screenshot:
            try:
                self._on_screenshot(img)
            except Exception:
                pass

        if self._last_img is not None:
            if (
                getattr(self, "_freeze_inhibited", False)
                or getattr(self, "_in_clan_war", False)
                or self.vision.screen_diff(self._last_img, img) > 0.8
            ):
                self._last_change_ts = time.time()
            elif self.safety.get("freeze_auto_restart", False):
                freeze_sec = max(60, int(self.safety.get("freeze_restart_seconds", 180)))
                if time.time() - self._last_change_ts >= freeze_sec:
                    self._last_change_ts = time.time()
                    # Intentional static waiting/camping screens (武道大会淘汰赛/对阵图/家族战等) MUST NOT be killed!
                    cur_pg = self.detect_page(img)
                    if cur_pg in ("wudao_knockout", "wudao_bracket", "wudao", "clan_war", "clan_war_wait"):
                        logger.debug("[卡屏检测] 当前处于正常蹲守/等待页(%s)，重置计时不重启。", cur_pg)
                    elif not self.auto_launch_game:
                        logger.warning("[卡屏重启] 画面连续 %ds 无变化，但 auto_launch_game=False，不自动重启游戏。", freeze_sec)
                    else:
                        logger.warning("[卡屏重启] 画面连续 %ds 无变化，强制重启游戏恢复...", freeze_sec)
                        self._verified_squad_slot = None
                        self.adb.force_stop_game()
                        self.sleep(3.0)
                        self.adb.launch_game()
                        prev_fi = bool(getattr(self, "_freeze_inhibited", False))
                        self._freeze_inhibited = True
                        try:
                            if hasattr(self, "boot_game_to_home"):
                                self.boot_game_to_home(max_wait_sec=120.0, launch_if_needed=False)
                            else:
                                self.sleep(10.0)
                        finally:
                            self._freeze_inhibited = prev_fi
                            self._last_change_ts = time.time()
                        img = self.adb.screencap()

        if handle_interrupts:
            img = self.handle_global_popups(img)

        if check_drift and self._expected_pages is not None:
            actual = self.detect_page(img)
            if actual == "unknown" and self._looks_like_combat_hud(img):
                actual = "combat_active"
            if actual in self._expected_pages and actual not in ("home", "unknown", "reward_modal", "combat_active"):
                self.note_task_progress("verified_page", actual)
            was_invite = bool(getattr(self, "_invite_interrupted_task", False))
            if actual not in ("unknown", "reward_modal") and actual not in self._expected_pages:
                self._last_img = img
                self._last_capture_ts = time.time()
                self._last_drift_verified_ts = 0.0
                self._last_drift_verified_img = None
                self._invite_interrupted_task = False
                raise PageDriftError(
                    self._expected_pages,
                    actual,
                    note=("受邀参战已结束，将自动回到原模块断点续做" if was_invite else ""),
                    by_invite=was_invite,
                )
            if was_invite and actual in self._expected_pages:
                self._invite_interrupted_task = False
            # Only stamp drift-verified freshness on a positively identified
            # expected page. 'unknown'/'reward_modal' must NOT refresh it,
            # or the pre-tap guard would skip re-checking an unverified screen.
            if actual in self._expected_pages:
                self._last_drift_verified_img = img
                self._last_drift_verified_ts = time.time()

        self._last_img = img
        self._last_capture_ts = time.time()
        return img

    def _pre_action_drift_guard(self) -> None:
        """Ultra-fast pre-tap / pre-swipe interference guard.

        Prevents blind clicks on the wrong screen when the user manually presses Back to Home
        or switches to another screen (e.g. 武器/好友/邮件/聊天) during a wait between actions!
        NEVER fooled by an earlier `capture(check_drift=False)` call because drift freshness
        is tracked separately (`_last_drift_verified_ts` / `_last_drift_verified_img`).
        """
        if self._expected_pages is None or self.adb is None:
            return
        # Skip ONLY when a drift-CHECKED frame JUST passed (<0.50s ago, with no intervening tap/swipe!)
        if (time.time() - self._last_drift_verified_ts) < 0.50:
            return
        img = self.adb.screencap_fast()
        if img is None or img.size == 0:
            return

        # 1. Instant <4ms Home template check whenever task is NOT expecting Home
        #    (matches detect_page() tolerance so snow / red dot on mail NEVER bypasses Home detection!)
        if "home" not in self._expected_pages:
            m_shop = self.vision.match_template(img, "home_shop", roi=(500, 590, 640, 710), threshold=0.80)
            m_summon = self.vision.match_template(img, "home_summon", roi=(610, 590, 745, 710), threshold=0.78)
            if m_shop and m_summon:
                m_mail = self.vision.match_template(img, "home_mail", roi=(1110, 10, 1185, 75), threshold=0.65)
                bot_bright = self.vision.mean_brightness(img, (520, 600, 720, 700))
                top_bright = self.vision.mean_brightness(img, (1110, 10, 1185, 75))
                if (m_mail and bot_bright >= 72.0) or (bot_bright >= 76.0 and top_bright >= 100.0):
                    self._last_img = img
                    self._last_capture_ts = time.time()
                    self._last_drift_verified_ts = 0.0
                    self._last_drift_verified_img = None
                    raise PageDriftError(self._expected_pages, "home")

        # 2. If screen has no verified baseline yet OR visually jumped since last verified frame,
        #    classify full page (after clearing benign global popups) and abort immediately on drift!
        if (
            self._last_drift_verified_img is None
            or self.vision.screen_diff(self._last_drift_verified_img, img) > 4.0
        ):
            img = self.handle_global_popups(img)
            actual = self.detect_page(img)
            if actual == "unknown" and self._looks_like_combat_hud(img):
                actual = "combat_active"
            was_invite = bool(getattr(self, "_invite_interrupted_task", False))
            self._last_img = img
            self._last_capture_ts = time.time()
            if actual not in ("unknown", "reward_modal") and actual not in self._expected_pages:
                self._last_drift_verified_ts = 0.0
                self._last_drift_verified_img = None
                self._invite_interrupted_task = False
                raise PageDriftError(
                    self._expected_pages,
                    actual,
                    note=("受邀参战已结束，将自动回到原模块断点续做" if was_invite else ""),
                    by_invite=was_invite,
                )
            if was_invite and actual in self._expected_pages:
                self._invite_interrupted_task = False
            # 'unknown'/'reward_modal' is not verification: leave the verified
            # baseline/timestamp untouched so the next tap re-classifies.
            if actual in self._expected_pages:
                self._last_drift_verified_img = img
                self._last_drift_verified_ts = time.time()
        else:
            self._last_drift_verified_ts = time.time()

    def save_shot(self, img: np.ndarray, prefix: str, subfolder: str = "rewards") -> Optional[Path]:
        if subfolder == "rewards" and not self.save_rewards:
            return None
        if subfolder == "errors" and not self.save_errors:
            return None
        ts = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S")
        path = self.log_dir / subfolder / f"{ts}_{prefix}.png"
        imwrite_unicode(path, img)
        self._shots_saved_count += 1
        if self.auto_clean_screenshots and self._shots_saved_count % 20 == 0:
            try:
                from .cleanup import auto_prune_runtime_artifacts
                auto_prune_runtime_artifacts(self.log_dir)
            except Exception:
                pass
        return path

    def tap(
        self,
        x: int,
        y: int,
        wait: float = 0.8,
        jitter: int = 5,
        humanize: bool = True,
        check_drift: bool = True,
    ) -> None:
        self.check_control()
        if check_drift and self._expected_pages is not None:
            self._pre_action_drift_guard()
        self.adb.tap(x, y, jitter=jitter, delay_after=0.0)
        # Invalidate capture & drift freshness so any consecutive blind tap() without capture() STILL triggers drift guard!
        self._last_capture_ts = 0.0
        self._last_drift_verified_ts = 0.0
        if wait > 0:
            if humanize:
                self.sleep(self._scale_wait(wait, with_extra=True))
            else:
                self.sleep(wait)

    def swipe(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        ms: int = 380,
        wait: float = 0.8,
        humanize: bool = True,
        check_drift: bool = True,
    ) -> None:
        self.check_control()
        if check_drift and self._expected_pages is not None:
            self._pre_action_drift_guard()
        self.adb.swipe(x1, y1, x2, y2, duration_ms=ms, delay_after=0.0, humanize=humanize)
        self._last_capture_ts = 0.0
        self._last_drift_verified_ts = 0.0
        if wait > 0:
            if humanize:
                self.sleep(self._scale_wait(wait, with_extra=False))
            else:
                self.sleep(wait)

    def tap_text(
        self,
        keywords: str | list[str],
        roi: Optional[ROI] = None,
        wait: float = 1.0,
        img: Optional[np.ndarray] = None,
        exact: bool = False,
        check_drift: bool = True,
    ) -> bool:
        if img is None:
            img = self.capture(check_drift=check_drift)
        box = self.vision.find_text(img, keywords, roi=roi, exact=exact)
        if box is None:
            return False
        self.tap(box.cx, box.cy, wait=wait, check_drift=check_drift)
        return True

    def wait_stable(self, timeout: float = 4.0, interval: float = 0.45, diff_thresh: float = 1.8) -> np.ndarray:
        prev = self.capture(handle_interrupts=False, check_drift=False)
        eff_interval = max(0.18, interval * self._speed_cfg["wait_mult"])
        start = time.time()
        while time.time() - start < timeout:
            self.sleep(eff_interval)
            curr = self.capture(handle_interrupts=False, check_drift=False)
            if self.vision.screen_diff(prev, curr) < diff_thresh:
                return self.handle_global_popups(curr)
            prev = curr
        # Timed out while still animating: hand back the freshest frame,
        # not the last loop frame (which may already be a beat stale).
        latest = self.capture(handle_interrupts=False, check_drift=False)
        return self.handle_global_popups(latest)

    def _seasonal_accept_invite_event(self, text: str) -> str:
        """Only accept invites matching the same active, configured regional filters."""
        region = (self.cfg.get("region", {}) or {}) if isinstance(self.cfg, dict) else {}
        if not region.get("enabled",True):return ""
        from nmd3.tasks.region_hangup import seasonal_invite_matches_config
        return seasonal_invite_matches_config(text,region)

    def handle_global_popups(self, img: np.ndarray) -> np.ndarray:
        """Inspect and safely clear unexpected global popups (invites, rewards, recharge, disconnects)."""
        saved_exp = self._expected_pages
        self._expected_pages = None
        try:
            return self._handle_global_popups_inner(img)
        finally:
            self._expected_pages = saved_exp

    def _find_close_x(
        self,
        img: Optional[np.ndarray],
        roi: Optional[ROI] = None,
        threshold: Optional[float] = None,
    ) -> Optional[Tuple[int, int]]:
        fn = getattr(self.vision, "find_close_x_button", None)
        if not callable(fn):
            return None
        kw = {}
        if roi is not None:
            kw["roi"] = roi
        if threshold is not None:
            kw["threshold"] = threshold
        if kw:
            try:
                return fn(img, **kw)
            except TypeError:
                return fn(img)
        return fn(img)

    PROMO_POPUP_STRONG_KEYWORDS = (
        "万事顺意",
        "圣诞礼包",
        "三千日答谢礼",
        "感恩同行",
        "自选豪礼",
        "节日礼包",
        "尊享礼包",
        "限时礼包",
        "节日特惠",
        "限购一次",
        "今日不再提示",
        "本期不再提醒",
        "新人福利",
        "新人首单",
        "游戏内任意商品可用",
        "活动公告",
        "版本公告",
        "系统公告",
        "更新公告",
        "联动开启",
    )

    def _wudao_notice_close(self, img, text):
        """Only the dismiss button, never the yellow event entry or the Home icons."""
        flat = re.sub(r"\s+", "", text or "")
        if "武道大会" not in flat or "前往查看" not in flat:
            return None
        pos = self._find_close_x(img, roi=(1150, 130, 1280, 257))
        if pos and 1150 <= pos[0] < 1280 and 130 <= pos[1] < 257:
            return pos
        return None

    @classmethod
    def _looks_like_promo_gift_popup(cls, txt: str, bot_bar: str = "") -> bool:
        """True when a centered promo / holiday gift / ad / announcement popup is overlaid on dimmed Home.
        Strictly excludes real Shop / Limited Event / Activity / BattlePass / Arena / Bounty / undimmed Home screens!
        """
        s = re.sub(r"\s+", "", txt or "")
        if not s:
            return False
        # Never hijack real functional screens that have their own navigation bars
        if sum(1 for k in ("超值特惠", "外观商店", "限购商店", "神秘商店") if k in (bot_bar or s)) >= 2:
            return False
        if any(
            k in s
            for k in (
                "每日签到", "本月累计签到", "雪临特惠", "武器魂匣商店", "修罗之剑",
                "试炼奖励", "月度试炼", "每日试炼", "周常挑战", "每日悬赏", "召令悬赏",
                "金钥宝库", "白银武库", "缘结神宫",
            )
        ):
            return False
        # Returning/holiday accounts show a small '圣诞礼包' icon on the left column of the real Home screen!
        # When real Home navigation bar is fully intact AND no modal-only body wording appears, do NOT treat Home as promo_popup!
        home_nav_hits = sum(
            1 for k in ("忍者", "小队", "武器", "宝物", "秘卷", "商店", "召唤", "集会所", "决斗场")
            if k in (bot_bar or s)
        )
        modal_body_cues = (
            "万事顺意", "三千日答谢礼", "感恩同行", "自选豪礼", "任选其一",
            "限购一次", "免费领取", "今日不再提示", "本期不再提醒",
            "价值¥", "价值￥", "距离活动结束", "新人首单", "新人福利",
            "活动公告", "版本公告", "系统公告", "更新公告", "联动开启",
        )
        if home_nav_hits >= 5 and not any(k in s for k in modal_body_cues):
            return False
        if any(k in s for k in cls.PROMO_POPUP_STRONG_KEYWORDS):
            return True
        if "距离活动结束" in s and any(
            k in s for k in ("礼包", "豪礼", "小礼", "已售罄", "已售馨", "免费领取", "价值¥", "价值￥", "以上奖励任选")
        ):
            return True
        return False

    def _claim_free_in_promo_popup(self, img: np.ndarray) -> Tuple[int, np.ndarray]:
        """Claim any strictly-verified FREE reward button inside a promo/holiday popup (e.g. 万事顺意礼包).
        NEVER clicks self-select reward boxes (自选/任选其一) OR any button/row containing ¥/￥/元/购买/充值/勾玉/龙玉!
        Returns (claimed_count, latest_img).
        """
        full_txt = re.sub(r"\s+", "", self.vision.read_text_concat(img))
        if any(k in full_txt for k in ("自选", "任选其一", "任选", "三千日答谢礼")):
            logger.info("[弹窗免费领] 检测到自选/任选礼包弹窗，保留给玩家自行挑选，仅关闭弹窗。")
            return 0, img
        claimed = 0
        cur = img
        for _ in range(3):
            boxes = self.vision.find_all_text(
                cur, ["免费领取", "免费领", "0元领取", "免费"], roi=(180, 120, 1215, 655)
            )
            target = None
            for b in boxes:
                bt = re.sub(r"\s+", "", b.text or "")
                if not bt or any(
                    bad in bt
                    for bad in ("已售", "已领", "己领", "已购", "购买", "充值", "勾玉", "龙玉", "¥", "￥", "元", "不可", "未达成", "下次")
                ):
                    continue
                # Restrict bare "免费" (without 领取/领) to short button-sized labels so descriptive prose is never clicked
                if not any(k in bt for k in ("免费领取", "免费领", "0元领取")) and len(bt) > 6:
                    continue
                btn_roi = (max(0, b.x1 - 45), max(0, b.y1 - 22), min(1280, b.x2 + 45), min(720, b.y2 + 22))
                # Inspect the same gift row + slightly below (y2+95) to catch vertical paid-card prices underneath!
                row_roi = (max(180, b.x1 - 240), max(120, b.y1 - 42), min(1215, b.x2 + 120), min(685, b.y2 + 95))
                row_txt = re.sub(r"\s+", "", self.vision.read_text_concat(cur, roi=row_roi))
                if getattr(self.vision, "last_ocr_failed", False):
                    continue
                if any(bad in row_txt for bad in ("购买", "充值", "价值¥", "价值￥", "¥", "￥", "龙玉", "勾玉", "已售罄", "已售馨", "已领取")):
                    continue
                if re.search(r"\d+\s*元", row_txt):
                    continue
                if self.vision.has_paid_currency(cur, btn_roi, is_price_strip=False):
                    continue
                if not self.vision.is_safe_non_jade_roi(cur, btn_roi, strict_no_jade=True):
                    continue
                target = b
                break
            if target is None:
                break
            logger.info("[弹窗免费领] 检测到弹窗内免费奖励按钮「%s」(%d, %d)，先安全领取再关闭弹窗！", target.text, target.cx, target.cy)
            self.tap(target.cx, target.cy, wait=1.1, check_drift=False)
            self.dismiss_reward_popups(3)
            cur = self.adb.screencap()
            claimed += 1
        return claimed, cur

    def _claim_10day_popup_if_glowing(self, img: np.ndarray) -> Tuple[bool, np.ndarray]:
        """If the '限定十抽签到领' 10-day login popup is open on Home, claim today's glowing yellow-orange card
        (strictly avoiding blue locked future cards and any 补签/勾玉 text!), dismiss reward, then close via (35, 360).
        """
        cols = (245, 440, 635, 830, 1025)
        rows = (370, 560)
        cur = img
        claimed = False
        for ry in rows:
            for cx in cols:
                # Day header strip: unlocked claimable today card is bright warm YELLOW-GOLD (H=15..32, S>=110, V>=190),
                # whereas locked future cards are cool BLUE (H=95..130) and already-claimed cards have a checkmark!
                bar = cur[max(0, ry - 82) : max(1, ry - 45), max(0, cx - 72) : min(1280, cx + 72)]
                if bar.size == 0:
                    continue
                bhsv = cv2.cvtColor(bar, cv2.COLOR_BGR2HSV)
                gold_px = int(
                    np.count_nonzero(
                        (bhsv[:, :, 0] >= 12)
                        & (bhsv[:, :, 0] <= 34)
                        & (bhsv[:, :, 1] >= 100)
                        & (bhsv[:, :, 2] >= 185)
                    )
                )
                if gold_px < 1200:
                    continue
                # Ensure card isn't already checked (green/blue tick bottom-right) and has zero 补签/勾玉 wording!
                sub = cur[ry + 35 : ry + 92, cx + 28 : cx + 88]
                if sub.size > 0 and int((sub[:, :, 0] > 215).sum()) >= 550:
                    continue
                card_txt = self.vision.read_text_concat(
                    cur, roi=(max(0, cx - 95), max(0, ry - 95), min(1280, cx + 95), min(720, ry + 100))
                )
                if any(bad in card_txt for bad in ("补签", "勾玉", "消耗", "¥", "￥", "已领")):
                    continue
                logger.info("[弹窗免费领] 检测到「限定十抽签到领」今日高亮免费卡 (%d, %d)，先领取再关闭！", cx, ry)
                self.tap(cx, ry, wait=1.1, check_drift=False)
                self.dismiss_reward_popups(3)
                cur = self.adb.screencap()
                claimed = True
                break
            if claimed:
                break
        # Close 10-day login popup cleanly by tapping pure right dark edge (1245, 360) — ONLY if not already on Home!
        if not self._is_home_fast(cur):
            self.tap(1245, 360, wait=0.8, check_drift=False)
            cur = self.adb.screencap()
        return True, cur

    def _dismiss_promo_popup(self, img: np.ndarray) -> Tuple[bool, np.ndarray]:
        """Claim any strictly-verified free item inside a promo/holiday/ad popup, then close cleanly via X / 跳过."""
        claimed, cur = self._claim_free_in_promo_popup(img)
        if claimed > 0 and self._is_home_fast(cur):
            return True, cur
        x_pos = self._find_close_x(cur)
        if x_pos is not None:
            logger.info("[弹窗] 检测到活动/礼包/广告弹窗，视觉定位右上角 X %s 关闭...", x_pos)
            self.tap(x_pos[0], x_pos[1], wait=1.0, check_drift=False)
            return True, self.adb.screencap()
        if self.tap_text(["跳过", "关闭", "我知道了"], roi=(750, 20, 1265, 220), wait=1.0, img=cur, check_drift=False):
            logger.info("[弹窗] 检测到活动/广告弹窗，点击文字关闭按钮...")
            return True, self.adb.screencap()
        # Confirmed promo_popup whose stylized X wasn't matched: rotate standard modal close corners so a
        # mismatched X position (e.g. channel upgrade modal at 996,91) never loops endlessly on (1179,133)!
        if self.detect_page(cur) == "promo_popup":
            corners = ((1179, 133), (996, 91), (1110, 108), (35, 360))
            idx = int(getattr(self, "_promo_fallback_idx", 0)) % len(corners)
            self._promo_fallback_idx = idx + 1
            fx, fy = corners[idx]
            logger.info("[弹窗] 检测到限时礼包弹窗，点击右上角默认关闭位 (%d, %d) 关闭...", fx, fy)
            self.tap(fx, fy, wait=1.0, check_drift=False)
            nxt = self.adb.screencap()
            if self.vision.screen_diff(cur, nxt) > 2.5:
                self._promo_fallback_idx = 0
            return True, nxt
        return (claimed > 0), cur

    @staticmethod
    def classify_team_invite(mid_txt: str) -> str:
        """Classify an incoming team invite overlay banner (roi=(80, 175, 1180, 465)).
        Returns 'clan_boss', 'bounty', or 'other'. Never misclassifies 3V3/排位/切磋!
        """
        t = re.sub(r"\s+", "", mid_txt or "")
        if not t:
            return "other"
        if any(bad in t for bad in ("3V3", "3v3", "排位", "切磋", "对战")):
            return "other"
        if any(k in t for k in ("家族首领", "家族Boss", "家族BOSS", "家族boss", "家族副本")):
            return "clan_boss"
        if any(k in t for k in ("悬赏", "每日悬赏", "召令悬赏", "级悬赏")):
            return "bounty"
        return "other"

    @staticmethod
    def _is_team_room_screen(mid_txt: str, bot_txt: str) -> bool:
        """True when current screen is an active multiplayer team room (悬赏令/家族首领/雪落多人/活动组队房).
        CRITICAL: Bounty/Clan Boss/Snow Realm rooms classify as 'bounty'/'clan_boss'/'snow_realm' in detect_page(),
        so invite waiting MUST check this BEFORE treating those pages as 'left the room'!
        """
        m = re.sub(r"\s+", "", mid_txt or "")
        b = re.sub(r"\s+", "", bot_txt or "")
        if "取消准备" in b or ("准备" in b and "备战" not in b and "购买" not in b):
            return True
        if any(k in m for k in ("忍村试炼", "关卡列表")):
            return False
        return any(
            k in m
            for k in (
                "点击邀请好友", "点击邀请族员", "允许队员邀请好友",
                "最大接力次数", "等待队长", "战斗部署", "队员已准备", "队伍至少需要",
            )
        )

    def _accept_and_play_invite(self, img: np.ndarray, invite_label: str) -> np.ndarray:
        """Accept a live team invite ('同意'), press '准备' in the room, wait for leader start,
        run full Auto-Combat until settled, and return cleanly to Home so the interrupted task resumes!"""
        if self._in_invite_battle:
            return img
        self._in_invite_battle = True
        try:
            agree_box = self.vision.find_text(img, ["同意", "接受", "加入"], roi=(620, 440, 1130, 620))
            tx, ty = (agree_box.cx, agree_box.cy) if agree_box is not None else (810, 526)
            logger.info("[接受邀请] 收到「%s」邀请，点击「同意」(%d, %d)进房参战！", invite_label, tx, ty)
            accept_ts = time.time()
            self.tap(tx, ty, wait=2.0, check_drift=False)

            wait_deadline = time.time() + 90.0
            hard_deadline = accept_ts + 180.0
            loading_waits = 0
            ready_confirmed = False
            saw_room = False
            fought = False
            while time.time() < wait_deadline and time.time() < hard_deadline:
                self.check_control()
                cur = self.adb.screencap()
                if cur is None or cur.size == 0:
                    self.sleep(1.0)
                    continue
                if self._is_home_fast(cur):
                    logger.info("[接受邀请] 房间已结束或已回到主界面。")
                    if saw_room:
                        self._invite_interrupted_task = True
                    return cur

                bot_txt = re.sub(r"\s+", "", self.vision.read_text_concat(cur, roi=(860, 560, 1275, 715)))
                mid_txt = re.sub(r"\s+", "", self.vision.read_text_concat(cur, roi=(140, 100, 1140, 580)))
                combo_txt = f"{mid_txt}{bot_txt}"

                # 0. Zero-quota / no-reward confirmation dialog ('今日奖励次数已用完，继续参加不会获得奖励') -> cancel & exit room!
                if any(k in mid_txt for k in ("次数已用完", "不会获得奖励", "无奖励", "已达上限")):
                    logger.info("[接受邀请] 提示今日奖励次数已用完(%s)，点击取消避免白打！", mid_txt[:30])
                    if not self.tap_text(["取消", "关闭"], roi=(220, 420, 740, 640), wait=0.9, img=cur, check_drift=False):
                        self.tap(470, 528, wait=0.9, check_drift=False)
                    if saw_room:
                        self._invite_interrupted_task = True
                        self.return_home(max_steps=8)
                    return self.adb.screencap()

                # 1. Join failed / room dissolved / expired -> return cleanly (do NOT set interrupted if never left original page)
                if any(k in mid_txt for k in ("队伍已满", "人数已满", "已经开始战斗", "队伍已解散", "加入失败", "邀请已过期")):
                    logger.info("[接受邀请] 进房提示「%s」，返回原流程。", mid_txt[:30])
                    self.sleep(1.0)
                    if saw_room:
                        self._invite_interrupted_task = True
                    return self.adb.screencap()

                # 2. Loading transition into combat (including black '0% 0%' player cards!) -> wait patiently (capped!)
                if self._looks_like_team_loading_screen(cur, combo_txt):
                    saw_room = True
                    loading_waits += 1
                    if loading_waits <= 30:
                        wait_deadline = min(hard_deadline, max(wait_deadline, time.time() + 45.0))
                    self.sleep(1.5)
                    continue

                # 3. STILL INSIDE TEAM ROOM (MUST check BEFORE detect_page() because Bounty/Clan/Snow rooms
                #    classify as 'bounty'/'clan_boss'/'snow_realm'!)
                in_room = self._is_team_room_screen(mid_txt, bot_txt)
                if in_room:
                    saw_room = True
                    if "取消准备" in bot_txt:
                        if not ready_confirmed:
                            ready_confirmed = True
                            logger.info("[接受邀请] 已核验「取消准备」（就绪状态），等待队长开战...")
                        self.sleep(1.5)
                        continue
                    if "准备" in bot_txt:
                        rdy_box = self.vision.find_text(cur, ["准备"], roi=(880, 560, 1275, 715))
                        if rdy_box is not None and "取消" not in (rdy_box.text or ""):
                            logger.info("[接受邀请] 进房成功，点击「准备」(%d, %d)...", rdy_box.cx, rdy_box.cy)
                            self.tap(rdy_box.cx, rdy_box.cy, wait=1.2, check_drift=False)
                            continue
                    self.sleep(1.5)
                    continue

                # 4. Not inside team room: check settlement / combat HUD / exited-to-lobby
                if any(k in combo_txt for k in ("恭喜获得", "伤害排行", "战斗胜利", "战斗失败", "挑战成功", "挑战失败", "点击空白处", "分享和收藏", "本局获得宝箱")):
                    self.dismiss_reward_popups(3)
                    self.return_home(max_steps=8)
                    self._invite_interrupted_task = True
                    return self.adb.screencap()

                pg_now = self.detect_page(cur)
                if pg_now == "unknown" and self._looks_like_combat_hud(cur):
                    from nmd3.tasks.base import CombatAdapter
                    saw_room = True
                    logger.info("[接受邀请] 「%s」战斗已开始，启动自动战斗至结算...", invite_label)
                    fought = CombatAdapter(self).run_until_settled(
                        mode="auto",
                        max_seconds=240,
                        bounty_mvp_burst=(invite_label == "悬赏令"),
                        label=f"受邀参战({invite_label})",
                    )
                    # ⑤ 战斗结束领取奖励：多轮巡检延迟弹出的伤害排行/宝箱/恭喜获得并全部领完关闭
                    for _post_i in range(4):
                        self.sleep(1.1)
                        post = self.adb.screencap()
                        pg_post = self.detect_page(post)
                        post_txt = self.vision.read_text_concat(post, roi=(140, 20, 1140, 700))
                        if pg_post in ("combat_settle", "combat_result", "reward_modal") or any(
                            k in post_txt for k in ("恭喜获得", "伤害排行", "点击空白处", "分享和收藏", "本局获得宝箱", "领取奖励")
                        ):
                            CombatAdapter(self)._clear_settlement_screens(
                                f"受邀参战({invite_label})", post, save_settlement=True
                            )
                            self.dismiss_reward_popups(3)
                            continue
                        if pg_post == "home":
                            break
                        if _post_i >= 1:
                            break
                    self.dismiss_reward_popups(3)
                    # ⑥ 退出：若战后停留在悬赏/家族首领大厅等中转页，统一干净退回主界面供原模块无缝续做！
                    final_img = self.adb.screencap()
                    if not self._is_home_fast(final_img) and self.detect_page(final_img) != "home":
                        self.return_home(max_steps=10)
                        final_img = self.adb.screencap()
                    self._invite_interrupted_task = True
                    logger.info("[接受邀请] 「%s」完整闭环结束（同意→进房→准备→战斗→领奖→退出），即将恢复原模块续做。", invite_label)
                    return final_img

                # Left room without HUD (e.g. dissolved/expired/kicked back to Hall or original page)
                if pg_now in (
                    "home", "clan", "clan_boss", "assembly", "duel", "arena", "mode_3v3",
                    "bounty", "shop", "mail", "cabin", "chat", "snow_realm", "mimic_training",
                    "village_trial", "summon", "rank", "battlepass", "friends",
                ):
                    # Give 4.5s post-Agree join grace before assuming join failed on the original page!
                    if (not saw_room) and (time.time() - accept_ts) < 4.5:
                        self.sleep(1.0)
                        continue
                    logger.info("[接受邀请] 当前已退回非房间页面 %s (saw_room=%s)，退出等待。", pg_now, saw_room)
                    if saw_room:
                        if pg_now != "home":
                            self.return_home(max_steps=8)
                            cur = self.adb.screencap()
                        self._invite_interrupted_task = True
                    return cur
                self.sleep(1.5)

            # Timeout waiting in room without leader starting -> leave room cleanly & return Home!
            if not fought:
                logger.info("[接受邀请] 等待队长开战超时(90s)，安全退出房间并归位返回原流程。")
                self.tap(60, 52, wait=1.2, check_drift=False)
                pop = self.adb.screencap()
                pop_t = re.sub(r"\s+", "", self.vision.read_text_concat(pop, roi=(220, 140, 1060, 620)))
                if any(k in pop_t for k in ("离开队伍", "退出队伍", "解散队伍")) and not any(
                    k in pop_t for k in ("不会获得奖励", "次数已用完", "购买", "消耗")
                ):
                    self.tap_text(["确定", "确认", "离开"], roi=(560, 420, 1040, 640), wait=1.0, img=pop, check_drift=False)
                if saw_room:
                    self.return_home(max_steps=8)
                    self._invite_interrupted_task = True
            return self.adb.screencap()
        finally:
            self._in_invite_battle = False

    def handle_invite_overlay(
        self,
        img: np.ndarray,
        force_reject: bool = False,
        check_ocr_fallback: bool = True,
    ) -> Tuple[bool, np.ndarray]:
        """Universal team-invite overlay handler (template + OCR dual detection!).
        Catches ALL known & unknown invite popups (家族BOSS组队邀请 / 悬赏 / 3V3 / 师徒 / 活动邀请 / 切磋),
        even when `btn_reject` template misses OR during cold-start boot OR during Clan War!
        - When `force_reject=True` OR inside Clan War (`self._in_clan_war`): ALWAYS clicks '拒绝' immediately.
        - Otherwise follows strict priority: auto_accept_clan_bounty_invite -> seasonal accept_invite -> auto_reject_invite.
        Returns `(handled, latest_img)`.
        """
        if img is None or img.size == 0:
            return False, img
        rej_xy = self.vision.match_template(img, "btn_reject", roi=(340, 470, 610, 590), threshold=0.72)
        ocr_confirmed_invite = False
        find_text_fn = getattr(self.vision, "find_text", None)
        if rej_xy is None and check_ocr_fallback and callable(find_text_fn):
            rej_b = find_text_fn(img, ["拒绝"], roi=(300, 450, 640, 640))
            if rej_b is not None:
                agr_b = find_text_fn(img, ["同意", "接受"], roi=(640, 450, 980, 640))
                if agr_b is not None:
                    rej_xy = (rej_b.cx, rej_b.cy)
                    ocr_confirmed_invite = True
        if rej_xy is None:
            return False, img

        mid_txt = self.vision.read_text_concat(img, roi=(80, 140, 1220, 480))
        # Guard: never hijack privacy/user-agreement dialogs (they have '隐私政策'/'用户协议', not team invites)
        if any(k in mid_txt for k in ("隐私政策", "用户协议", "实名认证")):
            return False, img
        # The blue 「取消」 of the real Wudao assigned-ninja modal looks
        # like the invite reject template. Leave it to the Wudao flow or
        # return_home's explicitly verified cancellation, never auto-reject it.
        if "限定出场角色" in mid_txt or "设为出战忍者" in mid_txt:
            return False, img

        in_cw_guard = bool(getattr(self, "_in_clan_war", False))
        if not in_cw_guard:
            p_chk = getattr(self, "_preempt_check", None)
            if callable(p_chk):
                try:
                    in_cw_guard = bool(p_chk())
                except Exception:
                    pass
        if force_reject or in_cw_guard or getattr(self, "_switching_squad", False):
            logger.info("[防打断] 启动/家族战期间检测到组队邀请(%s)，立即点击「拒绝」(%d,%d)确保不卡死！",
                        mid_txt[:28], rej_xy[0], rej_xy[1])
            prev_inh = bool(getattr(self, "_preempt_inhibited", False))
            self._preempt_inhibited = True
            try:
                self.tap(rej_xy[0], rej_xy[1], wait=0.9, check_drift=False)
            finally:
                self._preempt_inhibited = prev_inh
            return True, (self.adb.screencap() if self.adb is not None else img)

        inv_kind = self.classify_team_invite(mid_txt)
        label = ""
        if self.auto_accept_clan_bounty_invite and inv_kind in ("clan_boss", "bounty"):
            label = "家族首领" if inv_kind == "clan_boss" else "悬赏令"
        elif inv_kind != "bounty":
            label = self._seasonal_accept_invite_event(mid_txt)
        if label:
            # An invitation covers the home controls. Leaving to switch would dismiss it.
            cfg = getattr(self, "cfg", {})
            slot = squad_slot(cfg, "bounty_slot") if inv_kind == "bounty" else event_slot(cfg, label)
            if slot == 0 or (slot > 0 and getattr(self, "_verified_squad_slot", None) == slot):
                return True, self._accept_and_play_invite(img, label)
            logger.warning("[小队切换] %s邀请需要方案%d，当前未核验，跳过本次邀请", label, slot)
            self.tap(rej_xy[0], rej_xy[1], wait=0.9, check_drift=False)
            return True, (self.adb.screencap() if self.adb is not None else img)

        is_invite_text = ocr_confirmed_invite or any(
            k in mid_txt
            for k in ("来自好友", "来自家族", "来自族员", "组队邀请", "悬赏", "邀请", "忽略该玩家", "3V3", "首领", "BOSS", "Boss")
        )
        if self.auto_reject_invite and is_invite_text:
            logger.info("[防打断] 检测到未勾选自动接受/未知组队邀请(%s)，自动点击「拒绝」(%d,%d)。",
                        mid_txt[:28], rej_xy[0], rej_xy[1])
            self.tap(rej_xy[0], rej_xy[1], wait=0.9, check_drift=False)
            return True, (self.adb.screencap() if self.adb is not None else img)
        return False, img

    def _handle_global_popups_inner(self, img: np.ndarray) -> np.ndarray:
        for _ in range(6):
            handled = False

            # 1. Incoming team invite overlay MUST run BEFORE Home fast-path!
            #    Uses dual template + OCR detection so NO known or unknown invite can ever freeze any module!
            #    Fast-path: only pay OCR fallback cost when NOT cleanly on un-dimmed Home!
            is_clean_home = self._is_home_fast(img)
            inv_handled, img = self.handle_invite_overlay(img, check_ocr_fallback=(not is_clean_home))
            if inv_handled:
                handled = True
                continue

            # Fast path: clean UN-DIMMED Home screen templates match -> no blocking modal
            if is_clean_home:
                return img

            rank_result=handle_arena_rank_rise(self,img)
            if rank_result is not None:
                if rank_result:
                    img=self.adb.screencap()
                    continue
                return img

            weekly_result = handle_arena_weekly_settle(self, img)
            if weekly_result is not None:
                if weekly_result:
                    img = self.adb.screencap()
                    handled = True
                    continue
                return img

            # 2. Universal "恭喜获得" reward popup (both centered and bottom-left '确定' + right '再抽一次')
            m_confirm = self.vision.match_template(
                img, "btn_confirm_yellow", roi=(150, 570, 780, 712), threshold=0.82
            )
            if m_confirm:
                top_txt = self.vision.read_text_concat(img, roi=(340, 25, 940, 200))
                top_failed = bool(getattr(self.vision, "last_ocr_failed", False))
                if (
                    not top_failed
                    and any(k in top_txt for k in self.REWARD_TITLE_KEYWORDS)
                    and not self.looks_like_payment_request_text(top_txt)
                ):
                    # The same yellow 确定 confirms purchases; check full modal body + button strip
                    # (fail closed on OCR failure). Pure reward popups (e.g. '恭喜获得 ×10 勾玉') carry
                    # a reward title and zero spend/cancel wording, so free jade rewards are NOT falsely blocked!
                    modal_txt = self.vision.read_text_concat(img, roi=(250, 120, 1030, 620))
                    modal_failed = bool(getattr(self.vision, "last_ocr_failed", False))
                    btn_strip_txt = self.vision.read_text_concat(img, roi=(180, 550, 1100, 715))
                    if (
                        not modal_failed
                        and self.is_pure_reward_modal(top_txt, f"{modal_txt} {btn_strip_txt}")
                    ):
                        logger.info("[弹窗] 自动关闭「恭喜获得」奖励弹窗。")
                        self.tap(m_confirm[0], m_confirm[1], wait=0.8)
                        img = self.adb.screencap()
                        handled = True
                        continue
                    if (
                        modal_failed
                        or self.looks_like_purchase_dialog(modal_txt)
                        or self.vision.has_paid_currency(img, (250, 120, 1030, 620), is_price_strip=False)
                    ):
                        logger.warning("[安全拦截] 奖励弹窗疑似购买/消耗确认或OCR失败(%s)，拒绝点确定，交下方护栏处理。",
                                       modal_txt[:40])
                    else:
                        logger.info("[弹窗] 自动关闭「恭喜获得」奖励弹窗。")
                        self.tap(m_confirm[0], m_confirm[1], wait=0.8)
                        img = self.adb.screencap()
                        handled = True
                        continue

            # 3. Tight popup zone OCR (reuses cached TOP/BOT/MODAL_TITLE strips with detect_page, zero dense body scan!)
            # Live-calibrated guard: on an UN-DIMMED Chat drawer (left beige pane brightness ~209 vs <115 when dimmed
            # by a real modal), player messages mentioning "顶号"/"网络异常"/"饭团不足"/"再玩" must NEVER trigger fake
            # KickedOfflineError or blind taps! Only real dimmed overlays over Chat run body-keyword heuristics.
            top_bar_txt = self.vision.read_text_concat(img, roi=self.TOP_ZONE_ROI)
            is_undimmed_chat = (
                "私聊" in top_bar_txt
                and any(k in top_bar_txt for k in ("家族", "竞技场", "世界", "综合", "省", "市", "区"))
                and self.vision.mean_brightness(img, (20, 95, 680, 620)) >= 145.0
            )
            if is_undimmed_chat:
                return img

            full_txt = self._read_zones(img, (self.TOP_ZONE_ROI, self.BOT_ZONE_ROI, self.MODAL_TITLE_ROI, self.DIALOG_BTN_ROI))
            notice = self._wudao_notice_close(img, full_txt)
            if notice:
                self.tap(*notice, wait=1.0, check_drift=False)
                img = self.adb.screencap()
                continue
            # Coarse-to-fine: only inspect centered dialog message box when a dialog button/modal title cue is present!
            if any(
                cue in full_txt
                for cue in ("确定", "确认", "取消", "重连", "连接", "重试", "超时", "维护", "知道", "退出", "再玩", "提示", "下线", "登录", "断开", "异常", "不足", "修炼", "购买", "龙玉", "充值")
            ):
                full_txt = f"{full_txt} {self.vision.read_text_concat(img, roi=self.DIALOG_MSG_ROI)}"

            # Lottery/summon reward screen with '确定' on left and '再抽一次/十次' on right -> NEVER tap right!
            if any(k in full_txt for k in ("再抽一", "再抽十", "再抽", "再炼化")):
                logger.info("[弹窗] 检测到抽奖结算界面，点击左侧「确定」关闭（绝不再抽）...")
                if not self.tap_text(["确定", "确认"], roi=(100, 560, 620, 718), wait=0.9, img=img):
                    self.tap(330, 650, wait=0.9)
                img = self.adb.screencap()
                handled = True
                continue

            # Universal "恭喜获得 + 点击空白处关闭" reward overlay (e.g. post-bounty reward banner)
            if "恭喜获得" in full_txt and any(k in full_txt for k in ("点击空白处", "点击屏幕继续", "点击任意")):
                logger.info("[弹窗] 自动关闭「恭喜获得(点击空白处)」奖励弹窗。")
                self.tap(640, 665, wait=0.8)
                img = self.adb.screencap()
                handled = True
                continue

            # Recharge / 龙玉充值 (RMB top-up) popup guard (NEVER trigger real-money top-up!)
            if self.strict_no_rmb and self.looks_like_recharge_shop_text(full_txt):
                if self.close_verified_recharge_page(img,full_txt):
                    logger.info("[充值恢复] 已操作明确退出入口，重新核验原任务页面。")
                    img = self.adb.screencap()
                    handled = True
                    continue
                # Do not fall through to any generic 确定 handler in a verified recharge page.
                return img

            # Optional channel SDK update prompts:
            # 1) 小米游戏服务「升级提示 · 游戏服务新版本来啦！」(无取消按钮，右上角 X)
            if ("升级提示" in full_txt and ("新版本" in full_txt or "游戏服务" in full_txt or "升级" in full_txt)) or (
                "游戏服务新版本" in full_txt
            ):
                x_pos = self._find_close_x(img) or (996, 92)
                logger.info("[登录恢复] 检测到渠道「升级提示」弹窗，点击右上角 X %s 关闭...", x_pos)
                self.tap(x_pos[0], x_pos[1], wait=1.8)
                img = self.adb.screencap()
                handled = True
                continue

            # Ad / Promo / Holiday Gift / Announcement modal (e.g. 万事顺意礼包 / 圣诞礼包 / 登录广告 / 活动公告):
            # Claim any strictly-verified FREE reward inside first, then close via top-right X!
            is_promo_cue = self._looks_like_promo_gift_popup(full_txt) or any(
                k in full_txt for k in ("限时特惠", "立即前往", "查看详情", "广告", "限时up")
            )
            if is_promo_cue:
                pg_now = self.detect_page(img)
                if pg_now in ("promo_popup", "unknown"):
                    closed_ok, img = self._dismiss_promo_popup(img)
                    if closed_ok:
                        handled = True
                        continue

            # 10-day login gift popup ('限定十抽签到领' / 'UP限定专属' / '连续登录累计可获得', BOTH blue & red themes)
            # overlaid directly on Home (NOT inside Summon page — SummonFreeTask handles its own 10-day popup!):
            if any(
                k in full_txt for k in ("限定十抽", "限定十轴", "银定十抽", "十抽签到", "十轴签到", "签到领", "UP限定", "限定专属", "连续登录")
            ) and not any(
                k in full_txt for k in ("召唤一次", "召唤十次", "武器回收", "兑换商店")
            ):
                ten_hdr = self.vision.read_text_concat(img, roi=(150, 70, 1100, 270))
                if any(k in f"{full_txt} {ten_hdr}" for k in ("限定十抽", "限定十轴", "银定十抽", "十抽签到", "十轴签到", "UP限定", "连续登录累计")):
                    closed_10, img = self._claim_10day_popup_if_glowing(img)
                    if closed_10:
                        handled = True
                        continue

            # 2) 「检测到新版本」+「取消 / 一键更新」 -> 点「取消」跳过
            if "检测到新版本" in full_txt and ("取消" in full_txt or "一键更新" in full_txt):
                logger.info("[登录恢复] 检测到渠道更新提示「检测到新版本」，点击「取消」跳过...")
                if not self.tap_text(["取消", "暂不更新", "以后再说"], roi=(200, 440, 680, 620), wait=1.5, img=img):
                    self.tap(455, 542, wait=1.5)
                img = self.adb.screencap()
                handled = True
                continue

            # Channel SDK exit popup (e.g. 小米游戏中心 '退出游戏 / 再玩一会', OCR often reads '再玩一') -> ALWAYS tap right '再玩一会'!
            if any(k in full_txt for k in ("再玩一", "再玩")) or ("退出游戏" in full_txt and "小米" in full_txt):
                logger.warning("[防退出] 检测到渠道SDK退出提示，自动点击「再玩一会」(840, 608)！")
                if not self.tap_text(["再玩一", "再玩", "继续游戏"], roi=(620, 520, 1080, 690), wait=0.9, img=img):
                    self.tap(840, 608, wait=0.9)
                img = self.adb.screencap()
                handled = True
                continue

            # Sensitive confirmation guards (NEVER cancel training or buy rice balls with jade!)
            if any(k in full_txt for k in ("取消修炼", "饭团不足", "购买饭团")):
                logger.warning("[安全护栏] 检测到敏感确认框，自动点取消！")
                if not self.tap_text(["取消", "关闭"], roi=(220, 420, 720, 640), wait=0.8, img=img):
                    self.tap(470, 528, wait=0.8)
                img = self.adb.screencap()
                handled = True
                continue

            # Kicked offline / maintenance / reconnect / login prompt
            if any(k in full_txt for k in ("其他设备登录", "异地登录", "已被迫下线", "被迫下线", "强制下线", "其他地方登录", "顶号")):
                logger.warning("[顶号检测] 账号在其他设备登录，触发顶号冷却机制！")
                raise KickedOfflineError(full_txt)

            if any(k in full_txt for k in ("服务器维护", "停服维护", "系统维护", "例行维护", "维护公告")):
                logger.warning("[服务器维护] 检测到停服维护公告，暂停点击进入游戏并等待 15s...")
                self.sleep(15.0)
                img = self.adb.screencap()
                break

            if any(
                k in full_txt
                for k in (
                    "网络异常", "重新连接", "连接断开", "连接已断开", "断开连接",
                    "服务器断开", "请求超时", "连接超时", "网络超时", "网络连接失败", "网络不稳定",
                )
            ):
                logger.warning("[断线重连] 检测到网络断开/超时提示，尝试点击确定/重连...")
                if not self.tap_text(["确定", "重新连接", "重连", "重试", "重新登录"], roi=(260, 420, 1020, 640), wait=3.0, img=img):
                    self.tap(640, 528, wait=3.0)
                img = self.adb.screencap()
                handled = True
                continue

            # Login screen recovery — NEVER false-trigger on Arena Prep / Workshop '开始游戏' OR in-game Settings
            # ('切换账号' / '注销账号' / '用户协议' + close X at (1169,86) previously triggered [登录广告] on Settings!)
            is_in_game_prep = any(
                k in full_txt
                for k in (
                    "备战道具", "随机祝福", "饭团选择", "经典模式", "疾风模式", "竞技场", "创意工坊", "忍村试炼", "悬赏",
                    "兑换码", "礼包码", "基础设置", "画面设置", "游戏设置", "系统设置", "屏蔽组队", "屏蔽好友",
                    "背景音乐", "游戏音效", "高帧率", "推送设置",
                )
            )
            # 登录恢复必须有登录页特征佐证，活动页「开始游戏」不得误点进战斗。
            is_login_screen = any(
                k in full_txt
                for k in ("登录", "账号", "服务器", "点击开始", "进入游戏", "点击进入", "开场动画", "适龄提示", "用户协议")
            )
            if is_login_screen and "登录中" in full_txt and not is_in_game_prep:
                self._verified_squad_slot = None
                logger.info("[登录恢复] 渠道 SDK 自动登录中，等待 2.5s...")
                self.sleep(2.5)
                img = self.adb.screencap()
                handled = True
                continue
            if is_login_screen and not is_in_game_prep:
                # CRITICAL: Unforeseen channel SDK promo/coupon ads (e.g. 小米游戏/华为/vivo/OPPO 新人福利/首单低至1折)
                # often overlay directly on top of the '登录' button! A clean login screen NEVER has a modal '×'
                # button, so ALWAYS dismiss any detected ad '×' FIRST before ever tapping '登录'!
                login_mid = self.vision.read_text_concat(img, roi=(200, 100, 1080, 580))
                has_login_ad_kw = any(
                    k in f"{full_txt} {login_mid}"
                    for k in (
                        "小米游戏", "超级福利", "立即参与", "米币礼券", "消费返利", "平台补贴",
                        "华为游戏", "vivo游戏", "OPPO游戏", "新人福利", "新人首单",
                        "首单仅需", "低至", "优惠券", "代金券", "支付时直减", "无需领券",
                        "本期不再提醒", "今日不再提醒", "游戏内任意商品", "原价", "¥", "￥",
                    )
                )
                ad_x = self._find_close_x(img, roi=(620, 15, 1265, 360))
                if has_login_ad_kw or ad_x is not None:
                    if ad_x is not None:
                        logger.info("[登录广告] 检测到登录页渠道/活动广告弹窗，优先点击右上角 X %s 关闭（绝不误点广告）...", ad_x)
                        self.tap(ad_x[0], ad_x[1], wait=1.3, check_drift=False)
                        img = self.adb.screencap()
                        handled = True
                        continue
                    if self.tap_text(["跳过", "关闭", "取消", "暂不"], roi=(620, 15, 1265, 360), wait=1.3, img=img, check_drift=False):
                        logger.info("[登录广告] 检测到登录页广告弹窗，已点击文字关闭按钮。")
                        img = self.adb.screencap()
                        handled = True
                        continue
                    # Do NOT fall through and blindly tap '登录' while an ad covers it!
                    logger.warning("[登录广告] 登录页检测到广告文案但未找到 X，暂不盲点登录。")
                    break
            if is_login_screen and not is_in_game_prep and (
                any(k in full_txt for k in ("进入游戏", "点击开始", "点击进入", "开始游戏"))
                or ("登录" in full_txt and any(k in full_txt for k in ("适龄提示", "开场动画", "点击切换", "用户协议", "新服")))
            ):
                # If a channel SDK window still owns focus (e.g. 2s gap right before Xiaomi carousel ad renders
                # '立即参与' directly on top of '登录'), wait briefly rather than tapping blindly into the ad!
                sdk_fg_fn = getattr(self.adb, "is_channel_sdk_foreground", None)
                if callable(sdk_fg_fn) and sdk_fg_fn():
                    logger.info("[登录恢复] 渠道SDK窗口仍在顶层（防广告刚弹出误点立即参与），先等待 1.8s 复查...")
                    self.sleep(1.8)
                    img = self.adb.screencap()
                    handled = True
                    continue
                self._verified_squad_slot = None
                logger.info("[登录恢复] 检测到标题登录界面，点击「登录/进入游戏」...")
                if not self.tap_text(["进入游戏", "开始游戏", "点击进入", "点击开始", "登录"], roi=(440, 440, 840, 640), wait=4.0, img=img):
                    self.tap(641, 515, wait=4.0)
                img = self.adb.screencap()
                handled = True
                continue
            if any(k in full_txt for k in ("载入中", "加载中", "连接中", "重连中")) and not is_in_game_prep:
                logger.info("[登录恢复] 游戏载入/重连中，等待 3.0s...")
                self.sleep(3.0)
                img = self.adb.screencap()
                handled = True
                continue

            if not handled:
                break

        return img

    def is_home(self, img: Optional[np.ndarray] = None) -> bool:
        if img is None:
            img = self.adb.screencap()
        return self.detect_page(img) == "home"

    # 识别为这些页面时先清全局弹窗再重新识别（弹窗盖住真实页面）。
    _POPUP_PAGES = frozenset({"unknown", "reward_modal", "recharge_popup", "promo_popup"})

    def ensure_known_page(self, img: Optional[np.ndarray] = None) -> str:
        """页面状态机恢复：确认当前处于已知页面，返回最终页面名。

        流程：识别当前页 -> 已知页直接返回；未知/弹窗页先
        handle_global_popups 清弹窗再识别；仍未知则 return_home 恢复，
        成功返回 "home"，失败返回 "unknown"（调用方顺现状继续，模块自身
        的入口逻辑与页面偏离守卫是下一道防线）。
        人为干扰（手动切到任意页面、弹窗打断）后靠本方法回到已知状态，
        BaseTask.execute 开始前调用实现被切页后自愈。
        StopRequested/KickedOfflineError/TaskTimeoutError 原样上抛。
        """
        if self.adb is None and img is None:
            return "unknown"
        if img is None:
            img = self.capture(handle_interrupts=False, check_drift=False)
        page = self.detect_page(img)
        if page not in self._POPUP_PAGES:
            self._last_task_ended_home = page == "home"
            return page
        logger.info("[页面恢复] 当前页面=%s（未知/弹窗），先清全局弹窗再识别...", page)
        img = self.handle_global_popups(img)
        page = self.detect_page(img)
        if page not in self._POPUP_PAGES:
            self._last_task_ended_home = page == "home"
            return page
        logger.warning("[页面恢复] 清弹窗后仍为未知页面，执行 return_home 恢复到主界面...")
        if self.return_home(max_steps=12):
            self._last_task_ended_home = True
            self._hub_handoff_key = ""
            return "home"
        logger.warning("[页面恢复] return_home 未能恢复到主界面，返回 unknown 顺现状继续。")
        self._last_task_ended_home = False
        return "unknown"

    def _emit_screenshot(self, img: np.ndarray) -> None:
        if self._on_screenshot and img is not None:
            try:
                self._on_screenshot(img)
            except Exception:
                pass

    def boot_game_to_home(self, max_wait_sec: float = 150.0, launch_if_needed: bool = True) -> bool:
        """Ensure Ninja Must Die 3 is open on the emulator and navigate the FULL cold-start / login sequence
        cleanly all the way to Home (live-verified 2026-12-26 on Xiaomi channel LDPlayer):
          Desktop/Launcher -> launch_game -> Black boot & 小白工作室 splash -> Opening CG
          -> Channel SDK popups ('检测到新版本' Cancel / '升级提示' X / '登录中' wait / SDK ad-gap wait /
             '小米游戏 超级福利' carousel ad X) -> Title screen '登录'
          -> Post-login '载入中' & loading CG -> Auto-popups ('每日签到' safe margin / '限定十抽签到领' free claim
             / holiday promo popups / announcements) -> verified Home!
        Fast-paths immediately (<0.5s) if the game is already open on Home.
        """
        if self.adb is None:
            return False
        self.clear_expected_pages()
        sdk_fg_fn = getattr(self.adb, "is_channel_sdk_foreground", None)
        is_fg_fn = getattr(self.adb, "is_game_foreground", None)

        # 1. Fast path: already in game foreground AND cleanly on Home!
        in_fg = bool(is_fg_fn()) if callable(is_fg_fn) else True
        sdk_fg = bool(sdk_fg_fn()) if callable(sdk_fg_fn) else False
        if in_fg and not sdk_fg:
            self._last_fg_check_ts = time.time()
            first = self.adb.screencap()
            self._emit_screenshot(first)
            # Clear any blocking team invite popup ALREADY on screen before classifying!
            inv_boot0, first = self.handle_invite_overlay(first, force_reject=True, check_ocr_fallback=True)
            if inv_boot0:
                self._emit_screenshot(first)
            self._last_img = first
            self._last_capture_ts = time.time()
            pg0 = self.detect_page(first)
            if pg0 == "unknown" and dismiss_snow_solo_statistics(self,first):
                return self.return_home(max_steps=12)
            if pg0 == "home":
                logger.info("[启动准备] 忍者必须死3已在前台主界面，无需重新启动。")
                return True
            if pg0 not in ("unknown", "activity", "summon", "promo_popup", "notice", "reward_modal", "recharge_popup"):
                logger.info("[启动准备] 忍者必须死3已在前台 (%s)，直接返回主界面...", pg0)
                return self.return_home(max_steps=12)

        launched_cold = False
        if not in_fg:
            if not launch_if_needed:
                logger.warning("[启动准备] 检测到忍者必须死3未打开且 auto_launch_game=False，跳过自动启动。")
                return False
            logger.info("[启动游戏] 检测到忍者必须死3未打开/不在前台，正在模拟器中自动打开游戏...")
            ok_launch = bool(self.adb.launch_game())
            launched_cold = True
            if not ok_launch:
                logger.warning("[启动游戏] 首次拉起游戏未确认进入前台，继续观察并在必要时重试...")

        # 2. Full cold-start / login / post-login auto-popup state machine
        t0 = time.time()
        relaunch_count = 0
        saw_boot_or_login = launched_cold
        tapped_login = False
        cg_empty_since = 0.0
        last_cg_skip_ts = 0.0
        sdk_gap_waits = 0
        last_phase_log = ""

        def _log_phase(tag: str, msg: str) -> None:
            nonlocal last_phase_log
            if tag != last_phase_log:
                logger.info("[启动游戏] %s", msg)
                last_phase_log = tag

        while (time.time() - t0) < max_wait_sec:
            self.check_control()
            now = time.time()

            # Re-verify game foreground if it dropped back to Desktop/Launcher during boot
            if callable(is_fg_fn) and not is_fg_fn():
                if launch_if_needed and relaunch_count < 2:
                    relaunch_count += 1
                    logger.warning("[启动游戏] 检测到游戏退回桌面，第 %d 次重新拉起游戏...", relaunch_count)
                    self.adb.launch_game()
                    self.sleep(2.5)
                    continue
                logger.error("[启动游戏] 多次尝试后游戏仍未切到前台，中止冷启动等待。")
                return False

            self._last_fg_check_ts = now
            img = self.adb.screencap()
            self._emit_screenshot(img)
            self._last_img = img
            self._last_capture_ts = now
            focus_is_sdk = bool(sdk_fg_fn()) if callable(sdk_fg_fn) else False

            # Check Home first (strictly when channel SDK overlay is NOT on top!)
            if not focus_is_sdk:
                inv_b, img = self.handle_invite_overlay(img, force_reject=True, check_ocr_fallback=True)
                if inv_b:
                    self._emit_screenshot(img)
                    self._last_img = img
                    self._last_capture_ts = time.time()
                    continue
            page = "unknown" if focus_is_sdk else self.detect_page(img)
            if not focus_is_sdk and page == "unknown" and dismiss_snow_solo_statistics(self,img):
                return self.return_home(max_steps=12)
            if page == "home":
                if saw_boot_or_login:
                    # Wait 1.8s & re-check once so delayed post-login popups (每日签到/十日签到) never ambush Task 1!
                    self.sleep(1.8)
                    chk = self.adb.screencap()
                    self._emit_screenshot(chk)
                    self._last_img = chk
                    self._last_capture_ts = time.time()
                    if self.detect_page(chk) != "home":
                        logger.info("[启动游戏] 主界面后又弹出登录弹窗，继续清理至干净主界面...")
                        continue
                logger.info("[启动游戏] ✓ 忍者必须死3已就绪并处于干净主界面 (耗时 %.1fs)！", time.time() - t0)
                return True

            # Already logged in on a normal in-game screen -> hand off to return_home!
            if (not focus_is_sdk) and page not in (
                "unknown", "activity", "summon", "promo_popup", "notice", "reward_modal", "recharge_popup"
            ):
                logger.info("[启动游戏] 已进入游戏内页面 (%s)，执行返回主界面...", page)
                return self.return_home(max_steps=12)

            # A. Pure black / dark Unity boot frame -> wait cleanly with ZERO blind taps!
            if (not focus_is_sdk) and (float(img.mean()) < 10.0 or float(img.std()) < 8.0):
                saw_boot_or_login = True
                cg_empty_since = 0.0
                _log_phase("black_boot", "游戏引擎启动中（黑屏加载），耐心等待...")
                self.sleep(2.0)
                continue

            # Full-frame OCR during boot (boot screens are sparse & fast to OCR, and SDK popups can sit anywhere!)
            txt = self.vision.read_text_concat(img) or ""

            # B. Splash logo ('小白工作室') -> wait cleanly!
            if "小白工作室" in txt or (
                "炎魂" in txt
                and not any(k in txt for k in ("登录", "进入游戏", "检测到新版本", "升级提示", "小米游戏", "广告"))
            ):
                saw_boot_or_login = True
                cg_empty_since = 0.0
                _log_phase("logo", "检测到「小白工作室」开屏 Logo，等待加载完成...")
                self.sleep(2.0)
                continue

            # C. Opening CG (before login) or Post-login full-screen loading CG (after login): zero OCR text!
            if not txt.strip() and not focus_is_sdk:
                saw_boot_or_login = True
                if cg_empty_since == 0.0:
                    cg_empty_since = now
                if tapped_login:
                    _log_phase("post_login_cg", "登录后场景加载中（等待进入主界面）...")
                    self.sleep(1.8)
                else:
                    _log_phase("opening_cg", "检测到开场动画/漫画 CG，等待或轻点跳过...")
                    if (now - cg_empty_since) >= 6.0 and (now - last_cg_skip_ts) >= 6.0:
                        last_cg_skip_ts = now
                        self.tap(640, 360, wait=1.5, check_drift=False)
                    else:
                        self.sleep(1.8)
                continue
            cg_empty_since = 0.0

            # D. Kicked offline / maintenance / network disconnect
            if any(k in txt for k in ("其他设备登录", "异地登录", "已被迫下线", "被迫下线", "强制下线", "其他地方登录", "顶号")):
                logger.warning("[启动游戏] 检测到顶号提示，触发顶号冷却机制！")
                raise KickedOfflineError(txt)
            if any(k in txt for k in ("服务器维护", "停服维护", "系统维护", "例行维护")):
                _log_phase("maint", "检测到服务器维护公告，暂停点击并等待 15s...")
                self.sleep(15.0)
                continue
            if any(k in txt for k in ("网络异常", "重新连接", "连接断开", "连接超时", "网络连接失败", "网络不稳定")):
                logger.warning("[启动游戏] 检测到网络异常提示，点击重连/确定...")
                if not self.tap_text(["重新连接", "重连", "重试", "确定"], roi=(260, 400, 1020, 640), wait=2.5, img=img, check_drift=False):
                    self.tap(640, 528, wait=2.5, check_drift=False)
                continue

            # E. Loading / Hot-update progress ('载入中' / '正在下载' / '资源解压' / '检查更新') -> pure wait!
            if any(k in txt for k in ("载入中", "加载中", "正在下载", "正在更新", "资源解压", "解压资源", "校验资源", "检查更新", "连接中")):
                saw_boot_or_login = True
                _log_phase("loading", "检测到游戏载入/资源更新进度条，等待加载完成...")
                self.sleep(2.0)
                continue

            # F. Channel SDK optional APK update ('检测到新版本' + '取消 / 一键更新') -> STRICTLY tap '取消'!
            if any(k in txt for k in ("检测到新版本", "发现新版本")) and any(k in txt for k in ("取消", "一键更新", "暂不更新", "立即更新")):
                saw_boot_or_login = True
                logger.info("[启动游戏] 检测到渠道「检测到新版本」弹窗，点击「取消」跳过（绝不点一键更新）...")
                if not self.tap_text(["取消", "暂不更新", "以后再说", "跳过"], roi=(200, 420, 700, 640), wait=1.5, img=img, check_drift=False):
                    self.tap(455, 542, wait=1.5, check_drift=False)
                continue

            # G. Channel SDK service upgrade modal ('升级提示' / '游戏服务新版本来啦') -> top-right X (NEVER '升级'!)
            if ("升级提示" in txt and any(k in txt for k in ("新版本", "游戏服务", "升级"))) or "游戏服务新版本" in txt:
                saw_boot_or_login = True
                x_pos = self._find_close_x(img, roi=(620, 15, 1265, 360)) or (996, 91)
                logger.info("[启动游戏] 检测到渠道「升级提示」弹窗，点击右上角 X %s 关闭（绝不点升级）...", x_pos)
                self.tap(x_pos[0], x_pos[1], wait=1.6, check_drift=False)
                continue

            # H. In-game small resource hotfix confirm (NOT channel APK update!)
            if any(k in txt for k in ("发现新资源", "需要下载", "资源更新")) and not any(
                k in txt for k in ("一键更新", "游戏服务", "勾玉", "龙玉", "购买")
            ):
                saw_boot_or_login = True
                logger.info("[启动游戏] 检测到游戏内热更资源提示，点击确定下载...")
                self.tap_text(["确定", "确认", "更新", "下载"], roi=(320, 420, 960, 640), wait=2.5, img=img, check_drift=False)
                continue

            # I. Channel SDK auto-login toast ('登录中' / '正在登录') -> wait cleanly!
            if "登录中" in txt or "正在登录" in txt:
                saw_boot_or_login = True
                sdk_gap_waits = 0
                _log_phase("sdk_login", "渠道 SDK 正在自动登录账号，等待完成...")
                self.sleep(2.0)
                continue

            # J. Channel SDK promo / carousel ads ('小米游戏！超级福利' / '立即参与' / '米币礼券' / '本期不再提醒' etc.)
            has_sdk_ad = any(
                k in txt
                for k in (
                    "小米游戏", "超级福利", "立即参与", "米币礼券", "消费返利", "平台补贴",
                    "华为游戏", "vivo游戏", "OPPO游戏", "新人福利", "新人首单",
                    "优惠券", "代金券", "本期不再提醒", "今日不再提醒",
                )
            )
            sdk_ad_x = self._find_close_x(img, roi=(620, 15, 1265, 360))
            if has_sdk_ad or (focus_is_sdk and sdk_ad_x is not None):
                saw_boot_or_login = True
                sdk_gap_waits = 0
                if sdk_ad_x is not None:
                    logger.info("[启动游戏] 检测到渠道登录广告弹窗，点击右上角 X %s 关闭（绝不误点立即参与）...", sdk_ad_x)
                    self.tap(sdk_ad_x[0], sdk_ad_x[1], wait=1.5, check_drift=False)
                elif self.tap_text(["跳过", "关闭", "取消", "暂不"], roi=(620, 15, 1265, 360), wait=1.5, img=img, check_drift=False):
                    logger.info("[启动游戏] 检测到渠道登录广告弹窗，已点文字关闭。")
                else:
                    self.sleep(1.5)
                continue

            # K. Fresh-install privacy/user-agreement consent dialog (explicit button in modal center, NOT top-left link)
            if any(k in txt for k in ("隐私政策", "用户协议")) and self.vision.find_text(
                img, ["同意并继续", "同意"], roi=(300, 400, 980, 650)
            ) is not None:
                saw_boot_or_login = True
                logger.info("[启动游戏] 检测到用户协议/隐私确认框，点击「同意」...")
                self.tap_text(["同意并继续", "同意"], roi=(300, 400, 980, 650), wait=1.5, img=img, check_drift=False)
                continue

            # L. Clean Title Login Screen ('登录' / '进入游戏' / '点击进入' / '点击开始')
            is_title_login = (
                any(k in txt for k in ("进入游戏", "点击开始", "点击进入", "开始游戏"))
                or ("登录" in txt and any(k in txt for k in ("适龄提示", "开场动画", "点击切换", "用户协议", "新服", "云之国")))
            ) and not any(k in txt for k in ("备战道具", "随机祝福", "经典模式", "疾风模式", "创意工坊"))
            if is_title_login:
                saw_boot_or_login = True
                # Guard the 1~2s gap where Xiaomi SDK still holds window focus right before carousel ad pops over 登录!
                if focus_is_sdk and sdk_gap_waits < 2:
                    sdk_gap_waits += 1
                    _log_phase("sdk_gap", "渠道SDK窗口仍在顶层，先等 1.8s 确认无延迟广告再点登录...")
                    self.sleep(1.8)
                    continue
                sdk_gap_waits = 0
                logger.info("[启动游戏] 标题登录界面就绪，点击「登录/进入游戏」...")
                if not self.tap_text(
                    ["进入游戏", "开始游戏", "点击进入", "点击开始", "登录"],
                    roi=(440, 440, 840, 640),
                    wait=2.5,
                    img=img,
                    check_drift=False,
                ):
                    self.tap(641, 515, wait=2.5, check_drift=False)
                tapped_login = True
                continue

            # M. Post-login Auto-Popups right on Home:
            #    1) 每日签到 ('本月累计签到' / '每日签到', NO X button) -> tap pure right dark edge (1245, 360)
            if "本月累计签到" in txt or "每日签到" in txt:
                logger.info("[启动游戏] 登录后弹出「每日签到」，点击右侧安全边缘 (1245, 360) 关闭（交由每日签到模块核验）...")
                self.tap(1245, 360, wait=1.4, check_drift=False)
                continue

            #    2) 限定十抽签到领 (10-day login modal, NO X button) -> claim glowing free card if present & close!
            if any(
                k in txt for k in ("限定十抽", "限定十轴", "银定十抽", "十抽签到", "十轴签到", "UP限定", "连续登录累计")
            ) and not any(k in txt for k in ("召唤一次", "召唤十次")):
                logger.info("[启动游戏] 登录后弹出「限定十抽签到领」，领取高亮免费卡并关闭...")
                closed_10, _ = self._claim_10day_popup_if_glowing(img)
                if not closed_10:
                    self.tap(1245, 360, wait=1.3, check_drift=False)
                continue

            #    3) Promo / Holiday / Notice / Reward / Unknown popup with top-right X (y <= 230 avoids CG art!)
            if page == "promo_popup":
                self._dismiss_promo_popup(img)
                continue
            if page == "notice":
                self.tap(1168, 52, wait=1.0, check_drift=False)
                continue
            if page == "reward_modal":
                has_again = any(k in txt for k in ("再抽一", "再抽十", "再抽", "再炼"))
                roi_ok = (100, 560, 620, 718) if has_again else (100, 560, 1180, 718)
                fb_xy = (330, 650) if has_again else (640, 645)
                if not self.tap_text(["确定", "确认"], roi=roi_ok, wait=1.0, img=img, check_drift=False):
                    self.tap(fb_xy[0], fb_xy[1], wait=1.0, check_drift=False)
                continue
            if page == "recharge_popup":
                if self.close_verified_recharge_page(img, txt):
                    continue
                return False
            if sdk_ad_x is not None and sdk_ad_x[1] <= 230:
                claimed_u, cur_u = self._claim_free_in_promo_popup(img)
                if claimed_u > 0 and self._is_home_fast(cur_u):
                    continue
                x2 = self._find_close_x(cur_u, roi=(620, 15, 1265, 235)) or sdk_ad_x
                logger.info("[启动游戏] 关闭登录后弹窗右上角 X %s...", x2)
                self.tap(x2[0], x2[1], wait=1.2, check_drift=False)
                continue
            if any(k in txt for k in ("我知道了", "点击空白处", "点击屏幕继续", "点击任意", "关闭", "暂不更新", "以后再说")):
                if not self.tap_text(["我知道了", "暂不更新", "以后再说", "关闭"], roi=(180, 120, 1180, 690), wait=1.1, img=img, check_drift=False):
                    self.tap(640, 665, wait=1.1, check_drift=False)
                continue

            # If game was ALREADY open in foreground (not cold launch / login) and stays on an unrecognized
            # in-game screen for >8s (neither boot/logo/CG/loading/login), hand off promptly to return_home()
            # instead of waiting out the full 150s cold-boot budget!
            if (not saw_boot_or_login) and (not focus_is_sdk) and (time.time() - t0) >= 8.0:
                logger.info("[启动准备] 游戏已在前台但停留在未登记页面，直接交由 return_home() 退出回主界面...")
                return self.return_home(max_steps=12)

            # Fallback pause while waiting for transition
            self.sleep(1.5)

        logger.warning("[启动游戏] 启动等待超时 (%.0fs) 仍未到达主界面，尝试 return_home 兜底...", max_wait_sec)
        return self.return_home(max_steps=8)

    @classmethod
    def wudao_character_prompt_group(cls, text: str) -> str:
        """Recognize the exact event-assigned ninja prompt, not a generic character selection."""
        t=(text or "").replace(" ", "").replace("\n", "")
        if ("当前活动限定出场角色为" not in t or "是否将" not in t
                or "设为出战忍者" not in t or cls.looks_like_payment_request_text(t)):
            return ""
        return next((name for name in ("天枢", "天璇", "天玑", "天权") if name+"组" in t), "")

    def return_home(self, max_steps: int = 14) -> bool:
        """Universally escape from ANY screen, modal, active combat, combat pause, or animated overlay back to Home."""
        self.clear_expected_pages()
        prev_img: Optional[np.ndarray] = None
        prev_page: Optional[str] = None
        stuck_count = 0
        same_page_streak = 0
        top_left_wait_left = 0

        def _tap_top_left_back(x: int, y: int, wait: float, grace_steps: int = 4) -> bool:
            """Safely tap a top-left back arrow overlapping Home's 绝忍/忍阶 icon (55, 65).
            Runs a <4ms pure-template Home re-check RIGHT BEFORE tapping so a slow-unloading scene
            (especially Cabin!) that JUST arrived at Home during OCR NEVER gets tapped into 忍阶!
            Returns True if already arrived at Home (caller should immediately return True).
            """
            nonlocal top_left_wait_left
            if self._home_before_back():
                return True
            self.tap(x, y, wait=wait, humanize=False, check_drift=False)
            top_left_wait_left = grace_steps
            return False

        for_step = 0
        combat_waits = 0
        loading_waits = 0
        combat_pause_tried = 0
        while for_step < max_steps:
            step = for_step
            for_step += 1
            img = self.capture(handle_interrupts=True, check_drift=False)
            if snow_spectate_scoreboard_layout(img):
                if not dismiss_snow_spectate_board(self,img):
                    self.sleep(.5)
                continue
            page = self.detect_page(img)
            if page == "home":
                return True

            if prev_img is not None and self.vision.screen_diff(prev_img, img) < 1.5:
                stuck_count += 1
            else:
                stuck_count = 0
            if prev_page is not None and page == prev_page:
                same_page_streak += 1
            else:
                same_page_streak = 0
            prev_img = img
            prev_page = page

            if page in ("wudao", "wudao_detail", "wudao_bracket", "wudao_knockout") and stuck_count < 3:
                # An assigned-character modal overlays the overview and blocks
                # the back arrow. Generic recovery may cancel, never confirm it.
                body=self.vision.read_text_concat(img,roi=(350,260,930,420)) or ""
                if self.wudao_character_prompt_group(body):
                    cancel=self.vision.find_text(img,"取消",roi=(360,485,590,565))
                    if cancel is not None and cancel.text.strip()=="取消":
                        self.tap(cancel.cx,cancel.cy,wait=1.2,check_drift=False)
                    else:
                        self.sleep(.5)
                    continue
                self.tap(55,53,wait=1.6,check_drift=False)
                continue
            if page == "abyss_cards" and stuck_count < 3:
                self.tap(1215,45,wait=1.0,check_drift=False)
                continue
            if page == "abyss_home" and stuck_count < 3:
                self.tap(55,53,wait=1.4,check_drift=False)
                continue
            if page in ("training_hub","training_detail","training_maps","training_setup") and stuck_count < 3:
                self.tap(62,53,wait=1.25,check_drift=False)
                continue
            if page in ("unknown", "snow_realm", "combat_settle") and dismiss_snow_solo_statistics(self,img):
                continue

            # Anti-rank-bounce guard: right after tapping a top-left back arrow (60, 52)/(66, 52),
            # a slow scene unload or fade-to-Home frame briefly classifies as 'unknown'. NEVER blindly tap
            # (60, 52) again onto Home's 绝忍/忍阶 icon (55, 65) — wait cleanly for Home to finish fading in!
            if page == "unknown" and top_left_wait_left > 0 and not self._looks_like_combat_hud(img):
                logger.debug(
                    "[回主界面] 刚点左上角返回且画面过渡中(剩余缓冲=%d)，等待 0.55s 确认是否已回到主界面...",
                    top_left_wait_left,
                )
                top_left_wait_left -= 1
                self.sleep(0.55)
                continue
            if page != "unknown":
                top_left_wait_left = 0

            # Multi-layer hubs like snow_realm / clan_war legitimately step through 2-7 nested sub-screens
            # all tagged the same page; don't trip stagnation while the screen keeps changing!
            effective_stuck = (
                stuck_count
                if ((page in ("snow_realm", "mimic_training") and same_page_streak < 8) or (page == "clan_war" and same_page_streak < 5))
                else max(stuck_count, same_page_streak)
            )

            full_txt = self._read_zones(img, (self.TOP_ZONE_ROI, self.BOT_ZONE_ROI, self.MODAL_TITLE_ROI, self.DIALOG_BTN_ROI))
            if any(cue in full_txt for cue in ("确定", "确认", "取消", "退出", "再玩", "离开", "解散", "兑换码", "龙玉")):
                full_txt = f"{full_txt} {self.vision.read_text_concat(img, roi=self.DIALOG_MSG_ROI)}"
            logger.debug("[回主界面 step=%d] 当前页面=%s stuck=%d streak=%d", step + 1, page, stuck_count, same_page_streak)
            if snow_spectate_confirm_text(full_txt) and confirm_snow_spectate_leave(self,img,full_txt):
                continue

            # Never tap top-left or burn escape steps while a loading transition (or co-op '0% 0%' loading card) is in progress!
            if page != "clan_war" and self._looks_like_team_loading_screen(img, full_txt):
                if loading_waits < 30:
                    loading_waits += 1
                    for_step -= 1
                    stuck_count = 0
                    same_page_streak = 0
                self.sleep(0.85)
                continue

            # User-ready team room ('取消准备' visible in bottom-right): user personally took over and readied up!
            # Wait patiently for their match to start & finish instead of kicking them out of the room!
            if "取消准备" in full_txt and combat_waits < 36:
                combat_waits += 1
                for_step -= 1
                stuck_count = 0
                same_page_streak = 0
                if combat_waits == 1 or combat_waits % 6 == 0:
                    logger.info("[回主界面] 检测到组队房间已就绪（「取消准备」），尊重当前对局耐心等待开战与结束（不强退房间）...")
                self.sleep(2.5)
                continue

            # Unquittable Solo-combat pause overlay (ONLY '▶ 回到游戏' centered at y=425..465, no '主界面'/'退出'):
            # Check small center box (500,395,780,485) too because y=440 sits just above DIALOG_BTN_ROI(y>=455)!
            if page == "unknown":
                pause_mid_txt = full_txt
                if "回到游戏" not in pause_mid_txt:
                    pause_mid_txt = f"{pause_mid_txt} {self.vision.read_text_concat(img, roi=(500, 395, 780, 485))}"
                if "回到游戏" in pause_mid_txt and not any(
                    k in pause_mid_txt for k in ("主界面", "关卡选择", "退出", "放弃", "结束", "暂时离开")
                ):
                    logger.info("[回主界面] 检测到无退出按钮的纯暂停界面(仅「回到游戏」)，点击中央(640,360)恢复战斗...")
                    self.tap(640, 360, wait=1.5, check_drift=False)
                    continue

            # Active combat escape:
            # - Single-player Arena/Story: tap Pause (1242, 34) ONCE -> opens combat_pause ('主界面') and exits cleanly.
            # - Unquittable live co-op combat (Bounty / Clan Boss / 3V3 / Snow Realm / user-taken-over fight):
            #   Do NOT burn max_steps or trigger [熔断保护] after 20s! Wait patiently (up to 90 * 2.5s = 225s)
            #   until the fight finishes naturally, then auto-clear settlement -> return Home -> resume tasks!
            if page == "unknown" and self._looks_like_combat_hud(img):
                sw_h = cv2.cvtColor(img[495:575, 267:347], cv2.COLOR_BGR2HSV)
                rc_h = cv2.cvtColor(img[496:576, 932:1012], cv2.COLOR_BGR2HSV)
                is_warm_snow_hud = (
                    int(np.count_nonzero((sw_h[:, :, 0] >= 8) & (sw_h[:, :, 0] <= 32) & (sw_h[:, :, 1] >= 120) & (sw_h[:, :, 2] >= 140))) >= 350
                    or int(np.count_nonzero((rc_h[:, :, 0] >= 75) & (rc_h[:, :, 0] <= 108) & (rc_h[:, :, 1] >= 100) & (rc_h[:, :, 2] >= 130))) >= 450
                )
                if (not is_warm_snow_hud) and combat_pause_tried < 1:
                    combat_pause_tried += 1
                    logger.info("[回主界面] 检测到仍处于战斗中，尝试点击右上角暂停按钮(1242, 34)退出...")
                    self.tap(1242, 34, wait=1.0, check_drift=False)
                else:
                    if combat_waits < 90:
                        combat_waits += 1
                        for_step -= 1
                        stuck_count = 0
                        same_page_streak = 0
                    if combat_waits == 1 or combat_waits % 6 == 0:
                        logger.info(
                            "[回主界面] 检测到实时联机/不可中途退出战斗（如悬赏/多人副本/手动接管对局），耐心等待本局打完后自动归位继续任务 (%d/90)...",
                            combat_waits,
                        )
                    self.sleep(2.5)
                continue

            # Stagnation breaker MUST run BEFORE promo_popup / unknown+X / per-page handlers so NO decorative X,
            # unclosable promo, or static text can EVER trap return_home() for all max_steps!
            if effective_stuck >= 2:
                logger.info(
                    "[回主界面] 检测到画面停滞(page=%s, stuck=%d, streak=%d)，尝试多位置关闭...",
                    page,
                    stuck_count,
                    same_page_streak,
                )
                if effective_stuck == 2:
                    x_pos = self._find_close_x(img, threshold=0.48)
                    if x_pos is not None:
                        logger.info("[回主界面] 停滞画面检出弹窗右上角 X %s，优先叉掉...", x_pos)
                        self.tap(x_pos[0], x_pos[1], wait=0.9, check_drift=False)
                        if self.is_home():
                            return True
                    for px, py, pw in ((60, 52, 0.8), (35, 360, 0.5), (1170, 92, 0.5), (1235, 45, 0.5)):
                        self.tap(px, py, wait=pw, check_drift=False)
                        if self.is_home():
                            return True
                elif effective_stuck == 3:
                    if page == "unknown":
                        x_pos = self._find_close_x(img)
                        if x_pos is not None:
                            self.tap(x_pos[0], x_pos[1], wait=0.9, check_drift=False)
                        else:
                            self.tap(1242, 34, wait=0.8, check_drift=False)
                    else:
                        for px, py, pw in ((55, 52, 0.8), (88, 62, 0.8), (640, 35, 0.6)):
                            self.tap(px, py, wait=pw, check_drift=False)
                            if self.is_home():
                                return True
                elif effective_stuck == 4:
                    x_pos = self._find_close_x(img)
                    if x_pos is not None:
                        self.tap(x_pos[0], x_pos[1], wait=0.8, check_drift=False)
                    else:
                        for px, py, pw in ((35, 360, 0.5), (640, 35, 0.5), (1180, 135, 0.6)):
                            self.tap(px, py, wait=pw, check_drift=False)
                            if self.is_home():
                                return True
                elif effective_stuck == 5:
                    for px, py, pw in ((200, 360, 0.5), (640, 40, 0.5), (1190, 108, 0.5)):
                        self.tap(px, py, wait=pw, check_drift=False)
                        if self.is_home():
                            return True
                elif effective_stuck >= 6:
                    x_pos = self._find_close_x(img)
                    if x_pos is not None:
                        self.tap(x_pos[0], x_pos[1], wait=0.9, check_drift=False)
                    else:
                        self.tap(60, 52, wait=1.0, check_drift=False)
                continue

            # Promo / Holiday Gift / Ad overlay: claim any strictly-verified FREE button first, then close via X!
            if page == "promo_popup":
                self._dismiss_promo_popup(img)
                continue

            # Unknown overlay with a crisp top-right '×' close button -> claim free if present, re-check Home, then close!
            if page == "unknown":
                x_pos = self._find_close_x(img)
                if x_pos is not None:
                    claimed_u, cur_u = self._claim_free_in_promo_popup(img)
                    if claimed_u > 0:
                        if self._is_home_fast(cur_u):
                            return True
                        x_pos = self._find_close_x(cur_u)
                    if x_pos is not None:
                        logger.info("[回主界面] 检测到未知弹窗右上角 X %s，直接叉掉关闭...", x_pos)
                        self.tap(x_pos[0], x_pos[1], wait=1.0, check_drift=False)
                    continue

            # Mid-battle buff picker during unpausable multiplayer raid -> pick one so the match doesn't stall
            if page == "combat_buff_pick":
                if not self.tap_text(["选择"], roi=(100, 480, 1180, 700), wait=0.8, img=img):
                    self.tap(640, 568, wait=0.8, check_drift=False)
                continue

            # Universal settlement screen ('挑战结束 / 点击此处返回') -> tap bottom center to exit cleanly
            if any(k in full_txt for k in ("挑战结束", "点击此处返回", "点击继续")):
                if not self.tap_text(["点击此处返回", "点击继续", "返回"], roi=(300, 560, 980, 718), wait=1.2, img=img):
                    self.tap(640, 660, wait=1.2, check_drift=False)
                continue

            # Explicit cancel on channel SDK / in-game Exit Game dialog
            if any(k in full_txt for k in ("再玩一", "再玩")) or ("退出游戏" in full_txt and "小米" in full_txt):
                if not self.tap_text(["再玩一", "再玩", "继续游戏"], roi=(620, 520, 1080, 690), wait=0.9, img=img):
                    self.tap(840, 608, wait=0.9)
                continue

            if "退出游戏" in full_txt:
                if not self.tap_text(["再玩", "取消", "继续"], roi=(200, 440, 1080, 690), wait=0.8, img=img):
                    self.tap(840, 608, wait=0.8)
                continue
            if any(k in full_txt for k in ("离开队伍", "解散队伍", "退出队伍")) and "确定" in full_txt:
                self.tap_text(["确定", "确认"], roi=(620, 440, 960, 620), wait=1.0, img=img)
                continue

            # Generic safe text-button dismissal on unknown overlays (channels/ads/notices with text buttons instead of '×' or '←')
            if page == "unknown" and any(
                k in full_txt
                for k in ("我知道了", "暂不更新", "以后再说", "下次再说", "稍后再说", "跳过", "关闭", "返回", "取消")
            ):
                if self.tap_text(
                    ["我知道了", "暂不更新", "以后再说", "下次再说", "稍后再说", "跳过", "关闭", "返回", "取消"],
                    roi=(120, 40, 1255, 710),
                    wait=1.0,
                    img=img,
                ):
                    logger.info("[回主界面] 检测到未知页面安全文字退出按钮，已点击关闭。")
                    continue

            # Page-specific exact exit actions
            if page == "combat_confirm_exit":
                if not self.looks_like_purchase_dialog(full_txt):
                    if not self.tap_text(["确定", "确认"], roi=(520, 440, 1020, 640), wait=1.8, img=img):
                        self.tap(810, 528, wait=1.8)  # 确定返回主界面
                else:
                    self.tap_text(["取消", "关闭"], roi=(260, 440, 720, 640), wait=0.9, img=img)
                continue
            if page == "combat_pause":
                if "暂时离开" in full_txt:
                    self.tap_text(["暂时离开"], roi=(420, 330, 860, 500), wait=1.6, img=img, check_drift=False)
                elif not self.tap_text(["主界面", "关卡选择", "退出", "放弃", "结束"], roi=(40, 40, 1180, 620), wait=1.3, img=img):
                    self.tap(270, 110, wait=1.3)  # 主界面
                continue
            if page == "combat_relay":
                # Only a verified skip button is safe; never blind-tap a relay overlay.
                if not self.tap_text(["跳过"], roi=(420, 580, 860, 718), wait=1.4, img=img, check_drift=False):
                    logger.warning("[返回主界面] 接力跳过按钮未核验，不盲点。")
                    self.sleep(0.6)
                continue
            if page == "combat_settle":
                rank_result=handle_arena_rank_rise(self,img,full_txt)
                if rank_result is not None:
                    if not rank_result:self.sleep(.5)
                    continue
                if "本局获得宝箱" in full_txt:
                    self.tap(640, 595, wait=1.2)
                elif "点击任意位置继续" in full_txt or "点击任意" in full_txt:
                    self.tap(640, 662, wait=1.3)
                elif "最高分" in full_txt or "距离" in full_txt:
                    self.tap(1038, 655, wait=1.4)
                else:
                    # Bounty / Clan Boss / team settlement screen (centered yellow '确定' at ~640, 665..675)
                    if not self.tap_text(["确定", "确认", "点击此处返回", "点击继续", "返回"], roi=(320, 560, 960, 718), wait=1.3, img=img):
                        self.tap(640, 668, wait=1.3)
                continue
            if page == "combat_result":
                # Tap blue '返回' on left — NEVER tap yellow '再来一次' / '再来一局' on right!
                if not self.tap_text(["返回", "离开", "退出"], roi=(280, 430, 920, 640), wait=1.5, img=img):
                    self.tap(771 if "再来一局" in full_txt else 520, 574 if "再来一局" in full_txt else 505, wait=1.5)
                continue
            if page == "reward_modal":
                # Gacha modals ('再抽一次/再抽十次/再炼化') put '确定' on the LEFT (330,650);
                # centered '恭喜获得' modals (e.g. 雪落多人档位奖励) put '确定' dead-center (640,645)!
                has_again = any(k in full_txt for k in ("再抽一", "再抽十", "再抽", "再炼"))
                roi_ok = (100, 560, 620, 718) if has_again else (100, 560, 1180, 718)
                fb_xy = (330, 650) if has_again else (640, 645)
                if not self.tap_text(["确定", "确认"], roi=roi_ok, wait=1.0, img=img):
                    self.tap(fb_xy[0], fb_xy[1], wait=1.0)
                continue
            if page == "recharge_popup":
                if self.close_verified_recharge_page(img,full_txt):
                    continue
                return False
            if page == "chat":
                # Switch to 家族 tab (OCR-located) first so 私聊 avatar strip & 地区 筛选 panel collapse,
                # then tap safe sky OUTSIDE the chat drawer at (1100, 460) (775 was inside chat cards!).
                if not self.tap_text("家族", roi=(180, 6, 420, 72), wait=0.45, img=img, check_drift=False):
                    self.tap(275, 38, wait=0.45, check_drift=False)
                self.tap(1100, 460, wait=0.85, check_drift=False)
                continue
            if page == "mail":
                self.tap(1170, 92, wait=0.8)
                continue
            if page == "notice":
                self.tap(1168, 52, wait=0.8)
                continue
            if page == "settings":
                in_redeem_modal = "请输入兑换码" in full_txt or (
                    "兑换码" in self.vision.read_text_concat(img, roi=(420, 310, 570, 380))
                    and "确定" in self.vision.read_text_concat(img, roi=(560, 500, 720, 570))
                )
                if in_redeem_modal:
                    # Tap outside the black redeem band cleanly to close modal back to Settings
                    self.tap(180, 145, wait=0.65)
                else:
                    self.tap(1166, 86, wait=0.85)
                continue
            if page == "activity":
                if "本月累计签到" in full_txt or "每日签到" in full_txt:
                    self.tap(1245, 360, wait=0.9, check_drift=False)
                else:
                    self.tap(1235, 45, wait=0.8)
                continue
            if page == "maotai":
                self.tap(640, 30, wait=0.8)
                continue
            if page == "summon":
                ten_hdr_rh = self.vision.read_text_concat(img, roi=(150, 70, 1100, 270))
                if any(
                    k in f"{full_txt} {ten_hdr_rh}"
                    for k in ("限定十抽", "限定十轴", "银定十抽", "十抽签到", "十轴签到", "UP限定", "连续登录")
                ):
                    self._claim_10day_popup_if_glowing(img)
                elif "咒印炼化" in full_txt or "勾玉炼化" in full_txt:
                    if _tap_top_left_back(60, 52, wait=1.45):
                        return True
                else:
                    if _tap_top_left_back(38, 48, wait=1.45):
                        return True
                continue
            if page == "shop":
                if (
                    ("月卡" in full_txt and "神龙契约" in full_txt and "每日领取" in full_txt)
                    or any(k in full_txt for k in ("总计可领取", "专属头框", "专属头像框", "每30次额外领取"))
                ):
                    self.tap(640, 40, wait=0.8)
                else:
                    if _tap_top_left_back(60, 52, wait=1.45):
                        return True
                continue
            if page == "rank":
                # 忍阶 back arrow (60, 52) overlaps Home's 绝忍 icon (55, 65) — unscaled 1.5s wait + fast Home re-check!
                if _tap_top_left_back(60, 52, wait=1.5):
                    return True
                continue
            if page == "battlepass":
                # NOTE: '大奖预览' permanently sits at bottom-left of normal 试炼奖励 page — NEVER treat it as a promo popup!
                # Only dismiss genuine '进阶黄金战令 / ¥45购买' promo overlay; otherwise tap top-left back arrow (55, 52).
                if any(k in full_txt for k in ("进阶黄金战令", "迸阶黄金战令", "达成30级", "45购买", "¥45", "超值返利", "解锁更多")):
                    self.tap(180, 670, wait=0.8)
                else:
                    if _tap_top_left_back(55, 52, wait=1.45):
                        return True
                continue
            if page == "cabin":
                if any(k in full_txt for k in ("分享摊位", "选择玩家", "今日回收价格", "出售一个")):
                    x_cb = self._find_close_x(img, roi=(800, 40, 1220, 220)) or (1082, 120)
                    self.tap(x_cb[0], x_cb[1], wait=0.9, check_drift=False)
                elif "小屋商店" in full_txt and "主题" in full_txt:
                    self.tap(1144, 72, wait=0.8)
                else:
                    # Cabin is a heavy 3D/animated room whose exit to Home takes ~2.0-2.5s!
                    # Unscaled 2.5s wait + pre-tap _is_home_fast() check completely prevents the 2nd tap
                    # from landing on Home's 绝忍/忍阶 icon at (55, 65)!
                    if _tap_top_left_back(66, 52, wait=2.5, grace_steps=5):
                        return True
                continue
            if page == "clan":
                if "家族商店" in full_txt:
                    if _tap_top_left_back(60, 52, wait=1.55):
                        return True
                else:
                    if _tap_top_left_back(88, 62, wait=1.6):  # Clan Hall Home icon
                        return True
                continue
            if page == "friends":
                if "收取饭团" in full_txt and ("全部回赠" in full_txt or "全部收取" in full_txt):
                    self.tap(60, 50, wait=0.9)
                else:
                    if _tap_top_left_back(60, 52, wait=1.45):
                        return True
                continue
            if page == "profile":
                self.tap(1164, 92, wait=0.8)
                continue
            if page == "limited_event":
                if _tap_top_left_back(62, 60, wait=1.45):
                    return True
                continue
            if page == "mimic_training":
                mt_txt = f"{full_txt} {self.vision.read_text_concat(img, roi=(140, 100, 1220, 680))}"
                if "每日目标" in mt_txt or ("随机升级" in mt_txt and "重新抽取" in mt_txt):
                    x_mt = self._find_close_x(img, roi=(800, 40, 1260, 240)) or (1130, 102)
                    self.tap(x_mt[0], x_mt[1], wait=1.0, check_drift=False)
                elif "返回" in mt_txt and "入门" in mt_txt and "精英" in mt_txt:
                    if not self.tap_text(["返回"], roi=(960, 560, 1220, 660), wait=1.0, img=img, check_drift=False):
                        self.tap(1083, 609, wait=1.0, check_drift=False)
                else:
                    if _tap_top_left_back(56, 52, wait=1.4):
                        return True
                continue
            if page == "snow_realm":
                # Clean progress-preserving escape from Solo Refine / Diff / Sect / 佛堂 / Courtyard / Build / Pause / Task Modal / Multi Lobby/Room
                sr_txt = f"{full_txt} {self.vision.read_text_concat(img, roi=(140, 120, 1140, 680))}"
                if "点击任意位置关闭" in sr_txt:
                    self.tap(640, 360, wait=0.9, check_drift=False)
                elif "重置" in sr_txt and "返回主界面" in sr_txt:
                    if not self.tap_text(["返回主界面"], roi=(600, 610, 980, 715), wait=1.8, img=img, check_drift=False):
                        self.tap(786, 667, wait=1.8, check_drift=False)
                elif "确认选择流派" in sr_txt or "未拾取的奖励" in sr_txt:
                    x_sr = self._find_close_x(img, roi=(760, 180, 960, 290)) or (888, 226)
                    self.tap(x_sr[0], x_sr[1], wait=1.0, check_drift=False)
                elif "暂时离开" in sr_txt:
                    self.tap_text(["暂时离开"], roi=(440, 340, 840, 490), wait=1.8, img=img, check_drift=False)
                elif "放弃精炼" in sr_txt or "选择精炼圣物的属性" in sr_txt:
                    self.tap_text(["放弃精炼"], roi=(460, 540, 820, 680), wait=1.0, img=img, check_drift=False)
                elif (
                    any(k in sr_txt for k in ("保留当前难度", "选择该难度", "切换难度"))
                    or ("七剑修罗" in sr_txt and ("选择" in sr_txt or "冷血" in sr_txt))
                ):
                    x_sr = self._find_close_x(img) or (1184, 106)
                    self.tap(x_sr[0], x_sr[1], wait=1.0, check_drift=False)
                elif "已获得秘籍" in sr_txt and "核心" in sr_txt:
                    self.tap(52, 54, wait=1.1, check_drift=False)  # Open 菜单 -> 暂时离开
                elif "战斗内用时" in sr_txt or "尚未开始" in sr_txt:
                    self.tap(1222, 56, wait=1.1, check_drift=False)  # Open Build -> top-left ≡ -> 暂时离开
                elif "每日任务" in sr_txt and "成就任务" in sr_txt:
                    x_sr = self._find_close_x(img) or (1191, 110)
                    self.tap(x_sr[0], x_sr[1], wait=1.0, check_drift=False)
                else:
                    if _tap_top_left_back(52, 54, wait=1.45):
                        return True
                    pop_sr = self.capture(handle_interrupts=False, check_drift=False)
                    if self.vision.has_text(pop_sr, ["离开队伍", "退出队伍", "确定退出", "确定"], roi=(320, 240, 960, 620)):
                        if not self.looks_like_purchase_dialog(self.vision.read_text_concat(pop_sr, roi=(280, 200, 1000, 620))):
                            self.tap_text(["确定", "离开", "退出"], roi=(480, 420, 960, 620), wait=1.1, img=pop_sr, check_drift=False)
                continue
            if page == "bounty" and "购买奖励次数" in full_txt:
                self.tap(810, 170, wait=0.8)
                continue
            if page == "bounty" and "与好友组队完成" in full_txt:
                self.tap(1020, 158, wait=0.8)
                continue

            # Default: standard top-left circular back arrow (60, 52) — guarded by _tap_top_left_back()
            # so a fading Home frame NEVER triggers a double-tap onto Home's 忍阶 avatar icon at (55, 65)!
            if _tap_top_left_back(60, 52, wait=1.8):
                return True

        return self.is_home(self.capture(handle_interrupts=True, check_drift=False))

    # Wording that means the yellow 确定 would CONFIRM A PURCHASE / spend,
    # not merely close a reward popup. Reward wording (恭喜获得 etc.) wins
    # only when none of these are present.
    PURCHASE_DIALOG_KEYWORDS = (
        "购买", "购买饭团", "饭团不足", "是否消耗", "消耗勾玉", "消耗龙玉", "勾玉不足",
        "龙玉不足", "补签", "购买次数", "购买奖励次数", "确认购买", "是否购买", "充值",
        "花费", "消费", "勾玉", "龙玉", "¥", "￥",
        "取消修炼", "放弃修炼", "中断修炼",
    )

    REWARD_TITLE_KEYWORDS = (
        "恭喜获得", "获得奖励", "签到成功", "领取成功",
        "每周结算", "赛季结算", "段位结算", "小组赛结算",
    )
    STRICT_SPEND_OR_CANCEL_KEYWORDS = (
        "购买", "购买饭团", "饭团不足", "是否消耗", "消耗", "勾玉不足",
        "龙玉不足", "补签", "购买次数", "购买奖励次数", "确认购买", "是否购买",
        "充值", "龙玉充值", "花费", "消费", "支付", "续费", "¥", "￥",
        "取消修炼", "放弃修炼", "中断修炼", "取消", "是否",
    )

    @classmethod
    def is_pure_reward_modal(cls, top_txt: str, modal_txt: str) -> bool:
        """True when a modal is unmistakably a pure reward-grant screen (e.g. '恭喜获得 ×10 勾玉').

        Reward popups frequently grant free 勾玉 (so both the word '勾玉' and the green jade icon appear
        inside the modal body!). They ALWAYS carry a reward title ('恭喜获得'/'获得奖励'/'签到成功'/'领取成功')
        and NEVER carry spend/purchase/confirm/cancel wording ('购买'/'消耗'/'充值'/'取消'/'是否'/'¥').
        """
        t_top = top_txt or ""
        t_all = f"{t_top} {modal_txt or ''}"
        if not any(k in t_top for k in cls.REWARD_TITLE_KEYWORDS):
            return False
        # Once the actual modal title proves a reward, a normal event name
        # such as 累计充值奖励 or 获得勾玉 is not a paid confirmation. Preserve
        # explicit spend, cancellation/uncertain modal prompts and real prices.
        if cls.looks_like_payment_request_text(t_all) or any(k in t_all for k in ("取消", "是否", "¥", "￥", "续费")):
            return False
        if re.search(r"\d+\s*元|元\s*购", t_all):
            return False
        return True

    @classmethod
    def looks_like_payment_request_text(cls, txt: str) -> bool:
        """Wide-page evidence of a real action request, not a single commerce noun.

        For a specific yellow confirmation or price/button ROI keep using the
        conservative looks_like_purchase_dialog and visible currency checks.
        This predicate is for broad page OCR where activity descriptions,
        reward names and currency balances are normal and must not stop tasks.
        """
        t = re.sub(r"\s+", "", txt or "")
        if any(k in t for k in (
            "确认购买", "是否购买", "购买确认", "确定购买", "确认充值", "是否充值", "充值确认",
            "确认支付", "支付订单", "选择支付方式", "立即支付", "确认消费", "确认消耗", "是否消耗",
            "勾玉不足", "龙玉不足", "饭团不足", "忍币不足", "余额不足", "支付失败", "订单支付",
            "取消修炼", "放弃修炼", "中断修炼",
        )):
            return True
        # Negative statements ('不消耗勾玉/无需消耗') are not a purchase request.
        t = re.sub(r"(?:不|无需|无须|不会|未|免)(?:再)?(?:消耗|花费|扣除|支付)(?:[0-9,，]+)?(?:个|枚|点)?(?:勾玉|龙玉|人民币|饭团|忍币)", "", t)
        if re.search(r"(?:消耗|花费|扣除|支付)(?:[0-9,，.]+)?(?:个|枚|点)?(?:勾玉|龙玉|人民币|[¥￥])",t):
            return True
        if re.search(r"(?:是否|确认|确定)(?:花费|消费|使用)[0-9,，.]+(?:勾玉|龙玉|人民币|元)",t):
            return True
        return cls.looks_like_recharge_shop_text(t)

    @staticmethod
    def looks_like_recharge_shop_text(txt: str) -> bool:
        """Actual top-up storefront or explicit paid coupon confirmation.
        Ordinary activities may explain 累计充值 and list 龙玉/外观券 rewards.
        """
        t=re.sub(r"\s+","",txt or "")
        packs=("一个龙玉","一小串龙玉","一大串龙玉","一袋龙玉","一箱龙玉","一堆龙玉","首充双倍")
        found=sum(k in t for k in packs)
        if ("龙玉充值" in t and found>=1) or found>=2:
            return True
        return "外观券" in t and "龙玉" in t and any(k in t for k in ("确认购买","是否购买","确认支付","龙玉不足"))

    def close_verified_recharge_page(self,img,txt=None) -> bool:
        """Exit an actual recharge page via visible cancel/back/X, never a payment button.

        An unverified exit remains pending; do not tap a hard-coded coordinate
        on a normal activity page simply because its description says 充值.
        """
        evidence=txt if txt is not None else self._read_zones(img,(self.TOP_ZONE_ROI,self.BOT_ZONE_ROI,self.MODAL_TITLE_ROI,self.DIALOG_MSG_ROI))
        if not self.looks_like_recharge_shop_text(evidence):
            # Tight zone OCR may omit the product list; recheck a real page once.
            body=self.vision.read_text_concat(img,roi=(200,100,1230,680))
            if not self.looks_like_recharge_shop_text(f"{evidence} {body}"):return False
        if self.tap_text(["取消","返回","关闭"],roi=(200,400,1180,720),wait=.8,img=img,exact=True,check_drift=False):return True
        close=self._find_close_x(img,roi=(850,35,1275,245),threshold=.82)
        if close is not None:
            self.tap(*close,wait=.8,check_drift=False)
            return True
        logger.warning("[充值恢复] 确认进入充值页，但未核验退出按钮，保留现场待恢复。")
        return False

    @classmethod
    def looks_like_purchase_dialog(cls, txt: str) -> bool:
        s = txt or ""
        if any(k in s for k in cls.PURCHASE_DIALOG_KEYWORDS):
            return True
        return re.search(r"\d+\s*元|元\s*购", s) is not None

    def dismiss_reward_popups(self, max_clicks: int = 4) -> int:
        saved_exp = self._expected_pages
        self._expected_pages = None
        dismissed = 0
        try:
            for _ in range(max_clicks):
                img = self.adb.screencap_fast()
                # Fast <3ms exit: brightness-guarded clean Home screen has no blocking reward popup
                # (raw match_template alone is brightness-invariant and wrongly matches dimmed modals!)
                if self._is_home_fast(img):
                    break
                rank_result=handle_arena_rank_rise(self,img)
                if rank_result is not None:
                    if rank_result:
                        dismissed+=1
                        continue
                    break
                # Yellow '确定' template alone is NOT proof of a reward popup:
                # purchase confirmations & cancel-training modals use the same button.
                # Fail closed on OCR failure, purchase wording, or paid currency icons —
                # EXCEPT pure reward-grant popups ('恭喜获得 ×10 勾玉' with zero spend/cancel wording!).
                m = self.vision.match_template(img, "btn_confirm_yellow", roi=(150, 570, 780, 712), threshold=0.80)
                if m:
                    top_txt = self.vision.read_text_concat(img, roi=(340, 25, 940, 200))
                    top_failed = bool(getattr(self.vision, "last_ocr_failed", False))
                    modal_txt = self.vision.read_text_concat(img, roi=(250, 30, 1030, 620))
                    modal_failed = bool(getattr(self.vision, "last_ocr_failed", False))
                    btn_strip_txt = self.vision.read_text_concat(img, roi=(180, 550, 1100, 715))
                    if (
                        not top_failed
                        and not modal_failed
                        and self.is_pure_reward_modal(top_txt, f"{modal_txt} {btn_strip_txt}")
                    ):
                        self.tap(m[0], m[1], wait=0.7, check_drift=False)
                        dismissed += 1
                        continue
                    is_paid = (
                        top_failed
                        or modal_failed
                        or self.looks_like_purchase_dialog(modal_txt)
                        or self.vision.has_paid_currency(img, (250, 120, 1030, 620), is_price_strip=False)
                    )
                    if is_paid:
                        logger.warning("[安全拦截] 黄色确定疑似购买/消耗/取消修炼确认框或OCR失败(%s)，拒绝点击，改点取消。",
                                       modal_txt[:40])
                        if not self.tap_text(["取消", "关闭", "放弃"], roi=(250, 440, 900, 712),
                                             wait=0.7, img=img, check_drift=False):
                            break  # leave it for the caller / global popup handler
                        continue
                    has_reward_ctx = (
                        any(k in top_txt for k in self.REWARD_TITLE_KEYWORDS)
                        or any(k in btn_strip_txt for k in ("再抽一", "再抽十", "再抽", "再炼化"))
                    )
                    if not has_reward_ctx:
                        logger.debug("[安全拦截] 黄色确定框顶部未含奖励标题(%s)，非奖励弹窗，留给调用方处理。", top_txt[:40])
                        break
                    self.tap(m[0], m[1], wait=0.7, check_drift=False)
                    dismissed += 1
                    continue
                # Single combined bottom strip OCR (replaces 2 separate OCR calls!)
                bot_all = self.vision.read_text_concat(img, roi=(360, 560, 1180, 718))
                if any(k in bot_all for k in ("再抽一", "再抽十", "再抽", "再炼化")):
                    if not self.tap_text(["确定", "确认"], roi=(100, 560, 620, 718), wait=0.75, img=img, check_drift=False):
                        self.tap(330, 650, wait=0.75, check_drift=False)
                    dismissed += 1
                    continue
                if any(k in bot_all for k in ("点击空白处", "点击屏幕继续", "点击任意")):
                    self.tap(640, 665, wait=0.7, check_drift=False)
                    dismissed += 1
                    continue
                top = self.vision.read_text_concat(img, roi=(380, 30, 900, 200))
                top_ocr_failed = bool(getattr(self.vision, "last_ocr_failed", False))
                if not top_ocr_failed and any(k in top for k in self.REWARD_TITLE_KEYWORDS):
                    modal_body = self.vision.read_text_concat(img, roi=(250, 120, 1030, 620))
                    body_ocr_failed = bool(getattr(self.vision, "last_ocr_failed", False))
                    pure = self.is_pure_reward_modal(top,f"{modal_body} {bot_all}")
                    if body_ocr_failed or (not pure and (
                        self.looks_like_purchase_dialog(modal_body)
                        or self.vision.has_paid_currency(img,(250,120,1030,620),is_price_strip=False)
                    )):
                        logger.warning("[安全拦截] 疑似含消耗/购买文案或OCR失败(%s)，拒绝自动点击确定。", modal_body[:40])
                        break
                    if not self.tap_text(["确定", "确认"], roi=(100, 560, 1180, 718), wait=0.75, img=img, check_drift=False):
                        self.tap(640, 645, wait=0.75, check_drift=False)
                    dismissed += 1
                    continue
                break
        finally:
            self._expected_pages = saved_exp
        return dismissed

    def _locate_home_entry_xy(self, entry_key: str, img: Optional[np.ndarray]) -> Optional[Tuple[int, int]]:
        """Resolve Home entry coordinates dynamically for left-panel icons that can shift across accounts
        (e.g. returning-player accounts where 忍者小屋 moves to col-1 row-6 and 通灵兽 moves to col-2 row-1!).
        Permanent static Home icons keep their exact HOME_COORDS.
        """
        default_xy = self.HOME_COORDS[entry_key]
        if img is None:
            return None if entry_key == "maotai" else default_xy
        if entry_key == "maotai":
            from nmd3.tasks.shop_summon import MaotaiGiftTask
            return MaotaiGiftTask(self, self.cfg)._find_home_maotai_icon(img)
        if entry_key == "cabin":
            b = self.vision.find_text(img, ["忍者小屋", "小屋"], roi=(5, 130, 230, 640))
            if b is not None:
                return (b.cx, max(165, b.cy - 22))
        elif entry_key == "patrol":
            b = self.vision.find_text(img, ["通灵兽"], roi=(80, 130, 230, 560))
            if b is not None:
                return (b.cx, max(165, b.cy - 22))
            # While patrolling, the icon text changes from '通灵兽' to '03小时26分' (NOT '2天23小时' holiday packs!)
            for cand in self.vision.ocr(img, roi=(80, 140, 230, 440)):
                ct = re.sub(r"\s+", "", cand.text or "")
                if "天" not in ct and re.search(r"\d{1,2}小时\d{1,2}分|\d{1,2}分\d{1,2}秒", ct):
                    return (cand.cx, max(165, cand.cy - 22))
        return default_xy

    def goto_home_entry(self, entry_key: str, wait: float = 1.6, expected_pages: Optional[Iterable[str]] = None) -> bool:
        """Ensure we are on Home screen, tap a named Home icon (retrying once if still on Home), and lock drift guard.

        页面图优先：从当前页查最短路径逐步验证走过去（比如悬赏大厅
        去商店不必先回主界面）；图走不通再回退下面的旧逻辑。
        maotai 入口位置动态，不走图。
        """
        self.clear_expected_pages()
        if entry_key in self.HOME_COORDS and entry_key not in ("maotai", "weapon", "treasure", "cabin", "patrol", "top_limited", "right_limited"):
            from nmd3.core.page_graph import ENTRY_PAGE
            target_page = ENTRY_PAGE.get(entry_key, entry_key)
            try:
                if self.navigate_via_graph(target_page):
                    self.note_task_progress("verified_entry", entry_key)
                    if expected_pages is not None:
                        self.set_expected_pages(expected_pages)
                    return True
            except (StopRequested, KickedOfflineError, ClanWarPreemptError, TaskTimeoutError):
                raise
            except Exception as exc:  # 图导航异常不拖垮旧逻辑
                logger.warning("[页面图] 导航异常，回退旧逻辑: %s", exc)
        if not self.return_home():
            logger.error("无法返回主界面，跳过入口: %s", entry_key)
            return False
        if entry_key not in self.HOME_COORDS:
            logger.error("未知主界面入口: %s（可用: %s）", entry_key, ", ".join(sorted(self.HOME_COORDS)))
            return False
        for retry in range(4):
            # Re-verify we are STILL on Home right before tapping HOME_COORDS (prevents tapping Chat's 发送 at 678,650!).
            # On retry==0, reuse the frame return_home() JUST verified (<0.55s ago) to save a redundant 285ms capture.
            if retry == 0 and (time.time() - self._last_capture_ts) < 0.55 and self._last_img is not None:
                pre_img = self._last_img
            else:
                pre_img = self.adb.screencap_fast()
            if pre_img is None:
                logger.warning("[入口保护] 未截到主界面，不点击 %s", entry_key)
                return False
            if not self.is_home(pre_img):
                pre_page = self.detect_page(pre_img)
                if expected_pages is not None and pre_page in expected_pages:
                    logger.info("[入口确认] 延迟加载已完成，当前已进入目标页面(%s)！", pre_page)
                    self.set_expected_pages(expected_pages)
                    self.note_task_progress("verified_entry", entry_key)
                    return True
                logger.warning("[入口保护] 即将点击 %s 前检测到已离开主界面(%s)，先返回主界面！", entry_key, pre_page)
                if not self.return_home():
                    return False
                continue

            location = self._locate_home_entry_xy(entry_key, pre_img)
            if location is None:
                logger.warning("[入口保护] 未核验动态入口 %s，跳过本次点击", entry_key)
                return False
            x, y = location
            self.tap(x, y, wait=wait, check_drift=False)
            # Fast-path landing check: ONE capture first; only wait_stable() if screen is still mid-transition ('unknown')!
            img = self.capture(handle_interrupts=True, check_drift=False)
            actual = self.detect_page(img)
            if actual == "unknown":
                img = self.wait_stable(timeout=2.2, interval=0.30)
                actual = self.detect_page(img)
            if actual == "unknown" and expected_pages is not None:
                # A slow transition can still be "unknown" here and only resolve into a
                # WRONG known page (e.g. summon) on the next capture, which then trips
                # the drift guard inside the task and loops the whole module. Give the
                # page one more beat and re-classify before accepting the landing.
                self.sleep(0.9)
                img = self.capture(handle_interrupts=True, check_drift=False)
                actual = self.detect_page(img)
                if actual == "unknown":
                    # Never wave an unidentified page through as the expected
                    # one: the task would tap blind on whatever this is.
                    logger.warning("[入口确认] 点击 %s 后页面仍未识别，拒绝放行（期望=%s）", entry_key, sorted(expected_pages))
                    return False
            if actual != "home":
                if expected_pages is None or actual in expected_pages:
                    if actual != "unknown":
                        self.note_task_progress("verified_entry", entry_key)
                    if expected_pages is not None:
                        self.set_expected_pages(expected_pages)
                    return True
                # Accidentally landed on a different known page (e.g. user moved screen mid-tap) -> return Home & retry!
                logger.warning("[入口纠偏] 点击 %s 却进入 %s，返回主界面重试...", entry_key, actual)
                if not self.return_home():
                    return False
                continue
            if entry_key == "cabin" and actual == "home":
                # 入小屋的淡出较慢，先确认延迟加载，避免把第二次点击送到小屋页面。
                self.sleep(1.1)
                late = self.capture(handle_interrupts=True, check_drift=False)
                if self.detect_page(late) == "cabin" and (expected_pages is None or "cabin" in expected_pages):
                    if expected_pages is not None:
                        self.set_expected_pages(expected_pages)
                    self.note_task_progress("verified_entry", entry_key)
                    return True
            if retry < 3:
                logger.info("[入口重试] 点击 %s 后仍在主界面，重试一次...", entry_key)
        return False

    def navigate_via_graph(self, target: str, max_steps: int = 6) -> bool:
        """页面图导航：识别当前页 -> BFS 最短路径 -> 逐步点、逐步验证。

        任何一步落点与图不一致就停下返回 False，交回旧逻辑
        （return_home / goto_home_entry），绝不按图盲点到底。
        """
        from nmd3.core.page_graph import PAGES, shortest_path

        if target not in PAGES:
            logger.error("[页面图] 未登记的目标页面: %s", target)
            return False
        img = self.capture(handle_interrupts=True, check_drift=False)
        current = self.detect_page(img)
        path = shortest_path(current, target)
        if path is None:
            logger.warning("[页面图] %s -> %s 无登记路径", current, target)
            return False
        if len(path) > max_steps:
            logger.warning("[页面图] 路径过长(%d 步)，放弃", len(path))
            return False
        for edge in path:
            if edge.src != "home" and (edge.dst == "home" or (edge.x <= 120 and edge.y <= 100)):
                if self._home_before_back():
                    return target == "home"
            logger.info("[页面图] %s -> %s：%s", edge.src, edge.dst, edge.label)
            if edge.swipe:
                self.swipe(*edge.swipe, wait=0.9, check_drift=False)
            self.tap(edge.x, edge.y, wait=1.4, check_drift=False)
            landed_img = self.capture(handle_interrupts=True, check_drift=False)
            landed = self.detect_page(landed_img)
            if landed in ("unknown", edge.src):
                # Slow scene fade-out (e.g. home -> cabin / clan) may still read as src at 1.4s -> wait for settle!
                landed_img = self.wait_stable(timeout=2.5, interval=0.35)
                landed = self.detect_page(landed_img)
            # clan_hub 需核验确已进入家族右厅（蓝门/首领/可挑战），不能盲把任何 clan 都当作右厅！
            if edge.dst == "clan_hub" and landed == "clan":
                from nmd3.tasks.clan import ClanDailyTask
                if ClanDailyTask._has_right_room_blue_portal(landed_img) or self.vision.has_text(
                    landed_img, ["首领", "可挑战"], roi=(120, 90, 1265, 340)
                ):
                    landed = "clan_hub"
            if landed != edge.dst:
                logger.warning(
                    "[页面图] 期望落到 %s，实际 %s，停下交回旧逻辑",
                    edge.dst, landed)
                return False
        return True

    def enter_or_reuse_hub(
        self,
        hub_entry: str,
        wait: float = 1.5,
        expected_pages: Optional[Iterable[str]] = None,
    ) -> bool:
        """Reuse an already-open hub lobby (e.g. 集会所 / 决斗场 / 聊天 / 商店) seamlessly without returning Home!
        Falls back to `goto_home_entry()` if not currently inside `hub_entry`.
        """
        cur = (
            self._last_img
            if (self._last_img is not None and (time.time() - self._last_capture_ts) < 1.2)
            else self.capture(handle_interrupts=True, check_drift=False)
        )
        if cur is not None and self.detect_page(cur) == hub_entry:
            self.note_task_progress("verified_entry", hub_entry)
            logger.info("[无缝衔接] 已在「%s」同一入口大厅内，直接切入下一板块无需退回主界面！", hub_entry)
            if expected_pages is not None:
                self.set_expected_pages(expected_pages)
            return True
        return self.goto_home_entry(hub_entry, wait=wait, expected_pages=expected_pages)

    def exit_to_hub_or_home(self, hub_page: str, stay_in_hub: bool, max_steps: int = 5) -> bool:
        """When `stay_in_hub=True`, step back cleanly ONLY to the shared hub lobby (`hub_page`, e.g. 集会所/决斗场/聊天)
        so the immediately following task reuses the same entry without exiting to Home!
        When `stay_in_hub=False`, return all the way to Home as usual.
        """
        if not stay_in_hub:
            return self.return_home()
        self.clear_expected_pages()
        for _ in range(max_steps):
            cur = self.capture(handle_interrupts=True, check_drift=False)
            pg = self.detect_page(cur)
            if pg == hub_page:
                return True
            if pg == "home":
                return True
            if pg == "combat_settle":
                rank_result=handle_arena_rank_rise(self,cur)
                if rank_result is not None:
                    if not rank_result:self.sleep(.5)
                    continue
                self.tap(640, 675, wait=1.1, check_drift=False)
                continue
            mid_txt = self.vision.read_text_concat(cur, roi=(320, 210, 960, 595)) or ""
            if (
                any(k in mid_txt for k in ("确定离开队伍", "确认离开队伍", "是否离开队伍", "确定退出队伍"))
                and not self.looks_like_payment_request_text(mid_txt)
            ):
                ok_btn = self.vision.find_text(cur, ["确定", "离开"], roi=(660, 440, 960, 610), exact=True)
                if ok_btn is not None:
                    self.tap(ok_btn.cx, ok_btn.cy, wait=1.4, check_drift=False)
                    continue
            self.tap(60, 52, wait=1.2, check_drift=False)
        return self.detect_page(self.capture(handle_interrupts=True, check_drift=False)) in (hub_page, "home")

    @staticmethod
    def _squad_name(text):
        return re.sub(r"[\s（）()\-—–－]", "", text or "")

    @staticmethod
    def _squad_gold(img,roi):
        x1,y1,x2,y2=roi
        crop=img[y1:y2,x1:x2]
        if crop.size==0:return False
        hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
        gold=(hsv[:,:,0]>=12)&(hsv[:,:,0]<=43)&(hsv[:,:,1]>=90)&(hsv[:,:,2]>=170)
        return float(np.mean(gold))>.42

    def _squad_name_matches(self,a,b):
        aa,bb=self._squad_name(a),self._squad_name(b)
        return bool(aa and bb and (aa==bb or (any(k in (a or "")+(b or "") for k in "-—–－") and aa.replace("一","")==bb.replace("一",""))))

    def _squad_selection(self,img,name):
        """Return (selected, active) from the highlighted saved plan and its own 使用中 badge."""
        boxes=self.vision.ocr(img,roi=(15,90,245,615))
        selected=next((b for b in boxes if self._squad_name_matches(b.text,name) and self._squad_gold(img,(35,max(0,b.cy-22),215,min(720,b.cy+22)))),None)
        if selected is None:return False,False
        active=any("使用中" in b.text and 8<selected.cy-b.cy<75 for b in boxes)
        return True,bool(active and self.vision.find_text(img,"一键上阵",roi=(995,640,1275,718),exact=True))

    def squad_is_current(self, slot_index: int) -> bool:
        verified_at = getattr(self, "_squad_verified_at", 0.0)
        return bool(slot_index and getattr(self, "_verified_squad_slot", None) == slot_index
                    and verified_at and 0 <= time.monotonic() - verified_at < 600)

    def switch_squad_preset(self, slot_index: int) -> bool:
        """Apply saved plan #1..11 in the actual 方案列表 (not 当前装备).

        Verified 2026-12-30: grid -> selected golden tile -> 确定 ->
        启用方案 -> named confirmation -> 使用中 + actual selected plan.
        Never enter edit/delete/create, never count preview as active.
        """
        if slot_index==0:return True
        if not isinstance(slot_index,int) or isinstance(slot_index,bool) or not 1<=slot_index<=11:
            logger.warning("[小队切换] 非法预设槽位 %r，跳过切队。",slot_index);return False
        if self.squad_is_current(slot_index):
            logger.info("[小队切换] 复用本轮已核验使用中的方案%d", slot_index)
            return True
        self._verified_squad_slot = None
        self._switching_squad = True
        try:
            if not self._activate_squad_preset(slot_index):
                return False
            self._verified_squad_slot = slot_index
            self._squad_verified_at = time.monotonic()
            return True
        finally:
            self._switching_squad = False

    def _activate_squad_preset(self, slot_index: int) -> bool:
        if not self.goto_home_entry("squad",wait=1.8,expected_pages={"squad"}):
            logger.warning("[小队切换] 无法进入小队搭配界面");return False
        def raw():return self.capture(handle_interrupts=False,check_drift=False)
        def wait_frame(predicate,seconds=8):
            deadline=time.monotonic()+seconds
            while time.monotonic()<deadline:
                self.check_control();f=raw()
                if predicate(f):return f
                self.sleep(.25)
            return None
        def modal(f):return "方案选择" in (self.vision.read_text_concat(f,roi=(280,96,1000,155)) or "")
        def safe_btn(f,text,roi):
            b=self.vision.find_text(f,text,roi=roi,exact=True)
            if b is None or b.text.strip()!=text:return None
            if not self.vision.is_safe_non_jade_roi(f,(max(0,b.x1-12),max(0,b.y1-10),min(1280,b.x2+12),min(720,b.y2+10)),strict_no_jade=True):return None
            return b
        verified=False;name="";stage="小队入口"
        try:
            img=raw()
            if self.detect_page(img)!="squad":return False
            b=self.vision.find_text(img,"方案列表",roi=(260,630,515,718),exact=True)
            if b is None:return False
            self.tap(b.cx,b.cy,wait=.7,check_drift=False)
            stage="方案列表";img=wait_frame(modal)
            if img is None:return False
            row,col=divmod(slot_index-1,3);cx=(397,634,871)[col];cy=196+row*68
            roi=(cx-98,cy-24,cx+98,cy+24)
            # Empty slots / an uncalibrated extra page must fail closed.
            name=(self.vision.read_text_concat(img,roi=roi) or "").strip()
            if not name or not self._squad_name(name) or any(x in name for x in ("创建方案","当前装备","空缺","未解锁")):
                logger.warning("[小队切换] 未核验第%d个已保存方案",slot_index);return False
            self.tap(cx,cy,wait=.35,check_drift=False)
            stage="方案黄选中";img=wait_frame(lambda f:modal(f) and self._squad_gold(f,roi) and self._squad_name_matches(self.vision.read_text_concat(f,roi=roi),name))
            if img is None:return False
            stage="方案列表确定";b=safe_btn(img,"确定",(700,570,960,645))
            if b is None:return False
            self.tap(b.cx,b.cy,wait=.5,check_drift=False)
            stage="已选方案预览";img=wait_frame(lambda f:not modal(f) and self._squad_selection(f,name)[0])
            if img is None:return False
            if self._squad_selection(img,name)[1]:
                verified=True
                logger.info("[小队切换] 方案%d「%s」已使用中，不重复启用",slot_index,name)
            else:
                stage="启用方案按钮";b=safe_btn(img,"启用方案",(995,640,1275,718))
                if b is None:return False
                self.tap(b.cx,b.cy,wait=.5,check_drift=False)
                def confirm(f):
                    t=self.vision.read_text_concat(f,roi=(280,250,1030,455)) or ""
                    m=re.search(r"是否将(.+?)装备为当前方案",t.replace(" ",""))
                    return bool(m and self._squad_name_matches(m[1],name) and not self.looks_like_payment_request_text(t))
                stage="具名启用确认及按钮"
                img=wait_frame(lambda f:confirm(f) and safe_btn(f,"确定",(695,470,960,575)) is not None)
                if img is None:return False
                b=safe_btn(img,"确定",(695,470,960,575))
                if b is None:return False
                self.tap(b.cx,b.cy,wait=.7,check_drift=False)
                stage="使用中核验";img=wait_frame(lambda f:self._squad_selection(f,name)[1])
                verified=img is not None
                if not verified:return False
                logger.info("[小队切换] 方案%d「%s」已核验使用中",slot_index,name)
        finally:
            self.clear_expected_pages()
            if not verified:
                logger.warning("[小队切换] 方案%d「%s」未核验启用，卡在%s",slot_index,name or "未识别",stage)
                try:
                    f=raw();txt=self.vision.read_text_concat(f,roi=(260,100,1040,460)) or ""
                    if modal(f) or "装备为当前方案" in txt:
                        cancel=self.vision.find_text(f,"取消",roi=(320,470,610,645),exact=True)
                        if cancel:self.tap(cancel.cx,cancel.cy,wait=.7,check_drift=False)
                except (StopRequested,KickedOfflineError,ClanWarPreemptError):raise
                except Exception:pass
                self.return_home(max_steps=6)
        return bool(self.return_home(max_steps=6))
