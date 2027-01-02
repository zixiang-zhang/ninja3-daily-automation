"""Task orchestrator, execution statistics, and 24/7 daemon scheduler."""

from __future__ import annotations

import logging
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Type

import numpy as np

from nmd3.core.adb_client import AdbClient
from nmd3.core.history import HistoryStore
from nmd3.core.squad import squad_slot
from nmd3.core.license import LicenseError, require_active_license
from nmd3.core.navigator import (
    ClanWarPreemptError,
    GameNavigator,
    KickedOfflineError,
    SkipTaskRequested,
    StopRequested,
    WudaoKnockoutPreemptError,
)
from nmd3.core.vision import VisionEngine
from nmd3.tasks.assembly import BountyDailyTask, CallBountyCampTask, SnowRealmEventTask, WorkshopDailyTask
from nmd3.tasks.base import BaseTask, TaskResult
from nmd3.tasks.basic_daily import (
    BattlePassTask,
    DailySignInTask,
    FriendRiceBallTask,
    LimitedEventTask,
    MailClaimTask,
    RankPrestigeTask,
    RedDotSweepTask,
    RedeemCodeTask,
)
from nmd3.tasks.cabin_patrol import BeastPatrolTask, NinjaCabinTrainingTask
from nmd3.tasks.clan import ClanDailyTask, clan_war_verified_complete
from nmd3.tasks.duel_arena import ArenaDailyTask, Mode3v3Task
from nmd3.tasks.mimic_training import MimicTrainingTask
from nmd3.tasks.region_hangup import RegionHangupTask
from nmd3.tasks.shop_summon import (
    BountyShopBooksTask,
    MaotaiGiftTask,
    MysteryShopTask,
    ShenlongContractTask,
    ShopAllInOneTask,
    SummonFreeTask,
)
from nmd3.tasks.parrot_parity import (
    AbyssCardTimingTask,
    ClanLeagueTask,
    JueshengXialuTask,
    SnowRealmDailyTask,
    WudaoDahuiTask,
)
from nmd3.tasks.village_trial import VillageTrialTask
from nmd3.tasks.weekend_events import WeekendEventTask

logger = logging.getLogger("nmd3.runner")

# own_s_wait_team_sec 配置无定义时的合理默认（自持 S 等队秒数）。
OWN_S_WAIT_TEAM_SEC_DEFAULT = 240


def _clamp_int(value, default: int, lo: int, hi: int) -> int:
    try:
        return max(lo, min(hi, int(value)))
    except (TypeError, ValueError):
        return default



# Game prices: cabin and village trial each require five rice balls.
# Other deferred tasks retain their own resource checks (at least one).
def rice_retry_minimum(task_id: str, cfg=None) -> int:
    if task_id=="village_trial":
        return 10 if (cfg or {}).get("daily",{}).get("ninja_cabin_training",True) else 5
    return 5 if task_id=="ninja_cabin_training" else 1


def ready_rice_retry_ids(task_ids, rice, cfg=None):
    """Order only affordable pending tasks, preserving cabin before sweepers."""
    if rice is None:return []
    return sorted(dict.fromkeys(t for t in task_ids if rice>=rice_retry_minimum(t,cfg)),
                  key=lambda t: 0 if t=="ninja_cabin_training" else 2 if t=="village_trial" else 1)


def clamp_runtime_config(cfg: dict) -> dict:
    """配置钳制（原地）：手改 YAML 的极端值不得让巡逻/工坊/3V3 无上限跑。

    家族战巡逻 0~240 分钟、工坊赏金 0~90 分钟/单局 30~600 秒、
    3V3 max_matches 1~20、自持 S 等队默认 240 秒（60~900）。
    """
    if not isinstance(cfg, dict):
        return cfg
    clan = cfg.get("clan")
    if isinstance(clan, dict) and "clan_war_patrol_minutes" in clan:
        clan["clan_war_patrol_minutes"] = _clamp_int(clan.get("clan_war_patrol_minutes"), 120, 0, 240)
    assembly = cfg.get("assembly")
    if isinstance(assembly, dict):
        workshop = assembly.get("workshop_daily")
        if isinstance(workshop, dict):
            if "bounty_challenge_minutes" in workshop:
                workshop["bounty_challenge_minutes"] = _clamp_int(
                    workshop.get("bounty_challenge_minutes"), 0, 0, 90)
            if "max_run_seconds" in workshop:
                workshop["max_run_seconds"] = _clamp_int(workshop.get("max_run_seconds"), 90, 30, 600)
        bounty = assembly.get("bounty")
        if isinstance(bounty, dict):
            bounty["own_s_wait_team_sec"] = _clamp_int(
                bounty.get("own_s_wait_team_sec", OWN_S_WAIT_TEAM_SEC_DEFAULT),
                OWN_S_WAIT_TEAM_SEC_DEFAULT, 60, 900)
    duel = cfg.get("duel")
    if isinstance(duel, dict):
        mode_3v3 = duel.get("mode_3v3")
        if isinstance(mode_3v3, dict) and "max_matches" in mode_3v3:
            mode_3v3["max_matches"] = _clamp_int(mode_3v3.get("max_matches"), 8, 1, 20)
    return cfg

# Optimal execution order (ALL same-entrance hubs grouped contiguously + rice-ball earners BEFORE spenders!):
# 1. Rice-ball Earners: Mail / Sign-in / Friends(+15) / Shop(1 visit) / Maotai / Summon(1 visit) / Limited Events / Redeem ->
# 2. Cabin & Patrol / Clan(1 visit) ->
# 3. Duel Hub (1 seamless visit with FULL rice balls: Arena weekly clearing -> 3V3 rewards!) ->
# 4. Rank Daily Quests & Prestige (BEFORE Village Trial drains rice balls to 0 so 竞技场跑酷 daily quest always runs!) ->
# 5. Assembly Hub (1 seamless visit: Bounty -> Village Trial -> Workshop -> Snow Realm -> Weekend!) -> Battle Pass (1 visit!) ->
# 6. Chat Hub (1 seamless visit: Private Pouches & Clan Envelopes -> Region Hangup!) -> Tail SS+ Camp!
TASK_CLASSES: List[Type[BaseTask]] = [
    MailClaimTask,
    DailySignInTask,
    FriendRiceBallTask,
    ShopAllInOneTask,
    MaotaiGiftTask,
    SummonFreeTask,
    LimitedEventTask,
    RedeemCodeTask,
    NinjaCabinTrainingTask,
    BeastPatrolTask,
    ClanDailyTask,
    ClanLeagueTask,
    AbyssCardTimingTask,
    ArenaDailyTask,
    Mode3v3Task,
    WudaoDahuiTask,
    JueshengXialuTask,
    RankPrestigeTask,
    BountyDailyTask,
    VillageTrialTask,
    WorkshopDailyTask,
    SnowRealmEventTask,
    WeekendEventTask,
    MimicTrainingTask,
    SnowRealmDailyTask,
    BattlePassTask,
    RedDotSweepTask,
    RegionHangupTask,
    CallBountyCampTask,
]


# 鹦鹉执行顺序模块名 -> 本项目 task_id（自定义顺序里可写中文名或 task_id）
EXECUTION_ORDER_ALIASES = {
    "定时操作": "mail_claim", "深渊挑战": "clan_daily", "家族对战": "clan_daily",
    "决胜狭路": "juesheng_xialu", "3V3匹配": "mode_3v3", "3v3匹配": "mode_3v3",
    "创意工坊": "workshop_daily", "周末活动": "weekend_event", "备战副本": "clan_daily",
    "单次操作": "daily_signin", "神秘商店": "shop_all", "竞技场": "arena_daily",
    "新版悬赏": "bounty_daily", "地区挂机": "region_hangup", "雪落忍界": "snow_realm_event",
    "拟态特训": "mimic_training", "武道大会": "wudao_dahui", "家族联赛": "clan_league",
}


def order_task_classes(classes, cfg) -> list:
    """自定义执行顺序（纯逻辑）：parrot.settings.execution_order_enabled 开启且
    execution_order 非空时，按列表顺序（task_id 或鹦鹉模块名）重排；
    未列出的任务保持内置相对顺序排在后面；未知/重复项忽略。"""
    settings = ((cfg.get("parrot", {}) or {}).get("settings", {}) or {}) if isinstance(cfg, dict) else {}
    if not settings.get("execution_order_enabled", False):
        return list(classes)
    raw = settings.get("execution_order") or []
    if isinstance(raw, str):
        raw = [x.strip() for x in raw.replace("，", ",").replace("→", ",").split(",") if x.strip()]
    wanted: list = []
    for item in raw:
        tid = EXECUTION_ORDER_ALIASES.get(str(item).strip(), str(item).strip())
        if tid and tid not in wanted:
            wanted.append(tid)
    if not wanted:
        return list(classes)
    by_id = {cls.task_id: cls for cls in classes}
    ordered = [by_id[tid] for tid in wanted if tid in by_id]
    ordered += [cls for cls in classes if cls.task_id not in set(wanted)]
    return ordered


def prioritize_closing_tasks(classes, cfg, *, now=None, mode_3v3_done: bool = False) -> list:
    """When 3V3 is enabled, still unfinished today, and Beijing closing time is approaching
    (<= 3h before close: Sat/Sun 17:00~19:59, Mon~Fri 20:00~22:59), move Mode3v3Task to the front
    of automatic runs so non-closing dailies never push 3V3 past closing time.
    Respects explicit custom execution_order_enabled."""
    out = list(classes)
    settings = ((cfg.get("parrot", {}) or {}).get("settings", {}) or {}) if isinstance(cfg, dict) else {}
    if settings.get("execution_order_enabled", False):
        return out
    if mode_3v3_done or Mode3v3Task not in out:
        return out
    if not Mode3v3Task.should_prioritize_before_close(cfg, now=now):
        return out
    return [Mode3v3Task] + [c for c in out if c is not Mode3v3Task]


def arena_rank_reward_verified(results):
    """Rank reward completion is a specific fact, not any non-error Arena result."""
    return any(r.name==ArenaDailyTask.display_name and any(d in ("已领排行榜奖励","排行榜奖励今日已领(已核验)") for d in (r.details or [])) for r in results)



def scheduled_game_event_ids(cfg,now=None):
    """Explicit Beijing game windows, independent of the PC time zone."""
    tz=timezone(timedelta(hours=8))
    cn=datetime.now(tz) if now is None else (now.astimezone(tz) if now.tzinfo else now.replace(tzinfo=tz))
    clan=cfg.get("clan",{}) or {}
    arena=(cfg.get("duel",{}) or {}).get("arena",{}) or {}
    due=[]
    if clan.get("enabled",True) and clan.get("abyss_enabled",False) and cn.weekday()==4 and cn.hour==20:
        due.append("abyss_friday")
    if arena.get("enabled",True) and arena.get("claim_daily_rank_reward",True) and (cn.hour>=21 or cn.hour<5):
        due.append("arena_rank_reward")
    mode_3v3 = (cfg.get("duel",{}) or {}).get("mode_3v3",{}) or {}
    if mode_3v3.get("enabled",False) and Mode3v3Task.daily_open_window(cn):
        due.append("mode_3v3_open")
    w_duel = ((cfg.get("parrot",{}) or {}).get("duel",{}) or {}) if isinstance(cfg,dict) else {}
    if w_duel.get("wudao_dahui",False) and (w_duel.get("wudao_guess",True) or w_duel.get("wudao_claim_rewards",True)):
        w_win = WudaoDahuiTask.knockout_guess_window_id(cn)
        if w_win is not None:
            due.append(w_win)
        elif WudaoDahuiTask.calendar_phase(cn)=="knockout" and (cn.hour*60+cn.minute >= 22*60+15 or cn.hour < 5):
            # One last verified scan after all documented voting/claim windows.
            due.append("wudao_guess_final_verify")
    if (w_duel.get("wudao_dahui",False) and WudaoDahuiTask.calendar_phase(cn)=="points"
            and 20*60 <= cn.hour*60+cn.minute < 21*60+30):
        due.append("wudao_points_open")
    return due


def seconds_to_reset(now, effective_day, hour, minute):
    """A long camp can return *after* the next reset. Never sleep through it."""
    reset = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if now >= reset:
        reset += timedelta(days=1)
    if (reset - timedelta(days=1)).date().isoformat() != effective_day:
        return 0.
    return (reset - now).total_seconds()


def merge_top_event_tasks(classes, cfg):
    """One combined hub visit when both enabled tasks are in this run.
    Explicit standalone 猫太 tests and configurations with top events off remain available.
    """
    ids = {cls.task_id for cls in classes}
    daily = cfg.get("daily", {})
    if ({"maotai_daily_gift", "limited_event_claim"} <= ids
            and daily.get("maotai_daily_gift", False)
            and (daily.get("limited_event_claim", True) or daily.get("cum_recharge_daily", True))):
        return [cls for cls in classes if cls.task_id != "maotai_daily_gift"]
    return list(classes)


def get_task_registry() -> Dict[str, Type[BaseTask]]:
    reg = {cls.task_id: cls for cls in TASK_CLASSES}
    # Keep standalone CLI debug aliases for backward compatibility
    reg[ShenlongContractTask.task_id] = ShenlongContractTask
    reg[MysteryShopTask.task_id] = MysteryShopTask
    reg[BountyShopBooksTask.task_id] = BountyShopBooksTask
    return reg


class DailyRunner:
    """Runs one-shot daily routines, single task debugging, or 24/7 daemon scheduling."""

    def __init__(
        self,
        cfg: dict,
        base_dir: str | Path,
        stop_check: Optional[Callable[[], bool]] = None,
        pause_check: Optional[Callable[[], bool]] = None,
        on_task_update: Optional[Callable[[str, str, str], None]] = None,
        on_screenshot: Optional[Callable[[np.ndarray], None]] = None,
        on_history_saved: Optional[Callable[[dict], None]] = None,
        skip_check: Optional[Callable[[], bool]] = None,
        consume_skip: Optional[Callable[[], None]] = None,
        preskip_check: Optional[Callable[[str], bool]] = None,
    ):
        self.cfg = clamp_runtime_config(cfg)
        self.base_dir = Path(base_dir)
        self.templates_dir = self.base_dir / "assets" / "templates"
        self.log_dir = self.base_dir / self.cfg.get("logging", {}).get("log_dir", "logs")
        self.history = HistoryStore(self.log_dir)
        self.adb = AdbClient(self.cfg.get("emulator", {}), self.cfg.get("safety", {}))
        self.vision = VisionEngine(
            self.templates_dir,
            ocr_backend=str(self.cfg.get("safety", {}).get("ocr_backend", "auto")),
        )
        self.nav = GameNavigator(
            self.adb,
            self.vision,
            self.cfg,
            stop_check=stop_check,
            pause_check=pause_check,
            on_screenshot=on_screenshot,
            skip_check=skip_check,
        )
        self._consume_skip = consume_skip
        self._preskip_check = preskip_check
        # Keep screenshot/error logs inside project log_dir regardless of working directory
        self.nav.log_dir = self.log_dir
        # Allow long-running camping tasks (e.g. unlimited SS+ camp / infinite Bounty helper) to
        # periodically step out every daemon_poll_minutes, run lightweight timed maintenance, and resume!
        setattr(self.nav, "_timed_maintenance_fn", self.run_timed_maintenance_pass)
        self._on_task_update = on_task_update
        self._on_history_saved = on_history_saved
        # Tasks paused midway due to rice-ball shortage (e.g. arena_daily / rank_prestige_claim);
        # automatically resumed whenever rice balls recover during tail camping maintenance OR 24h daemon polling!
        self._pending_rice_ball_ids: List[str] = []
        self._pending_daily_retry_ids: List[str] = []
        # Sat/Sun 20:00 (China Time) highest-priority Clan War preemption tracker (persisted in checkpoint.json)
        self._clan_war_done_cn_date: str = self._load_clan_war_done_date()
        # Wudao knockout (Beijing 19:30 champion / 19:58-21:55 knockout rounds) highest-priority preemption tracker
        self._wudao_champion_done_cn_date: str = self._load_wudao_preempt_done_date("_wudao_champion_done")
        self._wudao_knockout_done_cn_date: str = self._load_wudao_preempt_done_date("_wudao_knockout_done")
        self._mode_3v3_retry_after: float = 0.0
        self.nav._preempt_check = self._check_clan_war_preempt
        setattr(self.nav, "_mode_3v3_due_check", self.is_mode_3v3_camp_interrupt_due)

    @staticmethod
    def is_clan_war_preempt_due(
        cfg: dict,
        done_cn_date: str = "",
        now_utc: Optional[datetime] = None,
    ) -> Optional[str]:
        """Return a non-empty preemption reason when Sat/Sun 20:00~21:45 (Beijing Time) Clan War is open,
        enabled in config (clan.enabled & clan.clan_war), and has NOT yet completed today!"""
        c_cfg = (cfg.get("clan", {}) or {}) if isinstance(cfg, dict) else {}
        if not (bool(c_cfg.get("enabled", True)) and bool(c_cfg.get("clan_war", True))):
            return None
        cn_tz = timezone(timedelta(hours=8))
        dt = datetime.now(timezone.utc) if now_utc is None else (
            now_utc.replace(tzinfo=timezone.utc) if now_utc.tzinfo is None else now_utc
        )
        cn = dt.astimezone(cn_tz)
        if cn.weekday() not in (5, 6):  # Saturday=5, Sunday=6
            return None
        start = cn.replace(hour=20, minute=0, second=0, microsecond=0)
        end = cn.replace(hour=21, minute=45, second=0, microsecond=0)
        if not (start <= cn < end):
            return None
        today_str = cn.strftime("%Y-%m-%d")
        if done_cn_date == today_str:
            return None
        day_name = "周六" if cn.weekday() == 5 else "周日"
        return f"{day_name} 20:00(北京时间)家族战已开启，停下当前任务优先前往家族战"

    @staticmethod
    def is_wudao_knockout_preempt_due(
        cfg: dict,
        champion_done_date: str = "",
        knockout_done_date: str = "",
        now_utc: Optional[datetime] = None,
    ) -> Optional[tuple]:
        """Return (phase, reason) when Beijing 19:30~19:55 (champion guess) or 19:58~21:55 (knockout camp)
        is open, Wudao Dahui + guess/claim is enabled, and today's phase has not yet completed!"""
        w_duel = ((cfg.get("parrot", {}) or {}).get("duel", {}) or {}) if isinstance(cfg, dict) else {}
        if not (bool(w_duel.get("wudao_dahui", False)) and (bool(w_duel.get("wudao_guess", True)) or bool(w_duel.get("wudao_claim_rewards", True)))):
            return None
        cn_tz = timezone(timedelta(hours=8))
        dt = datetime.now(timezone.utc) if now_utc is None else (
            now_utc.replace(tzinfo=timezone.utc) if now_utc.tzinfo is None else now_utc
        )
        cn = dt.astimezone(cn_tz)
        today_str = cn.strftime("%Y-%m-%d")
        if WudaoDahuiTask.calendar_phase(cn) in ("points", "off"):
            return None
        mins = cn.hour * 60 + cn.minute
        if 19 * 60 + 30 <= mins < 19 * 60 + 55 and champion_done_date != today_str:
            return ("champion", "北京时间19:30武道大会冠军竞猜已开启，停下当前任务优先前往竞猜")
        if 19 * 60 + 58 <= mins < 21 * 60 + 55 and knockout_done_date != today_str:
            return ("knockout", "北京时间20:00武道大会淘汰赛时段已开启，停下当前任务优先前往武道大会蹲守竞猜与领奖")
        return None

    def _checkpoint_store(self):
        from nmd3.core.resilience import CheckpointStore
        raw = ((self.cfg.get("safety", {}) or {}).get("checkpoint_path") or "").strip() if isinstance(self.cfg, dict) else ""
        if raw and raw != "logs/checkpoint.json":
            p = Path(raw)
            if not p.is_absolute():
                p = self.base_dir / p
            return CheckpointStore(p)
        return CheckpointStore(self.log_dir / "checkpoint.json")

    def _load_clan_war_done_date(self) -> str:
        try:
            cn_today = datetime.now(timezone(timedelta(hours=8))).date()
            rec = self._checkpoint_store().get_record("_clan_war_done", day=cn_today)
            if rec is not None and clan_war_verified_complete(rec.get("summary","")):
                done_s = cn_today.isoformat()
                if getattr(self, "nav", None) is not None:
                    setattr(self.nav, "_clan_war_done_date", done_s)
                return done_s
        except Exception:
            pass
        return ""

    def _mark_clan_war_done_today(self, summary: str = "") -> None:
        if not clan_war_verified_complete(summary):
            self._clan_war_retry_after=time.monotonic()+120.0
            return
        cn_today = datetime.now(timezone(timedelta(hours=8))).date()
        self._clan_war_done_cn_date = cn_today.isoformat()
        if getattr(self, "nav", None) is not None:
            setattr(self.nav, "_clan_war_done_date", self._clan_war_done_cn_date)
        if bool((self.cfg.get("safety", {}) or {}).get("_disable_checkpoint_write", False)):
            return
        try:
            self._checkpoint_store().mark_completed(
                "_clan_war_done", summary=summary, day=cn_today
            )
        except Exception:
            pass

    def _load_wudao_preempt_done_date(self, key: str) -> str:
        try:
            cn_today = datetime.now(timezone(timedelta(hours=8))).date()
            rec = self._checkpoint_store().get_record(key, day=cn_today)
            if rec is not None:
                return cn_today.isoformat()
        except Exception:
            pass
        return ""

    def _mark_wudao_preempt_done_today(self, phase: str, ok: bool, summary: str = "") -> None:
        if not ok:
            self._wudao_preempt_retry_after = time.monotonic() + 120.0
            return
        cn_today = datetime.now(timezone(timedelta(hours=8))).date()
        done_s = cn_today.isoformat()
        key = "_wudao_champion_done" if phase == "champion" else "_wudao_knockout_done"
        if phase == "champion":
            self._wudao_champion_done_cn_date = done_s
        else:
            self._wudao_knockout_done_cn_date = done_s
            self._wudao_champion_done_cn_date = done_s
        if bool((self.cfg.get("safety", {}) or {}).get("_disable_checkpoint_write", False)):
            return
        try:
            self._checkpoint_store().mark_completed(key, summary=summary, day=cn_today)
        except Exception:
            pass

    def _check_clan_war_preempt(self):
        if time.monotonic() >= getattr(self, "_clan_war_retry_after", 0.0):
            cw_reason = self.is_clan_war_preempt_due(self.cfg, self._clan_war_done_cn_date)
            if cw_reason:
                return cw_reason
        if (not self._is_task_preskipped(WudaoDahuiTask.task_id)
                and time.monotonic() >= getattr(self, "_wudao_preempt_retry_after", 0.0)):
            w_due = self.is_wudao_knockout_preempt_due(
                self.cfg,
                getattr(self, "_wudao_champion_done_cn_date", ""),
                getattr(self, "_wudao_knockout_done_cn_date", ""),
            )
            if w_due:
                return WudaoKnockoutPreemptError(w_due[1], phase=w_due[0])
        return None

    def _clear_skip_signal(self) -> None:
        fn = getattr(self, "_consume_skip", None)
        if callable(fn):
            try:
                fn()
            except Exception:
                pass

    def _is_task_preskipped(self, task_id: str) -> bool:
        fn = getattr(self, "_preskip_check", None)
        if not callable(fn):
            return False
        try:
            return bool(fn(task_id))
        except Exception:
            return False

    def _recover_after_manual_skip(self, label: str) -> bool:
        """Consume the manual-skip flag, safely return the emulator to Home while inhibiting
        skip/preempt (full Stop still works immediately), and reset hub handoff state."""
        self._clear_skip_signal()
        prev_skip_inh = bool(getattr(self.nav, "_skip_inhibited", False))
        prev_preempt_inh = bool(getattr(self.nav, "_preempt_inhibited", False))
        setattr(self.nav, "_skip_inhibited", True)
        setattr(self.nav, "_preempt_inhibited", True)
        home_ok = False
        try:
            logger.warning("[手动跳过] 已中止模块「%s」，正在安全退回主界面并继续后续模块...", label)
            self.nav.clear_expected_pages()
            if hasattr(self.nav, "clear_task_deadline"):
                self.nav.clear_task_deadline()
            home_ok = bool(self.nav.return_home(max_steps=10))
        except (StopRequested, KickedOfflineError):
            raise
        except Exception as exc:
            logger.warning("[手动跳过] 退回主界面异常(%s)，将交由后续门禁处理。", exc)
        finally:
            setattr(self.nav, "_skip_inhibited", prev_skip_inh)
            setattr(self.nav, "_preempt_inhibited", prev_preempt_inh)
            setattr(self.nav, "_last_task_ended_home", home_ok)
            setattr(self.nav, "_hub_handoff_key", "")
        return home_ok

    def _execute_preempted_wudao_knockout(self, reason: str, phase: str = "knockout") -> TaskResult:
        """Clan-War-style highest-priority Wudao knockout preemption: stop current daily,
        enter 武道大会 and camp all knockout rounds (crowd-follow voting + glowing gift-box claims)
        until finals finish (or exit in ~6s on non-knockout days), then resume remaining dailies!"""
        logger.warning("========== [武道大会最高优先抢占] %s ==========", reason)
        prev_inh = bool(getattr(self.nav, "_preempt_inhibited", False))
        prev_in_cw = bool(getattr(self.nav, "_in_clan_war", False))
        setattr(self.nav, "_preempt_inhibited", True)
        setattr(self.nav, "_in_clan_war", True)
        try:
            self.nav.clear_expected_pages()
            if hasattr(self.nav, "clear_task_deadline"):
                self.nav.clear_task_deadline()
            already_wudao = False
            if getattr(self.nav, "adb", None) is not None:
                try:
                    cur_w = self.nav.adb.screencap()
                    inv_fn = getattr(self.nav, "handle_invite_overlay", None)
                    if callable(inv_fn):
                        for _ in range(3):
                            handled_i, cur_w = inv_fn(cur_w, force_reject=True, check_ocr_fallback=True)
                            if not handled_i:
                                break
                    already_wudao = self.nav.detect_page(cur_w) in ("wudao", "wudao_bracket", "wudao_knockout")
                except Exception:
                    already_wudao = False
            self.nav._last_task_ended_home = False
            self.nav._hub_handoff_key = ""
            if not already_wudao and not self.nav.return_home(max_steps=14):
                summary = "武道大会抢占前未能回到主页，稍后重试"
                self._mark_wudao_preempt_done_today(phase, False, summary)
                self._notify(WudaoDahuiTask.task_id, "partial", summary)
                return TaskResult(WudaoDahuiTask.display_name, "partial", summary)
            msg = "武道大会冠军竞猜最高优先执行中..." if phase == "champion" else "武道大会淘汰赛最高优先蹲守竞猜与领奖中..."
            self._notify(WudaoDahuiTask.task_id, "running", msg)
            try:
                res = WudaoDahuiTask(self.nav, self.cfg).run_knockout_camp(phase=phase)
            except SkipTaskRequested:
                self._recover_after_manual_skip(WudaoDahuiTask.display_name)
                self._wudao_preempt_retry_after = time.monotonic() + 300.0
                res = TaskResult(WudaoDahuiTask.display_name, "skipped", "用户手动跳过武道大会抢占蹲守，恢复原任务队列", write_checkpoint=False)
                self._notify(WudaoDahuiTask.task_id, res.status, res.summary)
                return res
            self._mark_wudao_preempt_done_today(phase, res.status == "ok", res.summary)
            self._notify(WudaoDahuiTask.task_id, res.status, res.summary)
            # Successful camp paths verify Home themselves. Partial results can
            # leave us on a disconnected match, bracket or event overlay.
            self.nav._last_task_ended_home = res.status == "ok" or bool(self.nav.return_home(max_steps=8))
            logger.info("========== [武道大会最高优先抢占] 完成 [%s]：%s（恢复原任务队列） ==========", res.status, res.summary)
            return res
        finally:
            setattr(self.nav, "_in_clan_war", prev_in_cw)
            setattr(self.nav, "_preempt_inhibited", prev_inh)

    def _execute_preempted_clan_war(self, reason: str) -> TaskResult:
        """Stop whatever is running, cleanly settle/return Home, run Clan War (team battle + chests),
        and mark today's Clan War done so interrupted daily tasks can safely resume afterwards."""
        logger.warning("========== [家族战最高优先抢占] %s ==========", reason)
        prev_inh = bool(getattr(self.nav, "_preempt_inhibited", False))
        prev_in_cw = bool(getattr(self.nav, "_in_clan_war", False))
        setattr(self.nav, "_preempt_inhibited", True)
        setattr(self.nav, "_in_clan_war", True)
        try:
            self.nav.clear_expected_pages()
            if hasattr(self.nav, "clear_task_deadline"):
                self.nav.clear_task_deadline()
            # If already inside Clan War (even behind a team invite popup), reject invite & jump straight in!
            already_in_cw = False
            if getattr(self.nav, "adb", None) is not None:
                try:
                    cur_cw = self.nav.adb.screencap()
                    inv_fn = getattr(self.nav, "handle_invite_overlay", None)
                    if callable(inv_fn):
                        for _ in range(3):
                            handled_i, cur_cw = inv_fn(cur_cw, force_reject=True, check_ocr_fallback=True)
                            if not handled_i:
                                break
                    already_in_cw = self.nav.detect_page(cur_cw) == "clan_war"
                except Exception:
                    already_in_cw = False
            if not already_in_cw:
                self.nav.return_home(max_steps=14)
            self._notify(ClanDailyTask.task_id, "running", "周六/日20:00家族战最高优先参战领箱中...")
            try:
                cw_res = ClanDailyTask(self.nav, self.cfg).run_clan_war_only()
            except SkipTaskRequested:
                self._recover_after_manual_skip(ClanDailyTask.display_name)
                self._clan_war_retry_after = time.monotonic() + 300.0
                cw_res = TaskResult(ClanDailyTask.display_name, "skipped", "用户手动跳过家族战抢占，恢复原任务队列", write_checkpoint=False)
                self._notify(ClanDailyTask.task_id, cw_res.status, cw_res.summary)
                return cw_res
            self._mark_clan_war_done_today(cw_res.summary)
            self._notify(ClanDailyTask.task_id, cw_res.status, cw_res.summary)
            setattr(self.nav, "_last_task_ended_home", True)
            setattr(self.nav, "_hub_handoff_key", "")
            logger.info("========== [家族战最高优先抢占] 完成 [%s]：%s（恢复原任务队列） ==========", cw_res.status, cw_res.summary)
            return cw_res
        finally:
            setattr(self.nav, "_in_clan_war", prev_in_cw)
            setattr(self.nav, "_preempt_inhibited", prev_inh)

    # Lightweight timed tasks interleaved periodically during long-running SS+ / helper / region camping
    TIMED_MAINTENANCE_IDS: tuple = (
        "beast_patrol",
        "friend_rice_ball",
        "redeem_codes",
        "mail_claim",
        "red_dot_sweep",
        "battlepass_claim",
        "ninja_cabin_training",
        "rank_prestige_claim",
        "village_trial",
    )

    @staticmethod
    def _safe_is_enabled(task: BaseTask) -> bool:
        """is_enabled() must never abort the whole run: a module whose enable
        check throws (bad config shape etc.) is skipped, not fatal.
        Stop/kicked signals still propagate."""
        try:
            return bool(task.is_enabled())
        except (StopRequested, KickedOfflineError, ClanWarPreemptError):
            raise
        except Exception as exc:
            logger.warning("[容错] 模块 %s is_enabled 异常，按未启用跳过: %s",
                           getattr(task, "display_name", task), exc)
            return False

    def _remember_scheduled_event_result(self,task_id,result):
        due=scheduled_game_event_ids(self.cfg)
        event=None
        if task_id=="arena_daily" and "arena_rank_reward" in due and arena_rank_reward_verified([result]):
            event="arena_rank_reward"
        elif task_id=="clan_daily" and "abyss_friday" in due:
            import re
            if re.search(r"深渊挑战完成\s+[1-9]\d*\s*场（已结算）",result.summary or ""):event="abyss_friday"
        elif task_id == "mode_3v3" and "mode_3v3_open" in due:
            if result.status == "ok" and result.write_checkpoint and Mode3v3Task.verified_daily_summary(result.summary, self.cfg):
                event = "mode_3v3_open"
        if event is None or (self.cfg.get("safety",{}) or {}).get("_disable_checkpoint_write",False):return
        self._checkpoint_store().mark_completed("_scheduled_"+event,summary=result.summary,day=NinjaCabinTrainingTask(self.nav,self.cfg)._game_day())

    def _is_mode_3v3_done_today(self, now=None) -> bool:
        try:
            store = self._checkpoint_store()
            game_day = NinjaCabinTrainingTask(self.nav, self.cfg)._game_day(now)
            rec = store.get_record(Mode3v3Task.task_id, day=game_day)
            ev = store.get_record("_scheduled_mode_3v3_open", day=game_day)
            return any(
                r and Mode3v3Task.verified_daily_summary(r.get("summary", ""), self.cfg)
                for r in (rec, ev)
            )
        except Exception:
            return False

    def is_mode_3v3_camp_interrupt_due(self, now=None) -> bool:
        """True during long camping (Bounty/SS+/Region) when 3V3 is enabled, open with safe margin,
        not yet verified completed today, and past retry cooldown — ensures 3V3 starts right at 11:00
        and finishes well before evening closing (20:00 Sat/Sun, 23:00 Mon~Fri)."""
        m3 = ((self.cfg.get("duel", {}) or {}).get("mode_3v3", {}) or {}) if isinstance(self.cfg, dict) else {}
        if not bool(m3.get("enabled", False)):
            return False
        if time.monotonic() < getattr(self, "_mode_3v3_retry_after", 0.0):
            return False
        claim_only = bool(m3.get("claim_rewards_only", False)) or not bool(m3.get("auto_match_enabled", False))
        window_ok = Mode3v3Task.daily_open_window(now) if claim_only else Mode3v3Task.can_start_new_match(now)
        if not window_ok:
            return False
        return not self._is_mode_3v3_done_today(now)

    def _run_due_scheduled_game_events(self,now=None,only_prefix: str=""):
        """Service narrow competition events only at a safe Home boundary."""
        due=scheduled_game_event_ids(self.cfg,now)
        if only_prefix:
            due=[e for e in due if e.startswith(only_prefix)]
        if not due:return 0
        store=self._checkpoint_store()
        game_day=NinjaCabinTrainingTask(self.nav,self.cfg)._game_day(now)
        ran=0
        # The short voting window must not queue behind a whole 3V3 session.
        for event in sorted(due, key=lambda e: not e.startswith("wudao_guess_")):
            key="_scheduled_"+event
            if event.startswith("wudao_"):
                if self._is_task_preskipped(WudaoDahuiTask.task_id):
                    continue
                done = store.get_record(WudaoDahuiTask.task_id,day=game_day)
                if done and WudaoDahuiTask(self.nav,self.cfg)._checkpoint_can_skip(done):
                    continue
            event_record = store.get_record(key,day=game_day)
            if event == "wudao_guess_final_verify":
                camp = store.get_record("_wudao_knockout_done",day=game_day)
                if not camp or "淘汰赛蹲守完成" not in camp.get("summary", ""):
                    continue  # No proof of final camp; don't repeatedly reopen a settled overview.
            if event == "mode_3v3_open":
                # Normal module execution and the scheduled hook share the same
                # verified game-day evidence; changing claim-only to auto-match
                # invalidates a claim-only record rather than skipping matches.
                record = store.get_record(Mode3v3Task.task_id,day=game_day)
                if any(r and Mode3v3Task.verified_daily_summary(r.get("summary",""),self.cfg) for r in (record,event_record)):
                    continue
            elif event == "wudao_points_open":
                rec = store.get_record(WudaoDahuiTask.task_id, day=game_day)
                if rec and WudaoDahuiTask(self.nav,self.cfg)._checkpoint_can_skip(rec):
                    continue
            elif event_record:
                continue
            retry_after = getattr(self, "_scheduled_retry_after", {})
            if now is None and event != "mode_3v3_open" and time.monotonic() < retry_after.get((str(game_day), event), 0):
                continue
            self.nav.check_control()
            verified = False
            try:
                if not self.nav.return_home(max_steps=8):
                    logger.warning("[定时赛事] 未核验回主页，保留%s待下轮", event)
                    continue
                if now is None and event not in scheduled_game_event_ids(self.cfg):
                    logger.info("[定时赛事] 返回主页时 %s 窗口已结束，跳过", event)
                    continue
                if event=="arena_rank_reward":
                    task=ArenaDailyTask(self.nav,self.cfg)
                    self._notify(task.task_id,"running","北京时间21点排行领奖...")
                    result=task.run_rank_reward_only()
                    verified=arena_rank_reward_verified([result])
                elif event == "mode_3v3_open":
                    task=Mode3v3Task(self.nav,self.cfg)
                    self._notify(task.task_id,"running","北京时间11点开放，按已配置3V3功能补做...")
                    # Non-forced, current configuration only; run() verifies live
                    # reward/task progress before starting any ordinary match.
                    result=task.execute(force=False)
                    verified=(result.status=="ok" and result.write_checkpoint and Mode3v3Task.verified_daily_summary(result.summary,self.cfg))
                elif event == "wudao_points_open":
                    task=WudaoDahuiTask(self.nav,self.cfg)
                    self._notify(task.task_id,"running","武道积分赛已开放，核验今日奖励...")
                    result=task.execute(force=False)
                    verified=(result.status == "ok" or "今日已完成(checkpoint" in result.summary)
                elif event.startswith("wudao_guess_"):
                    task=WudaoDahuiTask(self.nav,self.cfg)
                    task.knockout_only = True
                    self._notify(task.task_id,"running",f"武道大会竞猜窗口({event})自动跟风投票/领奖...")
                    result=task.execute(force=True)
                    verified=(result.status == "ok" if event == "wudao_guess_final_verify" else result.status in ("ok","skipped"))
                else:
                    task=ClanDailyTask(self.nav,self.cfg)
                    self._notify(task.task_id,"running","周五北京时间20点深渊...")
                    result=task.run_abyss_only()
                    # Actual natural settlement is participation evidence even
                    # if a separate card/extra reward still needs inspection.
                    import re
                    verified=bool(re.search(r"深渊挑战完成\s+[1-9]\d*\s*场（已结算）",result.summary or ""))
                ran+=1
                if event == "arena_rank_reward" and verified:
                    full = store.get_record(ArenaDailyTask.task_id, day=game_day)
                    if full and task._checkpoint_can_skip(dict(full, summary=full.get("summary", "")+"；"+result.summary)):
                        merged = full.get("summary", "").replace("未到北京时间21:00排行榜领奖时间，等待晚间调度", "")
                        merged = merged.replace("等待北京时间21:00排行榜奖励", "").strip("；") + "；" + result.summary
                        self._notify(task.task_id, "ok", merged)
                        self._merge_interleaved_result(task.task_id, replace(result, summary=merged))
                    else:
                        self._notify(task.task_id, "partial", result.summary + "；其余竞技场日常尚未核验")
                else:
                    self._notify(task.task_id,result.status,result.summary)
                if event == "mode_3v3_open" and verified:
                    self._merge_interleaved_result(task.task_id, result)
                    self._remember_safe_daily_retry(Mode3v3Task, result)
                if (event == "wudao_points_open" and result.status == "ok"
                        and result.write_checkpoint and task._checkpoint_can_skip({"summary": result.summary})):
                    self._merge_interleaved_result(task.task_id, result)
                    self._remember_safe_daily_retry(WudaoDahuiTask, result)
                if verified and not (self.cfg.get("safety",{}) or {}).get("_disable_checkpoint_write",False):
                    store.mark_completed(key,summary=result.summary,day=game_day)
                logger.info("[定时赛事] %s %s: %s",event,result.status,result.summary)
            except SkipTaskRequested:
                self._recover_after_manual_skip(event)
                logger.info("[定时赛事] 用户手动跳过 %s，继续后续任务。", event)
            except (StopRequested,KickedOfflineError,ClanWarPreemptError):raise
            except Exception as exc:
                logger.warning("[定时赛事] %s 未核验: %s，留待下次安全巡检",event,exc)
                self.nav.return_home(max_steps=8)
            finally:
                if not verified and now is None and event != "mode_3v3_open":
                    retry_after[(str(game_day), event)] = time.monotonic() + 120
                    self._scheduled_retry_after = retry_after
                # A failed Home check or exception must not immediately
                # interrupt the same long-running bounty/region camp again.
                if event == "mode_3v3_open":
                    self._mode_3v3_retry_after = 0.0 if verified else time.monotonic() + 300.0
        return ran

    def _read_retry_rice(self):
        frame=self.nav.capture(handle_interrupts=False,check_drift=False)
        return self.vision.read_rice_balls(frame) if self.nav.is_home(frame) else None

    def _due_timer_task_ids(self,home_img,exclude=()):
        """Periodic due check: verified running timer -> no navigation; expired or new badge -> revisit."""
        if not self.nav.is_home(home_img):return []
        due=[]
        rice=self.vision.read_rice_balls(home_img)
        for cls in (NinjaCabinTrainingTask,BeastPatrolTask,MimicTrainingTask):
            if cls.task_id in exclude:continue
            task=cls(self.nav,self.cfg)
            if not self._safe_is_enabled(task):continue
            if cls is MimicTrainingTask and getattr(self, "_mimic_timer_blocked", False):
                continue
            if cls.task_id in getattr(self,"_pending_rice_ball_ids",[]) and cls.task_id=="ninja_cabin_training":
                if rice is None or rice<rice_retry_minimum(cls.task_id,self.cfg):continue
            try:
                rec=task._checkpoint_store().get_record(cls.task_id,day=task._game_day())
                if cls is MimicTrainingTask and (not rec or "特训点已清零" not in rec.get("summary", "")):
                    continue
                if rec and task._checkpoint_can_skip(rec):continue
            except Exception as exc:
                if cls is MimicTrainingTask:
                    logger.warning("[定时周期] 无法核验拟态特训倒计时(%s)，本次跳过", exc)
                    continue
                logger.warning("[定时周期] %s 倒计时证据读取失败(%s)，重新核验",cls.task_id,exc)
            due.append(cls.task_id)
        return due

    def _merge_interleaved_result(self, task_id, result):
        """Keep run history and daemon retries consistent with the latest full task."""
        slot = getattr(self, "_active_result_slots", {}).get(task_id)
        if slot is None or result.status == "skipped":
            return
        results, index = slot
        previous = results[index]
        results[index] = replace(
            result, duration_sec=round(previous.duration_sec + result.duration_sec, 1),
            summary="[定时复核] " + result.summary,
        )

    def run_timed_maintenance_pass(self, reason: str = "蹲守期间定时巡检") -> int:
        """Run one lightweight pass of currently-enabled timed tasks (patrol/cabin/friends/mail/pouches/pass/rank/trial)
        without resetting the outer camping loop, then return cleanly to Home."""
        reg = get_task_registry()
        ran = 0
        logger.info("---------- [定时穿插] %s：暂停蹲守，快速巡检已勾选定时任务 ----------", reason)
        self.nav.clear_expected_pages()
        if self.nav.return_home(max_steps=8) is False:
            logger.warning("[定时穿插] 未能核验主界面，暂缓巡检。")
            return 0
        ran+=self._run_due_scheduled_game_events()
        # An indefinite tail camper may never return to run_daemon: service
        # safe partially-completed tasks during its regular maintenance too.
        pending = list(getattr(self,"_pending_daily_retry_ids",[]))
        maintenance_ids = list(dict.fromkeys([*self.TIMED_MAINTENANCE_IDS,*pending]))
        attempted=set()
        for tid in maintenance_ids:
            self.nav.check_control()
            if tid in getattr(self,"_pending_rice_ball_ids",[]) and tid in ("ninja_cabin_training","village_trial"):
                if tid not in ready_rice_retry_ids([tid],self._read_retry_rice(),self.cfg):continue
            cls = reg.get(tid)
            if cls is None:
                continue
            task = cls(self.nav, self.cfg)
            if not self._safe_is_enabled(task):
                continue
            self._notify(cls.task_id, "running", "定时穿插巡检...")
            try:
                res = task.execute(force=False)
                attempted.add(tid)
                ran += 1
                self._notify(cls.task_id, res.status, res.summary)
                self._remember_safe_daily_retry(cls,res)
                self._merge_interleaved_result(tid, res)
            except SkipTaskRequested:
                self._recover_after_manual_skip(task.display_name)
                attempted.add(tid)
                self._notify(cls.task_id, "skipped", "用户手动跳过定时穿插模块")
            except (StopRequested, KickedOfflineError, ClanWarPreemptError):
                raise
            except Exception as exc:
                logger.warning("[定时穿插] 模块 %s 异常已跳过，不影响继续蹲守: %s", tid, exc)
                self.nav.return_home(max_steps=8)
        self.nav.return_home(max_steps=6)
        # If any Arena / Rank task paused earlier due to rice-ball shortage, check whether rice balls
        # recovered (from friend gifts / mail / natural regen) and resume them right away until done!
        pending_rb = list(getattr(self, "_pending_rice_ball_ids", None) or [])
        if pending_rb:
            chk_img = self.nav.capture(handle_interrupts=False, check_drift=False)
            cur_rb = self.vision.read_rice_balls(chk_img) if self.nav.is_home(chk_img) else None
            eligible=ready_rice_retry_ids(pending_rb,cur_rb,self.cfg)
            if eligible:
                logger.info(
                    "[饭团续跑] 蹲守穿插期间检测到饭团已恢复 (当前=%d)，自动续跑未完任务: %s",
                    cur_rb,
                    pending_rb,
                )
                still_pending: List[str] = [t for t in pending_rb if t not in eligible or t in attempted]
                for p_tid in eligible:
                    if p_tid in attempted:continue
                    self.nav.check_control()
                    if p_tid not in ready_rice_retry_ids([p_tid],self._read_retry_rice(),self.cfg):
                        still_pending.append(p_tid);continue
                    p_cls = reg.get(p_tid)
                    if p_cls is None:
                        continue
                    p_task = p_cls(self.nav, self.cfg)
                    if not self._safe_is_enabled(p_task):
                        continue
                    self._notify(p_cls.task_id, "running", "饭团恢复，自动续跑中...")
                    try:
                        p_res = p_task.execute(force=False)
                        ran += 1
                        self._notify(p_cls.task_id, p_res.status, f"[饭团恢复续跑] {p_res.summary}")
                        self._remember_safe_daily_retry(p_cls,p_res)
                        self._merge_interleaved_result(p_tid, p_res)
                        if p_res.needs_rice_ball_retry or p_res.status=="error":
                            still_pending.append(p_tid)
                    except SkipTaskRequested:
                        self._recover_after_manual_skip(p_task.display_name)
                        self._notify(p_cls.task_id, "skipped", "用户手动跳过饭团续跑")
                    except (StopRequested, KickedOfflineError, ClanWarPreemptError):
                        raise
                    except Exception as exc:
                        logger.warning("[饭团续跑] 续跑模块 %s 异常已跳过: %s", p_tid, exc)
                        still_pending.append(p_tid)
                        self.nav.return_home(max_steps=8)
                self._pending_rice_ball_ids = still_pending
                self.nav.return_home(max_steps=6)
        logger.info("---------- [定时穿插] 定时巡检完成(执行 %d 项)，立即回到原界面继续蹲守！ ----------", ran)
        return ran

    def _notify(self, task_id: str, status: str, summary: str) -> None:
        if status == "skipped" and "今日已完成(checkpoint" in (summary or ""):
            try:
                task = get_task_registry()[task_id](self.nav,self.cfg)
                rec = task._checkpoint_store().get_record(task_id, day=task._game_day())
                previous = rec.get("summary", "") if rec else ""
                if task_id == "arena_daily":
                    rank = task._checkpoint_store().get_record("_scheduled_arena_rank_reward", day=task._game_day())
                    if rank:
                        for notice in ("未到北京时间21:00排行榜领奖时间，等待晚间调度", "等待北京时间21:00排行榜奖励"):
                            previous = previous.replace(notice, "排行榜奖励今日已领(已核验)")
                if previous:
                    summary += "；" + previous
            except Exception:
                pass
        if getattr(self, "_on_task_update", None):
            try:
                self._on_task_update(task_id, status, summary)
            except Exception:
                pass

    def prepare(self) -> None:
        prev_inh = bool(getattr(self.nav, "_preempt_inhibited", False))
        prev_skip_inh = bool(getattr(self.nav, "_skip_inhibited", False))
        setattr(self.nav, "_preempt_inhibited", True)
        setattr(self.nav, "_skip_inhibited", True)
        try:
            serial = self.adb.connect()
            logger.info("已连接到雷电模拟器: %s", serial)
            auto_launch = bool(self.cfg.get("emulator", {}).get("auto_launch_game", True))
            if auto_launch and hasattr(self.nav, "boot_game_to_home"):
                if not self.nav.boot_game_to_home(max_wait_sec=150.0, launch_if_needed=True):
                    logger.warning("[启动准备] 未确认进入主界面，执行 return_home 兜底...")
                    self.nav.return_home(max_steps=8)
                return
            if auto_launch:
                if not self.adb.is_game_foreground():
                    self.adb.launch_game()
                    self.nav.sleep(4.0)
                else:
                    self.nav._last_fg_check_ts = time.time()
            self.nav.return_home(max_steps=8)
        finally:
            setattr(self.nav, "_skip_inhibited", prev_skip_inh)
            setattr(self.nav, "_preempt_inhibited", prev_inh)

    def _safe_read_resources(self) -> Dict[str, str]:
        try:
            if (
                self.nav._last_img is not None
                and (time.time() - self.nav._last_capture_ts) < 1.2
                and self.nav.is_home(self.nav._last_img)
            ):
                return self.vision.read_home_resources(self.nav._last_img)
            img = self.nav.capture(handle_interrupts=False, check_drift=False)
            if self.nav.is_home(img):
                return self.vision.read_home_resources(img)
        except Exception:
            pass
        return {}

    def _recheck_daily_rewards(self):
        """主界面跨日刷新可能晚于首轮任务。长时间挂机前只核对有冲突的免费项。"""
        arena = self.cfg.get("duel", {}).get("arena", {})
        for cls, roi in (
            (FriendRiceBallTask, (69, 329, 97, 355)),
            (ShopAllInOneTask, (158, 329, 184, 356)),
            (ArenaDailyTask, (1225, 541, 1260, 578)),
            (BattlePassTask, (70, 164, 98, 192)),
        ):
            slot = self._active_result_slots.get(cls.task_id)
            if not slot:
                continue
            results, index = slot
            prev = results[index]
            checkpoint = prev.status == "skipped" and "checkpoint" in prev.summary
            if prev.status == "skipped" and not checkpoint:
                continue
            task = cls(self.nav, self.cfg)
            if not self._safe_is_enabled(task) or self._is_task_preskipped(cls.task_id):
                continue
            quiz = rank = False
            if cls is ShopAllInOneTask:
                task = ShenlongContractTask(self.nav, self.cfg)
                if not task.is_enabled() or "已领取神龙契约每日奖励(已核验)" in prev.summary:
                    continue
            elif cls is ArenaDailyTask:
                rank_rec = None
                arena_rec = None
                try:
                    cp_store = task._checkpoint_store()
                    cp_day = task._game_day()
                    rank_rec = cp_store.get_record("_scheduled_arena_rank_reward", day=cp_day)
                    if checkpoint:
                        arena_rec = cp_store.get_record(cls.task_id, day=cp_day)
                except Exception:
                    pass
                arena_cp_sum = (arena_rec or {}).get("summary", "")
                rank_already_claimed = bool(
                    rank_rec
                    and any(k in rank_rec.get("summary", "") for k in ("已领排行榜奖励", "排行榜奖励今日已领(已核验)"))
                ) or any(k in arena_cp_sum for k in ("已领排行榜奖励", "排行榜奖励今日已领(已核验)"))
                quiz_already_done_cp = bool(checkpoint and "今日问答已核验全部答完" in arena_cp_sum)
                # If checkpoint already verified BOTH today's quiz AND today's rank reward (e.g. before
                # midnight weekly settlement turned Arena into new-week pre-group with a red dot), skip!
                if checkpoint and rank_already_claimed and quiz_already_done_cp:
                    continue
                quiz = arena.get("boss_lady_quiz", True) and (
                    (checkpoint and not quiz_already_done_cp)
                    or "今日问答已核验全部答完" in prev.summary
                    or "问答未核验" in prev.summary
                )
                rank = arena.get("claim_daily_rank_reward", True) and (not rank_already_claimed) and (
                    checkpoint or "未到北京时间21:00" in prev.summary or "排行榜奖励尚未核验" in prev.summary
                    or (quiz and "等待北京时间21:00" in prev.summary)
                )
                if not (quiz or rank):
                    continue
            elif cls is FriendRiceBallTask:
                eff_sum = prev.summary
                if checkpoint:
                    try:
                        cp_rec = task._checkpoint_store().get_record(cls.task_id, day=task._game_day())
                        if cp_rec and cp_rec.get("summary"):
                            eff_sum = cp_rec["summary"]
                    except Exception:
                        pass
                # Skip re-check when 15/15 received + daily send cap are ALREADY verified today
                # (the Home Friends red dot stays permanently lit once >15 friends send rice balls!).
                if (
                    "→ 15/15" in eff_sum
                    or "→15/15" in eff_sum
                    or (
                        "15/15" in eff_sum
                        and ("已达每日赠送上限" in eff_sum or "列表补送: 15人" in eff_sum or "列表补送:15人" in eff_sum)
                    )
                ):
                    continue
            try:
                home = self.nav.capture(handle_interrupts=False, check_drift=False)
                if not self.nav.is_home(home):
                    return
                if not self.vision.has_red_dot(home, roi, min_pixels=40):
                    continue
                if cls is ShopAllInOneTask and not self.vision.has_text(home, ["神龙契约"], roi=(82, 373, 206, 421)):
                    continue
                logger.info("[日常复核] %s 仍有红点，仅复查免费项目", task.display_name)
                self._notify(cls.task_id, "running", "复核免费奖励")
                started = time.monotonic()
                if cls is ShopAllInOneTask:
                    fresh = task.claim_home_offer(home)
                elif cls is ArenaDailyTask:
                    fresh = task.recheck_daily_rewards(quiz=quiz, rank=rank)
                    self.nav.clear_expected_pages()
                    if not self.nav.return_home(max_steps=8):
                        fresh = replace(fresh, status="partial", summary=fresh.summary + "；返回主界面未核验")
                else:
                    fresh = task.execute(force=True)
                if fresh.status == "skipped":
                    self._notify(cls.task_id, prev.status, prev.summary)
                    continue
                if cls in (ArenaDailyTask, ShopAllInOneTask):
                    # 子项更新不能覆盖其它功能失败，或把补领记为今晚已领。
                    fresh = replace(prev, status=(prev.status if prev.status in ("error", "partial") else fresh.status),
                                    summary=prev.summary + "；复核：" + fresh.summary,
                                    details=prev.details + (fresh.details or [fresh.summary]))
                results[index] = replace(fresh, duration_sec=round(prev.duration_sec + time.monotonic() - started, 1))
                self._notify(cls.task_id, fresh.status, fresh.summary)
                self._remember_safe_daily_retry(cls, fresh)
            except SkipTaskRequested:
                self._clear_skip_signal()
                self._notify(cls.task_id, prev.status, prev.summary)
                return
            except (StopRequested, KickedOfflineError, ClanWarPreemptError):
                raise
            except Exception:
                logger.exception("[日常复核] %s 复查失败，停止本轮复查", cls.task_id)
                self._notify(cls.task_id, prev.status, prev.summary)
                return

    def run_once(
        self,
        only_task_ids: Optional[List[str]] = None,
        mode_label: Optional[str] = None,
        force: Optional[bool] = None,
    ) -> List[TaskResult]:
        require_active_license()
        started_at = datetime.now(timezone(timedelta(hours=8)))
        prev_inh_prep = bool(getattr(self.nav, "_preempt_inhibited", False))
        setattr(self.nav, "_preempt_inhibited", True)
        try:
            self.prepare()
        finally:
            setattr(self.nav, "_preempt_inhibited", prev_inh_prep)
        setattr(self.nav, "_cd_books_verified_in_run", False)
        setattr(self.nav, "_pending_rank_quests", [])
        setattr(self.nav, "_last_task_ended_home", True)
        res_before = self._safe_read_resources()
        results: List[TaskResult] = []
        self._active_result_slots = {}
        stopped = False
        target_set = set(only_task_ids) if only_task_ids else None
        if target_set is None:
            self._pending_rice_ball_ids.clear()
            self._pending_daily_retry_ids.clear()
        mode = mode_label or ("单模块调试" if target_set else "一键执行日常")
        # Explicit forced single-module debugging of a non-Clan module shouldn't be hijacked by Sat/Sun 20:00 preemption;
        # full daily runs (一键日常) & 24h daemon retry passes (force=False) ALWAYS preempt immediately at Sat/Sun 20:00!
        force_single = (force if force is not None else (target_set is not None and len(target_set) == 1))
        prev_inh_run = bool(getattr(self.nav, "_preempt_inhibited", False))
        if target_set is not None and force_single and (
            mode_label == "单模块测试" or
            (ClanDailyTask.task_id not in target_set and WudaoDahuiTask.task_id not in target_set)
        ):
            # A black-box test must return the actual selected task, not a
            # scheduled preemption result that happens to share its display name.
            setattr(self.nav, "_preempt_inhibited", True)

        # Confirm the chosen plan at each actual combat entry. An unavailable default
        # must not abort unrelated rewards or a mode with its own valid plan.
        self.nav._verified_squad_slot = None
        self.nav._snow_finished_this_run = False
        self.nav._snow_absent_this_run = False
        self.nav._wudao_top_this_run = None
        try:
            default_slot = squad_slot(self.cfg)
            if target_set is None and default_slot > 0 and self.cfg.get("safety", {}).get("auto_accept_clan_bounty_invite", True):
                # A popup covers the controls needed to switch, so prepare for incoming invites first.
                # 若开局切队前正好触发家族战/武道会抢占，先执行抢占赛事再继续主任务队列，绝不直接跳过全部日常！
                try:
                    if not self.nav.switch_squad_preset(default_slot):
                        logger.warning("[小队切换] 默认方案%d未核验，暂停接战，各战斗模块入场前单独复核", default_slot)
                except WudaoKnockoutPreemptError as wd_exc:
                    results.append(self._execute_preempted_wudao_knockout(str(wd_exc), phase=getattr(wd_exc, "phase", "knockout")))
                except ClanWarPreemptError as cw_exc:
                    results.append(self._execute_preempted_clan_war(str(cw_exc)))
            if target_set is not None:
                reg = get_task_registry()
                ordered_classes: List[Type[BaseTask]] = [cls for cls in TASK_CLASSES if cls.task_id in target_set]
                seen_ids = {cls.task_id for cls in ordered_classes}
                for tid in (only_task_ids or []):
                    if tid in seen_ids:
                        continue
                    if tid in reg:
                        ordered_classes.append(reg[tid])
                        seen_ids.add(tid)
                    else:
                        logger.warning("未知的 task_id: %s，已忽略。", tid)
            else:
                ordered_classes = order_task_classes(TASK_CLASSES, self.cfg)
                if ordered_classes != list(TASK_CLASSES):
                    logger.info("[执行顺序] 自定义顺序生效: %s",
                                " -> ".join(c.task_id for c in ordered_classes))
                prioritized_classes = prioritize_closing_tasks(
                    ordered_classes,
                    self.cfg,
                    mode_3v3_done=self._is_mode_3v3_done_today(),
                )
                if prioritized_classes != ordered_classes:
                    rem_3v3 = Mode3v3Task.remaining_open_minutes()
                    logger.info(
                        "[3V3防关闭优先] 距北京时间3V3匹配关闭仅剩约 %.0f 分钟（周一至周五23:00 / 周六至周日20:00），"
                        "已将 3V3 提前至队首优先完成，避免太晚关闭完不成每日任务！",
                        rem_3v3,
                    )
                    ordered_classes = prioritized_classes

            merged_classes = merge_top_event_tasks(ordered_classes,self.cfg)
            maotai_merged = len(merged_classes) != len(ordered_classes)
            if maotai_merged:
                logger.info("[顶部限时活动] 猫太每周惊喜合并至顶部活动，避免重复进出。")
            ordered_classes = merged_classes
            task_instances = [cls(self.nav, self.cfg) for cls in ordered_classes]
            force_single = (
                bool(force)
                if force is not None
                else (target_set is not None and len(target_set) == 1)
            )
            deferred_rice_ball: List[tuple[int, Type[BaseTask]]] = []
            rank_res_idx: Optional[int] = None
            rank_ran_after_count = 0
            rank_return_claimed = False
            cascade_aborted = False

            def _maybe_run_rank_return_claim(stage_label: str) -> None:
                nonlocal rank_return_claimed
                pending_q = list(getattr(self.nav, "_pending_rank_quests", None) or [])
                if force_single or rank_res_idx is None or rank_ran_after_count <= 0 or not pending_q:
                    return
                logger.info(
                    "[忍阶回领] %s，自动回到忍阶核验并领取已完成绿色任务与忍阶宝箱 (原登记: %s)...",
                    stage_label,
                    "、".join(pending_q),
                )
                self._notify(RankPrestigeTask.task_id, "running", "后续日常完成，正在回忍阶补领奖励...")
                try:
                    t_ret = time.time()
                    rank_task=RankPrestigeTask(self.nav,self.cfg)
                    ret_claimed, rem_after = rank_task.claim_only_return_pass()
                    ret_dur = round(time.time() - t_ret, 1)
                except SkipTaskRequested:
                    self._recover_after_manual_skip("忍阶回领")
                    rank_return_claimed = True
                    return
                except (StopRequested, KickedOfflineError, ClanWarPreemptError):
                    raise
                except Exception as exc:
                    logger.warning("[忍阶回领] 回忍阶补领异常已跳过: %s", exc)
                    self.nav.return_home(max_steps=8)
                    return
                rank_return_claimed = True
                prev_r = results[rank_res_idx]
                prev_r.duration_sec = round(prev_r.duration_sec + ret_dur, 1)
                add_notes: List[str] = []
                if ret_claimed > 0:
                    add_notes.append(f"后续回领忍阶声望/宝箱 {ret_claimed} 项")
                if not rem_after or all("3V3" in q.upper() for q in rem_after):
                    prev_r.status = "ok"
                    add_notes.append("回领核验忍阶每日任务已全部完成")
                elif ret_claimed > 0:
                    add_notes.append(f"回领后仍剩: {'、'.join(rem_after)}")
                if add_notes:
                    prev_r.details.extend(add_notes)
                    prev_r.summary = f"{prev_r.summary}；{'；'.join(add_notes)}" if prev_r.summary else "；".join(add_notes)
                if prev_r.status=="ok" and getattr(rank_task,"_rank_weekly_ok",False) and not rank_task._safety_cfg().get("_disable_checkpoint_write",False):
                    try:
                        rank_task._checkpoint_store().mark_completed(RankPrestigeTask.task_id,summary="回领核验忍阶每日任务已全部完成；"+rank_task._rank_weekly_summary,day=rank_task._game_day())
                    except Exception as exc:
                        logger.warning("[忍阶回领] 完成记录写入失败: %s",exc)
                self._notify(RankPrestigeTask.task_id, prev_r.status, prev_r.summary)
                logger.info(
                    "[忍阶回领] 完成 (%.1fs)：补领 %d 项，状态=%s",
                    ret_dur,
                    ret_claimed,
                    prev_r.status,
                )

            tail_task_ids = {"red_dot_sweep", "region_hangup", "call_bounty_camp"}
            mode_3v3_skipped_before_open = False
            rewards_rechecked = target_set is not None

            idx = 0
            while idx < len(ordered_classes):
                cls = ordered_classes[idx]
                task = task_instances[idx]
                try:
                    if self._is_task_preskipped(cls.task_id):
                        logger.info("[手动跳过] 模块「%s」已被用户预设跳过，直接进入下一模块。", task.display_name)
                        skip_res = TaskResult(task.display_name, "skipped", "用户手动预设跳过", write_checkpoint=False)
                        idx += 1
                        res_idx = len(results)
                        results.append(skip_res)
                        self._active_result_slots[cls.task_id] = (results, res_idx)
                        self._notify(cls.task_id, skip_res.status, skip_res.summary)
                        continue
                    self._clear_skip_signal()
                    self.nav.check_control()
                    require_active_license()
                    # 5-minute Wudao knockout voting windows cannot wait behind 10+ minutes of other dailies!
                    if not force_single and cls.task_id != WudaoDahuiTask.task_id:
                        self._run_due_scheduled_game_events(only_prefix="wudao_guess_")
                        if WudaoDahuiTask.task_id in self._active_result_slots:
                            self._run_due_scheduled_game_events(only_prefix="wudao_points_")
                    if (not force_single and cls.task_id != ArenaDailyTask.task_id
                            and ArenaDailyTask.task_id in self._active_result_slots):
                        # After the normal Arena pass, a run crossing 21:00
                        # must not miss the separate evening reward.
                        self._run_due_scheduled_game_events(only_prefix="arena_rank_reward")
                    # If 3V3 was skipped earlier in this run before Beijing 11:00 and 11:00 has now arrived,
                    # pick it up immediately at this safe Home boundary (never wait until night or skip it!).
                    if mode_3v3_skipped_before_open and not force_single and Mode3v3Task.daily_open_window():
                        mode_3v3_skipped_before_open = False
                        self._run_due_scheduled_game_events(only_prefix="mode_3v3_")
                    # Before entering Chat / Region / Infinite SS+ Camp, circle back to 忍阶 to claim any daily quests
                    # completed by Bounty / Village Trial / Workshop / Weekend / Battle Pass!
                    if not rank_return_claimed and cls.task_id in tail_task_ids:
                        _maybe_run_rank_return_claim("悬赏/试炼/战令等日常模块已执行完毕")
                    if not rewards_rechecked and cls.task_id in tail_task_ids:
                        rewards_rechecked = True
                        self._recheck_daily_rewards()
                    # Before entering long tail camping (地区挂机 / 尾置专蹲SS+), check if rice balls already recovered
                    # (e.g. from mail/friends/battlepass/natural regen) to resume paused Arena / Rank tasks right away!
                    if deferred_rice_ball:
                        deferred_rice_ball = [(i, c) for i, c in deferred_rice_ball
                                              if c.task_id in self._pending_rice_ball_ids]
                    if deferred_rice_ball and cls.task_id in ("village_trial", "region_hangup", "call_bounty_camp"):
                        self.nav.return_home(max_steps=6)
                        setattr(self.nav, "_hub_handoff_key", "")
                        setattr(self.nav, "_last_task_ended_home", True)
                        pre_img = self.nav.capture(handle_interrupts=False, check_drift=False)
                        pre_rb = self.vision.read_rice_balls(pre_img) if self.nav.is_home(pre_img) else None
                        pre_eligible=ready_rice_retry_ids([c.task_id for _,c in deferred_rice_ball],pre_rb,self.cfg)
                        if pre_eligible:
                            logger.info(
                                "[饭团调度] 进入尾置蹲守前检测到饭团已恢复 (当前=%d)，先续跑 %d 个未完任务！",
                                pre_rb,
                                len(deferred_rice_ball),
                            )
                            still_pre: List[tuple[int, Type[BaseTask]]] = []
                            ordered=sorted(deferred_rice_ball,key=lambda item: pre_eligible.index(item[1].task_id) if item[1].task_id in pre_eligible else len(pre_eligible))
                            for r_idx, r_cls in ordered:
                                self.nav.check_control()
                                if r_cls.task_id not in pre_eligible or r_cls.task_id not in ready_rice_retry_ids([r_cls.task_id],self._read_retry_rice(),self.cfg):
                                    still_pre.append((r_idx,r_cls));continue
                                rt = r_cls(self.nav, self.cfg)
                                self._notify(r_cls.task_id, "running", "饭团恢复，自动续跑中...")
                                try:
                                    rr = rt.execute(force=False)
                                except SkipTaskRequested:
                                    self._recover_after_manual_skip(rt.display_name)
                                    self._notify(r_cls.task_id, "skipped", "用户手动跳过饭团续跑")
                                    if r_cls.task_id in self._pending_rice_ball_ids:
                                        self._pending_rice_ball_ids.remove(r_cls.task_id)
                                    continue
                                except (StopRequested, KickedOfflineError, ClanWarPreemptError):
                                    raise
                                except Exception as exc:
                                    logger.warning("[饭团调度] 蹲守前续跑 %s 异常: %s", r_cls.task_id, exc)
                                    still_pre.append((r_idx, r_cls))
                                    self.nav.return_home(max_steps=8)
                                    continue
                                prev_r = results[r_idx]
                                rr.duration_sec = round(prev_r.duration_sec + rr.duration_sec, 1)
                                rr.summary = f"[饭团恢复续跑] {rr.summary}"
                                results[r_idx] = rr
                                self._notify(r_cls.task_id, rr.status, rr.summary)
                                self._remember_safe_daily_retry(r_cls,rr)
                                if rr.needs_rice_ball_retry or rr.status=="error":
                                    still_pre.append((r_idx, r_cls))
                                elif r_cls.task_id in self._pending_rice_ball_ids:
                                    self._pending_rice_ball_ids.remove(r_cls.task_id)
                            deferred_rice_ball = still_pre

                    # Seamless single-entry hub handoff: if the next enabled task shares the exact same hub_key
                    # (e.g. 集会所 / 决斗场 / 聊天) and doesn't need a Home-screen squad switch (or rice-ball return!), keep the hub open!
                    task.stay_in_hub = False
                    if task.hub_key and not force_single:
                        for nxt in task_instances[idx + 1 :]:
                            if self._safe_is_enabled(nxt):
                                if (
                                    nxt.hub_key == task.hub_key
                                    and (nxt.required_squad_slot() <= 0 or
                                         GameNavigator.squad_is_current(self.nav, nxt.required_squad_slot()))
                                    and not (deferred_rice_ball and nxt.task_id in ("village_trial", "region_hangup", "call_bounty_camp"))
                                ):
                                    task.stay_in_hub = True
                                break

                    if cls.task_id == ArenaDailyTask.task_id and not force_single and "arena_rank_reward" in scheduled_game_event_ids(self.cfg):
                        # With a valid earlier daytime checkpoint, service only the
                        # time-gated reward, not the whole Arena module again.
                        previous = task._checkpoint_store().get_record(cls.task_id, day=task._game_day())
                        if previous and task._checkpoint_can_skip(dict(previous, summary=previous.get("summary", "")+"；已领排行榜奖励")):
                            self._run_due_scheduled_game_events(only_prefix="arena_rank_reward")
                    self._clear_skip_signal()
                    self._notify(cls.task_id, "running", "执行中...")
                    if maotai_merged and cls.task_id == LimitedEventTask.task_id:
                        self._notify(MaotaiGiftTask.task_id, "running", "随顶部限时活动同入口同步核验中...")
                    # Avoid self-preempting when clan_daily / wudao_dahui itself is running
                    is_clan_self = cls.task_id in (ClanDailyTask.task_id, WudaoDahuiTask.task_id)
                    prev_inh_self = bool(getattr(self.nav, "_preempt_inhibited", False))
                    if is_clan_self:
                        setattr(self.nav, "_preempt_inhibited", True)
                    t_task_start = time.time()
                    try:
                        res = task.execute(force=force_single)
                    except SkipTaskRequested:
                        task.stay_in_hub = False
                        home_ok = self._recover_after_manual_skip(task.display_name)
                        res = TaskResult(
                            task.display_name,
                            "skipped",
                            "用户手动跳过当前模块，继续执行后续任务" + ("" if home_ok else "（未核验回主界面，将尝试恢复）"),
                            duration_sec=round(time.time() - t_task_start, 1),
                            write_checkpoint=False,
                        )
                    except (StopRequested, KickedOfflineError, ClanWarPreemptError):
                        raise
                    except Exception as exc:
                        logger.exception("[全局容错] 模块 %s 出现未捕获异常，强制跳出并继续执行下一模块: %s", cls.task_id, exc)
                        home_ok = False
                        try:
                            home_ok = bool(self.nav.return_home(max_steps=10))
                        except Exception:
                            pass
                        setattr(self.nav, "_last_task_ended_home", home_ok)
                        res = TaskResult(task.display_name, "error", f"未捕获异常已安全跳出: {exc}")
                    finally:
                        if is_clan_self:
                            setattr(self.nav, "_preempt_inhibited", prev_inh_self)
                    if is_clan_self and ClanDailyTask._clan_war_schedule_state()[0] == "active":
                        war_evidence=next((d for d in res.details if clan_war_verified_complete(d)),"")
                        if war_evidence:self._mark_clan_war_done_today(war_evidence)
                except WudaoKnockoutPreemptError as wd_exc:
                    wd_res = self._execute_preempted_wudao_knockout(str(wd_exc), phase=getattr(wd_exc, "phase", "knockout"))
                    results.append(wd_res)
                    continue
                except ClanWarPreemptError as cw_exc:
                    cw_res = self._execute_preempted_clan_war(str(cw_exc))
                    results.append(cw_res)
                    continue
                idx += 1
                res_idx = len(results)
                results.append(res)
                self._active_result_slots[cls.task_id] = (results, res_idx)
                self._notify(cls.task_id, res.status, res.summary)
                if maotai_merged and cls.task_id == LimitedEventTask.task_id:
                    mt_line = next((d for d in (res.details or []) if "猫太" in d), "")
                    if not mt_line and "猫太" in (res.summary or ""):
                        mt_line = res.summary
                    if not mt_line and res.status == "skipped" and "checkpoint" in (res.summary or ""):
                        try:
                            lim_rec = task._checkpoint_store().get_record(cls.task_id, day=task._game_day())
                            lim_sum = (lim_rec or {}).get("summary", "")
                            mt_part = next((seg for seg in lim_sum.split("；") if "猫太" in seg), "")
                            if mt_part:
                                mt_line = mt_part
                                if not task._safety_cfg().get("_disable_checkpoint_write", False):
                                    if task._checkpoint_store().get_record(MaotaiGiftTask.task_id, day=task._game_day()) is None:
                                        task._checkpoint_store().mark_completed(
                                            MaotaiGiftTask.task_id, summary=mt_part, day=task._game_day()
                                        )
                        except Exception:
                            pass
                    if mt_line:
                        mt_status = (
                            "partial"
                            if any(k in mt_line for k in ("未核验", "禁止点击", "安全跳过"))
                            else ("skipped" if (res.status == "skipped" and "checkpoint" in (res.summary or "")) else "ok")
                        )
                        prefix = "今日已随顶部活动核验(checkpoint跳过)：" if mt_status == "skipped" else "已随顶部活动同步核验："
                        self._notify(MaotaiGiftTask.task_id, mt_status, f"{prefix}{mt_line}")
                    else:
                        self._notify(MaotaiGiftTask.task_id, res.status, "今日已随顶部活动核验完成(checkpoint跳过)" if res.status == "skipped" else "已随顶部活动同步巡检")
                if not force_single:
                    self._remember_safe_daily_retry(cls,res)
                    self._remember_scheduled_event_result(cls.task_id,res)
                    if cls.task_id == Mode3v3Task.task_id and res.status == "skipped" and "未开放" in (res.summary or ""):
                        mode_3v3_skipped_before_open = True

                if cls.task_id == RankPrestigeTask.task_id and res.status != "skipped":
                    rank_res_idx = res_idx
                elif rank_res_idx is not None and res.status != "skipped" and cls.task_id not in tail_task_ids:
                    rank_ran_after_count += 1

                if res.needs_rice_ball_retry and not force_single:
                    logger.info(
                        "[饭团调度] 模块「%s」因饭团不足暂退，先继续执行其余任务，稍后检测饭团恢复再来续跑！",
                        task.display_name,
                    )
                    deferred_rice_ball.append((res_idx, cls))
                    if cls.task_id not in self._pending_rice_ball_ids:
                        self._pending_rice_ball_ids.append(cls.task_id)

                # Pre-next-module Home integrity & cascade circuit breaker:
                # If the just-finished module failed to exit back to Home (and wasn't staying cleanly in a hub),
                # NEVER blindly launch subsequent modules into cascaded '无法返回主界面' errors!
                remaining_enabled = [t.display_name for t in task_instances[idx:] if self._safe_is_enabled(t)]
                stuck_off_home = (not (task.stay_in_hub and res.status != "error")) and (
                    (not getattr(self.nav, "_last_task_ended_home", True))
                    or any(k in res.summary for k in ("收尾未能返回主界面", "未能退出战令回主界面", "无法返回主界面"))
                )
                if stuck_off_home and remaining_enabled:
                    logger.warning(
                        "[主界面门禁] 上一模块「%s」未正确返回主界面，先执行强制恢复再决定是否继续后续模块...",
                        task.display_name,
                    )
                    recovered = False
                    prev_skip_gate = bool(getattr(self.nav, "_skip_inhibited", False))
                    setattr(self.nav, "_skip_inhibited", True)
                    try:
                        if getattr(self.nav, "adb", None) is not None and hasattr(self.nav.adb, "ensure_connected"):
                            self.nav.adb.ensure_connected()
                            if (
                                self.cfg.get("safety", {}).get("crash_auto_restart", True)
                                and hasattr(self.nav.adb, "is_game_foreground")
                                and not self.nav.adb.is_game_foreground()
                            ):
                                logger.warning("[主界面门禁] 检测到游戏不在前台，尝试拉起游戏并恢复至主界面...")
                                if hasattr(self.nav, "boot_game_to_home"):
                                    recovered = bool(self.nav.boot_game_to_home(max_wait_sec=120.0, launch_if_needed=True))
                                else:
                                    self.nav.adb.launch_game()
                                    self.nav.sleep(4.0)
                        if not recovered:
                            recovered = bool(self.nav.return_home(max_steps=12))
                    except (StopRequested, KickedOfflineError, ClanWarPreemptError):
                        raise
                    except Exception as rec_exc:
                        logger.warning("[主界面门禁] 强制恢复异常: %s", rec_exc)
                    finally:
                        setattr(self.nav, "_skip_inhibited", prev_skip_gate)
                    if recovered:
                        setattr(self.nav, "_last_task_ended_home", True)
                        logger.info("[主界面门禁] ✓ 已强制退回主界面，安全继续执行下一模块。")
                    else:
                        cascade_aborted = True
                        try:
                            self.nav.save_shot(self.nav.capture(check_drift=False), "runner_home_recovery_failed", subfolder="errors")
                        except Exception as shot_exc:
                            logger.warning("[熔断保护] 保存现场截图失败: %s", shot_exc)
                        logger.error(
                            "[熔断保护] 上一模块「%s」未正确结束且无法自动返回主界面，已停止继续检测后续 %d 个模块（%s），避免连锁报错！",
                            task.display_name,
                            len(remaining_enabled),
                            "、".join(remaining_enabled[:5]),
                        )
                        break

            # If Chat/Region/SS+ tail tasks were all disabled (or absent in only_task_ids), still run Rank return-claim!
            if not cascade_aborted and not rank_return_claimed:
                _maybe_run_rank_return_claim("其余日常模块已执行完毕")
            if not cascade_aborted and not rewards_rechecked:
                self._recheck_daily_rewards()
            # If 3V3 was skipped earlier before 11:00 and opened while the last modules finished, run it before exiting!
            if mode_3v3_skipped_before_open and not cascade_aborted and not force_single and Mode3v3Task.daily_open_window():
                mode_3v3_skipped_before_open = False
                self._run_due_scheduled_game_events(only_prefix="mode_3v3_")

            if not cascade_aborted and not force_single:
                self._run_due_scheduled_game_events(only_prefix="arena_rank_reward")
                self._run_due_scheduled_game_events(only_prefix="wudao_points_")

            # Automatic rice-ball recovery retry pass: after all other tasks (which may collect rice balls from
            # mail / friends / shop / battlepass / events or let natural regeneration tick!) finish, re-check Home
            # rice balls and circle back to finish any deferred Arena / Rank-Arena tasks!
            if deferred_rice_ball and not cascade_aborted:
                prev_rb: Optional[int] = None
                for retry_round in range(5):
                    # Filter out tasks that were already finished during tail-camping timed maintenance!
                    deferred_rice_ball = [
                        (ri, c) for (ri, c) in deferred_rice_ball if c.task_id in self._pending_rice_ball_ids
                    ]
                    if not deferred_rice_ball:
                        break
                    self.nav.return_home(max_steps=6)
                    chk_img = self.nav.capture(handle_interrupts=False, check_drift=False)
                    cur_rb = self.vision.read_rice_balls(chk_img) if self.nav.is_home(chk_img) else None
                    if cur_rb is None:
                        logger.info("[饭团调度] 饭团数量读不到（未知），本轮不盲目续跑，留待巡检。")
                        break
                    eligible=ready_rice_retry_ids([c.task_id for _,c in deferred_rice_ball],cur_rb,self.cfg)
                    if not eligible:
                        logger.info(
                            "[饭团调度] 其余任务完成后饭团仍未达到待续任务所需，暂留 %d 项待24h巡检/饭团自然恢复后再续跑。",
                            len(deferred_rice_ball),
                        )
                        break
                    logger.info(
                        "[饭团调度] 第 %d 轮复跑：检测到饭团可用 (当前=%s)，自动回来续跑 %d 个未完竞技场任务！",
                        retry_round + 1,
                        cur_rb if cur_rb is not None else "未知",
                        len(deferred_rice_ball),
                    )
                    still_deferred: List[tuple[int, Type[BaseTask]]] = []
                    ordered=sorted(deferred_rice_ball,key=lambda item: eligible.index(item[1].task_id) if item[1].task_id in eligible else len(eligible))
                    for res_idx, cls in ordered:
                        self.nav.check_control()
                        if cls.task_id not in eligible or cls.task_id not in ready_rice_retry_ids([cls.task_id],self._read_retry_rice(),self.cfg):
                            still_deferred.append((res_idx,cls));continue
                        retry_task = cls(self.nav, self.cfg)
                        self._notify(cls.task_id, "running", "饭团恢复，自动续跑中...")
                        try:
                            retry_res = retry_task.execute(force=False)
                        except SkipTaskRequested:
                            self._recover_after_manual_skip(retry_task.display_name)
                            self._notify(cls.task_id, "skipped", "用户手动跳过饭团续跑")
                            if cls.task_id in self._pending_rice_ball_ids:
                                self._pending_rice_ball_ids.remove(cls.task_id)
                            continue
                        except (StopRequested, KickedOfflineError, ClanWarPreemptError):
                            raise
                        except Exception as exc:
                            logger.exception("[饭团调度] 续跑模块 %s 异常: %s", cls.task_id, exc)
                            still_deferred.append((res_idx, cls))
                            self.nav.return_home(max_steps=8)
                            continue
                        prev_res = results[res_idx]
                        retry_res.duration_sec = round(prev_res.duration_sec + retry_res.duration_sec, 1)
                        retry_res.summary = f"[饭团恢复续跑] {retry_res.summary}"
                        results[res_idx] = retry_res
                        self._notify(cls.task_id, retry_res.status, retry_res.summary)
                        self._remember_safe_daily_retry(cls,retry_res)
                        if retry_res.needs_rice_ball_retry or retry_res.status=="error":
                            still_deferred.append((res_idx, cls))
                        elif cls.task_id in self._pending_rice_ball_ids:
                            self._pending_rice_ball_ids.remove(cls.task_id)
                    # Stop spinning immediately if rice balls did not decrease and no task completed
                    if prev_rb is not None and cur_rb >= prev_rb and len(still_deferred) >= len(deferred_rice_ball):
                        logger.info("[饭团调度] 本轮复跑无进度推进(饭团=%d)，暂缓后续复跑留待24h巡检。", cur_rb)
                        break
                    prev_rb = cur_rb
                    deferred_rice_ball = still_deferred
                if getattr(self.nav, "_pending_rank_quests", None):
                    _maybe_run_rank_return_claim("饭团恢复续跑完毕")
        except WudaoKnockoutPreemptError as wd_exc:
            wd_res = self._execute_preempted_wudao_knockout(str(wd_exc), phase=getattr(wd_exc, "phase", "knockout"))
            results.append(wd_res)
        except ClanWarPreemptError as cw_exc:
            cw_res = self._execute_preempted_clan_war(str(cw_exc))
            results.append(cw_res)
        except SkipTaskRequested:
            # 恰好在任务外层边界收到延迟的手动跳过信号：仅清信号，绝不中断整个日常或24h托管！
            self._clear_skip_signal()
        except (StopRequested, KickedOfflineError):
            stopped = True
            raise
        finally:
            self._active_result_slots.clear()
            self._clear_skip_signal()
            setattr(self.nav, "_preempt_inhibited", prev_inh_run)
            if not stopped:
                # After Stop / 顶号, do NOT keep clicking (squad switch /
                # return-home) on whatever screen is showing.
                prev_skip_fin = bool(getattr(self.nav, "_skip_inhibited", False))
                setattr(self.nav, "_skip_inhibited", True)
                try:
                    default_slot = squad_slot(self.cfg)
                    active = getattr(self.nav, "_verified_squad_slot", None)
                    if target_set is None and default_slot > 0 and active and active != default_slot:
                        if not self.nav.switch_squad_preset(default_slot):
                            logger.warning("[小队切换] 收尾默认方案%d未核验恢复，下轮开始前重新核验",default_slot)
                    self.nav.return_home(max_steps=5)
                except (StopRequested, KickedOfflineError):
                    pass
                except Exception:
                    pass
                finally:
                    setattr(self.nav, "_skip_inhibited", prev_skip_fin)
            res_after = {} if stopped else self._safe_read_resources()
            self.adb.close_shell()
            if results:
                rec = self.history.append_run(
                    mode=mode,
                    started_at=started_at,
                    finished_at=datetime.now(timezone(timedelta(hours=8))),
                    results=results,
                    resources_before=res_before,
                    resources_after=res_after,
                )
                if self._on_history_saved:
                    try:
                        self._on_history_saved(rec)
                    except Exception:
                        pass
            self._log_summary(results, res_before, res_after)
            if bool((self.cfg.get("logging", {}) or {}).get("auto_clean_screenshots", True)):
                try:
                    from nmd3.core.cleanup import auto_prune_runtime_artifacts
                    pruned = auto_prune_runtime_artifacts(self.log_dir)
                    if pruned.get("removed", 0) > 0:
                        logger.info(
                            "[自动清理] 已清理 %d 个过期截图/日志，释放 %.2f MB 空间",
                            pruned["removed"], pruned["freed_mb"],
                        )
                except Exception:
                    pass
        return results

    def _remember_safe_daily_retry(self, cls, res):
        pending = getattr(self,"_pending_daily_retry_ids",None)
        if pending is None:
            pending = self._pending_daily_retry_ids = []
        safe = getattr(cls,"idempotent",False) and cls.task_id not in ("region_hangup","call_bounty_camp","bounty_daily")
        if getattr(res,"needs_rice_ball_retry",False):
            rice_pending = getattr(self,"_pending_rice_ball_ids",None)
            if rice_pending is None:
                rice_pending = self._pending_rice_ball_ids = []
            if cls.task_id not in rice_pending:
                rice_pending.append(cls.task_id)
        elif res.status in ("ok","skipped","partial") and cls.task_id in getattr(self,"_pending_rice_ball_ids",[]):
            self._pending_rice_ball_ids.remove(cls.task_id)
        if safe and res.status in ("partial","error") and cls.task_id not in getattr(self, "_pending_rice_ball_ids", []):
            if cls.task_id not in pending:
                pending.append(cls.task_id)
        elif cls.task_id in pending:
            pending.remove(cls.task_id)

    def _daily_retry_ids(self, results: List[TaskResult], requested_ids=None) -> List[str]:
        """Retry unfinished safe work, not the entire completed daily routine.

        A task missing from results (e.g. cascade recovery stopped the pass)
        never ran, so even a spending task can be entered for the first time.
        Unknown outcomes of non-idempotent tasks must not be blindly replayed.
        Rice-ball-dependent work has its own resource-triggered retry.
        """
        by_name = {r.name: r for r in results}
        requested = set(requested_ids) if requested_ids is not None else None
        pending = []
        retry_classes=[cls for cls in TASK_CLASSES if requested is None or cls.task_id in requested]
        for cls in merge_top_event_tasks(retry_classes,self.cfg):
            if not self._safe_is_enabled(cls(self.nav,self.cfg)):
                continue
            r = by_name.get(cls.display_name)
            if cls.task_id in getattr(self, "_pending_rice_ball_ids", []):
                continue
            if cls is MimicTrainingTask and r is not None:
                # 旧的清零记录不能让本轮结果未知的出售/分享每次巡检都重放。
                self._mimic_timer_blocked = r.status in ("partial", "error")
                if r.status == "partial" and cls.PRICE_RECHECK in r.details:
                    pending.append(cls.task_id)
                continue
            if r is None or (r.status in ("partial","error") and cls.idempotent and not r.needs_rice_ball_retry):
                pending.append(cls.task_id)
        return pending

    def run_daemon(self) -> None:
        """24/7 unattended mode: full run at start & after daily 5:05 reset + periodic patrol/cabin checks."""
        require_active_license()
        sched = self.cfg.get("schedule", {})
        poll_min = max(5, int(sched.get("daemon_poll_minutes", 15)))
        reset_h = int(sched.get("daily_reset_hour", 5))
        reset_m = int(sched.get("daily_reset_minute", 5))
        kicked_min = max(5, int(self.cfg.get("safety", {}).get("kicked_relogin_minutes", 60)))

        last_full_day: Optional[str] = None
        retry_day: Optional[str] = None
        pending_daily_ids: List[str] = []
        retry_at: float = 0.0
        retry_streak = 0
        name_to_id = {cls.display_name: cls.task_id for cls in TASK_CLASSES}
        cn_tz = timezone(timedelta(hours=8))

        logger.info("启动 24小时无人值守定时模式 (每 %d 分钟智能红点/饭团恢复/晚21点排行奖励巡检，每日 %02d:%02d 全量重置)", poll_min, reset_h, reset_m)

        while True:
            try:
                self.nav.check_control()
                require_active_license()
                cn_now = datetime.now(cn_tz)
                effective_day = (cn_now - timedelta(hours=reset_h, minutes=reset_m)).strftime("%Y-%m-%d")

                if last_full_day != effective_day:
                    if retry_day != effective_day:
                        retry_day = effective_day
                        pending_daily_ids = []
                        retry_at = 0.0
                        retry_streak = 0
                        self._pending_rice_ball_ids.clear()
                    if last_full_day is not None:
                        for cls in TASK_CLASSES:
                            self._notify(cls.task_id, "pending", "新游戏日，等待执行")
                    logger.info("[定时调度] 开始新一轮全量日常任务 (游戏日: %s)", effective_day)
                    day_results = self.run_once(mode_label="24h定时全量")
                    pending_daily_ids = self._daily_retry_ids(day_results)
                    was_preempt_only = (
                        len(day_results) == 1
                        and day_results[0].name in (
                            ClanDailyTask.display_name,
                            "家族战(周六/日20:00优先参战领箱)",
                            WudaoDahuiTask.display_name,
                        )
                        and bool(pending_daily_ids)
                    )
                    retry_at = 0.0 if was_preempt_only else (time.time() + poll_min * 60)
                    if self._pending_rice_ball_ids:
                        logger.info("[定时调度] 本轮以下模块因饭团不足暂留，饭团自然恢复后将自动续跑: %s", self._pending_rice_ball_ids)
                    incomplete = [r.name for r in day_results if r.status in ("partial", "error")]
                    if incomplete or pending_daily_ids:
                        logger.info("[定时调度] 本轮未完成 %s；安全待续做 %s（不重放已完成/未知消费结果）", incomplete, pending_daily_ids)
                    # Marks the initial pass as dispatched, not all tasks done.
                    # Pending work below is revisited on each eligible poll.
                    last_full_day = effective_day
                    if was_preempt_only:
                        logger.info("[定时调度] 优先抢占赛事已完成，立即续做其余待执行日常（不白等 %d 分钟）。", poll_min)
                        continue
                else:
                    self.prepare()
                    ran_this_poll = set()
                    if pending_daily_ids and time.time() >= retry_at:
                        logger.info("[定时调度] 续做未完成/未启动模块: %s", pending_daily_ids)
                        previous = list(pending_daily_ids)
                        retry_results = self.run_once(only_task_ids=previous, mode_label="24h未完成续做", force=False)
                        pending_daily_ids = self._daily_retry_ids(retry_results, previous)
                        retry_streak = retry_streak + 1 if pending_daily_ids == previous else 0
                        # No fixed attempt count: back off unchanged failures, never abandon.
                        retry_at = time.time() + min(max(poll_min,60), poll_min * (2 ** min(retry_streak,4))) * 60
                        ran_this_poll.update(name_to_id[r.name] for r in retry_results if r.name in name_to_id)
                    if not seconds_to_reset(datetime.now(cn_tz), effective_day, reset_h, reset_m):
                        continue
                    self._run_due_scheduled_game_events()
                    registry = get_task_registry()
                    dynamic_ids = [tid for tid in ("redeem_codes", "red_dot_sweep", "friend_rice_ball", "battlepass_claim", "clan_league")
                                   if tid in registry and tid not in ran_this_poll and self._safe_is_enabled(registry[tid](self.nav,self.cfg))]
                    if dynamic_ids:
                        self.run_once(only_task_ids=dynamic_ids,mode_label="24h动态奖励巡检",force=False)
                        ran_this_poll.update(dynamic_ids)
                    home_img=self.nav.capture(check_drift=False)
                    pending_rice_ball_ids = [t for t in self._pending_rice_ball_ids if t not in ran_this_poll]
                    if pending_rice_ball_ids:
                        cur_rb = self.vision.read_rice_balls(home_img) if self.nav.is_home(home_img) else None
                        eligible=ready_rice_retry_ids(pending_rice_ball_ids,cur_rb,self.cfg)
                        if eligible:
                            logger.info(
                                "[定时调度] 检测到饭团已恢复 (当前=%s)，自动续跑未完任务: %s",
                                cur_rb,
                                pending_rice_ball_ids,
                            )
                            self.run_once(
                                only_task_ids=eligible,
                                mode_label="24h饭团恢复续跑",
                                force=False,
                            )
                            ran_this_poll.update(eligible)
                            home_img = self.nav.capture(check_drift=False)

                    sweeper = RedDotSweepTask(self.nav, self.cfg)
                    active_dots = sweeper.detect_home_red_dots(home_img)
                    dot_to_tasks = {"mail": "mail_claim", "chat": "red_dot_sweep", "patrol": "beast_patrol"}
                    run_ids = [dot_to_tasks[k] for k in active_dots if k in dot_to_tasks
                               and dot_to_tasks[k] not in ran_this_poll]
                    if run_ids:
                        logger.info("[智能红点巡检] 发现红点 %s，立即按需触发模块 %s...", active_dots, run_ids)
                        self.run_once(only_task_ids=run_ids, mode_label="24h红点巡检", force=False)
                        ran_this_poll.update(run_ids)
                        home_img=self.nav.capture(check_drift=False)
                    due_timers=self._due_timer_task_ids(home_img,ran_this_poll)
                    if due_timers:
                        logger.info("[定时周期] 倒计时到期或尚未核验: %s，立即复核",due_timers)
                        timed_results = self.run_once(only_task_ids=due_timers,mode_label="24h倒计时到期巡检",force=False)
                        if MimicTrainingTask.task_id in due_timers:
                            retry_mimic = self._daily_retry_ids(timed_results, [MimicTrainingTask.task_id])
                            if retry_mimic and MimicTrainingTask.task_id not in pending_daily_ids:
                                pending_daily_ids.extend(retry_mimic)
                    elif not run_ids and not pending_rice_ball_ids:
                        logger.info("[智能红点巡检] 无新红点且定时任务仍在运行，本轮零打扰跳过。")

                sleep_sec = float(poll_min * 60)
                w_duel_d = ((self.cfg.get("parrot", {}) or {}).get("duel", {}) or {}) if isinstance(self.cfg, dict) else {}
                if w_duel_d.get("wudao_dahui", False) and (w_duel_d.get("wudao_guess", True) or w_duel_d.get("wudao_claim_rewards", True)):
                    _now_cn = datetime.now(cn_tz)
                    _gday = NinjaCabinTrainingTask(self.nav, self.cfg)._game_day(_now_cn)
                    _wstore = self._checkpoint_store()
                    _done_wins = {
                        wid for wid, _, _ in WudaoDahuiTask.KNOCKOUT_GUESS_WINDOWS_CN
                        if _wstore.get_record("_scheduled_" + wid, day=_gday)
                    }
                    w_wait = WudaoDahuiTask.seconds_until_next_guess_window(_now_cn, done_windows=_done_wins)
                    if w_wait is not None:
                        # Wake right before 19:58 knockout camp or ~40s into any remaining voting window!
                        target_wait = max(25.0, w_wait + 40.0)
                        if target_wait < sleep_sec:
                            sleep_sec = target_wait
                            logger.info("[武道大会竞猜调度] 距下轮竞猜/领奖窗口约 %.0f 秒，缩短休眠至 %.0f 秒精准唤醒！", w_wait, sleep_sec)
                    # Also wake right at 19:58 Beijing if knockout camp hasn't run today yet!
                    _now_s = _now_cn.hour * 3600 + _now_cn.minute * 60 + _now_cn.second
                    if WudaoDahuiTask.calendar_phase(_now_cn) not in ("points", "off") and getattr(self, "_wudao_knockout_done_cn_date", "") != _now_cn.strftime("%Y-%m-%d") and 19 * 3600 <= _now_s < 19 * 3600 + 58 * 60:
                        _to_camp = float(19 * 3600 + 58 * 60 + 5 - _now_s)
                        if _to_camp < sleep_sec:
                            sleep_sec = max(20.0, _to_camp)
                            logger.info("[武道大会蹲守调度] 距 19:58 淘汰赛抢占蹲守约 %.0f 秒，缩短休眠精准唤醒！", sleep_sec)
                m3_d = ((self.cfg.get("duel", {}) or {}).get("mode_3v3", {}) or {}) if isinstance(self.cfg, dict) else {}
                if m3_d.get("enabled", False):
                    _now_cn3 = datetime.now(cn_tz)
                    if not self._is_mode_3v3_done_today(_now_cn3):
                        _wait_3v3 = Mode3v3Task.seconds_until_open(_now_cn3)
                        if _wait_3v3 is not None:
                            _target_3v3 = max(20.0, _wait_3v3 + 15.0)
                            if _target_3v3 < sleep_sec:
                                sleep_sec = _target_3v3
                                logger.info(
                                    "[3V3开放调度] 距北京时间11:00 3V3开放约 %.0f 秒，缩短休眠至 %.0f 秒准时开打（避免拖到晚间关闭）！",
                                    _wait_3v3,
                                    sleep_sec,
                                )
                        elif Mode3v3Task.can_start_new_match(_now_cn3) and Mode3v3Task.remaining_open_minutes(_now_cn3) <= 120.0:
                            if sleep_sec > 300.0:
                                sleep_sec = 300.0
                                logger.info(
                                    "[3V3防关闭调度] 3V3每日任务尚未完成且距关闭仅剩 %.0f 分钟，缩短休眠至 5 分钟及时补完！",
                                    Mode3v3Task.remaining_open_minutes(_now_cn3),
                                )
                sleep_now = datetime.now(cn_tz)
                # Wake exactly at the next known timed event, not a whole poll late.
                arena_cfg = (self.cfg.get("duel", {}) or {}).get("arena", {}) or {}
                targets = []
                if arena_cfg.get("enabled", True) and arena_cfg.get("claim_daily_rank_reward", True):
                    targets.append((21, 0))
                if w_duel_d.get("wudao_dahui", False) and WudaoDahuiTask.calendar_phase(sleep_now) == "points":
                    targets.append((20, 0))
                for hour, minute in targets:
                    until=(sleep_now.replace(hour=hour, minute=minute, second=0, microsecond=0)-sleep_now).total_seconds()
                    if until > 0:
                        sleep_sec=min(sleep_sec, until + 2)
                sleep_sec = min(sleep_sec, seconds_to_reset(sleep_now, effective_day, reset_h, reset_m))
                if sleep_sec <= 0:
                    continue
                logger.info("[定时调度] 本轮完成，等待 %.1f 分钟后再次巡检...", sleep_sec / 60.0)
                # Idle wait + invite peek MUST remain inside try/except KickedOfflineError/StopRequested!
                # 休眠期间抑制手动跳过信号并结束后刷新卡屏锚点，避免长休眠后误触发 freeze_auto_restart！
                prev_skip_idle = bool(getattr(self.nav, "_skip_inhibited", False))
                setattr(self.nav, "_skip_inhibited", True)
                try:
                    if bool(self.cfg.get("safety", {}).get("auto_accept_clan_bounty_invite", True)):
                        sleep_end = time.time() + sleep_sec
                        while time.time() < sleep_end:
                            self.nav.sleep(min(4.0, max(0.2, sleep_end - time.time())))
                            try:
                                peek = self.adb.screencap_fast()
                                if peek is not None and peek.size > 0 and self.vision.match_template(
                                    peek, "btn_reject", roi=(340, 470, 610, 590), threshold=0.78
                                ):
                                    self.nav.handle_global_popups(peek)
                            except (StopRequested, KickedOfflineError, ClanWarPreemptError):
                                raise
                            except Exception:
                                pass
                    else:
                        self.nav.sleep(sleep_sec)
                finally:
                    setattr(self.nav, "_skip_inhibited", prev_skip_idle)
                    self.nav._last_change_ts = time.time()
            except WudaoKnockoutPreemptError as wd_exc:
                wd_started = datetime.now(timezone(timedelta(hours=8)))
                try:
                    prev_inh_wp = bool(getattr(self.nav, "_preempt_inhibited", False))
                    setattr(self.nav, "_preempt_inhibited", True)
                    try:
                        self.prepare()
                    finally:
                        setattr(self.nav, "_preempt_inhibited", prev_inh_wp)
                    wd_res = self._execute_preempted_wudao_knockout(str(wd_exc), phase=getattr(wd_exc, "phase", "knockout"))
                    rec = self.history.append_run(
                        mode="24h武道大会淘汰赛优先抢占蹲守",
                        started_at=wd_started,
                        finished_at=datetime.now(timezone(timedelta(hours=8))),
                        results=[wd_res],
                        resources_before={},
                        resources_after=self._safe_read_resources(),
                    )
                    if self._on_history_saved:
                        try:
                            self._on_history_saved(rec)
                        except Exception:
                            pass
                except SkipTaskRequested:
                    self._clear_skip_signal()
                except StopRequested:
                    logger.info("定时调度已按用户请求停止。")
                    return
                except KickedOfflineError:
                    logger.warning("[顶号重登] 武道大会抢占期间检测到顶号，将休眠 %d 分钟后自动重登...", kicked_min)
                    prev_inh_wd = bool(getattr(self.nav, "_preempt_inhibited", False))
                    prev_skip_wd = bool(getattr(self.nav, "_skip_inhibited", False))
                    setattr(self.nav, "_preempt_inhibited", True)
                    setattr(self.nav, "_skip_inhibited", True)
                    try:
                        self.nav.sleep(kicked_min * 60)
                        self.nav._last_change_ts = time.time()
                        self.adb.force_stop_game()
                        self.nav.sleep(3.0)
                        if hasattr(self.nav, "boot_game_to_home"):
                            self.nav.boot_game_to_home(max_wait_sec=150.0, launch_if_needed=True)
                        else:
                            self.adb.launch_game()
                            self.nav.sleep(10.0)
                    except StopRequested:
                        logger.info("定时调度已按用户请求停止。")
                        return
                    except Exception as relog_e:
                        logger.warning("[顶号重登] 重启游戏过程异常，下轮继续重试: %s", relog_e)
                    finally:
                        setattr(self.nav, "_preempt_inhibited", prev_inh_wd)
                        setattr(self.nav, "_skip_inhibited", prev_skip_wd)
                        self.nav._last_change_ts = time.time()
                except Exception as wd_e:
                    logger.exception("[武道大会抢占] 24h调度执行武道大会淘汰赛蹲守异常: %s", wd_e)
                continue
            except ClanWarPreemptError as cw_exc:
                cw_started = datetime.now(timezone(timedelta(hours=8)))
                try:
                    self.prepare()
                    cw_res = self._execute_preempted_clan_war(str(cw_exc))
                    rec = self.history.append_run(
                        mode="24h周六/日20点家族战优先抢占",
                        started_at=cw_started,
                        finished_at=datetime.now(timezone(timedelta(hours=8))),
                        results=[cw_res],
                        resources_before={},
                        resources_after=self._safe_read_resources(),
                    )
                    if self._on_history_saved:
                        try:
                            self._on_history_saved(rec)
                        except Exception:
                            pass
                except SkipTaskRequested:
                    self._clear_skip_signal()
                except StopRequested:
                    logger.info("定时调度已按用户请求停止。")
                    return
                except KickedOfflineError:
                    logger.warning("[顶号重登] 家族战抢占期间检测到顶号，将休眠 %d 分钟后自动重登...", kicked_min)
                    prev_inh_cw = bool(getattr(self.nav, "_preempt_inhibited", False))
                    prev_skip_cw = bool(getattr(self.nav, "_skip_inhibited", False))
                    setattr(self.nav, "_preempt_inhibited", True)
                    setattr(self.nav, "_skip_inhibited", True)
                    try:
                        self.nav.sleep(kicked_min * 60)
                        self.nav._last_change_ts = time.time()
                        self.adb.force_stop_game()
                        self.nav.sleep(3.0)
                        if hasattr(self.nav, "boot_game_to_home"):
                            self.nav.boot_game_to_home(max_wait_sec=150.0, launch_if_needed=True)
                        else:
                            self.adb.launch_game()
                            self.nav.sleep(10.0)
                    except StopRequested:
                        logger.info("定时调度已按用户请求停止。")
                        return
                    except Exception as relog_e:
                        logger.warning("[顶号重登] 重启游戏过程异常，下轮继续重试: %s", relog_e)
                    finally:
                        setattr(self.nav, "_preempt_inhibited", prev_inh_cw)
                        setattr(self.nav, "_skip_inhibited", prev_skip_cw)
                        self.nav._last_change_ts = time.time()
                except Exception as cw_e:
                    logger.exception("[家族战抢占] 24h调度执行家族战异常: %s", cw_e)
                continue
            except KickedOfflineError:
                logger.warning("[顶号重登] 检测到顶号，将休眠 %d 分钟后自动重登...", kicked_min)
                prev_inh_kick = bool(getattr(self.nav, "_preempt_inhibited", False))
                prev_skip_kick = bool(getattr(self.nav, "_skip_inhibited", False))
                setattr(self.nav, "_preempt_inhibited", True)
                setattr(self.nav, "_skip_inhibited", True)
                try:
                    self.nav.sleep(kicked_min * 60)
                    self.nav._last_change_ts = time.time()
                    self.adb.force_stop_game()
                    self.nav.sleep(3.0)
                    if hasattr(self.nav, "boot_game_to_home"):
                        self.nav.boot_game_to_home(max_wait_sec=150.0, launch_if_needed=True)
                    else:
                        self.adb.launch_game()
                        self.nav.sleep(10.0)
                except StopRequested:
                    logger.info("定时调度已按用户请求停止。")
                    return
                except Exception as relog_e:
                    logger.warning("[顶号重登] 重启游戏过程异常，下轮继续重试: %s", relog_e)
                finally:
                    setattr(self.nav, "_preempt_inhibited", prev_inh_kick)
                    setattr(self.nav, "_skip_inhibited", prev_skip_kick)
                    self.nav._last_change_ts = time.time()
                continue
            except SkipTaskRequested:
                self._clear_skip_signal()
                continue
            except StopRequested:
                logger.info("定时调度已按用户请求停止。")
                return
            except LicenseError:
                raise
            except Exception as e:
                logger.exception("[定时调度] 本轮巡检出现异常，将在下个周期自动重试: %s", e)
                prev_skip_err = bool(getattr(self.nav, "_skip_inhibited", False))
                setattr(self.nav, "_skip_inhibited", True)
                try:
                    self.nav.sleep(min(60.0, poll_min * 60))
                except StopRequested:
                    logger.info("定时调度已按用户请求停止。")
                    return
                except ClanWarPreemptError:
                    continue
                finally:
                    setattr(self.nav, "_skip_inhibited", prev_skip_err)
                    self.nav._last_change_ts = time.time()

    @staticmethod
    def _log_summary(
        results: List[TaskResult],
        res_before: Optional[Dict[str, str]] = None,
        res_after: Optional[Dict[str, str]] = None,
    ) -> None:
        ok = sum(1 for r in results if r.status == "ok")
        partial = sum(1 for r in results if r.status == "partial")
        skip = sum(1 for r in results if r.status == "skipped")
        err = sum(1 for r in results if r.status == "error")
        logger.info("================ 本轮日常执行汇总 ================")
        logger.info("成功: %d | 部分完成: %d | 跳过: %d | 异常: %d", ok, partial, skip, err)
        if res_before or res_after:
            rb, ra = res_before or {}, res_after or {}
            parts = [
                f"{k}: {rb.get(k, '?')} → {ra.get(k, '?')}" if rb.get(k) != ra.get(k) else f"{k}: {ra.get(k, '?')}"
                for k in ("饭团", "忍币", "勾玉")
                if rb.get(k) or ra.get(k)
            ]
            if parts:
                logger.info("资源快照: %s", " | ".join(parts))
        for r in results:
            logger.info("  [%s] %s (%.1fs) -> %s", r.status.upper(), r.name, r.duration_sec, r.summary)
        logger.info("==================================================")
