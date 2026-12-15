"""Task orchestrator, execution statistics, and 24/7 daemon scheduler."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Dict, List, Optional, Type

import numpy as np

from nmd3.core.adb_client import AdbClient
from nmd3.core.history import HistoryStore
from nmd3.core.navigator import GameNavigator, KickedOfflineError, StopRequested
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
from nmd3.tasks.clan import ClanDailyTask
from nmd3.tasks.duel_arena import ArenaDailyTask, Mode3v3Task
from nmd3.tasks.region_hangup import RegionHangupTask
from nmd3.tasks.shop_summon import (
    BountyShopBooksTask,
    MaotaiGiftTask,
    MysteryShopTask,
    ShenlongContractTask,
    ShopAllInOneTask,
    SummonFreeTask,
)
from nmd3.tasks.village_trial import VillageTrialTask
from nmd3.tasks.weekend_events import WeekendEventTask

logger = logging.getLogger("nmd3.runner")

# Optimal execution order (ALL same-entrance hubs grouped contiguously for single-entry seamless handoff!):
# 1. Mail / Sign-in / Friends -> 2. Shop (1 visit) -> 3. Summon (1 visit) ->
# 4. Cabin & Patrol -> 5. Clan (1 visit) ->
# 6. Assembly Hub (1 seamless visit: Bounty -> Village Trial -> Workshop -> Snow Realm -> Weekend!) ->
# 7. Duel Hub (1 seamless visit: Arena -> 3V3 rewards!) ->
# 8. Limited Events / Redeem -> 9. Rank Daily Quests & Prestige -> Battle Pass (1 visit: Daily+Monthly+Rewards!) ->
# 10. Chat Hub (1 seamless visit: Private Pouches & Clan Envelopes -> Region Hangup!) -> Tail SS+ Camp!
TASK_CLASSES: List[Type[BaseTask]] = [
    MailClaimTask,
    DailySignInTask,
    FriendRiceBallTask,
    ShopAllInOneTask,
    MaotaiGiftTask,
    SummonFreeTask,
    NinjaCabinTrainingTask,
    BeastPatrolTask,
    ClanDailyTask,
    BountyDailyTask,
    VillageTrialTask,
    WorkshopDailyTask,
    SnowRealmEventTask,
    WeekendEventTask,
    ArenaDailyTask,
    Mode3v3Task,
    LimitedEventTask,
    RedeemCodeTask,
    RankPrestigeTask,
    BattlePassTask,
    RedDotSweepTask,
    RegionHangupTask,
    CallBountyCampTask,
]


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
    ):
        self.cfg = cfg
        self.base_dir = Path(base_dir)
        self.templates_dir = self.base_dir / "assets" / "templates"
        self.log_dir = self.base_dir / cfg.get("logging", {}).get("log_dir", "logs")
        self.history = HistoryStore(self.log_dir)
        self.adb = AdbClient(cfg.get("emulator", {}), cfg.get("safety", {}))
        self.vision = VisionEngine(self.templates_dir)
        self.nav = GameNavigator(
            self.adb,
            self.vision,
            cfg,
            stop_check=stop_check,
            pause_check=pause_check,
            on_screenshot=on_screenshot,
        )
        # Keep screenshot/error logs inside project log_dir regardless of working directory
        self.nav.log_dir = self.log_dir
        self._on_task_update = on_task_update
        self._on_history_saved = on_history_saved

    def _notify(self, task_id: str, status: str, summary: str) -> None:
        if self._on_task_update:
            try:
                self._on_task_update(task_id, status, summary)
            except Exception:
                pass

    def prepare(self) -> None:
        serial = self.adb.connect()
        logger.info("已连接到雷电模拟器: %s", serial)
        if self.cfg.get("emulator", {}).get("auto_launch_game", True):
            if not self.adb.is_game_foreground():
                self.adb.launch_game()
                self.nav.sleep(4.0)
            else:
                self.nav._last_fg_check_ts = time.time()
        self.nav.return_home(max_steps=8)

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

    def run_once(self, only_task_ids: Optional[List[str]] = None, mode_label: Optional[str] = None) -> List[TaskResult]:
        started_at = datetime.now()
        self.prepare()
        setattr(self.nav, "_cd_books_verified_in_run", False)
        res_before = self._safe_read_resources()
        results: List[TaskResult] = []
        target_set = set(only_task_ids) if only_task_ids else None
        mode = mode_label or ("单模块调试" if target_set else "一键执行日常")

        try:
            sq_cfg = self.cfg.get("squad", {})
            default_slot = int(sq_cfg.get("default_slot", 0)) if bool(sq_cfg.get("enabled", False)) else 0
            if target_set is None and default_slot > 0:
                self.nav.switch_squad_preset(default_slot)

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
                ordered_classes = list(TASK_CLASSES)

            task_instances = [cls(self.nav, self.cfg) for cls in ordered_classes]
            force_single = target_set is not None and len(ordered_classes) == 1

            for idx, (cls, task) in enumerate(zip(ordered_classes, task_instances)):
                self.nav.check_control()
                # Seamless single-entry hub handoff: if the next enabled task shares the exact same hub_key
                # (e.g. 集会所 / 决斗场 / 聊天) and doesn't need a Home-screen squad switch, keep the hub open!
                task.stay_in_hub = False
                if task.hub_key and not force_single:
                    for nxt in task_instances[idx + 1 :]:
                        if nxt.is_enabled():
                            if nxt.hub_key == task.hub_key and nxt.required_squad_slot() <= 0:
                                task.stay_in_hub = True
                            break

                self._notify(cls.task_id, "running", "执行中...")
                # If user explicitly asked for a single task via CLI, force-run it through execute() so drift recovery applies!
                try:
                    res = task.execute(force=force_single)
                except (StopRequested, KickedOfflineError):
                    raise
                except Exception as exc:
                    logger.exception("[全局容错] 模块 %s 出现未捕获异常，强制跳出并继续执行下一模块: %s", cls.task_id, exc)
                    try:
                        self.nav.return_home(max_steps=10)
                    except Exception:
                        pass
                    res = TaskResult(task.display_name, "error", f"未捕获异常已安全跳出: {exc}")
                results.append(res)
                self._notify(cls.task_id, res.status, res.summary)
        finally:
            try:
                sq_cfg = self.cfg.get("squad", {})
                default_slot = int(sq_cfg.get("default_slot", 0)) if bool(sq_cfg.get("enabled", False)) else 0
                if target_set is None and default_slot > 0:
                    self.nav.switch_squad_preset(default_slot)
                self.nav.return_home(max_steps=5)
            except Exception:
                pass
            res_after = self._safe_read_resources()
            self.adb.close_shell()
            if results:
                rec = self.history.append_run(
                    mode=mode,
                    started_at=started_at,
                    finished_at=datetime.now(),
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
        return results

    def run_daemon(self) -> None:
        """24/7 unattended mode: full run at start & after daily 5:05 reset + periodic patrol/cabin checks."""
        sched = self.cfg.get("schedule", {})
        poll_min = max(5, int(sched.get("daemon_poll_minutes", 15)))
        reset_h = int(sched.get("daily_reset_hour", 5))
        reset_m = int(sched.get("daily_reset_minute", 5))
        kicked_min = max(5, int(self.cfg.get("safety", {}).get("kicked_relogin_minutes", 60)))

        last_full_day: Optional[str] = None
        poll_cycle = 0
        logger.info("启动 24小时无人值守定时模式 (每 %d 分钟智能红点巡检，每日 %02d:%02d 全量重置)", poll_min, reset_h, reset_m)

        while True:
            self.nav.check_control()
            now = datetime.now()
            effective_day = (now - timedelta(hours=reset_h, minutes=reset_m)).strftime("%Y-%m-%d")

            try:
                if last_full_day != effective_day:
                    logger.info("[定时调度] 开始新一轮全量日常任务 (游戏日: %s)", effective_day)
                    self.run_once(mode_label="24h定时全量")
                    last_full_day = effective_day
                    poll_cycle = 0
                else:
                    poll_cycle += 1
                    self.prepare()
                    home_img = self.nav.capture(check_drift=False)
                    sweeper = RedDotSweepTask(self.nav, self.cfg)
                    active_dots = sweeper.detect_home_red_dots(home_img)
                    if active_dots:
                        dot_to_tasks = {"mail": "mail_claim", "chat": "red_dot_sweep", "patrol": "beast_patrol"}
                        run_ids = [dot_to_tasks[k] for k in active_dots if k in dot_to_tasks]
                        if run_ids:
                            logger.info("[智能红点巡检] 发现红点 %s，立即按需触发模块 %s...", active_dots, run_ids)
                            self.run_once(only_task_ids=run_ids, mode_label="24h红点巡检")
                    elif poll_cycle % 4 == 0:
                        logger.info("[定时调度] 定期复查忍者小屋碎片修炼...")
                        self.run_once(only_task_ids=["ninja_cabin_training"], mode_label="24h定时巡检")
                    else:
                        logger.info("[智能红点巡检] 主界面无新红点，本轮零打扰跳过。")
            except KickedOfflineError:
                logger.warning("[顶号重登] 检测到顶号，将休眠 %d 分钟后自动重登...", kicked_min)
                self.nav.sleep(kicked_min * 60)
                self.adb.force_stop_game()
                self.nav.sleep(3.0)
                self.adb.launch_game()
                self.nav.sleep(10.0)
                continue
            except StopRequested:
                logger.info("定时调度已按用户请求停止。")
                return
            except Exception as e:
                logger.exception("[定时调度] 本轮巡检出现异常，将在下个周期自动重试: %s", e)

            logger.info("[定时调度] 本轮完成，等待 %d 分钟后再次巡检...", poll_min)
            self.nav.sleep(poll_min * 60)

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
