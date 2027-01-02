"""Local HTTP + SSE backend bridge for the native .NET 8 Avalonia + SukiUI desktop client.

Security model:
  - Binds exclusively to 127.0.0.1 on an ephemeral port (port 0).
  - Generates a cryptographic per-session token (32 bytes URL-safe).
  - Every /api/* endpoint requires the token via `X-Session-Token` header or
    `?token=` query parameter, verified in constant time.
  - Reuses all core modules (`config`, `runner`, `license`, `updater`, `history`,
    `adb_client`, `gift_codes`, `module_harness`) with zero duplication.
"""

from __future__ import annotations

import copy
import hmac
import json
import logging
from logging.handlers import RotatingFileHandler
import os
import queue
import re
import secrets
import sys
import threading
import time
import urllib.parse
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from nmd3.core import version as app_version
from nmd3.core.cleanup import (
    auto_prune_runtime_artifacts,
    deep_clean_screenshots_and_cache,
    get_storage_stats,
)
from nmd3.core.config import (
    deep_merge,
    delete_preset,
    list_presets,
    load_config,
    load_preset,
    rename_preset,
    save_config,
    save_preset,
)
from nmd3.core.history import HistoryStore
from nmd3.core.instance_lock import AlreadyRunningError, InstanceLock
from nmd3.core.license import (
    LicenseError,
    LicenseStatus,
    format_device_code,
    get_license_manager,
    is_compiled_release,
)
from nmd3.core.module_harness import (
    MODULE_FRONT_PAGE,
    MODULE_OPTION_SPECS,
    MODULE_OPTION_WIDGETS,
    format_report_text,
    get_cfg_path,
    list_module_specs,
    load_history as load_test_history,
    record_user_verdict,
    run_module_test,
    spend_override_warnings,
)
from nmd3.core.navigator import StopRequested
from nmd3.core.runner import TASK_CLASSES, DailyRunner
from nmd3.core.squad import SQUAD_CHOICES, SUGGESTED_POSITIONS
from nmd3.core.task_progress import progress_state
from nmd3.core.updater import (
    check_for_update,
    download_update_zip,
    prepare_and_launch_hot_update,
)

logger = logging.getLogger("nmd3.ui_server")
CN_TZ = timezone(timedelta(hours=8))


def _to_beijing_dt(raw: str, *, already_beijing: bool = False) -> Optional[datetime]:
    s = str(raw or "").strip()
    if not s:
        return None
    try:
        parsed = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if parsed.tzinfo is not None:
            return parsed.astimezone(CN_TZ)
        if already_beijing:
            return parsed.replace(tzinfo=CN_TZ)
        return parsed.astimezone(CN_TZ)
    except Exception:
        return None


def _to_beijing_str(raw: str, *, already_beijing: bool = False) -> str:
    """Convert any stored ISO / 'YYYY-MM-DD HH:MM:SS' timestamp to Beijing Time (UTC+8)."""
    dt = _to_beijing_dt(raw, already_beijing=already_beijing)
    return dt.strftime("%Y-%m-%d %H:%M:%S") if dt is not None else str(raw or "").strip()


def _parse_last_cn_duration_sec(summary: str) -> Optional[int]:
    """Extract the last contiguous Chinese countdown duration in seconds (same grammar as BaseTask)."""
    matches = list(
        re.finditer(
            r"(?:(\d+)天)?\s*(?:(\d+)小时)?\s*(?:(\d+)分(?:钟)?)?\s*(?:(\d+)秒)?",
            str(summary or ""),
        )
    )
    vals: List[int] = []
    for m in matches:
        if not any(m.groups()):
            continue
        d, h, mi, sec = (int(x or 0) for x in m.groups())
        tot = d * 86400 + h * 3600 + mi * 60 + sec
        if tot > 0:
            vals.append(tot)
    return vals[-1] if vals else None


def _extract_live_timers(
    cp_days: Dict[str, Any],
    hist: List[Dict[str, Any]],
    bj_now: datetime,
) -> Dict[str, Dict[str, Any]]:
    """Compute exact UTC ready timestamps & Beijing ETA labels for countdown-driven tasks
    (Ninja Cabin training, Beast Patrol, Mimic Training point recovery) across recent days."""
    task_meta = {
        "ninja_cabin_training": "忍者小屋碎片修炼",
        "beast_patrol": "通灵兽巡逻(喂龙)",
        "mimic_training": "拟态特训(普通模式/卖β核心/领日常)",
    }
    name_to_tid = {cls.display_name: cls.task_id for cls in TASK_CLASSES}
    today_d = bj_now.date()
    day_keys = [
        (today_d - timedelta(days=offset)).isoformat()
        for offset in (0, 1, 2)
    ]

    latest: Dict[str, Tuple[datetime, str]] = {}
    if isinstance(cp_days, dict):
        for dk in day_keys:
            bucket = cp_days.get(dk)
            if not isinstance(bucket, dict):
                continue
            for tid in task_meta:
                rec = bucket.get(tid)
                if not isinstance(rec, dict) or rec.get("status") != "ok":
                    continue
                dt = _to_beijing_dt(str(rec.get("completed_at") or ""))
                if dt is None:
                    continue
                prev = latest.get(tid)
                if prev is None or dt > prev[0]:
                    latest[tid] = (dt, str(rec.get("summary") or ""))

    # Fallback: check recent history entries if a task completed/partially ran without checkpoint
    for run in (hist or [])[:12]:
        if not isinstance(run, dict):
            continue
        run_dt = _to_beijing_dt(
            str(run.get("finished_at") or run.get("started_at") or ""),
            already_beijing=(run.get("tz") == "UTC+8"),
        )
        if run_dt is None or (bj_now - run_dt).total_seconds() > 36 * 3600:
            continue
        for t in (run.get("tasks") or []):
            if not isinstance(t, dict) or t.get("status") not in ("ok", "partial"):
                continue
            tid = name_to_tid.get(str(t.get("name") or ""))
            if tid not in task_meta:
                continue
            s = str(t.get("summary") or "")
            if _parse_last_cn_duration_sec(s) is None:
                continue
            prev = latest.get(tid)
            if prev is None or run_dt > prev[0]:
                latest[tid] = (run_dt, s)

    out: Dict[str, Dict[str, Any]] = {}
    for tid, (rec_dt, summary) in latest.items():
        dur = _parse_last_cn_duration_sec(summary)
        entry: Dict[str, Any] = {
            "recorded_at_bj": rec_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "summary": summary[:160],
            "has_timer": dur is not None,
        }
        if dur is not None:
            ready_dt = rec_dt + timedelta(seconds=dur)
            entry["duration_sec"] = dur
            entry["ready_at_ts"] = ready_dt.timestamp()
            if ready_dt.date() == today_d:
                entry["ready_at_bj"] = ready_dt.strftime("%H:%M")
            elif ready_dt.date() == today_d + timedelta(days=1):
                entry["ready_at_bj"] = "明日 " + ready_dt.strftime("%H:%M")
            else:
                entry["ready_at_bj"] = ready_dt.strftime("%m-%d %H:%M")
        if tid == "ninja_cabin_training":
            m_n = re.search(r"继续修炼「([^」]+)」|领取「([^」]+)」", summary)
            if m_n:
                entry["target"] = m_n.group(1) or m_n.group(2) or ""
        elif tid == "beast_patrol":
            for loc in ("竹叶寨", "忍之谷", "忍村", "雾之湖", "雷王山", "云之国"):
                if f"派遣巡逻并核验: {loc}" in summary or f"改派至「{loc}」" in summary:
                    entry["location"] = loc
                    break
            else:
                for loc in ("竹叶寨", "忍之谷", "忍村", "雾之湖", "雷王山", "云之国"):
                    if loc in summary and "非夜间" not in summary:
                        entry["location"] = loc
                        break
        elif tid == "mimic_training":
            entry["cleared"] = ("特训点已清零" in summary)
            entry["reserved_morning"] = ("凌晨预留" in summary)
            m_rem = re.search(r"剩余特训点(\d)|已恢复至(\d)|凌晨预留(\d)个特训点", summary)
            if m_rem:
                entry["recorded_points"] = int(next(g for g in m_rem.groups() if g is not None))
            elif entry["cleared"]:
                entry["recorded_points"] = 0
        out[tid] = entry
    return out


def _get_wudao_calendar_info(bj_now: datetime) -> Dict[str, str]:
    """Read live-verified Wudao tournament phase from WudaoDahuiTask (no duplicated dates)."""
    from nmd3.tasks.parrot_parity import WudaoDahuiTask
    phase = str(WudaoDahuiTask.calendar_phase(bj_now) or "unknown")
    gday = (bj_now - timedelta(hours=5, minutes=5)).date().isoformat()
    next_hint = ""
    if gday < "2027-01-04":
        next_hint = "下组 天玑 1月4日-5日"
    elif gday < "2027-01-06":
        next_hint = "下组 天权 1月6日-7日"
    elif gday <= "2027-01-07":
        next_hint = "第27届 天权组进行中"
    return {"phase": phase, "next_hint": next_hint}

QUICK_TASKS: List[Dict[str, str]] = [
    {"id": "redeem_codes", "label": "兑换码 + 领邮", "sub": "拉取最新有效码并领邮", "icon": "gift"},
    {"id": "shop_all", "label": "商店一站式", "sub": "神龙 / 限购 / 神秘商店", "icon": "bag"},
    {"id": "summon_free", "label": "召唤一站式", "sub": "白银武库 / 咒印 / 签到", "icon": "sparkles"},
    {"id": "bounty_daily", "label": "悬赏一站式", "sub": "清满次数与 200 龙血", "icon": "scroll"},
    {"id": "call_bounty_camp", "label": "专蹲 SS+ 悬赏", "sub": "按星级自动筛抢召令", "icon": "flame"},
    {"id": "arena_daily", "label": "竞技场一站式", "sub": "排行 / 问答 / 周常跑图", "icon": "swords"},
    {"id": "clan_daily", "label": "家族一站式", "sub": "祈福 / 首领 / 备战 / 家族战", "icon": "castle"},
    {"id": "village_trial", "label": "忍村试炼扫荡", "sub": "按优先级扫荡最高层", "icon": "bolt"},
    {"id": "region_hangup", "label": "地区频道蹭车", "sub": "多目标满次自动停", "icon": "globe"},
    {"id": "weekend_event", "label": "周末活动", "sub": "自动识别并打满奖励", "icon": "trophy"},
    {"id": "mail_claim", "label": "邮件一键领", "sub": "一键读取并清空附件", "icon": "mail"},
    {"id": "red_dot_sweep", "label": "私聊钱袋 / 红包", "sub": "私聊祝福袋与家族红包", "icon": "coins"},
]


class _SSELogHandler(logging.Handler):
    def __init__(self, backend: "UIBackend"):
        super().__init__(level=logging.INFO)
        self._backend = backend
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
        fmt.converter = lambda ts: datetime.fromtimestamp(ts, CN_TZ).timetuple()
        self.setFormatter(fmt)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            lvl = record.levelname
            if lvl in ("WARNING", "ERROR", "CRITICAL"):
                tag = "ERROR" if lvl in ("ERROR", "CRITICAL") else "WARNING"
            elif any(k in msg for k in ("✓", "[OK]", "已全完成", "已完成", "成功")):
                tag = "SUCCESS"
            elif any(k in msg for k in ("①", "②", "③", "④", "▶ ", "开始执行模块")):
                tag = "STEP"
            else:
                tag = "INFO"
            self._backend.push_log(tag, msg)
        except Exception:
            pass


def _serialize_license_status(st: LicenseStatus, lm) -> Dict[str, Any]:
    rel = st.release
    return {
        "valid": bool(st.valid),
        "enforced": bool(st.enforced),
        "code": st.masked_code if st.code else "",
        "has_code": bool(st.code),
        "is_trial": bool(st.is_trial),
        "card_type": str(st.card_type or ""),
        "expires_at": st.expires_at,
        "expiry_text": st.expiry_text,
        "reason": str(st.reason or ""),
        "error_code": str(st.error_code or ""),
        "device_code": format_device_code(st.machine_id),
        "needs_online_verify": bool(st.needs_online_verify),
        "server_configured": bool(lm.server_url),
        "release": {
            "latest_version": str(rel.latest_version or app_version.APP_VERSION),
            "min_version": str(rel.min_version or app_version.APP_VERSION),
            "has_package": bool(rel.has_package),
            "release_notes": str(rel.release_notes or ""),
            "trial_minutes": int(rel.trial_minutes or 0),
            "rebind_cooldown_days": int(rel.rebind_cooldown_days or 0),
            "notice_text": str(rel.notice_text or ""),
        },
    }


class UIBackend:
    """Thread-safe local bridge for the native Avalonia SukiUI frontend."""

    def __init__(self, base_dir: Path, config_path: Optional[Path] = None, presets_dir: Optional[Path] = None):
        self.base_dir = Path(base_dir).resolve()
        self.config_path = Path(config_path) if config_path else (self.base_dir / "config.yaml")
        self.presets_dir = Path(presets_dir) if presets_dir else (self.base_dir / "presets")
        self.session_token = secrets.token_urlsafe(32)

        self._lock = threading.RLock()
        self.cfg: Dict[str, Any] = load_config(self.config_path)
        self.log_dir = self.base_dir / self.cfg.get("logging", {}).get("log_dir", "logs")
        self.history_store = HistoryStore(self.log_dir)

        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        self.skip_event = threading.Event()
        self._preskip_task_ids: Set[str] = set()
        self._running_task_id: str = ""
        self._running_task_name: str = ""
        self._running_task_summary: str = ""
        self._run_started_at: Optional[float] = None
        self._task_started_at: Optional[float] = None
        self.worker_thread: Optional[threading.Thread] = None
        self._run_lock: Optional[InstanceLock] = None
        self._probe_running = False
        self._test_running = False
        self._update_running = False
        self._active_mode: str = ""

        self._task_states: Dict[str, Dict[str, str]] = {
            cls.task_id: {"state": "idle", "label": "待运行", "summary": ""}
            for cls in TASK_CLASSES
        }
        self._quick_states: Dict[str, str] = {}
        self._banner: Dict[str, str] = {
            "status": "idle",
            "title": "就绪 · 点击上方「一键日常」或任一快捷作战卡启动",
            "detail": "按游戏大厅同入口自动串联，已完成项秒退，运行中可点击右侧进度随时跳过单项。",
        }
        self._conn_badge: Dict[str, str] = {"state": "idle", "text": "待连接"}

        self._preview_lock = threading.Lock()
        self._preview_jpeg: Optional[bytes] = None
        self._preview_seq: int = 0
        self._last_preview_ts: float = 0.0

        self._sse_lock = threading.Lock()
        self._sse_clients: Set[queue.Queue] = set()
        self._log_ring: List[Dict[str, Any]] = []
        self._log_seq: int = 0
        self._log_handler: Optional[_SSELogHandler] = None
        self._file_log_handler: Optional[logging.Handler] = None
        self._shutdown_cb: Optional[Any] = None
        self._attach_log_handler()
        if bool((self.cfg.get("logging", {}) or {}).get("auto_clean_screenshots", True)):
            threading.Thread(
                target=self._startup_auto_prune,
                name="nmd3-auto-prune",
                daemon=True,
            ).start()

    def _startup_auto_prune(self) -> None:
        try:
            res = auto_prune_runtime_artifacts(self.log_dir)
            if res.get("removed", 0) > 0:
                logger.info(
                    "[启动自动清理] 已自动清理 %d 个过期截图/旧日志，释放 %.2f MB 空间",
                    res["removed"], res["freed_mb"],
                )
                self.broadcast("dashboard_stats", self.get_dashboard_stats())
        except Exception:
            pass

    @staticmethod
    def _current_game_day() -> str:
        bj = datetime.now(timezone(timedelta(hours=8)))
        return (bj - timedelta(hours=5)).date().isoformat()

    def _checkpoint_path(self) -> Path:
        raw = str(((self.cfg.get("safety", {}) or {}).get("checkpoint_path") or "")).strip()
        if raw and raw != "logs/checkpoint.json":
            p = Path(raw)
            return p if p.is_absolute() else (self.base_dir / p)
        return self.log_dir / "checkpoint.json"

    def get_dashboard_stats(self) -> Dict[str, Any]:
        hist = self.history_store.load_all()
        cn_today = datetime.now(CN_TZ).date().isoformat()
        game_day = self._current_game_day()
        today_runs = []
        for r in hist:
            if not isinstance(r, dict):
                continue
            bj_start = _to_beijing_str(str(r.get("started_at", "")), already_beijing=(r.get("tz") == "UTC+8"))
            if bj_start.startswith(cn_today):
                today_runs.append(r)
        today_ok = sum(int((r.get("stats") or {}).get("ok", 0)) for r in today_runs)

        # HistoryStore stores newest-first (records.insert(0, record)), so hist[0] is the latest run!
        last_run = hist[0] if hist else None
        last_res_delta = "-"
        last_resources: Dict[str, Any] = {}
        last_resources_before: Dict[str, Any] = {}
        last_run_at_bj = ""
        if isinstance(last_run, dict):
            rb = last_run.get("resources_before") or {}
            ra = last_run.get("resources_after") or {}
            last_res_delta = self.history_store.format_resource_delta(rb, ra)
            last_resources_before = dict(rb)
            last_resources = {**rb, **{k: v for k, v in ra.items() if v not in (None, "", "?")}}
            last_run_at_bj = _to_beijing_str(
                str(last_run.get("started_at", "")),
                already_beijing=(last_run.get("tz") == "UTC+8"),
            )

        name_to_tid = {cls.display_name: cls.task_id for cls in TASK_CLASSES}
        today_task_durations: Dict[str, float] = {}
        for r in reversed(today_runs):
            for t in (r.get("tasks") or []):
                if not isinstance(t, dict):
                    continue
                tname = str(t.get("name") or "")
                tid = name_to_tid.get(tname)
                if tid and t.get("status") == "ok":
                    try:
                        today_task_durations[tid] = float(t.get("duration_sec") or 0.0)
                    except (TypeError, ValueError):
                        pass

        completed_ids: List[str] = []
        schedule_records: Dict[str, Dict[str, str]] = {}
        cp_days: Dict[str, Any] = {}
        cp_path = self._checkpoint_path()
        if cp_path.is_file():
            try:
                cp_data = json.loads(cp_path.read_text(encoding="utf-8"))
                days = cp_data.get("days") if isinstance(cp_data, dict) else {}
                if isinstance(days, dict):
                    cp_days = days
                    bucket = days.get(game_day) or days.get(cn_today) or {}
                    if isinstance(bucket, dict):
                        completed_ids = sorted(
                            tid for tid, rec in bucket.items()
                            if not str(tid).startswith("_") and isinstance(rec, dict) and rec.get("status") == "ok"
                        )
                    # Merge game_day and cn_today buckets so _clan_war_done (keyed by cn_today) is always included!
                    for dk in dict.fromkeys((game_day, cn_today)):
                        b = days.get(dk)
                        if not isinstance(b, dict):
                            continue
                        for tid, rec in b.items():
                            if isinstance(rec, dict) and rec.get("status") == "ok" and tid not in schedule_records:
                                schedule_records[str(tid)] = {
                                    "completed_at": _to_beijing_str(str(rec.get("completed_at") or "")),
                                    "summary": str(rec.get("summary") or "")[:120],
                                }
            except Exception:
                pass

        bj_now = datetime.now(CN_TZ)
        live_timers = _extract_live_timers(cp_days, hist, bj_now)
        wudao_calendar = _get_wudao_calendar_info(bj_now)

        return {
            "total_runs": len(hist),
            "today_runs": len(today_runs),
            "today_ok_modules": today_ok,
            "game_day": game_day,
            "today_completed_ids": completed_ids,
            "today_schedule_records": schedule_records,
            "live_timers": live_timers,
            "wudao_calendar": wudao_calendar,
            "today_task_durations": today_task_durations,
            "last_run_at": last_run_at_bj,
            "last_run_duration": float(last_run.get("duration_sec", 0.0)) if isinstance(last_run, dict) else 0.0,
            "last_run_mode": str(last_run.get("mode", "")) if isinstance(last_run, dict) else "",
            "last_resource_delta": last_res_delta,
            "last_resources": last_resources,
            "last_resources_before": last_resources_before,
            "storage": get_storage_stats(self.log_dir),
        }

    def _attach_log_handler(self) -> None:
        root_logger = logging.getLogger("nmd3")
        if root_logger.level == logging.NOTSET or root_logger.level > logging.INFO:
            root_logger.setLevel(logging.INFO)
        handler = _SSELogHandler(self)
        root_logger.addHandler(handler)
        self._log_handler = handler
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            log_file = self.log_dir / "gui.log"
            fh = RotatingFileHandler(
                str(log_file),
                maxBytes=5 * 1024 * 1024,
                backupCount=3,
                encoding="utf-8",
            )
            fh.setLevel(logging.INFO)
            fmt = logging.Formatter(
                "%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
            fmt.converter = lambda ts: datetime.fromtimestamp(ts, CN_TZ).timetuple()
            fh.setFormatter(fmt)
            root_logger.addHandler(fh)
            self._file_log_handler = fh
        except Exception:
            self._file_log_handler = None

    def detach_log_handler(self) -> None:
        root_logger = logging.getLogger("nmd3")
        if self._log_handler is not None:
            try:
                root_logger.removeHandler(self._log_handler)
            except Exception:
                pass
            self._log_handler = None
        if self._file_log_handler is not None:
            try:
                root_logger.removeHandler(self._file_log_handler)
                self._file_log_handler.close()
            except Exception:
                pass
            self._file_log_handler = None

    def set_shutdown_callback(self, cb) -> None:
        self._shutdown_cb = cb

    def verify_token(self, token: str) -> bool:
        return bool(token) and hmac.compare_digest(str(token), self.session_token)

    def subscribe_sse(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=256)
        with self._sse_lock:
            self._sse_clients.add(q)
        return q

    def unsubscribe_sse(self, q: queue.Queue) -> None:
        with self._sse_lock:
            self._sse_clients.discard(q)

    def broadcast(self, event: str, data: Any) -> None:
        payload = f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
        dead = []
        with self._sse_lock:
            for q in list(self._sse_clients):
                try:
                    q.put_nowait(payload)
                except queue.Full:
                    try:
                        q.get_nowait()
                        q.put_nowait(payload)
                    except Exception:
                        dead.append(q)
            for q in dead:
                self._sse_clients.discard(q)

    def push_log(self, tag: str, line: str) -> None:
        with self._lock:
            self._log_seq += 1
            entry = {"seq": self._log_seq, "tag": tag, "text": line}
            self._log_ring.append(entry)
            if len(self._log_ring) > 1500:
                self._log_ring = self._log_ring[-1200:]
        self.broadcast("log", entry)

    def update_preview(self, bgr: np.ndarray) -> None:
        now = time.monotonic()
        if now - self._last_preview_ts < 0.14:
            return
        self._last_preview_ts = now
        try:
            h, w = bgr.shape[:2]
            if w > 640:
                scale = 640.0 / float(w)
                frame = cv2.resize(bgr, (640, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
            else:
                frame = bgr
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if not ok:
                return
            with self._preview_lock:
                self._preview_jpeg = buf.tobytes()
                self._preview_seq += 1
                seq = self._preview_seq
            self.broadcast("preview", {"seq": seq})
        except Exception:
            pass

    def get_preview_jpeg(self) -> Tuple[Optional[bytes], int]:
        with self._preview_lock:
            return self._preview_jpeg, self._preview_seq

    def is_running(self) -> bool:
        return bool(self.worker_thread is not None and self.worker_thread.is_alive())

    def get_bootstrap(self) -> Dict[str, Any]:
        lm = get_license_manager()
        st = lm.check_local()
        tasks = [
            {"task_id": cls.task_id, "display_name": cls.display_name, "hub_key": str(getattr(cls, "hub_key", "") or "")}
            for cls in TASK_CLASSES
        ]
        with self._lock:
            cfg_copy = copy.deepcopy(self.cfg)
            task_states = copy.deepcopy(self._task_states)
            quick_states = dict(self._quick_states)
            banner = dict(self._banner)
            conn_badge = dict(self._conn_badge)
            logs = list(self._log_ring[-250:])

        stats_summary = self.get_dashboard_stats()

        return {
            "app_version": app_version.APP_VERSION,
            "is_compiled": is_compiled_release(),
            "hide_dev_tabs": bool(getattr(app_version, "HIDE_DEV_TABS", False)),
            "cfg": cfg_copy,
            "tasks": tasks,
            "quick_tasks": QUICK_TASKS,
            "squad_choices": SQUAD_CHOICES,
            "suggested_positions": SUGGESTED_POSITIONS,
            "presets": list_presets(self.presets_dir),
            "license": _serialize_license_status(st, lm),
            "runtime": {
                "running": self.is_running(),
                "paused": self.pause_event.is_set(),
                "mode": self._active_mode,
                "running_task_id": self._running_task_id,
                "running_task_name": self._running_task_name,
                "running_task_summary": self._running_task_summary,
                "run_started_at": self._run_started_at,
                "task_started_at": self._task_started_at,
                "task_states": task_states,
                "quick_states": quick_states,
                "banner": banner,
                "conn_badge": conn_badge,
                "preview_seq": self._preview_seq,
                "probe_running": self._probe_running,
                "test_running": self._test_running,
            },
            "stats_summary": stats_summary,
            "logs": logs,
        }

    def save_cfg(self, new_cfg: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(new_cfg, dict):
            raise ValueError("配置必须是 JSON 对象")
        with self._lock:
            merged = deep_merge(self.cfg, new_cfg)
            self._sync_derived_cfg(merged)
            save_config(merged, self.config_path)
            self.cfg = load_config(self.config_path)
            self.log_dir = self.base_dir / self.cfg.get("logging", {}).get("log_dir", "logs")
            self.history_store = HistoryStore(self.log_dir)
            result = copy.deepcopy(self.cfg)
        logger.info("配置已保存到 %s", self.config_path)
        self.broadcast("config_saved", {"ok": True})
        return result

    @staticmethod
    def _sync_derived_cfg(cfg: Dict[str, Any]) -> None:
        b = (cfg.get("assembly") or {}).get("bounty")
        if isinstance(b, dict):
            lo = max(1, min(6, int(b.get("ss_plus_min_star", 1) or 1)))
            hi = max(lo, min(6, int(b.get("ss_plus_max_star", 5) or 5)))
            b["ss_plus_min_star"] = lo
            b["ss_plus_max_star"] = hi
            b["ss_plus_allowed_stars"] = list(range(lo, hi + 1))

        we = (cfg.get("assembly") or {}).get("weekend_events")
        if isinstance(we, dict) and we.get("enabled"):
            we["auto_play_matches"] = True
            we["max_matches"] = max(9, int(we.get("max_matches", 9) or 9))

        snow_asm = (cfg.get("assembly") or {}).get("snow_realm_event")
        snow_p = (cfg.get("parity") or {}).get("snow_realm_daily")
        if isinstance(snow_asm, dict) and isinstance(snow_p, dict):
            modes = snow_p.get("modes") if isinstance(snow_p.get("modes"), list) else []
            snow_p["enabled"] = bool(snow_asm.get("enabled") and modes)
            if snow_p["enabled"]:
                snow_p["auto_combat"] = True
                snow_p["max_matches_per_mode"] = max(10, int(snow_p.get("max_matches_per_mode", 0) or 0))
            mlim_s = str(((cfg.get("parrot") or {}).get("snow_detail") or {}).get("multi_limit", "限时90分钟") or "限时90分钟")
            m = re.search(r"(\d+)", mlim_s)
            if m:
                snow_p["max_total_minutes"] = max(10, min(180, int(m.group(1))))

        reg = cfg.get("region")
        if isinstance(reg, dict):
            s_cfgs = reg.get("seasonal_configs") or {}
            s_flags = reg.setdefault("seasonal_events", {})
            for ev in ("镜界百器", "异鬼活动", "拟态特训", "天权演武", "幽狱永镇", "海音长鸣"):
                if isinstance(s_cfgs.get(ev), dict):
                    s_flags[ev] = bool(s_cfgs[ev].get("enabled", False))

    def preset_save(self, name: str, cfg_payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        clean = str(name or "").strip()
        if not clean:
            raise ValueError("模板名称不能为空")
        if isinstance(cfg_payload, dict):
            self.save_cfg(cfg_payload)
        with self._lock:
            save_preset(self.cfg, self.presets_dir, clean)
        return {"presets": list_presets(self.presets_dir), "active": clean}

    def preset_load(self, name: str) -> Dict[str, Any]:
        if self.is_running() or self._probe_running or self._test_running:
            raise RuntimeError("请先停止当前运行中的任务再切换配置模板")
        loaded = load_preset(self.presets_dir, str(name or "").strip())
        with self._lock:
            save_config(loaded, self.config_path)
            self.cfg = load_config(self.config_path)
            self.log_dir = self.base_dir / self.cfg.get("logging", {}).get("log_dir", "logs")
            self.history_store = HistoryStore(self.log_dir)
            cfg_copy = copy.deepcopy(self.cfg)
        logger.info("已加载配置模板「%s」", name)
        return {"cfg": cfg_copy, "presets": list_presets(self.presets_dir), "active": name}

    def preset_rename(self, old_name: str, new_name: str) -> Dict[str, Any]:
        renamed = rename_preset(self.presets_dir, str(old_name or "").strip(), str(new_name or "").strip())
        if not renamed:
            raise ValueError("重命名失败：目标名称无效或已存在")
        return {"presets": list_presets(self.presets_dir), "active": renamed}

    def preset_delete(self, name: str) -> Dict[str, Any]:
        if not delete_preset(self.presets_dir, str(name or "").strip()):
            raise ValueError("模板不存在")
        return {"presets": list_presets(self.presets_dir)}

    def _is_task_preskipped(self, task_id: str) -> bool:
        with self._lock:
            return task_id in self._preskip_task_ids

    def _set_banner(self, status: str, title: str, detail: str) -> None:
        with self._lock:
            self._banner = {"status": status, "title": title, "detail": detail}
        self.broadcast("banner", self._banner)

    def _set_conn_badge(self, state: str, text: str) -> None:
        with self._lock:
            self._conn_badge = {"state": state, "text": text}
        self.broadcast("conn_badge", self._conn_badge)

    def _on_task_update(self, task_id: str, status: str, summary: str) -> None:
        display_state = progress_state(task_id, status, summary)
        label_map = {
            "running": "执行中", "ok": "已完成", "partial": "未完成",
            "skipped": "已跳过", "error": "异常", "completed": "今日已完成",
            "checked": "已巡检", "waiting": "等待复查",
        }
        lbl = label_map.get(display_state, "待运行")
        disp_name = next((cls.display_name for cls in TASK_CLASSES if cls.task_id == task_id), task_id)
        with self._lock:
            self._task_states[task_id] = {"state": display_state, "label": lbl, "summary": summary or ""}
            if status == "running":
                if self._running_task_id != task_id:
                    self._task_started_at = time.time()
                self._running_task_id = task_id
                self._running_task_name = disp_name
                self._running_task_summary = summary or ""
            elif self._running_task_id == task_id:
                self._running_task_id = ""
                self._running_task_name = ""
                self._running_task_summary = ""
                self._task_started_at = None
            if any(q["id"] == task_id for q in QUICK_TASKS):
                self._quick_states[task_id] = status
            cur_tid = self._running_task_id
            cur_tname = self._running_task_name
            cur_ts = self._task_started_at
        self.broadcast("task_update", {
            "task_id": task_id, "state": display_state, "raw_status": status,
            "label": lbl, "summary": summary or "",
            "running_task_id": cur_tid,
            "running_task_name": cur_tname,
            "task_started_at": cur_ts,
        })
        q_item = next((q for q in QUICK_TASKS if q["id"] == task_id), None)
        if q_item:
            name = q_item["label"]
            if status == "running":
                self._set_banner("running", f"正在执行「{name}」", "正在自动扫描并完成模块闭环，详见右侧日志。")
            elif status == "ok":
                self._set_banner("ok", f"「{name}」已完成", summary or "已完成")
            elif status == "partial":
                self._set_banner("partial", f"「{name}」部分完成", summary or "")
            elif status == "error":
                self._set_banner("error", f"「{name}」执行异常", summary or "")

    def start_run(self, daemon: bool = False, only_task_ids: Optional[List[str]] = None,
                  cfg_payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if self.is_running() or self._probe_running or self._test_running:
            raise RuntimeError("当前已有任务、检测或单模块测试在运行，请先停止。")
        if isinstance(cfg_payload, dict):
            self.save_cfg(cfg_payload)

        lm = get_license_manager()
        if lm.enforced:
            st = lm.check_local()
            if not st.valid:
                raise PermissionError(st.reason or "软件未激活，请先输入邀请码")

        try:
            run_lock = InstanceLock(self.base_dir).acquire()
        except AlreadyRunningError as exc:
            raise RuntimeError(str(exc)) from exc

        run_cfg = copy.deepcopy(self.cfg)
        self.stop_event.clear()
        self.pause_event.clear()
        self.skip_event.clear()
        target_only = set(only_task_ids) if only_task_ids else None
        mode_name = "daemon" if daemon else ("single" if target_only else "once")

        with self._lock:
            self._run_lock = run_lock
            self._preskip_task_ids.clear()
            self._running_task_id = ""
            self._running_task_name = ""
            self._running_task_summary = ""
            self._run_started_at = time.time()
            self._task_started_at = None
            self._active_mode = mode_name
            for cls in TASK_CLASSES:
                tid = cls.task_id
                if target_only is not None and tid not in target_only:
                    self._task_states[tid] = {"state": "disabled", "label": "—", "summary": ""}
                else:
                    self._task_states[tid] = {"state": "pending", "label": "待运行", "summary": ""}
            for q in QUICK_TASKS:
                if target_only is None or q["id"] in target_only:
                    self._quick_states.pop(q["id"], None)
            started_ts = self._run_started_at

        if only_task_ids and len(only_task_ids) == 1:
            q_item = next((q for q in QUICK_TASKS if q["id"] == only_task_ids[0]), None)
            lbl = q_item["label"] if q_item else only_task_ids[0]
            self._set_banner("running", f"正在启动「{lbl}」", "正在连接模拟器并进入该一站式板块...")
        elif daemon:
            self._set_banner("running", "24h 智能托管运行中", "已启动无人值守巡检，按定时与冷却自动接管全部日常。")
        else:
            self._set_banner("running", "正在执行全量一键日常", "按同入口一站式顺序扫描并清理全部已勾选日常模块。")

        self._set_conn_badge("running", "运行中")
        self.broadcast("run_started", {
            "mode": mode_name,
            "run_started_at": started_ts,
            "only_task_ids": list(only_task_ids) if only_task_ids else None,
            "task_states": copy.deepcopy(self._task_states),
        })

        def _worker():
            run_results = []
            run_error = ""
            run_cancelled = False
            try:
                runner = DailyRunner(
                    run_cfg, self.base_dir,
                    stop_check=self.stop_event.is_set,
                    pause_check=self.pause_event.is_set,
                    on_task_update=self._on_task_update,
                    on_screenshot=self.update_preview,
                    on_history_saved=lambda rec: self.broadcast("history_saved", rec),
                    skip_check=self.skip_event.is_set,
                    consume_skip=self.skip_event.clear,
                    preskip_check=self._is_task_preskipped,
                )
                if daemon:
                    runner.run_daemon()
                else:
                    run_results = runner.run_once(only_task_ids=only_task_ids) or []
            except StopRequested:
                run_cancelled = True
                logger.info("已按用户请求安全停止。")
            except LicenseError as exc:
                run_error = str(exc)
                logger.warning("授权校验未通过: %s", exc)
            except Exception as exc:
                run_error = str(exc)
                logger.exception("运行异常: %s", exc)
            finally:
                with self._lock:
                    lock_ref = self._run_lock
                    self._run_lock = None
                    self._preskip_task_ids.clear()
                    self._running_task_id = ""
                    self._running_task_name = ""
                    self._running_task_summary = ""
                    self._run_started_at = None
                    self._task_started_at = None
                    self._active_mode = ""
                if lock_ref is not None:
                    try:
                        lock_ref.release()
                    except Exception:
                        pass
                self.pause_event.clear()
                self.skip_event.clear()

                summary_payload: Dict[str, Any] = {"ok": not run_error and not run_cancelled, "cancelled": run_cancelled, "error": run_error}
                if run_error:
                    self._set_conn_badge("error", "执行异常")
                    self._set_banner("error", "执行出现异常", run_error[:200])
                    summary_payload.update({"status": "error", "title": "执行异常", "detail": run_error[:200]})
                elif run_cancelled:
                    detail = "任务已按请求安全停止；已完成模块可在「战果历史」中查看。"
                    self._set_conn_badge("warn", "已停止")
                    self._set_banner("partial", "本轮日常已停止", detail)
                    summary_payload.update({"status": "partial", "title": "本轮日常已停止", "detail": detail})
                elif run_results:
                    if len(run_results) == 1:
                        r = run_results[0]
                        tid = only_task_ids[0] if (only_task_ids and len(only_task_ids) == 1) else ""
                        q_item = next((q for q in QUICK_TASKS if q["id"] == tid), None)
                        name = q_item["label"] if q_item else r.name
                        word = {"ok": "已完成", "partial": "部分完成", "skipped": "已跳过"}.get(r.status, "执行异常")
                        title = f"「{name}」{word} ({r.duration_sec:.1f}s)"
                        detail = r.summary or "已完成扫描与检查。"
                        b_st = "idle" if r.status == "skipped" else r.status
                        self._set_conn_badge("ok" if r.status == "ok" else ("warn" if r.status == "partial" else "idle"), f"{name} {word}")
                        self._set_banner(b_st, title, detail)
                        summary_payload.update({"status": b_st, "title": title, "detail": detail})
                    else:
                        ok_n = sum(1 for r in run_results if r.status == "ok")
                        part_n = sum(1 for r in run_results if r.status == "partial")
                        err_n = sum(1 for r in run_results if r.status == "error")
                        tot_sec = sum(r.duration_sec for r in run_results)
                        overall = "error" if err_n > 0 else ("partial" if part_n > 0 else "ok")
                        title = f"本轮日常已完成 ({tot_sec:.0f}s)"
                        detail = f"成功 {ok_n} 项 · 部分完成 {part_n} 项 · 异常 {err_n} 项"
                        self._set_conn_badge(overall, f"本轮完成 ({ok_n}成)")
                        self._set_banner(overall, title, detail)
                        summary_payload.update({"status": overall, "title": title, "detail": detail})
                else:
                    self._set_conn_badge("idle", "已就绪")
                    summary_payload.update({"status": "idle", "title": "已就绪", "detail": ""})
                self.broadcast("run_finished", summary_payload)
                self.broadcast("dashboard_stats", self.get_dashboard_stats())

        t = threading.Thread(target=_worker, name="nmd3-ui-runner", daemon=True)
        self.worker_thread = t
        t.start()
        return {"ok": True, "mode": mode_name}

    def toggle_pause(self) -> Dict[str, Any]:
        if not self.is_running():
            return {"paused": False}
        if self.pause_event.is_set():
            self.pause_event.clear()
            logger.info("已恢复执行。")
            paused = False
        else:
            self.pause_event.set()
            logger.info("已暂停执行，点击「继续」恢复。")
            paused = True
        self.broadcast("pause_changed", {"paused": paused})
        return {"paused": paused}

    def stop_run(self) -> Dict[str, Any]:
        self.stop_event.set()
        self.pause_event.clear()
        logger.warning("已发送停止信号，正在安全退出当前步骤...")
        self.broadcast("stopping", {"stopping": True})
        return {"ok": True}

    def skip_task(self, task_id: str) -> Dict[str, Any]:
        if not self.is_running():
            return {"ok": False, "reason": "当前未在运行"}
        disp = next((cls.display_name for cls in TASK_CLASSES if cls.task_id == task_id), task_id)
        with self._lock:
            cur_state = (self._task_states.get(task_id) or {}).get("state", "")
            is_current = (cur_state == "running" or task_id == self._running_task_id)
        if is_current:
            if not self.skip_event.is_set():
                self.skip_event.set()
                if self.pause_event.is_set():
                    self.pause_event.clear()
                    self.broadcast("pause_changed", {"paused": False})
                with self._lock:
                    self._task_states[task_id] = {"state": "skipping", "label": "跳过中...", "summary": "正在安全退回主界面"}
                self.broadcast("task_update", {
                    "task_id": task_id, "state": "skipping", "raw_status": "skipping",
                    "label": "跳过中...", "summary": "正在安全退回主界面", "running_task_id": self._running_task_id,
                })
                logger.warning("[手动跳过] 已请求跳过当前模块「%s」...", disp)
            return {"ok": True, "action": "skip_running"}
        if cur_state in ("pending", "preskipped"):
            with self._lock:
                if task_id in self._preskip_task_ids:
                    self._preskip_task_ids.remove(task_id)
                    preskipped = False
                    self._task_states[task_id] = {"state": "pending", "label": "待运行", "summary": ""}
                else:
                    self._preskip_task_ids.add(task_id)
                    preskipped = True
                    self._task_states[task_id] = {"state": "preskipped", "label": "将跳过", "summary": "已预设跳过（再点可撤销）"}
            self.broadcast("task_update", {
                "task_id": task_id,
                "state": "preskipped" if preskipped else "pending",
                "raw_status": "preskipped" if preskipped else "pending",
                "label": "将跳过" if preskipped else "待运行",
                "summary": "已预设跳过（再点可撤销）" if preskipped else "",
                "running_task_id": self._running_task_id,
            })
            return {"ok": True, "action": "preskip" if preskipped else "unskip", "preskipped": preskipped}
        return {"ok": False, "reason": "该模块当前不可跳过"}

    def probe_emulator(self) -> Dict[str, Any]:
        if self.is_running() or self._probe_running or self._test_running:
            raise RuntimeError("请先停止正在运行的任务再检测模拟器连接")
        self._probe_running = True
        probe_cfg = copy.deepcopy(self.cfg)
        try:
            from nmd3.core.adb_client import AdbClient
            with InstanceLock(self.base_dir):
                adb = AdbClient(probe_cfg.get("emulator", {}), probe_cfg.get("safety", {}))
                serial = adb.connect()
                adb._auto_detect_game_package()
                try:
                    frame = adb.screencap()
                    if frame is not None:
                        self.update_preview(frame)
                except Exception:
                    pass
            self._set_conn_badge("ok", f"{serial}")
            return {"ok": True, "serial": serial, "width": int(adb.actual_w), "height": int(adb.actual_h), "game_package": str(adb.game_package or "自动识别")}
        finally:
            self._probe_running = False

    def clean_screenshots(self) -> Dict[str, Any]:
        res = deep_clean_screenshots_and_cache(self.log_dir)
        stats = self.get_dashboard_stats()
        self.broadcast("dashboard_stats", stats)
        logger.info("已深度清理 %d 个无用截图与缓存文件，释放 %.2f MB 磁盘空间", res["removed"], res["freed_mb"])
        return {"ok": True, "removed": res["removed"], "freed_mb": res["freed_mb"], "stats_summary": stats}

    def reset_today_checkpoint(self) -> Dict[str, Any]:
        cp_path = self._checkpoint_path()
        cleared = 0
        if cp_path.is_file():
            try:
                data = json.loads(cp_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("days"), dict):
                    gday = self._current_game_day()
                    cn_today = datetime.now(CN_TZ).date().isoformat()
                    for dk in {gday, cn_today}:
                        bucket = data["days"].pop(dk, None)
                        if isinstance(bucket, dict):
                            cleared += len(bucket)
                    tmp = cp_path.with_suffix(".json.tmp")
                    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
                    os.replace(tmp, cp_path)
            except Exception as exc:
                raise RuntimeError(f"重置打卡记录失败: {exc}") from exc
        stats = self.get_dashboard_stats()
        self.broadcast("dashboard_stats", stats)
        logger.info("已重置今日打卡记录 (%d 项)，下次执行将重新全量巡检", cleared)
        return {"ok": True, "cleared": cleared, "stats_summary": stats}

    def clear_redeem_ledger(self) -> Dict[str, Any]:
        from nmd3.core.gift_codes import GiftCodeLedger
        return {"ok": True, "cleared": GiftCodeLedger(self.log_dir / "redeemed_codes.json").clear()}

    def open_folder(self, kind: str) -> Dict[str, Any]:
        target = self.log_dir / "rewards" if kind == "rewards" else self.log_dir
        target.mkdir(parents=True, exist_ok=True)
        if hasattr(os, "startfile"):
            os.startfile(str(target))
        return {"ok": True, "path": str(target)}

    def get_history(self) -> Dict[str, Any]:
        records = self.history_store.load_all()
        enriched = []
        for idx, rec in enumerate(records):
            item = dict(rec)
            already_bj = (rec.get("tz") == "UTC+8")
            item["started_at"] = _to_beijing_str(str(rec.get("started_at", "")), already_beijing=already_bj)
            item["finished_at"] = _to_beijing_str(str(rec.get("finished_at", "")), already_beijing=already_bj)
            item["_index"] = idx
            item["resource_delta"] = self.history_store.format_resource_delta(rec.get("resources_before", {}), rec.get("resources_after", {}))
            item["detail_text"] = self.history_store.format_record_detail(item)
            enriched.append(item)
        return {"records": enriched}

    def clear_history(self) -> Dict[str, Any]:
        self.history_store.clear()
        return {"ok": True}

    def license_status(self, fetch_public: bool = False) -> Dict[str, Any]:
        lm = get_license_manager()
        if fetch_public and lm.server_url:
            lm.fetch_public_info(timeout=6.0)
        return _serialize_license_status(lm.check_local(), lm)

    def license_activate(self, code: str) -> Dict[str, Any]:
        lm = get_license_manager()
        res = _serialize_license_status(lm.activate(code), lm)
        self.broadcast("license_updated", res)
        return res

    def license_recharge(self, recharge_code: str, primary_code: str = "") -> Dict[str, Any]:
        lm = get_license_manager()
        p_code = str(primary_code or lm.get_saved_code() or "").strip()
        st, msg = lm.recharge(p_code, recharge_code)
        res = _serialize_license_status(st, lm)
        res["message"] = msg or st.reason
        self.broadcast("license_updated", res)
        return res

    def license_rebind(self, code: str) -> Dict[str, Any]:
        lm = get_license_manager()
        res = _serialize_license_status(lm.self_rebind(code), lm)
        self.broadcast("license_updated", res)
        return res

    def license_trial(self) -> Dict[str, Any]:
        lm = get_license_manager()
        res = _serialize_license_status(lm.start_trial(), lm)
        self.broadcast("license_updated", res)
        return res

    def update_check(self) -> Dict[str, Any]:
        return asdict(check_for_update(get_license_manager(), require_network=True))

    def update_apply(self) -> Dict[str, Any]:
        if self._update_running:
            raise RuntimeError("正在下载更新中，请稍候")
        lm = get_license_manager()
        upd = check_for_update(lm, require_network=True)
        if not upd.has_package:
            raise RuntimeError(upd.error or "云端暂未配置更新包")
        if not is_compiled_release():
            raise RuntimeError("源码开发模式不支持自覆盖更新，请直接 git pull 更新源码")
        self._update_running = True

        def _dl_worker():
            try:
                def _prog(done: int, total: int):
                    pct = min(100, int(done * 100 / total)) if total > 0 else 0
                    self.broadcast("update_progress", {"done": done, "total": total, "percent": pct})
                zpath = download_update_zip(lm, expected_sha256=upd.sha256, progress_cb=_prog)
                self.broadcast("update_progress", {"done": 1, "total": 1, "percent": 100, "stage": "applying"})
                prepare_and_launch_hot_update(zpath)
                self.broadcast("update_ready", {"restarting": True})
                if self._shutdown_cb:
                    threading.Timer(0.6, self._shutdown_cb).start()
            except Exception as exc:
                self.broadcast("update_error", {"error": str(exc)})
            finally:
                self._update_running = False

        threading.Thread(target=_dl_worker, daemon=True).start()
        return {"ok": True, "started": True}

    @staticmethod
    def _map_front_page(task_id: str) -> Dict[str, Any]:
        legacy = MODULE_FRONT_PAGE.get(task_id)
        if not legacy:
            return {"view": "daily", "sub_tab": None, "label": "常规日常"}
        key, lbl = legacy
        if key == "shop_summon":
            return {"view": "shop", "sub_tab": None, "label": lbl}
        if key == "region":
            return {"view": "events", "sub_tab": None, "label": "活动地区"}
        if key == "combat_hubs":
            if task_id in ("clan_daily", "clan_league", "abyss_card_timing"):
                return {"view": "combat", "sub_tab": "clan", "label": "悬赏竞技 · 家族/深渊"}
            if task_id in ("arena_daily", "mode_3v3", "wudao_dahui", "juesheng_xialu"):
                return {"view": "combat", "sub_tab": "duel", "label": "悬赏竞技 · 竞技场/3V3"}
            if task_id in ("workshop_daily", "snow_realm_event", "snow_realm_daily"):
                return {"view": "combat", "sub_tab": "workshop", "label": "悬赏竞技 · 工坊/雪落"}
            if task_id == "weekend_event":
                return {"view": "events", "sub_tab": None, "label": "活动地区 · 周末活动"}
            return {"view": "combat", "sub_tab": "bounty", "label": "悬赏竞技 · 悬赏令"}
        return {"view": "daily", "sub_tab": None, "label": lbl}

    def _build_option_descriptors(self, task_id: str) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for path, label in MODULE_OPTION_SPECS.get(task_id, []):
            w = MODULE_OPTION_WIDGETS.get(path, {})
            val = get_cfg_path(self.cfg, path)
            kind = str(w.get("kind") or "")
            if not kind:
                if isinstance(val, bool) or val is None:
                    kind = "bool"
                elif isinstance(val, int):
                    kind = "int"
                elif isinstance(val, (list, tuple)):
                    kind = "list_str"
                else:
                    kind = "text"
            desc: Dict[str, Any] = {
                "path": path,
                "label": label,
                "kind": kind,
                "default": val,
                "wide": bool(w.get("wide", False)),
                "placeholder": str(w.get("placeholder", "")),
            }
            if kind == "int":
                desc["lo"] = int(w.get("lo", 0))
                desc["hi"] = int(w.get("hi", 999))
                desc["step"] = int(w.get("step", 1))
            elif kind in ("choice", "multicheck"):
                desc["choices"] = [
                    {"value": raw, "label": str(lbl)}
                    for raw, lbl in w.get("choices", ())
                ]
            elif kind == "slots":
                desc["count"] = int(w.get("count", 6))
                desc["choices"] = [str(c) for c in w.get("choices", ())]
            out.append(desc)
        return out

    def get_test_specs(self) -> Dict[str, Any]:
        specs = []
        for sp in list_module_specs():
            tid = str(sp.get("task_id") or "")
            enriched = dict(sp)
            enriched["options"] = self._build_option_descriptors(tid)
            enriched["front_page"] = self._map_front_page(tid)
            enriched["has_mystery_subpanel"] = tid in ("shop_all", "mystery_shop")
            enriched["has_seasonal_subpanel"] = tid == "region_hangup"
            specs.append(enriched)
        return {"specs": specs, "history": load_test_history(self.base_dir, self.cfg)}

    def run_single_test(
        self,
        task_id: str,
        mode: str = "inspect",
        overrides: Optional[Dict[str, Any]] = None,
        expectation: str = "",
    ) -> Dict[str, Any]:
        if self.is_running() or self._probe_running or self._test_running:
            raise RuntimeError("已有任务或测试正在运行，请先停止")
        if mode not in ("inspect", "dry", "live"):
            raise ValueError("无效的测试模式")
        self._test_running = True
        self.stop_event.clear()
        run_cfg = copy.deepcopy(self.cfg)
        clean_overrides = dict(overrides) if isinstance(overrides, dict) else {}
        warnings = spend_override_warnings(clean_overrides)

        def _worker():
            try:
                if warnings:
                    for w in warnings:
                        self.broadcast("test_log", {"task_id": task_id, "line": f"[临时参数提示] {w}"})
                report = run_module_test(
                    task_id, run_cfg, self.base_dir, mode=mode,
                    expectation=str(expectation or ""),
                    overrides=clean_overrides or None,
                    stop_check=self.stop_event.is_set,
                    on_log=lambda line: self.broadcast("test_log", {"task_id": task_id, "line": line}),
                    on_screenshot=self.update_preview,
                )
                report["formatted_text"] = format_report_text(report)
                self.broadcast("test_finished", {"ok": True, "report": report, "history": load_test_history(self.base_dir, self.cfg)})
            except Exception as exc:
                self.broadcast("test_finished", {"ok": False, "error": str(exc)})
            finally:
                self._test_running = False

        threading.Thread(target=_worker, daemon=True).start()
        return {"ok": True, "started": True, "spend_warnings": warnings}

    def judge_test(self, task_id: str, verdict: str, note: str = "") -> Dict[str, Any]:
        entry = record_user_verdict(task_id, verdict, note, self.base_dir, self.cfg)
        return {"ok": True, "entry": entry, "history": load_test_history(self.base_dir, self.cfg)}

    def run_doctor_check(self) -> Dict[str, Any]:
        from nmd3.core.doctor import format_doctor_text, run_doctor
        return {"ok": True, "text": format_doctor_text(run_doctor(copy.deepcopy(self.cfg), self.base_dir))}


class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def handle_error(self, request, client_address) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError)):
            return
        super().handle_error(request, client_address)


def _make_handler(backend: UIBackend, shutdown_fn):
    class UIRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:
            return

        def _extract_token(self, query: Dict[str, List[str]]) -> str:
            hdr = self.headers.get("X-Session-Token", "")
            if hdr:
                return hdr.strip()
            vals = query.get("token")
            return vals[0].strip() if vals else ""

        def _send_bytes(self, status: int, content_type: str, body: bytes, extra: Optional[Dict[str, str]] = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if extra:
                for k, v in extra.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, data: Any) -> None:
            self._send_bytes(status, "application/json; charset=utf-8", json.dumps(data, ensure_ascii=False).encode("utf-8"))

        def _read_json(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                return {}
            if length > 4 * 1024 * 1024:
                raise ValueError("请求体过大")
            raw = self.rfile.read(length)
            if not raw:
                return {}
            obj = json.loads(raw.decode("utf-8"))
            if not isinstance(obj, dict):
                raise ValueError("JSON 顶层应为对象")
            return obj

        def _require_auth(self, query: Dict[str, List[str]]) -> bool:
            if not backend.verify_token(self._extract_token(query)):
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "invalid_session_token"})
                return False
            return True

        def do_GET(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            path, query = parsed.path, urllib.parse.parse_qs(parsed.query)
            if not self._require_auth(query):
                return
            if path == "/api/bootstrap":
                self._send_json(200, backend.get_bootstrap())
            elif path == "/api/dashboard/stats":
                self._send_json(200, backend.get_dashboard_stats())
            elif path == "/api/history":
                self._send_json(200, backend.get_history())
            elif path == "/api/license/status":
                self._send_json(200, backend.license_status(fetch_public=query.get("public", ["0"])[0] in ("1", "true")))
            elif path == "/api/tests/specs":
                if getattr(app_version, "HIDE_DEV_TABS", False):
                    self._send_json(403, {"ok": False, "error": "dev_disabled"})
                    return
                self._send_json(200, backend.get_test_specs())
            elif path == "/api/preview.jpg":
                jpg, seq = backend.get_preview_jpeg()
                if not jpg:
                    self._send_bytes(204, "image/jpeg", b"")
                else:
                    self._send_bytes(200, "image/jpeg", jpg, {"X-Preview-Seq": str(seq)})
            elif path == "/api/events":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache, no-store")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                q = backend.subscribe_sse()
                try:
                    self.wfile.write(b": connected\n\n")
                    self.wfile.flush()
                    while True:
                        try:
                            self.wfile.write(q.get(timeout=15.0).encode("utf-8"))
                            self.wfile.flush()
                        except queue.Empty:
                            self.wfile.write(b": ping\n\n")
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    pass
                finally:
                    backend.unsubscribe_sse(q)
            else:
                self._send_json(404, {"ok": False, "error": "not_found"})

        def do_POST(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            path, query = parsed.path, urllib.parse.parse_qs(parsed.query)
            if not self._require_auth(query):
                return
            try:
                body = self._read_json()
                if path == "/api/config/save":
                    self._send_json(200, {"ok": True, "cfg": backend.save_cfg(body.get("cfg") if "cfg" in body else body)})
                elif path == "/api/presets/save":
                    self._send_json(200, {"ok": True, **backend.preset_save(body.get("name", ""), body.get("cfg"))})
                elif path == "/api/presets/load":
                    self._send_json(200, {"ok": True, **backend.preset_load(body.get("name", ""))})
                elif path == "/api/presets/rename":
                    self._send_json(200, {"ok": True, **backend.preset_rename(body.get("old_name", ""), body.get("new_name", ""))})
                elif path == "/api/presets/delete":
                    self._send_json(200, {"ok": True, **backend.preset_delete(body.get("name", ""))})
                elif path == "/api/run/start":
                    self._send_json(200, backend.start_run(daemon=bool(body.get("daemon", False)), only_task_ids=body.get("only_task_ids"), cfg_payload=body.get("cfg")))
                elif path == "/api/run/pause":
                    self._send_json(200, {"ok": True, **backend.toggle_pause()})
                elif path == "/api/run/stop":
                    self._send_json(200, backend.stop_run())
                elif path == "/api/run/skip":
                    self._send_json(200, backend.skip_task(str(body.get("task_id") or "")))
                elif path == "/api/tools/probe_emulator":
                    self._send_json(200, backend.probe_emulator())
                elif path == "/api/tools/clean_screenshots":
                    self._send_json(200, backend.clean_screenshots())
                elif path == "/api/tools/reset_checkpoint":
                    self._send_json(200, backend.reset_today_checkpoint())
                elif path == "/api/tools/clear_redeem_ledger":
                    self._send_json(200, backend.clear_redeem_ledger())
                elif path == "/api/tools/open_folder":
                    self._send_json(200, backend.open_folder(str(body.get("kind") or "logs")))
                elif path == "/api/history/clear":
                    self._send_json(200, backend.clear_history())
                elif path == "/api/license/activate":
                    self._send_json(200, backend.license_activate(str(body.get("code") or "")))
                elif path == "/api/license/recharge":
                    self._send_json(200, backend.license_recharge(str(body.get("recharge_code") or ""), str(body.get("primary_code") or "")))
                elif path == "/api/license/rebind":
                    self._send_json(200, backend.license_rebind(str(body.get("code") or "")))
                elif path == "/api/license/trial":
                    self._send_json(200, backend.license_trial())
                elif path == "/api/update/check":
                    self._send_json(200, {"ok": True, **backend.update_check()})
                elif path == "/api/update/apply":
                    self._send_json(200, backend.update_apply())
                elif path == "/api/tests/run":
                    if getattr(app_version, "HIDE_DEV_TABS", False):
                        self._send_json(403, {"ok": False, "error": "dev_disabled"})
                        return
                    self._send_json(200, backend.run_single_test(
                        str(body.get("task_id") or ""),
                        str(body.get("mode") or "inspect"),
                        overrides=body.get("overrides") if isinstance(body.get("overrides"), dict) else None,
                        expectation=str(body.get("expectation") or ""),
                    ))
                elif path == "/api/tests/judge":
                    if getattr(app_version, "HIDE_DEV_TABS", False):
                        self._send_json(403, {"ok": False, "error": "dev_disabled"})
                        return
                    self._send_json(200, backend.judge_test(str(body.get("task_id") or ""), str(body.get("verdict") or ""), str(body.get("note") or "")))
                elif path == "/api/tests/doctor":
                    if getattr(app_version, "HIDE_DEV_TABS", False):
                        self._send_json(403, {"ok": False, "error": "dev_disabled"})
                        return
                    self._send_json(200, backend.run_doctor_check())
                elif path == "/api/shutdown":
                    self._send_json(200, {"ok": True})
                    threading.Thread(target=shutdown_fn, daemon=True).start()
                else:
                    self._send_json(404, {"ok": False, "error": "not_found"})
            except PermissionError as exc:
                self._send_json(403, {"ok": False, "error": str(exc)})
            except (ValueError, FileNotFoundError) as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            except RuntimeError as exc:
                self._send_json(409, {"ok": False, "error": str(exc)})
            except Exception as exc:
                logger.exception("API 错误 (%s): %s", path, exc)
                self._send_json(500, {"ok": False, "error": str(exc)})

    return UIRequestHandler


class Nmd3UIServer:
    """Lifecycle wrapper around the local ThreadingHTTPServer + UIBackend."""

    def __init__(self, base_dir: Path, config_path: Optional[Path] = None, presets_dir: Optional[Path] = None, port: int = 0):
        self.backend = UIBackend(base_dir, config_path=config_path, presets_dir=presets_dir)
        self.shutdown_event = threading.Event()
        self._httpd = _QuietThreadingHTTPServer(("127.0.0.1", port), _make_handler(self.backend, self.request_shutdown))
        self._httpd.daemon_threads = True
        self.port: int = int(self._httpd.server_address[1])
        self._thread: Optional[threading.Thread] = None
        self.backend.set_shutdown_callback(self.request_shutdown)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> None:
        self._thread = threading.Thread(target=self._httpd.serve_forever, kwargs={"poll_interval": 0.25}, daemon=True)
        self._thread.start()

    def request_shutdown(self) -> None:
        self.shutdown_event.set()

    def stop(self) -> None:
        self.backend.stop_run()
        self.backend.detach_log_handler()
        try:
            self._httpd.shutdown()
            self._httpd.server_close()
        except Exception:
            pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)
