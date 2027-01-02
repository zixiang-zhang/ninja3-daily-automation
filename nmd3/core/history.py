"""Persistent structured execution history ledger (JSON + readable daily audit report)."""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from nmd3.tasks.base import TaskResult

logger = logging.getLogger("nmd3.history")
CN_TZ = timezone(timedelta(hours=8))


class HistoryStore:
    """Stores structured per-run and per-task execution records for full auditability."""

    MAX_RECORDS = 200

    def __init__(self, log_dir: str | Path):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.json_path = self.log_dir / "history.json"
        self.report_path = self.log_dir / "history_report.txt"

    def load_all(self, raise_on_io: bool = False) -> List[Dict[str, Any]]:
        if not self.json_path.exists():
            return []
        raw = None
        last_err: Optional[OSError] = None
        for attempt in range(3):
            try:
                raw = self.json_path.read_text(encoding="utf-8")
                break
            except OSError as e:
                last_err = e
                if attempt < 2:
                    time.sleep(0.05 * (attempt + 1))
                    continue
        if raw is None:
            # Transient file lock / permission error on Windows must NOT rename or wipe a healthy history file!
            logger.warning("暂时无法读取历史记录文件（不破坏原文件）: %s", last_err)
            if raise_on_io and last_err is not None:
                raise last_err
            return []
        try:
            data = json.loads(raw)
            if isinstance(data, list):
                return data
            raise ValueError("历史记录不是列表")
        except (json.JSONDecodeError, ValueError) as e:
            # Corrupt history must not be silently overwritten by the next
            # append: keep a timestamped backup, then rebuild an empty file.
            logger.warning("读取历史记录失败，备份损坏文件后重建: %s", e)
            try:
                backup = self.json_path.with_name(
                    f"history.corrupt.{datetime.now(CN_TZ).strftime('%Y%m%d_%H%M%S')}.json"
                )
                self.json_path.replace(backup)
                self.json_path.write_text("[]", encoding="utf-8")
                logger.warning("损坏的历史记录已备份到 %s", backup)
            except Exception as backup_err:
                logger.warning("备份损坏历史记录失败: %s", backup_err)
            return []

    @staticmethod
    def format_resource_delta(
        resources_before: Optional[Dict[str, Any]] = None,
        resources_after: Optional[Dict[str, Any]] = None,
    ) -> str:
        """One-line resource snapshot for the GUI history table, e.g.
        '饭团: 10 → 12 | 忍币: 1000 → 1200 | 勾玉: 5'. '-' when unknown."""
        rb = resources_before if isinstance(resources_before, dict) else {}
        ra = resources_after if isinstance(resources_after, dict) else {}
        if not rb and not ra:
            return "-"
        keys = [k for k in ("饭团", "忍币", "勾玉") if k in rb or k in ra]
        keys += list(dict.fromkeys(k for k in list(rb) + list(ra) if k not in keys))
        parts = []
        for k in keys:
            v1, v2 = rb.get(k, "?"), ra.get(k, "?")
            parts.append(f"{k}: {v1} → {v2}" if v1 != v2 else f"{k}: {v2}")
        return " | ".join(parts) if parts else "-"

    def clear(self) -> None:
        self.json_path.write_text("[]", encoding="utf-8")

    def append_run(
        self,
        mode: str,
        started_at: datetime,
        finished_at: datetime,
        results: List[TaskResult],
        resources_before: Optional[Dict[str, str]] = None,
        resources_after: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        s_dt = started_at.astimezone(CN_TZ) if started_at.tzinfo is not None else started_at
        f_dt = finished_at.astimezone(CN_TZ) if finished_at.tzinfo is not None else finished_at
        duration = round((f_dt - s_dt).total_seconds(), 1)
        ok_cnt = sum(1 for r in results if r.status == "ok")
        partial_cnt = sum(1 for r in results if r.status == "partial")
        skip_cnt = sum(1 for r in results if r.status == "skipped")
        err_cnt = sum(1 for r in results if r.status == "error")

        record: Dict[str, Any] = {
            "run_id": s_dt.strftime("%Y%m%d_%H%M%S"),
            "started_at": s_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "finished_at": f_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "tz": "UTC+8",
            "duration_sec": duration,
            "mode": mode,
            "stats": {"ok": ok_cnt, "partial": partial_cnt, "skipped": skip_cnt, "error": err_cnt},
            "resources_before": resources_before or {},
            "resources_after": resources_after or {},
            "tasks": [
                {
                    "name": r.name,
                    "status": r.status,
                    "duration_sec": r.duration_sec,
                    "summary": r.summary,
                    "details": list(r.details),
                }
                for r in results
            ],
        }

        try:
            records = self.load_all(raise_on_io=True)
            records.insert(0, record)  # newest first
            records = records[: self.MAX_RECORDS]
            tmp_path = self.json_path.with_suffix(".json.tmp")
            tmp_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp_path.replace(self.json_path)
        except OSError as e:
            logger.warning("历史记录文件暂时被占用，跳过本次 JSON 覆写以保护已有记录: %s", e)

        # Also append a clean human-readable block to history_report.txt
        try:
            self._append_text_report(record)
        except OSError as e:
            logger.warning("追加文本战果报告失败（不影响任务结果）: %s", e)
        return record

    def _append_text_report(self, rec: Dict[str, Any]) -> None:
        lines = [
            "========================================================================",
            f"执行时间: {rec['started_at']} ~ {rec['finished_at']}  (耗时 {rec['duration_sec']}s | 模式: {rec['mode']})",
            f"结果统计: 成功 {rec['stats']['ok']} | 部分 {rec['stats'].get('partial', 0)} | 跳过 {rec['stats']['skipped']} | 异常 {rec['stats']['error']}",
        ]
        rb, ra = rec.get("resources_before") or {}, rec.get("resources_after") or {}
        if rb or ra:
            res_parts = []
            for k in ("饭团", "忍币", "勾玉"):
                v1, v2 = rb.get(k, "?"), ra.get(k, "?")
                if v1 != "?" or v2 != "?":
                    res_parts.append(f"{k}: {v1} → {v2}" if v1 != v2 else f"{k}: {v2}")
            if res_parts:
                lines.append("资源变化: " + " | ".join(res_parts))
        lines.append("明细清单:")
        for t in rec["tasks"]:
            if t["status"] == "skipped":
                continue
            tag = {"ok": "✔", "error": "✘", "partial": "△"}.get(t["status"], "•")
            lines.append(f"  {tag} [{t['name']}] ({t['duration_sec']}s) {t['summary']}")
        lines.append("")
        with self.report_path.open("a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    @staticmethod
    def format_record_detail(rec: Dict[str, Any]) -> str:
        lines = [
            f"执行时间: {rec.get('started_at', '')} ~ {rec.get('finished_at', '')}",
            f"运行模式: {rec.get('mode', '')}    总耗时: {rec.get('duration_sec', 0)} 秒",
            f"执行统计: 成功 {rec.get('stats', {}).get('ok', 0)} 项 | 部分 {rec.get('stats', {}).get('partial', 0)} 项 | 跳过 {rec.get('stats', {}).get('skipped', 0)} 项 | 异常 {rec.get('stats', {}).get('error', 0)} 项",
        ]
        rb, ra = rec.get("resources_before") or {}, rec.get("resources_after") or {}
        if rb or ra:
            parts = []
            for k in ("饭团", "忍币", "勾玉"):
                v1, v2 = rb.get(k, "-"), ra.get(k, "-")
                parts.append(f"{k}: {v1} → {v2}" if v1 != v2 else f"{k}: {v2}")
            lines.append("资源快照: " + "   ".join(parts))
        lines.append("-" * 64)
        for t in rec.get("tasks", []):
            tag = {"ok": "✔", "partial": "△", "skipped": "○", "error": "✘"}.get(t["status"], "•")
            lines.append(f"{tag} {t['name']} ({t['duration_sec']}s)")
            lines.append(f"    结果: {t['summary']}")
            if t.get("details"):
                for d in t["details"]:
                    if d and d not in t["summary"]:
                        lines.append(f"    - {d}")
        return "\n".join(lines)
