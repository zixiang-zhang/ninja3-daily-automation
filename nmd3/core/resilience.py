"""抗干扰进度持久化：checkpoint 记录「今日已 ok 完成」的模块。

人为干扰（手动切页、暂停、杀进程、断线重连）后重跑时，BaseTask.execute
靠本模块跳过今日已完成模块、只续做未完成的，实现「回到中断处继续」。

幂等分工（重要）：
- checkpoint 只记录模块级 ok 完成，不记录模块内部进度。模块中途被打断后
  重跑 run()，靠各模块已有的完成态核验识别「已领/已打满/次数归 0」等
  现状顺现状继续（例如次数读数为 0 直接收尾、已领取按钮变暗跳过），
  因此重跑不会重复消费；消费类模块（idempotent=False）同样受益：
  ok 后写入 checkpoint，当日重跑整模块跳过，绝不二次消费。
- 只有最终 status == "ok" 才写入；partial/error/超时不写，下次续做。

日期键：按「游戏日」分桶（BaseTask 按 schedule.daily_reset_hour/minute
换算后传入 day；直接使用本类时默认自然日）。daemon 跨天后日期键变化，
旧记录自动失效，无需任何清理动作；旧日期桶仅保留最近若干天防膨胀。

文件损坏（断电写一半、手动改坏）时：原文件改名备份为
``<name>.corrupt-<时间戳>``（不删除、便于排查），再以空记录重建，
绝不因 checkpoint 损坏阻断任务执行。
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Union

logger = logging.getLogger("nmd3.resilience")
CN_TZ = timezone(timedelta(hours=8))

# 保留的日期桶上限（今天 + 历史），超出时删最旧的，防止文件无限膨胀。
_MAX_DAY_BUCKETS = 14


class CheckpointStore:
    """JSON checkpoint 存储：原子写（tmp + os.replace）、损坏备份重建。

    文件结构::

        {"version": 1,
         "days": {"2026-12-20": {"mail_claim": {"status": "ok",
                                                 "completed_at": "...",
                                                 "summary": "..."}}}}
    """

    def __init__(
        self,
        path: Union[str, Path] = "logs/checkpoint.json",
        today_fn: Optional[Callable[[], date]] = None,
    ):
        self.path = Path(path)
        self._today_fn = today_fn or date.today
        self._lock = threading.Lock()

    # ---------- 日期键 ----------

    def _day_key(self, day: Optional[Union[str, date]] = None) -> str:
        if day is None:
            return self._today_fn().isoformat()
        if isinstance(day, date):
            return day.isoformat()
        return str(day)

    # ---------- 读取（含损坏备份重建） ----------

    def _backup_corrupt(self) -> Optional[Path]:
        """把损坏的 checkpoint 改名备份（不删除），返回备份路径。"""
        stamp = datetime.now(CN_TZ).strftime("%Y%m%d-%H%M%S")
        backup = self.path.with_name(f"{self.path.name}.corrupt-{stamp}")
        counter = 1
        while backup.exists():
            counter += 1
            backup = self.path.with_name(f"{self.path.name}.corrupt-{stamp}-{counter}")
        try:
            os.replace(self.path, backup)
        except OSError as exc:
            logger.warning("[checkpoint] 损坏文件备份失败(%s)，将直接重建: %s", self.path, exc)
            return None
        logger.warning("[checkpoint] 文件损坏，已备份为 %s 并重建空记录。", backup)
        return backup

    def _load(self, raise_on_io: bool = False) -> Dict[str, Any]:
        """读取全部记录；不存在返回空结构，JSON损坏才备份并重建；
        Windows 杀软/索引器短暂文件锁 (OSError) 最多重试 3 次，绝不误判损坏并抹除今日已完成记录！
        """
        if not self.path.exists():
            return {"version": 1, "days": {}}
        raw_exc: Optional[OSError] = None
        for attempt in range(3):
            try:
                with self.path.open("r", encoding="utf-8") as f:
                    data = json.load(f)
                if not isinstance(data, dict) or not isinstance(data.get("days"), dict):
                    raise ValueError(f"checkpoint 结构异常: {type(data).__name__}")
                days: Dict[str, Any] = {}
                for day_key, bucket in data["days"].items():
                    if isinstance(bucket, dict):
                        days[str(day_key)] = {
                            str(tid): rec for tid, rec in bucket.items() if isinstance(rec, dict)
                        }
                return {"version": 1, "days": days}
            except (ValueError, UnicodeDecodeError) as exc:
                logger.warning("[checkpoint] 读取失败(%s): %s", self.path, exc)
                self._backup_corrupt()
                return {"version": 1, "days": {}}
            except OSError as exc:
                raw_exc = exc
                if attempt < 2:
                    time.sleep(0.05 * (attempt + 1))
                    continue
        logger.warning("[checkpoint] 文件暂时被占用无法读取(%s)，保留原文件不覆盖: %s", self.path, raw_exc)
        if raise_on_io and raw_exc is not None:
            raise raw_exc
        return {"version": 1, "days": {}}

    # ---------- 查询 ----------

    def get_record(
        self, task_id: str, day: Optional[Union[str, date]] = None
    ) -> Optional[Dict[str, Any]]:
        """返回指定日期该任务的完成记录；未完成返回 None。"""
        with self._lock:
            data = self._load(raise_on_io=False)
        rec = data["days"].get(self._day_key(day), {}).get(str(task_id))
        if isinstance(rec, dict) and rec.get("status") == "ok":
            return rec
        return None

    def is_completed(self, task_id: str, day: Optional[Union[str, date]] = None) -> bool:
        """该任务在指定日期（默认今天）是否已 ok 完成。跨天自动失效。"""
        return self.get_record(task_id, day=day) is not None

    # ---------- 写入（原子） ----------

    def mark_completed(
        self,
        task_id: str,
        summary: str = "",
        day: Optional[Union[str, date]] = None,
    ) -> bool:
        """记录任务 ok 完成。成功返回 True；写失败或文件锁只告警返回 False，
        绝不覆写冲掉今日其他已完成记录，也不让 checkpoint 落盘问题把已完成的任务变成失败。"""
        day_key = self._day_key(day)
        with self._lock:
            try:
                data = self._load(raise_on_io=True)  # 文件短暂被锁时宁可放弃本次写入也绝不覆写清零！
            except OSError as exc:
                logger.warning("[checkpoint] 读取被锁跳过本次落盘(%s)，保护已有记录: %s", self.path, exc)
                return False
            bucket = data["days"].setdefault(day_key, {})
            bucket[str(task_id)] = {
                "status": "ok",
                "completed_at": datetime.now(CN_TZ).isoformat(timespec="seconds"),
                "summary": str(summary or "")[:1000],
            }
            if len(data["days"]) > _MAX_DAY_BUCKETS:
                for old_key in sorted(data["days"])[: len(data["days"]) - _MAX_DAY_BUCKETS]:
                    del data["days"][old_key]
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp_name = tempfile.mkstemp(
                    dir=str(self.path.parent), prefix=self.path.name + ".", suffix=".tmp"
                )
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as f:
                        json.dump(data, f, ensure_ascii=False, indent=1, sort_keys=True)
                        f.flush()
                        os.fsync(f.fileno())
                    for rep_i in range(3):
                        try:
                            os.replace(tmp_name, self.path)
                            break
                        except PermissionError:
                            if rep_i < 2:
                                time.sleep(0.05 * (rep_i + 1))
                                continue
                            raise
                except BaseException:
                    try:
                        os.unlink(tmp_name)
                    except OSError:
                        pass
                    raise
            except OSError as exc:
                logger.warning("[checkpoint] 写入失败(%s)，任务结果不受影响: %s", self.path, exc)
                return False
        logger.debug("[checkpoint] 已记录 %s 于 %s 完成。", task_id, day_key)
        return True
