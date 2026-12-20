"""Headless CLI entrypoint for Ninja Must Die 3 Daily Assistant."""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from nmd3.core.config import load_config
from nmd3.core.instance_lock import AlreadyRunningError, InstanceLock
from nmd3.core.runner import DailyRunner, TASK_CLASSES, get_task_registry


def setup_logging(log_dir: Path, level_name: str = "INFO") -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"nmd3_{datetime.now().strftime('%Y%m%d')}.log"
    level = getattr(logging, level_name.upper(), logging.INFO)
    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    logging.basicConfig(
        level=level,
        format=fmt,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="忍者必须死3 雷电模拟器全自动日常助手 (CLI)")
    parser.add_argument("--config", default=str(BASE_DIR / "config.yaml"), help="配置文件路径")
    parser.add_argument("--daemon", action="store_true", help="启动 24 小时定时巡检模式")
    parser.add_argument("--once", action="store_true", help="只跑一轮就退出（覆盖 config 里的 daemon 设置）")
    parser.add_argument("--task", action="append", help="仅运行指定 task_id (可多次指定)")
    parser.add_argument("--list-tasks", action="store_true", help="列出所有可用模块 ID")
    parser.add_argument("--dry-run", action="store_true", help="只校验配置并列出将运行模块，不连接 ADB/不写 checkpoint")
    args = parser.parse_args()

    # 参数互斥检查必须在任何文件/锁/Runner 副作用之前。
    if args.daemon and args.task:
        print("[错误] --daemon 与 --task 不能同时使用（daemon 会跑全部日常，不会只跑指定任务）。")
        return 2
    if args.daemon and args.once:
        print("[错误] --daemon 与 --once 不能同时使用。")
        return 2
    if args.list_tasks:
        print("可用任务模块:")
        for cls in TASK_CLASSES:
            print(f"  {cls.task_id:<24} {cls.display_name}")
        aliases = sorted(set(get_task_registry()) - {c.task_id for c in TASK_CLASSES})
        if aliases:
            print("隐藏别名（--task 可用）: " + ", ".join(aliases))
        return 0

    config_path = Path(args.config)
    # An explicitly passed --config that does not exist is almost certainly a
    # typo; silently generating a default all-on config and running it is not.
    if args.config != str(BASE_DIR / "config.yaml") and not config_path.exists():
        print(f"[错误] 配置文件不存在: {config_path}")
        return 2
    if args.task:
        unknown = [t for t in args.task if t not in get_task_registry()]
        if unknown:
            print(f"[错误] 未知 task_id: {', '.join(unknown)}（用 --list-tasks 查看可用模块）")
            return 2

    cfg = load_config(config_path)
    if args.dry_run:
        print("[dry-run] 配置加载成功，将运行模块（不连接 ADB、不写 checkpoint/历史）:")
        for cls in TASK_CLASSES:
            if args.task and cls.task_id not in args.task:
                continue
            print(f"  {cls.task_id:<24} {cls.display_name}")
        return 0
    log_dir = BASE_DIR / cfg.get("logging", {}).get("log_dir", "logs")
    setup_logging(log_dir, cfg.get("logging", {}).get("level", "INFO"))

    try:
        lock = InstanceLock(BASE_DIR).acquire()
    except AlreadyRunningError as e:
        print(f"[错误] {e}")
        return 3
    try:
        runner = DailyRunner(cfg, BASE_DIR)
        if args.daemon or (not args.once and cfg.get("schedule", {}).get("mode") == "daemon"):
            runner.run_daemon()
            return 0
        results = runner.run_once(only_task_ids=args.task)
        return 1 if any(r.status == "error" for r in results) else 0
    except KeyboardInterrupt:
        logging.getLogger("nmd3.cli").info("收到 Ctrl+C，安全退出。")
        return 0
    finally:
        lock.release()


if __name__ == "__main__":
    raise SystemExit(main())
