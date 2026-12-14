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
from nmd3.core.runner import DailyRunner, TASK_CLASSES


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
    parser.add_argument("--task", action="append", help="仅运行指定 task_id (可多次指定)")
    parser.add_argument("--list-tasks", action="store_true", help="列出所有可用模块 ID")
    args = parser.parse_args()

    if args.list_tasks:
        print("可用任务模块:")
        for cls in TASK_CLASSES:
            print(f"  {cls.task_id:<24} {cls.display_name}")
        return 0

    cfg = load_config(args.config)
    log_dir = BASE_DIR / cfg.get("logging", {}).get("log_dir", "logs")
    setup_logging(log_dir, cfg.get("logging", {}).get("level", "INFO"))

    runner = DailyRunner(cfg, BASE_DIR)
    try:
        if args.daemon or cfg.get("schedule", {}).get("mode") == "daemon":
            runner.run_daemon()
        else:
            runner.run_once(only_task_ids=args.task)
        return 0
    except KeyboardInterrupt:
        logging.getLogger("nmd3.cli").info("收到 Ctrl+C，安全退出。")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
