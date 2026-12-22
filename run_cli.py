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


def _run_module_test_cli(args, cfg) -> int:
    """单模块黑盒测试 CLI：inspect/dry 不连 ADB、不写 checkpoint；
    live 与正常运行一样先拿 InstanceLock 再实机单跑这一个模块。"""
    from nmd3.core.module_harness import (
        exit_code_for,
        exit_code_for_batch,
        format_batch_text,
        format_report_text,
        run_all_inspect,
        parse_override_value,
        run_many_module_tests,
        run_module_test,
        spend_override_warnings,
    )

    if args.test_all:
        result = run_all_inspect(cfg, BASE_DIR)
        print(f"单模块黑盒离线扫描：共 {result['total']} 个模块（未实机验证）")
        for r in result["reports"]:
            mark = "✓" if r["verdict"] == "pass" else "✗"
            print(f"  {mark} {r['task_id']:<24} {r['display_name']}  [{r['verdict_label']}]")
        counts = "，".join(f"{k}={v}" for k, v in sorted(result["counts"].items()))
        print(f"汇总：{counts}")
        return 0 if result["counts"].get("pass", 0) == result["total"] else 1

    # --test 支持逗号分隔多模块：按书写顺序逐个测，最后汇总汇报
    task_ids = [t.strip() for t in str(args.test).split(",") if t.strip()]
    if not task_ids:
        print("[错误] --test 至少需要指定一个有效的模块 ID（用 --list-tasks 查看可用模块）。")
        return 2
    # --set 路径=值：临时选项覆盖，只对本次测试生效，不写配置文件
    overrides = {}
    for item in (args.set or []):
        if "=" not in item:
            print(f"[错误] --set 格式应为 路径=值，收到: {item}")
            return 2
        path, _, value = item.partition("=")
        path = path.strip()
        if not path:
            print(f"[错误] --set 路径不能为空，收到: {item}")
            return 2
        overrides[path] = parse_override_value(value)
    for warning in spend_override_warnings(overrides):
        print(f"[注意] {warning}")

    def _progress(i, total, task_id, report):
        if report is None:
            print(f"▶ [{i}/{total}] 正在测试 {task_id}…", flush=True)
        else:
            print(f"  [{i}/{total}] {task_id}: {report['verdict_label']}"
                  f"（{report['duration_sec']}s）{report['summary']}", flush=True)

    if args.mode != "live":
        if len(task_ids) == 1:
            report = run_module_test(task_ids[0], cfg, BASE_DIR, mode=args.mode,
                                     expectation=args.expect, overrides=overrides)
            print(format_report_text(report))
            return exit_code_for(report["verdict"])
        batch = run_many_module_tests(
            task_ids, cfg, BASE_DIR, mode=args.mode, expectation=args.expect,
            on_progress=_progress,
            overrides_by_task={tid: overrides for tid in task_ids})
        print(format_batch_text(batch))
        return exit_code_for_batch(batch)

    log_dir = BASE_DIR / cfg.get("logging", {}).get("log_dir", "logs")
    setup_logging(log_dir, cfg.get("logging", {}).get("level", "INFO"))
    try:
        lock = InstanceLock(BASE_DIR).acquire()
    except AlreadyRunningError as e:
        print(f"[错误] {e}")
        return 3
    try:
        if len(task_ids) == 1:
            report = run_module_test(task_ids[0], cfg, BASE_DIR, mode="live",
                                     expectation=args.expect, overrides=overrides,
                                     on_log=lambda line: print(line, flush=True))
            print(format_report_text(report))
            return exit_code_for(report["verdict"])
        batch = run_many_module_tests(
            task_ids, cfg, BASE_DIR, mode="live", expectation=args.expect,
            on_log=lambda line: print(line, flush=True), on_progress=_progress,
            overrides_by_task={tid: overrides for tid in task_ids})
        print(format_batch_text(batch))
        return exit_code_for_batch(batch)
    except KeyboardInterrupt:
        print("收到 Ctrl+C，安全退出。")
        return 0
    finally:
        lock.release()


def main() -> int:
    parser = argparse.ArgumentParser(description="忍者必须死3 雷电模拟器全自动日常助手 (CLI)")
    parser.add_argument("--config", default=str(BASE_DIR / "config.yaml"), help="配置文件路径")
    parser.add_argument("--daemon", action="store_true", help="启动 24 小时定时巡检模式")
    parser.add_argument("--once", action="store_true", help="只跑一轮就退出（覆盖 config 里的 daemon 设置）")
    parser.add_argument("--task", action="append", help="仅运行指定 task_id (可多次指定)")
    parser.add_argument("--list-tasks", action="store_true", help="列出所有可用模块 ID")
    parser.add_argument("--dry-run", action="store_true", help="只校验配置并列出将运行模块，不连接 ADB/不写 checkpoint")
    parser.add_argument("--test", metavar="TASK_ID[,TASK_ID...]",
                        help="黑盒测试：测指定模块并出报告；逗号分隔多模块按书写顺序逐个测并汇总")
    parser.add_argument("--test-all", action="store_true", help="单模块黑盒测试：离线扫全部模块并出汇总表")
    parser.add_argument("--mode", choices=["inspect", "dry", "live"], default="inspect",
                        help="黑盒测试模式：inspect 离线检查(默认) / dry 演练 / live 实机单跑")
    parser.add_argument("--expect", default="", help="我预期它应该…（写进测试报告）")
    parser.add_argument("--doctor", action="store_true",
                        help="Doctor 开跑前自检：配置/模板/OCR/ADB/黄金截图/日志目录")
    parser.add_argument("--set", action="append", metavar="路径=值",
                        help="临时选项覆盖（可多次）：只对本次测试生效，不写配置文件，"
                             "如 --set assembly.bounty.clear_own_s_bounty=true")
    args = parser.parse_args()

    # 参数互斥检查必须在任何文件/锁/Runner 副作用之前。
    if args.daemon and args.task:
        print("[错误] --daemon 与 --task 不能同时使用（daemon 会跑全部日常，不会只跑指定任务）。")
        return 2
    if args.daemon and args.once:
        print("[错误] --daemon 与 --once 不能同时使用。")
        return 2
    if (args.test or args.test_all) and (args.daemon or args.once or args.task):
        print("[错误] --test/--test-all 是单模块黑盒测试，不能与 --daemon/--once/--task 同时使用。")
        return 2
    if args.test and args.test_all:
        print("[错误] --test 与 --test-all 不能同时使用。")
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
    if args.doctor:
        from nmd3.core.doctor import format_doctor_text, run_doctor
        result = run_doctor(cfg, BASE_DIR)
        print(format_doctor_text(result))
        return 0 if result["ok"] else 1
    if args.test or args.test_all:
        return _run_module_test_cli(args, cfg)
    if args.dry_run:
        print("[dry-run] 配置加载成功，将运行模块（不连接 ADB、不写 checkpoint/历史）:")
        if args.task:
            reg = get_task_registry()
            seen_dry = set()
            for tid in args.task:
                cls = reg.get(tid)
                if cls is not None and tid not in seen_dry:
                    seen_dry.add(tid)
                    print(f"  {tid:<24} {cls.display_name}")
        else:
            from nmd3.core.runner import order_task_classes

            for cls in order_task_classes(TASK_CLASSES, cfg):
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
