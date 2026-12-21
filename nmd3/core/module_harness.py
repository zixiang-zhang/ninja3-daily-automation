"""单模块黑盒测试台（module test harness）。

业界通用做法：一个 test harness + 注册表/插件式规格 + 参数化扫全部 +
结构化报告（类似 Storybook 隔离预览单个组件、MAA 调试单个节点）。
本项目里模块规格直接来自任务注册表（runner.TASK_CLASSES +
get_task_registry 别名），所以新模块只要写 BaseTask 子类并登记进
TASK_CLASSES，就自动出现在 GUI「单模块测试」页与 CLI --test 里，
零新增 UI/按钮代码，不用每个模块再搞一个一站式入口。

三种模式：
- inspect 离线检查：只验注册/配置/启用开关可读/预期清单，不连 ADB。
- dry     演练：inspect 全部检查 + 给出将单跑的计划，不操作游戏。
- live    实机单跑：只跑这一个模块（run_once only_task_ids），
          捕获日志与证据摘要，给出 verdict。

诚实标准：inspect/dry 通过只代表离线检查通过，未实机验证；
live 成功必须带证据摘要，空摘要降级 partial，不虚报。
报告落盘 logs/module_tests/（logs/ 已 gitignore），history.json
记录每个模块最近一次 verdict 与用户判定（符合预期/不符合）。
"""

from __future__ import annotations

import copy
import inspect as _inspect
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from nmd3.core.navigator import StopRequested
from nmd3.core.runner import TASK_CLASSES, DailyRunner, get_task_registry

logger = logging.getLogger("nmd3.module_harness")

MODES = ("inspect", "dry", "live")
MODE_LABELS = {"inspect": "离线检查", "dry": "演练", "live": "实机单跑"}
VERDICT_LABELS = {
    "pass": "通过",
    "fail": "未通过",
    "partial": "部分完成/未核验",
    "skipped": "已跳过",
    "todo": "TODO 未实现",
    "error": "异常",
    "not_run": "未执行",
}
# TaskResult.status -> harness verdict（如实映射，不美化）
_STATUS_TO_VERDICT = {
    "ok": "pass",
    "partial": "partial",
    "skipped": "skipped",
    "error": "fail",
}
GENERIC_EXPECTATIONS = (
    "成功判定以状态变化证据为准（次数归零/已领取/进度已满等），不以点击次数充数",
    "找不到入口或页面不符时如实报 partial/error 并留日志，不盲点、不乱逛",
    "不触碰未勾选的消费项（勾玉/龙玉/真钱护栏全程生效）",
    "结束后回到主界面或如实报告未能归位，不把烂摊子留给下一个模块",
)


# ----------------------------------------------------------------------
# 模块规格（注册表驱动，自动生成）
# ----------------------------------------------------------------------

def _spec_for(cls, is_alias: bool) -> Dict[str, Any]:
    try:
        source = str(Path(_inspect.getfile(cls)).name)
    except (TypeError, OSError):
        source = ""
    expectations = [str(e) for e in (getattr(cls, "expectations", ()) or ())]
    return {
        "task_id": cls.task_id,
        "display_name": cls.display_name,
        "class_name": cls.__name__,
        "source_file": source,
        "is_alias": is_alias,
        "idempotent": bool(getattr(cls, "idempotent", True)),
        "hub_key": str(getattr(cls, "hub_key", "") or ""),
        "expectations": expectations or list(GENERIC_EXPECTATIONS),
        "has_custom_expectations": bool(expectations),
    }


def list_module_specs() -> List[Dict[str, Any]]:
    """全部可测模块规格：TASK_CLASSES 顺序 + 注册表别名排在最后。"""
    specs = [_spec_for(cls, is_alias=False) for cls in TASK_CLASSES]
    main_ids = {cls.task_id for cls in TASK_CLASSES}
    for task_id, cls in get_task_registry().items():
        if task_id not in main_ids:
            specs.append(_spec_for(cls, is_alias=True))
    return specs


def get_module_spec(task_id: str) -> Optional[Dict[str, Any]]:
    for spec in list_module_specs():
        if spec["task_id"] == task_id:
            return spec
    return None


# ----------------------------------------------------------------------
# 报告落盘与用户判定
# ----------------------------------------------------------------------

def report_dir(base_dir: str | Path, cfg: Optional[dict] = None) -> Path:
    log_dir = "logs"
    if isinstance(cfg, dict):
        log_dir = str((cfg.get("logging", {}) or {}).get("log_dir", "logs") or "logs")
    return Path(base_dir) / log_dir / "module_tests"


def load_history(base_dir: str | Path, cfg: Optional[dict] = None) -> Dict[str, Any]:
    path = report_dir(base_dir, cfg) / "history.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_history(base_dir: str | Path, cfg: Optional[dict], history: Dict[str, Any]) -> None:
    path = report_dir(base_dir, cfg) / "history.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(history, ensure_ascii=False, indent=1), encoding="utf-8")


def _save_report(report: Dict[str, Any], base_dir: str | Path, cfg: Optional[dict]) -> str:
    folder = report_dir(base_dir, cfg)
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    path = folder / f"{report['task_id']}_{report['mode']}_{stamp}.json"
    report["report_path"] = str(path)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    history = load_history(base_dir, cfg)
    history[report["task_id"]] = {
        "verdict": report["verdict"],
        "mode": report["mode"],
        "finished_at": report["finished_at"],
        "summary": report["summary"],
        "report_path": str(path),
        # 新结果需要重新判定，旧判定不沿用
        "user_verdict": "",
        "user_note": "",
    }
    _save_history(base_dir, cfg, history)
    return str(path)


def record_user_verdict(
    report_or_task_id: Any,
    user_verdict: str,
    note: str = "",
    base_dir: str | Path = ".",
    cfg: Optional[dict] = None,
) -> Dict[str, Any]:
    """记录用户判定（符合预期/不符合），写回报告文件与 history 索引。"""
    normalized = {"符合": "符合预期", "符合预期": "符合预期", "pass": "符合预期",
                  "不符合": "不符合", "不符合预期": "不符合", "fail": "不符合"}.get(
        str(user_verdict).strip(), str(user_verdict).strip())
    report: Optional[Dict[str, Any]] = report_or_task_id if isinstance(report_or_task_id, dict) else None
    task_id = str(report["task_id"]) if report else str(report_or_task_id)
    if report is not None:
        report["user_verdict"] = normalized
        report["user_note"] = note
        path = report.get("report_path")
        if path and Path(path).exists():
            try:
                Path(path).write_text(
                    json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
            except OSError:
                pass
    history = load_history(base_dir, cfg)
    entry = history.setdefault(task_id, {"verdict": "", "mode": "", "finished_at": "",
                                         "summary": "", "report_path": ""})
    entry["user_verdict"] = normalized
    entry["user_note"] = note
    _save_history(base_dir, cfg, history)
    return entry


# ----------------------------------------------------------------------
# 黑盒执行
# ----------------------------------------------------------------------

class _LogCapture(logging.Handler):
    """把 live 运行期间的 nmd3 日志收进报告，并实时转发给 on_log。"""

    def __init__(self, sink: List[str], on_log: Optional[Callable[[str], None]]):
        super().__init__(level=logging.INFO)
        self._sink = sink
        self._on_log = on_log
        self.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s",
                                            datefmt="%H:%M:%S"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            line = self.format(record)
        except Exception:
            return
        self._sink.append(line)
        if self._on_log is not None:
            try:
                self._on_log(line)
            except Exception:
                pass


def _check(name: str, expected: str, actual: str, ok: bool) -> Dict[str, Any]:
    return {"name": name, "expected": expected, "actual": actual, "ok": bool(ok)}


def run_module_test(
    task_id: str,
    cfg: Optional[dict] = None,
    base_dir: str | Path = ".",
    mode: str = "inspect",
    expectation: str = "",
    stop_check: Optional[Callable[[], bool]] = None,
    pause_check: Optional[Callable[[], bool]] = None,
    on_log: Optional[Callable[[str], None]] = None,
    runner_factory: Optional[Callable[..., Any]] = None,
    save_report: bool = True,
) -> Dict[str, Any]:
    """在黑盒里测单个模块，返回结构化报告（未知模块/异常也不抛）。"""
    started = datetime.now()
    t0 = time.monotonic()
    cfg = cfg if isinstance(cfg, dict) else {}
    report: Dict[str, Any] = {
        "task_id": task_id,
        "display_name": "",
        "mode": mode,
        "mode_label": MODE_LABELS.get(mode, mode),
        "started_at": started.isoformat(timespec="seconds"),
        "finished_at": "",
        "duration_sec": 0.0,
        "verdict": "error",
        "verdict_label": VERDICT_LABELS["error"],
        "checks": [],
        "expectations": [],
        "expectation": expectation or "",
        "summary": "",
        "details": [],
        "logs": [],
        "user_verdict": "",
        "user_note": "",
        "report_path": "",
    }

    def finish(verdict: str, summary: str) -> Dict[str, Any]:
        report["verdict"] = verdict
        report["verdict_label"] = VERDICT_LABELS.get(verdict, verdict)
        report["summary"] = summary
        report["finished_at"] = datetime.now().isoformat(timespec="seconds")
        report["duration_sec"] = round(time.monotonic() - t0, 2)
        if save_report:
            try:
                _save_report(report, base_dir, cfg)
            except OSError as exc:  # 落盘失败不吞测试结论
                report["details"].append(f"报告落盘失败: {exc}")
        return report

    if mode not in MODES:
        report["checks"].append(_check("模式合法", "/".join(MODES), str(mode), False))
        return finish("error", f"未知测试模式: {mode}（可选 {'/'.join(MODES)}）")

    spec = get_module_spec(task_id)
    report["checks"].append(_check(
        "模块已注册", "在任务注册表中", task_id if spec else f"未找到 {task_id}", spec is not None))
    if spec is None:
        return finish("error", f"未知模块 {task_id}，用 --list-tasks 查看可用模块")
    report["display_name"] = spec["display_name"]
    report["expectations"] = spec["expectations"]

    report["checks"].append(_check(
        "配置可加载", "配置为字典", f"{len(cfg)} 个顶层键", isinstance(cfg, dict) and bool(cfg)))
    report["checks"].append(_check(
        "预期清单存在", "至少一条预期",
        f"{len(spec['expectations'])} 条{'（模块自带）' if spec['has_custom_expectations'] else '（通用）'}",
        bool(spec["expectations"])))

    # is_enabled 只读配置（已核对全部实现），nav=None 实例化安全；
    # 传配置深拷贝，离线检查绝不污染调用方配置。
    cls = get_task_registry()[task_id]
    try:
        enabled = bool(cls(None, copy.deepcopy(cfg)).is_enabled())
        report["checks"].append(_check(
            "启用开关可读", "is_enabled() 不抛异常",
            "当前配置下已启用" if enabled else "当前配置下未启用（单跑会强制执行）", True))
    except Exception as exc:
        report["checks"].append(_check(
            "启用开关可读", "is_enabled() 不抛异常", f"{type(exc).__name__}: {exc}", False))

    offline_ok = all(c["ok"] for c in report["checks"])
    if mode in ("inspect", "dry"):
        if mode == "dry":
            report["checks"].append(_check(
                "演练计划", "只单跑本模块、不连 ADB",
                f"将以 force_single 单跑 {task_id}，未操作游戏", True))
            offline_ok = all(c["ok"] for c in report["checks"])
        if offline_ok:
            label = "离线检查" if mode == "inspect" else "演练检查"
            return finish("pass", f"{label}通过，未实机验证（未连接模拟器、未操作游戏）")
        bad = "、".join(c["name"] for c in report["checks"] if not c["ok"])
        return finish("fail", f"离线检查未通过: {bad}（未实机验证）")

    # ---- live：只跑这一个模块 ----
    if not offline_ok:
        bad = "、".join(c["name"] for c in report["checks"] if not c["ok"])
        return finish("fail", f"离线检查未通过（{bad}），未启动实机单跑")

    logs: List[str] = report["logs"]
    handler = _LogCapture(logs, on_log)
    root_logger = logging.getLogger("nmd3")
    # 脱离 GUI/CLI 单独用 harness 时 nmd3 logger 可能还是默认 WARNING，
    # INFO 日志会在到达 handler 前被过滤掉；捕获期间临时放行并恢复。
    prev_level = root_logger.level
    if prev_level == logging.NOTSET or prev_level > logging.INFO:
        root_logger.setLevel(logging.INFO)
    root_logger.addHandler(handler)
    try:
        factory = runner_factory or (
            lambda c, b, stop_check=None, pause_check=None: DailyRunner(
                c, b, stop_check=stop_check, pause_check=pause_check))
        runner = factory(copy.deepcopy(cfg), base_dir,
                         stop_check=stop_check, pause_check=pause_check)
        results = runner.run_once(only_task_ids=[task_id], mode_label="单模块测试")
    except StopRequested:
        report["checks"].append(_check("实机执行", "跑完本模块", "用户停止", False))
        return finish("partial", "实机单跑已按请求停止，结果未核验")
    except Exception as exc:
        logger.exception("单模块测试异常: %s", task_id)
        report["checks"].append(_check(
            "实机执行", "跑完本模块", f"{type(exc).__name__}: {exc}", False))
        return finish("error", f"实机单跑异常: {exc}")
    finally:
        root_logger.removeHandler(handler)
        root_logger.setLevel(prev_level)

    if not results:
        report["checks"].append(_check("实机执行", "返回本模块结果", "无结果", False))
        return finish("partial", "实机单跑无结果（模块未启用或被跳过），未核验")

    result = results[0]
    status = str(getattr(result, "status", "error"))
    summary = str(getattr(result, "summary", "") or "")
    report["details"] = [str(d) for d in (getattr(result, "details", []) or [])]
    verdict = _STATUS_TO_VERDICT.get(status, "error")
    report["checks"].append(_check(
        "实机执行状态", "ok（证据判定成功）", f"{status}: {summary or '（无摘要）'}",
        status == "ok"))
    report["checks"].append(_check(
        "证据摘要", "成功必须带状态变化证据摘要", summary or "（空）", bool(summary)))
    if verdict == "pass" and not summary:
        verdict = "partial"
        summary = "模块报成功但无证据摘要，按证据标准降级为未核验"
    return finish(verdict, summary or f"实机单跑结束，状态 {status}")


def run_all_inspect(
    cfg: Optional[dict] = None,
    base_dir: str | Path = ".",
    save_report: bool = False,
) -> Dict[str, Any]:
    """参数化扫全部模块的离线检查，返回汇总计数与逐模块报告。"""
    reports = [run_module_test(spec["task_id"], cfg, base_dir, mode="inspect",
                               save_report=save_report)
               for spec in list_module_specs()]
    counts: Dict[str, int] = {}
    for r in reports:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    return {"total": len(reports), "counts": counts, "reports": reports}


def run_many_module_tests(
    task_ids: List[str],
    cfg: Optional[dict] = None,
    base_dir: str | Path = ".",
    mode: str = "inspect",
    expectation: str = "",
    stop_check: Optional[Callable[[], bool]] = None,
    pause_check: Optional[Callable[[], bool]] = None,
    on_log: Optional[Callable[[str], None]] = None,
    on_progress: Optional[Callable[[int, int, str, Optional[Dict[str, Any]]], None]] = None,
    runner_factory: Optional[Callable[..., Any]] = None,
    save_report: bool = True,
) -> Dict[str, Any]:
    """批量黑盒测试：按传入顺序（GUI 勾选顺序 / CLI 书写顺序）逐个执行。

    隔离机制：每模块独立报告独立落盘；模块间靠各自防干扰逻辑回主页/
    页面恢复（与全量日常串行一致），一般无冲突。某模块失败不中断
    后续；stop 后剩余模块记 not_run（不写 history，不覆盖其上次结论）。
    返回汇总：total/counts/reports/耗时，并落盘 batch 汇总 JSON。
    """
    ordered: List[str] = []
    for tid in task_ids or []:
        tid = str(tid).strip()
        if tid and tid not in ordered:
            ordered.append(tid)
    started = datetime.now()
    t0 = time.monotonic()
    reports: List[Dict[str, Any]] = []
    stopped = False
    for idx, task_id in enumerate(ordered):
        if stopped or (stop_check is not None and stop_check()):
            stopped = True
            spec = get_module_spec(task_id)
            reports.append({
                "task_id": task_id,
                "display_name": spec["display_name"] if spec else task_id,
                "mode": mode, "mode_label": MODE_LABELS.get(mode, mode),
                "verdict": "not_run", "verdict_label": VERDICT_LABELS["not_run"],
                "summary": "批量测试已停止，本模块未执行",
                "duration_sec": 0.0, "checks": [], "details": [], "logs": [],
                "expectation": expectation or "", "report_path": "",
                "user_verdict": "", "user_note": "",
            })
            continue
        if on_progress is not None:
            on_progress(idx + 1, len(ordered), task_id, None)
        report = run_module_test(
            task_id, cfg, base_dir, mode=mode, expectation=expectation,
            stop_check=stop_check, pause_check=pause_check, on_log=on_log,
            runner_factory=runner_factory, save_report=save_report)
        reports.append(report)
        if on_progress is not None:
            on_progress(idx + 1, len(ordered), task_id, report)
    counts: Dict[str, int] = {}
    for r in reports:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    batch: Dict[str, Any] = {
        "kind": "batch",
        "mode": mode,
        "mode_label": MODE_LABELS.get(mode, mode),
        "started_at": started.isoformat(timespec="seconds"),
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "duration_sec": round(time.monotonic() - t0, 2),
        "total": len(reports),
        "counts": counts,
        "task_ids": ordered,
        "reports": reports,
        "report_path": "",
    }
    if save_report and reports:
        try:
            folder = report_dir(base_dir, cfg)
            folder.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            path = folder / f"batch_{mode}_{stamp}.json"
            batch["report_path"] = str(path)
            path.write_text(json.dumps(batch, ensure_ascii=False, indent=1),
                            encoding="utf-8")
        except OSError:
            pass
    return batch


def exit_code_for_batch(batch: Dict[str, Any]) -> int:
    """批量退出码：全 pass=0；有 partial/skipped/todo/not_run=2；
    有 fail/error=1（与单模块语义一致地推广，fail 优先）。"""
    counts = batch.get("counts", {}) if isinstance(batch, dict) else {}
    if counts.get("fail") or counts.get("error"):
        return 1
    if any(counts.get(k) for k in ("partial", "skipped", "todo", "not_run")):
        return 2
    return 0


def format_batch_text(batch: Dict[str, Any]) -> str:
    """批量汇总汇报文本（GUI 结果区 / CLI 打印 / 复制共用）。"""
    counts = batch.get("counts", {})
    parts = [f"{VERDICT_LABELS.get(k, k)} {counts[k]}"
             for k in ("pass", "partial", "skipped", "fail", "error", "todo", "not_run")
             if counts.get(k)]
    lines = [
        f"批量测试汇总：共 {batch.get('total', 0)} 个模块"
        f"（{batch.get('mode_label', batch.get('mode', ''))}），"
        + ("，".join(parts) if parts else "无结果")
        + f"，总耗时 {batch.get('duration_sec', 0)}s",
    ]
    icons = {"pass": "✓", "fail": "✗", "error": "✗", "partial": "△",
             "skipped": "○", "todo": "△", "not_run": "－"}
    for i, r in enumerate(batch.get("reports", []), 1):
        lines.append(
            f"  {i}. {icons.get(r.get('verdict'), '○')} "
            f"{r.get('display_name') or r.get('task_id')}（{r.get('task_id')}）"
            f"[{r.get('verdict_label', r.get('verdict'))} · {r.get('duration_sec', 0)}s] "
            f"{r.get('summary', '')}")
    if batch.get("report_path"):
        lines.append(f"汇总文件：{batch['report_path']}")
    return "\n".join(lines)


def exit_code_for(verdict: str) -> int:
    """CLI 退出码：pass=0，partial/skipped/todo=2，fail/error=1。"""
    if verdict == "pass":
        return 0
    if verdict in ("partial", "skipped", "todo"):
        return 2
    return 1


def format_report_text(report: Dict[str, Any]) -> str:
    """人类可读报告文本（CLI 打印 / GUI 复制报告共用）。"""
    lines = [
        f"单模块测试报告：{report.get('display_name') or report.get('task_id')}"
        f"（{report.get('task_id')}）",
        f"模式：{report.get('mode_label', report.get('mode'))}  "
        f"结论：{report.get('verdict_label', report.get('verdict'))}  "
        f"耗时：{report.get('duration_sec', 0)}s",
    ]
    if report.get("expectation"):
        lines.append(f"我预期它应该：{report['expectation']}")
    lines.append(f"摘要：{report.get('summary', '')}")
    lines.append("检查项：")
    for c in report.get("checks", []):
        lines.append(f"  {'✓' if c['ok'] else '✗'} {c['name']}：{c['actual']}")
    if report.get("details"):
        lines.append("明细：" + "；".join(str(d) for d in report["details"]))
    if report.get("user_verdict"):
        note = f"（{report['user_note']}）" if report.get("user_note") else ""
        lines.append(f"用户判定：{report['user_verdict']}{note}")
    if report.get("report_path"):
        lines.append(f"报告文件：{report['report_path']}")
    return "\n".join(lines)
