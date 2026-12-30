"""单模块黑盒测试台的离线测试：注册表规格、verdict 映射、报告落盘、CLI。"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path
import yaml

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from nmd3.core.config import DEFAULT_CONFIG
from nmd3.core.module_harness import (
    exit_code_for,
    exit_code_for_batch,
    format_batch_text,
    format_report_text,
    get_module_spec,
    list_module_specs,
    load_history,
    record_user_verdict,
    run_all_inspect,
    apply_overrides,
    format_options_text,
    get_cfg_path,
    options_summary,
    parse_override_value,
    run_many_module_tests,
    run_module_test,
    spend_override_warnings,
)
from nmd3.core.runner import TASK_CLASSES, get_task_registry
from nmd3.tasks.base import TaskResult


def _cfg():
    return copy.deepcopy(DEFAULT_CONFIG)


def _cli_config(tmp_path):
    # CLI tests must not replace user verdicts in logs/module_tests/history.json.
    cfg = yaml.safe_load((BASE_DIR / "config.example.yaml").read_text(encoding="utf-8"))
    cfg.setdefault("logging", {})["log_dir"] = str(tmp_path)
    path = tmp_path / "inspect.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return str(path)


def test_specs_cover_whole_registry():
    specs = list_module_specs()
    assert len(specs) == len(get_task_registry())
    assert {s["task_id"] for s in specs} == set(get_task_registry())
    main_ids = [c.task_id for c in TASK_CLASSES]
    assert [s["task_id"] for s in specs[: len(main_ids)]] == main_ids
    aliases = [s for s in specs if s["is_alias"]]
    assert {s["task_id"] for s in aliases} == set(get_task_registry()) - set(main_ids)
    for spec in specs:
        assert spec["display_name"] and spec["expectations"], spec


def test_custom_expectations_present():
    for task_id in ("mail_claim", "daily_signin", "summon_free", "bounty_daily",
                    "mystery_shop", "limited_event_claim", "mode_3v3"):
        assert get_module_spec(task_id)["has_custom_expectations"], task_id
    assert get_module_spec("no_such_module") is None


def test_unknown_module_is_error_report(tmp_path):
    report = run_module_test("no_such_module", _cfg(), tmp_path)
    assert report["verdict"] == "error"
    assert exit_code_for(report["verdict"]) == 1
    assert Path(report["report_path"]).exists()


def test_inspect_report_structure_and_honest_label(tmp_path):
    report = run_module_test("mail_claim", _cfg(), tmp_path, mode="inspect",
                             expectation="领完邮件红点消失")
    assert report["verdict"] == "pass"
    assert "未实机验证" in report["summary"]
    assert report["expectation"] == "领完邮件红点消失"
    assert all(c["ok"] for c in report["checks"])
    saved = json.loads(Path(report["report_path"]).read_text(encoding="utf-8"))
    assert saved["task_id"] == "mail_claim" and saved["verdict"] == "pass"
    history = load_history(tmp_path, _cfg())
    assert history["mail_claim"]["verdict"] == "pass"
    assert history["mail_claim"]["mode"] == "inspect"


def test_dry_mode_never_claims_live(tmp_path):
    report = run_module_test("daily_signin", _cfg(), tmp_path, mode="dry")
    assert report["verdict"] == "pass"
    assert "未实机验证" in report["summary"] and "未操作游戏" in report["summary"]


def _fake_factory(result):
    class _FakeRunner:
        def __init__(self, cfg, base_dir, stop_check=None, pause_check=None):
            self.cfg = cfg

        def run_once(self, only_task_ids=None, mode_label=None):
            assert only_task_ids and len(only_task_ids) == 1
            return [result] if result is not None else []

    return _FakeRunner


def test_live_verdict_mapping(tmp_path):
    cases = [
        (TaskResult("邮件", "ok", "已领取 3 封，红点消失"), "pass"),
        (TaskResult("邮件", "partial", "入口未找到，未核验"), "partial"),
        (TaskResult("邮件", "skipped", "今日已完成"), "skipped"),
        (TaskResult("邮件", "error", "未捕获异常"), "fail"),
        (TaskResult("邮件", "ok", ""), "partial"),  # 成功无证据摘要 -> 降级
        (None, "partial"),  # 无结果
    ]
    for result, verdict in cases:
        report = run_module_test("mail_claim", _cfg(), tmp_path, mode="live",
                                 runner_factory=_fake_factory(result))
        assert report["verdict"] == verdict, (result, report)


def test_live_captures_logs_and_passes_stop_check(tmp_path):
    import logging

    seen = {}

    def factory(cfg, base_dir, stop_check=None, pause_check=None):
        seen["stop_check"] = stop_check
        seen["pause_check"] = pause_check

        class _Runner:
            def run_once(self, only_task_ids=None, mode_label=None):
                seen["only_task_ids"] = only_task_ids
                logging.getLogger("nmd3.fake").info("fake log line")
                return [TaskResult("邮件", "ok", "已领取，红点消失")]

        return _Runner()

    streamed = []
    report = run_module_test(
        "mail_claim", _cfg(), tmp_path, mode="live", runner_factory=factory,
        stop_check=lambda: False, pause_check=lambda: False,
        on_log=streamed.append)
    assert report["verdict"] == "pass"
    assert seen["only_task_ids"] == ["mail_claim"]
    assert seen["stop_check"] is not None and seen["pause_check"] is not None
    assert any("fake log line" in line for line in report["logs"])
    assert any("fake log line" in line for line in streamed)


def test_live_exception_is_error_not_raised(tmp_path):
    def boom(cfg, base_dir, stop_check=None, pause_check=None):
        raise RuntimeError("adb 连不上")

    report = run_module_test("mail_claim", _cfg(), tmp_path, mode="live",
                             runner_factory=boom)
    assert report["verdict"] == "error"
    assert "adb 连不上" in report["summary"]


def test_user_verdict_writeback(tmp_path):
    report = run_module_test("mail_claim", _cfg(), tmp_path, mode="inspect")
    entry = record_user_verdict(report, "不符合", "红点还在", tmp_path, _cfg())
    assert entry["user_verdict"] == "不符合" and entry["user_note"] == "红点还在"
    saved = json.loads(Path(report["report_path"]).read_text(encoding="utf-8"))
    assert saved["user_verdict"] == "不符合"
    assert "不符合" in format_report_text(report)
    # 新跑一次后旧判定不沿用
    run_module_test("mail_claim", _cfg(), tmp_path, mode="inspect")
    assert load_history(tmp_path, _cfg())["mail_claim"]["user_verdict"] == ""


def test_run_all_inspect_counts(tmp_path):
    result = run_all_inspect(_cfg(), tmp_path)
    assert result["total"] == len(get_task_registry())
    assert sum(result["counts"].values()) == result["total"]
    assert result["counts"].get("pass", 0) == result["total"]


def test_exit_codes():
    assert exit_code_for("pass") == 0
    assert exit_code_for("partial") == 2 and exit_code_for("skipped") == 2
    assert exit_code_for("fail") == 1 and exit_code_for("error") == 1


def test_cli_test_inspect_exit_code(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(BASE_DIR / "run_cli.py"), "--test", "mail_claim",
         "--config", _cli_config(tmp_path)],
        capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "未实机验证" in proc.stdout
    proc = subprocess.run(
        [sys.executable, str(BASE_DIR / "run_cli.py"), "--test", "mail_claim",
         "--daemon"],
        capture_output=True, text=True, timeout=60)
    assert proc.returncode == 2


def test_batch_order_failure_continues_and_summary(tmp_path):
    progress = []
    batch = run_many_module_tests(
        ["mail_claim", "no_such_module", "daily_signin"], _cfg(), tmp_path,
        mode="inspect",
        on_progress=lambda i, n, tid, r: progress.append((i, tid, r is not None)))
    # 顺序执行、中间失败不中断后续
    assert [r["task_id"] for r in batch["reports"]] == [
        "mail_claim", "no_such_module", "daily_signin"]
    assert batch["total"] == 3
    assert batch["counts"] == {"pass": 2, "error": 1}
    assert exit_code_for_batch(batch) == 1
    assert [x[1] for x in progress if not x[2]] == [
        "mail_claim", "no_such_module", "daily_signin"]
    # 汇总落盘 + 文本含每模块一行
    assert Path(batch["report_path"]).exists()
    text = format_batch_text(batch)
    assert "共 3 个模块" in text and "mail_claim" in text and "未通过" not in text.splitlines()[0]


def test_batch_stop_marks_remaining_not_run(tmp_path):
    calls = {"n": 0}

    def stop_after_first():
        calls["n"] += 1
        return calls["n"] > 1

    batch = run_many_module_tests(
        ["mail_claim", "daily_signin", "summon_free"], _cfg(), tmp_path,
        mode="inspect", stop_check=stop_after_first)
    assert [r["verdict"] for r in batch["reports"]] == ["pass", "not_run", "not_run"]
    assert exit_code_for_batch(batch) == 2
    # not_run 不写 history，不覆盖上次结论
    history = load_history(tmp_path, _cfg())
    assert "daily_signin" not in history and "summon_free" not in history


def test_batch_dedupes_and_exit_codes(tmp_path):
    batch = run_many_module_tests(
        ["mail_claim", "mail_claim"], _cfg(), tmp_path, mode="dry")
    assert batch["total"] == 1 and exit_code_for_batch(batch) == 0


def test_cli_test_multiple_modules(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(BASE_DIR / "run_cli.py"),
         "--test", "mail_claim,daily_signin",
         "--config", _cli_config(tmp_path)],
        capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "批量测试汇总" in proc.stdout and "共 2 个模块" in proc.stdout
    proc = subprocess.run(
        [sys.executable, str(BASE_DIR / "run_cli.py"),
         "--test", "mail_claim,no_such_module",
         "--config", _cli_config(tmp_path)],
        capture_output=True, text=True, timeout=120)
    assert proc.returncode == 1, proc.stdout + proc.stderr


def test_options_summary_and_temporary_overrides(tmp_path):
    cfg = _cfg()
    rows = options_summary("bounty_daily", cfg,
                           {"assembly.bounty.clear_own_s_bounty": True})
    text = format_options_text(rows)
    assert "清理自己普通S=开（临时，原关）" in text
    assert "无子选项" in format_options_text(options_summary("mail_claim", cfg))
    # override 只进副本，原配置不污染
    cfg2 = apply_overrides(cfg, {"assembly.bounty.clear_own_s_bounty": True})
    assert get_cfg_path(cfg, "assembly.bounty.clear_own_s_bounty") is False
    assert get_cfg_path(cfg2, "assembly.bounty.clear_own_s_bounty") is True
    # 报告记录生效选项与临时改动
    report = run_module_test(
        "bounty_daily", cfg, tmp_path, mode="inspect",
        overrides={"assembly.bounty.clear_own_s_bounty": True})
    assert report["overrides"] == {"assembly.bounty.clear_own_s_bounty": True}
    assert "临时" in report["options_text"]
    assert "生效选项" in format_report_text(report)
    assert get_cfg_path(cfg, "assembly.bounty.clear_own_s_bounty") is False


def test_parse_override_value_and_spend_warnings():
    assert parse_override_value("true") is True
    assert parse_override_value("false") is False
    assert parse_override_value("3") == 3
    assert parse_override_value("[A,S]") == ["A", "S"]
    assert parse_override_value("quick_join") == "quick_join"
    assert spend_override_warnings(
        {"daily.mystery_shop.jade_refresh_count": 2})
    assert not spend_override_warnings(
        {"daily.mystery_shop.jade_refresh_count": 0})


def test_cli_set_temporary_override(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(BASE_DIR / "run_cli.py"), "--test", "bounty_daily",
         "--config", _cli_config(tmp_path),
         "--set", "assembly.bounty.clear_own_s_bounty=true"],
        capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "清理自己普通S=开（临时" in proc.stdout


def test_doctor_and_failure_bundle(tmp_path):
    from nmd3.core.doctor import format_doctor_text, run_doctor
    result = run_doctor(_cfg(), BASE_DIR)
    assert result["total"] >= 7
    assert "Doctor 自检" in format_doctor_text(result)
    # 失败报告自动生成现场包（报告+摘要+日志）
    report = run_module_test("no_such_module", _cfg(), tmp_path, mode="inspect")
    assert report["verdict"] == "error"
    bundle = Path(report["bundle_path"])
    assert (bundle / "report.json").exists()
    assert (bundle / "summary.txt").exists()
    assert "失败现场包" in format_report_text(report)


def test_audit_harness_and_cli_edge_cases(tmp_path):
    # 1. SS+ min/max star override keeps ss_plus_allowed_stars strictly synced
    cfg = _cfg()
    cfg["assembly"]["bounty"]["ss_plus_allowed_stars"] = [1, 2, 3, 4, 5]
    cfg2 = apply_overrides(cfg, {"assembly.bounty.ss_plus_min_star": 2, "assembly.bounty.ss_plus_max_star": 3})
    assert cfg2["assembly"]["bounty"]["ss_plus_allowed_stars"] == [2, 3]

    # 2. Live mode isolates checkpoint.json via safety._disable_checkpoint_write
    seen_cfg = {}
    def _factory(c, base_dir, stop_check=None, pause_check=None):
        seen_cfg["flag"] = c.get("safety", {}).get("_disable_checkpoint_write")
        class _R:
            def run_once(self, only_task_ids=None, mode_label=None):
                return [TaskResult("邮件", "ok", "已核验")]
        return _R()
    rep = run_module_test("mail_claim", _cfg(), tmp_path, mode="live", runner_factory=_factory)
    assert rep["verdict"] == "pass" and seen_cfg["flag"] is True

    # 3. Empty batch exits non-zero; spend warnings handle case-insensitivity & dragon blood / cat lottery
    assert exit_code_for_batch({"total": 0, "counts": {}}) == 1
    assert spend_override_warnings({"daily.limit_shop_ss_scroll_blood": True})
    assert spend_override_warnings({"duel.arena.cat_lottery_enabled": True})
    assert spend_override_warnings({"daily.daily_silver_key_policy": "FREE_4000"})

    # 4. Empty --test or empty --set key rejected with exit code 2
    p1 = subprocess.run([sys.executable, str(BASE_DIR / "run_cli.py"), "--test", ",,,"],
                        capture_output=True, text=True, timeout=60)
    assert p1.returncode == 2
    p2 = subprocess.run([sys.executable, str(BASE_DIR / "run_cli.py"), "--test", "mail_claim", "--set", "=true"],
                        capture_output=True, text=True, timeout=60)
    assert p2.returncode == 2


def test_complete_option_specs_widgets_and_dynamic_overrides():
    from nmd3.core.module_harness import (
        MODULE_FRONT_PAGE,
        MODULE_OPTION_SPECS,
        MODULE_OPTION_WIDGETS,
        friendly_override_label,
    )

    cfg = _cfg()
    # Every registered task maps to a valid front page
    for tid in get_task_registry():
        assert tid in MODULE_FRONT_PAGE, f"Missing MODULE_FRONT_PAGE for {tid}"

    # Every option spec path resolves in DEFAULT_CONFIG and non-bool options have explicit widget metadata
    for tid, specs in MODULE_OPTION_SPECS.items():
        for path, label in specs:
            val = get_cfg_path(cfg, path)
            assert val is not None, f"Option path missing in DEFAULT_CONFIG: {tid} -> {path}"
            if not isinstance(val, bool):
                assert path in MODULE_OPTION_WIDGETS, f"Non-bool option missing widget spec: {tid} -> {path}"

    # Choice values display human-readable Chinese labels in summary
    rows_shop = options_summary("shop_all", cfg, {"daily.limit_shop_ss_scroll_count": 1})
    txt_shop = format_options_text(rows_shop)
    assert "SS卷轴每周次数=仅换1次（临时，原全部换完(无神龙1次/神龙2次)）" in txt_shop

    # Dynamic embedded sub-panel overrides appear in summary & spend warnings
    ov_ms = {
        "daily.mystery_shop.jade_buy_items.金钥匙": True,
        "daily.mystery_shop.jade_ninja_fragments.极刃血影": True,
    }
    rows_ms = options_summary("mystery_shop", cfg, ov_ms)
    txt_ms = format_options_text(rows_ms)
    assert "神秘商店·金钥匙(勾玉)=开（临时，原关）" in txt_ms
    assert "忍者碎片·极刃血影(勾玉)=开（临时，原关）" in txt_ms
    warns = spend_override_warnings(ov_ms)
    assert len(warns) == 2
    assert spend_override_warnings({"daily.mystery_shop.custom_jade_fragments": ["星穹小黑"]})
    assert not spend_override_warnings({"daily.mystery_shop.custom_jade_fragments": []})

    # Seasonal enabled override syncs seasonal_configs <-> seasonal_events; redeem_codes string normalizes to list
    cfg_sea = apply_overrides(cfg, {
        "region.seasonal_configs.镜界百器.enabled": True,
        "daily.redeem_codes": "CODE1, CODE2，CODE3",
    })
    assert cfg_sea["region"]["seasonal_events"]["镜界百器"] is True
    assert cfg_sea["daily"]["redeem_codes"] == ["CODE1", "CODE2", "CODE3"]
    assert friendly_override_label("region.seasonal_configs.镜界百器.enabled") == "镜界百器·启用"


if __name__ == "__main__":
    import inspect as _inspect
    import tempfile as _tempfile

    _tests = [
        (name, fn)
        for name, fn in list(globals().items())
        if name.startswith("test_") and callable(fn)
    ]
    for _name, _fn in _tests:
        _params = list(_inspect.signature(_fn).parameters)
        if _params == ["tmp_path"]:
            with _tempfile.TemporaryDirectory() as _td:
                _fn(Path(_td))
        elif not _params:
            _fn()
        else:
            raise RuntimeError(f"Unsupported params for {_name}: {_params}")
    print(f"ALL {len(_tests)} MODULE HARNESS TESTS PASSED!")
