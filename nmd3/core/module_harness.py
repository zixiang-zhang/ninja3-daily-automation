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
import re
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


def _safe_report_name(value: Any) -> str:
    """Keep untrusted CLI task/mode names inside the report directory."""
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", str(value))[:100].strip("_") or "unknown"


def _save_report(report: Dict[str, Any], base_dir: str | Path, cfg: Optional[dict]) -> str:
    folder = report_dir(base_dir, cfg)
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    path = folder / f"{_safe_report_name(report['task_id'])}_{_safe_report_name(report['mode'])}_{stamp}.json"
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
        if report.get("verdict") == "not_run":
            return load_history(base_dir, cfg).get(task_id, {})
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
    if (report is not None and entry.get("report_path") and
            report.get("report_path") != entry["report_path"]):
        # Older report may be judged separately; its verdict cannot overwrite
        # the last test's badge or history.
        return entry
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



# ----------------------------------------------------------------------
# 模块子选项规格（生效摘要 + 临时改选项）
# 每项: (config 点路径, 中文标签)。新模块有子选项时在这里加一行，
# 即自动进入 GUI 摘要/临时编辑与报告记录；未登记的模块按当前配置测。
# ----------------------------------------------------------------------

_BOUNTY_OPTIONS = [
    ("assembly.bounty.target_grades", "目标难度"),
    ("assembly.bounty.ss_plus_min_star", "SS+最低星"),
    ("assembly.bounty.ss_plus_max_star", "SS+最高星"),
    ("assembly.bounty.team_mode", "每日悬赏队伍方式"),
    ("assembly.bounty.claim_free_reward_count", "领每日免费奖励次数"),
    ("assembly.bounty.claim_daily_200_blood", "领每日200龙血"),
    ("assembly.bounty.buy_cd_books_ninbi", "忍币买C/D奖册"),
    ("assembly.bounty.clear_own_s_bounty", "清理自己普通S"),
    ("assembly.bounty.join_call_bounty", "加入召令悬赏"),
    ("assembly.bounty.camp_ss_plus_after_daily", "尾置专蹲SS+"),
    ("assembly.bounty.camp_ss_plus_minutes", "专蹲SS+限时(分)"),
    ("assembly.bounty.helper_enabled", "悬赏帮打工具人"),
    ("assembly.bounty.helper_grades", "帮打难度"),
    ("assembly.bounty.save_settlement_screenshots", "悬赏结算截图"),
    ("assembly.bounty.relay_slot", "悬赏接力槽位"),
    ("assembly.bounty.combat_mode", "战斗策略"),
    ("assembly.bounty.own_s_wait_team_sec", "自持S等队友(秒)"),
]

_ABYSS_CARD_OPTIONS = [
    ("parrot.clan.card_pct_enabled", "装备百分比伤害卡牌"),
    ("parrot.clan.card_pct_time", "百分比卡牌时间"),
    ("parrot.clan.card_normal_enabled", "装备普通卡牌"),
    ("parrot.clan.card_normal_time", "普通卡牌时间"),
    ("parrot.clan.boss_hp_timing", "BOSS血条装备时机"),
    ("parrot.clan.equip_method", "卡牌装备方式"),
]

# 每个模块对应的前置配置页签 (sidebar_key, 中文页签名)，便于单模块测试一键跳转
MODULE_FRONT_PAGE: Dict[str, tuple] = {
    "mail_claim": ("daily", "常规日常"),
    "daily_signin": ("daily", "常规日常"),
    "friend_rice_ball": ("daily", "常规日常"),
    "shop_all": ("shop_summon", "商店召唤"),
    "maotai_daily_gift": ("daily", "常规日常"),
    "summon_free": ("shop_summon", "商店召唤"),
    "limited_event_claim": ("daily", "常规日常"),
    "redeem_codes": ("daily", "常规日常"),
    "ninja_cabin_training": ("daily", "常规日常"),
    "beast_patrol": ("daily", "常规日常"),
    "clan_daily": ("combat_hubs", "悬赏竞技"),
    "clan_league": ("combat_hubs", "悬赏竞技"),
    "abyss_card_timing": ("combat_hubs", "悬赏竞技"),
    "arena_daily": ("combat_hubs", "悬赏竞技"),
    "mode_3v3": ("combat_hubs", "悬赏竞技"),
    "wudao_dahui": ("combat_hubs", "悬赏竞技"),
    "juesheng_xialu": ("combat_hubs", "悬赏竞技"),
    "rank_prestige_claim": ("daily", "常规日常"),
    "bounty_daily": ("combat_hubs", "悬赏竞技"),
    "village_trial": ("daily", "常规日常"),
    "workshop_daily": ("combat_hubs", "悬赏竞技"),
    "mimic_training": ("region", "地区活动"),
    "snow_realm_event": ("combat_hubs", "悬赏竞技"),
    "weekend_event": ("combat_hubs", "悬赏竞技"),
    "snow_realm_daily": ("combat_hubs", "悬赏竞技"),
    "battlepass_claim": ("daily", "常规日常"),
    "red_dot_sweep": ("daily", "常规日常"),
    "region_hangup": ("region", "地区活动"),
    "call_bounty_camp": ("combat_hubs", "悬赏竞技"),
    "shenlong_contract": ("shop_summon", "商店召唤"),
    "mystery_shop": ("shop_summon", "商店召唤"),
    "bounty_shop_books": ("combat_hubs", "悬赏竞技"),
}

MODULE_OPTION_SPECS: Dict[str, List[tuple]] = {
    "friend_rice_ball": [
        ("daily.friend_rice_ball", "好友饭团回赠领取"),
        ("daily.friend_list_extra_send", "好友列表补送饭团"),
    ],
    "bounty_daily": _BOUNTY_OPTIONS,
    "call_bounty_camp": _BOUNTY_OPTIONS,
    "summon_free": [
        ("daily.summon_free_silver", "白银武库·银钥匙"),
        ("daily.daily_silver_key_policy", "银钥匙策略"),
        ("daily.summon_free_seal_refine", "咒印免费炼化"),
        ("daily.summon_10day_signin", "返场十日签到"),
    ],
    "shop_all": [
        ("daily.shenlong_contract", "神龙契约领取"),
        ("daily.limit_shop_free_claim", "限购每周免费(1万忍币)"),
        ("daily.limit_shop_ss_scroll_blood", "2000龙血换SS图卷"),
        ("daily.limit_shop_ss_scroll_count", "SS卷轴每周次数"),
        ("assembly.bounty.buy_cd_books_ninbi", "忍币买C/D奖册"),
        ("daily.mystery_shop.enabled", "神秘商店扫货"),
        ("daily.mystery_shop.jade_refresh_count", "勾玉刷新次数"),
        ("daily.mystery_shop.max_buy_per_slot", "单格买满上限"),
    ],
    "maotai_daily_gift": [
        ("daily.maotai_daily_gift", "猫太酬宾礼(免费每周惊喜)"),
    ],
    "mystery_shop": [
        ("daily.mystery_shop.jade_refresh_count", "勾玉刷新次数"),
        ("daily.mystery_shop.max_buy_per_slot", "单格买满上限"),
    ],
    "shenlong_contract": [
        ("daily.shenlong_contract", "神龙契约领取"),
    ],
    "bounty_shop_books": [
        ("assembly.bounty.buy_cd_books_ninbi", "忍币买C/D奖册"),
    ],
    "arena_daily": [
        ("duel.arena.claim_daily_rank_reward", "每日排行榜奖励"),
        ("duel.arena.boss_lady_quiz", "老板娘问答(自学习10题)"),
        ("duel.arena.claim_weekly_challenge", "周常挑战领奖"),
        ("duel.arena.cat_lottery_enabled", "猫猫抽奖(竞技币)"),
        ("duel.arena.cat_lottery_claim_chests", "猫猫领累计箱"),
        ("duel.arena.difficulty", "难度模式"),
        ("duel.arena.first_group_entry", "首次进组"),
        ("duel.arena.run_until_weekly_done", "清完周常挑战(3/3)"),
        ("duel.arena.free_blessing", "免费祝福"),
        ("duel.arena.use_opening_sprint", "开场冲刺"),
        ("duel.arena.use_substitute_scroll", "替身卷轴"),
        ("duel.arena.use_resurrection_doll", "复活人偶"),
        ("duel.arena.free_relay", "每日免费接力"),
        ("duel.arena.relay_slot", "竞技场接力槽位"),
        ("duel.arena.allow_paid_relay", "允许勾玉接力"),
        ("duel.arena.combat_mode", "战斗策略"),
    ],
    "mode_3v3": [
        ("duel.mode_3v3.device_profile", "跑图设备"),
        ("duel.mode_3v3.card_group", "卡组选择"),
        ("duel.mode_3v3.task_count", "任务数量"),
        ("duel.mode_3v3.time_limit", "任务限时"),
        ("duel.mode_3v3.difficulty", "战场难度"),
        ("duel.mode_3v3.claim_limited", "限定活动奖励领取"),
        ("duel.mode_3v3.claim_charging", "赛季充电站奖励领取"),
        ("duel.mode_3v3.claim_rewards_only", "仅领奖(不开匹配)"),
        ("duel.mode_3v3.auto_match_enabled", "自动匹配打满任务"),
        ("duel.mode_3v3.relay_enabled", "阵亡自动接力"),
        ("duel.mode_3v3.auto_like_teammates", "结算自动给队友点赞"),
        ("duel.mode_3v3.max_matches", "单次上限(场)"),
    ],
    "clan_daily": [
        ("clan.pray_free", "免费祈福(0/5)"),
        ("clan.pray_jade_count", "额外勾玉祈福"),
        ("clan.boss_claim_and_run", "家族首领领奖/参战"),
        ("clan.prep_dungeon", "备战副本领奖/参战"),
        ("clan.prep_bats_timed_route", "蝙蝠定时跑法(匹配阵容)"),
        ("clan.prep_no_progress_rounds", "备战连续无进展停局数"),
        ("clan.clan_war", "家族战领宝箱"),
        ("clan.clan_war_auto_join_team", "自动打一场团队战"),
        ("clan.clan_war_patrol_minutes", "家族战巡逻上限(分)"),
        ("clan.abyss_enabled", "深渊挑战(周五20:00)"),
        ("clan.abyss_card_equip_enabled", "深渊一键装配卡牌"),
        ("clan.abyss_auto_leave_if_leader", "队长自动退房防卡"),
        ("clan.abyss_auto_leave_timeout_sec", "深渊退房超时(秒)"),
    ] + _ABYSS_CARD_OPTIONS,
    "region_hangup": [
        ("region.clan_boss", "家族BOSS"),
        ("region.story_boss", "首领BOSS"),
        ("region.story_boss_min_level", "首领最低等级"),
        ("region.story_boss_max_level", "首领最高等级"),
        ("region.mentor_boss", "师徒BOSS"),
        ("region.weekend_ghost_hunt", "讨伐鬼族(周末)"),
        ("region.watch_clan_chat", "巡检家族聊天BOSS"),
        ("region.duration_minutes", "无车兜底超时(分)"),
        ("region.room_wait_timeout_sec", "房主挂机退房(秒)"),
        ("region.relay_slot", "地区接力槽位"),
        ("region.combat_mode", "战斗策略"),
        ("region.auto_shout_enabled", "地区自动喊话(慎用)"),
        ("region.auto_shout_interval_sec", "喊话间隔(秒)"),
        ("region.auto_shout_text", "喊话内容(≤50字)"),
    ],
    "battlepass_claim": [
        ("daily.battlepass_mode", "战令模式"),
    ],
    "redeem_codes": [
        ("daily.redeem_auto_fetch", "自动联网抓码(BWIKI)"),
        ("daily.redeem_include_permanent", "顺带尝试常驻码"),
        ("daily.redeem_auto_claim_mail", "兑换成功自动领邮"),
        ("daily.redeem_codes", "手动补充码"),
        ("daily.redeem_custom_url", "自定义源URL"),
    ],
    "beast_patrol": [
        ("daily.beast_patrol.location", "巡逻地点"),
        ("daily.beast_patrol.extra_food", "使用额外口粮"),
    ],
    "village_trial": [
        ("daily.village_trial.resource_priority", "6格资源优先级"),
    ],
    "workshop_daily": [
        ("assembly.workshop_daily.bounty_challenge_minutes", "工坊赏金限时(分)"),
        ("assembly.workshop_daily.max_run_seconds", "单局最长秒数"),
        ("assembly.workshop_daily.combat_mode", "战斗策略"),
    ],
    "snow_realm_event": [
        ("assembly.snow_realm_event.combat_mode", "战斗策略"),
    ],
    "mimic_training": [
        ("region.seasonal_configs.拟态特训.difficulty", "普通模式难度"),
        ("region.seasonal_configs.拟态特训.do_daily_tasks", "做每日任务并领奖"),
        ("region.seasonal_configs.拟态特训.auto_sell_highest", "达底价出售β核心（自家优先）"),
        ("region.seasonal_configs.拟态特训.min_sell_price", "最低出售价(β币)"),
        ("parrot.relay_extra.拟态特训接力.enabled", "启用拟态特训接力"),
        ("parrot.relay_extra.拟态特训接力.slot1", "接力槽位"),
    ],
    "weekend_event": [
        ("assembly.weekend_events.auto_play_matches", "开放时自动打局"),
        ("parrot.weekend_detail.taofa_guizu_enabled", "讨伐鬼族（自开房间）"),
        ("assembly.weekend_events.max_matches", "最多局数"),
        ("assembly.weekend_events.combat_mode", "战斗策略"),
    ],
    "limited_event_claim": [
        ("daily.limited_event_claim", "顶部版本活动领奖"),
        ("daily.cum_recharge_daily", "累充每日免费奖励"),
    ],
    "rank_prestige_claim": [
        ("daily.rank_auto_do_daily_quests", "自动完成忍阶每日任务"),
    ],
    "juesheng_xialu": [
        ("parity.juesheng_xialu.auto_combat", "自动战斗(高段位慎用)"),
        ("parity.juesheng_xialu.max_matches", "单次最多局数"),
        ("parity.juesheng_xialu.max_run_seconds", "单局最长秒数"),
    ],
    "snow_realm_daily": [
        ("parity.snow_realm_daily.auto_combat", "自动战斗"),
        ("parity.snow_realm_daily.modes", "执行模式"),
        ("parity.snow_realm_daily.max_matches_per_mode", "每模式最多局数"),
        ("parity.snow_realm_daily.max_total_minutes", "总时长上限(分)"),
        ("parity.snow_realm_daily.max_run_seconds", "单局最长秒数"),
    ],
    "abyss_card_timing": [
        ("parity.abyss_card_timing.timing", "装备时机"),
        ("parity.abyss_card_timing.delay_seconds", "延迟秒数"),
    ] + _ABYSS_CARD_OPTIONS,
    "wudao_dahui": [
        ("parrot.duel.wudao_points", "武道会积分赛"),
        ("parrot.duel.wudao_guess", "武道会竞猜（待开放核验）"),
        ("parrot.duel.wudao_claim_rewards", "领取参赛奖励和头像"),
        ("parrot.duel.wudao_guess_screenshot", "竞猜奖励截图（待开放核验）"),
    ],
}

# 控件规格表：让「单模块测试」直接复用前置设置页同款控件（下拉框/微调框/多选圆点/6格优先级等），
# 而不是裸文本输入框。key 为配置点路径。
_STAR_CHOICES = [(n, f"{n}星") for n in range(1, 7)]
_ABYSS_TIME_CHOICES = [(f"20:{m:02d}后", f"20:{m:02d}后") for m in range(0, 60, 5)]
_ABYSS_HP_CHOICES = [("满血才装备", "满血才装备")] + [(f">={n}%血条才装备", f">={n}%血条才装备") for n in (70, 60, 50, 40, 30, 20, 10)]
_COMBAT_CHOICES = [("auto", "自动开大/武器"), ("idle", "纯挂机")]
_RELAY_02_CHOICES = [(0, "不接力"), (1, "位置1"), (2, "位置2")]
_RELAY_12_CHOICES = [(1, "位置1"), (2, "位置2")]
_GRADE_MULTI_CHOICES = [("D", "D"), ("C", "C"), ("B", "B"), ("A", "A"), ("S", "S"), ("SS+", "SS+")]

MODULE_OPTION_WIDGETS: Dict[str, Dict[str, Any]] = {
    # 悬赏令
    "assembly.bounty.target_grades": {"kind": "multicheck", "choices": _GRADE_MULTI_CHOICES, "wide": True},
    "assembly.bounty.helper_grades": {"kind": "multicheck", "choices": _GRADE_MULTI_CHOICES, "wide": True},
    "assembly.bounty.ss_plus_min_star": {"kind": "choice", "choices": _STAR_CHOICES, "width": 7},
    "assembly.bounty.ss_plus_max_star": {"kind": "choice", "choices": _STAR_CHOICES, "width": 7},
    "assembly.bounty.team_mode": {
        "kind": "choice",
        "choices": [("quick_join", "快捷加入陌生人队伍"), ("create_room", "自己创建队伍邀请族员好友")],
        "width": 24,
        "wide": True,
    },
    "assembly.bounty.camp_ss_plus_minutes": {"kind": "int", "lo": 0, "hi": 360, "step": 10},
    "assembly.bounty.relay_slot": {"kind": "choice", "choices": _RELAY_02_CHOICES, "width": 9},
    "assembly.bounty.combat_mode": {"kind": "choice", "choices": _COMBAT_CHOICES, "width": 13},
    "assembly.bounty.own_s_wait_team_sec": {"kind": "int", "lo": 60, "hi": 900, "step": 30},
    # 商店与召唤
    "daily.daily_silver_key_policy": {
        "kind": "choice",
        "choices": [("free_only", "仅免费"), ("free_4000", "免费|4000"), ("free_4000_8000", "免费|4000|8000")],
        "width": 14,
    },
    "daily.limit_shop_ss_scroll_count": {
        "kind": "choice",
        "choices": [(1, "仅换1次"), (2, "全部换完(无神龙1次/神龙2次)")],
        "width": 24,
        "wide": True,
    },
    "daily.mystery_shop.jade_refresh_count": {"kind": "int", "lo": 0, "hi": 5, "step": 1},
    "daily.mystery_shop.max_buy_per_slot": {
        "kind": "choice",
        "choices": [(0, "默认全买"), (1, "最多1个"), (2, "最多2个"), (3, "最多3个")],
        "width": 10,
    },
    # 战令 / 兑换码 / 巡逻 / 忍村试炼
    "daily.battlepass_mode": {
        "kind": "choice",
        "choices": [("all", "领取所有奖励"), ("daily_only", "仅领取每日试炼")],
        "width": 14,
    },
    "daily.redeem_codes": {"kind": "list_str", "wide": True, "placeholder": "逗号隔开，如: 码1,码2"},
    "daily.redeem_custom_url": {"kind": "text", "wide": True},
    "daily.beast_patrol.location": {
        "kind": "choice",
        "choices": [
            ("忍村", "忍村 (2h·兽粮x2·忍币)"),
            ("忍之谷", "忍之谷 (4h·兽粮x4·忍币)"),
            ("竹叶寨", "竹叶寨 (8h夜间21-2点·兽粮x8·忍币)"),
            ("雾之湖", "雾之湖 (2h·兽粮x2·经验值)"),
            ("雷王山", "雷王山 (4h·兽粮x4·锤子·需雷龙)"),
            ("云之国", "云之国 (经验值·需云狐)"),
        ],
        "width": 30,
        "wide": True,
    },
    "daily.village_trial.resource_priority": {
        "kind": "slots",
        "count": 6,
        "choices": ["忍币", "随机纹石", "锤子"],
        "wide": True,
    },
    # 竞技场
    "duel.arena.difficulty": {
        "kind": "choice",
        "choices": [("经典模式", "经典模式"), ("疾风模式", "疾风模式")],
        "width": 10,
    },
    "duel.arena.relay_slot": {"kind": "choice", "choices": _RELAY_12_CHOICES, "width": 9},
    "duel.arena.combat_mode": {"kind": "choice", "choices": _COMBAT_CHOICES, "width": 13},
    # 3V3
    "duel.mode_3v3.device_profile": {
        "kind": "choice",
        "choices": [(x, x) for x in ("高配电脑", "中配设备", "低配设备")],
        "width": 10,
    },
    "duel.mode_3v3.card_group": {
        "kind": "choice",
        "choices": [(f"卡组{i}", f"卡组{i}") for i in range(1, 8)],
        "width": 9,
    },
    "duel.mode_3v3.task_count": {
        "kind": "choice",
        "choices": [(str(i), str(i)) for i in range(1, 6)],
        "width": 7,
    },
    "duel.mode_3v3.time_limit": {
        "kind": "choice",
        "choices": [(x, x) for x in ("50分钟", "60分钟", "70分钟", "80分钟", "90分钟", "120分钟", "不限时")],
        "width": 9,
    },
    "duel.mode_3v3.difficulty": {
        "kind": "choice",
        "choices": [(x, x) for x in ("新手", "普通", "精锐", "困难", "危险", "噩梦", "无双", "天元")],
        "width": 8,
    },
    "duel.mode_3v3.max_matches": {"kind": "int", "lo": 1, "hi": 20, "step": 1},
    # 家族与深渊
    "clan.pray_jade_count": {"kind": "int", "lo": 0, "hi": 4, "step": 1},
    "clan.prep_no_progress_rounds": {"kind": "int", "lo": 1, "hi": 5, "step": 1},
    "clan.clan_war_patrol_minutes": {"kind": "int", "lo": 0, "hi": 240, "step": 10},
    "clan.abyss_auto_leave_timeout_sec": {"kind": "int", "lo": 30, "hi": 240, "step": 15},
    "parrot.clan.card_pct_time": {"kind": "choice", "choices": _ABYSS_TIME_CHOICES, "width": 11},
    "parrot.clan.card_normal_time": {"kind": "choice", "choices": _ABYSS_TIME_CHOICES, "width": 11},
    "parrot.clan.boss_hp_timing": {"kind": "choice", "choices": _ABYSS_HP_CHOICES, "width": 16},
    "parrot.clan.equip_method": {
        "kind": "choice",
        "choices": [
            ("逐张卡牌装备(装备过程耗费6秒)", "逐张卡牌装备(装备过程耗费6秒)"),
            ("一键装配(请提前把废弃的卡牌上锁)", "一键装配(请提前把废弃的卡牌上锁)"),
        ],
        "width": 32,
        "wide": True,
    },
    "parity.abyss_card_timing.timing": {
        "kind": "choice",
        "choices": [("boss", "BOSS出现时"), ("immediate", "开局立即"), ("delay", "延迟后"), ("never", "不装备")],
        "width": 13,
    },
    "parity.abyss_card_timing.delay_seconds": {"kind": "int", "lo": 0, "hi": 600, "step": 5},
    # 地区挂机
    "region.story_boss_min_level": {"kind": "int", "lo": 10, "hi": 150, "step": 10},
    "region.story_boss_max_level": {"kind": "int", "lo": 10, "hi": 150, "step": 10},
    "region.duration_minutes": {"kind": "int", "lo": 0, "hi": 180, "step": 5},
    "region.room_wait_timeout_sec": {"kind": "int", "lo": 25, "hi": 240, "step": 5},
    "region.relay_slot": {"kind": "choice", "choices": _RELAY_02_CHOICES, "width": 9},
    "region.combat_mode": {"kind": "choice", "choices": _COMBAT_CHOICES, "width": 13},
    "region.auto_shout_interval_sec": {"kind": "int", "lo": 30, "hi": 600, "step": 15},
    "region.auto_shout_text": {"kind": "text", "wide": True},
    # 工坊 / 周末 / 雪落 / 决胜狭路
    "assembly.workshop_daily.bounty_challenge_minutes": {"kind": "int", "lo": 0, "hi": 90, "step": 5},
    "assembly.workshop_daily.max_run_seconds": {"kind": "int", "lo": 30, "hi": 600, "step": 15},
    "assembly.workshop_daily.combat_mode": {"kind": "choice", "choices": _COMBAT_CHOICES, "width": 13},
    "assembly.snow_realm_event.combat_mode": {"kind": "choice", "choices": _COMBAT_CHOICES, "width": 13},
    "region.seasonal_configs.拟态特训.difficulty": {
        "kind": "choice",
        "choices": [("入门", "入门"), ("标准", "标准"), ("精英", "精英")],
        "width": 8,
    },
    "region.seasonal_configs.拟态特训.min_sell_price": {"kind": "int", "lo": 300, "hi": 525, "step": 10},
    "parrot.relay_extra.拟态特训接力.slot1": {
        "kind": "choice",
        "choices": [("位置1", "位置1"), ("位置2", "位置2")],
        "width": 8,
    },
    "assembly.weekend_events.max_matches": {"kind": "int", "lo": 1, "hi": 20, "step": 1},
    "assembly.weekend_events.combat_mode": {"kind": "choice", "choices": _COMBAT_CHOICES, "width": 13},
    "parity.juesheng_xialu.max_matches": {"kind": "int", "lo": 1, "hi": 10, "step": 1},
    "parity.juesheng_xialu.max_run_seconds": {"kind": "int", "lo": 30, "hi": 600, "step": 15},
    "parity.snow_realm_daily.modes": {
        "kind": "multicheck",
        "choices": [("multi", "多人模式"), ("single", "单人模式")],
        "wide": True,
    },
    "parity.snow_realm_daily.max_matches_per_mode": {"kind": "int", "lo": 1, "hi": 10, "step": 1},
    "parity.snow_realm_daily.max_total_minutes": {"kind": "int", "lo": 1, "hi": 90, "step": 5},
    "parity.snow_realm_daily.max_run_seconds": {"kind": "int", "lo": 30, "hi": 600, "step": 30},
}

# 临时改到这些路径且值非零/为真时，实机确认必须醒目提示（花资源护栏）
SPEND_OPTION_HINTS = ("jade", "勾玉", "paid", "付费", "龙玉", "ss_scroll_blood", "cat_lottery", "extra_food")


def get_option_widget_spec(path: str) -> Dict[str, Any]:
    return dict(MODULE_OPTION_WIDGETS.get(str(path), {}))


def friendly_override_label(path: str) -> str:
    """将嵌套子项路径（神秘商店道具/忍者碎片/周期复刻活动等）转为易读中文标签。"""
    p = str(path)
    if p.startswith("daily.mystery_shop.buy_items."):
        name = p.split(".", 3)[-1]
        return f"神秘商店·{name}(忍币/饭团)"
    if p.startswith("daily.mystery_shop.jade_buy_items."):
        name = p.split(".", 3)[-1]
        return f"神秘商店·{name}(勾玉)"
    if p == "daily.mystery_shop.custom_jade_fragments":
        return "补充新忍者碎片(勾玉)"
    if p.startswith("daily.mystery_shop.jade_ninja_fragments."):
        name = p.split(".", 3)[-1]
        return f"忍者碎片·{name}(勾玉)"
    if p.startswith("region.seasonal_configs."):
        parts = p.split(".")
        if len(parts) >= 4:
            ev, fld = parts[2], parts[3]
            fld_map = {
                "enabled": "启用", "difficulties": "难度", "difficulty": "难度",
                "skip_exhausted": "不打枯竭", "fallback_policy": "兜底策略",
                "accept_invite": "接受邀请", "rank_limit": "忍阶限制",
                "solo_mode_enabled": "单人模式", "solo_mode_policy": "单人局数",
                "min_level": "最低等级", "max_level": "最高等级",
                "special_boss": "特殊BOSS", "reward_screenshot": "奖励截图",
                "do_daily_tasks": "做每日任务", "deck": "卡组",
                "rescue_mode": "救援模式", "card_throw_timing": "扔卡时机",
                "tower_climb": "幻音塔爬塔", "tower_daily": "幻音塔每日",
                "tower_target_floor": "目标层数", "tower_drop_on_fail": "失败降层",
                "relay_slot": "接力槽位",
            }
            return f"{ev}·{fld_map.get(fld, fld)}"
    if p.startswith("region.seasonal_events."):
        name = p.split(".", 2)[-1]
        return f"轮换招募·{name}"
    return p


def get_cfg_path(cfg: dict, path: str, default=None):
    cur = cfg
    for part in str(path).split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def set_cfg_path(cfg: dict, path: str, value) -> None:
    parts = str(path).split(".")
    cur = cfg
    for part in parts[:-1]:
        nxt = cur.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[part] = nxt
        cur = nxt
    cur[parts[-1]] = value


def apply_overrides(cfg: dict, overrides: Optional[dict]) -> dict:
    """返回应用临时覆盖后的配置深拷贝；原 cfg 不被污染，绝不写文件。"""
    out = copy.deepcopy(cfg) if isinstance(cfg, dict) else {}
    ov = overrides or {}
    for path, value in ov.items():
        val = copy.deepcopy(value)
        if str(path) in ("daily.redeem_codes", "daily.mystery_shop.custom_jade_fragments") and isinstance(val, str):
            val = [x.strip() for x in val.replace("，", ",").split(",") if x.strip()]
        set_cfg_path(out, str(path), val)
    # 覆盖 SS+ 最低/最高星时同步更新遗留 ss_plus_allowed_stars，避免旧配置压制新区间
    if (
        ("assembly.bounty.ss_plus_min_star" in ov or "assembly.bounty.ss_plus_max_star" in ov)
        and "assembly.bounty.ss_plus_allowed_stars" not in ov
    ):
        b = out.get("assembly", {}).get("bounty")
        if isinstance(b, dict):
            lo = max(1, min(6, int(b.get("ss_plus_min_star", 1))))
            hi = max(lo, min(6, int(b.get("ss_plus_max_star", 5))))
            b["ss_plus_min_star"] = lo
            b["ss_plus_max_star"] = hi
            b["ss_plus_allowed_stars"] = list(range(lo, hi + 1))
    # 同步 6 大周期活动 seasonal_configs.<ev>.enabled <-> seasonal_events.<ev>
    six_events = ("镜界百器", "异鬼活动", "拟态特训", "天权演武", "幽狱永镇", "海音长鸣")
    for ev_k in six_events:
        cfg_p = f"region.seasonal_configs.{ev_k}.enabled"
        ev_p = f"region.seasonal_events.{ev_k}"
        if cfg_p in ov and ev_p not in ov:
            set_cfg_path(out, ev_p, bool(ov[cfg_p]))
        elif ev_p in ov and cfg_p not in ov:
            set_cfg_path(out, cfg_p, bool(ov[ev_p]))
    return out


def _format_option_value(value, path: str = "") -> str:
    if isinstance(value, bool):
        return "开" if value else "关"
    spec = MODULE_OPTION_WIDGETS.get(str(path), {}) if path else {}
    if spec.get("kind") == "choice":
        for raw, lbl in spec.get("choices", ()):
            if value == raw:
                return str(lbl)
    if spec.get("kind") == "multicheck" and isinstance(value, (list, tuple)):
        lbl_map = {raw: lbl for raw, lbl in spec.get("choices", ())}
        return "/".join(str(lbl_map.get(v, v)) for v in value) or "（空）"
    if isinstance(value, (list, tuple)):
        return "/".join(str(v) for v in value) or "（空）"
    return str(value)


def options_summary(task_id: str, cfg: dict,
                    overrides: Optional[dict] = None) -> List[Dict[str, Any]]:
    """模块生效选项清单：标签/生效值/是否临时改动/原值（含动态嵌入子项的临时改动）。"""
    overrides = overrides or {}
    effective = apply_overrides(cfg, overrides) if overrides else cfg
    rows = []
    seen = set()
    for path, label in MODULE_OPTION_SPECS.get(task_id, []):
        seen.add(path)
        original = get_cfg_path(cfg, path)
        value = get_cfg_path(effective, path)
        overridden = path in overrides or value != original
        rows.append({
            "path": path, "label": label, "value": value,
            "value_text": _format_option_value(value, path),
            "overridden": overridden,
            "original": original,
            "original_text": _format_option_value(original, path),
        })
    for path in overrides:
        if path in seen:
            continue
        original = get_cfg_path(cfg, path)
        value = get_cfg_path(effective, path)
        rows.append({
            "path": path, "label": friendly_override_label(path), "value": value,
            "value_text": _format_option_value(value, path),
            "overridden": True,
            "original": original,
            "original_text": _format_option_value(original, path),
        })
    return rows


def format_options_text(rows: List[Dict[str, Any]]) -> str:
    if not rows:
        return "无子选项，按当前配置测"
    parts = []
    for r in rows:
        if r["overridden"]:
            parts.append(f"{r['label']}={r['value_text']}（临时，原{r['original_text']}）")
        else:
            parts.append(f"{r['label']}={r['value_text']}")
    return "，".join(parts)


def spend_override_warnings(overrides: Optional[dict]) -> List[str]:
    """临时改动里涉及花资源的项（实机确认醒目提示用）。"""
    out = []
    for path, value in (overrides or {}).items():
        p_low = str(path).lower()
        lbl = friendly_override_label(str(path))
        val_txt = _format_option_value(value, str(path))
        if "silver_key_policy" in p_low:
            if str(value).strip().lower() not in ("", "free_only"):
                out.append(f"{lbl} 临时改为 {val_txt}（涉及消耗银钥匙/忍币）")
            continue
        if any(h in p_low for h in SPEND_OPTION_HINTS) and value not in (0, False, "", None, []):
            out.append(f"{lbl} 临时改为 {val_txt}（涉及花资源）")
    return out


def parse_override_value(text: str):
    """CLI --set 值解析：true/false、整数、[a,b] 列表，其余按字符串。"""
    t = str(text).strip()
    if t.lower() in ("true", "yes", "on"):
        return True
    if t.lower() in ("false", "no", "off"):
        return False
    if t.startswith("[") and t.endswith("]"):
        inner = t[1:-1].strip()
        return [x.strip() for x in inner.split(",") if x.strip()] if inner else []
    try:
        return int(t)
    except ValueError:
        return t



def _save_failure_bundle(report: Dict[str, Any], base_dir, cfg) -> str:
    """失败现场包：报告+摘要+日志+本次错误截图，打包到一个文件夹。

    用户把文件夹路径/摘要发回来即可定位，不用再翻日志找现场。
    """
    import shutil

    log_dir = Path(base_dir) / str(
        (cfg.get("logging", {}) or {}).get("log_dir", "logs") or "logs")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    bundle = log_dir / "failure_bundles" / f"{stamp}_{_safe_report_name(report['task_id'])}"
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    (bundle / "summary.txt").write_text(
        format_report_text(report), encoding="utf-8")
    if report.get("logs"):
        (bundle / "logs.txt").write_text(
            "\n".join(report["logs"]), encoding="utf-8")
    # 本次运行期间的错误截图（navigator save_shot errors/）
    started_ts = 0.0
    try:
        started_ts = datetime.fromisoformat(report["started_at"]).timestamp()
    except (KeyError, ValueError):
        pass
    errors_dir = log_dir / "errors"
    if errors_dir.is_dir():
        shots = sorted(
            (f for f in errors_dir.glob("*.png")
             if f.stat().st_mtime >= started_ts - 5),
            key=lambda f: f.stat().st_mtime)[-5:]
        for shot in shots:
            try:
                shutil.copy2(shot, bundle / shot.name)
            except OSError:
                pass
    return str(bundle)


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
    overrides: Optional[dict] = None,
    on_screenshot: Optional[Callable[[Any], None]] = None,
) -> Dict[str, Any]:
    """在黑盒里测单个模块，返回结构化报告（未知模块/异常也不抛）。

    overrides 为临时选项覆盖（config 点路径 -> 值）：只应用到本次
    测试的配置副本，绝不写回配置文件；报告记录生效选项与改动。
    """
    started = datetime.now()
    t0 = time.monotonic()
    cfg = cfg if isinstance(cfg, dict) else {}
    overrides = dict(overrides or {})
    option_error = ""
    try:
        option_rows = options_summary(task_id, cfg, overrides)
        if overrides:
            cfg = apply_overrides(cfg, overrides)
    except (ValueError, TypeError, AttributeError) as exc:
        option_error = str(exc)
        option_rows = []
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
        "bundle_path": "",
        "options": option_rows,
        "options_text": format_options_text(option_rows),
        "overrides": overrides,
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
            if verdict in ("fail", "error", "partial"):
                try:
                    report["bundle_path"] = _save_failure_bundle(
                        report, base_dir, cfg)
                except OSError:
                    report["bundle_path"] = ""
        return report

    if option_error:
        report["checks"].append(_check("临时配置合法", "合法参数", option_error, False))
        return finish("error", f"临时选项无效，未执行：{option_error}")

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
                c, b, stop_check=stop_check, pause_check=pause_check,
                on_screenshot=on_screenshot))
        live_cfg = copy.deepcopy(cfg)
        # 黑盒单模块测试（尤其是带临时改选项时）不得污染生产 logs/checkpoint.json！
        live_cfg.setdefault("safety", {})["_disable_checkpoint_write"] = True
        runner = factory(live_cfg, base_dir,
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
    overrides_by_task: Optional[Dict[str, dict]] = None,
    on_screenshot: Optional[Callable[[Any], None]] = None,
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
            runner_factory=runner_factory, save_report=save_report,
            overrides=(overrides_by_task or {}).get(task_id),
            on_screenshot=on_screenshot)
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
            path = folder / f"batch_{_safe_report_name(mode)}_{stamp}.json"
            batch["report_path"] = str(path)
            path.write_text(json.dumps(batch, ensure_ascii=False, indent=1),
                            encoding="utf-8")
        except OSError:
            pass
    return batch


def exit_code_for_batch(batch: Dict[str, Any]) -> int:
    """批量退出码：全 pass=0；有 partial/skipped/todo/not_run=2；
    有 fail/error 或空批次=1（与单模块语义一致地推广，fail 优先）。"""
    if not isinstance(batch, dict) or int(batch.get("total", 0)) <= 0:
        return 1
    counts = batch.get("counts", {})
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
    if report.get("options_text"):
        lines.append(f"生效选项：{report['options_text']}")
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
    if report.get("bundle_path"):
        lines.append(f"失败现场包：{report['bundle_path']}（发给 Muse 定位）")
    return "\n".join(lines)
