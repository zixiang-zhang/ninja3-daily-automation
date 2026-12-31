"""小队位置统一按游戏「方案列表」顺序计数，当前装备不占位置。"""
from __future__ import annotations

# 顺序与引擎设置一致。每行独立勾选，默认行不控制其它行。
SQUAD_CHOICES = {
    "default_slot": "默认小队",
    "clan_abyss_slot": "深渊挑战",
    "mode_3v3_slot": "3V3匹配",
    "arena_slot": "竞技场",
    "weekend_slot": "周末活动",
    "bounty_slot": "新版悬赏",
    "counter_bounty_slot": "逆袭悬赏",
    "clan_prep_slot": "备战副本",
    "wudao_slot": "武道会",
    "treasure_map_slot": "藏宝图",
    "abyss_legion_slot": "深渊军团",
    "xialu_slot": "决胜狭路",
    "snow_slot": "雪落忍界",
}

EVENT_KEYS = {name: key for key, name in SQUAD_CHOICES.items()}
# 下拉框初值，不会主动勾选。
SUGGESTED_POSITIONS = dict(zip(SQUAD_CHOICES, (1, 2, 3, 4, 5, 2, 1, 6, 7, 1, 9, 1, 2)))
_VALID_POSITIONS = {str(n) for n in range(12)}


def slot_number(value) -> int:
    """Do not silently turn a bad position into a different valid team."""
    if isinstance(value, (int, str)) and str(value).strip() in _VALID_POSITIONS:
        return int(value)
    return -1


def selected_slot(squad, key: str) -> int:
    """An old nonzero slot remains selected unless this specific row is unchecked."""
    active = squad.get("active") or {}
    if key in active and str(active[key]).lower() not in ("true", "1", "on", "yes"):
        return 0
    return slot_number(squad.get(key, 0))


def squad_slot(cfg, key="default_slot") -> int:
    squad = cfg.get("squad") or {}
    return selected_slot(squad, key) or selected_slot(squad, "default_slot")


def event_slot(cfg, name: str, fallback="default_slot") -> int:
    """Rotating events can have their own position inside a shared entrance."""
    key = EVENT_KEYS.get(name)
    if key and selected_slot(cfg.get("squad") or {}, key):
        return squad_slot(cfg, key)
    return squad_slot(cfg, fallback)


def migrate_squad_config(cfg):
    """Merge old per-event overrides once, without enabling unused example values."""
    squad = cfg.setdefault("squad", {})
    if not isinstance(squad, dict):
        return
    squad.pop("enabled", None)
    if not isinstance(squad.get("active"), dict):
        squad["active"] = {}
    parrot = cfg.get("parrot")
    extra = parrot.pop("squad_extra", None) if isinstance(parrot, dict) else None
    if isinstance(extra, dict):
        for key, name in SQUAD_CHOICES.items():
            item = extra.get(name + "位置")
            if isinstance(item, dict) and not squad.get(key) and key not in squad["active"]:
                squad[key] = item.get("slot", 0)
                squad["active"][key] = str(item.get("enabled", False)).lower() in ("true", "1", "on", "yes")
    for key in SQUAD_CHOICES:
        if key in squad:
            squad[key] = slot_number(squad[key])
