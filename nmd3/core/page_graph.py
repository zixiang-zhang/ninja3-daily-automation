"""页面状态机 / 页面图：游戏界面是节点，「点哪里过去」是边。

以前每个模块自己写「我在哪、怎么回大厅」；现在统一登记成一张图：
- PAGES: 页面 id -> 中文名（id 与 navigator.detect_page 的返回值一致）
- EDGES: (起点, 终点, 点击坐标, 说明, 是否实机验证过)
- shortest_path(): BFS 算最短路径，迷路时查地图回家/去目标页
- navigator.navigate_via_graph(): 按路径逐步点、逐步用 detect_page
  验证落点，任何一步对不上就停下交回旧逻辑（return_home 等），
  绝不盲点。

边分两类：
- verified=True: 现有代码长期在用或实机验证过的入口
- verified=False: 按界面常识登记的返回边，等实机探索逐条点亮
"""

from __future__ import annotations

from collections import deque
from typing import Dict, List, NamedTuple, Optional, Tuple

# 页面 id 与 navigator.detect_page 返回值保持一致；home 入口键同 HOME_COORDS
PAGES: Dict[str, str] = {
    "home": "主界面",
    "rank": "忍阶",
    "battlepass": "战令",
    "cabin": "小屋",
    "activity": "活动",
    "patrol": "巡逻",
    "friends": "好友",
    "chat": "聊天",
    "backpack": "背包",
    "maotai": "猫太酬宾礼",
    "mail": "邮件",
    "settings": "设置",
    "ninja": "忍者",
    "squad": "小队",
    "weapon": "武器",
    "treasure": "宝物",
    "scroll": "秘卷",
    "shop": "商店",
    "summon": "召唤",
    "story": "剧情",
    "clan": "家族",
    "assembly": "集会所",
    "duel": "决斗场",
    "bounty": "悬赏大厅",
    "arena": "竞技场",
    "arena_shop": "竞技商店",
    "arena_quiz": "老板娘问答",
    "workshop": "工坊",
    "village_trial": "忍村试炼",
    "clan_boss": "家族首领",
    "clan_pray": "家族祈愿",
    "clan_prep": "家族备战",
    "abyss_home": "深渊冒险",
    "clan_hub": "家族子大厅",  # detect 仍返回 clan，图内单独建模
    "clan_war": "家族战",
    "limited_event": "限时活动",
    "snow_realm": "雪域",
    "ninja_gear": "忍者装备",
    "notice": "公告",
    "profile": "个人资料",
    "reward_modal": "奖励弹窗",
    "recharge_popup": "充值弹窗",
    "promo_popup": "限时礼包弹窗",
    "combat_pause": "战斗暂停",
    "combat_confirm_exit": "退出战斗确认",
    "combat_relay": "选择忍者接力",
    "combat_result": "战斗结算",
    "combat_settle": "战斗宝箱结算",
    "unknown": "未识别",
}


class Edge(NamedTuple):
    src: str
    dst: str
    x: int
    y: int
    label: str
    verified: bool = False
    # 复合动作：点之前先横滑 (x1,y1)->(x2,y2)，如集会所卡片定位。
    # 集会所滚动位置每次进入都会重置，必须每次先滑，不能假设保持。
    swipe: Optional[Tuple[int, int, int, int]] = None


# 主界面入口边：坐标与 navigator.HOME_COORDS 一致，现有代码长期在用
_HOME_ENTRIES: List[Tuple[str, int, int]] = [
    ("rank", 55, 65), ("battlepass", 55, 200), ("cabin", 140, 200),
    ("activity", 55, 285), ("patrol", 140, 285), ("friends", 55, 365),
    # The rotating 猫太 icon can be replaced by 武道大会. Only the dynamic locator may open it.
    ("chat", 55, 450), ("backpack", 55, 535),
    ("mail", 1148, 42), ("settings", 1250, 42), ("ninja", 55, 650),
    ("squad", 152, 650), ("weapon", 255, 650), ("treasure", 360, 650),
    ("scroll", 465, 650), ("shop", 574, 650), ("summon", 678, 650),
    ("story", 980, 300), ("clan", 1035, 455), ("assembly", 865, 595),
    ("duel", 1115, 610),
]

# 入口键 -> 实际落点页 id（2026-12-22 实机探索确认）
ENTRY_PAGE = {"ninja": "ninja_gear", "weapon": "ninja_gear",
              "treasure": "ninja_gear"}
# 弹窗式页面返回靠右上角 X，不是左上角箭头；聊天抽屉点击右侧安全蓝天关闭，绝不点右上角避免误触设置/公告
_CLOSE_X_PAGES = {"activity": (1235, 45), "mail": (1170, 92), "settings": (1166, 86)}
_SAFE_SKY_CLOSE_PAGES = {"chat"}
_VERIFIED_RETURNS = {dst for dst, _, _ in _HOME_ENTRIES}

EDGES: List[Edge] = [
    Edge("home", ENTRY_PAGE.get(dst, dst), x, y,
         f"主界面点「{PAGES[dst]}」入口", verified=True)
    for dst, x, y in _HOME_ENTRIES
] + [
    # 返回边：多数页面左上角返回箭头 (60,52)；activity 是弹窗页点右上角 X (1235,45)；
    # chat 是左侧抽屉，点右侧安全空白蓝天 (1100,460) 关闭（775仍在抽屉消息区内会误点卡片！）。
    *[
        Edge(ENTRY_PAGE.get(dst, dst), "home",
             *_CLOSE_X_PAGES.get(dst, (1100, 460) if dst in _SAFE_SKY_CLOSE_PAGES else (60, 52)),
             f"「{PAGES[dst]}」{'右上角X关闭' if dst in _CLOSE_X_PAGES else ('右侧空白处关闭' if dst in _SAFE_SKY_CLOSE_PAGES else '左上角返回')}",
             verified=dst in _VERIFIED_RETURNS)
        for dst, _, _ in _HOME_ENTRIES
        if dst not in ("weapon", "treasure")  # 与 ninja 同页，避免重复边
    ],
    # 二级页面边（2026-12-22 实机探索逐条验证）
    Edge("assembly", "bounty", 1090, 400, "集会所点悬赏令入口", verified=True),
    Edge("bounty", "assembly", 60, 52, "悬赏大厅左上角返回集会所", verified=True),
    Edge("assembly", "workshop", 404, 400, "集会所横滑后点创意工坊卡",
         verified=True, swipe=(900, 400, 250, 400)),
    Edge("workshop", "assembly", 60, 52, "工坊左上角返回集会所", verified=True),
    Edge("assembly", "village_trial", 757, 400, "集会所横滑后点忍村试炼卡",
         verified=True, swipe=(900, 400, 250, 400)),
    Edge("village_trial", "assembly", 60, 52, "忍村试炼左上角返回集会所",
         verified=True),
    Edge("duel", "arena", 385, 179, "决斗场点竞技场", verified=True),
    Edge("arena", "duel", 60, 52, "竞技场左上角返回决斗场", verified=True),
    Edge("arena", "arena_shop", 1216, 85, "竞技场右上角竞技商店", verified=True),
    Edge("arena_shop", "arena", 60, 52, "竞技商店左上角返回竞技场", verified=True),
    Edge("arena", "arena_quiz", 1088, 85, "竞技场点老板娘问答", verified=True),
    Edge("maotai", "home", 76, 63, "猫太酬宾礼点击左上角空白处关闭", verified=True),
    Edge("arena_quiz", "arena", 60, 52, "问答左上角返回竞技场", verified=True),
    Edge("clan", "clan_hub", 1078, 363, "家族大厅点备战副本气泡", verified=True),
    Edge("clan_hub", "home", 60, 52, "家族子大厅左上角直接回主界面", verified=True),
    Edge("clan_prep", "abyss_home", 44, 44, "备战副本返回深渊冒险", verified=True),
    Edge("abyss_home", "clan_hub", 56, 55, "深渊冒险返回家族右厅", verified=True),
    Edge("clan_hub", "clan_boss", 224, 165, "子大厅点首领", verified=True),
    Edge("clan_boss", "clan_hub", 60, 52, "家族首领左上角返回子大厅", verified=True),
    Edge("clan_hub", "clan_war", 641, 291, "子大厅点家族战", verified=True),
    Edge("clan_war", "clan_hub", 60, 52, "家族战左上角返回子大厅", verified=True),
    Edge("clan", "clan_pray", 425, 470, "家族大厅点祈福水晶", verified=True),
    Edge("clan_pray", "clan", 60, 52, "家族祈福左上角返回家族大厅", verified=True),
]


def validate_graph() -> List[str]:
    """图完整性检查：边两端必须是已登记页面，返回问题列表。"""
    problems = []
    for e in EDGES:
        if e.src not in PAGES:
            problems.append(f"边起点未登记: {e.src}")
        if e.dst not in PAGES:
            problems.append(f"边终点未登记: {e.dst}")
        if not (0 <= e.x <= 1280 and 0 <= e.y <= 720):
            problems.append(f"边坐标越界: {e.src}->{e.dst} ({e.x},{e.y})")
    return problems


def shortest_path(src: str, dst: str) -> Optional[List[Edge]]:
    """BFS 最短路径（边数最少）；同页返回 []，无路返回 None。"""
    if src == dst:
        return []
    adjacency: Dict[str, List[Edge]] = {}
    for e in EDGES:
        adjacency.setdefault(e.src, []).append(e)
    queue = deque([src])
    prev: Dict[str, Edge] = {}
    seen = {src}
    while queue:
        cur = queue.popleft()
        for e in adjacency.get(cur, []):
            if e.dst in seen:
                continue
            seen.add(e.dst)
            prev[e.dst] = e
            if e.dst == dst:
                path = []
                node = dst
                while node != src:
                    edge = prev[node]
                    path.append(edge)
                    node = edge.src
                return list(reversed(path))
            queue.append(e.dst)
    return None


def reachable_pages(src: str = "home") -> List[str]:
    return sorted(p for p in PAGES if shortest_path(src, p) is not None)


def graph_summary() -> Dict[str, int]:
    return {
        "pages": len(PAGES),
        "edges": len(EDGES),
        "verified_edges": sum(1 for e in EDGES if e.verified),
        "reachable_from_home": len(reachable_pages("home")),
    }
