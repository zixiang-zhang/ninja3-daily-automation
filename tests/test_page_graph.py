"""页面图回归：完整性、最短路径、导航逐步验证/对不上就停。"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from nmd3.core.navigator import GameNavigator as Navigator
from nmd3.core.page_graph import (
    EDGES, PAGES, graph_summary, reachable_pages, shortest_path,
    validate_graph,
)


def test_graph_is_valid_and_home_reaches_entries():
    assert validate_graph() == []
    summary = graph_summary()
    assert summary["pages"] >= 40
    assert summary["verified_edges"] >= 20
    # 主界面入口 + 集会所->悬赏 都应可达
    reachable = reachable_pages("home")
    for page in ("assembly", "bounty", "shop", "summon", "mail", "clan"):
        assert page in reachable


def test_shortest_paths():
    assert shortest_path("home", "home") == []
    assert [(e.src, e.dst) for e in shortest_path("home", "bounty")] == [
        ("home", "assembly"), ("assembly", "bounty")]
    assert [(e.src, e.dst) for e in shortest_path("bounty", "shop")] == [
        ("bounty", "assembly"), ("assembly", "home"), ("home", "shop")]
    assert shortest_path("home", "no_such_page") is None


def _fake_navigator(pages_after_tap):
    nav = object.__new__(Navigator)
    state = {"page": "home", "taps": []}
    nav.capture = lambda **kw: None
    nav.wait_stable = lambda **kw: None
    nav.detect_page = lambda img: state["page"]

    def tap(x, y, **kw):
        state["taps"].append((x, y))
        state["page"] = pages_after_tap[len(state["taps"]) - 1]

    nav.tap = tap
    return nav, state


def test_navigate_via_graph_steps_and_verifies():
    nav, state = _fake_navigator(["assembly", "bounty"])
    assert nav.navigate_via_graph("bounty") is True
    assert state["taps"] == [(865, 595), (1090, 400)]


def test_navigate_via_graph_stops_on_wrong_landing():
    # 第一步就落错页：立刻停，不继续盲点
    nav, state = _fake_navigator(["chat", "bounty"])
    assert nav.navigate_via_graph("bounty") is False
    assert len(state["taps"]) == 1


def test_navigate_via_graph_unknown_target():
    nav, _ = _fake_navigator([])
    assert nav.navigate_via_graph("no_such_page") is False


def test_secondary_edges_and_swipe():
    assert [(e.src, e.dst) for e in shortest_path("home", "arena_shop")] == [
        ("home", "duel"), ("duel", "arena"), ("arena", "arena_shop")]
    workshop = shortest_path("home", "workshop")
    assert workshop[-1].swipe == (900, 400, 250, 400)
    assert [(e.src, e.dst) for e in shortest_path("clan_war", "bounty")] == [
        ("clan_war", "clan_hub"), ("clan_hub", "home"),
        ("home", "assembly"), ("assembly", "bounty")]
    summary = graph_summary()
    assert summary["verified_edges"] >= 55
    assert summary["reachable_from_home"] >= 30
