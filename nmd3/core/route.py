"""Recordable route (跑法) system: per-user recorded timelines, replayed with
checkpoint drift correction and automatic handoff to auto-combat at the boss.

Design (user-approved 2026-12-17):
- A route is a standalone JSON file in ``routes/``. Anyone can record their
  own, pick which one to run, and share files. Nothing is hard-coded.
- Recording: touch events are captured via ADB ``getevent`` while the user
  plays manually; t=0 is the first combat-HUD frame, so loading time never
  skews the timeline.
- Replay: actions fire on schedule; checkpoints (small reference crops taken
  during recording) measure drift and shift the remaining timeline.
  Unrecoverable drift, boss HP bar, or settlement stops replay cleanly and
  hands over to the existing auto-combat — replay never gets stuck.
- Coordinates are stored in 1280x720 space and scaled to the real device.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, List, Optional

logger = logging.getLogger("nmd3.route")

ROUTE_FORMAT_VERSION = 1
BASE_W, BASE_H = 1280, 720
ROUTES_DIRNAME = "routes"

# Built-in template styles. Templates ship as frameworks with example
# timelines; recording over them produces the user's real route.
TEMPLATE_STYLES = {
    "no_damage": ("无伤跑法", "稳健躲障碍，不贪金币/道具，以不掉血跑完前段为目标"),
    "speed": ("一速跑法", "最快速度跑完前段，技能赶路优先，容忍少量掉血"),
    "coins": ("金币跑法", "绕路吃金币和道具，收益优先，速度次之"),
}


@dataclass
class RouteAction:
    t: float          # seconds since combat start (t=0 = first HUD frame)
    kind: str         # "tap" | "swipe"
    x: int
    y: int
    x2: int = 0       # swipe end (tap: unused)
    y2: int = 0
    dur_ms: int = 60  # swipe duration


@dataclass
class RouteCheckpoint:
    t: float          # expected time of this visual landmark
    label: str = ""


@dataclass
class Route:
    name: str
    mode: str = "3v3"               # 3v3 | arena | trial
    map_name: str = ""              # 地图名, 如 鸦之巢; 空=通用/未指定
    difficulty: str = ""            # 难度等级: 新手/普通/精锐/困难/危险/噩梦/无双/天元
    segment: str = "first"          # first=前半段(常规训练) | second=后半段(从地图第二部分开始)
    owner: str = "custom"           # default=随脚本发布的默认跑法, custom=用户自己录的(优先)
    style: str = "custom"           # no_damage | speed | coins | custom
    description: str = ""
    ninja: str = ""                 # recorded loadout note (speed must match)
    weapon: str = ""
    recorded_at: str = ""
    is_template: bool = False       # True until user records over it
    version: int = ROUTE_FORMAT_VERSION
    actions: List[RouteAction] = field(default_factory=list)
    checkpoints: List[RouteCheckpoint] = field(default_factory=list)
    stop_on_boss: bool = True       # hand over to auto-combat at boss HP bar

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Route":
        data = json.loads(path.read_text(encoding="utf-8"))
        data["actions"] = [RouteAction(**a) for a in data.get("actions", [])]
        data["checkpoints"] = [RouteCheckpoint(**c) for c in data.get("checkpoints", [])]
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})

    @property
    def duration(self) -> float:
        return max((a.t for a in self.actions), default=0.0)


def routes_dir(root: Optional[Path] = None) -> Path:
    return (root or Path(__file__).resolve().parents[2]) / ROUTES_DIRNAME


def list_routes(mode: Optional[str] = None, root: Optional[Path] = None) -> List[Path]:
    d = routes_dir(root)
    if not d.exists():
        return []
    out = []
    for p in sorted(d.glob("*.json")):
        if mode:
            try:
                if Route.load(p).mode != mode:
                    continue
            except Exception:
                continue
        out.append(p)
    return out


def make_template(style: str, mode: str = "3v3") -> Route:
    """Framework route with an example rhythm timeline to record over."""
    label, desc = TEMPLATE_STYLES[style]
    jump, flip = (1090, 622), (190, 622)
    if style == "no_damage":
        acts = [(2.0, flip), (3.5, jump), (5.0, flip), (6.5, jump), (8.0, flip), (9.5, jump)]
    elif style == "speed":
        acts = [(1.5, jump), (2.6, jump), (3.7, flip), (4.8, jump), (5.9, jump), (7.0, flip)]
    else:  # coins: detour rhythm (jump to coin lines, flip back down)
        acts = [(2.0, jump), (3.2, jump), (4.4, flip), (5.6, jump), (6.8, jump), (8.0, flip)]
    return Route(
        name=f"{label}模板",
        mode=mode,
        style=style,
        description=desc + "（模板：请用录制功能覆盖为你自己的真实跑法）",
        is_template=True,
        actions=[RouteAction(t=t, kind="tap", x=x, y=y) for t, (x, y) in acts],
        checkpoints=[RouteCheckpoint(t=4.0, label="中段地标"), RouteCheckpoint(t=8.0, label="后段地标")],
    )


def ensure_templates(root: Optional[Path] = None) -> List[Path]:
    d = routes_dir(root)
    d.mkdir(parents=True, exist_ok=True)
    made = []
    for style, (label, _desc) in TEMPLATE_STYLES.items():
        p = d / f"3v3_{label}.json"
        if not p.exists():
            make_template(style).save(p)
            made.append(p)
    return made


# ---------------------------------------------------------------- recorder

_EVENT_RE = re.compile(r"\[\s*(\d+\.\d+)\]\s+\S+:\s+(EV_ABS|EV_KEY)\s+(\S+)\s+([0-9a-fA-F]+)")


class RouteRecorder:
    """Capture manual touches via `adb shell getevent -lt` while user plays.

    t=0 is set by mark_start() when the combat HUD first appears, so the
    timeline aligns with replay regardless of loading time.
    """

    def __init__(self, adb_path: str, serial: str, dev_w: int = BASE_W, dev_h: int = BASE_H):
        self.adb_path, self.serial = adb_path, serial
        self.dev_w, self.dev_h = dev_w, dev_h
        self.actions: List[RouteAction] = []
        self._t0: Optional[float] = None
        self._proc: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None
        self._cur: dict = {}

    def mark_start(self) -> None:
        self._t0 = time.time()

    def start(self) -> None:
        cmd = [self.adb_path, "-s", self.serial, "shell", "getevent", "-lt"]
        self._proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()

    def stop(self) -> List[RouteAction]:
        if self._proc:
            self._proc.terminate()
            self._proc = None
        # Merge accidental double-taps (<90ms apart, same spot).
        merged: List[RouteAction] = []
        for a in sorted(self.actions, key=lambda a: a.t):
            if merged and a.t - merged[-1].t < 0.09 and abs(a.x - merged[-1].x) < 24 and abs(a.y - merged[-1].y) < 24:
                continue
            merged.append(a)
        return merged

    def _read_loop(self) -> None:
        assert self._proc and self._proc.stdout
        for line in self._proc.stdout:
            m = _EVENT_RE.search(line)
            if not m:
                continue
            _ts, ev, code, val = m.groups()
            v = int(val, 16)
            if code == "ABS_MT_POSITION_X":
                self._cur["x"] = v
            elif code == "ABS_MT_POSITION_Y":
                self._cur["y"] = v
            elif code in ("BTN_TOUCH", "ABS_MT_TRACKING_ID"):
                down = v != 0 and v != 0xFFFFFFFF
                if down and "x" in self._cur and self._t0 is not None:
                    x = int(self._cur["x"] * BASE_W / max(1, self.dev_w))
                    y = int(self._cur["y"] * BASE_H / max(1, self.dev_h))
                    self.actions.append(RouteAction(t=round(time.time() - self._t0, 3), kind="tap", x=x, y=y))


# ------------------------------------------------------------------ player

class RoutePlayer:
    """Replay a route timeline with drift correction and clean handoff.

    Callbacks keep this engine decoupled from the game tasks:
    - tap(x, y) / swipe(x, y, x2, y2, dur_ms): perform input (1280x720 space)
    - should_stop() -> str: non-empty reason (boss/settlement) to hand over
    - checkpoint_drift(cp) -> float|None: measured drift seconds at a
      checkpoint (positive = we are late); None = landmark not seen
    """

    def __init__(
        self,
        route: Route,
        tap: Callable[[int, int], None],
        swipe: Callable[[int, int, int, int, int], None],
        should_stop: Optional[Callable[[], str]] = None,
        checkpoint_drift: Optional[Callable[[RouteCheckpoint], Optional[float]]] = None,
        max_drift: float = 1.2,
        poll_sec: float = 0.05,
    ):
        self.route, self.tap, self.swipe = route, tap, swipe
        self.should_stop = should_stop or (lambda: "")
        self.checkpoint_drift = checkpoint_drift
        self.max_drift, self.poll_sec = max_drift, poll_sec

    def play(self, t0: Optional[float] = None) -> str:
        """Returns why replay ended: finished | boss | settlement | drift | stopped."""
        start = t0 if t0 is not None else time.time()
        offset = 0.0  # accumulated drift correction
        actions = sorted(self.route.actions, key=lambda a: a.t)
        checkpoints = sorted(self.route.checkpoints, key=lambda c: c.t)
        ai = ci = 0
        logger.info("[跑法] 开始回放「%s」%d 个动作，预计 %.1fs。", self.route.name, len(actions), self.route.duration)
        while ai < len(actions):
            reason = self.should_stop()
            if reason:
                logger.info("[跑法] 回放交接：%s。", reason)
                return reason
            now = time.time() - start + offset
            while ci < len(checkpoints) and checkpoints[ci].t <= now:
                cp = checkpoints[ci]
                ci += 1
                if self.checkpoint_drift:
                    drift = self.checkpoint_drift(cp)
                    if drift is not None:
                        if abs(drift) > self.max_drift:
                            logger.warning("[跑法] 校准点「%s」漂移 %.2fs 超限，放弃回放切自动战斗。", cp.label, drift)
                            return "drift"
                        offset -= drift
                        logger.info("[跑法] 校准点「%s」漂移 %.2fs，已纠偏。", cp.label, drift)
            if actions[ai].t <= now:
                a = actions[ai]
                ai += 1
                if a.kind == "swipe":
                    self.swipe(a.x, a.y, a.x2, a.y2, a.dur_ms)
                else:
                    self.tap(a.x, a.y)
                continue
            time.sleep(self.poll_sec)
        logger.info("[跑法] 「%s」回放完成，交接自动战斗。", self.route.name)
        return "finished"


# ------------------------------------------------- map-aware route picking

# Season-rotating map pool per difficulty (S29, verified 2026-12-17 screenshots).
# UPDATE THIS TABLE EVERY SEASON: maps rotate, routes are keyed by
# difficulty+map+style, so last season's routes simply stop matching.
MAPS_BY_DIFFICULTY = {
    "新手": ("炎之窟", "暗之狱", "鸦之巢"),
    "普通": ("炎之窟", "暗之狱", "鸦之巢"),
    "精锐": ("炎之窟", "暗之狱", "鸦之巢"),
    "困难": ("炎之窟", "鸦之巢", "雾隐湖"),
    "危险": ("鸦之巢", "赤焰地", "铸兵场"),
    "噩梦": ("石之穴", "热带林", "海底城"),
    "无双": ("幽冥府", "度假岛", "桃源州", "淬剑坊"),
    "天元": ("幽冥府", "度假岛", "桃源州", "淬剑坊"),
}
KNOWN_3V3_MAPS = tuple(dict.fromkeys(m for maps in MAPS_BY_DIFFICULTY.values() for m in maps))
DIFFICULTIES = ("新手", "普通", "精锐", "困难", "危险", "噩梦", "无双", "天元")


def detect_difficulty(text: str) -> str:
    for name in DIFFICULTIES:
        if name in (text or ""):
            return name
    return ""


def known_map_names(root: Optional[Path] = None) -> tuple:
    """Built-in maps plus every map name users recorded routes for, so new
    difficulty tiers become recognisable as soon as a route exists."""
    names = list(KNOWN_3V3_MAPS)
    for path in list_routes("3v3", root):
        try:
            name = Route.load(path).map_name
        except Exception:
            continue
        if name and name not in names:
            names.append(name)
    return tuple(names)


def detect_map_name(text: str, known=None) -> str:
    """Pick the map name out of OCR text (loading / battlefield-select screen)."""
    for name in (known or known_map_names()):
        if name in (text or ""):
            return name
    return ""


def resolve_route(mode: str, map_name: str, style: str = "",
                  root: Optional[Path] = None, difficulty: str = "", owner_pref: str = "") -> Optional[Path]:
    """Choose the route file for a recognised map.

    Priority: user's own recording for this map+style > user's own for this
    map (any style) > bundled default for this map+style > bundled default
    for this map. Templates never resolve (they must be recorded over).
    """
    candidates = []
    for path in list_routes(mode, root):
        try:
            r = Route.load(path)
        except Exception:
            continue
        if r.is_template or (map_name and r.map_name != map_name):
            continue
        if difficulty and r.difficulty and r.difficulty != difficulty:
            continue
        score = 0
        if owner_pref and r.owner == owner_pref:
            score += 16
        if r.owner == "custom":
            score += 8
        if difficulty and r.difficulty == difficulty:
            score += 4
        if style and r.style == style:
            score += 2
        if map_name and r.map_name == map_name:
            score += 1
        candidates.append((score, path))
    if not candidates:
        return None
    return max(candidates, key=lambda c: c[0])[1]


def import_route_file(src: Path, name: str, difficulty: str, map_name: str,
                      style: str, root: Optional[Path] = None) -> Route:
    """Analyse an uploaded route/macro file and convert it to our format.

    Accepted inputs:
    - Our own route JSON (re-tagged with the chosen name/difficulty/map/style)
    - Plain timeline text: one action per line "t x y" or "t,x,y"
      (t = seconds since combat start), optional 4th/5th numbers = swipe end.
    The converted route is saved into routes/ under the user's chosen name.
    """
    text = src.read_text(encoding="utf-8", errors="ignore").strip()
    actions: List[RouteAction] = []
    if text.startswith("{"):
        data = json.loads(text)
        for a in data.get("actions", []):
            actions.append(RouteAction(**{k: a[k] for k in
                           ("t", "kind", "x", "y", "x2", "y2", "dur_ms") if k in a}))
    else:
        for line in text.splitlines():
            nums = re.findall(r"-?\d+\.?\d*", line)
            if len(nums) < 3:
                continue
            t, x, y = float(nums[0]), int(float(nums[1])), int(float(nums[2]))
            if len(nums) >= 5:
                actions.append(RouteAction(t=t, kind="swipe", x=x, y=y,
                                           x2=int(float(nums[3])), y2=int(float(nums[4]))))
            else:
                actions.append(RouteAction(t=t, kind="tap", x=x, y=y))
    if not actions:
        raise ValueError("文件里没有解析到任何动作（需要 JSON 跑法或 '秒 x y' 时间表文本）")
    actions.sort(key=lambda a: a.t)
    route = Route(name=name, mode="3v3", style=style, map_name=map_name,
                  difficulty=difficulty, owner="custom", is_template=False,
                  actions=actions)
    out = routes_dir(root) / f"3v3_{difficulty}_{map_name}_{name}.json"
    route.save(out)
    logger.info("[跑法] 已导入转换 %s -> %s（%d 个动作）", src.name, out.name, len(actions))
    return route
