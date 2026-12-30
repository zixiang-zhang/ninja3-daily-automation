"""Track a run against a reference in map-specific sections."""

from __future__ import annotations

from bisect import bisect_right
from collections import deque
from dataclasses import dataclass
import math
from statistics import median

import cv2
import numpy as np


@dataclass(frozen=True)
class Section:
    start: float
    name: str


def automatic_sections(route, end):
    """Prefer gaps between player actions over splitting a short combo."""
    times = sorted(f.t for f in route.touch_frames or route.actions)
    sections = [Section(0., "开场")]
    while sections[-1].start + 6. < end:
        target = sections[-1].start + 5.
        candidates = [(b - a, b) for a, b in zip(times, times[1:])
                      if target - 1. <= b <= target + 1.]
        start = max(candidates)[1] if candidates else target
        sections.append(Section(start, f"第{len(sections) + 1}段"))
    return sections


def terrain_image(frame):
    # Exclude score, abilities and most of the player. Keep the road ahead.
    gray = cv2.cvtColor(frame[132:558, 555:1255], cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (52, 28), interpolation=cv2.INTER_AREA)


def terrain_vector(gray):
    v = np.concatenate([cv2.Sobel(gray, cv2.CV_32F, x, y).ravel()
                        for x, y in ((1, 0), (0, 1))])
    return v / max(300., float(np.linalg.norm(v)))


def terrain_signature(frame):
    if frame is not None and frame.shape[:2] == (720, 1280):
        return terrain_vector(terrain_image(frame))


class SectionClock:
    """Estimate reference time minus real time from consecutive terrain matches.

    One capture thread publishes a single offset. ReplayTimeline owns all
    deadlines and the lifetimes of active touches. A section name never
    triggers input. Only high-confidence matches can change time.
    """

    def __init__(self, sections, times, frames, signature=terrain_signature,
                 *, strict=False, max_offset=.75):
        self.sections = tuple(sections)
        self.starts = [s.start for s in sections]
        if (not self.starts or self.starts[0] != 0 or
                not all(math.isfinite(s.start) and s.name for s in sections)
                or any(a >= b for a, b in zip(self.starts, self.starts[1:]))):
            raise ValueError("路段必须从零秒开始并严格递增")
        self.times = np.asarray(times, dtype=float)
        self.frames = np.ascontiguousarray(frames, dtype=np.float32)
        if (self.times.ndim != 1 or self.frames.ndim != 2 or len(self.times) < 5
                or len(self.frames) != len(self.times) or not np.isfinite(self.times).all()
                or not np.isfinite(self.frames).all() or not np.all(np.diff(self.times) > 0)
                or self.starts[-1] > self.times[-1]):
            raise ValueError("地标数据损坏或未覆盖所有路段")
        self.signature = signature
        self.strict = strict
        self.max_offset = max_offset
        self.spatial_priority = False
        self.offset = 0.
        self.last_good = None
        self._previous = None
        self._sample_at = -1.
        self._candidates = deque(maxlen=4)
        self._index = 0
        self._since = 0.
        self._lost = False
        self.history = []

    @property
    def current(self):
        return self.sections[self._index].name

    def _record(self, elapsed, event, **data):
        self.history.append(dict(at=round(elapsed, 3), section=self.current,
                                 event=event, offset_ms=round(self.offset * 1000), **data))

    def _match(self, elapsed, feature, recovery):
        center = elapsed + self.offset
        window = (self.max_offset + abs(self.offset)) if recovery else .52
        lo, hi = self.times.searchsorted([center - window, center + window])
        if hi - lo < 4:
            return None
        scores = np.einsum("ij,j->i", self.frames[lo:hi], feature, optimize=False)
        i = int(np.argmax(scores))
        ref = self.times[lo + i]
        score = float(scores[i])
        other = scores[np.abs(self.times[lo:hi] - ref) >= .25]
        if (not other.size or score < (.78 if recovery else .69)
                or score - float(other.max()) < (.09 if recovery else .06)
                or abs(ref - elapsed) > self.max_offset):
            return None
        return float(ref - elapsed), score

    def observe(self, elapsed, frame):
        if not math.isfinite(elapsed) or elapsed < 0 or elapsed <= self._sample_at:
            return ""
        self._sample_at = elapsed
        idx = bisect_right(self.starts, elapsed + self.offset) - 1
        if idx > self._index:
            self._index = idx
            self._record(elapsed, "enter")
        age = elapsed - (self.last_good if self.last_good is not None else self._since)
        recovery = self.last_good is None or age > .65
        feature = self.signature(frame)
        if feature is not None and (self._previous is None or
                                    not np.array_equal(feature, self._previous)):
            self._previous = feature
            match = self._match(elapsed, feature, recovery)
            if match:
                delta, score = match
                q = self._candidates
                if q and (elapsed - q[-1][0] > .32 or abs(delta - q[-1][1]) > .12):
                    q.clear()
                q.append((elapsed, delta))
                # Repeated frames, single flashes and look-alike platforms
                # cannot re-anchor a run. Require reference time to advance.
                if (len(q) >= (3 if recovery else 2)
                        and elapsed + delta - sum(q[0]) > .038):
                    target = median(v for _, v in q)
                    if not self.spatial_priority:
                        limit = .055 if not recovery else .14
                        if self.last_good is None and self.strict and elapsed < 4.:
                            limit = self.max_offset
                        change = target - self.offset
                        if abs(change) >= .018:
                            self.offset += max(-limit, min(limit, change))
                    if recovery or not self.history or elapsed - self.history[-1]["at"] > .45:
                        self._record(elapsed, "reacquired" if self._lost else "match",
                                     score=round(score, 3), target_ms=round(target * 1000))
                    self._lost = False
                    self.last_good = elapsed
                    return ""
        if age > 1.3 and not self._lost:
            self._lost = True
            self._record(elapsed, "search")
        if self.strict and age > 3.:
            self._record(elapsed, "off_route")
            return "off_route"
        return ""

    def press_deadline(self, t, last_press, phase):
        """Shift only at a gap. Within fast combos preserve inter-press times."""
        if self.spatial_priority:
            return None
        if last_press is None:
            return t - self.offset if self.strict else t - phase
        prev_t, prev_sent = last_press
        gap = t - prev_t
        if gap < .25:
            return prev_sent + gap
        return t - self.offset


def compile_sections(plan, buttons):
    """Compile a named, editable plan. Button coordinates belong to the caller."""
    from nmd3.core.background_route import compile_contacts
    from nmd3.core.host_pointer import DOWN, UP
    from nmd3.core.route import Route

    if (plan.get("version") != 1 or plan.get("relay") is not False
            or plan.get("resolution") != [1280, 720] or not plan.get("name")):
        raise ValueError("跑法须为 1280×720 无接力路线")
    lead = plan.get("lead_ms", 0)
    if type(lead) is not int or not 0 <= lead <= 150:
        raise ValueError("无效的触控提前量")
    rows = plan["sections"]
    if not rows or rows[0]["start_ms"] != 0:
        raise ValueError("缺少开场路段")
    sections = []
    route = Route(name=plan["name"], map_name=plan["name"], mode="trial",
                  validation_state="draft", clock_mode="sections")
    last_up = {}
    events = []
    last_down = -1
    for index, row in enumerate(rows):
        start = row["start_ms"]
        if (type(start) is not int or not 0 <= start < 600000 or not row["name"]
                or (index and start <= rows[index - 1]["start_ms"])):
            raise ValueError("无效的路段起点或名称")
        end = rows[index + 1]["start_ms"] if index + 1 < len(rows) else 600000
        sections.append(Section(start / 1000, row["name"]))
        for relative, button, hold in row["actions"]:
            if (button not in buttons or type(relative) is not int or type(hold) is not int
                    or relative < 0 or start + relative >= end or not 10 <= hold <= 2000):
                raise ValueError(f"{row['name']} 动作越界")
            down = start + relative - lead
            x, y = buttons[button]
            if not (0 <= x < 1280 and 0 <= y < 720):
                raise ValueError("按键坐标越界")
            if down <= last_down or down <= last_up.get((x, y), -1):
                raise ValueError(f"{row['name']} 动作顺序或按住时长冲突")
            last_up[x,y] = down + hold
            last_down = down
            for stamp, code in ((down, DOWN), (down+hold, UP)):
                events.append((stamp / 1000, len(events), down, code, x, y))
    if not events:
        raise ValueError("空跑法")
    return sections, compile_contacts(route, events)
