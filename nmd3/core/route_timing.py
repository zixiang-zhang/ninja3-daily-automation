"""Deterministic replay scheduling, independent of Tk, Android and recognition.

The caller supplies monotonic time. Video observations can move an upcoming
contact, but a held contact keeps the time base of its own down event.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from typing import Any, Optional

from nmd3.core.host_pointer import HOST_POINTER_EVENT


@dataclass(frozen=True)
class PendingInput:
    index: int
    time: float
    event: Any
    due: float
    press: bool
    spatial_due: Optional[float]


class ReplayTimeline:
    """Merge contact streams in deadline order without reordering presses."""

    def __init__(self, route, sync=None, gate=None):
        self.sync = sync
        self.gate = gate
        self.touch = bool(route.touch_frames)
        self.native = bool(getattr(route, "_background_precise", False)) or any(
            typ == HOST_POINTER_EVENT for frame in route.touch_frames for typ, _, _ in frame.events
        )
        self.items = sorted(route.touch_frames or route.actions, key=lambda f: f.t)
        self.cursor = 0
        self.held = {}
        self.slot = 0
        self.legacy_bias = None
        self.last_press = None
        self.phase = self.phase_at = self.offset = 0.
        self.locked = {}
        self.presses = deque()
        self.overlaps = set()
        self.queues = self._make_queues() if self.native and self.touch else {}

    def _make_queues(self):
        queues = {}
        down = set()
        for index, frame in enumerate(self.items):
            slots = {v for typ, code, v in frame.events if (typ, code) == (3, 47)}
            if len(slots) != 1:
                # Raw Android frames can contain several contacts per SYN.
                # Preserve their original group as a single indivisible event.
                self.presses.clear()
                return {}
            slot = slots.pop()
            queues.setdefault(slot, deque()).append(index)
            if any(t == 3 and c == 57 and v >= 0 for t, c, v in frame.events):
                if down:
                    self.overlaps.add(index)
                down.add(slot)
                self.presses.append(index)
            elif (3, 57, -1) in frame.events:
                down.discard(slot)
        return queues

    def advance(self, elapsed):
        """Slew toward visual time. Never skip inputs when a capture is late."""
        target = self.sync.offset if self.sync else 0.
        if self.gate and self.sync:
            predicted = self.gate.phase_offset(elapsed, target)
            if predicted is not None:
                self.sync.offset = target = predicted
        if self.native:
            step = min(.010, max(0., elapsed - self.phase_at) * .12)
            self.phase += max(-step, min(step, target - self.phase))
            self.phase_at = elapsed
        else:
            self.phase = target
        return elapsed + self.offset + self.phase

    def _contact(self, event):
        if not self.touch:
            return False, None
        press = False
        biases = []
        slot = self.slot
        for typ, code, value in event.events:
            if (typ, code) == (3, 47):
                slot = value
            elif (typ, code) == (3, 57) and value >= 0:
                press = True
            elif typ == 3 and code in (53, 54, 57, 58) and slot in self.held:
                biases.append(self.held[slot])
            elif (typ, code) == (1, 330) and value and not self.held:
                press = True
            elif (typ, code) == (1, 330) and not value and self.legacy_bias is not None:
                biases.append(self.legacy_bias)
        if not press and not self.held and self.legacy_bias is not None:
            biases.append(self.legacy_bias)
        return press, max(biases, default=None)

    def _bound_press(self, t, elapsed, due, grounded):
        # Measure the gap between downs even when a move or release intervenes.
        if self.last_press is not None:
            prev_t, prev_sent = self.last_press
            gap = max(0., t - prev_t)
            slack = min(.045, gap * (.30 if grounded else .12))
            nominal = prev_sent + gap
            delay = min(.25, gap * .5) if grounded and gap >= .35 else slack
            # A confirmed landmark can be much later than the recording.
            # A 45ms cap left the entire next group firing before its platform.
            if gap >= .25 and getattr(self.sync, "strict", False):
                delay = min(1.5, gap * .85)
                slack = min(.45, gap * .25)
            due = max(nominal - slack, min(nominal + delay, due))
        slide_delay = getattr(self.gate, "slide_delay", None)
        if slide_delay:
            due += slide_delay(t, elapsed) or 0.
        return due

    def _plan(self, index, elapsed):
        event = self.items[index]
        press, bias = self._contact(event)
        if press and self.presses and index > self.presses[0]:
            return None
        if index in self.locked:
            return self.locked[index]
        t = event.t
        due = t + bias if bias is not None else t - self.offset - self.phase
        spatial_due = None
        if press and bias is None:
            adjust = getattr(self.sync, "press_deadline", None)
            if self.native and adjust:
                shifted = adjust(t, self.last_press, self.phase)
                if shifted is not None:
                    due = shifted - self.offset
                    # A jump recorded inside a held slide belongs to that
                    # gesture, even if the slide lasts longer than 250 ms.
                    if index in self.overlaps and self.held:
                        due = t + max(self.held.values())
            if self.gate:
                spatial_due = self.gate.deadline(t, elapsed)
                if spatial_due is not None:
                    due = spatial_due
            if self.native:
                due = self._bound_press(t, elapsed, due, spatial_due is not None)
        pending = PendingInput(index, t, event, due, press, spatial_due)
        if self.native and press and due - elapsed <= .022:
            self.locked[index] = pending
        return pending

    def next_input(self, elapsed):
        if not self.queues:
            return self._plan(self.cursor, elapsed)
        candidates = (self._plan(q[0], elapsed) for q in self.queues.values() if q)
        return min((c for c in candidates if c is not None), key=lambda c: (c.due, c.index))

    def commit(self, pending, sent):
        """Return the exact frame to inject, including aggregate BTN_TOUCH."""
        self.cursor += 1
        self.locked.pop(pending.index, None)
        if self.presses and self.presses[0] == pending.index:
            self.presses.popleft()
        if pending.press:
            self.last_press = pending.time, sent
            if self.gate:
                self.gate.committed(pending.time, sent, pending.spatial_due)
                if pending.spatial_due is not None:
                    if self.sync is not None:
                        self.sync.offset = self.phase = pending.time - sent - self.offset
                    else:
                        self.offset = pending.time - sent
        event = pending.event
        if not self.touch:
            return event
        was_down = bool(self.held)
        for typ, code, value in event.events:
            if (typ, code) == (3, 47):
                self.slot = value
            elif (typ, code) == (3, 57):
                if value < 0:
                    self.held.pop(self.slot, None)
                else:
                    self.held[self.slot] = sent - pending.time
            elif (typ, code) == (1, 330) and not self.queues:
                if not value:
                    self.legacy_bias = None
                elif not self.held:
                    self.legacy_bias = sent - pending.time
        if self.queues:
            self.queues[self.slot].popleft()
            events = [e for e in event.events if e[:2] not in ((1, 330), (0, 0))]
            if bool(self.held) != was_down:
                events.append((1, 330, int(bool(self.held))))
            events.append((0, 0, 0))
            event = replace(event, events=events)
        return event


def summarize_input_timing(rows,expected_count,tolerance_ms=20.):
    """Compare ORIGINAL expected timestamps to actual host dispatch timestamps.

    The transport sends Android contacts on the local ADB stream. This measures
    host dispatch/queue completion, not rendered animation or server latency.
    """
    errors=[abs((r["sent"]-r["expected"])*1000) for r in rows]
    scheduled_errors=[abs((r["sent"]-r.get("scheduled",r["expected"]))*1000) for r in rows]
    corrections=[abs((r.get("scheduled",r["expected"])-r["expected"])*1000) for r in rows]
    holds=[];active={};slot=0
    press_gaps = []
    bad_times = [row["expected"] for row, error in zip(rows, scheduled_errors) if error > 40.]
    previous_press = None
    for row in rows:
        for typ,code,value in row.get("events",[]):
            if typ==3 and code==47:slot=value
            elif typ==3 and code==57:
                if value>=0:
                    if previous_press is not None:
                        expected_gap = row["expected"] - previous_press["expected"]
                        actual_gap = row["sent"] - previous_press["sent"]
                        press_gaps.append((expected_gap, actual_gap))
                        if expected_gap < -.001 or (expected_gap >= .025 and actual_gap < expected_gap * .5):
                            bad_times.append(row["expected"])
                    previous_press = row
                    active[slot]=(row["expected"],row["sent"])
                elif slot in active:
                    exp,actual=active.pop(slot)
                    expected_ms=(row["expected"]-exp)*1000
                    actual_ms=(row["sent"]-actual)*1000
                    if abs(actual_ms-expected_ms) > 20.:
                        bad_times.append(row["expected"])
                    holds.append({"expected_ms":round(expected_ms,2),"sent_ms":round(actual_ms,2),"error_ms":round(actual_ms-expected_ms,2)})
    matched=sum(e<=tolerance_ms for e in errors)
    ordered=sorted(errors)
    return {
        "aligned_percent":round(100*matched/expected_count,1) if expected_count else None,
        "aligned":matched,"sent":len(rows),"expected":expected_count,"tolerance_ms":tolerance_ms,
        "scheduled_aligned_percent":round(100*sum(e<=tolerance_ms for e in scheduled_errors)/expected_count,1) if expected_count else None,
        "scheduled_max_error_ms":round(max(scheduled_errors),2) if scheduled_errors else None,
        "max_correction_ms":round(max(corrections),2) if corrections else None,
        "mean_abs_error_ms":round(sum(errors)/len(errors),2) if errors else None,
        "p95_abs_error_ms":round(ordered[min(len(ordered)-1,max(0,int(.95*len(ordered)+.999)-1))],2) if errors else None,
        "max_abs_error_ms":round(max(errors),2) if errors else None,
        "hold_count":len(holds),"hold_mean_abs_error_ms":round(sum(abs(h["error_ms"]) for h in holds)/len(holds),2) if holds else None,
        "hold_max_abs_error_ms":round(max(abs(h["error_ms"]) for h in holds),2) if holds else None,
        "press_gap_max_error_ms":round(max((abs(a-b) for a,b in press_gaps), default=0.)*1000, 2),
        "collapsed_presses":sum(a < -.001 or (a >= .025 and b < a * .5) for a,b in press_gaps),
        "first_timing_error_s":min(bad_times, default=None),
        "hold_details":holds,
    }
