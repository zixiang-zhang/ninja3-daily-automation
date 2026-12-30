import tempfile
import unittest
from pathlib import Path

import numpy as np

from nmd3.core.background_route import compile_background_route
from nmd3.core.route import Route, RouteTouchFrame
from nmd3.core.route_sections import Section, SectionClock, compile_sections
from nmd3.core.route_sync import RouteTrace, load_route_trace
from nmd3.core.route_timing import ReplayTimeline
from nmd3.tasks.prep_tree_route import TreeTrial, BUTTONS, read_count


def sample_plan():
    return dict(version=1, relay=False, name="sample", resolution=[1280, 720],
                sections=[dict(name="地面", start_ms=0, actions=[[1000, "J", 80]]),
                          dict(name="上层", start_ms=1100, actions=[[40, "D", 60]])])


class SectionTests(unittest.TestCase):
    def test_long_slide_jump_is_not_rescheduled_past_release(self):
        plan = sample_plan()
        plan["sections"][0]["actions"] = [[600, "C", 484], [1050,"J",32]]
        _, route = compile_sections(plan, BUTTONS)
        clock = SectionClock([Section(0., "a")], np.arange(30)/10, np.eye(30), strict=True)
        tl = ReplayTimeline(route, clock)
        for expected in (.6, 1.05, 1.082, 1.084):
            pending = tl.next_input(expected)
            self.assertAlmostEqual(pending.due, expected)
            tl.commit(pending, expected)
            clock.offset = -.35
        self.assertFalse(tl.held)

    def test_branch_drop_needs_moving_fruit_and_platform(self):
        import cv2
        gate = TreeTrial().drops
        f = np.zeros((720, 1280, 3), np.uint8)
        f[:] = (110, 180, 100)
        for branch in (False, True):
            for i in range(4):
                frame = f.copy()
                if branch:
                    frame[480:498, 250:740] = 20
                cv2.circle(frame, (560-i*24, 380), 26, (0,220,180), -1)
                gate.observe(17.4 + .4*branch + i*.04, frame)
            self.assertEqual(gate.prediction is not None, branch)
        self.assertAlmostEqual(gate.deadline(17.45,17.99), 18.1)
        self.assertFalse(gate.confirmed(17.45,17.87))
        self.assertTrue(gate.confirmed(17.45,18.1))
        gate.committed(17.45,18.1,18.1)
        self.assertFalse(gate.confirmed(18.4,18.4))

    def test_check_route_before_sending(self):
        for change in ({"relay": True}, {"resolution": [800, 600]}, {"lead_ms": 251}):
            with self.assertRaises(ValueError):
                compile_sections(dict(sample_plan(), **change), BUTTONS)
        for action in ([100, "weapon", 20], [1101, "J", 20], [1090, "C", 200], [-1, "D", 40]):
            p = sample_plan()
            p["sections"][0]["actions"] = [action]
            with self.assertRaises(ValueError):
                compile_sections(p, BUTTONS)

    def test_clock_reacquires_without_following_duplicates(self):
        times = np.arange(0, 10, .05)
        vectors = np.eye(len(times), dtype=np.float32)
        clock = SectionClock([Section(0, "a"), Section(1, "b")], times, vectors,
                             lambda x:x, strict=True)
        for i in range(10):
            clock.observe(.05*i, vectors[0])
        self.assertIsNone(clock.last_good)
        for i in range(15, 23):
            clock.observe(times[i]+.13, vectors[i])
        self.assertAlmostEqual(clock.offset, -.13)
        self.assertEqual(clock.current, "b")
        for i in range(7):
            clock.observe(2+i*.1, vectors[22])
        self.assertEqual(clock.history[-1]["event"], "search")
        for i in range(58, 63):
            clock.observe(times[i]+.21, vectors[i])
        self.assertAlmostEqual(clock.offset, -.21)
        self.assertEqual(clock.observe(7., None), "off_route")

    def test_ambiguous_terrain_cannot_adjust(self):
        clock = SectionClock([Section(0, "a")], np.arange(100)/20,
                             np.tile(np.eye(5), (20, 1)), lambda x:x)
        for i in range(40):
            clock.observe(i/20, np.eye(5)[i%5])
        self.assertEqual(clock.offset, 0.)
        self.assertIsNone(clock.last_good)

    def test_combo_press_and_release_share_a_shift(self):
        secs, route = compile_sections(sample_plan(), BUTTONS)
        sync = SectionClock(secs, np.arange(30)/10, np.eye(30), strict=True)
        sync.offset = -.12
        tl = ReplayTimeline(compile_background_route(route), sync)
        for i, due in enumerate([1.12, 1.20, 1.26, 1.32]):
            tl.advance(due)
            pending = tl.next_input(due)
            self.assertAlmostEqual(pending.due, due)
            tl.commit(pending, due)
            sync.offset = .16
        self.assertFalse(tl.held)

    def test_training_creates_sections_and_preserves_old_verified_mode(self):
        with tempfile.TemporaryDirectory() as root:
            route = Route("new", map_name="暗之狱", validation_state="draft",
                          visual_trace="routes/recordings/test.npz", touch_frames=[RouteTouchFrame(1., [])])
            trace = RouteTrace()
            rng = np.random.default_rng(77)
            img = rng.integers(0, 255, (720,1280,3), dtype=np.uint8)
            for i in range(33):
                trace.add(i*.25, img)
            trace.save(Path(root)/route.visual_trace)
            clock = load_route_trace(route,root)
            self.assertIsInstance(clock, SectionClock)
            self.assertEqual(len(clock.sections), 2)
            route.validation_state = "verified"
            route.clock_mode = "adaptive"
            self.assertNotIsInstance(load_route_trace(route,root), SectionClock)
            route.clock_mode = "sections"
            self.assertIsInstance(load_route_trace(route,root), SectionClock)
            route.visual_trace = ""
            self.assertIsNone(load_route_trace(route,root))

    def test_tree_uses_only_gameplay_buttons_and_stops_without_hud(self):
        tree = TreeTrial()
        self.assertEqual(tree.route.validation_state, "draft")
        route = compile_background_route(tree.route)
        self.assertEqual(len(route.touch_frames), 378)
        self.assertEqual(len(tree.clock.sections), 17)
        self.assertEqual(tree.guard(4.,4.), "stale")
        black = np.zeros((720,1280,3), dtype=np.uint8)
        self.assertFalse(tree.menu(black))
        self.assertEqual(tree.observe(0., black), "hud_lost")
        self.assertEqual(tree.guard(4.,4.), "hud_lost")

    def test_tree_score_requires_live_hud_and_multiple_observations(self):
        tree = TreeTrial()
        f = np.zeros((720,1280,3), np.uint8)
        f[25:51,587:693,1] = tree.images["title"]
        f[21:37,1253:1258,1] = 180
        board = f[48:87,558:727,1]
        for num, x in zip([0,2,1],[77,60,42]):
            board[7:33,x:x+17] = tree.images["digits"][num]
        self.assertEqual(read_count(board,tree.images["digits"]),120)
        self.assertTrue(tree.live(f))
        self.assertEqual(tree.observe(.1, f), "")
        self.assertEqual(tree.observe(.15, f), "target")
        self.assertEqual(tree.score,120)
        self.assertEqual(tree.guard(.2,.2),"target")
        tree.reason = "off_route"
        tree.score = tree.score_at_stop = 10
        tree._sample = None
        self.assertEqual(tree.observe(.3, f, read_only=True), "")
        self.assertEqual(tree.observe(.4, f, read_only=True), "")
        self.assertEqual((tree.score_at_stop, tree.score, tree.reason), (10, 120, "off_route"))
