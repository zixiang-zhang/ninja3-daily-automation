"""Regressions for contact timing, Android buffering and terrain evidence."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from nmd3.core.background_route import compile_background_route
from nmd3.core.host_input import HOST_KEY_EVENT
from nmd3.core.route import (Route, RoutePlayer, RouteRecorder, RouteTouchFrame,
                             training_streak)
from nmd3.core.route_spatial import SpatialJumpGate, edge_distance, wall_distance
from nmd3.core.touch_input import TouchDevice


def key(t, code, value):
    return RouteTouchFrame(t, [(HOST_KEY_EVENT, code, value)])


def recorded():
    return Route(name="example", preserve_key_holds=True,
                 host_key_curves={"87": [(0,1088,632), (.063,1088,631), (.073,1088,631)],
                                  "32": [(0,83,331), (.120,83,331)]},
                 touch_frames=[key(.1,32,1), key(.174,87,1), key(.20,87,0), key(.28,32,0)])


class PrecisionTests(unittest.TestCase):
    def test_releases_and_overlapping_short_tap(self):
        compiled = compile_background_route(recorded())
        self.assertEqual([f.t for f in compiled.touch_frames], [.1,.174,.2,.28])
        self.assertNotIn((1,330,0), compiled.touch_frames[2].events)
        self.assertIn((1,330,0), compiled.touch_frames[3].events)

    def test_legacy_and_true_drag_keep_macro_timing(self):
        for legacy in (False, True):
            r = recorded()
            r.preserve_key_holds = not legacy
            if not legacy:
                r.host_key_curves["87"][1] = (.063,1058,632)
            times = [round(f.t, 3) for f in compile_background_route(r).touch_frames]
            self.assertIn(.237, times)
            self.assertIn(.247, times)

    def test_batched_android_timestamps_with_and_without_device_path(self):
        rec = RouteRecorder("adb", "serial")
        rec.touch_device = TouchDevice("/dev/input/event1",0,1279,0,719,53,54)
        rec._t0 = 10.
        with patch("nmd3.core.route.time.perf_counter", return_value=10.3):
            for ts, path, value in [(84., "", "00000007"), (84.075,"/dev/input/event1: ", "ffffffff")]:
                rec._consume_getevent_line(f"[ {ts:.6f}] {path}0003 0039 {value}")
                rec._consume_getevent_line(f"[ {ts:.6f}] {path}0000 0000 00000000")
        rec._align_device_frames()
        self.assertEqual([f.t for f in rec.touch_frames], [.225,.3])

    def test_clock_jump_cannot_compress_skill_then_jump(self):
        clock = [0.]
        sync = SimpleNamespace(offset=0.)
        def send(frame):
            if frame.t == .1:
                sync.offset = .44
        route = compile_background_route(recorded())
        player = RoutePlayer(route, None, None, touch_frame=send, visual_sync=sync,
                             async_stop_watcher=False)
        with patch("nmd3.core.route.time.perf_counter", side_effect=lambda: clock[0]), \
             patch("nmd3.core.route.time.sleep", side_effect=lambda dt: clock.__setitem__(0, clock[0]+dt)):
            self.assertEqual(player._play(0.), "finished")
        rows = player.input_timing_rows
        self.assertGreater(rows[1]["sent"]-rows[0]["sent"], .064)
        self.assertLess(player.input_timing["hold_max_abs_error_ms"], 1.)
        self.assertEqual(player.input_timing["collapsed_presses"], 0)
        self.assertTrue(all(row["sent"] >= row["scheduled"] for row in rows))

    @patch("nmd3.core.route_spatial._ground_player", return_value=(350,349))
    def test_background_mountain_and_spike_are_not_anchors(self, _):
        img = np.full((720,1280,3), 220, np.uint8)
        img[374:464,430:520] = (56,67,118)
        img[451:478,273:355] = 45
        img[518:,0:885] = 58
        img[365:,890:] = 46
        self.assertIsNone(edge_distance(img))
        self.assertEqual(wall_distance(img), 540)

    @patch("nmd3.core.route_spatial.wall_distance", return_value=54)
    def test_single_observation_and_stalled_wall_do_not_advance(self, _):
        gate = SpatialJumpGate([{"t":7.044,"distance":53,"kind":"wall"}])
        frame = np.zeros((720,1280,3), np.uint8)
        gate.observe(6.94, frame)
        self.assertIsNone(gate.deadline(7.044, 6.95))
        gate.observe(7.01, frame)
        self.assertIsNone(gate.deadline(7.044, 7.02))
        gate.committed(7.044, 7.045, None)
        self.assertTrue(gate.anchors_ok())

    @patch("nmd3.core.route_spatial.wall_distance", return_value=207)
    def test_capture_finishing_after_dispatch_can_verify_but_never_retime(self, _):
        gate = SpatialJumpGate([{"t":9.016,"distance":205,"kind":"wall"}])
        gate.committed(9.016, 9.017, None)
        frame = np.zeros((720,1280,3), np.uint8)
        gate.observe(8.95, frame)
        self.assertFalse(gate.anchors_ok())
        gate.observe(9.01, frame)
        self.assertTrue(gate.anchors_ok())
        self.assertIsNone(gate.deadline(9.016, 9.018))

    def test_slide_timing_comes_from_each_recording_across_maps(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock
        from nmd3.core.route_spatial import extract_spatial_record
        frame = np.zeros((720,1280,3), np.uint8)
        route = recorded()
        route.host_key_curves = {"83":[(0.,193,629), (.079,193,629)]}
        route.validation_state = "draft"
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "routes/recordings").mkdir(parents=True)
            for name, map_name, start, delay in (("a","鸦之巢",1.,.04), ("b","暗之狱",5.,.075)):
                route.name, route.map_name = name, map_name
                route.recording_video = f"routes/recordings/{name}.mp4"
                (root / route.recording_video).touch()
                route.touch_frames = [key(start,83,1), key(start+.04,83,0),
                                      key(start+.15,83,1), key(start+.24,83,0)]
                video = Mock()
                video.grab.side_effect = [True]*4 + [False]
                video.get.side_effect = [60] + [1000*(start+dt) for dt in (-.06,-.01,delay,delay+.03)]
                video.retrieve.return_value = (True, frame)
                with patch("nmd3.core.route_spatial.cv2.VideoCapture", return_value=video), \
                     patch("nmd3.core.route_spatial._aligned_video_offset", return_value=0.), \
                     patch("nmd3.core.route_spatial._slide_icon", side_effect=["down","down","slide","slide"]):
                    self.assertEqual(extract_spatial_record(route, compile_background_route(route), root), ([],None))
                self.assertEqual(len(route.slide_transitions), 1)
                self.assertAlmostEqual(route.slide_transitions[0]["transition"], start + delay)
                self.assertAlmostEqual(route.slide_transitions[0]["t"], start + .15)
            route.touch_frames = route.touch_frames[:2]
            self.assertEqual(extract_spatial_record(route, compile_background_route(route), root), ([],None))
            self.assertEqual(route.slide_transitions, [])

    def test_video_review_cannot_override_bad_branch_or_measured_miss(self):
        from pathlib import Path
        from nmd3.core.route_spatial import review_missing_positions
        spatial = {"anchors":[{"t":2.1}], "applied":[{"t":2.1, "position_verified":False}],
                   "branch_ok":False, "rescue_flashes":[]}
        for branch, rescue, observed in [(False,[],None), (True,[2.0],None), (True,[],170)]:
            spatial.update(branch_ok=branch, rescue_flashes=rescue)
            spatial["applied"][0]["observed_px"] = observed
            with patch("nmd3.core.route_spatial.cv2.VideoCapture") as reader:
                self.assertFalse(review_missing_positions(recorded(), {"spatial":spatial}, Path.cwd()))
                reader.assert_not_called()

    def test_video_review_needs_multiple_close_frames_and_own_trace(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock
        from nmd3.core.route_spatial import review_missing_positions
        frame = np.zeros((720,1280,3), np.uint8)
        r = recorded()
        r.visual_trace = "routes/recordings/source.npz"
        reference = SimpleNamespace(times=np.array([4.12]), frames=np.array([[1.]]))
        with TemporaryDirectory() as directory:
            folder = Path(directory) / "routes/recordings"
            folder.mkdir(parents=True)
            (folder / "verify.mp4").touch()
            for times, pos, valid in [([4121], 435., False), ([4120,4137], 448., False),
                                      ([4080,4095], 435., False), ([4119,4136], 435., True)]:
                row = {"t":4.12, "actual":4.121, "position_verified":False,
                       "kind":"wall", "target_px":200, "observed_px":None}
                spatial = {"anchors":[{"t":4.12,"distance":200,"progress_px":435.}],
                           "branch_ok":True, "applied":[row]}
                result = {"spatial":spatial, "video":"routes/recordings/verify.mp4",
                          "trace":"routes/recordings/verify.npz"}
                video = Mock()
                video.grab.side_effect = [True]*len(times) + [False]
                video.get.side_effect = times
                video.retrieve.return_value = (True, frame)
                with patch("nmd3.core.route_spatial.cv2.VideoCapture", return_value=video), \
                     patch("nmd3.core.route_spatial._aligned_video_offset", return_value=0.), \
                     patch("nmd3.core.route_spatial.wall_distance", return_value=217), \
                     patch("nmd3.core.route_sync.load_route_trace", return_value=reference), \
                     patch("nmd3.core.route_sync.progress_position", return_value=pos), \
                     patch("nmd3.core.route_sync.scene_signature", return_value=np.array([1.])):
                    self.assertEqual(review_missing_positions(r, result, Path(directory)), valid)

    def test_air_drop_defers_only_the_second_slide(self):
        gate = SpatialJumpGate([], slide_transitions=[
            {"first":2.695, "t":2.804, "transition":2.742}])
        self.assertTrue(gate.near(2.62))
        self.assertIsNone(gate.slide_delay(2.804, 2.77))
        with patch("nmd3.core.route_spatial._slide_icon", side_effect=["down", "slide", "slide"]):
            gate.observe(2.68, None)
            gate.observe(2.79, None)
            gate.observe(2.82, None)
        self.assertIsNone(gate.slide_delay(2.695, 2.7))
        self.assertAlmostEqual(gate.slide_delay(2.804, 2.82), .048)
        self.assertIsNone(gate.slide_delay(3.034, 2.82))

    def test_duplicate_board_read_cannot_delay_or_prove_takeoff(self):
        from nmd3.core.route_spatial import _approach_speed
        speed = _approach_speed([(2.53,189),(2.58,153),(2.63,117)], 2.78, 9)
        self.assertAlmostEqual(speed, 720.)
        self.assertIsNone(_approach_speed([(2.53,189)], 2.78, 9))
        observations = [(2.637,107),(2.681,87),(2.720,87)]
        for reference in ({}, {"speed_px_s":speed}):
            gate = SpatialJumpGate([dict(t=2.782, kind="edge", distance=9, **reference)])
            with patch("nmd3.core.route_spatial._ground_player", return_value=(340,345)), \
                 patch("nmd3.core.route_sync.progress_position", return_value=None):
                for stamp, px in observations:
                    with patch("nmd3.core.route_spatial._edge_from_player", return_value=px):
                        gate.observe(stamp, None)
                    if stamp == 2.681:
                        first = gate.deadline(2.782, stamp)
                due = gate.deadline(2.782, 2.725)
                self.assertEqual(due, first)
                if reference:
                    self.assertLess(due, 2.782)
                    self.assertGreater(due, 2.73)
                    gate.committed(2.782, due, due)
                    self.assertFalse(gate.anchors_ok())
                else:
                    self.assertIsNone(due)

    def test_unchanged_second_verification_reuses_the_calibration(self):
        from pathlib import Path
        from nmd3.core.route_spatial import extract_spatial_record
        route = recorded()
        route.map_name, route.validation_state = "炎之窟", "draft"
        route.recording_video = "routes/recordings/original.mp4"
        route.spatial_anchors = [{"kind":"edge", "t":2., "distance":10}]
        timing = {"expected":4, "sent":4, "scheduled_max_error_ms":2, "hold_max_abs_error_ms":1}
        route.comparison["repeatability"] = training_streak(route, True, timing)
        with patch("nmd3.core.route_sync._recording_path", return_value=None) as path:
            self.assertEqual(extract_spatial_record(route, route, None), (route.spatial_anchors, None))
            path.assert_not_called()
            route.touch_frames[0].t += .1
            self.assertEqual(extract_spatial_record(route, route, Path.cwd()), ([], None))
            path.assert_any_call(Path.cwd(), route.recording_video)

    def test_gui_two_successes_then_failure(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock
        from run_gui import Nmd3AssistantGUI
        from nmd3.core.route import select_match_route

        class Inline:
            def __init__(self, target, daemon):
                self.start = target

        def verify(route, *args, video_result, **kwargs):
            video_result.update(input_timing={"sent":4, "expected":4, "scheduled_max_error_ms":3,
                                             "hold_max_abs_error_ms":1})
            return result

        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "routes" / "3v3_test.json"
            r = recorded()
            r.difficulty, r.map_name, r.validation_state = "困难", "炎之窟", "draft"
            r.save(path)
            gui = SimpleNamespace(worker_thread=None, _route_recorder=None, _route_saving=False,
                _route_busy=lambda:False, _collect_ui_into_cfg=lambda cfg, strict:cfg, cfg={},
                _route_verify_var=SimpleNamespace(get=lambda:r.name), _route_verify_files={r.name:path},
                _route_verify_btn=Mock(), _route_verify_stop_btn=Mock(), _route_log=Mock(),
                _route_verify_finished=Mock(), _route_show_comparison=Mock(), after=lambda ms, f:f())
            with patch("run_gui.BASE_DIR", root), patch("threading.Thread", Inline), \
                 patch("nmd3.core.route_verify.verify_route", side_effect=verify), \
                 patch("nmd3.core.route_sync.compare_route_videos", return_value=None):
                for result, count in (("shop", 1), ("shop", 2), ("relay", 0)):
                    Nmd3AssistantGUI._route_verify_replay(gui)
                    saved = Route.load(path)
                    self.assertEqual(saved.comparison["repeatability"]["passes"], count)
                    selected = select_match_route(r.difficulty, r.map_name, "first", r.name, root)
                    self.assertEqual(selected is not None, count == 2)

    def test_replay_selection_checks_current_input_and_two_consecutive_passes(self):
        from nmd3.core.route import eligible_match_route
        r = recorded()
        r.validation_state = "verified"
        r.difficulty, r.map_name, r.end_marker = "困难", "炎之窟", "shop"
        r.comparison = {"endpoint_ok":True}
        timing = {"expected":4, "sent":4, "scheduled_max_error_ms":2, "hold_max_abs_error_ms":1}
        def eligible():
            return eligible_match_route(r, r.difficulty, r.map_name, r.segment)
        r.comparison["repeatability"] = training_streak(r, True, timing)
        self.assertFalse(eligible())
        r.comparison["repeatability"] = training_streak(r, True, timing)
        self.assertTrue(eligible())
        r.touch_frames[0].t += .05
        self.assertFalse(eligible())

    def test_repeatability_resets_on_failure_edit_or_compressed_press(self):
        r = recorded()
        timing = {"expected":4, "sent":4, "scheduled_max_error_ms":2, "hold_max_abs_error_ms":1}
        r.comparison["repeatability"] = training_streak(r, True, timing)
        self.assertEqual(r.comparison["repeatability"]["passes"], 1)
        self.assertEqual(training_streak(r, True, timing)["passes"], 2)
        self.assertEqual(training_streak(r, False, timing)["passes"], 0)
        self.assertEqual(training_streak(r, True, dict(timing, sent=3))["passes"], 0)
        self.assertEqual(training_streak(r, True, dict(timing, hold_max_abs_error_ms=None))["passes"], 0)
        self.assertEqual(training_streak(r, True, dict(timing, collapsed_presses=1))["passes"], 0)
        r.recording_video = "routes/recordings/new.mp4"
        self.assertEqual(training_streak(r, True, timing)["passes"], 1)
        r.recording_video = ""
        r.touch_frames[0].t += .01
        self.assertEqual(training_streak(r, True, timing)["passes"], 1)
