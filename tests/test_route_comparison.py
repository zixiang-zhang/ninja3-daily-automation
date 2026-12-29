"""Offline tests for paired playback. No emulator or user's recordings required."""
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from nmd3.core.route import Route
from nmd3.core.route_timing import summarize_input_timing
from nmd3.core.route_validation import review_point, verification_summary
from nmd3.route_compare import _Stream, _PairDecoder


class Capture:
    """Frame timestamps deliberately disagree with nominal FPS."""

    def __init__(self, path):
        self.pts = [0., 21., 98., 140., 202., 320., 1000., 1500.]
        self.index = -1
        self.closed = False

    def isOpened(self):
        return not self.closed

    def get(self, prop):
        return {cv2.CAP_PROP_FPS:30, cv2.CAP_PROP_FRAME_COUNT:len(self.pts),
                cv2.CAP_PROP_POS_MSEC:self.pts[self.index]}[prop]

    def grab(self):
        self.index += 1
        return self.index < len(self.pts)

    def retrieve(self):
        return True, np.full((18,32,3), self.index, np.uint8)

    def release(self):
        self.closed = True


class ComparisonTests(unittest.TestCase):
    @patch("nmd3.route_compare.cv2.VideoCapture", Capture)
    def test_pts_offset_backward_seek_and_eof(self):
        stop = threading.Event()
        source, replay = (_Stream("local", offset, (32,18)) for offset in (.1, .2))
        self.assertEqual(replay.read(.1, stop), "等待画面")
        self.assertEqual(source.read(.30, stop).getpixel((0,0))[0], 4)
        self.assertEqual(replay.read(.30, stop).getpixel((0,0))[0], 2)
        original = source.cap
        self.assertEqual(source.read(.12, stop).getpixel((0,0))[0], 1)
        self.assertTrue(original.closed)
        self.assertEqual(source.read(5., stop), "录像已结束")
        self.assertEqual(source.read(.42, stop).getpixel((0,0))[0], 5)
        stop.set()
        self.assertIsNone(source.read(1., stop))

    def test_direct_failure_has_priority_over_missing_frame_and_particles(self):
        route = Route("demo", comparison={"first_mismatch":.5, "spatial":{
            "applied":[{"t":2., "position_verified":False, "observed_px":None},
                       {"t":4.1, "position_verified":False, "observed_px":-23}],
            "rescue_flashes":[4.9], "branch_ok":False}})
        self.assertEqual(review_point(route), (4.1,"landing"))
        self.assertIn("4.10", verification_summary(route)[0])
        route.comparison["spatial"].update(branch_ok=True, rescue_flashes=[])
        route.comparison["spatial"]["applied"].pop()
        self.assertEqual(review_point(route), (2.,"unobserved"))
        route.comparison.pop("spatial")
        self.assertEqual(review_point(route), (.5,"visual"))
        route.last_input_timing = summarize_input_timing([
            {"sent":1., "expected":1., "events":[(3,57,5)]},
            {"sent":1.225, "expected":1.2, "events":[(3,57,-1)]}], 2)
        self.assertEqual(review_point(route), (1.2,"timing"))

    @patch("nmd3.route_compare.cv2.VideoCapture", Capture)
    @patch("nmd3.route_compare._aligned_video_offset", return_value=None)
    def test_decoder_pairs_latest_request_and_releases_files(self, _):
        route = Route("demo", last_verification_offset=.1, end_marker_t=1.4)
        with TemporaryDirectory() as td:
            root = Path(td)
            decoder = _PairDecoder(route, root, [root/"a.mp4", root/"b.mp4"], (32,18))
            try:
                decoder.seek(1, .6)
                decoder.seek(2, .30)
                until = time.monotonic() + 4.
                while time.monotonic() < until:
                    if decoder.results:
                        result = decoder.results.pop()
                        if isinstance(result, Exception):
                            raise result
                        if result[0] == 2:
                            break
                    time.sleep(.01)
                else:
                    self.fail("Latest request never decoded")
                self.assertEqual(result[:4], (2, .30, 1.4, False))
                self.assertEqual([f.getpixel((0,0))[0] for f in result[4]], [5,4])
            finally:
                decoder.close()
                decoder.thread.join(2.)
            self.assertFalse(decoder.thread.is_alive())
