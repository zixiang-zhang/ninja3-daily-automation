"""Tests for manual skip-module engine (SkipTaskRequested / DailyRunner / GUI progress click)."""

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from nmd3.core.navigator import GameNavigator, SkipTaskRequested, StopRequested
from nmd3.core.runner import DailyRunner
from nmd3.tasks.base import BaseTask, TaskResult


class TestManualSkipEngine(unittest.TestCase):
    def test_check_control_skip_and_stop_precedence(self):
        stop = threading.Event()
        skip = threading.Event()
        nav = object.__new__(GameNavigator)
        nav._stop_check = stop.is_set
        nav._pause_check = None
        nav._skip_check = skip.is_set
        nav._skip_inhibited = False
        nav._preempt_check = None
        nav._preempt_inhibited = False
        nav._task_deadline = None

        nav.check_control()
        skip.set()
        with self.assertRaises(SkipTaskRequested):
            nav.check_control()
        # Inhibited during recovery return_home -> does not re-raise skip
        nav._skip_inhibited = True
        nav.check_control()
        # Full Stop ALWAYS takes precedence over Skip (even while skip is inhibited)
        stop.set()
        with self.assertRaises(StopRequested) as ctx:
            nav.check_control()
        self.assertNotIsInstance(ctx.exception, SkipTaskRequested)

    def test_runner_skips_running_and_preskipped_modules_and_continues(self):
        skip_evt = threading.Event()
        preskip = {"t2"}
        executed = []
        notified = []

        class _T1(BaseTask):
            task_id = "t1"
            display_name = "模块一"
            def is_enabled(self): return True
            def run(self):
                executed.append("t1")
                skip_evt.set()
                self.nav.check_control()
                return TaskResult(self.display_name, "ok", "done")

        class _T2(BaseTask):
            task_id = "t2"
            display_name = "模块二"
            def is_enabled(self): return True
            def run(self):
                executed.append("t2")
                return TaskResult(self.display_name, "ok", "done")

        class _T3(BaseTask):
            task_id = "t3"
            display_name = "模块三"
            def is_enabled(self): return True
            def run(self):
                executed.append("t3")
                return TaskResult(self.display_name, "ok", "t3 ok")

        runner = DailyRunner.__new__(DailyRunner)
        runner.cfg = {"safety": {"resume_skip_completed": False, "_disable_checkpoint_write": True}, "squad": {"enabled": False}}
        runner.adb = SimpleNamespace(close_shell=lambda: None, ensure_connected=lambda: None)
        runner.vision = SimpleNamespace(read_home_resources=lambda _i: {})
        runner.history = SimpleNamespace(append_run=lambda **kw: {})
        runner._on_task_update = lambda tid, st, sm: notified.append((tid, st, sm))
        runner._on_history_saved = None
        runner._pending_rice_ball_ids = []
        runner._pending_daily_retry_ids = []
        runner._active_result_slots = {}
        runner._consume_skip = skip_evt.clear
        runner._preskip_check = lambda tid: tid in preskip
        runner._mode_3v3_retry_after = 0.0
        runner._clan_war_done_cn_date = ""
        runner._wudao_champion_done_cn_date = ""
        runner._wudao_knockout_done_cn_date = ""
        runner.prepare = lambda: None
        runner._safe_read_resources = lambda: {}
        runner._is_mode_3v3_done_today = lambda now=None: True
        runner._run_due_scheduled_game_events = lambda *a, **kw: 0
        runner._remember_safe_daily_retry = lambda *a, **kw: None
        runner._remember_scheduled_event_result = lambda *a, **kw: None

        nav = object.__new__(GameNavigator)
        nav._stop_check = None
        nav._pause_check = None
        nav._skip_check = skip_evt.is_set
        nav._skip_inhibited = False
        nav._preempt_check = None
        nav._preempt_inhibited = False
        nav._task_deadline = None
        nav._last_task_ended_home = True
        nav._hub_handoff_key = ""
        nav.log_dir = None
        nav.clear_expected_pages = lambda: None
        nav.clear_task_deadline = lambda: None
        nav.set_task_deadline = lambda *a, **kw: None
        nav.return_home = Mock(return_value=True)
        nav.capture = lambda **kw: None
        nav.is_home = lambda _i: True
        runner.nav = nav

        import nmd3.core.runner as rmod
        with patch.object(rmod, "TASK_CLASSES", [_T1, _T2, _T3]):
            results = runner.run_once(mode_label="skip_test")

        # T1 started and was skipped mid-run; T2 was pre-skipped without running; T3 finished ok!
        self.assertEqual(executed, ["t1", "t3"])
        self.assertEqual([(r.name, r.status) for r in results], [
            ("模块一", "skipped"),
            ("模块二", "skipped"),
            ("模块三", "ok"),
        ])
        self.assertFalse(results[0].write_checkpoint)
        self.assertFalse(results[1].write_checkpoint)
        self.assertFalse(skip_evt.is_set())
        nav.return_home.assert_called()

    def test_gui_progress_row_click_skips_running_and_toggles_pending(self):
        import run_gui
        app = object.__new__(run_gui.Nmd3AssistantGUI)
        app.theme = run_gui.THEMES["雪月青岚"]
        app.skip_event = threading.Event()
        app.pause_event = threading.Event()
        app.pause_event.set()
        app._skip_lock = threading.Lock()
        app._preskip_task_ids = set()
        app._running_task_id = "t1"
        app._task_display_states = {"t1": "running", "t2": "pending", "t3": "ok"}
        app._task_display_names = {"t1": "模块一", "t2": "模块二", "t3": "模块三"}
        app.worker_thread = SimpleNamespace(is_alive=lambda: True)
        app.btn_pause = MagicMock()
        app._task_status_dots = {"t1": MagicMock(), "t2": MagicMock(), "t3": MagicMock()}
        app._task_status_labels = {"t1": MagicMock(), "t2": MagicMock(), "t3": MagicMock()}
        app._task_skip_btns = {"t1": MagicMock(), "t2": MagicMock(), "t3": MagicMock()}

        # 1. Click currently running module -> sets skip_event and unpauses!
        app._on_progress_row_click("t1")
        self.assertTrue(app.skip_event.is_set())
        self.assertFalse(app.pause_event.is_set())

        # 2. Click pending module -> toggles preskip ON then OFF!
        app._on_progress_row_click("t2")
        self.assertTrue(app._is_task_preskipped("t2"))
        self.assertEqual(app._task_display_states["t2"], "preskipped")
        app._on_progress_row_click("t2")
        self.assertFalse(app._is_task_preskipped("t2"))
        self.assertEqual(app._task_display_states["t2"], "pending")

        # 3. Click finished module -> no-op
        app._on_progress_row_click("t3")
        self.assertFalse(app._is_task_preskipped("t3"))


if __name__ == "__main__":
    unittest.main()
