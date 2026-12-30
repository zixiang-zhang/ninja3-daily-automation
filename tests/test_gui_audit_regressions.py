"""Offline GUI button audit; never starts ADB or changes real configuration."""
from __future__ import annotations
import copy
import logging
import tempfile
import tkinter as tk
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from types import SimpleNamespace

import run_gui
from nmd3.core.config import DEFAULT_CONFIG, save_config
from nmd3.core.module_harness import (
    run_module_test, record_user_verdict, load_history, options_summary,
    list_module_specs, MODULE_FRONT_PAGE, MODULE_OPTION_SPECS, get_cfg_path,
)
from nmd3.gui_widgets import CircleToggle, SectionCard


class GuiAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.tmp.name)
        cls.cfg = cls.base / "config.yaml"
        save_config(copy.deepcopy(DEFAULT_CONFIG), cls.cfg)
        cls.patches = [patch.object(run_gui, "CONFIG_PATH", cls.cfg),
                       patch.object(run_gui, "BASE_DIR", cls.base),
                       patch.object(run_gui, "PRESETS_DIR", cls.base/"presets")]
        for p in cls.patches: p.start()
        init=tk.Tk.__init__
        def hidden_init(window,*a,**kw):
            init(window,*a,**kw)
            window.withdraw()
        with patch.object(tk.Tk, "__init__", hidden_init):
            cls.app=run_gui.Nmd3AssistantGUI()
        cls.app.update_idletasks()

    @classmethod
    def tearDownClass(cls):
        cls.app.destroy()
        for h in list(logging.getLogger().handlers):
            logging.getLogger().removeHandler(h)
            h.close()
        for p in reversed(cls.patches): p.stop()
        cls.tmp.cleanup()

    def widgets(self, parent):
        for c in parent.winfo_children():
            yield c
            yield from self.widgets(c)

    def test_progress_keeps_status_and_wraps_entire_result_in_small_window(self):
        app = self.app
        original = app.geometry()
        tid = "call_bounty_camp"
        summary = "等待队友加入房间，正在重新搜索。未确认免费的接力已跳过。" * 3
        try:
            app.attributes("-alpha", 0)
            app.geometry("1120x690+0+0")
            app.deiconify()
            app.update()
            app._update_task_status(tid, "partial", summary)
            app.update()
            canvas = app._status_canvas
            status = app._task_status_labels[tid]
            row = status.master
            detail = app._task_details[tid]
            self.assertEqual(status.cget("text"), "未完成")
            self.assertEqual(detail.cget("text"), summary)
            self.assertGreater(detail.winfo_height(), status.winfo_height())
            self.assertLessEqual(status.winfo_x() + status.winfo_reqwidth(), canvas.winfo_width())
            self.assertLessEqual(detail.winfo_x() + detail.winfo_reqwidth(), canvas.winfo_width())
            self.assertLessEqual(canvas.winfo_rootx() + canvas.winfo_width(),
                                 app.winfo_rootx() + app.winfo_width())
            self.assertLessEqual(row.winfo_y() + row.winfo_height(),
                                 canvas.canvasy(canvas.winfo_height()) + 1)
            for state, result, expected in (
                ("ok", "本轮未刷出可加入的队伍", "已巡检"),
                ("ok", "SS+ 悬赏次数已满", "今日已完成"),
                ("skipped", "待开放后定时补做", "等待复查"),
                ("pending", "新游戏日", "待运行"),
            ):
                app._update_task_status(tid, state, result)
                app.update()
                self.assertEqual(status.cget("text"), expected)
                self.assertEqual(detail.cget("text"), result)
                self.assertLessEqual(status.winfo_x() + status.winfo_reqwidth(), canvas.winfo_width())
            app._update_task_status(tid, "running", "")
            app.update()
            self.assertFalse(detail.winfo_ismapped())
        finally:
            app.withdraw()
            app.geometry(original)
            app.attributes("-alpha", 1)

    def test_registered_buttons_and_visible_configurable_placeholders(self):
        app=self.app
        self.assertTrue(all(x["task_id"] in MODULE_FRONT_PAGE for x in list_module_specs()))
        self.assertTrue(all(get_cfg_path(DEFAULT_CONFIG,path) is not None for specs in MODULE_OPTION_SPECS.values() for path,_ in specs))
        widgets=list(self.widgets(app))
        cards=[w for w in widgets if isinstance(w,SectionCard) and w.unimplemented]
        self.assertGreater(len(cards),5)
        self.assertTrue(all(w.winfo_manager() for w in cards))
        todos=[w for w in widgets if isinstance(w,CircleToggle) and w.badge=="未实现"]
        self.assertTrue(todos);self.assertTrue(all(t.winfo_manager() for t in todos))
        pending=[w for w in widgets if isinstance(w,CircleToggle) and w.badge=="待开放核验"]
        self.assertEqual(len(pending),0)
        # Every formerly hidden regional control is mounted to its variable,
        # even when its ordinary seasonal tab is not the current one.
        keys=["clan.pray_jade_count", "parrot.assembly_rotating.桌球忍者", "parrot.duel.wudao_guess_screenshot"]
        for ev,fields in [("异鬼活动",("use_cards_enabled","card_count","card_swipe","clear_own_yigui","clear_card_policy","clear_difficulty","clear_rank_limit")),("拟态特训",("do_daily_tasks",)),("海音长鸣",("rescue_mode","card_throw_timing","tower_climb","tower_daily","tower_target_floor","tower_drop_on_fail"))]:
            keys.extend(f"region.seasonal_configs.{ev}.{field}" for field in fields)
        for key in keys:
            self.assertIn(key,app.vars)
            name=str(app.vars[key])
            mounted=[]
            for w in widgets:
                if isinstance(w,CircleToggle) and str(w.var)==name:mounted.append(w)
                elif isinstance(w,SectionCard) and str(w.master_var)==name:mounted.append(w)
                elif "textvariable" in w.keys() and str(w.cget("textvariable"))==name:mounted.append(w)
            self.assertTrue(any(w.winfo_manager() for w in mounted),key)

    def test_module_panel_preserves_region_and_wudao_placeholders(self):
        app=self.app
        original=app._test_selected_id
        try:
            app._test_subpanel_expanded["region_hangup"]=True
            app._test_selected_id="region_hangup";app._test_options_rendered_for="";app._render_module_test_options()
            controls=[w for w in self.widgets(app._test_options_frame) if isinstance(w,CircleToggle)]
            labels={w._txt_lbl.cget("text") for w in controls if w.winfo_manager()}
            for name in ("做每日任务并领奖","救援模式","幻音塔爬塔","幻音塔每日"):
                self.assertIn(name,labels)
            for task,paths in (("wudao_dahui",("parrot.duel.wudao_guess","parrot.duel.wudao_guess_screenshot")),("clan_daily",("clan.pray_jade_count",))):
                self.assertTrue(all(any(p==path for p,_ in MODULE_OPTION_SPECS.get(task,[])) for path in paths),task)
        finally:
            app._test_selected_id=original;app._test_options_rendered_for="";app._render_module_test_options()

    def test_route_busy_blocks_competing_actions(self):
        app=self.app
        app._route_connecting=True
        try:
            with patch.object(run_gui.messagebox,"showinfo") as called, patch.object(run_gui,"InstanceLock") as lock:
                app._start_run()
                app._start_module_test()
                app._route_record_start()
                app._route_verify_replay()
                app._route_import()
                app._probe_emulator_connection()
                app._load_selected_preset()
                app._on_theme_change()
                self.assertEqual(called.call_count,8)
                lock.assert_not_called()
            app._route_show_comparison()
            self.assertEqual(app._route_rec_btn.cget("state"),"disabled")
            self.assertEqual(app._route_import_btn.cget("state"),"disabled")
        finally:
            app._route_connecting=False
            app._route_show_comparison()

    def test_route_finished_opens_selected_pair_and_handles_seek(self):
        from collections import deque
        from PIL import Image
        from nmd3.core.route import Route

        app = self.app
        path = self.base / "routes/3v3_paired.json"
        route = Route("双屏回归", difficulty="困难", map_name="炎之窟",
                      recording_video="routes/recordings/a.mp4",
                      last_verification_video="routes/recordings/b.mp4",
                      comparison={"first_mismatch":.8})
        route.save(path)
        (self.base / "routes/recordings").mkdir(exist_ok=True)
        for video in (route.recording_video, route.last_verification_video):
            (self.base/video).write_bytes(b"fake")
        with patch("nmd3.route_compare._PairDecoder") as decoder:
            decoder.return_value.results = deque()
            window = None
            try:
                app._route_open_after_verify = path
                app._route_verify_finished()
                window = app._route_comparison_window
                window.withdraw()
                self.assertEqual(app._route_verify_files[app._route_verify_var.get()], path)
                frames = [Image.new("RGB", (32,18)) for _ in range(2)]
                window._render(0, 0., 2., False, frames, False)
                self.assertIn("估算", window._sync["text"])
                self.assertTrue(all(window._photos))
                window._locate.invoke()
                self.assertAlmostEqual(window._position, .3)
                self.assertFalse(window._playing)
                window._speed.invoke()
                self.assertEqual(window._rate, .5)
                window._scrub(SimpleNamespace(x=8))
                self.assertEqual(window._position, 0.)
                window._seek(.65)
                window._render(0, 1., 2., False, frames, False)
                self.assertAlmostEqual(window._position, .65)
                window._restart.invoke()
                self.assertTrue(window._playing)
                self.assertEqual(window._position, 0.)
            finally:
                if window is not None:
                    window.close()
                path.unlink()
                app._route_verify_refresh()
            decoder.return_value.close.assert_called_once()

    def test_route_basic_panel_and_optional_actions(self):
        app=self.app
        self.assertTrue(app._route_rec_btn.winfo_manager())
        self.assertTrue(app._route_stop_btn.winfo_manager())
        self.assertTrue(app._route_verify_btn.winfo_manager())
        self.assertFalse(app._route_import_btn.master.master.winfo_manager())
        self.assertFalse(app._route_map_rows.winfo_manager())
        app._route_advanced_btn.invoke()
        try:
            self.assertTrue(app._route_import_btn.master.master.winfo_manager())
        finally:app._route_advanced_btn.invoke()
        app._route_match_options_btn.invoke()
        try:self.assertTrue(app._route_map_rows.winfo_manager())
        finally:app._route_match_options_btn.invoke()

    def test_tree_trial_controls_share_exclusive_lock_and_manual_stop(self):
        app = self.app
        self.assertTrue(app._tree_start.winfo_manager())
        self.assertFalse(app._route_busy())
        def single_run(cfg, stop, notify, root):
            self.assertTrue(app._route_busy())
            self.assertEqual(app._tree_start.cget("state"), "disabled")
            self.assertFalse(stop.is_set())
            app._tree_stop.invoke()
            self.assertTrue(stop.is_set())
            notify("已停止")
        with patch("nmd3.tasks.prep_tree_route.run_tree_trial", side_effect=single_run) as trial, \
                patch.object(run_gui.threading, "Thread") as thread:
            thread.side_effect = lambda target, **kw: SimpleNamespace(start=target)
            app._tree_start.invoke()
            app.update()
        trial.assert_called_once()
        self.assertFalse(app._route_busy())
        self.assertEqual(app._tree_status.cget("text"), "已停止")
        self.assertEqual(app._tree_stop.cget("state"), "disabled")

    def test_unverified_hud_retains_recorded_input_as_draft(self):
        import cv2
        from nmd3.core.route import Route,RouteTouchFrame,eligible_match_route,list_routes
        app=self.app
        im=cv2.imread(str(Path(__file__).parent/'fixtures'/'training_early_hud.jpg'))
        recorder=Mock();recorder.stop.return_value=[RouteTouchFrame(0.25,[(3,47,0),(3,57,1)]),RouteTouchFrame(0.4,[(3,57,-1)])]
        video=Mock();video.process=None;video.alignment_offset=0.0
        client=Mock();client.adb_path='adb';client.serial='mock';client.route_key_curves.return_value={};client.last_route_capture_source='adb';client.screencap_route.return_value=im
        class DoneThread:
            def __init__(self,target,daemon):self.target=target
            def start(self):self.target()
            def join(self,timeout=None):pass
        app._route_name_var.set('未核验录制回归')
        def immediate(delay,fn=None,*args):
            if fn is not None and delay==0:fn(*args)
        try:
            with patch('nmd3.core.adb_client.AdbClient',return_value=client),patch('nmd3.core.instance_lock.InstanceLock'),patch('nmd3.core.route.RouteRecorder',return_value=recorder),patch('nmd3.core.route.RouteVideoRecorder',return_value=video),patch('nmd3.core.vision.VisionEngine'),patch('nmd3.tasks.base.CombatAdapter.is_3v3_route_start_hud',return_value=True),patch('nmd3.core.route_sync.observed_marker',return_value='shop'),patch.object(run_gui.threading,'Thread',DoneThread),patch.object(app,'after',side_effect=immediate),patch.object(app,'_update_preview'):
                app._route_record_start()
                recorder.mark_start.assert_called_once()
                self.assertIs(app._route_recorder,recorder)
                app._route_record_stop()
            paths=[p for p in list_routes('3v3',self.base) if '未核验录制回归' in p.name]
            self.assertEqual(len(paths),1)
            route=Route.load(paths[0]);self.assertEqual(len(route.touch_frames),2)
            self.assertEqual(route.validation_state,'draft');self.assertTrue(route.capture_error)
            self.assertFalse(eligible_match_route(route,route.difficulty,route.map_name,route.segment))
            self.assertIn('未核验草稿',app._route_verify_var.get())
        finally:
            app._route_recorder=None;app._route_saving=False;app._route_connecting=False
            app._route_release_instance();app._route_name_var.set('我的跑法')
            for p in list_routes('3v3',self.base):
                if '未核验录制回归' in p.name:p.unlink()
            app._route_verify_refresh()

    def test_cancelled_verification_preserves_previous_metadata_and_video(self):
        from nmd3.core.route import Route
        app=self.app
        media=self.base/"routes"/"recordings"
        media.mkdir(parents=True,exist_ok=True)
        old=media/"old.mp4"; old.write_bytes(b"old video")
        new=media/"cancelled.mp4"; new.write_bytes(b"partial video")
        route=Route(name="gui-cancel",map_name="map",difficulty="hard",
                    validation_state="verified",comparison={"endpoint_ok":True},
                    last_verification_video="routes/recordings/old.mp4")
        path=self.base/"routes"/"route-gui-cancel.json"; route.save(path)
        before=path.read_bytes()
        app._route_verify_files={"cancel-route":path}; app._route_verify_var.set("cancel-route")
        class DoneThread:
            def __init__(self,target,daemon):self.target=target
            def start(self):self.target()
        def cancelled(*args,stop_event,video_result,**kwargs):
            stop_event.set(); video_result["video"]="routes/recordings/cancelled.mp4"
        try:
            with patch("nmd3.core.route_verify.verify_route",side_effect=cancelled),patch.object(run_gui.threading,"Thread",DoneThread),patch.object(app,"after"):
                app._route_verify_replay()
            self.assertEqual(path.read_bytes(),before)
            self.assertTrue(old.exists());self.assertFalse(new.exists())
        finally:
            app._route_verify_stop_event=None
            app._route_verify_files={};app._route_verify_var.set("")
            app._route_show_comparison()

    def test_close_waits_for_recording_and_does_not_destroy(self):
        app=self.app
        app._route_connecting=True
        try:
            with patch.object(run_gui.messagebox,"askyesno",return_value=True), patch.object(app,"_route_record_stop") as stop, patch.object(app,"after") as after, patch.object(app,"destroy") as destroy, patch.object(app,"_save_ui_to_config") as save:
                app._on_close()
                stop.assert_called_once();after.assert_called_once();destroy.assert_not_called();save.assert_not_called()
                app._on_close(31000)
                destroy.assert_not_called();save.assert_not_called()
        finally:
            app._route_connecting=False
            app.stop_event.clear()

    def test_offline_button_uses_current_unsaved_config_without_overwriting_file(self):
        app=self.app
        app._test_selected_id="friend_rice_ball"
        app._test_checked_ids=[]
        app._test_mode_var.set("inspect")
        app.vars["daily.friend_list_extra_send"].set(True)
        before=self.cfg.read_bytes()
        invoked=[]
        class DoneThread:
            def __init__(self,target,daemon): self.target=target
            def start(self): self.target()
            def is_alive(self): return False
        def test_runner(tid,cfg,base_dir,**kw):
            invoked.append((tid,cfg["daily"]["friend_list_extra_send"]))
            return {"task_id":tid,"mode":"inspect","verdict":"pass","summary":"offline"}
        # Fake worker exercises the actual submit + config freeze entry point.
        with patch.object(run_gui.threading,"Thread",DoneThread),patch.object(run_gui,"run_module_test",side_effect=test_runner):
            app._start_module_test()
        self.assertEqual(invoked,[("friend_rice_ball",True)])
        self.assertEqual(self.cfg.read_bytes(),before)
        app._test_queue.get_nowait()
        self.assertTrue(app._route_busy())  # callback not processed yet, cannot start another operation
        app._worker_completion_pending=False;app.worker_thread=None

    def test_search_no_match_cannot_launch_stale_selection(self):
        app=self.app
        app._test_checked_ids=[]
        app._test_search_var.set("__not_a_real_module__")
        app._refresh_module_test_list()
        self.assertEqual(app._test_selected_id,"")
        with patch.object(run_gui.messagebox,"showinfo") as info,patch.object(run_gui,"run_module_test") as runner:
            app._start_module_test()
            info.assert_called_once();runner.assert_not_called()
        app._test_search_var.set("");app._refresh_module_test_list()

    def test_checkbox_switch_flushes_old_module_first(self):
        app=self.app
        app._test_selected_id="mail_claim"
        idx=app._test_list_ids.index("friend_rice_ball")
        seen=[]
        with patch.object(app._test_listbox,"nearest",return_value=idx),patch.object(app,"_flush_module_test_entries",side_effect=lambda:seen.append(app._test_selected_id)),patch.object(app,"_toggle_module_test_checked") as toggle:
            self.assertEqual(app._on_module_test_click(SimpleNamespace(x=2,y=3)),"break")
            self.assertEqual(seen,["mail_claim"])
            toggle.assert_called_once_with("friend_rice_ball")
            self.assertEqual(app._on_module_test_double_click(SimpleNamespace(x=2,y=3)),"break")
            self.assertEqual(toggle.call_count,1)

    def test_cannot_judge_unselected_or_unrun_report(self):
        app=self.app
        app._test_selected_id="daily_signin"
        with patch.object(run_gui.messagebox,"showinfo") as info,patch.object(run_gui,"record_user_verdict") as record:
            app._test_report={"task_id":"mail_claim","verdict":"pass"}
            app._judge_module_test("符合预期")
            app._test_report={"task_id":"daily_signin","verdict":"not_run"}
            app._judge_module_test("符合预期")
            self.assertEqual(info.call_count,2);record.assert_not_called()
        app._test_report=None


class HarnessAuditTests(unittest.TestCase):
    def test_report_shows_normalized_effective_star_range(self):
        rows=options_summary("bounty_daily",copy.deepcopy(DEFAULT_CONFIG),{
            "assembly.bounty.ss_plus_min_star":5,"assembly.bounty.ss_plus_max_star":2})
        by_path={r["path"]:r for r in rows}
        self.assertEqual(by_path["assembly.bounty.ss_plus_min_star"]["value"],5)
        self.assertEqual(by_path["assembly.bounty.ss_plus_max_star"]["value"],5)

    def test_invalid_override_returns_structured_error_and_safe_report_path(self):
        with tempfile.TemporaryDirectory() as td:
            cfg=copy.deepcopy(DEFAULT_CONFIG)
            result=run_module_test("bounty_daily",cfg,td,overrides={"assembly.bounty.ss_plus_min_star":"bad"})
            self.assertEqual(result["verdict"],"error")
            result=run_module_test("../../bad",cfg,td,mode="../fail")
            self.assertEqual(result["verdict"],"error")
            root=Path(td)/"logs"/"module_tests"
            self.assertEqual(Path(result["report_path"]).parent.resolve(),root.resolve())

    def test_unrun_report_cannot_pollute_last_test_history(self):
        with tempfile.TemporaryDirectory() as td:
            cfg=copy.deepcopy(DEFAULT_CONFIG)
            report=run_module_test("mail_claim",cfg,td)
            initial=load_history(td,cfg)["mail_claim"]
            record_user_verdict({"task_id":"mail_claim","verdict":"not_run"},"符合预期",base_dir=td,cfg=cfg)
            self.assertEqual(load_history(td,cfg)["mail_claim"],initial)
            self.assertTrue(Path(report["report_path"]).exists())

if __name__ == "__main__": unittest.main()
