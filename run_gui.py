"""忍卷 · 忍者必须死3 每日清日常助手 (Original Ink-Wash Desktop Studio GUI).

Features:
  - 3 curated aesthetic themes: 雪月青岚 (Snow-Moonlight Ink-Wash) / 绯樱暮雪 (Sakura Twilight) / 幽夜水墨 (Dark Ink)
  - 4x supersampled PIL anti-aliased circular checkboxes, pill switches, rounded buttons & ink-wash header banner
  - Original left-sidebar Desktop Studio navigation (作战台 / 常规日常 / 商店召唤 / 悬赏竞技 / 地区活动 / 战果历史 / 引擎设置)
  - Interactive 6-activity pill center for rotating seasonal events + modern left-accent card headers + hover (i) tooltips
  - Live emulator preview, auto-scrolling module flow tracker, colored dark ink log console & execution audit history
"""

from __future__ import annotations

import copy
import logging
import os
import queue
import sys
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, scrolledtext, simpledialog, ttk
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageTk

from nmd3.core import version as app_version
from nmd3.core.license import (
    LicenseManager,
    format_device_code,
    get_license_manager,
    is_compiled_release,
)
from nmd3.core.updater import (
    check_for_update,
    download_update_zip,
    prepare_and_launch_hot_update,
)

BASE_DIR = (
    Path(sys.executable).resolve().parent
    if is_compiled_release()
    else Path(__file__).resolve().parent
)
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from nmd3.core.config import (
    delete_preset,
    list_presets,
    load_config,
    load_preset,
    rename_preset,
    save_config,
    save_preset,
)
from nmd3.core.history import HistoryStore
from nmd3.core.instance_lock import AlreadyRunningError, InstanceLock
from nmd3.core.module_harness import (
    MODULE_FRONT_PAGE,
    MODULE_OPTION_SPECS,
    MODULE_OPTION_WIDGETS,
    format_batch_text,
    format_options_text,
    format_report_text,
    get_cfg_path,
    get_option_widget_spec,
    list_module_specs,
    load_history,
    options_summary,
    parse_override_value,
    record_user_verdict,
    run_many_module_tests,
    run_module_test,
    set_cfg_path,
    spend_override_warnings,
)
from nmd3.core.navigator import StopRequested
from nmd3.core.runner import TASK_CLASSES, DailyRunner
from nmd3.gui_widgets import (
    FONT_FAMILY,
    THEMES,
    ActivityPillBar,
    CircleToggle,
    DashedDivider,
    IconCache,
    MultiCheckDropdown,
    PillToggle,
    RoundedButton,
    ScrollablePage,
    SectionCard,
    SidebarNav,
    build_ink_header_banner,
)

CONFIG_PATH = BASE_DIR / "config.yaml"
PRESETS_DIR = BASE_DIR / "presets"


class TkLogHandler(logging.Handler):
    def __init__(self, log_queue: queue.Queue):
        super().__init__()
        self.log_queue = log_queue

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.log_queue.put((record.levelname, self.format(record)))
        except Exception:
            pass


class Nmd3AssistantGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.cfg = load_config(CONFIG_PATH)
        self.log_dir = BASE_DIR / self.cfg.get("logging", {}).get("log_dir", "logs")
        self.history_store = HistoryStore(self.log_dir)

        theme_name = str(self.cfg.get("ui", {}).get("theme", "雪月青岚"))
        if theme_name not in THEMES:
            theme_name = "雪月青岚"
        self.theme_name = theme_name
        self.theme = THEMES[theme_name]
        self.icons = IconCache(self.theme)

        self.title(f"忍卷 · 忍者必须死3 每日清日常助手 v{app_version.APP_VERSION}")
        self.geometry("1280x795")
        self.minsize(1120, 690)
        self.configure(bg=self.theme["bg"])

        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        self.skip_event = threading.Event()
        self._skip_lock = threading.Lock()
        self._preskip_task_ids: set = set()
        self._running_task_id: str = ""
        self._task_display_states: Dict[str, str] = {}
        self.worker_thread: Optional[threading.Thread] = None
        self._run_lock: Optional[InstanceLock] = None
        self._probe_running = False
        self.log_queue: queue.Queue = queue.Queue()

        self.vars: Dict[str, tk.Variable] = {}
        self._task_status_labels: Dict[str, tk.Label] = {}
        self._task_status_dots: Dict[str, tk.Label] = {}
        self._task_skip_btns: Dict[str, tk.Label] = {}
        self._task_row_widgets: Dict[str, List[tk.Widget]] = {}
        self._task_display_names: Dict[str, str] = {cls.task_id: cls.display_name for cls in TASK_CLASSES}
        self._task_row_index: Dict[str, int] = {}
        self._status_canvas: Optional[tk.Canvas] = None
        self._quick_buttons: List[RoundedButton] = []
        self._quick_button_map: Dict[str, Tuple[RoundedButton, str]] = {}
        self._selected_preset_name: str = ""
        self._toast_frame: Optional[tk.Frame] = None
        self._toast_after_id: Optional[str] = None
        self._last_banner_state: Tuple[str, str, str] = (
            "idle",
            "快捷一站式反馈就绪",
            "点击上方任意一站式按钮，将实时汇报「扫描是否已满 → 直接退出/自动执行 → 完成提示」。",
        )
        self._preview_photo: Optional[ImageTk.PhotoImage] = None
        self._header_photo: Optional[ImageTk.PhotoImage] = None
        self._history_records: List[dict] = []
        self._active_tab_key: str = "dashboard"
        self._active_seasonal_ev: str = "镜界百器"
        self._seasonal_frames: Dict[str, tk.Frame] = {}
        self._activity_bar: Optional[ActivityPillBar] = None
        self._pages: Dict[str, tk.Widget] = {}
        self._root_container: Optional[tk.Frame] = None
        # 单模块黑盒测试台状态（主题重建界面时保留选中与上次报告）
        self._test_selected_id: str = ""
        self._test_mode_value: str = "inspect"
        self._test_report: Optional[dict] = None
        self._test_batch: Optional[dict] = None  # 上次批量汇总（复制报告优先）
        self._test_checked_ids: List[str] = []  # 勾选顺序即执行顺序
        self._test_live_status: Dict[str, str] = {}  # 运行中徽章（待测/运行中/本次结果）
        self._test_overrides: Dict[str, dict] = {}  # task_id -> {路径: 临时值}，不写配置
        self._test_options_rendered_for: str = ""
        self._test_option_committers: list = []
        self._test_subpanel_expanded: Dict[str, bool] = {}  # task_id -> 是否展开内嵌清单/活动子面板
        self._test_seasonal_ev: str = "镜界百器"
        self._test_list_ids: List[str] = []
        self._test_queue: queue.Queue = queue.Queue()  # worker -> UI 线程安全回传

        self._setup_logging()
        self._apply_ttk_theme()
        # Prevent closed Combobox / unfocused Spinbox from mutating values when scrolling the page!
        for cls_name in ("TCombobox", "TSpinbox"):
            for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                try:
                    self.unbind_class(cls_name, seq)
                except Exception:
                    pass
        self.bind_all("<MouseWheel>", self._dispatch_mousewheel)
        self._license_expired_prompt_open: bool = False
        self._license_poll_after_id: Optional[str] = None
        self._build_ui()
        self._poll_logs()
        self._poll_license_status()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(1200, self._startup_license_and_update_check)

    # ---------- Shared Variable Registry (keeps mirrored toggles 100% synced across tabs!) ----------

    def _get_bool_var(self, key: str, default: bool) -> tk.BooleanVar:
        if key not in self.vars:
            self.vars[key] = tk.BooleanVar(value=bool(default))
        return self.vars[key]  # type: ignore[return-value]

    def _get_int_var(self, key: str, default: int) -> tk.IntVar:
        if key not in self.vars:
            self.vars[key] = tk.IntVar(value=int(default))
        return self.vars[key]  # type: ignore[return-value]

    def _get_str_var(self, key: str, default: str) -> tk.StringVar:
        if key not in self.vars:
            self.vars[key] = tk.StringVar(value=str(default))
        return self.vars[key]  # type: ignore[return-value]

    # ---------- Route （跑法） recording ----------
    _route_recorder = None
    _route_video_recorder = None
    _route_record_lock = None
    _route_instance_lock = None

    def _route_release_instance(self):
        obj=self._route_instance_lock
        self._route_instance_lock=None
        if obj:obj.release()

    def _route_import(self) -> None:
        """Upload an existing route/macro file, analyse + convert it into a
        named route for the selected difficulty/map/style."""
        if self._route_busy():
            messagebox.showinfo("正在运行", "请先停止录制、验证或任务再导入跑法。")
            return
        from tkinter import filedialog
        from nmd3.core.instance_lock import InstanceLock
        from nmd3.core.route import import_route_file

        src = filedialog.askopenfilename(
            title="选择要导入的跑法/延迟点击/雷电宏文件",
            filetypes=[("跑法/宏文件", "*.json *.txt *.macro *.record"), ("所有文件", "*.*")],
        )
        if not src:
            return
        style_map = {"无伤跑法": "no_damage", "一速跑法": "speed", "金币跑法": "coins", "自定义": "custom"}
        name = (self._route_name_var.get() or "导入跑法").strip()
        from nmd3.core.route import segment_from_label
        segment = segment_from_label(self._route_segment_var.get())
        try:
            with InstanceLock(BASE_DIR):
                route = import_route_file(
                    Path(src), name=name,
                    difficulty=self._route_diff_var.get(),
                    map_name=self._route_map_var.get(),
                    style=style_map.get(self._route_style_var.get(), "custom"),
                    root=BASE_DIR,
                    segment=segment, validation_state="draft",
                )
        except Exception as exc:
            self._route_status.config(text=f"导入失败: {exc}")
            return
        self._route_verify_refresh(selected=route)
        self._route_status.config(
            text=f"已导入并转换成跑法「{route.name}」({route.action_count} 个操作, {route.difficulty}-{route.map_name}), 请先验证回放，通过后才会自动使用。")

    def _route_record_start(self) -> None:
        """Arm the recorder; t=0 is auto-aligned to the first combat-HUD
        frame detected via screenshots. Video recording starts at the same time."""
        import subprocess as _sp
        import threading as _th
        import time
        import uuid
        from datetime import datetime as _dt

        from nmd3.core.adb_client import AdbClient
        from nmd3.core.route import RouteRecorder, RouteVideoRecorder

        if self._route_busy():
            messagebox.showinfo("正在运行", "请先停止当前任务、录制、验证或连接检查，再开始录制。")
            return

        # Immediate feedback first: probing ports runs off the Tk main thread.
        previous = self.__dict__.get("_route_comparison_window")
        if previous is not None and previous.winfo_exists():
            previous.close()
        self._route_connecting=True
        self._route_cancel_requested=False
        self._route_show_comparison()
        self._route_rec_btn.config(state="disabled", text="连接中...")
        self._route_stop_btn.config(state="normal",text="停止并保存")
        self._route_status.config(text="正在连接模拟器...")
        self.update_idletasks()
        emu_cfg = dict(self.cfg.get("emulator", {}) or {})
        self._record_metadata = (self._route_name_var.get().strip() or "我的跑法", self._route_style_var.get(), self._route_map_var.get().strip(), self._route_diff_var.get(), self._route_segment_var.get())
        self._route_end_marker = ""
        self._route_end_marker_t = 0.0
        self._route_saving = False
        from nmd3.core.route_sync import RouteTrace
        self._route_trace = RouteTrace()
        self._route_phase_markers = []
        self._route_setup_frame = ""
        self._route_season_effect = ""
        self._route_battle_effect = ""
        self._route_clock_source = "adb"
        self._route_key_curves = {}
        self._route_start_frame = ""
        self._route_video_thread=None
        self._route_record_error = ""

        def _connect_and_wait_hud():
            import cv2
            import numpy as np

            from nmd3.tasks.base import CombatAdapter
            from nmd3.core.vision import VisionEngine
            from nmd3.core.route_verify import recording_setup_status
            from nmd3.core.route_sync import observed_marker,effect_name,BATTLE_EFFECTS,SEASON_EFFECTS

            try:
                from nmd3.core.instance_lock import InstanceLock
                self._route_instance_lock=InstanceLock(BASE_DIR).acquire()
                client = AdbClient(emu_cfg, dict(self.cfg.get("safety", {}) or {}))
                client.connect()
                self._route_key_curves=client.route_key_curves()
                if self._route_cancel_requested:raise RuntimeError("已取消待命")
                adb = client.adb_path
                serial = client.serial
                vision=VisionEngine(BASE_DIR / "assets" / "templates", ocr_backend=str(self.cfg.get("safety",{}).get("ocr_backend","auto")))
                self._route_record_lock = _th.Lock()
                self._route_record_error = ""
                recorder = RouteRecorder(adb, serial)
                recorder.start()
                if self._route_cancel_requested:
                    recorder.stop();raise RuntimeError("已取消待命")
                video_recorder = RouteVideoRecorder(adb, serial)
                video_id = _dt.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
                with self._route_record_lock:
                    if self._route_cancel_requested:
                        recorder.stop()
                        raise RuntimeError("已取消待命")
                    self._route_recorder = recorder
                    self._route_connecting = False
                    self._route_video_recorder = video_recorder
                    self._route_video_output_path = BASE_DIR / "routes" / "recordings" / f"{video_id}.mp4"
            except Exception as exc:
                self._route_release_instance()
                self._route_recorder = None
                self._route_video_recorder = None
                self.after(0, lambda message=f"录制启动失败: {exc}（确认模拟器已打开）": self._route_record_start_failed(message))
                return

            def _armed_ui():
                if self._route_recorder is not recorder or self._route_saving:return
                if not self.winfo_exists():
                    return
                if hasattr(self, "_route_rec_btn") and self._route_rec_btn.winfo_exists():
                    self._route_rec_btn.config(text="待命中...")
                if hasattr(self, "_route_stop_btn") and self._route_stop_btn.winfo_exists():
                    self._route_stop_btn.config(state="normal")
                if hasattr(self, "_route_status") and self._route_status.winfo_exists():
                    self._route_status.config(
                        text=f"已连接 {serial}，等待单人训练；手动录制时保持游戏前台，验证回放在后台运行。"
                        "检测到实际开局后自动录制，抵达目标只标记；随时点击停止并保存。"
                    )

            self.after(0, _armed_ui)

            map_verified=False;last_ocr=0
            while not self._route_saving and self._route_recorder is recorder:
                try:
                    recorder.check_running()
                except RuntimeError as exc:
                    with self._route_record_lock:
                        if self._route_recorder is recorder:
                            recorder.stop()
                            self._route_recorder = None
                            self._route_video_recorder = None
                    self._route_release_instance()
                    self.after(0, lambda message=str(exc): self._route_record_start_failed(
                        f"触控采集连接中断：{message}"
                    ))
                    return
                capture_started_at = time.perf_counter()
                try:
                    img = client.screencap_route()
                    # Timestamp before Tk scheduling, HUD detection and file I/O.
                    captured_at = (capture_started_at + time.perf_counter()) / 2
                except Exception:
                    img = None
                if img is not None:
                    self.after(0, lambda im=img: self._update_preview(im))
                if self._route_saving:return
                if img is not None and CombatAdapter.is_3v3_route_start_hud(img):
                    if not map_verified:
                        # Never throw away a manually played run merely because setup OCR was late.
                        # This fallback is a diagnostic draft, not an eligible automatic route.
                        self._route_record_error="开局前未核验地图/难度/段落；输入将保存为草稿，不会用于自动匹配。"
                        self._route_log(self._route_record_error)
                    try:
                        with self._route_record_lock:
                            if self._route_recorder is recorder:
                                video_recorder = self._route_video_recorder
                                if video_recorder is None:
                                    raise RuntimeError("录屏器未初始化。")
                                combat_started_at = captured_at
                                recorder.mark_start(combat_started_at)
                                self._route_trace.add(0.,img)
                                self._route_clock_source=client.last_route_capture_source
                                start_file=BASE_DIR / "routes" / "recordings" / f"{video_id}_start.jpg"
                                start_file.parent.mkdir(parents=True,exist_ok=True)
                                if cv2.imwrite(str(start_file),img):self._route_start_frame=start_file.relative_to(BASE_DIR).as_posix()
                                def _start_video(video_recorder=video_recorder, combat_started_at=combat_started_at):
                                    try:
                                        video_recorder.start()
                                        video_recorder.mark_alignment(combat_started_at)
                                    except Exception as exc:self._route_log(f"录像启动失败，但保留原生输入录制：{exc}")
                                self._route_video_thread=_th.Thread(target=_start_video,daemon=True)
                                self._route_video_thread.start()
                            else:
                                return
                    except Exception as exc:
                        recorder.stop()
                        self._route_recorder = None
                        self._route_video_recorder = None
                        self._route_release_instance()
                        self.after(0, lambda message=str(exc): self._route_record_start_failed(message))
                        return
                    def _recording_ui():
                        if self._route_recorder is not recorder or self._route_saving:
                            return
                        self._route_rec_btn.config(text="录制中")
                        self._route_status.config(text="选图未核验，仅保存草稿。" if self._route_record_error
                                                  else "正在记录操作，到达商店后点「停止并保存」。")
                    self.after(0, _recording_ui)
                    # Stop only when explicitly requested. Landmarks never disable the save button.
                    full=self._record_metadata[-1]=="全程"
                    last_marker=""
                    phase="run"
                    from nmd3.core.route import RouteCheckpoint
                    self._route_phase_markers.append(RouteCheckpoint(0,"phase:run"))
                    while self._route_recorder is recorder and not self._route_saving:
                        try:
                            recorder.check_running()
                        except RuntimeError as exc:
                            self._route_record_error = str(exc)
                            self.after(0, lambda: self._route_status.config(text="采集连接中断；已录数据保留，请点击停止并保存。"))
                            return
                        try:
                            frame_started=time.perf_counter(); frame = client.screencap_route(); frame_time=(frame_started+time.perf_counter())/2
                        except Exception:
                            frame = None
                        if frame is not None and not self._route_saving:
                            self._route_trace.add(frame_time-combat_started_at,frame)
                            self.after(0, lambda im=frame: self._update_preview(im))
                            marker=observed_marker(frame,CombatAdapter,vision,full=full)
                            observed_phase=marker if marker in ("shop","boss") else ("run" if CombatAdapter._has_bottom_run_controls(frame) else "")
                            if observed_phase and observed_phase!=phase:
                                phase=observed_phase
                                self._route_phase_markers.append(RouteCheckpoint(frame_time-combat_started_at,"phase:"+phase))
                            if marker in ("relay","unsafe") and not self._route_end_marker:
                                self._route_record_error="录制中出现接力/支付风险，保留草稿，不自动启用"
                            target=marker=="shop"
                            if target and not self._route_end_marker:
                                self._route_end_marker=marker
                                self._route_end_marker_t=frame_time-combat_started_at
                                recorder.mark_end(frame_time)
                                self.after(0, lambda: self._route_recorder is recorder and
                                           self._route_rec_btn.config(text="已到商店"))
                                self._route_log("已到目标商店，操作已封存。点击「停止并保存」，商店内的操作不会录入跑法。")
                                return
                            if marker=="boss" and not self._route_end_marker:
                                self._route_record_error="未核验商店便进入Boss，保留草稿"
                                recorder.mark_end(frame_time)
                                self._route_log("未核验商店便进入Boss；跑图输入已封存，仍可手动停止并保存。")
                                return
                            if marker and marker!=last_marker:
                                self._route_log(f"录制地标：{marker}（{frame_time-combat_started_at:.2f}s）；仍在录制，请手动停止保存")
                            last_marker=marker
                        _th.Event().wait(0.02)
                    return
                if img is not None and time.perf_counter()-last_ocr>1.1:
                    last_ocr=time.perf_counter()
                    txt=vision.read_text_concat(img,roi=(0,0,1280,720))
                    _,_,target_map,target_diff,seg=self._record_metadata
                    setup_status=recording_setup_status(vision,img,txt,target_map,target_diff,seg)
                    if setup_status=="ready":
                        before=map_verified
                        map_verified=True
                        if map_verified:
                            self._route_battle_effect=effect_name(vision.read_text_concat(img,roi=(580,190,1235,248)),BATTLE_EFFECTS)
                            effect=vision.read_text_concat(img,roi=(835,248,1235,315)).strip()
                            if effect:self._route_season_effect=effect_name(effect,SEASON_EFFECTS)
                            setup_file=BASE_DIR/"routes"/"recordings"/f"{video_id}_setup.jpg"
                            if not before or not setup_file.exists():
                                setup_file.parent.mkdir(parents=True,exist_ok=True)
                                if cv2.imwrite(str(setup_file),img):self._route_setup_frame=setup_file.relative_to(BASE_DIR).as_posix()
                            if not before:self._route_log("选图已核验，请点游戏内「完成」开始跑图。")
                    elif setup_status in ("selection","mismatch"):
                        map_verified=False
                        if setup_status=="mismatch":self.after(0,lambda:self._route_status.config(text="选图或段落不匹配，请调整游戏内选项。"))
                _th.Event().wait(0.02)

        _th.Thread(target=_connect_and_wait_hud, daemon=True).start()

    def _route_record_start_failed(self, message: str) -> None:
        self._route_connecting=False
        self._route_saving=False
        self._route_rec_btn.config(state="normal", text="开始录制")
        self._route_stop_btn.config(state="disabled", text="停止并保存")
        self._route_status.config(text=f"录制未启动: {message}")
        self._route_show_comparison()

    def _route_record_stop(self) -> None:
        import threading as _th
        from datetime import datetime as _dt

        from nmd3.core.route import Route, route_output_path, segment_from_label

        recorder = self._route_recorder
        if recorder is None and getattr(self,"_route_connecting",False):
            self._route_cancel_requested=True
            self._route_status.config(text="正在取消连接...")
            return
        if recorder is None or self._route_saving:
            return
        self._route_saving = True
        recorder.mark_end()
        lock = self._route_record_lock or _th.Lock()
        self._route_stop_btn.config(state="disabled", text="正在保存...")
        self._route_status.config(text="正在结束录制并保存视频/跑法，请稍候...")
        name,style_label,map_name,difficulty,segment_label=self._record_metadata
        style_map = {"无伤跑法": "no_damage", "一速跑法": "speed", "金币跑法": "coins", "自定义": "custom"}
        style = style_map.get(style_label, "custom")
        segment = segment_from_label(segment_label)
        video_output_path = getattr(self, "_route_video_output_path", None)
        video_recorder = self._route_video_recorder

        def _finish_recording():
            try:
                with lock:
                    if self._route_recorder is not recorder:
                        return
                    self._route_recorder = None
                    self._route_video_recorder = None
                    touch_frames = recorder.stop()
                video_file = ""
                video_error = ""
                if self._route_video_thread:self._route_video_thread.join(timeout=5)
                if video_recorder is not None and video_recorder.process is not None:
                    try:
                        if video_output_path is None:
                            raise RuntimeError("未设置本地视频保存路径。")
                        saved_video = video_recorder.stop(video_output_path)
                        video_file = saved_video.relative_to(BASE_DIR).as_posix()
                    except Exception as exc:
                        video_error = str(exc)
                if not touch_frames:
                    capture_error = getattr(self, "_route_record_error", "")
                    if capture_error:
                        message = f"未录到有效操作：{capture_error}"
                    elif video_file:
                        message = (
                            "同步视频已保存，但战斗开始后没有检测到键盘按键或触控输入，"
                            "因此未生成可回放跑法；请在战斗中实际操作后再停止。"
                        )
                    else:
                        message = "尚未检测到战斗画面，未开始录屏，也没有生成可回放跑法。"
                    if video_file:
                        message += f" 同步视频已保存：{video_file}"
                    if video_error:
                        message += f" 视频保存失败：{video_error}"
                    self.after(0, lambda text=message: self._route_record_finished(text))
                    return
                trace_path=video_output_path.with_suffix(".npz") if video_output_path else None
                trace_file=""
                if trace_path is not None:
                    try:
                        if self._route_trace.save(trace_path):trace_file=trace_path.relative_to(BASE_DIR).as_posix()
                    except Exception as exc:self._route_log(f"地标保存失败：{exc}")
                route = Route(
                    name=name, mode="3v3", style=style, map_name=map_name,
                    difficulty=difficulty, owner="custom", segment=segment,
                    recorded_at=_dt.now().strftime("%Y-%m-%d %H:%M"),
                    touch_frames=touch_frames, recording_video=video_file, validation_state="draft",
                    preserve_key_holds=True,
                    checkpoints=list(self._route_phase_markers),
                    end_marker=getattr(self,"_route_end_marker", ""),
                    end_marker_t=self._route_end_marker_t,
                    stop_on_boss=segment!="full",
                    visual_trace=trace_file, capture_error=self._route_record_error,
                    setup_frame=self._route_setup_frame, season_effect=self._route_season_effect,battle_effect=self._route_battle_effect,clock_source=self._route_clock_source,host_key_curves=self._route_key_curves,
                    start_frame=getattr(self,"_route_start_frame", ""),
                    video_alignment_offset=(
                        video_recorder.alignment_offset if video_recorder is not None else 0.0
                    ),
                )
                out, saved_name = route_output_path(
                    name, "3v3", BASE_DIR, route.difficulty, route.map_name,
                )
                route.name = saved_name
                route.save(out)
                message = (
                    f"已保存「{route.name}」：{route.action_count} 个操作，"
                    f"{len(route.touch_frames)} 个输入帧，{route.duration:.1f} 秒。草稿：需验证后才会自动使用。"
                )
                if self._route_record_error:message += f"（{self._route_record_error}）"
                if route.name != name:
                    message += " 同名跑法已存在，为保护旧记录已另存为新名称。"
                if video_file:
                    message += f" 同步视频：{video_file}"
                if video_error:
                    message += f"（视频保存失败：{video_error}）"
                self.after(0, lambda text=message, selected=out: self._route_record_finished(text, selected))
            except Exception as exc:
                message = f"保存跑法失败: {exc}"
                if video_recorder is not None and video_recorder.process is not None and video_output_path is not None:
                    try:
                        saved_video = video_recorder.stop(video_output_path)
                        message += f"；视频已单独保存：{saved_video.relative_to(BASE_DIR).as_posix()}"
                    except Exception as video_exc:
                        message += f"；视频也未能保存：{video_exc}"
                self.after(0, lambda text=message: self._route_record_finished(text))
            finally:
                self._route_release_instance()

        _th.Thread(target=_finish_recording, daemon=True).start()

    def _route_record_finished(self, message: str, selected_route=None) -> None:
        self._route_saving = False
        self._route_connecting=False
        self._route_rec_btn.config(state="normal", text="开始录制")
        self._route_stop_btn.config(state="disabled", text="停止并保存")
        self._route_status.config(text=message)
        self._route_verify_refresh(selected_route)

    def _route_log(self, msg: str) -> None:
        from datetime import datetime as _dt

        line = f"[{_dt.now().strftime('%H:%M:%S')}] {msg}"
        try:
            log_path = BASE_DIR / "logs" / "route_debug.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass
        def _show():
            if not self.winfo_exists():
                return
            try:
                if hasattr(self, "_route_status") and self._route_status.winfo_exists():
                    self._route_status.config(text=line if len(line) <= 110 else line[:105]+"…")
            except Exception:
                pass
            try:
                if hasattr(self, "log_text") and self.log_text.winfo_exists():
                    self.log_text.configure(state="normal")
                    self.log_text.insert("end", line + "\n")
                    self.log_text.see("end")
                    self.log_text.configure(state="disabled")
            except Exception:
                pass

        self.after(0, _show)

    def _route_verify_refresh(self, selected=None):
        from nmd3.core.route import Route, list_routes, MAPS_BY_DIFFICULTY
        from nmd3.route_panel import route_label

        # The displayed status changes after validation. Select by the file.
        if selected is None:
            selected = getattr(self, "_route_verify_files", {}).get(self._route_verify_var.get())
        routes = {}
        files = {}
        for path in list_routes("3v3", BASE_DIR):
            try:
                route = Route.load(path)
            except (OSError, ValueError, TypeError):
                continue
            if route.is_template or route.owner == "default":
                continue
            label = route_label(route)
            if label in files:
                label += f" · {path.stem}"
            if isinstance(selected, Route) and (route.name, route.map_name, route.difficulty, route.segment) == (
                    selected.name, selected.map_name, selected.difficulty, selected.segment):
                selected = path
            files[label] = path
            routes[label] = route
        self._route_verify_files = files
        self._route_verify_combo["values"] = list(files)
        label = next((name for name, path in files.items() if path == selected), next(iter(files), ""))
        self._route_verify_var.set(label)
        if label and routes[label].difficulty in MAPS_BY_DIFFICULTY:
            self._route_match_diff_var.set(routes[label].difficulty)
        self._route_panel.rebuild_maps()
        self._route_show_comparison()

    def _route_busy(self):
        # Optional instance state may not exist during GUI construction.
        # Avoid tkinter's attribute forwarding for our own Python attributes.
        state=self.__dict__
        worker=state.get("worker_thread")
        return bool((worker and worker.is_alive()) or state.get("_worker_completion_pending",False) or
                    state.get("_run_lock") is not None or
                    state.get("_route_recorder") is not None or
                    state.get("_route_connecting",False) or state.get("_route_saving",False) or
                    state.get("_route_verify_stop_event") is not None or
                    state.get("_probe_running",False))

    def _route_update_actions(self, route=None):
        from nmd3.core.route import route_video_path,route_input_timing_path,list_archived_routes,eligible_match_route
        busy=self._route_busy()
        available=bool(route and not route.is_template and route.owner!="default")
        states={
            "_route_original_video_btn":bool(route and route_video_path(route,BASE_DIR)),
            "_route_verification_video_btn":bool(route and route_video_path(route,BASE_DIR,True)),
            "_route_input_timing_btn":bool(route and route_input_timing_path(route,BASE_DIR)),
            "_route_compare_btn":bool(not busy and route and route_video_path(route,BASE_DIR) and route_video_path(route,BASE_DIR,True)),
            "_route_refresh_btn":not busy,
            "_route_delete_btn":available and not busy,
            "_route_restore_btn":bool(list_archived_routes(BASE_DIR)) and not busy,
            "_route_default_btn":available and not busy and eligible_match_route(route,route.difficulty,route.map_name,route.segment),
            "_route_verify_btn":available and not busy,
            "_route_rec_btn":not busy,
            "_route_import_btn":not busy,
        }
        for name,enabled in states.items():
            widget=self.__dict__.get(name)
            if widget is not None:widget.config(state="normal" if enabled else "disabled")
        if "_route_panel" in self.__dict__:
            self._route_verify_combo.config(state="disabled" if busy else "readonly")
            for field in self._route_panel.inputs:
                state = "normal" if isinstance(field, tk.Entry) else "readonly"
                field.config(state="disabled" if busy else state)
            for name in ("_route_rec_btn", "_route_verify_btn"):
                enabled = states[name]
                self.__dict__[name].config(bg=self.theme["accent" if enabled else "surface_hover"])

    def _route_archive_selected(self):
        from nmd3.core.route import Route,delete_route_with_media
        from nmd3.core.instance_lock import InstanceLock
        if self._route_busy():
            self._route_status.config(text="请先停止录制、验证或正在运行的任务。");return
        path=getattr(self,"_route_verify_files",{}).get(self._route_verify_var.get())
        if not path:return
        try:r=Route.load(path)
        except Exception as exc:self._route_status.config(text=f"无法读取跑法：{exc}");return
        if not messagebox.askyesno("删除个人跑法",f"删除「{r.name}」并永久清理独占的原录像、验证录像和地标数据？恢复删除仅能找回操作数据；其他跑法引用的文件会保留。"):return
        try:
            with InstanceLock(BASE_DIR):_,cleanup=delete_route_with_media(path,BASE_DIR)
        except Exception as exc:self._route_status.config(text=f"删除未完成：{exc}");return
        self._route_verify_refresh()
        self._route_status.config(text=f"已删除「{r.name}」，清理 {len(cleanup['removed'])} 个文件 / {cleanup['bytes']/1048576:.1f} MB。"+(f" {len(cleanup['failed'])} 个文件被占用，未能删除。" if cleanup["failed"] else ""))

    def _route_restore_latest(self):
        from nmd3.core.route import Route,list_archived_routes,restore_archived_route
        from nmd3.core.instance_lock import InstanceLock
        if self._route_busy():
            self._route_status.config(text="请先停止正在进行的任务。");return
        paths=list_archived_routes(BASE_DIR)
        if not paths:self._route_status.config(text="没有可以恢复的跑法。");return
        try:r=Route.load(paths[0])
        except Exception as exc:self._route_status.config(text=f"无法读取已删除跑法：{exc}");return
        if not messagebox.askyesno("恢复删除",f"恢复最近删除的「{r.name}」的操作数据？已清理的原录像和验证录像不会恢复。"):return
        try:
            with InstanceLock(BASE_DIR):dest=restore_archived_route(paths[0],BASE_DIR)
        except Exception as exc:self._route_status.config(text=f"恢复未完成：{exc}");return
        self._route_verify_refresh(dest)
        self._route_status.config(text=f"已恢复「{r.name}」。")

    def _route_set_author_default(self):
        from nmd3.core.route import Route,default_route_path,promote_default_route,eligible_match_route,segment_label
        from nmd3.core.instance_lock import InstanceLock
        if self._route_busy():self._route_status.config(text="请先停止正在进行的任务。");return
        path=getattr(self,"_route_verify_files",{}).get(self._route_verify_var.get())
        if not path:return
        try:
            r=Route.load(path)
            if not eligible_match_route(r,r.difficulty,r.map_name,r.segment):raise ValueError("必须先实际到达对应商店并验证通过。")
            dest=default_route_path(r,BASE_DIR)
            replace_existing=dest.exists()
            warning="（将替换此地图该段的旧作者默认跑法）" if replace_existing else ""
            if not messagebox.askyesno("设为作者默认跑法",f"将「{r.name}」设为 {r.difficulty}-{r.map_name}-{segment_label(r.segment)} 的作者默认？{warning}。仅复制已验证操作和匿名地标数据，不发布个人录像；不同战场效果仍可能影响跑图。"):return
            with InstanceLock(BASE_DIR):promote_default_route(path,BASE_DIR,replace_existing=replace_existing)
        except Exception as exc:self._route_status.config(text=f"设为默认未完成：{exc}");return
        self._route_verify_refresh()
        self._route_status.config(text=f"已设置作者默认：{r.difficulty}-{r.map_name}-{segment_label(r.segment)}；个人跑法与录像不变。")

    def _route_show_comparison(self, _event=None):
        if self.__dict__.get("_route_comparison_label") is None:return
        from nmd3.core.route import Route
        path=getattr(self,"_route_verify_files",{}).get(self._route_verify_var.get())
        try:r=Route.load(path) if path else None
        except Exception:r=None
        self._route_update_actions(r)
        self._route_panel.show_result(r)

    def _route_open_comparison(self):
        from nmd3.core.route import Route
        from nmd3.route_compare import RouteComparisonWindow
        path = self._route_verify_files.get(self._route_verify_var.get())
        if not path or self._route_busy():
            return
        try:
            previous = self.__dict__.get("_route_comparison_window")
            if previous is not None and previous.winfo_exists():
                previous.close()
            self._route_comparison_window = RouteComparisonWindow(self, Route.load(path), BASE_DIR)
        except (OSError, ValueError, tk.TclError) as exc:
            self._route_status.config(text=f"无法打开对比窗口，{exc}")

    def _tree_trial(self):
        """Arm just one user-started battle without touching daily task state."""
        from nmd3.tasks.prep_tree_route import run_tree_trial
        if self._route_busy():
            messagebox.showinfo("正在运行", "请先停止其他任务、录制或验证。")
            return
        try:
            cfg = self._collect_ui_into_cfg(copy.deepcopy(self.cfg), strict=True)
        except (ValueError, tk.TclError) as exc:
            self._tree_status.config(text=f"请检查设置，{exc}")
            return
        stop = threading.Event()
        self._route_verify_stop_event = stop
        self._tree_start.config(state="disabled")
        self._tree_stop.config(state="normal")
        self._tree_status.config(text="正在核验雷电中的神木备战页…")

        def worker():
            def notify(text):
                logging.info("[神木验证] %s", text)
                self.after(0, lambda: self._tree_status.config(text=text))

            def finish():
                self._route_verify_stop_event = None
                self._tree_start.config(state="normal")
                self._tree_stop.config(state="disabled")

            try:
                run_tree_trial(cfg, stop, notify, BASE_DIR)
            except Exception as exc:
                notify(f"验证未完成，{exc}")
            finally:
                self.after(0, finish)

        threading.Thread(target=worker, daemon=True).start()

    def _route_verify_replay(self) -> None:
        """Thin GUI wrapper: logic lives in nmd3.core.route_verify."""
        import threading as _th

        from nmd3.core.route import Route,route_artifact_paths,save_verification_and_cleanup
        from nmd3.core.route_verify import verify_route

        if self._route_busy():
            messagebox.showinfo("正在运行", "请先停止当前任务、录制、验证或连接检查，再验证跑法。")
            return

        label = self._route_verify_var.get()
        path = getattr(self, "_route_verify_files", {}).get(label)
        if not path:
            self._route_status.config(text="先在「验证跑法」里选一条已保存的跑法。")
            return
        try:
            route = Route.load(path)
        except (OSError, ValueError) as exc:
            self._route_status.config(text=f"跑法读取失败：{exc}")
            return
        previous_media=route_artifact_paths(route,BASE_DIR,verification_only=True)
        # Freeze config for the worker. Edits/saves while verifying must not
        # change the device, OCR, or execution policy half way through a run.
        try:
            verify_cfg=self._collect_ui_into_cfg(copy.deepcopy(self.cfg),strict=True)
        except tk.TclError as exc:
            self._route_status.config(text=f"配置有误：{exc}")
            return
        stop_event = _th.Event()
        previous = getattr(self, "_route_comparison_window", None)
        if previous is not None and previous.winfo_exists():
            previous.close()
        self._route_open_after_verify = None
        self._route_verify_stop_event = stop_event
        self._route_show_comparison()
        self._route_verify_btn.config(state="disabled", text="验证中...")
        self._route_verify_stop_btn.config(state="normal", text="停止验证")

        # Tk calls from the capture thread can block for a full GUI cycle.
        # Let the UI sample just the latest frame on its own thread instead.
        from collections import deque
        preview = deque(maxlen=1)
        done = _th.Event()

        def _preview():
            if done.is_set():
                return
            if preview:
                self._update_preview(preview.pop())
            self.after(125, _preview)

        def _worker():
            try:
                video_result={}
                outcome=verify_route(route,verify_cfg,BASE_DIR,self._route_log,
                    preview.append,
                    stop_event=stop_event,video_result=video_result)
                unstarted = not video_result and outcome in (
                    None, "setup_mismatch", "unsupported_segment", "background_unavailable",
                    "spatial_mismatch", "stopped")
                if not stop_event.is_set() and not unstarted:
                    from nmd3.core.route_validation import apply_verification
                    apply_verification(route, outcome, video_result, BASE_DIR, self._route_log)
                # An interrupted or unstarted verification is not evidence
                # that a previously passing route failed. Keep its metadata
                # and original verification footage; only discard new media
                # which has never been referenced by another route.
                if stop_event.is_set() or unstarted:
                    if video_result:
                        from nmd3.core.route import purge_recording_artifacts
                        from nmd3.core.instance_lock import InstanceLock
                        try:
                            with InstanceLock(BASE_DIR):
                                purge_recording_artifacts([video_result.get(k, "") for k in ("video","trace","input_timing_path")],BASE_DIR)
                        except Exception as exc:
                            self._route_log(f"临时验证文件暂未清理：{exc}")
                    self._route_log("验证未完成，原有验证结果及录像保留。")
                    return
                cleanup=save_verification_and_cleanup(route,path,previous_media,BASE_DIR)
                if route.last_verification_video and route.recording_video:
                    self._route_open_after_verify = path
                if cleanup["removed"]:self._route_log(f"已清理旧验证文件 {len(cleanup['removed'])} 个，释放 {cleanup['bytes']/1048576:.1f} MB。")
                if cleanup["failed"]:self._route_log("部分旧验证文件正在使用，下次验证或删除时重试。")
            except Exception as exc:
                self._route_log(f"验证/对比失败：{exc}")
            finally:
                done.set()
                self.after(0,self._route_verify_finished)

        _th.Thread(target=_worker, daemon=True).start()
        self.after(125, _preview)

    def _route_open_input_timing(self):
        import os
        from nmd3.core.route import Route,route_input_timing_path
        path=getattr(self,"_route_verify_files",{}).get(self._route_verify_var.get())
        if not path:return
        try:
            report=route_input_timing_path(Route.load(path),BASE_DIR)
            if not report:self._route_status.config(text="尚未生成操作时序明细，验证回放后可查看。");return
            if hasattr(os,"startfile"):os.startfile(str(report))
            else:self._route_status.config(text=f"操作时序明细：{report}")
        except Exception as exc:self._route_status.config(text=f"无法打开操作时序：{exc}")

    def _route_open_video(self, verification=False) -> None:
        import os
        from pathlib import Path

        from nmd3.core.route import Route

        label = self._route_verify_var.get()
        route_path = getattr(self, "_route_verify_files", {}).get(label)
        if route_path is None:
            self._route_status.config(text="请先选择一条跑法。")
            return
        route = Route.load(route_path)
        from nmd3.core.route import route_video_path
        video_path=route_video_path(route,BASE_DIR,verification)
        if video_path is None:
            self._route_status.config(text="没有关联的验证录像（执行验证回放后才会生成）。" if verification else "没有可用原录像。")
            return
        open_file = getattr(os, "startfile", None)
        if open_file is None:
            self._route_status.config(text=f"录制视频路径：{video_path}")
            return
        try:
            open_file(str(video_path))
        except OSError as exc:
            self._route_status.config(text=f"无法打开录制视频：{exc}")

    def _route_verify_cancel(self) -> None:
        stop_event = getattr(self, "_route_verify_stop_event", None)
        if stop_event is not None and not stop_event.is_set():
            stop_event.set()
            self._route_verify_stop_btn.config(state="disabled", text="正在停止...")
            self._route_log("已发送停止验证信号。")

    def _route_verify_finished(self) -> None:
        self._route_verify_stop_event = None
        if not self.winfo_exists():
            return
        self._route_verify_btn.config(text="验证回放")
        self._route_verify_stop_btn.config(state="disabled", text="停止验证")
        target = self.__dict__.pop("_route_open_after_verify", None)
        self._route_verify_refresh(target)
        if target and self._route_compare_btn.cget("state") == "normal":
            self._route_open_comparison()

    def _setup_logging(self) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        root = logging.getLogger()
        root.setLevel(logging.INFO)
        for h in list(root.handlers):
            root.removeHandler(h)
            try:
                h.close()
            except Exception:
                pass

        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S")
        qh = TkLogHandler(self.log_queue)
        qh.setFormatter(fmt)
        root.addHandler(qh)

        fh = logging.FileHandler(self.log_dir / "gui.log", encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        root.addHandler(fh)

    def _apply_ttk_theme(self) -> None:
        t = self.theme
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(
            "Nmd.TCombobox",
            fieldbackground=t["input_bg"],
            background=t["surface_alt"],
            foreground=t["input_fg"],
            bordercolor=t["border"],
            arrowcolor=t["accent"],
            padding=(6, 3),
        )
        style.map(
            "Nmd.TCombobox",
            fieldbackground=[("readonly", t["input_bg"])],
            foreground=[("readonly", t["input_fg"])],
            selectbackground=[("readonly", t["accent_soft"])],
            selectforeground=[("readonly", t["text"])],
        )
        style.configure(
            "Nmd.TSpinbox",
            fieldbackground=t["input_bg"],
            background=t["surface_alt"],
            foreground=t["input_fg"],
            bordercolor=t["border"],
            arrowcolor=t["accent"],
            padding=(4, 2),
        )
        style.configure(
            "Nmd.Treeview",
            background=t["surface"],
            fieldbackground=t["surface"],
            foreground=t["text"],
            bordercolor=t["border"],
            rowheight=26,
            font=(FONT_FAMILY, 9),
        )
        style.configure(
            "Nmd.Treeview.Heading",
            background=t["surface_alt"],
            foreground=t["text"],
            font=(FONT_FAMILY, 9, "bold"),
            relief="flat",
        )
        style.map("Nmd.Treeview", background=[("selected", t["accent_soft"])], foreground=[("selected", t["text"])])
        style.configure("Vertical.TScrollbar", background=t["border"], troughcolor=t["bg"], bordercolor=t["bg"], arrowsize=11)

    # ---------- Styled Primitive Helpers ----------

    def _make_entry(self, parent: tk.Widget, var: tk.StringVar, width: int = 28) -> tk.Entry:
        t = self.theme
        return tk.Entry(
            parent,
            textvariable=var,
            width=width,
            bg=t["input_bg"],
            fg=t["input_fg"],
            insertbackground=t["accent"],
            relief="flat",
            highlightbackground=t["border"],
            highlightcolor=t["accent"],
            highlightthickness=1,
            font=(FONT_FAMILY, 9),
        )

    def _make_combo(self, parent: tk.Widget, var: tk.StringVar, values: List[str], width: int = 12) -> ttk.Combobox:
        return ttk.Combobox(
            parent,
            textvariable=var,
            values=values,
            width=width,
            state="readonly",
            style="Nmd.TCombobox",
            font=(FONT_FAMILY, 9),
        )

    def _make_spin(self, parent: tk.Widget, var: tk.IntVar, lo: int, hi: int, inc: int = 1, width: int = 4) -> ttk.Spinbox:
        sb = ttk.Spinbox(
            parent,
            from_=lo,
            to=hi,
            increment=inc,
            textvariable=var,
            width=width,
            style="Nmd.TSpinbox",
            font=(FONT_FAMILY, 9),
        )

        def _on_spin_wheel(event):
            # Only adjust Spinbox value when explicitly clicked/focused; when focused, consume wheel so page stays still!
            try:
                if self.focus_get() is sb:
                    if getattr(event, "delta", 0) > 0:
                        sb.invoke("buttonup")
                    elif getattr(event, "delta", 0) < 0:
                        sb.invoke("buttondown")
                    return "break"
            except Exception:
                pass
            return None

        sb.bind("<MouseWheel>", _on_spin_wheel)
        return sb

    def _add_circle(
        self,
        parent: tk.Widget,
        card: Optional[SectionCard],
        key: str,
        label: str,
        default: bool,
        row: int,
        col: int,
        padx: int = 8,
        pady: int = 5,
        columnspan: int = 1,
        badge: str = "",
    ) -> CircleToggle:
        var = self._get_bool_var(key, default)
        t = CircleToggle(parent, label, var, self.icons, self.theme, badge=badge)
        t.grid(row=row, column=col, columnspan=columnspan, sticky="w", padx=padx, pady=pady)
        if card is not None:
            card.register_toggle(t)
        return t

    def _make_note(self, parent: tk.Widget, text: str, danger: bool = False, unimpl: bool = False) -> tk.Label:
        t = self.theme
        try:
            pbg = str(parent.cget("bg"))
            bg = pbg if pbg.startswith("#") else t["surface"]
        except Exception:
            bg = t["surface"]
        fg = t["danger"] if danger else (t.get("unimpl_bar", t["warn"]) if unimpl else t["accent"])
        return tk.Label(
            parent,
            text=text,
            bg=bg,
            fg=fg,
            font=(FONT_FAMILY, 8),
            justify="left",
            anchor="w",
            wraplength=590,
        )

    @staticmethod
    def _make_grid(parent: tk.Widget, cols: int, bg_hex: str) -> tk.Frame:
        f = tk.Frame(parent, bg=bg_hex)
        f.pack(fill="x")
        for c in range(cols):
            f.columnconfigure(c, weight=1, uniform=f"u{cols}")
        return f

    # ---------- Full UI Build & Live Theme Switching ----------

    def _build_ui(self) -> None:
        if self._root_container is not None:
            self._root_container.destroy()

        t = self.theme
        self.configure(bg=t["bg"])
        root_box = tk.Frame(self, bg=t["bg"])
        root_box.pack(fill="both", expand=True)
        self._root_container = root_box

        # ===== 1. Atmospheric Ink-Wash Header Banner =====
        hdr_h = 74
        hdr_frame = tk.Frame(root_box, bg=t["header_top"], height=hdr_h)
        hdr_frame.pack(fill="x")
        hdr_frame.pack_propagate(False)

        self._hdr_canvas = tk.Canvas(hdr_frame, height=hdr_h, bg=t["header_top"], highlightthickness=0, bd=0)
        self._hdr_canvas.pack(fill="both", expand=True)
        self._hdr_canvas.bind("<Configure>", self._redraw_header_banner)

        # Overlay interactive controls cleanly on top-right of banner
        ctrl_bar = tk.Frame(hdr_frame, bg=t["header_mid"])
        ctrl_bar.place(relx=1.0, rely=0.5, anchor="e", x=-14)

        # Theme switcher pill
        th_wrap = tk.Frame(ctrl_bar, bg=t["header_mid"])
        th_wrap.pack(side="left", padx=(0, 10))
        tk.Label(th_wrap, text="画风", bg=t["header_mid"], fg=t["header_sub"], font=(FONT_FAMILY, 8)).pack(
            side="left", padx=(0, 4)
        )
        self._theme_var = tk.StringVar(value=self.theme_name)
        th_cb = self._make_combo(th_wrap, self._theme_var, list(THEMES.keys()), width=8)
        th_cb.pack(side="left")
        th_cb.bind("<<ComboboxSelected>>", self._on_theme_change)

        self.btn_start_once = RoundedButton(
            ctrl_bar, "▶ 一键日常", lambda: self._start_run(daemon=False), self.icons, t,
            style="seal", width=98, height=32, bg_hex=t["header_mid"],
        )
        self.btn_start_once.pack(side="left", padx=3)

        self.btn_start_daemon = RoundedButton(
            ctrl_bar, "⏰ 24h托管", lambda: self._start_run(daemon=True), self.icons, t,
            style="primary", width=92, height=32, bg_hex=t["header_mid"],
        )
        self.btn_start_daemon.pack(side="left", padx=3)

        self.btn_pause = RoundedButton(
            ctrl_bar, "⏸ 暂停", self._toggle_pause, self.icons, t,
            style="ghost", width=72, height=32, bg_hex=t["header_mid"],
        )
        self.btn_pause.set_state("disabled")
        self.btn_pause.pack(side="left", padx=3)

        self.btn_stop = RoundedButton(
            ctrl_bar, "■ 停止", self._stop_run, self.icons, t,
            style="ghost", width=72, height=32, bg_hex=t["header_mid"],
        )
        self.btn_stop.set_state("disabled")
        self.btn_stop.pack(side="left", padx=3)

        self.btn_save = RoundedButton(
            ctrl_bar, "💾 保存", self._save_ui_to_config, self.icons, t,
            style="success", width=72, height=32, bg_hex=t["header_mid"],
        )
        self.btn_save.pack(side="left", padx=(3, 0))

        # ===== 2. Original 3-Column Desktop Studio Workspace =====
        main = tk.Frame(root_box, bg=t["bg"])
        main.pack(fill="both", expand=True, padx=10, pady=9)

        # ----- Left: Vertical Grouped Navigation Rail -----
        nav_groups = [
            ("工作台", [
                ("dashboard", "🏠", "作战台"),
            ]),
            ("日常编排", [
                ("daily", "🌅", "常规日常"),
                ("shop_summon", "🛒", "商店召唤"),
                ("combat_hubs", "⚔", "悬赏竞技"),
                ("region", "🌐", "地区活动"),
            ]),
            ("记录与引擎", [
                ("history", "📜", "战果历史"),
                ("settings", "⚙", "引擎设置"),
            ]),
        ]
        if not bool(getattr(app_version, "HIDE_DEV_TABS", False)):
            nav_groups.append(
                ("调试", [
                    ("module_test", "🧪", "单模块测试"),
                ])
            )
        self.sidebar = SidebarNav(main, nav_groups, t, on_select=self._switch_tab, width=146)
        self.sidebar.pack(side="left", fill="y", padx=(0, 10))

        # ----- Center: Active Domain Workspace -----
        self.page_host = tk.Frame(main, bg=t["bg"])

        # ----- Right: Live Monitor Panel -----
        right_col = tk.Frame(main, bg=t["bg"], width=398)
        right_col.pack(side="right", fill="y")
        right_col.pack_propagate(False)
        self.page_host.pack(side="left", fill="both", expand=True, padx=(0, 10))

        self._pages = {}
        self._seasonal_frames = {}
        self._activity_bar = None
        self._build_page_dashboard()
        self._build_page_daily()
        self._build_page_shop_summon()
        self._build_page_combat_hubs()
        self._build_page_region()
        self._build_page_history()
        self._build_page_settings()
        if not bool(getattr(app_version, "HIDE_DEV_TABS", False)):
            self._build_page_module_test()

        if self._active_tab_key not in self._pages:
            self._active_tab_key = "dashboard"
        self.sidebar.select(self._active_tab_key)

        # ----- Right: Elevated Preview + Module Flow + Dark Ink Console -----
        self._build_right_panel(right_col)

    def _redraw_header_banner(self, event=None) -> None:
        w = event.width if event else 1280
        h = event.height if event else 74
        if w < 100 or h < 30:
            return
        photo = build_ink_header_banner(w, h, self.theme)
        self._header_photo = photo
        c = self._hdr_canvas
        c.delete("all")
        c.create_image(0, 0, anchor="nw", image=photo)
        c.create_text(
            66, 25, anchor="w",
            text="忍卷 · 忍者必须死3 每日清日常助手",
            fill=self.theme["header_title"],
            font=(FONT_FAMILY, 13, "bold"),
        )
        c.create_text(
            67, 50, anchor="w",
            text=f"{self.theme_name}  ·  拟人操作  ·  零侵入后台托管  ·  全分辨率与多渠道自动适配",
            fill=self.theme["header_sub"],
            font=(FONT_FAMILY, 8),
        )

    def _on_theme_change(self, _e=None) -> None:
        if self._route_busy():
            messagebox.showinfo("正在运行", "请先停止任务、录制或验证后切换主题。")
            self._theme_var.set(self.theme_name)
            return
        chosen = self._theme_var.get()
        if chosen not in THEMES or chosen == self.theme_name:
            return
        if not self._save_ui_to_config(silent=True):
            self._theme_var.set(self.theme_name)
            return
        self.theme_name = chosen
        self.theme = THEMES[chosen]
        self.icons = IconCache(self.theme)
        self.cfg.setdefault("ui", {})["theme"] = chosen
        save_config(self.cfg, CONFIG_PATH)
        self.vars.clear()
        self._task_status_labels.clear()
        self._task_status_dots.clear()
        self._quick_buttons.clear()
        self._quick_button_map.clear()
        self._seasonal_frames.clear()
        self._apply_ttk_theme()
        self._build_ui()

    def _select_seasonal_activity(self, ev_name: str) -> None:
        self._active_seasonal_ev = ev_name
        for name, frame in self._seasonal_frames.items():
            if name == ev_name:
                frame.pack(fill="x", expand=True)
            else:
                frame.pack_forget()

    def _dispatch_mousewheel(self, event) -> None:
        """Single global mousewheel router: scrolls ONLY the active ScrollablePage (or right-side module progress),
        never behind an open Combobox dropdown (popdown/Listbox), Text console, Treeview, or focused Spinbox."""
        w = getattr(event, "widget", None)
        if w is not None:
            try:
                w_str = str(w).lower()
                w_cls = w.winfo_class()
                if "popdown" in w_str or w_cls in ("Listbox", "Text", "Treeview"):
                    return
                # Allow smooth scrolling over the right-side Module Progress list too
                if self._status_canvas is not None and self._status_canvas.winfo_exists():
                    cur = w
                    while cur is not None:
                        if cur is self._status_canvas:
                            bbox = self._status_canvas.bbox("all")
                            if bbox and (bbox[3] - bbox[1]) > self._status_canvas.winfo_height():
                                self._status_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
                            return
                        cur = getattr(cur, "master", None)
            except Exception:
                pass
        page = self._pages.get(self._active_tab_key)
        if isinstance(page, ScrollablePage):
            page._on_mousewheel(event)

    def _switch_tab(self, key: str) -> None:
        if self._active_tab_key == "module_test" and key != "module_test":
            self._flush_module_test_entries()
        self._active_tab_key = key
        for k, frame in self._pages.items():
            if k == key:
                frame.pack(fill="both", expand=True)
            else:
                frame.pack_forget()
        if key == "history":
            self._refresh_history_view()
        if key == "settings":
            self._refresh_license_status_banner()
        if key == "module_test":
            self._test_options_rendered_for = ""
            self._refresh_module_test_list()

    def _new_scroll_page(self, key: str) -> tk.Frame:
        sp = ScrollablePage(self.page_host, self.theme["bg"])
        self._pages[key] = sp
        return sp.inner

    # ==================== VIEW 1: 作战台 (One-Stop Command Deck + Maintenance) ====================

    def _build_page_dashboard(self) -> None:
        page = self._new_scroll_page("dashboard")
        t = self.theme

        # 1. One-Stop Command Deck (12 unified single-entry launchers + live result banner)
        c1 = SectionCard(
            page,
            "一站式快捷作战台",
            self.icons,
            t,
            tooltip="按游戏大厅入口一站式收拢，无需修改全局勾选，点一下即可完整跑通该板块闭环（任务已满秒退，未满自动打满并给出完成汇报）。",
        )
        c1.pack(fill="x", pady=(0, 10))
        quick_tasks = [
            ("🎁 兑换码+领邮", "redeem_codes"),
            ("🛍 商店一站式", "shop_all"),
            ("🔑 召唤一站式", "summon_free"),
            ("📜 悬赏一站式", "bounty_daily"),
            ("🐉 专蹲SS+悬赏", "call_bounty_camp"),
            ("⚔ 竞技场一站式", "arena_daily"),
            ("🏯 家族一站式", "clan_daily"),
            ("⚡ 忍村试炼扫荡", "village_trial"),
            ("🌏 地区频道蹭车", "region_hangup"),
            ("🎉 周末活动", "weekend_event"),
            ("📮 邮件一键领", "mail_claim"),
            ("💰 私聊钱袋/红包", "red_dot_sweep"),
        ]
        qgrid = tk.Frame(c1.body, bg=t["surface"])
        qgrid.pack(fill="x")
        for col_i in range(4):
            qgrid.columnconfigure(col_i, weight=1)
        self._quick_buttons.clear()
        self._quick_button_map.clear()
        for i, (lbl, tid) in enumerate(quick_tasks):
            qb = RoundedButton(
                qgrid,
                lbl,
                lambda task_id=tid: self._start_single_task(task_id),
                self.icons,
                t,
                style="chip",
                width=142,
                height=34,
            )
            qb.grid(row=i // 4, column=i % 4, padx=4, pady=4, sticky="ew")
            self._quick_buttons.append(qb)
            self._quick_button_map[tid] = (qb, lbl)

        # Inline Live Result Banner directly below the 12 One-Stop buttons
        self.quick_banner_frame = tk.Frame(
            c1.body,
            bg=t["surface_alt"],
            highlightbackground=t["border"],
            highlightthickness=1,
            padx=10,
            pady=8,
        )
        self.quick_banner_frame.pack(fill="x", pady=(8, 0))
        self.quick_banner_bar = tk.Frame(self.quick_banner_frame, bg=t["accent"], width=4)
        self.quick_banner_bar.pack(side="left", fill="y", padx=(0, 8))
        qb_txt_col = tk.Frame(self.quick_banner_frame, bg=t["surface_alt"])
        qb_txt_col.pack(side="left", fill="x", expand=True)
        self.quick_banner_title = tk.Label(
            qb_txt_col,
            text=self._last_banner_state[1],
            bg=t["surface_alt"],
            fg=t["text"],
            font=(FONT_FAMILY, 9, "bold"),
            anchor="w",
        )
        self.quick_banner_title.pack(fill="x")
        self.quick_banner_detail = tk.Label(
            qb_txt_col,
            text=self._last_banner_state[2],
            bg=t["surface_alt"],
            fg=t["text_sub"],
            font=(FONT_FAMILY, 8),
            anchor="w",
            justify="left",
            wraplength=540,
        )
        self.quick_banner_detail.pack(fill="x", pady=(2, 0))
        self._apply_quick_banner(*self._last_banner_state)

        # 2. Maintenance & Diagnostics
        c2 = SectionCard(
            page,
            "工具箱与连接诊断",
            self.icons,
            t,
            tooltip="一键诊断模拟器 ADB 连接/分辨率/游戏渠道，或清理历史截图与本地已兑换码台账。",
        )
        c2.pack(fill="x", pady=(0, 10))
        trow = tk.Frame(c2.body, bg=t["surface"])
        trow.pack(fill="x")
        RoundedButton(trow, "🔌 检测模拟器连接", self._probe_emulator_connection, self.icons, t, style="primary", width=148, height=32).pack(
            side="left", padx=(0, 8)
        )
        RoundedButton(trow, "🧹 清理所有功能截图", self._clean_screenshots, self.icons, t, style="success", width=155, height=32).pack(
            side="left", padx=(0, 8)
        )
        RoundedButton(trow, "♻ 清空已兑换码台账", self._clear_redeem_ledger, self.icons, t, style="ghost", width=150, height=32).pack(
            side="left"
        )
        self._make_note(
            c2.body,
            "提示：日常细项请在左侧「常规日常 / 商店召唤 / 悬赏竞技 / 地区活动」按需勾选；点右上角「💾 保存」即生效，多账号多方案切换在左侧「⚙ 引擎设置」。",
        ).pack(fill="x", padx=2, pady=(8, 0))

    # ==================== VIEW 5: 地区活动 (Smart Auto-Cap Hangup + 6-Activity Switcher Center) ====================

    def _build_page_region(self) -> None:
        page = self._new_scroll_page("region")
        t = self.theme
        r = self.cfg.get("region", {})

        # 1. Core Region Hangup with Per-Category Auto-Cap Stop
        v_en = self._get_bool_var("region.enabled", r.get("enabled", True))
        c1 = SectionCard(
            page,
            "地区频道智能蹭车",
            self.icons,
            t,
            master_var=v_en,
            tooltip="自动切至地区频道（适配任意省市），自动关闭3V3筛选、保留活动玩法；各类目标独立监测游戏每日上限，哪类打满仅跳过哪类，全部打满自动收工。",
        )
        c1.pack(fill="x", pady=(0, 10))

        g = self._make_grid(c1.body, 2, t["surface"])
        self._add_circle(g, c1, "region.clan_boss", "家族BOSS", r.get("clan_boss", True), 0, 0)
        sb_wrap = tk.Frame(g, bg=t["surface"])
        sb_wrap.grid(row=0, column=1, sticky="w", padx=8, pady=4)
        sb_chk = CircleToggle(sb_wrap, "首领BOSS", self._get_bool_var("region.story_boss", r.get("story_boss", True)), self.icons, t)
        sb_chk.pack(side="left", padx=(0, 6))
        c1.register_toggle(sb_chk)
        self._make_spin(sb_wrap, self._get_int_var("region.story_boss_min_level", int(r.get("story_boss_min_level", 90))), 10, 150, 10, 4).pack(side="left")
        tk.Label(sb_wrap, text=" - ", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left")
        self._make_spin(sb_wrap, self._get_int_var("region.story_boss_max_level", int(r.get("story_boss_max_level", 130))), 10, 150, 10, 4).pack(side="left")
        tk.Label(sb_wrap, text="级", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(3, 0))

        self._add_circle(g, c1, "region.mentor_boss", "师徒BOSS", r.get("mentor_boss", True), 1, 0)
        self._add_circle(g, c1, "region.weekend_ghost_hunt", "讨伐鬼族 (周末活动)", r.get("weekend_ghost_hunt", True), 1, 1)
        self._add_circle(g, c1, "region.watch_clan_chat", "顺带巡检家族聊天里的家族BOSS", r.get("watch_clan_chat", True), 2, 0, columnspan=2)

        DashedDivider(c1.body, t, "防空等与防卡房保护（各目标已按游戏上限自动停止）")
        opt = tk.Frame(c1.body, bg=t["surface"])
        opt.pack(fill="x", pady=(0, 4))
        tk.Label(opt, text="无车兜底超时(分钟, 0=不限时):", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(4, 5))
        self._make_spin(opt, self._get_int_var("region.duration_minutes", int(r.get("duration_minutes", 10))), 0, 180, 5, 4).pack(side="left", padx=(0, 18))
        tk.Label(opt, text="房主挂机退房(秒):", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(0, 5))
        self._make_spin(opt, self._get_int_var("region.room_wait_timeout_sec", int(r.get("room_wait_timeout_sec", 45))), 25, 240, 5, 4).pack(side="left")
        self._make_note(
            c1.body,
            "※ 无需设定全局总场次：家族BOSS / 首领 / 师徒 / 各类周期活动各自独立监测游戏每日上限，哪项打满只跳过哪项、继续蹭其余未满目标，全部达上限即收工；上方超时仅在「连续无匹配车」时触发且每次打完自动重置。",
        ).pack(fill="x", padx=4, pady=(2, 0))

        # 2. Auto Shout（间隔/单一喊话内容/风险注文）
        v_sh = self._get_bool_var("region.auto_shout_enabled", r.get("auto_shout_enabled", False))
        c2 = SectionCard(
            page,
            "地区自动喊话",
            self.icons,
            t,
            master_var=v_sh,
            tooltip="地区挂机期间按设定间隔自动在地区频道发消息（支持中文，默认关闭）。",
        )
        c2.pack(fill="x", pady=(0, 10))
        srow = tk.Frame(c2.body, bg=t["surface"])
        srow.pack(fill="x", pady=(0, 4))
        tk.Label(srow, text="喊话间隔(秒):", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(0, 4))
        self._make_spin(srow, self._get_int_var("region.auto_shout_interval_sec", int(r.get("auto_shout_interval_sec", 120))), 30, 600, 15, 4).pack(side="left")
        # 单一喊话内容沿用已实现的 region.auto_shout_text，任务侧只发送这一条
        for lbl, key, val in [("喊话内容(≤50字):", "region.auto_shout_text", str(r.get("auto_shout_text", "")))]:
            crow = tk.Frame(c2.body, bg=t["surface"])
            crow.pack(fill="x", pady=2)
            tk.Label(crow, text=lbl, bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9), width=22, anchor="w").pack(side="left", padx=(4, 6))
            self._make_entry(crow, self._get_str_var(key, val), width=32).pack(side="left", fill="x", expand=True)
        self._make_note(c2.body, "※ 开启后将在地区频道挂机期间按设定间隔自动发送喊话。").pack(fill="x", padx=4, pady=(4, 0))
        self._make_note(c2.body, "※ 自动喊话存在禁言乃至封号风险，切勿使用主力账号，如非必要请保持关闭。", danger=True).pack(fill="x", padx=4)

        # 3. Original Interactive 6-Activity Switcher Center (replaces tall vertical wall of text!)
        s_cfgs = r.get("seasonal_configs", {})
        s_flags = r.get("seasonal_events", {})
        rank_choices = ["上忍及以上", "狂忍及以上", "超忍及以上", "影忍及以上", "极忍及以上"]
        five_diffs = ["简单", "普通", "困难", "噩梦", "炼狱"]
        six_events = ["镜界百器", "异鬼活动", "拟态特训", "天权演武", "幽狱永镇", "海音长鸣"]

        c_sea = SectionCard(
            page,
            "周期复刻活动中心",
            self.icons,
            t,
            tooltip="点击下方活动胶囊即可独立配置该期复刻活动，左右箭头可前进/后退查看更多活动，绿点表示已开启（仅在对应活动开放期间开启，未开放请保持关闭）。",
        )
        c_sea.pack(fill="x", pady=(0, 10))

        ev_vars: Dict[str, tk.BooleanVar] = {}
        pill_items: List[Tuple[str, tk.BooleanVar]] = []
        for ev_n in six_events:
            ev_d = s_cfgs.get(ev_n, {})
            bv = self._get_bool_var(f"region.seasonal_configs.{ev_n}.enabled", bool(ev_d.get("enabled", s_flags.get(ev_n, False))))
            ev_vars[ev_n] = bv
            pill_items.append((ev_n, bv))

        self._activity_bar = ActivityPillBar(c_sea.body, pill_items, t, on_select=self._select_seasonal_activity)
        self._activity_bar.pack(fill="x", pady=(0, 8))

        ev_host = tk.Frame(c_sea.body, bg=t["surface"], highlightbackground=t["border"], highlightthickness=1, padx=10, pady=9)
        ev_host.pack(fill="x")

        def _make_ev_pane(ev_name: str, subtitle: str) -> Tuple[tk.Frame, List[CircleToggle]]:
            pane = tk.Frame(ev_host, bg=t["surface"])
            self._seasonal_frames[ev_name] = pane
            toggles: List[CircleToggle] = []
            en_var = ev_vars[ev_name]

            sub_hdr = tk.Frame(pane, bg=t["surface"])
            sub_hdr.pack(fill="x", pady=(0, 7))
            tk.Label(sub_hdr, text=ev_name, bg=t["surface"], fg=t["text"], font=(FONT_FAMILY, 10, "bold")).pack(side="left")
            tk.Label(sub_hdr, text=f"  {subtitle}", bg=t["surface"], fg=t["text_muted"], font=(FONT_FAMILY, 8)).pack(side="left")

            sw_box = tk.Frame(sub_hdr, bg=t["surface"])
            sw_box.pack(side="right")
            tk.Label(sw_box, text="启用", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 8)).pack(side="left", padx=(0, 5))

            def _sync_ev_dim(*_a):
                active = bool(en_var.get())
                for tg in toggles:
                    tg.set_dimmed(not active)

            PillToggle(sw_box, en_var, self.icons, t["surface"], command=_sync_ev_dim).pack(side="left")
            en_var.trace_add("write", _sync_ev_dim)
            tk.Frame(pane, bg=t["border"], height=1).pack(fill="x", pady=(0, 7))
            return pane, toggles

        def _reg(toggles: List[CircleToggle], en_var: tk.BooleanVar, tg: CircleToggle) -> CircleToggle:
            toggles.append(tg)
            tg.set_dimmed(not bool(en_var.get()))
            return tg

        def _add_tip(parent: tk.Widget, text: str, kind: str = "blue") -> None:
            fg_map = {"red": t["danger"], "blue": t["accent"], "green": t["success"], "sub": t["text_sub"]}
            tk.Label(
                parent,
                text=text,
                bg=t["surface"],
                fg=fg_map.get(kind, t["accent"]),
                font=(FONT_FAMILY, 8),
                justify="left",
                anchor="w",
                wraplength=565,
            ).pack(anchor="w", padx=2, pady=(2, 0))

        def _add_single_radio_row(
            parent: tk.Widget, toggles: List[CircleToggle], en_var: tk.BooleanVar, label_prefix: str, key: str, options: List[str], current: str
        ) -> None:
            row = tk.Frame(parent, bg=t["surface"])
            row.pack(fill="x", pady=(0, 5))
            if label_prefix:
                tk.Label(row, text=label_prefix, bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(2, 6))
            str_var = self._get_str_var(key, current if current in options else options[0])
            bvars: Dict[str, tk.BooleanVar] = {}

            def _make_select(opt_name: str):
                def _on_toggle(*_args):
                    if bvars[opt_name].get():
                        str_var.set(opt_name)
                        for other, ov in bvars.items():
                            if other != opt_name and ov.get():
                                ov.set(False)
                    elif str_var.get() == opt_name:
                        bvars[opt_name].set(True)
                return _on_toggle

            for opt_name in options:
                bv = tk.BooleanVar(value=(str_var.get() == opt_name))
                bvars[opt_name] = bv
                bv.trace_add("write", _make_select(opt_name))
                ct = _reg(toggles, en_var, CircleToggle(row, opt_name, bv, self.icons, t))
                ct.pack(side="left", padx=(0, 12))

        def _add_multi_diff_row(parent: tk.Widget, toggles: List[CircleToggle], en_var: tk.BooleanVar, ev_name: str, selected: List[str]) -> None:
            row = tk.Frame(parent, bg=t["surface"])
            row.pack(fill="x", pady=(0, 5))
            sel_set = set(selected or [])
            for d_lbl in five_diffs:
                ct = _reg(
                    toggles,
                    en_var,
                    CircleToggle(
                        row,
                        d_lbl,
                        self._get_bool_var(f"region.seasonal_configs.{ev_name}.diff_{d_lbl}", d_lbl in sel_set),
                        self.icons,
                        t,
                    ),
                )
                ct.pack(side="left", padx=(2, 10))

        # ----- 3.1 镜界百器 -----
        jj = s_cfgs.get("镜界百器", {})
        p_jj, t_jj = _make_ev_pane("镜界百器", "多人失败不扣能量 · 地区频道蹲车")
        _add_multi_diff_row(p_jj, t_jj, ev_vars["镜界百器"], "镜界百器", jj.get("difficulties", ["炼狱"]))
        jj_r1 = tk.Frame(p_jj, bg=t["surface"])
        jj_r1.pack(fill="x", pady=(0, 5))
        _reg(t_jj, ev_vars["镜界百器"], CircleToggle(jj_r1, "不打枯竭", self._get_bool_var("region.seasonal_configs.镜界百器.skip_exhausted", bool(jj.get("skip_exhausted", True))), self.icons, t)).pack(side="left", padx=(2, 10))
        self._make_combo(
            jj_r1,
            self._get_str_var("region.seasonal_configs.镜界百器.fallback_policy", str(jj.get("fallback_policy", "无难度可打时添加难度[简单普通困难]"))),
            ["无难度可打时留着手动打（能量溢出）", "无难度可打时添加难度[简单普通困难]"],
            width=28,
        ).pack(side="left")

        jj_r2 = tk.Frame(p_jj, bg=t["surface"])
        jj_r2.pack(fill="x", pady=(0, 5))
        _reg(t_jj, ev_vars["镜界百器"], CircleToggle(jj_r2, "接受邀请", self._get_bool_var("region.seasonal_configs.镜界百器.accept_invite", bool(jj.get("accept_invite", True))), self.icons, t)).pack(side="left", padx=(2, 16))
        tk.Label(jj_r2, text="忍阶限制(炼狱):", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(0, 5))
        self._make_combo(jj_r2, self._get_str_var("region.seasonal_configs.镜界百器.rank_limit", str(jj.get("rank_limit", "影忍及以上"))), rank_choices, width=12).pack(side="left")

        jj_r3 = tk.Frame(p_jj, bg=t["surface"])
        jj_r3.pack(fill="x", pady=(0, 4))
        _reg(t_jj, ev_vars["镜界百器"], CircleToggle(jj_r3, "明镜单人模式", self._get_bool_var("region.seasonal_configs.镜界百器.solo_mode_enabled", bool(jj.get("solo_mode_enabled", False))), self.icons, t)).pack(side="left", padx=(2, 8))
        self._make_combo(
            jj_r3,
            self._get_str_var("region.seasonal_configs.镜界百器.solo_mode_policy", str(jj.get("solo_mode_policy", "完成1局每日任务"))),
            ["完成1局每日任务", "打5局", "打10局", "打30局", "打50局"],
            width=15,
        ).pack(side="left", padx=(0, 6))
        tk.Label(jj_r3, text="(强制重置至简单第1关)", bg=t["surface"], fg=t["text_muted"], font=(FONT_FAMILY, 8)).pack(side="left")
        _add_tip(p_jj, "• 镜界多人失败【不扣能量】，请勿屏蔽地区筛选里的活动玩法；中高配+接力+忍阶限制再选炼狱，中低配选简单/普通/困难。", "blue")
        _add_tip(p_jj, "• 忍阶限制仅对炼狱生效（既限别人也限自己）；明镜单人成就做完请关掉多局模式。", "green")

        # ----- 3.2 异鬼活动 -----
        yg = s_cfgs.get("异鬼活动", {})
        p_yg, t_yg = _make_ev_pane("异鬼活动", "自定义等级区间 · 地区用卡与自清异鬼")
        yg_r1 = tk.Frame(p_yg, bg=t["surface"])
        yg_r1.pack(fill="x", pady=(0, 5))
        tk.Label(yg_r1, text="BOSS等级:", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(2, 6))
        self._make_spin(yg_r1, self._get_int_var("region.seasonal_configs.异鬼活动.min_level", int(yg.get("min_level", 20))), 20, 165, 5, 4).pack(side="left")
        tk.Label(yg_r1, text=" - ", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left")
        self._make_spin(yg_r1, self._get_int_var("region.seasonal_configs.异鬼活动.max_level", int(yg.get("max_level", 135))), 20, 165, 5, 4).pack(side="left")

        yg_r2 = tk.Frame(p_yg, bg=t["surface"])
        yg_r2.pack(fill="x", pady=(0, 5))
        _reg(t_yg, ev_vars["异鬼活动"], CircleToggle(yg_r2, "地区使用卡牌", self._get_bool_var("region.seasonal_configs.异鬼活动.use_cards_enabled", bool(yg.get("use_cards_enabled", False))), self.icons, t, badge="未实现")).pack(side="left", padx=(2, 8))
        self._make_combo(yg_r2, self._get_str_var("region.seasonal_configs.异鬼活动.card_count", str(yg.get("card_count", "5张"))), ["1张", "2张", "3张", "4张", "5张"], width=6).pack(side="left", padx=(0, 8))
        self._make_combo(
            yg_r2,
            self._get_str_var("region.seasonal_configs.异鬼活动.card_swipe", str(yg.get("card_swipe", "卡牌列表往右滑动1次"))),
            [f"卡牌列表往右滑动{i}次" for i in range(1, 7)],
            width=19,
        ).pack(side="left")

        yg_r3 = tk.Frame(p_yg, bg=t["surface"])
        yg_r3.pack(fill="x", pady=(0, 5))
        _reg(t_yg, ev_vars["异鬼活动"], CircleToggle(yg_r3, "特殊BOSS", self._get_bool_var("region.seasonal_configs.异鬼活动.special_boss", bool(yg.get("special_boss", True))), self.icons, t)).pack(side="left", padx=(2, 22))
        _reg(t_yg, ev_vars["异鬼活动"], CircleToggle(yg_r3, "奖励截图", self._get_bool_var("region.seasonal_configs.异鬼活动.reward_screenshot", bool(yg.get("reward_screenshot", False))), self.icons, t)).pack(side="left")

        yg_r4 = tk.Frame(p_yg, bg=t["surface"])
        yg_r4.pack(fill="x", pady=(0, 4))
        _reg(t_yg, ev_vars["异鬼活动"], CircleToggle(yg_r4, "清理异鬼", self._get_bool_var("region.seasonal_configs.异鬼活动.clear_own_yigui", bool(yg.get("clear_own_yigui", False))), self.icons, t, badge="未实现")).pack(side="left", padx=(2, 8))
        self._make_combo(yg_r4, self._get_str_var("region.seasonal_configs.异鬼活动.clear_difficulty", str(yg.get("clear_difficulty", "普通"))), ["普通", "特殊"], width=6).pack(side="left", padx=(0, 6))
        self._make_combo(yg_r4, self._get_str_var("region.seasonal_configs.异鬼活动.clear_rank_limit", str(yg.get("clear_rank_limit", "最高忍阶限制"))), ["上忍忍阶限制", "最高忍阶限制"], width=10).pack(side="left", padx=(0, 6))
        self._make_combo(yg_r4, self._get_str_var("region.seasonal_configs.异鬼活动.clear_card_policy", str(yg.get("clear_card_policy", "不用卡牌"))), ["不用卡牌", "使用卡牌"], width=9).pack(side="left")
        _add_tip(p_yg, "① 活动前期BOSS等级低请调低范围；中后期不冲榜建议锁125~135拿最高档奖励，刷5次卡牌可调90~115。", "blue")

        # ----- 3.3 拟态特训 -----
        nt = s_cfgs.get("拟态特训", {})
        p_nt, t_nt = _make_ev_pane("拟态特训", "挑战失败不扣能量 · 难度单选 · 家族高价找商人")
        _add_single_radio_row(p_nt, t_nt, ev_vars["拟态特训"], "难度:", "region.seasonal_configs.拟态特训.difficulty", ["入门", "标准", "精英"], str(nt.get("difficulty", "精英")))
        _reg(
            t_nt,
            ev_vars["拟态特训"],
            CircleToggle(
                p_nt,
                "做每日任务并领奖（分享小屋云游商人 + 出售1个β核心 + 领每日目标奖励）",
                self._get_bool_var("region.seasonal_configs.拟态特训.do_daily_tasks", bool(nt.get("do_daily_tasks", False))),
                self.icons,
                t,
            ),
        ).pack(anchor="w", padx=2, pady=(0, 4))
        nt_sell_row = tk.Frame(p_nt, bg=t["surface"])
        nt_sell_row.pack(fill="x", pady=(0, 4))
        _reg(
            t_nt,
            ev_vars["拟态特训"],
            CircleToggle(
                nt_sell_row,
                "找最高价出售β核心（优先家族好友+5%加成，自己高价则直接自售）",
                self._get_bool_var("region.seasonal_configs.拟态特训.auto_sell_highest", bool(nt.get("auto_sell_highest", False))),
                self.icons,
                t,
            ),
        ).pack(side="left", padx=(2, 12))
        tk.Label(nt_sell_row, text="最低出售价:", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(0, 4))
        self._make_spin(
            nt_sell_row,
            self._get_int_var("region.seasonal_configs.拟态特训.min_sell_price", int(nt.get("min_sell_price", 400))),
            300,
            525,
            inc=10,
            width=5,
        ).pack(side="left")
        tk.Label(nt_sell_row, text="β币", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(3, 0))
        _add_tip(p_nt, "① 优先加入公开队伍，找不到队伍时建房。特训点用完后，24h 托管会在恢复倒计时结束后巡检。不会购买能量或重抽环境。", "blue")
        _add_tip(p_nt, "② 高价出售会比较自家和家族好友的实际回收价，跳过非好友及满额摊位。达到底价才全部出售，低于底价时保留核心，托管时再查。", "blue")
        _add_tip(p_nt, "• 只勾每日任务时在自家出售一个。两项同勾时底价优先，低于底价不会为了每日任务单卖。", "red")

        # ----- 3.4 天权演武 -----
        tq = s_cfgs.get("天权演武", {})
        p_tq, t_tq = _make_ev_pane("天权演武", "需先手动选阵营过引导 · 免费领补给")
        _add_multi_diff_row(p_tq, t_tq, ev_vars["天权演武"], "天权演武", tq.get("difficulties", ["炼狱"]))
        tq_r1 = tk.Frame(p_tq, bg=t["surface"])
        tq_r1.pack(fill="x", pady=(0, 5))
        _reg(t_tq, ev_vars["天权演武"], CircleToggle(tq_r1, "不打枯竭", self._get_bool_var("region.seasonal_configs.天权演武.skip_exhausted", bool(tq.get("skip_exhausted", True))), self.icons, t)).pack(side="left", padx=(2, 16))
        tk.Label(tq_r1, text="忍阶限制(炼狱):", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(0, 5))
        self._make_combo(tq_r1, self._get_str_var("region.seasonal_configs.天权演武.rank_limit", str(tq.get("rank_limit", "上忍及以上"))), rank_choices, width=12).pack(side="left")

        tq_r2 = tk.Frame(p_tq, bg=t["surface"])
        tq_r2.pack(fill="x", pady=(0, 4))
        _reg(t_tq, ev_vars["天权演武"], CircleToggle(tq_r2, "免费领取补给", self._get_bool_var("region.seasonal_configs.天权演武.claim_free_supply", bool(tq.get("claim_free_supply", True))), self.icons, t, badge="未实现")).pack(side="left", padx=(2, 18))
        _reg(t_tq, ev_vars["天权演武"], CircleToggle(tq_r2, "同意邀请（一般建议关闭）", self._get_bool_var("region.seasonal_configs.天权演武.accept_invite", bool(tq.get("accept_invite", False))), self.icons, t)).pack(side="left")
        _add_tip(p_tq, "• 需先手动进天权演武选阵营过完引导才会在地区出标签；挑战成功才有额外击杀奖励，建议勾选「不打枯竭」。", "red")

        # ----- 3.5 幽狱永镇 -----
        yy = s_cfgs.get("幽狱永镇", {})
        p_yy, t_yy = _make_ev_pane("幽狱永镇", "挑战失败不扣能量 · 卡组与忍阶筛选")
        _add_single_radio_row(p_yy, t_yy, ev_vars["幽狱永镇"], "难度:", "region.seasonal_configs.幽狱永镇.difficulty", ["简单", "标准", "困难"], str(yy.get("difficulty", "困难")))
        yy_r1 = tk.Frame(p_yy, bg=t["surface"])
        yy_r1.pack(fill="x", pady=(0, 4))
        _reg(t_yy, ev_vars["幽狱永镇"], CircleToggle(yy_r1, "接受邀请", self._get_bool_var("region.seasonal_configs.幽狱永镇.accept_invite", bool(yy.get("accept_invite", False))), self.icons, t)).pack(side="left", padx=(2, 14))
        tk.Label(yy_r1, text="卡组:", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(0, 4))
        self._make_combo(yy_r1, self._get_str_var("region.seasonal_configs.幽狱永镇.deck", str(yy.get("deck", "鬼"))), ["攻", "鬼"], width=6).pack(side="left", padx=(0, 12))
        tk.Label(yy_r1, text="忍阶限制:", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(0, 4))
        self._make_combo(yy_r1, self._get_str_var("region.seasonal_configs.幽狱永镇.rank_limit", str(yy.get("rank_limit", "上忍及以上"))), rank_choices, width=12).pack(side="left")
        _add_tip(p_yy, "① 失败【不会】扣能量；中高配选困难；带保命卷轴可选攻、没带推荐选鬼；忍阶别设超过自身。", "blue")

        # ----- 3.6 海音长鸣 (落铃谷 + 幻音塔) -----
        hy = s_cfgs.get("海音长鸣", {})
        p_hy, t_hy = _make_ev_pane("海音长鸣", "落铃谷多人 + 幻音塔单人爬塔（接力位在「引擎设置」）")
        _add_multi_diff_row(p_hy, t_hy, ev_vars["海音长鸣"], "海音长鸣", hy.get("difficulties", ["简单", "普通"]))
        hy_r1 = tk.Frame(p_hy, bg=t["surface"])
        hy_r1.pack(fill="x", pady=(0, 5))
        _reg(t_hy, ev_vars["海音长鸣"], CircleToggle(hy_r1, "不打枯竭", self._get_bool_var("region.seasonal_configs.海音长鸣.skip_exhausted", bool(hy.get("skip_exhausted", True))), self.icons, t)).pack(side="left", padx=(2, 10))
        self._make_combo(
            hy_r1,
            self._get_str_var("region.seasonal_configs.海音长鸣.fallback_policy", str(hy.get("fallback_policy", "无难度可打时自动添加难度[简单普通]"))),
            ["无难度可打时留着手动打（能量溢出）", "无难度可打时自动添加难度[简单普通]"],
            width=28,
        ).pack(side="left")

        hy_r2 = tk.Frame(p_hy, bg=t["surface"])
        hy_r2.pack(fill="x", pady=(0, 5))
        _reg(t_hy, ev_vars["海音长鸣"], CircleToggle(hy_r2, "救援模式", self._get_bool_var("region.seasonal_configs.海音长鸣.rescue_mode", bool(hy.get("rescue_mode", False))), self.icons, t)).pack(side="left", padx=(2, 14))
        _reg(t_hy, ev_vars["海音长鸣"], CircleToggle(hy_r2, "接受邀请", self._get_bool_var("region.seasonal_configs.海音长鸣.accept_invite", bool(hy.get("accept_invite", False))), self.icons, t)).pack(side="left", padx=(0, 14))
        tk.Label(hy_r2, text="忍阶(炼狱):", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(0, 4))
        self._make_combo(hy_r2, self._get_str_var("region.seasonal_configs.海音长鸣.rank_limit", str(hy.get("rank_limit", "影忍及以上"))), rank_choices, width=11).pack(side="left")

        hy_r3 = tk.Frame(p_hy, bg=t["surface"])
        hy_r3.pack(fill="x", pady=(0, 5))
        _reg(t_hy, ev_vars["海音长鸣"], CircleToggle(hy_r3, "奖励截图", self._get_bool_var("region.seasonal_configs.海音长鸣.reward_screenshot", bool(hy.get("reward_screenshot", False))), self.icons, t)).pack(side="left", padx=(2, 16))
        tk.Label(hy_r3, text="扔卡牌时机:", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(0, 5))
        self._make_combo(
            hy_r3,
            self._get_str_var("region.seasonal_configs.海音长鸣.card_throw_timing", str(hy.get("card_throw_timing", "开局就扔"))),
            ["开局就扔", "忍术开完后再扔"],
            width=15,
        ).pack(side="left")

        DashedDivider(p_hy, t, "幻音塔单人玩法")
        _reg(
            t_hy,
            ev_vars["海音长鸣"],
            CircleToggle(p_hy, "幻音塔爬塔（逐层打BOSS直到失败或音符耗尽）", self._get_bool_var("region.seasonal_configs.海音长鸣.tower_climb", bool(hy.get("tower_climb", False))), self.icons, t),
        ).pack(anchor="w", padx=2, pady=(0, 4))
        hy_r4 = tk.Frame(p_hy, bg=t["surface"])
        hy_r4.pack(fill="x", pady=(0, 4))
        _reg(t_hy, ev_vars["海音长鸣"], CircleToggle(hy_r4, "幻音塔每日任务", self._get_bool_var("region.seasonal_configs.海音长鸣.tower_daily", bool(hy.get("tower_daily", False))), self.icons, t)).pack(side="left", padx=(2, 8))
        self._make_combo(hy_r4, self._get_str_var("region.seasonal_configs.海音长鸣.tower_target_floor", str(hy.get("tower_target_floor", "打第19层"))), [f"打第{n}层" for n in range(1, 33)], width=9).pack(side="left", padx=(0, 6))
        self._make_combo(hy_r4, self._get_str_var("region.seasonal_configs.海音长鸣.tower_drop_on_fail", str(hy.get("tower_drop_on_fail", "每次失败降2层"))), [f"每次失败降{n}层" for n in range(1, 6)], width=13).pack(side="left")
        _add_tip(p_hy, "• 落铃谷多人失败【扣能量】只有基础奖励，噩梦通常不建议选；幻音塔爬塔前建议换高级卡并选「忍术开完后再扔」。", "red")

        # Activate selected seasonal activity pill
        if self._active_seasonal_ev not in self._seasonal_frames:
            self._active_seasonal_ev = six_events[0]
        self._activity_bar.select(self._active_seasonal_ev)

        # 4. 深渊军团 / 藏宝图 / 逆袭悬赏
        c_ext = SectionCard(
            page,
            "其他轮换活动招募 (深渊军团 / 藏宝图 / 逆袭悬赏)",
            self.icons,
            t,
            status_badge="部分实现",
            tooltip="勾选总开关后可在地区频道自动识别对应招募卡并进房参战；下方专属细项暂未实现，勾选仅保存配置。",
        )
        c_ext.pack(fill="x", pady=(0, 10))
        sea_par = self.cfg.get("parrot", {}).get("seasonal_detail", {}) if isinstance(self.cfg.get("parrot"), dict) else {}

        def _sea(ev_name):
            v = sea_par.get(ev_name, {})
            return v if isinstance(v, dict) else {}

        def _sea_master(ev_name):
            row = tk.Frame(c_ext.body, bg=t["surface"])
            row.pack(fill="x", pady=(6, 3))
            c_ext.register_toggle(
                CircleToggle(row, ev_name, self._get_bool_var(f"region.seasonal_events.{ev_name}", bool(s_flags.get(ev_name, False))), self.icons, t, badge="基础识别")
            ).pack(side="left", padx=(4, 6))
            tk.Label(row, text="地区频道基础进房已实现，下方专属细项暂未实现", bg=t["surface"], fg=t["text_muted"], font=(FONT_FAMILY, 8)).pack(side="left")
            return row

        def _sea_box(ev_name: str) -> tk.Frame:
            box = tk.Frame(
                c_ext.body,
                bg=t["unimpl_bg"],
                highlightbackground=t["unimpl_border"],
                highlightthickness=1,
                padx=8,
                pady=6,
            )
            box.pack(fill="x", padx=4, pady=(2, 4))
            hdr = tk.Frame(box, bg=t["unimpl_bg"])
            hdr.pack(fill="x", pady=(0, 4))
            tk.Label(hdr, text=f"{ev_name} · 专属细项", bg=t["unimpl_bg"], fg=t["text_sub"], font=(FONT_FAMILY, 8, "bold")).pack(side="left")
            tk.Label(hdr, text=" 未实现 ", bg=t["unimpl_badge_bg"], fg=t["unimpl_badge_fg"], font=(FONT_FAMILY, 7, "bold"), padx=3).pack(side="left", padx=(6, 4))
            tk.Label(hdr, text="仅保存配置 · 暂不执行", bg=t["unimpl_bg"], fg=t["unimpl_bar"], font=(FONT_FAMILY, 8)).pack(side="left")
            return box

        def _sea_checks(parent_box, ev_name, items, cols=3):
            g = self._make_grid(parent_box, cols, parent_box.cget("bg"))
            d = _sea(ev_name)
            for i, (field, label) in enumerate(items):
                self._add_circle(g, c_ext, f"parrot.seasonal_detail.{ev_name}.{field}", label, bool(d.get(field, False)), i // cols, i % cols)
            return g

        def _sea_combo(parent_box, ev_name, label, field, default, values, width=26):
            bg_c = parent_box.cget("bg")
            row = tk.Frame(parent_box, bg=bg_c)
            row.pack(fill="x", padx=4, pady=3)
            tk.Label(row, text=label, bg=bg_c, fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left")
            self._make_combo(row, self._get_str_var(f"parrot.seasonal_detail.{ev_name}.{field}", str(_sea(ev_name).get(field, default))), values, width=width).pack(side="left", padx=(6, 0))
            return row

        def _sea_spin(parent_box, ev_name, label, field, default, lo, hi):
            bg_c = parent_box.cget("bg")
            row = tk.Frame(parent_box, bg=bg_c)
            row.pack(fill="x", padx=4, pady=3)
            tk.Label(row, text=label, bg=bg_c, fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left")
            self._make_spin(row, self._get_int_var(f"parrot.seasonal_detail.{ev_name}.{field}", int(_sea(ev_name).get(field, default))), lo, hi, width=7).pack(side="left", padx=(6, 0))
            return row

        # 4.1 深渊军团
        _sea_master("深渊军团")
        b_sy = _sea_box("深渊军团")
        _sea_spin(b_sy, "深渊军团", "执行间隔(分钟):", "interval_minutes", 30, 1, 600)
        _sea_checks(b_sy, "深渊军团", [("use_cards", "使用卡牌")], cols=2)
        _sea_combo(b_sy, "深渊军团", "使用卡牌张数:", "card_count", "3张", [f"{i}张" for i in range(1, 7)], width=10)
        _sea_combo(b_sy, "深渊军团", "卡牌滑动:", "card_swipe", "卡牌列表往右滑动4次",
                   [f"卡牌列表往右滑动{i}次" for i in range(0, 7)], width=22)
        self._make_note(b_sy, "注：对伤害排名有要求的不建议使用自动挂机，以免 BOSS 未击杀减少奖励。", unimpl=True).pack(fill="x", padx=4, pady=(2, 2))

        # 4.2 藏宝图
        DashedDivider(c_ext.body, t)
        _sea_master("藏宝图")
        b_cb = _sea_box("藏宝图")
        _sea_combo(b_cb, "藏宝图", "挂机方式:", "hangup_mode", "2.在其他日常做完后去寻宝界面抢藏宝图",
                   ["1.在地区挂机同时抢首领和藏宝图", "2.在其他日常做完后去寻宝界面抢藏宝图", "3.独立24小时在寻宝界面"], width=38)
        _sea_checks(b_cb, "藏宝图", [("chase_chuansong", "追传颂"), ("chase_shenpin", "追神品碎片")], cols=2)
        _sea_combo(b_cb, "藏宝图", "追神品碎片品质:", "chase_shenpin_grade", "打绝品及以上追碎片",
                   ["打凡品及以上追碎片", "打珍品及以上追碎片", "打绝品及以上追碎片", "打神品及以上追碎片"], width=24)
        _sea_spin(b_cb, "藏宝图", "点击间隔(毫秒):", "click_interval_ms", 100, 0, 5000)
        _sea_checks(b_cb, "藏宝图", [
            ("infinite_invited", "无限打被邀请的凡品珍品"),
            ("claim_event_reward", "领取事件奖励"),
            ("claim_treasure_coin", "领取寻宝币"),
            ("ninbi_buy", "忍币购买商品"),
            ("clear_enabled", "清理藏宝图"),
            ("shenpin_screenshot", "神品截图"),
            ("merge_fragments", "合成藏宝图碎片(慎用)"),
            ("wheel_dice", "轮盘扔骰子(慎用)"),
        ], cols=2)
        _sea_combo(b_cb, "藏宝图", "商店勾玉刷新次数:", "shop_jade_refresh", "0次",
                   ["0次", "1次（慎用）", "2次（慎用）", "3次（慎用）", "4次（慎用）"], width=14)
        _sea_combo(b_cb, "藏宝图", "清理藏宝图品质:", "clear_quality", "珍",
                   ["凡", "凡+珍", "凡+珍+绝", "凡+珍+绝+神"], width=12)
        _sea_combo(b_cb, "藏宝图", "清理藏宝图方式:", "clear_mode", "清完指定品质",
                   ["清完指定品质", "清队长事件1次"], width=16)
        tk.Label(b_cb, text="品质 × 属性筛选", bg=t["unimpl_bg"], fg=t["text_sub"], font=(FONT_FAMILY, 9, "bold")).pack(anchor="w", padx=4, pady=(6, 2))
        _sea_checks(b_cb, "藏宝图", [
            (f"matrix_{q}_{r}", f"{q}·{r}")
            for q in ("凡品", "珍品", "绝品", "神品") for r in ("云之国", "雷王山", "海之国", "神炎国")
        ], cols=4)
        self._make_note(b_cb, "注：同时勾选清理藏宝图、神品截图与合成碎片可能一次打完所有图；轮盘扔骰子为独立模式。", unimpl=True).pack(fill="x", padx=4, pady=(2, 2))

        # 4.3 逆袭悬赏
        DashedDivider(c_ext.body, t)
        _sea_master("逆袭悬赏")
        b_nx = _sea_box("逆袭悬赏")
        _sea_checks(b_nx, "逆袭悬赏", [
            ("grade_a", "逆A"),
            ("grade_s", "逆S"),
            ("chase", "追逆袭"),
            ("screenshot_s_plus", "逆袭S级以上奖励截图"),
            ("clear_enabled", "清理逆袭悬赏"),
        ])
        _sea_spin(b_nx, "逆袭悬赏", "点击间隔(毫秒):", "click_interval_ms", 20, 0, 5000)
        _sea_combo(b_nx, "逆袭悬赏", "清理逆袭目标:", "clear_target", "逆袭A",
                   ["逆袭A", "逆袭S", "逆袭A+逆袭S"], width=14)
        self._make_note(b_nx, "注：清理不支持金密令；逆袭大厅运行期间请勿手动操作。", unimpl=True).pack(fill="x", padx=4, pady=(2, 2))

    # ==================== VIEW 2: 常规日常 (Welfare/Social + Pass/Rank/Redeem + Cabin/Patrol/Trial) ====================

    def _build_page_daily(self) -> None:
        page = self._new_scroll_page("daily")
        t = self.theme
        d = self.cfg["daily"]
        asm = self.cfg["assembly"]

        # ----- Card 1: 基础福利与社交 (纯常驻日常) -----
        welfare_keys = [
            "daily.mail_claim",
            "daily.daily_signin",
            "daily.friend_rice_ball",
            "daily.friend_list_extra_send",
            "daily.red_dot_sweep",
        ]
        v_welfare = tk.BooleanVar(
            value=any(
                [
                    d["mail_claim"],
                    d["daily_signin"],
                    d["friend_rice_ball"],
                    d["friend_list_extra_send"],
                    d.get("red_dot_sweep", True),
                ]
            )
        )

        def _toggle_welfare(val: bool) -> None:
            for k in welfare_keys:
                if k in self.vars:
                    self.vars[k].set(val)

        c1 = SectionCard(
            page,
            "基础福利与社交",
            self.icons,
            t,
            master_var=v_welfare,
            on_master_toggle=_toggle_welfare,
            tooltip="常驻日常：自动清理邮箱领奖、活动每日签到、好友饭团回赠补送以及私聊钱袋/家族红包。",
        )
        c1.pack(fill="x", pady=(0, 10))
        g1 = self._make_grid(c1.body, 3, t["surface"])
        self._add_circle(g1, c1, "daily.mail_claim", "邮件一键读取", d["mail_claim"], 0, 0)
        self._add_circle(g1, c1, "daily.daily_signin", "活动每日签到", d["daily_signin"], 0, 1)
        self._add_circle(g1, c1, "daily.friend_rice_ball", "好友饭团回赠领取", d["friend_rice_ball"], 0, 2)
        self._add_circle(g1, c1, "daily.friend_list_extra_send", "好友列表补送饭团", d["friend_list_extra_send"], 1, 0)
        self._add_circle(g1, c1, "daily.red_dot_sweep", "私聊钱袋与家族红包", d.get("red_dot_sweep", True), 1, 1, columnspan=2)

        # ----- Card 2: 战令 · 忍阶与兑换码 -----
        prog_keys = [
            "daily.battlepass_claim",
            "daily.rank_prestige_claim",
            "daily.rank_auto_do_daily_quests",
            "daily.redeem_auto_fetch",
        ]
        v_prog = tk.BooleanVar(
            value=any(
                [
                    d["battlepass_claim"],
                    d["rank_prestige_claim"],
                    d.get("rank_auto_do_daily_quests", True),
                    d.get("redeem_auto_fetch", True),
                ]
            )
        )

        def _toggle_prog(val: bool) -> None:
            for k in prog_keys:
                if k in self.vars:
                    self.vars[k].set(val)

        c2 = SectionCard(
            page,
            "战令 · 忍阶与兑换码",
            self.icons,
            t,
            master_var=v_prog,
            on_master_toggle=_toggle_prog,
            tooltip="单次进入战令一站式领完每日/月度试炼与奖励；自动领忍阶声望/宝箱并按需完成忍阶每日任务；自动从 BWIKI 获取最新有效兑换码并去邮箱领取。",
        )
        c2.pack(fill="x", pady=(0, 10))

        bp_row = tk.Frame(c2.body, bg=t["surface"])
        bp_row.pack(fill="x", pady=(0, 5))
        c2.register_toggle(
            CircleToggle(bp_row, "战令一站式 (每日/月度/奖励)", self._get_bool_var("daily.battlepass_claim", d["battlepass_claim"]), self.icons, t)
        ).pack(side="left", padx=(6, 8))
        bp_lbl_map = {"all": "领取所有奖励", "daily_only": "仅领取每日试炼"}
        self._make_combo(
            bp_row,
            self._get_str_var("daily.battlepass_mode_label", bp_lbl_map.get(d.get("battlepass_mode", "all"), "领取所有奖励")),
            ["领取所有奖励", "仅领取每日试炼"],
            width=12,
        ).pack(side="left")

        g2 = self._make_grid(c2.body, 2, t["surface"])
        self._add_circle(g2, c2, "daily.rank_prestige_claim", "忍阶声望与宝箱领取", d["rank_prestige_claim"], 0, 0)
        self._add_circle(g2, c2, "daily.rank_auto_do_daily_quests", "自动完成忍阶每日任务", d.get("rank_auto_do_daily_quests", True), 0, 1)

        DashedDivider(c2.body, t, "兑换码自动获取与邮箱收取")
        rd_top = tk.Frame(c2.body, bg=t["surface"])
        rd_top.pack(fill="x", pady=(0, 5))
        c2.register_toggle(
            CircleToggle(
                rd_top, "自动联网拉取最新有效码 (BWIKI)", self._get_bool_var("daily.redeem_auto_fetch", d.get("redeem_auto_fetch", True)), self.icons, t
            )
        ).pack(side="left", padx=(6, 14))
        c2.register_toggle(
            CircleToggle(
                rd_top, "兑换成功后自动去邮箱领", self._get_bool_var("daily.redeem_auto_claim_mail", d.get("redeem_auto_claim_mail", True)), self.icons, t
            )
        ).pack(side="left")

        rd_in = tk.Frame(c2.body, bg=t["surface"])
        rd_in.pack(fill="x", padx=6, pady=(0, 2))
        tk.Label(rd_in, text="手动补充码(逗号隔开):", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 8)).pack(side="left", padx=(0, 5))
        self._make_entry(rd_in, self._get_str_var("daily.redeem_codes", ",".join(d.get("redeem_codes") or [])), width=26).pack(
            side="left", fill="x", expand=True, padx=(0, 8)
        )
        tk.Label(rd_in, text="自定义源URL:", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 8)).pack(side="left", padx=(0, 4))
        self._make_entry(rd_in, self._get_str_var("daily.redeem_custom_url", str(d.get("redeem_custom_url", ""))), width=18).pack(
            side="left", fill="x", expand=True
        )
        self._make_note(
            c2.body,
            "※ BWIKI 为 B站国内直连站点，无需科学上网（开全局代理反而可能超时）；兑换码由社区维护更新通常略有延迟，新码急用可直接填在左侧「手动补充码」。",
        ).pack(fill="x", padx=6, pady=(2, 0))

        # ----- Card 3: 养成巡逻与忍村试炼 -----
        grow_keys = [
            "daily.ninja_cabin_training",
            "daily.beast_patrol.enabled",
            "daily.village_trial.enabled",
        ]
        v_grow = tk.BooleanVar(
            value=any([d["ninja_cabin_training"], d["beast_patrol"]["enabled"], d["village_trial"]["enabled"]])
        )

        def _toggle_grow(val: bool) -> None:
            for k in grow_keys:
                if k in self.vars:
                    self.vars[k].set(val)

        c3 = SectionCard(
            page,
            "养成巡逻与忍村试炼",
            self.icons,
            t,
            master_var=v_grow,
            on_master_toggle=_toggle_grow,
            tooltip="忍者小屋碎片修炼（自动记录并续练原角色）、通灵兽巡逻与忍村试炼6格资源优先级扫荡。",
        )
        c3.pack(fill="x", pady=(0, 10))

        g3 = self._make_grid(c3.body, 2, t["surface"])
        self._add_circle(g3, c3, "daily.ninja_cabin_training", "忍者修炼 (自动沿用原角色碎片)", d["ninja_cabin_training"], 0, 0)
        self._add_circle(g3, c3, "daily.beast_patrol.extra_food", "巡逻使用额外口粮", d["beast_patrol"].get("extra_food", False), 0, 1)

        pat_row = tk.Frame(c3.body, bg=t["surface"])
        pat_row.pack(fill="x", pady=(2, 2))
        c3.register_toggle(
            CircleToggle(pat_row, "通灵兽喂龙巡逻", self._get_bool_var("daily.beast_patrol.enabled", d["beast_patrol"]["enabled"]), self.icons, t)
        ).pack(side="left", padx=(6, 10))
        tk.Label(pat_row, text="巡逻地点:", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(0, 4))
        _pat_loc_choices = [
            "忍村 (2h·兽粮x2·忍币)",
            "忍之谷 (4h·兽粮x4·忍币)",
            "竹叶寨 (8h夜间21-2点·兽粮x8·忍币)",
            "雾之湖 (2h·兽粮x2·经验值)",
            "雷王山 (4h·兽粮x4·锤子·需雷龙)",
            "云之国 (经验值·需云狐)",
        ]
        _pat_loc_rev = {lbl.split(" ", 1)[0]: lbl for lbl in _pat_loc_choices}
        cur_pat_loc = str(d["beast_patrol"].get("location", "忍村") or "忍村").strip()
        self._make_combo(
            pat_row,
            self._get_str_var("daily.beast_patrol.location_label", _pat_loc_rev.get(cur_pat_loc, _pat_loc_choices[0])),
            _pat_loc_choices,
            width=30,
        ).pack(side="left")

        DashedDivider(c3.body, t, "忍村试炼 · 6格资源优先级扫荡")
        vt = d["village_trial"]
        vt_row = tk.Frame(c3.body, bg=t["surface"])
        vt_row.pack(fill="x", pady=(0, 4))
        c3.register_toggle(
            CircleToggle(vt_row, "忍村试炼", self._get_bool_var("daily.village_trial.enabled", vt["enabled"]), self.icons, t)
        ).pack(side="left", padx=(6, 8))
        prio_list = list(vt.get("resource_priority", ["忍币", "随机纹石", "忍币", "随机纹石", "锤子", "锤子"]))
        while len(prio_list) < 6:
            prio_list.append("忍币")
        for idx in range(6):
            pv = self._get_str_var(f"daily.village_trial.prio_{idx}", prio_list[idx])
            self._make_combo(vt_row, pv, ["忍币", "随机纹石", "锤子"], width=7).pack(side="left", padx=2)
        self._make_note(
            c3.body,
            "※ 仅自动扫荡对应最高层BOSS的全部剩余次数（有神龙扫3次、无神龙扫2次），绝不点「出发」进图，饭团不足5自动停。",
        ).pack(fill="x", padx=6, pady=(2, 0))

        # ----- Card 4: 当前版本限时活动 -----
        lim_free_keys = [
            "daily.limited_event_claim",
            "daily.cum_recharge_daily",
        ]
        lim_all_keys = lim_free_keys + ["daily.maotai_daily_gift"]
        v_lim = tk.BooleanVar(
            value=any(
                [
                    d["limited_event_claim"],
                    d.get("cum_recharge_daily", True),
                    d.get("maotai_daily_gift", False),
                ]
            )
        )

        def _toggle_limited(val: bool) -> None:
            # Master OFF disables all limited events; master ON only enables free items (never auto-enables paid 龙玉 Maotai!)
            target_keys = lim_free_keys if val else lim_all_keys
            for k in target_keys:
                if k in self.vars:
                    self.vars[k].set(val)

        c4 = SectionCard(
            page,
            "当前版本限时活动",
            self.icons,
            t,
            master_var=v_lim,
            on_master_toggle=_toggle_limited,
            tooltip="自动领取当前版本限时活动、累充每日免费奖励与猫太酬宾礼免费每周惊喜（雪落忍界请前往「悬赏竞技」页配置）。",
        )
        c4.pack(fill="x", pady=(0, 10))
        g4 = self._make_grid(c4.body, 2, t["surface"])
        self._add_circle(g4, c4, "daily.limited_event_claim", "顶部版本活动领奖", d["limited_event_claim"], 0, 0)
        self._add_circle(g4, c4, "daily.cum_recharge_daily", "累充每日免费奖励", d.get("cum_recharge_daily", True), 0, 1)
        self._add_circle(g4, c4, "daily.maotai_daily_gift", "猫太酬宾礼 (免费每周惊喜)", d.get("maotai_daily_gift", False), 1, 0, columnspan=2)
        self._make_note(
            c4.body,
            "说明：勾选「猫太酬宾礼 (免费每周惊喜)」才会检查领取顶部免费每周惊喜（每周刷新一次），绝不触碰 ¥6 / 龙玉购买。",
        ).pack(fill="x", padx=6, pady=(4, 0))


    # ==================== VIEW 3: 商店召唤 (Shop All-in-One + Mystery Shop + Summon All-in-One) ====================

    def _build_page_shop_summon(self) -> None:
        page = self._new_scroll_page("shop_summon")
        t = self.theme
        d = self.cfg["daily"]

        # ----- Card 1: 商店一站式 (仅含主界面「商店」入口内的项目) -----
        shop_keys = [
            "daily.shenlong_contract",
            "daily.limit_shop_free_claim",
            "daily.limit_shop_ss_scroll_blood",
        ]
        v_shop = tk.BooleanVar(
            value=any(
                [
                    d["shenlong_contract"],
                    d.get("limit_shop_free_claim", True),
                    d.get("limit_shop_ss_scroll_blood", False),
                ]
            )
        )

        def _toggle_shop(val: bool) -> None:
            for k in shop_keys:
                # 总开关打开时不自动启用消耗龙血的SS图卷项，须单独勾选；
                # 总开关关闭时仍全部关掉。
                if val and k == "daily.limit_shop_ss_scroll_blood":
                    continue
                if k in self.vars:
                    self.vars[k].set(val)

        c1 = SectionCard(
            page,
            "商店一站式",
            self.icons,
            t,
            master_var=v_shop,
            on_master_toggle=_toggle_shop,
            tooltip="单次进入主界面「商店」后依次完成：超值特惠·神龙契约、限购商店·每周特惠免费(1万忍币)、限购商店·悬赏C/D奖册、限购商店·宝物养成2000龙血换SS图卷，以及下方神秘商店扫货。",
        )
        c1.pack(fill="x", pady=(0, 10))
        g1 = self._make_grid(c1.body, 2, t["surface"])
        self._add_circle(g1, c1, "daily.shenlong_contract", "超值特惠 · 神龙契约领取", d["shenlong_contract"], 0, 0)
        self._add_circle(g1, c1, "daily.limit_shop_free_claim", "限购商店 · 每周特惠免费(1万忍币)", d.get("limit_shop_free_claim", True), 0, 1)

        ss_row = tk.Frame(c1.body, bg=t["surface"])
        ss_row.pack(fill="x", pady=(4, 2))
        c1.register_toggle(
            CircleToggle(
                ss_row,
                "限购商店 · 宝物养成 2000龙血换SS图卷",
                self._get_bool_var("daily.limit_shop_ss_scroll_blood", d.get("limit_shop_ss_scroll_blood", False)),
                self.icons,
                t,
            )
        ).pack(side="left", padx=(8, 10))
        tk.Label(ss_row, text="每周兑换:", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(0, 4))
        ss_cnt_init = int(d.get("limit_shop_ss_scroll_count", 2))
        ss_lbl_init = "仅换1次" if ss_cnt_init <= 1 else "全部换完(无神龙1次/神龙2次)"
        self._make_combo(
            ss_row,
            self._get_str_var("daily.limit_shop_ss_scroll_count_label", ss_lbl_init),
            ["仅换1次", "全部换完(无神龙1次/神龙2次)"],
            width=24,
        ).pack(side="left")
        self._make_note(
            c1.body,
            "说明：未开神龙上限 1 次，开神龙上限 2 次；选「仅换1次」时达到 1 次即停，跨次运行也不会多买第 2 次。",
        ).pack(fill="x", padx=8, pady=(2, 0))

        # ----- Card 2: 神秘商店精细清单 -----
        ms = d["mystery_shop"]
        v_ms = self._get_bool_var("daily.mystery_shop.enabled", ms["enabled"])
        c2 = SectionCard(
            page,
            "神秘商店精细清单",
            self.icons,
            t,
            master_var=v_ms,
            tooltip="勾哪项花哪项、不勾绝不花！第一区常规道具支持逐件独立勾选「忍币」与「勾玉」；第二区饭团购买；第三区指定忍者碎片勾选即直接用勾玉买，新出忍者也可手动补充。",
        )
        c2.pack(fill="x", pady=(0, 10))

        top_ms = tk.Frame(c2.body, bg=t["surface"])
        top_ms.pack(fill="x", pady=(0, 4))
        tk.Label(top_ms, text="勾玉刷新次数:", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(6, 4))
        self._make_spin(top_ms, self._get_int_var("daily.mystery_shop.jade_refresh_count", int(ms.get("jade_refresh_count", 0))), 0, 5, 1, 4).pack(side="left", padx=(0, 12))
        tk.Label(top_ms, text="单格买满:", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(0, 4))
        cur_lim = int(ms.get("max_buy_per_slot", 0))
        lim_lbl = "默认全买" if cur_lim <= 0 else f"最多{cur_lim}个"
        self._make_combo(
            top_ms,
            self._get_str_var("daily.mystery_shop.max_buy_per_slot_label", lim_lbl),
            ["默认全买", "最多1个", "最多2个", "最多3个"],
            width=9,
        ).pack(side="left", padx=(0, 14))

        buy_items = ms.get("buy_items", {})
        jade_buy_items = ms.get("jade_buy_items", {})
        ninbi_order = ["属性石", "悬赏令", "悬赏奖册", "宝物", "锤子", "外观券", "银钥匙", "金钥匙", "复活人偶", "神龙之血", "图卷"]
        rice_order = ["经验点", "鱼子酱", "肥美羊腿", "炭烧牛排", "牛奶"]

        DashedDivider(c2.body, t, "常规道具（逐件独立选择：忍币 / 勾玉）")
        nb_grid = self._make_grid(c2.body, 2, t["surface"])
        for idx, name in enumerate(ninbi_order):
            disp = "S/SS图卷" if name == "图卷" else name
            row_cell = tk.Frame(nb_grid, bg=t["surface"])
            row_cell.grid(row=idx // 2, column=idx % 2, sticky="w", padx=10, pady=3)
            tk.Label(
                row_cell,
                text=disp,
                bg=t["surface"],
                fg=t["text"],
                font=(FONT_FAMILY, 9),
                width=9,
                anchor="w",
            ).pack(side="left", padx=(0, 6))
            c2.register_toggle(
                CircleToggle(
                    row_cell,
                    "忍币",
                    self._get_bool_var(f"daily.mystery_shop.buy_items.{name}", bool(buy_items.get(name, True))),
                    self.icons,
                    t,
                )
            ).pack(side="left", padx=(0, 12))
            c2.register_toggle(
                CircleToggle(
                    row_cell,
                    "勾玉",
                    self._get_bool_var(f"daily.mystery_shop.jade_buy_items.{name}", bool(jade_buy_items.get(name, False))),
                    self.icons,
                    t,
                )
            ).pack(side="left")

        DashedDivider(c2.body, t, "饭团购买（不推荐）")
        rb_grid = self._make_grid(c2.body, 3, t["surface"])
        for idx, name in enumerate(rice_order):
            self._add_circle(rb_grid, c2, f"daily.mystery_shop.buy_items.{name}", name, bool(buy_items.get(name, False)), idx // 3, idx % 3, padx=10, pady=4)

        DashedDivider(c2.body, t, "按需勾玉购买指定忍者碎片")
        frags = ms.get("jade_ninja_fragments", {})
        fg_grid = self._make_grid(c2.body, 3, t["surface"])
        for idx, (ninja, enabled) in enumerate(frags.items()):
            self._add_circle(
                fg_grid, c2, f"daily.mystery_shop.jade_ninja_fragments.{ninja}", ninja, bool(enabled), idx // 3, idx % 3, padx=10, pady=3
            )

        cf_row = tk.Frame(c2.body, bg=t["surface"])
        cf_row.pack(fill="x", padx=8, pady=(6, 2))
        tk.Label(cf_row, text="补充新忍者碎片(勾玉·逗号隔开):", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 8)).pack(side="left", padx=(0, 6))
        self._make_entry(
            cf_row,
            self._get_str_var("daily.mystery_shop.custom_jade_fragments", ",".join(ms.get("custom_jade_fragments") or [])),
            width=30,
        ).pack(side="left", fill="x", expand=True)

        self._make_note(
            c2.body,
            "说明：第一区支持逐件独立勾选「忍币」与「勾玉」（例如金钥匙两项全勾、属性石只勾忍币，不勾则不买）；第三区忍者碎片勾选即直接用勾玉买，游戏后续新出忍者可直接在上方输入框补充名字。",
        ).pack(fill="x", padx=6, pady=(6, 0))

        # ----- Card 3: 召唤一站式 (不含缘结神宫) -----
        # 主开关开时默认开免费项；关闭主开关时一并关闭十日签到，且任一子项开启都正确反映在主开关状态上
        sum_keys = [
            "daily.summon_free_seal_refine",
            "daily.summon_free_silver",
        ]
        v_sum = tk.BooleanVar(
            value=any([
                d.get("summon_free_seal_refine", True),
                d["summon_free_silver"],
                d.get("summon_10day_signin", False),
            ])
        )

        def _toggle_sum(val: bool) -> None:
            for k in sum_keys:
                if k in self.vars:
                    self.vars[k].set(val)
            if not val and "daily.summon_10day_signin" in self.vars:
                self.vars["daily.summon_10day_signin"].set(False)

        c3 = SectionCard(
            page,
            "召唤一站式 (金钥咒印 / 白银武库 / 返场签到)",
            self.icons,
            t,
            master_var=v_sum,
            on_master_toggle=_toggle_sum,
            tooltip="单次进入主界面「召唤」后仅执行勾选的「咒印免费炼化」「白银武库银钥匙」「返场十日签到」，不进入缘结神宫；选「免费|4000」或「免费|4000|8000」时会先抽干白银武库自存银钥匙(≥10自动十连)再抽忍币。",
        )
        c3.pack(fill="x", pady=(0, 10))

        sk_row = tk.Frame(c3.body, bg=t["surface"])
        sk_row.pack(fill="x", pady=(0, 5))
        c3.register_toggle(
            CircleToggle(sk_row, "白银武库 · 银钥匙", self._get_bool_var("daily.summon_free_silver", d["summon_free_silver"]), self.icons, t)
        ).pack(side="left", padx=(6, 8))
        sp_map_rev = {"free_only": "仅免费", "free_4000": "免费|4000", "free_4000_8000": "免费|4000|8000"}
        self._make_combo(
            sk_row,
            self._get_str_var("daily.daily_silver_key_policy_label", sp_map_rev.get(d.get("daily_silver_key_policy", "free_4000_8000"), "免费|4000|8000")),
            ["仅免费", "免费|4000", "免费|4000|8000"],
            width=14,
        ).pack(side="left")

        g3 = self._make_grid(c3.body, 2, t["surface"])
        self._add_circle(g3, c3, "daily.summon_free_seal_refine", "咒印免费炼化 (金钥宝库)", d.get("summon_free_seal_refine", True), 0, 0, columnspan=2)
        self._add_circle(g3, c3, "daily.summon_10day_signin", "十日签到 (自动扫描全部新/返场角色UP池，跳过武器池)", d["summon_10day_signin"], 1, 0, columnspan=2)
        self._make_note(
            c3.body,
            "说明：白银武库需抽干银钥匙才会出现 4000/8000 忍币按钮；选「免费|4000」或「免费|4000|8000」时会自动清完银钥匙（≥10把走十连）再抽忍币，选「仅免费」则不动银钥匙。",
        ).pack(fill="x", padx=6, pady=(6, 0))

    # ==================== VIEW 4: 悬赏竞技 (Bounty + Arena/3V3 + Clan/Abyss + Weekend/Workshop) ====================

    def _build_page_combat_hubs(self) -> None:
        page = self._new_scroll_page("combat_hubs")
        t = self.theme
        asm = self.cfg["assembly"]
        b = asm["bounty"]
        a = self.cfg["duel"]["arena"]
        m3 = self.cfg["duel"]["mode_3v3"]
        c = self.cfg["clan"]

        # 1. 悬赏令与尾置无限专蹲 SS+
        v_b = self._get_bool_var("assembly.bounty.enabled", b["enabled"])
        c1 = SectionCard(
            page,
            "悬赏令一站式与无限专蹲 SS+",
            self.icons,
            t,
            master_var=v_b,
            tooltip="勾选 D/C/B/A/S 即在悬赏大厅持续蹲至每日/S次数归 0 并领 200 龙血；勾选 SS+ 或帮打工具人则在其他快捷日常全清后再回头无限蹲守，期间定时穿插巡检定时任务。",
        )
        c1.pack(fill="x", pady=(0, 10))

        gr_row = tk.Frame(c1.body, bg=t["surface"])
        gr_row.pack(fill="x", pady=(0, 4))
        tk.Label(gr_row, text="目标难度:", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(6, 8))
        cur_grades = {str(x).upper() for x in b.get("target_grades", ["A", "S", "SS+"])}
        for g_name in ("D", "C", "B", "A", "S", "SS+"):
            c1.register_toggle(
                CircleToggle(gr_row, g_name, self._get_bool_var(f"assembly.bounty.grade_{g_name}", g_name in cur_grades), self.icons, t)
            ).pack(side="left", padx=7)

        # SS+ 星级：鹦鹉双下拉区间(默认1星-5星，选项1-6星)，与原1-6星勾选合并只留双下拉
        st_row = tk.Frame(c1.body, bg=t["surface"])
        st_row.pack(fill="x", pady=(0, 2))
        tk.Label(st_row, text="SS+ 星级:", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(6, 8))
        star_opts = [f"{n}星" for n in range(1, 7)]
        min_star = min(6, max(1, int(b.get("ss_plus_min_star", 1))))
        max_star = min(6, max(min_star, int(b.get("ss_plus_max_star", 5))))
        self._make_combo(st_row, self._get_str_var("assembly.bounty.ss_plus_min_star_label", f"{min_star}星"), star_opts, width=7).pack(side="left")
        tk.Label(st_row, text=" – ", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left")
        self._make_combo(st_row, self._get_str_var("assembly.bounty.ss_plus_max_star_label", f"{max_star}星"), star_opts, width=7).pack(side="left")
        self._make_note(c1.body, "注：B/C/D 悬赏适合影忍以下玩家；影忍及以上建议只勾 A 级，效率更高。").pack(fill="x", padx=6, pady=(2, 0))

        DashedDivider(c1.body, t)

        tm_row = tk.Frame(c1.body, bg=t["surface"])
        tm_row.pack(fill="x", pady=(0, 4))
        tk.Label(tm_row, text="每日悬赏队伍方式:", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(8, 6))
        tm_rev = {
            "quick_join": "快捷加入陌生人队伍",
            "create_room": "自己创建队伍邀请族员好友",
        }
        self._make_combo(
            tm_row,
            self._get_str_var("assembly.bounty.team_mode_label", tm_rev.get(str(b.get("team_mode", "quick_join")), "快捷加入陌生人队伍")),
            ["快捷加入陌生人队伍", "自己创建队伍邀请族员好友"],
            width=23,
        ).pack(side="left")

        bg = self._make_grid(c1.body, 2, t["surface"])
        self._add_circle(bg, c1, "assembly.bounty.claim_free_reward_count", "领取每日免费奖励次数", b.get("claim_free_reward_count", True), 0, 0)
        self._add_circle(bg, c1, "assembly.bounty.claim_daily_200_blood", "领取每日悬赏任务200龙血奖励", b["claim_daily_200_blood"], 0, 1)
        self._add_circle(bg, c1, "assembly.bounty.buy_cd_books_ninbi", "忍币购买商店里的C级和D级悬赏奖册", b["buy_cd_books_ninbi"], 1, 0)
        self._add_circle(bg, c1, "assembly.bounty.clear_own_s_bounty", "清理自己获得的普通S悬赏", b.get("clear_own_s_bounty", False), 1, 1)

        hm_cell = tk.Frame(bg, bg=t["surface"])
        hm_cell.grid(row=2, column=0, sticky="w", padx=8, pady=4)
        raw_hm = str(b.get("helper_mode", "A")).strip().upper()
        if "helper_enabled" in b:
            helper_en_init = bool(b.get("helper_enabled", False))
        else:
            helper_en_init = raw_hm not in ("", "OFF", "NONE", "FALSE", "0")
        raw_hg = b.get("helper_grades")
        if isinstance(raw_hg, list):
            cur_helper_grades = {str(x).strip().upper() for x in raw_hg}
        elif "ABCDS" in raw_hm:
            cur_helper_grades = {"D", "C", "B", "A", "S"}
        elif "ABCD" in raw_hm:
            cur_helper_grades = {"D", "C", "B", "A"}
        elif raw_hm in ("D", "C", "B", "A", "S", "SS+"):
            cur_helper_grades = {raw_hm}
        else:
            cur_helper_grades = {"A"}
        c1.register_toggle(
            CircleToggle(hm_cell, "悬赏帮打工具人", self._get_bool_var("assembly.bounty.helper_enabled", helper_en_init), self.icons, t)
        ).pack(side="left", padx=(0, 6))
        helper_vars = {
            g_code: self._get_bool_var(f"assembly.bounty.helper_grade_{g_code}", g_code in cur_helper_grades)
            for g_code in ("D", "C", "B", "A", "S", "SS+")
        }
        self._helper_dropdown = MultiCheckDropdown(
            hm_cell,
            options=[
                ("D", "D 级悬赏"),
                ("C", "C 级悬赏"),
                ("B", "B 级悬赏"),
                ("A", "A 级悬赏"),
                ("S", "S 级召令"),
                ("SS+", "SS+ 级召令"),
            ],
            vars_map=helper_vars,
            icons=self.icons,
            theme=t,
            empty_text="请选择难度",
            all_text="全难度 (D~SS+)",
            width_chars=13,
            quick_presets=[("仅A", ["A"]), ("全选", ["D", "C", "B", "A", "S", "SS+"])],
        )
        c1.register_toggle(self._helper_dropdown).pack(side="left")

        self._add_circle(bg, c1, "assembly.bounty.save_settlement_screenshots", "悬赏结算截图", b.get("save_settlement_screenshots", True), 2, 1)

        self._make_note(
            c1.body,
            "说明：勾选 D/C/B/A/S 会持续蹲至次数归 0 并领 200 龙血；勾选 SS+ 或「帮打工具人」会自动在其他快捷日常全清后再回头无限蹲守，期间按「引擎设置」间隔穿插巡检定时任务。",
        ).pack(fill="x", padx=6, pady=(6, 0))

        # 2. 竞技场一站式
        v_a = self._get_bool_var("duel.arena.enabled", a["enabled"])
        c2 = SectionCard(
            page,
            "竞技场一站式",
            self.icons,
            t,
            master_var=v_a,
            tooltip="包含每日排行榜领奖、老板娘10题自学习问答、猫猫抽奖，以及按目标自动跑图（首次进组 / 清完周常3/3），跑满为止；饭团不足自动暂退先做其他任务，饭团恢复后自动回来续跑。",
        )
        c2.pack(fill="x", pady=(0, 10))

        # 领奖与商店（保留自学习问答 + 猫猫抽奖优势）
        g_a1 = self._make_grid(c2.body, 2, t["surface"])
        self._add_circle(g_a1, c2, "duel.arena.claim_daily_rank_reward", "每日排行榜奖励", a["claim_daily_rank_reward"], 0, 0)
        self._add_circle(g_a1, c2, "duel.arena.boss_lady_quiz", "老板娘问答 (自学习10题)", a["boss_lady_quiz"], 0, 1)

        shop_row = tk.Frame(c2.body, bg=t["surface"])
        shop_row.pack(fill="x", pady=(2, 2))
        c2.register_toggle(
            CircleToggle(shop_row, "周常挑战领奖", self._get_bool_var("duel.arena.claim_weekly_challenge", a["claim_weekly_challenge"]), self.icons, t)
        ).pack(side="left", padx=(8, 12))
        c2.register_toggle(
            CircleToggle(shop_row, "猫猫抽奖 (消耗竞技币)", self._get_bool_var("duel.arena.cat_lottery_enabled", a["cat_lottery_enabled"]), self.icons, t)
        ).pack(side="left", padx=(0, 12))
        c2.register_toggle(
            CircleToggle(shop_row, "猫猫领累计箱", self._get_bool_var("duel.arena.cat_lottery_claim_chests", a["cat_lottery_claim_chests"]), self.icons, t)
        ).pack(side="left")

        # 自动跑图（跑满为止，饭团不足先干其他事稍后续跑）
        DashedDivider(c2.body, t, "自动跑图（跑满为止，饭团不足先做其他事稍后续跑）")
        wk_row = tk.Frame(c2.body, bg=t["surface"])
        wk_row.pack(fill="x", pady=(2, 2))
        tk.Label(wk_row, text="难度模式:", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(8, 4))
        self._make_combo(wk_row, self._get_str_var("duel.arena.difficulty", a.get("difficulty", "经典模式")), ["经典模式", "疾风模式"], width=9).pack(side="left", padx=(0, 14))
        c2.register_toggle(
            CircleToggle(wk_row, "首次进组 (未进组跑1局)", self._get_bool_var("duel.arena.first_group_entry", a.get("first_group_entry", True)), self.icons, t)
        ).pack(side="left", padx=(0, 14))
        c2.register_toggle(
            CircleToggle(
                wk_row,
                "清完周常挑战 (3/3)",
                self._get_bool_var("duel.arena.run_until_weekly_done", a.get("run_until_weekly_done", True)),
                self.icons,
                t,
            )
        ).pack(side="left")

        DashedDivider(c2.body, t, "备战道具与接力")
        g_a2 = self._make_grid(c2.body, 3, t["surface"])
        self._add_circle(g_a2, c2, "duel.arena.free_blessing", "免费祝福", a["free_blessing"], 0, 0)
        self._add_circle(g_a2, c2, "duel.arena.use_opening_sprint", "开场冲刺", a.get("use_opening_sprint", False), 0, 1)
        self._add_circle(g_a2, c2, "duel.arena.use_substitute_scroll", "替身卷轴", a.get("use_substitute_scroll", False), 0, 2)

        rel_row = tk.Frame(c2.body, bg=t["surface"])
        rel_row.pack(fill="x", pady=(2, 2))
        c2.register_toggle(
            CircleToggle(rel_row, "复活人偶", self._get_bool_var("duel.arena.use_resurrection_doll", a.get("use_resurrection_doll", False)), self.icons, t)
        ).pack(side="left", padx=(8, 14))
        c2.register_toggle(
            CircleToggle(rel_row, "每日免费接力", self._get_bool_var("duel.arena.free_relay", a.get("free_relay", True)), self.icons, t)
        ).pack(side="left", padx=(0, 4))
        v_ar_slot = self._get_int_var("duel.arena.relay_slot", int(a.get("relay_slot", 1)))
        v_ar_slot_lbl = tk.StringVar(value=f"位置{2 if int(v_ar_slot.get() or 1) == 2 else 1}")
        cb_ar_slot = self._make_combo(rel_row, v_ar_slot_lbl, ["位置1", "位置2"], width=6)
        cb_ar_slot.pack(side="left", padx=(0, 14))

        def _sync_ar_slot_from_cb(_ev=None):
            v_ar_slot.set(2 if "2" in v_ar_slot_lbl.get() else 1)

        def _sync_cb_from_ar_slot(*_args):
            try:
                want = f"位置{2 if int(v_ar_slot.get()) == 2 else 1}"
                if v_ar_slot_lbl.get() != want:
                    v_ar_slot_lbl.set(want)
            except Exception:
                pass

        cb_ar_slot.bind("<<ComboboxSelected>>", _sync_ar_slot_from_cb, add="+")
        v_ar_slot.trace_add("write", _sync_cb_from_ar_slot)
        c2.register_toggle(
            CircleToggle(rel_row, "允许勾玉接力", self._get_bool_var("duel.arena.allow_paid_relay", a.get("allow_paid_relay", False)), self.icons, t)
        ).pack(side="left")

        # 3. 3V3 滑步匹配 (版式参考同类脚本: 设备/卡组/任务数量/限时 + 领奖勾选
        #    + 风险与携带要求; 额外功能: 自己录跑法/自动识别地图/信誉记录)
        from nmd3.core.route import ensure_templates, list_routes

        ensure_templates(BASE_DIR)
        v_3v3 = self._get_bool_var("duel.mode_3v3.enabled", m3["enabled"])
        c3 = SectionCard(
            page,
            "3V3 滑步匹配 (有风险，只打匹配模式，绝不排位)",
            self.icons,
            t,
            master_var=v_3v3,
            tooltip="自动识别地图调用作者默认跑法（手动指定个人路线才覆盖），固定地图段回放、Boss段自动战斗，循环到每日任务全满；顺手领限定宝箱并记录今日信誉情况。",
        )
        c3.pack(fill="x", pady=(0, 10))
        c_route = c3

        def _labeled(parent, label, widget, padx=(8, 4)):
            tk.Label(parent, text=label, bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=padx)
            widget.pack(side="left", padx=(0, 16))
            return widget

        sr1 = tk.Frame(c3.body, bg=t["surface"]); sr1.pack(fill="x", pady=(2, 2))
        _labeled(sr1, "跑图设备:", self._make_combo(sr1, self._get_str_var("duel.mode_3v3.device_profile", str(m3.get("device_profile", "高配电脑"))), ["高配电脑", "中配设备", "低配设备"], width=10))
        _labeled(sr1, "卡组选择:", self._make_combo(sr1, self._get_str_var("duel.mode_3v3.card_group", str(m3.get("card_group", "卡组4"))), [f"卡组{i}" for i in range(1, 8)], width=8))
        sr2 = tk.Frame(c3.body, bg=t["surface"]); sr2.pack(fill="x", pady=(2, 2))
        _labeled(sr2, "任务数量:", self._make_combo(sr2, self._get_str_var("duel.mode_3v3.task_count", str(m3.get("task_count", "5"))), ["1", "2", "3", "4", "5"], width=6))
        _labeled(sr2, "任务限时:", self._make_combo(sr2, self._get_str_var("duel.mode_3v3.time_limit", str(m3.get("time_limit", "90分钟"))), ["50分钟", "60分钟", "70分钟", "80分钟", "90分钟", "120分钟", "不限时"], width=8))
        _labeled(sr2, "战场难度:", self._make_combo(sr2, self._get_str_var("duel.mode_3v3.difficulty", str(m3.get("difficulty", "困难"))), ["新手", "普通", "精锐", "困难", "危险", "噩梦", "无双", "天元"], width=6))
        sr3 = tk.Frame(c3.body, bg=t["surface"]); sr3.pack(fill="x", pady=(2, 2))
        c3.register_toggle(CircleToggle(sr3, "限定活动奖励领取", self._get_bool_var("duel.mode_3v3.claim_limited", m3.get("claim_limited", True)), self.icons, t)).pack(side="left", padx=(8, 24))
        c3.register_toggle(CircleToggle(sr3, "赛季充电站奖励领取", self._get_bool_var("duel.mode_3v3.claim_charging", m3.get("claim_charging", True)), self.icons, t)).pack(side="left", padx=(0, 24))
        c3.register_toggle(CircleToggle(sr3, "仅领奖(不开匹配)", self._get_bool_var("duel.mode_3v3.claim_rewards_only", m3.get("claim_rewards_only", False)), self.icons, t)).pack(side="left")
        sr4 = tk.Frame(c3.body, bg=t["surface"]); sr4.pack(fill="x", pady=(2, 2))
        c3.register_toggle(CircleToggle(sr4, "自动匹配打满每日任务(含领赛季宝箱+信誉记录)", self._get_bool_var("duel.mode_3v3.auto_match_enabled", m3.get("auto_match_enabled", False)), self.icons, t)).pack(side="left", padx=(8, 12))
        _labeled(sr4, "单次上限(场):", self._make_spin(sr4, self._get_int_var("duel.mode_3v3.max_matches", int(m3.get("max_matches", 8))), 1, 20, 1, 4), padx=(0, 4))
        sr5 = tk.Frame(c3.body, bg=t["surface"]); sr5.pack(fill="x", pady=(2, 2))
        c3.register_toggle(CircleToggle(sr5, "阵亡自动接力", self._get_bool_var("duel.mode_3v3.relay_enabled", m3.get("relay_enabled", False)), self.icons, t)).pack(side="left", padx=(8, 24))
        c3.register_toggle(CircleToggle(sr5, "结算自动给队友点赞", self._get_bool_var("duel.mode_3v3.auto_like_teammates", m3.get("auto_like_teammates", False)), self.icons, t)).pack(side="left")
        tk.Label(
            c3.body,
            text="北京时间匹配开放：周一至周五 11:00-23:00，周六至周日 11:00-20:00（关闭前3小时自动提前至队首，24h托管11:00准时开打，关闭前10分钟不新开对局）。",
            bg=t["surface"],
            fg=t["accent"],
            font=(FONT_FAMILY, 8),
            anchor="w",
            wraplength=560,
            justify="left",
        ).pack(fill="x", padx=8, pady=(2, 0))

        c_route = SectionCard(
            page,
            "自定义跑法",
            self.icons, t,
            tooltip="开始录制后自动检测战斗画面，同时录制视频和多指触控；停止保存后可直接验证回放。",
        )
        c_route.pack(fill="x", pady=(0, 10))
        from nmd3.route_panel import RoutePanel
        self._route_panel = RoutePanel(self, c_route.body, BASE_DIR)
        self.after(300, self._route_verify_refresh)

        # 4. 家族一站式
        v_c = self._get_bool_var("clan.enabled", c["enabled"])
        c4 = SectionCard(
            page,
            "家族一站式",
            self.icons,
            t,
            master_var=v_c,
            tooltip="单次进入家族后依次完成免费/勾玉祈福、家族首领、备战副本与家族对战宝箱领取。",
        )
        c4.pack(fill="x", pady=(0, 10))
        g_cl = self._make_grid(c4.body, 2, t["surface"])
        self._add_circle(g_cl, c4, "clan.pray_free", "家族祈福 (0/5 免费)", c["pray_free"], 0, 0)
        pj = tk.Frame(g_cl, bg=t["surface"])
        pj.grid(row=0, column=1, sticky="w", padx=8, pady=4)
        tk.Label(pj, text="额外勾玉祈福(0~4次，零勾玉模式不执行):", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(0, 5))
        self._make_spin(pj, self._get_int_var("clan.pray_jade_count", int(c.get("pray_jade_count", 0))), 0, 4, 1, 4).pack(side="left")
        self._add_circle(g_cl, c4, "clan.boss_claim_and_run", "家族首领领奖 / 邀族员+喊话开打", c["boss_claim_and_run"], 1, 0)
        bw = tk.Frame(g_cl, bg=t["surface"])
        bw.grid(row=1, column=1, sticky="w", padx=8, pady=4)
        tk.Label(bw, text="尝试拉人(遍):", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(0, 4))
        self._make_spin(bw, self._get_int_var("clan.boss_recruit_attempts", int(c.get("boss_recruit_attempts", 3))), 1, 10, 1, 3).pack(side="left", padx=(0, 10))
        tk.Label(bw, text="等人超时(秒):", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(0, 4))
        self._make_spin(bw, self._get_int_var("clan.boss_wait_seconds", int(c.get("boss_wait_seconds", 90))), 30, 300, 15, 4).pack(side="left")
        self._add_circle(g_cl, c4, "clan.prep_dungeon", "备战副本领奖 / 参战", c["prep_dungeon"], 2, 0)
        self._add_circle(g_cl, c4, "clan.clan_war", "家族战领宝箱", c["clan_war"], 2, 1)
        self._add_circle(g_cl, c4, "clan.clan_war_auto_join_team", "家族战自动打一场团队战(领特殊宝箱)", c.get("clan_war_auto_join_team", True), 3, 0)
        self._add_circle(g_cl, c4, "clan.prep_bats_timed_route", "蝙蝠定时跑法(匹配阵容)", c.get("prep_bats_timed_route", True), 3, 1)

        # 5. 深渊挑战
        v_ab = self._get_bool_var("clan.abyss_enabled", c.get("abyss_enabled", False))
        c5 = SectionCard(
            page,
            "深渊挑战 (周五 20:00)",
            self.icons,
            t,
            master_var=v_ab,
            tooltip="每周五晚深渊开放时段自动进入并防卡房（作为队长或长时间不开战自动退房重排）。",
        )
        c5.pack(fill="x", pady=(0, 10))
        ab_row = tk.Frame(c5.body, bg=t["surface"])
        ab_row.pack(fill="x")
        c5.register_toggle(
            CircleToggle(ab_row, "深渊一键装配卡牌", self._get_bool_var("clan.abyss_card_equip_enabled", c.get("abyss_card_equip_enabled", True)), self.icons, t)).pack(side="left", padx=(8, 16))
        c5.register_toggle(
            CircleToggle(ab_row, "作为队长时自动退房防卡死", self._get_bool_var("clan.abyss_auto_leave_if_leader", c.get("abyss_auto_leave_if_leader", True)), self.icons, t)
        ).pack(side="left", padx=(8, 16))
        tk.Label(ab_row, text="超时退房(秒):", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(0, 4))
        self._make_spin(ab_row, self._get_int_var("clan.abyss_auto_leave_timeout_sec", int(c.get("abyss_auto_leave_timeout_sec", 90))), 30, 240, 15, 4).pack(side="left")

        # 6. 周末活动：单一模块区块(总开关+6子开关，4带目标下拉)，原「周末轮换活动」卡
        #    与「集会·周末活动细项」卡合并为一，细项在 _build_parrot_cards 内挂本卡
        we = asm.get("weekend_events", {})
        v_we = self._get_bool_var("assembly.weekend_events.enabled", we.get("enabled", True))
        c6 = SectionCard(
            page,
            "周末活动",
            self.icons,
            t,
            master_var=v_we,
            tooltip="自动识别集会所第2页当前轮换的周末活动（忍界乱斗 / 同屏竞速 / 多人竞速 / 光影忍法帖 / 忍者委托 / 讨伐鬼族），结算领奖或按需打局；多个周末活动可一起勾选，脚本自动判断。",
        )
        c6.pack(fill="x", pady=(0, 10))
        c6.register_toggle(
            CircleToggle(
                c6.body, "活动开放时自动打局完成任务（默认仅自动领奖与结算）", self._get_bool_var("assembly.weekend_events.auto_play_matches", we.get("auto_play_matches", False)), self.icons, t
            )
        ).pack(anchor="w", padx=8, pady=(0, 4))

        # 7. 创意工坊（工坊挑战/赏金细项挂本卡，见 _build_parrot_cards）
        ws_cfg = asm["workshop_daily"]
        v_ws = self._get_bool_var("assembly.workshop_daily.enabled", ws_cfg["enabled"])
        c7 = SectionCard(page, "创意工坊", self.icons, t, master_var=v_ws, tooltip="游玩创意工坊地图完成每日试炼 (+10试炼点)，或设置工坊赏金限时挑战。")
        c7.pack(fill="x", pady=(0, 10))
        ws_row = tk.Frame(c7.body, bg=t["surface"])
        ws_row.pack(fill="x", padx=6, pady=(0, 4))
        tk.Label(ws_row, text="工坊赏金通关挑战限时(分钟，0=仅跑1局日常):", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(0, 6))
        self._make_spin(ws_row, self._get_int_var("assembly.workshop_daily.bounty_challenge_minutes", int(ws_cfg.get("bounty_challenge_minutes", 0))), 0, 90, 5, 4).pack(side="left")
        self._make_note(c7.body, "开启后自动挑选推荐工坊图完成每日试炼；设限时 >0 时切换至工坊赏金循环挑战。").pack(fill="x", padx=6)

        # 8. 雪落忍界（精简与鹦鹉一致：单一总开关 + 多人/单人两行配置）
        snow_asm = asm.get("snow_realm_event", {})
        v_snow = self._get_bool_var("assembly.snow_realm_event.enabled", bool(snow_asm.get("enabled", False)))
        c8 = SectionCard(
            page,
            "雪落忍界（能拿狂雪头像）",
            self.icons,
            t,
            master_var=v_snow,
            tooltip="总开关开启后自动执行集会所雪落忍界领奖，以及下方勾选的多人/单人模式任务。",
        )
        c8.pack(fill="x", pady=(0, 10))

        self._build_parrot_cards(
            page,
            {"weekend", "workshop", "snow", "rotating", "duel", "clan_abyss", "clan_war", "parity_abyss"},
            parents={"arena": c2, "family": c4, "abyss": c5, "weekend": c6, "workshop": c7, "snow": c8},
        )

    # ==================== VIEW 7: 引擎设置 (Speed/Safety + Squad + Relay + Profile Templates + Emulator) ====================

    def _build_page_settings(self) -> None:
        page = self._new_scroll_page("settings")
        t = self.theme
        saf = self.cfg["safety"]
        sch = self.cfg["schedule"]
        sq = self.cfg.get("squad", {})
        emu = self.cfg["emulator"]

        # 0. License Status & One-Click Online Auto-Update
        c0 = SectionCard(
            page,
            "授权状态与在线更新",
            self.icons,
            t,
            tooltip="邀请码与当前电脑硬件绑定（跨机拷贝自动失效）；支持一键在线检查并自动覆盖更新，更新后保留全部个人配置。",
        )
        c0.pack(fill="x", pady=(0, 10))
        lm = get_license_manager()
        st = lm.check_local()
        dev_code = format_device_code(st.machine_id)
        lic_line = (
            f"当前版本：v{app_version.APP_VERSION}   |   授权状态：{st.expiry_text}"
            + (f"   |   邀请码：{st.masked_code}" if st.code else "")
        )
        self._lic_status_label = tk.Label(
            c0.body, text=lic_line, bg=t["surface"], fg=t["text"],
            font=(FONT_FAMILY, 9, "bold"), anchor="w",
        )
        self._lic_status_label.pack(fill="x", padx=6, pady=(2, 4))

        dev_row = tk.Frame(c0.body, bg=t["surface"])
        dev_row.pack(fill="x", padx=6, pady=(0, 6))
        tk.Label(
            dev_row, text=f"本机设备码：{dev_code}",
            bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9),
        ).pack(side="left", padx=(0, 10))
        RoundedButton(
            dev_row, "📋 复制设备码", self._copy_device_code,
            self.icons, t, style="ghost", width=98, height=26,
        ).pack(side="left", padx=(0, 6))
        RoundedButton(
            dev_row, "🔑 激活/更换", self._open_activation_dialog_from_settings,
            self.icons, t, style="chip", width=98, height=26,
        ).pack(side="left", padx=(0, 6))
        RoundedButton(
            dev_row, "⏱ 邀请码续费", self._open_recharge_dialog_from_settings,
            self.icons, t, style="success", width=102, height=26,
        ).pack(side="left", padx=(0, 6))
        self._btn_check_update = RoundedButton(
            dev_row, "🔄 检查更新", self._check_update_interactive,
            self.icons, t, style="primary", width=94, height=26,
        )
        self._btn_check_update.pack(side="left")

        self._update_progress_label = tk.Label(
            c0.body, text="", bg=t["surface"], fg=t["accent"],
            font=(FONT_FAMILY, 8), anchor="w",
        )
        self._update_progress_label.pack(fill="x", padx=6, pady=(0, 2))

        # 1. Execution Speed & Safety Guards
        c1 = SectionCard(
            page,
            "执行速度与安全护栏",
            self.icons,
            t,
            tooltip="勾玉/龙玉采用「按需直勾即生效」：勾选哪项就只花那一项，未勾选的勾玉/龙玉项全程视觉+OCR双重拦截；真钱充值/¥弹窗独立保护。",
        )
        c1.pack(fill="x", pady=(0, 10))
        g1 = self._make_grid(c1.body, 2, t["surface"])
        self._add_circle(
            g1, c1, "safety.auto_accept_clan_bounty_invite",
            "🤝 自动接受家族首领/悬赏邀请并参战",
            saf.get("auto_accept_clan_bounty_invite", True), 0, 0,
        )
        self._add_circle(g1, c1, "safety.auto_reject_invite", "🛡 自动拒绝其余无关组队邀请", saf["auto_reject_invite"], 0, 1)
        self._add_circle(g1, c1, "safety.crash_auto_restart", "🔄 游戏闪退自动重启并恢复", saf["crash_auto_restart"], 1, 0)
        self._add_circle(g1, c1, "safety.freeze_auto_restart", "🛡 画面卡屏自动重启 (无人挂机)", saf.get("freeze_auto_restart", False), 1, 1)
        self._make_note(
            c1.body,
            "※ 接受家族/悬赏邀请优先级高于拒绝开关（互不冲突），需在游戏「设置」中关闭「屏蔽所有组队邀请」；勾玉/龙玉采用「勾哪项花哪项、不勾绝不花」。",
        ).pack(fill="x", padx=6, pady=(4, 0))

        DashedDivider(c1.body, t)
        spd_row = tk.Frame(c1.body, bg=t["surface"])
        spd_row.pack(fill="x", pady=(0, 6))
        tk.Label(spd_row, text="⚡ 执行速度档位:", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9, "bold")).pack(side="left", padx=(6, 6))
        spd_rev = {"fast": "极速(高配电脑)", "normal": "标准(推荐·流畅)", "safe": "稳健(低配/云机)"}
        spd_cur = spd_rev.get(str(saf.get("speed_profile", "normal")).lower(), "标准(推荐·流畅)")
        self._make_combo(
            spd_row,
            self._get_str_var("safety.speed_profile_label", spd_cur),
            ["标准(推荐·流畅)", "极速(高配电脑)", "稳健(低配/云机)"],
            width=16,
        ).pack(side="left", padx=(0, 14))
        tk.Label(spd_row, text="拟人延迟(ms):", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(0, 4))
        self._make_spin(spd_row, self._get_int_var("safety.action_delay_ms", int(saf.get("action_delay_ms", 120))), 50, 800, 20, 5).pack(side="left")

        ocr_row = tk.Frame(c1.body, bg=t["surface"])
        ocr_row.pack(fill="x", pady=(0, 6))
        tk.Label(ocr_row, text="🔎 OCR 识别引擎:", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9, "bold")).pack(side="left", padx=(6, 6))
        ocr_rev = {"auto": "自动(优先RapidOCR)", "rapidocr": "RapidOCR(高精度)", "winrt": "WinRT(系统原生)"}
        ocr_cur = ocr_rev.get(str(saf.get("ocr_backend", "auto")).lower(), "自动(优先RapidOCR)")
        self._make_combo(
            ocr_row,
            self._get_str_var("safety.ocr_backend_label", ocr_cur),
            ["自动(优先RapidOCR)", "RapidOCR(高精度)", "WinRT(系统原生)"],
            width=18,
        ).pack(side="left", padx=(0, 10))
        tk.Label(
            ocr_row,
            text="按 ROI 区域紧裁剪识别，全局复用单例，准确率优先",
            bg=t["surface"],
            fg=t["text_muted"],
            font=(FONT_FAMILY, 8),
        ).pack(side="left")

        num_row = tk.Frame(c1.body, bg=t["surface"])
        num_row.pack(fill="x")
        tk.Label(num_row, text="24h巡检间隔(分):", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(6, 4))
        self._make_spin(num_row, self._get_int_var("schedule.daemon_poll_minutes", int(sch["daemon_poll_minutes"])), 5, 120, 5, 4).pack(side="left", padx=(0, 14))
        tk.Label(num_row, text="顶号重登冷却(分):", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(0, 4))
        self._make_spin(num_row, self._get_int_var("safety.kicked_relogin_minutes", int(saf.get("kicked_relogin_minutes", 60))), 5, 180, 5, 4).pack(side="left")

        # 2. Squad Presets
        v_sq = self._get_bool_var("squad.enabled", sq.get("enabled", False))
        c2 = SectionCard(
            page,
            "小队预设切换 (0=不切换, 1~9=对应小队位置)",
            self.icons,
            t,
            master_var=v_sq,
            tooltip="开启后在进入悬赏、竞技场、深渊、备战或周末活动前自动前往主界面「小队」一键切换指定预设方案。",
        )
        c2.pack(fill="x", pady=(0, 10))
        sq_grid = tk.Frame(c2.body, bg=t["surface"])
        sq_grid.pack(fill="x")
        sq_items = [
            ("默认小队位置", "default_slot"),
            ("新版悬赏位置", "bounty_slot"),
            ("竞技场位置", "arena_slot"),
            ("备战副本位置", "clan_prep_slot"),
            ("深渊挑战位置", "clan_abyss_slot"),
            ("周末活动位置", "weekend_slot"),
        ]
        for idx, (lbl, k) in enumerate(sq_items):
            cell = tk.Frame(sq_grid, bg=t["surface"])
            cell.grid(row=idx // 2, column=idx % 2, sticky="w", padx=14, pady=4)
            tk.Label(cell, text=f"{lbl}:", bg=t["surface"], fg=t["text"], font=(FONT_FAMILY, 9), width=13, anchor="w").pack(side="left")
            self._make_spin(cell, self._get_int_var(f"squad.{k}", int(sq.get(k, 0))), 0, 9, 1, 4).pack(side="left", padx=4)

        # 3. Relay Slots
        c3 = SectionCard(page, "忍者接力槽位", self.icons, t, tooltip="设置各玩法阵亡后自动点击的接力槽位（0=不接力，1=位置1，2=位置2）。")
        c3.pack(fill="x", pady=(0, 10))
        rl_grid = tk.Frame(c3.body, bg=t["surface"])
        rl_grid.pack(fill="x")
        for idx, (lbl, key, lo, hi, cur) in enumerate(
            (
                ("新版悬赏接力", "assembly.bounty.relay_slot", 0, 2, int(self.cfg["assembly"]["bounty"].get("relay_slot", 1))),
                ("地区挂机接力", "region.relay_slot", 0, 2, int(self.cfg.get("region", {}).get("relay_slot", 1))),
                ("竞技场接力", "duel.arena.relay_slot", 1, 2, int(self.cfg["duel"]["arena"].get("relay_slot", 1))),
                (
                    "海音长鸣接力",
                    "region.seasonal_configs.海音长鸣.relay_slot",
                    0,
                    2,
                    int(self.cfg.get("region", {}).get("seasonal_configs", {}).get("海音长鸣", {}).get("relay_slot", 1)),
                ),
            )
        ):
            cell = tk.Frame(rl_grid, bg=t["surface"])
            cell.grid(row=idx // 2, column=idx % 2, sticky="w", padx=14, pady=4)
            tk.Label(cell, text=f"{lbl}:", bg=t["surface"], fg=t["text"], font=(FONT_FAMILY, 9), width=13, anchor="w").pack(side="left")
            self._make_spin(cell, self._get_int_var(key, cur), lo, hi, 1, 4).pack(side="left", padx=4)

        # 4. Multi-Profile Template Manager (cleanly placed in Engine Settings instead of cluttering Dashboard!)
        c_prof = SectionCard(
            page,
            "多方案模板管理 (单号用户可忽略)",
            self.icons,
            t,
            tooltip="单号用户直接点右上角「💾 保存」即生效；如需在「大号全日常 / 小号极速 / 专蹲SS+」等多套习惯间快速切换，可在此保存命名模板。",
        )
        c_prof.pack(fill="x", pady=(0, 10))
        row_p = tk.Frame(c_prof.body, bg=t["surface"])
        row_p.pack(fill="x", pady=(0, 8))
        tk.Label(row_p, text="已存方案:", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(2, 8))
        existing_presets = list_presets(PRESETS_DIR)
        init_preset = self._selected_preset_name if self._selected_preset_name in existing_presets else (existing_presets[0] if existing_presets else "")
        self.preset_var = tk.StringVar(value=init_preset)
        self.preset_combo = self._make_combo(row_p, self.preset_var, existing_presets, width=22)
        self.preset_combo.pack(side="left", padx=(0, 8))
        tk.Label(
            row_p,
            text="※右上角「保存」已直接生效；多方案切换先点「新增配置」",
            bg=t["surface"],
            fg=t["text_muted"],
            font=(FONT_FAMILY, 8),
        ).pack(side="left")

        btn_row = tk.Frame(c_prof.body, bg=t["surface"])
        btn_row.pack(fill="x")
        for lbl, cmd, sty in (
            ("加载配置", self._load_selected_preset, "primary"),
            ("新增配置", self._save_as_new_preset, "chip"),
            ("保存覆盖", self._overwrite_selected_preset, "chip"),
            ("修改名称", self._rename_selected_preset, "ghost"),
            ("删除配置", self._delete_selected_preset, "ghost"),
        ):
            RoundedButton(btn_row, lbl, cmd, self.icons, t, style=sty, width=88, height=30).pack(side="left", padx=(0, 7))

        # 5. Emulator Connection
        c4 = SectionCard(page, "模拟器连接", self.icons, t, tooltip="留空将自动发现本机雷电/MuMu/夜神/BlueStacks及任意渠道安装包，无需手动配置端口。")
        c4.pack(fill="x", pady=(0, 10))
        erow = tk.Frame(c4.body, bg=t["surface"])
        erow.pack(fill="x", pady=(0, 6))
        tk.Label(erow, text="模拟器目录(留空=自动):", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(6, 6))
        self._make_entry(erow, self._get_str_var("emulator.ldplayer_dir", emu["ldplayer_dir"]), width=38).pack(side="left", fill="x", expand=True)
        c4.register_toggle(
            CircleToggle(c4.body, "游戏未在前台时自动切回 / 启动游戏（若需边开其他App请关闭此项）", self._get_bool_var("emulator.auto_launch_game", emu["auto_launch_game"]), self.icons, t)
        ).pack(anchor="w", padx=6)

        self._build_parrot_cards(page, {"verify", "settings"})

    # ==================== TAB 8: 历史 (Execution Audit History) ====================


    # ==================== 扩展模块与预留配置卡片 (按功能域分发进各页) ====================

    def _build_parrot_cards(self, page, sections, parents=None) -> None:
        """按功能域渲染扩展与预留模块卡片；未实现模块以琥珀色高亮卡片与醒目「未实现」徽章区分。"""
        parents = parents or {}
        t = self.theme
        cfg = self.cfg
        par = cfg.get("parrot", {}) if isinstance(cfg.get("parrot"), dict) else {}

        def sub(name):
            v = par.get(name, {})
            return v if isinstance(v, dict) else {}

        def card(title, tooltip="", parent=None, status_badge="", unimplemented=False):
            if parent is not None:
                from types import SimpleNamespace
                if unimplemented:
                    box = tk.Frame(
                        parent.body,
                        bg=t["unimpl_bg"],
                        highlightbackground=t["unimpl_border"],
                        highlightthickness=1,
                        padx=8,
                        pady=6,
                    )
                    box.pack(fill="x", padx=4, pady=(8, 4))
                    hdr = tk.Frame(box, bg=t["unimpl_bg"])
                    hdr.pack(fill="x", pady=(0, 4))
                    tk.Label(hdr, text=title, bg=t["unimpl_bg"], fg=t["text_sub"], font=(FONT_FAMILY, 9, "bold")).pack(side="left")
                    tk.Label(
                        hdr,
                        text=f" {status_badge or '未实现'} ",
                        bg=t["unimpl_badge_bg"],
                        fg=t["unimpl_badge_fg"],
                        font=(FONT_FAMILY, 7, "bold"),
                        padx=3,
                    ).pack(side="left", padx=(6, 4))
                    tk.Label(hdr, text="仅保存配置 · 暂不执行", bg=t["unimpl_bg"], fg=t["unimpl_bar"], font=(FONT_FAMILY, 8)).pack(side="left")
                    return SimpleNamespace(body=box, register_toggle=parent.register_toggle, card_bg=t["unimpl_bg"], unimplemented=True)
                hdr = tk.Frame(parent.body, bg=t["surface"])
                hdr.pack(fill="x", padx=8, pady=(8, 2))
                tk.Label(hdr, text=title, bg=t["surface"], fg=t["text"], font=(FONT_FAMILY, 9, "bold")).pack(side="left")
                if status_badge:
                    is_u = ("未实现" in status_badge)
                    b_bg = t["unimpl_badge_bg"] if is_u else t["partial_badge_bg"]
                    b_fg = t["unimpl_badge_fg"] if is_u else t["partial_badge_fg"]
                    tk.Label(hdr, text=f" {status_badge} ", bg=b_bg, fg=b_fg, font=(FONT_FAMILY, 7, "bold"), padx=3).pack(side="left", padx=(6, 0))
                return SimpleNamespace(body=parent.body, register_toggle=parent.register_toggle, card_bg=t["surface"], unimplemented=False)
            c = SectionCard(page, title, self.icons, t, tooltip=tooltip, status_badge=status_badge, unimplemented=unimplemented)
            c.pack(fill="x", pady=(0, 10))
            return c

        def note(c, text, danger=False):
            self._make_note(c.body, text, danger=danger, unimpl=bool(getattr(c, "unimplemented", False))).pack(fill="x", padx=6, pady=(2, 4))

        def checks(c, items, cols=3):
            bg_c = getattr(c, "card_bg", t["surface"])
            g = self._make_grid(c.body, cols, bg_c)
            for i, it in enumerate(items):
                if len(it) == 4:
                    key, label, default, badge = it
                else:
                    key, label, default = it
                    badge = ""
                self._add_circle(g, c, key, label, bool(default), i // cols, i % cols, badge=badge)
            return g

        def _inline_pill(row, bg_c, badge: str) -> None:
            if not badge:
                return
            is_u = ("未实现" in badge)
            b_bg = t["unimpl_badge_bg"] if is_u else t["partial_badge_bg"]
            b_fg = t["unimpl_badge_fg"] if is_u else t["partial_badge_fg"]
            tk.Label(row, text=badge, bg=b_bg, fg=b_fg, font=(FONT_FAMILY, 7, "bold"), padx=4).pack(side="left", padx=(5, 0))

        def combo_row(c, label, key, default, values, width=26, badge=""):
            bg_c = getattr(c, "card_bg", t["surface"])
            row = tk.Frame(c.body, bg=bg_c)
            row.pack(fill="x", padx=6, pady=3)
            tk.Label(row, text=label, bg=bg_c, fg=t["text_sub"] if (badge or getattr(c, "unimplemented", False)) else t["text"], font=(FONT_FAMILY, 9)).pack(side="left")
            self._make_combo(row, self._get_str_var(key, str(default)), values, width=width).pack(side="left", padx=(6, 0))
            _inline_pill(row, bg_c, badge)

        def entry_row(c, label, key, default, width=28, badge=""):
            bg_c = getattr(c, "card_bg", t["surface"])
            row = tk.Frame(c.body, bg=bg_c)
            row.pack(fill="x", padx=6, pady=3)
            tk.Label(row, text=label, bg=bg_c, fg=t["text_sub"] if (badge or getattr(c, "unimplemented", False)) else t["text"], font=(FONT_FAMILY, 9)).pack(side="left")
            self._make_entry(row, self._get_str_var(key, str(default)), width=width).pack(side="left", padx=(6, 0))
            _inline_pill(row, bg_c, badge)

        def spin_row(c, label, key, default, lo, hi, badge=""):
            bg_c = getattr(c, "card_bg", t["surface"])
            row = tk.Frame(c.body, bg=bg_c)
            row.pack(fill="x", padx=6, pady=3)
            tk.Label(row, text=label, bg=bg_c, fg=t["text_sub"] if (badge or getattr(c, "unimplemented", False)) else t["text"], font=(FONT_FAMILY, 9)).pack(side="left")
            self._make_spin(row, self._get_int_var(key, int(default)), lo, hi, width=7).pack(side="left", padx=(6, 0))
            _inline_pill(row, bg_c, badge)

        if "verify" in sections:
            v = sub("verify")
            c = card("渠道维护与扩展工具", "渠道登录组件清理、云手机存储清理等辅助工具（预留）。", unimplemented=True)
            checks(c, [
                ("parrot.verify.uninstall_hms", "卸载华为登录插件 (HMS)", v.get("uninstall_hms", False)),
                ("parrot.verify.uninstall_oppo", "卸载OPPO登录插件 (移动服务)", v.get("uninstall_oppo", False)),
                ("parrot.verify.uninstall_honor", "卸载荣耀登录插件 (基础服务)", v.get("uninstall_honor", False)),
                ("parrot.verify.clear_storage_cloud", "清理存储空间数据 (云手机)", v.get("clear_storage_cloud", False)),
                ("parrot.verify.authorize_channel_install", "渠道服游戏中心授权安装未知应用", v.get("authorize_channel_install", False)),
                ("parrot.verify.clear_screenshots", "清理全部功能截图 (请在作战台使用)", v.get("clear_screenshots", False)),
            ], cols=2)
            note(c, "说明：配置模板切换请在上方「多方案模板管理」使用，清理截图请在「作战台」点击对应按钮。")

        if "weekend" in sections:
            wk = sub("weekend_detail")
            c = card("周末活动细分目标", parent=parents.get("weekend"), unimplemented=True)
            bg_c = getattr(c, "card_bg", t["surface"])
            race_goals = ["完成4个任务后结束任务", "完成5个任务后结束（含第一名）", "跑25局进排行榜后结束任务", "跑25局以上并且拿到第一名后结束"]
            paired_specs = [
                ("parrot.weekend_detail.luandou_enabled", "忍界乱斗", wk.get("luandou_enabled", True),
                 "parrot.weekend_detail.luandou_goal", wk.get("luandou_goal", "获取3个普通积分箱子后结束任务"),
                 ["获取3个普通积分箱子后结束任务"] + [f"每日排行积分{n}+后结束任务" for n in (400, 500, 600, 700)]),
                ("parrot.weekend_detail.tongping_enabled", "同屏竞速", wk.get("tongping_enabled", True),
                 "parrot.weekend_detail.tongping_goal", wk.get("tongping_goal", race_goals[0]), race_goals),
                ("parrot.weekend_detail.duoren_enabled", "多人竞速", wk.get("duoren_enabled", True),
                 "parrot.weekend_detail.duoren_goal", wk.get("duoren_goal", race_goals[0]), race_goals),
                ("parrot.weekend_detail.guangying_enabled", "光影忍法帖", wk.get("guangying_enabled", True),
                 "parrot.weekend_detail.guangying_goal", wk.get("guangying_goal", "完成5个每日任务后结束任务"),
                 ["完成5个每日任务后结束任务"] + [f"获得{n}积分后结束任务" for n in (30, 40, 50, 60)]),
            ]
            pair_grid = tk.Frame(c.body, bg=bg_c)
            pair_grid.pack(fill="x", padx=4, pady=(2, 2))
            for r_idx, (en_k, lbl, en_def, g_k, g_def, g_vals) in enumerate(paired_specs):
                self._add_circle(pair_grid, c, en_k, lbl, bool(en_def), r_idx, 0, padx=(4, 12), pady=4)
                self._make_combo(pair_grid, self._get_str_var(g_k, str(g_def)), g_vals, width=33).grid(
                    row=r_idx, column=1, sticky="w", padx=(0, 4), pady=3
                )
            checks(c, [
                ("parrot.weekend_detail.weituo_enabled", "忍者委托（仅领取奖励）", wk.get("weituo_enabled", True)),
                ("parrot.weekend_detail.taofa_guizu_enabled", "讨伐鬼族（自开房间）", wk.get("taofa_guizu_enabled", True)),
            ], cols=2)
            note(c, "说明：上方周末活动总开关已支持通用领奖与基础打局；此处按具体玩法设定积分目标暂未实现。")

        if "workshop" in sections:
            ws = sub("workshop")
            c = card("创意工坊扩展项", parent=parents.get("workshop"))
            checks(c, [
                ("parrot.workshop.challenge_10_enabled", "工坊挑战-跑10局（等待官方再次开放）", ws.get("challenge_10_enabled", False), "未实现"),
            ], cols=1)

        if "snow" in sections:
            snow = sub("snow_detail")
            par_cfg = cfg.get("parity", {}) if isinstance(cfg.get("parity"), dict) else {}
            snow_p = par_cfg.get("snow_realm_daily", {}) if isinstance(par_cfg.get("snow_realm_daily"), dict) else {}
            p_snow = parents.get("snow")
            snow_body = p_snow.body if p_snow is not None else card("雪落忍界（能拿狂雪头像）").body
            snow_reg = p_snow.register_toggle if p_snow is not None else (lambda w: w)

            # 第1行：多人模式每日任务 + 限时下拉
            r_multi = tk.Frame(snow_body, bg=t["surface"])
            r_multi.pack(fill="x", padx=6, pady=(2, 4))
            saved_modes = snow_p.get("modes") if "modes" in snow_p and isinstance(snow_p.get("modes"), list) else ["multi", "single"]
            v_multi = self._get_bool_var("parity.snow_realm_daily.mode_multi", "multi" in saved_modes)
            snow_reg(CircleToggle(r_multi, "多人模式每日任务", v_multi, self.icons, t)).pack(side="left", padx=(0, 8))
            v_mlim = self._get_str_var("parrot.snow_detail.multi_limit", str(snow.get("multi_limit", "限时90分钟")))
            self._make_combo(
                r_multi, v_mlim,
                [f"限时{n}分钟" for n in (10, 20, 30, 40, 50, 60, 70, 80, 90, 120, 150, 180)],
                width=12,
            ).pack(side="left")

            # 第2行：单人模式 + 方式下拉
            r_single = tk.Frame(snow_body, bg=t["surface"])
            r_single.pack(fill="x", padx=6, pady=(0, 6))
            v_single = self._get_bool_var("parity.snow_realm_daily.mode_single", "single" in saved_modes)
            snow_reg(CircleToggle(r_single, "单人模式", v_single, self.icons, t)).pack(side="left", padx=(0, 8))
            v_smode = self._get_str_var("parrot.snow_detail.single_mode", str(snow.get("single_mode", "完成每日任务")))
            self._make_combo(
                r_single, v_smode,
                ["完成每日任务", "闯关拿狂雪头像（一键挂机）"],
                width=24,
            ).pack(side="left")

            tk.Label(
                snow_body,
                text="打BOSS的时候比较卡，低配设备(云机/轻薄本)需要多观察挂机情况，避免卡死或闪退，特别是【周五六日深渊家族战】期间多观察",
                bg=t["surface"], fg="#D93025", font=(FONT_FAMILY, 8), wraplength=540, justify="left", anchor="w",
            ).pack(fill="x", padx=10, pady=(2, 2))
            tk.Label(
                snow_body,
                text="※多人模式一定要带上煌昼，否则可能做不了每日任务",
                bg=t["surface"], fg="#1A56DB", font=(FONT_FAMILY, 8), anchor="w",
            ).pack(fill="x", padx=10, pady=(0, 4))

        if "rotating" in sections:
            rot = sub("assembly_rotating")
            rot_detail = sub("rotating_detail")
            rotating_specs = [
                ("谁是大萌家", [("daily_task", "每日任务"), ("infinite", "无限打（仅限成就任务）")], [],
                 "每日 9:00-22:00 开放；周五至周日不建议开启无限打，避免影响深渊与家族战。"),
                ("棋道争锋", [("daily_task", "每日任务"), ("infinite", "无限打（仅限成就任务）")], [],
                 "每日 11:00-14:00、18:00-21:00 开放；周五至周日不建议开启无限打。"),
                ("桌球忍者", [], [], "完成桌球忍者每日任务后自动停止。"),
                ("骑乐无穷", [("daily_task", "完成每日任务"), ("infinite_duel", "无限对决模式（成就任务）")], [],
                 "无限对决每日 11:00-14:00、18:00-21:00 开放；低配设备可能难以达成高连击分数。"),
                ("万川修行", [("daily_task", "完成每日任务"), ("infinite", "无限打（成就任务）")], [],
                 "开启后将重置关卡并切至凌云峰；周五至周日不建议开启无限打。"),
                ("乐斗超级忍", [("daily_task", "完成每日任务"), ("infinite", "无限打（成就/分数任务）")],
                 [("daily_limit", "每日任务限时:", "限时90分钟",
                   [f"限时{n}分钟" for n in (50, 60, 70, 80, 90, 120, 180)] + ["不限时做完任务为止"])],
                 "每日 10:00-14:00、18:00-22:00 开放；分数奖励耗时较长，建议提前挂机。"),
                ("寻宝大冒险", [("daily_task", "完成每日任务"), ("infinite", "无限打（成就/资产奖励）"),
                                ("discard_enabled", "丢弃低品质战利品")],
                 [("hangup_mode", "挂机方式:", "速刷5层（低配装备+快速进门+跳过BOSS）",
                   ["速刷5层（低配装备+快速进门+跳过BOSS）", "扫荡5层（高级装备+全图挖掘+压制BOSS）"]),
                  ("discard_quality", "丢弃品质:", "绿",
                   ["白", "白+绿", "白+绿+蓝", "白+绿+蓝+紫"])],
                 "仅支持前 5 层，请先确认配置能安全打通第 5 层并撤离。"),
                ("情报模拟战", [("daily_task", "完成每日任务"), ("infinite", "无限打（成就/分数任务）")], [],
                 "每日 10:00-14:00、18:00-22:00 开放；周五至周日不建议开启无限打。"),
                ("须弥幻境", [("daily_task", "每日任务")],
                 [("daily_mode", "每日任务方式:", "完成所有任务",
                   ["完成所有任务", "做除大千伤害外任务（无1勾忍宗小号）"])],
                 "需先手动为队伍 1/2 配好出战忍者；每日任务按参战次数结算。"),
            ]
            for mod_name, mod_checks, mod_combos, mod_note in rotating_specs:
                master_var = self._get_bool_var(f"parrot.assembly_rotating.{mod_name}", bool(rot.get(mod_name, False)))
                mc = SectionCard(
                    page,
                    mod_name,
                    self.icons,
                    t,
                    master_var=master_var,
                    tooltip="该轮换活动自动化暂未实现，勾选仅保存配置，不会触发游戏操作。",
                    unimplemented=True,
                )
                mc.pack(fill="x", pady=(0, 10))
                detail = rot_detail.get(mod_name, {}) if isinstance(rot_detail.get(mod_name), dict) else {}
                if mod_checks:
                    checks(mc, [(f"parrot.rotating_detail.{mod_name}.{field}", label, detail.get(field, False))
                                for field, label in mod_checks], cols=2)
                for field, label, default, values in mod_combos:
                    combo_row(mc, label, f"parrot.rotating_detail.{mod_name}.{field}", detail.get(field, default), values, width=40)
                note(mc, mod_note)

        if "duel" in sections:
            du = sub("duel")
            c = card("竞技场扩展参数", parent=parents.get("arena"), unimplemented=True)
            jp_row = tk.Frame(c.body, bg=c.body.cget("bg"))
            jp_row.pack(fill="x", pady=(2, 2))
            tk.Label(jp_row, text="跳跃间隔(ms):", bg=jp_row.cget("bg"), fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(6, 4))
            for i in range(1, 5):
                self._make_spin(
                    jp_row,
                    self._get_int_var(f"parrot.duel.jump_interval_{i}", int(du.get(f"jump_interval_{i}", (400, 400, 2300, 0)[i - 1]))),
                    0, 5000, 100, 5,
                ).pack(side="left", padx=2)
            tk.Label(jp_row, text="第二接力槽:", bg=jp_row.cget("bg"), fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(10, 4))
            self._make_combo(
                jp_row,
                self._get_str_var("parrot.duel.relay_second", str(du.get("relay_second", "无"))),
                ["无", "位置1", "位置2"],
                width=6,
            ).pack(side="left")

            par_cfg = cfg.get("parity", {}) if isinstance(cfg.get("parity"), dict) else {}
            js = par_cfg.get("juesheng_xialu", {}) if isinstance(par_cfg.get("juesheng_xialu"), dict) else {}
            c = card("决胜狭路", "决斗场限时玩法（每日 10:00-14:00、18:00-22:00 开放），支持进场巡检与基础自动战斗。", status_badge="待实机验证")
            checks(c, [
                ("parity.juesheng_xialu.enabled", "启用决胜狭路每日任务", js.get("enabled", False)),
                ("parity.juesheng_xialu.auto_combat", "自动战斗（高段位慎用）", js.get("auto_combat", False)),
            ], cols=2)
            spin_row(c, "单次最多局数:", "parity.juesheng_xialu.max_matches", js.get("max_matches", 1), 1, 10)
            spin_row(c, "单局最长秒数:", "parity.juesheng_xialu.max_run_seconds", js.get("max_run_seconds", 180), 30, 600)
            note(c, "每日 10:00-14:00、18:00-22:00 开放，练度偏低的账号建议手动完成。")

            c = card("武道大会")
            checks(c, [
                ("parrot.duel.wudao_dahui", "武道大会", du.get("wudao_dahui", False)),
                ("parrot.duel.wudao_points", "武道会积分赛", du.get("wudao_points", False)),
                ("parrot.duel.wudao_guess", "武道会竞猜", du.get("wudao_guess", True)),
                ("parrot.duel.wudao_claim_rewards", "领取参赛奖励和头像", du.get("wudao_claim_rewards", True)),
                ("parrot.duel.wudao_guess_screenshot", "竞猜奖励截图", du.get("wudao_guess_screenshot", False)),
            ], cols=2)
            note(c, "支持天枢/天璇/天玑/天权四组（积分赛、淘汰赛跟风投票、获胜礼盒领奖与奖励截图，24h托管自动按北京时间窗口执行）；积分赛会影响真人积分。")

        if "clan_abyss" in sections:
            cl = sub("clan")
            c = card("深渊卡牌装备", parent=parents.get("abyss"), status_badge="部分实现")
            checks(c, [
                ("parrot.clan.card_pct_enabled", "装备百分比伤害卡牌", cl.get("card_pct_enabled", True)),
                ("parrot.clan.card_normal_enabled", "装备普通卡牌", cl.get("card_normal_enabled", True)),
            ], cols=2)
            times = [f"20:{m:02d}后" for m in range(0, 60, 5)]
            combo_row(c, "百分比卡牌装备时间:", "parrot.clan.card_pct_time", cl.get("card_pct_time", "20:35后"), times, width=14)
            combo_row(c, "普通卡牌装备时间:", "parrot.clan.card_normal_time", cl.get("card_normal_time", "20:15后"), times, width=14)
            combo_row(c, "BOSS 血条装备时机:", "parrot.clan.boss_hp_timing", cl.get("boss_hp_timing", "满血才装备"),
                      ["满血才装备"] + [f">={n}%血条才装备" for n in (70, 60, 50, 40, 30, 20, 10)], width=20)
            combo_row(c, "扔卡牌时机:", "parrot.clan.throw_timing", cl.get("throw_timing", "开局就扔"),
                      ["开局就扔", "忍术开完后再扔"], width=18, badge="未实现")
            combo_row(c, "卡牌装备方式:", "parrot.clan.equip_method", cl.get("equip_method", "逐张卡牌装备(装备过程耗费6秒)"),
                      ["逐张卡牌装备(装备过程耗费6秒)", "一键装配(请提前把废弃的卡牌上锁)"], width=34, badge="一键已实现")
            note(c, "说明：已实现深渊进房、防卡房退出、卡牌时机判定与一键装配；逐张装备与战中手动扔卡暂未实现。")

        if "clan_war" in sections:
            cl = sub("clan")
            c = card("家族战扩展项", parent=parents.get("family"))
            checks(c, [
                ("parrot.clan.chest_screenshot", "箱子奖励截图", cl.get("chest_screenshot", True), "未实现"),
            ], cols=2)

            c = card("拯救神木 · 分段跑法", parent=parents.get("family"), status_badge="单局验证")
            note(c, "先打开神木备战页，保持雷电可见。点下方按钮，待就绪后手动点游戏内的挑战。建议三段跳，不接力。")
            row = tk.Frame(c.body, bg=t["surface"])
            row.pack(fill="x", padx=8, pady=4)
            self._tree_start = tk.Button(row, text="验证神木跑法", command=self._tree_trial,
                                         bg=t["accent"], fg="white", relief="flat", padx=10)
            self._tree_start.pack(side="left")
            self._tree_stop = tk.Button(row, text="停止验证", state="disabled", relief="flat",
                                        command=lambda: self._route_verify_stop_event.set())
            self._tree_stop.pack(side="left", padx=8)
            self._tree_status = tk.Label(c.body, text="草稿 · 目标为单局 120 个，不会自动刷取",
                                         bg=t["surface"], fg=t["text_sub"], wraplength=490,
                                         justify="left", anchor="w")
            self._tree_status.pack(fill="x", padx=8, pady=3)
            c = card("备战SSS（自动刷取）", parent=parents.get("family"), unimplemented=True)
            checks(c, [("parrot.clan.prep_sss", "启用备战SSS独立刷取（开启后仅执行此项）", cl.get("prep_sss", False))], cols=1)
            combo_row(c, "目标任务:", "parrot.clan.prep_sss_task", cl.get("prep_sss_task", "拯救神木[三段跳忍者]"),
                      ["拯救神木[三段跳忍者]", "守护春日祭[三段跳忍者+非卡屏主武器(忍刀雷顿)]",
                       "西瓜[血影雷枭水鹤隼白+大范围主武/连携+肉装]", "收集礼带[三段跳忍者+忍刀]",
                       "消灭河豚[三段跳忍者+主巨阙(大剑)+剑豪/刀鞘]"], width=48)
            spin_row(c, "任务限时(分钟):", "parrot.clan.prep_sss_limit_minutes", cl.get("prep_sss_limit_minutes", 240), 1, 1440)
            note(c, "说明：备战SSS对帧率与按键精度要求高，切勿携带卡屏武器；完成后需手动领取忍阶奖励。")

            c = card("家族联赛", parent=parents.get("family"), status_badge="部分实现")
            checks(c, [
                ("parrot.clan.clan_league", "家族联赛基础巡检", cl.get("clan_league", False), "待验证"),
                ("parrot.clan.league_chest_screenshot", "联赛箱子奖励截图", cl.get("league_chest_screenshot", True), "未实现"),
                ("parrot.clan.league_team_chest", "联赛混团本参战箱子", cl.get("league_team_chest", True), "未实现"),
            ], cols=2)
            note(c, "说明：同时勾选家族对战与家族联赛时将自动判断当前开放赛事。")

        if "settings" in sections:
            st = sub("settings")
            c = card("自定义执行顺序与扩展设置", "支持按需重排每日模块执行顺序；模拟器侧物理按键控制与悬浮窗暂未实现。", status_badge="部分实现")
            keys = ["音量-键", "音量+键", "后退键△", "Home键○", "多任务键□"]
            combo_row(c, "暂停快捷键:", "parrot.settings.pause_key", st.get("pause_key", "音量-键"), keys, width=16, badge="未实现")
            combo_row(c, "继续快捷键:", "parrot.settings.resume_key", st.get("resume_key", "音量+键"), keys, width=16, badge="未实现")
            combo_row(c, "版本回退:", "parrot.settings.version_rollback", st.get("version_rollback", ""),
                      [""] + [f"6.1.{n}" for n in range(315, 320)], width=16, badge="未实现")
            combo_row(c, "地区挂机时长预设:", "parrot.settings.region_hangup_duration", st.get("region_hangup_duration", "30分钟"),
                      [f"{n}分钟" for n in (30, 40, 50, 60, 90)], width=14, badge="未实现")
            checks(c, [
                ("parrot.settings.data_stats_overlay", "数据统计悬浮窗", st.get("data_stats_overlay", True), "未实现"),
                ("parrot.settings.execution_order_enabled", "启用自定义执行顺序", st.get("execution_order_enabled", False)),
            ], cols=2)
            _order_val = st.get("execution_order") or []
            entry_row(c, "执行顺序(逗号分隔):", "parrot.settings.execution_order_text",
                      ",".join(_order_val) if isinstance(_order_val, list) else str(_order_val), width=56)
            note(c, "说明：勾选「启用自定义执行顺序」后按上方列表重排（支持中文模块名或 task_id，逗号分隔），未列出的模块自动排在后面；不勾选则按默认优化顺序执行。")

            sq = sub("squad_extra")
            c = card("小队预设扩展位置", "常用 6 项小队预设已在上方实现；以下活动专属小队位暂未实现。", unimplemented=True)
            for name in ("逆袭悬赏位置", "武道会位置", "深渊军团位置", "雪落忍界位置", "藏宝图位置", "决胜狭路位置"):
                item = sq.get(name, {}) if isinstance(sq.get(name), dict) else {}
                row = tk.Frame(c.body, bg=c.card_bg)
                row.pack(fill="x", padx=6, pady=2)
                self._add_circle(row, c, f"parrot.squad_extra.{name}.enabled", name, bool(item.get("enabled", False)), 0, 0)
                self._make_spin(row, self._get_int_var(f"parrot.squad_extra.{name}.slot", int(item.get("slot", 1))), 1, 9, width=4).grid(row=0, column=1, padx=(6, 0))

            rl = sub("relay_extra")
            c = card("忍者接力扩展位置", "悬赏/竞技场/地区/海音接力已在上方实现；以下玩法独立接力位暂未实现。", unimplemented=True)
            for name in ("深渊挑战接力", "异鬼活动接力", "逆袭悬赏接力", "首领BOSS接力", "家族BOSS接力", "师徒BOSS接力", "深渊军团接力", "幽狱永镇接力", "拟态特训接力", "天权演武接力", "海音长鸣接力", "镜界百器暗镜接力", "藏宝图接力", "雪落忍界接力"):
                item = rl.get(name, {}) if isinstance(rl.get(name), dict) else {}
                row = tk.Frame(c.body, bg=c.card_bg)
                row.pack(fill="x", padx=6, pady=2)
                self._add_circle(row, c, f"parrot.relay_extra.{name}.enabled", name, bool(item.get("enabled", False)), 0, 0)
                self._make_combo(row, self._get_str_var(f"parrot.relay_extra.{name}.slot1", str(item.get("slot1", "位置1"))),
                                 ["位置1", "位置2", "位置3"], width=9).grid(row=0, column=1, padx=(6, 0))
                self._make_combo(row, self._get_str_var(f"parrot.relay_extra.{name}.slot2", str(item.get("slot2", "无"))),
                                 ["无", "位置1", "位置2"], width=9).grid(row=0, column=2, padx=(6, 0))

        if "parity_abyss" in sections:
            par_cfg = cfg.get("parity", {}) if isinstance(cfg.get("parity"), dict) else {}
            aby = par_cfg.get("abyss_card_timing", {}) if isinstance(par_cfg.get("abyss_card_timing"), dict) else {}
            c = card("深渊卡牌装备时机", parent=parents.get("abyss"))
            checks(c, [("parity.abyss_card_timing.enabled", "启用时机判定（装配在家族深渊流程生效）", aby.get("enabled", False))], cols=2)
            combo_row(c, "装备时机:", "parity.abyss_card_timing.timing_label",
                      {"boss": "BOSS出现时", "immediate": "开局立即", "delay": "延迟后", "never": "不装备"}.get(str(aby.get("timing", "boss")), "BOSS出现时"),
                      ["BOSS出现时", "开局立即", "延迟后", "不装备"], width=16)
            spin_row(c, "延迟秒数:", "parity.abyss_card_timing.delay_seconds", aby.get("delay_seconds", 0), 0, 600)

    def _build_page_history(self) -> None:
        t = self.theme
        box = tk.Frame(self.page_host, bg=t["bg"])
        self._pages["history"] = box

        card = SectionCard(box, "历史操作与战果明细", self.icons, t, tooltip="完整记录每次日常执行的耗时、完成/部分/跳过/异常项及饭团/忍币/勾玉资源变化，随时可回溯核对。")
        card.pack(fill="both", expand=True)

        bar = tk.Frame(card.body, bg=t["surface"])
        bar.pack(fill="x", pady=(0, 8))
        RoundedButton(bar, "🔄 刷新记录", self._refresh_history_view, self.icons, t, style="primary", width=98, height=28).pack(side="left", padx=(0, 6))
        RoundedButton(bar, "📂 日志文件夹", self._open_log_folder, self.icons, t, style="ghost", width=106, height=28).pack(side="left", padx=(0, 6))
        RoundedButton(bar, "🖼 战果截图", self._open_rewards_folder, self.icons, t, style="ghost", width=98, height=28).pack(side="left")

        cols = ("time", "mode", "dur", "stats", "res")
        self.history_tree = ttk.Treeview(card.body, columns=cols, show="headings", height=9, style="Nmd.Treeview")
        for cid, heading, w, anc in (
            ("time", "执行时间", 132, "w"),
            ("mode", "模式", 82, "center"),
            ("dur", "耗时", 64, "center"),
            ("stats", "成/半/跳/错", 82, "center"),
            ("res", "资源快照变化", 230, "w"),
        ):
            self.history_tree.heading(cid, text=heading)
            self.history_tree.column(cid, width=w, anchor=anc)
        self.history_tree.pack(fill="x", pady=(0, 8))
        self.history_tree.bind("<<TreeviewSelect>>", self._on_history_select)

        self.history_detail = scrolledtext.ScrolledText(
            card.body,
            height=13,
            font=(FONT_FAMILY, 9),
            bg=t["surface_alt"],
            fg=t["text"],
            relief="flat",
            highlightbackground=t["border"],
            highlightthickness=1,
            state="disabled",
            padx=8,
            pady=6,
        )
        self.history_detail.pack(fill="both", expand=True)

    # ==================== VIEW: 单模块黑盒测试台 ====================
    # 注册表驱动：模块列表自动来自 list_module_specs()，新模块登记进
    # TASK_CLASSES 就自动出现在这里，不用再加一站式按钮。

    def _build_page_module_test(self) -> None:
        page = self._new_scroll_page("module_test")
        t = self.theme
        card = SectionCard(
            page, "单模块黑盒测试", self.icons, t,
            tooltip="勾选要测的模块（点行首方框或双击行），按勾选顺序逐个测并汇总汇报；不勾选则只测当前选中模块。离线检查不碰游戏，实机模式真实操作游戏。")
        card.pack(fill="x", pady=(0, 10))
        body = card.body

        top = tk.Frame(body, bg=t["surface"])
        top.pack(fill="x", pady=(0, 6))
        tk.Label(top, text="搜索", bg=t["surface"], fg=t["text"],
                 font=(FONT_FAMILY, 9)).pack(side="left", padx=(0, 4))
        self._test_search_var = tk.StringVar()
        search = tk.Entry(top, textvariable=self._test_search_var, width=22,
                          font=(FONT_FAMILY, 9), relief="flat",
                          highlightbackground=t["border"], highlightthickness=1)
        search.pack(side="left", padx=(0, 14))
        search.bind("<KeyRelease>", lambda _e: self._refresh_module_test_list())
        self._test_mode_var = tk.StringVar(value=self._test_mode_value)
        for value, label in (("inspect", "离线检查"), ("dry", "演练"), ("live", "实机测试")):
            tk.Radiobutton(top, text=label, value=value, variable=self._test_mode_var,
                           bg=t["surface"], fg=t["text"], font=(FONT_FAMILY, 9),
                           activebackground=t["surface"],
                           command=lambda: setattr(self, "_test_mode_value", self._test_mode_var.get())
                           ).pack(side="left", padx=2)

        list_wrap = tk.Frame(body, bg=t["surface"])
        list_wrap.pack(fill="x", pady=(0, 6))
        self._test_listbox = tk.Listbox(
            list_wrap, height=9, font=(FONT_FAMILY, 9), relief="flat",
            bg=t["surface_alt"], fg=t["text"], highlightbackground=t["border"],
            highlightthickness=1, activestyle="none")
        self._test_listbox.pack(side="left", fill="x", expand=True)
        sb = ttk.Scrollbar(list_wrap, orient="vertical", command=self._test_listbox.yview)
        sb.pack(side="right", fill="y")
        self._test_listbox.configure(yscrollcommand=sb.set)
        self._test_listbox.bind("<<ListboxSelect>>", self._on_module_test_select)
        self._test_listbox.bind("<Button-1>", self._on_module_test_click)
        self._test_listbox.bind("<Double-Button-1>", self._on_module_test_double_click)

        check_row = tk.Frame(body, bg=t["surface"])
        check_row.pack(fill="x", pady=(0, 6))
        RoundedButton(check_row, "全选", lambda: self._set_all_module_test_checked(True),
                      self.icons, t, style="ghost", width=76, height=26).pack(side="left", padx=(0, 6))
        RoundedButton(check_row, "清空", lambda: self._set_all_module_test_checked(False),
                      self.icons, t, style="ghost", width=76, height=26).pack(side="left", padx=(0, 6))
        RoundedButton(check_row, "勾选/取消当前", self._toggle_current_module_test_checked,
                      self.icons, t, style="ghost", width=116, height=26).pack(side="left", padx=(0, 10))
        self._test_checked_label = tk.Label(
            check_row, text="", bg=t["surface"], fg=t["text_sub"],
            font=(FONT_FAMILY, 8), anchor="w")
        self._test_checked_label.pack(side="left", fill="x", expand=True)

        self._test_expect_label = tk.Label(
            body, text="预期清单：", bg=t["surface"], fg=t["text_sub"],
            font=(FONT_FAMILY, 8), anchor="w", justify="left", wraplength=560)
        self._test_expect_label.pack(fill="x", pady=(0, 6))

        self._test_options_label = tk.Label(
            body, text="", bg=t["surface"], fg=t["text_sub"],
            font=(FONT_FAMILY, 8), anchor="w", justify="left", wraplength=560)
        self._test_options_label.pack(fill="x", pady=(0, 4))
        opt_head = tk.Frame(body, bg=t["surface"])
        opt_head.pack(fill="x", pady=(0, 3))
        tk.Label(opt_head, text="模块参数配置（临时生效，不改日常配置）",
                 bg=t["surface"], fg=t["text"], font=(FONT_FAMILY, 8, "bold")).pack(side="left")
        RoundedButton(opt_head, "恢复原选项", self._clear_module_test_overrides,
                      self.icons, t, style="ghost", width=88, height=24).pack(side="right")
        self._test_goto_front_btn = RoundedButton(
            opt_head, "↗ 去原设置页", self._goto_module_front_page,
            self.icons, t, style="chip", width=108, height=24)
        self._test_goto_front_btn.pack(side="right", padx=(0, 6))
        self._test_options_frame = tk.Frame(
            body, bg=t["surface_alt"], highlightbackground=t["border"],
            highlightthickness=1, padx=10, pady=8)
        self._test_options_frame.pack(fill="x", pady=(0, 2))
        self._test_overrides_overview = tk.Label(
            body, text="", bg=t["surface"], fg=t["accent"],
            font=(FONT_FAMILY, 8), anchor="w", justify="left", wraplength=560)
        self._test_overrides_overview.pack(fill="x", pady=(0, 6))
        self._test_options_rendered_for = ""

        exp_row = tk.Frame(body, bg=t["surface"])
        exp_row.pack(fill="x", pady=(0, 6))
        tk.Label(exp_row, text="我预期它应该", bg=t["surface"], fg=t["text"],
                 font=(FONT_FAMILY, 9)).pack(side="left", padx=(0, 4))
        self._test_expect_var = tk.StringVar()
        tk.Entry(exp_row, textvariable=self._test_expect_var, font=(FONT_FAMILY, 9),
                 relief="flat", highlightbackground=t["border"], highlightthickness=1
                 ).pack(side="left", fill="x", expand=True)

        btn_row = tk.Frame(body, bg=t["surface"])
        btn_row.pack(fill="x", pady=(0, 6))
        self.btn_test_run = RoundedButton(btn_row, "▶ 开始测试", self._start_module_test,
                                          self.icons, t, style="primary", width=104, height=30)
        self.btn_test_run.pack(side="left", padx=(0, 6))
        self.btn_test_stop = RoundedButton(btn_row, "■ 停止", self._stop_run,
                                           self.icons, t, style="ghost", width=76, height=30)
        self.btn_test_stop.pack(side="left", padx=(0, 6))
        self.btn_test_stop.set_state("disabled")
        RoundedButton(btn_row, "🩺 自检", self._run_doctor,
                      self.icons, t, style="ghost", width=76, height=30).pack(side="left", padx=(0, 6))
        RoundedButton(btn_row, "📋 复制报告", self._copy_module_test_report,
                      self.icons, t, style="ghost", width=104, height=30).pack(side="left", padx=(0, 14))
        RoundedButton(btn_row, "✓ 符合预期", lambda: self._judge_module_test("符合预期"),
                      self.icons, t, style="success", width=104, height=30).pack(side="left", padx=(0, 6))
        RoundedButton(btn_row, "✗ 不符合", lambda: self._judge_module_test("不符合"),
                      self.icons, t, style="ghost", width=88, height=30).pack(side="left")

        note_row = tk.Frame(body, bg=t["surface"])
        note_row.pack(fill="x", pady=(0, 6))
        tk.Label(note_row, text="判定备注", bg=t["surface"], fg=t["text"],
                 font=(FONT_FAMILY, 9)).pack(side="left", padx=(0, 4))
        self._test_note_var = tk.StringVar()
        tk.Entry(note_row, textvariable=self._test_note_var, font=(FONT_FAMILY, 9),
                 relief="flat", highlightbackground=t["border"], highlightthickness=1
                 ).pack(side="left", fill="x", expand=True)

        self._test_result = scrolledtext.ScrolledText(
            body, height=11, font=(FONT_FAMILY, 9), bg=t["surface_alt"], fg=t["text"],
            relief="flat", highlightbackground=t["border"], highlightthickness=1,
            state="disabled", padx=8, pady=6)
        self._test_result.pack(fill="both", expand=True)
        if self._test_report:
            self._show_module_test_text(format_report_text(self._test_report))
        self._refresh_module_test_list()

    # 徽章结论有效期：超过 7 天没复测视为过期（游戏更新/OCR 抽风都可能让旧结论失效）
    _TEST_BADGE_STALE_DAYS = 7

    def _module_test_badge_age_days(self, entry: dict):
        try:
            finished = datetime.fromisoformat(str(entry.get("finished_at", "")))
        except ValueError:
            return None
        return (datetime.now() - finished).total_seconds() / 86400

    def _module_test_badge(self, task_id: str, history: dict) -> str:
        # 运行期间显示本次状态（待测/运行中/本次结果），不拿上次的✓/✗冒充
        if task_id in self._test_live_status:
            return self._test_live_status[task_id]
        entry = history.get(task_id) or {}
        if not entry.get("verdict"):
            return "○ 未测"
        icon = {"pass": "✓", "fail": "✗", "error": "✗", "partial": "△",
                "skipped": "○", "todo": "△"}.get(entry["verdict"], "○")
        mode = {"inspect": "离线", "dry": "演练", "live": "实机"}.get(entry.get("mode", ""), "")
        judge = {"符合预期": " ·符合", "不符合": " ·不符合"}.get(entry.get("user_verdict", ""), "")
        # 徽章是「上次结论」不是永久保证：带日期，过期明说
        age = self._module_test_badge_age_days(entry)
        date = ""
        stale = ""
        if age is not None:
            try:
                date = " " + datetime.fromisoformat(
                    str(entry.get("finished_at", ""))).strftime("%m-%d")
            except ValueError:
                date = ""
            if age > self._TEST_BADGE_STALE_DAYS:
                # 过期：对号/叉号一律降为 ○，旧结论不再冒充当前状态
                icon = "○"
                stale = " 已失效"
        return f"{icon}{mode}{date}{stale}{judge}"

    def _refresh_module_test_list(self) -> None:
        if self.__dict__.get("_test_listbox") is None:
            return
        self._flush_module_test_entries()
        query = self._test_search_var.get().strip().lower()
        history = load_history(BASE_DIR, self.cfg)
        self._test_listbox.delete(0, "end")
        self._test_list_ids = []
        for spec in list_module_specs():
            if query and query not in spec["display_name"].lower() \
                    and query not in spec["task_id"].lower():
                continue
            alias = "（别名）" if spec["is_alias"] else ""
            box = "☑" if spec["task_id"] in self._test_checked_ids else "☐"
            self._test_listbox.insert(
                "end", f"{box} {self._module_test_badge(spec['task_id'], history)}  "
                       f"{spec['display_name']}{alias}  ·  {spec['task_id']}")
            self._test_list_ids.append(spec["task_id"])
            # 过期结论整行变灰：一眼看出这对号已经旧了
            entry = history.get(spec["task_id"]) or {}
            age = self._module_test_badge_age_days(entry) if entry.get("verdict") else None
            if (age is not None and age > self._TEST_BADGE_STALE_DAYS
                    and spec["task_id"] not in self._test_live_status):
                self._test_listbox.itemconfig(
                    "end", fg=self.theme.get("text_sub", "#888888"))
        if self._test_selected_id in self._test_list_ids:
            idx = self._test_list_ids.index(self._test_selected_id)
            self._test_listbox.selection_set(idx)
            self._test_listbox.see(idx)
        elif self._test_list_ids:
            self._test_listbox.selection_set(0)
            self._test_selected_id = self._test_list_ids[0]
        else:
            self._test_selected_id = ""
        self._update_module_test_expectations()
        self._update_module_test_checked_label()

    def _update_module_test_checked_label(self) -> None:
        if self.__dict__.get("_test_checked_label") is None:
            return
        n = len(self._test_checked_ids)
        if n:
            order = " → ".join(self._test_checked_ids)
            self._test_checked_label.configure(
                text=f"已勾选 {n} 个，按勾选顺序执行：{order}")
        else:
            self._test_checked_label.configure(
                text="未勾选：只测当前选中模块（点行首方框/双击行可勾选多个）")

    def _toggle_module_test_checked(self, task_id: str) -> None:
        if task_id in self._test_checked_ids:
            self._test_checked_ids.remove(task_id)
        else:
            self._test_checked_ids.append(task_id)
        self._refresh_module_test_list()

    def _toggle_current_module_test_checked(self) -> None:
        if self._test_selected_id:
            self._toggle_module_test_checked(self._test_selected_id)

    def _set_all_module_test_checked(self, checked: bool) -> None:
        # 全选只勾当前搜索结果里可见的模块，顺序为列表顺序；清空取消全部勾选
        if checked:
            for tid in self._test_list_ids:
                if tid not in self._test_checked_ids:
                    self._test_checked_ids.append(tid)
        else:
            self._test_checked_ids = []
        self._refresh_module_test_list()

    def _on_module_test_click(self, event) -> None:
        # 点行首方框区域切换勾选，其余位置正常选中查看
        if event.x <= 26:
            idx = self._test_listbox.nearest(event.y)
            if 0 <= idx < len(self._test_list_ids):
                self._flush_module_test_entries()
                self._test_option_committers = []
                self._test_options_rendered_for = ""
                self._test_selected_id = self._test_list_ids[idx]
                self._toggle_module_test_checked(self._test_list_ids[idx])
                return "break"
        return None

    def _on_module_test_double_click(self, event) -> None:
        # First click in the checkbox column already toggled it; a double
        # click there must not undo that first toggle on the second event.
        if event.x <= 26:
            return "break"
        idx = self._test_listbox.nearest(event.y)
        if 0 <= idx < len(self._test_list_ids):
            self._flush_module_test_entries()
            self._test_option_committers = []
            self._test_options_rendered_for = ""
            self._test_selected_id = self._test_list_ids[idx]
            self._toggle_module_test_checked(self._test_list_ids[idx])
        return "break"

    def _update_module_test_expectations(self) -> None:
        if self.__dict__.get("_test_expect_label") is None:
            return
        spec = next((s for s in list_module_specs()
                     if s["task_id"] == self._test_selected_id), None)
        if spec is None:
            self._test_expect_label.configure(text="预期清单：先选一个模块")
            self._render_module_test_options()
            self._update_module_test_options_summary()
            return
        lines = "\n".join(f"  · {e}" for e in spec["expectations"])
        self._test_expect_label.configure(
            text=f"预期清单（{spec['display_name']}）：\n{lines}")
        self._render_module_test_options()
        self._update_module_test_options_summary()


    def _goto_module_front_page(self) -> None:
        info = MODULE_FRONT_PAGE.get(self._test_selected_id)
        if info:
            self.sidebar.select(info[0])

    def _collect_ui_into_cfg(self, target_cfg: dict, strict: bool = True) -> dict:
        """将前页全部 UI 控件状态同步到目标配置字典；strict=False 时容忍数字框输入中的空值。"""
        def _vget(var, default=None):
            try:
                return var.get()
            except tk.TclError:
                if strict:
                    raise
                return default

        if "daily.village_trial.prio_0" in self.vars:
            target_cfg["daily"]["village_trial"]["resource_priority"] = [
                str(_vget(self.vars[f"daily.village_trial.prio_{i}"], "忍币")) for i in range(6)
            ]

        bounty_grades = [
            g for g in ("D", "C", "B", "A", "S", "SS+")
            if f"assembly.bounty.grade_{g}" in self.vars and bool(_vget(self.vars[f"assembly.bounty.grade_{g}"], False))
        ]
        if any(f"assembly.bounty.grade_{g}" in self.vars for g in ("D", "C", "B", "A", "S", "SS+")):
            target_cfg["assembly"]["bounty"]["target_grades"] = bounty_grades

        helper_grades = [
            g for g in ("D", "C", "B", "A", "S", "SS+")
            if f"assembly.bounty.helper_grade_{g}" in self.vars and bool(_vget(self.vars[f"assembly.bounty.helper_grade_{g}"], False))
        ]
        if any(f"assembly.bounty.helper_grade_{g}" in self.vars for g in ("D", "C", "B", "A", "S", "SS+")):
            target_cfg["assembly"]["bounty"]["helper_grades"] = helper_grades

        if "assembly.bounty.ss_plus_min_star_label" in self.vars and "assembly.bounty.ss_plus_max_star_label" in self.vars:
            def _star_of(var, fallback):
                txt = str(_vget(var, f"{fallback}星")).strip().rstrip("星")
                return min(6, max(1, int(txt))) if txt.isdigit() else fallback

            lo = _star_of(self.vars["assembly.bounty.ss_plus_min_star_label"], 1)
            hi = max(lo, _star_of(self.vars["assembly.bounty.ss_plus_max_star_label"], 5))
            target_cfg["assembly"]["bounty"]["ss_plus_min_star"] = lo
            target_cfg["assembly"]["bounty"]["ss_plus_max_star"] = hi
            target_cfg["assembly"]["bounty"]["ss_plus_allowed_stars"] = list(range(lo, hi + 1))

        for ev_multi in ("镜界百器", "天权演武", "海音长鸣"):
            prefix = f"region.seasonal_configs.{ev_multi}.diff_"
            if any(k.startswith(prefix) for k in self.vars):
                picked = [
                    d_lbl
                    for d_lbl in ("简单", "普通", "困难", "噩梦", "炼狱")
                    if f"{prefix}{d_lbl}" in self.vars and bool(_vget(self.vars[f"{prefix}{d_lbl}"], False))
                ]
                target_cfg.setdefault("region", {}).setdefault("seasonal_configs", {}).setdefault(ev_multi, {})["difficulties"] = picked

        if "parity.snow_realm_daily.mode_single" in self.vars or "parity.snow_realm_daily.mode_multi" in self.vars:
            modes = []
            if "parity.snow_realm_daily.mode_single" in self.vars and bool(_vget(self.vars["parity.snow_realm_daily.mode_single"], False)):
                modes.append("single")
            if "parity.snow_realm_daily.mode_multi" in self.vars and bool(_vget(self.vars["parity.snow_realm_daily.mode_multi"], False)):
                modes.append("multi")
            snow_dst = target_cfg.setdefault("parity", {}).setdefault("snow_realm_daily", {})
            snow_dst["modes"] = modes
            # 单一总开关驱动：开启「雪落忍界（能拿狂雪头像）」且勾选多人/单人时自动启用并开启自动战斗；关闭时保留原有配置不覆盖
            master_snow_on = bool(_vget(self.vars.get("assembly.snow_realm_event.enabled"), False)) if "assembly.snow_realm_event.enabled" in self.vars else bool(snow_dst.get("enabled", False))
            snow_dst["enabled"] = bool(master_snow_on and modes)
            if snow_dst["enabled"]:
                snow_dst["auto_combat"] = True
                snow_dst["max_matches_per_mode"] = max(10, int(snow_dst.get("max_matches_per_mode", 0) or 0))
            import re as _re
            mlim_s = str(_vget(self.vars.get("parrot.snow_detail.multi_limit"), "限时90分钟") or "限时90分钟")
            m_mlim = _re.search(r"(\d+)", mlim_s)
            if m_mlim:
                snow_dst["max_total_minutes"] = max(10, min(180, int(m_mlim.group(1))))
            elif "max_total_minutes" not in snow_dst:
                snow_dst["max_total_minutes"] = 90

        for k, var in self.vars.items():
            if (
                k.startswith("daily.village_trial.prio_")
                or k.startswith("assembly.bounty.grade_")
                or k.startswith("assembly.bounty.helper_grade_")
                or k in ("assembly.bounty.ss_plus_min_star_label", "assembly.bounty.ss_plus_max_star_label")
                or ".diff_" in k
                or k in ("parity.snow_realm_daily.mode_single", "parity.snow_realm_daily.mode_multi")
            ):
                continue
            val = _vget(var, None)
            if val is None and not strict:
                continue
            if k == "daily.battlepass_mode_label":
                target_cfg["daily"]["battlepass_mode"] = "all" if "所有" in str(val) else "daily_only"
                continue
            if k == "daily.beast_patrol.location_label":
                s_loc = str(val).strip()
                target_cfg["daily"]["beast_patrol"]["location"] = s_loc.split(" ", 1)[0] if s_loc else "忍村"
                continue
            if k == "assembly.bounty.team_mode_label":
                s = str(val)
                target_cfg["assembly"]["bounty"]["team_mode"] = "create_room" if ("创建" in s or "开房" in s) else "quick_join"
                continue
            if k == "daily.daily_silver_key_policy_label":
                sp_map = {"仅免费": "free_only", "免费|4000": "free_4000", "免费|4000|8000": "free_4000_8000"}
                target_cfg["daily"]["daily_silver_key_policy"] = sp_map.get(str(val), "free_only")
                continue
            if k == "daily.limit_shop_ss_scroll_count_label":
                s = str(val)
                target_cfg["daily"]["limit_shop_ss_scroll_count"] = 1 if ("仅换1次" in s or s.strip() == "1") else 2
                continue
            if k == "daily.mystery_shop.max_buy_per_slot_label":
                s_lim = str(val or "").strip()
                if "默认" in s_lim or "全买" in s_lim:
                    target_cfg["daily"]["mystery_shop"]["max_buy_per_slot"] = 0
                else:
                    import re as _re_lim
                    m_lim = _re_lim.search(r"(\d+)", s_lim)
                    target_cfg["daily"]["mystery_shop"]["max_buy_per_slot"] = int(m_lim.group(1)) if m_lim else 0
                continue
            if k == "safety.speed_profile_label":
                spd_map = {"极速(高配电脑)": "fast", "标准(推荐·流畅)": "normal", "稳健(低配/云机)": "safe"}
                target_cfg["safety"]["speed_profile"] = spd_map.get(str(val), "normal")
                continue
            if k == "safety.ocr_backend_label":
                ocr_map = {"自动(优先RapidOCR)": "auto", "RapidOCR(高精度)": "rapidocr", "WinRT(系统原生)": "winrt"}
                target_cfg["safety"]["ocr_backend"] = ocr_map.get(str(val), "auto")
                continue
            if k == "parity.abyss_card_timing.timing_label":
                t_map = {"BOSS出现时": "boss", "开局立即": "immediate", "延迟后": "delay", "不装备": "never"}
                target_cfg.setdefault("parity", {}).setdefault("abyss_card_timing", {})["timing"] = t_map.get(str(val), "boss")
                continue
            if k == "parrot.settings.execution_order_text":
                raw = str(val).strip()
                target_cfg.setdefault("parrot", {}).setdefault("settings", {})["execution_order"] = [
                    x.strip() for x in raw.replace("，", ",").replace("→", ",").split(",") if x.strip()]
                continue
            if k == "daily.redeem_codes":
                raw = str(val).strip()
                target_cfg["daily"]["redeem_codes"] = [c.strip() for c in raw.replace("，", ",").split(",") if c.strip()]
                continue
            if k == "daily.mystery_shop.custom_jade_fragments":
                raw = str(val).strip()
                target_cfg["daily"]["mystery_shop"]["custom_jade_fragments"] = [
                    c.strip() for c in raw.replace("，", ",").split(",") if c.strip()
                ]
                continue
            self._set_nested(target_cfg, k, val)

        _route_styles = target_cfg.get("duel", {}).get("route_map_styles", {}) or {}
        if isinstance(_route_styles, dict) and any(
            str(v or "").strip() not in ("", "默认跑法") for v in _route_styles.values()
        ):
            target_cfg.setdefault("duel", {})["route_3v3"] = "自动识别地图"

        if any(v not in ("","自动选择","默认跑法","作者默认跑法","不使用") for m in (target_cfg.get("duel",{}).get("route_map_segments",{}) or {}).values() if isinstance(m,dict) for v in m.values()):
            target_cfg.setdefault("duel",{})["route_3v3"]="自动识别地图"

        s_cfgs_now = target_cfg.get("region", {}).get("seasonal_configs", {})
        s_ev_now = target_cfg.setdefault("region", {}).setdefault("seasonal_events", {})
        for ev_k in ("镜界百器", "异鬼活动", "拟态特训", "天权演武", "幽狱永镇", "海音长鸣"):
            if isinstance(s_cfgs_now.get(ev_k), dict) and "enabled" in s_cfgs_now[ev_k]:
                s_ev_now[ev_k] = bool(s_cfgs_now[ev_k]["enabled"])
        return target_cfg

    def _effective_test_cfg(self) -> dict:
        """当前界面全部选项组成的基线配置（严格与前置设置页保持一致，不写文件）。"""
        return self._collect_ui_into_cfg(copy.deepcopy(self.cfg), strict=False)

    def _update_module_test_options_summary(self) -> None:
        if self.__dict__.get("_test_options_label") is None:
            return
        tid = self._test_selected_id
        rows = options_summary(tid, self._effective_test_cfg(),
                               self._test_overrides.get(tid))
        self._test_options_label.configure(
            text=f"生效选项：{format_options_text(rows)}")
        # 总览：哪些模块有临时改动（切走再回来也能一眼看到）
        if self.__dict__.get("_test_overrides_overview") is not None:
            names = {sp["task_id"]: sp["display_name"]
                     for sp in list_module_specs()}
            parts = [f"{names.get(t, t)}（{len(ov)}项）"
                     for t, ov in self._test_overrides.items() if ov]
            self._test_overrides_overview.configure(
                text=("已临时改参数：" + "、".join(parts)
                      + "（点回该模块可查看/修改）") if parts else "")

    def _toggle_test_subpanel(self, tid: str) -> None:
        self._flush_module_test_entries()
        default_open = (tid == "mystery_shop")
        cur = self._test_subpanel_expanded.get(tid, default_open)
        self._test_subpanel_expanded[tid] = not cur
        self._test_options_rendered_for = ""
        self._render_module_test_options()

    def _render_module_test_options(self) -> None:
        frame = self.__dict__.get("_test_options_frame")
        if frame is None or self._test_options_rendered_for == self._test_selected_id:
            return
        self._test_options_rendered_for = self._test_selected_id
        self._test_option_committers = []
        for child in frame.winfo_children():
            child.destroy()
        t = self.theme
        bg_c = t["surface_alt"]
        tid = self._test_selected_id
        front_info = MODULE_FRONT_PAGE.get(tid)
        if self.__dict__.get("_test_goto_front_btn") is not None:
            if front_info:
                self._test_goto_front_btn.set_text(f"↗ 去{front_info[1]}页")
                self._test_goto_front_btn.set_state("normal")
            else:
                self._test_goto_front_btn.set_text("↗ 去原设置页")
                self._test_goto_front_btn.set_state("disabled")

        specs = MODULE_OPTION_SPECS.get(tid, [])
        has_rich_sub = tid in ("mystery_shop", "shop_all", "region_hangup")
        if not specs and not has_rich_sub:
            tk.Label(frame, text="该模块无额外子参数，直接按当前配置测试即可。",
                     bg=bg_c, fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(anchor="w")
            return

        cfg = self._effective_test_cfg()
        overrides = self._test_overrides.get(tid, {})

        grid_box = tk.Frame(frame, bg=bg_c)
        grid_box.pack(fill="x")
        grid_box.columnconfigure(0, weight=1, uniform="mopt2")
        grid_box.columnconfigure(1, weight=1, uniform="mopt2")

        cur_row, cur_col = 0, 0

        def _alloc_cell(wide: bool) -> tk.Frame:
            nonlocal cur_row, cur_col
            if wide:
                if cur_col != 0:
                    cur_row += 1
                    cur_col = 0
                cell = tk.Frame(grid_box, bg=bg_c)
                cell.grid(row=cur_row, column=0, columnspan=2, sticky="ew", padx=2, pady=3)
                cur_row += 1
                return cell
            cell = tk.Frame(grid_box, bg=bg_c)
            cell.grid(row=cur_row, column=cur_col, sticky="w", padx=(2, 12), pady=3)
            if cur_col == 0:
                cur_col = 1
            else:
                cur_col = 0
                cur_row += 1
            return cell

        def _make_mark(parent: tk.Widget, changed: bool, side="left") -> tk.Label:
            lbl = tk.Label(
                parent,
                text="●临时" if changed else "",
                bg=bg_c,
                fg=t["accent"],
                font=(FONT_FAMILY, 8),
            )
            lbl.pack(side=side, padx=(4, 0))
            return lbl

        for path, label in specs:
            original = get_cfg_path(cfg, path)
            value = overrides.get(path, original)
            changed = path in overrides
            wspec = get_option_widget_spec(path)
            kind = wspec.get("kind") or ("bool" if isinstance(original, bool) else ("int" if isinstance(original, int) else "text"))
            is_wide = bool(wspec.get("wide", kind in ("multicheck", "slots", "list_str", "text")))
            cell = _alloc_cell(is_wide)

            if kind == "bool":
                var = tk.BooleanVar(value=bool(value))
                toggle = CircleToggle(
                    cell,
                    label + (" ●临时" if changed else ""),
                    var,
                    self.icons,
                    t,
                    bg_hex=bg_c,
                    font_size=9,
                )

                def _on_bool(p=path, l=label, v=var, tg=toggle):
                    is_ov = self._set_module_test_override(p, bool(v.get()), rerender=False)
                    tg._txt_lbl.configure(
                        text=l + (" ●临时" if is_ov else ""),
                        fg=t["accent"] if is_ov else t["text"],
                    )

                toggle.command = _on_bool
                toggle.pack(side="left")
                if changed:
                    toggle._txt_lbl.configure(fg=t["accent"])

            elif kind == "choice":
                choices = list(wspec.get("choices") or [])
                val_to_lbl = {raw: disp for raw, disp in choices}
                lbl_to_val = {disp: raw for raw, disp in choices}
                disp_list = [disp for _, disp in choices]
                cur_disp = val_to_lbl.get(value, str(value))
                if cur_disp not in disp_list and disp_list:
                    disp_list.append(cur_disp)
                tk.Label(cell, text=f"{label}:", bg=bg_c, fg=t["text"],
                         font=(FONT_FAMILY, 9), anchor="w").pack(side="left", padx=(0, 5))
                var = tk.StringVar(value=cur_disp)
                cb = self._make_combo(cell, var, disp_list, width=int(wspec.get("width", 14)))
                cb.pack(side="left")
                mark_lbl = _make_mark(cell, changed)

                def _on_choice(_e=None, p=path, v=var, m=lbl_to_val, mk=mark_lbl):
                    picked_lbl = v.get()
                    raw_val = m.get(picked_lbl, picked_lbl)
                    is_ov = self._set_module_test_override(p, raw_val, rerender=False)
                    mk.configure(text="●临时" if is_ov else "")

                cb.bind("<<ComboboxSelected>>", _on_choice)

            elif kind == "int":
                lo = int(wspec.get("lo", 0))
                hi = int(wspec.get("hi", 999))
                step = int(wspec.get("step", 1))
                tk.Label(cell, text=f"{label}:", bg=bg_c, fg=t["text"],
                         font=(FONT_FAMILY, 9), anchor="w").pack(side="left", padx=(0, 5))
                try:
                    init_int = int(value)
                except (TypeError, ValueError):
                    init_int = lo
                var = tk.StringVar(value=str(init_int))
                sb = ttk.Spinbox(
                    cell, from_=lo, to=hi, increment=step, textvariable=var,
                    width=5, style="Nmd.TSpinbox", font=(FONT_FAMILY, 9),
                )
                sb.pack(side="left")
                mark_lbl = _make_mark(cell, changed)

                def _commit_int(_e=None, p=path, v=var, lo_v=lo, hi_v=hi, mk=mark_lbl):
                    txt = str(v.get()).strip()
                    try:
                        iv = max(lo_v, min(hi_v, int(txt)))
                    except ValueError:
                        return
                    if str(iv) != txt:
                        v.set(str(iv))
                    is_ov = self._set_module_test_override(p, iv, rerender=False)
                    mk.configure(text="●临时" if is_ov else "")

                sb.configure(command=_commit_int)
                sb.bind("<FocusOut>", _commit_int)
                sb.bind("<Return>", _commit_int)
                self._test_option_committers.append(_commit_int)

            elif kind == "multicheck":
                choices = list(wspec.get("choices") or [])
                cur_set = {str(x) for x in (value if isinstance(value, (list, tuple)) else [])}
                tk.Label(cell, text=f"{label}:", bg=bg_c, fg=t["text"],
                         font=(FONT_FAMILY, 9), anchor="w").pack(side="left", padx=(0, 6))
                bvars: Dict[str, tk.BooleanVar] = {}
                mark_lbl = _make_mark(cell, changed, side="right")

                def _on_multi(p=path, ch=choices, bv_map=bvars, mk=mark_lbl):
                    picked = [raw for raw, _disp in ch if bv_map[str(raw)].get()]
                    is_ov = self._set_module_test_override(p, picked, rerender=False)
                    mk.configure(text="●临时" if is_ov else "")

                for raw, disp in choices:
                    bv = tk.BooleanVar(value=(str(raw) in cur_set))
                    bvars[str(raw)] = bv
                    CircleToggle(
                        cell, disp, bv, self.icons, t,
                        bg_hex=bg_c, font_size=9, command=_on_multi,
                    ).pack(side="left", padx=(0, 8))

            elif kind == "slots":
                cnt = int(wspec.get("count", 6))
                slot_opts = list(wspec.get("choices") or ["忍币", "随机纹石", "锤子"])
                cur_list = list(value) if isinstance(value, (list, tuple)) else []
                while len(cur_list) < cnt:
                    cur_list.append(slot_opts[0])
                tk.Label(cell, text=f"{label}:", bg=bg_c, fg=t["text"],
                         font=(FONT_FAMILY, 9), anchor="w").pack(side="left", padx=(0, 5))
                slot_vars: List[tk.StringVar] = []
                mark_lbl = _make_mark(cell, changed, side="right")

                def _on_slot(_e=None, p=path, svs=slot_vars, mk=mark_lbl):
                    vals = [sv.get() for sv in svs]
                    is_ov = self._set_module_test_override(p, vals, rerender=False)
                    mk.configure(text="●临时" if is_ov else "")

                for s_i in range(cnt):
                    sv = tk.StringVar(value=str(cur_list[s_i]))
                    slot_vars.append(sv)
                    cb = self._make_combo(cell, sv, slot_opts, width=6)
                    cb.pack(side="left", padx=2)
                    cb.bind("<<ComboboxSelected>>", _on_slot)

            else:  # text / list_str
                tk.Label(cell, text=f"{label}:", bg=bg_c, fg=t["text"],
                         font=(FONT_FAMILY, 9), anchor="w").pack(side="left", padx=(0, 5))
                text = ",".join(str(x) for x in value) if isinstance(value, (list, tuple)) else str(value or "")
                var = tk.StringVar(value=text)
                entry = tk.Entry(
                    cell, textvariable=var, width=28, font=(FONT_FAMILY, 9),
                    relief="flat", bg=t["surface"], fg=t["text"],
                    highlightbackground=t["accent"] if changed else t["border"],
                    highlightthickness=1,
                )
                entry.pack(side="left", fill="x", expand=True)
                mark_lbl = _make_mark(cell, changed)

                def _commit_text(_e=None, p=path, v=var, o=original, k=kind, en=entry, mk=mark_lbl):
                    raw_t = v.get().strip()
                    if k == "list_str" or isinstance(o, (list, tuple)):
                        parsed = [x.strip() for x in raw_t.replace("，", ",").replace("/", ",").split(",") if x.strip()]
                    else:
                        parsed = raw_t
                    is_ov = self._set_module_test_override(p, parsed, rerender=False)
                    en.configure(highlightbackground=t["accent"] if is_ov else t["border"])
                    mk.configure(text="●临时" if is_ov else "")

                entry.bind("<FocusOut>", _commit_text)
                entry.bind("<Return>", _commit_text)
                self._test_option_committers.append(_commit_text)

        # 内嵌前置丰富面板（神秘商店精细清单 / 地区周期复刻活动中心）
        if tid in ("mystery_shop", "shop_all"):
            self._render_test_mystery_subpanel(frame, tid, cfg, overrides)
        elif tid == "region_hangup":
            self._render_test_region_seasonal_subpanel(frame, tid, cfg, overrides)

    def _render_test_mystery_subpanel(self, parent: tk.Frame, tid: str, cfg: dict, overrides: dict) -> None:
        t = self.theme
        bg_c = t["surface_alt"]
        ms = cfg.get("daily", {}).get("mystery_shop", {}) or {}
        item_ov_cnt = sum(
            1 for k in overrides
            if k.startswith((
                "daily.mystery_shop.buy_items.",
                "daily.mystery_shop.jade_buy_items.",
                "daily.mystery_shop.jade_ninja_fragments.",
            )) or k == "daily.mystery_shop.custom_jade_fragments"
        )
        default_open = (tid == "mystery_shop") or (item_ov_cnt > 0)
        expanded = self._test_subpanel_expanded.get(tid, default_open)

        hdr = tk.Frame(parent, bg=t["surface"], highlightbackground=t["border"], highlightthickness=1, padx=8, pady=4, cursor="hand2")
        hdr.pack(fill="x", pady=(8, 0))
        arrow = "▾" if expanded else "▸"
        lbl_txt = f"{arrow} {'收起' if expanded else '展开'}神秘商店精细清单（忍币 / 勾玉 / 饭团 / 忍者碎片）"
        hdr_lbl = tk.Label(hdr, text=lbl_txt, bg=t["surface"], fg=t["accent"], font=(FONT_FAMILY, 8, "bold"), cursor="hand2")
        hdr_lbl.pack(side="left")
        ov_lbl = tk.Label(
            hdr,
            text=f"已临时改 {item_ov_cnt} 项" if item_ov_cnt else "与日常页一致",
            bg=t["surface"],
            fg=t["accent"] if item_ov_cnt else t["text_muted"],
            font=(FONT_FAMILY, 8),
            cursor="hand2",
        )
        ov_lbl.pack(side="right")
        for w in (hdr, hdr_lbl, ov_lbl):
            w.bind("<Button-1>", lambda _e, m_tid=tid: self._toggle_test_subpanel(m_tid))

        if not expanded:
            return

        sub = tk.Frame(parent, bg=bg_c, padx=2, pady=4)
        sub.pack(fill="x")

        def _refresh_cnt():
            cur_ov = self._test_overrides.get(tid, {})
            cnt = sum(
                1 for k in cur_ov
                if k.startswith((
                    "daily.mystery_shop.buy_items.",
                    "daily.mystery_shop.jade_buy_items.",
                    "daily.mystery_shop.jade_ninja_fragments.",
                )) or k == "daily.mystery_shop.custom_jade_fragments"
            )
            ov_lbl.configure(
                text=f"已临时改 {cnt} 项" if cnt else "与日常页一致",
                fg=t["accent"] if cnt else t["text_muted"],
            )

        def _bind_item_toggle(host: tk.Widget, disp_lbl: str, path: str, base_val: bool) -> CircleToggle:
            cur_val = bool(overrides.get(path, base_val))
            is_ov = path in overrides
            bv = tk.BooleanVar(value=cur_val)
            tg = CircleToggle(host, disp_lbl, bv, self.icons, t, bg_hex=bg_c, font_size=8)
            if is_ov:
                tg._txt_lbl.configure(fg=t["accent"])

            def _on_t(p=path, v=bv, w_tg=tg):
                ov_now = self._set_module_test_override(p, bool(v.get()), rerender=False)
                w_tg._txt_lbl.configure(fg=t["accent"] if ov_now else t["text"])
                _refresh_cnt()

            tg.command = _on_t
            return tg

        buy_items = ms.get("buy_items", {}) or {}
        jade_buy_items = ms.get("jade_buy_items", {}) or {}
        ninbi_order = ["属性石", "悬赏令", "悬赏奖册", "宝物", "锤子", "外观券", "银钥匙", "金钥匙", "复活人偶", "神龙之血", "图卷"]
        rice_order = ["经验点", "鱼子酱", "肥美羊腿", "炭烧牛排", "牛奶"]

        DashedDivider(sub, t, "常规道具（逐件独立选择：忍币 / 勾玉）", bg_hex=bg_c)
        nb_grid = self._make_grid(sub, 2, bg_c)
        for idx, name in enumerate(ninbi_order):
            disp = "S/SS图卷" if name == "图卷" else name
            rc = tk.Frame(nb_grid, bg=bg_c)
            rc.grid(row=idx // 2, column=idx % 2, sticky="w", padx=4, pady=2)
            tk.Label(rc, text=disp, bg=bg_c, fg=t["text"], font=(FONT_FAMILY, 8), width=8, anchor="w").pack(side="left", padx=(0, 4))
            _bind_item_toggle(rc, "忍币", f"daily.mystery_shop.buy_items.{name}", bool(buy_items.get(name, True))).pack(side="left", padx=(0, 8))
            _bind_item_toggle(rc, "勾玉", f"daily.mystery_shop.jade_buy_items.{name}", bool(jade_buy_items.get(name, False))).pack(side="left")

        DashedDivider(sub, t, "饭团购买（不推荐）", bg_hex=bg_c)
        rb_grid = self._make_grid(sub, 3, bg_c)
        for idx, name in enumerate(rice_order):
            _bind_item_toggle(rb_grid, name, f"daily.mystery_shop.buy_items.{name}", bool(buy_items.get(name, False))).grid(
                row=idx // 3, column=idx % 3, sticky="w", padx=6, pady=2
            )

        DashedDivider(sub, t, "按需勾玉购买指定忍者碎片", bg_hex=bg_c)
        frags = ms.get("jade_ninja_fragments", {}) or {}
        fg_grid = self._make_grid(sub, 3, bg_c)
        for idx, (ninja, enabled) in enumerate(frags.items()):
            _bind_item_toggle(fg_grid, ninja, f"daily.mystery_shop.jade_ninja_fragments.{ninja}", bool(enabled)).grid(
                row=idx // 3, column=idx % 3, sticky="w", padx=6, pady=2
            )

        cf_path = "daily.mystery_shop.custom_jade_fragments"
        cf_base = list(ms.get("custom_jade_fragments") or [])
        cf_val = overrides.get(cf_path, cf_base)
        cf_changed = cf_path in overrides
        cf_row = tk.Frame(sub, bg=bg_c)
        cf_row.pack(fill="x", padx=4, pady=(6, 2))
        tk.Label(cf_row, text="补充新忍者(逗号隔开):", bg=bg_c, fg=t["text_sub"], font=(FONT_FAMILY, 8)).pack(side="left", padx=(0, 5))
        cf_var = tk.StringVar(value=",".join(str(x) for x in cf_val) if isinstance(cf_val, (list, tuple)) else str(cf_val or ""))
        cf_en = tk.Entry(
            cf_row, textvariable=cf_var, width=26, font=(FONT_FAMILY, 8),
            relief="flat", bg=t["surface"], fg=t["text"],
            highlightbackground=t["accent"] if cf_changed else t["border"],
            highlightthickness=1,
        )
        cf_en.pack(side="left", fill="x", expand=True)
        cf_mk = tk.Label(cf_row, text="●临时" if cf_changed else "", bg=bg_c, fg=t["accent"], font=(FONT_FAMILY, 8))
        cf_mk.pack(side="left", padx=(4, 0))

        def _commit_cf(_e=None, p=cf_path, v=cf_var, en=cf_en, mk=cf_mk):
            parsed = [x.strip() for x in v.get().replace("，", ",").split(",") if x.strip()]
            ov_now = self._set_module_test_override(p, parsed, rerender=False)
            en.configure(highlightbackground=t["accent"] if ov_now else t["border"])
            mk.configure(text="●临时" if ov_now else "")
            _refresh_cnt()

        cf_en.bind("<FocusOut>", _commit_cf)
        cf_en.bind("<Return>", _commit_cf)
        self._test_option_committers.append(_commit_cf)

    def _render_test_region_seasonal_subpanel(self, parent: tk.Frame, tid: str, cfg: dict, overrides: dict) -> None:
        t = self.theme
        bg_c = t["surface_alt"]
        r = cfg.get("region", {}) or {}
        s_cfgs = r.get("seasonal_configs", {}) or {}
        s_flags = r.get("seasonal_events", {}) or {}
        sea_ov_cnt = sum(
            1 for k in overrides
            if k.startswith(("region.seasonal_configs.", "region.seasonal_events."))
        )
        expanded = self._test_subpanel_expanded.get(tid, sea_ov_cnt > 0)

        hdr = tk.Frame(parent, bg=t["surface"], highlightbackground=t["border"], highlightthickness=1, padx=8, pady=4, cursor="hand2")
        hdr.pack(fill="x", pady=(8, 0))
        arrow = "▾" if expanded else "▸"
        hdr_lbl = tk.Label(
            hdr,
            text=f"{arrow} {'收起' if expanded else '展开'}周期复刻活动中心 & 轮换招募",
            bg=t["surface"], fg=t["accent"], font=(FONT_FAMILY, 8, "bold"), cursor="hand2",
        )
        hdr_lbl.pack(side="left")
        ov_lbl = tk.Label(
            hdr,
            text=f"已临时改 {sea_ov_cnt} 项" if sea_ov_cnt else "与地区页一致",
            bg=t["surface"],
            fg=t["accent"] if sea_ov_cnt else t["text_muted"],
            font=(FONT_FAMILY, 8),
            cursor="hand2",
        )
        ov_lbl.pack(side="right")
        for w in (hdr, hdr_lbl, ov_lbl):
            w.bind("<Button-1>", lambda _e, m_tid=tid: self._toggle_test_subpanel(m_tid))

        if not expanded:
            return

        sub = tk.Frame(parent, bg=bg_c, padx=2, pady=6)
        sub.pack(fill="x")

        def _refresh_cnt():
            cur_ov = self._test_overrides.get(tid, {})
            cnt = sum(1 for k in cur_ov if k.startswith(("region.seasonal_configs.", "region.seasonal_events.")))
            ov_lbl.configure(
                text=f"已临时改 {cnt} 项" if cnt else "与地区页一致",
                fg=t["accent"] if cnt else t["text_muted"],
            )

        six_events = ["镜界百器", "异鬼活动", "拟态特训", "天权演武", "幽狱永镇", "海音长鸣"]
        rank_choices = ["上忍及以上", "狂忍及以上", "超忍及以上", "影忍及以上", "极忍及以上"]
        five_diffs = ["简单", "普通", "困难", "噩梦", "炼狱"]

        ev_vars: Dict[str, tk.BooleanVar] = {}
        pill_items: List[Tuple[str, tk.BooleanVar]] = []
        for ev_n in six_events:
            en_path = f"region.seasonal_configs.{ev_n}.enabled"
            base_en = bool((s_cfgs.get(ev_n, {}) or {}).get("enabled", s_flags.get(ev_n, False)))
            bv = tk.BooleanVar(value=bool(overrides.get(en_path, base_en)))
            ev_vars[ev_n] = bv
            pill_items.append((ev_n, bv))

        test_ev_frames: Dict[str, tk.Frame] = {}

        def _select_test_ev(name: str):
            self._test_seasonal_ev = name
            for k, fr in test_ev_frames.items():
                if k == name:
                    fr.pack(fill="x", expand=True)
                else:
                    fr.pack_forget()

        pill_bar = ActivityPillBar(sub, pill_items, t, on_select=_select_test_ev, bg_hex=bg_c)
        pill_bar.pack(fill="x", pady=(0, 6))

        ev_host = tk.Frame(sub, bg=t["surface"], highlightbackground=t["border"], highlightthickness=1, padx=8, pady=7)
        ev_host.pack(fill="x")

        def _ev_bool(host: tk.Widget, text: str, path: str, base_val: bool, toggles_list: list, en_v: tk.BooleanVar) -> CircleToggle:
            bv = tk.BooleanVar(value=bool(overrides.get(path, base_val)))
            tg = CircleToggle(host, text, bv, self.icons, t, bg_hex=t["surface"], font_size=8)
            if path in overrides:
                tg._txt_lbl.configure(fg=t["accent"])

            def _cb(p=path, v=bv, w_tg=tg):
                ov_now = self._set_module_test_override(p, bool(v.get()), rerender=False)
                w_tg._txt_lbl.configure(fg=t["accent"] if ov_now else t["text"])
                _refresh_cnt()

            tg.command = _cb
            toggles_list.append(tg)
            tg.set_dimmed(not bool(en_v.get()))
            return tg

        def _ev_combo(host: tk.Widget, path: str, base_val: str, values: List[str], width: int = 12) -> ttk.Combobox:
            cur_v = str(overrides.get(path, base_val))
            sv = tk.StringVar(value=cur_v)
            cb = self._make_combo(host, sv, values, width=width)
            cb.bind("<<ComboboxSelected>>", lambda _e, p=path, v=sv: (self._set_module_test_override(p, v.get(), rerender=False), _refresh_cnt()))
            return cb

        def _ev_diffs(pane: tk.Widget, ev_name: str, base_diffs: list, toggles_list: list, en_v: tk.BooleanVar) -> None:
            path = f"region.seasonal_configs.{ev_name}.difficulties"
            cur_set = set(overrides.get(path, base_diffs or []))
            row = tk.Frame(pane, bg=t["surface"])
            row.pack(fill="x", pady=(0, 4))
            bmap: Dict[str, tk.BooleanVar] = {}

            def _on_d(p=path, bm=bmap):
                picked = [d for d in five_diffs if bm[d].get()]
                self._set_module_test_override(p, picked, rerender=False)
                _refresh_cnt()

            for d_lbl in five_diffs:
                bv = tk.BooleanVar(value=(d_lbl in cur_set))
                bmap[d_lbl] = bv
                tg = CircleToggle(row, d_lbl, bv, self.icons, t, bg_hex=t["surface"], font_size=8, command=_on_d)
                tg.pack(side="left", padx=(0, 8))
                toggles_list.append(tg)
                tg.set_dimmed(not bool(en_v.get()))

        def _make_pane(ev_name: str) -> Tuple[tk.Frame, list]:
            pane = tk.Frame(ev_host, bg=t["surface"])
            test_ev_frames[ev_name] = pane
            toggles_list: list = []
            en_v = ev_vars[ev_name]
            en_path = f"region.seasonal_configs.{ev_name}.enabled"
            sh = tk.Frame(pane, bg=t["surface"])
            sh.pack(fill="x", pady=(0, 5))
            tk.Label(sh, text=ev_name, bg=t["surface"], fg=t["text"], font=(FONT_FAMILY, 9, "bold")).pack(side="left")
            sw_box = tk.Frame(sh, bg=t["surface"])
            sw_box.pack(side="right")
            tk.Label(sw_box, text="启用", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 8)).pack(side="left", padx=(0, 4))

            def _on_master(*_a):
                active = bool(en_v.get())
                for tg in toggles_list:
                    tg.set_dimmed(not active)
                self._set_module_test_override(en_path, active, rerender=False)
                _refresh_cnt()

            PillToggle(sw_box, en_v, self.icons, t["surface"], command=_on_master).pack(side="left")
            tk.Frame(pane, bg=t["border"], height=1).pack(fill="x", pady=(0, 5))
            return pane, toggles_list

        # 镜界百器
        jj = s_cfgs.get("镜界百器", {}) or {}
        p_jj, t_jj = _make_pane("镜界百器")
        _ev_diffs(p_jj, "镜界百器", jj.get("difficulties", ["炼狱"]), t_jj, ev_vars["镜界百器"])
        r1 = tk.Frame(p_jj, bg=t["surface"]); r1.pack(fill="x", pady=2)
        _ev_bool(r1, "不打枯竭", "region.seasonal_configs.镜界百器.skip_exhausted", bool(jj.get("skip_exhausted", True)), t_jj, ev_vars["镜界百器"]).pack(side="left", padx=(0, 8))
        _ev_combo(r1, "region.seasonal_configs.镜界百器.fallback_policy", str(jj.get("fallback_policy", "无难度可打时添加难度[简单普通困难]")),
                  ["无难度可打时留着手动打（能量溢出）", "无难度可打时添加难度[简单普通困难]"], width=26).pack(side="left")
        r2 = tk.Frame(p_jj, bg=t["surface"]); r2.pack(fill="x", pady=2)
        _ev_bool(r2, "接受邀请", "region.seasonal_configs.镜界百器.accept_invite", bool(jj.get("accept_invite", True)), t_jj, ev_vars["镜界百器"]).pack(side="left", padx=(0, 12))
        tk.Label(r2, text="忍阶(炼狱):", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 8)).pack(side="left", padx=(0, 4))
        _ev_combo(r2, "region.seasonal_configs.镜界百器.rank_limit", str(jj.get("rank_limit", "影忍及以上")), rank_choices, width=11).pack(side="left")
        r3 = tk.Frame(p_jj, bg=t["surface"]); r3.pack(fill="x", pady=2)
        _ev_bool(r3, "明镜单人模式", "region.seasonal_configs.镜界百器.solo_mode_enabled", bool(jj.get("solo_mode_enabled", False)), t_jj, ev_vars["镜界百器"]).pack(side="left", padx=(0, 8))
        _ev_combo(r3, "region.seasonal_configs.镜界百器.solo_mode_policy", str(jj.get("solo_mode_policy", "完成1局每日任务")),
                  ["完成1局每日任务", "打5局", "打10局", "打30局", "打50局"], width=15).pack(side="left")

        # 异鬼活动
        yg = s_cfgs.get("异鬼活动", {}) or {}
        p_yg, t_yg = _make_pane("异鬼活动")
        yr1 = tk.Frame(p_yg, bg=t["surface"]); yr1.pack(fill="x", pady=2)
        tk.Label(yr1, text="BOSS等级:", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 8)).pack(side="left", padx=(0, 5))
        for fld, def_v in (("min_level", 20), ("max_level", 135)):
            lp = f"region.seasonal_configs.异鬼活动.{fld}"
            lv = tk.StringVar(value=str(overrides.get(lp, int(yg.get(fld, def_v)))))
            sb = ttk.Spinbox(yr1, from_=20, to=165, increment=5, textvariable=lv, width=4, style="Nmd.TSpinbox", font=(FONT_FAMILY, 8))
            sb.pack(side="left")
            def _cy(_e=None, p=lp, v=lv):
                try:
                    self._set_module_test_override(p, max(20, min(165, int(v.get()))), rerender=False)
                    _refresh_cnt()
                except ValueError:
                    pass
            sb.configure(command=_cy); sb.bind("<FocusOut>", _cy); sb.bind("<Return>", _cy)
            self._test_option_committers.append(_cy)
            if fld == "min_level":
                tk.Label(yr1, text=" - ", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 8)).pack(side="left")
        yr2 = tk.Frame(p_yg, bg=t["surface"]); yr2.pack(fill="x", pady=2)
        _ev_bool(yr2, "特殊BOSS", "region.seasonal_configs.异鬼活动.special_boss", bool(yg.get("special_boss", True)), t_yg, ev_vars["异鬼活动"]).pack(side="left", padx=(0, 14))
        _ev_bool(yr2, "奖励截图", "region.seasonal_configs.异鬼活动.reward_screenshot", bool(yg.get("reward_screenshot", False)), t_yg, ev_vars["异鬼活动"]).pack(side="left")

        # 拟态特训
        nt = s_cfgs.get("拟态特训", {}) or {}
        p_nt, t_nt = _make_pane("拟态特训")
        nr1 = tk.Frame(p_nt, bg=t["surface"]); nr1.pack(fill="x", pady=2)
        tk.Label(nr1, text="难度:", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 8)).pack(side="left", padx=(0, 5))
        _ev_combo(nr1, "region.seasonal_configs.拟态特训.difficulty", str(nt.get("difficulty", "精英")), ["入门", "标准", "精英"], width=8).pack(side="left", padx=(0, 14))
        _ev_bool(nr1, "做每日任务并领奖", "region.seasonal_configs.拟态特训.do_daily_tasks", bool(nt.get("do_daily_tasks", False)), t_nt, ev_vars["拟态特训"]).pack(side="left")
        nr2 = tk.Frame(p_nt, bg=t["surface"])
        nr2.pack(fill="x", pady=2)
        _ev_bool(nr2, "高价出售β核心", "region.seasonal_configs.拟态特训.auto_sell_highest", bool(nt.get("auto_sell_highest", False)), t_nt, ev_vars["拟态特训"]).pack(side="left", padx=(0, 12))
        tk.Label(nr2, text="底价（β币）", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 8)).pack(side="left")
        nt_key = "region.seasonal_configs.拟态特训.min_sell_price"
        nt_price = tk.StringVar(value=str(overrides.get(nt_key, nt.get("min_sell_price", 400))))
        nt_spin = ttk.Spinbox(nr2, from_=300, to=525, increment=10, textvariable=nt_price, width=5, style="Nmd.TSpinbox", font=(FONT_FAMILY, 8))
        nt_spin.pack(side="left")

        def _commit_nt_price(_event=None):
            try:
                price = max(300, min(525, int(nt_price.get())))
            except ValueError:
                price = int(overrides.get(nt_key, nt.get("min_sell_price", 400)))
            nt_price.set(str(price))
            self._set_module_test_override(nt_key, price, rerender=False)
            _refresh_cnt()

        nt_spin.configure(command=_commit_nt_price)
        nt_spin.bind("<FocusOut>", _commit_nt_price)
        nt_spin.bind("<Return>", _commit_nt_price)
        self._test_option_committers.append(_commit_nt_price)

        # 天权演武
        tq = s_cfgs.get("天权演武", {}) or {}
        p_tq, t_tq = _make_pane("天权演武")
        _ev_diffs(p_tq, "天权演武", tq.get("difficulties", ["炼狱"]), t_tq, ev_vars["天权演武"])
        tr1 = tk.Frame(p_tq, bg=t["surface"]); tr1.pack(fill="x", pady=2)
        _ev_bool(tr1, "不打枯竭", "region.seasonal_configs.天权演武.skip_exhausted", bool(tq.get("skip_exhausted", True)), t_tq, ev_vars["天权演武"]).pack(side="left", padx=(0, 10))
        _ev_bool(tr1, "同意邀请", "region.seasonal_configs.天权演武.accept_invite", bool(tq.get("accept_invite", False)), t_tq, ev_vars["天权演武"]).pack(side="left", padx=(0, 10))
        tk.Label(tr1, text="忍阶(炼狱):", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 8)).pack(side="left", padx=(0, 4))
        _ev_combo(tr1, "region.seasonal_configs.天权演武.rank_limit", str(tq.get("rank_limit", "上忍及以上")), rank_choices, width=11).pack(side="left")

        # 幽狱永镇
        yy = s_cfgs.get("幽狱永镇", {}) or {}
        p_yy, t_yy = _make_pane("幽狱永镇")
        yyr1 = tk.Frame(p_yy, bg=t["surface"]); yyr1.pack(fill="x", pady=2)
        tk.Label(yyr1, text="难度:", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 8)).pack(side="left", padx=(0, 4))
        _ev_combo(yyr1, "region.seasonal_configs.幽狱永镇.difficulty", str(yy.get("difficulty", "困难")), ["简单", "标准", "困难"], width=6).pack(side="left", padx=(0, 10))
        tk.Label(yyr1, text="卡组:", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 8)).pack(side="left", padx=(0, 4))
        _ev_combo(yyr1, "region.seasonal_configs.幽狱永镇.deck", str(yy.get("deck", "鬼")), ["攻", "鬼"], width=5).pack(side="left", padx=(0, 10))
        tk.Label(yyr1, text="忍阶:", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 8)).pack(side="left", padx=(0, 4))
        _ev_combo(yyr1, "region.seasonal_configs.幽狱永镇.rank_limit", str(yy.get("rank_limit", "上忍及以上")), rank_choices, width=11).pack(side="left")
        yyr2 = tk.Frame(p_yy, bg=t["surface"]); yyr2.pack(fill="x", pady=2)
        _ev_bool(yyr2, "接受邀请", "region.seasonal_configs.幽狱永镇.accept_invite", bool(yy.get("accept_invite", False)), t_yy, ev_vars["幽狱永镇"]).pack(side="left")

        # 海音长鸣
        hy = s_cfgs.get("海音长鸣", {}) or {}
        p_hy, t_hy = _make_pane("海音长鸣")
        _ev_diffs(p_hy, "海音长鸣", hy.get("difficulties", ["简单", "普通"]), t_hy, ev_vars["海音长鸣"])
        hr1 = tk.Frame(p_hy, bg=t["surface"]); hr1.pack(fill="x", pady=2)
        _ev_bool(hr1, "不打枯竭", "region.seasonal_configs.海音长鸣.skip_exhausted", bool(hy.get("skip_exhausted", True)), t_hy, ev_vars["海音长鸣"]).pack(side="left", padx=(0, 8))
        _ev_combo(hr1, "region.seasonal_configs.海音长鸣.fallback_policy", str(hy.get("fallback_policy", "无难度可打时自动添加难度[简单普通]")),
                  ["无难度可打时留着手动打（能量溢出）", "无难度可打时自动添加难度[简单普通]"], width=26).pack(side="left")
        hr2 = tk.Frame(p_hy, bg=t["surface"]); hr2.pack(fill="x", pady=2)
        _ev_bool(hr2, "救援模式", "region.seasonal_configs.海音长鸣.rescue_mode", bool(hy.get("rescue_mode", False)), t_hy, ev_vars["海音长鸣"]).pack(side="left", padx=(0, 10))
        _ev_bool(hr2, "接受邀请", "region.seasonal_configs.海音长鸣.accept_invite", bool(hy.get("accept_invite", False)), t_hy, ev_vars["海音长鸣"]).pack(side="left", padx=(0, 10))
        _ev_bool(hr2, "奖励截图", "region.seasonal_configs.海音长鸣.reward_screenshot", bool(hy.get("reward_screenshot", False)), t_hy, ev_vars["海音长鸣"]).pack(side="left")
        hr3 = tk.Frame(p_hy, bg=t["surface"]); hr3.pack(fill="x", pady=2)
        _ev_bool(hr3, "幻音塔爬塔", "region.seasonal_configs.海音长鸣.tower_climb", bool(hy.get("tower_climb", False)), t_hy, ev_vars["海音长鸣"]).pack(side="left", padx=(0, 10))
        _ev_bool(hr3, "幻音塔每日", "region.seasonal_configs.海音长鸣.tower_daily", bool(hy.get("tower_daily", False)), t_hy, ev_vars["海音长鸣"]).pack(side="left", padx=(0, 8))
        _ev_combo(hr3, "region.seasonal_configs.海音长鸣.tower_target_floor", str(hy.get("tower_target_floor", "打第19层")), [f"打第{n}层" for n in range(1, 33)], width=8).pack(side="left", padx=(0, 6))
        _ev_combo(hr3, "region.seasonal_configs.海音长鸣.tower_drop_on_fail", str(hy.get("tower_drop_on_fail", "每次失败降2层")), [f"每次失败降{n}层" for n in range(1, 6)], width=12).pack(side="left")

        if self._test_seasonal_ev not in test_ev_frames:
            self._test_seasonal_ev = six_events[0]
        pill_bar.select(self._test_seasonal_ev)

        # 其他轮换招募 (深渊军团 / 藏宝图 / 逆袭悬赏)
        DashedDivider(sub, t, "其他轮换活动基础进房招募", bg_hex=bg_c)
        ext_row = tk.Frame(sub, bg=bg_c)
        ext_row.pack(fill="x")
        for ev_extra in ("深渊军团", "藏宝图", "逆袭悬赏"):
            ep = f"region.seasonal_events.{ev_extra}"
            bv = tk.BooleanVar(value=bool(overrides.get(ep, bool(s_flags.get(ev_extra, False)))))
            tg = CircleToggle(ext_row, ev_extra, bv, self.icons, t, bg_hex=bg_c, font_size=8)
            if ep in overrides:
                tg._txt_lbl.configure(fg=t["accent"])
            def _ce(p=ep, v=bv, w_tg=tg):
                ov_now = self._set_module_test_override(p, bool(v.get()), rerender=False)
                w_tg._txt_lbl.configure(fg=t["accent"] if ov_now else t["text"])
                _refresh_cnt()
            tg.command = _ce
            tg.pack(side="left", padx=(4, 18))

    def _flush_module_test_entries(self) -> None:
        """Commit any in-progress Entry/Spinbox edits before starting a test or switching modules."""
        for commit_fn in list(getattr(self, "_test_option_committers", [])):
            try:
                commit_fn()
            except Exception:
                pass
        self._update_module_test_options_summary()

    def _set_module_test_override(self, path: str, value, rerender: bool = True) -> bool:
        tid = self._test_selected_id
        original = get_cfg_path(self._effective_test_cfg(), path)
        bucket = self._test_overrides.setdefault(tid, {})
        if value == original:
            bucket.pop(path, None)
            is_overridden = False
        else:
            bucket[path] = value
            is_overridden = True
        if not bucket:
            self._test_overrides.pop(tid, None)
        if rerender:
            self._test_options_rendered_for = ""
            self._render_module_test_options()
        self._update_module_test_options_summary()
        return is_overridden

    def _set_module_test_override_text(self, path: str, text: str, original, rerender: bool = True) -> None:
        text = text.strip()
        if isinstance(original, (list, tuple)):
            value = [x.strip() for x in text.replace("，", ",").replace("/", ",").split(",") if x.strip()]
        elif isinstance(original, int):
            try:
                value = int(text)
            except ValueError:
                return
        else:
            value = parse_override_value(text) if text.lower() in ("true", "false") else text
        self._set_module_test_override(path, value, rerender=rerender)

    def _clear_module_test_overrides(self) -> None:
        self._test_overrides.pop(self._test_selected_id, None)
        self._test_options_rendered_for = ""
        self._render_module_test_options()
        self._update_module_test_options_summary()

    def _on_module_test_select(self, _event=None) -> None:
        sel = self._test_listbox.curselection()
        if sel and sel[0] < len(self._test_list_ids):
            self._flush_module_test_entries()
            self._test_option_committers = []
            self._test_options_rendered_for = ""
            self._test_selected_id = self._test_list_ids[sel[0]]
            if self._test_batch is not None:
                self._test_report = next(
                    (r for r in self._test_batch.get("reports", [])
                     if r.get("task_id") == self._test_selected_id), None)
            self._update_module_test_expectations()

    def _show_module_test_text(self, text: str) -> None:
        self._test_result.configure(state="normal")
        self._test_result.delete("1.0", "end")
        self._test_result.insert("end", text)
        self._test_result.configure(state="disabled")

    def _append_module_test_log(self, line: str) -> None:
        # 在 worker 线程被调用：只入队，由 _poll_logs 在 UI 线程落字
        self._test_queue.put(("log", line))

    def _start_module_test(self) -> None:
        if self._route_busy():
            messagebox.showinfo("正在运行", "请先停止当前任务、录制、验证或连接检查，再测试。")
            return
        self._flush_module_test_entries()
        # 勾选了就按勾选顺序批量测；没勾选只测当前选中模块
        task_ids = list(self._test_checked_ids) or (
            [self._test_selected_id] if self._test_selected_id else [])
        if not task_ids:
            messagebox.showinfo("单模块测试", "先在列表里选一个模块，或勾选要测的模块。")
            return
        mode = self._test_mode_var.get()
        self._test_mode_value = mode
        try:
            run_cfg = self._collect_ui_into_cfg(copy.deepcopy(self.cfg), strict=True)
        except tk.TclError as exc:
            messagebox.showwarning("无法测试", f"有数字输入框为空或不是数字，请检查后重试。\n{exc}")
            return
        overrides_by_task = {tid: dict(self._test_overrides[tid])
                             for tid in task_ids if self._test_overrides.get(tid)}
        if mode == "live":
            lines = []
            warnings = []
            for tid in task_ids:
                ov = overrides_by_task.get(tid, {})
                rows = options_summary(tid, run_cfg, ov)
                if ov:
                    lines.append(f"{tid}: " + "，".join(
                        f"{r['label']} {r['original_text']}→{r['value_text']}"
                        for r in rows if r["overridden"]))
                # Current config can spend resources even if this particular
                # run has zero temporary overrides.
                active = {r["path"]:r["value"] for r in rows
                          if r["path"] not in ("duel.arena.cat_lottery_claim_chests", "clan.pray_jade_count")}
                if tid in ("mystery_shop", "shop_all"):
                    from nmd3.core.module_harness import apply_overrides
                    ms=apply_overrides(run_cfg,ov).get("daily",{}).get("mystery_shop",{})
                    for group in ("jade_buy_items","jade_ninja_fragments"):
                        active.update({f"daily.mystery_shop.{group}.{k}":v for k,v in (ms.get(group,{}) or {}).items()})
                    active["daily.mystery_shop.custom_jade_fragments"]=ms.get("custom_jade_fragments",[])
                warnings.extend(f"{tid}: {w.replace('临时改为','生效值为')}" for w in spend_override_warnings(active))
            extra = ("\n临时改选项（只对本次测试）：\n" + "\n".join(lines)) if lines else ""
            if warnings:
                extra += "\n⚠ 当前生效的资源消耗选项：\n" + "\n".join(dict.fromkeys(warnings))
            if not messagebox.askyesno(
                    "实机测试确认",
                    f"将真实操作游戏，按顺序实机测试 {len(task_ids)} 个模块：\n"
                    + " → ".join(task_ids) + extra
                    + "\n资源类模块（召唤/商店等）勾选了就会真实消耗，请确认。\n"
                    "请确认模拟器已开、游戏在主界面附近。继续？"):
                return
        if mode == "live":
            try:
                self._run_lock = InstanceLock(BASE_DIR).acquire()
            except AlreadyRunningError as e:
                messagebox.showwarning("已在运行", str(e))
                return
        expectation = self._test_expect_var.get().strip()
        self.stop_event.clear()
        self.pause_event.clear()
        self.btn_test_run.set_state("disabled")
        self.btn_test_stop.set_state("normal")
        self.btn_start_once.set_state("disabled")
        self.btn_start_daemon.set_state("disabled")
        for qb in self._quick_buttons:
            qb.set_state("disabled")
        self.btn_stop.set_state("normal")
        self.btn_stop.set_text("■ 停止")
        if mode == "live":
            self.btn_pause.set_state("normal")
            self.btn_pause.set_text("⏸ 暂停")
        self._test_live_status = {tid: "○ 待测" for tid in task_ids}
        if len(task_ids) == 1:
            self._test_live_status[task_ids[0]] = "⏳ 运行中"
        self._refresh_module_test_list()
        self._show_module_test_text(
            f"▶ 正在测试 {len(task_ids)} 个模块（{mode}）："
            + " → ".join(task_ids) + "\n")

        def _progress(i, total, tid, report):
            self._test_queue.put(("progress", (tid, report)))
            if report is None:
                self._test_queue.put(("log", f"▶ [{i}/{total}] 正在测试 {tid}…"))
            else:
                self._test_queue.put((
                    "log", f"  [{i}/{total}] {tid}: {report['verdict_label']}"
                    f"（{report['duration_sec']}s）{report['summary']}"))

        def _worker():
            try:
                if len(task_ids) == 1:
                    payload = run_module_test(
                        task_ids[0], run_cfg, BASE_DIR, mode=mode,
                        expectation=expectation,
                        stop_check=self.stop_event.is_set,
                        pause_check=self.pause_event.is_set,
                        on_log=self._append_module_test_log,
                        on_screenshot=self._update_preview if mode == "live" else None,
                        overrides=overrides_by_task.get(task_ids[0]))
                else:
                    payload = run_many_module_tests(
                        task_ids, run_cfg, BASE_DIR, mode=mode,
                        expectation=expectation,
                        stop_check=self.stop_event.is_set,
                        pause_check=self.pause_event.is_set,
                        on_log=self._append_module_test_log,
                        on_progress=_progress,
                        on_screenshot=self._update_preview if mode == "live" else None,
                        overrides_by_task=overrides_by_task)
            except Exception as exc:  # harness 本身不抛，这里只兜底
                logging.getLogger("nmd3.gui").exception("模块测试异常: %s", exc)
                payload = {"task_id": task_ids[0], "display_name": task_ids[0],
                           "mode": mode, "mode_label": mode, "verdict": "error",
                           "verdict_label": "异常", "duration_sec": 0,
                           "summary": str(exc), "checks": [], "details": [],
                           "expectation": expectation, "report_path": ""}
            self._test_queue.put(("done", payload))

        self._worker_completion_pending = True
        self.worker_thread = threading.Thread(target=_worker, daemon=True)
        self.worker_thread.start()
        self._route_show_comparison()

    def _on_module_test_finished(self, report: dict) -> None:
        if self._run_lock is not None:
            self._run_lock.release()
            self._run_lock = None
        self.worker_thread = None
        self._worker_completion_pending = False
        skip_ev = self.__dict__.get("skip_event")
        if skip_ev is not None:
            skip_ev.clear()
        skip_lock = self.__dict__.get("_skip_lock")
        preskip = self.__dict__.get("_preskip_task_ids")
        if preskip is not None:
            if skip_lock is not None:
                with skip_lock:
                    preskip.clear()
            else:
                preskip.clear()
        self._running_task_id = ""
        for tid, sb in (self.__dict__.get("_task_skip_btns") or {}).items():
            sb.grid_remove()
            for w in (self.__dict__.get("_task_row_widgets") or {}).get(tid, ()):
                if w is not sb:
                    try:
                        w.configure(cursor="")
                    except Exception:
                        pass
        self._route_show_comparison()
        self._test_live_status = {}
        is_batch = isinstance(report, dict) and report.get("kind") == "batch"
        if is_batch:
            self._test_batch = report
            # 判定按钮作用于当前选中模块在本次批量中的报告
            self._test_report = next(
                (r for r in report.get("reports", [])
                 if r.get("task_id") == self._test_selected_id), None)
        else:
            self._test_batch = None
            self._test_report = report
        self.btn_test_run.set_state("normal")
        self.btn_test_stop.set_state("disabled")
        self.btn_start_once.set_state("normal")
        self.btn_start_daemon.set_state("normal")
        for qb in self._quick_buttons:
            qb.set_state("normal")
        self.btn_pause.set_state("disabled")
        self.btn_pause.set_text("⏸ 暂停")
        self.btn_stop.set_state("disabled")
        if is_batch:
            text = format_batch_text(report)
            logs = [ln for r in report.get("reports", []) for ln in r.get("logs", [])]
            if logs:
                text += "\n\n--- 运行日志（尾部）---\n" + "\n".join(logs[-40:])
            self._show_module_test_text(text)
            self._refresh_module_test_list()
            counts = report.get("counts", {})
            status = "error" if (counts.get("fail") or counts.get("error")) else (
                "ok" if counts.get("pass", 0) == report.get("total", 0) else "partial")
            self._show_completion_toast(
                status, f"批量测试完成：共 {report.get('total', 0)} 个",
                format_batch_text(report).splitlines()[0][:180])
            return
        text = format_report_text(report)
        if report.get("logs"):
            text += "\n\n--- 运行日志（尾部）---\n" + "\n".join(report["logs"][-40:])
        self._show_module_test_text(text)
        self._refresh_module_test_list()
        status = {"pass": "ok", "partial": "partial", "skipped": "partial"}.get(
            report.get("verdict"), "error")
        self._show_completion_toast(
            status, f"单模块测试：{report.get('verdict_label', '')}",
            report.get("summary", "")[:180])

    def _run_doctor(self) -> None:
        from nmd3.core.doctor import format_doctor_text, run_doctor
        try:
            cfg = self._collect_ui_into_cfg(copy.deepcopy(self.cfg), strict=True)
        except tk.TclError as exc:
            messagebox.showwarning("配置有误", str(exc))
            return
        result = run_doctor(cfg, BASE_DIR)
        self._show_module_test_text(format_doctor_text(result))

    def _copy_module_test_report(self) -> None:
        if not self._test_report and not self._test_batch:
            messagebox.showinfo("单模块测试", "还没有测试报告，先跑一次测试。")
            return
        self.clipboard_clear()
        self.clipboard_append(
            format_batch_text(self._test_batch) if self._test_batch
            else format_report_text(self._test_report))
        self.update()
        messagebox.showinfo("单模块测试", "报告已复制，可直接粘贴用于反馈定位问题。")

    def _judge_module_test(self, user_verdict: str) -> None:
        if (not self._test_report or self._test_report.get("task_id") != self._test_selected_id
                or self._test_report.get("verdict") == "not_run"):
            messagebox.showinfo(
                "单模块测试",
                "当前选中模块没有可判定的本次报告，请先执行测试。")
            return
        record_user_verdict(self._test_report, user_verdict,
                            self._test_note_var.get().strip(), BASE_DIR, self.cfg)
        if self._test_batch:
            self._show_module_test_text(format_batch_text(self._test_batch))
        else:
            self._show_module_test_text(format_report_text(self._test_report))
        self._refresh_module_test_list()

    # ==================== RIGHT PANEL: Live Preview + Task Flow + Console ====================

    def _build_right_panel(self, parent: tk.Frame) -> None:
        t = self.theme

        # 1. Live Screen Preview Card
        p_card = tk.Frame(parent, bg=t["surface"], highlightbackground=t["border"], highlightthickness=1, padx=10, pady=8)
        p_card.pack(fill="x", pady=(0, 8))
        p_hdr = tk.Frame(p_card, bg=t["surface"])
        p_hdr.pack(fill="x", pady=(0, 6))
        tk.Label(p_hdr, text="实时画卷预览", bg=t["surface"], fg=t["text"], font=(FONT_FAMILY, 9, "bold")).pack(side="left")
        self.lbl_conn_badge = tk.Label(p_hdr, text="● 待连接", bg=t["surface"], fg=t["text_muted"], font=(FONT_FAMILY, 8))
        self.lbl_conn_badge.pack(side="right")

        self.preview_label = tk.Label(
            p_card,
            text="点击上方「一键日常」或左侧快捷单跑\n即刻同步显示模拟器画面",
            bg=t["log_bg"],
            fg=t["text_muted"],
            font=(FONT_FAMILY, 9),
            width=48,
            height=11,
            anchor="center",
            justify="center",
        )
        self.preview_label.pack(fill="x")

        # 2. Module Execution Flow Card
        s_card = tk.Frame(parent, bg=t["surface"], highlightbackground=t["border"], highlightthickness=1, padx=10, pady=8)
        s_card.pack(fill="x", pady=(0, 8))
        s_hdr = tk.Frame(s_card, bg=t["surface"])
        s_hdr.pack(fill="x", pady=(0, 5))
        tk.Label(s_hdr, text="模块执行进度", bg=t["surface"], fg=t["text"], font=(FONT_FAMILY, 9, "bold")).pack(side="left")
        tk.Label(s_hdr, text="运行中点模块/跳过可跳过继续", bg=t["surface"], fg=t["text_muted"], font=(FONT_FAMILY, 8)).pack(side="right")

        s_wrap = tk.Frame(s_card, bg=t["surface"], height=168)
        s_wrap.pack(fill="x")
        s_wrap.pack_propagate(False)
        s_canvas = tk.Canvas(s_wrap, bg=t["surface"], highlightthickness=0, bd=0)
        s_sb = ttk.Scrollbar(s_wrap, orient="vertical", command=s_canvas.yview)
        s_inner = tk.Frame(s_canvas, bg=t["surface"])
        s_inner.bind("<Configure>", lambda _e: s_canvas.configure(scrollregion=s_canvas.bbox("all")))
        window = s_canvas.create_window((0, 0), window=s_inner, anchor="nw")
        s_canvas.bind("<Configure>", lambda e: s_canvas.itemconfigure(window, width=e.width))
        s_canvas.configure(yscrollcommand=s_sb.set)
        s_sb.pack(side="right", fill="y")
        s_canvas.pack(side="left", fill="both", expand=True)
        self._status_canvas = s_canvas
        self._task_details = {}
        self._task_skip_btns = {}
        self._task_row_widgets = {}
        self._task_row_index.clear()

        def fit_text(event):
            # Both labels fill their grid cells. Account for Tk's internal padding.
            width = max(1, event.width - 8)
            if int(event.widget.cget("wraplength")) != width:
                event.widget.configure(wraplength=width)

        for i, cls in enumerate(TASK_CLASSES):
            row_bg = t["surface"] if i % 2 == 0 else t["surface_alt"]
            rf = tk.Frame(s_inner, bg=row_bg)
            rf.pack(fill="x", pady=1)
            dot = tk.Label(rf, text="○", bg=row_bg, fg=t["text_muted"], font=(FONT_FAMILY, 8), width=2)
            rf.columnconfigure(1, weight=1)
            dot.grid(row=0, column=0, sticky="nw")
            name = tk.Label(rf, text=cls.display_name, bg=row_bg, fg=t["text"],
                            font=(FONT_FAMILY, 8), wraplength=240, anchor="w", justify="left")
            name.grid(row=0, column=1, sticky="ew")
            st_lbl = tk.Label(rf, text="待运行", bg=row_bg, fg=t["text_muted"],
                              font=(FONT_FAMILY, 8, "bold"), anchor="e")
            st_lbl.grid(row=0, column=2, sticky="ne", padx=(4, 2))
            skip_btn = tk.Label(
                rf, text="跳过", bg=t["surface_alt"] if i % 2 == 0 else t["surface"],
                fg=t["text_sub"], font=(FONT_FAMILY, 8), padx=4, pady=0, cursor="hand2",
            )
            skip_btn.grid(row=0, column=3, sticky="ne", padx=(2, 2))
            skip_btn.grid_remove()
            detail = tk.Label(rf, bg=row_bg, fg=t["text_sub"], font=(FONT_FAMILY, 8),
                              wraplength=310, anchor="w", justify="left")
            detail.grid(row=1, column=1, columnspan=3, sticky="ew", padx=(0, 4), pady=(0, 3))
            detail.grid_remove()
            name.bind("<Configure>", fit_text)
            detail.bind("<Configure>", fit_text)
            row_widgets = [rf, dot, name, st_lbl, skip_btn]
            for w in row_widgets:
                w.bind("<Button-1>", lambda _e, tid=cls.task_id: self._on_progress_row_click(tid))
            self._task_details[cls.task_id] = detail
            self._task_status_dots[cls.task_id] = dot
            self._task_status_labels[cls.task_id] = st_lbl
            self._task_skip_btns[cls.task_id] = skip_btn
            self._task_row_widgets[cls.task_id] = row_widgets
            self._task_row_index[cls.task_id] = i

        # 3. Dark Ink Console Card
        l_card = tk.Frame(parent, bg=t["surface"], highlightbackground=t["border"], highlightthickness=1, padx=10, pady=8)
        l_card.pack(fill="both", expand=True)
        tk.Label(l_card, text="实时运行日志", bg=t["surface"], fg=t["text"], font=(FONT_FAMILY, 9, "bold")).pack(anchor="w", pady=(0, 5))
        self.log_text = scrolledtext.ScrolledText(
            l_card,
            height=10,
            font=("Consolas", 8),
            bg=t["log_bg"],
            fg=t["log_fg"],
            insertbackground=t["accent"],
            relief="flat",
            state="disabled",
            padx=6,
            pady=5,
        )
        self.log_text.tag_configure("INFO", foreground="#CBD5E1")
        self.log_text.tag_configure("STEP", foreground="#38BDF8")
        self.log_text.tag_configure("SUCCESS", foreground="#34D399")
        self.log_text.tag_configure("WARNING", foreground="#FBBF24")
        self.log_text.tag_configure("ERROR", foreground="#FB7185")
        self.log_text.pack(fill="both", expand=True)

    # ==================== CONFIG PERSISTENCE & PRESETS ====================

    def _set_nested(self, root: dict, dotted: str, value) -> None:
        parts = dotted.split(".")
        cur = root
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = value

    def _save_ui_to_config(self, silent: bool = False) -> bool:
        try:
            return self._save_ui_to_config_inner(silent=silent)
        except tk.TclError as e:
            # e.g. a Spinbox cleared to "" -> IntVar.get() raises; surface it
            # instead of silently doing nothing (pythonw hides tracebacks).
            messagebox.showwarning("配置未保存", f"有数字输入框为空或不是数字，请检查后重试。\n{e}")
            return False

    def _save_ui_to_config_inner(self, silent: bool = False) -> bool:
        pending = self._collect_ui_into_cfg(copy.deepcopy(self.cfg), strict=True)
        # 不再强制覆盖 region.max_runs / bounty auto_join/camp 及各上限：
        # 保存时保留 config 中已有的值（GUI 无对应控件时也不得擅自改）。

        pending.setdefault("ui", {})["theme"] = self.theme_name
        save_config(pending, CONFIG_PATH)
        self.cfg = pending
        if not silent:
            logging.getLogger("nmd3.gui").info("配置已保存到 %s", CONFIG_PATH)
        return True

    def _save_as_new_preset(self) -> None:
        name = simpledialog.askstring("新增配置模板", "请输入新模板名称（如：大号全日常 / 专蹲SS+ / 省勾玉）：", parent=self)
        if not name or not name.strip():
            return
        clean_name = name.strip()
        if not self._save_ui_to_config(silent=True):
            return
        save_preset(self.cfg, PRESETS_DIR, clean_name)
        self._selected_preset_name = clean_name
        self.preset_combo.configure(values=list_presets(PRESETS_DIR))
        self.preset_var.set(clean_name)
        messagebox.showinfo("新增模板", f"已将当前配置保存为模板「{clean_name}」！以后可在下拉框选择它并点「加载配置」一键切换。")

    def _overwrite_selected_preset(self) -> None:
        name = self.preset_var.get().strip()
        if not name:
            self._save_as_new_preset()
            return
        if not self._save_ui_to_config(silent=True):
            return
        save_preset(self.cfg, PRESETS_DIR, name)
        self._selected_preset_name = name
        self.preset_combo.configure(values=list_presets(PRESETS_DIR))
        messagebox.showinfo("保存配置", f"已覆盖保存模板「{name}」！")

    def _load_selected_preset(self) -> None:
        if self._route_busy():
            messagebox.showinfo("正在运行", "请先停止任务、录制或验证后加载配置模板。")
            return
        avail = list_presets(PRESETS_DIR)
        name = self.preset_var.get().strip()
        if not avail:
            messagebox.showinfo(
                "当前暂无命名模板",
                "你点右上角「💾 保存」的配置已直接写入 config.yaml 并自动生效，直接运行即可，无需手动点「加载配置」！\n\n"
                "如需保存多套可切换方案（如：大号 / 小号），请先点「新增配置」起个模板名字。",
            )
            return
        if not name or name not in avail:
            messagebox.showwarning("加载模板", "请先在「配置模板列表」下拉框中选择一个已保存的模板。")
            return
        self.cfg = load_preset(PRESETS_DIR, name)
        save_config(self.cfg, CONFIG_PATH)
        self._selected_preset_name = name
        new_theme = str(self.cfg.get("ui", {}).get("theme", self.theme_name))
        if new_theme in THEMES and new_theme != self.theme_name:
            self.theme_name = new_theme
            self.theme = THEMES[new_theme]
            self.icons = IconCache(self.theme)
            self.configure(bg=self.theme["bg"])
            self._apply_ttk_theme()
        self.log_dir = BASE_DIR / self.cfg.get("logging", {}).get("log_dir", "logs")
        self.history_store = HistoryStore(self.log_dir)
        self._test_overrides.clear()
        self._test_options_rendered_for = ""
        self._test_option_committers = []
        self.vars.clear()
        self._task_status_labels.clear()
        self._task_status_dots.clear()
        self._task_row_index.clear()
        self._quick_buttons.clear()
        self._quick_button_map.clear()
        self._seasonal_frames.clear()
        self._build_ui()
        messagebox.showinfo("加载模板", f"已加载模板「{name}」并刷新界面！")

    def _rename_selected_preset(self) -> None:
        old_name = self.preset_var.get().strip()
        if not old_name or old_name not in list_presets(PRESETS_DIR):
            messagebox.showwarning("修改名称", "请先选择一个已保存的配置模板。")
            return
        new_name = simpledialog.askstring("修改模板名称", f"将「{old_name}」重命名为：", initialvalue=old_name, parent=self)
        if not new_name or not new_name.strip() or new_name.strip() == old_name:
            return
        renamed = rename_preset(PRESETS_DIR, old_name, new_name.strip())
        if not renamed:
            messagebox.showwarning("修改名称", f"模板「{new_name.strip()}」已存在或名称无效，未做任何修改。")
        if renamed:
            self._selected_preset_name = renamed
            self.preset_combo.configure(values=list_presets(PRESETS_DIR))
            self.preset_var.set(renamed)
            messagebox.showinfo("修改名称", f"已重命名为「{renamed}」！")

    def _delete_selected_preset(self) -> None:
        name = self.preset_var.get().strip()
        if name and not messagebox.askyesno("删除模板", f"确定删除配置模板「{name}」吗？此操作不可恢复。"):
            return
        if name and delete_preset(PRESETS_DIR, name):
            if self._selected_preset_name == name:
                self._selected_preset_name = ""
            avail = list_presets(PRESETS_DIR)
            self.preset_combo.configure(values=avail)
            self.preset_var.set(avail[0] if avail else "")
            messagebox.showinfo("删除模板", f"已删除模板「{name}」。")

    def _clean_screenshots(self) -> None:
        removed = 0
        for sub in ("rewards", "errors"):
            d = self.log_dir / sub
            if d.exists():
                for f in d.glob("*.png"):
                    try:
                        f.unlink()
                        removed += 1
                    except OSError:
                        pass
        messagebox.showinfo("清理截图", f"已清理 {removed} 张历史功能/报错截图。")

    def _clear_redeem_ledger(self) -> None:
        from nmd3.core.gift_codes import GiftCodeLedger

        cnt = GiftCodeLedger(self.log_dir / "redeemed_codes.json").clear()
        messagebox.showinfo("清空已兑换台账", f"已清空 {cnt} 条历史兑换码记录，下次将重新检测所有有效码。")

    def _probe_emulator_connection(self) -> None:
        if self._probe_running:
            return
        if self._route_busy():
            messagebox.showinfo("正在运行", "请先停止任务、录制或验证后检测连接。")
            return
        if not self._save_ui_to_config(silent=True):
            return
        self._probe_running = True
        self._route_show_comparison()
        probe_cfg = copy.deepcopy(self.cfg)

        def _worker():
            try:
                from nmd3.core.adb_client import AdbClient

                with InstanceLock(BASE_DIR):
                    adb = AdbClient(probe_cfg.get("emulator", {}), probe_cfg.get("safety", {}))
                    serial = adb.connect()
                    adb._auto_detect_game_package()
                msg = f"连接成功！\n设备端口: {serial}\n分辨率: {adb.actual_w}x{adb.actual_h}\n游戏渠道包: {adb.game_package or '自动识别'}"
                self.after(0, lambda: self.lbl_conn_badge.configure(text=f"● {serial}", fg=self.theme["success"]))
                self.after(0, lambda: messagebox.showinfo("模拟器连接检测", msg))
            except Exception as e:
                self.after(0, lambda err=str(e): messagebox.showerror("模拟器连接检测", f"连接失败：{err}"))
            finally:
                self._probe_running = False
                self.after(0, self._route_show_comparison)

        threading.Thread(target=_worker, daemon=True).start()

    # ==================== HISTORY & EXECUTION CONTROL ====================

    def _refresh_history_view(self) -> None:
        if not hasattr(self, "history_tree"):
            return
        self._history_records = self.history_store.load_all()
        for item in self.history_tree.get_children():
            self.history_tree.delete(item)
        for idx, rec in enumerate(reversed(self._history_records)):
            st = rec.get("stats", {})
            stats_str = f"{st.get('ok', 0)}/{st.get('partial', 0)}/{st.get('skipped', 0)}/{st.get('error', 0)}"
            res_str = self.history_store.format_resource_delta(rec.get("resources_before", {}), rec.get("resources_after", {}))
            self.history_tree.insert(
                "",
                "end",
                iid=str(idx),
                values=(rec.get("started_at", ""), rec.get("mode", ""), f"{rec.get('duration_sec', 0):.0f}s", stats_str, res_str),
            )
        if self._history_records:
            self.history_tree.selection_set("0")
            self._show_history_detail(self._history_records[-1])

    def _on_history_select(self, _e=None) -> None:
        sel = self.history_tree.selection()
        if not sel:
            return
        rev_idx = int(sel[0])
        actual_idx = len(self._history_records) - 1 - rev_idx
        if 0 <= actual_idx < len(self._history_records):
            self._show_history_detail(self._history_records[actual_idx])

    def _show_history_detail(self, rec: dict) -> None:
        txt = self.history_store.format_record_detail(rec)
        self.history_detail.configure(state="normal")
        self.history_detail.delete("1.0", "end")
        self.history_detail.insert("end", txt)
        self.history_detail.configure(state="disabled")

    def _open_log_folder(self) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        os.startfile(str(self.log_dir))

    def _open_rewards_folder(self) -> None:
        p = self.log_dir / "rewards"
        p.mkdir(parents=True, exist_ok=True)
        os.startfile(str(p))

    def _update_preview(self, bgr: np.ndarray) -> None:
        now = time.monotonic()
        if now - getattr(self, "_last_preview_ts", 0.0) < 0.12:
            return
        self._last_preview_ts = now
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        im = Image.fromarray(rgb).resize((392, 220), Image.Resampling.BILINEAR)

        def _apply():
            if not self.winfo_exists():
                return
            self._preview_photo = ImageTk.PhotoImage(im)
            self.preview_label.configure(image=self._preview_photo, text="", width=392, height=220)
            self.lbl_conn_badge.configure(text="● 运行中", fg=self.theme["success"])

        try:
            self.after(0, _apply)
        except Exception:
            pass

    def _apply_quick_banner(self, status: str, title: str, detail: str) -> None:
        """Update the inline one-stop result banner cleanly across all 3 ink themes."""
        self._last_banner_state = (status, title, detail)
        if not hasattr(self, "quick_banner_frame"):
            return
        t = self.theme
        bar_color = {
            "idle": t["border"],
            "running": t["accent"],
            "ok": t["success"],
            "partial": t["warn"],
            "error": t["danger"],
        }.get(status, t["accent"])
        title_color = t["text"] if status == "idle" else bar_color
        try:
            self.quick_banner_bar.configure(bg=bar_color)
            self.quick_banner_frame.configure(highlightbackground=bar_color if status != "idle" else t["border"])
            self.quick_banner_title.configure(text=title, fg=title_color)
            self.quick_banner_detail.configure(text=detail, fg=t["text_sub"])
        except Exception:
            pass

    def _dismiss_toast(self) -> None:
        if self._toast_after_id is not None:
            try:
                self.after_cancel(self._toast_after_id)
            except Exception:
                pass
            self._toast_after_id = None
        if self._toast_frame is not None:
            try:
                self._toast_frame.destroy()
            except Exception:
                pass
            self._toast_frame = None

    def _show_completion_toast(self, status: str, title: str, detail: str, duration_ms: int = 6500) -> None:
        """Show a sleek non-blocking bottom-right water-ink completion toast (auto-closes, never blocks UI!)."""
        self._dismiss_toast()
        t = self.theme
        accent_c = {
            "ok": t["success"],
            "partial": t["warn"],
            "error": t["danger"],
        }.get(status, t["accent"])

        try:
            frame = tk.Frame(
                self,
                bg=t["surface"],
                highlightbackground=accent_c,
                highlightthickness=2,
                padx=12,
                pady=10,
            )
            bar = tk.Frame(frame, bg=accent_c, width=4)
            bar.pack(side="left", fill="y", padx=(0, 10))
            body = tk.Frame(frame, bg=t["surface"])
            body.pack(side="left", fill="both", expand=True)

            hdr = tk.Frame(body, bg=t["surface"])
            hdr.pack(fill="x")
            tk.Label(
                hdr, text=title, bg=t["surface"], fg=accent_c, font=(FONT_FAMILY, 9, "bold"), anchor="w"
            ).pack(side="left", fill="x", expand=True)
            close_lbl = tk.Label(
                hdr, text="✕", bg=t["surface"], fg=t["text_muted"], font=(FONT_FAMILY, 9, "bold"), cursor="hand2", padx=4
            )
            close_lbl.pack(side="right")
            close_lbl.bind("<Button-1>", lambda _e: self._dismiss_toast())

            tk.Label(
                body,
                text=detail,
                bg=t["surface"],
                fg=t["text"],
                font=(FONT_FAMILY, 8),
                anchor="w",
                justify="left",
                wraplength=340,
            ).pack(fill="x", pady=(4, 0))

            frame.place(relx=1.0, rely=1.0, anchor="se", x=-18, y=-18)
            frame.lift()
            self._toast_frame = frame
            self._toast_after_id = self.after(duration_ms, self._dismiss_toast)
        except Exception:
            pass

        # Soft non-blocking completion chime on Windows
        try:
            import winsound

            winsound.MessageBeep(winsound.MB_ICONEXCLAMATION if status == "error" else winsound.MB_OK)
        except Exception:
            pass

    @staticmethod
    def _strip_leading_emoji(label: str) -> str:
        parts = label.split(" ", 1)
        return parts[1] if len(parts) == 2 else label

    def _is_task_preskipped(self, task_id: str) -> bool:
        with self._skip_lock:
            return task_id in self._preskip_task_ids

    def _on_progress_row_click(self, task_id: str) -> None:
        """Click a running or pending module row (or its inline 跳过 pill) in 「模块执行进度」:
        - Running module: immediately skip it, safely return Home, and continue the next module!
        - Pending module: toggle pre-skip (将跳过 / 撤销) before runner reaches it.
        """
        if not (self.worker_thread is not None and self.worker_thread.is_alive()):
            return
        t = self.theme
        state = self._task_display_states.get(task_id, "")
        disp = self._task_display_names.get(task_id, task_id)
        if state == "running" or task_id == self._running_task_id:
            if self.skip_event.is_set():
                return
            self.skip_event.set()
            if self.pause_event.is_set():
                self.pause_event.clear()
                self.btn_pause.set_text("⏸ 暂停")
            lbl = self._task_status_labels.get(task_id)
            if lbl:
                lbl.configure(text="跳过中...", fg=t["warn"])
            sb = self._task_skip_btns.get(task_id)
            if sb:
                sb.configure(text="跳过中...", fg=t["text_muted"])
            logging.getLogger("nmd3.gui").warning(
                "[手动跳过] 已请求跳过当前模块「%s」，正在安全退回主界面并继续后续模块...",
                disp,
            )
            return
        if state in ("pending", "preskipped"):
            with self._skip_lock:
                if task_id in self._preskip_task_ids:
                    self._preskip_task_ids.remove(task_id)
                    preskipped = False
                else:
                    self._preskip_task_ids.add(task_id)
                    preskipped = True
            self._task_display_states[task_id] = "preskipped" if preskipped else "pending"
            dot = self._task_status_dots.get(task_id)
            lbl = self._task_status_labels.get(task_id)
            sb = self._task_skip_btns.get(task_id)
            if preskipped:
                if dot:
                    dot.configure(text="⏭", fg=t["warn"])
                if lbl:
                    lbl.configure(text="将跳过", fg=t["warn"])
                if sb:
                    sb.configure(text="撤销", fg=t["warn"])
                logging.getLogger("nmd3.gui").info("[手动跳过] 已预设跳过待运行模块「%s」（再次点击可撤销）。", disp)
            else:
                if dot:
                    dot.configure(text="○", fg=t["text_muted"])
                if lbl:
                    lbl.configure(text="待运行", fg=t["text_muted"])
                if sb:
                    sb.configure(text="跳过", fg=t["text_sub"])
                logging.getLogger("nmd3.gui").info("[手动跳过] 已取消预设跳过模块「%s」，将正常执行。", disp)

    def _update_task_status(self, task_id: str, status: str, summary: str) -> None:
        from nmd3.core.task_progress import progress_state
        display_state = progress_state(task_id, status, summary)
        t = self.theme
        color_map = {
            "running": t["accent"],
            "ok": t["success"],
            "partial": t["warn"],
            "skipped": t["text_muted"],
            "error": t["danger"],
            "completed": t["success"], "checked": t["accent"], "waiting": t["warn"],
        }
        dot_map = {"running": "▶", "ok": "✓", "partial": "△", "skipped": "○", "error": "✕",
                   "completed": "✓", "checked": "✓", "waiting": "◷"}

        def _apply():
            states = self.__dict__.get("_task_display_states")
            if states is not None:
                states[task_id] = display_state
            if status == "running":
                self._running_task_id = task_id
            elif self.__dict__.get("_running_task_id") == task_id:
                self._running_task_id = ""
            lbl = self._task_status_labels.get(task_id)
            dot = self._task_status_dots.get(task_id)
            sb = (self.__dict__.get("_task_skip_btns") or {}).get(task_id)
            wt = self.__dict__.get("worker_thread")
            c = color_map.get(display_state, t["text_sub"])
            if dot:
                dot.configure(text=dot_map.get(display_state, "○"), fg=c)
            if sb:
                if status == "running" and wt is not None and wt.is_alive():
                    sb.configure(text="⏭ 跳过", fg=t["warn"])
                    sb.grid()
                else:
                    sb.grid_remove()
                    for w in (self.__dict__.get("_task_row_widgets") or {}).get(task_id, ()):
                        if w is not sb:
                            try:
                                w.configure(cursor="")
                            except Exception:
                                pass
            if lbl:
                status_text = {"running": "执行中", "ok": "已完成", "partial": "未完成",
                               "skipped": "已跳过", "error": "异常", "completed": "今日已完成",
                               "checked": "已巡检", "waiting": "等待复查"}.get(display_state, "待运行")
                lbl.configure(text=status_text, fg=c)
                detail = self._task_details[task_id]
                detail.configure(text=summary or "")
                if summary and summary != status_text:
                    detail.grid()
                else:
                    detail.grid_remove()
                # A wrapped result may occupy several lines. Scroll by actual
                # row bounds after layout, keeping the title visible.
                canvas, row = self._status_canvas, lbl.master
                def reveal():
                    if not canvas.winfo_exists() or not row.winfo_exists():
                        return
                    box = canvas.bbox("all")
                    if not box:
                        return
                    height = max(1, box[3] - box[1])
                    top, bottom = canvas.yview()
                    y, h = row.winfo_y(), row.winfo_height()
                    if y < top*height or y+h > bottom*height:
                        canvas.yview_moveto(max(0, y - 4) / height)
                canvas.after_idle(lambda: canvas.after_idle(reveal))
            # Update matching Quick One-Stop button badge & inline banner live!
            if task_id in self._quick_button_map:
                qb, orig_lbl = self._quick_button_map[task_id]
                short_name = self._strip_leading_emoji(orig_lbl)
                if status == "running":
                    qb.set_text("⏳ 运行中...")
                    self._apply_quick_banner(
                        "running",
                        f"⏳ 正在执行「{orig_lbl}」...",
                        "正在自动扫描模块任务是否已满（已满将直接退出，未满则自动完成），详见右侧日志。",
                    )
                elif status == "ok":
                    qb.set_text(f"✓ {short_name}")
                    self._apply_quick_banner("ok", f"✓ 「{orig_lbl}」已完成", summary)
                elif status == "partial":
                    qb.set_text(f"△ {short_name}")
                    self._apply_quick_banner("partial", f"△ 「{orig_lbl}」部分完成", summary)
                elif status == "skipped":
                    qb.set_text(f"○ {short_name}")
                    self._apply_quick_banner("idle", f"○ 「{orig_lbl}」已跳过", summary)
                elif status == "error":
                    qb.set_text(f"✕ {short_name}")
                    self._apply_quick_banner("error", f"✕ 「{orig_lbl}」执行异常", summary)

        self.after(0, _apply)

    def _start_single_task(self, task_id: str) -> None:
        self._start_run(daemon=False, only_task_ids=[task_id])

    def _start_run(self, daemon: bool = False, only_task_ids: Optional[List[str]] = None) -> None:
        if self._route_busy():
            messagebox.showinfo("正在运行", "请先停止当前任务、录制、验证或连接检查，再启动新任务。")
            return
        if not self._save_ui_to_config(silent=True):
            return
        try:
            self._run_lock = InstanceLock(BASE_DIR).acquire()
        except AlreadyRunningError as e:
            messagebox.showwarning("已在运行", str(e))
            return
        run_cfg = copy.deepcopy(self.cfg)  # edits during the run must not mutate the running config
        self.stop_event.clear()
        self.pause_event.clear()
        self.skip_event.clear()
        with self._skip_lock:
            self._preskip_task_ids.clear()
        self._running_task_id = ""
        self._task_display_states.clear()

        target_only = set(only_task_ids) if only_task_ids else None
        for tid, lbl in self._task_status_labels.items():
            self._task_details[tid].grid_remove()
            self._task_details[tid].configure(text="")
            sb = self._task_skip_btns.get(tid)
            if target_only is not None and tid not in target_only:
                self._task_display_states[tid] = "disabled"
                lbl.configure(text="—", fg=self.theme["text_muted"])
                if sb:
                    sb.grid_remove()
                for w in self._task_row_widgets.get(tid, ()):
                    if w is not sb:
                        try:
                            w.configure(cursor="")
                        except Exception:
                            pass
            else:
                self._task_display_states[tid] = "pending"
                lbl.configure(text="待运行", fg=self.theme["text_muted"])
                if sb:
                    sb.configure(text="跳过", fg=self.theme["text_sub"])
                    sb.grid()
                for w in self._task_row_widgets.get(tid, ()):
                    try:
                        w.configure(cursor="hand2")
                    except Exception:
                        pass
            if tid in self._task_status_dots:
                self._task_status_dots[tid].configure(text="○", fg=self.theme["text_muted"])

        # Restore original label on the quick button(s) about to run
        for tid, (qb, orig_lbl) in self._quick_button_map.items():
            if target_only is None or tid in target_only:
                qb.set_text(orig_lbl)
        if only_task_ids and len(only_task_ids) == 1 and only_task_ids[0] in self._quick_button_map:
            _, orig_lbl = self._quick_button_map[only_task_ids[0]]
            self._apply_quick_banner("running", f"⏳ 正在启动「{orig_lbl}」...", "正在连接模拟器并进入该一站式板块...")
        elif not daemon:
            self._apply_quick_banner("running", "⏳ 正在执行全量一键日常...", "按同入口一站式顺序扫描并清理全部已勾选日常模块。")

        self.btn_start_once.set_state("disabled")
        self.btn_start_daemon.set_state("disabled")
        for qb in self._quick_buttons:
            qb.set_state("disabled")
        if self.__dict__.get("btn_test_run") is not None:
            self.btn_test_run.set_state("disabled")
        self.btn_pause.set_state("normal")
        self.btn_pause.set_text("⏸ 暂停")
        self.btn_stop.set_state("normal")
        self.btn_stop.set_text("■ 停止")

        def _worker():
            run_results = []
            run_error = ""
            run_cancelled = False
            try:
                runner = DailyRunner(
                    run_cfg,
                    BASE_DIR,
                    stop_check=self.stop_event.is_set,
                    pause_check=self.pause_event.is_set,
                    on_task_update=self._update_task_status,
                    on_screenshot=self._update_preview,
                    on_history_saved=lambda _r: self.after(0, self._refresh_history_view),
                    skip_check=self.skip_event.is_set,
                    consume_skip=self.skip_event.clear,
                    preskip_check=self._is_task_preskipped,
                )
                if daemon:
                    runner.run_daemon()
                else:
                    run_results = runner.run_once(
                        only_task_ids=only_task_ids,
                        mode_label="快捷单跑" if only_task_ids else None,
                    )
                run_cancelled = self.stop_event.is_set()
            except StopRequested:
                run_cancelled = True
                logging.getLogger("nmd3.gui").info("任务已按用户请求停止。")
            except LicenseError as le:
                run_error = str(le)
                logging.getLogger("nmd3.gui").warning("[授权] 任务已中止：%s", le)
                self.after(0, lambda: self._handle_license_expired(get_license_manager().check_local()))
            except Exception as e:
                run_error = str(e)
                logging.getLogger("nmd3.gui").exception("执行异常: %s", e)
            finally:
                self.after(
                    0,
                    lambda res=run_results, tids=only_task_ids, err=run_error, cancelled=run_cancelled: self._on_worker_finished(
                        res, tids, err, cancelled
                    ),
                )

        self._worker_completion_pending = True
        self.worker_thread = threading.Thread(target=_worker, daemon=True)
        self.worker_thread.start()
        self._route_show_comparison()

    def _on_worker_finished(
        self,
        run_results: Optional[list] = None,
        only_task_ids: Optional[List[str]] = None,
        run_error: str = "",
        run_cancelled: bool = False,
    ) -> None:
        if self._run_lock is not None:
            self._run_lock.release()
            self._run_lock = None
        self.worker_thread = None
        self._worker_completion_pending = False
        skip_ev = self.__dict__.get("skip_event")
        if skip_ev is not None:
            skip_ev.clear()
        skip_lock = self.__dict__.get("_skip_lock")
        preskip = self.__dict__.get("_preskip_task_ids")
        if preskip is not None:
            if skip_lock is not None:
                with skip_lock:
                    preskip.clear()
            else:
                preskip.clear()
        self._running_task_id = ""
        for tid, sb in (self.__dict__.get("_task_skip_btns") or {}).items():
            sb.grid_remove()
            for w in (self.__dict__.get("_task_row_widgets") or {}).get(tid, ()):
                if w is not sb:
                    try:
                        w.configure(cursor="")
                    except Exception:
                        pass
        self._route_show_comparison()
        self.btn_start_once.set_state("normal")
        self.btn_start_daemon.set_state("normal")
        for qb in self._quick_buttons:
            qb.set_state("normal")
        if self.__dict__.get("btn_test_run") is not None:
            self.btn_test_run.set_state("normal")
        self.btn_pause.set_state("disabled")
        self.btn_pause.set_text("⏸ 暂停")
        self.btn_stop.set_state("disabled")

        # Reset any quick buttons still displaying "⏳ 运行中..." (e.g. cancelled/errored/skipped before callback)
        for _tid, (qb, orig_lbl) in (self.__dict__.get("_quick_button_map") or {}).items():
            if getattr(qb, "_text", "") == "⏳ 运行中...":
                qb.set_text(orig_lbl)

        if run_error:
            self.lbl_conn_badge.configure(text="✕ 执行异常", fg=self.theme["danger"])
            self._apply_quick_banner("error", "✕ 执行出现异常", run_error[:180])
            self._show_completion_toast("error", "✕ 执行异常", run_error[:180])
            return

        if run_cancelled:
            detail = "任务已按请求停止；如有已完成模块，可在「战果历史」中查看。"
            self.lbl_conn_badge.configure(text="⏹ 已停止", fg=self.theme["warn"])
            self._apply_quick_banner("partial", "⏹ 本轮日常已停止", detail)
            self._show_completion_toast("partial", "⏹ 本轮日常已停止", detail)
            return

        if run_results:
            if len(run_results) == 1:
                r = run_results[0]
                tid = only_task_ids[0] if (only_task_ids and len(only_task_ids) == 1) else ""
                btn_lbl = self._quick_button_map[tid][1] if tid in self._quick_button_map else r.name
                icon = {"ok": "✓", "partial": "△", "skipped": "○"}.get(r.status, "✕")
                state_word = {"ok": "已完成", "partial": "部分完成", "skipped": "已跳过"}.get(r.status, "执行异常")
                title = f"{icon} 「{btn_lbl}」{state_word} ({r.duration_sec:.1f}s)"
                detail = r.summary or "已完成扫描与检查。"
                badge_fg = {
                    "ok": self.theme["success"],
                    "partial": self.theme["warn"],
                    "skipped": self.theme["text_sub"],
                }.get(r.status, self.theme["danger"])
                banner_status = "idle" if r.status == "skipped" else r.status
                self.lbl_conn_badge.configure(text=f"{icon} {self._strip_leading_emoji(btn_lbl)} {state_word}", fg=badge_fg)
                self._apply_quick_banner(banner_status, title, detail)
                self._show_completion_toast(banner_status, title, detail)
                return

            ok_n = sum(1 for r in run_results if r.status == "ok")
            part_n = sum(1 for r in run_results if r.status == "partial")
            err_n = sum(1 for r in run_results if r.status == "error")
            tot_sec = sum(r.duration_sec for r in run_results)
            overall = "error" if err_n > 0 else ("partial" if part_n > 0 else "ok")
            icon = "✓" if overall == "ok" else ("△" if overall == "partial" else "✕")
            title = f"{icon} 本轮日常已完成 ({tot_sec:.0f}s)"
            detail = f"成功 {ok_n} 项 | 部分完成 {part_n} 项 | 异常 {err_n} 项（详请查看右侧进度与左侧「战果历史」）。"
            badge_fg = self.theme["success"] if overall == "ok" else (self.theme["warn"] if overall == "partial" else self.theme["danger"])
            self.lbl_conn_badge.configure(text=f"{icon} 本轮完成({ok_n}成)", fg=badge_fg)
            self._apply_quick_banner(overall, title, detail)
            self._show_completion_toast(overall, title, detail)
            return

        self.lbl_conn_badge.configure(text="● 已就绪", fg=self.theme["text_sub"])

    def _toggle_pause(self) -> None:
        if self.pause_event.is_set():
            self.pause_event.clear()
            self.btn_pause.set_text("⏸ 暂停")
            logging.getLogger("nmd3.gui").info("已恢复执行。")
        else:
            self.pause_event.set()
            self.btn_pause.set_text("▶ 继续")
            logging.getLogger("nmd3.gui").info("已暂停执行，点击「继续」恢复。")

    def _stop_run(self) -> None:
        self.stop_event.set()
        self.pause_event.clear()
        self.btn_stop.set_state("disabled")
        self.btn_stop.set_text("⏳ 正在停止...")
        if self.__dict__.get("btn_test_stop") is not None:
            self.btn_test_stop.set_state("disabled")
        logging.getLogger("nmd3.gui").warning("已发送停止信号，正在安全退出当前步骤...")

    def _poll_logs(self) -> None:
        try:
            while True:
                kind, payload = self._test_queue.get_nowait()
                if kind == "log" and self.__dict__.get("_test_result") is not None:
                    self._test_result.configure(state="normal")
                    self._test_result.insert("end", payload + "\n")
                    self._test_result.see("end")
                    self._test_result.configure(state="disabled")
                elif kind == "progress":
                    tid, rep = payload
                    if rep is None:
                        self._test_live_status[tid] = "⏳ 运行中"
                    else:
                        icon = {"pass": "✓", "fail": "✗", "error": "✗",
                                "partial": "△", "skipped": "○",
                                "todo": "△"}.get(rep.get("verdict"), "○")
                        self._test_live_status[tid] = f"{icon} 本次{rep.get('verdict_label', '')}"
                    if self.__dict__.get("_test_listbox") is not None:
                        self._refresh_module_test_list()
                elif kind == "done":
                    self._on_module_test_finished(payload)
        except queue.Empty:
            pass
        try:
            for _ in range(200):  # bound per-tick work; daemon logging must not freeze the UI
                level, msg = self.log_queue.get_nowait()
                if level in ("WARNING", "ERROR"):
                    tag = level
                elif any(k in msg for k in ("✓", "[OK]", "已全完成", "已完成")):
                    tag = "SUCCESS"
                elif any(k in msg for k in ("①", "②", "③", "④", "▶ ", "开始执行模块")):
                    tag = "STEP"
                else:
                    tag = "INFO"
                self.log_text.configure(state="normal")
                self.log_text.insert("end", msg + "\n", tag)
                self.log_text.see("end")
                self.log_text.configure(state="disabled")
        except queue.Empty:
            pass
        try:
            lines = int(self.log_text.index("end-1c").split(".")[0])
            if lines > 5000:  # 24h daemon must not grow the log widget unbounded
                self.log_text.configure(state="normal")
                self.log_text.delete("1.0", f"{lines - 4000}.0")
                self.log_text.configure(state="disabled")
        except Exception:
            pass
        self.after(160, self._poll_logs)

    def _on_close(self, _waited_ms: int = 0) -> None:
        if self._route_busy():
            if _waited_ms == 0:
                if not messagebox.askyesno("退出确认", "当前仍有任务、录制、验证或连接检查，停止并保存后退出？"):
                    return
                self.stop_event.set()
                self.pause_event.clear()
                self._route_verify_cancel()
                if getattr(self,"_route_recorder",None) is not None or getattr(self,"_route_connecting",False):
                    self._route_record_stop()
                self.title("正在安全停止并保存，请稍候...")
            # Never release a held instance lock or destroy the app while a
            # worker is still issuing ADB actions or writing route media.
            self.after(500, lambda: self._on_close(_waited_ms + 500))
            return
        self._save_ui_to_config(silent=True)
        self.destroy()

    # ==================== LICENSE & ONE-CLICK ONLINE AUTO-UPDATE ====================

    def _refresh_license_status_banner(self, st=None):
        st = st if st is not None else get_license_manager().check_local()
        lbl = self.__dict__.get("_lic_status_label")
        if lbl is not None:
            try:
                if lbl.winfo_exists():
                    lic_line = (
                        f"当前版本：v{app_version.APP_VERSION}   |   授权状态：{st.expiry_text}"
                        + (f"   |   邀请码：{st.masked_code}" if st.code else "")
                    )
                    fg = self.theme["text"]
                    if not st.valid:
                        fg = self.theme["danger"]
                    elif st.expires_at is not None and (st.expires_at - time.time()) < 180:
                        fg = self.theme["warn"]
                    lbl.configure(text=lic_line, fg=fg)
            except Exception:
                pass
        return st

    def _poll_license_status(self) -> None:
        """Keep the settings license countdown ticking live and enforce mid-session expiry."""
        try:
            if not self.winfo_exists():
                return
        except Exception:
            return
        lm = get_license_manager()
        st = self._refresh_license_status_banner()
        if lm.enforced and not st.valid and not self._license_expired_prompt_open:
            self._handle_license_expired(st)
            return

        # Poll every 1s when < 1 hour remains (e.g. 15-min free trial or expiring card) so
        # the countdown visibly ticks second-by-second and enforces expiry immediately.
        interval_ms = 15000
        if st.valid and st.expires_at is not None:
            rem = st.expires_at - time.time()
            if rem < 3600:
                interval_ms = 1000
            elif rem < 86400:
                interval_ms = 10000
        elif self._active_tab_key == "settings":
            interval_ms = 5000
        self._license_poll_after_id = self.after(interval_ms, self._poll_license_status)

    def _handle_license_expired(self, st) -> None:
        if self._license_expired_prompt_open:
            return
        lm = get_license_manager()
        if not lm.enforced:
            return
        self._license_expired_prompt_open = True
        self.stop_event.set()
        self.pause_event.clear()
        logging.getLogger("nmd3.gui").warning("[授权] %s，已自动停止当前任务。", st.reason or "授权已到期")
        title = "免费试用已结束" if st.is_trial else "授权已到期"
        msg = (
            st.reason
            or ("本机免费试用时长已用完，请输入正式邀请码继续使用。" if st.is_trial else "当前邀请码已到期，请续费或更换新邀请码。")
        )
        messagebox.showwarning(title, msg)
        ok = show_activation_dialog(lm, parent=self, theme=self.theme, initial_reason=msg, allow_cancel=False)
        if ok:
            self._license_expired_prompt_open = False
            self._refresh_license_status_banner()
            self._show_completion_toast("ok", "授权已恢复", "激活/续费成功，可继续使用全部功能。")
            self._license_poll_after_id = self.after(1000, self._poll_license_status)
        else:
            self._save_ui_to_config(silent=True)
            self.destroy()

    def _copy_device_code(self) -> None:
        code = format_device_code()
        self.clipboard_clear()
        self.clipboard_append(code)
        self.update()
        self._show_completion_toast("ok", "已复制本机设备码", f"设备码 {code} 已复制，换机解绑时可发给作者。")

    def _open_activation_dialog_from_settings(self) -> None:
        lm = get_license_manager()
        if not lm.server_url or not lm.public_key_b64:
            messagebox.showinfo(
                "邀请码激活",
                "当前为开发源码模式（尚未绑定线上授权服务器）。\n通过 build_release.py 编译发布后会自动启用邀请码激活与续费叠加。",
            )
            return
        ok = show_activation_dialog(lm, parent=self, theme=self.theme, allow_cancel=True)
        if ok:
            self._refresh_license_status_banner()
            self._show_completion_toast("ok", "授权已更新", "当前设备邀请码激活/续费已生效。")

    def _open_recharge_dialog_from_settings(self) -> None:
        lm = get_license_manager()
        if not lm.server_url or not lm.public_key_b64:
            messagebox.showinfo("邀请码续费", "当前为开发源码模式，请使用编译发布版进行邀请码续费叠加。")
            return
        ok, msg = show_recharge_dialog(lm, parent=self, theme=self.theme)
        if ok:
            self._refresh_license_status_banner()
            self._show_completion_toast("ok", "邀请码续费成功", msg or "邀请码有效期已成功叠加延长！")

    def _startup_license_and_update_check(self) -> None:
        lm = get_license_manager()
        if not lm.server_url:
            return

        def worker() -> None:
            st = lm.verify_online(require_network=False)
            if lm.enforced and not st.valid:
                self.after(0, lambda: self._handle_remote_revocation(st.reason))
                return
            self.after(0, self._refresh_license_status_banner)
            upd = check_for_update(lm)
            if upd.force_required:
                self.after(0, lambda: self._prompt_update(upd, forced=True))
            elif upd.update_available:
                self.after(
                    0,
                    lambda: self._show_completion_toast(
                        "partial",
                        f"发现新版本 v{upd.latest_version}",
                        f"可前往「引擎设置 → 检查更新」一键更新。{upd.release_notes[:60]}",
                    ),
                )

        threading.Thread(target=worker, daemon=True).start()

    def _handle_remote_revocation(self, reason: str) -> None:
        messagebox.showwarning(
            "授权已失效",
            f"{reason or '当前邀请码已被停用或解绑。'}\n请重新输入有效邀请码后继续使用。",
        )
        ok = show_activation_dialog(get_license_manager(), parent=self, theme=self.theme, allow_cancel=False)
        if ok:
            self._refresh_license_status_banner()
        else:
            self.destroy()

    def _check_update_interactive(self) -> None:
        lm = get_license_manager()
        btn = self.__dict__.get("_btn_check_update")
        lbl = self.__dict__.get("_update_progress_label")
        if btn is not None:
            btn.set_state("disabled")
        if lbl is not None:
            lbl.configure(text="正在连接云端检查最新版本...")

        def worker() -> None:
            upd = check_for_update(lm)

            def on_done() -> None:
                if btn is not None:
                    btn.set_state("normal")
                if upd.error:
                    if lbl is not None:
                        lbl.configure(text=f"检查失败：{upd.error}")
                    return
                if not upd.update_available:
                    if lbl is not None:
                        lbl.configure(text=f"✓ 当前 v{upd.current_version} 已是最新版本。")
                    return
                if lbl is not None:
                    lbl.configure(text=f"发现新版本 v{upd.latest_version}（当前 v{upd.current_version}）")
                self._prompt_update(upd, forced=upd.force_required)

            self.after(0, on_done)

        threading.Thread(target=worker, daemon=True).start()

    def _prompt_update(self, upd, *, forced: bool = False) -> None:
        started = show_update_download_dialog(
            get_license_manager(),
            upd,
            parent=self,
            theme=self.theme,
            forced=forced,
        )
        if started:
            self._finish_exit_for_update()
        elif forced:
            self.destroy()

    def _start_one_click_update(self, upd) -> None:
        if not is_compiled_release():
            messagebox.showinfo("开发源码模式", "源码模式不支持自动覆盖更新，请直接使用 git pull 更新代码。")
            return
        lbl = self.__dict__.get("_update_progress_label")
        btn = self.__dict__.get("_btn_check_update")
        if btn is not None:
            btn.set_state("disabled")

        def progress_cb(done: int, total: int) -> None:
            if total > 0:
                pct = min(100, int(done * 100 / total))
                txt = f"正在下载 v{upd.latest_version}：{pct}% ({done / (1024*1024):.1f} / {total / (1024*1024):.1f} MB)"
            else:
                txt = f"正在下载 v{upd.latest_version}：{done / (1024*1024):.1f} MB..."
            if lbl is not None:
                self.after(0, lambda t_s=txt: lbl.configure(text=t_s))

        def worker() -> None:
            try:
                lm = get_license_manager()
                zpath = download_update_zip(lm, expected_sha256=upd.sha256, progress_cb=progress_cb)
                if lbl is not None:
                    self.after(0, lambda: lbl.configure(text="校验通过，正在准备重启应用新版本..."))
                prepare_and_launch_hot_update(zpath, launch=True)
                self.after(200, self._finish_exit_for_update)
            except Exception as exc:
                def on_err() -> None:
                    if btn is not None:
                        btn.set_state("normal")
                    if lbl is not None:
                        lbl.configure(text=f"更新失败：{exc}")
                    messagebox.showerror("更新失败", str(exc))

                self.after(0, on_err)

        threading.Thread(target=worker, daemon=True).start()

    def _finish_exit_for_update(self) -> None:
        self._save_ui_to_config(silent=True)
        self.destroy()


def show_recharge_dialog(
    license_mgr: LicenseManager,
    *,
    parent: Optional[tk.Misc] = None,
    theme: Optional[dict] = None,
    default_primary: str = "",
) -> Tuple[bool, str]:
    """邀请码续费 dialog: top up remaining duration onto an existing bound invite code."""
    t = theme or THEMES["雪月青岚"]
    own_root = parent is None
    win = tk.Tk() if own_root else tk.Toplevel(parent)
    win.title("邀请码续费 · 时长叠加")
    win.geometry("460x300")
    win.resizable(False, False)
    win.configure(bg=t["bg"])
    if not own_root and parent is not None:
        win.transient(parent)
        win.grab_set()
    win.update_idletasks()
    sw, sh = win.winfo_screenwidth(), win.winfo_screenheight()
    win.geometry(f"460x300+{(sw - 460) // 2}+{(sh - 300) // 2}")

    res = {"ok": False, "msg": ""}
    card = tk.Frame(win, bg=t["surface"], highlightbackground=t["border"], highlightthickness=1, padx=22, pady=18)
    card.pack(fill="both", expand=True, padx=14, pady=14)

    tk.Label(card, text="⏱ 邀请码续费（时长无缝叠加）", bg=t["surface"], fg=t["text"], font=(FONT_FAMILY, 12, "bold"), anchor="w").pack(fill="x")
    tk.Label(card, text="用一个新的未使用邀请码，给本机当前邀请码叠加时长（到期后也可续费）。", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 8), anchor="w", wraplength=390, justify="left").pack(fill="x", pady=(2, 12))

    saved_primary = default_primary or license_mgr.get_saved_code()
    if saved_primary == "TRIAL":
        saved_primary = ""
    tk.Label(card, text="本机当前邀请码：", bg=t["surface"], fg=t["text"], font=(FONT_FAMILY, 9, "bold"), anchor="w").pack(fill="x")
    p_var = tk.StringVar(value=saved_primary)
    tk.Entry(card, textvariable=p_var, font=(FONT_FAMILY, 10), relief="flat", bg=t["surface_alt"], fg=t["text"], highlightbackground=t["border"], highlightthickness=1).pack(fill="x", ipady=4, pady=(2, 8))

    tk.Label(card, text="新续费邀请码（未使用过）：", bg=t["surface"], fg=t["text"], font=(FONT_FAMILY, 9, "bold"), anchor="w").pack(fill="x")
    r_var = tk.StringVar()
    r_ent = tk.Entry(card, textvariable=r_var, font=(FONT_FAMILY, 10), relief="flat", bg=t["surface_alt"], fg=t["text"], highlightbackground=t["accent"], highlightthickness=1)
    r_ent.pack(fill="x", ipady=4, pady=(2, 8))
    r_ent.focus_set()

    st_var = tk.StringVar(value="")
    st_lbl = tk.Label(card, textvariable=st_var, bg=t["surface"], fg="#c93b3b", font=(FONT_FAMILY, 8), anchor="w", wraplength=390, justify="left")
    st_lbl.pack(fill="x", pady=(0, 8))

    brow = tk.Frame(card, bg=t["surface"])
    brow.pack(fill="x")

    def do_recharge(_evt=None) -> None:
        pc, rc = p_var.get().strip(), r_var.get().strip()
        if not pc or not rc:
            st_var.set("请同时填写本机当前邀请码和新的续费邀请码")
            st_lbl.configure(fg="#c93b3b")
            return
        btn_go.configure(state="disabled", text="正在续费...")
        st_var.set("正在核验邀请码并叠加有效期...")
        st_lbl.configure(fg=t["accent"])

        def worker() -> None:
            st, msg = license_mgr.recharge(pc, rc)

            def done() -> None:
                if st.valid:
                    res["ok"] = True
                    res["msg"] = msg
                    st_var.set(f"✓ {msg}")
                    st_lbl.configure(fg="#1f8a5b")
                    win.after(600, win.destroy)
                else:
                    btn_go.configure(state="normal", text="确认续费")
                    st_var.set(st.reason or "续费失败")
                    st_lbl.configure(fg="#c93b3b")

            win.after(0, done)

        threading.Thread(target=worker, daemon=True).start()

    btn_go = tk.Button(brow, text="确认续费", command=do_recharge, relief="flat", bg="#1f8a5b", fg="#ffffff", font=(FONT_FAMILY, 10, "bold"), padx=18, pady=5, cursor="hand2")
    btn_go.pack(side="left")
    tk.Button(brow, text="取消", command=win.destroy, relief="flat", bg=t["surface_alt"], fg=t["text"], font=(FONT_FAMILY, 10), padx=14, pady=5, cursor="hand2").pack(side="right")
    r_ent.bind("<Return>", do_recharge)
    win.protocol("WM_DELETE_WINDOW", win.destroy)
    if own_root:
        win.mainloop()
    else:
        win.wait_window()
    return res["ok"], res["msg"]


def show_activation_dialog(
    license_mgr: LicenseManager,
    *,
    parent: Optional[tk.Misc] = None,
    theme: Optional[dict] = None,
    initial_reason: str = "",
    allow_cancel: bool = False,
) -> bool:
    """Clean themed invite-code activation dialog supporting 激活邀请码 / 邀请码续费 / 免费试用 / 自助换绑 / 云端公告."""
    t = theme or THEMES["雪月青岚"]
    own_root = parent is None
    win = tk.Tk() if own_root else tk.Toplevel(parent)
    win.title(f"忍卷 · 邀请码激活与续费 (v{app_version.APP_VERSION})")
    win.geometry("510x405")
    win.resizable(False, False)
    win.configure(bg=t["bg"])
    if not own_root and parent is not None:
        win.transient(parent)
        win.grab_set()

    win.update_idletasks()
    sw, sh = win.winfo_screenwidth(), win.winfo_screenheight()
    win.geometry(f"510x405+{(sw - 510) // 2}+{(sh - 405) // 2}")

    result = {"ok": False}

    card = tk.Frame(
        win, bg=t["surface"], highlightbackground=t["border"], highlightthickness=1, padx=22, pady=18
    )
    card.pack(fill="both", expand=True, padx=14, pady=14)

    tk.Label(
        card, text="忍卷 · 忍者必须死3 日常助手", bg=t["surface"], fg=t["text"],
        font=(FONT_FAMILY, 13, "bold"), anchor="w",
    ).pack(fill="x")
    tk.Label(
        card, text="支持「激活邀请码」「邀请码续费叠加」与本机硬件绑定（未激活不计时）",
        bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 8), anchor="w",
    ).pack(fill="x", pady=(2, 10))

    dev_code = format_device_code(license_mgr.machine_id())
    dev_row = tk.Frame(card, bg=t["surface"])
    dev_row.pack(fill="x", pady=(0, 8))
    tk.Label(
        dev_row, text=f"本机设备码：{dev_code}",
        bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9),
    ).pack(side="left")

    def copy_dev() -> None:
        win.clipboard_clear()
        win.clipboard_append(dev_code)
        win.update()
        status_var.set("✓ 已复制本机设备码")
        status_lbl.configure(fg="#1f8a5b")

    tk.Button(
        dev_row, text="复制设备码", command=copy_dev, relief="flat",
        bg=t["surface_alt"], fg=t["text"], font=(FONT_FAMILY, 8), padx=8, pady=2, cursor="hand2",
    ).pack(side="right")

    tk.Label(
        card, text="邀请码：", bg=t["surface"], fg=t["text"], font=(FONT_FAMILY, 9, "bold"), anchor="w"
    ).pack(fill="x")
    saved = license_mgr.get_saved_code()
    code_var = tk.StringVar(value="" if saved == "TRIAL" else saved)
    entry = tk.Entry(
        card, textvariable=code_var, font=(FONT_FAMILY, 11), relief="flat",
        bg=t["surface_alt"], fg=t["text"], highlightbackground=t["accent"], highlightthickness=1,
    )
    entry.pack(fill="x", ipady=5, pady=(4, 8))
    entry.focus_set()

    btn_row = tk.Frame(card, bg=t["surface"])
    btn_row.pack(fill="x", pady=(0, 8))

    status_var = tk.StringVar(value=initial_reason)
    status_lbl = tk.Label(
        card, textvariable=status_var, bg=t["surface"], fg="#c93b3b",
        font=(FONT_FAMILY, 8), anchor="w", wraplength=440, justify="left",
    )
    status_lbl.pack(fill="x", pady=(0, 8))

    # Dynamic cloud notice box (pricing / Q-group / purchase instructions)
    notice_var = tk.StringVar(value="正在获取云端公告与试用政策...")
    notice_box = tk.Label(
        card, textvariable=notice_var, bg=t["surface_alt"], fg=t["text_sub"],
        font=(FONT_FAMILY, 8), anchor="nw", justify="left", wraplength=430, padx=10, pady=8,
        highlightbackground=t["border"], highlightthickness=1,
    )
    notice_box.pack(fill="both", expand=True, pady=(2, 0))

    rebind_btn_holder = {"btn": None}

    def _show_rebind_button() -> None:
        if rebind_btn_holder["btn"] is not None:
            return
        b = tk.Button(
            btn_row, text="自助换绑本机", command=do_rebind, relief="flat",
            bg="#d97706", fg="#ffffff", font=(FONT_FAMILY, 9, "bold"),
            padx=10, pady=5, cursor="hand2",
        )
        b.pack(side="left", padx=(6, 0))
        rebind_btn_holder["btn"] = b

    def do_activate(_evt=None) -> None:
        code = code_var.get().strip()
        if not code:
            status_var.set("请先输入邀请码")
            status_lbl.configure(fg="#c93b3b")
            return
        btn_ok.configure(state="disabled", text="验证中...")
        status_var.set("正在连接云端核验邀请码与本机绑定...")
        status_lbl.configure(fg=t["accent"])

        def run_act() -> None:
            st = license_mgr.activate(code)

            def finish() -> None:
                if st.valid:
                    result["ok"] = True
                    status_var.set(f"✓ 激活成功（{st.expiry_text}）！")
                    status_lbl.configure(fg="#1f8a5b")
                    win.after(350, win.destroy)
                else:
                    btn_ok.configure(state="normal", text="激活邀请码")
                    status_var.set(st.reason or "激活失败，请检查邀请码")
                    status_lbl.configure(fg="#c93b3b")
                    if st.error_code == "device_limit_reached":
                        _show_rebind_button()

            win.after(0, finish)

        threading.Thread(target=run_act, daemon=True).start()

    def do_rebind() -> None:
        code = code_var.get().strip()
        if not code:
            return
        if not messagebox.askyesno("确认自助换绑", f"确定将邀请码 {code} 从旧电脑解绑并改绑到当前电脑吗？\n（旧电脑将立刻失效，换绑存在冷却限制）", parent=win):
            return
        status_var.set("正在执行自助换绑...")
        status_lbl.configure(fg=t["accent"])

        def worker() -> None:
            st = license_mgr.self_rebind(code)

            def finish() -> None:
                if st.valid:
                    result["ok"] = True
                    status_var.set(f"✓ 换绑并激活成功（{st.expiry_text}）！")
                    status_lbl.configure(fg="#1f8a5b")
                    win.after(400, win.destroy)
                else:
                    status_var.set(st.reason or "自助换绑失败")
                    status_lbl.configure(fg="#c93b3b")

            win.after(0, finish)

        threading.Thread(target=worker, daemon=True).start()

    def do_open_recharge() -> None:
        ok, msg = show_recharge_dialog(license_mgr, parent=win, theme=t, default_primary=code_var.get().strip())
        if ok:
            result["ok"] = True
            status_var.set(f"✓ {msg}")
            status_lbl.configure(fg="#1f8a5b")
            win.after(450, win.destroy)

    def do_trial() -> None:
        btn_trial.configure(state="disabled", text="申请中...")
        status_var.set("正在为本机开通一次性免费试用...")
        status_lbl.configure(fg=t["accent"])

        def worker() -> None:
            st = license_mgr.start_trial()

            def finish() -> None:
                if st.valid:
                    result["ok"] = True
                    status_var.set(f"✓ 试用已开通（{st.expiry_text}）！")
                    status_lbl.configure(fg="#1f8a5b")
                    win.after(400, win.destroy)
                else:
                    btn_trial.configure(state="normal", text="免费试用")
                    status_var.set(st.reason or "免费试用不可用")
                    status_lbl.configure(fg="#c93b3b")

            win.after(0, finish)

        threading.Thread(target=worker, daemon=True).start()

    btn_ok = tk.Button(
        btn_row, text="激活邀请码", command=do_activate, relief="flat",
        bg=t["accent"], fg="#ffffff", font=(FONT_FAMILY, 9, "bold"),
        padx=14, pady=5, cursor="hand2",
    )
    btn_ok.pack(side="left")

    tk.Button(
        btn_row, text="邀请码续费", command=do_open_recharge, relief="flat",
        bg="#1f8a5b", fg="#ffffff", font=(FONT_FAMILY, 9, "bold"),
        padx=12, pady=5, cursor="hand2",
    ).pack(side="left", padx=(6, 0))

    btn_trial = tk.Button(
        btn_row, text="免费试用", command=do_trial, relief="flat",
        bg="#475569", fg="#ffffff", font=(FONT_FAMILY, 9),
        padx=10, pady=5, cursor="hand2",
    )

    tk.Button(
        btn_row, text="取消" if allow_cancel else "退出", command=win.destroy, relief="flat",
        bg=t["surface_alt"], fg=t["text"], font=(FONT_FAMILY, 9),
        padx=12, pady=5, cursor="hand2",
    ).pack(side="right")

    def load_public_info() -> None:
        rel = license_mgr.fetch_public_info()

        def apply_info() -> None:
            if not win.winfo_exists():
                return
            lines = []
            if rel.notice_text:
                lines.append(rel.notice_text)
            if rel.trial_minutes > 0:
                btn_trial.configure(text=f"免费试用({rel.trial_minutes}分)")
                btn_trial.pack(side="left", padx=(6, 0))
                lines.append(f"※ 新人无需邀请码也可点击「免费试用」体验 {rel.trial_minutes} 分钟（每台电脑限 1 次）")
            if rel.rebind_cooldown_days > 0:
                lines.append(f"※ 换电脑支持自助换绑（每 {rel.rebind_cooldown_days} 天限 1 次）")
            notice_var.set("\n".join(lines) if lines else "提示：首次激活后开始计算有效期；续费请点「邀请码续费」叠加时长。")

        try:
            win.after(0, apply_info)
        except Exception:
            pass

    threading.Thread(target=load_public_info, daemon=True).start()

    entry.bind("<Return>", do_activate)
    win.protocol("WM_DELETE_WINDOW", win.destroy)
    if own_root:
        win.mainloop()
    else:
        win.wait_window()
    return result["ok"]


def show_update_download_dialog(
    license_mgr: LicenseManager,
    upd,
    *,
    parent: Optional[tk.Misc] = None,
    theme: Optional[dict] = None,
    forced: bool = True,
) -> bool:
    """Dedicated download & hot-update progress window.

    When ``forced=True`` (current version < server ``min_version``), there is NO skip button:
    the user must download & apply the latest version or exit; old versions cannot enter the app!
    Returns True ONLY if hot-update was successfully downloaded, verified, and launched (caller should exit).
    """
    t = theme or THEMES["雪月青岚"]
    own_root = parent is None
    win = tk.Tk() if own_root else tk.Toplevel(parent)
    win.title(f"忍卷 · {'必须更新到最新版本' if forced else '发现新版本'} (v{upd.latest_version})")
    win.geometry("490x340")
    win.resizable(False, False)
    win.configure(bg=t["bg"])
    if not own_root and parent is not None:
        win.transient(parent)
        win.grab_set()
    win.update_idletasks()
    sw, sh = win.winfo_screenwidth(), win.winfo_screenheight()
    win.geometry(f"490x340+{(sw - 490) // 2}+{(sh - 340) // 2}")

    result = {"launched": False}
    card = tk.Frame(win, bg=t["surface"], highlightbackground=t["border"], highlightthickness=1, padx=22, pady=18)
    card.pack(fill="both", expand=True, padx=14, pady=14)

    hdr = f"⚠ 必须更新后才能使用（v{upd.current_version} → v{upd.latest_version}）" if forced else f"✨ 发现新版本（v{upd.current_version} → v{upd.latest_version}）"
    tk.Label(
        card, text=hdr, bg=t["surface"], fg="#c93b3b" if forced else t["text"],
        font=(FONT_FAMILY, 11, "bold"), anchor="w",
    ).pack(fill="x")
    sub_msg = (
        "游戏内容或脚本逻辑已更新，旧版本已停用。请点击下方按钮自动下载并覆盖升级（自动保留你的配置与卡密）。"
        if forced
        else "点击下方按钮将自动下载、校验并覆盖重启为最新版本（自动保留你的配置与卡密）。"
    )
    tk.Label(
        card, text=sub_msg, bg=t["surface"], fg=t["text_sub"],
        font=(FONT_FAMILY, 8), anchor="w", wraplength=420, justify="left",
    ).pack(fill="x", pady=(4, 10))

    notes = upd.release_notes or "修复与适配最新游戏版本逻辑，提升稳定性。"
    tk.Label(
        card, text=f"本次更新内容：\n{notes}", bg=t["surface_alt"], fg=t["text"],
        font=(FONT_FAMILY, 9), anchor="nw", justify="left", wraplength=415, padx=10, pady=8,
        highlightbackground=t["border"], highlightthickness=1,
    ).pack(fill="both", expand=True, pady=(0, 10))

    pbar = ttk.Progressbar(card, orient="horizontal", mode="determinate", maximum=100)
    pbar.pack(fill="x", pady=(0, 6))

    st_var = tk.StringVar(value="点击「立即下载并更新」开始自动升级" if upd.has_package else "云端暂未上传更新包，请联系作者获取新版")
    st_lbl = tk.Label(card, textvariable=st_var, bg=t["surface"], fg=t["accent"], font=(FONT_FAMILY, 8), anchor="w", wraplength=420)
    st_lbl.pack(fill="x", pady=(0, 10))

    brow = tk.Frame(card, bg=t["surface"])
    brow.pack(fill="x")

    def do_download() -> None:
        if not upd.has_package:
            st_var.set("服务端尚未配置更新包下载地址，请联系作者")
            st_lbl.configure(fg="#c93b3b")
            return
        if not is_compiled_release():
            st_var.set("当前为源码开发模式，请直接 git pull 更新源码")
            st_lbl.configure(fg="#d97706")
            return
        btn_dl.configure(state="disabled", text="正在下载...")
        st_var.set("正在连接云端安全下载最新版本...")
        st_lbl.configure(fg=t["accent"])

        def progress_cb(done: int, total: int) -> None:
            def ui_upd() -> None:
                if not win.winfo_exists():
                    return
                if total > 0:
                    pct = min(100, int(done * 100 / total))
                    pbar["value"] = pct
                    st_var.set(f"正在下载 v{upd.latest_version}：{pct}%  ({done/(1024*1024):.1f} / {total/(1024*1024):.1f} MB)")
                else:
                    st_var.set(f"正在下载 v{upd.latest_version}：{done/(1024*1024):.1f} MB...")
            try:
                win.after(0, ui_upd)
            except Exception:
                pass

        def worker() -> None:
            try:
                zpath = download_update_zip(license_mgr, expected_sha256=upd.sha256, progress_cb=progress_cb)
                win.after(0, lambda: (pbar.configure(value=100), st_var.set("✓ SHA-256 校验通过，正在自动覆盖并重启新版...")))
                prepare_and_launch_hot_update(zpath, launch=True)
                result["launched"] = True
                win.after(350, win.destroy)
            except Exception as exc:
                def on_err() -> None:
                    if not win.winfo_exists():
                        return
                    btn_dl.configure(state="normal", text="重试下载更新")
                    st_var.set(f"下载失败：{exc}")
                    st_lbl.configure(fg="#c93b3b")
                try:
                    win.after(0, on_err)
                except Exception:
                    pass

        threading.Thread(target=worker, daemon=True).start()

    btn_dl = tk.Button(
        brow, text="立即下载并更新", command=do_download, relief="flat",
        bg=t["accent"], fg="#ffffff", font=(FONT_FAMILY, 10, "bold"),
        padx=18, pady=6, cursor="hand2",
    )
    btn_dl.pack(side="left")
    if not upd.has_package:
        btn_dl.configure(state="disabled")

    tk.Button(
        brow, text="退出程序" if forced else "稍后再说", command=win.destroy, relief="flat",
        bg=t["surface_alt"], fg=t["text"], font=(FONT_FAMILY, 10),
        padx=14, pady=6, cursor="hand2",
    ).pack(side="right")

    win.protocol("WM_DELETE_WINDOW", win.destroy)
    if own_root:
        win.mainloop()
    else:
        win.wait_window()
    return result["launched"]


def _ensure_gui_startup_license() -> bool:
    lm = get_license_manager()
    st = lm.check_local()
    if not lm.enforced:
        return True
    # 1. Verify license activation first (or activate via dialog)
    authed = False
    if st.valid and not st.needs_online_verify:
        authed = True
    elif st.valid and st.needs_online_verify:
        st = lm.verify_online(require_network=True)
        authed = st.valid
    if not authed:
        if not show_activation_dialog(lm, initial_reason=st.reason, allow_cancel=False):
            return False
    # 2. Blocking startup force-update check: if current version < server min_version, MUST update!
    upd = check_for_update(lm)
    if upd.force_required:
        show_update_download_dialog(lm, upd, forced=True)
        return False  # Either updater launched & replacing exe, or user exited without updating!
    return True


if __name__ == "__main__":
    if not _ensure_gui_startup_license():
        sys.exit(0)
    app = Nmd3AssistantGUI()
    app.mainloop()
