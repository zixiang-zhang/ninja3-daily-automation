"""忍卷 · 忍者必须死3 每日清日常助手 (Ink-Wash Celadon-Moonlight Aesthetic GUI).

Features:
  - 3 curated aesthetic themes: 雪月青岚 (Snow-Moonlight Ink-Wash) / 绯樱暮雪 (Sakura Twilight) / 幽夜水墨 (Dark Ink)
  - 4x supersampled PIL anti-aliased circular checkboxes, pill switches, rounded buttons & ink-wash header banner
  - Parrot-inspired blue-line section headers with master switches right beside section titles + hover (i) tooltips
  - Live emulator preview, module flow tracker, dark ink log console, one-click single-task runners & audit history
"""

from __future__ import annotations

import logging
import os
import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, scrolledtext, simpledialog, ttk
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageTk

BASE_DIR = Path(__file__).resolve().parent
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
from nmd3.core.runner import TASK_CLASSES, DailyRunner
from nmd3.gui_widgets import (
    FONT_FAMILY,
    THEMES,
    CircleToggle,
    DashedDivider,
    IconCache,
    RoundedButton,
    ScrollablePage,
    SectionCard,
    SegmentedTabBar,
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

        self.title("忍卷 · 忍者必须死3 每日清日常助手")
        self.geometry("1220x785")
        self.minsize(1060, 690)
        self.configure(bg=self.theme["bg"])

        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        self.worker_thread: Optional[threading.Thread] = None
        self.log_queue: queue.Queue = queue.Queue()

        self.vars: Dict[str, tk.Variable] = {}
        self._task_status_labels: Dict[str, tk.Label] = {}
        self._task_status_dots: Dict[str, tk.Label] = {}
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
        self._active_tab_key: str = "daily"
        self._pages: Dict[str, tk.Widget] = {}
        self._root_container: Optional[tk.Frame] = None

        self._setup_logging()
        self._apply_ttk_theme()
        self._build_ui()
        self._poll_logs()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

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

    def _setup_logging(self) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        root = logging.getLogger()
        root.setLevel(logging.INFO)
        for h in list(root.handlers):
            root.removeHandler(h)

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
        return ttk.Spinbox(
            parent,
            from_=lo,
            to=hi,
            increment=inc,
            textvariable=var,
            width=width,
            style="Nmd.TSpinbox",
            font=(FONT_FAMILY, 9),
        )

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
    ) -> CircleToggle:
        var = self._get_bool_var(key, default)
        t = CircleToggle(parent, label, var, self.icons, self.theme, bg_hex=self.theme["surface"])
        t.grid(row=row, column=col, columnspan=columnspan, sticky="w", padx=padx, pady=pady)
        if card is not None:
            card.register_toggle(t)
        return t

    def _make_note(self, parent: tk.Widget, text: str, danger: bool = False) -> tk.Label:
        t = self.theme
        return tk.Label(
            parent,
            text=text,
            bg=t["surface"],
            fg=t["danger"] if danger else t["accent"],
            font=(FONT_FAMILY, 8),
            justify="left",
            anchor="w",
            wraplength=680,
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

        # ===== 2. Main Split Content =====
        main = tk.Frame(root_box, bg=t["bg"])
        main.pack(fill="both", expand=True, padx=12, pady=10)

        left_col = tk.Frame(main, bg=t["bg"])
        left_col.pack(side="left", fill="both", expand=True, padx=(0, 10))

        right_col = tk.Frame(main, bg=t["bg"], width=418)
        right_col.pack(side="right", fill="y")
        right_col.pack_propagate(False)

        # ----- Left: Clean Underline Segmented Tab Bar + Scrollable Pages -----
        tab_defs = [
            ("overview", "概览"),
            ("region", "地区"),
            ("daily", "日常"),
            ("assembly", "集会"),
            ("duel", "决斗"),
            ("clan", "家族"),
            ("settings", "设置"),
            ("history", "历史"),
        ]
        self.tab_bar = SegmentedTabBar(left_col, tab_defs, t, on_select=self._switch_tab)
        self.tab_bar.pack(fill="x", pady=(0, 8))

        self.page_host = tk.Frame(left_col, bg=t["bg"])
        self.page_host.pack(fill="both", expand=True)

        self._pages = {}
        self._build_page_overview()
        self._build_page_region()
        self._build_page_daily()
        self._build_page_assembly()
        self._build_page_duel()
        self._build_page_clan()
        self._build_page_settings()
        self._build_page_history()

        self.tab_bar.select(self._active_tab_key)

        # ----- Right: Elevated Preview + Module Flow + Dark Ink Console -----
        self._build_right_panel(right_col)

    def _redraw_header_banner(self, event=None) -> None:
        w = event.width if event else 1220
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
        chosen = self._theme_var.get()
        if chosen not in THEMES or chosen == self.theme_name:
            return
        self._save_ui_to_config(silent=True)
        self.theme_name = chosen
        self.theme = THEMES[chosen]
        self.icons = IconCache(self.theme)
        self.cfg.setdefault("ui", {})["theme"] = chosen
        save_config(self.cfg, CONFIG_PATH)
        self.vars.clear()
        self._task_status_labels.clear()
        self._task_status_dots.clear()
        self._quick_buttons.clear()
        self._apply_ttk_theme()
        self._build_ui()

    def _switch_tab(self, key: str) -> None:
        self._active_tab_key = key
        for k, frame in self._pages.items():
            if k == key:
                frame.pack(fill="both", expand=True)
            else:
                frame.pack_forget()
        if key == "history":
            self._refresh_history_view()

    def _new_scroll_page(self, key: str) -> tk.Frame:
        sp = ScrollablePage(self.page_host, self.theme["bg"])
        self._pages[key] = sp
        return sp.inner

    # ==================== TAB 1: 概览 (Presets, Quick Single-Run, Tools) ====================

    def _build_page_overview(self) -> None:
        page = self._new_scroll_page("overview")
        t = self.theme

        # 1. Presets Manager (mirrors 鹦鹉's 配置模板管理 with all 5 buttons!)
        c1 = SectionCard(
            page,
            "配置模板管理",
            self.icons,
            t,
            tooltip="可为不同账号、不同活动或专蹲SS+分别保存多套配置方案，一键切换无需重复勾选。",
        )
        c1.pack(fill="x", pady=(0, 10))
        row_p = tk.Frame(c1.body, bg=t["surface"])
        row_p.pack(fill="x", pady=(0, 8))
        tk.Label(row_p, text="配置模板列表:", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(
            side="left", padx=(2, 8)
        )
        existing_presets = list_presets(PRESETS_DIR)
        init_preset = self._selected_preset_name if self._selected_preset_name in existing_presets else (existing_presets[0] if existing_presets else "")
        self.preset_var = tk.StringVar(value=init_preset)
        self.preset_combo = self._make_combo(row_p, self.preset_var, existing_presets, width=24)
        self.preset_combo.pack(side="left", padx=(0, 8))
        tk.Label(
            row_p,
            text="※右上角「保存」已直接生效无需加载；多方案请点「新增配置」",
            bg=t["surface"],
            fg=t["text_muted"],
            font=(FONT_FAMILY, 8),
        ).pack(side="left")

        btn_row = tk.Frame(c1.body, bg=t["surface"])
        btn_row.pack(fill="x")
        for lbl, cmd, sty in (
            ("加载配置", self._load_selected_preset, "primary"),
            ("新增配置", self._save_as_new_preset, "chip"),
            ("保存覆盖", self._overwrite_selected_preset, "chip"),
            ("修改名称", self._rename_selected_preset, "ghost"),
            ("删除配置", self._delete_selected_preset, "ghost"),
        ):
            RoundedButton(btn_row, lbl, cmd, self.icons, t, style=sty, width=88, height=30).pack(side="left", padx=(0, 7))

        # 2. Quick Single-Module Launchers (Hub-Unified All-in-One!)
        c2 = SectionCard(
            page,
            "一键快捷单跑指定板块",
            self.icons,
            t,
            tooltip="按游戏大厅板块一站式收拢，无需改配置勾选项，点一下直接完整跑通该板块闭环：商店一站式(神龙+限购免费+追梦SS图卷+悬赏册+神秘商店)、召唤一站式、竞技场一站式(含清周常)、悬赏一站式(除SS+外全打满/全0秒退)等。",
        )
        c2.pack(fill="x", pady=(0, 10))
        quick_tasks = [
            ("🎁 兑换码+领邮", "redeem_codes"),
            ("🛍 商店一站式", "shop_all"),
            ("🔑 召唤一站式", "summon_free"),
            ("📜 悬赏一站式", "bounty_daily"),
            ("🐉 专蹲SS+悬赏", "call_bounty_camp"),
            ("⚔ 竞技场一站式", "arena_daily"),
            ("🏯 家族一站式", "clan_daily"),
            ("⚡ 忍村试炼扫荡", "village_trial"),
            ("🌏 地区频道挂机", "region_hangup"),
            ("🎉 周末轮换活动", "weekend_event"),
            ("📮 邮件一键领", "mail_claim"),
            ("💰 私聊钱袋/家族红包", "red_dot_sweep"),
        ]
        qgrid = tk.Frame(c2.body, bg=t["surface"])
        qgrid.pack(fill="x")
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
                height=31,
            )
            qb.grid(row=i // 4, column=i % 4, padx=5, pady=4, sticky="w")
            self._quick_buttons.append(qb)
            self._quick_button_map[tid] = (qb, lbl)

        # Inline Live Result Banner directly below the 12 One-Stop buttons (instant visible feedback!)
        self.quick_banner_frame = tk.Frame(
            c2.body,
            bg=t["surface_alt"],
            highlightbackground=t["border"],
            highlightthickness=1,
            padx=10,
            pady=7,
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
            wraplength=560,
        )
        self.quick_banner_detail.pack(fill="x", pady=(2, 0))
        self._apply_quick_banner(*self._last_banner_state)

        # 3. Maintenance Tools
        c3 = SectionCard(
            page,
            "扩展功能与快捷维护",
            self.icons,
            t,
            tooltip="包含截图清理、兑换码本地去重台账重置以及模拟器/游戏渠道实时连接诊断。",
        )
        c3.pack(fill="x", pady=(0, 10))
        trow = tk.Frame(c3.body, bg=t["surface"])
        trow.pack(fill="x")
        RoundedButton(trow, "🧹 清理所有功能截图", self._clean_screenshots, self.icons, t, style="success", width=155, height=32).pack(
            side="left", padx=(0, 8)
        )
        RoundedButton(trow, "♻ 清空已兑换码台账", self._clear_redeem_ledger, self.icons, t, style="primary", width=150, height=32).pack(
            side="left", padx=(0, 8)
        )
        RoundedButton(trow, "🔌 检测模拟器连接", self._probe_emulator_connection, self.icons, t, style="ghost", width=140, height=32).pack(
            side="left"
        )

    # ==================== TAB 2: 地区 (Region Hangup + Auto Shout + Seasonal) ====================

    def _build_page_region(self) -> None:
        page = self._new_scroll_page("region")
        t = self.theme
        r = self.cfg.get("region", {})

        v_en = self._get_bool_var("region.enabled", r.get("enabled", True))
        c1 = SectionCard(
            page,
            "地区频道挂机 (其他挂机)",
            self.icons,
            t,
            master_var=v_en,
            tooltip="打开主界面「聊天」并自动切到顶部第4个地区频道（自动适配任意省市），自动关闭3V3筛选、保留活动玩法，蹲守首领与活动招募卡片。",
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

        DashedDivider(c1.body, t)
        opt = tk.Frame(c1.body, bg=t["surface"])
        opt.pack(fill="x")
        tk.Label(opt, text="单轮蹲守时长(分钟):", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(4, 4))
        self._make_spin(opt, self._get_int_var("region.duration_minutes", int(r.get("duration_minutes", 3))), 1, 120, 5, 4).pack(side="left", padx=(0, 14))
        tk.Label(opt, text="最多参战场次:", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(0, 4))
        self._make_spin(opt, self._get_int_var("region.max_runs", int(r.get("max_runs", 5))), 1, 30, 1, 4).pack(side="left", padx=(0, 14))
        tk.Label(opt, text="房主挂机退房(秒):", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(0, 4))
        self._make_spin(opt, self._get_int_var("region.room_wait_timeout_sec", int(r.get("room_wait_timeout_sec", 90))), 30, 240, 15, 4).pack(side="left")

        # 2. Auto Shout
        v_sh = self._get_bool_var("region.auto_shout_enabled", r.get("auto_shout_enabled", False))
        c2 = SectionCard(
            page,
            "自动喊话",
            self.icons,
            t,
            master_var=v_sh,
            tooltip="地区挂机期间按设定间隔自动在地区频道发消息（支持中文，默认关闭）。",
        )
        c2.pack(fill="x", pady=(0, 10))
        srow = tk.Frame(c2.body, bg=t["surface"])
        srow.pack(fill="x")
        tk.Label(srow, text="喊话内容(≤50字):", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(4, 6))
        self._make_entry(srow, self._get_str_var("region.auto_shout_text", str(r.get("auto_shout_text", ""))), width=36).pack(
            side="left", fill="x", expand=True, padx=(0, 12)
        )
        tk.Label(srow, text="间隔(秒):", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(0, 4))
        self._make_spin(srow, self._get_int_var("region.auto_shout_interval_sec", int(r.get("auto_shout_interval_sec", 90))), 30, 600, 15, 4).pack(side="left")

        # 3. Six Full Rotating Seasonal Activity Panels (faithfully replicating all sub-options & strategy notes!)
        s_cfgs = r.get("seasonal_configs", {})
        s_flags = r.get("seasonal_events", {})
        rank_choices = ["不限制", "上忍及以上", "狂忍及以上", "超忍及以上", "影忍及以上", "极忍及以上"]
        five_diffs = ["简单", "普通", "困难", "噩梦", "炼狱"]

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
                wraplength=670,
            ).pack(anchor="w", padx=4, pady=(1, 0))

        def _add_single_radio_row(parent: tk.Widget, card: SectionCard, label_prefix: str, key: str, options: List[str], current: str) -> None:
            row = tk.Frame(parent, bg=t["surface"])
            row.pack(fill="x", pady=(0, 5))
            if label_prefix:
                tk.Label(row, text=label_prefix, bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(4, 6))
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
                ct = CircleToggle(row, opt_name, bv, self.icons, t)
                ct.pack(side="left", padx=(0, 12))
                card.register_toggle(ct)

        def _add_multi_diff_row(parent: tk.Widget, card: SectionCard, ev_name: str, selected: List[str]) -> None:
            row = tk.Frame(parent, bg=t["surface"])
            row.pack(fill="x", pady=(0, 5))
            sel_set = set(selected or [])
            for d_lbl in five_diffs:
                ct = CircleToggle(
                    row,
                    d_lbl,
                    self._get_bool_var(f"region.seasonal_configs.{ev_name}.diff_{d_lbl}", d_lbl in sel_set),
                    self.icons,
                    t,
                )
                ct.pack(side="left", padx=(4, 10))
                card.register_toggle(ct)

        # ----- 3.1 镜界百器 -----
        jj = s_cfgs.get("镜界百器", {})
        v_jj = self._get_bool_var("region.seasonal_configs.镜界百器.enabled", bool(jj.get("enabled", s_flags.get("镜界百器", False))))
        c_jj = SectionCard(
            page,
            "镜界百器 (活动未开时请保持关闭)",
            self.icons,
            t,
            master_var=v_jj,
            tooltip="周期复刻限时活动，在地区频道蹲车参与；多人失败不扣能量，建议勾选「不打枯竭」与合理忍阶限制。",
        )
        c_jj.pack(fill="x", pady=(0, 10))
        _add_multi_diff_row(c_jj.body, c_jj, "镜界百器", jj.get("difficulties", ["炼狱"]))

        jj_r1 = tk.Frame(c_jj.body, bg=t["surface"])
        jj_r1.pack(fill="x", pady=(0, 5))
        c_jj.register_toggle(
            CircleToggle(jj_r1, "不打枯竭", self._get_bool_var("region.seasonal_configs.镜界百器.skip_exhausted", bool(jj.get("skip_exhausted", True))), self.icons, t)
        ).pack(side="left", padx=(4, 10))
        self._make_combo(
            jj_r1,
            self._get_str_var("region.seasonal_configs.镜界百器.fallback_policy", str(jj.get("fallback_policy", "无难度可打时添加难度[简单普通困难]"))),
            ["无难度可打时添加难度[简单普通困难]", "保留能量手动打", "无难度可打时直接跳过"],
            width=30,
        ).pack(side="left")

        jj_r2 = tk.Frame(c_jj.body, bg=t["surface"])
        jj_r2.pack(fill="x", pady=(0, 5))
        c_jj.register_toggle(
            CircleToggle(jj_r2, "接受邀请", self._get_bool_var("region.seasonal_configs.镜界百器.accept_invite", bool(jj.get("accept_invite", True))), self.icons, t)
        ).pack(side="left", padx=(4, 18))
        tk.Label(jj_r2, text="忍阶限制(炼狱难度):", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(0, 6))
        self._make_combo(
            jj_r2,
            self._get_str_var("region.seasonal_configs.镜界百器.rank_limit", str(jj.get("rank_limit", "影忍及以上"))),
            rank_choices,
            width=12,
        ).pack(side="left")

        jj_r3 = tk.Frame(c_jj.body, bg=t["surface"])
        jj_r3.pack(fill="x", pady=(0, 4))
        c_jj.register_toggle(
            CircleToggle(jj_r3, "明镜单人模式", self._get_bool_var("region.seasonal_configs.镜界百器.solo_mode_enabled", bool(jj.get("solo_mode_enabled", False))), self.icons, t)
        ).pack(side="left", padx=(4, 8))
        self._make_combo(
            jj_r3,
            self._get_str_var("region.seasonal_configs.镜界百器.solo_mode_policy", str(jj.get("solo_mode_policy", "完成1层每日任务"))),
            ["完成1层每日任务", "打3局(成就)", "打5局(成就)", "持续爬层"],
            width=16,
        ).pack(side="left", padx=(0, 8))
        tk.Label(jj_r3, text="(会强制重置关卡并切换至简单难度第一关)", bg=t["surface"], fg=t["text_muted"], font=(FONT_FAMILY, 8)).pack(side="left")
        _add_tip(c_jj.body, "• 镜界多人模式挑战失败【不扣能量】，在地区频道打，请勿把地区筛选里的活动玩法屏蔽了。", "red")
        _add_tip(c_jj.body, "① 中高配+接力+忍阶限制才建议选炼狱；中低配建议选简单/普通/困难。  ② 忍阶限制仅对炼狱生效，既限制别人也限制自己。", "blue")
        _add_tip(c_jj.body, "• 明镜单人模式完成成就任务后请关闭打多局选项，避免影响其他日常执行。", "green")

        # ----- 3.2 异鬼活动 -----
        yg = s_cfgs.get("异鬼活动", {})
        v_yg = self._get_bool_var("region.seasonal_configs.异鬼活动.enabled", bool(yg.get("enabled", s_flags.get("异鬼活动", False))))
        c_yg = SectionCard(
            page,
            "异鬼活动 (活动未开时请保持关闭)",
            self.icons,
            t,
            master_var=v_yg,
            tooltip="周期复刻异鬼活动，支持自定义BOSS等级区间、地区用卡策略、特殊BOSS、奖励截图与自清异鬼。",
        )
        c_yg.pack(fill="x", pady=(0, 10))
        yg_r1 = tk.Frame(c_yg.body, bg=t["surface"])
        yg_r1.pack(fill="x", pady=(0, 5))
        tk.Label(yg_r1, text="BOSS等级:", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(4, 6))
        self._make_spin(yg_r1, self._get_int_var("region.seasonal_configs.异鬼活动.min_level", int(yg.get("min_level", 20))), 10, 150, 5, 4).pack(side="left")
        tk.Label(yg_r1, text=" - ", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left")
        self._make_spin(yg_r1, self._get_int_var("region.seasonal_configs.异鬼活动.max_level", int(yg.get("max_level", 135))), 10, 150, 5, 4).pack(side="left")

        yg_r2 = tk.Frame(c_yg.body, bg=t["surface"])
        yg_r2.pack(fill="x", pady=(0, 5))
        c_yg.register_toggle(
            CircleToggle(yg_r2, "地区使用卡牌", self._get_bool_var("region.seasonal_configs.异鬼活动.use_cards_enabled", bool(yg.get("use_cards_enabled", False))), self.icons, t)
        ).pack(side="left", padx=(4, 8))
        self._make_combo(
            yg_r2,
            self._get_str_var("region.seasonal_configs.异鬼活动.card_count", str(yg.get("card_count", "5张"))),
            ["1张", "2张", "3张", "5张"],
            width=6,
        ).pack(side="left", padx=(0, 8))
        self._make_combo(
            yg_r2,
            self._get_str_var("region.seasonal_configs.异鬼活动.card_swipe", str(yg.get("card_swipe", "卡牌列表往右滑动1次"))),
            ["卡牌列表不滑动", "卡牌列表往右滑动1次", "卡牌列表往右滑动2次"],
            width=20,
        ).pack(side="left")

        yg_r3 = tk.Frame(c_yg.body, bg=t["surface"])
        yg_r3.pack(fill="x", pady=(0, 5))
        c_yg.register_toggle(
            CircleToggle(yg_r3, "特殊BOSS", self._get_bool_var("region.seasonal_configs.异鬼活动.special_boss", bool(yg.get("special_boss", True))), self.icons, t)
        ).pack(side="left", padx=(4, 24))
        c_yg.register_toggle(
            CircleToggle(yg_r3, "奖励截图", self._get_bool_var("region.seasonal_configs.异鬼活动.reward_screenshot", bool(yg.get("reward_screenshot", False))), self.icons, t)
        ).pack(side="left")

        yg_r4 = tk.Frame(c_yg.body, bg=t["surface"])
        yg_r4.pack(fill="x", pady=(0, 4))
        c_yg.register_toggle(
            CircleToggle(yg_r4, "清理异鬼", self._get_bool_var("region.seasonal_configs.异鬼活动.clear_own_yigui", bool(yg.get("clear_own_yigui", False))), self.icons, t)
        ).pack(side="left", padx=(4, 8))
        self._make_combo(
            yg_r4,
            self._get_str_var("region.seasonal_configs.异鬼活动.clear_difficulty", str(yg.get("clear_difficulty", "普通"))),
            ["普通", "困难", "危险", "噩梦"],
            width=7,
        ).pack(side="left", padx=(0, 6))
        self._make_combo(
            yg_r4,
            self._get_str_var("region.seasonal_configs.异鬼活动.clear_rank_limit", str(yg.get("clear_rank_limit", "最高忍阶"))),
            ["不限制", "上忍及以上", "影忍及以上", "最高忍阶"],
            width=10,
        ).pack(side="left", padx=(0, 6))
        self._make_combo(
            yg_r4,
            self._get_str_var("region.seasonal_configs.异鬼活动.clear_card_policy", str(yg.get("clear_card_policy", "不用卡牌"))),
            ["不用卡牌", "使用卡牌"],
            width=10,
        ).pack(side="left")
        _add_tip(c_yg.body, "① 活动前期BOSS等级较低需调低等级范围；中后期不冲榜建议锁定125~135保最高档奖励，刷5次卡牌可调90~115。", "blue")

        # ----- 3.3 拟态特训 -----
        nt = s_cfgs.get("拟态特训", {})
        v_nt = self._get_bool_var("region.seasonal_configs.拟态特训.enabled", bool(nt.get("enabled", s_flags.get("拟态特训", False))))
        c_nt = SectionCard(
            page,
            "拟态特训 (活动未开时请保持关闭)",
            self.icons,
            t,
            master_var=v_nt,
            tooltip="周期复刻拟态特训，挑战失败不消耗能量；支持入门/标准/精英难度单选与可选每日商人任务。",
        )
        c_nt.pack(fill="x", pady=(0, 10))
        _add_single_radio_row(c_nt.body, c_nt, "难度:", "region.seasonal_configs.拟态特训.difficulty", ["入门", "标准", "精英"], str(nt.get("difficulty", "精英")))
        c_nt.register_toggle(
            CircleToggle(
                c_nt.body,
                "做每日任务并领取奖励（含出售1个β核心、查看3个好友商人、分享1次商人）[收益低，建议手动]",
                self._get_bool_var("region.seasonal_configs.拟态特训.do_daily_tasks", bool(nt.get("do_daily_tasks", False))),
                self.icons,
                t,
            )
        ).pack(anchor="w", padx=4, pady=(0, 4))
        _add_tip(c_nt.body, "① 挑战失败【不会】消耗能量；选【精英】难度需带好主力配装，低配可先手动选体验忍者。", "blue")
        _add_tip(c_nt.body, "• 出售道具任务仅消耗0~1个β核心，若当天未手动卖完剩余核心将按自己商人价格回收【会血亏】，建议手动卖。", "red")

        # ----- 3.4 天权演武 -----
        tq = s_cfgs.get("天权演武", {})
        v_tq = self._get_bool_var("region.seasonal_configs.天权演武.enabled", bool(tq.get("enabled", s_flags.get("天权演武", False))))
        c_tq = SectionCard(
            page,
            "天权演武 (活动未开时请保持关闭)",
            self.icons,
            t,
            master_var=v_tq,
            tooltip="周期复刻天权演武，需先手动进活动选好阵营并过完新手引导后，地区频道才会出现天权演武标签。",
        )
        c_tq.pack(fill="x", pady=(0, 10))
        _add_multi_diff_row(c_tq.body, c_tq, "天权演武", tq.get("difficulties", ["炼狱"]))

        tq_r1 = tk.Frame(c_tq.body, bg=t["surface"])
        tq_r1.pack(fill="x", pady=(0, 5))
        c_tq.register_toggle(
            CircleToggle(tq_r1, "不打枯竭", self._get_bool_var("region.seasonal_configs.天权演武.skip_exhausted", bool(tq.get("skip_exhausted", True))), self.icons, t)
        ).pack(side="left", padx=(4, 18))
        tk.Label(tq_r1, text="忍阶限制(炼狱难度):", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(0, 6))
        self._make_combo(
            tq_r1,
            self._get_str_var("region.seasonal_configs.天权演武.rank_limit", str(tq.get("rank_limit", "上忍及以上"))),
            rank_choices,
            width=12,
        ).pack(side="left")

        c_tq.register_toggle(
            CircleToggle(
                c_tq.body,
                "同意邀请（除非有特殊需求，其他情况下建议关闭）",
                self._get_bool_var("region.seasonal_configs.天权演武.accept_invite", bool(tq.get("accept_invite", False))),
                self.icons,
                t,
            )
        ).pack(anchor="w", padx=4, pady=(0, 4))
        c_tq.register_toggle(
            CircleToggle(
                c_tq.body,
                "免费领取补给",
                self._get_bool_var("region.seasonal_configs.天权演武.claim_free_supply", bool(tq.get("claim_free_supply", True))),
                self.icons,
                t,
            )
        ).pack(anchor="w", padx=4, pady=(0, 4))
        _add_tip(c_tq.body, "• 需先手动进天权演武选阵营并过完新人引导才会在地区出现标签；挑战成功才有额外击杀奖励。", "red")
        _add_tip(c_tq.body, "① 对家族/个人排行击杀时间有要求时请勿挂机；忍阶限制仅对炼狱生效，建议勾选「不打枯竭」防翻车。", "blue")

        # ----- 3.5 幽狱永镇 -----
        yy = s_cfgs.get("幽狱永镇", {})
        v_yy = self._get_bool_var("region.seasonal_configs.幽狱永镇.enabled", bool(yy.get("enabled", s_flags.get("幽狱永镇", False))))
        c_yy = SectionCard(
            page,
            "幽狱永镇 (活动未开时请保持关闭)",
            self.icons,
            t,
            master_var=v_yy,
            tooltip="周期复刻幽狱永镇，挑战失败不消耗能量；支持简单/标准/困难单选、卡组选择与忍阶限制。",
        )
        c_yy.pack(fill="x", pady=(0, 10))
        _add_single_radio_row(c_yy.body, c_yy, "难度:", "region.seasonal_configs.幽狱永镇.difficulty", ["简单", "标准", "困难"], str(yy.get("difficulty", "困难")))
        yy_r1 = tk.Frame(c_yy.body, bg=t["surface"])
        yy_r1.pack(fill="x", pady=(0, 4))
        c_yy.register_toggle(
            CircleToggle(yy_r1, "接受邀请", self._get_bool_var("region.seasonal_configs.幽狱永镇.accept_invite", bool(yy.get("accept_invite", False))), self.icons, t)
        ).pack(side="left", padx=(4, 16))
        tk.Label(yy_r1, text="卡组:", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(0, 4))
        self._make_combo(
            yy_r1,
            self._get_str_var("region.seasonal_configs.幽狱永镇.deck", str(yy.get("deck", "鬼"))),
            ["鬼", "攻", "防", "默认"],
            width=6,
        ).pack(side="left", padx=(0, 14))
        tk.Label(yy_r1, text="忍阶限制:", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(0, 4))
        self._make_combo(
            yy_r1,
            self._get_str_var("region.seasonal_configs.幽狱永镇.rank_limit", str(yy.get("rank_limit", "上忍及以上"))),
            rank_choices,
            width=12,
        ).pack(side="left")
        _add_tip(c_yy.body, "① 挑战失败【不会】消耗能量；中高配选困难；带了保命卷轴可选攻、没带卷轴推荐选鬼；忍阶别设超过自身。", "blue")

        # ----- 3.6 海音长鸣 (落铃谷 + 幻音塔) -----
        hy = s_cfgs.get("海音长鸣", {})
        v_hy = self._get_bool_var("region.seasonal_configs.海音长鸣.enabled", bool(hy.get("enabled", s_flags.get("海音长鸣", False))))
        c_hy = SectionCard(
            page,
            "海音长鸣 (活动未开时请保持关闭)",
            self.icons,
            t,
            master_var=v_hy,
            tooltip="周期复刻海音长鸣（落铃谷多人 + 幻音塔单人爬塔/每日任务），接力位可在「设置→忍者接力位置」配置。",
        )
        c_hy.pack(fill="x", pady=(0, 10))
        _add_multi_diff_row(c_hy.body, c_hy, "海音长鸣", hy.get("difficulties", ["简单", "普通"]))

        hy_r1 = tk.Frame(c_hy.body, bg=t["surface"])
        hy_r1.pack(fill="x", pady=(0, 5))
        c_hy.register_toggle(
            CircleToggle(hy_r1, "不打枯竭", self._get_bool_var("region.seasonal_configs.海音长鸣.skip_exhausted", bool(hy.get("skip_exhausted", True))), self.icons, t)
        ).pack(side="left", padx=(4, 10))
        self._make_combo(
            hy_r1,
            self._get_str_var("region.seasonal_configs.海音长鸣.fallback_policy", str(hy.get("fallback_policy", "无难度可打时自动添加难度[简单普通]"))),
            ["无难度可打时自动添加难度[简单普通]", "保留能量手动打", "无难度可打时直接跳过"],
            width=30,
        ).pack(side="left")

        hy_r2 = tk.Frame(c_hy.body, bg=t["surface"])
        hy_r2.pack(fill="x", pady=(0, 5))
        c_hy.register_toggle(
            CircleToggle(hy_r2, "救援模式", self._get_bool_var("region.seasonal_configs.海音长鸣.rescue_mode", bool(hy.get("rescue_mode", False))), self.icons, t)
        ).pack(side="left", padx=(4, 18))
        tk.Label(hy_r2, text="忍阶限制(炼狱难度):", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(0, 6))
        self._make_combo(
            hy_r2,
            self._get_str_var("region.seasonal_configs.海音长鸣.rank_limit", str(hy.get("rank_limit", "影忍及以上"))),
            rank_choices,
            width=12,
        ).pack(side="left")

        hy_r3 = tk.Frame(c_hy.body, bg=t["surface"])
        hy_r3.pack(fill="x", pady=(0, 5))
        c_hy.register_toggle(
            CircleToggle(hy_r3, "奖励截图", self._get_bool_var("region.seasonal_configs.海音长鸣.reward_screenshot", bool(hy.get("reward_screenshot", False))), self.icons, t)
        ).pack(side="left", padx=(4, 18))
        tk.Label(hy_r3, text="扔卡牌时机:", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(0, 6))
        self._make_combo(
            hy_r3,
            self._get_str_var("region.seasonal_configs.海音长鸣.card_throw_timing", str(hy.get("card_throw_timing", "开局就扔"))),
            ["开局就扔", "忍术开完后再扔", "Boss半血后扔"],
            width=16,
        ).pack(side="left")

        c_hy.register_toggle(
            CircleToggle(c_hy.body, "接受邀请", self._get_bool_var("region.seasonal_configs.海音长鸣.accept_invite", bool(hy.get("accept_invite", False))), self.icons, t)
        ).pack(anchor="w", padx=4, pady=(0, 4))

        DashedDivider(c_hy.body, t)
        c_hy.register_toggle(
            CircleToggle(
                c_hy.body,
                "幻音塔爬塔（逐层打BOSS直到失败或音符耗尽）",
                self._get_bool_var("region.seasonal_configs.海音长鸣.tower_climb", bool(hy.get("tower_climb", False))),
                self.icons,
                t,
            )
        ).pack(anchor="w", padx=4, pady=(0, 4))
        hy_r4 = tk.Frame(c_hy.body, bg=t["surface"])
        hy_r4.pack(fill="x", pady=(0, 4))
        c_hy.register_toggle(
            CircleToggle(hy_r4, "幻音塔每日任务", self._get_bool_var("region.seasonal_configs.海音长鸣.tower_daily", bool(hy.get("tower_daily", False))), self.icons, t)
        ).pack(side="left", padx=(4, 8))
        self._make_combo(
            hy_r4,
            self._get_str_var("region.seasonal_configs.海音长鸣.tower_target_floor", str(hy.get("tower_target_floor", "打第19层"))),
            [f"打第{n}层" for n in range(1, 26)],
            width=10,
        ).pack(side="left", padx=(0, 6))
        self._make_combo(
            hy_r4,
            self._get_str_var("region.seasonal_configs.海音长鸣.tower_drop_on_fail", str(hy.get("tower_drop_on_fail", "每次失败降2层"))),
            ["每次失败降1层", "每次失败降2层", "每次失败降3层", "不降层"],
            width=14,
        ).pack(side="left")
        _add_tip(c_hy.body, "• 落铃谷多人模式挑战失败【扣能量】只有基础奖励，请按自身练度慎选难度；噩梦难度通常不建议选。", "red")
        _add_tip(c_hy.body, "① 建议勾选「不打枯竭」防翻车；忍阶限制仅对炼狱生效。  • 幻音塔爬塔前建议换好高级卡牌并把扔卡时机设为「忍术开完后再扔」。", "green")

        # ----- 3.7 其他轻量轮换活动 -----
        c_ext = SectionCard(
            page,
            "其他轮换活动招募 (默认关闭)",
            self.icons,
            t,
            tooltip="逆袭悬赏 / 藏宝图 / 深渊军团等轮换回归时勾选即可在地区频道自动识别。",
        )
        c_ext.pack(fill="x", pady=(0, 10))
        ext_g = self._make_grid(c_ext.body, 3, t["surface"])
        for idx, ev_name in enumerate(("逆袭悬赏", "藏宝图", "深渊军团")):
            self._add_circle(ext_g, c_ext, f"region.seasonal_events.{ev_name}", ev_name, bool(s_flags.get(ev_name, False)), 0, idx, padx=14)

    # ==================== TAB 3: 日常 (Timed + One-Shot + Inline Mystery Shop) ====================

    def _build_page_daily(self) -> None:
        page = self._new_scroll_page("daily")
        t = self.theme
        d = self.cfg["daily"]
        c_cfg = self.cfg["clan"]
        a_cfg = self.cfg["duel"]["arena"]

        # ----- Section 1: 定时操作 -----
        timed_keys = [
            "daily.friend_rice_ball",
            "daily.ninja_cabin_training",
            "duel.arena.claim_daily_rank_reward",
            "daily.rank_prestige_claim",
            "daily.battlepass_claim",
            "daily.redeem_auto_fetch",
            "daily.beast_patrol.enabled",
            "daily.village_trial.enabled",
        ]
        v_timed_master = tk.BooleanVar(
            value=any(
                [
                    d["friend_rice_ball"],
                    d["ninja_cabin_training"],
                    a_cfg["claim_daily_rank_reward"],
                    d["rank_prestige_claim"],
                    d["battlepass_claim"],
                    d.get("redeem_auto_fetch", True),
                    d["beast_patrol"]["enabled"],
                    d["village_trial"]["enabled"],
                ]
            )
        )

        def _toggle_timed_group(val: bool) -> None:
            for k in timed_keys:
                if k in self.vars:
                    self.vars[k].set(val)

        c1 = SectionCard(
            page,
            "定时操作",
            self.icons,
            t,
            master_var=v_timed_master,
            on_master_toggle=_toggle_timed_group,
            tooltip="适合 24h 托管周期复查的日常项目（饭团、小屋碎片修炼、通灵兽2h巡逻、忍村试炼扫荡、战令、忍阶声望与最新兑换码）。",
        )
        c1.pack(fill="x", pady=(0, 10))

        g1 = self._make_grid(c1.body, 3, t["surface"])
        self._add_circle(g1, c1, "daily.friend_rice_ball", "饭团回赠领取", d["friend_rice_ball"], 0, 0)
        self._add_circle(g1, c1, "daily.ninja_cabin_training", "忍者修炼 (沿用原角色)", d["ninja_cabin_training"], 0, 1)
        self._add_circle(g1, c1, "duel.arena.claim_daily_rank_reward", "竞技场结算奖励", a_cfg["claim_daily_rank_reward"], 0, 2)

        self._add_circle(g1, c1, "daily.rank_prestige_claim", "忍阶声望与宝箱", d["rank_prestige_claim"], 1, 0)
        bp_cell = tk.Frame(g1, bg=t["surface"])
        bp_cell.grid(row=1, column=1, sticky="w", padx=8, pady=4)
        bp_chk = CircleToggle(bp_cell, "战令一站式(每日/月度/奖励)", self._get_bool_var("daily.battlepass_claim", d["battlepass_claim"]), self.icons, t)
        bp_chk.pack(side="left", padx=(0, 6))
        c1.register_toggle(bp_chk)
        bp_lbl_map = {"all": "领取所有奖励", "daily_only": "仅每日试炼"}
        self._make_combo(
            bp_cell,
            self._get_str_var("daily.battlepass_mode_label", bp_lbl_map.get(d.get("battlepass_mode", "all"), "领取所有奖励")),
            ["领取所有奖励", "仅每日试炼"],
            width=12,
        ).pack(side="left")

        pat_cell = tk.Frame(g1, bg=t["surface"])
        pat_cell.grid(row=1, column=2, sticky="w", padx=8, pady=4)
        pat_chk = CircleToggle(
            pat_cell, "喂龙(巡逻)", self._get_bool_var("daily.beast_patrol.enabled", d["beast_patrol"]["enabled"]), self.icons, t
        )
        pat_chk.pack(side="left", padx=(0, 6))
        c1.register_toggle(pat_chk)
        self._make_combo(
            pat_cell,
            self._get_str_var("daily.beast_patrol.location", d["beast_patrol"].get("location", "忍村")),
            ["忍村", "忍之谷", "竹叶寨", "雾之湖"],
            width=7,
        ).pack(side="left", padx=(0, 4))
        dur_rev = {2: "2小时", 8: "8小时(夜间)"}
        self._make_combo(
            pat_cell,
            self._get_str_var("daily.beast_patrol.duration_label", dur_rev.get(int(d["beast_patrol"].get("duration_hours", 2)), "2小时")),
            ["2小时", "8小时(夜间)"],
            width=9,
        ).pack(side="left")

        self._add_circle(g1, c1, "daily.friend_list_extra_send", "好友列表补送饭团", d["friend_list_extra_send"], 2, 0)
        self._add_circle(g1, c1, "daily.rank_auto_do_daily_quests", "自动完成忍阶每日任务", d.get("rank_auto_do_daily_quests", True), 2, 1)
        self._add_circle(g1, c1, "daily.red_dot_sweep", "私聊钱袋与家族红包", d.get("red_dot_sweep", True), 2, 2)
        self._add_circle(g1, c1, "daily.beast_patrol.extra_food", "巡逻使用额外口粮 (绝不花勾玉)", d["beast_patrol"].get("extra_food", False), 3, 0)

        # 忍村试炼 6-slot selector
        DashedDivider(c1.body, t, "忍村试炼 · 6格资源优先级扫荡")
        vt = d["village_trial"]
        vt_row = tk.Frame(c1.body, bg=t["surface"])
        vt_row.pack(fill="x", pady=(0, 4))
        vt_chk = CircleToggle(vt_row, "忍村试炼", self._get_bool_var("daily.village_trial.enabled", vt["enabled"]), self.icons, t)
        vt_chk.pack(side="left", padx=(6, 10))
        c1.register_toggle(vt_chk)
        prio_list = list(vt.get("resource_priority", ["忍币", "随机纹石", "忍币", "随机纹石", "锤子", "锤子"]))
        while len(prio_list) < 6:
            prio_list.append("忍币")
        for idx in range(6):
            pv = self._get_str_var(f"daily.village_trial.prio_{idx}", prio_list[idx])
            self._make_combo(vt_row, pv, ["忍币", "随机纹石", "锤子"], width=7).pack(side="left", padx=2)
        self._make_note(
            c1.body,
            "※仅自动扫荡对应最高层BOSS的全部剩余次数（有神龙扫3次、无神龙扫2次），绝不点「出发」进图，饭团不足5自动停。",
        ).pack(fill="x", padx=6, pady=(2, 0))

        # 兑换码 inline
        DashedDivider(c1.body, t, "兑换码自动获取与邮箱收取")
        rd_top = tk.Frame(c1.body, bg=t["surface"])
        rd_top.pack(fill="x", pady=(0, 4))
        c1.register_toggle(
            CircleToggle(
                rd_top, "自动联网拉取最新有效码 (BWIKI)", self._get_bool_var("daily.redeem_auto_fetch", d.get("redeem_auto_fetch", True)), self.icons, t
            )
        ).pack(side="left", padx=(6, 14))
        c1.register_toggle(
            CircleToggle(
                rd_top, "兑换成功后自动关设置去邮箱领", self._get_bool_var("daily.redeem_auto_claim_mail", d.get("redeem_auto_claim_mail", True)), self.icons, t
            )
        ).pack(side="left")

        rd_in = tk.Frame(c1.body, bg=t["surface"])
        rd_in.pack(fill="x", padx=6, pady=(0, 3))
        tk.Label(rd_in, text="手动补充码(逗号隔开):", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 8)).pack(side="left", padx=(0, 6))
        self._make_entry(rd_in, self._get_str_var("daily.redeem_codes", ",".join(d.get("redeem_codes") or [])), width=32).pack(
            side="left", fill="x", expand=True, padx=(0, 10)
        )
        tk.Label(rd_in, text="自定义源URL:", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 8)).pack(side="left", padx=(0, 4))
        self._make_entry(rd_in, self._get_str_var("daily.redeem_custom_url", str(d.get("redeem_custom_url", ""))), width=22).pack(
            side="left", fill="x", expand=True
        )

        # ----- Section 2: 单次操作 -----
        once_keys = [
            "clan.pray_free",
            "daily.shenlong_contract",
            "daily.limit_shop_free_claim",
            "daily.mail_claim",
            "daily.summon_free_silver",
            "daily.summon_free_seal_refine",
            "clan.boss_claim_and_run",
            "daily.daily_signin",
            "daily.cum_recharge_daily",
            "daily.summon_10day_signin",
            "daily.limited_event_claim",
        ]
        v_once_master = tk.BooleanVar(
            value=any([c_cfg["pray_free"], d["shenlong_contract"], d["mail_claim"], d["daily_signin"], d["summon_free_silver"]])
        )

        def _toggle_once_group(val: bool) -> None:
            for k in once_keys:
                if k in self.vars:
                    self.vars[k].set(val)

        c2 = SectionCard(
            page,
            "单次操作",
            self.icons,
            t,
            master_var=v_once_master,
            on_master_toggle=_toggle_once_group,
            tooltip="每日只需执行一次的领奖与免费项。召唤仅执行勾选的「十日签到(返场活动才有)」「咒印免费炼化」「白银武库银钥匙」，不进入缘结神宫。",
        )
        c2.pack(fill="x", pady=(0, 10))

        g2 = self._make_grid(c2.body, 3, t["surface"])
        self._add_circle(g2, c2, "clan.pray_free", "家族祈福 (免费)", c_cfg["pray_free"], 0, 0)
        self._add_circle(g2, c2, "daily.shenlong_contract", "神龙契约", d["shenlong_contract"], 0, 1)
        self._add_circle(g2, c2, "daily.mail_claim", "邮件一键读取", d["mail_claim"], 0, 2)

        self._add_circle(g2, c2, "daily.summon_10day_signin", "十日签到 (返场活动勾选)", d["summon_10day_signin"], 1, 0)
        sk_cell = tk.Frame(g2, bg=t["surface"])
        sk_cell.grid(row=1, column=1, sticky="w", padx=6, pady=4)
        sk_chk = CircleToggle(sk_cell, "银钥匙", self._get_bool_var("daily.summon_free_silver", d["summon_free_silver"]), self.icons, t)
        sk_chk.pack(side="left", padx=(0, 4))
        c2.register_toggle(sk_chk)
        sp_map_rev = {"free_only": "仅免费", "free_4000": "免费|4000", "free_4000_8000": "免费|4000|8000"}
        self._make_combo(
            sk_cell,
            self._get_str_var("daily.daily_silver_key_policy_label", sp_map_rev.get(d.get("daily_silver_key_policy", "free_4000_8000"), "免费|4000|8000")),
            ["仅免费", "免费|4000", "免费|4000|8000"],
            width=14,
        ).pack(side="left")

        self._add_circle(g2, c2, "daily.summon_free_seal_refine", "咒印免费炼化 (金钥宝库)", d.get("summon_free_seal_refine", True), 1, 2)
        self._add_circle(g2, c2, "clan.boss_claim_and_run", "家族首领奖励", c_cfg["boss_claim_and_run"], 2, 0)
        self._add_circle(g2, c2, "daily.daily_signin", "活动每日签到", d["daily_signin"], 2, 1)
        self._add_circle(g2, c2, "daily.cum_recharge_daily", "累充每日免费奖励", d.get("cum_recharge_daily", True), 2, 2)

        self._add_circle(g2, c2, "daily.maotai_daily_gift", "猫太酬宾礼 (勾选即用龙玉买)", d.get("maotai_daily_gift", False), 3, 0)
        self._add_circle(g2, c2, "daily.limited_event_claim", "顶部限时活动领奖", d["limited_event_claim"], 3, 1)
        self._add_circle(g2, c2, "daily.limit_shop_free_claim", "限购商店 · 每周免费(1万忍币)", d.get("limit_shop_free_claim", True), 3, 2)

        self._add_circle(g2, c2, "daily.limit_shop_ss_scroll_blood", "追梦: 2000龙血换SS图卷(神龙2次)", d.get("limit_shop_ss_scroll_blood", False), 4, 0, columnspan=2)

        # ----- Section 3: 神秘商店 (Master switch ON blue divider + 3-tier inline layout!) -----
        ms = d["mystery_shop"]
        v_ms = self._get_bool_var("daily.mystery_shop.enabled", ms["enabled"])
        c3 = SectionCard(
            page,
            "神秘商店",
            self.icons,
            t,
            master_var=v_ms,
            tooltip="勾哪项花哪项、不勾绝不花！第一区11种道具支持逐件独立勾选「忍币」与「勾玉」（例如金钥匙忍币+勾玉都买、属性石只买忍币）；第二区饭团购买；第三区26位忍者碎片勾选即直接用勾玉买。",
        )
        c3.pack(fill="x", pady=(0, 10))

        top_ms = tk.Frame(c3.body, bg=t["surface"])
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
        c3.register_toggle(
            CircleToggle(top_ms, "免费刷新", self._get_bool_var("daily.mystery_shop.free_refresh", ms["free_refresh"]), self.icons, t)
        ).pack(side="left")

        buy_items = ms.get("buy_items", {})
        jade_buy_items = ms.get("jade_buy_items", {})
        ninbi_order = ["属性石", "悬赏令", "悬赏奖册", "宝物", "锤子", "外观券", "银钥匙", "金钥匙", "复活人偶", "神龙之血", "图卷"]
        rice_order = ["经验点", "鱼子酱", "肥美羊腿", "炭烧牛排", "牛奶"]

        DashedDivider(c3.body, t, "常规道具（逐件独立选择：忍币 / 勾玉）")
        nb_grid = self._make_grid(c3.body, 2, t["surface"])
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
            c3.register_toggle(
                CircleToggle(
                    row_cell,
                    "忍币",
                    self._get_bool_var(f"daily.mystery_shop.buy_items.{name}", bool(buy_items.get(name, True))),
                    self.icons,
                    t,
                )
            ).pack(side="left", padx=(0, 12))
            c3.register_toggle(
                CircleToggle(
                    row_cell,
                    "勾玉",
                    self._get_bool_var(f"daily.mystery_shop.jade_buy_items.{name}", bool(jade_buy_items.get(name, False))),
                    self.icons,
                    t,
                )
            ).pack(side="left")

        DashedDivider(c3.body, t, "饭团购买（不推荐）")
        rb_grid = self._make_grid(c3.body, 3, t["surface"])
        for idx, name in enumerate(rice_order):
            self._add_circle(rb_grid, c3, f"daily.mystery_shop.buy_items.{name}", name, bool(buy_items.get(name, False)), idx // 3, idx % 3, padx=10, pady=4)

        DashedDivider(c3.body, t, "按需勾玉购买指定忍者碎片（26位主力）")
        frags = ms.get("jade_ninja_fragments", {})
        fg_grid = self._make_grid(c3.body, 3, t["surface"])
        for idx, (ninja, enabled) in enumerate(frags.items()):
            self._add_circle(
                fg_grid, c3, f"daily.mystery_shop.jade_ninja_fragments.{ninja}", ninja, bool(enabled), idx // 3, idx % 3, padx=10, pady=3
            )

        self._make_note(
            c3.body,
            "说明：第一区支持逐件独立勾选「忍币」与「勾玉」（例如金钥匙两项全勾、属性石只勾忍币，不勾则不买）；第二区消耗饭团；第三区26位忍者碎片勾选后直接用勾玉买，互不干扰。",
        ).pack(fill="x", padx=6, pady=(6, 0))

    # ==================== TAB 4: 集会 (Bounty + Snow Realm + Weekend + Workshop) ====================

    def _build_page_assembly(self) -> None:
        page = self._new_scroll_page("assembly")
        t = self.theme
        asm = self.cfg["assembly"]
        b = asm["bounty"]

        # 1. 新版悬赏
        v_b = self._get_bool_var("assembly.bounty.enabled", b["enabled"])
        c1 = SectionCard(
            page,
            "新版悬赏 (一站式板块)",
            self.icons,
            t,
            master_var=v_b,
            tooltip="集成悬赏商店买C/D奖册、领免费奖励次数、领200龙血、5秒卡帧抢每日/召令悬赏、自动开大战斗以及日常尾置专蹲SS+悬赏。",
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

        st_row = tk.Frame(c1.body, bg=t["surface"])
        st_row.pack(fill="x", pady=(0, 2))
        tk.Label(st_row, text="SS+ 星级:", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(6, 8))
        raw_stars = b.get("ss_plus_allowed_stars")
        cur_stars = {int(s) for s in raw_stars} if isinstance(raw_stars, list) and raw_stars else {1, 2, 3, 4, 5, 6}
        for s_num in range(1, 7):
            c1.register_toggle(
                CircleToggle(st_row, f"{s_num}星", self._get_bool_var(f"assembly.bounty.ss_star_{s_num}", s_num in cur_stars), self.icons, t)
            ).pack(side="left", padx=5)

        DashedDivider(c1.body, t)
        bg = self._make_grid(c1.body, 2, t["surface"])
        self._add_circle(bg, c1, "assembly.bounty.claim_free_reward_count", "领取每日免费奖励次数", b.get("claim_free_reward_count", True), 0, 0)
        self._add_circle(bg, c1, "assembly.bounty.claim_daily_200_blood", "领取每日悬赏任务200龙血", b["claim_daily_200_blood"], 0, 1)
        self._add_circle(bg, c1, "assembly.bounty.buy_cd_books_ninbi", "忍币购买商店C/D级悬赏奖册", b["buy_cd_books_ninbi"], 1, 0)
        self._add_circle(bg, c1, "assembly.bounty.auto_join_daily", "自动抢/打每日悬赏 (秒准备+开大)", b.get("auto_join_daily", True), 1, 1)

        cb_cell = tk.Frame(bg, bg=t["surface"])
        cb_cell.grid(row=2, column=0, sticky="w", padx=8, pady=4)
        c1.register_toggle(
            CircleToggle(cb_cell, "顺带抢召令悬赏(S/SS+)", self._get_bool_var("assembly.bounty.join_call_bounty", b.get("join_call_bounty", True)), self.icons, t)
        ).pack(side="left", padx=(0, 6))
        self._make_spin(cb_cell, self._get_int_var("assembly.bounty.call_bounty_timeout_sec", int(b.get("call_bounty_timeout_sec", 90))), 30, 600, 30, 4).pack(side="left")
        tk.Label(cb_cell, text="秒", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 8)).pack(side="left", padx=(2, 0))

        hm_cell = tk.Frame(bg, bg=t["surface"])
        hm_cell.grid(row=2, column=1, sticky="w", padx=8, pady=4)
        tk.Label(hm_cell, text="悬赏帮打工具人:", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(0, 6))
        self._make_combo(hm_cell, self._get_str_var("assembly.bounty.helper_mode", str(b.get("helper_mode", "off"))), ["off", "A", "B", "C", "D"], width=6).pack(side="left")

        self._add_circle(bg, c1, "assembly.bounty.clear_own_s_bounty", "清理自己获得的普通S悬赏", b.get("clear_own_s_bounty", False), 3, 0)
        self._add_circle(bg, c1, "assembly.bounty.save_settlement_screenshots", "保存悬赏结算截图", b.get("save_settlement_screenshots", True), 3, 1)

        tm_cell = tk.Frame(bg, bg=t["surface"])
        tm_cell.grid(row=4, column=0, columnspan=2, sticky="w", padx=8, pady=4)
        tk.Label(tm_cell, text="每日悬赏组队方式:", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(0, 6))
        tm_rev = {"quick_join": "快捷加入陌生人队伍", "create_room": "自己开房世界招募", "call_only": "仅打召令(不打普通每日)"}
        self._make_combo(
            tm_cell,
            self._get_str_var("assembly.bounty.team_mode_label", tm_rev.get(str(b.get("team_mode", "quick_join")), "快捷加入陌生人队伍")),
            ["快捷加入陌生人队伍", "自己开房世界招募", "仅打召令(不打普通每日)"],
            width=22,
        ).pack(side="left")

        DashedDivider(c1.body, t, "尾置专蹲每周 SS+ 悬赏（不阻塞其他日常）")
        camp_row = tk.Frame(c1.body, bg=t["surface"])
        camp_row.pack(fill="x")
        c1.register_toggle(
            CircleToggle(
                camp_row, "所有日常结束后专门蹲守每周 SS+ 悬赏", self._get_bool_var("assembly.bounty.camp_ss_plus_after_daily", b.get("camp_ss_plus_after_daily", True)), self.icons, t
            )
        ).pack(side="left", padx=(6, 14))
        tk.Label(camp_row, text="专蹲限时(分钟):", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(0, 4))
        self._make_spin(camp_row, self._get_int_var("assembly.bounty.camp_ss_plus_minutes", int(b.get("camp_ss_plus_minutes", 10))), 1, 120, 5, 4).pack(side="left")

        # 2. 雪落忍界
        v_sr = self._get_bool_var("assembly.snow_realm_event.enabled", asm["snow_realm_event"]["enabled"])
        c2 = SectionCard(page, "雪落忍界", self.icons, t, master_var=v_sr, tooltip="进入集会所 → 雪落忍界自动领取每日任务奖励并消除活动红点。")
        c2.pack(fill="x", pady=(0, 10))
        self._make_note(c2.body, "开启后将自动巡检雪落忍界任务领奖；关闭后严格不执行。").pack(fill="x", padx=6)

        # 3. 周末活动
        we = asm.get("weekend_events", {})
        v_we = self._get_bool_var("assembly.weekend_events.enabled", we.get("enabled", True))
        c3 = SectionCard(
            page,
            "周末活动",
            self.icons,
            t,
            master_var=v_we,
            tooltip="自动识别集会所第2页当前轮换的周末活动（同屏竞速 / 多人竞速 / 忍界乱斗 / 光影忍法帖 / 忍者委托 / 讨伐鬼族），结算领奖或按需打局。",
        )
        c3.pack(fill="x", pady=(0, 10))
        c3.register_toggle(
            CircleToggle(
                c3.body, "活动开放时自动打局完成任务（默认仅自动领奖与结算）", self._get_bool_var("assembly.weekend_events.auto_play_matches", we.get("auto_play_matches", False)), self.icons, t
            )
        ).pack(anchor="w", padx=8, pady=(0, 4))
        self._make_note(c3.body, "自动适配：同屏竞速 · 多人竞速 · 忍界乱斗 · 光影忍法帖 · 忍者委托 · 讨伐鬼族").pack(fill="x", padx=8)

        # 4. 创意工坊
        ws_cfg = asm["workshop_daily"]
        v_ws = self._get_bool_var("assembly.workshop_daily.enabled", ws_cfg["enabled"])
        c4 = SectionCard(page, "创意工坊", self.icons, t, master_var=v_ws, tooltip="游玩创意工坊地图完成每日试炼 (+10试炼点)，或设置工坊赏金限时挑战。")
        c4.pack(fill="x", pady=(0, 10))
        ws_row = tk.Frame(c4.body, bg=t["surface"])
        ws_row.pack(fill="x", padx=6, pady=(0, 4))
        tk.Label(ws_row, text="工坊赏金限时(分钟，0=仅跑1局日常):", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(0, 6))
        self._make_spin(ws_row, self._get_int_var("assembly.workshop_daily.bounty_challenge_minutes", int(ws_cfg.get("bounty_challenge_minutes", 0))), 0, 60, 5, 4).pack(side="left")
        self._make_note(c4.body, "开启后自动挑选推荐工坊图进图自动跑图并结算；设限时 >0 时切换至工坊赏金循环挑战。").pack(fill="x", padx=6)

    # ==================== TAB 5: 决斗 (Arena + 3V3) ====================

    def _build_page_duel(self) -> None:
        page = self._new_scroll_page("duel")
        t = self.theme
        a = self.cfg["duel"]["arena"]
        m3 = self.cfg["duel"]["mode_3v3"]

        v_a = self._get_bool_var("duel.arena.enabled", a["enabled"])
        c1 = SectionCard(
            page,
            "竞技场",
            self.icons,
            t,
            master_var=v_a,
            tooltip="包含每日排行榜领奖、老板娘10题全自动答题（内置题库+自学习+领箱）、周常挑战与自动跑图开大/武器/接力。",
        )
        c1.pack(fill="x", pady=(0, 10))

        g1 = self._make_grid(c1.body, 2, t["surface"])
        self._add_circle(g1, c1, "duel.arena.claim_daily_rank_reward", "每日排行榜奖励/结算", a["claim_daily_rank_reward"], 0, 0)
        self._add_circle(g1, c1, "duel.arena.boss_lady_quiz", "老板娘问答 (题库+自学习10题)", a["boss_lady_quiz"], 0, 1)
        self._add_circle(g1, c1, "duel.arena.claim_weekly_challenge", "周常挑战奖励", a["claim_weekly_challenge"], 1, 0)
        self._add_circle(g1, c1, "duel.arena.run_arena_enabled", "进图跑竞技场 (+5试炼/清周常)", a["run_arena_enabled"], 1, 1)

        wk_row = tk.Frame(c1.body, bg=t["surface"])
        wk_row.pack(fill="x", pady=(2, 2))
        c1.register_toggle(
            CircleToggle(
                wk_row,
                "循环跑图直至完成全部周常挑战(3/3，已全完成自动跳过)",
                self._get_bool_var("duel.arena.run_until_weekly_done", a.get("run_until_weekly_done", True)),
                self.icons,
                t,
            )
        ).pack(side="left", padx=(8, 12))
        tk.Label(wk_row, text="单轮上限(局):", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(0, 4))
        self._make_spin(wk_row, self._get_int_var("duel.arena.max_weekly_runs", int(a.get("max_weekly_runs", 10))), 1, 30, 1, 4).pack(side="left")

        m_row = tk.Frame(c1.body, bg=t["surface"])
        m_row.pack(fill="x", pady=(4, 2))
        tk.Label(m_row, text="难度模式:", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(8, 4))
        self._make_combo(m_row, self._get_str_var("duel.arena.difficulty", a.get("difficulty", "经典模式")), ["经典模式", "疾风模式"], width=10).pack(side="left", padx=(0, 16))
        c1.register_toggle(
            CircleToggle(m_row, "猫猫抽奖(默认关，不花竞技币)", self._get_bool_var("duel.arena.cat_lottery_enabled", a["cat_lottery_enabled"]), self.icons, t)
        ).pack(side="left", padx=(0, 10))
        c1.register_toggle(
            CircleToggle(m_row, "猫猫抽奖领累计箱", self._get_bool_var("duel.arena.cat_lottery_claim_chests", a["cat_lottery_claim_chests"]), self.icons, t)
        ).pack(side="left")

        DashedDivider(c1.body, t, "备战道具与接力")
        g2 = self._make_grid(c1.body, 3, t["surface"])
        self._add_circle(g2, c1, "duel.arena.free_blessing", "自动领免费祝福", a["free_blessing"], 0, 0)
        self._add_circle(g2, c1, "duel.arena.use_opening_sprint", "开场冲刺", a.get("use_opening_sprint", False), 0, 1)
        self._add_circle(g2, c1, "duel.arena.use_substitute_scroll", "替身卷轴", a.get("use_substitute_scroll", False), 0, 2)
        self._add_circle(g2, c1, "duel.arena.use_resurrection_doll", "复活人偶", a.get("use_resurrection_doll", False), 1, 0)
        self._add_circle(g2, c1, "duel.arena.free_relay", "每日免费接力", a.get("free_relay", True), 1, 1)
        self._add_circle(g2, c1, "duel.arena.allow_paid_relay", "允许勾玉接力 (勾选即生效)", a.get("allow_paid_relay", False), 1, 2)

        # 3V3
        v_3v3 = self._get_bool_var("duel.mode_3v3.enabled", m3["enabled"])
        c2 = SectionCard(
            page,
            "3V3 奖励巡检 (暂不自动匹配)",
            self.icons,
            t,
            master_var=v_3v3,
            tooltip="为防止挂机跑图触发3V3消极比赛警告/扣信誉分，目前仅支持安全领取限定活动与赛季充电站奖励。",
        )
        c2.pack(fill="x", pady=(0, 10))
        c2.register_toggle(
            CircleToggle(c2.body, "仅领取 3V3 限定活动 / 赛季充电站奖励", self._get_bool_var("duel.mode_3v3.claim_rewards_only", m3.get("claim_rewards_only", True)), self.icons, t)
        ).pack(anchor="w", padx=8, pady=(0, 5))
        self._make_note(
            c2.body,
            "⚠ 风险提示：忍3对3V3排位检测较严，自动打排位有扣信誉分/禁赛风险，故保持留空不自动进图匹配，后续再专项打磨。",
            danger=True,
        ).pack(fill="x", padx=8)

    # ==================== TAB 6: 家族 (Clan Daily + Abyss) ====================

    def _build_page_clan(self) -> None:
        page = self._new_scroll_page("clan")
        t = self.theme
        c = self.cfg["clan"]

        v_c = self._get_bool_var("clan.enabled", c["enabled"])
        c1 = SectionCard(
            page,
            "家族日常",
            self.icons,
            t,
            master_var=v_c,
            tooltip="自动完成家族祈福（免费及按需勾玉次数）、家族首领、备战副本领奖及家族对战宝箱领取。",
        )
        c1.pack(fill="x", pady=(0, 10))

        g1 = self._make_grid(c1.body, 2, t["surface"])
        self._add_circle(g1, c1, "clan.pray_free", "家族祈福 (0/5 免费)", c["pray_free"], 0, 0)
        pj = tk.Frame(g1, bg=t["surface"])
        pj.grid(row=0, column=1, sticky="w", padx=8, pady=4)
        tk.Label(pj, text="额外勾玉祈福(0~4次, >0生效):", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(0, 5))
        self._make_spin(pj, self._get_int_var("clan.pray_jade_count", int(c.get("pray_jade_count", 0))), 0, 4, 1, 4).pack(side="left")

        self._add_circle(g1, c1, "clan.boss_claim_and_run", "家族首领领奖 / 自动参战", c["boss_claim_and_run"], 1, 0)
        self._add_circle(g1, c1, "clan.prep_dungeon", "备战副本领奖 / 参战", c["prep_dungeon"], 1, 1)
        self._add_circle(g1, c1, "clan.clan_war", "家族战开放日自动领宝箱", c["clan_war"], 2, 0, columnspan=2)

        v_ab = self._get_bool_var("clan.abyss_enabled", c.get("abyss_enabled", False))
        c2 = SectionCard(
            page,
            "深渊挑战 (周五 20:00)",
            self.icons,
            t,
            master_var=v_ab,
            tooltip="每周五晚深渊开放时段自动进入并防卡房（作为队长或长时间不开战自动退房重排）。",
        )
        c2.pack(fill="x", pady=(0, 10))
        ab_row = tk.Frame(c2.body, bg=t["surface"])
        ab_row.pack(fill="x")
        c2.register_toggle(
            CircleToggle(ab_row, "作为队长时自动退房防卡死", self._get_bool_var("clan.abyss_auto_leave_if_leader", c.get("abyss_auto_leave_if_leader", True)), self.icons, t)
        ).pack(side="left", padx=(8, 16))
        tk.Label(ab_row, text="超时退房(秒):", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(0, 4))
        self._make_spin(ab_row, self._get_int_var("clan.abyss_auto_leave_timeout_sec", int(c.get("abyss_auto_leave_timeout_sec", 90))), 30, 240, 15, 4).pack(side="left")

    # ==================== TAB 7: 设置 (Safety + Squad + Relay + Emulator) ====================

    def _build_page_settings(self) -> None:
        page = self._new_scroll_page("settings")
        t = self.theme
        saf = self.cfg["safety"]
        sch = self.cfg["schedule"]
        sq = self.cfg.get("squad", {})
        emu = self.cfg["emulator"]

        # 1. Safety & Assist
        c1 = SectionCard(
            page,
            "安全护栏与辅助设置",
            self.icons,
            t,
            tooltip="勾玉/龙玉采用「按需直勾即生效」：勾选哪项就只花那一项，未勾选的勾玉/龙玉项全程视觉+OCR双重拦截；真钱充值/¥弹窗独立保护。",
        )
        c1.pack(fill="x", pady=(0, 10))
        g1 = self._make_grid(c1.body, 2, t["surface"])
        self._add_circle(g1, c1, "safety.strict_no_rmb", "🔒 严禁点击任何真钱充值 / ¥礼包弹窗", saf["strict_no_rmb"], 0, 0)
        self._add_circle(g1, c1, "safety.auto_reject_invite", "🛡 自动拒绝好友悬赏/组队邀请", saf["auto_reject_invite"], 0, 1)
        self._add_circle(g1, c1, "safety.crash_auto_restart", "🔄 游戏闪退自动重启并恢复", saf["crash_auto_restart"], 1, 0)
        self._add_circle(g1, c1, "safety.freeze_auto_restart", "🛡 画面卡屏自动重启 (无人挂机)", saf.get("freeze_auto_restart", False), 1, 1)
        self._make_note(
            c1.body,
            "※ 勾玉 / 龙玉采用「勾哪项花哪项、不勾绝不花」直觉模式：在对应页签勾选忍者碎片、勾玉刷新、猫太酬宾礼、额外祈福或勾玉接力即直接生效；所有未勾选的勾玉/龙玉项始终双重拦截。",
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
            "小队更换 (0=不切换, 1~9=对应小队位置)",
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
        c3 = SectionCard(page, "忍者接力位置", self.icons, t, tooltip="设置各玩法阵亡后自动点击的接力槽位（0=不接力，1=位置1，2=位置2）。")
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

        # 4. Emulator
        c4 = SectionCard(page, "模拟器连接", self.icons, t, tooltip="留空将自动发现本机雷电/MuMu/夜神/BlueStacks及任意渠道安装包，无需手动配置端口。")
        c4.pack(fill="x", pady=(0, 10))
        erow = tk.Frame(c4.body, bg=t["surface"])
        erow.pack(fill="x", pady=(0, 6))
        tk.Label(erow, text="模拟器目录(留空=自动):", bg=t["surface"], fg=t["text_sub"], font=(FONT_FAMILY, 9)).pack(side="left", padx=(6, 6))
        self._make_entry(erow, self._get_str_var("emulator.ldplayer_dir", emu["ldplayer_dir"]), width=38).pack(side="left", fill="x", expand=True)
        c4.register_toggle(
            CircleToggle(c4.body, "游戏未在前台时自动切回 / 启动游戏（若需边开其他App请关闭此项）", self._get_bool_var("emulator.auto_launch_game", emu["auto_launch_game"]), self.icons, t)
        ).pack(anchor="w", padx=6)

    # ==================== TAB 8: 历史 (Execution Audit History) ====================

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
        tk.Label(s_card, text="模块执行进度", bg=t["surface"], fg=t["text"], font=(FONT_FAMILY, 9, "bold")).pack(anchor="w", pady=(0, 5))

        s_wrap = tk.Frame(s_card, bg=t["surface"], height=168)
        s_wrap.pack(fill="x")
        s_wrap.pack_propagate(False)
        s_canvas = tk.Canvas(s_wrap, bg=t["surface"], highlightthickness=0, bd=0)
        s_sb = ttk.Scrollbar(s_wrap, orient="vertical", command=s_canvas.yview)
        s_inner = tk.Frame(s_canvas, bg=t["surface"])
        s_inner.bind("<Configure>", lambda _e: s_canvas.configure(scrollregion=s_canvas.bbox("all")))
        s_canvas.create_window((0, 0), window=s_inner, anchor="nw")
        s_canvas.configure(yscrollcommand=s_sb.set)
        s_canvas.pack(side="left", fill="both", expand=True)
        s_sb.pack(side="right", fill="y")
        self._status_canvas = s_canvas
        self._task_row_index.clear()

        for i, cls in enumerate(TASK_CLASSES):
            row_bg = t["surface"] if i % 2 == 0 else t["surface_alt"]
            rf = tk.Frame(s_inner, bg=row_bg)
            rf.pack(fill="x", pady=1)
            dot = tk.Label(rf, text="○", bg=row_bg, fg=t["text_muted"], font=(FONT_FAMILY, 8), width=2)
            dot.pack(side="left")
            tk.Label(rf, text=cls.display_name, bg=row_bg, fg=t["text"], font=(FONT_FAMILY, 8), width=22, anchor="w").pack(side="left")
            st_lbl = tk.Label(rf, text="待运行", bg=row_bg, fg=t["text_muted"], font=(FONT_FAMILY, 8), anchor="w")
            st_lbl.pack(side="left", fill="x", expand=True, padx=(4, 2))
            self._task_status_dots[cls.task_id] = dot
            self._task_status_labels[cls.task_id] = st_lbl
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

    def _save_ui_to_config(self, silent: bool = False) -> None:
        if "daily.village_trial.prio_0" in self.vars:
            self.cfg["daily"]["village_trial"]["resource_priority"] = [
                str(self.vars[f"daily.village_trial.prio_{i}"].get()) for i in range(6)
            ]

        bounty_grades = [
            g for g in ("D", "C", "B", "A", "S", "SS+")
            if f"assembly.bounty.grade_{g}" in self.vars and bool(self.vars[f"assembly.bounty.grade_{g}"].get())
        ]
        if any(f"assembly.bounty.grade_{g}" in self.vars for g in ("D", "C", "B", "A", "S", "SS+")):
            self.cfg["assembly"]["bounty"]["target_grades"] = bounty_grades

        ss_stars = [
            s for s in range(1, 7)
            if f"assembly.bounty.ss_star_{s}" in self.vars and bool(self.vars[f"assembly.bounty.ss_star_{s}"].get())
        ]
        if any(f"assembly.bounty.ss_star_{s}" in self.vars for s in range(1, 7)):
            self.cfg["assembly"]["bounty"]["ss_plus_allowed_stars"] = ss_stars
            if ss_stars:
                self.cfg["assembly"]["bounty"]["ss_plus_min_star"] = min(ss_stars)
                self.cfg["assembly"]["bounty"]["ss_plus_max_star"] = max(ss_stars)

        # Collect multi-select difficulties for 镜界百器 / 天权演武 / 海音长鸣 & sync seasonal_events flags!
        for ev_multi in ("镜界百器", "天权演武", "海音长鸣"):
            prefix = f"region.seasonal_configs.{ev_multi}.diff_"
            if any(k.startswith(prefix) for k in self.vars):
                picked = [
                    d_lbl
                    for d_lbl in ("简单", "普通", "困难", "噩梦", "炼狱")
                    if f"{prefix}{d_lbl}" in self.vars and bool(self.vars[f"{prefix}{d_lbl}"].get())
                ]
                self.cfg.setdefault("region", {}).setdefault("seasonal_configs", {}).setdefault(ev_multi, {})["difficulties"] = picked

        for k, var in self.vars.items():
            if (
                k.startswith("daily.village_trial.prio_")
                or k.startswith("assembly.bounty.grade_")
                or k.startswith("assembly.bounty.ss_star_")
                or ".diff_" in k
            ):
                continue
            if k == "daily.battlepass_mode_label":
                self.cfg["daily"]["battlepass_mode"] = "daily_only" if "仅" in str(var.get()) else "all"
                continue
            if k == "daily.beast_patrol.duration_label":
                self.cfg["daily"]["beast_patrol"]["duration_hours"] = 8 if "8" in str(var.get()) else 2
                continue
            if k == "assembly.bounty.team_mode_label":
                tm_map = {"快捷加入陌生人队伍": "quick_join", "自己开房世界招募": "create_room", "仅打召令(不打普通每日)": "call_only"}
                self.cfg["assembly"]["bounty"]["team_mode"] = tm_map.get(str(var.get()), "quick_join")
                continue
            if k == "daily.daily_silver_key_policy_label":
                sp_map = {"仅免费": "free_only", "免费|4000": "free_4000", "免费|4000|8000": "free_4000_8000"}
                self.cfg["daily"]["daily_silver_key_policy"] = sp_map.get(str(var.get()), "free_4000_8000")
                continue
            if k == "daily.mystery_shop.max_buy_per_slot_label":
                mapping = {"默认全买": 0, "最多1个": 1, "最多2个": 2, "最多3个": 3}
                self.cfg["daily"]["mystery_shop"]["max_buy_per_slot"] = mapping.get(str(var.get()), 0)
                continue
            if k == "safety.speed_profile_label":
                spd_map = {"极速(高配电脑)": "fast", "标准(推荐·流畅)": "normal", "稳健(低配/云机)": "safe"}
                self.cfg["safety"]["speed_profile"] = spd_map.get(str(var.get()), "normal")
                continue
            if k == "daily.redeem_codes":
                raw = str(var.get()).strip()
                self.cfg["daily"]["redeem_codes"] = [c.strip() for c in raw.replace("，", ",").split(",") if c.strip()]
                continue
            self._set_nested(self.cfg, k, var.get())

        # Keep legacy region.seasonal_events booleans strictly in sync with the 6 rich seasonal_configs master switches!
        s_cfgs_now = self.cfg.get("region", {}).get("seasonal_configs", {})
        s_ev_now = self.cfg.setdefault("region", {}).setdefault("seasonal_events", {})
        for ev_k in ("镜界百器", "异鬼活动", "拟态特训", "天权演武", "幽狱永镇", "海音长鸣"):
            if isinstance(s_cfgs_now.get(ev_k), dict) and "enabled" in s_cfgs_now[ev_k]:
                s_ev_now[ev_k] = bool(s_cfgs_now[ev_k]["enabled"])

        self.cfg.setdefault("ui", {})["theme"] = self.theme_name
        save_config(self.cfg, CONFIG_PATH)
        if not silent:
            logging.getLogger("nmd3.gui").info("配置已保存到 %s", CONFIG_PATH)

    def _save_as_new_preset(self) -> None:
        name = simpledialog.askstring("新增配置模板", "请输入新模板名称（如：大号全日常 / 专蹲SS+ / 省勾玉）：", parent=self)
        if not name or not name.strip():
            return
        clean_name = name.strip()
        self._save_ui_to_config(silent=True)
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
        self._save_ui_to_config(silent=True)
        save_preset(self.cfg, PRESETS_DIR, name)
        self._selected_preset_name = name
        self.preset_combo.configure(values=list_presets(PRESETS_DIR))
        messagebox.showinfo("保存配置", f"已覆盖保存模板「{name}」！")

    def _load_selected_preset(self) -> None:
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
        self.vars.clear()
        self._task_status_labels.clear()
        self._task_status_dots.clear()
        self._task_row_index.clear()
        self._quick_buttons.clear()
        self._quick_button_map.clear()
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
        if renamed:
            self._selected_preset_name = renamed
            self.preset_combo.configure(values=list_presets(PRESETS_DIR))
            self.preset_var.set(renamed)
            messagebox.showinfo("修改名称", f"已重命名为「{renamed}」！")

    def _delete_selected_preset(self) -> None:
        name = self.preset_var.get().strip()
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
        self._save_ui_to_config(silent=True)

        def _worker():
            try:
                from nmd3.core.adb_client import AdbClient

                adb = AdbClient(self.cfg.get("emulator", {}), self.cfg.get("safety", {}))
                serial = adb.connect()
                adb._auto_detect_game_package()
                msg = f"连接成功！\n设备端口: {serial}\n分辨率: {adb.actual_w}x{adb.actual_h}\n游戏渠道包: {adb.game_package or '自动识别'}"
                self.after(0, lambda: self.lbl_conn_badge.configure(text=f"● {serial}", fg=self.theme["success"]))
                self.after(0, lambda: messagebox.showinfo("模拟器连接检测", msg))
            except Exception as e:
                self.after(0, lambda err=str(e): messagebox.showerror("模拟器连接检测", f"连接失败：{err}"))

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
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        im = Image.fromarray(rgb).resize((392, 220), Image.Resampling.BILINEAR)

        def _apply():
            self._preview_photo = ImageTk.PhotoImage(im)
            self.preview_label.configure(image=self._preview_photo, text="", width=392, height=220)
            self.lbl_conn_badge.configure(text="● 运行中", fg=self.theme["success"])

        self.after(0, _apply)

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

    def _update_task_status(self, task_id: str, status: str, summary: str) -> None:
        t = self.theme
        color_map = {
            "running": t["accent"],
            "ok": t["success"],
            "partial": t["warn"],
            "skipped": t["text_muted"],
            "error": t["danger"],
        }
        dot_map = {"running": "▶", "ok": "✓", "partial": "△", "skipped": "○", "error": "✕"}

        def _apply():
            lbl = self._task_status_labels.get(task_id)
            dot = self._task_status_dots.get(task_id)
            c = color_map.get(status, t["text_sub"])
            if dot:
                dot.configure(text=dot_map.get(status, "○"), fg=c)
            if lbl:
                lbl.configure(text=summary[:34], fg=c)
            # Auto-scroll right-side progress list so the active/finished module is always visible!
            if self._status_canvas is not None and task_id in self._task_row_index:
                total = max(1, len(TASK_CLASSES))
                row_i = self._task_row_index[task_id]
                frac = max(0.0, min(1.0, (row_i - 1.5) / total))
                try:
                    self._status_canvas.yview_moveto(frac)
                except Exception:
                    pass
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
                elif status == "error":
                    qb.set_text(f"✕ {short_name}")
                    self._apply_quick_banner("error", f"✕ 「{orig_lbl}」执行异常", summary)

        self.after(0, _apply)

    def _start_single_task(self, task_id: str) -> None:
        self._start_run(daemon=False, only_task_ids=[task_id])

    def _start_run(self, daemon: bool = False, only_task_ids: Optional[List[str]] = None) -> None:
        if self.worker_thread and self.worker_thread.is_alive():
            messagebox.showinfo("正在运行", "当前已有任务正在执行，请先停止后再启动新任务。")
            return
        self._save_ui_to_config(silent=True)
        self.stop_event.clear()
        self.pause_event.clear()

        target_only = set(only_task_ids) if only_task_ids else None
        for tid, lbl in self._task_status_labels.items():
            if target_only is not None and tid not in target_only:
                lbl.configure(text="—", fg=self.theme["text_muted"])
            else:
                lbl.configure(text="待运行", fg=self.theme["text_muted"])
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
        self.btn_pause.set_state("normal")
        self.btn_pause.set_text("⏸ 暂停")
        self.btn_stop.set_state("normal")

        def _worker():
            run_results = []
            run_error = ""
            try:
                runner = DailyRunner(
                    self.cfg,
                    BASE_DIR,
                    stop_check=self.stop_event.is_set,
                    pause_check=self.pause_event.is_set,
                    on_task_update=self._update_task_status,
                    on_screenshot=self._update_preview,
                    on_history_saved=lambda _r: self.after(0, self._refresh_history_view),
                )
                if daemon:
                    runner.run_daemon()
                else:
                    run_results = runner.run_once(
                        only_task_ids=only_task_ids,
                        mode_label="快捷单跑" if only_task_ids else None,
                    )
            except Exception as e:
                run_error = str(e)
                logging.getLogger("nmd3.gui").exception("执行异常: %s", e)
            finally:
                self.after(0, lambda res=run_results, tids=only_task_ids, err=run_error: self._on_worker_finished(res, tids, err))

        self.worker_thread = threading.Thread(target=_worker, daemon=True)
        self.worker_thread.start()

    def _on_worker_finished(
        self,
        run_results: Optional[list] = None,
        only_task_ids: Optional[List[str]] = None,
        run_error: str = "",
    ) -> None:
        self.btn_start_once.set_state("normal")
        self.btn_start_daemon.set_state("normal")
        for qb in self._quick_buttons:
            qb.set_state("normal")
        self.btn_pause.set_state("disabled")
        self.btn_pause.set_text("⏸ 暂停")
        self.btn_stop.set_state("disabled")

        if run_error:
            self.lbl_conn_badge.configure(text="✕ 执行异常", fg=self.theme["danger"])
            self._apply_quick_banner("error", "✕ 执行出现异常", run_error[:180])
            self._show_completion_toast("error", "✕ 执行异常", run_error[:180])
            return

        if run_results:
            if len(run_results) == 1:
                r = run_results[0]
                tid = only_task_ids[0] if (only_task_ids and len(only_task_ids) == 1) else ""
                btn_lbl = self._quick_button_map[tid][1] if tid in self._quick_button_map else r.name
                icon = "✓" if r.status == "ok" else ("△" if r.status == "partial" else "✕")
                state_word = "已完成" if r.status == "ok" else ("部分完成" if r.status == "partial" else "执行异常")
                title = f"{icon} 「{btn_lbl}」{state_word} ({r.duration_sec:.1f}s)"
                detail = r.summary or "已完成扫描与检查。"
                badge_fg = self.theme["success"] if r.status == "ok" else (self.theme["warn"] if r.status == "partial" else self.theme["danger"])
                self.lbl_conn_badge.configure(text=f"{icon} {self._strip_leading_emoji(btn_lbl)} {state_word}", fg=badge_fg)
                self._apply_quick_banner(r.status, title, detail)
                self._show_completion_toast(r.status, title, detail)
                return

            ok_n = sum(1 for r in run_results if r.status == "ok")
            part_n = sum(1 for r in run_results if r.status == "partial")
            err_n = sum(1 for r in run_results if r.status == "error")
            tot_sec = sum(r.duration_sec for r in run_results)
            overall = "error" if err_n > 0 else ("partial" if part_n > 0 else "ok")
            icon = "✓" if overall == "ok" else ("△" if overall == "partial" else "✕")
            title = f"{icon} 本轮日常已完成 ({tot_sec:.0f}s)"
            detail = f"成功 {ok_n} 项 | 部分完成 {part_n} 项 | 异常 {err_n} 项（详请查看右侧进度与「历史」页签）。"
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
        logging.getLogger("nmd3.gui").warning("已发送停止信号，正在安全退出当前步骤...")

    def _poll_logs(self) -> None:
        try:
            while True:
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
        self.after(160, self._poll_logs)

    def _on_close(self) -> None:
        if self.worker_thread and self.worker_thread.is_alive():
            if not messagebox.askyesno("退出确认", "任务仍在运行中，确定要停止并退出吗？"):
                return
            self.stop_event.set()
            self.pause_event.clear()
        self._save_ui_to_config(silent=True)
        self.destroy()


if __name__ == "__main__":
    app = Nmd3AssistantGUI()
    app.mainloop()
