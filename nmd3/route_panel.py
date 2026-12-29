"""Compact recording and validation controls shared by the desktop themes."""
from __future__ import annotations

import tkinter as tk

from nmd3.core.route import (
    AUTHOR_DEFAULT_CHOICE, DEFAULT_CHOICES, MAPS_BY_DIFFICULTY, Route,
    eligible_match_route, list_routes, segment_label,
)
from nmd3.core.route_validation import current_passes, verification_summary
from nmd3.gui_widgets import FONT_FAMILY


def route_label(route):
    if route.capture_error:
        state = "未核验草稿"
    elif eligible_match_route(route, route.difficulty, route.map_name, route.segment):
        state = "已验证"
    elif current_passes(route) == 1:
        state = "已通过 1/2"
    else:
        state = "待验证"
    return f"{route.name}  ·  {route.difficulty} {route.map_name}  ·  {segment_label(route.segment)}  [{state}]"


class RoutePanel:
    def __init__(self, app, parent, base):
        self.app, self.parent, self.base = app, parent, base
        self.t = app.theme
        self._recording()
        self._validation()
        self._management()
        self.rebuild_maps()

    def _row(self, parent=None, pady=3):
        row = tk.Frame(parent or self.parent, bg=self.t["surface"])
        row.pack(fill="x", padx=8, pady=pady)
        return row

    def _label(self, parent, text, *, strong=False, color="text_sub", **kw):
        return tk.Label(parent, text=text, anchor="w", justify="left", bg=parent["bg"],
                        fg=self.t[color], font=(FONT_FAMILY, 9, "bold" if strong else "normal"), **kw)

    def _heading(self, index, title, hint):
        row = self._row(pady=(7, 4))
        badge = self._label(row, index, color="accent", strong=True, padx=6, pady=2)
        badge.config(bg=self.t["accent_soft"])
        badge.pack(side="left")
        self._label(row, title, strong=True, color="text").pack(side="left", padx=(7,12))
        self._label(row, hint).pack(side="left")

    def _button(self, row, text, command, primary=False, danger=False, enabled=True):
        t = self.t
        b = tk.Button(row, text=text, command=command, cursor="hand2",
                      font=(FONT_FAMILY, 9, "bold" if primary else "normal"),
                      bg=t["accent"] if primary else t["surface_hover"],
                      fg="white" if primary else t["danger" if danger else "text"],
                      activebackground=t["accent_hover"] if primary else t["accent_soft"],
                      activeforeground="white" if primary else t["accent_hover"],
                      disabledforeground=t["text_muted"], relief="flat", borderwidth=0,
                      padx=11, pady=5, state="normal" if enabled else "disabled")
        b.pack(side="left", padx=(0, 6))
        return b

    def _recording(self):
        a = self.app
        self._heading("01", "录制跑法", "先选地图，再到雷电单人训练手动跑一遍")
        initial = a.cfg.get("duel", {}).get("mode_3v3", {}).get("difficulty", "困难")
        if initial not in MAPS_BY_DIFFICULTY:
            initial = "困难"
        a._route_diff_var = tk.StringVar(value=initial)
        a._route_map_var = tk.StringVar(value=MAPS_BY_DIFFICULTY[initial][0])
        a._route_segment_var = tk.StringVar(value="前半段")
        a._route_style_var = tk.StringVar(value="自定义")
        a._route_name_var = tk.StringVar(value="我的跑法")
        a._route_match_diff_var = tk.StringVar(value=initial)
        row = self._row()
        fields = [
            ("难度", a._route_diff_var, list(MAPS_BY_DIFFICULTY)),
            ("地图", a._route_map_var, list(MAPS_BY_DIFFICULTY[initial])),
            ("段落", a._route_segment_var, ["前半段", "后半段"]),
            ("跑法名称", a._route_name_var, None),
        ]
        self.inputs = []
        for i, (label, var, choices) in enumerate(fields):
            row.columnconfigure(i, weight=2 if i == 3 else 1)
            self._label(row, label).grid(row=0, column=i, sticky="w", pady=(0,3))
            widget = a._make_combo(row, var, choices, width=7) if choices else a._make_entry(row, var, width=10)
            widget.grid(row=1, column=i, sticky="nsew", padx=(0,8), ipady=2)
            self.inputs.append(widget)
        a._route_map_combo = self.inputs[1]
        self.inputs[0].bind("<<ComboboxSelected>>", self._map_choices)
        buttons = self._row(pady=(6,3))
        a._route_rec_btn = self._button(buttons, "开始录制", a._route_record_start, primary=True)
        a._route_stop_btn = self._button(buttons, "停止并保存", a._route_record_stop, enabled=False)
        self._label(buttons, "前半段到商店一，后半段到商店二").pack(side="left", padx=5)
        a._route_status = self._label(self._row(), "开始录制后，等选图核验完成再进战场。", wraplength=560)
        a._route_status.pack(fill="x")

    def _map_choices(self, event=None):
        a = self.app
        maps = list(MAPS_BY_DIFFICULTY[a._route_diff_var.get()])
        a._route_map_combo["values"] = maps
        if a._route_map_var.get() not in maps:
            a._route_map_var.set(maps[0])

    def _validation(self):
        a = self.app
        tk.Frame(self.parent, bg=self.t["border"], height=1).pack(fill="x", padx=8, pady=(6,1))
        self._heading("02", "单人验证", "每次跑一局，连续通过两次后可用于匹配")
        row = self._row()
        a._route_verify_var = tk.StringVar()
        a._route_verify_combo = a._make_combo(row, a._route_verify_var, [], width=24)
        a._route_verify_combo.pack(fill="x", expand=True, side="left", padx=(0,8), ipady=2)
        a._route_verify_combo.bind("<<ComboboxSelected>>", self._select)
        a._route_refresh_btn = self._button(row, "刷新", a._route_verify_refresh)
        actions = self._row(pady=(6,5))
        a._route_verify_btn = self._button(actions, "验证回放", a._route_verify_replay, primary=True, enabled=False)
        a._route_verify_stop_btn = self._button(actions, "停止验证", a._route_verify_cancel, enabled=False)
        a._route_compare_btn = self._button(actions, "双屏对比", a._route_open_comparison, enabled=False)
        a._route_input_timing_btn = self._button(actions, "按键明细", a._route_open_input_timing, enabled=False)
        result = tk.Frame(self.parent, bg=self.t["surface_alt"], highlightthickness=1,
                          highlightbackground=self.t["border"], padx=10, pady=7)
        result.pack(fill="x", padx=8, pady=(2,8))
        a._route_comparison_label = self._label(result, "尚未验证", strong=True, wraplength=550)
        a._route_comparison_label.pack(fill="x")
        self.detail = self._label(result, "", wraplength=550)
        self.detail.pack(fill="x", pady=(3,0))

    def _select(self, event=None):
        a = self.app
        path = a._route_verify_files.get(a._route_verify_var.get())
        if path:
            difficulty = Route.load(path).difficulty
            if difficulty in MAPS_BY_DIFFICULTY:
                a._route_match_diff_var.set(difficulty)
                self.rebuild_maps()
        a._route_show_comparison()

    def show_result(self, route):
        a = self.app
        message, color = verification_summary(route)
        a._route_comparison_label.config(text=message, fg=self.t[color])
        details = []
        if route:
            details.extend([f"{route.action_count} 次操作", f"{route.duration:.1f} 秒"])
            timing = route.last_input_timing
            if timing.get("expected"):
                details.append(f"触控 {timing.get('sent',0)}/{timing['expected']} 帧")
            if timing.get("scheduled_max_error_ms") is not None:
                details.append(f"调度误差 ≤{timing['scheduled_max_error_ms']:.1f}ms")
            if timing.get("hold_max_abs_error_ms") is not None:
                details.append(f"按住误差 ≤{timing['hold_max_abs_error_ms']:.1f}ms")
            if route.last_verification_result:
                reached = route.last_verification_result == "shop" or "endpoint_error_ms" in timing
                details.append("已到店" if reached else "未确认到店")
        self.detail.config(text="  ·  ".join(details) or "保存后会自动选中新跑法。")

    def _fold(self, panel, caption):
        def toggle():
            if panel.winfo_manager():
                panel.pack_forget()
                button.config(text="▸  " + caption)
            else:
                panel.pack(fill="x", after=button, pady=4)
                button.config(text="▾  " + caption)
        button = tk.Button(self.parent, text="▸  " + caption, anchor="w", command=toggle, relief="flat",
                           cursor="hand2", bg=self.t["surface_alt"], fg=self.t["text_sub"], bd=0,
                           activebackground=self.t["accent_soft"], activeforeground=self.t["accent"],
                           padx=9, pady=5, font=(FONT_FAMILY,9))
        button.pack(fill="x", padx=8, pady=2)
        return button

    def _management(self):
        a = self.app
        a._route_map_rows = tk.Frame(self.parent, bg=self.t["surface"])
        a._route_match_options_btn = self._fold(a._route_map_rows, "实战使用   ·   3V3 匹配与武道大会积分赛")
        advanced = tk.Frame(self.parent, bg=self.t["surface"])
        a._route_advanced_btn = self._fold(advanced, "跑法管理   ·   单独看录像、导入与删除")
        files = self._row(advanced)
        a._route_original_video_btn = self._button(files, "原录像", a._route_open_video, enabled=False)
        a._route_verification_video_btn = self._button(files, "验证录像", lambda: a._route_open_video(True), enabled=False)
        a._route_import_btn = self._button(files, "导入跑法", a._route_import)
        self._label(files, "录制风格").pack(side="left", padx=(8,4))
        a._make_combo(files, a._route_style_var, ["自定义","无伤跑法","一速跑法","金币跑法"], width=8).pack(side="left")
        manage = self._row(advanced)
        a._route_default_btn = self._button(manage, "设为作者默认", a._route_set_author_default, enabled=False)
        a._route_restore_btn = self._button(manage, "恢复删除", a._route_restore_latest, enabled=False)
        a._route_delete_btn = self._button(manage, "删除跑法", a._route_archive_selected, danger=True, enabled=False)

    def rebuild_maps(self, event=None):
        a = self.app
        panel = a._route_map_rows
        for w in panel.winfo_children():
            w.destroy()
        diff = a._route_match_diff_var.get()
        saved = a.cfg.get("duel", {}).get("route_map_segments", {}) or {}
        header = self._row(panel)
        self._label(header, "查看难度").pack(side="left", padx=(0,6))
        combo = a._make_combo(header, a._route_match_diff_var, list(MAPS_BY_DIFFICULTY), width=7)
        combo.pack(side="left", padx=(0,10))
        combo.bind("<<ComboboxSelected>>", self.rebuild_maps)
        self._label(header, "只列出通过验证的跑法，选好后保存设置。").pack(side="left")
        library, defaults = {}, set()
        for path in list_routes("3v3", self.base):
            try:
                route = Route.load(path)
            except (ValueError, OSError, TypeError):
                continue
            if not eligible_match_route(route, diff, route.map_name, route.segment):
                continue
            key = route.map_name, route.segment
            if route.owner == "default":
                defaults.add(key)
            else:
                library.setdefault(key, []).append(route.name)
        table = self._row(panel)
        for column, title in enumerate(("地图","前半段","后半段")):
            table.columnconfigure(column, weight=int(column > 0))
            self._label(table, title, strong=True).grid(row=0, column=column, sticky="w")
        for i, name in enumerate(MAPS_BY_DIFFICULTY.get(diff, ()), 1):
            self._label(table, name).grid(row=i, column=0, sticky="w", padx=(0,12))
            for column, segment in enumerate(("first","second"), 1):
                key = f"{diff}-{name}"
                value = str((saved.get(key,{}) or {}).get(segment,AUTHOR_DEFAULT_CHOICE))
                var = a._get_str_var(f"duel.route_map_segments.{key}.{segment}", value)
                choices = [AUTHOR_DEFAULT_CHOICE, "不使用"] + library.get((name,segment), [])
                if var.get() in DEFAULT_CHOICES:
                    var.set(AUTHOR_DEFAULT_CHOICE)
                elif var.get() not in choices:
                    # A missing or no longer verified personal recording must
                    # not silently switch to a different author's inputs.
                    var.set("不使用")
                field = tk.Frame(table, bg=self.t["surface"])
                field.grid(row=i, column=column, sticky="ew", padx=(0,8), pady=3)
                status = "有默认" if (name,segment) in defaults else "无默认"
                self._label(field, status).pack(side="right", padx=(4,0))
                a._make_combo(field, var, choices, width=10).pack(fill="x", expand=True)
        a._make_note(panel, "只使用匹配模式，不进排位。曾被警告或禁赛的账号请勿使用。只在当前雷电模拟器和手机本体登录。", danger=True).pack(fill="x", padx=8)
        a._make_note(panel, "宝物建议用煌昼、忍宗。禁用隼白及二段跳后漂浮的忍者。禁卡包括力量代价、能量代价、两败、破斧、贪婪之壶、诅咒盾、奔袭、疾风步、通灵号角、断波锁澜。").pack(fill="x", padx=8)
