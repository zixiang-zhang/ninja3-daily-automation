"""Paired local video review. Decode off the GUI thread on one game clock."""
from __future__ import annotations

from collections import deque
from dataclasses import replace
import math
import threading
import time
import tkinter as tk

import cv2
from PIL import Image, ImageTk

from nmd3.core.route import route_video_path
from nmd3.core.route_spatial import _aligned_video_offset
from nmd3.core.route_validation import review_point, verification_summary
from nmd3.gui_widgets import FONT_FAMILY


class _Stream:
    """Read screenrecord PTS. Its variable frame rate makes frame-index seeks drift."""

    def __init__(self, path, offset, size):
        self.path, self.offset, self.size = path, offset, size
        self._open()

    def _open(self):
        self.cap = cv2.VideoCapture(str(self.path))
        if not self.cap.isOpened():
            self.cap.release()
            raise ValueError("录像无法解码，请检查原录像和验证录像。")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        if not 1 <= self.fps <= 240:
            self.fps = 30.
        self.length = self.cap.get(cv2.CAP_PROP_FRAME_COUNT) / self.fps + self.offset
        self.index, self.stamp = -1, -math.inf
        self.last_request = -math.inf
        self.frame = None
        self.ended = False

    def read(self, target, stopped):
        if target < self.last_request - .001:
            self.cap.release()
            self._open()
        self.last_request = target
        if target < self.offset:
            return "等待画面"
        advanced = False
        while not self.ended and self.stamp < target - .016:
            if stopped.is_set():
                return None
            if not self.cap.grab():
                self.ended = True
                break
            self.index += 1
            pts = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.
            if not math.isfinite(pts) or pts < 0 or (pts == 0 and self.index):
                pts = self.index / self.fps
            self.stamp = pts + self.offset
            advanced = True
        if self.ended:
            if self.index < 0:
                raise ValueError("录像没有可播放的画面。")
            return "录像已结束"
        if advanced:
            ok, frame = self.cap.retrieve()
            if not ok:
                raise ValueError("录像解码中断。")
            small = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
            self.frame = Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        return self.frame


class _PairDecoder:
    """Keep only the latest request. Publish both frames atomically."""

    def __init__(self, route, root, paths, size):
        self.stop = threading.Event()
        self.wake = threading.Event()
        self.request = (0, 0.)
        self.results = deque(maxlen=1)
        self.thread = threading.Thread(target=self._decode, args=(route, root, paths, size),
                                       name="route-video-review", daemon=True)
        self.thread.start()
        self.wake.set()

    def seek(self, generation, target):
        self.request = generation, target
        self.wake.set()

    def close(self):
        self.stop.set()
        self.wake.set()

    def _decode(self, route, root, paths, size):
        streams = []
        try:
            replay = replace(route, visual_trace=route.last_verification_trace,
                             video_alignment_offset=route.last_verification_offset)
            precise = True
            for source, path in zip((route, replay), paths):
                if self.stop.is_set():
                    return
                try:
                    offset = _aligned_video_offset(source, path, root, stop=self.stop)
                except (KeyError, ValueError, OSError, cv2.error):
                    offset = None
                if self.stop.is_set():
                    return
                if offset is None:
                    precise = False
                    offset = float(source.video_alignment_offset or 0.)
                streams.append(_Stream(path, offset, size))
            duration = max([route.duration, route.end_marker_t or 0.,
                            route.last_input_timing.get("endpoint_elapsed_s") or 0., 1.]
                           + [s.length for s in streams if 0 < s.length < 3600])
            while self.wake.wait():
                self.wake.clear()
                if self.stop.is_set():
                    return
                generation, target = self.request
                pair = [stream.read(target, self.stop) for stream in streams]
                if self.stop.is_set():
                    return
                self.results.append((generation, target, duration, precise, pair,
                                     all(s.ended for s in streams)))
        except Exception as exc:
            self.results.append(exc)
        finally:
            for stream in streams:
                stream.cap.release()


class RouteComparisonWindow(tk.Toplevel):
    def __init__(self, app, route, root):
        paths = [route_video_path(route, root, check) for check in (False, True)]
        if not all(paths):
            raise ValueError("原录像或验证录像缺失。")
        super().__init__(app)
        self.title(f"跑法对比  ·  {route.name}  ·  {route.map_name}")
        self.resizable(False, False)
        t = app.theme
        self.config(bg=t["surface"], padx=14, pady=12)
        width = min(464, max(280, (self.winfo_screenwidth()-84)//2))
        size = width, round(width*9/16)
        self._generation = 0
        self._ready = self._playing = False
        self._duration = self._position = 0.
        self._photos = [None, None]
        self._labels = []
        self._timer = None

        def label(parent, text, color="text", bold=False):
            return tk.Label(parent, text=text, fg=t[color], bg=t["surface"], anchor="w",
                            font=(FONT_FAMILY, 10, "bold" if bold else "normal"))

        def button(text, action, primary=False):
            b = tk.Button(row, text=text, command=action, state="disabled", relief="flat", bd=0,
                          cursor="hand2", font=(FONT_FAMILY, 9), padx=11, pady=5,
                          bg=t["accent"] if primary else t["surface_hover"],
                          fg="white" if primary else t["text"], activebackground=t["accent_soft"],
                          activeforeground=t["accent"], disabledforeground=t["text_muted"])
            b.pack(side="left", padx=(0,7))
            return b

        pictures = tk.Frame(self, bg=t["surface"])
        pictures.pack(fill="x")
        for i, title in enumerate(("原录像  ·  手动操作", "验证录像  ·  脚本回放")):
            label(pictures, title, "accent" if i else "text", True).grid(
                row=0, column=i, sticky="w", padx=(8*i, 0), pady=(0,6))
            area = tk.Frame(pictures, width=size[0], height=size[1])
            area.grid(row=1, column=i, padx=(8*i, 0))
            area.pack_propagate(False)
            picture = tk.Label(area, bg="#101622", fg="#CBD5E1", bd=0, text="正在对齐游戏时间…",
                               font=(FONT_FAMILY, 10))
            picture.pack(fill="both", expand=True)
            self._labels.append(picture)

        self._rate = 1.
        self._scale = tk.Canvas(self, bg=t["surface"], highlightthickness=0, height=24,
                                cursor="hand2", takefocus=True)
        self._scale.pack(fill="x", pady=(8,4))
        self._scale.bind("<Button-1>", self._scrub)
        self._scale.bind("<B1-Motion>", self._scrub)
        self._scale.bind("<Configure>", lambda e: self._draw_progress())
        row = tk.Frame(self, bg=t["surface"])
        row.pack(fill="x")
        self._play = button("播放", self._toggle, True)
        self._restart = button("从头播放", lambda: self._seek(0., play=True))
        self._speed = button("半速播放", self._change_speed)
        point, issue = review_point(route)
        caption = {"landing":"查看落点", "unobserved":"核对起跳",
                   "timing":"查看错拍", "visual":"查看画面差异"}[issue]
        self._point = point
        self._mark_color = t["warn" if issue == "visual" else "danger"]
        self._locate = button(caption + (f"  {point:.2f}s" if point is not None else ""),
                              lambda: self._seek(max(0., point-.5)) if point is not None else None)
        self._clock = label(row, "00:00.00", "text_sub")
        self._clock.pack(side="right")
        self._sync = label(row, "", "text_sub")
        self._sync.pack(side="right", padx=14)
        message, color = verification_summary(route)
        label(self, message, color, True).pack(fill="x", pady=(12,2))
        label(self, "空格播放或暂停    ·    左右方向键微调 0.1 秒    ·    画面差异仅供参考，特效也会影响相似度",
              "text_sub").pack(fill="x")
        self._decoder = _PairDecoder(route, root, paths, size)
        self.bind("<space>", lambda e: self._toggle())
        for event, step in (("<Left>", -.1), ("<Right>", .1)):
            self.bind(event, lambda e, d=step: self._seek(self._position + d))
        self.bind("<Escape>", lambda e: self.close())
        self.protocol("WM_DELETE_WINDOW", self.close)
        self._tick()

    def _change_speed(self):
        self._rate = .5 if self._rate == 1. else 1.
        self._speed.config(text="恢复原速" if self._rate == .5 else "半速播放")
        self._seek(self._position, self._playing)

    def _scrub(self, event):
        span = max(1, self._scale.winfo_width()-16)
        self._seek((event.x-8) * self._duration / span)

    def _draw_progress(self):
        bar, theme = self._scale, self.master.theme
        span = max(1, bar.winfo_width()-16)
        bar.delete("all")
        bar.create_line(8,12,8+span,12,fill=theme["border"],width=5,capstyle="round")
        if not self._ready:
            return
        x = 8 + span * self._position / self._duration
        bar.create_line(8,12,x,12,fill=theme["accent"],width=5,capstyle="round")
        if self._point is not None and 0 <= self._point <= self._duration:
            mark = 8 + span*self._point/self._duration
            bar.create_line(mark,3,mark,21,fill=self._mark_color,width=3)
        bar.create_oval(x-6,6,x+6,18,fill=theme["accent"],outline=theme["surface"])

    def _toggle(self):
        if self._ready:
            start = 0. if self._position >= self._duration else self._position
            self._seek(start, not self._playing)
        return "break"

    def _seek(self, position, play=False):
        if self._ready:
            self._position = max(0., min(position, self._duration))
            self._playing = play
            self._generation += 1
            self._play.config(text="暂停" if play else "播放")
            self._draw_progress()
            self._epoch = None  # Start the clock after both decoders have caught up.
            self._decoder.seek(self._generation, self._position)
        return "break"

    def _render(self, generation, target, duration, precise, frames, ended):
        if generation != self._generation:
            return
        if not self._ready:
            self._ready = self._playing = True
            self._epoch = None
            self._duration = duration
            self._speed.config(state="normal")
            self._play.config(text="暂停", state="normal")
            self._restart.config(state="normal")
            if self._point is not None:
                self._locate.config(state="normal")
            self._sync.config(text="开跑时间已校准" if precise else "按录屏时间估算")
        for i, frame in enumerate(frames):
            if isinstance(frame, str):
                self._labels[i].config(image="", text=frame)
                self._photos[i] = None
            else:
                self._photos[i] = ImageTk.PhotoImage(frame, master=self)
                self._labels[i].config(image=self._photos[i], text="")
        if self._epoch is None:
            self._epoch = time.monotonic() - target/self._rate
        self._position = target
        self._draw_progress()
        self._clock.config(text=f"{target:05.2f} / {duration:05.2f} 秒")
        if ended or target >= duration:
            self._playing = False
            self._play.config(text="重播")
            self._position = duration

    def _tick(self):
        results = self._decoder.results
        if results:
            result = results.pop()
            if isinstance(result, Exception):
                for picture in self._labels:
                    picture.config(image="", text=f"无法播放，{result}", wraplength=300)
                self._speed.config(state="disabled")
                for control in (self._play, self._restart, self._locate):
                    control.config(state="disabled")
                self._ready = self._playing = False
                return
            self._render(*result)
        if self._playing and self._epoch is not None:
            self._decoder.seek(self._generation, min(self._duration, (time.monotonic()-self._epoch)*self._rate))
        self._timer = self.after(25, self._tick)

    def close(self):
        self.destroy()

    def destroy(self):
        if getattr(self, "_timer", None):
            self.after_cancel(self._timer)
            self._timer = None
        if hasattr(self, "_decoder"):
            self._decoder.close()
        super().destroy()
