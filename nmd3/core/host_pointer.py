"""Window-scoped LDPlayer mouse capture/playback. No global mouse history."""
from __future__ import annotations
import ctypes
from contextlib import contextmanager
from ctypes import wintypes
import os
from pathlib import Path
import re
import subprocess
import threading
import time

HOST_POINTER_EVENT = 1001
DOWN, MOVE, UP = 1, 2, 3
WIDTH, HEIGHT = 1280, 720

def pack_position(x, y):
    if not (0 <= x < WIDTH and 0 <= y < HEIGHT):
        raise ValueError("pointer outside game canvas")
    return int(x) * HEIGHT + int(y)

def unpack_position(value):
    x, y = divmod(int(value), HEIGHT)
    if not (0 <= x < WIDTH and 0 <= y < HEIGHT):
        raise ValueError("invalid recorded pointer")
    return x, y

def parse_ld_windows(output, serial):
    match = re.search(r":(\d+)$", str(serial))
    if not match:
        return None
    port = int(match.group(1))
    if port < 5555 or (port-5555) % 2:
        return None
    index = (port-5555)//2
    for line in output.splitlines():
        fields = line.strip().split(",")
        if len(fields) >= 5 and fields[0] == str(index):
            try:
                root, render = int(fields[2]), int(fields[3])
                if fields[4] == "1" and root and render:
                    return root, render
            except ValueError:
                pass
    return None

def resolve_ld_windows(adb_path, serial):
    if os.name != "nt": return None
    exe = Path(adb_path).with_name("ldconsole.exe")
    if not exe.is_file(): return None
    try:
        result = subprocess.run([str(exe), "list2"], capture_output=True, timeout=3, creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        return parse_ld_windows(result.stdout.decode("gbk",errors="replace"), serial) if result.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None

@contextmanager
def precise_windows_timer():
    """Restore the prior Windows timer resolution even on cancellation."""
    enabled = False
    if os.name == "nt":
        try: enabled = ctypes.windll.winmm.timeBeginPeriod(1) == 0
        except (OSError, AttributeError): pass
    try:
        yield
    finally:
        if enabled: ctypes.windll.winmm.timeEndPeriod(1)

def user32():
    u = ctypes.windll.user32
    try: u.SetProcessDPIAware()
    except Exception: pass
    return u

def canvas_rect(u, root, render):
    if not u.IsWindow(root) or not u.IsWindow(render) or not u.IsChild(root, render):
        return None
    rect = wintypes.RECT()
    if not u.GetWindowRect(render,ctypes.byref(rect)):
        return None
    w,h = rect.right-rect.left,rect.bottom-rect.top
    if w<100 or h<100 or abs(w/h-16/9)>.08: return None
    return rect

class HostPointerRecorder:
    def __init__(self, adb_path, serial, clock=time.monotonic):
        self.adb_path,self.serial,self.clock=adb_path,serial,clock
        self._thread=None; self._stop=threading.Event(); self._lock=threading.Lock()
        self._events=[]; self._t0=None; self._end=None; self._error=None
        self.windows=None
    def start(self):
        self.windows=resolve_ld_windows(self.adb_path,self.serial)
        if not self.windows: return
        self._stop.clear();self._thread=threading.Thread(target=self._timed_loop,daemon=True);self._thread.start()
    def mark_start(self,t):
        with self._lock:self._t0=t
    def mark_end(self,t):
        with self._lock:self._end=t
    def check_running(self):
        if self._error:raise RuntimeError(f"mouse capture failed: {self._error}")
        if self.windows and (not self._thread or not self._thread.is_alive()):raise RuntimeError("mouse capture stopped")
    def stop(self):
        self._stop.set()
        if self._thread:self._thread.join(2)
        with self._lock:
            if self._t0 is None:return []
            end=self._end if self._end is not None else self.clock()
            return trim_pointer_events(self._events,self._t0,end)
    def _timed_loop(self):
        with precise_windows_timer():
            self._loop()
    def _loop(self):
        root,render=self.windows;u=user32();prev=bool(u.GetAsyncKeyState(1)&0x8000);active=False;last=None;last_move=0
        def add(t,kind,xy):
            with self._lock:
                self._events.append((t,kind,pack_position(*xy)))
                if self._t0 is None:
                    self._events[:]=[e for e in self._events if e[0]>=t-1.0]
        try:
            while not self._stop.is_set():
                t=self.clock();down=bool(u.GetAsyncKeyState(1)&0x8000);pt=wintypes.POINT();u.GetCursorPos(ctypes.byref(pt));rect=canvas_rect(u,root,render)
                focused=u.GetForegroundWindow()==root
                inside=bool(rect and focused and rect.left<=pt.x<rect.right and rect.top<=pt.y<rect.bottom)
                if active and (not focused or not rect):
                    add(t,UP,last);active=False
                    # Switching back to the GUI to save must not end the recording.
                if rect:
                    xy=(max(0,min(1279,round((pt.x-rect.left)*1280/(rect.right-rect.left)))),max(0,min(719,round((pt.y-rect.top)*720/(rect.bottom-rect.top)))))
                    kind=None
                    if down and not prev and inside:active=True;kind=DOWN
                    elif not down and prev and active:active=False;kind=UP
                    elif down and active and xy!=last and t-last_move>=.004:kind=MOVE
                    if kind:add(t,kind,xy);last=xy;last_move=t
                prev=down;self._stop.wait(.002)
        except Exception as exc:self._error=exc
        finally:
            if active and last is not None:add(self.clock(),UP,last)

def trim_pointer_events(events,start,end):
    """Discard menu/pre-HUD input; keep complete contacts only and close a partial end."""
    out=[];active=False;last=None
    for t,kind,value in events:
        if t<start or t>end:continue
        if kind==DOWN:
            if active:continue
            active=True
        elif not active:continue
        elif kind==UP:active=False
        last=value;out.append((round(t-start,4),kind,value))
    if active and last is not None:out.append((round(max(0,end-start),4),UP,last))
    return out

class HostPointerPlayer:
    def __init__(self, adb_path, serial):
        self.windows=resolve_ld_windows(adb_path,serial)
        if not self.windows:raise RuntimeError("unable to identify exact LDPlayer instance for mouse replay")
        self.u=user32();self.pressed=False;self.started=False
    def focus(self):
        """Activate the exact emulator before entering battle, not on the first timed gesture."""
        u=self.u;root,render=self.windows
        if not canvas_rect(u,root,render):raise RuntimeError("invalid LDPlayer render window")
        if u.GetForegroundWindow()==root:return
        current=ctypes.windll.kernel32.GetCurrentThreadId()
        foreground=u.GetForegroundWindow()
        target_tid=u.GetWindowThreadProcessId(root,None)
        foreground_tid=u.GetWindowThreadProcessId(foreground,None) if foreground else 0
        attached=[]
        try:
            for tid in set((target_tid,foreground_tid)):
                if tid and tid!=current and u.AttachThreadInput(current,tid,True):attached.append(tid)
            if u.IsIconic(root):u.ShowWindow(root,9)
            u.BringWindowToTop(root);u.SetForegroundWindow(root)
        finally:
            for tid in attached:u.AttachThreadInput(current,tid,False)
        if u.GetForegroundWindow()!=root:raise RuntimeError("无法激活对应雷电窗口，请点击游戏窗口后重新验证")
    def send(self,kind,value):
        u=self.u;root,render=self.windows
        if not self.started:
            if u.GetForegroundWindow()!=root:self.focus()
            self.started=True
        rect=canvas_rect(u,root,render)
        if not rect or u.GetForegroundWindow()!=root:raise RuntimeError("LDPlayer game window is not foreground; replay stopped")
        x,y=unpack_position(value)
        u.SetCursorPos(rect.left+round(x*(rect.right-rect.left)/1280),rect.top+round(y*(rect.bottom-rect.top)/720))
        if kind==DOWN:
            if self.pressed:raise ValueError("duplicate mouse down")
            u.mouse_event(2,0,0,0,0);self.pressed=True
        elif kind==UP:
            if not self.pressed:raise ValueError("unexpected mouse up")
            u.mouse_event(4,0,0,0,0);self.pressed=False
        elif kind!=MOVE or not self.pressed:raise ValueError("invalid pointer move")
    def release(self):
        if self.pressed:self.u.mouse_event(4,0,0,0,0);self.pressed=False
        self.started=False

class HostGameCapture:
    """Fast foreground-only render capture. Never capture another window."""
    def __init__(self,adb_path,serial):
        self.windows=resolve_ld_windows(adb_path,serial)
        self.u=user32() if self.windows else None
    def capture(self):
        if not self.windows or self.u.GetForegroundWindow()!=self.windows[0]:return None
        rect=canvas_rect(self.u,*self.windows)
        if rect is None:return None
        try:
            from PIL import ImageGrab
            import numpy as np
            import cv2
            rgb=np.asarray(ImageGrab.grab(bbox=(rect.left,rect.top,rect.right,rect.bottom)))
            if self.u.GetForegroundWindow()!=self.windows[0] or rgb.ndim!=3 or rgb.shape[2]!=3:return None
            if rgb.shape[:2]!=(rect.bottom-rect.top,rect.right-rect.left) or rgb.std()<2:return None
            return cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),(WIDTH,HEIGHT),interpolation=cv2.INTER_AREA)
        except (OSError,ValueError,ImportError):return None
