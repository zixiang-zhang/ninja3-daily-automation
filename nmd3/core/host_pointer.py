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
    def __init__(self, adb_path, serial, clock=time.perf_counter):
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
    """Removed foreground playback API; kept as an explicit compatibility error."""
    def __init__(self,*args,**kwargs):
        raise RuntimeError("前台鼠标回放已停用，请使用Android后台触控路线")

class HostGameCapture:
    """DPI-aware PrintWindow of exactly the LDPlayer render child.

    Does not activate the window or capture the desktop behind it. Minimized,
    hung or unavailable windows use the existing ADB framebuffer fallback.
    """
    def __init__(self,adb_path,serial):
        # AdbClient keys this object by serial. Without this field it rebuilt
        # the capture (including a new ldconsole subprocess) on every frame.
        self.adb_path=str(adb_path);self.serial=str(serial)
        self.windows=resolve_ld_windows(self.adb_path,self.serial)
        self.u=user32() if self.windows else None
        self._last_resolve=time.perf_counter()
        self._last_signature=None
        self._repeats=0
        self._surface=None;self._surface_lock=threading.RLock()
    def close(self):
        with self._surface_lock:
            surface=self._surface;self._surface=None
            if surface is None:return
            _,_,_,mem,bm,old,_,_=surface
            g=ctypes.windll.gdi32
            g.SelectObject(mem,old);g.DeleteObject(bm);g.DeleteDC(mem)
    def __del__(self):
        try:self.close()
        except Exception:pass
    def capture(self):
        with self._surface_lock:return self._capture_unlocked()
    def _capture_unlocked(self):
        if not self.windows or (self.u and not all(self.u.IsWindow(w) for w in self.windows)):
            if time.perf_counter()-self._last_resolve>=2.0:
                self._last_resolve=time.perf_counter();self.windows=resolve_ld_windows(self.adb_path,self.serial)
                self.u=user32() if self.windows else None
            if not self.windows:return None
        u=self.u;root,render=self.windows
        if u.IsIconic(root) or not u.IsWindowVisible(root) or u.IsHungAppWindow(root):return None
        if canvas_rect(u,root,render) is None:return None
        try:
            import numpy as np
            import cv2
            w=wintypes;g=ctypes.windll.gdi32
            u.GetDC.argtypes=[w.HWND];u.GetDC.restype=w.HDC
            u.ReleaseDC.argtypes=[w.HWND,w.HDC];u.PrintWindow.argtypes=[w.HWND,w.HDC,w.UINT]
            g.CreateCompatibleDC.argtypes=[w.HDC];g.CreateCompatibleDC.restype=w.HDC
            g.CreateCompatibleBitmap.argtypes=[w.HDC,ctypes.c_int,ctypes.c_int];g.CreateCompatibleBitmap.restype=w.HBITMAP
            g.SelectObject.argtypes=[w.HDC,w.HGDIOBJ];g.SelectObject.restype=w.HGDIOBJ
            g.DeleteObject.argtypes=[w.HGDIOBJ];g.DeleteDC.argtypes=[w.HDC]
            g.GetDIBits.argtypes=[w.HDC,w.HBITMAP,w.UINT,w.UINT,ctypes.c_void_p,ctypes.c_void_p,w.UINT]
            class Header(ctypes.Structure):
                _fields_=[("size",w.DWORD),("width",w.LONG),("height",w.LONG),("planes",w.WORD),("bits",w.WORD),("compression",w.DWORD),("image",w.DWORD),("xp",w.LONG),("yp",w.LONG),("used",w.DWORD),("important",w.DWORD)]
            rect=w.RECT()
            if not u.GetClientRect(render,ctypes.byref(rect)):return None
            width,height=rect.right,rect.bottom
            if width<100 or height<100 or abs(width/height-16/9)>.08 or width*height>16_000_000:return None
            if self._surface is None or self._surface[:3]!=(render,width,height):
                self.close()
                dc=u.GetDC(render);mem=bm=old=None
                if not dc:return None
                try:
                    mem=g.CreateCompatibleDC(dc);bm=g.CreateCompatibleBitmap(dc,width,height)
                    if not mem or not bm:return None
                    old=g.SelectObject(mem,bm)
                    if not old:return None
                    data=(ctypes.c_ubyte*(width*height*4))()
                    header=Header(40,width,-height,1,32,0,0,0,0,0,0)
                    self._surface=(render,width,height,mem,bm,old,data,header)
                finally:
                    # Release the window DC here on the same thread. Only the
                    # compatible memory surface (and its buffer) is retained.
                    u.ReleaseDC(render,dc)
                    if self._surface is None:
                        if mem and old:g.SelectObject(mem,old)
                        if bm:g.DeleteObject(bm)
                        if mem:g.DeleteDC(mem)
            _,_,_,mem,bm,old,data,header=self._surface
            if not u.PrintWindow(render,mem,2):return None
            g.SelectObject(mem,old)
            try:
                if g.GetDIBits(mem,bm,0,height,ctypes.byref(data),ctypes.byref(header),0)!=height:return None
                bgr=cv2.cvtColor(np.ctypeslib.as_array(data).reshape(height,width,4),cv2.COLOR_BGRA2BGR)
                if (width,height)!=(WIDTH,HEIGHT):bgr=cv2.resize(bgr,(WIDTH,HEIGHT),interpolation=cv2.INTER_AREA)
            finally:g.SelectObject(mem,bm)
            if float(bgr[::16,::16].std())<2:return None
            sig=bgr[::24,::24].tobytes()
            self._repeats=self._repeats+1 if sig==self._last_signature else 0
            self._last_signature=sig
            # A static loading/menu screen is normal. Probe ADB periodically.
            if self._repeats>=12 and self._repeats%12==0:return None
            return bgr
        except (OSError,ValueError,ImportError,ctypes.ArgumentError):return None
