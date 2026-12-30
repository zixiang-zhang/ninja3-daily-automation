"""Route replay via a dedicated Android input-device byte stream.

No SendInput, cursor movement, window activation, or foreground dependency.
Only the connected emulator's verified touchscreen path is opened.
"""
from __future__ import annotations
from dataclasses import replace
import json
import logging
import math
import re
import struct
import subprocess
import threading
from pathlib import Path

from nmd3.core.host_pointer import HOST_POINTER_EVENT, DOWN, MOVE, UP, unpack_position
from nmd3.core.host_input import HOST_KEY_EVENT

logger=logging.getLogger("nmd3.route")

def input_event_format(elf_header):
    """Linux input_event uses the ABI of Android's dd process."""
    values=re.findall(r"\b[0-9a-fA-F]{2}\b",elf_header)
    if values[:4]!=["7f","45","4c","46"]:raise RuntimeError("无法确认Android触控流的ABI")
    if values[4:5]==["02"]:return "<qqHHi"
    if values[4:5]==["01"]:return "<iiHHi"
    raise RuntimeError("不支持的Android触控流ABI")

def encode_events(events,fmt):
    out=bytearray()
    for typ,code,value in events:
        if typ not in (0,1,3) or not 0<=int(code)<=0xffff:raise ValueError("非法触控事件")
        out.extend(struct.pack(fmt,0,0,int(typ),int(code),int(value)))
    return bytes(out)

def encode_transport(packet):
    """Old Windows ADB treats 0x1a as EOF on stdin. ASCII octal is lossless."""
    return ("".join("\\0%03o"%b for b in packet)+"\n").encode("ascii")

class BackgroundTouchStream:
    """One persistent raw ADB pipe; send whole SYN_REPORT frames in one write."""
    def __init__(self,adb_path,serial,device):
        if not re.fullmatch(r"/dev/input/event\d+",device.path):raise ValueError("invalid input device")
        self.argv=[str(adb_path),"-s",str(serial)]
        self.device=device
        self.process=None;self.fmt=None;self._lock=threading.Lock();self._errors=[];self._stderr_thread=None
    def open(self):
        with self._lock:
            if self.process is not None and self.process.poll() is None:return self
        probe=subprocess.run(self.argv+["shell",f"test -w {self.device.path} && od -An -tx1 -N5 /system/bin/dd"],capture_output=True,timeout=5,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        if probe.returncode:raise RuntimeError("指定模拟器的触控设备不可写，拒绝抢占系统鼠标")
        fmt=input_event_format(probe.stdout.decode("ascii",errors="ignore").lower())
        ready=b"__NMD3_ROUTE_READY__"
        size=struct.calcsize(fmt)
        # Some Windows LDPlayer ADB builds read stdin in CRT text mode.
        # Octal ASCII survives Ctrl-Z and CRLF; Android printf decodes per frame.
        command=(f"test -w {self.device.path} && printf '__NMD3_ROUTE_READY__\n' && "
                 f"{{ while IFS= read -r line; do printf '%b' \"$line\"; done; }} | dd ibs=1 obs={size} of={self.device.path}")
        process=subprocess.Popen(self.argv+["shell","-T",command],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,bufsize=0,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        with self._lock:
            self.fmt=fmt
            self._errors=[]
            self.process=process
        def drain_stderr():
            for line in process.stderr:
                self._errors.append(line.decode("utf-8",errors="replace").strip())
                if len(self._errors)>12:self._errors.pop(0)
        self._stderr_thread=threading.Thread(target=drain_stderr,daemon=True);self._stderr_thread.start()
        # The pipe must acknowledge the right device before the timed sequence.
        line=[];event=threading.Event()
        def read():
            try:line.append(process.stdout.readline().strip())
            finally:event.set()
        threading.Thread(target=read,daemon=True).start()
        if not event.wait(3) or not line or line[0]!=ready or process.poll() is not None:
            self.close();raise RuntimeError("后台触控通道未确认启动")
        return self
    def send(self,events):
        binary=encode_events(events,self.fmt)
        if not binary:return
        packet=encode_transport(binary)
        with self._lock:
            p=self.process
            if p is None or p.poll() is not None:raise RuntimeError("后台触控通道已断开："+("; ".join(self._errors[-3:]) or "无远端错误回执"))
            data=memoryview(packet)
            while len(data):
                n=p.stdin.write(data)
                if not n:raise RuntimeError("后台触控流写入失败")
                data=data[n:]
    def close(self):
        with self._lock:
            p=self.process;self.process=None
            if p is None:return
            try:
                if p.stdin:p.stdin.close()
                p.wait(timeout=2)
            except (OSError,subprocess.TimeoutExpired):
                try:p.kill();p.wait(timeout=1)
                except (OSError,subprocess.TimeoutExpired):pass
            finally:
                if self._stderr_thread:self._stderr_thread.join(timeout=.5)
                if p.stdout:p.stdout.close()
                if p.stderr:p.stderr.close()

def load_key_curves(ld_dir,package,width=1280,height=720):
    """Read ONLY current game-specific LDPlayer key map; no arbitrary key injection."""
    if not ld_dir or not re.fullmatch(r"[A-Za-z0-9_.]+",package or ""):return {}
    folder=Path(ld_dir)/"vms"/"customizeConfigs"
    exact=folder/f"{package}_{width}x{height}.kmp"
    paths=[exact] if exact.is_file() else list(folder.glob(f"{package}_*.kmp"))
    if len(paths)!=1:return {}
    try:data=json.loads(paths[0].read_text(encoding="utf-8-sig"))
    except (OSError,ValueError):return {}
    curves={}
    duplicate_keys=set()
    for ent in data.get("keyboardMappings",[]):
        if ent.get("class")!="ClassKeyboardCurve":continue
        d=ent.get("data",{})
        if d.get("secondKey") not in (None,0):continue
        try:
            key=str(int(d["key"]))
            pts=[(float(p["timing"])/1000,round(int(p["x"])*1279/10000),round(int(p["y"])*719/10000)) for p in d["curve"]]
            if len(pts)<2 or pts[-1][0]<=0 or pts[-1][0]>5 or pts[0][0]!=0:continue
            if any(not (math.isfinite(t) and 0<=x<1280 and 0<=y<720) for t,x,y in pts):continue
            if any(b[0]<a[0] for a,b in zip(pts,pts[1:])):continue
            if key in duplicate_keys or key in curves:
                duplicate_keys.add(key);curves.pop(key,None);continue
            curves[key]=pts
        except (KeyError,ValueError,TypeError):continue
    return curves

def compile_background_route(route,key_curves=None):
    """Translate host events into Android contact slots at the original absolute times."""
    from nmd3.core.route import RouteTouchFrame
    frames=sorted(route.touch_frames,key=lambda f:f.t)
    host=any(e[0] in (HOST_POINTER_EVENT,HOST_KEY_EVENT) for f in frames for e in f.events)
    if not host:return route
    raw=[f for f in frames if any(e[0] not in (HOST_POINTER_EVENT,HOST_KEY_EVENT) for e in f.events)]
    pointer=any(e[0]==HOST_POINTER_EVENT for f in frames for e in f.events)
    keys=[(f.t,c,v) for f in frames for typ,c,v in f.events if typ==HOST_KEY_EVENT]
    if raw:
        # Mapped LDPlayer keys can appear in both host and Android streams.
        # Only discard duplicate host keys if Android tracking starts prove it.
        starts=[f.t for f in raw for typ,c,v in f.events if typ==3 and c==57 and v>=0]
        if not pointer and all(any(abs(t-s)<=.10 for s in starts) for t,_,v in keys if v==1):
            return replace(route,touch_frames=[RouteTouchFrame(f.t,[e for e in f.events if e[0] not in (HOST_POINTER_EVENT,HOST_KEY_EVENT)]) for f in raw])
        raise RuntimeError("录制混合了未能确认的触控和主机输入，需重新录制，后台模式不会抢鼠标兜底")
    curves=getattr(route,"host_key_curves",{}) or key_curves or {}
    # Pair each down with its own release before expanding the point samples.
    # A stationary key is a hold. Deliberate swipes/macros keep their own timing.
    releases = {}
    if getattr(route, "preserve_key_holds", False):
        pressed = {}
        for t, key, value in keys:
            if value == 1:
                pressed.setdefault(key, t)
            elif value == 0 and key in pressed:
                start = pressed.pop(key)
                if t > start:
                    releases[key, start] = t
    events=[];counter=0;mouse=None;keys_down=set()
    def add(t,gesture,kind,x,y):
        nonlocal counter
        events.append((float(t),counter,gesture,kind,int(x),int(y)));counter+=1
    for frame in frames:
        for typ,code,val in frame.events:
            if typ==HOST_POINTER_EVENT:
                x,y=unpack_position(val)
                if code==DOWN:
                    if mouse is not None:raise ValueError("重复鼠标按下")
                    mouse=("pointer",counter);add(frame.t,mouse,DOWN,x,y)
                elif code==MOVE:
                    if mouse is not None:add(frame.t,mouse,MOVE,x,y)
                elif code==UP:
                    if mouse is not None:add(frame.t,mouse,UP,x,y);mouse=None
                else:raise ValueError("unknown mouse event")
            elif typ==HOST_KEY_EVENT:
                if val==0:keys_down.discard(code);continue
                if val!=1 or code in keys_down:continue
                keys_down.add(code)
                pts=curves.get(str(code)) or curves.get(code)
                if not pts:raise RuntimeError(f"录制按键 {code} 没有可确认的游戏触控映射，后台模式拒绝发送系统按键")
                gesture=("key",counter)
                release = releases.get((code, frame.t))
                if release is not None:
                    _, x0, y0 = pts[0]
                    if any(abs(x-x0) > 3 or abs(y-y0) > 3 for _, x, y in pts):
                        release = None
                for i,(delay,x,y) in enumerate(pts):
                    if delay<0 or not 0<=x<1280 or not 0<=y<720:raise ValueError("无效按键映射")
                    kind = DOWN if i == 0 else UP if i == len(pts)-1 else MOVE
                    when = frame.t + delay
                    if release is not None:
                        if kind == MOVE and when >= release:
                            continue
                        if kind == UP:
                            when = release
                    add(when,gesture,kind,x,y)
    if mouse is not None:
        _,_,_,_,x,y=events[-1];add(route.duration,mouse,UP,x,y)
    return compile_contacts(route, events)


def compile_contacts(route, events):
    """Allocate Android contact slots for ordered point or gesture events."""
    from nmd3.core.route import RouteTouchFrame

    active={};out=[];tracking=1000
    cutoff=float(route.end_marker_t or max((e[0] for e in events),default=route.duration))
    for t,_,gesture,kind,x,y in sorted(events):
        if t>cutoff:break
        if kind==DOWN:
            if gesture in active:raise ValueError("duplicate contact")
            slot=next((i for i in range(16) if i not in active.values()),None)
            if slot is None:raise RuntimeError("同时触控点超过16个")
            was_empty=not active;active[gesture]=slot;tracking=tracking%65530+1
            ev=[(3,47,slot),(3,57,tracking),(3,53,x),(3,54,y),(3,58,2)]
            if was_empty:ev.append((1,330,1))
        elif kind==MOVE:
            if gesture not in active:continue
            ev=[(3,47,active[gesture]),(3,53,x),(3,54,y)]
        else:
            if gesture not in active:continue
            slot=active.pop(gesture);ev=[(3,47,slot),(3,57,-1)]
            if not active:ev.append((1,330,0))
        ev.append((0,0,0))
        out.append(RouteTouchFrame(t,ev))
    if active:
        release=[e for slot in sorted(active.values()) for e in ((3,47,slot),(3,57,-1))]+[(1,330,0),(0,0,0)]
        out.append(RouteTouchFrame(cutoff,release))
    compiled=replace(route,touch_frames=out,actions=[])
    compiled._background_precise=True
    return compiled
