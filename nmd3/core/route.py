"""Recordable route (跑法) system: synchronized video and touchscreen timelines.

Design (user-approved 2026-12-17):
- A route is a standalone JSON file in ``routes/``. Anyone can record their
  own, pick which one to run, and share files. Nothing is hard-coded.
- Recording: ADB records video, touch and keyboard frames together; t=0 is the first
  combat-HUD frame, so loading time never skews the timeline.
- Replay: actions fire on schedule; checkpoints (small reference crops taken
  during recording) measure drift and shift the remaining timeline.
  Unrecoverable drift, boss HP bar, or settlement stops replay cleanly and
  hands over to the existing auto-combat — replay never gets stuck.
- Coordinates are stored in 1280x720 space and scaled to the real device.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable, List, Optional

from nmd3.core.touch_input import (
    TouchDevice,
    is_keyboard_event,
    normalize_touch_event,
    parse_getevent_line,
    parse_touch_devices,
)
from nmd3.core.host_input import (
    HOST_KEY_EVENT,
    HostKeyboardRecorder,
    is_host_keyboard_event,
)

from nmd3.core.host_pointer import HOST_POINTER_EVENT, DOWN, HostPointerRecorder, precise_windows_timer

logger = logging.getLogger("nmd3.route")

ROUTE_FORMAT_VERSION = 3
SEGMENT_LABELS = {"first": "前半段", "second": "后半段", "full": "全程"}

def segment_label(segment):
    return SEGMENT_LABELS.get(segment, "前半段")

def segment_from_label(label):
    return next((k for k,v in SEGMENT_LABELS.items() if v==label), "first")
BASE_W, BASE_H = 1280, 720
ROUTES_DIRNAME = "routes"

# Built-in template styles. Templates ship as frameworks with example
# timelines; recording over them produces the user's real route.
TEMPLATE_STYLES = {
    "no_damage": ("无伤跑法", "稳健躲障碍，不贪金币/道具，以不掉血跑完前段为目标"),
    "speed": ("一速跑法", "最快速度跑完前段，技能赶路优先，容忍少量掉血"),
    "coins": ("金币跑法", "绕路吃金币和道具，收益优先，速度次之"),
}


@dataclass
class RouteAction:
    t: float          # seconds since combat start (t=0 = first HUD frame)
    kind: str         # "tap" | "swipe"
    x: int
    y: int
    x2: int = 0       # swipe end (tap: unused)
    y2: int = 0
    dur_ms: int = 60  # swipe duration


@dataclass
class RouteTouchFrame:
    t: float
    events: List[tuple[int, int, int]]


@dataclass
class RouteCheckpoint:
    t: float          # expected time of this visual landmark
    label: str = ""


@dataclass
class Route:
    name: str
    mode: str = "3v3"               # 3v3 | arena | trial
    map_name: str = ""              # 地图名, 如 鸦之巢; 空=通用/未指定
    difficulty: str = ""            # 难度等级: 新手/普通/精锐/困难/危险/噩梦/无双/天元
    segment: str = "first"          # first=前半段(常规训练) | second=后半段(从地图第二部分开始)
    owner: str = "custom"           # default=随脚本发布的默认跑法, custom=用户自己录的(优先)
    style: str = "custom"           # no_damage | speed | coins | custom
    description: str = ""
    ninja: str = ""                 # recorded loadout note (speed must match)
    weapon: str = ""
    recorded_at: str = ""
    is_template: bool = False       # True until user records over it
    version: int = ROUTE_FORMAT_VERSION
    actions: List[RouteAction] = field(default_factory=list)
    checkpoints: List[RouteCheckpoint] = field(default_factory=list)
    stop_on_boss: bool = True       # hand over to auto-combat at boss HP bar
    touch_frames: List[RouteTouchFrame] = field(default_factory=list)
    recording_video: str = ""
    validation_state: str = "legacy" # draft / verified / legacy
    end_marker: str = "" # shop / boss, observed in training
    end_marker_t: float = 0.0
    start_frame: str = ""
    setup_frame: str = ""
    season_effect: str = ""
    battle_effect: str = ""
    clock_source: str = "adb"
    clock_mode: str = "absolute"  # preserve recorded input timestamps; visual correction is opt-in
    last_input_timing: dict = field(default_factory=dict)
    last_verification_input_timing: str = ""
    host_key_curves: dict = field(default_factory=dict)
    last_verification_video: str = ""
    last_verification_trace: str = ""
    verification_artifacts: List[str] = field(default_factory=list)  # pending cleanup of older locked files
    last_verification_offset: float = 0.0
    last_verification_result: str = ""
    comparison: dict = field(default_factory=dict)
    visual_trace: str = ""  # timestamped visual landmarks, independent of MP4 limits
    capture_error: str = ""
    video_alignment_offset: float = 0.0  # Seconds from route start to the first video frame.

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Route":
        data = json.loads(path.read_text(encoding="utf-8"))
        action_fields = set(RouteAction.__dataclass_fields__)
        checkpoint_fields = set(RouteCheckpoint.__dataclass_fields__)
        data["actions"] = [
            RouteAction(**{k: v for k, v in a.items() if k in action_fields})
            for a in data.get("actions", [])
        ]
        data["checkpoints"] = [
            RouteCheckpoint(**{k: v for k, v in c.items() if k in checkpoint_fields})
            for c in data.get("checkpoints", [])
        ]
        data["touch_frames"] = [
            RouteTouchFrame(
                t=frame["t"],
                events=[tuple(int(value) for value in event) for event in frame.get("events", [])],
            )
            for frame in data.get("touch_frames", [])
        ]
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})

    def legacy_menu_preamble(self) -> bool:
        """Detect old tap-only recordings contaminated by pre-battle menus.

        The real faulty 2026-12-17 Crow route had four upper-panel clicks
        before a >30s gap; its first dense running actions began at 47.67s.
        Do not guess an offset or modify the user's recording silently.
        """
        if self.touch_frames or self.mode!="3v3" or len(self.actions)<8:return False
        actions=sorted(self.actions,key=lambda a:a.t)
        first=[a for a in actions if a.t<20]
        upper=[a for a in first if a.y<500]
        if len(upper)<3:return False
        post=[a for a in actions if a.t>=20 and a.y>=520 and (a.x<=300 or a.x>=950)]
        if len(post)<5:return False
        return post[0].t-max(a.t for a in upper)>20 and post[0].t>=35

    @property
    def duration(self) -> float:
        return max(
            max((a.t for a in self.actions), default=0.0),
            max((frame.t for frame in self.touch_frames), default=0.0),
        )

    @property
    def action_count(self) -> int:
        if not self.touch_frames:
            return len(self.actions)
        tracking_starts = sum(
            1
            for frame in self.touch_frames
            for event_type, code, value in frame.events
            if event_type == 3 and code == 57 and value >= 0
        )
        touch_starts = sum(
            1
            for frame in self.touch_frames
            for event_type, code, value in frame.events
            if event_type == 1 and code == 330 and value == 1
        )
        keyboard_starts = sum(
            1
            for frame in self.touch_frames
            for event_type, code, value in frame.events
            if (
                is_keyboard_event(event_type, code)
                or is_host_keyboard_event(event_type, code)
            )
            and value == 1
        )
        pointer_starts = sum(event_type == HOST_POINTER_EVENT and code == DOWN for frame in self.touch_frames for event_type, code, value in frame.events)
        return max(tracking_starts, touch_starts) + keyboard_starts + pointer_starts


def routes_dir(root: Optional[Path] = None) -> Path:
    return (root or Path(__file__).resolve().parents[2]) / ROUTES_DIRNAME


def route_output_path(
    name: str,
    mode: str,
    root: Optional[Path] = None,
    difficulty: str = "",
    map_name: str = "",
) -> tuple[Path, str]:
    directory = routes_dir(root)

    def safe(value: str) -> str:
        return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", value).strip(" .") or "跑法"

    for suffix in range(1, 10000):
        saved_name = name if suffix == 1 else f"{name} ({suffix})"
        safe_name = safe(saved_name)
        if mode == "3v3" and (difficulty or map_name):
            filename = f"3v3_{safe(difficulty)}_{safe(map_name)}_{safe_name}.json"
        else:
            filename = f"{safe(mode)}_{safe_name}.json"
        path = directory / filename
        if not path.exists():
            return path, saved_name
    raise RuntimeError("跑法目录中同名文件过多，无法为新跑法分配安全文件名。")


AUTHOR_DEFAULT_CHOICE = "作者默认跑法"
DEFAULT_CHOICES = ("", "自动选择", "默认跑法", AUTHOR_DEFAULT_CHOICE)


def list_routes(mode: Optional[str] = None, root: Optional[Path] = None) -> List[Path]:
    d=routes_dir(root)
    if not d.exists():return []
    out=[]
    for p in sorted([*d.glob("*.json"),*(d/"defaults").glob("*.json")]):
        if mode:
            try:
                if Route.load(p).mode!=mode:continue
            except Exception:continue
        out.append(p)
    return out


def route_video_path(route, root=None, verification=False):
    value=route.last_verification_video if verification else route.recording_video
    if not value:return None
    base=Path(root or Path(__file__).resolve().parents[2]).resolve()
    folder=(base/"routes"/"recordings").resolve()
    target=(base/Path(value)).resolve()
    try:target.relative_to(folder)
    except ValueError:return None
    try:return target if target.is_file() and target.stat().st_size>0 else None
    except OSError:return None


def route_input_timing_path(route,root=None):
    value=getattr(route,"last_verification_input_timing","")
    if not value:return None
    base=Path(root or Path(__file__).resolve().parents[2]).resolve()
    folder=(base/"routes"/"recordings").resolve();path=(base/Path(value)).resolve()
    try:path.relative_to(folder)
    except ValueError:return None
    return path if path.suffix==".json" and path.is_file() else None


MEDIA_FIELDS=("recording_video","start_frame","setup_frame","visual_trace",
              "last_verification_video","last_verification_trace","last_verification_input_timing")
VERIFICATION_FIELDS=("last_verification_video","last_verification_trace","last_verification_input_timing")


def _media_path(value,root=None):
    if not isinstance(value,(str,Path)) or not str(value):return None
    base=Path(root or Path(__file__).resolve().parents[2]).resolve()
    folder=base/"routes"/"recordings"
    if folder.is_symlink() or folder.resolve()!=folder:return None
    raw=base/Path(value)
    try:
        path=raw.resolve()
        path.relative_to(folder)
        if raw.is_symlink() or raw.absolute()!=path or path.suffix.lower() not in (".mp4",".jpg",".jpeg",".png",".npz",".json"):return None
        return path
    except (ValueError,OSError,RuntimeError):return None


def route_artifact_paths(route,root=None,verification_only=False):
    fields=VERIFICATION_FIELDS if verification_only else MEDIA_FIELDS
    values=[getattr(route,k,"") for k in fields]+list(getattr(route,"verification_artifacts",[]) or [])
    return {p for v in values if (p:=_media_path(v,root)) is not None}


def purge_recording_artifacts(paths,root=None,ignore_route=None):
    """Delete explicit media only, never files used by any active route."""
    candidates={p for v in paths if (p:=_media_path(v,root)) is not None}
    protected=set()
    for p in list_routes(root=root):
        if ignore_route is not None and p.resolve()==Path(ignore_route).resolve():continue
        # Fail closed if a route cannot be parsed: its references may be unknown.
        protected.update(route_artifact_paths(Route.load(p),root))
    result={"removed":[],"shared":[],"failed":[],"bytes":0}
    for p in sorted(candidates):
        if p in protected:
            result["shared"].append(str(p));continue
        try:
            if p.is_file():
                size=p.stat().st_size;p.unlink();result["removed"].append(str(p));result["bytes"]+=size
        except OSError:result["failed"].append(str(p))
    return result


def delete_route_with_media(path,root=None):
    directory,source,route=_checked_personal_route(path,root)
    media=route_artifact_paths(route,root)
    # Read active routes before archiving so malformed metadata cannot cause data loss.
    for p in list_routes(root=root):Route.load(p)
    dest=archive_route_file(source,root)
    result=purge_recording_artifacts(media,root)
    return dest,result


def save_verification_and_cleanup(route,path,previous_media,root=None):
    """Persist new metadata before removing superseded video/trace/timing files."""
    current={p for k in MEDIA_FIELDS if (p:=_media_path(getattr(route,k,""),root)) is not None}
    stale=set(previous_media)-current
    # Keep stale references on disk until deletion succeeds, including when a file is locked.
    route.verification_artifacts=sorted(str(p) for p in stale)
    route.save(path)
    result=purge_recording_artifacts(stale,root,ignore_route=path)
    route.verification_artifacts=result["failed"]
    route.save(path)
    return result


def _checked_personal_route(path,root=None):
    directory=routes_dir(root).resolve()
    source=Path(path)
    if source.is_symlink():raise ValueError("拒绝操作链接文件")
    source=source.resolve()
    if source.parent!=directory or source.suffix.lower()!=".json":
        raise ValueError("只允许操作 routes 目录中的个人跑法")
    route=Route.load(source)
    if route.mode!="3v3" or route.is_template or route.owner=="default":
        raise ValueError("不能删除或覆盖内置默认/模板跑法")
    return directory,source,route


def archive_route_file(path,root=None):
    """Remove only selected user route from active list; preserve files and videos."""
    directory,source,_=_checked_personal_route(path,root)
    trash=directory/"deleted"
    trash.mkdir(exist_ok=True)
    if trash.is_symlink() or trash.resolve()!=directory/"deleted":
        raise ValueError("删除归档目录不在跑法目录中")
    folder=trash/(f"{time.time_ns()}_{uuid.uuid4().hex[:8]}")
    folder.mkdir()
    dest=folder/source.name
    source.rename(dest)
    return dest


def list_archived_routes(root=None):
    directory=routes_dir(root).resolve();trash=directory/"deleted"
    if not trash.is_dir() or trash.is_symlink() or trash.resolve()!=directory/"deleted":return []
    return sorted((p for p in trash.glob("*/*.json") if not p.is_symlink() and p.resolve().parent.parent==trash.resolve()),key=lambda p:p.parent.name,reverse=True)


def restore_archived_route(path,root=None):
    directory=routes_dir(root).resolve()
    src=Path(path)
    if src.is_symlink():raise ValueError("拒绝恢复链接文件")
    src=src.resolve()
    if src not in [p.resolve() for p in list_archived_routes(root)]:raise ValueError("无效的已删除跑法")
    dest=directory/src.name
    if dest.exists():raise FileExistsError("原文件名已被使用；为避免覆盖，请先重命名或删除当前同名跑法")
    src.rename(dest)
    return dest


def default_route_path(route, root=None):
    """One author default per difficulty, map and segment."""
    directory=routes_dir(root).resolve()
    folder=directory/"defaults"
    def safe(value):
        bad=set('<>:"/|?*')|{chr(92)}
        return "".join("_" if ord(c)<32 or c in bad else c for c in str(value)).strip(" .") or "未命名"
    return folder/f"3v3_default_{safe(route.difficulty)}_{safe(route.map_name)}_{route.segment}.json"


def promote_default_route(path,root=None,replace_existing=False):
    """Create a portable, validated author copy; never publish personal MP4s."""
    directory,source,route=_checked_personal_route(path,root)
    if not eligible_match_route(route,route.difficulty,route.map_name,route.segment):
        raise ValueError("必须先通过对应商店终点验证，才能设为作者默认跑法")
    dest=default_route_path(route,root)
    if dest.exists() and not replace_existing:raise FileExistsError("该地图这一段已有作者默认跑法")
    dest.parent.mkdir(exist_ok=True)
    if dest.parent.is_symlink() or dest.parent.resolve()!=directory/"defaults":raise ValueError("默认跑法目录不安全")
    from nmd3.core.background_route import compile_background_route
    portable=compile_background_route(route,route.host_key_curves)
    from nmd3.core.route_sync import export_default_trace
    trace_path=export_default_trace(route,root,dest.stem)
    author=replace(portable,owner="default",
        name=f"作者默认-{route.difficulty}-{route.map_name}-{segment_label(route.segment)}",
        description="",ninja="",weapon="",recording_video="",start_frame="",setup_frame="",
        last_verification_video="",last_verification_trace="",last_verification_input_timing="",verification_artifacts=[],last_verification_offset=0.,
        visual_trace=trace_path,host_key_curves={},video_alignment_offset=0.)
    temp=dest.with_name(dest.stem+"."+uuid.uuid4().hex[:8]+".tmp")
    # Atomic replace after explicit confirmation; never change the source recording.
    author.save(temp)
    temp.replace(dest)
    return dest




def make_template(style: str, mode: str = "3v3") -> Route:
    """Framework route with an example rhythm timeline to record over."""
    label, desc = TEMPLATE_STYLES[style]
    jump, flip = (1090, 622), (190, 622)
    if style == "no_damage":
        acts = [(2.0, flip), (3.5, jump), (5.0, flip), (6.5, jump), (8.0, flip), (9.5, jump)]
    elif style == "speed":
        acts = [(1.5, jump), (2.6, jump), (3.7, flip), (4.8, jump), (5.9, jump), (7.0, flip)]
    else:  # coins: detour rhythm (jump to coin lines, flip back down)
        acts = [(2.0, jump), (3.2, jump), (4.4, flip), (5.6, jump), (6.8, jump), (8.0, flip)]
    return Route(
        name=f"{label}模板",
        mode=mode,
        style=style,
        description=desc + "（模板：请用录制功能覆盖为你自己的真实跑法）",
        is_template=True,
        actions=[RouteAction(t=t, kind="tap", x=x, y=y) for t, (x, y) in acts],
        checkpoints=[RouteCheckpoint(t=4.0, label="中段地标"), RouteCheckpoint(t=8.0, label="后段地标")],
    )


def ensure_templates(root: Optional[Path] = None) -> List[Path]:
    d = routes_dir(root)
    d.mkdir(parents=True, exist_ok=True)
    made = []
    for style, (label, _desc) in TEMPLATE_STYLES.items():
        p = d / f"3v3_{label}.json"
        if not p.exists():
            make_template(style).save(p)
            made.append(p)
    return made


# ---------------------------------------------------------------- recorder

class RouteRecorder:
    """Capture touchscreen events via ADB and LDPlayer key-mapped keys on Windows.

    t=0 is set by mark_start() when the combat HUD first appears, so the
    timeline aligns with replay regardless of loading time.
    """

    def __init__(self, adb_path: str, serial: str, dev_w: int = BASE_W, dev_h: int = BASE_H):
        self.adb_path, self.serial = adb_path, serial
        self.dev_w, self.dev_h = dev_w, dev_h
        self.touch_frames: List[RouteTouchFrame] = []
        self.touch_device: Optional[TouchDevice] = None
        self._t0: Optional[float] = None
        self._proc: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None
        self._frame_events: List[tuple[int, int, int]] = []
        self._current_slot = 0
        self._active_slots = set()
        self._legacy_touch_down = False
        self._state_lock = threading.Lock()
        self._host_pointer = HostPointerRecorder(adb_path, serial)
        def exact_game_focused():
            from nmd3.core.host_pointer import user32
            windows=self._host_pointer.windows
            return bool(windows and user32().GetForegroundWindow()==windows[0])
        self._host_keyboard = HostKeyboardRecorder(is_focused=exact_game_focused)
        self._end_at = None

    def mark_start(self, started_at: Optional[float] = None) -> None:
        timeline_start = started_at if started_at is not None else time.perf_counter()
        with self._state_lock:
            self._frame_events.clear()
            self._active_slots.clear()
            self._legacy_touch_down = False
            self._t0 = timeline_start
        self._host_keyboard.mark_start(timeline_start)
        self._host_pointer.mark_start(timeline_start)

    def start(self) -> None:
        result = subprocess.run(
            [self.adb_path, "-s", self.serial, "shell", "getevent", "-lp"],
            capture_output=True,
            timeout=8,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        output = result.stdout.decode("utf-8", errors="replace")
        devices = parse_touch_devices(output)
        if result.returncode != 0 or not devices:
            raise RuntimeError("未能识别模拟器触摸设备；请检查 ADB 连接和触摸权限。")
        self.touch_device = devices[0]
        cmd = [self.adb_path, "-s", self.serial, "shell", "getevent", "-t", self.touch_device.path]
        self._proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            bufsize=1,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        time.sleep(0.1)
        if self._proc.poll() is not None:
            raise RuntimeError(f"无法读取触摸设备 {self.touch_device.path} 的事件流。")
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()
        try:
            self._host_pointer.start()
            self._host_keyboard.start()
        except Exception:
            self.stop()
            raise

    def check_running(self) -> None:
        proc = self._proc
        if proc is None:
            raise RuntimeError("触控事件采集进程尚未启动。")
        return_code = proc.poll()
        if return_code is not None:
            raise RuntimeError(f"触控事件采集进程意外结束（退出码 {return_code}）。")
        if self._thread is None or not self._thread.is_alive():
            raise RuntimeError("触控事件读取线程意外结束。")
        self._host_keyboard.check_running()
        self._host_pointer.check_running()

    def mark_end(self, ended_at=None):
        ended=time.perf_counter() if ended_at is None else ended_at
        if self._end_at is None or ended<self._end_at:
            self._end_at=ended
            self._host_pointer.mark_end(self._end_at)

    def stop(self) -> List[RouteTouchFrame]:
        if self._end_at is None: self.mark_end()
        proc = self._proc
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)
            self._proc = None
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None
        if proc is not None and proc.stdout is not None:
            proc.stdout.close()
        self._finish_active_touches()
        key_events = self._host_keyboard.stop()
        pointer_events = self._host_pointer.stop()
        # LDPlayer host mouse can be invisible to Android getevent; when both
        # paths exist native mouse is authoritative, avoid double-injecting it.
        if pointer_events:
            self.touch_frames = [RouteTouchFrame(t, [(HOST_POINTER_EVENT, kind, value)]) for t,kind,value in pointer_events]
        if self._end_at is not None and self._t0 is not None:
            end=max(0,self._end_at-self._t0)
            self.touch_frames=[f for f in self.touch_frames if f.t<=end+.002]
            # Close any Android touch slots or legacy touch contacts left active after trimming to `end`!
            active_slots: set[int] = set()
            cur_slot = 0
            legacy_down = False
            for f in self.touch_frames:
                for et, ec, ev in f.events:
                    if et == 3 and ec == 47:
                        cur_slot = ev
                    elif et == 3 and ec == 57:
                        if ev < 0:
                            active_slots.discard(cur_slot)
                        else:
                            active_slots.add(cur_slot)
                    elif et == 1 and ec == 330:
                        legacy_down = ev != 0
            close_ev: List[tuple[int, int, int]] = []
            for slot in sorted(active_slots):
                close_ev.extend(((3, 47, slot), (3, 57, -1)))
            if legacy_down:
                close_ev.append((1, 330, 0))
            if close_ev:
                close_ev.append((0, 0, 0))
                self.touch_frames.append(RouteTouchFrame(t=round(end, 3), events=close_ev))
            key_events=[e for e in key_events if e[0]<=end]
            pressed=set()
            for t,key,down in key_events:
                if down:pressed.add(key)
                else:pressed.discard(key)
            key_events.extend((end,key,0) for key in sorted(pressed))
        self.touch_frames.extend(
            RouteTouchFrame(
                t=event_time,
                events=[(HOST_KEY_EVENT, virtual_key, value)],
            )
            for event_time, virtual_key, value in key_events
        )
        return sorted(self.touch_frames, key=lambda frame: frame.t)

    def _read_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None or self.touch_device is None:
            return
        for line in proc.stdout:
            self._consume_getevent_line(line)

    def _consume_getevent_line(self, line: str) -> None:
        if self.touch_device is None:
            return
        parsed = parse_getevent_line(line)
        if parsed is None:
            return
        path, event_type, code, value = parsed
        if path != self.touch_device.path:
            return
        if is_keyboard_event(event_type, code):
            return
        event = normalize_touch_event((event_type, code, value), self.touch_device)
        with self._state_lock:
            if event_type == 0 and code == 0:
                has_contact_event = any(
                    (frame_type == 3 and frame_code == 57)
                    or (frame_type == 1 and frame_code == 330)
                    for frame_type, frame_code, _ in self._frame_events
                )
                has_active_contact = bool(self._active_slots or self._legacy_touch_down)
                if (
                    self._frame_events
                    and self._t0 is not None
                    and (has_contact_event or has_active_contact)
                ):
                    self.touch_frames.append(
                        RouteTouchFrame(
                            t=max(0.0, round(time.perf_counter() - self._t0, 3)),
                            events=list(self._frame_events) + [event],
                        )
                    )
                self._frame_events.clear()
                return
            self._frame_events.append(event)
            if event_type == 3 and code == 47:
                self._current_slot = value
            elif event_type == 3 and code == 57:
                if value < 0:
                    self._active_slots.discard(self._current_slot)
                else:
                    self._active_slots.add(self._current_slot)
            elif event_type == 1 and code == 330:
                self._legacy_touch_down = value != 0

    def _finish_active_touches(self) -> None:
        with self._state_lock:
            if self._t0 is None:
                return
            events: List[tuple[int, int, int]] = []
            for slot in sorted(self._active_slots):
                events.extend(((3, 47, slot), (3, 57, -1)))
            if self._legacy_touch_down:
                events.append((1, 330, 0))
            if events:
                events.append((0, 0, 0))
                self.touch_frames.append(
                    RouteTouchFrame(
                        t=max(0.0, (self._end_at if self._end_at is not None else time.perf_counter()) - self._t0),
                        events=events,
                    )
                )
            self._active_slots.clear()
            self._legacy_touch_down = False


class RouteVideoRecorder:
    """Capture a synchronized emulator video and stop it cleanly on request."""

    def __init__(self, adb_path: str, serial: str):
        self.adb_path, self.serial = adb_path, serial
        self.remote_path = f"/sdcard/nmd3_route_{uuid.uuid4().hex}.mp4"
        self.process: Optional[subprocess.Popen] = None
        self.remote_pid: Optional[str] = None
        self.started_at: Optional[float] = None
        self.alignment_offset = 0.0

    def _run_adb(self, *args: str, timeout: float = 8.0) -> subprocess.CompletedProcess:
        return subprocess.run(
            [self.adb_path, "-s", self.serial, *args],
            capture_output=True,
            timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    def _screenrecord_pids(self) -> set[str]:
        result = self._run_adb("shell", "pidof", "screenrecord")
        return set(result.stdout.decode("ascii", errors="ignore").split())

    def start(self) -> None:
        existing = self._screenrecord_pids()
        if existing:
            raise RuntimeError("模拟器已有录屏任务运行；为避免误停其他录屏，请先结束它再录制跑法。")
        self.process = subprocess.Popen(
            [
                self.adb_path, "-s", self.serial, "shell", "screenrecord",
                "--time-limit", "180", "--bit-rate", "4000000", self.remote_path,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        deadline = time.perf_counter() + 3.0
        while time.perf_counter() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError("模拟器录屏启动失败，请检查 screenrecord 是否可用。")
            pids = self._screenrecord_pids()
            new_pids = pids - existing
            if new_pids:
                self.remote_pid = sorted(new_pids)[0]
                self.started_at = time.perf_counter()
                return
            time.sleep(0.1)
        pids = self._screenrecord_pids() - existing
        if pids:
            self.remote_pid = sorted(pids)[0]
            self._run_adb("shell", "kill", "-2", self.remote_pid)
        if self.process.poll() is None:
            self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=2)
        self.process = None
        raise RuntimeError("未能确认模拟器录屏已启动；请检查 ADB 和录屏权限。")

    def mark_alignment(self, timeline_start: float) -> None:
        if self.started_at is None:
            raise RuntimeError("录屏尚未启动，无法对齐视频时间轴。")
        self.alignment_offset = max(0.0, self.started_at - timeline_start)

    def stop(self, local_path: Path) -> Path:
        if self.process is None or self.remote_pid is None:
            raise RuntimeError("录屏尚未成功启动，无法保存视频。")
        running = self._screenrecord_pids()
        if self.remote_pid in running:
            result = self._run_adb("shell", "kill", "-2", self.remote_pid)
            if result.returncode != 0:
                raise RuntimeError("无法结束模拟器录屏进程，视频未能正常封装。")
        try:
            self.process.wait(timeout=12)
        except subprocess.TimeoutExpired as exc:
            self.process.kill()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
            self.process = None
            raise RuntimeError("等待模拟器录屏封装视频超时。") from exc
        local_path.parent.mkdir(parents=True, exist_ok=True)
        pulled = self._run_adb("pull", self.remote_path, str(local_path), timeout=45)
        if pulled.returncode != 0 or not local_path.is_file() or local_path.stat().st_size == 0:
            details = pulled.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"录屏文件保存失败: {details or 'ADB pull 未成功'}")
        self._run_adb("shell", "rm", "-f", self.remote_path)
        self.process = None
        return local_path


# ------------------------------------------------------------------ player

def summarize_input_timing(rows,expected_count,tolerance_ms=20.):
    """Compare ORIGINAL expected timestamps to actual host dispatch timestamps.

    The transport sends Android contacts on the local ADB stream. This measures
    host dispatch/queue completion, not rendered animation or server latency.
    """
    errors=[abs((r["sent"]-r["expected"])*1000) for r in rows]
    scheduled_errors=[abs((r["sent"]-r.get("scheduled",r["expected"]))*1000) for r in rows]
    corrections=[abs((r.get("scheduled",r["expected"])-r["expected"])*1000) for r in rows]
    holds=[];active={};slot=0
    for row in rows:
        for typ,code,value in row.get("events",[]):
            if typ==3 and code==47:slot=value
            elif typ==3 and code==57:
                if value>=0:active[slot]=(row["expected"],row["sent"])
                elif slot in active:
                    exp,actual=active.pop(slot)
                    expected_ms=(row["expected"]-exp)*1000
                    actual_ms=(row["sent"]-actual)*1000
                    holds.append({"expected_ms":round(expected_ms,2),"sent_ms":round(actual_ms,2),"error_ms":round(actual_ms-expected_ms,2)})
    matched=sum(e<=tolerance_ms for e in errors)
    ordered=sorted(errors)
    return {
        "aligned_percent":round(100*matched/expected_count,1) if expected_count else None,
        "aligned":matched,"sent":len(rows),"expected":expected_count,"tolerance_ms":tolerance_ms,
        "scheduled_aligned_percent":round(100*sum(e<=tolerance_ms for e in scheduled_errors)/expected_count,1) if expected_count else None,
        "scheduled_max_error_ms":round(max(scheduled_errors),2) if scheduled_errors else None,
        "max_correction_ms":round(max(corrections),2) if corrections else None,
        "mean_abs_error_ms":round(sum(errors)/len(errors),2) if errors else None,
        "p95_abs_error_ms":round(ordered[min(len(ordered)-1,max(0,int(.95*len(ordered)+.999)-1))],2) if errors else None,
        "max_abs_error_ms":round(max(errors),2) if errors else None,
        "hold_count":len(holds),"hold_mean_abs_error_ms":round(sum(abs(h["error_ms"]) for h in holds)/len(holds),2) if holds else None,
        "hold_max_abs_error_ms":round(max(abs(h["error_ms"]) for h in holds),2) if holds else None,
        "hold_details":holds,
    }


class RoutePlayer:
    """Replay a route timeline with drift correction and clean handoff.

    Callbacks keep this engine decoupled from the game tasks:
    - tap(x, y) / swipe(x, y, x2, y2, dur_ms): legacy route input
    - touch_frame(frame) / release_touches(): replay captured touch/key frames
    - should_stop() -> str: non-empty reason (boss/settlement) to hand over
    - checkpoint_drift(cp) -> float|None: measured drift seconds at a
      checkpoint (positive = we are late); None = landmark not seen
    """

    def __init__(
        self,
        route: Route,
        tap: Callable[[int, int], None],
        swipe: Callable[[int, int, int, int, int], None],
        should_stop: Optional[Callable[[], str]] = None,
        checkpoint_drift: Optional[Callable[[RouteCheckpoint], Optional[float]]] = None,
        max_drift: float = 1.2,
        poll_sec: float = 0.008,
        touch_frame: Optional[Callable[[RouteTouchFrame], None]] = None,
        release_touches: Optional[Callable[[], None]] = None,
        async_stop_watcher: bool = True,
        stop_check_interval: float = 0.35,
        visual_sync=None, input_guard=None,
    ):
        self.route, self.tap, self.swipe = route, tap, swipe
        self.should_stop = should_stop or (lambda: "")
        self.checkpoint_drift = checkpoint_drift
        self.max_drift, self.poll_sec = max_drift, poll_sec
        self.touch_frame = touch_frame
        self.release_touches = release_touches
        self.async_stop_watcher = async_stop_watcher
        self.stop_check_interval = max(0.1, float(stop_check_interval))
        self.visual_sync = visual_sync
        self.input_guard = input_guard
        self.input_timing={}
        self.input_timing_rows=[]

    def play(self, t0: Optional[float] = None) -> str:
        with precise_windows_timer():
            return self._play(t0)

    def _play(self, t0: Optional[float] = None) -> str:
        """Returns why replay ended: finished | boss | settlement | shop | drift | stopped.

        When ``async_stop_watcher=True`` and ``should_stop`` is provided, stop checks
        run on a background daemon thread so slow screencap calls (~280ms) NEVER stall
        the timed-tap action loop!
        """
        if self.route.touch_frames and self.touch_frame is None:
            raise RuntimeError("此跑法包含触控或键盘轨迹，但当前回放设备未提供输入注入器。")
        start = t0 if t0 is not None else time.perf_counter()
        offset = 0.0  # accumulated drift correction
        timeline = (
            [(frame.t, frame) for frame in sorted(self.route.touch_frames, key=lambda f: f.t)]
            if self.route.touch_frames
            else [(action.t, action) for action in sorted(self.route.actions, key=lambda a: a.t)]
        )
        checkpoints = sorted(self.route.checkpoints, key=lambda c: c.t)
        ai = ci = 0
        logger.info(
            "[跑法] 开始回放「%s」(%s) %d 个操作，预计 %.1fs。",
            self.route.name,
            segment_label(self.route.segment),
            self.route.action_count,
            self.route.duration,
        )

        stop_reason_box: List[str] = [""]
        stop_exc_box: List[Optional[BaseException]] = [None]
        watcher_done = threading.Event()
        watcher_thread: Optional[threading.Thread] = None

        if self.async_stop_watcher and self.should_stop is not None:
            def _watch():
                while not watcher_done.is_set():
                    try:
                        r = self.should_stop()
                    except BaseException as exc:
                        stop_exc_box[0] = exc
                        stop_reason_box[0] = "stopped"
                        return
                    if r:
                        stop_reason_box[0] = r
                        return
                    watcher_done.wait(self.stop_check_interval)

            watcher_thread = threading.Thread(target=_watch, daemon=True)
            watcher_thread.start()

        next_stop_check = start
        from nmd3.core.host_pointer import HOST_POINTER_EVENT
        native=bool(getattr(self.route,"_background_precise",False)) or any(e[0]==HOST_POINTER_EVENT for f in self.route.touch_frames for e in f.events)
        dispatch_errors=[]
        self.input_timing_rows=[]
        last_dispatch=None
        # Visual correction moves only between physical gestures. Never
        # change the duration of an in-flight jump/slide or held pointer.
        held_slots=set();active_slot=0;legacy_held=False;latched_visual=0.0;gesture_delay=0.0
        try:
            while ai < len(timeline):
                if watcher_thread is not None:
                    if stop_exc_box[0] is not None:
                        raise stop_exc_box[0]
                    if stop_reason_box[0]:
                        logger.info("[跑法] 回放交接：%s。", stop_reason_box[0])
                        return stop_reason_box[0]
                elif time.perf_counter() >= next_stop_check:
                    reason = self.should_stop()
                    next_stop_check = time.perf_counter() + 0.25
                    if reason:
                        logger.info("[跑法] 回放交接：%s。", reason)
                        return reason
                if not held_slots and not legacy_held:
                    latched_visual=self.visual_sync.offset if self.visual_sync else 0.0
                    gesture_delay=0.0
                now = time.perf_counter() - start + offset + latched_visual - gesture_delay
                while ci < len(checkpoints) and checkpoints[ci].t <= now:
                    cp = checkpoints[ci]
                    ci += 1
                    if self.checkpoint_drift:
                        drift = self.checkpoint_drift(cp)
                        if drift is not None:
                            if abs(drift) > self.max_drift:
                                logger.warning("[跑法] 校准点「%s」漂移 %.2fs 超限，放弃回放交接后续战斗。", cp.label, drift)
                                return "drift"
                            offset -= drift
                            logger.info("[跑法] 校准点「%s」漂移 %.2fs，已纠偏。", cp.label, drift)
                event_time, event = timeline[ai]
                remaining = event_time - now
                if remaining < -self.max_drift:
                    logger.warning(
                        "[跑法] 动作 #%d 滞后 %.2fs 超限(可能ADB短暂卡顿)，中止回放避免错拍乱点！",
                        ai + 1,
                        -remaining,
                    )
                    return "drift"
                if remaining <= 0.002:
                    # Reliable absolute deadlines; never collapse adjacent distinct inputs
                    # after a stall. Preserve a tiny gap between independent events.
                    stamp=time.perf_counter()
                    if last_dispatch is not None and stamp-last_dispatch < .002 and event_time > timeline[ai-1][0]+.002:
                        time.sleep(.001);continue
                    if native and remaining < -.15:
                        logger.warning("[跑法] 原生输入错拍 %.3fs，停止避免连点。", -remaining)
                        return "drift"
                    if self.input_guard:
                        guard=self.input_guard(event_time,stamp-start)
                        if guard:return guard
                    dispatch_errors.append(max(0.,-remaining))
                    last_dispatch=stamp
                    ai += 1
                    dispatch_at=time.perf_counter()-start
                    scheduled_at=event_time-offset-latched_visual+gesture_delay
                    if self.route.touch_frames:
                        if not held_slots and not legacy_held and any((typ==3 and code==57 and value>=0) or (typ==1 and code==330 and value) for typ,code,value in event.events):
                            # A first contact can already be late when the HUD is detectable.
                            # Preserve its actual duration rather than compressing release.
                            gesture_delay=max(0.0,dispatch_at-scheduled_at)
                        self.touch_frame(event)
                        for typ,code,value in event.events:
                            if typ==3 and code==47:active_slot=value
                            elif typ==3 and code==57:
                                if value<0:held_slots.discard(active_slot)
                                else:held_slots.add(active_slot)
                            elif typ==1 and code==330:legacy_held=bool(value)
                    elif event.kind == "swipe":
                        self.swipe(event.x, event.y, event.x2, event.y2, event.dur_ms)
                    else:
                        self.tap(event.x, event.y)
                    self.input_timing_rows.append({"expected":event_time,"scheduled":scheduled_at,"sent":dispatch_at,"queued":time.perf_counter()-start,"events":list(event.events) if self.route.touch_frames else []})
                    continue
                time.sleep(min(self.poll_sec, max(0.001, remaining * 0.6)))
            logger.info("[跑法] 「%s」回放完成，交接后续阶段。", self.route.name)
            return "finished"
        finally:
            watcher_done.set()
            self.input_timing=summarize_input_timing(self.input_timing_rows,len(timeline))
            if self.input_timing_rows:logger.info("[跑法] 原始时间轴≤20ms：%s%%；校准后调度≤20ms：%s%%；最大校准=%sms；按住时差max=%sms",self.input_timing["aligned_percent"],self.input_timing["scheduled_aligned_percent"],self.input_timing["max_correction_ms"],self.input_timing["hold_max_abs_error_ms"])
            if self.route.touch_frames and self.release_touches is not None:
                try:
                    self.release_touches()
                except Exception as exc:
                    logger.debug("[跑法] release_touches 清理异常(已忽略，不掩盖上层停止/顶号信号): %s", exc)
            if watcher_thread is not None:
                watcher_thread.join(timeout=2.5)
            if dispatch_errors:
                logger.info("[跑法] 已送出 %d/%d 帧，最大调度延迟 %.1fms", len(dispatch_errors), len(timeline), max(dispatch_errors)*1000)


# ------------------------------------------------- map-aware route picking

# Season-rotating map pool per difficulty (S29, verified 2026-12-17 screenshots).
# UPDATE THIS TABLE EVERY SEASON: maps rotate, routes are keyed by
# difficulty+map+style, so last season's routes simply stop matching.
MAPS_BY_DIFFICULTY = {
    "新手": ("炎之窟", "暗之狱", "鸦之巢"),
    "普通": ("炎之窟", "暗之狱", "鸦之巢"),
    "精锐": ("炎之窟", "暗之狱", "鸦之巢"),
    "困难": ("炎之窟", "鸦之巢", "雾隐湖"),
    "危险": ("鸦之巢", "赤焰地", "铸兵场"),
    "噩梦": ("石之穴", "热带林", "海底城"),
    "无双": ("幽冥府", "度假岛", "桃源州", "淬剑坊"),
    "天元": ("幽冥府", "度假岛", "桃源州", "淬剑坊"),
}
KNOWN_3V3_MAPS = tuple(dict.fromkeys(m for maps in MAPS_BY_DIFFICULTY.values() for m in maps))
DIFFICULTIES = ("新手", "普通", "精锐", "困难", "危险", "噩梦", "无双", "天元")


def detect_difficulty(text: str) -> str:
    for name in DIFFICULTIES:
        if name in (text or ""):
            return name
    return ""


def known_map_names(root: Optional[Path] = None) -> tuple:
    """Built-in maps plus every map name users recorded routes for, so new
    difficulty tiers become recognisable as soon as a route exists."""
    names = list(KNOWN_3V3_MAPS)
    for path in list_routes("3v3", root):
        try:
            name = Route.load(path).map_name
        except Exception:
            continue
        if name and name not in names:
            names.append(name)
    return tuple(names)


def detect_map_name(text: str, known=None) -> str:
    """Pick the map name out of OCR text (loading / battlefield-select screen)."""
    for name in (known or known_map_names()):
        if name in (text or ""):
            return name
    return ""


def resolve_route(mode: str, map_name: str, style: str = "",
                  root: Optional[Path] = None, difficulty: str = "", owner_pref: str = "",
                  segment: str = "first") -> Optional[Path]:
    """Choose the route file for a recognised map, difficulty, and segment ('first' | 'second').

    Priority: user's own recording for this map+style > user's own for this
    map (any style) > bundled default for this map+style > bundled default
    for this map. Templates never resolve (they must be recorded over).
    """
    map_name = (map_name or "").strip()
    difficulty = (difficulty or "").strip()
    want_seg = str(segment or "first").strip().lower()
    if not map_name or not difficulty:
        return None
    candidates = []
    for path in list_routes(mode, root):
        try:
            r = Route.load(path)
        except Exception:
            continue
        if r.is_template or r.capture_error or r.validation_state == "draft" or r.legacy_menu_preamble() or (map_name and r.map_name != map_name):
            continue
        r_seg = str(r.segment or "").strip().lower() or "first"
        if r_seg != want_seg:
            continue
        if r_seg == "full" and (r.validation_state != "verified" or r.end_marker != "complete"):
            continue
        if difficulty and r.difficulty != difficulty:
            continue
        score = 0
        if r.validation_state == "verified" and not owner_pref:score += 24
        if owner_pref and r.owner == owner_pref:
            score += 16
        if r.owner == "custom":
            score += 8
        if difficulty and r.difficulty == difficulty:
            score += 4
        if style and r.style == style:
            score += 2
        if map_name and r.map_name == map_name:
            score += 1
        candidates.append((score, r.recorded_at, path))
    if not candidates:
        return None
    return max(candidates, key=lambda c: (c[0], c[1]))[2]


def eligible_match_route(route, difficulty, map_name, segment):
    return bool(difficulty and map_name and not route.is_template and not route.capture_error
        and route.validation_state=="verified" and not route.legacy_menu_preamble()
        and bool(route.comparison.get("endpoint_ok"))
        and route.difficulty==difficulty and route.map_name==map_name and route.segment==segment
        and segment in ("first","second") and route.end_marker=="shop")

def select_match_route(difficulty, map_name, segment, choice=AUTHOR_DEFAULT_CHOICE, root=None, context_text=None):
    """Automatic means author default only; personal recordings require explicit choice."""
    if choice=="不使用":return None
    automatic=choice in DEFAULT_CHOICES
    found=[]
    for path in list_routes("3v3",root):
        try:r=Route.load(path)
        except Exception:continue
        if not eligible_match_route(r,difficulty,map_name,segment):continue
        if automatic and r.owner!="default":continue
        if not automatic and choice not in (r.name,path.name):continue
        exact=context_text is None or all(not e or e in context_text for e in (r.battle_effect,r.season_effect))
        if not automatic and r.owner!="default" and not exact:continue
        found.append((exact,r))
    if not found:return None
    exact,route=max(found,key=lambda x:(x[0],x[1].recorded_at))
    if automatic and not exact:
        logger.info("[作者默认跑法] 本局效果与录制效果不同，按作者设置仍使用相同地图/难度/段落的默认路线。")
    return route


# ---------- Clean External Route Provider Hook (用户跑法接入标准接口) ----------
# Canonical 1280x720 3V3 action aliases so users can write/import human-readable delay-tap scripts!
ACTION_ALIASES_3V3: dict[str, tuple[int, int]] = {
    "跳": (1090, 622), "跳跃": (1090, 622), "jump": (1090, 622), "w": (1090, 622),
    "滑": (190, 622), "下滑": (190, 622), "下翻": (190, 622), "翻": (190, 622), "flip": (190, 622), "slide": (190, 622), "s": (190, 622),
    "主武器": (380, 622), "武器": (380, 622), "weapon": (380, 622),
    "赛季武器": (522, 619), "赛季": (522, 619), "副武器": (522, 619),
    "卡牌": (636, 622), "卡": (636, 622), "card": (636, 622),
    "通灵": (900, 626), "召唤兽": (900, 626), "beast": (900, 626),
    "大招": (63, 218), "忍术": (63, 218), "ult": (63, 218),
}

# Optional Python callback: provider(difficulty, map_name, segment) -> Optional[Route | Path]
_CUSTOM_3V3_ROUTE_PROVIDER: Optional[Callable[[str, str, str], Optional[object]]] = None


def register_3v3_route_provider(
    provider: Optional[Callable[[str, str, str], Optional[object]]]
) -> None:
    """Register a custom route provider hook ``(difficulty, map_name, segment) -> Route | Path | None``.

    When set, 3V3 automatic matching calls this hook at the start of Segment 1 ('first') and
    Segment 2 ('second') before falling back to ``routes/`` directory auto-resolution.
    Pass ``None`` to unregister.
    """
    global _CUSTOM_3V3_ROUTE_PROVIDER
    _CUSTOM_3V3_ROUTE_PROVIDER = provider


def get_3v3_route_provider() -> Optional[Callable[[str, str, str], Optional[object]]]:
    return _CUSTOM_3V3_ROUTE_PROVIDER


def parse_delay_route_text(text: str) -> List[RouteAction]:
    """Parse delay-tap (延迟点击) OR absolute-timestamp route text into sorted ``RouteAction`` list.

    Supported line formats (comments starting with ``#`` or ``//`` are ignored):
      1. Relative delay + action alias:
         ``delay 500 跳`` / ``延迟 320 下滑`` / ``+0.5s 跳`` / ``sleep(400)`` + ``tap(1090, 622)``
      2. Relative delay + coordinates:
         ``delay 500 1090 622`` / ``延迟500ms 190,622``
      3. Absolute timestamp + action alias:
         ``1.25 跳`` / ``2.40s 下滑``
      4. Absolute timestamp + coordinates (or swipe):
         ``1.25 1090 622`` / ``1.25,1090,622`` / ``2.0 190 622 190 500``
    """
    actions: List[RouteAction] = []
    cur_t = 0.0
    for raw_line in (text or "").splitlines():
        line = re.sub(r"(#|//).*$", "", raw_line).strip()
        if not line:
            continue
        low = line.lower()

        # Standalone sleep/delay line: e.g. "sleep(500)" / "delay 500" / "延迟 500ms" / "等待 0.5s"
        m_only_sleep = re.fullmatch(
            r"(?:sleep|delay|wait|延迟|延时|等待)\s*[\(\s:：]?\s*(\d+(?:\.\d+)?)\s*(ms|毫秒|s|秒)?\s*\)?;?",
            low,
        )
        if m_only_sleep:
            val = float(m_only_sleep.group(1))
            unit = m_only_sleep.group(2) or ("ms" if val >= 20 else "s")
            cur_t += (val / 1000.0) if unit in ("ms", "毫秒") else val
            continue

        # Combined relative delay + action on one line: e.g. "延迟 500 跳", "+320ms 下滑", "delay 400 tap 1090 622"
        m_rel = re.match(
            r"^(?:delay|wait|sleep|延迟|延时|等待|\+)\s*[\(\s:：]?\s*(\d+(?:\.\d+)?)\s*(ms|毫秒|s|秒)?[\)\s,;：]+(.+)$",
            line,
            flags=re.IGNORECASE,
        )
        if m_rel:
            val = float(m_rel.group(1))
            unit = (m_rel.group(2) or "").lower()
            if not unit:
                unit = "ms" if val >= 20 else "s"
            cur_t += (val / 1000.0) if unit in ("ms", "毫秒") else val
            rest = m_rel.group(3).strip()
            # Check alias first (require word boundaries for short ASCII aliases like 's'/'w' so 'press'/'tap' never false-match!)
            matched_alias = None
            rest_l = rest.lower()
            for alias, xy in sorted(ACTION_ALIASES_3V3.items(), key=lambda kv: -len(kv[0])):
                if alias.isascii() and len(alias) <= 2:
                    if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", rest_l):
                        matched_alias = xy
                        break
                elif alias in rest_l:
                    matched_alias = xy
                    break
            nums = re.findall(r"-?\d+(?:\.\d+)?", rest)
            if len(nums) >= 4:
                actions.append(RouteAction(t=round(cur_t, 4), kind="swipe", x=int(float(nums[0])), y=int(float(nums[1])),
                                           x2=int(float(nums[2])), y2=int(float(nums[3]))))
            elif len(nums) >= 2:
                actions.append(RouteAction(t=round(cur_t, 4), kind="tap", x=int(float(nums[0])), y=int(float(nums[1]))))
            elif matched_alias is not None:
                actions.append(RouteAction(t=round(cur_t, 4), kind="tap", x=matched_alias[0], y=matched_alias[1]))
            continue

        # Standalone tap/click line using accumulated cur_t: e.g. "tap(1090, 622)" / "click 190 622" / "点 跳"
        m_tap_only = re.match(r"^(?:tap|click|press|点|点击)\s*[\(\s:：]?\s*(.+?)\)?\s*;?$", line, flags=re.IGNORECASE)
        if m_tap_only:
            rest = m_tap_only.group(1).strip()
            nums = re.findall(r"-?\d+(?:\.\d+)?", rest)
            if len(nums) >= 4:
                actions.append(RouteAction(t=round(cur_t, 4), kind="swipe", x=int(float(nums[0])), y=int(float(nums[1])),
                                           x2=int(float(nums[2])), y2=int(float(nums[3]))))
                continue
            if len(nums) >= 2:
                actions.append(RouteAction(t=round(cur_t, 4), kind="tap", x=int(float(nums[0])), y=int(float(nums[1]))))
                continue
            rest_l = rest.lower()
            for alias, xy in sorted(ACTION_ALIASES_3V3.items(), key=lambda kv: -len(kv[0])):
                if alias.isascii() and len(alias) <= 2:
                    if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", rest_l):
                        actions.append(RouteAction(t=round(cur_t, 4), kind="tap", x=xy[0], y=xy[1]))
                        break
                elif alias in rest_l:
                    actions.append(RouteAction(t=round(cur_t, 4), kind="tap", x=xy[0], y=xy[1]))
                    break
            continue

        # Absolute timestamp + alias: e.g. "1.25 跳" or "1250ms 下滑"
        m_abs_alias = re.match(r"^(\d+(?:\.\d+)?)\s*(ms|毫秒|s|秒)?[\s,;]+([^\d\s].*)$", line, flags=re.IGNORECASE)
        if m_abs_alias:
            val = float(m_abs_alias.group(1))
            unit = (m_abs_alias.group(2) or "s").lower()
            t_sec = (val / 1000.0) if unit in ("ms", "毫秒") else val
            rest = m_abs_alias.group(3).strip().lower()
            for alias, xy in sorted(ACTION_ALIASES_3V3.items(), key=lambda kv: -len(kv[0])):
                if alias.isascii() and len(alias) <= 2:
                    if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", rest):
                        cur_t = t_sec
                        actions.append(RouteAction(t=round(t_sec, 4), kind="tap", x=xy[0], y=xy[1]))
                        break
                elif alias in rest:
                    cur_t = t_sec
                    actions.append(RouteAction(t=round(t_sec, 4), kind="tap", x=xy[0], y=xy[1]))
                    break
            continue

        # Classic absolute timestamp + coords: "t x y" or "t,x,y" or "t x y x2 y2"
        nums = re.findall(r"-?\d+(?:\.\d+)?", line)
        if len(nums) < 3:
            continue
        t, x, y = float(nums[0]), int(float(nums[1])), int(float(nums[2]))
        cur_t = t
        if len(nums) >= 5:
            actions.append(RouteAction(t=round(t, 4), kind="swipe", x=x, y=y,
                                       x2=int(float(nums[3])), y2=int(float(nums[4]))))
        else:
            actions.append(RouteAction(t=round(t, 4), kind="tap", x=x, y=y))
    return actions


def _parse_ldplayer_record_json(data: dict) -> List[RouteAction]:
    """Convert LDPlayer operation recorder (.record JSON) into canonical 1280x720 RouteActions."""
    ops = data.get("operations")
    if not isinstance(ops, list) or not ops:
        return []
    rec_info = data.get("recordInfo") or {}
    res_w = int(rec_info.get("resolutionWidth") or BASE_W)
    res_h = int(rec_info.get("resolutionHeight") or BASE_H)
    sx = BASE_W / max(1, res_w)
    sy = BASE_H / max(1, res_h)
    actions: List[RouteAction] = []
    t_first: Optional[float] = None
    for op in ops:
        if not isinstance(op, dict):
            continue
        op_id = str(op.get("operationId") or "")
        if "MouseDown" not in op_id and "TouchDown" not in op_id and "Click" not in op_id and op_id != "PutMultiTouch":
            continue
        pts = op.get("points") or []
        if not pts or not isinstance(pts[0], dict):
            continue
        if op_id == "PutMultiTouch" and int(pts[0].get("state", 1)) != 1:
            continue
        timing_ms = float(op.get("timing", 0))
        if t_first is None:
            t_first = timing_ms
        t_sec = max(0.0, (timing_ms - t_first) / 1000.0)
        x = int(round(float(pts[0].get("x", 0)) * sx))
        y = int(round(float(pts[0].get("y", 0)) * sy))
        actions.append(RouteAction(t=round(t_sec, 4), kind="tap", x=x, y=y))
    return actions


def import_route_file(src: Path, name: str, difficulty: str, map_name: str,
                      style: str, root: Optional[Path] = None, segment: str = "first", validation_state: str = "legacy") -> Route:
    """Analyse an uploaded route/macro file and convert it to our format.

    Accepted inputs:
    - Our own route JSON (re-tagged with the chosen name/difficulty/map/style/segment)
    - LDPlayer ``.record`` macro JSON (``operations`` with ``timing`` & ``points``)
    - Delay-tap (延迟点击) text scripts: ``delay 500 跳``, ``延迟320 下滑``, ``sleep(400); tap(1090,622)``
    - Plain absolute timeline text: ``t x y`` or ``t,x,y`` (optional 4th/5th = swipe end)
    The converted route is saved into routes/ under the user's chosen name.
    """
    text = src.read_text(encoding="utf-8", errors="ignore").strip()
    actions: List[RouteAction] = []
    touch_frames: List[RouteTouchFrame] = []
    if text.startswith("{"):
        data = json.loads(text)
        if data.get("operations"):
            actions = _parse_ldplayer_record_json(data)
        else:
            for a in data.get("actions", []):
                actions.append(RouteAction(**{k: a[k] for k in
                               ("t", "kind", "x", "y", "x2", "y2", "dur_ms") if k in a}))
            touch_frames = [
                RouteTouchFrame(
                    t=frame["t"],
                    events=[tuple(int(value) for value in event) for event in frame.get("events", [])],
                )
                for frame in data.get("touch_frames", [])
            ]
    else:
        actions = parse_delay_route_text(text)
    if not actions and not touch_frames:
        raise ValueError("文件里没有解析到任何动作（支持 JSON 跑法、雷电 .record、'延迟500 跳' 或 '秒 x y' 文本）")
    actions.sort(key=lambda a: a.t)
    touch_frames.sort(key=lambda frame: frame.t)
    route = Route(name=name, mode="3v3", style=style, map_name=map_name,
                  difficulty=difficulty, segment=segment, owner="custom", is_template=False,
                  actions=actions, touch_frames=touch_frames, validation_state=validation_state)
    out, saved_name = route_output_path(name, "3v3", root, difficulty, map_name)
    route.name = saved_name
    route.save(out)
    logger.info("[跑法] 已导入转换 %s -> %s（%d 个操作）", src.name, out.name, route.action_count)
    return route
