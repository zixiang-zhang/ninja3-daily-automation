"""Portable Android emulator & ADB controller with auto-discovery (LDPlayer/MuMu/Nox/BlueStacks/USB),
auto game-channel detection (官服/小米/B站/TapTap/华为等), and resolution-independent scaling."""

from __future__ import annotations

import atexit
import logging
import queue
import random
import re
import shutil
import subprocess
import tempfile
import threading
import time
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from nmd3.core.touch_input import (
    TouchDevice,
    is_keyboard_event,
    parse_touch_devices,
    scale_touch_event,
)
from nmd3.core.host_input import (
    HOST_KEY_EVENT,
    is_host_keyboard_event,
    send_host_key_events,
)

logger = logging.getLogger("nmd3.adb")

CREATE_NO_WINDOW = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0


@dataclass
class EmulatorInstance:
    index: int
    name: str
    port: int
    width: int
    height: int
    dpi: int
    running: bool


def _discover_ldplayer_dir(configured_dir: str = "") -> Optional[Path]:
    """Auto-discover LDPlayer installation directory on any Windows machine."""
    if configured_dir:
        p = Path(configured_dir)
        if (p / "adb.exe").exists():
            return p

    # 1. Check running LDPlayer process path via PowerShell/CIM (works regardless of install drive/folder!)
    try:
        out = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false); Get-Process -Name dnplayer,dnmultiplayer -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Path",
            ],
            stderr=subprocess.DEVNULL,
            timeout=5.0,
            creationflags=CREATE_NO_WINDOW,
        ).decode("utf-8", errors="replace")
        for line in out.splitlines():
            line = line.strip()
            if line:
                parent = Path(line).parent
                if (parent / "adb.exe").exists():
                    return parent
    except Exception:
        pass

    # 2. Check Windows Registry for LDPlayer 9 / 4 / 3
    try:
        import winreg

        reg_paths = [
            (winreg.HKEY_CURRENT_USER, r"Software\leidian\LDPlayer9"),
            (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\leidian\LDPlayer9"),
            (winreg.HKEY_CURRENT_USER, r"Software\leidian\LDPlayer"),
            (winreg.HKEY_CURRENT_USER, r"Software\ChangZhi2\dnplayer"),
        ]
        for root, subkey in reg_paths:
            try:
                with winreg.OpenKey(root, subkey) as k:
                    val, _ = winreg.QueryValueEx(k, "InstallDir")
                    p = Path(str(val))
                    if (p / "adb.exe").exists():
                        return p
            except OSError:
                continue
    except Exception:
        pass

    # 3. Scan common install paths across ALL existing Windows drive letters (C:..Z:)
    common_rel = [
        r"leidian\LDPlayer9",
        r"LDPlayer\LDPlayer9",
        r"Program Files\LDPlayer\LDPlayer9",
        r"leidian\LDPlayer4.0",
        r"LDPlayer\LDPlayer4.0",
    ]
    existing_drives = [f"{chr(c)}:" for c in range(ord("C"), ord("Z") + 1) if Path(f"{chr(c)}:\\").exists()]
    for drive in existing_drives:
        for rel in common_rel:
            p = Path(f"{drive}\\{rel}")
            if (p / "adb.exe").exists():
                return p
    return None


def _discover_adb_binary(ld_dir: Optional[Path]) -> str:
    """Find best available adb.exe on ANY Windows PC: LDPlayer -> running MuMu/Nox/MEmu/BlueStacks -> local/drive scan -> PATH."""
    if ld_dir and (ld_dir / "adb.exe").exists():
        return str(ld_dir / "adb.exe")

    # 1. Check project-local bundled adb (if user placed platform-tools next to script)
    proj_root = Path(__file__).resolve().parents[2]
    for local_rel in ("adb/adb.exe", "tools/adb.exe", "platform-tools/adb.exe"):
        lp = proj_root / local_rel
        if lp.exists():
            return str(lp)

    # 2. Check running non-LDPlayer emulator processes (MuMu 12 / Nox / MEmu / BlueStacks) regardless of install folder!
    try:
        out = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false); Get-Process -Name MuMuPlayer,MuMuNxMain,Nox,MEmu,HD-Player -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Path",
            ],
            stderr=subprocess.DEVNULL,
            timeout=5.0,
            creationflags=CREATE_NO_WINDOW,
        ).decode("utf-8", errors="replace")
        for line in out.splitlines():
            line = line.strip()
            if not line:
                continue
            parent = Path(line).parent
            for cand in (
                parent / "adb.exe",
                parent / "nox_adb.exe",
                parent / "HD-Adb.exe",
                parent.parent / "shell" / "adb.exe",
                parent.parent / "bin" / "nox_adb.exe",
            ):
                if cand.exists():
                    return str(cand)
    except Exception:
        pass

    # 3. Check common install paths across ALL existing drives (C:..Z:)
    other_candidates = [
        r"Program Files\Netease\MuMuPlayer-12.0\shell\adb.exe",
        r"Program Files\Netease\MuMu Player 12\shell\adb.exe",
        r"Program Files\Nox\bin\nox_adb.exe",
        r"Program Files\Microvirt\MEmu\adb.exe",
        r"Program Files\BlueStacks_nxt\HD-Adb.exe",
    ]
    existing_drives = [f"{chr(c)}:" for c in range(ord("C"), ord("Z") + 1) if Path(f"{chr(c)}:\\").exists()]
    for drive in existing_drives:
        for rel in other_candidates:
            p = Path(f"{drive}\\{rel}")
            if p.exists():
                return str(p)

    sys_adb = shutil.which("adb")
    if sys_adb:
        return sys_adb
    raise RuntimeError("未在系统中找到 adb.exe（未检测到雷电/MuMu/夜神/蓝叠模拟器或全局 ADB），请在「设置 → 模拟器目录」中手动指定。")


class AdbClient:
    """Controls LDPlayer 9 or any ADB-enabled Android emulator in the background without stealing focus."""

    CANONICAL_W = 1280
    CANONICAL_H = 720

    def __init__(self, emu_cfg: dict, safety_cfg: dict | None = None):
        cfg_dir = str(emu_cfg.get("ldplayer_dir", "")).strip()
        self.ld_dir: Optional[Path] = _discover_ldplayer_dir(cfg_dir)
        self.adb_path: str = _discover_adb_binary(self.ld_dir)
        self.ldconsole_path: Optional[str] = (
            str(self.ld_dir / "ldconsole.exe") if (self.ld_dir and (self.ld_dir / "ldconsole.exe").exists()) else None
        )
        self.instance_index: int = int(emu_cfg.get("instance_index", -1))
        self.serial: str = str(emu_cfg.get("serial", "")).strip()
        self.auto_launch_emulator: bool = bool(emu_cfg.get("auto_launch_emulator", False))
        self.game_package: str = str(emu_cfg.get("game_package", "")).strip()
        self.game_activity: str = str(emu_cfg.get("game_activity", "")).strip()
        self.action_delay_ms: int = int((safety_cfg or {}).get("action_delay_ms", 120))

        self.actual_w: int = self.CANONICAL_W
        self.actual_h: int = self.CANONICAL_H
        self._connected: bool = False
        self._aspect_warned: bool = False
        self._raw_cap_supported: bool = True

        # Persistent `adb -s <serial> shell` pipe (eliminates ~70ms Windows CreateProcess per tap/swipe/keyevent)
        self._shell_proc: Optional[subprocess.Popen] = None
        self._shell_queue: Optional[queue.Queue] = None
        self._shell_reader: Optional[threading.Thread] = None
        self._shell_lock = threading.Lock()
        self._shell_seq: int = 0
        self._touch_device: Optional[TouchDevice] = None
        self._route_touch_stream = None
        self._route_written_slots=set()
        self._active_touch_slots: set[int] = set()
        self._active_route_keys: set[int] = set()
        self._active_host_keys: set[int] = set()
        self._current_touch_slot = 0
        self._legacy_touch_active = False
        self._shell_serial: str = ""
        # True when the last fast-shell command was sent but its completion
        # was never confirmed (timeout/EOF): it may already have executed,
        # so callers must NOT blindly resend taps/swipes/keys.
        self._last_shell_unknown: bool = False
        _self_ref = weakref.ref(self)

        def _cleanup_shell_on_exit() -> None:
            inst = _self_ref()
            if inst is not None:
                inst.close_shell()

        self._atexit_cb = _cleanup_shell_on_exit
        atexit.register(self._atexit_cb)

    def list_instances(self) -> List[EmulatorInstance]:
        if not self.ldconsole_path or not Path(self.ldconsole_path).exists():
            return []
        try:
            out = subprocess.check_output(
                [self.ldconsole_path, "list2"],
                stderr=subprocess.STDOUT,
                timeout=10.0,
                creationflags=CREATE_NO_WINDOW,
            )
        except Exception:
            return []
        text = out.decode("gbk", errors="replace")
        instances: List[EmulatorInstance] = []
        for line in text.splitlines():
            parts = line.strip().split(",")
            if len(parts) >= 10:
                try:
                    idx = int(parts[0])
                    instances.append(
                        EmulatorInstance(
                            index=idx,
                            name=parts[1],
                            port=5555 + idx * 2,
                            width=int(parts[7]),
                            height=int(parts[8]),
                            dpi=int(parts[9]),
                            running=(parts[4] == "1"),
                        )
                    )
                except ValueError:
                    continue
        return instances

    def _run_adb(self, args: list[str], check: bool = True, timeout: float = 20.0) -> subprocess.CompletedProcess:
        return subprocess.run(
            [self.adb_path] + args,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=check,
            timeout=timeout,
            creationflags=CREATE_NO_WINDOW,
        )

    @staticmethod
    def _shell_reader_loop(stream, out_q: "queue.Queue[Optional[bytes]]") -> None:
        try:
            while True:
                line = stream.readline()
                if not line:
                    break
                out_q.put(line)
        except Exception:
            pass
        finally:
            out_q.put(None)

    def _close_shell_unlocked(self) -> None:
        proc = self._shell_proc
        self._shell_proc = None
        self._shell_queue = None
        self._shell_reader = None
        self._shell_serial = ""
        if proc is not None:
            try:
                if proc.stdin:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=1.5)
            except Exception:
                pass

    def close_shell(self) -> None:
        """Close the persistent ADB shell and route input pipes cleanly."""
        stream=getattr(self,"_route_touch_stream",None)
        if stream:
            try:self.release_route_touches()
            except Exception as exc:logger.warning("后台触控清理失败：%s",exc)
            finally:
                stream.close();self._route_touch_stream=None
        capture=getattr(self,"_route_host_capture",None)
        if capture is not None:
            try:capture.close()
            except Exception as exc:logger.warning("后台截图资源清理失败：%s",exc)
            finally:self._route_host_capture=None
        with self._shell_lock:
            self._close_shell_unlocked()

    def _ensure_shell_unlocked(self, serial: str) -> bool:
        if (
            self._shell_proc is not None
            and self._shell_proc.poll() is None
            and self._shell_serial == serial
            and self._shell_queue is not None
        ):
            return True
        self._close_shell_unlocked()
        try:
            proc = subprocess.Popen(
                [self.adb_path, "-s", serial, "shell"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=0,
                creationflags=CREATE_NO_WINDOW,
            )
            q: queue.Queue[Optional[bytes]] = queue.Queue()
            reader = threading.Thread(
                target=self._shell_reader_loop,
                args=(proc.stdout, q),
                daemon=True,
                name="nmd3-adb-shell-reader",
            )
            reader.start()
            assert proc.stdin is not None
            # Split marker literal so even an echoing PTY cannot false-match the command line
            proc.stdin.write(b'echo "__NMD3_""SH_READY__"\n')
            proc.stdin.flush()
            deadline = time.monotonic() + 2.5
            ready = False
            while time.monotonic() < deadline:
                rem = max(0.05, deadline - time.monotonic())
                try:
                    raw_line = q.get(timeout=rem)
                except queue.Empty:
                    break
                if raw_line is None:
                    break
                if b"__NMD3_SH_READY__" in raw_line:
                    ready = True
                    break
            if not ready:
                try:
                    proc.kill()
                except Exception:
                    pass
                return False
            self._shell_proc = proc
            self._shell_queue = q
            self._shell_reader = reader
            self._shell_serial = serial
            return True
        except Exception as e:
            logger.debug("persistent adb shell init failed: %s", e)
            self._close_shell_unlocked()
            return False

    def _exec_shell_fast(self, cmd: str, timeout: float = 6.0) -> Optional[str]:
        """Run a shell command over the persistent ADB shell pipe; returns None on error so caller falls back cleanly."""
        serial = self.ensure_connected()
        with self._shell_lock:
            self._last_shell_unknown = False
            if not self._ensure_shell_unlocked(serial):
                self._connected = False
                return None
            assert self._shell_proc is not None and self._shell_proc.stdin is not None and self._shell_queue is not None
            q = self._shell_queue
            # Drain any stray output left over from prior commands
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break

            self._shell_seq += 1
            seq = self._shell_seq
            marker = f"__NMD3_DONE_{seq}__"
            payload = f'{cmd}; echo "__NMD3_""DONE_{seq}__"\n'.encode("utf-8")
            try:
                self._shell_proc.stdin.write(payload)
                self._shell_proc.stdin.flush()
            except Exception:
                self._close_shell_unlocked()
                self._connected = False
                return None
            # From here the command is on the wire: any failure to see the
            # done-marker means "unknown", not "not executed".
            self._last_shell_unknown = True
            lines: List[str] = []
            deadline = time.monotonic() + timeout
            while True:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    logger.debug("persistent adb shell timeout on: %s", cmd)
                    self._close_shell_unlocked()
                    self._connected = False
                    return None
                try:
                    raw_line = q.get(timeout=rem)
                except queue.Empty:
                    logger.debug("persistent adb shell queue timeout on: %s", cmd)
                    self._close_shell_unlocked()
                    self._connected = False
                    return None
                if raw_line is None:
                    self._close_shell_unlocked()
                    self._connected = False
                    return None
                text_line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if marker in text_line:
                    prefix = text_line.split(marker, 1)[0]
                    if prefix:
                        lines.append(prefix)
                    self._last_shell_unknown = False
                    return "\n".join(lines)
                lines.append(text_line)

    def _action_fallback_ok(self, what: str) -> bool:
        if self._last_shell_unknown:
            logger.warning("[ADB] %s 已发出但未确认完成，拒绝重发以免重复点击；后续截图会核验画面状态。", what)
            return False
        return True

    def _device_has_game(self, serial: str) -> bool:
        """True only if the game package is confirmed installed on `serial`.

        Auto-discovery must never blindly grab the first ADB device (could be
        a USB phone or another account's emulator): unconfirmed == not usable.
        """
        filt = self.game_package or "ninjamustdie3"
        try:
            res = self._run_adb(
                ["-s", serial, "shell", f"pm list packages {filt}"], check=False, timeout=8.0
            )
        except Exception:
            return False
        lines = [l.strip() for l in res.stdout.decode("utf-8", errors="replace").splitlines()]
        if self.game_package:
            return f"package:{self.game_package}" in lines
        return any("ninjamustdie3" in l for l in lines)

    def _detect_any_adb_device(self) -> Optional[str]:
        """Fallback for non-LDPlayer emulators (MuMu/BlueStacks/Nox) or already-connected ADB devices.

        Every candidate must have the game installed before it is selected;
        if none can be confirmed, return None rather than connecting to the
        first device found.
        """
        candidates: List[str] = []
        res = self._run_adb(["devices"], check=False)
        for line in res.stdout.decode("utf-8", errors="replace").splitlines()[1:]:
            parts = line.strip().split()
            if len(parts) >= 2 and parts[1] == "device" and parts[0] not in candidates:
                candidates.append(parts[0])
        for serial in candidates:
            if self._device_has_game(serial):
                return serial
            logger.warning("[ADB] 自动发现设备 %s 未确认装有忍者必须死3，跳过。", serial)

        # Probe common emulator ADB ports (LDPlayer 5555/5557, MuMu 16384/7555, Nox 62001, MEmu 21503)
        for port in (5555, 5557, 5559, 16384, 7555, 62001, 21503):
            target = f"127.0.0.1:{port}"
            if target in candidates:
                continue
            try:
                r = self._run_adb(["connect", target], check=False, timeout=3.0)
            except Exception:
                continue
            out = r.stdout.decode("utf-8", errors="replace")
            if "connected to" in out or "already connected" in out:
                if self._device_has_game(target):
                    return target
                logger.warning("[ADB] 探测到设备 %s 未确认装有忍者必须死3，断开并跳过。", target)
                try:
                    self._run_adb(["disconnect", target], check=False, timeout=3.0)
                except Exception:
                    pass
        return None

    def _calibrate_resolution(self) -> None:
        """Calibrate actual_w/h from `wm size` right after connect, so taps
        before the first screencap already scale correctly on generic
        devices (LDPlayer instances seed this from list2). Per-frame
        _normalize_frame() remains authoritative afterwards. Non-fatal."""
        try:
            res = self._run_adb(["-s", self.serial, "shell", "wm size"], check=False, timeout=8.0)
        except Exception:
            return
        out = res.stdout.decode("utf-8", errors="replace")
        m = re.search(r"Override size:\s*(\d+)x(\d+)", out) or re.search(
            r"Physical size:\s*(\d+)x(\d+)", out
        )
        if not m:
            return
        w, h = int(m.group(1)), int(m.group(2))
        if w <= 0 or h <= 0:
            return
        if h > w:
            w, h = h, w  # game runs landscape; wm size reports natural portrait on phones
        if (w, h) != (self.actual_w, self.actual_h):
            logger.info("[ADB] 分辨率校准: %dx%d -> %dx%d (wm size)", self.actual_w, self.actual_h, w, h)
            self.actual_w, self.actual_h = w, h

    def _auto_detect_game_package(self) -> None:
        """Auto-detect installed Ninja Must Die 3 package across all channels (官服/小米/B站/TapTap/华为等)."""
        if self.game_package:
            return
        res = self._run_adb(["-s", self.serial, "shell", "pm list packages ninjamustdie3"], check=False)
        pkgs = [
            line.replace("package:", "").strip()
            for line in res.stdout.decode("utf-8", errors="replace").splitlines()
            if "ninjamustdie3" in line
        ]
        if pkgs:
            # Prefer currently running foreground package if multiple channels installed
            focus = self.get_foreground_focus()
            chosen = pkgs[0]
            for pkg in pkgs:
                if pkg in focus:
                    chosen = pkg
                    break
            self.game_package = chosen
            # Resolve launcher activity cleanly
            if not self.game_activity:
                r2 = self._run_adb(
                    ["-s", self.serial, "shell", "cmd package resolve-activity --brief", chosen],
                    check=False,
                )
                lines = [l.strip() for l in r2.stdout.decode("utf-8", errors="replace").splitlines() if "/" in l]
                if lines:
                    self.game_activity = lines[-1].split("/", 1)[1]
            logger.info("自动识别游戏渠道包名: %s (%s)", self.game_package, self.game_activity or "默认启动入口")
        else:
            self.game_package = "com.pandadastudio.ninjamustdie3"
            logger.warning("未自动查到忍者必须死3安装包，使用默认包名: %s", self.game_package)

    def connect(self) -> str:
        """Resolve running emulator instance (LDPlayer or generic ADB) and connect."""
        if not self.serial:
            instances = self.list_instances()
            chosen: Optional[EmulatorInstance] = None
            if instances:
                if self.instance_index >= 0:
                    for inst in instances:
                        if inst.index == self.instance_index:
                            chosen = inst
                            break
                else:
                    running = [inst for inst in instances if inst.running]
                    if len(running) == 1:
                        chosen = running[0]
                    elif len(running) > 1:
                        # Multiple running instances: pick the one confirmed to
                        # have the game, never blindly the first (wrong account!).
                        for inst in running:
                            target = f"127.0.0.1:{inst.port}"
                            try:
                                self._run_adb(["connect", target], check=False, timeout=5.0)
                            except Exception:
                                continue
                            if self._device_has_game(target):
                                chosen = inst
                                break
                            logger.warning(
                                "[ADB] 雷电实例 #%d (%s) 未确认装有忍者必须死3，跳过。", inst.index, inst.name
                            )
                        if chosen is None:
                            raise RuntimeError(
                                f"检测到 {len(running)} 个正在运行的雷电实例，但均未确认装有忍者必须死3，"
                                "已拒绝盲连第一个。请在配置中指定 instance_index。"
                            )
                if chosen is None and self.instance_index >= 0:
                    raise RuntimeError(
                        f"配置指定的雷电模拟器实例 #{self.instance_index} 不存在（已拒绝回退到实例 #0 避免误操作其他账号）。"
                    )
                if chosen is None and self.auto_launch_emulator:
                    chosen = instances[0]

            if chosen is not None:
                if not chosen.running:
                    if not self.auto_launch_emulator:
                        raise RuntimeError(f"雷电模拟器实例 #{chosen.index} ({chosen.name}) 未运行，请先启动模拟器。")
                    logger.info("正在自动启动雷电模拟器 #%d (%s)...", chosen.index, chosen.name)
                    subprocess.Popen([self.ldconsole_path, "launch", "--index", str(chosen.index)])
                    for _ in range(45):
                        time.sleep(2.0)
                        for ref in self.list_instances():
                            if ref.index == chosen.index and ref.running:
                                chosen = ref
                                break
                        if chosen.running:
                            break
                    if not chosen.running:
                        raise RuntimeError("雷电模拟器启动超时。")
                    time.sleep(10.0)
                self.serial = f"127.0.0.1:{chosen.port}"
                self.actual_w = chosen.width
                self.actual_h = chosen.height
                logger.info(
                    "自动锁定雷电模拟器 #%d (%s) -> %s (%dx%d)",
                    chosen.index,
                    chosen.name,
                    self.serial,
                    chosen.width,
                    chosen.height,
                )
            elif self.instance_index >= 0:
                # User pinned an instance: never fall back to an arbitrary ADB
                # device (could be a USB phone / another account's emulator).
                raise RuntimeError(
                    f"指定的雷电模拟器实例 #{self.instance_index} 不存在或未被识别，"
                    "已拒绝自动改连其他设备。请检查 instance_index 或先启动该实例。"
                )
            else:
                # Generic emulator / USB ADB auto-discovery (auto mode only)
                found = self._detect_any_adb_device()
                if not found:
                    raise RuntimeError(
                        "未检测到装有忍者必须死3的模拟器或 ADB 设备，请先打开模拟器（并确认已开启 ADB 调试）；"
                        "如游戏包名特殊，请在配置中填写 game_package 或 serial。"
                    )
                self.serial = found
                logger.info("自动连接到通用 ADB 设备: %s", self.serial)

        self.close_shell()
        self._touch_device = None
        if ":" in self.serial:  # network serial; USB serials need no connect
            res = self._run_adb(["connect", self.serial], check=False, timeout=10.0)
            out = (res.stdout + res.stderr).decode("utf-8", errors="replace")
            logger.debug("adb connect %s -> %s", self.serial, out.strip())
            if "connected to" not in out and "already connected" not in out:
                self._connected = False
                raise RuntimeError(f"ADB 连接失败 ({self.serial}): {out.strip()[:200]}")
        state = self._run_adb(["-s", self.serial, "get-state"], check=False, timeout=10.0)
        state_out = state.stdout.decode("utf-8", errors="replace").strip()
        if state_out != "device":
            self._connected = False
            raise RuntimeError(f"ADB 设备未就绪 ({self.serial}): get-state={state_out!r}")
        self._connected = True
        self._calibrate_resolution()
        self._auto_detect_game_package()
        return self.serial

    def ensure_connected(self) -> str:
        if not self._connected or not self.serial:
            return self.connect()
        return self.serial

    def _scale_xy(self, x: int, y: int) -> Tuple[int, int]:
        """Map canonical 1280x720 coordinates proportionally to any actual emulator resolution."""
        sx = int(round(x * self.actual_w / self.CANONICAL_W))
        sy = int(round(y * self.actual_h / self.CANONICAL_H))
        sx = max(0, min(self.actual_w - 1, sx))
        sy = max(0, min(self.actual_h - 1, sy))
        return sx, sy

    def _get_touch_device(self) -> TouchDevice:
        if self._touch_device is not None:
            return self._touch_device
        serial = self.ensure_connected()
        result = self._run_adb(["-s", serial, "shell", "getevent", "-lp"], check=False, timeout=10.0)
        output = result.stdout.decode("utf-8", errors="replace")
        devices = parse_touch_devices(output)
        if result.returncode != 0 or not devices:
            details = result.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"未找到可注入的触摸设备: {details or 'getevent -lp 没有触摸坐标轴'}")
        self._touch_device = devices[0]
        return self._touch_device

    def route_key_curves(self):
        from nmd3.core.background_route import load_key_curves
        return load_key_curves(self.ld_dir,self.game_package,self.actual_w,self.actual_h)

    def prepare_background_route(self, route):
        """Compile route inputs to guest contacts before timing starts."""
        from nmd3.core.background_route import compile_background_route, BackgroundTouchStream
        compiled=compile_background_route(route,self.route_key_curves())
        if compiled.touch_frames:
            serial=self.ensure_connected();device=self._get_touch_device()
            if getattr(compiled,"_background_precise",False) and not device.multitouch:
                raise RuntimeError("目标模拟器不支持后台多点触控")
            stream=getattr(self,"_route_touch_stream",None)
            if stream is None or stream.process is None or stream.process.poll() is not None:
                if stream:stream.close()
                self._route_touch_stream=BackgroundTouchStream(self.adb_path,serial,device).open()
            compiled._background_precise=True
            self._route_written_slots=set()
        return compiled

    def prepare_host_pointer(self, focus=False) -> None:
        """Legacy entry point deliberately refuses foreground injection."""
        raise RuntimeError("已停用前台鼠标回放，请使用后台路线触控流")

    def inject_touch_frame(self, frame) -> None:
        """Inject one recorded multi-touch frame through the emulator input device."""
        self._inject_touch_events(frame.events)

    def _inject_touch_events(self, events) -> None:
        from nmd3.core.host_pointer import HOST_POINTER_EVENT
        host_events = [event for event in events if event[0] == HOST_KEY_EVENT]
        pointer = [event for event in events if event[0] == HOST_POINTER_EVENT]
        touch_events = [event for event in events if event[0] not in (HOST_KEY_EVENT,HOST_POINTER_EVENT)]
        if pointer or host_events:
            raise RuntimeError("主机鼠标/按键必须先转换为模拟器后台触控，拒绝抢占鼠标或键盘")
        if touch_events:
            self._inject_android_touch_events(touch_events)

    def _inject_android_touch_events(self, events, force_shell=False) -> None:
        device = self._get_touch_device()
        scaled = [scale_touch_event(tuple(event), device) for event in events]
        if not scaled:
            return
        stream=getattr(self,"_route_touch_stream",None)
        if stream and not force_shell:
            try:
                stream.send(scaled)
                self._track_touch_state(scaled,confirmed=True)
                return
            except Exception:
                self._track_touch_state(scaled,confirmed=False)
                raise
        commands = []
        for event_type, code, value in scaled:
            commands.append(f"sendevent {device.path} {event_type} {code} {value} || __nmd3_touch_failed=1")
        command = "__nmd3_touch_failed=0; " + "; ".join(commands) + "; echo __NMD3_TOUCH_RC:$__nmd3_touch_failed"
        result = self._exec_shell_fast(command, timeout=3.0)
        if result is None or "__NMD3_TOUCH_RC:0" not in result:
            self._track_touch_state(scaled, confirmed=False)
            raise RuntimeError(f"触控帧注入失败 ({device.path}): {result or 'ADB shell 未确认执行'}")
        self._track_touch_state(scaled, confirmed=True)

    def _inject_host_keyboard_events(self, events, require_focus: bool = True) -> None:
        if events:raise RuntimeError("已停用系统按键回放，必须先转换游戏触控映射")

    def _track_touch_state(self, events, confirmed: bool) -> None:
        for event_type, code, value in events:
            if event_type == 3 and code == 47:
                self._current_touch_slot = value
            elif event_type == 3 and code == 57:
                if value < 0:
                    if confirmed:
                        self._active_touch_slots.discard(self._current_touch_slot)
                else:
                    self._active_touch_slots.add(self._current_touch_slot)
                    if getattr(self,"_route_touch_stream",None):
                        self._route_written_slots.add(self._current_touch_slot)
            elif event_type == 1 and code == 330:
                if value != 0:
                    self._legacy_touch_active = True
                elif confirmed:
                    self._legacy_touch_active = False
            elif is_keyboard_event(event_type, code):
                if value == 0:
                    if confirmed:
                        self._active_route_keys.discard(code)
                else:
                    self._active_route_keys.add(code)

    def release_route_touches(self) -> None:
        """Release any touch contacts or keyboard keys left down during route replay."""
        # Do not send Windows mouse/key releases; guest contacts only.
        self._active_host_keys.clear()
        stream=getattr(self,"_route_touch_stream",None)
        if stream and (stream.process is None or stream.process.poll() is not None):
            self._active_touch_slots.update(getattr(self,"_route_written_slots",set()))
            stream.close();self._route_touch_stream=None
        if (
            not self._active_touch_slots
            and not self._active_route_keys
            and not self._active_host_keys
            and not self._legacy_touch_active
        ):
            return
        android_events = []
        for slot in sorted(self._active_touch_slots):
            android_events.extend(((3, 47, slot), (3, 57, -1)))
        for code in sorted(self._active_route_keys):
            android_events.append((1, code, 0))
        if self._legacy_touch_active:
            android_events.append((1, 330, 0))
        if android_events:
            android_events.append((0, 0, 0))
        host_events = [(HOST_KEY_EVENT, virtual_key, 0) for virtual_key in sorted(self._active_host_keys)]
        android_err: Optional[Exception] = None
        if android_events:
            try:
                self._inject_android_touch_events(android_events)
            except Exception as exc:
                stream=getattr(self,"_route_touch_stream",None)
                if stream:
                    try:
                        stream.close();self._route_touch_stream=None
                        self._inject_android_touch_events(android_events,force_shell=True)
                    except Exception as release_exc:android_err=release_exc
                else:android_err=exc
        if android_err is not None:
            raise android_err
        if hasattr(self,"_route_written_slots"):self._route_written_slots.clear()

    def _normalize_frame(self, img: np.ndarray, w: int, h: int) -> np.ndarray:
        self.actual_w, self.actual_h = w, h
        if not self._aspect_warned:
            ratio = w / max(1, h)
            if h > w:
                logger.warning("检测到模拟器处于竖屏 (%dx%d)，请确保游戏在横屏 16:9 下运行！", w, h)
                self._aspect_warned = True
            elif abs(ratio - (16.0 / 9.0)) > 0.08:
                logger.warning(
                    "检测到非 16:9 模拟器分辨率 (%dx%d, 比例=%.2f)，推荐设为 16:9（如 1280x720 / 1600x900 / 1920x1080）以获得最佳点击精度。",
                    w,
                    h,
                    ratio,
                )
                self._aspect_warned = True

        if (w, h) != (self.CANONICAL_W, self.CANONICAL_H):
            interp = cv2.INTER_AREA if w > self.CANONICAL_W else cv2.INTER_LINEAR
            img = cv2.resize(img, (self.CANONICAL_W, self.CANONICAL_H), interpolation=interp)
        return img

    def _screencap_raw(self, serial: str) -> np.ndarray:
        """RAW-framebuffer capture (~2.15x faster than PNG: ~285ms vs ~614ms on LDPlayer 9; works minimized!)."""
        res = self._run_adb(["-s", serial, "exec-out", "screencap"], check=True, timeout=8.0)
        raw = res.stdout
        if len(raw) < 16:
            raise ValueError("short raw framebuffer")
        w = int.from_bytes(raw[0:4], "little")
        h = int.from_bytes(raw[4:8], "little")
        if w <= 0 or h <= 0 or w > 8000 or h > 8000:
            raise ValueError("bad raw header")
        hdr = len(raw) - w * h * 4
        if hdr not in (12, 16):
            raise ValueError(f"unexpected raw header size {hdr}")
        rgba = np.frombuffer(raw, dtype=np.uint8, offset=hdr).reshape(h, w, 4)
        img = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
        return self._normalize_frame(img, w, h)

    def _screencap_png(self, serial: str) -> np.ndarray:
        """Fallback PNG capture (for emulators with non-standard raw framebuffer headers)."""
        raw = b""
        transport_error = None
        for attempt in range(2):
            try:
                serial = self.ensure_connected()
                res = self._run_adb(["-s", serial, "exec-out", "screencap", "-p"], check=True, timeout=15.0)
                raw = res.stdout
                transport_error = None
                if raw.startswith(b"\x89PNG"):
                    break
            except Exception as e:
                transport_error = e
                logger.warning("screencap PNG attempt %d failed: %s", attempt + 1, e)
                self._connected = False
                self.close_shell()
                if attempt == 0:
                    time.sleep(0.4)
        if transport_error is not None:
            raise RuntimeError(f"ADB 截屏失败（重连后仍无响应，保留现场）: {transport_error}") from transport_error

        if not raw.startswith(b"\x89PNG"):
            tmp = Path(tempfile.gettempdir()) / f"_nmd3_cap_{random.randint(1000, 9999)}.png"
            self._run_adb(["-s", serial, "shell", "screencap", "-p", "/sdcard/_nmd3_cap.png"])
            self._run_adb(["-s", serial, "pull", "/sdcard/_nmd3_cap.png", str(tmp)])
            raw = tmp.read_bytes()
            try:
                tmp.unlink()
            except OSError:
                pass

        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError("截屏解码失败，请检查模拟器是否正常运行。")
        h, w = img.shape[:2]
        return self._normalize_frame(img, w, h)

    def screencap(self) -> np.ndarray:
        """Capture current screen as BGR numpy array normalized to 1280x720 (RAW-first ~285ms, auto-fallback to PNG)."""
        serial = self.ensure_connected()
        if self._raw_cap_supported:
            try:
                img = self._screencap_raw(serial)
                self._raw_bad_header_streak = 0
                return img
            except ValueError as e:
                # Only permanently disable RAW mode after 2 consecutive non-empty bad headers
                # (a single short/empty blip during ADB restart is transient, not incompatible hardware!)
                if "short raw" not in str(e):
                    self._raw_bad_header_streak = getattr(self, "_raw_bad_header_streak", 0) + 1
                    if self._raw_bad_header_streak >= 2:
                        logger.debug("RAW screencap header incompatible (%s), switching permanently to PNG.", e)
                        self._raw_cap_supported = False
            except Exception as e:
                logger.debug("RAW screencap transient error (%s), retrying once before PNG fallback...", e)
                try:
                    self._connected = False
                    serial = self.connect()
                    img = self._screencap_raw(serial)
                    self._raw_bad_header_streak = 0
                    return img
                except ValueError as e2:
                    if "short raw" not in str(e2):
                        self._raw_bad_header_streak = getattr(self, "_raw_bad_header_streak", 0) + 1
                        if self._raw_bad_header_streak >= 2:
                            self._raw_cap_supported = False
                except Exception:
                    pass
        return self._screencap_png(serial)

    def screencap_fast(self) -> np.ndarray:
        """Fast RAW-framebuffer capture normalized to 1280x720 (alias to RAW-first screencap)."""
        return self.screencap()

    def screencap_route(self, prefer_host=True):
        """Use exact emulator render capture for route timing when it is foreground."""
        if prefer_host:
            from nmd3.core.host_pointer import HostGameCapture
            cap = getattr(self, "_route_host_capture", None)
            if cap is None or getattr(cap, "serial", None) != self.serial:
                if cap is not None:cap.close()
                cap = HostGameCapture(self.adb_path, self.serial)
                self._route_host_capture = cap
            im = cap.capture()
            if im is not None:
                self.last_route_capture_source = "host"
                return im
        self.last_route_capture_source="adb"
        return self.screencap_fast()

    def tap(self, x: int, y: int, jitter: int = 5, delay_after: float | None = None) -> None:
        serial = self.ensure_connected()
        if jitter > 0:
            # Clipped Gaussian offset mimics natural human finger touches clustered around button center
            dx = int(round(max(-jitter, min(jitter, random.gauss(0.0, jitter * 0.45)))))
            dy = int(round(max(-jitter, min(jitter, random.gauss(0.0, jitter * 0.45)))))
            jx, jy = x + dx, y + dy
        else:
            jx, jy = x, y
        sx, sy = self._scale_xy(jx, jy)
        if self._exec_shell_fast(f"input tap {sx} {sy}", timeout=5.0) is None and self._action_fallback_ok("tap"):
            self._run_adb(["-s", serial, "shell", "input", "tap", str(sx), str(sy)])
        logger.debug("TAP (%d, %d) [canonical (%d, %d) on %dx%d]", sx, sy, x, y, self.actual_w, self.actual_h)
        if delay_after is not None:
            if delay_after > 0:
                time.sleep(delay_after)
        elif self.action_delay_ms > 0:
            base = self.action_delay_ms / 1000.0
            time.sleep(max(0.04, base * random.uniform(0.85, 1.15)))

    def precise_route_tap(self, x: int, y: int, tracking_id: int = 1000) -> None:
        """One acknowledged fixed-coordinate touch, matching recorded route timing."""
        device = self._get_touch_device()
        if not device.multitouch:
            raise RuntimeError("当前触控设备不支持定时路线的多点触控帧")
        down = [(3, 47, 0), (3, 57, tracking_id), (3, 53, x), (3, 54, y),
                (3, 58, 2), (1, 330, 1), (0, 0, 0)]
        up = [(3, 57, -1), (1, 330, 0), (0, 0, 0)]
        down = [scale_touch_event(e, device) for e in down]
        up = [scale_touch_event(e, device) for e in up]
        def commands(events):
            return [f"sendevent {device.path} {typ} {code} {val} || __nmd3_touch_failed=1"
                    for typ, code, val in events]
        cmd = "; ".join(["__nmd3_touch_failed=0", *commands(down), "sleep 0.035",
                         *commands(up), "echo __NMD3_TOUCH_RC:$__nmd3_touch_failed"])
        self._track_touch_state(down, confirmed=False)
        try:
            result = self._exec_shell_fast(cmd, timeout=3.0)
            if result is None or "__NMD3_TOUCH_RC:0" not in result:
                raise RuntimeError("定时路线触控未确认执行")
            self._track_touch_state(up, confirmed=True)
        except Exception:
            self.release_route_touches()
            raise

    def tap_burst(
        self,
        points: Sequence[Tuple[int, int]],
        jitter: int = 4,
        gap_sec: float = 0.0,
    ) -> None:
        """Fire multiple rapid taps in a SINGLE persistent ADB shell command (~3-4x lower latency for combat combos)."""
        if not points:
            return
        serial = self.ensure_connected()
        cmds: List[str] = []
        for x, y in points:
            tx = x + random.randint(-jitter, jitter) if jitter > 0 else x
            ty = y + random.randint(-jitter, jitter) if jitter > 0 else y
            sx, sy = self._scale_xy(tx, ty)
            cmds.append(f"input tap {sx} {sy}")
            if gap_sec > 0.0:
                cmds.append(f"sleep {gap_sec:.2f}")
        if gap_sec > 0.0 and cmds:
            cmds.pop()
        joined = "; ".join(cmds)
        burst_timeout = max(5.0, len(points) * max(0.35, gap_sec + 0.15) + 3.0)
        if self._exec_shell_fast(joined, timeout=burst_timeout) is None and self._action_fallback_ok("tap_burst"):
            for x, y in points:
                self.tap(x, y, jitter=jitter, delay_after=max(0.02, gap_sec))

    def swipe(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        duration_ms: int = 350,
        delay_after: float = 0.6,
        humanize: bool = True,
    ) -> None:
        serial = self.ensure_connected()
        if humanize:
            x1 += random.randint(-4, 4)
            y1 += random.randint(-4, 4)
            x2 += random.randint(-4, 4)
            y2 += random.randint(-4, 4)
            duration_ms = max(120, int(round(duration_ms * random.uniform(0.90, 1.10))))
        sx1, sy1 = self._scale_xy(x1, y1)
        sx2, sy2 = self._scale_xy(x2, y2)
        if self._exec_shell_fast(f"input swipe {sx1} {sy1} {sx2} {sy2} {duration_ms}", timeout=6.0) is None and self._action_fallback_ok("swipe"):
            self._run_adb(
                ["-s", serial, "shell", "input", "swipe", str(sx1), str(sy1), str(sx2), str(sy2), str(duration_ms)]
            )
        logger.debug("SWIPE (%d,%d)->(%d,%d) %dms", sx1, sy1, sx2, sy2, duration_ms)
        if delay_after > 0:
            time.sleep(delay_after)

    def _resolve_ld_instance_index(self) -> Optional[int]:
        """Resolve current LDPlayer instance index (0, 1, 2...) for ldconsole actions."""
        if not self.ldconsole_path or not Path(self.ldconsole_path).exists():
            return None
        if self.instance_index >= 0:
            return self.instance_index
        serial = self.serial or ""
        m = re.search(r":(\d+)$", serial)
        if m:
            port = int(m.group(1))
            if port >= 5555 and (port - 5555) % 2 == 0:
                return (port - 5555) // 2
        m_emu = re.search(r"emulator-(\d+)$", serial)
        if m_emu:
            port = int(m_emu.group(1))
            if port >= 5554 and (port - 5554) % 2 == 0:
                return (port - 5554) // 2
        for inst in self.list_instances():
            if inst.running and f"127.0.0.1:{inst.port}" == serial:
                return inst.index
        return None

    def clear_focused_text(self, max_chars: int = 30) -> None:
        """Clear any existing text in the currently focused Android/Unity input box."""
        serial = self.ensure_connected()
        # Move cursor to end (123=KEYCODE_MOVE_END), then send DEL (67) batch in one fast shell command
        keys = ["123"] + ["67"] * max(8, min(60, max_chars))
        if self._exec_shell_fast("input keyevent " + " ".join(keys), timeout=6.0) is None and self._action_fallback_ok("clear_text"):
            self._run_adb(["-s", serial, "shell", "input", "keyevent"] + keys, check=False)

    @staticmethod
    def _quote_input_text(text: str) -> str:
        """Quote text for the *remote* Android shell.

        `adb shell input text <arg>` re-joins args into a remote shell line,
        so unquoted `$(...)` / backticks / `|` in a gift code would execute
        inside the emulator. Single-quote everything (escaping embedded
        quotes the POSIX way); spaces become %s per `input text` convention.
        """
        safe = text.replace(" ", "%s").replace("\t", "%s")
        return "'" + safe.replace("'", "'\\''") + "'"

    def input_text(self, text: str) -> None:
        serial = self.ensure_connected()
        self._run_adb(["-s", serial, "shell", "input", "text", self._quote_input_text(text)])

    def input_unicode_text(self, text: str) -> bool:
        """Reliably input arbitrary Unicode (Chinese + English + digits) into the focused input field.
        Uses LDPlayer's `ldconsole action --key call.input` when on LDPlayer (verified on Unity IME),
        falling back to `adb input text` for pure ASCII or Windows clipboard + KEYCODE_PASTE (279).
        """
        val = (text or "").strip()
        if not val:
            return False
        serial = self.ensure_connected()

        # 1. LDPlayer native Unicode injection (supports full Chinese + ASCII seamlessly!)
        ld_idx = self._resolve_ld_instance_index()
        if ld_idx is not None and self.ldconsole_path:
            try:
                res = subprocess.run(
                    [
                        self.ldconsole_path,
                        "action",
                        "--index",
                        str(ld_idx),
                        "--key",
                        "call.input",
                        "--value",
                        val,
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    check=False,
                    timeout=10.0,
                    creationflags=CREATE_NO_WINDOW,
                )
                if res.returncode == 0:
                    logger.debug("ldconsole call.input (index=%d) -> %s", ld_idx, val)
                    return True
            except Exception as e:
                logger.warning("ldconsole call.input 失败，尝试备用输入方式: %s", e)

        # 2. Pure ASCII fallback via adb shell input text (works on MuMu / Nox / BlueStacks / USB)
        if all(32 <= ord(ch) < 127 for ch in val):
            self.input_text(val)
            return True

        # 3. Non-LDPlayer Unicode fallback: sync Windows clipboard + Android KEYCODE_PASTE (279).
        #    Save/restore the user's clipboard, and only paste if setting it
        #    actually succeeded (otherwise we'd paste whatever was there before).
        old_clip: Optional[str] = None
        try:
            got = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false); Get-Clipboard -Raw",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=5.0,
                creationflags=CREATE_NO_WINDOW,
            )
            if got.returncode == 0:
                decoded = got.stdout.decode("utf-8", errors="replace")
                if decoded:
                    old_clip = decoded
            ps_val = val.replace("'", "''")
            set_res = subprocess.run(
                ["powershell", "-NoProfile", "-Command", f"Set-Clipboard -Value '{ps_val}'"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                check=False,
                timeout=5.0,
                creationflags=CREATE_NO_WINDOW,
            )
            if set_res.returncode != 0:
                logger.warning("设置剪贴板失败，已取消粘贴以免粘入旧内容。")
                return False
            time.sleep(0.25)
            self._run_adb(["-s", serial, "shell", "input", "keyevent", "279"], check=False)
            return True
        except Exception as e:
            logger.warning("剪贴板粘贴中文失败 (%s): %s", val, e)
            return False
        finally:
            if old_clip is not None:
                time.sleep(0.3)  # let the emulator consume the paste first
                try:
                    subprocess.run(
                        ["powershell", "-NoProfile", "-Command",
                         f"Set-Clipboard -Value '{old_clip.replace(chr(39), chr(39) * 2)}'"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        check=False,
                        timeout=5.0,
                        creationflags=CREATE_NO_WINDOW,
                    )
                except Exception:
                    pass

    def keyevent(self, code: int | str) -> None:
        serial = self.ensure_connected()
        if self._exec_shell_fast(f"input keyevent {code}", timeout=5.0) is None and self._action_fallback_ok("keyevent"):
            self._run_adb(["-s", serial, "shell", "input", "keyevent", str(code)])

    def get_foreground_focus(self) -> str:
        """Read-only focus probe; reconnect the same device after a dead shell.

        A persistent-shell timeout invalidates the connection. Never send the
        fallback against a stale serial without health-checking it first, and
        never convert a transport error into a successful empty-focus result.
        """
        cmd = "dumpsys window | grep -E 'mCurrentFocus|mFocusedApp'"
        try:
            out = self._exec_shell_fast(cmd, timeout=5.0)
        except (OSError,RuntimeError,subprocess.SubprocessError):
            self._connected=False
            self.close_shell()
            out=None
        if out is not None:
            return out
        last_error = None
        for attempt in range(2):
            try:
                serial = self.ensure_connected()
                res = self._run_adb(["-s", serial, "shell", cmd], check=False, timeout=8.0)
                if res.returncode != 0:
                    raise RuntimeError(f"ADB foreground query returned {res.returncode}")
                return res.stdout.decode("utf-8", errors="replace")
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                last_error = exc
                self._connected = False
                self.close_shell()
                if attempt == 0:
                    logger.warning("ADB 前台检测失败，尝试重连同一设备: %s", exc)
                    time.sleep(0.5)
        raise RuntimeError(f"ADB 前台检测失败（同一模拟器重连仍未恢复）: {last_error}") from last_error

    CHANNEL_SDK_FOCUS_TOKENS = (
        "xiaomi.gamecenter", "migamesdk",
        "huawei", "hms", "nearme", "heytap", "vivo", "bsgamesdk", "taptap", "honor", "uc.gamesdk",
    )

    def is_channel_sdk_foreground(self) -> bool:
        """True when a channel SDK overlay (e.g. Xiaomi GameCenter update/login/ad window) currently owns focus."""
        focus = self.get_foreground_focus().lower()
        if not focus.strip():
            return False
        return any(k in focus for k in self.CHANNEL_SDK_FOCUS_TOKENS)

    def is_game_process_running(self) -> bool:
        """Fast check whether the game package process currently exists (False = true cold start)."""
        serial = self.ensure_connected()
        self._auto_detect_game_package()
        if not self.game_package:
            return False
        out = self._exec_shell_fast(f"pidof {self.game_package}", timeout=4.0)
        if out is None:
            res = self._run_adb(["-s", serial, "shell", "pidof", self.game_package], check=False, timeout=5.0)
            if res.returncode != 0:
                return False
            out = res.stdout.decode("utf-8", errors="replace")
        return bool(re.search(r"\b\d+\b", out or ""))

    def is_game_foreground(self) -> bool:
        focus = self.get_foreground_focus()
        # Transient empty dumpsys or Activity-transition null focus is inconclusive — avoid false relaunch storm!
        if not focus.strip() or ("mCurrentFocus=null" in focus and "launcher" not in focus.lower()):
            return True
        # Allow channel SDK overlay windows (Xiaomi/Huawei/OPPO/vivo/Bilibili/TapTap/UC) so handle_global_popups can close them
        if "ninjamustdie3" in focus.lower() or any(k in focus.lower() for k in self.CHANNEL_SDK_FOCUS_TOKENS):
            return True
        if self.game_package:
            return self.game_package in focus
        return False

    def launch_game(self) -> bool:
        serial = self.ensure_connected()
        self._auto_detect_game_package()
        if not self.game_package:
            logger.warning("未识别到忍者必须死3包名，无法自动启动。")
            return False

        launched = False
        if self.game_activity:
            comp = f"{self.game_package}/{self.game_activity}"
            logger.info("启动/切回游戏前台: %s", comp)
            res = self._run_adb(["-s", serial, "shell", "am", "start", "-n", comp], check=False)
            out = (res.stdout + res.stderr).decode("utf-8", errors="replace")
            if res.returncode == 0 and not any(err in out for err in ("Error", "Exception", "does not exist")):
                launched = True
            else:
                logger.warning("am start 失败 (%s)，回退使用 Launcher 启动...", out.strip()[:120])

        if not launched:
            logger.info("通过 Launcher 启动游戏: %s", self.game_package)
            self._run_adb(
                ["-s", serial, "shell", "monkey", "-p", self.game_package, "-c", "android.intent.category.LAUNCHER", "1"],
                check=False,
            )

        # Wait briefly to verify the emulator actually switched from Desktop/Launcher into the game!
        for _ in range(6):
            time.sleep(1.0)
            if self.is_game_foreground():
                return True

        # One clean fallback retry via monkey in case the first intent was swallowed by Launcher
        logger.warning("首次启动后尚未切到游戏前台，重试通过 Launcher 拉起 %s...", self.game_package)
        self._run_adb(
            ["-s", serial, "shell", "monkey", "-p", self.game_package, "-c", "android.intent.category.LAUNCHER", "1"],
            check=False,
        )
        for _ in range(5):
            time.sleep(1.0)
            if self.is_game_foreground():
                return True
        return False

    def force_stop_game(self) -> None:
        serial = self.ensure_connected()
        if self.game_package:
            logger.warning("强制停止游戏进程以重启: %s", self.game_package)
            self._run_adb(["-s", serial, "shell", "am", "force-stop", self.game_package], check=False)
