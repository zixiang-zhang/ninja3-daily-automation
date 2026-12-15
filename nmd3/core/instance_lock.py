"""Single-instance lock shared by GUI / CLI / daemon.

Two processes driving the same emulator at once (double-clicked bat, GUI
daemon + silent run) interleave ADB taps and can confirm each other's
popups. The lock is an OS file lock held for the whole run; it is released
automatically if the process dies, so a crashed run never wedges the next.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional


class AlreadyRunningError(RuntimeError):
    pass


class InstanceLock:
    def __init__(self, base_dir: str | Path):
        self.path = Path(base_dir) / ".nmd3.lock"
        self._fh = None

    def acquire(self) -> "InstanceLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(self.path, "a+", encoding="utf-8")
        try:
            if os.name == "nt":
                import msvcrt

                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            fh.close()
            raise AlreadyRunningError(
                "已有另一个日常助手进程在运行（GUI/静默/托管不能同时跑），请先停止它再启动。"
            ) from e
        fh.seek(0)
        fh.truncate()
        fh.write(str(os.getpid()))
        fh.flush()
        self._fh = fh
        return self

    def release(self) -> None:
        if self._fh is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                self._fh.seek(0)
                msvcrt.locking(self._fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> "InstanceLock":
        return self.acquire()

    def __exit__(self, *exc) -> None:
        self.release()
