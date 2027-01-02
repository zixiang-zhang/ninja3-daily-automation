"""Invite-code activation, Windows hardware-ID binding, and Ed25519 offline/online verification.

Security invariants:
  - Client ONLY embeds the Ed25519 PUBLIC key; tokens can only be minted by the remote server.
  - Local license state is stored in %LOCALAPPDATA%\\nmd3_helper\\license.dat (NOT inside the app
    directory), and every token is cryptographically bound to this PC's hardware ``machine_id``.
    Copying either the app folder or license.dat to another PC fails verification immediately.
  - In compiled Nuitka release builds (``__compiled__`` present or ``BUILD_CHANNEL == 'release'``),
    license enforcement is unconditional and cannot be skipped via environment variables.
"""

from __future__ import annotations

import base64
import datetime as dt
import hashlib
import json
import logging
import os
import platform
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import requests

from nmd3.core import version as app_version

logger = logging.getLogger("nmd3.license")

_MACHINE_SALT = "nmd3-ninja-helper-hw-v1"
_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_OFFLINE_MAX_CLOCK_BACKTRACK_SEC = 600  # tolerate 10 min NTP jitter, reject clock rollback hacks


class LicenseError(RuntimeError):
    """Raised when license validation fails or is revoked/expired."""

    def __init__(self, message: str, error_code: str = "unlicensed") -> None:
        super().__init__(message)
        self.error_code = error_code


@dataclass
class ReleaseManifest:
    latest_version: str = app_version.APP_VERSION
    min_version: str = app_version.APP_VERSION
    sha256: str = ""
    release_notes: str = ""
    has_package: bool = False
    trial_minutes: int = 0
    rebind_cooldown_days: int = 0
    notice_text: str = ""
    updated_at: int = 0


@dataclass
class LicenseStatus:
    valid: bool
    enforced: bool
    reason: str = ""
    error_code: str = ""
    code: str = ""
    machine_id: str = ""
    expires_at: Optional[int] = None
    verify_before: int = 0
    needs_online_verify: bool = False
    is_trial: bool = False
    card_type: str = ""
    release: ReleaseManifest = field(default_factory=ReleaseManifest)

    @property
    def masked_code(self) -> str:
        c = self.code or ""
        if c == "TRIAL":
            return "免费试用"
        if len(c) <= 8:
            return c
        parts = c.split("-")
        if len(parts) >= 3:
            return f"{parts[0]}-****-{parts[-1]}"
        return f"{c[:4]}****{c[-4:]}"

    @property
    def expiry_text(self) -> str:
        if not self.valid:
            if self.error_code == "code_expired":
                return "试用已结束" if self.is_trial else "已到期"
            if self.error_code == "clock_rollback":
                return "系统时间异常"
            return "未激活"
        if not self.enforced and not self.code:
            return "开发源码模式（免激活，编译版 .exe 强制验码）"
        if self.expires_at is None:
            return "永久有效"
        rem = int(self.expires_at - time.time())
        if rem <= 0:
            return "试用已结束" if self.is_trial else "已到期"
        prefix = "试用中 · " if self.is_trial else ""
        if rem < 3600:
            mins, secs = divmod(rem, 60)
            if mins > 0:
                return f"{prefix}剩余 {mins} 分 {secs:02d} 秒"
            return f"{prefix}剩余 {secs} 秒"
        days = rem // 86400
        end_s = dt.datetime.fromtimestamp(self.expires_at, dt.timezone(dt.timedelta(hours=8))).strftime("%Y-%m-%d %H:%M")
        if days >= 1:
            return f"{prefix}剩余 {days} 天（至 {end_s[:10]}）"
        hrs, rem_m = divmod(rem, 3600)
        mins = rem_m // 60
        return f"{prefix}剩余 {hrs} 小时 {mins} 分（至 {end_s}）"


def is_compiled_release() -> bool:
    """True when running inside a Nuitka-compiled binary or release build channel."""
    if "__compiled__" in globals():
        return True
    if getattr(sys, "frozen", False):
        return True
    return str(getattr(app_version, "BUILD_CHANNEL", "source")) == "release"


def default_license_path() -> Path:
    """Store license token in per-user AppData (never inside portable app folder)."""
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
    if base:
        return Path(base) / "nmd3_helper" / "license.dat"
    return Path.home() / ".nmd3_helper" / "license.dat"


def _read_windows_machine_guid() -> str:
    if sys.platform != "win32":
        return ""
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SOFTWARE\Microsoft\Cryptography",
            0,
            winreg.KEY_READ | getattr(winreg, "KEY_WOW64_64KEY", 0),
        ) as key:
            val, _ = winreg.QueryValueEx(key, "MachineGuid")
            return str(val or "").strip()
    except Exception:
        return ""


def _read_windows_hw_tokens() -> Tuple[str, str, str]:
    """Read motherboard serial, CPU ProcessorId & system drive serial without external deps."""
    if sys.platform != "win32":
        return "", "", ""
    ps = (
        "$b=(Get-CimInstance Win32_BaseBoard -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty SerialNumber);"
        "[Console]::OutputEncoding=[Text.Encoding]::UTF8;"
        "$c=(Get-CimInstance Win32_Processor -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty ProcessorId);"
        "$d=(Get-CimInstance Win32_DiskDrive -ErrorAction SilentlyContinue | Sort-Object Index | Select-Object -First 1 -ExpandProperty SerialNumber);"
        "Write-Output ($b + '|' + $c + '|' + $d)"
    )
    for _attempt in range(2):
        try:
            res = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=12.0,
                creationflags=_CREATE_NO_WINDOW,
            )
            if res.returncode == 0:
                parts = [p.strip() for p in res.stdout.strip().split("|")]
                while len(parts) < 3:
                    parts.append("")
                return parts[0], parts[1], parts[2], True
            break
        except subprocess.TimeoutExpired:
            continue
        except Exception:
            break
    return "", "", "", False


_CACHED_MACHINE_ID: Optional[str] = None


def _read_windows_last_seen_ts() -> int:
    if sys.platform != "win32":
        return 0
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\nmd3_helper") as k:
            val, _ = winreg.QueryValueEx(k, "LastTs")
            return max(0, int(val))
    except Exception:
        return 0


def _write_windows_last_seen_ts(ts: int) -> None:
    if sys.platform != "win32" or ts <= 0:
        return
    try:
        import winreg
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, r"Software\nmd3_helper") as k:
            winreg.SetValueEx(k, "LastTs", 0, winreg.REG_QWORD, int(ts))
    except Exception:
        pass


def get_machine_id() -> str:
    """Compute stable 64-char hex hardware fingerprint for this Windows PC."""
    global _CACHED_MACHINE_ID
    if _CACHED_MACHINE_ID is not None:
        return _CACHED_MACHINE_ID
    guid = _read_windows_machine_guid()
    board, cpu, disk, hw_ok = _read_windows_hw_tokens()
    # Filter placeholder OEM strings so fingerprint stays meaningful
    bad = {"", "none", "to be filled by o.e.m.", "default string", "0", "system serial number"}
    parts = [
        guid if guid.lower() not in bad else "",
        board if board.lower() not in bad else "",
        cpu if cpu.lower() not in bad else "",
        disk if disk.lower() not in bad else "",
    ]
    if not any(parts):
        # Fallback for non-Windows test environments
        parts = [platform.node(), platform.machine(), str(os.getuid() if hasattr(os, "getuid") else "")]
    raw = "|".join([_MACHINE_SALT, *parts]).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    # 若 Windows CIM 硬件采集因开机负载临时超时，不要永久缓存降级指纹导致后续误报 machine_mismatch
    if hw_ok or sys.platform != "win32":
        _CACHED_MACHINE_ID = digest
    return digest


def format_device_code(machine_id: Optional[str] = None) -> str:
    """Short human-friendly device code (first 16 hex chars grouped as XXXX-XXXX-XXXX-XXXX)."""
    mid = (machine_id or get_machine_id()).upper()
    return f"{mid[:4]}-{mid[4:8]}-{mid[8:12]}-{mid[12:16]}"


def _b64url_decode(s: str) -> bytes:
    pad = "=" * ((4 - len(s) % 4) % 4)
    return base64.urlsafe_b64decode(s + pad)


def verify_ed25519_token(token: str, public_key_b64: str) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    """Verify `<b64url(payload_json)>.<b64url(ed25519_sig)>` offline using embedded Ed25519 public key."""
    if not token or "." not in token:
        return False, None, "授权凭证格式损坏"
    if not public_key_b64:
        return False, None, "客户端未配置验签公钥"
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    except Exception as exc:
        return False, None, f"缺少加密库 cryptography: {exc}"

    try:
        payload_b64, sig_b64 = token.strip().split(".", 1)
        payload_bytes = _b64url_decode(payload_b64)
        sig_bytes = _b64url_decode(sig_b64)
        pub_bytes = base64.b64decode(public_key_b64.strip())
        pub_key = Ed25519PublicKey.from_public_bytes(pub_bytes)
        pub_key.verify(sig_bytes, payload_bytes)
        payload = json.loads(payload_bytes.decode("utf-8"))
        if not isinstance(payload, dict):
            return False, None, "授权凭证内容异常"
        return True, payload, ""
    except Exception:
        return False, None, "授权签名无效或已被篡改"


def _nonnegative_int(value) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError, OverflowError):
        return 0


def _parse_release(data: Optional[dict]) -> ReleaseManifest:
    if not isinstance(data, dict):
        return ReleaseManifest()
    return ReleaseManifest(
        latest_version=str(data.get("latest_version") or app_version.APP_VERSION),
        min_version=str(data.get("min_version") or app_version.APP_VERSION),
        sha256=str(data.get("sha256") or ""),
        release_notes=str(data.get("release_notes") or ""),
        has_package=bool(data.get("has_package", False)),
        trial_minutes=_nonnegative_int(data.get("trial_minutes")),
        rebind_cooldown_days=_nonnegative_int(data.get("rebind_cooldown_days")),
        notice_text=str(data.get("notice_text") or ""),
        updated_at=_nonnegative_int(data.get("updated_at")),
    )


class LicenseManager:
    """Manages local license storage, Ed25519 verification, activation & online heartbeat."""

    def __init__(
        self,
        *,
        server_url: Optional[str] = None,
        public_key_b64: Optional[str] = None,
        license_path: Optional[Path] = None,
        machine_id_fn: Optional[Callable[[], str]] = None,
        require_license: Optional[bool] = None,
        http_post: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.server_url = (
            server_url
            if server_url is not None
            else (os.environ.get("NMD3_LICENSE_SERVER", "") if not is_compiled_release() else "")
            or str(getattr(app_version, "LICENSE_SERVER_URL", ""))
        ).rstrip("/")
        self.public_key_b64 = (
            public_key_b64
            if public_key_b64 is not None
            else (os.environ.get("NMD3_LICENSE_PUBKEY", "") if not is_compiled_release() else "")
            or str(getattr(app_version, "LICENSE_PUBLIC_KEY_B64", ""))
        ).strip()
        self.license_path = Path(license_path) if license_path else default_license_path()
        self._machine_id_fn = machine_id_fn or get_machine_id
        if is_compiled_release():
            self._require_license = True
        elif require_license is not None:
            self._require_license = bool(require_license)
        else:
            self._require_license = bool(getattr(app_version, "REQUIRE_LICENSE", False))
        self._store_lock = threading.RLock()
        self._http_post = http_post or requests.post
        self._last_release = ReleaseManifest()
        self._cached_file_sig: Optional[Tuple[int, int]] = None
        self._cached_store: Optional[dict] = None
        self._cached_verified: Optional[Tuple[str, bool, Optional[Dict[str, Any]], str]] = None
        self._max_seen_ts: int = 0

    def _invalidate_cache(self) -> None:
        self._cached_file_sig = None
        self._cached_store = None
        self._cached_verified = None

    @property
    def enforced(self) -> bool:
        return self._require_license

    def machine_id(self) -> str:
        return self._machine_id_fn()

    def _read_store(self) -> dict:
        try:
            st = self.license_path.stat()
            sig = (st.st_mtime_ns, st.st_size)
        except OSError:
            self._invalidate_cache()
            return {}
        if self._cached_file_sig == sig and self._cached_store is not None:
            return dict(self._cached_store)
        try:
            data = json.loads(self.license_path.read_text(encoding="utf-8"))
            store = data if isinstance(data, dict) else {}
            self._cached_file_sig = sig
            self._cached_store = dict(store)
            return store
        except Exception:
            self._invalidate_cache()
            return {}

    def _write_store(self, data: dict) -> None:
        with self._store_lock:
            self.license_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = None
            try:
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.license_path.parent,
                                                 suffix=".tmp", delete=False) as fh:
                    tmp = Path(fh.name)
                    json.dump(data, fh, ensure_ascii=False, indent=2)
                tmp.replace(self.license_path)
            finally:
                if tmp is not None:
                    tmp.unlink(missing_ok=True)
            self._invalidate_cache()
            self._max_seen_ts = int(data.get("last_seen_ts") or 0)

    def clear_local(self) -> None:
        with self._store_lock:
            self._invalidate_cache()
            self._max_seen_ts = 0
            try:
                self.license_path.unlink(missing_ok=True)
            except OSError:
                logger.warning("无法清除本地授权文件")

    def get_saved_code(self) -> str:
        with self._store_lock:
            return str(self._read_store().get("code") or "")

    def check_local(self, now: Optional[float] = None) -> LicenseStatus:
        """Serialize the read/refresh/write cycle with activation and renewal."""
        with self._store_lock:
            try:
                return self._check_local_locked(now)
            except (TypeError, ValueError, OverflowError):
                return LicenseStatus(valid=False, enforced=self.enforced, reason="本地授权数据异常，请重新验证",
                                     error_code="invalid_license", machine_id=self.machine_id())

    def _check_local_locked(self, now: Optional[float]) -> LicenseStatus:
        now_sec = int(now if now is not None else time.time())
        mid = self.machine_id()
        store = self._read_store()
        token = str(store.get("token") or "")

        if not self.enforced and not self.public_key_b64:
            return LicenseStatus(
                valid=True,
                enforced=False,
                reason="开发源码模式（免激活，仅限源码运行；编译发布版 .exe 强制验证邀请码）",
                machine_id=mid,
                release=self._last_release,
            )

        if not token:
            if not self.enforced:
                return LicenseStatus(
                    valid=True,
                    enforced=False,
                    reason="开发源码模式（免激活，仅限源码运行；编译发布版 .exe 强制验证邀请码）",
                    machine_id=mid,
                    release=self._last_release,
                )
            return LicenseStatus(
                valid=False,
                enforced=True,
                reason="尚未激活，请输入作者提供的邀请码",
                error_code="missing_license",
                machine_id=mid,
            )

        if self._cached_verified is not None and self._cached_verified[0] == token:
            _, ok, payload, err = self._cached_verified
        else:
            ok, payload, err = verify_ed25519_token(token, self.public_key_b64)
            self._cached_verified = (token, ok, payload, err)
        if not ok or payload is None:
            return LicenseStatus(
                valid=False,
                enforced=self.enforced,
                reason=err or "授权凭证无效",
                error_code="invalid_signature",
                machine_id=mid,
            )

        tok_mid = str(payload.get("machine_id") or "").lower()
        if tok_mid != mid.lower():
            return LicenseStatus(
                valid=False,
                enforced=self.enforced,
                reason="当前电脑设备码与授权凭证不匹配（禁止跨设备拷贝使用），请输入新邀请码或联系作者解绑",
                error_code="machine_mismatch",
                code=str(payload.get("code") or ""),
                machine_id=mid,
            )

        # Clock rollback defense: reject if local clock moved noticeably earlier than last verified time.
        # Use Windows HKCU secondary high-water mark ONLY on real default license path (keeps temp-dir tests isolated).
        use_reg_hwm = self.enforced and (now is None) and (self.license_path.resolve() == default_license_path().resolve())
        reg_ts = _read_windows_last_seen_ts() if use_reg_hwm else 0
        last_ts = int(store.get("last_seen_ts") or 0)
        iat = int(payload.get("iat") or 0)
        ref_ts = max(last_ts, reg_ts, iat, self._max_seen_ts)
        if ref_ts > 0 and now_sec + _OFFLINE_MAX_CLOCK_BACKTRACK_SEC < ref_ts:
            return LicenseStatus(
                valid=False,
                enforced=self.enforced,
                reason="检测到系统时间异常回拨，请校准系统时间后联网重新校验",
                error_code="clock_rollback",
                code=str(payload.get("code") or ""),
                machine_id=mid,
                is_trial=bool(payload.get("is_trial", False)),
                card_type=str(payload.get("card_type") or ""),
            )

        exp_raw = payload.get("exp")
        expires_at = int(exp_raw) if exp_raw is not None else None
        is_trial = bool(payload.get("is_trial", False))
        card_type = str(payload.get("card_type") or "")
        if expires_at is not None and now_sec >= expires_at:
            exp_reason = (
                "免费试用已结束，请输入正式邀请码激活后继续使用"
                if is_trial
                else "当前邀请码已到期，请联系作者续期或更换新邀请码"
            )
            return LicenseStatus(
                valid=False,
                enforced=self.enforced,
                reason=exp_reason,
                error_code="code_expired",
                code=str(payload.get("code") or ""),
                machine_id=mid,
                expires_at=expires_at,
                is_trial=is_trial,
                card_type=card_type,
            )

        verify_before = int(payload.get("verify_before") or 0)
        needs_online = bool(verify_before and now_sec >= verify_before)
        rel = _parse_release(store.get("release"))
        if payload.get("latest_version"):
            rel.latest_version = str(payload["latest_version"])
        if payload.get("min_version"):
            rel.min_version = str(payload["min_version"])
        self._last_release = rel

        # Persist forward progress of local clock (throttled to every 60s so 1s UI ticks don't thrash disk).
        # If license.dat is marked read-only in enforced mode, force online verification instead of silently ignoring!
        if now is None:
            if now_sec > self._max_seen_ts:
                self._max_seen_ts = now_sec
            if use_reg_hwm and now_sec > reg_ts + 60:
                _write_windows_last_seen_ts(now_sec)
            if now_sec >= last_ts + 60:
                store["last_seen_ts"] = now_sec
                try:
                    self._write_store(store)
                except OSError:
                    if self.enforced:
                        needs_online = True
        elif now_sec > last_ts:
            store["last_seen_ts"] = now_sec
            try:
                self._write_store(store)
            except OSError:
                if self.enforced:
                    needs_online = True

        return LicenseStatus(
            valid=True,
            enforced=self.enforced,
            code=str(payload.get("code") or ""),
            machine_id=mid,
            expires_at=expires_at,
            verify_before=verify_before,
            needs_online_verify=needs_online,
            is_trial=is_trial,
            card_type=card_type,
            release=rel,
        )

    def fetch_public_info(self, timeout: float = 8.0) -> ReleaseManifest:
        """Fetch live notice, trial_minutes, rebind_cooldown_days & version info before activation."""
        if not self.server_url:
            return self._last_release
        try:
            resp = requests.get(f"{self.server_url}/api/info", timeout=timeout)
            if resp.status_code == 200:
                data = resp.json()
                if data.get("ok") and isinstance(data.get("release"), dict):
                    self._last_release = _parse_release(data["release"])
        except Exception:
            pass
        return self._last_release

    def _save_verified_token(self, data: dict, fallback_code: str) -> LicenseStatus:
        mid = self.machine_id()
        token = str(data.get("token") or "")
        sig_ok, payload, sig_err = verify_ed25519_token(token, self.public_key_b64)
        if not sig_ok or payload is None:
            return LicenseStatus(
                valid=False,
                enforced=self.enforced,
                reason=f"服务端返回的授权签名校验失败：{sig_err}",
                error_code="invalid_signature",
                code=fallback_code,
                machine_id=mid,
            )
        if str(payload.get("machine_id") or "").lower() != mid.lower():
            return LicenseStatus(
                valid=False,
                enforced=self.enforced,
                reason="服务端返回的设备指纹不一致，操作已中止",
                error_code="machine_mismatch",
                code=fallback_code,
                machine_id=mid,
            )
        rel_dict = data.get("release") if isinstance(data.get("release"), dict) else {}
        self._write_store(
            {
                "code": str(payload.get("code") or fallback_code),
                "token": token,
                "release": rel_dict,
                "last_seen_ts": int(time.time()),
            }
        )
        self._last_release = _parse_release(rel_dict)
        return self.check_local()

    def recharge(self, primary_code: str, recharge_code: str) -> Tuple[LicenseStatus, str]:
        """邀请码续费：consume an unused invite code to stack duration onto the bound primary invite code."""
        p_clean = str(primary_code or "").strip().upper()
        r_clean = str(recharge_code or "").strip().upper()
        mid = self.machine_id()
        if not p_clean or p_clean == "TRIAL":
            return LicenseStatus(valid=False, enforced=self.enforced, reason="请先激活一个正式邀请码", error_code="invalid_primary_code", machine_id=mid), ""
        if len(r_clean) < 6:
            return LicenseStatus(valid=False, enforced=self.enforced, reason="请输入完整的续费邀请码", error_code="invalid_recharge_code", machine_id=mid), ""
        if not self.server_url:
            return LicenseStatus(valid=False, enforced=self.enforced, reason="未配置授权服务器地址", error_code="no_server", machine_id=mid), ""
        try:
            resp = self._http_post(
                f"{self.server_url}/api/recharge",
                json={
                    "primary_code": p_clean,
                    "recharge_code": r_clean,
                    "machine_id": mid,
                    "app_version": app_version.APP_VERSION,
                },
                timeout=12.0,
            )
            try:
                data = resp.json()
            except Exception:
                data = {}
            if resp.status_code == 200 and data.get("ok") and data.get("token"):
                st = self._save_verified_token(data, p_clean)
                rc = data.get("recharged") or {}
                added = "升级为永久有效" if rc.get("added_days") is None else f"+{rc.get('added_days')} 天"
                return st, f"邀请码续费成功（{added}），当前有效期：{st.expiry_text}"
            msg = str(data.get("message") or f"邀请码续费失败 (HTTP {resp.status_code})")
            return LicenseStatus(valid=False, enforced=self.enforced, reason=msg, error_code=str(data.get("error") or "recharge_failed"), code=p_clean, machine_id=mid), ""
        except Exception as exc:
            return LicenseStatus(valid=False, enforced=self.enforced, reason=f"无法连接服务器：{exc}", error_code="network_error", code=p_clean, machine_id=mid), ""

    def self_rebind(self, code: str) -> LicenseStatus:
        """自助换绑本机（按云端冷却规则踢掉旧设备绑定当前电脑）。"""
        clean = str(code or "").strip().upper()
        mid = self.machine_id()
        ok, data, err, _ = self._request_server("/api/rebind", clean)
        if not ok:
            return LicenseStatus(valid=False, enforced=self.enforced, reason=err, error_code=str(data.get("error") or "rebind_failed"), code=clean, machine_id=mid)
        return self._save_verified_token(data, clean)

    def start_trial(self) -> LicenseStatus:
        """Request one-time hardware-bound free trial from cloud server."""
        mid = self.machine_id()
        ok, data, err, _ = self._request_server("/api/trial", "TRIAL")
        if not ok:
            return LicenseStatus(valid=False, enforced=self.enforced, reason=err, error_code=str(data.get("error") or "trial_failed"), machine_id=mid)
        return self._save_verified_token(data, "TRIAL")

    def _request_server(self, endpoint: str, code: str, timeout: float = 12.0) -> Tuple[bool, dict, str, int]:
        if not self.server_url:
            return False, {}, "客户端未配置授权服务器地址", 0
        url = f"{self.server_url}{endpoint}"
        body = {
            "code": code.strip().upper(),
            "machine_id": self.machine_id(),
            "machine_label": platform.node()[:64],
            "app_version": app_version.APP_VERSION,
        }
        try:
            resp = self._http_post(url, json=body, timeout=timeout)
            try:
                data = resp.json()
            except Exception:
                data = {}
            if resp.status_code == 200 and data.get("ok") and data.get("token"):
                return True, data, "", 200
            msg = str(data.get("message") or f"服务器拒绝请求 (HTTP {resp.status_code})")
            return False, data, msg, int(resp.status_code)
        except Exception as exc:
            return False, {}, f"无法连接授权服务器（请检查网络）：{exc}", 0

    def activate(self, code: str) -> LicenseStatus:
        """Activate an invite code online, verify its Ed25519 signature, and save locally."""
        clean = str(code or "").strip().upper()
        mid = self.machine_id()
        if len(clean) < 6:
            return LicenseStatus(
                valid=False,
                enforced=self.enforced,
                reason="请输入完整的邀请码（例如 NMD3-XXXX-XXXX）",
                error_code="invalid_code_format",
                machine_id=mid,
            )

        ok, data, err, _status = self._request_server("/api/activate", clean)
        if not ok:
            return LicenseStatus(
                valid=False,
                enforced=self.enforced,
                reason=err,
                error_code=str(data.get("error") or "activate_failed"),
                code=clean,
                machine_id=mid,
            )

        return self._save_verified_token(data, clean)

    def verify_online(self, *, require_network: bool = False) -> LicenseStatus:
        """Refresh token & release info from server; immediately revokes local cache on HTTP 403."""
        with self._store_lock:
            local = self.check_local()
            if not local.code or not self.server_url:
                return local
            token_before = self._read_store().get("token")

        ok, data, err, status_code = self._request_server("/api/verify", local.code)
        with self._store_lock:
            # 旧请求返回前可能已经续费或更换邀请码，不能覆盖或清除新凭证。
            if self._read_store().get("token") != token_before:
                return self.check_local()
            if ok:
                return self._save_verified_token(data, local.code)
            return self._verification_failure(local, status_code, data, err, require_network)

    def _verification_failure(self, local, status_code, data, err, require_network) -> LicenseStatus:
        if status_code in (401, 403):
            logger.warning("[授权] 服务端拒绝当前授权 (%s): %s", data.get("error"), err)
            self.clear_local()
            return LicenseStatus(
                valid=False,
                enforced=self.enforced,
                reason=err or "当前邀请码已失效或已被停用",
                error_code=str(data.get("error") or "revoked"),
                code=local.code,
                machine_id=self.machine_id(),
            )

        # Transient network outage: allow within 72h grace period unless require_network / grace expired
        current = self.check_local()
        if not current.valid:
            return current
        if require_network or current.needs_online_verify:
            return LicenseStatus(
                valid=False,
                enforced=self.enforced,
                reason=err or "离线宽限期已过，请联网校验授权状态",
                error_code="network_required",
                code=local.code,
                machine_id=self.machine_id(),
                expires_at=local.expires_at,
            )
        # 请求等待期间也可能已到期，不能沿用发起请求时的倒计时。
        return current

    def ensure_authorized(self, *, online_if_due: bool = True) -> LicenseStatus:
        """Primary authorization gate for GUI startup and task runner execution."""
        st = self.check_local()
        if not self.enforced:
            return st
        if not st.valid:
            raise LicenseError(st.reason or "软件未激活", error_code=st.error_code or "unlicensed")
        if online_if_due and st.needs_online_verify:
            st = self.verify_online(require_network=True)
            if not st.valid:
                raise LicenseError(st.reason or "在线授权校验失败", error_code=st.error_code or "verify_failed")
        from nmd3.core.updater import compare_versions

        cur_v = str(getattr(app_version, "APP_VERSION", "1.0.0"))
        min_v = str(st.release.min_version or cur_v)
        if compare_versions(cur_v, min_v) < 0:
            raise LicenseError(
                f"当前版本 v{cur_v} 已停用（最低要求 v{min_v}），请先更新到最新版本 v{st.release.latest_version}",
                error_code="update_required",
            )
        return st


_DEFAULT_MANAGER: Optional[LicenseManager] = None


def get_license_manager() -> LicenseManager:
    global _DEFAULT_MANAGER
    if _DEFAULT_MANAGER is None:
        _DEFAULT_MANAGER = LicenseManager()
    return _DEFAULT_MANAGER


def require_active_license() -> LicenseStatus:
    """Convenience gate called from DailyRunner before executing automation tasks."""
    return get_license_manager().ensure_authorized(online_if_due=True)
