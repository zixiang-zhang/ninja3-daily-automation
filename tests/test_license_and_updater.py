"""Security & functional unit tests for invite-code licensing, auto-updater, and release audit."""

from __future__ import annotations

import base64
import hashlib
import json
import sys
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nmd3.core.license import (
    LicenseError,
    LicenseManager,
    format_device_code,
    verify_ed25519_token,
)
from nmd3.core.updater import (
    check_for_update,
    compare_versions,
    download_update_zip,
    prepare_and_launch_hot_update,
    safe_extract_zip,
)
import build_release


def _b64url(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).decode("ascii").rstrip("=")


def _make_keypair_and_signer():
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    sk = Ed25519PrivateKey.generate()
    pub_b64 = base64.b64encode(
        sk.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    ).decode("ascii")

    def sign(payload: dict) -> str:
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        sig = sk.sign(raw)
        return f"{_b64url(raw)}.{_b64url(sig)}"

    return pub_b64, sign


class _FakeResp:
    def __init__(self, status_code: int, json_data=None, content: bytes = b"", headers: dict | None = None):
        self.status_code = status_code
        self._json = json_data
        self._content = content
        self.content = content or (json.dumps(json_data).encode("utf-8") if json_data is not None else b"")
        self.headers = headers or {}
        self.text = json.dumps(json_data) if json_data is not None else content.decode("utf-8", errors="replace")

    def json(self):
        if self._json is None:
            raise ValueError("no json")
        return self._json

    def iter_content(self, chunk_size: int = 65536):
        for i in range(0, len(self._content), chunk_size):
            yield self._content[i : i + chunk_size]


class TestLicenseSecurity(unittest.TestCase):
    def test_ed25519_valid_and_tamper_rejected(self):
        pub_b64, sign = _make_keypair_and_signer()
        other_pub, _ = _make_keypair_and_signer()
        tok = sign({"code": "NMD3-AAAA-BBBB", "machine_id": "a" * 64, "iat": 100})

        ok, payload, err = verify_ed25519_token(tok, pub_b64)
        self.assertTrue(ok, err)
        self.assertEqual(payload["code"], "NMD3-AAAA-BBBB")

        # Wrong public key must fail
        ok2, _, _ = verify_ed25519_token(tok, other_pub)
        self.assertFalse(ok2)

        # Tampered payload must fail
        p_b64, s_b64 = tok.split(".")
        tampered = _b64url(b'{"code":"NMD3-HACK-HACK","machine_id":"' + b"b" * 64 + b'"}') + "." + s_b64
        ok3, _, _ = verify_ed25519_token(tampered, pub_b64)
        self.assertFalse(ok3)

    def test_activation_cross_pc_copy_clock_rollback_and_revocation(self):
        pub_b64, sign = _make_keypair_and_signer()
        pc_a = "11" * 32
        pc_b = "22" * 32
        now = int(time.time())

        with tempfile.TemporaryDirectory() as td:
            lic_file = Path(td) / "license.dat"

            def fake_post(url, json=None, timeout=10.0):
                if url.endswith("/api/activate"):
                    pay = {
                        "v": 1,
                        "code": json["code"],
                        "machine_id": json["machine_id"],
                        "iat": now,
                        "exp": now + 30 * 86400,
                        "verify_before": now + 3 * 86400,
                        "min_version": "1.0.0",
                        "latest_version": "1.2.0",
                    }
                    return _FakeResp(
                        200,
                        {
                            "ok": True,
                            "token": sign(pay),
                            "payload": pay,
                            "release": {"latest_version": "1.2.0", "min_version": "1.0.0", "has_package": True},
                        },
                    )
                if url.endswith("/api/verify"):
                    return _FakeResp(403, {"ok": False, "error": "code_revoked", "message": "该邀请码已被停用"})
                return _FakeResp(404, {})

            lm_a = LicenseManager(
                server_url="https://license.example.workers.dev",
                public_key_b64=pub_b64,
                license_path=lic_file,
                machine_id_fn=lambda: pc_a,
                require_license=True,
                http_post=fake_post,
            )

            # 1. Unactivated must raise LicenseError
            with self.assertRaises(LicenseError):
                lm_a.ensure_authorized()

            # 2. Activate on PC-A succeeds
            st = lm_a.activate("NMD3-TEST-1234")
            self.assertTrue(st.valid, st.reason)
            self.assertEqual(st.masked_code, "NMD3-****-1234")
            self.assertEqual(format_device_code(pc_a), "1111-1111-1111-1111")
            self.assertTrue(lm_a.ensure_authorized(online_if_due=False).valid)

            # 3. Copy license.dat to PC-B -> immediately rejected!
            lm_b = LicenseManager(
                server_url="https://license.example.workers.dev",
                public_key_b64=pub_b64,
                license_path=lic_file,
                machine_id_fn=lambda: pc_b,
                require_license=True,
                http_post=fake_post,
            )
            st_b = lm_b.check_local()
            self.assertFalse(st_b.valid)
            self.assertEqual(st_b.error_code, "machine_mismatch")
            with self.assertRaises(LicenseError):
                lm_b.ensure_authorized()

            # 4. Clock rollback hack rejected!
            st_back = lm_a.check_local(now=now - 86400)
            self.assertFalse(st_back.valid)
            self.assertEqual(st_back.error_code, "clock_rollback")

            # 5. Expiry rejected!
            st_exp = lm_a.check_local(now=now + 40 * 86400)
            self.assertFalse(st_exp.valid)
            self.assertEqual(st_exp.error_code, "code_expired")

            # 6. Remote revocation wipes local token immediately!
            st_rev = lm_a.verify_online(require_network=True)
            self.assertFalse(st_rev.valid)
            self.assertEqual(st_rev.error_code, "code_revoked")
            self.assertFalse(lic_file.exists())

    def test_client_recharge_self_rebind_and_trial(self):
        pub_b64, sign = _make_keypair_and_signer()
        pc_a = "33" * 32
        now = int(time.time())

        def fake_post(url, json=None, timeout=10.0):
            if url.endswith("/api/trial"):
                pay = {"v": 1, "code": "TRIAL", "machine_id": json["machine_id"], "iat": now, "exp": now + 900, "verify_before": now + 900, "is_trial": True}
                return _FakeResp(200, {"ok": True, "token": sign(pay), "payload": pay, "release": {"trial_minutes": 15}})
            if url.endswith("/api/recharge"):
                pay = {"v": 1, "code": json["primary_code"], "machine_id": json["machine_id"], "iat": now, "exp": now + 60 * 86400, "verify_before": now + 3 * 86400, "is_trial": False}
                return _FakeResp(200, {"ok": True, "token": sign(pay), "payload": pay, "recharged": {"added_days": 30}})
            if url.endswith("/api/rebind"):
                pay = {"v": 1, "code": json["code"], "machine_id": json["machine_id"], "iat": now, "exp": now + 30 * 86400, "verify_before": now + 3 * 86400, "is_trial": False}
                return _FakeResp(200, {"ok": True, "token": sign(pay), "payload": pay})
            return _FakeResp(404, {})

        with tempfile.TemporaryDirectory() as td:
            lm = LicenseManager(
                server_url="https://license.example.workers.dev",
                public_key_b64=pub_b64,
                license_path=Path(td) / "lic.dat",
                machine_id_fn=lambda: pc_a,
                require_license=True,
                http_post=fake_post,
            )
            st_tr = lm.start_trial()
            self.assertTrue(st_tr.valid and st_tr.is_trial)
            self.assertEqual(st_tr.masked_code, "免费试用")
            self.assertIn("试用中", st_tr.expiry_text)
            self.assertIn("分", st_tr.expiry_text)
            self.assertIn("秒", st_tr.expiry_text)

            # Verify live countdown formatting at < 1 min and upon expiry
            st_short = lm.check_local(now=now + 870)
            self.assertTrue(st_short.valid)
            st_short.expires_at = int(time.time()) + 42
            self.assertIn("秒", st_short.expiry_text)
            self.assertNotIn("分", st_short.expiry_text)

            st_tr_exp = lm.check_local(now=now + 905)
            self.assertFalse(st_tr_exp.valid)
            self.assertTrue(st_tr_exp.is_trial)
            self.assertEqual(st_tr_exp.error_code, "code_expired")
            self.assertEqual(st_tr_exp.expiry_text, "试用已结束")

            st_rb = lm.self_rebind("NMD3-MAIN-0001")
            self.assertTrue(st_rb.valid and not st_rb.is_trial)

            st_rc, msg = lm.recharge("NMD3-MAIN-0001", "NMD3-TOPUP-0002")
            self.assertTrue(st_rc.valid)
            self.assertIn("+30 天", msg)
            self.assertIn("邀请码续费成功", msg)

            # Dev source mode (require_license=False, no embedded pubkey) reading the same license.dat
            # must display dev-source mode cleanly instead of misleading "未激活".
            lm_dev = LicenseManager(
                server_url="",
                public_key_b64="",
                license_path=Path(td) / "lic.dat",
                machine_id_fn=lambda: pc_a,
                require_license=False,
            )
            st_dev = lm_dev.check_local()
            self.assertTrue(st_dev.valid)
            self.assertIn("开发源码模式", st_dev.expiry_text)


class TestUpdaterAndReleaseAudit(unittest.TestCase):
    def test_version_compare_and_update_download_sha_and_preserve_user_files(self):
        self.assertEqual(compare_versions("1.0.0", "1.0.0"), 0)
        self.assertEqual(compare_versions("1.0.0", "1.1.0"), -1)
        self.assertEqual(compare_versions("1.10.0", "1.2.9"), 1)

        pub_b64, sign = _make_keypair_and_signer()
        pc_a = "aa" * 32
        now = int(time.time())

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # Build a fake update zip containing exe + config.yaml (must be stripped!)
            pkg_zip = td_p / "src_pkg.zip"
            with zipfile.ZipFile(pkg_zip, "w") as zf:
                zf.writestr("忍卷日常助手/忍卷日常助手.exe", b"NEW_EXE_BYTES")
                zf.writestr("忍卷日常助手/config.yaml", b"SHOULD_NOT_OVERWRITE_USER")
            pkg_bytes = pkg_zip.read_bytes()
            good_sha = hashlib.sha256(pkg_bytes).hexdigest()

            def fake_post(url, json=None, stream=False, timeout=30.0):
                if url.endswith("/api/activate") or url.endswith("/api/verify"):
                    pay = {
                        "v": 1,
                        "code": json["code"],
                        "machine_id": json["machine_id"],
                        "iat": now,
                        "exp": None,
                        "verify_before": now + 86400,
                        "min_version": "1.1.0",
                        "latest_version": "1.2.0",
                    }
                    return _FakeResp(
                        200,
                        {
                            "ok": True,
                            "token": sign(pay),
                            "payload": pay,
                            "release": {
                                "latest_version": "1.2.0",
                                "min_version": "1.1.0",
                                "sha256": good_sha,
                                "release_notes": "修复并优化",
                                "has_package": True,
                            },
                        },
                    )
                if url.endswith("/api/download"):
                    return _FakeResp(
                        200,
                        content=pkg_bytes,
                        headers={"Content-Type": "application/zip", "Content-Length": str(len(pkg_bytes))},
                    )
                return _FakeResp(404, {})

            lm = LicenseManager(
                server_url="https://license.example.workers.dev",
                public_key_b64=pub_b64,
                license_path=td_p / "lic.dat",
                machine_id_fn=lambda: pc_a,
                require_license=True,
                http_post=fake_post,
            )
            self.assertTrue(lm.activate("NMD3-GOOD-CODE").valid)

            upd = check_for_update(lm)
            self.assertTrue(upd.update_available)
            self.assertTrue(upd.force_required)
            self.assertTrue(upd.has_package)

            # Outdated version (< min_version 1.1.0) MUST be blocked by ensure_authorized() too!
            with self.assertRaises(LicenseError) as ctx:
                lm.ensure_authorized(online_if_due=False)
            self.assertEqual(ctx.exception.error_code, "update_required")

            # Bad SHA-256 must fail and delete zip
            with self.assertRaises(RuntimeError):
                download_update_zip(lm, expected_sha256="0" * 64, dest_dir=td_p / "dl_bad", http_post=fake_post)
            self.assertFalse((td_p / "dl_bad" / "update_pkg.zip").exists())

            # Good SHA-256 downloads & prepares hot-update without overwriting config.yaml
            dl_zip = download_update_zip(lm, expected_sha256=good_sha, dest_dir=td_p / "dl_ok", http_post=fake_post)
            cmd_path = prepare_and_launch_hot_update(dl_zip, app_dir=td_p / "fake_app", launch=False)
            self.assertTrue(cmd_path.is_file())
            self.assertFalse((td_p / "dl_ok" / "staged" / "忍卷日常助手" / "config.yaml").exists())
            self.assertTrue((td_p / "dl_ok" / "staged" / "忍卷日常助手" / "忍卷日常助手.exe").exists())

    def test_zip_slip_blocked_and_release_audit_catches_py_leaks(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            evil_zip = td_p / "evil.zip"
            with zipfile.ZipFile(evil_zip, "w") as zf:
                zf.writestr("../../escaped.txt", b"hack")
            with self.assertRaises(RuntimeError):
                safe_extract_zip(evil_zip, td_p / "extract")

            # Clean dist passes audit (including third-party rapidocr_onnxruntime/config.yaml)
            clean = td_p / "dist_clean"
            (clean / "assets").mkdir(parents=True)
            (clean / "rapidocr_onnxruntime").mkdir(parents=True)
            (clean / "rapidocr_onnxruntime" / "config.yaml").write_text("det: ok", encoding="utf-8")
            (clean / "忍卷日常助手.exe").write_bytes(b"MZ")
            (clean / "config.example.yaml").write_text("ok", encoding="utf-8")
            build_release._audit_release_dir(clean)

            # Root personal config.yaml fails audit!
            (clean / "config.yaml").write_text("personal: secret", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                build_release._audit_release_dir(clean)
            (clean / "config.yaml").unlink()

            # Leaked .py or personal config.yaml fails audit!
            (clean / "nmd3" / "core").mkdir(parents=True)
            (clean / "nmd3" / "core" / "secret.py").write_text("x=1", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                build_release._audit_release_dir(clean)


if __name__ == "__main__":
    unittest.main()
