"""Offline tests for release startup, dialogs and update staging. No installers are launched."""
import hashlib
import json
import queue
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import run_gui
from nmd3.core.license import LicenseError, LicenseManager, LicenseStatus, ReleaseManifest
from nmd3.core.updater import (
    check_for_update, compare_versions, download_update_zip,
    prepare_and_launch_hot_update, safe_extract_zip,
)


class TestReleaseWorkflow(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.manager = LicenseManager(
            server_url="https://example.invalid", require_license=True,
            machine_id_fn=lambda: "unit-test", license_path=self.root / "license.dat",
        )

    def test_bad_local_metadata_is_recoverable(self):
        self.manager.license_path.write_text(json.dumps({"code": "OLD", "token": "test", "last_seen_ts": "?"}))
        with patch("nmd3.core.license.verify_ed25519_token", return_value=(True, {"machine_id": "unit-test"}, "")):
            status = self.manager.check_local()
        self.assertFalse(status.valid)
        self.assertEqual(status.error_code, "invalid_license")

    def test_late_response_cannot_clear_new_activation(self):
        self.manager._write_store({"token": "old", "code": "OLD"})
        def renew(*args):
            self.manager._write_store({"token": "new", "code": "NEW"})
            return False, {}, "旧请求已过期", 403
        with patch.object(self.manager, "check_local", side_effect=[
            SimpleNamespace(code="OLD"), SimpleNamespace(code="NEW")
        ]), patch.object(self.manager, "_request_server", side_effect=renew):
            self.assertEqual(self.manager.verify_online().code, "NEW")
        self.assertEqual(self.manager.get_saved_code(), "NEW")

    def test_manual_update_check_requires_live_response(self):
        self.assertEqual(compare_versions("1.1.0.0", "1.1"), 0)
        self.assertGreater(compare_versions("1.1.0.1", "1.1"), 0)
        local = self.manager.check_local()
        with patch.object(self.manager, "verify_online", return_value=local) as verify:
            check_for_update(self.manager, require_network=True)
            verify.assert_called_once_with(require_network=True)

    def test_no_digest_or_interrupted_download_never_publishes_partial_data(self):
        self.manager._write_store({"code": "TEST"})
        resp = Mock(status_code=200, headers={})
        resp.iter_content.return_value = [b"abc"]
        post = Mock(return_value=resp)
        with self.assertRaisesRegex(RuntimeError, "SHA-256"):
            download_update_zip(self.manager, dest_dir=self.root, http_post=post)
        previous = self.root / "update_pkg.zip"
        previous.write_bytes(b"previous")
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            download_update_zip(self.manager, hashlib.sha256(b"abc").hexdigest(), self.root,
                                Mock(side_effect=RuntimeError("cancelled")), http_post=post)
        self.assertEqual(previous.read_bytes(), b"previous")
        self.assertFalse(list(self.root.glob("*.part")))

    def test_preexisting_files_preserved_and_missing_exe_rejected(self):
        path = self.root / "download.zip"
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("release/readme.txt", "incomplete")
        stage = self.root / "staged"
        stage.mkdir()
        keep = stage / "local.txt"
        keep.write_text("keep")
        with self.assertRaises(RuntimeError):
            safe_extract_zip(path, stage)
        with self.assertRaisesRegex(RuntimeError, "启动程序"):
            prepare_and_launch_hot_update(path, launch=False)
        self.assertEqual(keep.read_text(), "keep")
        self.assertFalse((self.root / "apply_update.cmd").exists())

    def test_update_preserves_user_directories_and_checks_copy_before_restart(self):
        path = self.root / "download.zip"
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("release/忍卷日常助手.exe", b"app")
            for part in ("config.yaml", "presets/me.yaml", "logs/gui.log", "routes/test.json"):
                z.writestr("release/" + part, "sample")
        cmd = prepare_and_launch_hot_update(path, app_dir=self.root / "test & app", launch=False)
        self.assertEqual([p.name for p in (self.root / "staged" / "release").iterdir()], ["忍卷日常助手.exe"])
        script = cmd.read_text(encoding="utf-8")
        self.assertLess(script.index("robocopy"), script.index("if errorlevel 8"))
        self.assertLess(script.index("if errorlevel 8"), script.index('start ""'))
        self.assertIn('set "DST=', script)

    def test_delayed_exception_and_closed_dialog(self):
        for open_window in (True, False):
            calls = queue.SimpleQueue()
            win = Mock()
            win._root.return_value = win
            win.winfo_exists.return_value = open_window
            win.after.side_effect = lambda delay, callback: calls.put(callback)
            failed = Mock()
            done = Mock()
            thread = threading.get_ident()
            def broken():
                if threading.get_ident() == thread:
                    raise AssertionError("blocking GUI thread")
                raise OSError("断网")
            run_gui._dialog_job(win, broken, done, failed)
            for _ in range(100):
                calls.get(timeout=2)()
                if failed.called or not open_window:
                    break
                threading.Event().wait(.001)
            done.assert_not_called()
            if open_window:
                failed.assert_called_once_with("断网")
            else:
                failed.assert_not_called()

    def test_module_exception_class_is_available(self):
        self.assertIs(run_gui.LicenseError, LicenseError)

    def test_startup_uses_one_check_and_honors_min_version(self):
        status = LicenseStatus(valid=True, enforced=True, needs_online_verify=True)
        latest = ReleaseManifest(latest_version="8.0.0", min_version="7.0.0")
        lm = Mock(enforced=True)
        lm.check_local.return_value = status
        lm.verify_online.return_value = LicenseStatus(valid=True, enforced=True, release=latest)
        with patch.object(run_gui, "get_license_manager", return_value=lm), \
                patch.object(run_gui, "show_update_download_dialog") as show:
            self.assertFalse(run_gui._ensure_gui_startup_license())
        lm.verify_online.assert_called_once_with(require_network=True)
        self.assertTrue(show.call_args.kwargs["forced"])

    def test_startup_revocation_goes_back_to_activation(self):
        lm = Mock(enforced=True)
        lm.check_local.return_value = LicenseStatus(valid=True, enforced=True)
        lm.verify_online.return_value = LicenseStatus(valid=False, enforced=True, reason="已解绑")
        with patch.object(run_gui, "get_license_manager", return_value=lm), \
                patch.object(run_gui, "show_activation_dialog", return_value=False) as show:
            self.assertFalse(run_gui._ensure_gui_startup_license())
        show.assert_called_once_with(lm, initial_reason="已解绑", allow_cancel=False)
