"""Regression tests for the full-project audit fixes (Core Engine, Runner, History/Ledger, Updater, License)."""

from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
import zipfile
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nmd3.core.gift_codes import GiftCodeLedger
from nmd3.core.history import HistoryStore
from nmd3.core.license import LicenseManager
from nmd3.core.navigator import ClanWarPreemptError, GameNavigator, SkipTaskRequested
from nmd3.core.runner import DailyRunner
from nmd3.core.updater import prepare_and_launch_hot_update
from nmd3.tasks.base import BaseTask, TaskResult


class TestFullAuditFixes(unittest.TestCase):
    def test_navigator_sleep_does_not_shift_last_change_ts(self):
        nav = GameNavigator(MagicMock(), MagicMock(), {"safety": {"freeze_auto_restart": True}})
        before = time.time() - 50.0
        nav._last_change_ts = before
        nav.sleep(0.08)
        self.assertAlmostEqual(nav._last_change_ts, before, places=3)

    def test_boot_game_to_home_never_blind_taps_recharge_popup(self):
        adb = MagicMock()
        frame = np.arange(720 * 1280 * 3, dtype=np.uint8).reshape(720, 1280, 3)
        adb.screencap.return_value = frame
        adb.is_game_foreground.return_value = True
        adb.get_current_focus.return_value = "com.pandadastudio.ninjamustdie3"
        adb.game_package = "com.pandadastudio.ninjamustdie3"
        vision = MagicMock()
        vision.read_text_concat.return_value = "龙玉充值 648元"
        vision.read_text_zones.return_value = "龙玉充值 648元"
        vision.find_text.return_value = None
        vision.has_text.return_value = False
        vision.match_template.return_value = None
        vision.screen_diff.return_value = 0.0
        nav = GameNavigator(adb, vision, {})
        nav._is_home_fast = MagicMock(return_value=False)
        nav._find_close_x = MagicMock(return_value=None)
        nav.detect_page = MagicMock(return_value="recharge_popup")
        nav.close_verified_recharge_page = MagicMock(return_value=False)
        nav.tap = MagicMock()
        ok = nav.boot_game_to_home(max_wait_sec=5.0, launch_if_needed=False)
        self.assertFalse(ok)
        nav.close_verified_recharge_page.assert_called_once()
        nav.tap.assert_not_called()

    def test_runner_and_basetask_checkpoint_store_share_custom_log_dir(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            cfg = {
                "safety": {"checkpoint_path": "logs/checkpoint.json"},
                "logging": {"log_dir": "logs_acc2"},
                "emulator": {},
                "schedule": {},
            }
            runner = DailyRunner.__new__(DailyRunner)
            runner.cfg = cfg
            runner.base_dir = base
            runner.log_dir = base / "logs_acc2"

            class _DummyTask(BaseTask):
                task_id = "dummy"
                display_name = "Dummy"
                def is_enabled(self):
                    return True
                def run(self):
                    return TaskResult("Dummy", "ok", "ok")

            t = _DummyTask(SimpleNamespace(), cfg)
            # Both must resolve to the same custom log_dir checkpoint file!
            self.assertEqual(runner._checkpoint_store().path.name, "checkpoint.json")
            self.assertEqual(runner._checkpoint_store().path.parent.name, "logs_acc2")
            self.assertEqual(t._checkpoint_store().path.parent.name, "logs_acc2")

    def test_history_and_gift_ledger_do_not_wipe_on_transient_read_lock(self):
        with tempfile.TemporaryDirectory() as td:
            # 1. HistoryStore
            hs = HistoryStore(td)
            hs.json_path.write_text(json.dumps([{"run_id": "keep_me"}]), encoding="utf-8")
            orig_read = Path.read_text

            def locked_read(self_p, *a, **kw):
                if self_p == hs.json_path:
                    raise PermissionError("AV lock")
                return orig_read(self_p, *a, **kw)

            with patch.object(Path, "read_text", locked_read):
                hs.append_run("test", datetime.now(), datetime.now(), [TaskResult("x", "ok", "ok")])
            # Original healthy file MUST still contain keep_me!
            saved = json.loads(hs.json_path.read_text(encoding="utf-8"))
            self.assertEqual(saved[0]["run_id"], "keep_me")

            # 2. GiftCodeLedger
            lp = Path(td) / "redeemed_codes.json"
            lp.write_text(json.dumps({"version": 1, "codes": {"OLD": {"status": "ok"}}}), encoding="utf-8")

            def locked_ledger_read(self_p, *a, **kw):
                if self_p == lp:
                    raise PermissionError("AV lock")
                return orig_read(self_p, *a, **kw)

            with patch.object(Path, "read_text", locked_ledger_read):
                ledger = GiftCodeLedger(lp)
            ledger.record("NEWCODE", "ok")
            # Original healthy ledger MUST NOT be overwritten with only NEWCODE!
            saved_l = json.loads(lp.read_text(encoding="utf-8"))
            self.assertIn("OLD", saved_l["codes"])
            self.assertNotIn("NEWCODE", saved_l["codes"])

    def test_updater_script_uses_ping_and_avoids_detached_process(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            pkg = td_p / "pkg.zip"
            with zipfile.ZipFile(pkg, "w") as zf:
                zf.writestr("忍卷日常助手/忍卷日常助手.exe", b"EXE")
            with patch("nmd3.core.updater.is_compiled_release", return_value=True), \
                 patch("nmd3.core.updater.sys.executable", str(td_p / "app" / "忍卷日常助手.exe")), \
                 patch("nmd3.core.updater.subprocess.Popen") as popen_mock:
                cmd_path = prepare_and_launch_hot_update(pkg, app_dir=td_p / "app", launch=True)
                script = cmd_path.read_text(encoding="utf-8")
                self.assertIn("chcp 65001", script)
                self.assertIn("ping -n 2 127.0.0.1", script)
                self.assertNotIn("timeout /t", script)
                flags = popen_mock.call_args.kwargs.get("creationflags", 0)
                self.assertEqual(flags & 0x00000008, 0, "DETACHED_PROCESS breaks chcp 65001 on Chinese Windows!")

    def test_readonly_license_store_forces_online_verify(self):
        import base64
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        sk = Ed25519PrivateKey.generate()
        pub_b64 = base64.b64encode(
            sk.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        ).decode("ascii")
        now = int(time.time())
        pay = {"v": 1, "code": "NMD3-RO-0001", "machine_id": "aa" * 32, "iat": now - 600, "exp": now + 86400, "verify_before": now + 86400}
        raw = json.dumps(pay, separators=(",", ":")).encode("utf-8")
        tok = (
            base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
            + "."
            + base64.urlsafe_b64encode(sk.sign(raw)).decode("ascii").rstrip("=")
        )
        with tempfile.TemporaryDirectory() as td:
            lf = Path(td) / "license.dat"
            lf.write_text(json.dumps({"code": "NMD3-RO-0001", "token": tok, "last_seen_ts": now - 600}), encoding="utf-8")
            lm = LicenseManager(
                server_url="https://license.example.workers.dev",
                public_key_b64=pub_b64,
                license_path=lf,
                machine_id_fn=lambda: "aa" * 32,
                require_license=True,
            )
            with patch.object(lm, "_write_store", side_effect=PermissionError("read-only")):
                st = lm.check_local(now=now)
            self.assertTrue(st.valid)
            self.assertTrue(st.needs_online_verify, "Read-only license.dat must force online verification!")


if __name__ == "__main__":
    unittest.main()
