"""Unit tests for the local JSON/SSE bridge (`nmd3/ui_server.py`) powering Nmd3SukiUI."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nmd3.ui_server import Nmd3UIServer


class TestSukiUIServer(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)
        self.server = Nmd3UIServer(self.base, config_path=self.base / "config.yaml", presets_dir=self.base / "presets")
        self.server.start()
        self.token = self.server.backend.session_token

    def tearDown(self) -> None:
        self.server.stop()
        self._tmp.cleanup()

    def _req(self, path: str, *, method: str = "GET", body=None, token: str | None = None):
        headers = {}
        if token is not None:
            headers["X-Session-Token"] = token
        data = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body).encode("utf-8")
        req = Request(f"{self.server.base_url}{path}", data=data, headers=headers, method=method)
        with urlopen(req, timeout=5) as resp:
            return resp.status, dict(resp.headers), resp.read()

    def test_auth_enforced(self) -> None:
        for path in ("/api/bootstrap", "/api/history", "/api/license/status"):
            with self.assertRaises(HTTPError) as ctx:
                self._req(path, token=None)
            self.assertEqual(ctx.exception.code, 403)

    def test_bootstrap_and_config_roundtrip(self) -> None:
        st, _, raw = self._req("/api/bootstrap", token=self.token)
        self.assertEqual(st, 200)
        boot = json.loads(raw.decode("utf-8"))
        self.assertEqual(len(boot["quick_tasks"]), 12)
        self.assertGreater(len(boot["tasks"]), 15)

        cfg = boot["cfg"]
        cfg["assembly"]["bounty"]["ss_plus_min_star"] = 2
        cfg["assembly"]["bounty"]["ss_plus_max_star"] = 4
        cfg["region"]["seasonal_configs"]["拟态特训"]["enabled"] = True

        st2, _, raw2 = self._req("/api/config/save", method="POST", body={"cfg": cfg}, token=self.token)
        self.assertEqual(st2, 200)
        saved = json.loads(raw2.decode("utf-8"))["cfg"]
        self.assertEqual(saved["assembly"]["bounty"]["ss_plus_allowed_stars"], [2, 3, 4])
        self.assertTrue(saved["region"]["seasonal_events"]["拟态特训"])

    def test_presets_and_preview_jpeg(self) -> None:
        st, _, raw = self._req("/api/presets/save", method="POST", body={"name": "大号"}, token=self.token)
        self.assertEqual(st, 200)
        self.assertIn("大号", json.loads(raw)["presets"])

        st_empty, _, _ = self._req("/api/preview.jpg", token=self.token)
        self.assertEqual(st_empty, 204)

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[:, :, 0] = 200
        self.server.backend.update_preview(frame)
        st_jpg, _, jpg = self._req("/api/preview.jpg", token=self.token)
        self.assertEqual(st_jpg, 200)
        self.assertTrue(jpg.startswith(b"\xff\xd8\xff"))

    def test_suki_launcher_lookup_priority_and_release_audit(self) -> None:
        from build_release import _audit_release_dir
        from nmd3.suki_launcher import find_suki_command

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.assertIsNone(find_suki_command(root, auto_build=False))

            # Source build output is picked up when present
            src_bin = root / "nmd3_avalonia" / "bin" / "Release" / "net8.0"
            src_bin.mkdir(parents=True)
            (src_bin / "Nmd3SukiUI.exe").write_bytes(b"exe")
            cmd_src = find_suki_command(root, auto_build=False)
            self.assertIsNotNone(cmd_src)
            self.assertTrue(cmd_src[-1].endswith("Nmd3SukiUI.exe"))

            # Packaged release suki_ui/Nmd3SukiUI.exe takes highest priority
            rel_exe = root / "suki_ui" / "Nmd3SukiUI.exe"
            rel_exe.parent.mkdir(parents=True)
            rel_exe.write_bytes(b"rel")
            self.assertEqual(find_suki_command(root, auto_build=False), [str(rel_exe)])

            # Security audit rejects leaked .cs/.axaml/.pdb inside dist
            dist = root / "dist"
            (dist / "suki_ui").mkdir(parents=True)
            (dist / "suki_ui" / "Nmd3SukiUI.exe").write_bytes(b"ok")
            _audit_release_dir(dist)  # clean passes

            leak_cs = dist / "suki_ui" / "Program.cs"
            leak_cs.write_text("class P {}", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                _audit_release_dir(dist)
            leak_cs.unlink()

            leak_pdb = dist / "suki_ui" / "Nmd3SukiUI.pdb"
            leak_pdb.write_bytes(b"pdb")
            with self.assertRaises(RuntimeError):
                _audit_release_dir(dist)

    def test_auto_cleanup_preserves_ledgers_and_dashboard_endpoints(self) -> None:
        import os
        import time
        from nmd3.core.cleanup import (
            auto_prune_runtime_artifacts,
            deep_clean_screenshots_and_cache,
            get_storage_stats,
        )

        log_dir = self.base / "logs"
        (log_dir / "errors").mkdir(parents=True, exist_ok=True)
        (log_dir / "rewards").mkdir(parents=True, exist_ok=True)
        (log_dir / "old_probe_dir").mkdir(parents=True, exist_ok=True)

        # Protected ledgers MUST survive both auto-prune and deep clean
        protected = [
            log_dir / "history.json",
            log_dir / "history_report.txt",
            log_dir / "checkpoint.json",
            log_dir / "redeemed_codes.json",
            log_dir / "boss_lady_quiz_kb.json",
        ]
        for p in protected:
            p.write_text('{"keep": true}', encoding="utf-8")

        # Create 25 error shots (cap=15) and 2 loose old images + 1 stale probe folder
        old_ts = time.time() - 86400 * 5
        for i in range(25):
            f = log_dir / "errors" / f"err_{i:02d}.png"
            f.write_bytes(b"x" * 2048)
        loose = log_dir / "loose_debug.png"
        loose.write_bytes(b"y" * 4096)
        os.utime(loose, (old_ts, old_ts))
        probe_file = log_dir / "old_probe_dir" / "frame.png"
        probe_file.write_bytes(b"z" * 8192)

        # Auto-prune trims errors to 15 and removes old loose image, leaves probe dir untouched
        pruned = auto_prune_runtime_artifacts(log_dir, keep_error_shots=15)
        self.assertGreaterEqual(pruned["removed"], 11)
        self.assertEqual(len(list((log_dir / "errors").glob("*.png"))), 15)
        self.assertFalse(loose.exists())
        self.assertTrue(probe_file.exists())
        for p in protected:
            self.assertTrue(p.exists(), f"auto_prune deleted protected ledger {p.name}")

        # Dashboard stats endpoint reports storage & cleanable files accurately
        st, _, raw = self._req("/api/dashboard/stats", token=self.token)
        self.assertEqual(st, 200)
        dash = json.loads(raw.decode("utf-8"))
        self.assertGreater(dash["storage"]["cleanable_files"], 0)

        # Deep clean via API removes remaining errors + old_probe_dir while keeping all ledgers
        st_c, _, raw_c = self._req("/api/tools/clean_screenshots", method="POST", body={}, token=self.token)
        self.assertEqual(st_c, 200)
        clean_res = json.loads(raw_c.decode("utf-8"))
        self.assertGreaterEqual(clean_res["removed"], 16)
        self.assertEqual(clean_res["stats_summary"]["storage"]["cleanable_files"], 0)
        self.assertFalse((log_dir / "old_probe_dir").exists())
        for p in protected:
            self.assertTrue(p.exists(), f"deep_clean deleted protected ledger {p.name}")

        # Checkpoint reset clears today's bucket cleanly
        cp_path = log_dir / "checkpoint.json"
        gday = self.server.backend._current_game_day()
        cp_path.write_text(json.dumps({"version": 1, "days": {gday: {"mail_claim": {"status": "ok"}}}}), encoding="utf-8")
        st_r, _, raw_r = self._req("/api/tools/reset_checkpoint", method="POST", body={}, token=self.token)
        self.assertEqual(st_r, 200)
        self.assertEqual(json.loads(raw_r.decode("utf-8"))["cleared"], 1)


if __name__ == "__main__":
    unittest.main()
