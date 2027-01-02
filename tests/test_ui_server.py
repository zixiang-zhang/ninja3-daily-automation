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


if __name__ == "__main__":
    unittest.main()
