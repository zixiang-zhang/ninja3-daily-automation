"""黄金截图回归：关键页面截图存仓库，离线重跑识别。

游戏更新/OCR 抽风/模板失效时，不用等实机挂了才知道——
这里先红。新增截图用 scripts/add_golden.py。
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))
GOLDEN_DIR = BASE_DIR / "tests" / "golden"

from nmd3.core.navigator import GameNavigator
from nmd3.core.vision import RapidOcrBackend, VisionEngine

# 无可用 OCR 后端（非 Windows 且未装 RapidOCR）时跳过，不假装通过
pytestmark = pytest.mark.skipif(
    not RapidOcrBackend.is_available()
    and sys.platform != "win32",
    reason="no OCR backend available")
from nmd3.tasks.assembly import BountyDailyTask


def _load_cases():
    manifest = json.loads((GOLDEN_DIR / "manifest.json").read_text(encoding="utf-8"))
    return manifest["cases"]


def _load_image(case) -> np.ndarray:
    raw = base64.b64decode((GOLDEN_DIR / case["file"]).read_text(encoding="utf-8"))
    img = cv2.imdecode(np.frombuffer(raw, dtype="uint8"), cv2.IMREAD_COLOR)
    assert img is not None, case["file"]
    return img


@pytest.mark.parametrize("case", _load_cases(), ids=lambda c: c["name"])
def test_golden_bounty_hall_recognition(case):
    img = _load_image(case)
    assert img.shape[1] == 1280 and img.shape[0] == 720
    vision = VisionEngine(BASE_DIR / "assets" / "templates")
    task = object.__new__(BountyDailyTask)
    task.nav = SimpleNamespace(vision=vision)
    assert task._is_bounty_hall(img) is case["expect"]["bounty_hall"], case["name"]
    expected_page = case["expect"].get("page")
    if expected_page:
        nav = object.__new__(GameNavigator)
        nav.vision = vision
        nav.cfg = {}
        nav.safety = {}
        assert nav.detect_page(img) == expected_page, case["name"]
