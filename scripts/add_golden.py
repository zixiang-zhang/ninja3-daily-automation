"""把关键页面截图加进黄金回归集。

用法:
    python scripts/add_golden.py 截图.png --name bounty_hall --bounty-hall true
截图会压成 JPEG base64 存 tests/golden/（仓库推送只收文本），
并在 manifest.json 登记预期识别结果。
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import cv2

BASE_DIR = Path(__file__).resolve().parents[1]
GOLDEN_DIR = BASE_DIR / "tests" / "golden"


def main() -> int:
    parser = argparse.ArgumentParser(description="添加黄金截图")
    parser.add_argument("image", help="1280x720 游戏截图路径")
    parser.add_argument("--name", required=True, help="用例名，如 bounty_hall")
    parser.add_argument("--bounty-hall", choices=["true", "false"], required=True,
                        help="这张图是否应被识别为悬赏大厅")
    parser.add_argument("--note", default="", help="备注")
    args = parser.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        print(f"读不到图片: {args.image}")
        return 1
    if img.shape[1] != 1280 or img.shape[0] != 720:
        print(f"警告: 截图 {img.shape[1]}x{img.shape[0]}，已缩放到 1280x720")
        img = cv2.resize(img, (1280, 720))
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        print("JPEG 编码失败")
        return 1
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    filename = f"{args.name}.jpg.b64"
    (GOLDEN_DIR / filename).write_text(
        base64.b64encode(buf.tobytes()).decode(), encoding="utf-8")
    manifest_path = GOLDEN_DIR / "manifest.json"
    manifest = (json.loads(manifest_path.read_text(encoding="utf-8"))
                if manifest_path.exists() else {"cases": []})
    manifest["cases"] = [c for c in manifest["cases"] if c["name"] != args.name]
    manifest["cases"].append({
        "name": args.name, "file": filename,
        "expect": {"bounty_hall": args.bounty_hall == "true"},
        "note": args.note,
    })
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已添加黄金截图 {args.name}（{len(buf)} 字节 JPEG）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
