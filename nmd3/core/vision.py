"""Computer vision, RapidOCR (PP-OCRv4 ONNX) primary + Windows WinRT fallback OCR, and safety guards."""

from __future__ import annotations

import atexit
from collections import OrderedDict
import hashlib
import json
import logging
import os
import re
import subprocess
import tempfile
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

logger = logging.getLogger("nmd3.vision")

ROI = Tuple[int, int, int, int]  # (x1, y1, x2, y2)


@dataclass
class TextBox:
    text: str
    score: float
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def cx(self) -> int:
        return (self.x1 + self.x2) // 2

    @property
    def cy(self) -> int:
        return (self.y1 + self.y2) // 2


def crop(img: np.ndarray, roi: Optional[ROI]) -> Tuple[np.ndarray, int, int]:
    if roi is None:
        return img, 0, 0
    h, w = img.shape[:2]
    x1 = max(0, min(w - 1, int(roi[0])))
    y1 = max(0, min(h - 1, int(roi[1])))
    x2 = max(x1 + 1, min(w, int(roi[2])))
    y2 = max(y1 + 1, min(h, int(roi[3])))
    return img[y1:y2, x1:x2], x1, y1


def imread_unicode(path: str | Path) -> Optional[np.ndarray]:
    p = Path(path)
    if not p.exists():
        return None
    data = np.fromfile(str(p), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path: str | Path, img: np.ndarray) -> bool:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ext = p.suffix or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return False
    buf.tofile(str(p))
    return True


def normalize_game_text(text: str) -> str:
    """Fix recurring WinRT OCR glyph confusions on Ninja Must Die 3's stylized Chinese font."""
    if not text:
        return ""
    replacements = [
        ("由阝件", "邮件"),
        ("由阝亻牛", "邮件"),
        ("一鍵", "一键"),
        ("剌余", "剩余"),
        ("剩舍", "剩余"),
        ("圳余", "剩余"),
        ("鼍赏", "悬赏"),
        ("是赏", "悬赏"),
        ("扫落", "扫荡"),
        ("扫满", "扫荡"),
        ("桃战", "挑战"),
        ("扫汤", "扫荡"),
        ("返 回", "返回"),
        ("确 定", "确定"),
        ("开始游蜮", "开始游戏"),
        ("极娘问答", "老板娘问答"),
        ("板娘问答", "老板娘问答"),
        ("向题", "问题"),
        ("契绚", "契约"),
        ("迸度", "进度"),
        ("铫战", "挑战"),
        ("祧战", "挑战"),
        ("隧机", "随机"),
        ("第]0", "第10"),
        ("第[0", "第10"),
        ("今夭", "今天"),
        ("明夭", "明天"),
        ("夭后", "天后"),
        ("夭", "天"),
        ("铁睡", "铁锤"),
        ("水睡", "水锤"),
        ("火睡", "火锤"),
        ("风睡", "风锤"),
        ("雷睡", "雷锤"),
        ("元素睡", "元素锤"),
        ("咸时", "戌时"),
        ("颌取", "领取"),
        ("倾取", "领取"),
        ("已颌", "已领"),
        ("己领取", "已领取"),
        ("己完成", "已完成"),
        ("己购买", "已购买"),
        ("周常挑线", "周常挑战"),
        ("神秘育店", "神秘商店"),
        ("竞忮砀", "竞技场"),
        ("竟忮砀", "竞技场"),
        ("竞忮", "竞技"),
        ("竟忮", "竞技"),
        ("竟技", "竞技"),
        ("场酷", "场跑酷"),
        ("迸阶", "进阶"),
        ("大奖顶鉴", "大奖预览"),
    ]
    out = text
    for old, new in replacements:
        if old in out:
            out = out.replace(old, new)
    # Fix Mystery Shop '9折' corner ribbon clipping the character '随' on '随机X级宝物' / '随机元素锤' / '随机石'
    out = re.sub(r"^[56789]折", "", out)
    out = re.sub(r"(?<!随)机([SABCD]级宝物|元素锤|纹石|石)", r"随机\1", out)
    return out


class RapidOcrBackend:
    """High-accuracy offline Chinese OCR backend powered by RapidOCR (PP-OCRv4 ONNX).
    Accuracy-first configuration: keeps native resolution (no downscaling), enables dilation,
    disables unnecessary 180-deg text angle classifier, and pads tiny tight ROIs to protect edge glyphs.
    """

    backend_name = "rapidocr"

    def __init__(self):
        self._engine = None
        self._lock = threading.Lock()
        self.last_failed = False

    @staticmethod
    def is_available() -> bool:
        try:
            import rapidocr_onnxruntime  # noqa: F401
            return True
        except Exception:
            return False

    def _ensure_started(self) -> None:
        if self._engine is not None:
            return
        from rapidocr_onnxruntime import RapidOCR

        logger.info("启动高精度离线中文 OCR 引擎 (RapidOCR PP-OCRv4 ONNX，实例复用)...")
        self._engine = RapidOCR(
            intra_op_num_threads=4,
            inter_op_num_threads=1,
            det_limit_side_len=1280,
            det_limit_type="max",
            det_use_dilation=True,
            det_unclip_ratio=1.7,
            use_cls=False,
            text_score=0.45,
        )
        logger.info("RapidOCR 离线 OCR 引擎就绪。")

    def recognize(self, bgr_img: np.ndarray) -> List[TextBox]:
        with self._lock:
            self.last_failed = False
            try:
                self._ensure_started()
            except Exception:
                self.last_failed = True
                raise
            if bgr_img is None or bgr_img.size == 0:
                return []
            h, w = bgr_img.shape[:2]
            pad = 0
            work = bgr_img
            # Pad tight single-line / small ROIs so DBNet never clips characters touching the ROI edge
            if min(h, w) < 48:
                pad = 8
                work = cv2.copyMakeBorder(bgr_img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)

            try:
                raw_result, _ = self._engine(work, use_det=True, use_cls=False, use_rec=True)
            except Exception as e:
                logger.warning("[OCR] RapidOCR 识别异常: %s", e)
                self.last_failed = True
                return []

            boxes: List[TextBox] = []
            for item in raw_result or []:
                if not item or len(item) < 3:
                    continue
                quad, raw_txt, score = item[0], item[1], item[2]
                txt = normalize_game_text(str(raw_txt or "").strip())
                if not txt:
                    continue
                xs = [float(pt[0]) for pt in quad]
                ys = [float(pt[1]) for pt in quad]
                x1 = max(0, min(w - 1, int(round(min(xs) - pad))))
                y1 = max(0, min(h - 1, int(round(min(ys) - pad))))
                x2 = max(x1 + 1, min(w, int(round(max(xs) - pad))))
                y2 = max(y1 + 1, min(h, int(round(max(ys) - pad))))
                try:
                    sc = float(score)
                except (TypeError, ValueError):
                    sc = 0.90
                boxes.append(TextBox(text=txt, score=sc, x1=x1, y1=y1, x2=x2, y2=y2))
            return boxes

    def close(self) -> None:
        pass


class WinOcrBackend:
    """Persistent Windows WinRT zh-Hans-CN OCR worker (automatic fallback when RapidOCR is absent)."""

    backend_name = "winrt"

    def __init__(self):
        self._worker_script = Path(__file__).resolve().parent / "win_ocr_worker.ps1"
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._tmp_dir = Path(tempfile.gettempdir()) / "nmd3_ocr_tmp"
        self._tmp_dir.mkdir(parents=True, exist_ok=True)
        self._tmp_files = [
            self._tmp_dir / f"ocr_{os.getpid()}_{id(self)}_0.bmp",
            self._tmp_dir / f"ocr_{os.getpid()}_{id(self)}_1.bmp",
        ]
        self._tmp_slot = 0
        self.last_failed = False
        self._stderr_tail: deque = deque(maxlen=20)
        atexit.register(self.close)

    def _drain_stderr(self, stream) -> None:
        # The PS worker writes full exceptions to stderr; if nobody drains
        # the pipe it fills (~64KB) and the worker blocks forever.
        try:
            for line in stream:
                self._stderr_tail.append(line.rstrip())
        except Exception:
            pass

    def _readline_timeout(self, timeout: float = 6.0) -> Optional[str]:
        assert self._proc is not None and self._proc.stdout is not None
        result: list = []
        t = threading.Thread(target=lambda: result.append(self._proc.stdout.readline()), daemon=True)
        t.start()
        t.join(timeout)
        if t.is_alive():
            return None
        return result[0] if result else ""

    def _ensure_started(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        flags = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0
        logger.info("启动 Windows 原生高速中文 OCR 引擎 (WinRT zh-Hans-CN)...")
        self._proc = subprocess.Popen(
            [
                "powershell",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(self._worker_script),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=flags,
        )
        if self._proc.stderr is not None:
            threading.Thread(target=self._drain_stderr, args=(self._proc.stderr,), daemon=True).start()
        ready_line = self._readline_timeout(timeout=15.0)
        ready = (ready_line or "").strip()
        if ready != "READY":
            err = " ".join(list(self._stderr_tail)[-3:])
            self.close()
            raise RuntimeError(f"WinOCR worker failed to start: {ready!r} {err[:200]}")
        logger.info("Windows 原生 OCR 引擎就绪。")

    def recognize(self, bgr_img: np.ndarray) -> List[TextBox]:
        with self._lock:
            self.last_failed = False
            try:
                self._ensure_started()
            except Exception:
                # No OCR at all must abort, not masquerade as "no text on
                # screen" while coordinate taps continue blind.
                self.last_failed = True
                raise
            h, w = bgr_img.shape[:2]
            scale = 1.0
            # Upscale tiny cropped ROIs so WinRT OCR reads small numbers/glyphs accurately
            if min(h, w) < 120:
                scale = 2.0
                work = cv2.resize(bgr_img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
            else:
                work = bgr_img

            # Write zero-compression BMP (~2ms vs ~70ms PNG!) into ping-pong temp slot (lossless & 1.9x faster WinRT decode!)
            ok, buf = cv2.imencode(".bmp", work)
            if not ok:
                self.last_failed = True
                return []
            tmp_file = self._tmp_files[self._tmp_slot]
            self._tmp_slot ^= 1
            tmp_file.write_bytes(buf.tobytes())

            assert self._proc is not None and self._proc.stdin and self._proc.stdout
            try:
                self._proc.stdin.write(str(tmp_file) + "\n")
                self._proc.stdin.flush()
            except Exception as e:
                logger.warning("[OCR] 写入 worker 失败，重启 worker: %s", e)
                self.last_failed = True
                self.close(force=True)
                return []
            raw_line = self._readline_timeout(timeout=6.0)
            if raw_line is None:
                # WinRT hung: kill the worker so the next call restarts it
                # instead of deadlocking the whole runner (Stop included).
                logger.warning("[OCR] 识别超时(6s)，已重启 OCR worker。")
                self.last_failed = True
                self.close(force=True)
                return []
            line = raw_line.strip()
            if not line:
                self.last_failed = True
                self.close(force=True)
                return []
            try:
                raw_items = json.loads(line)
            except json.JSONDecodeError:
                logger.warning("[OCR] worker 输出非 JSON，已重启以防帧错位。")
                self.last_failed = True
                self.close(force=True)
                return []
            if not isinstance(raw_items, list):
                logger.warning("[OCR] worker 返回错误响应(%s)，本次按失败处理(fail-closed)。", str(raw_items)[:80])
                self.last_failed = True
                return []

            boxes: List[TextBox] = []
            for item in raw_items:
                txt = normalize_game_text(str(item.get("text", "")).strip())
                if not txt:
                    continue
                boxes.append(
                    TextBox(
                        text=txt,
                        score=0.95,
                        x1=int(round(item["x1"] / scale)),
                        y1=int(round(item["y1"] / scale)),
                        x2=int(round(item["x2"] / scale)),
                        y2=int(round(item["y2"] / scale)),
                    )
                )
            return boxes

    def close(self, force: bool = False) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            if proc.poll() is None:
                if not force:
                    try:
                        if proc.stdin:
                            proc.stdin.write("QUIT\n")
                            proc.stdin.flush()
                        proc.wait(timeout=2.0)
                    except Exception:
                        pass
                if proc.poll() is None:
                    try:
                        proc.kill()
                        proc.wait(timeout=1.0)
                    except Exception:
                        pass
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass
        for f in self._tmp_files:
            try:
                if f.exists():
                    f.unlink()
            except OSError:
                pass


_SHARED_BACKEND_LOCK = threading.Lock()
_SHARED_RAPID_BACKEND: Optional[RapidOcrBackend] = None
_SHARED_WIN_BACKEND: Optional[WinOcrBackend] = None


def _get_shared_ocr_backend(preference: str = "auto"):
    """Return process-wide shared OCR backend singleton (avoids reloading ONNX models or spawning extra workers)."""
    global _SHARED_RAPID_BACKEND, _SHARED_WIN_BACKEND
    pref = str(preference or "auto").strip().lower()
    with _SHARED_BACKEND_LOCK:
        if pref != "winrt":
            if _SHARED_RAPID_BACKEND is not None:
                return _SHARED_RAPID_BACKEND
            if RapidOcrBackend.is_available():
                _SHARED_RAPID_BACKEND = RapidOcrBackend()
                return _SHARED_RAPID_BACKEND
            if pref == "rapidocr":
                logger.warning("[OCR] 未安装 rapidocr-onnxruntime，自动回退至 Windows 原生 WinRT OCR。")
        if _SHARED_WIN_BACKEND is None:
            _SHARED_WIN_BACKEND = WinOcrBackend()
        return _SHARED_WIN_BACKEND


class VisionEngine:
    """Hybrid OpenCV + shared RapidOCR (PP-OCRv4 ONNX) / WinRT fallback engine tailored for 1280x720 NMD3."""

    def __init__(self, templates_dir: str | Path | None = None, ocr_backend: str = "auto"):
        self.templates_dir = Path(templates_dir) if templates_dir else None
        self.ocr_backend_pref = str(ocr_backend or "auto").strip().lower()
        self._template_cache: dict[str, np.ndarray] = {}
        self._ocr_backend = None
        self._ocr_cache: "OrderedDict[Tuple[Tuple[int, ...], bytes, Optional[ROI]], List[TextBox]]" = OrderedDict()
        self._ocr_cache_max: int = 24
        self.last_ocr_failed: bool = False

    def _get_ocr_backend(self):
        if self._ocr_backend is None:
            self._ocr_backend = _get_shared_ocr_backend(self.ocr_backend_pref)
        return self._ocr_backend

    @property
    def active_ocr_name(self) -> str:
        return str(getattr(self._get_ocr_backend(), "backend_name", "unknown"))

    def close(self) -> None:
        """Clear per-engine caches (shared process-wide OCR singletons stay reusable across runs)."""
        self._ocr_cache.clear()

    def _frame_sig(self, sub: np.ndarray) -> bytes:
        # Step-2 sampling: catches small digit/button changes without hashing every pixel
        return hashlib.blake2b(np.ascontiguousarray(sub[::2, ::2]), digest_size=16).digest()

    def _slice_boxes_for_roi(self, boxes: List[TextBox], roi: ROI) -> List[TextBox]:
        x1, y1, x2, y2 = roi
        out: List[TextBox] = []
        for b in boxes:
            # Match by center inside ROI OR substantial overlap (>=40% of box area)
            # so wide merged boxes (e.g. "¥30 购买" or "60勾玉 兑换") crossing ROI boundaries are never dropped!
            if x1 <= b.cx <= x2 and y1 <= b.cy <= y2:
                out.append(b)
                continue
            ix1 = max(x1, b.x1)
            iy1 = max(y1, b.y1)
            ix2 = min(x2, b.x2)
            iy2 = min(y2, b.y2)
            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2 - ix1) * (iy2 - iy1)
                area = max(1, (b.x2 - b.x1) * (b.y2 - b.y1))
                if inter * 5 >= area * 2:
                    out.append(b)
        return out

    def ocr(self, img: np.ndarray, roi: Optional[ROI] = None, min_score: float = 0.45) -> List[TextBox]:
        """Run OCR on a tight ROI (or full image when roi=None); coordinates returned in canonical 1280x720 space."""
        roi_key: Optional[ROI] = tuple(int(v) for v in roi) if roi is not None else None
        sub, ox, oy = crop(img, roi_key)
        sig = self._frame_sig(sub)
        cache_key = (img.shape, sig, roi_key)
        cached = self._ocr_cache.get(cache_key)
        if cached is not None:
            self._ocr_cache.move_to_end(cache_key)
            self.last_ocr_failed = False
            return [b for b in cached if b.score >= min_score]

        backend = self._get_ocr_backend()
        # Fast-path for RapidOCR (which runs full native 1280x720 resolution without downscaling):
        # if full-frame OCR is already cached for this exact frame and sliced boxes are found (or ROI is large),
        # slice directly from the full-frame cache in ~0.01ms instead of running another ~0.5s ONNX inference.
        # On empty slices of tight/medium ROIs (<200x100), fall through to cropped OCR so edge/merged
        # price or guard text (e.g. "¥30", "60勾玉") is NEVER silently missed!
        if roi_key is not None and getattr(backend, "backend_name", "") == "rapidocr":
            full_sig = self._frame_sig(img)
            full_cached = self._ocr_cache.get((img.shape, full_sig, None))
            if full_cached is not None:
                self._ocr_cache.move_to_end((img.shape, full_sig, None))
                sliced = self._slice_boxes_for_roi(full_cached, roi_key)
                roi_h, roi_w = sub.shape[:2]
                if sliced or (roi_w >= 200 and roi_h >= 100):
                    self.last_ocr_failed = False
                    self._ocr_cache[cache_key] = list(sliced)
                    if len(self._ocr_cache) > self._ocr_cache_max:
                        self._ocr_cache.popitem(last=False)
                    return [b for b in sliced if b.score >= min_score]

        raw_boxes = backend.recognize(sub)
        self.last_ocr_failed = bool(getattr(backend, "last_failed", False))
        boxes = [
            TextBox(b.text, b.score, b.x1 + ox, b.y1 + oy, b.x2 + ox, b.y2 + oy)
            for b in raw_boxes
        ]
        if not self.last_ocr_failed:  # never cache a failure as "no text"
            self._ocr_cache[cache_key] = list(boxes)
            if len(self._ocr_cache) > self._ocr_cache_max:
                self._ocr_cache.popitem(last=False)
        return [b for b in boxes if b.score >= min_score]

    def ocr_multi_roi(self, img: np.ndarray, rois: Sequence[ROI], min_score: float = 0.45) -> List[TextBox]:
        """Scan multiple tight UI ROIs; on RapidOCR, warm 1 full-frame pass (~0.9s) and slice all ROIs in 0.01ms!"""
        backend = self._get_ocr_backend()
        if len(rois) >= 2 and getattr(backend, "backend_name", "") == "rapidocr":
            full_boxes = self.ocr(img, roi=None, min_score=min_score)
            if self.last_ocr_failed:
                return []
            out: List[TextBox] = []
            seen: set[tuple] = set()
            for r in rois:
                for b in self._slice_boxes_for_roi(full_boxes, tuple(int(v) for v in r)):
                    bk = (b.text, b.x1, b.y1, b.x2, b.y2)
                    if bk not in seen:
                        seen.add(bk)
                        out.append(b)
            self.last_ocr_failed = False
            return out
        out = []
        any_failed = False
        for r in rois:
            out.extend(self.ocr(img, roi=r, min_score=min_score))
            if self.last_ocr_failed:
                any_failed = True
        self.last_ocr_failed = any_failed
        return out

    def read_text_zones(self, img: np.ndarray, rois: Sequence[ROI], min_score: float = 0.45) -> str:
        """Read concatenated text across multiple tight UI ROIs without scanning dense irrelevant regions."""
        boxes = self.ocr_multi_roi(img, rois, min_score=min_score)
        return " ".join(b.text for b in boxes)

    def find_text(
        self,
        img: np.ndarray,
        keywords: str | Sequence[str],
        roi: Optional[ROI] = None,
        exact: bool = False,
        min_score: float = 0.45,
    ) -> Optional[TextBox]:
        if isinstance(keywords, str):
            keywords = [keywords]
        boxes = self.ocr(img, roi=roi, min_score=min_score)
        # Negated action labels must not match the bare action word:
        # 已领取 / 不可领取 / 取消准备 are NOT 领取 / 可领取 / 准备 buttons.
        # A keyword that itself carries the negation (已领取, 取消, 不可…)
        # is an explicit state search and is never filtered.
        neg_markers = ("取消", "不可", "不能", "无法", "已", "不", "未", "尚", "暂")

        def _is_negated(text: str, kw: str) -> bool:
            if any(m in kw for m in neg_markers):
                return False
            start = 0
            while True:
                i = text.find(kw, start)
                if i < 0:
                    return True  # every occurrence was negated
                if not text[:i].endswith(neg_markers):
                    return False
                start = i + 1

        # Prefer exact text, then higher OCR score (not first-in-OCR-order,
        # which could return a low-confidence / negated box seen earlier).
        best: Optional[TextBox] = None
        best_key: Optional[tuple] = None
        for box in boxes:
            for kw_idx, kw in enumerate(keywords):
                if not kw:
                    continue
                if exact:
                    if box.text != kw:
                        continue
                elif kw not in box.text or _is_negated(box.text, kw):
                    continue
                key = (box.text == kw, box.score, -len(box.text), -kw_idx)
                if best_key is None or key > best_key:
                    best, best_key = box, key
        return best

    def find_all_text(
        self,
        img: np.ndarray,
        keywords: str | Sequence[str],
        roi: Optional[ROI] = None,
        min_score: float = 0.45,
    ) -> List[TextBox]:
        if isinstance(keywords, str):
            keywords = [keywords]
        out: List[TextBox] = []
        for box in self.ocr(img, roi=roi, min_score=min_score):
            if any(kw in box.text for kw in keywords):
                out.append(box)
        return out

    def has_text(self, img: np.ndarray, keywords: str | Sequence[str], roi: Optional[ROI] = None) -> bool:
        return self.find_text(img, keywords, roi=roi) is not None

    def read_text_concat(self, img: np.ndarray, roi: Optional[ROI] = None) -> str:
        boxes = self.ocr(img, roi=roi)
        return " ".join(b.text for b in boxes)

    def read_framed_int(self, img: np.ndarray, roi: ROI) -> Optional[int]:
        """Read single-digit (0..9) or multi-digit white UI integer via high-contrast framed canvas.
        Solves Windows WinRT zh-Hans-CN OCR ignoring isolated 1-character digits ('0'..'9')!
        """
        sub, _, _ = crop(img, roi)
        if sub.size == 0:
            return None
        hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
        mask = ((hsv[:, :, 2] >= 185) & (hsv[:, :, 1] <= 55)).astype(np.uint8) * 255
        ys, xs = np.where(mask > 0)
        if len(xs) < 4:
            return None
        crop_m = mask[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
        if crop_m.shape[0] < 6 or crop_m.shape[1] < 3:
            return None
        scale = 44.0 / max(1, crop_m.shape[0])
        new_w = max(8, min(220, int(round(crop_m.shape[1] * scale))))
        crop_r = cv2.resize(crop_m, (new_w, 44), interpolation=cv2.INTER_CUBIC)
        inv_r = cv2.bitwise_not(cv2.cvtColor(crop_r, cv2.COLOR_GRAY2BGR))
        canvas = np.full((100, 185 + new_w + 135, 3), 255, dtype=np.uint8)
        cv2.putText(canvas, "COUNT:", (18, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (0, 0, 0), 3, cv2.LINE_AA)
        canvas[28:72, 180 : 180 + new_w] = inv_r
        cv2.putText(canvas, "END", (180 + new_w + 28, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (0, 0, 0), 3, cv2.LINE_AA)
        txt = " ".join(b.text for b in self._get_ocr_backend().recognize(canvas))
        m = re.search(r"COUNT\s*[:：]?\s*(\d+)", txt, flags=re.IGNORECASE)
        if not m:
            m = re.search(r"(\d+)", txt)
        if not m:
            return None
        try:
            return int(m.group(1))
        except ValueError:
            return None

    def read_rice_balls(self, img: np.ndarray, on_prep_screen: bool = False) -> Optional[int]:
        """Read current 饭团 integer count reliably on Home (756,22,822,54) or Arena Prep (878,28,932,60)."""
        roi = (878, 28, 932, 60) if on_prep_screen else (756, 22, 822, 54)
        val = self.read_framed_int(img, roi)
        if val is not None and 0 <= val <= 999:
            return val
        if not on_prep_screen:
            res = self.read_home_resources(img)
            raw = res.get("饭团", "")
            if raw.isdigit():
                return int(raw)
        return None

    def read_home_resources(self, img: np.ndarray) -> dict[str, str]:
        """Read top-bar 饭团 / 忍币 / 勾玉 from the Home screen for before/after audit proof."""
        res: dict[str, str] = {}
        # Verified coordinates on 1280x720 Home screen:
        # 饭团 number: (735, 16, 815, 64), 忍币: (870, 16, 975, 64), 勾玉: (1022, 20, 1104, 58)
        for name, roi, white_first in (
            ("饭团", (735, 16, 815, 64), False),
            ("忍币", (870, 16, 975, 64), False),
            ("勾玉", (1022, 20, 1104, 58), True),
        ):
            sub, _, _ = crop(img, roi)
            if sub.size == 0:
                continue
            val: Optional[str] = None
            modes = ("white", "raw") if white_first else ("raw", "white")
            for mode in modes:
                if mode == "white":
                    big = cv2.resize(sub, (0, 0), fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
                    hsv = cv2.cvtColor(big, cv2.COLOR_BGR2HSV)
                    wm = ((hsv[:, :, 2] >= 195) & (hsv[:, :, 1] <= 70)).astype(np.uint8) * 255
                    padded = cv2.copyMakeBorder(
                        cv2.cvtColor(255 - wm, cv2.COLOR_GRAY2BGR),
                        20,
                        20,
                        30,
                        30,
                        cv2.BORDER_CONSTANT,
                        value=(255, 255, 255),
                    )
                else:
                    big = cv2.resize(sub, (0, 0), fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
                    padded = cv2.copyMakeBorder(big, 24, 24, 36, 36, cv2.BORDER_CONSTANT, value=(20, 20, 20))
                txt = " ".join(b.text for b in self._get_ocr_backend().recognize(padded))
                m = re.search(r"(\d+(?:\.\d+)?万?)", txt)
                if m:
                    val = m.group(1)
                    break
            if not val and name == "饭团":
                rb = self.read_framed_int(img, (756, 22, 822, 54))
                if rb is not None and 0 <= rb <= 999:
                    val = str(rb)
            if val:
                res[name] = val
        return res

    # ---------- Template matching ----------

    def _load_template(self, name: str) -> Optional[np.ndarray]:
        if name in self._template_cache:
            return self._template_cache[name]
        if self.templates_dir is None:
            return None
        path = self.templates_dir / (name if name.endswith(".png") else f"{name}.png")
        tpl = imread_unicode(path)
        if tpl is None:
            # 仓库里部分模板以 base64 文本存放（.png.b64，如家族战宝箱、
            # 悬赏大厅标题），无 PNG 时解码加载，行为与 PNG 一致。
            b64_path = path.with_suffix(".png.b64")
            if b64_path.exists():
                import base64

                try:
                    raw = base64.b64decode(b64_path.read_text(encoding="utf-8"))
                    tpl = cv2.imdecode(
                        np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                except Exception:
                    logger.warning("[vision] 模板 b64 解码失败: %s", b64_path.name)
                    tpl = None
        if tpl is not None:
            self._template_cache[name] = tpl
        return tpl

    def match_template(
        self,
        img: np.ndarray,
        template_name: str,
        roi: Optional[ROI] = None,
        threshold: float = 0.80,
    ) -> Optional[Tuple[int, int, float]]:
        tpl = self._load_template(template_name)
        if tpl is None:
            return None
        sub, ox, oy = crop(img, roi)
        th, tw = tpl.shape[:2]
        sh, sw = sub.shape[:2]
        if sh < th or sw < tw:
            return None
        res = cv2.matchTemplate(sub, tpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val >= threshold:
            cx = ox + max_loc[0] + tw // 2
            cy = oy + max_loc[1] + th // 2
            return cx, cy, float(max_val)
        return None

    # ---------- Color & Safety Visual Detectors ----------

    @staticmethod
    def has_jade_icon(img: np.ndarray, roi: ROI, min_pixels: int = 85) -> bool:
        """Detect the signature bright emerald-green 勾玉 currency icon inside ROI."""
        sub, _, _ = crop(img, roi)
        hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([58, 105, 110]), np.array([92, 255, 255]))
        green_pixels = int(cv2.countNonZero(mask))
        return green_pixels >= min_pixels

    def has_red_dot_badge(self, img: np.ndarray, roi: ROI, threshold: float = 0.60) -> bool:
        """Detect the signature white-ringed orange-red notification badge (zero false positives on red icons!)."""
        if self.match_template(img, "icon_red_dot", roi=roi, threshold=threshold):
            return True
        return False

    @staticmethod
    def has_red_dot(img: np.ndarray, roi: ROI, min_pixels: int = 35) -> bool:
        """Detect red notification badge inside ROI."""
        sub, _, _ = crop(img, roi)
        hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
        m1 = cv2.inRange(hsv, np.array([0, 165, 150]), np.array([10, 255, 255]))
        m2 = cv2.inRange(hsv, np.array([170, 165, 150]), np.array([179, 255, 255]))
        red_pixels = int(cv2.countNonZero(cv2.bitwise_or(m1, m2)))
        return red_pixels >= min_pixels

    @staticmethod
    def has_orange_send_arrow(img: np.ndarray, roi: ROI, min_pixels: int = 80) -> bool:
        """Detect the bright saturated orange-red arrow on an unsent friend rice ball icon."""
        sub, _, _ = crop(img, roi)
        hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([5, 210, 210]), np.array([18, 255, 255]))
        return int(cv2.countNonZero(mask)) >= min_pixels

    @staticmethod
    def mean_brightness(img: np.ndarray, roi: ROI) -> float:
        sub, _, _ = crop(img, roi)
        gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
        return float(gray.mean())

    @staticmethod
    def screen_diff(img1: np.ndarray, img2: np.ndarray, roi: Optional[ROI] = None) -> float:
        s1, _, _ = crop(img1, roi)
        s2, _, _ = crop(img2, roi)
        if s1.shape != s2.shape:
            return 255.0
        return float(cv2.absdiff(s1, s2).mean())

    def has_longyu_icon(self, img: np.ndarray, roi: ROI, check_gold_pixels: bool = False) -> bool:
        """Detect the golden-yellow 龙玉 (1:1 RMB) icon via template matching and optional gold-pixel guard."""
        if self.match_template(img, "icon_longyu", roi=roi, threshold=0.68):
            return True
        if self.match_template(img, "icon_longyu_small", roi=roi, threshold=0.68):
            return True
        if check_gold_pixels:
            sub, _, _ = crop(img, roi)
            hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
            gold = cv2.inRange(hsv, np.array([15, 115, 175]), np.array([34, 255, 255]))
            if int(cv2.countNonZero(gold)) >= 120:
                return True
        return False

    @staticmethod
    def _has_rmb_price_text(txt: str) -> bool:
        """Detect RMB currency markers ('¥', '￥', '6元', '充值', '首充', '龙玉') WITHOUT false-matching '随机元素锤'."""
        if any(sym in txt for sym in ("¥", "￥", "充值", "首充", "龙玉")):
            return True
        return re.search(r"\d+\s*元|元\s*购", txt) is not None

    def has_rmb_symbol(self, img: np.ndarray, roi: Optional[ROI] = None) -> bool:
        txt = self.read_text_concat(img, roi=roi)
        if self.last_ocr_failed:
            return True  # OCR down != no RMB price; fail closed like has_paid_currency
        return self._has_rmb_price_text(txt)

    def has_paid_currency(self, img: np.ndarray, roi: ROI, is_price_strip: bool = False) -> bool:
        """Unified hard guard: True if ROI shows 勾玉, 龙玉 (1:1 RMB), or ¥ RMB."""
        if self.has_jade_icon(img, roi, min_pixels=70):
            return True
        if self.has_longyu_icon(img, roi, check_gold_pixels=is_price_strip):
            return True
        txt = self.read_text_concat(img, roi=roi)
        if self.last_ocr_failed:
            return True  # OCR down != safe; fail closed
        if self._has_rmb_price_text(txt) or "勾玉" in txt:
            return True
        return False

    def is_safe_non_jade_roi(self, img: np.ndarray, roi: ROI, strict_no_jade: bool = True) -> bool:
        """Hard safety check: returns False if ROI contains 勾玉, 龙玉 (1:1 RMB), or RMB price."""
        # Same 70px threshold as has_paid_currency (default 85 missed small
        # jade icons that the paid-currency guard would have blocked).
        if strict_no_jade and self.has_jade_icon(img, roi, min_pixels=70):
            return False
        if self.has_longyu_icon(img, roi, check_gold_pixels=False):
            return False
        txt = self.read_text_concat(img, roi=roi)
        if self.last_ocr_failed:
            return False  # OCR down != safe; fail closed
        if self._has_rmb_price_text(txt):
            return False
        if strict_no_jade and "勾玉" in txt:
            return False
        return True

    def find_close_x_button(
        self,
        img: np.ndarray,
        roi: ROI = (820, 40, 1255, 250),
        threshold: float = 0.54,
    ) -> Optional[Tuple[int, int]]:
        """Visually locate a modal/ad top-right '×' close button (both dark-on-light and light-on-dark)."""
        if img is None or img.size == 0:
            return None
        h, w = img.shape[:2]
        ox, oy = max(0, int(roi[0])), max(0, int(roi[1]))
        x2, y2 = min(w, int(roi[2])), min(h, int(roi[3]))
        crop = img[oy:y2, ox:x2]
        if crop.shape[0] < 36 or crop.shape[1] < 36:
            return None
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        best_score = 0.0
        best_xy: Optional[Tuple[int, int]] = None
        for sz in (28, 36, 46, 56):
            if crop.shape[0] <= sz or crop.shape[1] <= sz:
                continue
            tmpl = np.zeros((sz, sz), dtype=np.uint8)
            pad = max(4, sz // 6)
            thick = max(3, sz // 8)
            cv2.line(tmpl, (pad, pad), (sz - 1 - pad, sz - 1 - pad), 255, thick)
            cv2.line(tmpl, (sz - 1 - pad, pad), (pad, sz - 1 - pad), 255, thick)
            # |TM_CCOEFF_NORMED| is sign-invariant: catches both dark X on white and bright/translucent X on dark/red!
            res = cv2.matchTemplate(gray, tmpl, cv2.TM_CCOEFF_NORMED)
            min_v, max_v, min_loc, max_loc = cv2.minMaxLoc(res)
            if abs(max_v) >= abs(min_v):
                sc, loc = float(abs(max_v)), max_loc
            else:
                sc, loc = float(abs(min_v)), min_loc
            if sc > best_score:
                best_score = sc
                best_xy = (ox + loc[0] + sz // 2, oy + loc[1] + sz // 2)
        if best_xy is not None and best_score >= threshold:
            return best_xy
        return None
