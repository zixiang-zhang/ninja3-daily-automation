"""Online gift-code fetcher (BWIKI Semantic MediaWiki API + custom URL + built-in permanent codes)
and persistent local deduplication ledger for Ninja Must Die 3."""

from __future__ import annotations

import json
import logging
import re
import socket
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("nmd3.gift_codes")

BWIKI_API_BASE = "https://wiki.biligame.com/nmd3/api.php"
HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "zh-CN,zh;q=0.9",
}

# Active official long-term codes (verified live; tried once per account, then recorded in ledger)
BUILTIN_PERMANENT_CODES: List[Tuple[str, str]] = [
    ("忍3B站高能常伴", "长期"),
    ("忍3快手精彩拥有", "长期"),
    ("忍3小红书欢乐种草屋", "长期"),
    ("忍3抖音爆梗连击", "长期"),
    ("忍3公众号情报全知道", "长期"),
]


@dataclass
class GiftCodeEntry:
    code: str
    tag: str = "通用"
    source: str = "bwiki"
    published_date: str = ""
    expire_ts: int = 0


MAX_HTTP_BYTES = 2 * 1024 * 1024
MAX_CANDIDATE_CODES = 100
# Real codes are Chinese / ASCII alphanumerics (e.g. 忍3B站高能常伴, ut26nbww).
# Anything else (shell metachars, whitespace, punctuation soup) is rejected
# before it can reach `adb shell input text`.
_CODE_RE = re.compile(r"^[0-9A-Za-z\u4e00-\u9fff_-]{2,40}$")


def is_valid_gift_code(code: str) -> bool:
    return bool(_CODE_RE.match((code or "").strip()))


def _http_get_text(url: str, timeout: float = 12.0) -> str:
    req = urllib.request.Request(url, headers=HTTP_HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read(MAX_HTTP_BYTES + 1)[:MAX_HTTP_BYTES].decode("utf-8", errors="replace")


def parse_bwiki_ask_json(data: Dict[str, Any], source: str = "bwiki") -> List[GiftCodeEntry]:
    """Parse Semantic MediaWiki `action=ask` JSON response from wiki.biligame.com/nmd3/api.php."""
    results = data.get("query", {}).get("results")
    if not isinstance(results, dict):
        return []

    entries: List[GiftCodeEntry] = []
    seen: set[str] = set()
    for page_title, item in results.items():
        if not isinstance(item, dict):
            continue
        po = item.get("printouts") or {}
        # Prefer explicit `兑换码` printout (preserves lowercase ASCII like ut26nbww); fallback to page_title
        raw_codes = po.get("兑换码") or []
        code = str(raw_codes[0]).strip() if raw_codes else str(page_title).strip()
        # Strip accidental wiki suffix like （兑换码）
        code = re.sub(r"[（(]兑换码[）)]$", "", code).strip()
        if not is_valid_gift_code(code) or code in seen:
            continue
        seen.add(code)

        raw_tags = po.get("标签") or []
        tag = str(raw_tags[0]).strip() if raw_tags else "BWIKI"

        raw_dates = po.get("时间") or []
        pub_date = str(raw_dates[0]).strip() if raw_dates else ""

        raw_exp = po.get("过期时间戳") or []
        exp_ts = 0
        if raw_exp:
            try:
                exp_ts = int(str(raw_exp[0]).strip())
            except ValueError:
                exp_ts = 0

        entries.append(
            GiftCodeEntry(
                code=code,
                tag=tag,
                source=source,
                published_date=pub_date,
                expire_ts=exp_ts,
            )
        )
    return entries


def parse_bwiki_usable_html(html: str, source: str = "bwiki_html") -> List[GiftCodeEntry]:
    """Fallback parser: extract codes from the 2nd `<div class="resp-tab-content">` ('可用' tab) of BWIKI 兑换码."""
    parts = html.split('<div class="resp-tab-content"')
    if len(parts) < 3:
        return []
    usable_block = parts[2]
    # Each row has: <span ...>标签</span>...<font class="BOX-zt">CODE</font>
    pattern = re.compile(
        r"<span[^>]*>([^<]{1,8})</span>.*?<font\s+class=\"BOX-zt\">([^<]+)</font>",
        re.DOTALL,
    )
    entries: List[GiftCodeEntry] = []
    seen: set[str] = set()
    for tag, raw_code in pattern.findall(usable_block):
        code = re.sub(r"[（(]兑换码[）)]$", "", raw_code.strip()).strip()
        if not is_valid_gift_code(code) or code in seen:
            continue
        seen.add(code)
        entries.append(GiftCodeEntry(code=code, tag=tag.strip() or "可用", source=source))
    return entries


def _is_bwiki_retryable(exc: Exception) -> bool:
    """Transient transport failures only. Never bypass certificate or HTTP access checks."""
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in (408, 500, 502, 503, 504) and not (exc.headers and exc.headers.get("Retry-After"))
    reason = getattr(exc, "reason", exc)
    if isinstance(reason, (ssl.SSLCertVerificationError, ssl.CertificateError)):
        return False
    return isinstance(exc, (urllib.error.URLError, TimeoutError, ConnectionError, socket.timeout, OSError))


def _fetch_bwiki_with_status(
    timeout: float = 6.0,
    grace_hours: int = 24,
    now_ts: Optional[float] = None,
) -> Tuple[List[GiftCodeEntry], bool]:
    """Read BWIKI over the existing network, with one shared retry per scan.

    A healthy request is not repeated. A partial result remains usable, but must
    not mark today's scan complete if a second query could not be checked.
    No system DNS, proxies, SSL settings, or other HTTP clients are changed.
    """
    now = time.time() if now_ts is None else now_ts
    cutoff_bj = int(now) + 28800 - max(0, grace_hours) * 3600
    request_timeout = min(6.0, max(0.5, float(timeout)))
    retry_available = True

    def get_json(url: str, label: str):
        nonlocal retry_available
        while True:
            try:
                return json.loads(_http_get_text(url, timeout=request_timeout))
            except Exception as exc:
                if retry_available and _is_bwiki_retryable(exc):
                    retry_available = False
                    logger.warning("[兑换码] BWIKI %s 暂时连接失败(%s)，0.8秒后仅重试一次。", label, exc)
                    time.sleep(0.8)
                    continue
                raise

    queries = [
        f"[[分类:兑换码]][[过期时间戳::>{cutoff_bj}]]|?标签|?兑换码|?时间|?过期时间戳|sort=时间|order=desc|limit=50",
        "[[分类:兑换码]][[分类:可用]]|?标签|?兑换码|?时间|?过期时间戳|sort=时间|order=desc|limit=50",
    ]
    merged: List[GiftCodeEntry] = []
    seen: set[str] = set()
    ask_successes = 0

    for q in queries:
        url = f"{BWIKI_API_BASE}?action=ask&format=json&query={urllib.parse.quote(q)}"
        try:
            obj = get_json(url, "ask")
            if not isinstance(obj, dict) or not isinstance(obj.get("query", {}).get("results"), dict):
                logger.warning("[兑换码] BWIKI ask 返回格式未核验。")
                continue
            ask_successes += 1
            for entry in parse_bwiki_ask_json(obj, source="bwiki"):
                if entry.expire_ts and entry.expire_ts <= cutoff_bj:
                    continue
                if entry.code not in seen:
                    seen.add(entry.code)
                    merged.append(entry)
        except Exception as exc:
            logger.warning("[兑换码] BWIKI ask 接口拉取失败: %s", exc)
            if isinstance(exc, (urllib.error.URLError, TimeoutError, ConnectionError, socket.timeout, OSError)):
                logger.warning("[兑换码] BWIKI 网络暂不可达，保留已获取码及本地台账，下轮再试。")
                return merged, False

    if ask_successes == len(queries):
        return merged, True
    if ask_successes:
        return merged, False

    # Only if both ASK responses lacked a verified format, try the official HTML usable tab.
    try:
        url = (f"{BWIKI_API_BASE}?action=parse&page={urllib.parse.quote('兑换码')}"
               "&prop=text&format=json")
        obj = get_json(url, "HTML")
        html = obj.get("parse", {}).get("text", {}).get("*", "")
        for entry in parse_bwiki_usable_html(html, source="bwiki_html"):
            if entry.code not in seen:
                seen.add(entry.code)
                merged.append(entry)
        return merged, bool(merged)
    except Exception as exc:
        logger.warning("[兑换码] BWIKI HTML 备用解析失败: %s", exc)
        return merged, False


def fetch_bwiki_gift_codes(
    timeout: float = 6.0,
    grace_hours: int = 24,
    now_ts: Optional[float] = None,
) -> List[GiftCodeEntry]:
    """Backward-compatible list-only helper for callers that do not need scan status."""
    entries, _ = _fetch_bwiki_with_status(timeout, grace_hours, now_ts)
    return entries


def parse_custom_codes_payload(text: str, source: str = "custom_url") -> List[GiftCodeEntry]:
    """Parse user-configured custom URL response (JSON list, JSON {'codes': [...]}, or plain-text lines)."""
    stripped = (text or "").strip()
    if not stripped:
        return []

    raw_items: List[str] = []
    if stripped.startswith("[") or stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, list):
                for item in obj:
                    if isinstance(item, str):
                        raw_items.append(item)
                    elif isinstance(item, dict) and item.get("code"):
                        raw_items.append(str(item["code"]))
            elif isinstance(obj, dict):
                arr = obj.get("codes") or obj.get("data") or obj.get("list") or []
                if isinstance(arr, list):
                    for item in arr:
                        if isinstance(item, str):
                            raw_items.append(item)
                        elif isinstance(item, dict) and item.get("code"):
                            raw_items.append(str(item["code"]))
        except Exception:
            raw_items = []

    if not raw_items:
        for line in stripped.splitlines():
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("//"):
                continue
            # Allow inline comments after # or whitespace-separated tag
            line = re.split(r"\s+#", line, maxsplit=1)[0].strip()
            for part in re.split(r"[,，;；]+", line):
                c = part.strip()
                if c:
                    raw_items.append(c)

    entries: List[GiftCodeEntry] = []
    seen: set[str] = set()
    for c in raw_items[:MAX_CANDIDATE_CODES]:
        if is_valid_gift_code(c) and c not in seen:
            seen.add(c)
            entries.append(GiftCodeEntry(code=c, tag="自定义源", source=source))
    return entries


def fetch_custom_url_codes(url: str, timeout: float = 12.0) -> List[GiftCodeEntry]:
    url = (url or "").strip()
    # Plain http lets anyone on the path inject codes; allow it only for strict loopback hosts.
    parsed = urllib.parse.urlparse(url) if url else None
    scheme = (parsed.scheme or "").lower() if parsed else ""
    host = (parsed.hostname or "").lower() if parsed else ""
    allowed = bool(parsed and (scheme == "https" or (scheme == "http" and host in ("127.0.0.1", "localhost", "::1"))))
    if not url or not allowed:
        if url:
            logger.warning("[兑换码] 自定义源必须是 https（或本机地址），已忽略: %s", url)
        return []
    try:
        raw = _http_get_text(url, timeout=timeout)
        return parse_custom_codes_payload(raw, source="custom_url")
    except Exception as e:
        logger.warning("[兑换码] 自定义源拉取失败 (%s): %s", url, e)
        return []


def collect_candidate_codes(
    manual_codes: List[str],
    auto_fetch: bool = True,
    custom_url: str = "",
    include_permanent: bool = True,
    timeout: float = 12.0,
) -> Tuple[List[GiftCodeEntry], Dict[str, int]]:
    """Collect deduplicated candidate codes from manual list + BWIKI + custom URL + built-in permanent codes."""
    merged: List[GiftCodeEntry] = []
    seen: set[str] = set()
    stats = {"manual": 0, "bwiki": 0, "custom_url": 0, "builtin": 0}

    def _add(entry: GiftCodeEntry, key: str) -> None:
        c = entry.code.strip()
        if not is_valid_gift_code(c) or c in seen or len(merged) >= MAX_CANDIDATE_CODES:
            if c and not is_valid_gift_code(c):
                logger.warning("[兑换码] 跳过格式异常的码（来源=%s）: %r", key, c[:40])
            return
        seen.add(c)
        entry.code = c
        merged.append(entry)
        stats[key] += 1

    # 1. Manual codes first (highest priority, user explicitly typed them)
    for raw in manual_codes or []:
        c = str(raw).strip()
        if c:
            _add(GiftCodeEntry(code=c, tag="手动", source="manual"), "manual")

    # 2. Custom URL if user configured one
    if custom_url and custom_url.strip():
        for entry in fetch_custom_url_codes(custom_url, timeout=timeout):
            _add(entry, "custom_url")

    # 3. Live BWIKI Semantic MediaWiki API (weekly + special + active long-term)
    stats["bwiki_ok"] = 1
    if auto_fetch:
        bwiki_entries, bwiki_complete = _fetch_bwiki_with_status(timeout=timeout)
        stats["bwiki_ok"] = int(bwiki_complete)
        for entry in bwiki_entries:
            _add(entry, "bwiki")

    # 4. Built-in permanent codes fallback (tried once per account, then skipped forever via ledger)
    if include_permanent and auto_fetch:
        for code, tag in BUILTIN_PERMANENT_CODES:
            _add(GiftCodeEntry(code=code, tag=tag, source="builtin"), "builtin")

    return merged, stats


def classify_redeem_toast(toast_text: str) -> Tuple[str, str]:
    """Classify the in-game toast/popup message after clicking 确定 on a gift code.

    Returns `(status, normalized_message)` where status ∈ {'ok', 'used', 'expired', 'invalid', 'unknown'}.
    """
    txt = re.sub(r"\s+", "", toast_text or "").strip()
    if not txt:
        return "unknown", ""

    # Check already-used / duplicate FIRST (contains '领取' which could otherwise match '领取成功')
    if any(
        k in txt
        for k in (
            "已领取",
            "已经领取",
            "已使用",
            "使用过",
            "重复",
            "已兑换",
            "相同类型",
            "同类",
            "领取过",
            "兑换过",
            "已达上限",
            "上限",
        )
    ):
        return "used", txt

    # Retryable / non-final notices: pre-announced ('未开始') or transient throttling ('频繁/稍后/繁忙/网络/超时')
    # MUST return 'unknown' so GiftCodeLedger NEVER permanently blacklists valid codes!
    if any(k in txt for k in ("未开始", "频繁", "稍后", "繁忙", "网络", "超时")):
        return "unknown", txt

    if any(k in txt for k in ("过期", "已失效", "失效", "超出有效期", "已结束", "不在有效期")):
        return "expired", txt

    if any(k in txt for k in ("无效", "不存在", "错误", "不正确", "格式", "渠道", "无法兑换", "失败")):
        return "invalid", txt

    if any(k in txt for k in ("兑换成功", "领取成功", "发放至邮箱", "发放到邮箱", "前往邮箱", "邮件查收", "邮箱领取", "查收邮件")):
        return "ok", txt

    if "成功" in txt and not any(bad in txt for bad in ("未成功", "不成功", "失败")):
        return "ok", txt

    return "unknown", txt


class GiftCodeLedger:
    """Persistent JSON ledger of already-tried gift codes (`logs/redeemed_codes.json`)
    so the script never wastes time re-entering redeemed, used, expired, or invalid codes."""

    FINAL_STATUSES = {"ok", "used", "expired", "invalid"}

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._data: Dict[str, Any] = {"version": 1, "codes": {}}
        self.load()

    def load(self) -> None:
        if not self.path.exists():
            self._data = {"version": 1, "codes": {}}
            return
        self._io_load_failed = False
        raw_text = None
        last_err: Optional[OSError] = None
        for attempt in range(3):
            try:
                raw_text = self.path.read_text(encoding="utf-8")
                break
            except OSError as e:
                last_err = e
                if attempt < 2:
                    time.sleep(0.05 * (attempt + 1))
                    continue
        if raw_text is None:
            # Transient Windows file lock must NOT rename or later overwrite a healthy ledger!
            logger.warning("暂时无法读取已兑换码记录 (%s)，不破坏原文件: %s", self.path, last_err)
            self._io_load_failed = True
            self._data = {"version": 1, "codes": {}}
            return
        try:
            obj = json.loads(raw_text)
            if isinstance(obj, dict) and isinstance(obj.get("codes"), dict):
                self._data = obj
            else:
                self._data = {"version": 1, "codes": {}}
        except (json.JSONDecodeError, ValueError) as e:
            logger.warning("读取已兑换码记录失败 (%s)，将重新初始化: %s", self.path, e)
            try:  # keep the corrupt file for manual recovery instead of overwriting it
                self.path.replace(self.path.with_suffix(".json.bak"))
            except OSError:
                pass
            self._data = {"version": 1, "codes": {}}

    def save(self) -> None:
        if getattr(self, "_io_load_failed", False) and self.path.exists():
            logger.warning("已兑换码记录读取曾被占用，拒绝覆写已有文件 (%s) 以防清空历史台账", self.path)
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def is_handled(self, code: str) -> bool:
        rec = self._data.get("codes", {}).get(code.strip())
        if not isinstance(rec, dict):
            return False
        return str(rec.get("status", "")) in self.FINAL_STATUSES

    def get(self, code: str) -> Optional[Dict[str, Any]]:
        rec = self._data.get("codes", {}).get(code.strip())
        return rec if isinstance(rec, dict) else None

    def record(
        self,
        code: str,
        status: str,
        toast: str = "",
        source: str = "",
        tag: str = "",
    ) -> None:
        c = code.strip()
        if not c:
            return
        self._data.setdefault("codes", {})[c] = {
            "status": status,
            "toast": toast,
            "source": source,
            "tag": tag,
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        self.save()

    def clear(self) -> int:
        count = len(self._data.get("codes", {}))
        self._io_load_failed = False
        self._data = {"version": 1, "codes": {}}
        self.save()
        return count

    def summary_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {"total": 0, "ok": 0, "used": 0, "expired": 0, "invalid": 0, "unknown": 0}
        for rec in self._data.get("codes", {}).values():
            if not isinstance(rec, dict):
                continue
            counts["total"] += 1
            st = str(rec.get("status", "unknown"))
            counts[st] = counts.get(st, 0) + 1
        return counts
