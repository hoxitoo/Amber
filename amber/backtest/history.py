"""Long candle and funding history for slow-timeframe studies (4H / 1D).

Two public sources, no keys:

- `bybit`: the v5 REST API Amber already uses (`BybitPublicClient`). This is
  the venue the owner trades on; run it on the VPS.
- `binance`: the public archive at data.binance.vision (USD-M perpetuals,
  monthly zips from 2020). Reachable where Bybit's API is geo-blocked. At 4H
  the BTC and ETH perpetuals of the two venues track each other to a few
  basis points, so it stands in for Bybit history; the Bybit run is the check.

Bars come back oldest-first as dicts {ts, open, high, low, close} (ts = bar
open, ms UTC); funding as [(ts_ms, rate)].
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import io
import logging
from pathlib import Path
import time
from typing import Any
import zipfile

logger = logging.getLogger(__name__)

BINANCE_ARCHIVE = "https://data.binance.vision/data/futures/um/monthly"
BYBIT_INTERVALS = {"4h": "240", "1d": "D"}
INTERVAL_MS = {"4h": 4 * 3_600_000, "1d": 86_400_000}


def _months(start: datetime, end: datetime) -> list[tuple[int, int]]:
    out, y, m = [], start.year, start.month
    while (y, m) <= (end.year, end.month):
        out.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def _binance_csv(url: str, cache: Path) -> list[list[str]] | None:
    """One monthly archive, cached as its CSV. None if it does not exist."""
    if cache.exists():
        text = cache.read_text(encoding="utf-8")
    else:
        import httpx

        resp = httpx.get(url, timeout=30.0, follow_redirects=True)
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
            text = z.read(z.namelist()[0]).decode("utf-8")
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(text, encoding="utf-8")
    rows = list(csv.reader(io.StringIO(text)))
    # Archives from 2022 on carry a header row; earlier ones do not.
    if rows and rows[0] and not rows[0][0].strip().lstrip("-").isdigit():
        rows = rows[1:]
    return rows


def binance_history(
    symbol: str,
    interval: str,
    cache_dir: Path,
    *,
    start: datetime = datetime(2020, 1, 1, tzinfo=timezone.utc),
    end: datetime | None = None,
) -> tuple[list[dict[str, Any]], list[tuple[int, float]]]:
    """Complete months only: the current month has no monthly archive yet."""
    end = end or datetime.now(timezone.utc)
    bars: dict[int, dict[str, Any]] = {}
    funding: dict[int, float] = {}
    for y, m in _months(start, end):
        tag = f"{y:04d}-{m:02d}"
        rows = _binance_csv(f"{BINANCE_ARCHIVE}/klines/{symbol}/{interval}/{symbol}-{interval}-{tag}.zip",
                            cache_dir / f"{symbol}-{interval}-{tag}.csv")
        for r in rows or []:
            try:
                bars[int(r[0])] = {"ts": int(r[0]), "open": float(r[1]), "high": float(r[2]),
                                   "low": float(r[3]), "close": float(r[4])}
            except (IndexError, ValueError):
                continue
        frows = _binance_csv(f"{BINANCE_ARCHIVE}/fundingRate/{symbol}/{symbol}-fundingRate-{tag}.zip",
                             cache_dir / f"{symbol}-funding-{tag}.csv")
        for r in frows or []:
            try:
                funding[int(r[0])] = float(r[2])
            except (IndexError, ValueError):
                continue
    return [bars[k] for k in sorted(bars)], sorted(funding.items())


def bybit_history(
    symbol: str,
    interval: str,
    *,
    start_ms: int = int(datetime(2020, 1, 1, tzinfo=timezone.utc).timestamp() * 1000),
    client: Any | None = None,
) -> tuple[list[dict[str, Any]], list[tuple[int, float]]]:
    """Paged backwards from now; Bybit returns at most 1000 bars / 200 rates a call."""
    from amber.exchange.bybit_public import BybitPublicClient

    own = client is None
    client = client or BybitPublicClient()
    try:
        bars: dict[int, dict[str, Any]] = {}
        end = int(time.time() * 1000)
        while end > start_ms:
            page = client.get_klines(symbol, interval=BYBIT_INTERVALS[interval], limit=1000, end_ms=end)
            if not page:
                break
            for c in page:
                bars[c.ts] = {"ts": c.ts, "open": c.open, "high": c.high, "low": c.low, "close": c.close}
            oldest = min(c.ts for c in page)
            if oldest >= end:
                break
            end = oldest - 1
        funding: dict[int, float] = {}
        end = int(time.time() * 1000)
        while end > start_ms:
            res = client._get("/v5/market/funding/history",
                              {"category": "linear", "symbol": symbol, "endTime": end, "limit": 200})
            items = res.get("list", [])
            if not items:
                break
            stamps = []
            for it in items:
                try:
                    ts = int(it["fundingRateTimestamp"])
                    funding[ts] = float(it["fundingRate"])
                    stamps.append(ts)
                except (KeyError, TypeError, ValueError):
                    continue
            if not stamps or min(stamps) >= end:
                break
            end = min(stamps) - 1
    finally:
        if own:
            client.close()
    # The newest bar is still forming.
    now = int(time.time() * 1000)
    out = [bars[k] for k in sorted(bars) if k >= start_ms and k + INTERVAL_MS[interval] <= now]
    return out, sorted(funding.items())


# --- The whole USD-M universe at 1h, delisted coins included (pump study) ---

S3_LIST = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
_KLINE_PREFIX = "data/futures/um/monthly/klines/"
_FUND_PREFIX = "data/futures/um/monthly/fundingRate/"
HOUR_MS = 3_600_000


def _s3_list(client: Any, prefix: str) -> tuple[list[str], list[str]]:
    """(sub-directories, keys) under one archive prefix, every page."""
    import re

    dirs: list[str] = []
    keys: list[str] = []
    marker = ""
    while True:
        resp = client.get(S3_LIST, params={"delimiter": "/", "prefix": prefix, "marker": marker})
        resp.raise_for_status()
        text = resp.text
        dirs += re.findall(r"<CommonPrefixes><Prefix>([^<]*)</Prefix>", text)
        page_keys = re.findall(r"<Key>([^<]*)</Key>", text)
        keys += page_keys
        if "<IsTruncated>true</IsTruncated>" not in text:
            return dirs, keys
        nxt = re.search(r"<NextMarker>([^<]*)</NextMarker>", text)
        marker = nxt.group(1) if nxt else (page_keys[-1] if page_keys else "")
        if not marker:
            return dirs, keys


def binance_universe(client: Any | None = None) -> list[str]:
    """Every USDT-margined perpetual the archive has ever held, delisted included
    (quarterly contracts, USDC/BUSD pairs and non-ASCII tickers left out)."""
    import re

    import httpx

    own = client is None
    client = client or httpx.Client(timeout=30.0, follow_redirects=True)
    try:
        dirs, _ = _s3_list(client, _KLINE_PREFIX)
    finally:
        if own:
            client.close()
    names = [d[len(_KLINE_PREFIX):].strip("/") for d in dirs]
    return sorted(n for n in names if re.fullmatch(r"[A-Z0-9]+USDT", n))


def _month_tags(keys: list[str], suffix: str) -> list[str]:
    import re

    return sorted({m.group(1) for k in keys if (m := re.search(r"-(\d{4}-\d{2})" + re.escape(suffix) + "$", k))})


def binance_hourly(symbol: str, cache_dir: Path, client: Any, *, last_month: str) -> dict[str, Any]:
    """One symbol's 1h bars and funding, cached compactly as .npz.

    Months up to `last_month` (YYYY-MM, a complete month) only. A rerun lists
    the archive again and fetches only months it has not cached.
    """
    import numpy as np

    path = Path(cache_dir) / f"{symbol}.npz"
    have_k: set[str] = set()
    have_f: set[str] = set()
    cols: dict[str, list] = {k: [] for k in ("hour", "open", "high", "low", "close", "qvol")}
    fund: dict[int, float] = {}
    if path.exists():
        with np.load(path) as z:
            have_k, have_f = set(z["kmonths"].tolist()), set(z["fmonths"].tolist())
            for k in cols:
                cols[k] = z[k].tolist()
            fund = dict(zip(z["f_ts"].tolist(), z["f_rate"].tolist()))
    _, kkeys = _s3_list(client, f"{_KLINE_PREFIX}{symbol}/1h/")
    _, fkeys = _s3_list(client, f"{_FUND_PREFIX}{symbol}/")
    want_k = [m for m in _month_tags(kkeys, ".zip") if m <= last_month and m not in have_k]
    want_f = [m for m in _month_tags(fkeys, ".zip") if m <= last_month and m not in have_f]
    bars: dict[int, tuple] = {h: tuple(cols[k][i] for k in ("open", "high", "low", "close", "qvol"))
                              for i, h in enumerate(cols["hour"])}

    def fetch(url: str) -> list[list[str]]:
        resp = client.get(url)
        if resp.status_code == 404:
            return []
        resp.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            text = zf.read(zf.namelist()[0]).decode("utf-8")
        rows = list(csv.reader(io.StringIO(text)))
        if rows and rows[0] and not rows[0][0].strip().lstrip("-").isdigit():
            rows = rows[1:]  # header row (archives from 2022 on)
        return rows

    for tag in want_k:
        for r in fetch(f"{BINANCE_ARCHIVE}/klines/{symbol}/1h/{symbol}-1h-{tag}.zip"):
            try:
                bars[int(r[0]) // HOUR_MS] = (float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[7]))
            except (IndexError, ValueError):
                continue
        have_k.add(tag)
    for tag in want_f:
        for r in fetch(f"{BINANCE_ARCHIVE}/fundingRate/{symbol}/{symbol}-fundingRate-{tag}.zip"):
            try:
                fund[int(r[0])] = float(r[2])
            except (IndexError, ValueError):
                continue
        have_f.add(tag)
    hours = sorted(bars)
    out = {
        "hour": np.array(hours, dtype=np.int32),
        **{k: np.array([bars[h][i] for h in hours], dtype=np.float64)
           for i, k in enumerate(("open", "high", "low", "close", "qvol"))},
        "f_ts": np.array(sorted(fund), dtype=np.int64),
    }
    out["f_rate"] = np.array([fund[t] for t in out["f_ts"].tolist()], dtype=np.float64)
    if want_k or want_f or not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, kmonths=np.array(sorted(have_k)), fmonths=np.array(sorted(have_f)), **out)
        tmp.replace(path)
    return out


def download_universe(cache_dir: Path, *, last_month: str, workers: int = 12,
                      symbols: list[str] | None = None, progress: Any = None) -> list[str]:
    """Fetch (or top up) every symbol's 1h cache in parallel; returns the symbols."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import threading

    import httpx

    syms = symbols or binance_universe()
    local = threading.local()

    def one(sym: str) -> str:
        if not hasattr(local, "client"):
            local.client = httpx.Client(timeout=60.0, follow_redirects=True)
        for attempt in range(4):
            try:
                binance_hourly(sym, cache_dir, local.client, last_month=last_month)
                return sym
            except (httpx.HTTPError, zipfile.BadZipFile, OSError) as exc:
                if attempt == 3:
                    logger.warning("pump history: %s failed: %s", sym, exc)
                    raise
                time.sleep(2 ** attempt)
        return sym

    done = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(one, s): s for s in syms}
        for k, fut in enumerate(as_completed(futs), 1):
            try:
                done.append(fut.result())
            except Exception:  # noqa: BLE001 - one bad symbol must not stop the rest
                pass
            if progress and k % 50 == 0:
                progress(k, len(syms))
    return sorted(done)


def load_history(source: str, symbol: str, interval: str, cache_dir: Path):
    if source == "binance":
        return binance_history(symbol, interval, cache_dir / "binance")
    if source == "bybit":
        return bybit_history(symbol, interval)
    raise ValueError(f"unknown source {source!r}")
