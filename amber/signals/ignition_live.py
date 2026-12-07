"""Live ignition warnings: "this coin is calm now; a sharp move is likely".

The ignition check (amber/backtest/ignition.py) found, on 30 days of data, that
ranked WITHIN each coin the model's score precedes a 1% move from a calm
market ~5.7x more often than chance (m30, lower bound 1.39 at z 3.79,
2026-10-09). That was one run. This module runs the same question live, as a
shadow channel, so it is confirmed or refuted on data the check never saw:

- `train_ignition`: once a day, the m30 arm of the check on the last 30 days.
  Earliest 85% trains the head, latest 15% calibrates it (Platt) and sets each
  coin's own alert threshold: the score its top `budget` share of calm bars
  reaches. A per-coin threshold is what "ranked within the coin" means live.
- `IgnitionScorer.score_universe`: every scan, each coin's newest bar is
  judged calm or not with the SAME `calm_now` and `feature_vector` the check
  uses, then scored. Every calm bar is recorded, alerting or not, so the
  forward ledger can measure the base rate it is compared with.

Nothing here is sent to Telegram unless `ignition.telegram` is true. It was
kept false until the forward ledger confirmed the signal (2026-10-17: lift
4.29, lower bound 2.14, 133 episodes over 9 days), and is true since.

Confirmation says warnings precede moves, not that they pay. Every shown
warning is therefore also traded, on paper, by one breakout bracket fixed
before any of its outcomes existed (`BRACKET_TRIGGER`, ledger.bracket_trade);
`summarize_bracket` gives its money verdict.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import time
from typing import Any

from amber.backtest.ignition import (
    _HOUR_CONTEXT,
    DEFAULT_ARMS,
    FEATURES,
    _hour_features,
    _Rolling,
    _scores,
    calm_now,
    candle_range_20,
    collect_arms,
    feature_vector,
    lead_from_rows,
)

logger = logging.getLogger(__name__)

SPEC = DEFAULT_ARMS[0]  # m30: calm 30 bars < 0.5% -> a 1% move within 30 bars
ARTIFACT_DIR = "ignition"
RECORDS_FILE = "ignition_calm.jsonl"
LEDGER_FILE = "ignition_ledger.jsonl"
LEDGER_STATE_KEY = "ignition_ledger_offsets"
SEEN_STATE_KEY = "ignition_seen"
NOTIFY_STATE_KEY = "ignition_notified"
KEEP_ARTIFACTS = 3
MIN_COIN_CALIB_ROWS = 100
MIN_TRAIN_DAYS = 7
MIN_TRAIN_POSITIVES = 30
TAIL_ROWS = _HOUR_CONTEXT + SPEC.window + 10
# Breakout bracket traded on every shown warning (ledger.bracket_trade): stop
# orders 0.3% either side of the price; the first to fill is the trade and the
# other's level its stop-loss; target the warned-of 1% from the price. Fixed
# 2026-10-17, before any bracket outcome existed. 0.3% sits outside
# what calm allows in the last 5 bars (0.1%) and inside the 30-bar calm range
# (0.5%), so a fill means the calm has broken.
BRACKET_TRIGGER = 0.003
# Warnings resolved before the bracket existed, re-scored once from the
# candles on disk by scripts/backfill_ignition_bracket.py.
BRACKET_BACKFILL_FILE = "ignition_bracket_backfill.jsonl"

# Plain-language names for the factors shown with an alert.
FACTOR_NAMES_RU = {
    "range_atr_14": "размах свечей последние 14 мин",
    "hr_range_240": "размах цены за 4 ч",
    "hr_compress_240_1440": "сжатие: 4 ч против суток",
    "hr_absret_240": "сдвиг цены за 4 ч",
    "hr_notional_60_1440": "объём за час против обычного",
    "bb_width_20": "ширина полос Боллинджера",
    "spread_bps": "спред",
    "btc_range_atr_14": "размах свечей BTC",
    "btc_absret_1": "BTC за 1 мин",
    "btc_absret_5": "BTC за 5 мин",
    "eth_absret_5": "ETH за 5 мин",
}


def _artifact_root(models_root: Path) -> Path:
    return Path(models_root) / ARTIFACT_DIR


def latest_artifact_path(models_root: Path) -> Path | None:
    root = _artifact_root(models_root)
    if not root.exists():
        return None
    files = sorted(root.glob("ignition_*.json"))
    return files[-1] if files else None


def artifact_age_min(models_root: Path) -> float | None:
    path = latest_artifact_path(models_root)
    if path is None:
        return None
    return (time.time() - path.stat().st_mtime) / 60.0


# The shown probability, fitted forward (2026-12-08). The model's P is
# calibrated on its training label, a 1% move of the bid/ask mid; the ledger
# and the Telegram follow-ups count a 1% candle wick, which happens more
# often. Over 60 days a shown 5.5% was followed by a wick move 7.4% of the
# time (95%: 5.6-9.6%, 724 episodes): `understated`. The fix maps the model's
# P onto the ledger's own outcome, on the last `days` of calm bars - forward
# data for every daily model that scored them.
DISPLAY_MIN_ROWS = 5_000
DISPLAY_MIN_HITS = 50
DISPLAY_MIN_COIN_ROWS = 500


def fit_display_calibration(logs_root: Path, *, since_ms: int) -> dict[str, Any]:
    """Platt of the ledger's wick outcome on the model's P, and each coin's
    wick base rate, from calm bars resolved since `since_ms`."""
    from amber.models.recalibrate import _fit_platt

    rows = [r for r in read_ledger_rows(Path(logs_root), since_ms=since_ms)
            if r.get("prob_model", r.get("prob")) is not None]
    hits = sum(int(r.get("move_hit", 0)) for r in rows)
    out: dict[str, Any] = {"rows": len(rows), "hits": hits, "since_ms": since_ms}
    if len(rows) < DISPLAY_MIN_ROWS or hits < DISPLAY_MIN_HITS:
        out["status"] = "not_enough_ledger"
        return out
    probs = [float(r.get("prob_model", r.get("prob"))) for r in rows]
    platt = _fit_platt(probs, [int(r.get("move_hit", 0)) for r in rows])
    if not platt or platt.get("a", 0.0) <= 0:
        out["status"] = "no_fit"
        return out
    by_coin: dict[str, list[int]] = {}
    for r in rows:
        by_coin.setdefault(r["symbol"], []).append(int(r.get("move_hit", 0)))
    out.update({
        "status": "ok",
        "calibration": platt,
        "coin_base": {c: sum(v) / len(v) for c, v in by_coin.items() if len(v) >= DISPLAY_MIN_COIN_ROWS},
        "mean_prob_model": sum(probs) / len(probs),
        "hit_rate": hits / len(rows),
    })
    return out


def coin_thresholds(
    score_rows: Any,
    raw_cal: Any,
    sym: Any,
    cal: Any,
    names: list[str],
    budget: float,
) -> tuple[dict[str, float], list[str]]:
    """Each coin's alert threshold: the top `budget` of its calibration scores.

    The calibration slice is the latest 15% of the window, out of sample. A
    coin with fewer than MIN_COIN_CALIB_ROWS calm bars there - most coins in
    a busy market (12 of 27 on 2026-12-07) - used to get no threshold and
    could never warn. Such a coin now takes its threshold from its latest
    MIN_COIN_CALIB_ROWS calm bars anywhere in the window (`extended`). Those
    earlier bars were partly in the fit, where scores run high, so an
    extended threshold errs high: fewer warnings, not more. Warnings from
    extended thresholds are judged separately (summarize_ignition).
    `score_rows(indices)` scores rows of the window by index.
    """
    import numpy as np

    thresholds: dict[str, float] = {}
    extended: list[str] = []
    cal_idx = np.nonzero(cal)[0]
    for idx, name in enumerate(names):
        cal_scores = raw_cal[sym[cal_idx] == idx]
        if len(cal_scores) >= MIN_COIN_CALIB_ROWS:
            thresholds[name] = float(np.quantile(cal_scores, 1.0 - budget))
            continue
        rows = np.nonzero(sym == idx)[0]  # the window is sorted by time
        if len(rows) >= MIN_COIN_CALIB_ROWS:
            scores = np.asarray(score_rows(rows[-MIN_COIN_CALIB_ROWS:]), dtype=float)
            thresholds[name] = float(np.quantile(scores, 1.0 - budget))
            extended.append(name)
    return thresholds, extended


def train_ignition(
    features_root: Path,
    models_root: Path,
    *,
    days: float = 30.0,
    min_warmup_bars: int = 60,
    budget: float = 0.01,
    calib_frac: float = 0.15,
    logs_root: Path | None = None,
) -> dict[str, Any]:
    """Fit, calibrate and publish the ignition head. Returns a summary.

    With `logs_root`, the probability a warning shows is mapped onto what the
    forward ledger counts (see fit_display_calibration).
    """
    import numpy as np

    from amber.common.manifest import new_run_id
    from amber.models.recalibrate import _fit_platt
    from amber.models.train import _fit_head

    arms, n_symbols, names, _spreads = collect_arms(
        Path(features_root), specs=[SPEC], max_candles_per_symbol=int(days * 1440),
        min_warmup_bars=min_warmup_bars,
    )
    arm = arms[0]
    span_days = ((max(arm.ts) - min(arm.ts)) / 86_400_000) if len(arm.ts) else 0.0
    positives = sum(arm.y)
    if not n_symbols or span_days < MIN_TRAIN_DAYS or positives < MIN_TRAIN_POSITIVES:
        # A model trained on a day or two of calm history would publish
        # thresholds and probabilities that mean nothing.
        return {"status": "not_enough_data", "rows": len(arm.y), "days": round(span_days, 1),
                "positives": positives}
    x = np.frombuffer(arm.x, dtype=np.float32).reshape(-1, len(FEATURES)).astype(np.float64)
    y = np.frombuffer(arm.y, dtype=np.int8)
    ts = np.frombuffer(arm.ts, dtype=np.int64)
    sym = np.frombuffer(arm.sym, dtype=np.int16)
    order = np.argsort(ts, kind="stable")
    x, y, ts, sym = x[order], y[order], ts[order], sym[order]

    uniq = np.unique(ts)
    cut = uniq[int(len(uniq) * (1.0 - calib_frac))]
    gap_ms = (SPEC.horizon + 1) * 60_000  # labels reach horizon+1 bars ahead
    fit = ts < cut - gap_ms
    cal = ts >= cut
    if len(set(y[fit].tolist())) < 2 or len(set(y[cal].tolist())) < 2:
        return {"status": "single_class", "rows": int(len(y))}

    head = _fit_head(x[fit], y[fit].tolist())
    if head.get("type") == "constant":
        return {"status": "degenerate_model", "rows": int(len(y))}
    raw_cal = _scores(head, x[cal])
    platt = _fit_platt([float(v) for v in raw_cal], y[cal].tolist()) or {"method": "identity"}

    coin_base: dict[str, float] = {}
    for idx, name in enumerate(names):
        in_coin = sym == idx
        if in_coin.any():
            coin_base[name] = float(y[in_coin].mean())
    thresholds, extended = coin_thresholds(lambda rows, _x=x: _scores(head, _x[rows]), raw_cal, sym, cal, names, budget)

    run_id = new_run_id(prefix="ignition")
    artifact = {
        "run_id": run_id,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "spec": {"name": SPEC.name, "window": SPEC.window, "horizon": SPEC.horizon,
                 "calm_pct": SPEC.calm_pct, "barrier": SPEC.barrier},
        "features": list(FEATURES),
        "head": head,
        "calibration": platt,
        "thresholds": thresholds,
        "thresholds_extended": extended,
        "coin_base": coin_base,
        "base_rate": float(y.mean()),
        "budget": budget,
        "days": days,
        "rows": int(len(y)),
        "positives": int(y.sum()),
        "fit_rows": int(fit.sum()),
        "calib_rows": int(cal.sum()),
        "min_warmup_bars": min_warmup_bars,
    }
    del x, y, ts, sym, arm, arms, raw_cal  # free the window before reading the ledger
    if logs_root is not None:
        try:
            since = int(time.time() * 1000) - int(days * 86_400_000) if days > 0 else 0  # days 0: everything
            display = fit_display_calibration(Path(logs_root), since_ms=since)
        except Exception as exc:  # the warning still works without it, on model probabilities
            logger.warning("ignition display calibration failed: %s", exc)
            display = {"status": "failed"}
        artifact["display_fit"] = {k: v for k, v in display.items() if k not in ("calibration", "coin_base")}
        if display.get("calibration"):
            artifact["display_calibration"] = display["calibration"]
            artifact["display_base"] = display["coin_base"]
    root = _artifact_root(models_root)
    root.mkdir(parents=True, exist_ok=True)
    tmp = root / f"{run_id}.json.tmp"
    tmp.write_text(json.dumps(artifact), encoding="utf-8")
    tmp.replace(root / f"{run_id}.json")
    for old in sorted(root.glob("ignition_*.json"))[:-KEEP_ARTIFACTS]:
        old.unlink(missing_ok=True)
    logger.info(
        "ignition model %s: %s calm rows, %s moves, base %.4f, thresholds for %s/%s coins (%s extended)",
        run_id, artifact["rows"], artifact["positives"], artifact["base_rate"], len(thresholds), n_symbols,
        len(extended),
    )
    return {"status": "ok", "run_id": run_id, "rows": artifact["rows"], "positives": artifact["positives"],
            "coins_with_threshold": len(thresholds), "coins_extended": len(extended), "symbols": n_symbols,
            "display": artifact.get("display_fit")}


def live_vector(
    rows: list[dict[str, Any]],
    btc: dict[int, tuple[float, float, float]],
    eth: dict[int, tuple[float, float, float]],
    *,
    window: int,
    calm_pct: float,
    min_warmup_bars: int,
) -> list[float] | None:
    """Feature vector of the newest bar if it is calm, else None.

    Built from the same `calm_now`, `_hour_features` and `feature_vector` the
    training set is built from; a test pins the two to identical vectors on
    the same bars.
    """
    if len(rows) < window + 1:
        return None
    i = len(rows) - 1
    last = rows[i]
    if last.get("is_synthetic", False) or int(last.get("obs", 0) or 0) < min_warmup_bars:
        return None
    prices = [float(r.get("mid_price", 0.0) or 0.0) for r in rows]
    prefix = [0]
    for r in rows:
        prefix.append(prefix[-1] + int(bool(r.get("is_synthetic", False))))
    ranges = [candle_range_20(r) for r in rows]
    roll = _Rolling(prices)
    if not calm_now(roll, prefix, ranges, i, window=window, calm_pct=calm_pct):
        return None
    hours = _hour_features(prices, [float(r.get("notional_volume_1m", 0.0) or 0.0) for r in rows], roll)
    return feature_vector(last, btc, eth, hours[i])


class IgnitionScorer:
    """Scores each coin's newest bar with the latest published artifact."""

    def __init__(self, artifact: dict[str, Any], path: Path | None = None) -> None:
        self.art = artifact
        self.path = path
        self.spec = artifact["spec"]
        self._extended = set(artifact.get("thresholds_extended") or [])
        self._booster = None
        if artifact["head"].get("type") == "lightgbm":
            import lightgbm as lgb

            self._booster = lgb.Booster(model_str=artifact["head"]["booster"])

    @classmethod
    def load_latest(cls, models_root: Path) -> IgnitionScorer | None:
        path = latest_artifact_path(models_root)
        if path is None:
            return None
        try:
            return cls(json.loads(path.read_text(encoding="utf-8")), path)
        except (OSError, json.JSONDecodeError, KeyError) as exc:
            logger.warning("ignition artifact unreadable (%s): %s", path, exc)
            return None

    def _raw(self, x: list[float]) -> float:
        import numpy as np

        if self._booster is not None:
            return float(self._booster.predict(np.asarray([x], dtype=float))[0])
        return float(_scores(self.art["head"], np.asarray([x], dtype=float))[0])

    def _factors(self, x: list[float], top: int = 3) -> list[str]:
        if self._booster is None:
            return []
        import numpy as np

        contrib = self._booster.predict(np.asarray([x], dtype=float), pred_contrib=True)[0][:-1]
        order = sorted(range(len(contrib)), key=lambda j: contrib[j], reverse=True)
        return [FACTOR_NAMES_RU.get(FEATURES[j], FEATURES[j]) for j in order[:top] if contrib[j] > 0]

    def score_rows(
        self,
        rows_by_symbol: dict[str, list[dict[str, Any]]],
    ) -> list[dict[str, Any]]:
        """One record per coin whose newest bar is calm."""
        from amber.signals.scorer import calibrated_prob

        btc = lead_from_rows(rows_by_symbol.get("BTCUSDT", []))
        eth = lead_from_rows(rows_by_symbol.get("ETHUSDT", []))
        window, calm_pct = int(self.spec["window"]), float(self.spec["calm_pct"])
        min_warmup = int(self.art.get("min_warmup_bars", 60))
        out: list[dict[str, Any]] = []
        for symbol, rows in sorted(rows_by_symbol.items()):
            ts = int(rows[-1].get("ts", 0) or 0) if rows else 0
            if (btc and ts not in btc) or (eth and ts not in eth):
                # The pipeline writes features symbol by symbol, so a scan can
                # land after this coin's new minute and before BTC's. The lead
                # features would silently read 0 ("BTC did not move") where
                # training always had the real values. Not marked seen, so
                # the next scan scores it once BTC/ETH have caught up.
                continue
            x = live_vector(rows, btc, eth, window=window, calm_pct=calm_pct, min_warmup_bars=min_warmup)
            if x is None:
                continue
            last = rows[-1]
            raw = self._raw(x)
            if not math.isfinite(raw):
                continue
            thr = self.art["thresholds"].get(symbol)
            alert = thr is not None and raw >= thr
            p_model = calibrated_prob(raw, self.art.get("calibration", {"method": "identity"}))
            display = self.art.get("display_calibration")
            rec = {
                "event_ts": int(last.get("ts", 0) or 0),
                "symbol": symbol,
                "score": raw,
                # `prob` is what the warning shows; `prob_model` the model's own P,
                # which the next display calibration is fitted on.
                "prob": calibrated_prob(p_model, display) if display else p_model,
                "prob_model": p_model,
                "p_kind": "wick" if display else "mid",
                "threshold": thr,
                "thr_ext": int(symbol in self._extended),
                "coin_base": (self.art.get("display_base") or {}).get(symbol) if display
                else self.art["coin_base"].get(symbol),
                "alert": int(alert),
                "horizon_min": int(self.spec["horizon"]),
                "target_up_pct": float(self.spec["barrier"]),
                "model_run_id": self.art.get("run_id"),
                "price": float(last.get("mid_price", 0.0) or 0.0),
            }
            if alert:
                rec["factors"] = self._factors(x)
            out.append(rec)
        return out


def read_tails(features_root: Path, rows: int = TAIL_ROWS) -> dict[str, list[dict[str, Any]]]:
    from amber.common.jsonl import read_tail

    out: dict[str, list[dict[str, Any]]] = {}
    features_dir = Path(features_root) / "features"
    if not features_dir.exists():
        return out
    for symbol_dir in sorted(p for p in features_dir.iterdir() if p.is_dir()):
        parts = sorted(symbol_dir.glob("part-*.jsonl"))
        tail: list[dict[str, Any]] = []
        for part in reversed(parts):
            tail = read_tail(part, rows - len(tail)) + tail
            if len(tail) >= rows:
                break
        tail.sort(key=lambda r: int(r.get("ts", 0) or 0))
        if tail:
            out[symbol_dir.name] = tail
    return out


def scan_ignition(
    features_root: Path,
    models_root: Path,
    logs_root: Path,
    state: Any,
    *,
    scorer: IgnitionScorer | None = None,
    now_ms: int | None = None,
) -> list[dict[str, Any]]:
    """Score the universe once; append new calm bars to the records file.

    One record per coin per candle: the scan runs every minute and the newest
    feature row does not always advance, and a duplicate would be counted
    twice by the forward ledger.
    """
    scorer = scorer or IgnitionScorer.load_latest(models_root)
    if scorer is None:
        return []
    now_ms = int(time.time() * 1000) if now_ms is None else now_ms
    seen = {k: int(v) for k, v in dict(state.get(SEEN_STATE_KEY) or {}).items()}
    notified = {k: int(v) for k, v in dict(state.get(NOTIFY_STATE_KEY) or {}).items()}
    fresh = []
    for rec in scorer.score_rows(read_tails(features_root)):
        if rec["event_ts"] <= seen.get(rec["symbol"], -1):
            continue
        seen[rec["symbol"]] = rec["event_ts"]
        rec["emitted_ms"] = now_ms
        # `alert` is the threshold crossing the check validated, kept for the
        # ledger. `notify` is what a person is shown: at most one per coin per
        # horizon, since a calm coin can sit over its threshold for minutes.
        cooldown_ms = rec["horizon_min"] * 60_000
        rec["notify"] = int(bool(rec["alert"]) and rec["event_ts"] - notified.get(rec["symbol"], -cooldown_ms) >= cooldown_ms)
        if rec["notify"]:
            notified[rec["symbol"]] = rec["event_ts"]
        fresh.append(rec)
    if fresh:
        logs_root.mkdir(parents=True, exist_ok=True)
        with (Path(logs_root) / RECORDS_FILE).open("a", encoding="utf-8") as fh:
            for rec in fresh:
                fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
    state.set(SEEN_STATE_KEY, seen)
    state.set(NOTIFY_STATE_KEY, notified)
    return fresh


def alert_text(rec: dict[str, Any]) -> str:
    """The warning as the owner described it: calm now, P of a sharp move, why."""
    base = rec.get("coin_base")
    base_txt = f" (обычно {base * 100:.1f}%)" if base else ""
    factors = ", ".join(rec.get("factors") or []) or "—"
    return (
        f"{rec['symbol']}: сейчас спокойно. Вероятность хода ≥{rec['target_up_pct'] * 100:.0f}% в любую сторону "
        f"за {rec['horizon_min']} мин — {rec['prob'] * 100:.1f}%{base_txt}. Направление не прогнозируется. "
        f"Факторы: {factors}.\n{NOT_A_TRADE_NOTE}"
    )


# The bracket was this message's trading levels until its pre-registered test
# came back on 2026-10-17: 198 fills over 8 days, -16.1 bps a trade after
# costs, lower bound -22.9, gross about -1 bps. Showing levels for a rule
# measured to lose would invite the loss. The ledger keeps booking it forward.
NOT_A_TRADE_NOTE = (
    "Это предупреждение о вероятности хода, не сигнал на сделку: механический брекет по таким "
    "предупреждениям в проверке не окупил комиссии."
)


# Forward confirmation (CLAUDE.md section 11). Fixed 2026-10-09, before any
# live ignition record existed.
CONFIRM_MIN_DAYS = 7
CONFIRM_MIN_MOVE_EPISODES = 20


# The only ledger fields the summaries read. A full ledger row carries ~30
# fields; holding every row whole cost 1.2 GB at 300k rows and 2.2 GB at 600k
# (measured 2026-12-07), inside amber-pipeline every 30 minutes, on a ledger
# that grows by thousands of rows a day.
SUMMARY_FIELDS = ("symbol", "event_ts", "move_hit", "alert", "notify", "prob", "prob_model", "p_kind", "thr_ext",
                  "bracket_net", "bracket_side")


def read_ledger_rows(logs_root: Path, *, since_ms: int | None = None) -> list[dict[str, Any]]:
    """Resolved (`ok`) ignition ledger rows, reduced to SUMMARY_FIELDS.

    A field absent from a row stays absent: `bracket_net` missing means the
    row was resolved before the bracket existed, which the bracket summary
    tells apart from a bracket that did not fill (None).
    """
    from amber.monitoring.ledger import read_rows

    rows = read_rows(Path(logs_root) / LEDGER_FILE, ("status", *SUMMARY_FIELDS), since_ms=since_ms)
    out = []
    for r in rows:
        if r.pop("status", None) == "ok":
            out.append(r)
    return out


def summarize_ignition(logs_root: Path, *, since_ms: int | None = None) -> dict[str, Any]:
    """Do alerts precede moves more often than calm bars of the same coins?

    Every scored calm bar is in the ledger, so each coin's forward base rate
    is measured, not assumed. Alerts are compared with the hits expected if
    they had been ordinary calm bars of the same coins — coin choice cannot
    count. One pre-registered comparison, one-sided 95%.
    """
    from amber.backtest.label_sweep import _episodes, clustered_low, family_z

    rows = read_ledger_rows(Path(logs_root), since_ms=since_ms)

    by_coin: dict[str, list[int]] = {}
    for r in rows:
        by_coin.setdefault(r["symbol"], []).append(int(r.get("move_hit", 0)))
    base = {c: sum(v) / len(v) for c, v in by_coin.items() if v}
    # The confirmed comparison stays on warnings from thresholds calibrated as
    # validated; warnings from extended thresholds (2026-12-08) are judged on
    # their own below, so they cannot dilute or prop up the confirmed result.
    alerts = [r for r in rows if int(r.get("alert", 0)) and not int(r.get("thr_ext", 0) or 0)]
    horizon = int(SPEC.horizon)
    move_eps = _episodes([int(r["event_ts"]) for r in rows if int(r.get("move_hit", 0))], horizon)
    days = len({int(r["event_ts"]) // 86_400_000 for r in rows})
    out: dict[str, Any] = {
        "calm_bars": len(rows),
        "alerts": len(alerts),
        # Shown among the same (standard-threshold) warnings as `alerts`;
        # extended ones are counted in their own block.
        "notified": sum(int(r.get("notify", 0)) for r in rows if not int(r.get("thr_ext", 0) or 0)),
        "days": days,
        "move_episodes": move_eps,
        "base_rate": (sum(int(r.get("move_hit", 0)) for r in rows) / len(rows)) if rows else None,
        "min_days": CONFIRM_MIN_DAYS,
        "min_move_episodes": CONFIRM_MIN_MOVE_EPISODES,
    }
    if not alerts:
        out.update({"verdict": "no_alerts_yet"})
        return out
    hits = sum(int(r.get("move_hit", 0)) for r in alerts)
    expected = sum(base[r["symbol"]] for r in alerts)
    precision = hits / len(alerts)
    expected_precision = expected / len(alerts)
    eps = _episodes([int(r["event_ts"]) for r in alerts], horizon)
    low = clustered_low(precision, eps, family_z(1))
    out.update({
        "hits": hits,
        "precision": precision,
        "expected_precision": expected_precision,
        "lift": (precision / expected_precision) if expected_precision > 0 else None,
        "lift_low": (low / expected_precision) if expected_precision > 0 else None,
        "alert_episodes": eps,
    })
    if days < CONFIRM_MIN_DAYS or move_eps < CONFIRM_MIN_MOVE_EPISODES:
        out["verdict"] = "underpowered"
    elif out["lift_low"] is not None and out["lift_low"] > 1.0:
        out["verdict"] = "confirmed"
    else:
        out["verdict"] = "not_confirmed"
    out["bracket"] = summarize_bracket(rows, _read_backfill(Path(logs_root)), horizon)
    # Shown probabilities of two kinds: the model's own (until 2026-12-08) and
    # the one mapped onto the ledger's wick outcome. Each judged on its own rows.
    out["calibration"] = summarize_calibration([r for r in rows if r.get("p_kind", "mid") != "wick"], horizon)
    wick = [r for r in rows if r.get("p_kind") == "wick"]
    if wick:
        out["calibration_wick"] = summarize_calibration(wick, horizon)
    out["extended"] = summarize_extended(rows, base, horizon)
    out["shown_stats"] = summarize_shown(rows, base)
    return out


def summarize_extended(rows: list[dict[str, Any]], base: dict[str, float], horizon: int) -> dict[str, Any]:
    """Warnings from extended thresholds (coin_thresholds), against calm bars
    of the same coins: the confirmed comparison, on its own, same floors."""
    from amber.backtest.label_sweep import _episodes, clustered_low, family_z

    alerts = [r for r in rows if int(r.get("alert", 0)) and int(r.get("thr_ext", 0) or 0)]
    out: dict[str, Any] = {"alerts": len(alerts), "shown": sum(int(r.get("notify", 0)) for r in alerts)}
    if not alerts:
        out["verdict"] = "no_alerts_yet"
        return out
    hits = sum(int(r.get("move_hit", 0)) for r in alerts)
    precision = hits / len(alerts)
    expected = sum(base[r["symbol"]] for r in alerts) / len(alerts)
    eps = _episodes([int(r["event_ts"]) for r in alerts], horizon)
    days = len({int(r["event_ts"]) // 86_400_000 for r in alerts})
    low = clustered_low(precision, eps, family_z(1))
    out.update({"hits": hits, "precision": precision, "expected_precision": expected, "alert_episodes": eps,
                "days": days, "lift": precision / expected if expected > 0 else None,
                "lift_low": low / expected if expected > 0 else None})
    from amber.monitoring.ledger import MIN_EPISODES

    if days < CONFIRM_MIN_DAYS or eps < MIN_EPISODES:
        out["verdict"] = "underpowered"
    elif out["lift_low"] is not None and out["lift_low"] > 1.0:
        out["verdict"] = "confirmed"
    else:
        out["verdict"] = "not_confirmed"
    return out


def _block_lift(rows: list[dict[str, Any]], z: float, horizon: int) -> dict[str, Any]:
    """The confirmed comparison on one set of rows: alerts against the hits
    expected from calm bars of the same coins, with the coins' base measured
    on these same rows."""
    from amber.backtest.label_sweep import _episodes, clustered_low

    by_coin: dict[str, list[int]] = {}
    for r in rows:
        by_coin.setdefault(r["symbol"], []).append(int(r.get("move_hit", 0)))
    base = {c: sum(v) / len(v) for c, v in by_coin.items() if v}
    alerts = [r for r in rows if int(r.get("alert", 0)) and not int(r.get("thr_ext", 0) or 0)]
    shown = [r for r in rows if int(r.get("notify", 0))]
    out: dict[str, Any] = {
        "calm_bars": len(rows), "alerts": len(alerts), "shown": len(shown),
        "shown_hits": sum(int(r.get("move_hit", 0)) for r in shown),
        "move_episodes": _episodes([int(r["event_ts"]) for r in rows if int(r.get("move_hit", 0))], horizon),
        "days": len({int(r["event_ts"]) // 86_400_000 for r in rows}),
        "hits": None, "precision": None, "expected_precision": None, "lift": None, "lift_low": None,
        "alert_episodes": 0,
    }
    if not alerts:
        return out
    hits = sum(int(r.get("move_hit", 0)) for r in alerts)
    precision = hits / len(alerts)
    expected = sum(base[r["symbol"]] for r in alerts) / len(alerts)
    eps = _episodes([int(r["event_ts"]) for r in alerts], horizon)
    low = clustered_low(precision, eps, z)
    out.update({"hits": hits, "precision": precision, "expected_precision": expected,
                "lift": precision / expected if expected > 0 else None,
                "lift_low": low / expected if expected > 0 else None, "alert_episodes": eps})
    return out


def summarize_weeks(logs_root: Path, *, days: int = 7) -> dict[str, Any]:
    """Is the edge holding? The confirmed comparison, week by week.

    Blocks of `days` UTC days from the first record. Each block measures its
    own per-coin base (a busier market raises it) and gets its own exact
    one-sided lower bound, family-wise over the blocks. Descriptive: the
    verdict stays the one pre-registered comparison over the whole ledger.
    """
    from amber.backtest.label_sweep import family_z
    from amber.monitoring.ledger import MIN_EPISODES

    rows = read_ledger_rows(Path(logs_root))
    if not rows:
        return {"blocks": [], "days": days}
    day_ms = 86_400_000
    day0 = min(int(r["event_ts"]) for r in rows) // day_ms
    groups: dict[int, list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault((int(r["event_ts"]) // day_ms - day0) // days, []).append(r)
    del rows
    z = family_z(len(groups))
    blocks = []
    for k in sorted(groups):
        b = _block_lift(groups[k], z, int(SPEC.horizon))
        b["start_ms"] = (day0 + k * days) * day_ms
        b["underpowered"] = b["alert_episodes"] < MIN_EPISODES
        blocks.append(b)
    return {"blocks": blocks, "days": days, "z": z, "min_episodes": MIN_EPISODES}


def format_weeks(w: dict[str, Any]) -> list[str]:
    def pct(v: Any) -> str:
        return "-" if v is None else f"{v * 100:.1f}%"

    def num(v: Any) -> str:
        return "-" if v is None else f"{v:.2f}"

    if not w.get("blocks"):
        return []
    lines = [f"По неделям: у каждой недели своя база монет; нижняя граница с поправкой на {len(w['blocks'])} "
             f"недель (z={w['z']:.2f}); меньше {w['min_episodes']} эпизодов — мало данных.",
             f"  {'неделя с':<10}{'дней':>5}{'предупр.':>9}{'эпиз.':>6}{'ход после':>10}{'ожидалось':>10}"
             f"{'lift':>6}{'ниж.гр.':>8}{'показано':>9}{'ход после':>10}"]
    for b in w["blocks"]:
        start = datetime.fromtimestamp(b["start_ms"] / 1000, tz=timezone.utc).strftime("%m-%d")
        shown_rate = b["shown_hits"] / b["shown"] if b["shown"] else None
        lines.append(f"  {start:<10}{b['days']:>5}{b['alerts']:>9}{b['alert_episodes']:>6}{pct(b['precision']):>10}"
                     f"{pct(b['expected_precision']):>10}{num(b['lift']):>6}{num(b['lift_low']):>8}"
                     f"{b['shown']:>9}{pct(shown_rate):>10}" + ("  мало данных" if b["underpowered"] else ""))
    return lines


SHOWN_RECENT_DAYS = 7


def summarize_shown(rows: list[dict[str, Any]], base: dict[str, float]) -> dict[str, Any]:
    """The running score of the warnings a person was shown (for the
    follow-up messages): how many, how many were followed by a 1% move, and
    how often calm bars of the same coins are followed by one anyway."""
    shown = [r for r in rows if int(r.get("notify", 0))]
    if not shown:
        return {"shown": 0}
    newest = max(int(r["event_ts"]) for r in shown)
    recent = [r for r in shown if int(r["event_ts"]) > newest - SHOWN_RECENT_DAYS * 86_400_000]
    return {
        "shown": len(shown),
        "hits": sum(int(r.get("move_hit", 0)) for r in shown),
        "expected_rate": sum(base.get(r["symbol"], 0.0) for r in shown) / len(shown),
        "since_ms": min(int(r["event_ts"]) for r in shown),
        "recent_days": SHOWN_RECENT_DAYS,
        "recent_shown": len(recent),
        "recent_hits": sum(int(r.get("move_hit", 0)) for r in recent),
    }


# --- Follow-ups: what happened after each shown warning (Telegram) ---------

FOLLOWUP_STATE_KEY = "ignition_followup_offset"
FOLLOWUP_MAX_LINES = 20


def new_followups(logs_root: Path, state: Any) -> list[dict[str, Any]]:
    """Shown warnings the pipeline has resolved since the last call.

    Reads the ignition ledger from a byte offset kept in state, complete lines
    only. The first call starts at the end, so a deploy does not replay weeks
    of outcomes into the chat.
    """
    path = Path(logs_root) / LEDGER_FILE
    if not path.exists():
        return []
    size = path.stat().st_size
    try:
        offset = int(state.get(FOLLOWUP_STATE_KEY))
    except (TypeError, ValueError):
        state.set(FOLLOWUP_STATE_KEY, size)
        return []
    if offset > size:  # rotated or truncated: resume from the end
        state.set(FOLLOWUP_STATE_KEY, size)
        return []
    out: list[dict[str, Any]] = []
    with path.open("rb") as fh:
        fh.seek(offset)
        data = fh.read(size - offset)
    end = data.rfind(b"\n") + 1  # a line still being written waits for the next call
    for line in data[:end].splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if int(r.get("notify", 0) or 0):
            out.append(r)
    state.set(FOLLOWUP_STATE_KEY, offset + end)
    return out


def _zone(utc_offset_h: float) -> timezone:
    from datetime import timedelta

    return timezone(timedelta(hours=utc_offset_h))


def _zone_name(utc_offset_h: float) -> str:
    if not utc_offset_h:
        return "UTC"
    minutes = round(abs(utc_offset_h) * 60)
    sign = "+" if utc_offset_h > 0 else "-"
    return f"UTC{sign}{minutes // 60}" + (f":{minutes % 60:02d}" if minutes % 60 else "")


def _followup_line(r: dict[str, Any], utc_offset_h: float = 0.0) -> str:
    when = datetime.fromtimestamp(int(r.get("emitted_ms") or r["event_ts"]) / 1000, tz=_zone(utc_offset_h))
    head = f"{r['symbol']} {when:%H:%M}"
    if r.get("prob") is not None:
        head += f" (P {float(r['prob']) * 100:.1f}%)"
    if r.get("status") != "ok":
        return f"❔ {head}: не проверено — пропуск в свечах"
    ft = r.get("first_touch")
    if ft is None:
        if r.get("max_up") is None:
            return f"❌ {head}: хода ≥1% не было"
        return (f"❌ {head}: хода ≥1% не было (максимум +{float(r['max_up']) * 100:.1f}% / "
                f"−{float(r['max_down']) * 100:.1f}%)")
    when_txt = f", через {int(r['touch_bars'])} мин" if r.get("touch_bars") is not None else ""
    if ft == 0:
        return f"✅ {head}: ход ≥1% был — обе стороны в одной минуте{when_txt}"
    return f"✅ {head}: ход ≥1% был — {'вверх' if ft > 0 else 'вниз'}{when_txt}"


def followup_text(rows: list[dict[str, Any]], summary: dict[str, Any] | None, utc_offset_h: float = 0.0) -> str:
    """One message for the warnings resolved in one scan, plus the running score.
    Times in UTC shifted by `utc_offset_h` (`ignition.display_utc_offset_hours`)."""
    lines = [f"Итоги предупреждений: был ли ход ≥1% в любую сторону за {int(SPEC.horizon)} мин после цены входа "
             f"(время {_zone_name(utc_offset_h)})"]
    lines += [_followup_line(r, utc_offset_h) for r in rows[:FOLLOWUP_MAX_LINES]]
    if len(rows) > FOLLOWUP_MAX_LINES:
        lines.append(f"…и ещё {len(rows) - FOLLOWUP_MAX_LINES}")
    st = (summary or {}).get("shown_stats") or {}
    if st.get("shown"):
        since = datetime.fromtimestamp(st["since_ms"] / 1000, tz=_zone(utc_offset_h))
        txt = (f"Счёт с {since:%d.%m}: показано {st['shown']}, ход был после {st['hits']} "
               f"({st['hits'] / st['shown'] * 100:.1f}%); у этих монет в обычной тишине "
               f"{st['expected_rate'] * 100:.1f}%.")
        if st.get("recent_shown"):
            txt += (f" За {st['recent_days']} дн.: {st['recent_shown']}, ход после {st['recent_hits']} "
                    f"({st['recent_hits'] / st['recent_shown'] * 100:.1f}%).")
        computed = (summary or {}).get("computed_at", "")
        if computed:
            try:
                at = datetime.fromisoformat(computed).astimezone(_zone(utc_offset_h))
                txt += f" Сводка на {at:%H:%M}."
            except ValueError:
                pass
        lines.append(txt)
    return "\n".join(lines)


# Probability bands for the forward reliability table.
PROB_BANDS = (0.0, 0.01, 0.02, 0.04, 0.08)


def summarize_calibration(rows: list[dict[str, Any]], horizon: int) -> dict[str, Any]:
    """When a warning says "P = x%", how often did a 1% move follow, forward?

    The shown probability is Platt-calibrated on training labels that follow
    the bid/ask mid; the ledger books a move when a candle's wick reaches 1%,
    which happens at least as often. So a forward rate BELOW the shown
    probability means the message over-promises, whatever the label detail.

    One comparison on the warnings a person is shown (mean shown P against
    the episode-clustered exact two-sided 95% interval of what followed),
    with the same day and episode floors as the money verdict. The bands over
    all calm bars are descriptive: they show whether a higher P ranks higher.
    """
    from amber.backtest.label_sweep import _episodes, clustered_high, clustered_low, family_z
    from amber.monitoring.ledger import DAY_MS, MIN_DAYS, MIN_EPISODES

    def band_of(p: float) -> int:
        k = 0
        for i, lo in enumerate(PROB_BANDS):
            if p >= lo:
                k = i
        return k

    scored = [r for r in rows if r.get("prob") is not None]
    bands: list[dict[str, Any]] = []
    for i, lo in enumerate(PROB_BANDS):
        hi = PROB_BANDS[i + 1] if i + 1 < len(PROB_BANDS) else None
        mine = [r for r in scored if band_of(float(r["prob"])) == i]
        bands.append({
            "lo": lo, "hi": hi, "bars": len(mine),
            "mean_prob": (sum(float(r["prob"]) for r in mine) / len(mine)) if mine else None,
            "hit_rate": (sum(int(r.get("move_hit", 0)) for r in mine) / len(mine)) if mine else None,
            "episodes": _episodes([int(r["event_ts"]) for r in mine], horizon) if mine else 0,
        })

    shown = [r for r in scored if int(r.get("notify", 0))]
    out: dict[str, Any] = {"bands": bands, "shown": len(shown), "min_episodes": MIN_EPISODES, "min_days": MIN_DAYS}
    if not shown:
        out["verdict"] = "no_warnings_yet"
        return out
    mean_p = sum(float(r["prob"]) for r in shown) / len(shown)
    rate = sum(int(r.get("move_hit", 0)) for r in shown) / len(shown)
    eps = _episodes([int(r["event_ts"]) for r in shown], horizon)
    days = len({int(r["event_ts"]) // DAY_MS for r in shown})
    z = family_z(2)  # two-sided 95%: over- or under-promising
    low, high = clustered_low(rate, eps, z), clustered_high(rate, eps, z)
    if eps < MIN_EPISODES or days < MIN_DAYS:
        verdict = "underpowered"
    elif high < mean_p:
        verdict = "overstated"
    elif low > mean_p:
        verdict = "understated"
    else:
        verdict = "consistent"
    out.update({"mean_prob": mean_p, "hit_rate": rate, "low": low, "high": high,
                "episodes": eps, "days": days, "verdict": verdict})
    return out


def _read_backfill(logs_root: Path) -> dict[tuple[str, int], dict[str, Any]]:
    path = logs_root / BRACKET_BACKFILL_FILE
    out: dict[tuple[str, int], dict[str, Any]] = {}
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            try:
                r = json.loads(line)
                out[(str(r["symbol"]), int(r["event_ts"]))] = r
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
    return out


def summarize_bracket(
    rows: list[dict[str, Any]],
    backfill: dict[tuple[str, int], dict[str, Any]],
    horizon: int,
) -> dict[str, Any]:
    """Does trading the bracket on every shown warning pay, after costs?

    One pre-registered rule, so one comparison: the episode-clustered mean net
    result per trade must have a one-sided 95% lower bound above 0, over at
    least `ledger.MIN_EPISODES` episodes and `ledger.MIN_DAYS` days — the same
    floors the main ledger's money verdict uses. Unfilled brackets are not
    trades and are counted separately.
    """
    from amber.backtest.label_sweep import family_z
    from amber.monitoring.ledger import BRACKET_COST, DAY_MS, MIN_DAYS, MIN_EPISODES, _episode_means, _mean_low

    shown = []
    for r in rows:
        if not int(r.get("notify", 0)):
            continue
        if "bracket_net" not in r:
            b = backfill.get((str(r["symbol"]), int(r["event_ts"])))
            if b is None:
                continue  # resolved before the bracket existed, not yet backfilled
            r = {**r, "bracket_side": b.get("bracket_side"), "bracket_net": b.get("bracket_net")}
        shown.append(r)
    traded = [r for r in shown if r.get("bracket_net") is not None]
    nets = [float(r["bracket_net"]) for r in traded]
    ep_means = _episode_means(traded, "bracket_net", horizon)
    low = _mean_low(ep_means, family_z(1))
    days = len({int(r["event_ts"]) // DAY_MS for r in traded})
    if len(ep_means) < MIN_EPISODES or days < MIN_DAYS:
        verdict = "underpowered"
    elif low is not None and low > 0:
        verdict = "profitable"
    else:
        verdict = "not_shown_profitable"
    return {
        "trigger": BRACKET_TRIGGER,
        "cost": BRACKET_COST,
        "shown_scored": len(shown),
        "filled": len(traded),
        "wins": sum(1 for v in nets if v > 0),
        "mean_net": (sum(nets) / len(nets)) if nets else None,
        "total_net": sum(nets),
        "mean_net_low": low,
        "episodes": len(ep_means),
        "days": days,
        "min_episodes": MIN_EPISODES,
        "min_days": MIN_DAYS,
        "verdict": verdict,
    }


SUMMARY_FILE = "ignition_summary.json"


def save_summary(logs_root: Path, summary: dict[str, Any]) -> None:
    """Published by the pipeline every 30 min. The ignition ledger grows by
    ~7,800 calm bars a day; re-reading it on every 15-second dashboard refresh
    is how the dashboard once took minutes to load."""
    logs_root = Path(logs_root)
    logs_root.mkdir(parents=True, exist_ok=True)
    tmp = logs_root / (SUMMARY_FILE + ".tmp")
    tmp.write_text(json.dumps({**summary, "computed_at": datetime.now(timezone.utc).isoformat()}), encoding="utf-8")
    tmp.replace(logs_root / SUMMARY_FILE)


def load_summary(logs_root: Path) -> dict[str, Any] | None:
    try:
        data = json.loads((Path(logs_root) / SUMMARY_FILE).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def format_ignition_summary(s: dict[str, Any]) -> str:
    def pct(v: Any) -> str:
        return "-" if v is None else f"{v * 100:.2f}%"

    verdicts = {
        "no_alerts_yet": "предупреждений ещё не было",
        "underpowered": f"мало данных: нужно ≥{s['min_days']} дней и ≥{s['min_move_episodes']} независимых ходов",
        "confirmed": "ПОДТВЕРЖДЕНО: предупреждения опережают ходы чаще, чем обычная тишина тех же монет",
        "not_confirmed": "НЕ подтверждено: на новых данных предупреждения не лучше обычной тишины тех же монет",
    }
    lines = [
        "Предупреждения о зарождении — проверка вперёд",
        f"спокойных баров: {s['calm_bars']} · дней: {s['days']} · независимых ходов из тишины: {s['move_episodes']}",
        f"предупреждений (порог): {s['alerts']} · показано бы человеку (пауза 30 мин): {s['notified']}",
    ]
    if s.get("hits") is not None:
        lines.append(
            f"после предупреждения ход был в {pct(s['precision'])} случаев; ожидалось бы {pct(s['expected_precision'])} "
            f"для обычной тишины тех же монет · lift {s['lift']:.2f}, нижняя граница {s['lift_low']:.2f} "
            f"({s['alert_episodes']} эпизодов)"
        )
    lines.append(f"ИТОГ: {s['verdict']} — {verdicts.get(s['verdict'], '')}")
    b = s.get("bracket")
    if b:
        lines += ["", *format_bracket(b)]
    e = s.get("extended") or {}
    if e.get("alerts"):
        lines += ["", "Предупреждения по расширенным порогам (монеты, где за последние ~4,5 дня мало тишины; "
                      "с 2026-12-08, проверяются отдельно):"]
        if e.get("lift") is not None:
            lines.append(f"предупреждений {e['alerts']} (показано {e['shown']}) · ход после {pct(e['precision'])}, "
                         f"ожидалось {pct(e['expected_precision'])} · lift {e['lift']:.2f}, нижняя граница "
                         f"{e['lift_low']:.2f} ({e['alert_episodes']} эпизодов, {e['days']} дн.)")
        ext_verdicts = {
            "underpowered": "мало данных: нужно ≥7 дней и ≥30 эпизодов таких предупреждений",
            "confirmed": "опережают ходы чаще, чем обычная тишина тех же монет",
            "not_confirmed": "не лучше обычной тишины тех же монет",
        }
        lines.append(f"ИТОГ расширенных: {e['verdict']} — {ext_verdicts.get(e['verdict'], '')}")
    c = s.get("calibration")
    if c:
        lines += ["", "Вероятность модели (показывалась до 2026-12-08):", *format_calibration(c)]
    cw = s.get("calibration_wick")
    if cw:
        lines += ["", "Вероятность, пересчитанная по фитилям (показывается с 2026-12-08):", *format_calibration(cw)]
    return "\n".join(lines)


def format_calibration(c: dict[str, Any]) -> list[str]:
    def pct(v: Any) -> str:
        return "-" if v is None else f"{v * 100:.1f}%"

    lines = ["Честность показанной вероятности (ход ≥1% за 30 мин, по фитилям свечей):"]
    for b in c["bands"]:
        rng = f"{b['lo'] * 100:.0f}–{b['hi'] * 100:.0f}%" if b["hi"] is not None else f"≥{b['lo'] * 100:.0f}%"
        lines.append(f"  P {rng:>6}: баров {b['bars']:>6} · средняя P {pct(b['mean_prob']):>6} · "
                     f"ход был {pct(b['hit_rate']):>6} · эпизодов {b['episodes']}")
    if c.get("mean_prob") is not None:
        lines.append(
            f"показанные предупреждения: {c['shown']} · обещано в среднем {pct(c['mean_prob'])} · "
            f"случилось {pct(c['hit_rate'])} (95%: {pct(c['low'])}–{pct(c['high'])}, "
            f"{c['episodes']} эпизодов, {c['days']} дн.)"
        )
    verdicts = {
        "no_warnings_yet": "показанных предупреждений ещё не было",
        "underpowered": f"мало данных: нужно ≥{c['min_episodes']} эпизодов за ≥{c['min_days']} дней",
        "consistent": "показанная вероятность честная: случилось столько, сколько обещано",
        "overstated": "показанная вероятность ЗАВЫШЕНА: ход случается реже, чем пишет сообщение",
        "understated": "показанная вероятность ЗАНИЖЕНА: ход случается чаще, чем пишет сообщение",
    }
    lines.append(f"ИТОГ вероятности: {c['verdict']} — {verdicts.get(c['verdict'], '')}")
    return lines


def format_bracket(b: dict[str, Any]) -> list[str]:
    def bps(v: Any) -> str:
        return "-" if v is None else f"{v * 1e4:+.1f} bps"

    verdicts = {
        "underpowered": f"мало данных: нужно ≥{b['min_episodes']} эпизодов сделок за ≥{b['min_days']} дней",
        "profitable": "ПРИБЫЛЬНО: нижняя граница результата на сделку выше нуля после комиссий",
        "not_shown_profitable": "прибыльность НЕ показана: нижняя граница результата на сделку не выше нуля",
    }
    win = f"{b['wins'] / b['filled'] * 100:.0f}%" if b["filled"] else "-"
    return [
        f"Брекет на показанных предупреждениях (стоп-ордера ±{b['trigger'] * 100:.1f}%, стоп-лосс на "
        f"противоположном, цель 1%, издержки {b.get('cost', 0) * 100:.2f}% на круг):",
        f"оценено показанных: {b['shown_scored']} · сработал брекет: {b['filled']} · выигрышных: {win} · "
        f"эпизодов: {b['episodes']} · дней: {b['days']}",
        f"результат на сделку: среднее {bps(b['mean_net'])}, нижняя граница {bps(b['mean_net_low'])} · "
        f"сумма {b['total_net'] * 100:+.2f}% (по 1 позиции на сделку)",
        f"ИТОГ брекета: {b['verdict']} — {verdicts.get(b['verdict'], '')}",
    ]
