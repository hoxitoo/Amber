"""Fade the extreme move: short after a pump, buy after a dump (roadmap D12).

The owner's idea (2026-10-17, widened 2026-11-22): after a coin pumps hard
in 24 hours, short it, expecting the dump; mirrored, after a hard dump, buy
it, expecting the bounce. Every direction test so far looked for the side in
the minutes before a move (order book, flow, the move's own first bar) and
found nothing. This one takes the side from a different mechanism -
overshoot and return after an extreme move - over hours to days, where fees
are small next to the targets.

Everything below was fixed on 2026-11-22, before the study saw real data,
and is not tuned afterwards: a rule chosen after looking would be fitted to
the history it is judged on.

Data. Hourly bars and funding of every USDT-margined perpetual in the public
Binance archive, delisted coins included (a study of survivors only would
miss exactly the coins that pumped and died). Binance stands in for Bybit,
whose API lists no delisted contracts; Bybit lists more small coins, which
this cannot see.

Event, at the close of hour t, the coin having at least 7 days of bars:
- pump (`short`): close >= the 24 h low x (1 + T);
- dump (`long`): close <= the 24 h high / (1 + T) - the same move in log
  terms, so T = 30 / 50 / 100% means -23 / -33 / -50%.
T in {30%, 50%, 100%}. An event is the first hour the condition holds after
it did not; one trade per arm and coin at a time. The base is that 24 h low
(pump) or high (dump); the extreme is the highest high (pump) or lowest low
(dump) after the base bar (from the base bar itself only its close), kept up
to date until entry.

Entries (`entry`):
- `now`: market order at the next hour's open.
- `turn`: after the first UTC 4H bar ending after the event that closes
  against the move (red after a pump, green after a dump), market order at
  the next hour's open; at most 72 h of waiting.
- `off`: a stop order 20% of the move back from the extreme (the level
  follows the extreme while waiting); at most 72 h.

Exits. Target: halfway back from the extreme to the base. Stop: 10% of the
move beyond the extreme. Out after 72 h at the close. Bars do not say what
happened first inside them, so a bar touching both is a stop; a gap through
a level fills at the open; the hour a stop order fills in can stop the trade
but not take its profit.

Costs. Taker 0.055% on market entries, stops and timeouts, maker 0.02% on
the target; slippage on every taker fill by the coin's 24 h quote volume at
the event: >= $50M 0.05%, $5-50M 0.15%, $1-5M 0.40%; under $1M the event
is not traded. Real funding while the position is open (a short receives
positive funding, a long pays it).

Fills. An hourly bar hides the path inside the hour, and a pumped coin's
hour can span 20-30%. A stop - or the `off` stop order - crossed inside an
hour is therefore booked twice: at its level (`level`; optimistic, since in
a squeeze a stop fills beyond its level) and at that hour's far extreme
(`worst`; the worst price the hour traded). Market entries at an open,
targets (resting limits, never better than their level unless the hour
opens beyond it) and timeouts are the same either way. The first null
fixture showed why both are needed: with moves that jump inside the hour,
level fills alone found +2% to +48% a trade in a market with no memory.

Verdict, per arm (3 sizes x 3 entries x 2 sides = 18): trades entered within
72 h of each other, on any coin, are one episode (crashes and alt seasons
move hundreds of coins together); the episode-clustered mean net result per
trade, one-sided, family-wise over 18 arms, from at least 30 episodes.
Control: for every trade, the same side, stop and target distances and
costs, entered at the same hour 7, 14, 21 and 28 days before and after,
unless that hour falls within 6 days after any event of the coin on that
side; booked with the same fills.
- `beats_control`: lower bound above 0 under worst fills, and above the
  control's mean booked the same way.
- `matched_by_control`: lower bound above 0 under worst fills, not above the
  control: it earns from the coin, not from the pump.
- `depends_on_fills`: above 0 and above the control only with level fills;
  hourly bars cannot settle it, minute data would.
- `not_profitable`; `underpowered` (under 30 episodes).

What a winning arm would add: the target hit rate is what an alert's
"confidence" could honestly say, and only for that arm's own rules.
"""

from __future__ import annotations

from typing import Any

import numpy as np

HOUR_MS = 3_600_000
LOOKBACK = 24
MIN_HISTORY = 168
WAIT = 72
HOLD = 72
TARGET_SHARE = 0.5
STOP_SHARE = 0.10
OFF_SHARE = 0.20
TAKER, MAKER = 0.00055, 0.0002
SLIP_TIERS = ((50e6, 0.0005), (5e6, 0.0015), (1e6, 0.0040))
MIN_QVOL = 1e6
CONTROL_DAYS = (-28, -21, -14, -7, 7, 14, 21, 28)
CONTROL_GUARD = WAIT + HOLD  # hours after an event a control may not start in
MIN_EPISODES = 30

THRESHOLDS = (0.30, 0.50, 1.00)
ENTRIES = ("now", "turn", "off")
SIDES = (-1, 1)  # -1: short after a pump; +1: long after a dump
ARMS = tuple((thr, e, s) for s in SIDES for thr in THRESHOLDS for e in ENTRIES)


def arm_name(thr: float, entry: str, side: int) -> str:
    return f"{'pump/short' if side < 0 else 'dump/long'}/{int(round(thr * 100))}%/{entry}"


def slippage(qvol_24h: float) -> float | None:
    for floor, slip in SLIP_TIERS:
        if qvol_24h >= floor:
            return slip
    return None


class Series:
    """One coin's hourly bars as arrays, plus 24 h rolling extremes and volume."""

    def __init__(self, d: dict[str, Any]):
        self.hour = np.asarray(d["hour"], dtype=np.int64)
        self.o = np.asarray(d["open"], dtype=np.float64)
        self.h = np.asarray(d["high"], dtype=np.float64)
        self.l = np.asarray(d["low"], dtype=np.float64)
        self.c = np.asarray(d["close"], dtype=np.float64)
        self.qv = np.asarray(d.get("qvol", np.zeros(len(self.hour))), dtype=np.float64)
        self.f_ts = np.asarray(d.get("f_ts", []), dtype=np.int64)
        self.f_rate = np.asarray(d.get("f_rate", []), dtype=np.float64)
        self.n = n = self.hour.size
        self.ok = np.zeros(n, dtype=bool)  # the last 24 bars are 24 consecutive hours
        self.lo24 = np.full(n, np.nan)
        self.hi24 = np.full(n, np.nan)
        self.qv24 = np.zeros(n)
        if n >= LOOKBACK:
            from numpy.lib.stride_tricks import sliding_window_view as win

            k = LOOKBACK - 1
            self.ok[k:] = (self.hour[k:] - self.hour[:-k]) == k
            self.lo24[k:] = win(self.l, LOOKBACK).min(axis=1)
            self.hi24[k:] = win(self.h, LOOKBACK).max(axis=1)
            self.qv24[k:] = win(self.qv, LOOKBACK).sum(axis=1)
        self.ok[:MIN_HISTORY] = False
        self.ok &= (self.l > 0) & np.isfinite(self.lo24) & (self.lo24 > 0)

    def condition(self, thr: float, side: int) -> np.ndarray:
        if side < 0:
            return self.ok & (self.c >= self.lo24 * (1 + thr))
        return self.ok & (self.c <= self.hi24 / (1 + thr))

    def edges(self, thr: float, side: int) -> np.ndarray:
        cond = self.condition(thr, side)
        prev = np.concatenate(([False], cond[:-1]))
        return np.nonzero(cond & ~prev)[0]

    def funding(self, start_ms: int, end_ms: int) -> float:
        if self.f_ts.size == 0:
            return 0.0
        i, j = np.searchsorted(self.f_ts, [start_ms, end_ms], side="right")
        return float(self.f_rate[i:j].sum())


def _base_extreme(s: Series, t: int, side: int) -> tuple[float, float]:
    """The 24 h base and the extreme reached since it, through bar t.

    The base bar's own high (low) may have come before its low (high), so
    from that bar only its close counts towards the extreme.
    """
    lo, hi = t - LOOKBACK + 1, t + 1
    if side < 0:
        b = lo + int(np.argmin(s.l[lo:hi]))
        ext = float(s.h[t]) if b == t else max(float(s.c[b]), float(s.h[b + 1:hi].max()))
        return float(s.l[b]), ext
    b = lo + int(np.argmax(s.h[lo:hi]))
    ext = float(s.l[t]) if b == t else min(float(s.c[b]), float(s.l[b + 1:hi].min()))
    return float(s.h[b]), ext


def _levels(base: float, extreme: float, side: int) -> tuple[float, float]:
    """(target, stop) for a trade fading the move from base to extreme."""
    move = abs(extreme - base)
    target = extreme + (base - extreme) * TARGET_SHARE
    stop = extreme + STOP_SHARE * move if side < 0 else extreme - STOP_SHARE * move
    return target, stop


def find_entry(s: Series, t: int, entry: str, side: int, fills: str = "level") -> dict[str, Any] | None:
    """Where an arm enters after an event at bar t, using no bar after the entry."""
    base, extreme = _base_extreme(s, t, side)
    worse = max if side < 0 else min  # the extreme moves further this way
    if entry == "now":
        e = t + 1
        if e >= s.n or s.hour[e] != s.hour[t] + 1:
            return None
        return {"bar": e, "px": float(s.o[e]), "base": base, "extreme": extreme, "fill_bar": False}
    last_hour = s.hour[t] + WAIT
    for j in range(t + 1, s.n):
        if s.hour[j] > last_hour:
            return None
        if entry == "off":
            # The level follows the extreme through the previous hour; this
            # hour's own high (low) may come before or after the fill.
            move = abs(extreme - base)
            level = extreme - OFF_SHARE * move if side < 0 else extreme + OFF_SHARE * move
            # A gap through the level fills at the open; otherwise at the level,
            # or under `worst` at the hour's far extreme (sold at its low).
            if side < 0 and s.l[j] <= level:
                px = s.o[j] if s.o[j] <= level else (level if fills == "level" else s.l[j])
                return {"bar": j, "px": float(px), "base": base, "extreme": extreme, "fill_bar": True}
            if side > 0 and s.h[j] >= level:
                px = s.o[j] if s.o[j] >= level else (level if fills == "level" else s.h[j])
                return {"bar": j, "px": float(px), "base": base, "extreme": extreme, "fill_bar": True}
            extreme = worse(extreme, float(s.h[j] if side < 0 else s.l[j]))
            continue
        # turn: the 4H bar (UTC) ending with hour j, all four hours present
        extreme = worse(extreme, float(s.h[j] if side < 0 else s.l[j]))
        if s.hour[j] % 4 != 3 or j < 3 or s.hour[j - 3] != s.hour[j] - 3:
            continue
        o4, c4 = s.o[j - 3], s.c[j]
        if (side < 0 and c4 < o4) or (side > 0 and c4 > o4):
            e = j + 1
            if e >= s.n or s.hour[e] != s.hour[j] + 1 or s.hour[e] > last_hour + 1:
                return None
            return {"bar": e, "px": float(s.o[e]), "base": base, "extreme": extreme, "fill_bar": False}
    return None


def run_trade(s: Series, side: int, e: int, px: float, stop: float, target: float, *, fill_bar: bool,
              slip: float, fills: str = "level") -> dict[str, Any] | None:
    """Exit of one position entered at bar e at price px; None without a bar to hold.

    `fills`: a stop crossed inside an hour fills at its level (`level`) or at
    that hour's far extreme (`worst`). A target is a resting limit and fills at
    its level, or at the open when the hour opens beyond it.
    """
    if e >= s.n:
        return None
    end_hour = s.hour[e] + HOLD
    xbar, xpx, reason = None, None, None
    k = e
    for k in range(e, s.n):
        if s.hour[k] >= end_hour:
            k -= 1
            break
        first = k == e
        hi, lo, op = s.h[k], s.l[k], s.o[k]
        if side < 0:
            if not first and op >= stop:
                xbar, xpx, reason = k, float(op), "stop"
            elif hi >= stop:
                xbar, xpx, reason = k, (stop if fills == "level" else float(hi)), "stop"
            elif fill_bar and first:
                continue
            elif not first and op <= target:
                xbar, xpx, reason = k, float(op), "target"
            elif lo <= target:
                xbar, xpx, reason = k, target, "target"
        else:
            if not first and op <= stop:
                xbar, xpx, reason = k, float(op), "stop"
            elif lo <= stop:
                xbar, xpx, reason = k, (stop if fills == "level" else float(lo)), "stop"
            elif fill_bar and first:
                continue
            elif not first and op >= target:
                xbar, xpx, reason = k, float(op), "target"
            elif hi >= target:
                xbar, xpx, reason = k, target, "target"
        if reason:
            break
    if reason is None:
        if k < e:
            return None
        xbar, xpx = k, float(s.c[k])
        reason = "end" if k == s.n - 1 and s.hour[k] < end_hour - 1 else "timeout"  # end: delisted or data end
    gross = (xpx / px - 1.0) if side > 0 else (1.0 - xpx / px)
    taker_fills = 1 + (reason != "target")
    fees = TAKER + (MAKER if reason == "target" else TAKER) + slip * taker_fills
    entry_ms = int(s.hour[e]) * HOUR_MS + (HOUR_MS // 2 if fill_bar else 1000)
    exit_ms = int(s.hour[xbar]) * HOUR_MS + (HOUR_MS - 1 if reason in ("timeout", "end") else HOUR_MS // 2)
    fund = s.funding(entry_ms, exit_ms)
    return {"entry_ms": entry_ms, "exit_ms": exit_ms, "exit_bar": int(xbar), "reason": reason,
            "gross": gross, "net": gross - fees - side * fund, "funding": -side * fund}


def arm_trades(s: Series, thr: float, entry: str, side: int, symbol: str = "",
               fills: str = "level") -> tuple[list[dict], int]:
    """(trades, events skipped for volume) of one arm on one coin, never overlapping."""
    trades: list[dict[str, Any]] = []
    skipped = 0
    busy_until = -1
    for t in s.edges(thr, side).tolist():
        if t <= busy_until:
            continue
        slip = slippage(float(s.qv24[t]))
        if slip is None:
            skipped += 1
            busy_until = t
            continue
        ent = find_entry(s, t, entry, side, fills)
        if ent is None:
            busy_until = t + 1
            continue
        target, stop = _levels(ent["base"], ent["extreme"], side)
        px = ent["px"]
        if not ((side < 0 and target < px < stop) or (side > 0 and stop < px < target)):
            busy_until = ent["bar"]
            continue
        res = run_trade(s, side, ent["bar"], px, stop, target, fill_bar=ent["fill_bar"], slip=slip, fills=fills)
        if res is None:
            busy_until = ent["bar"]
            continue
        trades.append({"symbol": symbol, "event_hour": int(s.hour[t]), "entry_px": px, "stop": stop,
                       "target": target, "slip": slip, "move": abs(ent["extreme"] - ent["base"]) / ent["base"],
                       **res})
        busy_until = res["exit_bar"]
    return trades, skipped


def control_trades(s: Series, trades: list[dict[str, Any]], side: int, guard_hours: np.ndarray,
                   fills: str = "level") -> list[dict]:
    """The same distances and costs at the same hour on nearby days, away from events."""
    out = []
    for tr in trades:
        e_hour = tr["entry_ms"] // HOUR_MS
        up = abs(tr["stop"] / tr["entry_px"] - 1)
        down = abs(tr["target"] / tr["entry_px"] - 1)
        for d in CONTROL_DAYS:
            h = e_hour + 24 * d
            i = int(np.searchsorted(s.hour, h))
            if i >= s.n or s.hour[i] != h or i < MIN_HISTORY:
                continue
            k = np.searchsorted(guard_hours, h, side="right")
            if k and h - guard_hours[k - 1] < CONTROL_GUARD:
                continue
            px = float(s.o[i])
            if px <= 0:
                continue
            stop = px * (1 + up) if side < 0 else px * (1 - up)
            target = px * (1 - down) if side < 0 else px * (1 + down)
            res = run_trade(s, side, i, px, stop, target, fill_bar=False, slip=tr["slip"], fills=fills)
            if res:
                out.append(res)
    return out


def _episode_means(trades: list[dict[str, Any]]) -> list[float]:
    groups: list[list[float]] = []
    anchor = None
    for tr in sorted(trades, key=lambda x: x["entry_ms"]):
        if anchor is None or tr["entry_ms"] - anchor > HOLD * HOUR_MS:
            groups.append([])
            anchor = tr["entry_ms"]
        groups[-1].append(tr["net"])
    return [sum(g) / len(g) for g in groups]


def _mean(v: list[float]) -> float | None:
    return sum(v) / len(v) if v else None


FILLS = ("level", "worst")


def _arm_stats(tr: list[dict[str, Any]], ctrl: list[dict[str, Any]], z: float) -> dict[str, Any]:
    from amber.monitoring.ledger import _mean_low

    tr = sorted(tr, key=lambda x: x["entry_ms"])
    nets = [x["net"] for x in tr]
    eps = _episode_means(tr)
    half = len(nets) // 2
    return {
        "trades": len(tr), "episodes": len(eps), "coins": len({x["symbol"] for x in tr}),
        "target_rate": (sum(x["reason"] == "target" for x in tr) / len(tr)) if tr else None,
        "stop_rate": (sum(x["reason"] == "stop" for x in tr) / len(tr)) if tr else None,
        "win_rate": (sum(v > 0 for v in nets) / len(nets)) if nets else None,
        "mean_gross": _mean([x["gross"] for x in tr]), "mean_net": _mean(nets),
        "mean_funding": _mean([x["funding"] for x in tr]),
        "mean_net_low": _mean_low(eps, z), "worst": min(nets) if nets else None,
        "control_mean": _mean([x["net"] for x in ctrl]), "control_trades": len(ctrl),
        "first_half": _mean(nets[:half]), "second_half": _mean(nets[half:]),
        "median_move": float(np.median([x["move"] for x in tr])) if tr else None,
    }


def verdict(level: dict[str, Any], worst: dict[str, Any]) -> str:
    """Profit must survive worst-case fills to count; see the module docstring."""
    if level["episodes"] < MIN_EPISODES:
        return "underpowered"
    lw, cw = worst["mean_net_low"], worst["control_mean"]
    if worst["episodes"] >= MIN_EPISODES and lw is not None and lw > 0:
        return "beats_control" if cw is not None and lw > cw else "matched_by_control"
    ll, cl = level["mean_net_low"], level["control_mean"]
    if ll is not None and ll > 0 and (cl is None or ll > cl):
        return "depends_on_fills"
    return "not_profitable"


def run_study(load: Any, symbols: list[str], *, costs: bool = True) -> dict[str, Any]:
    """`load(symbol)` returns one coin's arrays; coins are processed one at a time."""
    from amber.backtest.label_sweep import family_z

    global TAKER, MAKER, SLIP_TIERS
    saved = (TAKER, MAKER, SLIP_TIERS)
    if not costs:  # for null fixtures: the volume floor still applies
        TAKER, MAKER, SLIP_TIERS = 0.0, 0.0, tuple((floor, 0.0) for floor, _ in SLIP_TIERS)
    keys = [(arm, f) for arm in ARMS for f in FILLS]
    trades: dict[tuple, list[dict]] = {k: [] for k in keys}
    control: dict[tuple, list[dict]] = {k: [] for k in keys}
    skipped = {arm: 0 for arm in ARMS}
    coins = 0
    first_ms = last_ms = None
    try:
        for sym in symbols:
            d = load(sym)
            if d is None or len(d["hour"]) <= MIN_HISTORY:
                continue
            s = Series(d)
            coins += 1
            a_ms, b_ms = int(s.hour[0]) * HOUR_MS, int(s.hour[-1]) * HOUR_MS
            first_ms = a_ms if first_ms is None else min(first_ms, a_ms)
            last_ms = b_ms if last_ms is None else max(last_ms, b_ms)
            guards = {side: s.hour[s.edges(min(THRESHOLDS), side)] for side in SIDES}
            for arm in ARMS:
                thr, entry, side = arm
                for f in FILLS:
                    got, skip = arm_trades(s, thr, entry, side, sym, fills=f)
                    trades[(arm, f)] += got
                    control[(arm, f)] += control_trades(s, got, side, guards[side], fills=f)
                    if f == "level":
                        skipped[arm] += skip
    finally:
        TAKER, MAKER, SLIP_TIERS = saved

    z = family_z(len(ARMS))
    arms_out = []
    for arm in ARMS:
        thr, entry, side = arm
        level = _arm_stats(trades[(arm, "level")], control[(arm, "level")], z)
        worst = _arm_stats(trades[(arm, "worst")], control[(arm, "worst")], z)
        arms_out.append({"arm": arm_name(thr, entry, side), "side": side, "threshold": thr, "entry": entry,
                         **level, "skipped_low_volume": skipped[arm], "worst_fills": worst,
                         "verdict": verdict(level, worst)})
    return {"z": z, "arms": arms_out, "coins": coins, "costs": costs, "min_episodes": MIN_EPISODES,
            "period": (first_ms, last_ms)}


def format_study(r: dict[str, Any]) -> str:
    from datetime import datetime, timezone

    def pc(v, digits=1):
        return "-" if v is None else f"{v * 100:+.{digits}f}"

    def rate(v):
        return "-" if v is None else f"{v * 100:.0f}%"

    def day(ms):
        return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")

    a, b = r["period"] if r.get("period") and r["period"][0] else (0, 0)
    lines = [
        "Шорт после пампа / лонг после дампа, часовые свечи, все USDT-фьючерсы Binance (вкл. делистнутые)",
        f"монет: {r['coins']} · {day(a)} — {day(b)} · вариантов {len(r['arms'])}, z={r['z']:.2f} · "
        f"вывод от {r['min_episodes']} эпизодов" + ("" if r.get("costs", True) else " · БЕЗ ИЗДЕРЖЕК"),
        "Результат в % на сделку после комиссий, проскальзывания и фандинга. «ур.» — стоп исполнен по уровню "
        "(оптимистично), «худш.» — по худшей цене часа (пессимистично).",
        "",
        f"{'вариант':<22}{'сделок':>7}{'эпиз.':>6}{'цель':>5}{'стоп':>5}"
        f"{'ур.':>7}{'гр.ур.':>7}{'контр.':>7}{'худш.':>7}{'гр.худш':>8}{'контр.':>7}"
        f"{'1-я п.':>7}{'2-я п.':>7}  итог",
    ]
    for x in r["arms"]:
        w = x["worst_fills"]
        lines.append(
            f"{x['arm']:<22}{x['trades']:>7}{x['episodes']:>6}{rate(x['target_rate']):>5}{rate(x['stop_rate']):>5}"
            f"{pc(x['mean_net']):>7}{pc(x['mean_net_low']):>7}{pc(x['control_mean']):>7}"
            f"{pc(w['mean_net']):>7}{pc(w['mean_net_low']):>8}{pc(w['control_mean']):>7}"
            f"{pc(x['first_half']):>7}{pc(x['second_half']):>7}  {x['verdict']}")
    by = {v: [x["arm"] for x in r["arms"] if x["verdict"] == v]
          for v in ("beats_control", "matched_by_control", "depends_on_fills")}
    lines.append("")
    if by["beats_control"]:
        lines.append("ИТОГ: прибыльно даже при худших исполнениях и лучше контроля: " + ", ".join(by["beats_control"]))
    elif by["matched_by_control"]:
        lines.append("ИТОГ: в плюсе, но не лучше той же сделки в другие дни на тех же монетах (деньги от монеты, "
                     "не от пампа): " + ", ".join(by["matched_by_control"]))
    elif by["depends_on_fills"]:
        lines.append("ИТОГ: плюс только при исполнении стопов по уровню; часовые свечи этого не решают, нужны "
                     "минутные: " + ", ".join(by["depends_on_fills"]))
    else:
        lines.append("ИТОГ: ни один вариант не показал прибыли после издержек с учётом поправки")
    lines.append("«цель» — доля сделок, дошедших до цели: это и есть честная «уверенность» варианта.")
    return "\n".join(lines)
