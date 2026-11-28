"""Pump fade / dump bounce study (amber/backtest/pump.py) against known answers.

Validated before it saw real data (CLAUDE.md rule 2), at the real arm count
(18): a market with no memory after a jump must show no profitable arm at
zero cost; a market that retraces after jumps must be found; a market that
keeps going after jumps must not be called profitable; a market where every
coin bleeds must read `matched_by_control`, not as a pump effect.
"""

import unittest

import numpy as np

from amber.backtest import pump as P

H0 = 480_000  # an hour index divisible by 4, i.e. a UTC 4H boundary


def _coin(rows, qvol=1e8, funding=()):
    """rows: (open, high, low, close) per hour from H0."""
    a = np.array(rows, dtype=float)
    return {"hour": np.arange(H0, H0 + len(rows)), "open": a[:, 0], "high": a[:, 1], "low": a[:, 2],
            "close": a[:, 3], "qvol": np.full(len(rows), qvol / 24),
            "f_ts": np.array([f[0] for f in funding], dtype=np.int64),
            "f_rate": np.array([f[1] for f in funding], dtype=float)}


FLAT = (100.0, 100.0, 100.0, 100.0)


def _pump_at(t=200, close=135.0, high=136.0, after=None, n_after=100):
    """Flat at 100 until bar t, which closes at `close`; then `after` rows (default flat at close)."""
    rows = [FLAT] * t + [(100.0, high, 100.0, close)]
    rows += after if after is not None else [(close, close, close, close)] * n_after
    return rows


class TestRules(unittest.TestCase):
    def test_event_entry_and_levels(self):
        s = P.Series(_coin(_pump_at()))
        self.assertEqual(s.edges(0.30, -1).tolist(), [200])
        self.assertEqual(s.edges(0.50, -1).tolist(), [])
        tr, skipped = P.arm_trades(s, 0.30, "now", -1)
        self.assertEqual((len(tr), skipped), (1, 0))
        t = tr[0]
        self.assertEqual(t["entry_px"], 135.0)  # the next hour's open
        self.assertAlmostEqual(t["target"], 118.0)  # halfway from the 136 high back to the 100 base
        self.assertAlmostEqual(t["stop"], 139.6)  # 10% of the move above the high
        self.assertEqual(t["reason"], "timeout")
        self.assertAlmostEqual(t["gross"], 0.0)  # flat after entry: nothing gained or lost

    def test_a_bar_touching_both_levels_is_a_stop(self):
        both = [(135.0, 140.0, 117.0, 120.0)] + [(120.0,) * 4] * 80
        tr, _ = P.arm_trades(P.Series(_coin(_pump_at(after=both))), 0.30, "now", -1)
        self.assertEqual(tr[0]["reason"], "stop")
        self.assertAlmostEqual(tr[0]["gross"], 1 - 139.6 / 135.0)

    def test_a_gap_through_the_stop_fills_at_the_open(self):
        rows = [(135.0, 136.0, 134.0, 135.0), (150.0, 151.0, 149.0, 150.0)] + [(150.0,) * 4] * 80
        tr, _ = P.arm_trades(P.Series(_coin(_pump_at(after=rows))), 0.30, "now", -1)
        self.assertEqual(tr[0]["reason"], "stop")
        self.assertAlmostEqual(tr[0]["gross"], 1 - 150.0 / 135.0)

    def test_the_stop_order_fill_hour_cannot_take_profit(self):
        # off level: 136 - 0.2 * 36 = 128.8; that hour also reaches the target (118)
        rows = [(135.0, 135.5, 117.0, 125.0), (125.0, 125.0, 117.5, 118.5)] + [(118.5,) * 4] * 80
        tr, _ = P.arm_trades(P.Series(_coin(_pump_at(after=rows))), 0.30, "off", -1)
        self.assertAlmostEqual(tr[0]["entry_px"], 128.8)
        self.assertEqual(tr[0]["exit_bar"], 202)  # not the fill hour 201
        self.assertEqual(tr[0]["reason"], "target")

    def test_turn_waits_for_a_red_4h_bar_that_ends_after_the_event(self):
        # The event is hour 203, the last hour of the 4H bar 200-203, which is
        # red (it opened at 150) and must not count: it does not end after the
        # event. 204-207 is green, 208-211 red -> entry at the open of 212.
        rows = [(150.0,) * 4] * 200 + [(150.0, 150.0, 100.0, 100.0), (100.0,) * 4, (100.0,) * 4,
                                       (100.0, 136.0, 100.0, 135.0)]
        rows += [(135.0, 135.5, 134.0, 134.5), (134.5, 135.0, 134.0, 134.8), (134.8, 135.5, 134.5, 135.2),
                 (135.2, 135.8, 135.0, 135.6)]  # 204-207 green
        rows += [(135.6, 135.8, 134.0, 134.5), (134.5, 134.6, 133.5, 134.0), (134.0, 134.2, 133.0, 133.5),
                 (133.5, 133.6, 132.5, 133.0)]  # 208-211 red
        rows += [(132.5,) * 4] * 80
        s = P.Series(_coin(rows))
        self.assertEqual(s.edges(0.30, -1).tolist(), [203])
        ent = P.find_entry(s, 203, "turn", -1)
        self.assertEqual((ent["bar"], ent["px"], ent["base"], ent["extreme"]), (212, 132.5, 100.0, 136.0))

    def test_entries_do_not_depend_on_bars_after_them(self):
        # now: bar 201; off: fills in 201 (level 128.8); turn: 204-207 is red -> bar 208
        base_after = ([(135.0, 135.5, 127.0, 128.0)] + [(128.0, 129.0, 127.0, 128.0)] * 5
                      + [(128.0, 128.0, 127.0, 127.5)] + [(127.5, 128.0, 127.0, 127.8)] * 14)
        bars = {}
        for entry in P.ENTRIES:
            a = P.find_entry(P.Series(_coin(_pump_at(after=base_after + [(128.0,) * 4] * 80))), 200, entry, -1)
            bars[entry] = a["bar"]
            changed = base_after[:a["bar"] - 200] + [(300.0, 400.0, 10.0, 50.0)] * 100
            b = P.find_entry(P.Series(_coin(_pump_at(after=changed))), 200, entry, -1)
            self.assertEqual((a["bar"], a["px"], a["extreme"]), (b["bar"], b["px"], b["extreme"]), entry)
        self.assertEqual(bars, {"now": 201, "off": 201, "turn": 208})

    def test_a_thin_coin_is_not_traded(self):
        tr, skipped = P.arm_trades(P.Series(_coin(_pump_at(), qvol=5e5)), 0.30, "now", -1)
        self.assertEqual((tr, skipped), ([], 1))

    def test_a_short_receives_positive_funding(self):
        f_ms = (H0 + 210) * P.HOUR_MS
        s = P.Series(_coin(_pump_at(), funding=[(f_ms, 0.002)]))
        tr, _ = P.arm_trades(s, 0.30, "now", -1)
        self.assertAlmostEqual(tr[0]["funding"], 0.002)
        costs = 2 * P.TAKER + 2 * tr[0]["slip"]
        self.assertAlmostEqual(tr[0]["net"], tr[0]["gross"] - costs + 0.002)

    def test_the_dump_side_mirrors_the_pump_side(self):
        rows = [FLAT] * 200 + [(100.0, 100.0, 70.0, 75.0)] + [(75.0,) * 4] * 100  # -25% <= -23.1%
        s = P.Series(_coin(rows))
        self.assertEqual(s.edges(0.30, 1).tolist(), [200])
        tr, _ = P.arm_trades(s, 0.30, "now", 1)
        self.assertAlmostEqual(tr[0]["target"], 85.0)
        self.assertAlmostEqual(tr[0]["stop"], 67.0)

    def test_control_keeps_distances_and_avoids_hours_after_events(self):
        rows = _pump_at(t=900, n_after=900)
        s = P.Series(_coin(rows))
        tr, _ = P.arm_trades(s, 0.30, "now", -1)
        ctrl = P.control_trades(s, tr, -1, s.hour[s.edges(0.30, -1)])
        self.assertEqual(len(ctrl), 8)  # 7 days after entry is past the 6-day guard
        self.assertTrue(all(abs(c["gross"]) < 1e-12 for c in ctrl))  # same distances on flat stretches
        # Another event at hour 1000 puts the +7-day control (hour 1069) inside its guard.
        self.assertEqual(len(P.control_trades(s, tr, -1, np.array([H0 + 900, H0 + 1000]))), 7)


def _market(seed, mode, coins=24, hours=24 * 450, sigma=0.012, jump_every=150, drift=0.0, instant=False):
    """Coins whose price is a martingale, with rare one-hour jumps of 35-160% in
    log size (dumps more often than pumps of the same size, as a martingale needs).

    The path has 60 steps an hour. A jump is spread over its hour, so once it
    starts the rest of that hour is predictable - as a real pump trends within
    its hour - and a stop filled inside it at its level books a price that
    hourly bars cannot vouch for: on this martingale a short bracket (stop 7%,
    target 15%) booked at its levels makes +1.8% a trade, the same on the
    minute path itself (measured 2026-11-23). `instant` puts the whole jump in
    one step: the path skips past levels. Both are nulls for worst-case fills,
    which no path inside the hour can beat. After a jump: nothing (`null`), a
    60% retrace over 24 h (`revert`) or 40% more over 24 h (`momentum`)."""
    rng = np.random.default_rng(seed)
    sub = 60
    out = {}
    for k in range(coins):
        inc = rng.normal(-(sigma ** 2) / 2 / sub, sigma / np.sqrt(sub), hours * sub) + drift / sub
        t = 300
        while True:
            t += int(rng.exponential(jump_every)) + 1
            if t >= hours - 100:
                break
            size = np.log1p(rng.uniform(0.35, 1.6))
            # Up with probability 1 / (1 + e^size): the jump multiplies the price
            # by 1 on average, so the price stays a martingale. Equally likely
            # up and down in log terms would make every bracket with its target
            # beyond its stop pay (the first fixture did exactly that).
            sign = 1 if rng.random() < 1 / (1 + np.exp(size)) else -1
            if instant:
                inc[t * sub + 30] += sign * size
            else:
                inc[t * sub:(t + 1) * sub] += sign * size / sub
            follow = {"revert": -0.6, "momentum": 0.4}.get(mode, 0.0)
            if follow:
                inc[(t + 1) * sub:(t + 25) * sub] += follow * sign * size / (24 * sub)
        path = 100.0 * np.exp(np.cumsum(inc)).reshape(hours, sub)
        close = path[:, -1]
        open_ = np.concatenate(([100.0], close[:-1]))
        out[f"C{k:02d}"] = {"hour": np.arange(H0, H0 + hours), "open": open_,
                            "high": np.maximum(path.max(axis=1), open_), "low": np.minimum(path.min(axis=1), open_),
                            "close": close, "qvol": np.full(hours, 1e8 / 24),
                            "f_ts": np.zeros(0, dtype=np.int64), "f_rate": np.zeros(0)}
    return out


def _study(seed, mode, costs=True, **kw):
    m = _market(seed, mode, **kw)
    return P.run_study(m.get, sorted(m), costs=costs)


def _profitable(r, verdicts=("beats_control", "matched_by_control", "depends_on_fills")):
    return [a["arm"] for a in r["arms"] if a["verdict"] in verdicts]


ROBUST = ("beats_control", "matched_by_control")


class TestVerdict(unittest.TestCase):
    def _stats(self, low, ctrl, eps=50):
        return {"episodes": eps, "mean_net_low": low, "control_mean": ctrl}

    def test_profit_must_survive_worst_case_fills(self):
        V = P.verdict
        self.assertEqual(V(self._stats(0.02, 0.0), self._stats(0.01, -0.01)), "beats_control")
        self.assertEqual(V(self._stats(0.02, 0.0), self._stats(0.01, 0.015)), "matched_by_control")
        self.assertEqual(V(self._stats(0.02, 0.0), self._stats(-0.01, -0.02)), "depends_on_fills")
        self.assertEqual(V(self._stats(0.02, 0.03), self._stats(-0.01, -0.02)), "not_profitable")
        self.assertEqual(V(self._stats(-0.01, 0.0), self._stats(-0.02, 0.0)), "not_profitable")
        self.assertEqual(V(self._stats(0.02, 0.0, eps=29), self._stats(0.01, 0.0, eps=29)), "underpowered")


class TestKnownAnswers(unittest.TestCase):
    def test_a_market_without_memory_shows_no_profit_at_zero_cost(self):
        rs = [_study(seed, "null", costs=False) for seed in range(4)]
        rs += [_study(seed, "null", costs=False, instant=True) for seed in range(2)]
        self.assertEqual([_profitable(r, ROBUST) for r in rs], [[]] * 6)
        # The trap has teeth: on these nulls level fills alone do show profit.
        self.assertTrue(all(_profitable(r, ("depends_on_fills",)) for r in rs))

    def test_a_retracing_market_is_found(self):
        r = _study(1, "revert")
        wins = _profitable(r, ("beats_control",))
        self.assertTrue(any(w.startswith("pump/short") for w in wins), wins)
        self.assertTrue(any(w.startswith("dump/long") for w in wins), wins)

    def test_a_market_that_keeps_going_is_not_called_profitable(self):
        self.assertEqual(_profitable(_study(2, "momentum"), ROBUST), [])

    def test_a_bleeding_market_is_the_coin_not_the_pump(self):
        r = _study(3, "null", drift=-0.0015)
        self.assertEqual(_profitable(r, ("beats_control",)), [])
        self.assertTrue(any(a["verdict"] == "matched_by_control" for a in r["arms"] if a["side"] < 0),
                        [(a["arm"], a["verdict"]) for a in r["arms"]])
        self.assertEqual([a["arm"] for a in r["arms"] if a["side"] > 0 and a["verdict"] in ROBUST], [])

    def test_report_prints(self):
        text = P.format_study(_study(4, "null", coins=4, hours=24 * 120))
        self.assertIn("ИТОГ:", text)


if __name__ == "__main__":
    unittest.main()
