"""The ledger summaries read reduced rows; the numbers must not change.

Measured 2026-12-07: the ignition summary, recomputed inside amber-pipeline
every 30 minutes, held every ledger row whole - 1.2 GB at 300k rows, 2.2 GB
at 600k, on a ledger growing by thousands of rows a day. Rows are now reduced
to the fields the summaries read (285 / 394 MB). These tests pin that the
reduction drops nothing a summary uses: every summary computed from reduced
rows equals the one computed from whole rows.
"""

import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from amber.backtest.label_sweep import family_z
from amber.monitoring import ledger as L
from amber.signals import ignition_live as IL

DAY = 86_400_000
T0 = 1_762_000_000_000 - 1_762_000_000_000 % DAY


def _ignition_rows(seed=0, days=10, per_day=600):
    rng = random.Random(seed)
    rows = []
    for k in range(days * per_day):
        ts = T0 + k * (DAY // per_day)
        alert = int(rng.random() < 0.05)
        hit = int(rng.random() < (0.08 if alert else 0.02))
        r = {"source": "calm", "symbol": f"S{rng.randrange(6)}USDT", "event_ts": ts, "horizon": 30, "barrier": 0.01,
             "model_run_id": "ignition_x", "emitted_ms": ts + 70_000, "score": rng.random(), "alert": alert,
             "notify": int(alert and rng.random() < 0.6), "prob": rng.random() * 0.12, "threshold": 0.5,
             "coin_base": 0.01, "status": "ok" if rng.random() < 0.97 else "gap", "move_hit": hit,
             "first_touch": rng.choice([1, -1]) if hit else None, "touch_bars": rng.randint(1, 30) if hit else None,
             "max_up": 0.004, "max_down": 0.005, "bar_dir": 1, "entry": 1.0, "entry_lag": 2,
             "momentum_net": -0.001, "fade_net": -0.001, "lag_bars": 1, "cost": 0.0009, "resolved_ms": ts + 1}
        if k >= 3 * per_day:  # the bracket fields exist only from day 3, as on the box
            filled = rng.random() < 0.7
            r.update({"bracket_side": rng.choice([1, -1]) if filled else None,
                      "bracket_gross": (rng.random() - 0.5) * 0.02 if filled else None})
            r["bracket_net"] = None if r["bracket_gross"] is None else r["bracket_gross"] - 0.0015
        rows.append(r)
    return rows


def _whole_rows(path, fields=None, *, since_ms=None):
    out = []
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        if since_ms is None or r["event_ts"] >= since_ms:
            out.append(r)
    return out


class TestReducedRowsChangeNothing(unittest.TestCase):
    def test_ignition_summary(self):
        with tempfile.TemporaryDirectory() as td:
            logs = Path(td)
            (logs / IL.LEDGER_FILE).write_text("".join(json.dumps(r) + "\n" for r in _ignition_rows()))
            reduced = IL.summarize_ignition(logs)
            whole_ok = [r for r in _whole_rows(logs / IL.LEDGER_FILE) if r["status"] == "ok"]
            with mock.patch.object(IL, "read_ledger_rows", lambda root, since_ms=None: whole_ok):
                whole = IL.summarize_ignition(logs)
        self.assertEqual(reduced, whole)
        self.assertNotEqual(reduced["bracket"]["filled"], 0)  # the fixture exercises every part
        self.assertNotEqual(reduced["calibration"]["shown"], 0)
        self.assertNotEqual(reduced["shown_stats"]["shown"], 0)

    def test_main_ledger_summary(self):
        rng = random.Random(1)
        rows = []
        for k in range(4000):
            src = rng.choice(["model", "rule"])
            hit = int(rng.random() < 0.8)
            rows.append({"source": src, "symbol": "AUSDT", "event_ts": T0 + k * 300_000, "horizon": 15,
                         "status": rng.choice(["ok"] * 30 + ["gap", "no_bar"]), "move_hit": hit,
                         "momentum_net": rng.gauss(-0.001, 0.01) if hit else None,
                         "fade_net": rng.gauss(-0.001, 0.01) if hit else None, "entry": 1.0, "bar_dir": 1,
                         "score": rng.random(), "first_touch": 1 if hit else None})
        with tempfile.TemporaryDirectory() as td:
            logs = Path(td)
            (logs / L.LEDGER_FILE).write_text("".join(json.dumps(r) + "\n" for r in rows))
            for since in (None, T0 + 2000 * 300_000):
                reduced = L.summarize_ledger(logs, since_ms=since)
                with mock.patch.object(L, "read_rows", _whole_rows):
                    whole = L.summarize_ledger(logs, since_ms=since)
                self.assertEqual(reduced, whole)


class TestWeeks(unittest.TestCase):
    def test_one_block_is_the_confirmed_comparison(self):
        with tempfile.TemporaryDirectory() as td:
            logs = Path(td)
            (logs / IL.LEDGER_FILE).write_text("".join(json.dumps(r) + "\n" for r in _ignition_rows(seed=2)))
            s = IL.summarize_ignition(logs)
            one = IL.summarize_weeks(logs, days=1000)
            self.assertEqual(len(one["blocks"]), 1)
            b = one["blocks"][0]
            self.assertEqual((b["alerts"], b["hits"], b["alert_episodes"]), (s["alerts"], s["hits"], s["alert_episodes"]))
            self.assertAlmostEqual(b["lift"], s["lift"])
            self.assertAlmostEqual(b["lift_low"], s["lift_low"])  # z of one comparison, as the verdict

    def test_weeks_have_their_own_base_and_a_family_wise_bound(self):
        with tempfile.TemporaryDirectory() as td:
            logs = Path(td)
            (logs / IL.LEDGER_FILE).write_text("".join(json.dumps(r) + "\n" for r in _ignition_rows(seed=3)))
            w = IL.summarize_weeks(logs)
            self.assertEqual([b["days"] for b in w["blocks"]], [7, 3])
            self.assertAlmostEqual(w["z"], family_z(2))
            self.assertEqual(sum(b["calm_bars"] for b in w["blocks"]), IL.summarize_ignition(logs)["calm_bars"])
            text = "\n".join(IL.format_weeks(w))
            self.assertIn("По неделям", text)


if __name__ == "__main__":
    unittest.main()
