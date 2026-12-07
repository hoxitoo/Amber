"""Ignition changes of 2026-12-08: wider coverage, a shown P that matches the
follow-ups, and follow-up times in the owner's clock.

A. In a busy market most coins lacked the 100 calm bars in the latest ~4.5
   days a threshold needs (12 of 27 could warn on 12-07). Such coins now take
   a threshold from their latest calm bars anywhere in the window; their
   warnings are judged apart from the confirmed comparison.
B. The model's P is calibrated on the mid-price label; the ledger counts wick
   touches, which happen more often (shown 5.5%, happened 7.4%, 724
   episodes). The shown P is now mapped onto the ledger's own outcome.
C. Follow-up times in a configured UTC offset.
"""

import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from amber.monitoring.ledger import _alert_fields
from amber.signals import ignition_live as IL
from amber.storage.state_store import StateStore
from tests.test_ignition_live import _market

DAY = 86_400_000
T0 = 1_763_000_000_000 - 1_763_000_000_000 % DAY


class TestCoinThresholds(unittest.TestCase):
    def test_a_coin_short_of_recent_calm_takes_its_latest_calm_bars(self):
        # rows in time order: A 300 early, B 300 early, then the calibration
        # slice: A 150, B 40, C 60 (C has nothing earlier)
        sym = np.array([0] * 300 + [1] * 300 + [0] * 150 + [1] * 40 + [2] * 60, dtype=np.int16)
        cal = np.zeros(sym.size, dtype=bool)
        cal[600:] = True
        scores = np.linspace(0.0, 1.0, sym.size)  # a score per row, by index
        raw_cal = scores[cal]
        thr, ext = IL.coin_thresholds(lambda idx: scores[idx], raw_cal, sym, cal, ["A", "B", "C"], 0.01)
        a_cal = scores[600:750]
        self.assertAlmostEqual(thr["A"], float(np.quantile(a_cal, 0.99)))  # unchanged rule
        b_rows = np.nonzero(sym == 1)[0][-IL.MIN_COIN_CALIB_ROWS:]  # its 40 recent + 60 before
        self.assertAlmostEqual(thr["B"], float(np.quantile(scores[b_rows], 0.99)))
        self.assertNotIn("C", thr)  # 60 calm bars in the whole window: still none
        self.assertEqual(ext, ["B"])


def _ledger_row(sym, ts, *, alert=0, notify=0, hit=0, ext=0, prob=0.05, kind=None, prob_model=None):
    r = {"status": "ok", "source": "calm", "symbol": sym, "event_ts": ts, "alert": alert, "notify": notify,
         "move_hit": hit, "prob": prob, "thr_ext": ext}
    if kind:
        r["p_kind"] = kind
    if prob_model is not None:
        r["prob_model"] = prob_model
    return r


class TestExtendedJudgedApart(unittest.TestCase):
    def _rows(self):
        rng = random.Random(0)
        rows = []
        for k in range(12 * 400):
            ts = T0 + k * (DAY // 400)
            sym = "AUSDT" if k % 2 else "BUSDT"
            alert = int(rng.random() < 0.05)
            ext = int(sym == "BUSDT")
            # B's extended warnings are followed by a move far more often
            hit = int(rng.random() < (0.30 if alert and ext else 0.06 if alert else 0.02))
            rows.append(_ledger_row(sym, ts, alert=alert, notify=alert, hit=hit, ext=ext))
        return rows

    def test_the_confirmed_comparison_holds_only_standard_warnings(self):
        rows = self._rows()
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / IL.LEDGER_FILE).write_text("".join(json.dumps(r) + "\n" for r in rows))
            s = IL.summarize_ignition(Path(td))
            w = IL.summarize_weeks(Path(td), days=100)
        std = [r for r in rows if r["alert"] and not r["thr_ext"]]
        ext = [r for r in rows if r["alert"] and r["thr_ext"]]
        self.assertEqual(s["alerts"], len(std))
        self.assertEqual(s["notified"], sum(r["notify"] for r in std))  # shown among the same warnings
        self.assertEqual(s["hits"], sum(r["move_hit"] for r in std))
        self.assertEqual((s["extended"]["alerts"], s["extended"]["hits"]), (len(ext), sum(r["move_hit"] for r in ext)))
        self.assertEqual(s["extended"]["verdict"], "confirmed")
        self.assertEqual(w["blocks"][0]["alerts"], len(std))  # the weekly table follows the same split
        self.assertIn("ИТОГ расширенных", IL.format_ignition_summary(s))


class TestDisplayCalibration(unittest.TestCase):
    def _ledger(self, n, factor=1.35, seed=1, with_model=True):
        rng = random.Random(seed)
        rows = []
        for k in range(n):
            p = rng.uniform(0.005, 0.10)
            r = _ledger_row(f"S{k % 4}USDT", T0 + k * 60_000, hit=int(rng.random() < min(1.0, factor * p)), prob=p)
            if with_model:
                r["prob_model"] = p
                r["prob"] = 0.5  # what was shown; the fit must use the model's own P
            rows.append(r)
        return rows

    def _fit(self, rows):
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / IL.LEDGER_FILE).write_text("".join(json.dumps(r) + "\n" for r in rows))
            return IL.fit_display_calibration(Path(td), since_ms=0)

    def test_maps_the_model_p_onto_the_wick_outcome(self):
        from amber.signals.scorer import calibrated_prob

        for with_model in (True, False):  # old rows carry only `prob`, the model's P
            d = self._fit(self._ledger(40_000, with_model=with_model))
            self.assertEqual(d["status"], "ok")
            shown = calibrated_prob(0.055, d["calibration"])
            self.assertAlmostEqual(shown, 0.055 * 1.35, delta=0.008)
            self.assertEqual(sorted(d["coin_base"]), ["S0USDT", "S1USDT", "S2USDT", "S3USDT"])

    def test_too_little_ledger_keeps_the_model_p(self):
        self.assertEqual(self._fit(self._ledger(2_000))["status"], "not_enough_ledger")


class TestScorerRecords(unittest.TestCase):
    def test_records_carry_both_probabilities_and_the_threshold_kind(self):
        from amber.signals.scorer import calibrated_prob

        with tempfile.TemporaryDirectory() as td:
            root = _market(td, n=12000)
            models = Path(td) / "models"
            self.assertEqual(IL.train_ignition(root, models, days=0)["status"], "ok")
            path = IL.latest_artifact_path(models)
            art = json.loads(path.read_text())
            plain = IL.IgnitionScorer(art).score_rows(IL.read_tails(root))
            self.assertTrue(plain)
            self.assertTrue(all(r["p_kind"] == "mid" and r["prob"] == r["prob_model"] for r in plain))
            coin = plain[0]["symbol"]
            art.update({"display_calibration": {"method": "platt", "a": 1.0, "b": 0.4},
                        "display_base": {coin: 0.031}, "thresholds_extended": [coin]})
            recs = {r["symbol"]: r for r in IL.IgnitionScorer(art).score_rows(IL.read_tails(root))}
            r = recs[coin]
            self.assertEqual((r["p_kind"], r["thr_ext"], r["coin_base"]), ("wick", 1, 0.031))
            self.assertAlmostEqual(r["prob"], calibrated_prob(r["prob_model"], art["display_calibration"]))
            self.assertGreater(r["prob"], r["prob_model"])

    def test_daily_training_publishes_the_display_calibration(self):
        import time

        with tempfile.TemporaryDirectory() as td:
            root = _market(td, n=12000)
            logs = Path(td) / "logs"
            logs.mkdir()
            rng = random.Random(0)
            now = int(time.time() * 1000)
            rows = []
            for k in range(20_000):
                p = rng.uniform(0.003, 0.12)
                rows.append(_ledger_row(f"S{k % 5}USDT", now - k * 60_000, hit=int(rng.random() < 1.35 * p),
                                        prob=p))
            (logs / IL.LEDGER_FILE).write_text("".join(json.dumps(r) + "\n" for r in rows))
            for days, name in ((0, "all"), (30, "month")):  # days 0 means the whole history
                res = IL.train_ignition(root, Path(td) / name, days=days, logs_root=logs)
                self.assertEqual(res["display"]["status"], "ok", (days, res["display"]))
                art = json.loads(IL.latest_artifact_path(Path(td) / name).read_text())
                self.assertEqual(art["display_calibration"]["method"], "platt")
                recs = IL.IgnitionScorer(art).score_rows(IL.read_tails(root))
                self.assertTrue(recs and all(r["p_kind"] == "wick" and r["prob"] > r["prob_model"] for r in recs))

    def test_the_ledger_keeps_the_new_fields(self):
        row = {"event_ts": T0, "symbol": "AUSDT", "horizon_min": 30, "target_up_pct": 0.01, "score": 0.4,
               "alert": 1, "notify": 1, "prob": 0.07, "prob_model": 0.05, "p_kind": "wick", "thr_ext": 1}
        f = _alert_fields("calm", row)
        self.assertEqual((f["prob_model"], f["p_kind"], f["thr_ext"]), (0.05, "wick", 1))

    def test_each_kind_of_shown_p_is_judged_on_its_own_rows(self):
        rows = [_ledger_row("AUSDT", T0 + k * 2_000_000, alert=1, notify=1, hit=int(k % 10 == 0),
                            kind="wick" if k >= 300 else None) for k in range(600)]
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / IL.LEDGER_FILE).write_text("".join(json.dumps(r) + "\n" for r in rows))
            s = IL.summarize_ignition(Path(td))
        self.assertEqual((s["calibration"]["shown"], s["calibration_wick"]["shown"]), (300, 300))


class TestClock(unittest.TestCase):
    def test_follow_up_times_in_the_configured_zone(self):
        ts = 1_765_064_400_000  # 2026-12-06 23:40 UTC
        row = {"status": "ok", "symbol": "AVAXUSDT", "event_ts": ts - 60_000, "emitted_ms": ts, "notify": 1,
               "prob": 0.092, "move_hit": 0, "first_touch": None, "max_up": 0.006, "max_down": 0.0}
        summary = {"computed_at": "2026-12-07T00:06:00+00:00",
                   "shown_stats": {"shown": 10, "hits": 1, "expected_rate": 0.02, "since_ms": ts,
                                   "recent_days": 7, "recent_shown": 0, "recent_hits": 0}}
        text = IL.followup_text([row], summary, utc_offset_h=5)
        self.assertIn("(время UTC+5)", text)
        self.assertIn("AVAXUSDT 04:40", text)
        self.assertIn("Счёт с 07.12", text)
        self.assertIn("Сводка на 05:06.", text)
        self.assertIn("AVAXUSDT 23:40", IL.followup_text([row], summary))
        self.assertEqual((IL._zone_name(5.5), IL._zone_name(-3), IL._zone_name(0)), ("UTC+5:30", "UTC-3", "UTC"))

    def test_the_scanner_passes_the_configured_offset(self):
        from amber.pipeline import scanner_app

        with tempfile.TemporaryDirectory() as td:
            state = StateStore(Path(td) / "state")
            logs = Path(td) / "logs"
            logs.mkdir()
            (logs / IL.LEDGER_FILE).write_text("")
            cfg = {"ignition": {"enabled": True, "telegram": True, "display_utc_offset_hours": 5}}

            def scan():
                scanner_app._IGNITION_CACHE.update({"path": None, "scorer": None})
                with mock.patch.object(IL, "latest_artifact_path", return_value=Path(td) / "x.json"), \
                        mock.patch.object(IL.IgnitionScorer, "load_latest", return_value=object()), \
                        mock.patch.object(IL, "scan_ignition", return_value=[]), \
                        mock.patch("amber.alerts.telegram.send_telegram_text", return_value=True) as send:
                    scanner_app._scan_ignition(cfg, Path(td), Path(td), logs, state)
                return send

            scan()
            with (logs / IL.LEDGER_FILE).open("a") as fh:
                fh.write(json.dumps(_ledger_row("AUSDT", T0, alert=1, notify=1) | {"emitted_ms": T0}) + "\n")
            send = scan()
            self.assertIn("UTC+5", send.call_args[0][0])

    def test_shipped_config_sets_the_owners_offset(self):
        from amber.common.config import ConfigLoader

        ign = ConfigLoader(Path(__file__).resolve().parents[1]).load_yaml("config/amber.yaml")["ignition"]
        self.assertEqual(ign["display_utc_offset_hours"], 5)


if __name__ == "__main__":
    unittest.main()
