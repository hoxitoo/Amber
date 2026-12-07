"""Follow-up messages: what happened after each warning a person was shown.

The owner asked (2026-11-22) that a warning be followed by its outcome - "the
model said a move was coming, the time passed, there was none" - and by the
running score of such calls.
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from amber.storage.state_store import StateStore
from amber.monitoring.ledger import resolve_alert
from amber.signals import ignition_live as IL

T0 = 1_763_000_000_000 - 1_763_000_000_000 % 86_400_000
M = 60_000


def _row(sym, ts, notify=1, **kw):
    return json.dumps({"status": "ok", "symbol": sym, "event_ts": ts, "emitted_ms": ts + 75_000, "notify": notify,
                       "prob": 0.061, "move_hit": 0, "first_touch": None, "max_up": 0.004, "max_down": 0.006,
                       **kw})


class TestNewFollowups(unittest.TestCase):
    def test_starts_at_the_end_then_reads_only_new_complete_shown_rows(self):
        with tempfile.TemporaryDirectory() as td:
            logs, state = Path(td), StateStore(Path(td) / "state")
            path = logs / IL.LEDGER_FILE
            path.write_text(_row("OLD", T0) + "\n")
            self.assertEqual(IL.new_followups(logs, state), [])  # a deploy does not replay history
            with path.open("a") as fh:
                fh.write(_row("A", T0 + M) + "\n" + _row("B", T0 + 2 * M, notify=0) + "\n")
                fh.write(_row("C", T0 + 3 * M)[:40])  # still being written
            self.assertEqual([r["symbol"] for r in IL.new_followups(logs, state)], ["A"])
            with path.open("a") as fh:
                fh.write(_row("C", T0 + 3 * M)[40:] + "\n")
            self.assertEqual([r["symbol"] for r in IL.new_followups(logs, state)], ["C"])
            self.assertEqual(IL.new_followups(logs, state), [])

    def test_a_truncated_ledger_resumes_from_its_end(self):
        with tempfile.TemporaryDirectory() as td:
            logs, state = Path(td), StateStore(Path(td) / "state")
            (logs / IL.LEDGER_FILE).write_text(_row("A", T0) + "\n" + _row("B", T0 + M) + "\n")
            IL.new_followups(logs, state)
            (logs / IL.LEDGER_FILE).write_text(_row("C", T0 + 2 * M) + "\n")
            self.assertEqual(IL.new_followups(logs, state), [])
            with (logs / IL.LEDGER_FILE).open("a") as fh:
                fh.write(_row("D", T0 + 3 * M) + "\n")
            self.assertEqual([r["symbol"] for r in IL.new_followups(logs, state)], ["D"])


class TestFollowupText(unittest.TestCase):
    def test_hit_miss_and_unchecked(self):
        rows = [json.loads(_row("BTCUSDT", T0, move_hit=1, first_touch=1, touch_bars=12)),
                json.loads(_row("ARBUSDT", T0 + M)),
                json.loads(_row("XUSDT", T0 + 2 * M, status="gap"))]
        text = IL.followup_text(rows, None)
        self.assertIn("✅ BTCUSDT", text)
        self.assertIn("вверх, через 12 мин", text)
        self.assertIn("❌ ARBUSDT", text)
        self.assertIn("максимум +0.4% / −0.6%", text)
        self.assertIn("P 6.1%", text)
        self.assertIn("❔ XUSDT", text)

    def test_running_score_and_cap(self):
        rows = [json.loads(_row(f"S{i}", T0 + i * M)) for i in range(25)]
        summary = {"computed_at": "2026-11-22T14:30:05+00:00",
                   "shown_stats": {"shown": 520, "hits": 31, "expected_rate": 0.019, "since_ms": T0,
                                   "recent_days": 7, "recent_shown": 140, "recent_hits": 7}}
        text = IL.followup_text(rows, summary)
        self.assertIn("…и ещё 5", text)
        self.assertIn("показано 520, ход был после 31 (6.0%)", text)
        self.assertIn("в обычной тишине 1.9%", text)
        self.assertIn("За 7 дн.: 140, ход после 7 (5.0%)", text)
        self.assertIn("Сводка на 14:30.", text)
        self.assertIn("(время UTC)", text)
        self.assertLess(len(text), 4096)  # Telegram's limit


class TestShownScore(unittest.TestCase):
    def test_counts_hits_and_the_coins_own_base(self):
        day = 86_400_000
        rows = ([{"symbol": "A", "event_ts": T0, "notify": 1, "move_hit": 1},
                 {"symbol": "A", "event_ts": T0 + 10 * day, "notify": 1, "move_hit": 0},
                 {"symbol": "B", "event_ts": T0 + 10 * day, "notify": 1, "move_hit": 1},
                 {"symbol": "B", "event_ts": T0 + 10 * day, "notify": 0, "move_hit": 1}])
        st = IL.summarize_shown(rows, {"A": 0.02, "B": 0.04})
        self.assertEqual((st["shown"], st["hits"], st["recent_shown"], st["recent_hits"]), (3, 2, 2, 1))
        self.assertAlmostEqual(st["expected_rate"], (0.02 + 0.02 + 0.04) / 3)


class TestLedgerRecordsTheOutcomeDetail(unittest.TestCase):
    def test_touch_time_and_largest_moves(self):
        bars = [{"ts": T0 + i * M, "open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0} for i in range(40)]
        bars[5].update(high=100.6, low=99.7)
        bars[9].update(high=101.2)  # entry is bar 2's close (lag 1): first touch 7 bars after entry
        bars[20].update(low=99.2)
        res = resolve_alert(bars, [b["ts"] for b in bars], T0 + M, horizon=30, barrier=0.01, lag_bars=1)
        self.assertEqual((res["first_touch"], res["touch_bars"]), (1, 7))
        self.assertAlmostEqual(res["max_up"], 0.012)
        self.assertAlmostEqual(res["max_down"], 0.008)
        flat = [dict(b, high=100.0, low=100.0) for b in bars]
        res = resolve_alert(flat, [b["ts"] for b in flat], T0 + M, horizon=30, barrier=0.01, lag_bars=1)
        self.assertEqual((res["first_touch"], res["touch_bars"], res["max_up"], res["max_down"]), (None, None, 0, 0))


class TestScannerSendsFollowups(unittest.TestCase):
    def _scan(self, td, cfg, send_ok=True):
        from amber.pipeline import scanner_app

        models = Path(td) / "models"
        scanner_app._IGNITION_CACHE.update({"path": None, "scorer": None})
        with mock.patch.object(IL, "latest_artifact_path", return_value=models / "x.json"), \
                mock.patch.object(IL.IgnitionScorer, "load_latest", return_value=object()), \
                mock.patch.object(IL, "scan_ignition", return_value=[]), \
                mock.patch("amber.alerts.telegram.send_telegram_text", return_value=send_ok) as send:
            scanner_app._scan_ignition(cfg, models, models, Path(td) / "logs", self.state)
        return send

    def test_one_message_per_scan_with_the_resolved_warnings(self):
        with tempfile.TemporaryDirectory() as td:
            self.state = StateStore(Path(td) / "state")
            logs = Path(td) / "logs"
            logs.mkdir()
            (logs / IL.LEDGER_FILE).write_text("")
            cfg = {"ignition": {"enabled": True, "telegram": True}}
            self.assertEqual(self._scan(td, cfg).call_count, 0)  # first scan: start at the end
            with (logs / IL.LEDGER_FILE).open("a") as fh:
                fh.write(_row("A", T0) + "\n" + _row("B", T0 + M) + "\n")
            send = self._scan(td, cfg)
            self.assertEqual(send.call_count, 1)
            self.assertIn("A ", send.call_args[0][0])
            self.assertIn("B ", send.call_args[0][0])
            self.assertEqual(self._scan(td, cfg).call_count, 0)  # nothing new

    def test_switched_off_sends_nothing(self):
        with tempfile.TemporaryDirectory() as td:
            self.state = StateStore(Path(td) / "state")
            logs = Path(td) / "logs"
            logs.mkdir()
            (logs / IL.LEDGER_FILE).write_text("")
            cfg = {"ignition": {"enabled": True, "telegram": True, "followups": False}}
            self._scan(td, cfg)
            with (logs / IL.LEDGER_FILE).open("a") as fh:
                fh.write(_row("A", T0) + "\n")
            self.assertEqual(self._scan(td, cfg).call_count, 0)

    def test_shipped_config_turns_followups_on(self):
        from amber.common.config import ConfigLoader

        ign = ConfigLoader(Path(__file__).resolve().parents[1]).load_yaml("config/amber.yaml")["ignition"]
        self.assertTrue(ign["telegram"] and ign["followups"])


if __name__ == "__main__":
    unittest.main()
