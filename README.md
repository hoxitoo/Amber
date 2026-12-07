# Project Amber

Amber — local-first ML scanner for Bybit futures that predicts **the probability
that price is about to move** and emits alerts.

> Amber is not an auto-trading bot. No order execution logic is in scope.

> **It does not call direction.** Measured on live mainnet data (2026-09-06),
> the direction of a move is not predicted: 0.590 precision against a 0.587 base
> rate, i.e. +0.3 percentage points over saying "up" every time. Magnitude is a
> different story — when the model fires, price travels the 1% target within 15
> minutes **85%** of the time against a 7.5% base rate. So Amber tells you
> *something is about to happen here*, and which way is yours to read. The
> direction heads keep training for a deferred revisit (roadmap D10); see
> `docs/target_review_2026-09.md`.

## Current state (December 7, 2026)
The full, dated record of what has been measured live is `CLAUDE.md` sections
10–11; this is the short version.
- **Volatility alerts** (the `move` model, 27 symbols, 1m bars): they fire when
  a move is already under way, and are matched by a one-line `range_atr_14`
  rule. In the forward ledger neither momentum nor fade beats the fee.
- **Ignition warnings** ("calm now; a 1% move within 30 min is likely"):
  confirmed forward (2026-10-17: a 1% move followed 5.9% of warnings against
  1.4% for calm bars of the same coins; lift 4.29, lower bound 2.14; still
  confirmed at 17 days, lift 2.67, lower bound 1.60), the shown probability
  checked honest. Sent to Telegram since 2026-10-17, each followed ~30 min
  later by its outcome and a running score (since 2026-11-28). They are
  **not a trade signal**: a pre-registered breakout bracket on them lost
  16 bps a trade after costs (gross ≈ 0).
- **Direction is not predicted, anywhere.** Tested and negative, each on rules
  fixed in advance: the alert bar's own direction, 4H pullbacks to support
  (BTC/ETH, 2020-26), the order book and taker flow (29 days), and fading an
  extreme 24 h move on every Binance perpetual incl. delisted (2020-26).

## Quickstart
```bash
bash scripts/setup_env.sh
source .venv/bin/activate

# live ingestion (long-running) + periodic normalize
python scripts/run_ws_collector.py          # WS: kline + tickers -> data/raw/ws_raw
python scripts/run_normalize.py             # incremental, idempotent

# or REST backfill of recent history (shares dedup watermark with WS path)
python scripts/run_collectors.py

python scripts/run_features.py
python scripts/build_dataset.py
python scripts/train_model.py               # LightGBM dual-model + isotonic calibration + eval
python scripts/run_backtest.py              # model-driven replay on the test split
python scripts/run_scanner.py               # one pass; add --loop for the long-running mode
python scripts/run_tests.py
```

## Monitoring
```bash
python scripts/health_check.py    # data/model freshness
python scripts/drift_check.py     # per-symbol regime drift (symbol vs its own past)
python scripts/quality_check.py   # confirmed-outcome AUC, bias, PSI
python scripts/report.py          # overall_ok gate for dashboards/uptime checks
```

Two PSI numbers exist and answer different questions. `quality_check.py` (and
the dashboard's model tab) pools the whole universe against the model's
`train_reference`: *has the world moved away from what the model was trained
on?* `drift_check.py` (and the data tab) compares each symbol against its own
earlier window: *has this coin changed regime?* Scoring one symbol against the
pooled reference is a category error — a quiet coin occupies one decile of the
universe-wide grid and pins PSI at ~12.4 forever.

## Choosing the target (label sweep)
```bash
python scripts/run_label_sweep.py                       # 24 arms, ~1% budget
python scripts/run_label_sweep.py --horizons 15,30,60,120
```
Sweeps horizon x barrier ruler x label shape and reports precision at a **fixed
alert budget**, measured both on the scoring bar and with the one-bar delay a
human actually acts under. Read-only: it trains each arm in memory and writes
only `logs/label_sweep.json`, so it is safe to run against a live box.

## Where to set the alert threshold (operating curve)
```bash
python scripts/run_operating_curve.py
```
Sweeps the alert rate over the live model's out-of-sample segment and reports,
for each rate, the calibrated probability cut, the **`prob_lift_min` to paste
into `config/thresholds.yaml`**, and the precision it buys. Every number
measured before this used a 1% budget — ~388 alerts/day across 27 symbols,
which is a firehose rather than a tool.

A rate is only recommended when its edge survives episode clustering *and*
rests on at least `MIN_EPISODES` independent episodes; tighter rates are still
listed, marked `← мало эпизодов`, because a Wilson bound over two or three
episodes clears 1.0 by luck. If nothing is recommended, the honest move is more
history (roadmap D3), not a tighter threshold. Read-only; writes
`logs/operating_curve.json`.

## Magnitude or direction? (label decomposition)
```bash
python scripts/run_label_decomposition.py
```
`P(up_hit) = P(move) × P(up | move)`, so lift on the production target can come
from forecasting *how big* a move will be or *which way* it goes — and a pure
volatility forecaster scores lift ≈ 2 on it by construction. This trains one
head per factor and reports them apart: `move` over all rows, `direction` over
the move subset only (scoring it over all rows lets magnitude leak back in).
`direction` has a base rate near 0.5, so its lift is read against a coin flip.

Read the `verdict`. `magnitude_only` means the product is a scanner of starting
volatility and the direction call belongs to the human — buying tick-level order
flow or L2 depth would then be sharpening a signal that is not there. Read-only;
writes `logs/label_decomposition.json`.

## Reading the label sweep
The column that decides things is `lift1_lo` — the lift still supported after
comparing every arm (family-wise 95%), at the lag a human actually acts under.
`lift1_lo <= 1.00` means the arm is indistinguishable from firing at random.
Never rank on `lift1`: on a pure random walk with no edge at all, the point
estimate put a top arm at 1.78.

`lift0` high with `lift1` near 1.0 means the edge does not survive the minute
between the alert and the trade, which no barrier setting can fix. `floored%`
guards the comparison: when `threshold_floor` sets the barrier instead of the
ruler, a "volatility-scaled" arm is really a fixed one and the ruler axis is
measuring nothing. A run that warns `underpowered` fired too few alerts per arm
for any of it to mean something — raise `--budget` or `--max-candles`.

## Dashboard (UI)
A Streamlit dashboard shows system status, live signals, model quality,
data/drift, per-symbol charts, and a **control panel** to run everything with
buttons (no manual scripts).

**One-click launch** (creates a venv and installs deps on first run):
- Windows: double-click `Amber.bat`
- macOS: double-click `launch.command` (first time: right-click → Open)
- Linux: `./launch.command`

Or manually:
```bash
pip install -r requirements-dashboard.txt
streamlit run amber/dashboard/app.py        # or: python scripts/run_dashboard.py
```
Opens at `http://localhost:8501`. Run it from the project root. It degrades
gracefully before you have data or a trained model.

The **⚙️ Управление** tab lets you: edit the symbol list, start/stop the WS
collector and scanner loop, run each pipeline stage, or run the full
`normalize → features → dataset → train → backtest` cycle — all from the UI.

A standalone executable can be built with PyInstaller — see `packaging/README.md`
(the launcher above is the recommended, reliable path).

## Alerts
Set credentials via environment (never in config/code). On the VPS they live
in `/etc/amber/alerts.env` (root, mode 600), read by the scanner unit:
- Telegram: `AMBER_TG_TOKEN`, `AMBER_TG_CHAT`.
  - Ignition warnings go to Telegram when `ignition.telegram: true` (on).
  - Adding `telegram` to `alerts.channels` would also send every volatility
    alert — hundreds a day, of a signal that does not pay. Left off.
- Discord: `AMBER_DISCORD_WEBHOOK` + `discord` channel.

## Pullback study (4H, read-only)
```bash
python scripts/run_pullback_check.py                   # Bybit history (on the VPS)
python scripts/run_pullback_check.py --source binance  # public archive, cached in data/history/
```
Twelve pre-registered variants of "buy the pullback to support in a trend" (and
the mirrored short), with fees, slippage and funding, against a random entry in
the same trend. 2026-10-17: none pays after costs (`CLAUDE.md` section 10).

## Order book collector (roadmap D2)
```bash
python scripts/run_book_collector.py      # service: amber-book-collector
python scripts/run_book_report.py --hours 1
```
Its own socket and process: the order book (200 levels) and taker trades for
every symbol, stored every 5 s as one compact row (mid, spread, top-of-book
size, resting notional within 5-100 bps per side, buy/sell flow) in
`data/raw/book/<SYMBOL>/<day>.csv`; finished days gzipped, 45 days kept.
Collected so the direction question can be asked of data the 1m bars do not
have. Off with `book.enabled: false`.

## Direction check on the order book (roadmap D2, read-only)
```bash
python scripts/run_direction_check.py
```
Asks whether the book or the taker flow at a minute's close calls the side of
the next 1% move (first touch within 30 min, entry one bar later) better than
always calling the more frequent side: seven features read both ways, on all
events and the strongest 20%, plus a small model fitted on the first 70% of the
period; 60 comparisons, exact episode-clustered bounds. Whether a call could
pay is an estimate per rule: at a 1% stop and target with 15 bps of costs it
needs accuracy above 0.5 + 0.075 / q, where q is the share of its calls that
reach either barrier at all (57.5% if every call moves, 65% if half do; the
report prints it as "окуп. от"). 2026-11-15 on 29 days of book data:
`no_direction` (`CLAUDE.md` section 10).

## Pump fade / dump bounce study (read-only)
```bash
python scripts/run_pump_check.py                # tops up data/history/binance_1h (~310 MB), then runs
python scripts/run_pump_check.py --no-download
```
Short after a 30/50/100% pump in 24 h, or buy after the mirrored dump, on
hourly bars of every Binance USDT perpetual including delisted ones, with
fees, volume-tiered slippage and real funding, against the same trade on
the same coin on other days. Each stop is booked at its level and at the
hour's worst price; a profit counts only if it survives the worst. 2026-11-28:
none of the 18 variants pays (`CLAUDE.md` section 10).

## Ignition warnings
```bash
python scripts/run_ignition_report.py         # forward verdicts: warning, bracket, shown probability
python scripts/backfill_ignition_bracket.py   # one-off: bracket for warnings resolved before 2026-10-17
```
The report gives three verdicts, each fixed before its data existed: do
warnings precede moves (`confirmed`), does the breakout bracket pay after
costs (`not_shown_profitable` so far), and is the probability the message
shows honest (`consistent` / `overstated` / `understated`). A week-by-week
table follows: the same comparison per week, each week with its own coin base
and a bound corrected for the number of weeks.

With `ignition.followups: true` each shown warning is followed in Telegram,
once the ledger resolves it (~30 min), by its outcome — a move of 1% or not,
which way, how soon — and the running score of shown warnings against the
same coins' calm base, with times at `ignition.display_utc_offset_hours`.

Since 2026-12-08 the probability a warning shows is mapped onto what the
ledger counts (a 1% candle wick) on the last 30 days, and a coin with too few
recent calm bars for its own threshold takes one from its latest calm bars;
such warnings are judged apart from the confirmed comparison.

## Key docs
- `context.md` — product/technical context and invariants.
- `roadmap.md` — stage progress (`[x] / [~] / [ ]`).
- `plan.md` — tactical near-term execution notes.
- `deploy/README.md` — VPS/systemd/docker deployment.
- `CLAUDE.md` — rules and the live results log; the current source of truth.
- `codex.md` — older session continuity guide (superseded by `CLAUDE.md`).

## Principles
- Event prediction, not directional guessing.
- Offline/live feature parity (no train/serve skew).
- Leakage-safe validation (time splits, purge gaps, censored-row exclusion).
- Calibrated probabilities for decisions.
- Reproducible artifacts and safety-first IO.

## Test runner dependency behavior
- `python scripts/run_tests.py` fails fast when dependencies are missing.
- To auto-install from `requirements.txt` before running tests:
  `AMBER_AUTO_INSTALL_DEPS=1 python scripts/run_tests.py`

## System report readiness semantics
- `python scripts/report.py` returns detailed and summary readiness blocks.
- `overall_ok` reflects `health`, `backtest`, and (optionally) model-eval freshness.
- Model-eval freshness policy is configurable in `config/amber.yaml`
  (`monitoring.model_eval_fresh_sec`, `monitoring.require_model_eval_for_overall_ok`).
- Useful fields: `model_eval_status` (`missing|stale|fresh`), `model_eval_reasons`,
  `overall_reasons`, `readiness`.

## Remaining owner inputs for production go-live
1. Target symbol universe (recommended: top 20–50 liquid USDT-perpetuals) in `config/amber.yaml`.
2. VPS host; deploy per `deploy/README.md`.
3. Telegram bot token / chat id for production alerts (env vars above).
4. Acceptance thresholds for the promotion gate in `config/thresholds.yaml`. The
   signal gate is **base-rate-relative** (audit 2026-07 B3): a signal fires when
   `prob_calibrated >= max(prob_abs_floor, prob_lift_min * base_rate)`, because a
   fixed absolute cut (e.g. 0.65) is unreachable for a well-calibrated rare-event
   head and would never fire. Tune `prob_lift_min` / `prob_abs_floor` for the
   precision/frequency trade-off; the same operating point is used by the live
   scanner and the promotion-gate backtest. See `docs/audit_2026-07_ml_review.md`.
