"""Continuously turn accumulating raw WS data into fresh features, and
periodically rebuild the dataset + retrain the model.

The WS collector only *accumulates* raw payloads. This loop:
  - every `loop_sec`: normalize -> features (keeps candles/features current);
  - every `retrain_min`: build_dataset -> train (so the dataset and model grow
    with the accumulating data without any manual clicking).
Start/stop it from the dashboard control panel.
"""

from __future__ import annotations

import logging
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from amber.common.config import ConfigLoader
from amber.common.locks import AlreadyRunning, SingleInstanceLock
from amber.common.logging import setup_logging
from amber.common.retention import cleanup_consumed_ws_raw, dataset_keep, free_bytes, prune_run_dirs
from amber.datasets.build import build_dataset_from_config
from amber.pipeline import collector_app, features_app, normalize_app
from amber.pipeline.normalize_app import OFFSETS_STATE_KEY
from amber.pipeline.train_app import NotEnoughData, run_training
from amber.storage.state_store import StateStore

logger = logging.getLogger(__name__)

# Below this much free space the box is one flush away from ENOSPC, which used to
# wedge every stage at once. Sweep hard and keep fewer runs until it recovers.
LOW_DISK_BYTES = 1_500_000_000  # 1.5 GB


def _retention_sweep(config: dict) -> None:
    """Reclaim disk at the START of every cycle.

    Retention used to run only as the tail of a successful training run, so the
    moment the disk filled (training fails first) nothing was ever pruned again —
    the cleanup was unreachable exactly when it was needed. Running it up front,
    unconditionally, is what lets the box dig itself out (audit C4).
    """
    storage = config.get("storage", {})
    try:
        datasets_root = Path(storage["datasets_dir"])
        models_root = Path(storage["models_dir"])
        raw_root = Path(storage["raw_dir"])
        state = StateStore(Path(storage["state_dir"]))
    except (KeyError, TypeError):
        return

    keep = int(storage.get("keep_runs", 5) or 5)
    keep_datasets = dataset_keep(storage)
    low = free_bytes(raw_root) < LOW_DISK_BYTES
    if low:
        keep = keep_datasets = 1
        logger.warning("low disk (%.2f GB free): pruning to the newest run only", free_bytes(raw_root) / 1e9)

    try:
        offsets = dict(state.get(OFFSETS_STATE_KEY))
        deleted, freed = cleanup_consumed_ws_raw(raw_root, offsets)
        if deleted:
            state.set(OFFSETS_STATE_KEY, offsets)
        for root, prefix, n in (
            (datasets_root, "dataset_", keep_datasets),
            (models_root, "model_", keep),
            (models_root, "calib_", keep),
        ):
            d, f = prune_run_dirs(root, prefix, n)
            deleted += d
            freed += f
        if deleted:
            logger.info("retention sweep freed %.1f MB (%s items)", freed / 1e6, deleted)
    except Exception as exc:  # never let housekeeping kill the loop
        logger.error("retention sweep failed: %s", exc)


def _retrain(config: dict) -> None:
    build_dataset_from_config(config)
    result = run_training(
        config,
        Path(config["storage"]["datasets_dir"]),
        Path(config["storage"]["models_dir"]),
        Path(config["storage"]["logs_dir"]),
    )
    ev = result["eval"]
    logger.info(
        "auto-retrain done model=%s pr_auc_up=%s in_sample=%s",
        result["train"]["model_type"],
        ev.get("pr_auc_up_cal"),
        ev.get("in_sample"),
    )


def _tune(config: dict) -> None:
    from amber.backtest.tuning import save_sweep, sweep_thresholds
    from amber.monitoring.reporting import _load_thresholds

    storage = config["storage"]
    live = _load_thresholds({k: str(v) for k, v in storage.items() if isinstance(v, str)})
    result = sweep_thresholds(
        Path(storage["models_dir"]), Path(storage["datasets_dir"]), live_thresholds=live
    )
    save_sweep(Path(storage["logs_dir"]), result)
    if result.get("status") != "ok":
        logger.info("threshold sweep: %s", result.get("reason", result.get("status")))
        return
    best = result.get("best")
    if best:
        logger.info(
            "threshold sweep verdict=%s best lift=%s dir=%s validation PF=%.2f exp=%+.2f bps",
            result["verdict"],
            best["prob_lift_min"],
            best["directional_score_min"],
            best["validation"]["profit_factor"],
            best["validation"]["expectancy"] * 1e4,
        )
    else:
        logger.info("threshold sweep verdict=%s", result.get("verdict"))


def _recalibrate(config: dict) -> None:
    """Refit calibration between retrains when it has drifted off the current
    market regime — far cheaper than a retrain, and the thing that goes stale
    first when event frequency moves (audit M5)."""
    from amber.models.recalibrate import check_and_recalibrate, save_health

    storage = config["storage"]
    res = check_and_recalibrate(Path(storage["models_dir"]), Path(storage["datasets_dir"]))
    save_health(Path(storage["logs_dir"]), res)
    if res.get("status") != "ok":
        return
    if res.get("refit"):
        for target, rep in res.get("heads", {}).items():
            if rep.get("refit"):
                logger.info(
                    "recalibrated %s: ECE %.4f -> %.4f, bias %+.4f -> %+.4f",
                    target, rep["before"]["ece"], rep["after"]["ece"],
                    rep["before"]["bias"], rep["after"]["bias"],
                )
    else:
        worst = max((r["before"]["ece"] for r in res.get("heads", {}).values()), default=0.0)
        logger.info("calibration still healthy (worst ECE %.4f)", worst)


IGNITION_SUMMARY_SEC = 1800
_ignition_summary_at = [0.0]


def _update_ledger(config: dict) -> None:
    """Score every alert whose horizon has elapsed (CLAUDE.md section 11).

    Runs right after normalisation, when the newest candles are on disk. Cheap:
    it reads only the tail of the candle files for symbols with a pending alert.
    """
    from amber.monitoring.ledger import update_ledger

    storage = config["storage"]
    led = config.get("ledger", {}) if isinstance(config.get("ledger"), dict) else {}
    try:
        n = update_ledger(
            Path(storage["logs_dir"]),
            Path(storage["raw_dir"]),
            StateStore(Path(storage["state_dir"])),
            lag_bars=int(led.get("lag_bars", 1)),
            cost=float(led.get("cost", 0.0009)),
            expire_hours=float(led.get("expire_hours", 6)),
        )
        if n:
            logger.info("ledger: scored %s alerts", n)
    except Exception as exc:  # bookkeeping must never stop the pipeline
        logger.error("ledger update failed: %s", exc)

    # Ignition warnings: every calm bar the scanner scored, resolved the same
    # way, into a ledger of its own.
    try:
        from amber.signals.ignition_live import BRACKET_TRIGGER, LEDGER_FILE, LEDGER_STATE_KEY, RECORDS_FILE

        n = update_ledger(
            Path(storage["logs_dir"]),
            Path(storage["raw_dir"]),
            StateStore(Path(storage["state_dir"])),
            lag_bars=int(led.get("lag_bars", 1)),
            cost=float(led.get("cost", 0.0009)),
            expire_hours=float(led.get("expire_hours", 6)),
            sources={"calm": RECORDS_FILE},
            ledger_file=LEDGER_FILE,
            state_key=LEDGER_STATE_KEY,
            bracket=BRACKET_TRIGGER,
        )
        if n:
            logger.info("ignition ledger: scored %s calm bars", n)
        now = time.time()
        if now - _ignition_summary_at[0] >= IGNITION_SUMMARY_SEC:
            from amber.signals.ignition_live import save_summary, summarize_ignition

            _ignition_summary_at[0] = now
            save_summary(Path(storage["logs_dir"]), summarize_ignition(Path(storage["logs_dir"])))
    except Exception as exc:
        logger.error("ignition ledger update failed: %s", exc)


# A failed or skipped attempt (not enough calm history yet) leaves no
# artifact, which would read as "due" on every 90-second cycle — each one
# reading ~1.3 GB of features. Attempts are spaced at least an hour apart.
IGNITION_RETRY_SEC = 3600
_ignition_last_try = [0.0]


def _train_ignition_if_due(config: dict, now: float | None = None) -> bool:
    """Daily ignition model (amber/signals/ignition_live.py).

    Takes the retrain lock: reading 30 days of features and training is the
    second-heaviest job on the box and must not overlap the hourly retrain or
    a manual one. Normalisation pauses for its duration (minutes), and the
    WS collector keeps buffering meanwhile.
    """
    from amber.signals.ignition_live import artifact_age_min, train_ignition

    ign = config.get("ignition", {}) if isinstance(config.get("ignition"), dict) else {}
    if not ign.get("enabled", False):
        return False
    storage = config["storage"]
    models_root = Path(storage["models_dir"])
    age = artifact_age_min(models_root)
    if age is not None and age < float(ign.get("retrain_min", 1440)):
        return False
    now = time.time() if now is None else now
    if now - _ignition_last_try[0] < IGNITION_RETRY_SEC:
        return False
    _ignition_last_try[0] = now
    try:
        models_root.mkdir(parents=True, exist_ok=True)
        with SingleInstanceLock(models_root, "train"):
            # Logged at the start too: the run takes ~10 minutes and the
            # result line was the only evidence it had begun.
            logger.info("ignition training started: %s days of features, ~10 min, normalisation pauses meanwhile",
                        ign.get("train_days", 30))
            res = train_ignition(
                Path(storage["features_dir"]), models_root,
                days=float(ign.get("train_days", 30)),
                min_warmup_bars=int(config.get("labeling", {}).get("min_warmup_bars", 60)),
                budget=float(ign.get("budget", 0.01)),
                logs_root=Path(storage["logs_dir"]) if storage.get("logs_dir") else None,
            )
        logger.info("ignition training: %s", res)
    except AlreadyRunning:
        logger.info("ignition training deferred: another training job holds the lock")
    except Exception as exc:
        logger.error("ignition training failed: %s", exc)
    return True


def main() -> None:
    cfg = ConfigLoader(Path.cwd()).load_yaml("config/amber.yaml")
    setup_logging(cfg.get("run", {}).get("log_level", "INFO"))
    # One loop per box. A second one (the dashboard's start button while
    # systemd runs this) meant two retrains at once and two ledger writers.
    try:
        with SingleInstanceLock(Path(cfg["storage"]["state_dir"]) / "locks", "pipeline_loop"):
            _run(cfg)
    except AlreadyRunning as exc:
        logger.warning("pipeline loop already running; not starting another (%s)", exc)


def _run(cfg: dict) -> None:
    pipeline_cfg = cfg.get("pipeline", {}) if isinstance(cfg.get("pipeline", {}), dict) else {}
    interval = max(15, int(pipeline_cfg.get("loop_sec", 60)))
    retrain_min = int(pipeline_cfg.get("retrain_min", 60))
    logger.info("pipeline loop started interval=%ss retrain_min=%s", interval, retrain_min)

    # Free space before doing anything else: if the box was wedged by a full
    # disk, a restart must be able to dig out instead of immediately re-failing.
    _retention_sweep(cfg)

    # Seed history on startup so a fresh box has enough candles to train within
    # minutes instead of waiting ~1h for the WS stream. Idempotent (watermark
    # dedup), so a restart never duplicates data.
    try:
        collector_app.main()
    except Exception as exc:
        logger.warning("startup backfill failed (will rely on WS stream): %s", exc)

    # Retraining is by far the heaviest step. If it is what exhausted memory,
    # restarting straight into another one turns a single OOM into a crash loop,
    # so only a box with no model yet retrains immediately; one that already has
    # a model waits out the normal interval and keeps collecting meanwhile.
    models_dir = Path(cfg.get("storage", {}).get("models_dir", "data/models"))
    has_model = any(models_dir.glob("model_*/model.json")) if models_dir.exists() else False
    last_retrain = time.time() if has_model else 0.0
    if has_model:
        logger.info("existing model found; first retrain in %s min (restart-safe)", retrain_min)

    tune_min = int(pipeline_cfg.get("tune_min", 1440))
    last_tune = 0.0
    recal_min = int(pipeline_cfg.get("recal_min", 20))
    last_recal = 0.0

    while True:
        _retention_sweep(cfg)

        for stage, fn in (("normalize", normalize_app.main), ("features", features_app.main)):
            try:
                fn()
            except Exception as exc:  # keep the loop alive across transient errors
                logger.error("pipeline stage %s failed: %s", stage, exc)

        _update_ledger(cfg)

        now = time.time()
        if retrain_min > 0 and (now - last_retrain) >= retrain_min * 60:
            try:
                _retrain(cfg)
            except NotEnoughData as exc:
                logger.info("auto-retrain skipped: %s", exc)
            except AlreadyRunning as exc:
                logger.warning("auto-retrain skipped: a manual retrain is running (%s)", exc)
            except Exception as exc:
                logger.error("auto-retrain failed: %s", exc)
            last_retrain = now

        _train_ignition_if_due(cfg)

        if recal_min > 0 and (now - last_recal) >= recal_min * 60:
            try:
                _recalibrate(cfg)
            except Exception as exc:
                logger.info("recalibration skipped: %s", exc)
            last_recal = now

        # Threshold sweep: computed on a schedule so the operating point can be
        # reviewed without an SSH session. It only ever *reports* — adopting
        # whatever validates on any given day would be multiple testing, so the
        # decision stays with the operator (one click in the dashboard).
        if tune_min > 0 and (now - last_tune) >= tune_min * 60:
            try:
                _tune(cfg)
            except Exception as exc:
                logger.info("threshold sweep skipped: %s", exc)
            last_tune = now

        time.sleep(interval)


if __name__ == "__main__":
    main()
