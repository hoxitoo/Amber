"""Short after a pump, buy after a dump: does fading the extreme move pay? Read-only.

    python scripts/run_pump_check.py                 # tops up the archive cache, then runs
    python scripts/run_pump_check.py --no-download   # cached data only

Hourly bars and funding of every USDT perpetual in the public Binance archive,
delisted coins included (no keys), cached in data/history/binance_1h (~310 MB,
first download ~15 min). Eighteen pre-registered variants, rules and verdicts
in amber/backtest/pump.py. Holds the retrain lock while it computes, so it
never shares memory with a retrain.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from amber.common.config import ConfigLoader, enter_project_root  # noqa: E402


def last_complete_month(now: datetime | None = None) -> str:
    now = now or datetime.now(timezone.utc)
    y, m = (now.year, now.month - 1) if now.month > 1 else (now.year - 1, 12)
    return f"{y:04d}-{m:02d}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    root = enter_project_root(__file__)
    config = ConfigLoader(root).load_yaml("config/amber.yaml")
    import numpy as np

    from amber.backtest.history import download_universe
    from amber.backtest.pump import format_study, run_study
    from amber.common.locks import AlreadyRunning, SingleInstanceLock

    storage = config["storage"]
    cache = Path(storage.get("root", "data")) / "history" / "binance_1h"
    cache.mkdir(parents=True, exist_ok=True)
    if not args.no_download:
        t0 = time.time()
        print(f"архив Binance: загрузка до {last_complete_month()} включительно в {cache} ...", flush=True)
        done = download_universe(cache, last_month=last_complete_month(), workers=args.workers,
                                 progress=lambda k, n: print(f"  {k}/{n} монет, {time.time() - t0:.0f} c", flush=True))
        print(f"  готово: {len(done)} монет", flush=True)
    symbols = sorted(p.stem for p in cache.glob("*.npz") if not p.stem.endswith(".tmp"))
    if not symbols:
        print("нет данных: запусти без --no-download", file=sys.stderr)
        return 2

    def load(sym: str):
        try:
            with np.load(cache / f"{sym}.npz") as z:
                return {k: z[k] for k in ("hour", "open", "high", "low", "close", "qvol", "f_ts", "f_rate")}
        except (OSError, KeyError, ValueError):
            return None

    models_root = Path(storage["models_dir"])
    models_root.mkdir(parents=True, exist_ok=True)
    try:
        with SingleInstanceLock(models_root, "train"):
            t0 = time.time()
            result = run_study(load, symbols)
            print(f"расчёт: {time.time() - t0:.0f} c", flush=True)
    except AlreadyRunning:
        print("Сейчас идёт переобучение модели (amber-pipeline). Повтори через 3-4 минуты.", file=sys.stderr)
        return 3
    print()
    print(format_study(result))
    out = Path(storage["logs_dir"]) / "pump_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
    print(f"\nsaved: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
