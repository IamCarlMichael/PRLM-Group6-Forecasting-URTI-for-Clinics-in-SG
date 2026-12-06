"""Local end-to-end pipeline: collect -> features -> retrain(GBM) -> monitor.

Data path (see docs/ops-architecture.md):
  1) incremental_weather_air_quality.py  — daily API pull (embeds hourly→daily aggregate)
  2) fetch_urti_bulletin.py              — scrape CDA weekly PDFs → urti_weekly.csv
  3) create_weekly_master_from_raw.py    — historical labelled master
  4) prepare_weekly_forecast_input.py    — Thursday forecast feature row
  5) train_production_gbm.py             — production GBM retrain

Stages:

  python -m src.pipeline.run_local_pipeline --stage collect
  python -m src.pipeline.run_local_pipeline --stage features
  python -m src.pipeline.run_local_pipeline --stage train
  python -m src.pipeline.run_local_pipeline --stage retrain
  python -m src.pipeline.run_local_pipeline --stage monitor
  python -m src.pipeline.run_local_pipeline --stage all
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from config.load_secrets import load_secrets

    load_secrets()
except Exception:
    # Secrets loader is optional; Docker/runtime env may already provide keys.
    pass


def run(cmd: list[str], env: dict | None = None, *, check: bool = True) -> int:
    print(f"\n==> {' '.join(cmd)}", flush=True)
    merged = os.environ.copy()
    if env:
        merged.update(env)
    merged["PYTHONPATH"] = f"{SRC}:{ROOT}" + (
        f":{merged['PYTHONPATH']}" if merged.get("PYTHONPATH") else ""
    )
    completed = subprocess.run(cmd, cwd=ROOT, env=merged, check=False)
    if check and completed.returncode != 0:
        raise subprocess.CalledProcessError(
            completed.returncode, completed.args
        )
    return int(completed.returncode)


def stage_collect() -> None:
    """Pull weather/air quality (if API key), then automate URTI from CDA PDFs.

    Weather may be skipped when DATA_GOV_SG_API_KEY is missing so URTI sync
    still works from the Streamlit Update button. Weather API failures do not
    block URTI bulletin sync.
    """
    bootstrap_days = os.environ.get("COLLECT_BOOTSTRAP_DAYS", "14")
    api_key = (os.environ.get("DATA_GOV_SG_API_KEY") or "").strip()
    skip_weather = os.environ.get("COLLECT_SKIP_WEATHER", "").lower() in (
        "1",
        "true",
        "yes",
    )
    weather_ok = True
    if skip_weather or not api_key or api_key in {"replace_me", "your_key_here"}:
        print(
            "Skipping weather/air-quality collect "
            "(no usable DATA_GOV_SG_API_KEY or COLLECT_SKIP_WEATHER set).",
            flush=True,
        )
    else:
        weather_rc = run(
            [
                sys.executable,
                str(SRC / "incremental_weather_air_quality.py"),
                "--bootstrap-days",
                str(bootstrap_days),
            ],
            check=False,
        )
        if weather_rc != 0:
            weather_ok = False
            print(
                "WARNING: weather/air-quality collect failed; "
                "continuing with URTI bulletin sync.",
                flush=True,
            )
    # Latest bulletins only by default; set URTI_MAX_WEEKS=0 for full year backfill.
    max_weeks = os.environ.get("URTI_MAX_WEEKS", "8")
    urti_cmd = [sys.executable, str(SRC / "fetch_urti_bulletin.py")]
    if max_weeks not in ("0", "", "all"):
        urti_cmd.extend(["--max-weeks", str(max_weeks)])
    if os.environ.get("URTI_REFRESH", "").lower() in ("1", "true", "yes"):
        urti_cmd.append("--refresh")
    run(urti_cmd)
    # Refresh live Thursday forecast-input rows so Streamlit can show weeks
    # beyond the frozen train/val/test split (uses latest URTI + env on disk).
    live_rc = run(
        [
            sys.executable,
            str(SRC / "prepare_weekly_forecast_input.py"),
            "--sync-recent",
            "--max-issues",
            os.environ.get("LIVE_FORECAST_MAX_ISSUES", "8"),
        ],
        check=False,
    )
    if live_rc != 0:
        print(
            "WARNING: live forecast-input sync did not save new rows "
            "(missing holidays CSV, URTI lag, or weather days 1–3).",
            flush=True,
        )
    if not weather_ok:
        # URTI succeeded; surface weather failure without aborting URTI.
        print(
            "Collect finished with weather/air-quality errors "
            "(URTI sync completed).",
            flush=True,
        )


def stage_features() -> None:
    """Rebuild historical weekly master + Thursday forecast input from raw."""
    run([sys.executable, str(SRC / "create_weekly_master_from_raw.py")])
    run([sys.executable, str(SRC / "prepare_weekly_forecast_input.py")])


def stage_train() -> None:
    """Train / replace the production GBM only."""
    run([sys.executable, "-m", "src.components.train_production_gbm"])


def stage_retrain() -> None:
    """MLOps retrain: optional feature rebuild, then production GBM, then monitor.

    Env:
      RETRAIN_WITH_FEATURES=1  — rebuild weekly master + forecast input first
      RETRAIN_WITH_MONITOR=0   — skip Evidently after train (default: run monitor)
    """
    with_features = os.environ.get("RETRAIN_WITH_FEATURES", "1").lower() in (
        "1",
        "true",
        "yes",
    )
    with_monitor = os.environ.get("RETRAIN_WITH_MONITOR", "1").lower() in (
        "1",
        "true",
        "yes",
    )
    print(
        "Starting production GBM retrain "
        f"(features={with_features}, monitor={with_monitor})",
        flush=True,
    )
    if with_features:
        stage_features()
    stage_train()
    if with_monitor:
        stage_monitor()


def stage_monitor() -> None:
    """Generate Evidently data/prediction monitoring reports."""
    run([sys.executable, str(ROOT / "monitoring" / "evidently" / "run_evidently.py")])


STAGES = {
    "collect": stage_collect,
    "features": stage_features,
    "train": stage_train,
    "retrain": stage_retrain,
    "monitor": stage_monitor,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="URTI local Docker-friendly pipeline")
    parser.add_argument(
        "--stage",
        choices=[*STAGES.keys(), "all"],
        default="all",
        help="Pipeline stage to run",
    )
    parser.add_argument(
        "--skip-collect",
        action="store_true",
        help="When stage=all, skip API/URTI collection (useful offline)",
    )
    parser.add_argument(
        "--skip-retrain",
        action="store_true",
        help="When stage=all, skip GBM retrain (collect/features/monitor only)",
    )
    args = parser.parse_args()

    if args.stage == "all":
        # Default full ops loop does not auto-retrain; collect → features → monitor.
        # Explicit retrain: --stage retrain
        order = ["collect", "features", "monitor"]
        if args.skip_collect:
            order = [s for s in order if s != "collect"]
        if not args.skip_retrain and os.environ.get("PIPELINE_AUTO_RETRAIN", "").lower() in (
            "1",
            "true",
            "yes",
        ):
            # Insert retrain before monitor when explicitly enabled.
            if "monitor" in order:
                order.insert(order.index("monitor"), "retrain")
            else:
                order.append("retrain")
        for name in order:
            if name == "retrain":
                stage_retrain()
            else:
                STAGES[name]()
    else:
        STAGES[args.stage]()

    print("\nPipeline stage(s) completed.", flush=True)


if __name__ == "__main__":
    main()
