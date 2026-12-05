"""Local end-to-end pipeline: collect -> features -> train/select -> monitor.

Data path (see docs/ops-architecture.md):
  1) incremental_weather_air_quality.py  — daily API pull (embeds hourly→daily aggregate)
  2) fetch_urti_bulletin.py              — scrape CDA weekly PDFs → urti_weekly.csv
  3) create_weekly_master_from_raw.py    — historical labelled master
  4) prepare_weekly_forecast_input.py    — Thursday forecast feature row

Stages:

  python -m src.pipeline.run_local_pipeline --stage collect
  python -m src.pipeline.run_local_pipeline --stage features
  python -m src.pipeline.run_local_pipeline --stage train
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


def run(cmd: list[str], env: dict | None = None) -> None:
    print(f"\n==> {' '.join(cmd)}", flush=True)
    merged = os.environ.copy()
    if env:
        merged.update(env)
    merged["PYTHONPATH"] = f"{SRC}:{ROOT}" + (
        f":{merged['PYTHONPATH']}" if merged.get("PYTHONPATH") else ""
    )
    subprocess.run(cmd, cwd=ROOT, env=merged, check=True)


def stage_collect() -> None:
    """Pull weather/air quality (if API key), then automate URTI from CDA PDFs.

    Weather may be skipped when DATA_GOV_SG_API_KEY is missing so URTI sync
    still works from the Streamlit Update button.
    """
    bootstrap_days = os.environ.get("COLLECT_BOOTSTRAP_DAYS", "14")
    api_key = (os.environ.get("DATA_GOV_SG_API_KEY") or "").strip()
    skip_weather = os.environ.get("COLLECT_SKIP_WEATHER", "").lower() in (
        "1",
        "true",
        "yes",
    )
    if skip_weather or not api_key or api_key in {"replace_me", "your_key_here"}:
        print(
            "Skipping weather/air-quality collect "
            "(no usable DATA_GOV_SG_API_KEY or COLLECT_SKIP_WEATHER set).",
            flush=True,
        )
    else:
        run(
            [
                sys.executable,
                str(SRC / "incremental_weather_air_quality.py"),
                "--bootstrap-days",
                str(bootstrap_days),
            ]
        )
    # Latest bulletins only by default; set URTI_MAX_WEEKS=0 for full year backfill.
    max_weeks = os.environ.get("URTI_MAX_WEEKS", "8")
    urti_cmd = [sys.executable, str(SRC / "fetch_urti_bulletin.py")]
    if max_weeks not in ("0", "", "all"):
        urti_cmd.extend(["--max-weeks", str(max_weeks)])
    if os.environ.get("URTI_REFRESH", "").lower() in ("1", "true", "yes"):
        urti_cmd.append("--refresh")
    run(urti_cmd)


def stage_features() -> None:
    """Steps 4–5: historical weekly master + Thursday forecast input from raw."""
    run([sys.executable, str(SRC / "create_weekly_master_from_raw.py")])
    run([sys.executable, str(SRC / "prepare_weekly_forecast_input.py")])

def stage_train() -> None:
    """Ingest split features, transform, train/select model into artifacts/."""
    run([sys.executable, str(SRC / "components" / "data_ingestion.py")])


def stage_monitor() -> None:
    """Generate Evidently data/prediction monitoring reports."""
    run([sys.executable, str(ROOT / "monitoring" / "evidently" / "run_evidently.py")])


STAGES = {
    "collect": stage_collect,
    "features": stage_features,
    "train": stage_train,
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
        help="When stage=all, skip API collection (useful offline)",
    )
    args = parser.parse_args()

    if args.stage == "all":
        order = ["collect", "features", "train", "monitor"]
        if args.skip_collect:
            order = [s for s in order if s != "collect"]
        for name in order:
            STAGES[name]()
    else:
        STAGES[args.stage]()

    print("\nPipeline stage(s) completed.", flush=True)


if __name__ == "__main__":
    main()
