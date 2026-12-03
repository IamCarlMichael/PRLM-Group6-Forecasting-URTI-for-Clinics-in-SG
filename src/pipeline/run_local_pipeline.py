"""Local end-to-end pipeline: collect -> features -> train/select -> monitor.

Stages can be run individually:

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
    """Pull incremental weather + air quality from data.gov.sg APIs."""
    bootstrap_days = os.environ.get("COLLECT_BOOTSTRAP_DAYS", "14")
    run(
        [
            sys.executable,
            str(SRC / "incremental_weather_air_quality.py"),
            "--bootstrap-days",
            str(bootstrap_days),
        ]
    )


def stage_features() -> None:
    """Build weekly master + Thursday forecast input from raw data."""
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
