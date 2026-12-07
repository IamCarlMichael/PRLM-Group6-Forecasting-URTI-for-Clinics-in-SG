"""Polyclinic Attendance Forecast — Streamlit UI matching the dashboard sketch."""

from __future__ import annotations

import json
import pickle
import subprocess
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.gbm_from_scratch import GradientBoostingRegressor  # noqa: F401

REGISTRY_PATH = ROOT / "models" / "model_registry.json"
URTI_WEEKLY_PATH = ROOT / "data" / "raw" / "urti-attendance" / "urti_weekly.csv"
FORECAST_INPUT_DIR = ROOT / "data" / "processed-master-weekly" / "forecast-inputs"
SPLIT_CANDIDATES = [
    ROOT / "data" / "split-data",
    ROOT / "notebook" / "data",
]
PREFIX = "weekly_phv2_final"
ID_COLS = ["forecast_issue_date", "target_week_start_date"]
TARGET_COL = "target_pct_change_vs_l7d"


def fmt_day(d: date, *, with_year: bool = True) -> str:
    """Display calendar day; include year by default so weeks are not misread across years."""
    if sys.platform != "win32":
        return d.strftime("%-d %b %Y") if with_year else d.strftime("%-d %b")
    return d.strftime("%d %b %Y") if with_year else d.strftime("%d %b")


def fmt_range(start: date, end: date) -> str:
    """Sun–Sat (or any) range with year(s) always shown."""
    if start.year == end.year:
        # "3 Dec – 9 Dec 2023"
        left = fmt_day(start, with_year=False)
        return f"{left} – {fmt_day(end)}"
    return f"{fmt_day(start)} – {fmt_day(end)}"


@st.cache_resource
def load_registry():
    if not REGISTRY_PATH.exists():
        return None
    return json.loads(REGISTRY_PATH.read_text())


@st.cache_resource
def load_model(path: str):
    with (ROOT / path).open("rb") as f:
        return pickle.load(f)


def _actual_pct_from_urti(target_start: date, lag_avg: float) -> float | None:
    """If target-week URTI is on disk, return actual % change vs lag."""
    if not URTI_WEEKLY_PATH.exists() or lag_avg == 0:
        return None
    try:
        urti = pd.read_csv(URTI_WEEKLY_PATH, parse_dates=["week_start"])
    except Exception:  # noqa: BLE001
        return None
    match = urti.loc[urti["week_start"].dt.date == target_start]
    if match.empty:
        return None
    actual = float(match.iloc[-1]["urti_attendance_daily_avg"])
    return (actual / float(lag_avg) - 1.0) * 100.0


def _load_live_forecast_frames(feature_cols: list[str] | None = None) -> list[pd.DataFrame]:
    """Load forecast_input_*.csv rows built after Update / --sync-recent."""
    if not FORECAST_INPUT_DIR.exists():
        return []
    frames: list[pd.DataFrame] = []
    for path in sorted(FORECAST_INPUT_DIR.glob("forecast_input_*.csv")):
        try:
            df = pd.read_csv(path, parse_dates=ID_COLS)
        except Exception:  # noqa: BLE001
            continue
        if df.empty:
            continue
        df["source"] = "live"
        # Attach actual target when that Sun–Sat URTI bulletin already exists.
        actuals = []
        for _, row in df.iterrows():
            target_start = pd.Timestamp(row["target_week_start_date"]).date()
            lag = float(row.get("urti_lag_1w_avg", 0.0))
            actuals.append(_actual_pct_from_urti(target_start, lag))
        df[TARGET_COL] = actuals
        frames.append(df)
    return frames


@st.cache_data
def load_history() -> pd.DataFrame:
    split_dir = next(
        (p for p in SPLIT_CANDIDATES if (p / f"{PREFIX}_train_features.csv").exists()),
        None,
    )
    frames: list[pd.DataFrame] = []
    if split_dir is not None:
        for name in ("train", "validation", "test"):
            feat_path = split_dir / f"{PREFIX}_{name}_features.csv"
            targ_path = split_dir / f"{PREFIX}_{name}_targets.csv"
            if not feat_path.exists() or not targ_path.exists():
                continue
            feat = pd.read_csv(feat_path, parse_dates=ID_COLS)
            targ = pd.read_csv(targ_path, parse_dates=ID_COLS)
            merged = feat.merge(targ, on=ID_COLS, how="inner", validate="one_to_one")
            merged["source"] = name
            frames.append(merged)

    split_history = (
        pd.concat(frames, ignore_index=True, sort=False)
        if frames
        else pd.DataFrame()
    )
    split_targets: set[date] = set()
    if not split_history.empty:
        split_targets = set(split_history["target_week_start_date"].dt.date.tolist())

    # Only keep forecast-input rows for weeks NOT already in train/val/test.
    # Otherwise every synced Thursday overwrites history and all labels become "live".
    live_frames = []
    for live_df in _load_live_forecast_frames():
        mask = ~live_df["target_week_start_date"].dt.date.isin(split_targets)
        filtered = live_df.loc[mask].copy()
        if not filtered.empty:
            live_frames.append(filtered)

    all_frames = ([split_history] if not split_history.empty else []) + live_frames
    if not all_frames:
        return pd.DataFrame()

    history = (
        pd.concat(all_frames, ignore_index=True, sort=False)
        .drop_duplicates(subset=ID_COLS, keep="first")
        .sort_values("target_week_start_date")
        .reset_index(drop=True)
    )
    if "source" not in history.columns:
        history["source"] = "split"
    return history


def latest_urti_bulletin() -> dict | None:
    """Latest row from scraped CDA URTI weekly CSV (Sun–Sat epi week)."""
    if not URTI_WEEKLY_PATH.exists():
        return None
    try:
        df = pd.read_csv(URTI_WEEKLY_PATH, parse_dates=["week_start", "week_end"])
    except Exception:  # noqa: BLE001
        return None
    if df.empty:
        return None
    row = df.sort_values("week_start").iloc[-1]
    start = pd.Timestamp(row["week_start"]).date()
    end = pd.Timestamp(row["week_end"]).date()
    return {
        "year": int(row["year"]),
        "epi_week": int(row["epi_week"]),
        "week_start": start,
        "week_end": end,
        "attendance": float(row["urti_attendance_daily_avg"]),
    }


def data_coverage_caption() -> str:
    """Short on-disk coverage line for URTI / weather / holidays (for demo UI)."""
    parts: list[str] = []
    urti = latest_urti_bulletin()
    if urti is not None:
        parts.append(
            f"URTI → {fmt_day(urti['week_end'])} "
            f"(W{urti['epi_week']:02d})"
        )
    weather_path = ROOT / "data" / "raw" / "weather" / "air_temperature_daily_singapore.csv"
    if weather_path.exists():
        try:
            w = pd.read_csv(weather_path, parse_dates=["date"])
            if not w.empty:
                parts.append(
                    f"Weather/AQ → {fmt_day(pd.Timestamp(w['date'].max()).date())}"
                )
        except Exception:  # noqa: BLE001
            pass
    holiday_path = (
        ROOT / "data" / "raw" / "public-holidays" / "SingaporePublicHolidaysconsolidated.csv"
    )
    if holiday_path.exists():
        try:
            h = pd.read_csv(holiday_path)
            hdates = pd.to_datetime(h["date"], format="mixed", dayfirst=True)
            parts.append(
                f"Holidays → {int(hdates.max().year)} (yearly)"
            )
        except Exception:  # noqa: BLE001
            pass
    return " · ".join(parts) if parts else "No raw coverage info found."


def run_data_sync() -> tuple[bool, str]:
    """Same Update button: weather/air-quality (if API key) + CDA URTI bulletin sync."""
    import os

    api_key = (os.getenv("DATA_GOV_SG_API_KEY") or "").strip()
    api_ready = bool(api_key) and api_key not in {"replace_me", "your_key_here"}

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{ROOT / 'src'}:{ROOT}" + (
        f":{env['PYTHONPATH']}" if env.get("PYTHONPATH") else ""
    )
    # Keep URTI runnable even without a data.gov.sg key.
    if not api_ready:
        env["COLLECT_SKIP_WEATHER"] = "1"

    try:
        result = subprocess.run(
            [sys.executable, "-m", "src.pipeline.run_local_pipeline", "--stage", "collect"],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, "Data sync timed out after 15 minutes."
    except Exception as exc:  # noqa: BLE001
        return False, f"Data sync failed to start: {exc}"

    combined = f"{result.stdout or ''}\n{result.stderr or ''}"
    lines = [ln for ln in combined.strip().splitlines() if ln.strip()]
    urti_line = next((ln for ln in reversed(lines) if "URTI bulletin sync complete" in ln), "")
    live_line = next((ln for ln in reversed(lines) if "Live forecast sync:" in ln), "")
    weather_skipped = any("Skipping weather/air-quality collect" in ln for ln in lines)
    weather_failed = any(
        "weather/air-quality collect failed" in ln
        or "Collect finished with weather/air-quality errors" in ln
        or "Update stopped:" in ln
        for ln in lines
    )

    if result.returncode == 0:
        parts = []
        if weather_skipped or not api_ready:
            parts.append("Weather/air-quality skipped (no API key).")
        elif weather_failed:
            parts.append(
                "Weather/air-quality failed (check API key / data.gov.sg); "
                "URTI sync still ran."
            )
        else:
            parts.append("Weather/air-quality updated from data.gov.sg.")
        parts.append(urti_line or "URTI bulletin sync finished.")
        if live_line:
            parts.append(live_line)
        elif any("live forecast-input sync did not save" in ln for ln in lines):
            parts.append(
                "Live forecast weeks not refreshed (need holidays CSV + weather days 1–3)."
            )
        return True, " ".join(parts)

    summary = "\n".join(lines[-12:]) if lines else "Unknown collector error."
    return False, summary


def predict_row(model, feature_cols: list[str], row: pd.Series) -> float:
    X = row[feature_cols].to_numpy(dtype=float).reshape(1, -1)
    return float(model.predict(X)[0])


def main() -> None:
    st.set_page_config(
        page_title="Polyclinic Attendance Forecast",
        page_icon="🏥",
        layout="centered",
    )

    st.title("Polyclinic Attendance Forecast")
    st.info(
        "Weekly URTI attendance forecast for Singapore polyclinics. "
        "Use **Update** to sync weather/air-quality (API) and the latest CDA "
        "URTI bulletin, then pick a prediction week for the next-week % change "
        "(production model: **GBM**)."
    )

    registry = load_registry()
    if registry is None:
        st.error(
            "No trained models found. Run "
            "`docker compose --profile train-models run --rm train-models` first."
        )
        st.stop()

    history = load_history()
    if history.empty:
        st.error("No split feature/target CSVs found under data/split-data or notebook/data.")
        st.stop()

    feature_cols = registry["feature_cols"]
    production_model = registry.get("production_model") or (
        "GBM" if "GBM" in registry.get("models", {}) else next(iter(registry["models"]))
    )
    if production_model not in registry["models"]:
        st.error(
            f"Production model `{production_model}` missing from registry. "
            "Run `docker compose --profile train-models run --rm train-models`."
        )
        st.stop()

    # --- Controls ---
    import os

    _key = (os.getenv("DATA_GOV_SG_API_KEY") or "").strip()
    api_ready = bool(_key) and _key not in {"replace_me", "your_key_here"}
    c1, c2 = st.columns([1, 2])
    with c1:
        update = st.button(
            "Update",
            type="primary",
            help="Sync weather/air-quality (needs API key) and CDA URTI bulletin PDFs",
        )
    with c2:
        st.caption(f"Date: **{fmt_day(date.today())}**")
        if api_ready:
            st.caption("Update: weather + URTI (API key configured)")
        else:
            st.caption("Update: URTI only — set `DATA_GOV_SG_API_KEY` in `.env` for weather")

    if not api_ready:
        st.info(
            "No data.gov.sg API key — **Update** will still sync the weekly URTI bulletin. "
            "Add `DATA_GOV_SG_API_KEY` in `.env` and recreate Streamlit to include weather."
        )

    if update:
        with st.spinner("Syncing weather/air-quality, URTI bulletin, and live forecast weeks…"):
            ok, message = run_data_sync()
        if ok:
            st.success(message)
            st.cache_data.clear()
            history = load_history()
        else:
            st.warning(
                "Data sync did not complete fully. Showing forecast from the latest saved features.\n\n"
                f"{message}"
            )

    latest_urti = latest_urti_bulletin()
    if latest_urti is not None:
        st.caption(
            "Latest CDA URTI bulletin on disk: "
            f"**{latest_urti['year']}-W{latest_urti['epi_week']:02d}** "
            f"({fmt_range(latest_urti['week_start'], latest_urti['week_end'])}) · "
            f"avg **{latest_urti['attendance']:,.0f}**"
        )
    else:
        st.caption("No `urti_weekly.csv` yet — click **Update** to sync CDA bulletins.")

    coverage = data_coverage_caption()
    if coverage:
        st.caption(f"Data on disk: {coverage}")

    # Latest prediction week first. "· live" = forward week only (no actual URTI yet).
    week_meta = (
        history.assign(_start=history["target_week_start_date"].dt.date)
        .sort_values(["_start", "forecast_issue_date"])
        .drop_duplicates(subset=["_start"], keep="last")
    )
    week_options = sorted(week_meta["_start"].unique().tolist(), reverse=True)
    row_by_week = {row["_start"]: row for _, row in week_meta.iterrows()}

    def _week_label(d: date) -> str:
        row = row_by_week.get(d)
        suffix = ""
        if row is not None and str(row.get("source", "")) == "live":
            # Only the true forward forecast(s) — not catch-up weeks that already have actuals.
            if pd.isna(row.get(TARGET_COL)):
                suffix = " · live"
        return f"{fmt_range(d, d + timedelta(days=6))}{suffix}"

    selected_start = st.selectbox(
        "Prediction week (Sun–Sat) — latest first",
        options=week_options,
        index=0,
        format_func=_week_label,
    )
    selected_end = selected_start + timedelta(days=6)

    d1, d2, d3 = st.columns([1, 0.2, 1])
    with d1:
        st.text_input("Start (Sun)", value=fmt_day(selected_start), disabled=True)
    with d2:
        st.markdown("<div style='text-align:center;padding-top:1.7rem'>to</div>", unsafe_allow_html=True)
    with d3:
        st.text_input("End (Sat)", value=fmt_day(selected_end), disabled=True)

    st.caption(f"Production model: **{production_model}**")

    row = history.loc[
        history["target_week_start_date"].dt.date == selected_start
    ].iloc[-1]
    is_live = str(row.get("source", "")) == "live" and pd.isna(row.get(TARGET_COL))

    # CDA / lag week shown in sketch is 2 weeks before prediction week start
    cda_start = selected_start - timedelta(days=14)
    cda_end = cda_start + timedelta(days=6)
    cda_attendance = float(row["urti_lag_1w_avg"])

    st.subheader("Latest reported attendance")
    st.metric(
        label=f"URTI attendance from CDA ({fmt_range(cda_start, cda_end)})",
        value=f"{cda_attendance:,.0f}",
    )

    # --- Prediction ---
    model = load_model(registry["models"][production_model]["path"])
    pred_pct = predict_row(model, feature_cols, row)
    pred_attendees = cda_attendance * (1.0 + pred_pct / 100.0)
    delta_label = f"{pred_pct:+.1f}%"

    st.subheader("Next week prediction" + (" (live)" if is_live else ""))
    m1, m2 = st.columns(2)
    with m1:
        st.metric(
            label=f"% change vs {fmt_range(cda_start, cda_end)}",
            value=f"{pred_pct:.1f}%",
            delta=delta_label,
        )
    with m2:
        st.metric(
            label=f"Predicted attendees ({fmt_range(selected_start, selected_end)})",
            value=f"{pred_attendees:,.0f}",
            delta=f"{pred_attendees - cda_attendance:+,.0f}",
        )

    actual_pct = row.get(TARGET_COL)
    if pd.notna(actual_pct):
        st.caption(
            f"Actual % change (from later bulletin): **{float(actual_pct):+.2f}%** · "
            f"error vs model: **{pred_pct - float(actual_pct):+.2f} pp**"
        )
    elif is_live:
        st.caption("Live week — actual URTI for this target Sun–Sat is not published yet.")

    issue = pd.Timestamp(row["forecast_issue_date"]).date()
    st.caption(
        f"Forecast issue (Thu): **{fmt_day(issue)}** · "
        f"Model: **{production_model}** · Target: `{registry['target']}`"
        + (" · source: **live forecast-input**" if is_live else "")
    )

    with st.expander("Model validation / test metrics"):
        metrics_df = pd.DataFrame(
            {
                name: {
                    "Val_MAE": info["val"]["MAE"],
                    "Val_RMSE": info["val"]["RMSE"],
                    "Val_R2": info["val"]["R2"],
                    "Test_MAE": info["test"]["MAE"],
                    "Test_RMSE": info["test"]["RMSE"],
                    "Test_R2": info["test"]["R2"],
                }
                for name, info in registry["models"].items()
            }
        ).T
        st.dataframe(metrics_df.round(4), use_container_width=True)
        st.caption(
            "These validation and test metrics are from the selection-stage model "
            "(train fit with validation early stopping). "
            "The deployed model was subsequently refitted on all three splits "
            "(train + validation + test)."
        )
        note = (registry.get("models") or {}).get(production_model, {}).get("note")
        if note:
            st.caption(note)

    with st.expander("Feature values used for this week"):
        st.dataframe(
            pd.DataFrame([{c: row[c] for c in feature_cols}]).T.rename(columns={0: "value"}),
            use_container_width=True,
        )


if __name__ == "__main__":
    main()
