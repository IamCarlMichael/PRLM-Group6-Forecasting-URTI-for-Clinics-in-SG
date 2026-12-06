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
SPLIT_CANDIDATES = [
    ROOT / "data" / "split-data",
    ROOT / "notebook" / "data",
]
PREFIX = "weekly_phv2_final"
ID_COLS = ["forecast_issue_date", "target_week_start_date"]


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


@st.cache_data
def load_history() -> pd.DataFrame:
    split_dir = next(
        (p for p in SPLIT_CANDIDATES if (p / f"{PREFIX}_train_features.csv").exists()),
        None,
    )
    if split_dir is None:
        return pd.DataFrame()

    frames = []
    for name in ("train", "validation", "test"):
        feat_path = split_dir / f"{PREFIX}_{name}_features.csv"
        targ_path = split_dir / f"{PREFIX}_{name}_targets.csv"
        if not feat_path.exists() or not targ_path.exists():
            continue
        feat = pd.read_csv(feat_path, parse_dates=ID_COLS)
        targ = pd.read_csv(targ_path, parse_dates=ID_COLS)
        frames.append(feat.merge(targ, on=ID_COLS, how="inner", validate="one_to_one"))
    if not frames:
        return pd.DataFrame()
    return (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(subset=ID_COLS, keep="last")
        .sort_values("target_week_start_date")
        .reset_index(drop=True)
    )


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
        with st.spinner("Syncing weather/air-quality and URTI bulletin…"):
            ok, message = run_data_sync()
        if ok:
            st.success(message)
            st.cache_data.clear()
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

    # Latest prediction week first (descending).
    week_options = sorted(
        history["target_week_start_date"].dt.date.unique().tolist(),
        reverse=True,
    )
    selected_start = st.selectbox(
        "Prediction week (Sun–Sat) — latest first",
        options=week_options,
        index=0,
        format_func=lambda d: fmt_range(d, d + timedelta(days=6)),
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

    st.subheader("Next week prediction")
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

    issue = pd.Timestamp(row["forecast_issue_date"]).date()
    st.caption(
        f"Forecast issue (Thu): **{fmt_day(issue)}** · "
        f"Model: **{production_model}** · Target: `{registry['target']}`"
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

    with st.expander("Feature values used for this week"):
        st.dataframe(
            pd.DataFrame([{c: row[c] for c in feature_cols}]).T.rename(columns={0: "value"}),
            use_container_width=True,
        )


if __name__ == "__main__":
    main()
