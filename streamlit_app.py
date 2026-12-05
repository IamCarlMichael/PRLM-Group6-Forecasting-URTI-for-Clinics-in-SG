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
SPLIT_CANDIDATES = [
    ROOT / "data" / "split-data",
    ROOT / "notebook" / "data",
]
PREFIX = "weekly_phv2_final"
ID_COLS = ["forecast_issue_date", "target_week_start_date"]


def fmt_day(d: date) -> str:
    return d.strftime("%-d %b") if sys.platform != "win32" else d.strftime("%d %b")


def fmt_range(start: date, end: date) -> str:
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


def run_weather_update() -> tuple[bool, str]:
    import os

    api_key = (os.getenv("DATA_GOV_SG_API_KEY") or "").strip()
    if not api_key or api_key in {"replace_me", "your_key_here"}:
        return (
            False,
            "Missing DATA_GOV_SG_API_KEY. Create a `.env` file in the project root "
            "(copy from `.env.example`), set your data.gov.sg key, then recreate Streamlit:\n\n"
            "```bash\n"
            "cp .env.example .env\n"
            "# edit .env and set DATA_GOV_SG_API_KEY=...\n"
            "docker compose up -d --force-recreate streamlit\n"
            "```",
        )

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{ROOT / 'src'}:{ROOT}" + (
        f":{env['PYTHONPATH']}" if env.get("PYTHONPATH") else ""
    )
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
        return False, "Weather update timed out after 15 minutes."
    except Exception as exc:  # noqa: BLE001
        return False, f"Weather update failed to start: {exc}"

    if result.returncode == 0:
        return True, "Weather / air-quality data updated from data.gov.sg APIs."

    combined = f"{result.stdout or ''}\n{result.stderr or ''}"
    if "DATA_GOV_SG_API_KEY" in combined:
        return False, "DATA_GOV_SG_API_KEY is missing or invalid in the container environment."
    # Keep UI readable: show only the last meaningful lines
    lines = [ln for ln in combined.strip().splitlines() if ln.strip()]
    summary = "\n".join(lines[-8:]) if lines else "Unknown collector error."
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

    st.title("Tampines Polyclinic Attendance Forecast")
    st.info(
        "Weekly URTI attendance forecast for Singapore polyclinics. "
        "Update weather/air-quality inputs, choose a model, and view next-week "
        "predicted % change and attendance level."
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
    model_names = list(registry["models"].keys())

    # --- Controls ---
    import os

    _key = (os.getenv("DATA_GOV_SG_API_KEY") or "").strip()
    api_ready = bool(_key) and _key not in {"replace_me", "your_key_here"}
    c1, c2 = st.columns([1, 2])
    with c1:
        update = st.button(
            "Update",
            type="primary",
            help="Pull latest weather / air-quality from APIs",
            disabled=not api_ready,
        )
    with c2:
        st.caption(f"Date: **{fmt_day(date.today())} {date.today().year}**")
        if api_ready:
            st.caption("API key: configured")
        else:
            st.caption("API key: missing — set `DATA_GOV_SG_API_KEY` in `.env`")

    if not api_ready:
        st.warning(
            "Weather **Update** needs a data.gov.sg API key. "
            "Copy `.env.example` → `.env`, set `DATA_GOV_SG_API_KEY`, then run "
            "`docker compose up -d --force-recreate streamlit`."
        )

    if update:
        with st.spinner("Updating weather and air-quality data…"):
            ok, message = run_weather_update()
        if ok:
            st.success(message)
            st.cache_data.clear()
        else:
            st.warning(
                "API update did not complete. Showing forecast from the latest saved features.\n\n"
                f"{message}"
            )

    week_options = history["target_week_start_date"].dt.date.tolist()
    default_idx = len(week_options) - 1
    selected_start = st.selectbox(
        "Prediction week",
        options=week_options,
        index=default_idx,
        format_func=lambda d: f"{fmt_day(d)} to {fmt_day(d + timedelta(days=6))}",
    )
    selected_end = selected_start + timedelta(days=6)

    d1, d2, d3 = st.columns([1, 0.2, 1])
    with d1:
        st.text_input("Start", value=fmt_day(selected_start), disabled=True)
    with d2:
        st.markdown("<div style='text-align:center;padding-top:1.7rem'>to</div>", unsafe_allow_html=True)
    with d3:
        st.text_input("End", value=fmt_day(selected_end), disabled=True)

    selected = st.radio("Model", model_names, horizontal=True)
    compare = st.checkbox("Compare with the other model", value=False)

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
    model = load_model(registry["models"][selected]["path"])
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

    st.caption(
        f"Issue date: {pd.Timestamp(row['forecast_issue_date']).date().isoformat()} · "
        f"Model: **{selected}** · Target: `{registry['target']}`"
    )

    if compare:
        other = [n for n in model_names if n != selected][0]
        other_model = load_model(registry["models"][other]["path"])
        other_pct = predict_row(other_model, feature_cols, row)
        other_attendees = cda_attendance * (1.0 + other_pct / 100.0)
        st.write(
            pd.DataFrame(
                [
                    {
                        "model": selected,
                        "pred_pct_change": round(pred_pct, 2),
                        "pred_attendees": round(pred_attendees, 1),
                    },
                    {
                        "model": other,
                        "pred_pct_change": round(other_pct, 2),
                        "pred_attendees": round(other_attendees, 1),
                    },
                ]
            )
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
