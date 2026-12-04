"""Generate Evidently AI monitoring reports for URTI feature/target drift.

Outputs HTML reports under reports/evidently/ for local review.
Also writes a plain matplotlib distributions page because Evidently's
DATA DISTRIBUTION tab can render empty when Plotly leaves binary (bdata)
arrays undecoded in the saved HTML.
"""

from __future__ import annotations

import base64
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from evidently import ColumnMapping
from evidently.metric_preset import DataDriftPreset, DataQualityPreset, TargetDriftPreset
from evidently.report import Report

ROOT = Path(__file__).resolve().parents[2]
SPLIT = ROOT / "data" / "split-data"
NOTEBOOK_DATA = ROOT / "notebook" / "data"
OUT = ROOT / "reports" / "evidently"
PREFIX = "weekly_phv2_final"
ID_COLS = ["forecast_issue_date", "target_week_start_date"]
TARGET = "target_pct_change_vs_l7d"

_NP_DTYPE = {
    "i1": np.int8,
    "u1": np.uint8,
    "i2": np.int16,
    "u2": np.uint16,
    "i4": np.int32,
    "u4": np.uint32,
    "i8": np.int64,
    "u8": np.uint64,
    "f4": np.float32,
    "f8": np.float64,
}


def resolve_split_dir() -> Path:
    if SPLIT.exists() and any(SPLIT.glob(f"{PREFIX}_train_features.csv")):
        return SPLIT
    if NOTEBOOK_DATA.exists():
        return NOTEBOOK_DATA
    raise FileNotFoundError("Split data not found in data/split-data or notebook/data")


def load_split(split_dir: Path, name: str) -> pd.DataFrame:
    feat = pd.read_csv(split_dir / f"{PREFIX}_{name}_features.csv", parse_dates=ID_COLS)
    targ = pd.read_csv(split_dir / f"{PREFIX}_{name}_targets.csv", parse_dates=ID_COLS)
    df = feat.merge(targ, on=ID_COLS, how="inner", validate="one_to_one")
    return df.sort_values("target_week_start_date").reset_index(drop=True)


def numeric_features(df: pd.DataFrame) -> list[str]:
    return [
        c
        for c in df.columns
        if c not in ID_COLS + [TARGET] and pd.api.types.is_numeric_dtype(df[c])
    ]


def _decode_bdata(dtype: str, bdata: str):
    if dtype not in _NP_DTYPE:
        return None
    raw = base64.b64decode(bdata)
    return np.frombuffer(raw, dtype=_NP_DTYPE[dtype]).tolist()


_BDATA_OBJ = re.compile(
    r'\{\s*"dtype"\s*:\s*"(?P<dtype>i1|u1|i2|u2|i4|u4|i8|u8|f4|f8)"\s*,\s*"bdata"\s*:\s*"(?P<bdata>[^"]+)"\s*'
    r'(?:,\s*"shape"\s*:\s*(?:\[[^\]]*\]|"[^"]*"))?\s*\}'
    r'|\{\s*"bdata"\s*:\s*"(?P<bdata2>[^"]+)"\s*,\s*"dtype"\s*:\s*"(?P<dtype2>i1|u1|i2|u2|i4|u4|i8|u8|f4|f8)"\s*'
    r'(?:,\s*"shape"\s*:\s*(?:\[[^\]]*\]|"[^"]*"))?\s*\}',
    re.DOTALL,
)


def expand_plotly_bdata(html: str) -> str:
    """Replace Plotly typed-array objects with plain JSON lists so bars render."""

    def encode_values(dtype: str, values) -> str:
        if dtype.startswith("f"):
            payload = [
                None
                if (isinstance(v, float) and (np.isnan(v) or np.isinf(v)))
                else float(v)
                for v in values
            ]
        else:
            payload = [int(v) for v in values]
        return json.dumps(payload, separators=(",", ":"))

    def repl(match: re.Match) -> str:
        dtype = match.group("dtype") or match.group("dtype2")
        bdata = match.group("bdata") or match.group("bdata2")
        try:
            values = _decode_bdata(dtype, bdata)
        except Exception:
            return match.group(0)
        if values is None:
            return match.group(0)
        return encode_values(dtype, values)

    return _BDATA_OBJ.sub(repl, html)


_PLOTLY_BDATA_FIX = r"""
<script>
(function () {
  const DTYPE = {
    i1: Int8Array, u1: Uint8Array, i2: Int16Array, u2: Uint16Array,
    i4: Int32Array, u4: Uint32Array, f4: Float32Array, f8: Float64Array
  };
  function decode(obj) {
    if (!obj || typeof obj !== "object" || !obj.bdata || !obj.dtype || !DTYPE[obj.dtype]) return obj;
    const bin = atob(obj.bdata);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return Array.from(new DTYPE[obj.dtype](bytes.buffer));
  }
  function fixTrace(t) {
    if (!t) return t;
    ["x", "y", "z", "r", "theta"].forEach((k) => {
      if (t[k] && t[k].bdata) t[k] = decode(t[k]);
    });
    return t;
  }
  function repair() {
    const plots = document.querySelectorAll(".js-plotly-plot");
    plots.forEach((gd) => {
      if (!gd.data || !window.Plotly) return;
      const data = gd.data.map((t) => fixTrace(Object.assign({}, t)));
      const needs = data.some((t, i) => t !== gd.data[i] || (t.x && t.x !== gd.data[i].x) || (t.y && t.y !== gd.data[i].y) || (t.z && t.z !== gd.data[i].z));
      // Always react if any coordinate was a bdata object originally
      const hadBdata = gd.data.some((t) =>
        ["x", "y", "z"].some((k) => t[k] && typeof t[k] === "object" && t[k].bdata)
      );
      if (!hadBdata) return;
      const fixed = gd.data.map((t) => {
        const n = Object.assign({}, t);
        ["x", "y", "z", "r", "theta"].forEach((k) => {
          if (n[k] && n[k].bdata) n[k] = decode(n[k]);
        });
        return n;
      });
      Plotly.react(gd, fixed, gd.layout || {}, gd.config || {});
    });
  }
  function boot() {
    repair();
    // Evidently swaps tab panes; repair again after clicks.
    document.addEventListener("click", () => setTimeout(repair, 50), true);
    setTimeout(repair, 300);
    setTimeout(repair, 1000);
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
})();
</script>
"""


def patch_evidently_html(path: Path) -> None:
    text = path.read_text(encoding="utf-8", errors="ignore")
    fixed = expand_plotly_bdata(text)
    if _PLOTLY_BDATA_FIX.strip() not in fixed:
        if "</body>" in fixed.lower():
            # case-sensitive replace near end
            idx = fixed.rfind("</body>")
            if idx == -1:
                idx = fixed.rfind("</BODY>")
            fixed = fixed[:idx] + _PLOTLY_BDATA_FIX + fixed[idx:]
        else:
            fixed = fixed + _PLOTLY_BDATA_FIX
    path.write_text(fixed, encoding="utf-8")
    print(f"patched plotly rendering in {path.name}")


def write_distributions_page(
    reference: pd.DataFrame, current: pd.DataFrame, features: list[str]
) -> Path:
    """Always-visible histograms: reference (train) vs current (test)."""
    cols = [TARGET] + features if TARGET in reference.columns else features
    n = len(cols)
    ncols = 3
    nrows = max(1, (n + ncols - 1) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3.2 * nrows))
    axes = np.array(axes).reshape(-1)

    for i, col in enumerate(cols):
        ax = axes[i]
        ref = reference[col].dropna().to_numpy()
        cur = current[col].dropna().to_numpy()
        bins = 12 if col == TARGET or ref.size > 30 else max(4, min(10, max(ref.size, cur.size)))
        ax.hist(ref, bins=bins, alpha=0.55, color="#4d4d4d", label=f"reference (train n={len(ref)})", density=True)
        ax.hist(cur, bins=bins, alpha=0.55, color="#ed0400", label=f"current (test n={len(cur)})", density=True)
        ax.set_title(col, fontsize=9)
        ax.tick_params(labelsize=7)
        if i == 0:
            ax.legend(fontsize=7, loc="best")

    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    fig.suptitle(
        "URTI data distributions — reference (train) vs current (test)",
        fontsize=12,
        y=0.995,
    )
    fig.tight_layout()
    png_path = OUT / "distributions.png"
    fig.savefig(png_path, dpi=140, bbox_inches="tight")
    plt.close(fig)

    html_path = OUT / "distributions.html"
    html_path.write_text(
        f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>URTI Data Distributions</title>
  <style>
    body {{ font-family: Georgia, serif; max-width: 1100px; margin: 2rem auto; padding: 0 1rem; color: #222; }}
    h1 {{ font-size: 1.6rem; margin-bottom: 0.25rem; }}
    p {{ line-height: 1.45; color: #444; }}
    img {{ width: 100%; border: 1px solid #ddd; }}
    code {{ background: #f4f4f4; padding: 0.1rem 0.35rem; }}
    a {{ color: #b00000; }}
  </style>
</head>
<body>
  <h1>Data distributions</h1>
  <p>
    <strong>Reference</strong> = train split (what the model learned from).<br/>
    <strong>Current</strong> = test split (a later window, used as a stand-in for fresh production data).
  </p>
  <p>
    Grey = reference, red = current. Overlap means the feature looks similar;
    big shape/location shifts mean drift (the model may see unfamiliar inputs).
  </p>
  <p>
    Generated {datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")} ·
    reference rows={len(reference)} · current rows={len(current)} ·
    <a href="index.html">back to report index</a>
  </p>
  <img src="distributions.png" alt="Reference vs current feature distributions" />
</body>
</html>
""",
        encoding="utf-8",
    )
    return html_path


def write_index(summary: dict) -> None:
    (OUT / "index.html").write_text(
        f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>URTI Evidently Reports</title>
  <style>
    body {{ font-family: Georgia, serif; max-width: 720px; margin: 2.5rem auto; padding: 0 1rem; color: #222; }}
    h1 {{ font-size: 1.7rem; }}
    li {{ margin: 0.6rem 0; line-height: 1.4; }}
    a {{ color: #b00000; }}
    .meta {{ color: #666; font-size: 0.95rem; }}
    .tip {{ background: #f7f3f0; padding: 0.9rem 1rem; border-left: 4px solid #b00000; }}
  </style>
</head>
<body>
  <h1>URTI Evidently reports</h1>
  <p class="meta">
    Generated {summary.get("generated_at_utc", "")}<br/>
    Reference (train) rows: {summary.get("reference_rows")} ·
    Current (test) rows: {summary.get("current_rows")} ·
    Features: {summary.get("n_features")}
  </p>
  <div class="tip">
    If Evidently’s <strong>DATA DISTRIBUTION</strong> tab looks blank, open
    <a href="distributions.html"><strong>distributions.html</strong></a> instead —
    same comparison, always visible.
  </div>
  <ul>
    <li><a href="distributions.html"><strong>Data distributions</strong></a> — histograms of train vs test (start here)</li>
    <li><a href="data_drift_report.html">Data drift report</a> — per-feature drift scores + quality</li>
    <li><a href="target_drift_report.html">Target drift report</a> — drift in <code>{TARGET}</code></li>
    <li><a href="latest_summary.json">latest_summary.json</a></li>
  </ul>
  <p class="tip">
    <strong>What the tabs mean:</strong> <em>DATA DRIFT</em> = did the statistical
    test flag a shift? <em>DATA DISTRIBUTION</em> = the actual histogram overlay
    (reference grey vs current red). A “no drift” result with similar histograms
    means train and test still look alike.
  </p>
</body>
</html>
""",
        encoding="utf-8",
    )


def build_reports(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    features = numeric_features(reference)
    # Keep IDs out of drift metrics; datetime columns confuse some widgets.
    mapping = ColumnMapping(
        target=TARGET if TARGET in reference.columns else None,
        prediction=None,
        numerical_features=features,
        datetime_features=None,
    )

    # Drop id/datetime cols from the frames passed to Evidently.
    keep = [c for c in reference.columns if c not in ID_COLS]
    ref_m = reference[keep]
    cur_m = current[keep]

    data_report = Report(metrics=[DataDriftPreset(), DataQualityPreset()])
    data_report.run(reference_data=ref_m, current_data=cur_m, column_mapping=mapping)
    data_path = OUT / "data_drift_report.html"
    data_report.save_html(str(data_path))
    patch_evidently_html(data_path)

    target_path = None
    if TARGET in reference.columns and TARGET in current.columns:
        target_report = Report(metrics=[TargetDriftPreset()])
        target_report.run(
            reference_data=ref_m,
            current_data=cur_m,
            column_mapping=mapping,
        )
        target_path = OUT / "target_drift_report.html"
        target_report.save_html(str(target_path))
        patch_evidently_html(target_path)

    dist_path = write_distributions_page(reference, current, features)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reference_rows": int(len(reference)),
        "current_rows": int(len(current)),
        "n_features": len(features),
        "reports": {
            "distributions": str(dist_path.relative_to(ROOT)),
            "data_drift": str(data_path.relative_to(ROOT)),
            "target_drift": str(target_path.relative_to(ROOT)) if target_path else None,
        },
    }
    (OUT / "latest_summary.json").write_text(json.dumps(summary, indent=2))
    write_index(summary)
    return summary


def main() -> None:
    split_dir = resolve_split_dir()
    reference = load_split(split_dir, "train")
    current_name = "test"
    if not (split_dir / f"{PREFIX}_test_features.csv").exists():
        current_name = "validation"
    current = load_split(split_dir, current_name)

    shared = [c for c in reference.columns if c in current.columns]
    reference = reference[shared]
    current = current[shared]

    summary = build_reports(reference, current)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
