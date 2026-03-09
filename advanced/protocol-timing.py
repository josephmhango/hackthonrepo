# Databricks notebook source
# MAGIC %md
# MAGIC # Protocol Timing & Trace Feature Engineering
# MAGIC
# MAGIC MultispeQ raw traces are stored as flat arrays without timing information.
# MAGIC This notebook uses the protocol definitions to reconstruct pulse timing,
# MAGIC then engineers new features from the time-resolved signals that are not
# MAGIC available in the standard computed columns.
# MAGIC
# MAGIC **New features computed:**
# MAGIC
# MAGIC | Feature | Description |
# MAGIC | --- | --- |
# MAGIC | `pirk_tau` | PIRK recovery time constant (ms) — exponential fit to post-illumination kinetics |
# MAGIC | `pirk_initial_slope` | Initial slope of PIRK recovery (first 10 ms) |
# MAGIC | `pam_fv_fm` | Variable fluorescence ratio from PAM-ABS trace |
# MAGIC | `pam_rise_time_ms` | Time from Fo to Fm peak (ms) |
# MAGIC | `pam_820_delta` | 820nm absorbance change during saturating pulse (P700 proxy) |
# MAGIC
# MAGIC **Works both locally and on Databricks.**

# COMMAND ----------

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

# src is at the repo root, one level up from advanced/
sys.path.insert(0, str(Path("..").resolve()))

from src.data import load_grebbedijk
from src.protocol import (
    deinterleave,
    generate_protocol_timing,
    get_protocol,
    segment_boundaries,
)

DATA = Path("..") / "data"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Protocol timing
# MAGIC
# MAGIC Load the protocol definition for UNZA_PIRK_DIRK_LightPotential_14 (ID 3517)
# MAGIC and compute pulse timing for each sub-protocol.

# COMMAND ----------

protocol = get_protocol(DATA, "3517")
timing = generate_protocol_timing(protocol, verbose=True)

# COMMAND ----------

df = load_grebbedijk(DATA)
print(f"{len(df):,} measurements")
df.head(3)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Parse raw traces locally
# MAGIC
# MAGIC The `sample_raw` column is a JSON string containing the full MultispeQ output.
# MAGIC We extract the `data_raw` arrays for PIRK and PAM-ABS sub-protocols.

# COMMAND ----------

def extract_traces(sample_raw: str) -> dict[str, list[np.ndarray]]:
    """Extract data_raw arrays from sample_raw JSON, keyed by label."""
    parsed = json.loads(sample_raw)
    traces: dict[str, list[np.ndarray]] = {}
    for step in parsed[0]["set"]:
        label = step.get("label", "")
        data_raw = step.get("data_raw")
        if data_raw and len(data_raw) > 0:
            traces.setdefault(label, []).append(np.array(data_raw, dtype=float))
    return traces


# Parse one measurement to verify
sample = extract_traces(df.iloc[0]["sample_raw"])
for label, arrs in sample.items():
    sizes = [len(a) for a in arrs]
    print(f"{label:15s}  {len(arrs)} repeat(s),  sizes={sizes}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## PIRK traces with timing
# MAGIC
# MAGIC PIRK (Post-Illumination Rise in fluorescence Kinetics) measures the re-reduction
# MAGIC of the plastoquinone pool after a light pulse. The recovery kinetics encode
# MAGIC information about cyclic electron flow and thylakoid conductance.

# COMMAND ----------

t_pirk = timing["PIRK"]["time_ms"]
bounds = segment_boundaries(timing["PIRK"])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))

# Single trace
trace = sample["PIRK"][0]
ax1.plot(t_pirk, trace, linewidth=0.6)
for b in bounds:
    ax1.axvline(b, color="grey", linewidth=0.5, linestyle="--", alpha=0.5)
ax1.set_xlabel("Time (ms)")
ax1.set_ylabel("Transmittance (530nm)")
ax1.set_title("PIRK — single measurement")
ax1.grid(True)

# Overlay 50 measurements
for i in range(min(50, len(df))):
    try:
        tr = extract_traces(df.iloc[i]["sample_raw"])["PIRK"][0]
        ax2.plot(t_pirk, tr, alpha=0.15, linewidth=0.4, color="steelblue")
    except Exception:
        continue
for b in bounds:
    ax2.axvline(b, color="grey", linewidth=0.5, linestyle="--", alpha=0.5)
ax2.set_xlabel("Time (ms)")
ax2.set_title("PIRK — overlay (50 measurements)")
ax2.grid(True)

plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## PAM-ABS traces with timing
# MAGIC
# MAGIC PAM-ABS uses two interleaved detectors:
# MAGIC - **Even indices** → chlorophyll fluorescence (Fo, Fm, Fv/Fm)
# MAGIC - **Odd indices** → 820nm transmittance (P700 redox state)
# MAGIC
# MAGIC The `pulse_distance` is between each sub-pulse, so same-detector pulses
# MAGIC are 2× the pulse_distance apart.

# COMMAND ----------

t_pam = timing["PAM-ABS"]["time_ms"]
pam_bounds = segment_boundaries(timing["PAM-ABS"])
raw_pam = sample["PAM-ABS"][0]
fluo, t820 = deinterleave(raw_pam, n_detectors=2)
t_fluo = t_pam[0::2]
t_t820 = t_pam[1::2]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
ax1.plot(t_fluo, fluo, linewidth=0.5, color="green")
ax1.set_ylabel("Fluorescence")
ax1.set_title(f"PAM-ABS — measurement {df.iloc[0]['measurement_id']}")
ax1.grid(True)

ax2.plot(t_t820, t820, linewidth=0.5, color="darkorange")
ax2.set_ylabel("Transmittance (820nm)")
ax2.set_xlabel("Time (ms)")
ax2.grid(True)

for b in pam_bounds:
    ax1.axvline(b, color="grey", linewidth=0.5, linestyle="--", alpha=0.5)
    ax2.axvline(b, color="grey", linewidth=0.5, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Feature engineering
# MAGIC
# MAGIC Extract kinetic features from the time-resolved traces that are **not** in
# MAGIC the standard computed columns.
# MAGIC
# MAGIC ### PIRK features
# MAGIC - `pirk_tau`: exponential recovery time constant (ms)
# MAGIC - `pirk_initial_slope`: slope of the first 10 ms after light-off
# MAGIC
# MAGIC ### PAM-ABS features
# MAGIC - `pam_fv_fm`: (Fm - Fo) / Fm from the fluorescence trace
# MAGIC - `pam_rise_time_ms`: time from Fo to Fm peak
# MAGIC - `pam_820_delta`: absorbance change at 820nm during the saturating pulse (P700)

# COMMAND ----------

def _exp_decay(t: np.ndarray, a: float, tau: float, c: float) -> np.ndarray:
    """Exponential decay: a * exp(-t/tau) + c."""
    return a * np.exp(-t / tau) + c


def pirk_features(
    trace: np.ndarray, time_ms: np.ndarray, v_arrays: list
) -> dict[str, float]:
    """Extract PIRK kinetic features."""
    # Segment boundaries from v_arrays[0]: [baseline, transition, recovery...]
    seg_pulses = [int(x) for x in v_arrays[0]]
    baseline_end = seg_pulses[0]
    recovery_start = baseline_end + seg_pulses[1]  # after the transition pulse

    # Normalize to baseline mean
    baseline = np.mean(trace[1 : min(10, baseline_end)])
    trace_norm = (trace - baseline) / baseline * 1000  # per-mille change

    # Initial slope: first 10 pulses after recovery start
    slope_end = min(recovery_start + 10, len(trace))
    t_slope = time_ms[recovery_start:slope_end] - time_ms[recovery_start]
    y_slope = trace_norm[recovery_start:slope_end]
    if len(t_slope) > 1:
        initial_slope = float(np.polyfit(t_slope, y_slope, 1)[0])
    else:
        initial_slope = np.nan

    # Exponential fit for tau
    t_rec = time_ms[recovery_start:] - time_ms[recovery_start]
    y_rec = trace_norm[recovery_start:]
    try:
        popt, _ = curve_fit(
            _exp_decay,
            t_rec,
            y_rec,
            p0=[y_rec[0], 50.0, y_rec[-1]],
            maxfev=2000,
        )
        tau = abs(float(popt[1]))
    except (RuntimeError, ValueError):
        tau = np.nan

    return {"pirk_tau": tau, "pirk_initial_slope": initial_slope}


def pam_features(
    trace: np.ndarray, time_ms: np.ndarray, v_arrays: list
) -> dict[str, float]:
    """Extract PAM-ABS kinetic features."""
    fluo, t820 = deinterleave(trace, 2)
    t_fluo = time_ms[0::2]

    # Segment pulses for PAM-ABS from v_arrays[1]
    seg_pulses = [int(x) for x in v_arrays[1]]
    fo_end = seg_pulses[0]  # first segment = measuring light (Fo)

    # Fo = minimum in the baseline segment
    fo = float(np.min(fluo[max(1, fo_end - int(fo_end * 0.1)) : fo_end]))

    # Fm = max of the first saturating pulse segment
    sat_end = fo_end + seg_pulses[1]
    fm = float(np.max(fluo[fo_end:sat_end]))

    fv_fm = (fm - fo) / fm if fm > 0 else np.nan

    # Rise time: time from Fo to Fm peak
    fm_idx = fo_end + int(np.argmax(fluo[fo_end:sat_end]))
    rise_time_ms = float(t_fluo[fm_idx] - t_fluo[max(0, fo_end - 1)])

    # 820nm delta: absorbance change during saturating pulse
    t820_baseline = float(np.mean(t820[max(1, fo_end - 5) : fo_end]))
    t820_sat = float(np.mean(t820[fo_end : fo_end + seg_pulses[1]]))
    delta_820 = (
        (t820_sat - t820_baseline) / t820_baseline * 1000
        if t820_baseline > 0
        else np.nan
    )

    return {
        "pam_fv_fm": round(fv_fm, 5),
        "pam_rise_time_ms": round(rise_time_ms, 2),
        "pam_820_delta": round(delta_820, 3),
    }


# Test on single measurement
v_arr = protocol["v_arrays"]
print("PIRK:", pirk_features(sample["PIRK"][0], timing["PIRK"]["time_ms"], v_arr))
print("PAM: ", pam_features(sample["PAM-ABS"][0], timing["PAM-ABS"]["time_ms"], v_arr))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Batch feature extraction

# COMMAND ----------

rows = []
t_pirk = timing["PIRK"]["time_ms"]
t_pam = timing["PAM-ABS"]["time_ms"]

for idx in range(len(df)):
    row = df.iloc[idx]
    try:
        traces = extract_traces(row["sample_raw"])
        feats = {"measurement_id": row["measurement_id"]}
        # Ambient repeat (index 0)
        if "PIRK" in traces and len(traces["PIRK"]) > 0:
            feats.update(pirk_features(traces["PIRK"][0], t_pirk, v_arr))
        if "PAM-ABS" in traces and len(traces["PAM-ABS"]) > 0:
            feats.update(pam_features(traces["PAM-ABS"][0], t_pam, v_arr))
        rows.append(feats)
    except Exception:
        continue

features = pd.DataFrame(rows)
print(f"Extracted features for {len(features):,} / {len(df):,} measurements")
features.describe().round(3)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Analysis: kinetic features by genotype

# COMMAND ----------

# Merge features with measurement data
df_feat = df.merge(features, on="measurement_id")

# Genotype means
geno_means = (
    df_feat.groupby("Genotype")[
        [
            "pirk_tau",
            "pirk_initial_slope",
            "pam_fv_fm",
            "pam_rise_time_ms",
            "pam_820_delta",
        ]
    ]
    .mean()
    .sort_values("pirk_tau")
)
print(f"{len(geno_means)} genotypes")
geno_means.round(3)

# COMMAND ----------

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()

feat_cols = [
    "pirk_tau",
    "pirk_initial_slope",
    "pam_fv_fm",
    "pam_rise_time_ms",
    "pam_820_delta",
]
feat_labels = [
    "PIRK \u03c4 (ms)",
    "PIRK initial slope",
    "PAM Fv/Fm",
    "PAM rise time (ms)",
    "820nm \u0394 (\u2030)",
]

for i, (col, label) in enumerate(zip(feat_cols, feat_labels)):
    ax = axes[i]
    vals = df_feat[col].dropna()
    ax.hist(vals, bins=40, edgecolor="white", linewidth=0.3)
    ax.set_xlabel(label)
    ax.set_ylabel("Count")
    ax.set_title(label)
    ax.grid(True, alpha=0.3)

axes[-1].set_visible(False)
plt.suptitle("Distribution of kinetic features (Grebbedijk)", fontsize=13)
plt.tight_layout()
plt.show()

# COMMAND ----------

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.5))

# PIRK tau vs Phi2
mask = df_feat["pirk_tau"].notna() & df_feat["phi2_ambient"].notna()
ax1.scatter(
    df_feat.loc[mask, "pirk_tau"],
    df_feat.loc[mask, "phi2_ambient"],
    alpha=0.15,
    s=8,
    edgecolors="none",
)
ax1.set_xlabel("PIRK \u03c4 (ms)")
ax1.set_ylabel("\u03a6II ambient")
ax1.set_title("PIRK recovery speed vs photosynthetic efficiency")
ax1.grid(True, alpha=0.3)

# PAM Fv/Fm vs computed phi2
mask = df_feat["pam_fv_fm"].notna() & df_feat["phi2_ambient"].notna()
ax2.scatter(
    df_feat.loc[mask, "pam_fv_fm"],
    df_feat.loc[mask, "phi2_ambient"],
    alpha=0.15,
    s=8,
    edgecolors="none",
    color="green",
)
ax2.set_xlabel("PAM Fv/Fm (trace-derived)")
ax2.set_ylabel("\u03a6II ambient (macro-computed)")
ax2.set_title("Trace-derived vs macro-computed Fv/Fm")
ax2.grid(True, alpha=0.3)

# 820nm delta vs PAR
mask = df_feat["pam_820_delta"].notna() & df_feat["PAR"].notna()
ax3.scatter(
    df_feat.loc[mask, "PAR"],
    df_feat.loc[mask, "pam_820_delta"],
    alpha=0.15,
    s=8,
    edgecolors="none",
    color="darkorange",
)
ax3.set_xlabel("PAR (\u00b5mol m\u207b\u00b2 s\u207b\u00b9)")
ax3.set_ylabel("820nm \u0394 (\u2030)")
ax3.set_title("P700 redox response vs light intensity")
ax3.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Genotype ranking by kinetic features
# MAGIC
# MAGIC Rank genotypes by their PIRK recovery speed and fluorescence characteristics.
# MAGIC Faster PIRK recovery (lower tau) may indicate more efficient cyclic electron flow.

# COMMAND ----------

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))

geno_sorted = geno_means.sort_values("pirk_tau")

ax1.barh(range(len(geno_sorted)), geno_sorted["pirk_tau"], color="steelblue")
ax1.set_yticks(range(len(geno_sorted)))
ax1.set_yticklabels(geno_sorted.index, fontsize=8)
ax1.set_xlabel("PIRK \u03c4 (ms)")
ax1.set_title("Genotypes ranked by PIRK recovery time constant")
ax1.grid(True, alpha=0.3, axis="x")
ax1.invert_yaxis()

geno_sorted2 = geno_means.sort_values("pam_fv_fm", ascending=False)
ax2.barh(range(len(geno_sorted2)), geno_sorted2["pam_fv_fm"], color="green")
ax2.set_yticks(range(len(geno_sorted2)))
ax2.set_yticklabels(geno_sorted2.index, fontsize=8)
ax2.set_xlabel("PAM Fv/Fm")
ax2.set_title("Genotypes ranked by Fv/Fm")
ax2.grid(True, alpha=0.3, axis="x")
ax2.invert_yaxis()

plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Light behavior: ambient vs high-light kinetics
# MAGIC
# MAGIC Compare PIRK recovery and PAM fluorescence between the two repeats
# MAGIC (ambient light and high light at 2500 \u00b5mol) to visualize how
# MAGIC the photosynthetic apparatus responds to a sudden increase in light.

# COMMAND ----------

# Pick a single measurement for detailed comparison
traces_example = extract_traces(df.iloc[0]["sample_raw"])

fig, axes = plt.subplots(2, 2, figsize=(14, 8))

# PIRK: ambient vs high light
for i, (condition, color) in enumerate(
    [("ambient", "steelblue"), ("high", "firebrick")]
):
    if i < len(traces_example.get("PIRK", [])):
        tr = traces_example["PIRK"][i]
        axes[0, i].plot(t_pirk, tr, linewidth=0.6, color=color)
        for b in segment_boundaries(timing["PIRK"]):
            axes[0, i].axvline(b, color="grey", lw=0.5, ls="--", alpha=0.5)
        axes[0, i].set_title(f"PIRK — {condition} light")
        axes[0, i].set_xlabel("Time (ms)")
        axes[0, i].set_ylabel("Transmittance (530nm)")
        axes[0, i].grid(True, alpha=0.3)

# PAM-ABS: ambient vs high light (fluorescence channel)
for i, (condition, color) in enumerate([("ambient", "green"), ("high", "darkred")]):
    if i < len(traces_example.get("PAM-ABS", [])):
        raw = traces_example["PAM-ABS"][i]
        fluo_ch = deinterleave(raw, 2)[0]
        t_fl = timing["PAM-ABS"]["time_ms"][0::2]
        axes[1, i].plot(t_fl, fluo_ch, linewidth=0.6, color=color)
        for b in segment_boundaries(timing["PAM-ABS"]):
            axes[1, i].axvline(b, color="grey", lw=0.5, ls="--", alpha=0.5)
        axes[1, i].set_title(f"PAM fluorescence — {condition} light")
        axes[1, i].set_xlabel("Time (ms)")
        axes[1, i].set_ylabel("Fluorescence")
        axes[1, i].grid(True, alpha=0.3)

plt.suptitle(
    f"Light response comparison — measurement {df.iloc[0]['measurement_id']}",
    fontsize=13,
)
plt.tight_layout()
plt.show()

# COMMAND ----------

# Extract features for both repeats and compute high-ambient delta
rows_hl = []
for idx in range(len(df)):
    row = df.iloc[idx]
    try:
        traces = extract_traces(row["sample_raw"])
        pirk_list = traces.get("PIRK", [])
        pam_list = traces.get("PAM-ABS", [])
        if len(pirk_list) < 2 or len(pam_list) < 2:
            continue
        f_amb = pirk_features(pirk_list[0], t_pirk, v_arr)
        f_high = pirk_features(pirk_list[1], t_pirk, v_arr)
        rows_hl.append(
            {
                "measurement_id": row["measurement_id"],
                "pirk_tau_ambient": f_amb["pirk_tau"],
                "pirk_tau_high": f_high["pirk_tau"],
                "pirk_tau_delta": f_high["pirk_tau"] - f_amb["pirk_tau"],
            }
        )
    except Exception:
        continue

hl_df = pd.DataFrame(rows_hl)
hl_df = df[["measurement_id", "Genotype", "PAR"]].merge(hl_df, on="measurement_id")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

mask = hl_df["pirk_tau_ambient"].notna() & hl_df["pirk_tau_high"].notna()
ax1.scatter(
    hl_df.loc[mask, "pirk_tau_ambient"],
    hl_df.loc[mask, "pirk_tau_high"],
    alpha=0.15,
    s=8,
    edgecolors="none",
)
lims = [
    0,
    max(
        hl_df.loc[mask, "pirk_tau_ambient"].quantile(0.99),
        hl_df.loc[mask, "pirk_tau_high"].quantile(0.99),
    ),
]
ax1.plot(lims, lims, "--", color="grey", linewidth=0.8)
ax1.set_xlabel("PIRK \u03c4 ambient (ms)")
ax1.set_ylabel("PIRK \u03c4 high light (ms)")
ax1.set_title("PIRK recovery: ambient vs high light")
ax1.grid(True, alpha=0.3)

geno_delta = hl_df.groupby("Genotype")["pirk_tau_delta"].mean().sort_values()
ax2.barh(range(len(geno_delta)), geno_delta.values, color="teal")
ax2.set_yticks(range(len(geno_delta)))
ax2.set_yticklabels(geno_delta.index, fontsize=8)
ax2.axvline(0, color="grey", linewidth=0.8)
ax2.set_xlabel("\u0394\u03c4 (high - ambient) (ms)")
ax2.set_title("Genotype light adaptation (\u0394\u03c4)")
ax2.grid(True, alpha=0.3, axis="x")
ax2.invert_yaxis()

plt.tight_layout()
plt.show()