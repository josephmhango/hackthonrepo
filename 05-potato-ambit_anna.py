# Databricks notebook source
# MAGIC %md
# MAGIC <figure>
# MAGIC     <picture>
# MAGIC         <source srcset="assets/jii-logo.png" style="max-height: 10rem;">
# MAGIC         <img src="https://raw.githubusercontent.com/Computational-Biology-Aachen/2026-photosynthesis-hackathon-template/refs/heads/main/assets/jii-logo.png" style="max-height: 10rem;">
# MAGIC     </picture>
# MAGIC </figure>
# MAGIC
# MAGIC # Potato Ambit
# MAGIC
# MAGIC |                  |                                                                        |
# MAGIC | ---------------- | ---------------------------------------------------------------------- |
# MAGIC | **Crop**         | Potato                                                                 |
# MAGIC | **Location**     | Field trial (Netherlands)                                              |
# MAGIC | **Year**         | 2024                                                                   |
# MAGIC | **Measurements** | ~512 million rows (12 Hz continuous)                                   |
# MAGIC | **Genotypes**    | ~10 genotypes, 4 replicates                                            |
# MAGIC | **Owner**        | Tom Theeuwen                                                           |
# MAGIC | **Sensor**       | Ambyte/Ambit field-deployed chlorophyll fluorescence sensor            |
# MAGIC | **Tables**       | Bronze (`potato_ambyte_ambit`) + Silver (`potato_ambyte_ambit_silver`) |
# MAGIC
# MAGIC **Experiment:** Continuous field monitoring of potato photosynthesis using 27 Ambyte sensor units (108 Ambit sub-devices), each logging chlorophyll fluorescence and environmental data at ~12 Hz. This is **not** MultispeQ/PhotosynQ data — it comes from dedicated field-deployed sensors that capture time-resolved fluorescence kinetics throughout the day.
# MAGIC
# MAGIC **Measurement types:** `MPF2` (modulated pulse fluorescence), `SS` (steady state), `SPACER`, `FI` (fluorescence induction), `qE1` (energy-dependent quenching), `Rec1` (recovery).
# MAGIC
# MAGIC **Bronze columns:**
# MAGIC
# MAGIC | Category     | Columns                                                |
# MAGIC | ------------ | ------------------------------------------------------ |
# MAGIC | Identity     | `ambyte_num`, `ambit_num`, `genotype`, `block`, `plot` |
# MAGIC | Time         | `timestamp`, `measurement_type`                        |
# MAGIC | Fluorescence | `actinic`, `sig_f`, `ref_f`, `sig_7`, `ref_7`          |
# MAGIC | Light        | `sun`, `leaf`, `par`                                   |
# MAGIC | Temperature  | `temp`, `board_temp`                                   |
# MAGIC | Other        | `raw_value`, `count`, `pts`, `res`, `full`, `spec`     |
# MAGIC
# MAGIC **Silver layer** adds: snake_case column names, UTC timestamps, DLT quality expectations (drops rows with NULL timestamp or ambyte).
# MAGIC

# COMMAND ----------

# MAGIC %pip install wadler-lindig -q

# COMMAND ----------

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.data import load_potato_ambit


def split_df_by_sensor(df: pd.DataFrame) -> Iterable[pd.DataFrame]:
    gb = df.groupby(df["Type"])
    return (
        drop_all_na_columns(gb.get_group(i).drop(columns=["Type"]))
        for i in ["FI", "Leaf", "MPF2", "Par", "Rec1", "SPACER", "SS", "Wasp", "qE1"]
    )


def drop_all_na_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df.loc[:, ~df.isna().all(axis=0)]


bronze, silver = load_potato_ambit()

# Using the silver (cleaned) table by default
df = silver

# The df is a collection of multiple different sensors, so a lot of data is NaN.
# if you want to analyse each sensor individually without all the noise, you can use
# these dataframes
(
    fi,
    leaf,
    mpf2,
    par,
    rec1,
    spacer,
    ss,
    wasp,
    qe1,
) = split_df_by_sensor(df)

# COMMAND ----------

# MAGIC %md
# MAGIC ## EDA
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC [matplotlib](https://matplotlib.org/stable/) is excessively slow for plotting large amounts of data, so we suggest using [plotly](https://plotly.com/python/) instead.
# MAGIC

# COMMAND ----------

# Filter out null values for raw fluorescence signals
df_plot = df[df["SigF"].notna() & df["Time"].notna()].copy()

print(f"Plotting {len(df_plot):,} data points with valid SigF and Time values")

# Create interactive Plotly figure
fig = (
    go.Figure(
        layout=go.Layout(
            width=800,
            height=500,
            title="Raw Fluorescence Signal (SigF) vs Time<br /><sub>2+ days of continuous measurements</sub>",
            xaxis_title="Time",
            yaxis_title="SigF - Fluorescence Signal (AU)",
            hovermode="x unified",
            showlegend=True,
        )
    )
    .add_trace(
        go.Scatter(
            x=df_plot["Time"],
            y=df_plot["SigF"],
            mode="lines",
            name="SigF (Signal)",
            line={"color": "blue", "width": 1},
            hovertemplate="Time: %{x}<br>SigF: %{y:.1f} AU<extra></extra>",
        )
    )
    .update_xaxes(tickformat="%Y-%m-%d %H:%M", tickangle=-45)
)

fig.show()

# COMMAND ----------

# MAGIC %md
# MAGIC We can further split the raw fluorescence signal by sensor
# MAGIC

# COMMAND ----------

fig = go.Figure(
    layout=go.Layout(
        width=800,
        height=500,
        title="Raw Fluorescence Signal by sensor",
        xaxis_title="Time",
        yaxis_title="SigF - Fluorescence Signal (AU)",
        hovermode="x unified",
        showlegend=True,
    )
).update_xaxes(tickformat="%Y-%m-%d %H:%M", tickangle=-45)

for sensor, name in (
    (fi, "fi"),
    (mpf2, "mpf2"),
    (rec1, "rec1"),
    (spacer, "spacer"),
    (ss, "ss"),
    (wasp, "wasp"),
    (qe1, "qe1"),
):
    fig.add_trace(
        go.Scatter(
            x=sensor["Time"],
            y=sensor["SigF"],
            mode="lines",
            name=name,
        )
    )

fig.show()

# COMMAND ----------



# COMMAND ----------



# COMMAND ----------

