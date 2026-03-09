# Databricks notebook source
# MAGIC %md
# MAGIC # Aardaker Nergena — `aardaker_nergena_29273`
# MAGIC
# MAGIC |                        |                                                  |
# MAGIC | ---------------------- | ------------------------------------------------ |
# MAGIC | **Crop**               | Aardaker (_Lathyrus tuberosus_ / tuberous pea)   |
# MAGIC | **Location**           | Nergena greenhouse, Wageningen, Netherlands      |
# MAGIC | **Year**               | 2024–2025                                        |
# MAGIC | **Measurements**       | 3,221                                            |
# MAGIC | **Genotypes**          | 392 genotypes across 3 heterotic pools (A, B, I) |
# MAGIC | **Owner**              | Padraic Flood                                    |
# MAGIC | **Protocol**           | Photosynthesis RIDES 2.0                         |
# MAGIC | **PhotosynQ projects** | 29273                                            |
# MAGIC
# MAGIC **Experiment:** Phenotyping of _Lathyrus tuberosus_ (aardaker) genotypes under greenhouse conditions at Nergena. Genotypes span three heterotic pools (A: 643 measurements, B: 281, I: 32; 2,265 unassigned). Genotype entered directly into PhotosynQ user answers during measurement.
# MAGIC
# MAGIC **Protocol features (RIDES 2.0):** The RIDES (Rapid Identification of Differential Efficiency of photosynthesis from Spectra) protocol captures a comprehensive set of photosynthesis parameters including ECS (electrochromic shift) for thylakoid proton motive force, PSI redox state via P700 absorbance changes, and PSII fluorescence. It measures under ambient light conditions, preserving the in-vivo state of the photosynthetic apparatus.
# MAGIC
# MAGIC **Computed columns (30):**
# MAGIC
# MAGIC | Category       | Columns                                                                                                            |
# MAGIC | -------------- | ------------------------------------------------------------------------------------------------------------------ |
# MAGIC | Photosystem II | `Phi2`, `PhiNPQ`, `PhiNO`, `NPQt`, `LEF`, `qL`, `FmPrime`, `FoPrime`, `Fs`, `FvP_over_FmP`                         |
# MAGIC | Chlorophyll    | `SPAD`                                                                                                             |
# MAGIC | Light          | `Light_Intensity_PAR`                                                                                              |
# MAGIC | Environment    | `Leaf_Temperature`, `Ambient_Temperature`, `Leaf_Temperature_Differential`, `Ambient_Humidity`, `Ambient_Pressure` |
# MAGIC | ECS            | `ECSt_mAU`, `ECS_tau`, `gHplus`, `vHplus`                                                                          |
# MAGIC | Photosystem I  | `PS1_Active_Centers`, `PS1_Open_Centers`, `PS1_Over_Reduced_Centers`, `PS1_Oxidized_Centers`                       |
# MAGIC | P700           | `P700_DIRK_ampl`, `kP700`, `tP700`, `v_initial_P700`                                                               |
# MAGIC | Morphology     | `leaf_angle`, `leaf_thickness`                                                                                     |
# MAGIC
# MAGIC **Additional column:** `sample_raw` (VARIANT).
# MAGIC

# COMMAND ----------

# MAGIC %pip install wadler-lindig -q

# COMMAND ----------

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.data import load_aardaker

df = load_aardaker(Path("data"))

# COMMAND ----------

df.head()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Exploratory Data Analysis
# MAGIC

# COMMAND ----------

fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
df["heterotic_pool"].value_counts().plot(kind="bar", ax=ax)
ax.set(
    title="Measurement counts by heterotic pool",
    xlabel="Heterotic pool",
    ylabel="Count",
)

# COMMAND ----------

kde_cols = [
    "Phi2",
    "LEF",
    "NPQt",
    "SPAD",
    "Light_Intensity_PAR",
    "ECSt_mAU",
    "gHplus",
    "PS1_Active_Centers",
    "P700_DIRK_ampl",
]

fig, axs = plt.subplots(3, 3, figsize=(12, 12), layout="constrained")
for ax, col in zip(axs.flatten(), kde_cols):
    df[col].dropna().plot(kind="kde", ax=ax)
    ax.set(title=col, xlabel=col)

# COMMAND ----------

df_pools = df[df["heterotic_pool"].isin(["A", "B", "I"])]

fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
sns.boxplot(data=df_pools, x="heterotic_pool", y="Phi2", ax=ax)
ax.set(title="Phi2 by heterotic pool", xlabel="Heterotic pool", ylabel="Phi2")

# COMMAND ----------

fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
for pool, grp in df_pools.groupby("heterotic_pool"):
    ax.scatter(grp["gHplus"], grp["vHplus"], label=pool, alpha=0.5)
ax.set(title="gH+ vs vH+ by heterotic pool", xlabel="gHplus", ylabel="vHplus")
ax.legend(title="Heterotic pool")

# COMMAND ----------

df.describe()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Correlation Heatmap
# MAGIC

# COMMAND ----------

corr_cols = [
    "Phi2",
    "PhiNPQ",
    "PhiNO",
    "NPQt",
    "LEF",
    "qL",
    "SPAD",
    "ECSt_mAU",
    "gHplus",
    "vHplus",
    "PS1_Active_Centers",
    "PS1_Open_Centers",
    "P700_DIRK_ampl",
]

corr = df[corr_cols].corr()

fig, ax = plt.subplots(figsize=(12, 10), layout="constrained")
sns.heatmap(
    corr,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    vmin=-1,
    vmax=1,
    ax=ax,
)
ax.set(title="Correlation heatmap — key phenotypes")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Energy Partitioning
# MAGIC
# MAGIC Phi2 + PhiNPQ + PhiNO should sum to ~1 (energy balance). The three fractions are shown by heterotic pool (A, B, I only).
# MAGIC

# COMMAND ----------

energy_cols = ["Phi2", "PhiNPQ", "PhiNO"]
df_energy = df.loc[
    df["heterotic_pool"].isin(["A", "B", "I"]), energy_cols + ["heterotic_pool"]
].dropna()

fig, axs = plt.subplots(1, 3, figsize=(12, 5), layout="constrained", sharey=True)
for ax, col in zip(axs, energy_cols):
    sns.violinplot(
        data=df_energy, x="heterotic_pool", y=col, ax=ax, order=["A", "B", "I"]
    )
    ax.set(title=col, xlabel="Heterotic pool", ylabel=col if ax == axs[0] else "")

fig.suptitle("Energy partitioning (Phi2 + PhiNPQ + PhiNO ≈ 1) by heterotic pool")

# Also show a stacked bar chart of the means
means = df_energy.groupby("heterotic_pool")[energy_cols].mean().loc[["A", "B", "I"]]

fig2, ax2 = plt.subplots(figsize=(6, 5), layout="constrained")
means.plot(kind="bar", stacked=True, ax=ax2, color=["#2ca02c", "#ff7f0e", "#1f77b4"])
ax2.set(
    title="Mean energy partitioning by heterotic pool",
    xlabel="Heterotic pool",
    ylabel="Fraction",
)
ax2.legend(title="Component")
ax2.axhline(1.0, color="black", linestyle="--", linewidth=0.8, label="Sum = 1")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Heritability
# MAGIC
# MAGIC Broad-sense heritability (H²) for key photosynthetic parameters, filtered to genotypes with more than 3 measurements.
# MAGIC

# COMMAND ----------

from src import drop_na_multiple, heritability

pheno_cols = ["Phi2", "LEF", "NPQt", "SPAD", "ECSt_mAU", "gHplus", "PS1_Active_Centers"]
data = df[pheno_cols]
gtype = df["genotype"]

# Drop rows with any NaN across phenotype data and genotype
data, gtype = drop_na_multiple(data, gtype)

# Keep only genotypes with more than 3 entries
counts = gtype.value_counts()
keep = counts[counts > 3].index
mask = gtype.isin(keep)
data = data[mask]
gtype = gtype[mask]

h2 = heritability(data=data, gtype=gtype)
h2.plot()
h2.as_frame()

# COMMAND ----------

# Top 10 genotypes ranked by mean Phi2
top10 = (
    df.groupby("genotype")["Phi2"].mean().dropna().sort_values(ascending=False).head(10)
)

fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
top10.plot(kind="bar", ax=ax, color="teal")
ax.set(
    title="Top 10 genotypes by mean Phi2",
    xlabel="Genotype",
    ylabel="Mean Phi2",
)