# Databricks notebook source
# MAGIC %md
# MAGIC <figure>
# MAGIC     <picture>
# MAGIC         <source srcset="assets/iita-logo.png" style="max-height: 10rem;">
# MAGIC         <img src="https://raw.githubusercontent.com/Computational-Biology-Aachen/2026-photosynthesis-hackathon-template/refs/heads/main/assets/iita-logo.png" style="max-height: 10rem;">
# MAGIC     </picture>
# MAGIC </figure>
# MAGIC
# MAGIC # Cowpea data
# MAGIC
# MAGIC This notebook contains example analysis for the cowpea data kindly supplied by the IITA
# MAGIC
# MAGIC |                  |                                |
# MAGIC | ---------------- | ------------------------------ |
# MAGIC | **Crop**         | Cowpea (_Vigna unguiculata_)   |
# MAGIC | **Locations**    | Ibadan, Ikenne, Kano (Nigeria) |
# MAGIC | **Years**        | 2020–2022                      |
# MAGIC | **Measurements** | 3,360                          |
# MAGIC | **Genotypes**    | 112 (98 with SNP markers)      |
# MAGIC | **SNP markers**  | 9,210 DArT-Seq                 |
# MAGIC | **Owner**        | Olakunle Sansa (IITA)          |
# MAGIC | **Design**       | 8x14 Alpha Lattice, 3 reps     |
# MAGIC
# MAGIC **Experiment:** Multi-environment drought stress trial on cowpea at three IITA locations in Nigeria. Each genotype was measured before and during drought stress across multiple years, giving 10 environments (location x year x stress condition). Data was collected with MultispeQ devices and pre-processed by IITA — this dataset contains computed phenotype values, not raw measurement traces.
# MAGIC
# MAGIC **Environments (336 measurements each):**
# MAGIC
# MAGIC | ENV | Location | Year | Condition     |
# MAGIC | --- | -------- | ---- | ------------- |
# MAGIC | 1   | Ibadan   | 2020 | Before Stress |
# MAGIC | 2   | Ibadan   | 2021 | Before Stress |
# MAGIC | 3   | Ikenne   | 2020 | Before Stress |
# MAGIC | 4   | Ikenne   | 2021 | Before Stress |
# MAGIC | 5   | Kano     | 2021 | Before Stress |
# MAGIC | 6   | Kano     | 2022 | Before Stress |
# MAGIC | 7   | Ibadan   | 2020 | During Stress |
# MAGIC | 8   | Ibadan   | 2021 | During Stress |
# MAGIC | 9   | Ikenne   | 2021 | During Stress |
# MAGIC | 10  | Kano     | 2021 | During Stress |
# MAGIC
# MAGIC **Phenotype columns (measurements table):**
# MAGIC
# MAGIC | Column                         | Description                                                 |
# MAGIC | ------------------------------ | ----------------------------------------------------------- |
# MAGIC | `relative_chlorophyll_content` | SPAD-equivalent relative chlorophyll content                |
# MAGIC | `leaf_angle`                   | Leaf angle (degrees)                                        |
# MAGIC | `leaf_temp_differential`       | Leaf-air temperature differential                           |
# MAGIC | `lef`                          | Linear Electron Flow                                        |
# MAGIC | `npqt`                         | Non-Photochemical Quenching                                 |
# MAGIC | `phi2`                         | Quantum yield of Photosystem II (PhiII)                     |
# MAGIC | `phi_no`                       | Ratio of incoming light lost via non-regulated pathways     |
# MAGIC | `phi_npq`                      | Ratio of incoming light towards non-photochemical quenching |
# MAGIC
# MAGIC **SNP table (`cowpea_iita_snp`):** 9,210 DArT-Seq markers across 11 chromosomes (VU01–VU11) for 98 genotypes. Genotype calls are biallelic (e.g., AA, AC, CC, NN).
# MAGIC
# MAGIC **Note:** Unlike the other datasets, the cowpea data has no `sample_raw` VARIANT column — the raw MultispeQ traces are not available.
# MAGIC

# COMMAND ----------

# MAGIC %pip install wadler-lindig -q

# COMMAND ----------

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import ticker

from src import (
    drop_na_multiple,
    heritability,
    heritability_with_covariates,
    plot,
)
from src.data import load_cowpea_iita

ms, snp = load_cowpea_iita(Path("data"))

# COMMAND ----------

ms.head()

# COMMAND ----------

snp.head()

# COMMAND ----------

# MAGIC %md
# MAGIC ## EDA
# MAGIC

# COMMAND ----------

# Basic checks for completeness

fig, axs = plot.fig_axs(nrows=1, ncols=3, figsize=(12, 3), sharex=False)
fig.suptitle("Counts by hyper-parameter")

for ax, (par, title) in zip(
    axs,
    [
        ("genotype", "Genotype"),
        ("env_id", "Environment (location x year x  stress condition)"),
        ("block", "Block within replications"),
    ],
    strict=False,
):
    (
        ms[par]
        .value_counts()
        .sort_index()
        .plot(kind="bar", title=title, ylabel="Count", ax=ax)
    )
    ax.xaxis.set_major_locator(ticker.MaxNLocator(10))
plt.show()

# COMMAND ----------

# Overall distributions

fig, axs = plot.fig_axs(nrows=1, ncols=7, figsize=(12, 4), sharex=False)
fig.suptitle("Overall parameter distributions")

for ax, (par, title) in zip(
    axs,
    [
        ("relative_chlorophyll_content", "Relative chlorophyll content"),
        ("leaf_temp_differential", "Leaf temperature differential"),
        ("lef", "Linear electron flow"),
        ("npqt", "Non-photochemical quenching"),
        ("phi2", "Quantum yield of photosystem II"),
        ("phi_no", "Ratio of incoming light lost"),
        ("phi_npq", "Ratio of incoming light towards NPQ"),
    ],
    strict=False,
):
    sns.violinplot(ms.loc[:, [par]], ax=ax)
    ax.set_ylabel(title)
plt.show()

# COMMAND ----------

fig, axs = plot.fig_axs(nrows=2, ncols=2, figsize=(8, 6))
fig.suptitle("Parameters by environment")

for ax, (par, title) in zip(
    axs,
    [
        ("relative_chlorophyll_content", "Relative chlorophyll content"),
        ("leaf_temp_differential", "Leaf temperature differential"),
        ("lef", "Linear electron flow"),
        ("npqt", "Non-photochemical quenching"),
        ("phi2", "Quantum yield of photosystem II"),
        ("phi_no", "Ratio of incoming light lost"),
        ("phi_npq", "Ratio of incoming light towards NPQ"),
    ],
    strict=False,
):
    sns.violinplot(
        data=ms,
        x="env_id",
        y=par,
        ax=ax,
    )
    ax.set_title(title)
plt.show()

# COMMAND ----------

fig, axs = plot.fig_axs(nrows=2, ncols=2, figsize=(8, 6))
fig.suptitle("Parameters by genotype")

data = ms.copy()
data["genotype"] = ms["genotype"].str.slice(1).astype(int)

for ax, (par, title) in zip(
    axs,
    [
        ("relative_chlorophyll_content", "Relative chlorophyll content"),
        ("leaf_temp_differential", "Leaf temperature differential"),
        ("lef", "Linear electron flow"),
        ("npqt", "Non-photochemical quenching"),
        ("phi2", "Quantum yield of photosystem II"),
        ("phi_no", "Ratio of incoming light lost"),
        ("phi_npq", "Ratio of incoming light towards NPQ"),
    ],
    strict=False,
):
    sns.violinplot(
        data=data,
        x="genotype",
        y=par,
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xticks(np.arange(0, 112, 10))
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Heritability
# MAGIC

# COMMAND ----------

# Clean up data before analysis
data, env_factors, gtype = drop_na_multiple(
    ms.loc[:, ["lef", "npqt", "phi2", "phi_no", "phi_npq"]],
    ms.loc[:, ["env_id"]],
    ms.loc[:, "genotype"],
)

# Filter out genotypes with fewer than 3 entries
more_than_3 = gtype.groupby(gtype).transform("size") > 3
data = data[more_than_3]
env_factors = env_factors[more_than_3]

# COMMAND ----------

h2 = heritability(
    data=data,
    gtype=gtype,
)

_ = h2.plot()

# COMMAND ----------

h2.as_frame()

# COMMAND ----------

h2_cov = heritability_with_covariates(
    data=data,
    env_factors=env_factors,
    gtype=gtype,
)

_ = h2_cov.plot()

# COMMAND ----------

h2_cov.as_frame()

# COMMAND ----------

