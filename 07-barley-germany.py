# Databricks notebook source
# MAGIC %md
# MAGIC # Barley HvDRR
# MAGIC
# MAGIC |                        |                                                      |
# MAGIC | ---------------------- | ---------------------------------------------------- |
# MAGIC | **Crop**               | Barley                                               |
# MAGIC | **Location**           | MPI Cologne (Y21) & HHU Dusseldorf (Y22), Germany    |
# MAGIC | **Year**               | 2021–2022                                            |
# MAGIC | **Measurements**       | 10,762                                               |
# MAGIC | **Genotypes**          | 641 F3 genotypes, 9 populations (77% coverage)       |
# MAGIC | **Owner**              | Benjamin Stich (Julius Kuhn Institute)               |
# MAGIC | **Protocols**          | Photosynthesis RIDES (Y21) + PSII measurements (Y22) |
# MAGIC | **PhotosynQ projects** | 12116, 12922, 16934                                  |
# MAGIC
# MAGIC **Experiment:** QTL analysis of photosynthesis traits in HvDRR (Hordeum vulgare Diverse Resources for Resistance) F3 populations. Nine bi-parental crosses (HvDRR02, HvDRR25, HvDRR27, HvDRR31, HvDRR32, HvDRR34, HvDRR35, HvDRR40) plus inbred parental lines. Two years measured with different protocols:
# MAGIC
# MAGIC - **2021 (MPI Cologne):** Photosynthesis RIDES protocol — actinic light = ambient PAR. Includes ECS, PSI, P700 parameters.
# MAGIC - **2022 (HHU Dusseldorf):** PSII measurements protocol — actinic light = 1500 umol/m2/s. PSII fluorescence only. ECS/PSI/P700 columns are NULL.
# MAGIC
# MAGIC | Project | Year | Location       | Protocol | Measurements |
# MAGIC | ------- | ---- | -------------- | -------- | ------------ |
# MAGIC | 12116   | 2021 | MPI Cologne    | RIDES    | 2,495        |
# MAGIC | 12922   | 2021 | MPI Cologne    | RIDES    | 2,392        |
# MAGIC | 16934   | 2022 | HHU Dusseldorf | PSII     | 5,872        |
# MAGIC
# MAGIC **Excluded measurements (2,490 NULL genotype):** 13 additional barley inbred lines not part of the HvDRR study, plus measurements with SPAD < 10 (quality filter by Yanrong Gao).
# MAGIC
# MAGIC **Population sizes:**
# MAGIC
# MAGIC | Population | Measurements |
# MAGIC | ---------- | ------------ |
# MAGIC | HvDRR31    | 2,117        |
# MAGIC | HvDRR27    | 1,361        |
# MAGIC | HvDRR25    | 1,130        |
# MAGIC | HvDRR02    | 1,071        |
# MAGIC | HvDRR35    | 645          |
# MAGIC | HvDRR34    | 589          |
# MAGIC | Inbred     | 536          |
# MAGIC | HvDRR40    | 536          |
# MAGIC | HvDRR32    | 287          |
# MAGIC
# MAGIC **Development stages:** ASP (anthesis + seed production), REP (reproductive), SEP (seed ripening/senescence).
# MAGIC
# MAGIC **Computed columns (29):** Union of RIDES + PSII protocols. Same as RIDES 2.0 (see Dataset 4) but without `leaf_thickness`. ECS, PSI, P700, and Leaf Angle columns are NULL for project 16934.
# MAGIC
# MAGIC **Additional column:** `sample_raw` (VARIANT).
# MAGIC
# MAGIC **Co-authorship condition:** Any manuscript using this data must include Yanrong Gao, Po-Ya Wu, Shizue Matsubara, and Benjamin Stich as co-authors.
# MAGIC

# COMMAND ----------

# MAGIC %pip install wadler-lindig -q

# COMMAND ----------

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.data import load_barley_hvdrr

df = load_barley_hvdrr(Path("data"))
print(f"Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")

# COMMAND ----------

df.head()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Exploratory Data Analysis
# MAGIC

# COMMAND ----------

# Counts by Population
fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
df["Population"].value_counts().sort_values(ascending=False).plot(kind="bar", ax=ax)
ax.set(title="Measurements by Population", xlabel="Population", ylabel="Count")
plt.show()

# COMMAND ----------

# Counts by Year / protocol_name
fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")

df["Year"].value_counts().sort_index().plot(kind="bar", ax=axes[0])
axes[0].set(title="Measurements by Year", xlabel="Year", ylabel="Count")

df["protocol_name"].value_counts().plot(kind="bar", ax=axes[1])
axes[1].set(title="Measurements by Protocol", xlabel="Protocol", ylabel="Count")

plt.show()

# COMMAND ----------

# Counts by development_stage
fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
df["development_stage"].value_counts().plot(kind="bar", ax=ax)
ax.set(
    title="Measurements by Development Stage",
    xlabel="Development Stage",
    ylabel="Count",
)
plt.show()

# COMMAND ----------

# 3x3 KDE grid of key traits
traits = [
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

for ax, col in zip(axs.flatten(), traits):
    data = df[col].dropna()
    if len(data) > 1:
        data.plot(kind="kde", ax=ax)
    ax.set(title=col, xlabel=col)

plt.show()

# COMMAND ----------

# Boxplot of Phi2 by Population (top 5 largest populations)
top5 = df["Population"].value_counts().head(5).index.tolist()
df_top5 = df[df["Population"].isin(top5)]

fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
sns.boxplot(data=df_top5, x="Population", y="Phi2", order=top5, ax=ax)
ax.set(title="Phi2 by Population (top 5)")
plt.show()

# COMMAND ----------

# Boxplot of Phi2 by Year
fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
sns.boxplot(data=df, x="Year", y="Phi2", ax=ax)
ax.set(title="Phi2 by Year")
plt.show()

# COMMAND ----------

df.describe()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Correlation Heatmap (2021 RIDES data)
# MAGIC

# COMMAND ----------

df_2021 = df[df["Year"] == 2021]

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
    "P700_DIRK_ampl",
]

corr = df_2021[corr_cols].corr()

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
ax.set_title("Phenotype correlations (2021 RIDES data only)")
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Population Comparison
# MAGIC

# COMMAND ----------

top5 = df["Population"].value_counts().head(5).index.tolist()
df_top5 = df[df["Population"].isin(top5)]

fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")

sns.boxplot(data=df_top5, x="Population", y="Phi2", order=top5, ax=axes[0])
axes[0].set(title="Phi2 by Population (top 5)", xlabel="Population", ylabel="Phi2")

sns.boxplot(data=df, x="development_stage", y="Phi2", ax=axes[1])
axes[1].set(
    title="Phi2 by Development Stage", xlabel="Development Stage", ylabel="Phi2"
)

plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Heritability
# MAGIC

# COMMAND ----------

from src import drop_na_multiple, heritability, heritability_with_covariates

df_g = df.dropna(subset=["genotype"])

phenotype_cols = ["Phi2", "LEF", "NPQt", "SPAD", "PhiNPQ", "PhiNO"]
data = df_g[phenotype_cols]
gtype = df_g["genotype"]

data, gtype = drop_na_multiple(data, gtype)

# Filter genotypes with more than 3 entries
counts = gtype.value_counts()
keep = counts[counts > 3].index
mask = gtype.isin(keep)
data = data[mask]
gtype = gtype[mask]

h2 = heritability(data=data, gtype=gtype)
h2.plot()
plt.show()
h2.as_frame()

# COMMAND ----------

env_factors = df_g.loc[data.index, ["Year", "Location"]].apply(
    lambda c: c.factorize()[0]
)

h2_cov = heritability_with_covariates(data=data, env_factors=env_factors, gtype=gtype)
h2_cov.plot()
plt.show()
h2_cov.as_frame()