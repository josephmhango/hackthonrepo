# Databricks notebook source
# MAGIC %md
# MAGIC # Common Bean GART — `bean_gart_35462_35509`
# MAGIC
# MAGIC |                        |                                          |
# MAGIC | ---------------------- | ---------------------------------------- |
# MAGIC | **Crop**               | Common bean (_Phaseolus vulgaris_)       |
# MAGIC | **Location**           | GART Chisamba, Zambia                    |
# MAGIC | **Year**               | 2025                                     |
# MAGIC | **Measurements**       | 9,716                                    |
# MAGIC | **Genotypes**          | 484 genotypes                            |
# MAGIC | **Owner**              | Kelvin Kamfwa                            |
# MAGIC | **Protocol**           | UNZA_PIRK_DIRK_LightPotential_14         |
# MAGIC | **PhotosynQ projects** | 35462, 35463, 35479, 35497, 35498, 35509 |
# MAGIC
# MAGIC **Experiment:** Drought stress trial on three RIL (Recombinant Inbred Line) populations at Golden Valley Agricultural Research Trust (GART) in Zambia. Three bi-parental crosses — Lusaka × Krimson (LK), Lusaka × Inferno (LI), Mwezi Moja × Inferno (MI) — each measured under control and drought-stressed conditions.
# MAGIC
# MAGIC | Project | Cross | Treatment | Measurements |
# MAGIC | ------- | ----- | --------- | ------------ |
# MAGIC | 35462   | LK    | Control   | 1,014        |
# MAGIC | 35479   | LK    | Stressed  | 1,836        |
# MAGIC | 35463   | LI    | Control   | 1,327        |
# MAGIC | 35497   | LI    | Stressed  | 2,433        |
# MAGIC | 35498   | MI    | Control   | 1,163        |
# MAGIC | 35509   | MI    | Stressed  | 1,943        |
# MAGIC
# MAGIC **Computed columns (25):** Same UNZA_PIRK_DIRK protocol as Potato Grebbedijk — see Dataset 1.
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

from src.data import load_bean_gart

df = load_bean_gart(Path("data"))
print(f"Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")

# COMMAND ----------

df.head()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Exploratory Data Analysis
# MAGIC

# COMMAND ----------

fig, axs = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")

# Counts by treatment
df["treatment"].value_counts().plot(kind="bar", ax=axs[0])
axs[0].set(title="Counts by treatment", xlabel="Treatment", ylabel="Count")

# Counts by project_name
df["project_name"].value_counts().plot(kind="bar", ax=axs[1])
axs[1].set(title="Counts by project name", xlabel="Project", ylabel="Count")
axs[1].tick_params(axis="x", rotation=45)

# COMMAND ----------

phenotype_cols = [
    "phi2_ambient",
    "phi2_high",
    "LEF_ambient",
    "LEF_high",
    "LEF_light_potential",
    "PAR",
    "SPAD",
    "ambient_Temperature",
    "leaf_angle",
]

fig, axs = plt.subplots(3, 3, figsize=(12, 12), layout="constrained")
for ax, col in zip(axs.flatten(), phenotype_cols):
    df[col].dropna().plot(kind="kde", ax=ax)
    ax.set(title=col, xlabel=col)
fig.suptitle("KDE of key phenotype columns", fontsize=14)

# COMMAND ----------

fig, axs = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")

sns.boxplot(data=df, x="treatment", y="phi2_ambient", ax=axs[0])
axs[0].set(title="phi2_ambient by treatment")

sns.boxplot(data=df, x="treatment", y="LEF_light_potential", ax=axs[1])
axs[1].set(title="LEF_light_potential by treatment")

# COMMAND ----------

df.describe()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Correlation Heatmap
# MAGIC

# COMMAND ----------

phenotype_corr_cols = [
    "phi2_ambient",
    "phi2_high",
    "LEF_ambient",
    "LEF_high",
    "LEF_light_potential",
    "PAR",
    "SPAD",
    "ambient_Temperature",
    "leaf_temperature_differential",
    "PIRK_amp_ambient",
    "PIRK_amp_high",
]

corr = df[phenotype_corr_cols].corr()

fig, ax = plt.subplots(figsize=(10, 8), layout="constrained")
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
ax.set_title("Phenotype Correlation Heatmap")
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Stress Response Analysis
# MAGIC

# COMMAND ----------

# Parse cross and condition from project_name
# project_name values are like "LK_Control_GART_2025", "LI_Stressed_GART_2025", etc.
print("Unique project_name values:", df["project_name"].unique())
print("Unique treatment values:", df["treatment"].unique())

df["cross"] = df["project_name"].str.split("_").str[0]
df["condition"] = df["project_name"].str.split("_").str[1]

print("\nParsed crosses:", df["cross"].unique())
print("Parsed conditions:", df["condition"].unique())

# Group by cross and condition
stress_summary = (
    df.groupby(["cross", "condition"])[["phi2_ambient", "LEF_light_potential"]]
    .mean()
    .reset_index()
)

fig, axs = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")

for ax, col in zip(axs, ["phi2_ambient", "LEF_light_potential"]):
    pivot = stress_summary.pivot(index="cross", columns="condition", values=col)
    pivot.plot(kind="bar", ax=ax)
    ax.set_title(f"{col} — Control vs Stressed by Cross")
    ax.set_xlabel("Cross")
    ax.set_ylabel(col)
    ax.legend(title="Condition")
    ax.tick_params(axis="x", rotation=0)

fig.suptitle("Stress Response across RIL Populations", fontsize=14)
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Heritability
# MAGIC

# COMMAND ----------

from src import drop_na_multiple, heritability, heritability_with_covariates

# Phenotype data for heritability analysis
data, gtype = drop_na_multiple(
    df[["phi2_ambient", "phi2_high", "LEF_ambient", "LEF_high", "LEF_light_potential"]],
    df["genotype"],
)

# Filter out genotypes with fewer than 3 entries
more_than_3 = gtype.groupby(gtype).transform("size") > 3
data = data[more_than_3]
gtype = gtype[more_than_3]

print(f"Samples after cleaning: {len(data)}")
print(f"Unique genotypes: {gtype.nunique()}")

h2 = heritability(data=data, gtype=gtype)
_ = h2.plot()
h2.as_frame()

# COMMAND ----------

# Heritability with covariates — treatment as environmental factor
# Re-clean including treatment as env_factors
data_cov, env_factors, gtype_cov = drop_na_multiple(
    df[["phi2_ambient", "phi2_high", "LEF_ambient", "LEF_high", "LEF_light_potential"]],
    df[["project_name"]],
    df["genotype"],
)

# Filter out genotypes with fewer than 3 entries
more_than_3 = gtype_cov.groupby(gtype_cov).transform("size") > 3
data_cov = data_cov[more_than_3]
env_factors = env_factors[more_than_3]
gtype_cov = gtype_cov[more_than_3]

# Encode treatment as numeric using pd.get_dummies for the linear model
env_factors_numeric = pd.get_dummies(env_factors, drop_first=True).astype(float)
print(f"Environment factor columns: {list(env_factors_numeric.columns)}")

h2_cov = heritability_with_covariates(
    data=data_cov,
    env_factors=env_factors_numeric,
    gtype=gtype_cov,
)
_ = h2_cov.plot()
h2_cov.as_frame()