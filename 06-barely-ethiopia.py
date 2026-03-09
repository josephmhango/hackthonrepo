# Databricks notebook source
# MAGIC %md
# MAGIC # Barley iMAGIC
# MAGIC
# MAGIC |                        |                                                      |
# MAGIC | ---------------------- | ---------------------------------------------------- |
# MAGIC | **Crop**               | Barley                                               |
# MAGIC | **Location**           | Wollo/Geregera & Gondar/Dabat, Ethiopia              |
# MAGIC | **Year**               | 2022–2023                                            |
# MAGIC | **Measurements**       | 13,178                                               |
# MAGIC | **Genotypes**          | 508 genotypes (74% coverage)                         |
# MAGIC | **Owner**              | Matteo Dell'Acqua (Scuola Superiore Sant'Anna, Pisa) |
# MAGIC | **Protocol**           | Photosynthesis RIDES 2.0                             |
# MAGIC | **PhotosynQ projects** | 17237, 17238, 18685, 19236                           |
# MAGIC
# MAGIC **Experiment:** Photosynthesis phenotyping of the iMAGIC (International Multi-parent Advanced Generation Inter-Cross) barley population in Ethiopia, part of the CAPITALISE project. Measurements collected across two locations and two replications per location. The iMAGIC population is a recombinant barley population with genotype codes in BMNNN format.
# MAGIC
# MAGIC | Project | Location         | Rep | Measurements |
# MAGIC | ------- | ---------------- | --- | ------------ |
# MAGIC | 17237   | Geregera (Wollo) | I   | 2,540        |
# MAGIC | 18685   | Geregera (Wollo) | II  | 2,529        |
# MAGIC | 17238   | Dabat (Gondar)   | I   | 4,094        |
# MAGIC | 19236   | Dabat (Gondar)   | II  | 4,015        |
# MAGIC
# MAGIC **Genotype assignment:** No shared ID between PhotosynQ and the field layout. Genotype assigned via value-based matching on computed Phi2 + LEF values between PhotosynQ measurements and Matteo's field data CSV. 9,743 of 13,178 measurements (74%) matched 1:1.
# MAGIC
# MAGIC **Computed columns (30):** Same RIDES 2.0 protocol as Aardaker — see Dataset 4. Includes both `Leaf_Temperature_Differenial` (typo in source) and `Leaf_Temperature_Differential`.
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

from src.data import load_barley_imagic

df = load_barley_imagic(Path("data"))
print(f"Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")

# COMMAND ----------

df.head()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Exploratory Data Analysis
# MAGIC

# COMMAND ----------

fig, ax = plt.subplots(layout="constrained")
df["project_name"].value_counts().sort_index().plot.bar(ax=ax)
ax.set_xlabel("Project Name")
ax.set_ylabel("Count")
ax.set_title("Measurement Counts by Project Name")
plt.show()

# COMMAND ----------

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

fig, axes = plt.subplots(3, 3, figsize=(12, 10), layout="constrained")
for ax, trait in zip(axes.flat, traits):
    sns.kdeplot(data=df, x=trait, ax=ax, fill=True)
    ax.set_title(trait)
fig.suptitle("KDE Distributions of Key Traits")
plt.show()

# COMMAND ----------

fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")

sns.boxplot(data=df, x="project_location", y="Phi2", ax=axes[0])
axes[0].set_title("Phi2 by Location")

sns.boxplot(data=df, x="project_location", y="LEF", ax=axes[1])
axes[1].set_title("LEF by Location")

plt.show()

# COMMAND ----------

df.describe()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Correlation Heatmap
# MAGIC

# COMMAND ----------

phenotype_cols = [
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

corr = df[phenotype_cols].corr()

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
ax.set_title("Correlation Heatmap of Key Phenotypes")
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Location Comparison
# MAGIC

# COMMAND ----------

location_traits = ["Phi2", "LEF", "NPQt", "SPAD"]

location_means = df.groupby("project_location")[location_traits].mean()

fig, axes = plt.subplots(1, 4, figsize=(16, 5), layout="constrained")
for ax, trait in zip(axes.flat, location_traits):
    location_means[trait].plot.bar(ax=ax, color=["#4c72b0", "#dd8452"])
    ax.set_title(trait)
    ax.set_xlabel("")
    ax.set_ylabel("Mean")
    ax.tick_params(axis="x", rotation=45)
fig.suptitle("Mean Trait Values by Location")
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Heritability
# MAGIC

# COMMAND ----------

from src import drop_na_multiple, heritability, heritability_with_covariates

df_g = df.dropna(subset=["genotype"])

heritability_traits = ["Phi2", "LEF", "NPQt", "SPAD", "ECSt_mAU", "gHplus"]
data = df_g[heritability_traits]
gtype = df_g["genotype"]

data, gtype = drop_na_multiple(data, gtype)

# Filter genotypes with more than 3 entries
gtype_counts = gtype.value_counts()
keep = gtype_counts[gtype_counts > 3].index
mask = gtype.isin(keep)
data = data[mask]
gtype = gtype[mask]

h2 = heritability(data=data, gtype=gtype)
h2.plot()
plt.show()
h2.as_frame()

# COMMAND ----------

env_factors = df_g.loc[data.index, ["project_location"]].apply(
    lambda c: c.factorize()[0]
)

h2_cov = heritability_with_covariates(data=data, env_factors=env_factors, gtype=gtype)
h2_cov.plot()
plt.show()
h2_cov.as_frame()