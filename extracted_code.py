# Imports
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

# ---------------------------
# Locate uploaded CSV
# ---------------------------
possible_files = list(Path(".").glob("student*.csv"))

if not possible_files:
    raise FileNotFoundError("No student dropout CSV found. Please upload the file.")

csv_path = possible_files[0]
print("Using file:", csv_path)

# ---------------------------
# Load data
# ---------------------------
df = pd.read_csv(csv_path)

print("Shape:", df.shape)
print("\nHead:")
display(df.head())

# ---------------------------
# Basic EDA
# ---------------------------
print("\nMissing values per column:")
display(df.isna().sum())

print("\nDuplicate rows:", df.duplicated().sum())

print("\nData types:")
display(df.dtypes)

# ---------------------------
# Target distribution
# ---------------------------
if "Dropped_Out" in df.columns:
    display(df["Dropped_Out"].value_counts(normalize=True))

    sns.countplot(x="Dropped_Out", data=df)
    plt.title("Dropped Out Distribution")
    plt.show()
else:
    print("No 'Dropped_Out' column found.")
    print("Columns:", df.columns.tolist())
# Target imbalance
target = "Dropped_Out"

dropout_rate = df[target].mean()
print(f"Dropout rate: {dropout_rate:.2%}")

sns.barplot(
    x=df[target].value_counts().index,
    y=df[target].value_counts(normalize=True).values
)
plt.title("Class Imbalance (Dropped_Out)")
plt.ylabel("Proportion")
plt.show()
age_col = "Age" if "Age" in df.columns else "age"

age_dropout = (
    df.groupby(age_col)["Dropped_Out"]
      .mean()
      .reset_index()
)

sns.lineplot(data=age_dropout, x=age_col, y="Dropped_Out")
plt.title("Dropout Probability by Age")
plt.ylabel("P(Dropout)")
plt.show()
absence_col = next(
    c for c in ["Absences", "absences", "Number_of_Absences"]
    if c in df.columns
)

df["high_absence"] = df[absence_col] > df[absence_col].median()

pd.crosstab(
    df["high_absence"],
    df["Dropped_Out"],
    normalize="index"
)
grade_cols = [c for c in df.columns if c.lower() in ["g1","g2","g3"]]

for g in grade_cols:
    sns.boxplot(x="Dropped_Out", y=g, data=df)
    plt.title(f"{g} vs Dropout")
    plt.show()
cat_cols = df.select_dtypes(include=["object", "category"]).columns

for c in cat_cols:
    rate = (
        df.groupby(c)["Dropped_Out"]
          .mean()
          .sort_values(ascending=False)
    )
    print(f"\nDropout rate by {c}:")
    print(rate.head(10))
pd.crosstab(
    df["high_absence"],
    df["Dropped_Out"],
    values=df[age_col],
    aggfunc="mean"
)
if "G3" in df.columns:
    outliers = df[
        (df["G3"] >= df["G3"].quantile(0.75)) &
        (df["Dropped_Out"] == 1)
    ]

    print("High-performing dropouts:", len(outliers))
    display(outliers.head())
df["risk_score"] = (
    df["Dropped_Out"].rank(pct=True)
)

df[["risk_score", "Dropped_Out"]].head()