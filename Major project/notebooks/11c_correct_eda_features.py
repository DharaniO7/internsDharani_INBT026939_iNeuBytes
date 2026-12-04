import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

EDA_FILE = (
    BASE_DIR / "data" / "processed"
    / "film_eda_ready.csv"
)

FILM_LIST_FILE = (
    BASE_DIR / "data" / "raw"
    / "film_list_sample.csv"
)

df = pd.read_csv(EDA_FILE)
film_list = pd.read_csv(FILM_LIST_FILE)

# 1. Merge the original sampled year using article URL
film_list = film_list[["article_url", "year"]].copy()

film_list = film_list.rename(
    columns={"year": "sampled_list_year"}
)

df = df.merge(
    film_list,
    on="article_url",
    how="left",
    validate="one_to_one"
)

df["sampled_list_year"] = pd.to_numeric(
    df["sampled_list_year"],
    errors="coerce"
).astype("Int64")

# Use the original annual film-list year
df["release_year"] = df["sampled_list_year"]

# 2. Do not use the unreliable extracted release month
df["release_month"] = pd.NA

# 3. Do not use unreliable cast-size estimates
df["cast_size"] = pd.NA

# 4. Save corrected dataset
df.to_csv(EDA_FILE, index=False)

print("\n========== CORRECTED EDA DATA ==========")

print("Total films:", len(df))

print("\nMissing values:")
print(
    df[
        [
            "sampled_list_year",
            "release_year",
            "release_month",
            "cast_size",
            "runtime_minutes"
        ]
    ].isna().sum()
)

print("\nCorrected year distribution:")
print(df["release_year"].value_counts().sort_index())

print("\nSample records:")
print(
    df[
        [
            "film_title",
            "sampled_list_year",
            "release_year",
            "runtime_minutes",
            "cast_size",
            "hit_status"
        ]
    ].head(10).to_string(index=False)
)

print("\nSaved:", EDA_FILE)
print("\n========== COMPLETED ==========")