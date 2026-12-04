
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

FILE = (
    BASE_DIR / "data" / "processed"
    / "film_eda_ready.csv"
)

df = pd.read_csv(FILE)

columns = [
    "budget_amount",
    "runtime_minutes",
    "release_year",
    "country",
    "language",
    "distributor",
    "genre_from_categories",
    "hit_status"
]

print("\n========== FEATURE QUALITY INSPECTION ==========")

for col in columns:
    print(f"\n--- {col} ---")

    if col not in df.columns:
        print("Column not found")
        continue

    print("Missing:", df[col].isna().sum())
    print("Unique values:", df[col].nunique())

    if df[col].dtype == "object":
        print("Most common values:")
        print(df[col].value_counts().head(10).to_string())
    else:
        print(df[col].describe())

print("\n========== SAMPLE CATEGORICAL RECORDS ==========")

print(
    df[
        [
            "film_title",
            "country",
            "language",
            "distributor",
            "genre_from_categories"
        ]
    ].head(15).to_string(index=False)
)

print("\n========== COMPLETED ==========")
