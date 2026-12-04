
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

files = {
    "EDA dataset": BASE_DIR / "data" / "processed" / "film_eda_ready.csv",
    "Genre enriched dataset": BASE_DIR / "data" / "processed" / "film_genre_enriched.csv",
    "Modeling dataset": BASE_DIR / "data" / "processed" / "film_financial_modeling.csv"
}

for name, path in files.items():

    print(f"\n========== {name.upper()} ==========")

    if not path.exists():
        print("File not found:", path)
        continue

    df = pd.read_csv(path)

    print("Shape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())

    genre_columns = [
        col for col in df.columns
        if "genre" in col.lower()
    ]

    for col in genre_columns:

        print(f"\n--- Column: {col} ---")

        print("Non-null values:", df[col].notna().sum())
        print("Unique values:", df[col].nunique())

        print("\nSample values:")
        print(df[col].dropna().head(10).to_string(index=False))

        non_empty = (
            df[col].fillna("").astype(str).str.strip() != ""
        ).sum()

        print("Non-empty values:", non_empty)

print("\n========== INSPECTION COMPLETED ==========")
