
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "film_financial_modeling.csv"
)

df = pd.read_csv(FILE)

print("\n========== DATASET STRUCTURE ==========")

print("Shape:", df.shape)

print("\nAll columns:")
for column in df.columns:
    print("-", column)

print("\n========== MISSING VALUES ==========")
print(
    df.isnull()
    .sum()
    .sort_values(ascending=False)
)

print("\n========== SAMPLE FEATURE VALUES ==========")

columns_to_check = [
    "film_title",
    "runtime",
    "genre_from_categories",
    "country",
    "language",
    "release_date",
    "starring",
    "hit_status"
]

available_columns = [
    column for column in columns_to_check
    if column in df.columns
]

print(df[available_columns].head(15).to_string(index=False))

print("\n========== DATA TYPES ==========")
print(df[available_columns].dtypes)

print("\n========== COMPLETED ==========")
