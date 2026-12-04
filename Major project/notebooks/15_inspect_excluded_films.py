
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

raw_file = (
    BASE_DIR / "data" / "raw"
    / "film_details.csv"
)

clean_file = (
    BASE_DIR / "data" / "processed"
    / "film_financial_cleaned.csv"
)

model_file = (
    BASE_DIR / "data" / "processed"
    / "film_financial_modeling.csv"
)

raw = pd.read_csv(raw_file)
clean = pd.read_csv(clean_file)
model = pd.read_csv(model_file)

print("\n========== DATASET COUNTS ==========")
print("Raw films:", len(raw))
print("Cleaned films:", len(clean))
print("Financial modelling films:", len(model))

# Find films excluded from financial modelling
excluded = clean[
    ~clean["article_url"].isin(model["article_url"])
].copy()

print("\nExcluded films:", len(excluded))

# Inspect parsing and currency status
print("\n========== BUDGET PARSE STATUS ==========")
print(clean["budget_parse_status"].value_counts(dropna=False))

print("\n========== BOX OFFICE PARSE STATUS ==========")
print(clean["box_office_parse_status"].value_counts(dropna=False))

print("\n========== BUDGET CURRENCY ==========")
print(clean["budget_currency"].value_counts(dropna=False))

print("\n========== BOX OFFICE CURRENCY ==========")
print(clean["box_office_currency"].value_counts(dropna=False))

print("\n========== EXCLUSION REASONS ==========")

excluded["budget_missing"] = excluded["budget_amount"].isna()
excluded["boxoffice_missing"] = excluded["box_office_amount"].isna()

excluded["currency_mismatch"] = (
    excluded["budget_currency"]
    != excluded["box_office_currency"]
)

print(
    excluded[
        [
            "budget_missing",
            "boxoffice_missing",
            "currency_mismatch"
        ]
    ].sum()
)

print("\n========== EXCLUDED FILM SAMPLES ==========")

print(
    excluded[
        [
            "film_title",
            "budget",
            "budget_amount",
            "budget_currency",
            "box_office",
            "box_office_amount",
            "box_office_currency",
            "budget_parse_status",
            "box_office_parse_status"
        ]
    ].head(25).to_string(index=False)
)

print("\n========== COMPLETED ==========")
