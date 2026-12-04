
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "film_financial_cleaned.csv"
)

OUTPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "film_financial_modeling.csv"
)

# Load cleaned financial data
df = pd.read_csv(INPUT_FILE)

# Keep valid USD records
valid = (
    (df["budget_parse_status"] == "success")
    & (df["box_office_parse_status"] == "success")
    & (df["budget_currency"] == "USD")
    & (df["box_office_currency"] == "USD")
    & (df["budget_amount"] > 0)
    & (df["box_office_amount"] > 0)
)

financial_df = df.loc[valid].copy()

# Calculate financial performance ratio
financial_df["revenue_ratio"] = (
    financial_df["box_office_amount"]
    / financial_df["budget_amount"]
)

# Create target label
financial_df["hit_label"] = (
    financial_df["revenue_ratio"] >= 2
).astype(int)

financial_df["hit_status"] = financial_df[
    "hit_label"
].map({
    1: "Hit",
    0: "Flop"
})

# Add a review flag; do not delete these records
financial_df["needs_review"] = (
    (financial_df["revenue_ratio"] > 50)
    | (financial_df["revenue_ratio"] < 0.01)
    | (financial_df["box_office_amount"] < 1000000)
)

# Save dataset
financial_df.to_csv(OUTPUT_FILE, index=False)

print("\n========== FILMHIT DATASET SUMMARY ==========")

print("Total eligible films:", len(financial_df))

print("\nHit/Flop distribution:")
print(financial_df["hit_status"].value_counts())

print("\nClass percentages:")
print(
    financial_df["hit_status"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\nRecords flagged for review:",
      financial_df["needs_review"].sum())

print("\nRevenue ratio statistics:")
print(financial_df["revenue_ratio"].describe())

print("\nSample records:")
print(
    financial_df[[
        "film_title",
        "budget_amount",
        "box_office_amount",
        "revenue_ratio",
        "hit_status",
        "needs_review"
    ]].head(10).to_string(index=False)
)

print("\nSaved:", OUTPUT_FILE)
print("\n========== COMPLETED ==========")
