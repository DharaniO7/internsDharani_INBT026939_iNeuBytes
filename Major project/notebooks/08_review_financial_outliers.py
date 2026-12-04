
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
    / "financial_records_for_review.csv"
)

df = pd.read_csv(INPUT_FILE)

# Select records with valid USD financial values
valid = (
    (df["budget_parse_status"] == "success")
    & (df["box_office_parse_status"] == "success")
    & (df["budget_currency"] == "USD")
    & (df["box_office_currency"] == "USD")
    & (df["budget_amount"] > 0)
    & (df["box_office_amount"] > 0)
)

financial_df = df.loc[valid].copy()

financial_df["ratio"] = (
    financial_df["box_office_amount"]
    / financial_df["budget_amount"]
)

# Flag unusual records for manual inspection
financial_df["review_reason"] = ""

financial_df.loc[
    financial_df["ratio"] > 50,
    "review_reason"
] += "Very high ratio; "

financial_df.loc[
    financial_df["ratio"] < 0.01,
    "review_reason"
] += "Very low ratio; "

financial_df.loc[
    financial_df["box_office_amount"] < 1000000,
    "review_reason"
] += "Reported box office below $1 million; "

# Keep only records requiring review
review_df = financial_df[
    financial_df["review_reason"] != ""
].copy()

review_df = review_df.sort_values(
    by="ratio",
    ascending=False
)

columns = [
    "film_title",
    "budget",
    "box_office",
    "budget_amount",
    "box_office_amount",
    "ratio",
    "review_reason"
]

review_df[columns].to_csv(OUTPUT_FILE, index=False)

print("\n========== OUTLIER REVIEW ==========")

print("Valid USD financial records:", len(financial_df))
print("Records requiring review:", len(review_df))

print("\n", review_df[columns].to_string(index=False))

print("\nSaved review file:", OUTPUT_FILE)
