
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "processed" / "film_financial_cleaned.csv"

df = pd.read_csv(INPUT_FILE)

# Successfully parsed positive values
valid_budget = (
    (df["budget_parse_status"] == "success")
    & (df["budget_amount"] > 0)
)

valid_box_office = (
    (df["box_office_parse_status"] == "success")
    & (df["box_office_amount"] > 0)
)

# Films with both financial values
both_available = valid_budget & valid_box_office

# Films with matching currencies
same_currency = (
    df["budget_currency"] == df["box_office_currency"]
)

# Restrict first-version financial analysis to USD
usd_records = (
    both_available
    & same_currency
    & (df["budget_currency"] == "USD")
)

financial_df = df.loc[usd_records].copy()

# Calculate box-office-to-budget ratio for inspection
financial_df["box_office_budget_ratio"] = (
    financial_df["box_office_amount"]
    / financial_df["budget_amount"]
)

print("\n========== FINANCIAL DATA QUALITY REPORT ==========")

print("Total films:", len(df))

print("\nSuccessfully parsed budget:", valid_budget.sum())
print("Successfully parsed box office:", valid_box_office.sum())
print("Films with both values:", both_available.sum())

print("\nFilms with matching currencies:",
      (both_available & same_currency).sum())

print("Films with both values in USD:", len(financial_df))

print("\n========== AMBIGUOUS BUDGET RECORDS ==========")

print(
    df.loc[
        df["budget_parse_status"] == "ambiguous_multiple_values",
        ["film_title", "budget"]
    ].to_string(index=False)
)

print("\n========== AMBIGUOUS BOX-OFFICE RECORDS ==========")

print(
    df.loc[
        df["box_office_parse_status"] == "ambiguous_multiple_values",
        ["film_title", "box_office"]
    ].to_string(index=False)
)

print("\n========== USD FINANCIAL STATISTICS ==========")

if not financial_df.empty:

    print("\nBudget statistics:")
    print(financial_df["budget_amount"].describe())

    print("\nBox-office statistics:")
    print(financial_df["box_office_amount"].describe())

    print("\nHighest 10 box-office-to-budget ratios:")
    print(
        financial_df.nlargest(
            10, "box_office_budget_ratio"
        )[[
            "film_title",
            "budget_amount",
            "box_office_amount",
            "box_office_budget_ratio"
        ]].to_string(index=False)
    )

    print("\nLowest 10 box-office-to-budget ratios:")
    print(
        financial_df.nsmallest(
            10, "box_office_budget_ratio"
        )[[
            "film_title",
            "budget_amount",
            "box_office_amount",
            "box_office_budget_ratio"
        ]].to_string(index=False)
    )

else:
    print("No eligible USD records found.")

print("\n========== REPORT COMPLETED ==========")
