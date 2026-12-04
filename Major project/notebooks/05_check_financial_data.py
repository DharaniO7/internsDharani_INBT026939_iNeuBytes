
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

FILE_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "film_genre_enriched.csv"
)

df = pd.read_csv(FILE_PATH)

# Check whether values are available
budget_available = (
    df["budget"].notna()
    & df["budget"].astype(str).str.strip().ne("")
)

box_office_available = (
    df["box_office"].notna()
    & df["box_office"].astype(str).str.strip().ne("")
)

both_available = budget_available & box_office_available

print("========== FINANCIAL DATA AVAILABILITY ==========")

print("Total films:", len(df))
print("Budget available:", budget_available.sum())
print("Box office available:", box_office_available.sum())
print("Both available:", both_available.sum())

print("\nBudget only:", (budget_available & ~box_office_available).sum())
print("Box office only:", (~budget_available & box_office_available).sum())
print("Neither available:", (~budget_available & ~box_office_available).sum())

print("\n========== SAMPLE RECORDS WITH BOTH VALUES ==========")

print(
    df.loc[
        both_available,
        ["film_title", "budget", "box_office"]
    ].head(15).to_string(index=False)
)

print("\n========== SAMPLE RECORDS WITHOUT BOTH VALUES ==========")

print(
    df.loc[
        ~both_available,
        ["film_title", "budget", "box_office"]
    ].head(15).to_string(index=False)
)
