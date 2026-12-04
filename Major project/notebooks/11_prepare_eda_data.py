
import pandas as pd
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "film_financial_modeling.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "film_eda_ready.csv"
)

df = pd.read_csv(INPUT_FILE)


# 1. Clean runtime and extract minutes
def extract_runtime(value):
    if pd.isna(value):
        return None

    match = re.search(r"(\d+)\s*minutes?", str(value), re.I)

    if match:
        return int(match.group(1))

    return None


df["runtime_minutes"] = df["runtime"].apply(extract_runtime)


# 2. Extract release dates
def extract_release_date(value):
    if pd.isna(value):
        return pd.NaT

    text = str(value)

    # Find full dates such as April 21, 2010
    dates = re.findall(
        r"\b[A-Za-z]+\s+\d{1,2},\s*\d{4}\b",
        text
    )

    parsed_dates = pd.to_datetime(
        dates,
        format="%B %d, %Y",
        errors="coerce"
    )

    parsed_dates = [d for d in parsed_dates if pd.notna(d)]

    if parsed_dates:
        # Heuristic: use the latest full date listed.
        return max(parsed_dates)

    # Fallback for entries containing only month and year
    month_year = re.search(
        r"\b([A-Za-z]+\s+\d{4})\b",
        text
    )

    if month_year:
        return pd.to_datetime(
            month_year.group(1),
            format="%B %Y",
            errors="coerce"
        )

    return pd.NaT


df["release_date_clean"] = df["release_date"].apply(
    extract_release_date
)

df["release_year"] = (
    df["release_date_clean"].dt.year
)

df["release_month"] = (
    df["release_date_clean"].dt.month
)


# 3. Calculate cast size
def calculate_cast_size(value):
    if pd.isna(value) or not str(value).strip():
        return 0

    names = re.split(r"\s{2,}", str(value).strip())

    return len([name for name in names if name.strip()])


df["cast_size"] = df["starring"].apply(
    calculate_cast_size
)


# 4. Clean genre labels
df["genres"] = (
    df["genre_from_categories"]
    .fillna("")
    .apply(
        lambda x: [
            genre.strip()
            for genre in str(x).split(";")
            if genre.strip()
        ]
    )
)


# 5. Save the prepared dataset
df.to_csv(OUTPUT_FILE, index=False)

print("\n========== EDA DATA PREPARATION ==========")

print("Total films:", len(df))

print("\nMissing prepared features:")
print(
    df[[
        "runtime_minutes",
        "release_year",
        "release_month",
        "cast_size"
    ]].isnull().sum()
)

print("\nRuntime statistics:")
print(df["runtime_minutes"].describe())

print("\nRelease year distribution:")
print(df["release_year"].value_counts().sort_index())

print("\nSample prepared records:")
print(
    df[[
        "film_title",
        "runtime_minutes",
        "release_year",
        "release_month",
        "cast_size",
        "genres",
        "hit_status"
    ]].head(10).to_string(index=False)
)

print("\nSaved:", OUTPUT_FILE)

print("\n========== COMPLETED ==========")
