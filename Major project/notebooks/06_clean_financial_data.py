
import pandas as pd
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "processed" / "film_genre_enriched.csv"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "film_financial_cleaned.csv"


def parse_financial_value(value):

    if pd.isna(value) or not str(value).strip():
        return pd.Series({
            "amount": None,
            "currency": None,
            "was_range": False,
            "parse_status": "missing"
        })

    text = str(value).lower().strip()

    # Remove Wikipedia citation references
    text = re.sub(
    r"\[\s*(?:\d+|note\s+\d+)\s*\]",
    "",
    text,
    flags=re.IGNORECASE
)

    # Remove commas in numbers
    text = text.replace(",", "")

    # Identify currency
    if re.search(r"\bC\$|CA\$", text, re.IGNORECASE):
       currency = "CAD"
    elif "£" in text:
       currency = "GBP"
    elif "€" in text:
       currency = "EUR"
    elif "$" in text:
       currency = "USD"
    else:
       currency = "UNKNOWN"

    # Identify multiplier
    if "billion" in text:
        multiplier = 1_000_000_000
    elif "million" in text:
        multiplier = 1_000_000
    elif "thousand" in text:
        multiplier = 1_000
    else:
        multiplier = 1

    # Find numeric values and their positions
    matches = list(re.finditer(r"\d+(?:\.\d+)?", text))

    if not matches:
        return pd.Series({
            "amount": None,
            "currency": currency,
            "was_range": False,
            "parse_status": "unparsed"
        })

    values = [float(match.group()) for match in matches]

    if len(values) == 1:
        amount = values[0] * multiplier
        was_range = False

    elif len(values) == 2:

        # Check whether the two values are connected by a range separator
        between = text[matches[0].end():matches[1].start()]

        if re.search(r"[-–—]|\\bto\\b", between):
            amount = sum(values) / 2 * multiplier
            was_range = True
        else:
            return pd.Series({
                "amount": None,
                "currency": currency,
                "was_range": False,
                "parse_status": "ambiguous_multiple_values"
            })

    else:
        return pd.Series({
            "amount": None,
            "currency": currency,
            "was_range": False,
            "parse_status": "ambiguous_multiple_values"
        })

    return pd.Series({
        "amount": amount,
        "currency": currency,
        "was_range": was_range,
        "parse_status": "success"
    })


def main():

    df = pd.read_csv(INPUT_FILE)

    # Budget conversion
    budget_data = df["budget"].apply(parse_financial_value)

    budget_data.columns = [
        "budget_amount",
        "budget_currency",
        "budget_was_range",
        "budget_parse_status"
    ]

    df = pd.concat([df, budget_data], axis=1)

    # Box-office conversion
    box_data = df["box_office"].apply(parse_financial_value)

    box_data.columns = [
        "box_office_amount",
        "box_office_currency",
        "box_office_was_range",
        "box_office_parse_status"
    ]

    df = pd.concat([df, box_data], axis=1)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)

    print("\n========== FINANCIAL CLEANING SUMMARY ==========")

    print("Total films:", len(df))

    print("\nBudget parsing:")
    print(df["budget_parse_status"].value_counts())

    print("\nBox-office parsing:")
    print(df["box_office_parse_status"].value_counts())

    print("\nBudget currencies:")
    print(df["budget_currency"].value_counts(dropna=False))

    print("\nBox-office currencies:")
    print(df["box_office_currency"].value_counts(dropna=False))

    print("\nSample converted values:")

    print(
        df[[
            "film_title",
            "budget",
            "budget_amount",
            "budget_currency",
            "box_office",
            "box_office_amount",
            "box_office_currency"
        ]].head(20).to_string(index=False)
    )

    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
