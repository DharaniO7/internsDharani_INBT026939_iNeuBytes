import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
FILE_PATH = BASE_DIR / "data" / "raw" / "film_details.csv"

df = pd.read_csv(FILE_PATH)

print("DATASET SHAPE")
print(df.shape)

print("\nCOLUMN NAMES")
print(df.columns.tolist())

print("\nFIRST 5 RECORDS")
print(df.head().to_string())

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nMISSING VALUE PERCENTAGE")
print((df.isnull().mean() * 100).round(2))

print("\nSCRAPING STATUS")
print(df["scrape_status"].value_counts(dropna=False))

print("\nDUPLICATE FILM URLS")
print(df["article_url"].duplicated().sum())