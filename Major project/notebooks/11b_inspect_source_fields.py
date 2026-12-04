import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

film_file = BASE_DIR / "data" / "raw" / "film_list_sample.csv"
detail_file = BASE_DIR / "data" / "raw" / "film_details.csv"

films = pd.read_csv(film_file)
details = pd.read_csv(detail_file)

print("\n========== FILM LIST SOURCE ==========")
print("Columns:", films.columns.tolist())
print(films[["film_title", "article_url"]].head(10).to_string(index=False))

if "year" in films.columns:
    print("\nSampled year distribution:")
    print(films["year"].value_counts().sort_index())

print("\n========== STARRING FIELD ==========")
print("Columns:", details.columns.tolist())

for _, row in details[details["starring"].notna()].head(10).iterrows():
    print(f"\nFilm: {row['film_title']}")
    print("Raw starring value:", repr(row["starring"]))

print("\n========== URL MATCHING ==========")
print("Film-list rows:", len(films))
print("Unique film-list URLs:", films["article_url"].nunique())
print("Film-detail rows:", len(details))
print("Matching URLs:", details["article_url"].isin(films["article_url"]).sum())