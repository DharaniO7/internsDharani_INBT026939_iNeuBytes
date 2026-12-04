import pandas as pd
import hashlib
from pathlib import Path
from bs4 import BeautifulSoup

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "raw" / "film_details.csv"
CACHE_DIR = BASE_DIR / "scraping" / "cache" / "film_pages"

df = pd.read_csv(DATA_FILE)

# Inspect records that don't have genres
missing_genre = df[df["genre"].isna() | (df["genre"].astype(str).str.strip() == "")]

print("FILMS WITH MISSING GENRE")
print("Total:", len(missing_genre))

for _, film in missing_genre.head(10).iterrows():

    url = film["article_url"]
    cache_name = hashlib.sha256(url.encode()).hexdigest() + ".html"
    cache_file = CACHE_DIR / cache_name

    print("\n" + "=" * 60)
    print("Film:", film["film_title"])

    if not cache_file.exists():
        print("Cached HTML not found")
        continue

    html = cache_file.read_text(encoding="utf-8")
    soup = BeautifulSoup(html, "lxml")

    infobox = soup.find("table", class_="infobox")

    if infobox is None:
        print("No infobox found")
        continue

    print("Infobox labels:")

    for row in infobox.find_all("tr"):
        cells = row.find_all(["th", "td"], recursive=False)

        if len(cells) >= 2:
            label = cells[0].get_text(" ", strip=True)
            value = cells[1].get_text(" ", strip=True)

            print(f"{label}: {value[:150]}")

# Inspect unsuccessful records
print("\n\nUNSUCCESSFUL RECORDS")
print(
    df[df["scrape_status"] != "success"][
        ["film_title", "article_url", "scrape_status"]
    ].to_string(index=False)
)