import pandas as pd
import hashlib
from pathlib import Path
from bs4 import BeautifulSoup

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "raw" / "film_details.csv"
CACHE_DIR = BASE_DIR / "scraping" / "cache" / "film_pages"

df = pd.read_csv(DATA_FILE)

for _, film in df.head(10).iterrows():

    url = film["article_url"]
    filename = hashlib.sha256(url.encode()).hexdigest() + ".html"
    cache_file = CACHE_DIR / filename

    print("\n" + "=" * 60)
    print("FILM:", film["film_title"])

    if not cache_file.exists():
        print("Cache not found")
        continue

    html = cache_file.read_text(encoding="utf-8")
    soup = BeautifulSoup(html, "lxml")

    categories = soup.select("#mw-normal-catlinks ul li a")

    category_names = [
        category.get_text(strip=True)
        for category in categories
    ]

    print("Categories:")
    print(category_names)