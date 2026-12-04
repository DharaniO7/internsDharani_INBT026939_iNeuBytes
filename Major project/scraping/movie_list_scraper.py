
import requests
import pandas as pd
import time
from pathlib import Path
from bs4 import BeautifulSoup
from datetime import datetime, timezone

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = BASE_DIR / "scraping" / "cache"
OUTPUT_DIR = BASE_DIR / "data" / "raw"

CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Identify our scraper
HEADERS = {
    "User-Agent": "FilmHitPredictor/1.0 (educational; contact: dharanithiru07@gmail.com)"
}

# US and UK film-list pages from 2010 to 2024
PAGES = []

for year in range(2010, 2025):
    PAGES.append((
        "US",
        year,
        f"https://en.wikipedia.org/wiki/List_of_American_films_of_{year}"
    ))

    PAGES.append((
        "UK",
        year,
        f"https://en.wikipedia.org/wiki/List_of_British_films_of_{year}"
    ))
session = requests.Session()
session.headers.update(HEADERS)


def get_page(url):
    """Download a page or reuse its cached HTML."""

    cache_file = CACHE_DIR / (url.rstrip("/").split("/")[-1] + ".html")

    if cache_file.exists():
        print(f"Using cache: {cache_file.name}")
        return cache_file.read_text(encoding="utf-8")

    for attempt in range(3):
        try:
            response = session.get(url, timeout=30)

            if response.status_code == 429:
                wait = int(response.headers.get("Retry-After", 30))
                print(f"Rate limited. Waiting {wait} seconds.")
                time.sleep(wait)
                continue

            response.raise_for_status()

            cache_file.write_text(response.text, encoding="utf-8")
            return response.text

        except requests.RequestException as error:
            print(f"Attempt {attempt + 1} failed: {error}")
            if attempt < 2:
                time.sleep(2 ** (attempt + 1))

    print(f"Could not retrieve: {url}")
    return None


def extract_films(html, country, source_url, year):
    """Extract film titles from Wikipedia yearly film-list tables."""

    from urllib.parse import urljoin, urlparse

    soup = BeautifulSoup(html, "lxml")

    films = []
    seen_urls = set()

    months = {
        "JANUARY", "FEBRUARY", "MARCH", "APRIL",
        "MAY", "JUNE", "JULY", "AUGUST",
        "SEPTEMBER", "OCTOBER", "NOVEMBER", "DECEMBER"
    }

    for table in soup.select("table.wikitable"):

        rows = table.find_all("tr")

        for row in rows:

            cells = row.find_all(["th", "td"], recursive=False)

            if not cells:
                continue

            first_text = cells[0].get_text(" ", strip=True)

            # Determine the title column from the row structure
            normalized_first = first_text.replace(" ", "").upper()

            if normalized_first in months:
                title_index = 2

            elif first_text.isdigit():
                title_index = 1

            else:
                title_index = 0

            if title_index >= len(cells):
                continue

            title_cell = cells[title_index]

            # Extract the film article link from the title cell
            link = title_cell.find("a", href=True)

            if not link:
                continue

            article_url = urljoin(
                "https://en.wikipedia.org",
                link["href"]
            )

            parsed = urlparse(article_url)

            if parsed.hostname != "en.wikipedia.org":
                continue

            if not parsed.path.startswith("/wiki/"):
                continue

            if ":" in parsed.path.removeprefix("/wiki/"):
                continue

            title = link.get_text(" ", strip=True)

            if not title or article_url in seen_urls:
                continue

            seen_urls.add(article_url)

            films.append({
                "film_title": title,
                "article_url": article_url,
                "country_list": country,
                "list_source": source_url,
                "year": year,
                "collected_at": datetime.now(timezone.utc).isoformat()
            })

    return films


def main():
    all_films = []

    for country, year, url in PAGES:
        print(f"\nCollecting {country} film list: {year}")

        html = get_page(url)

        if html is None:
            print(f"Skipping {country} {year}")
            continue

        films = extract_films(html, country, url, year)
        all_films.extend(films)

        print(f"Found {len(films)} article links.")

        time.sleep(1.5)

    if not all_films:
        print("No film records were collected.")
        return

    # Combine duplicate article URLs
    df = pd.DataFrame(all_films)

    df = (
        df.groupby("article_url", as_index=False)
        .agg({
            "film_title": "first",
            "country_list": lambda x: "; ".join(sorted(set(x))),
            "list_source": lambda x: "; ".join(sorted(set(x))),
            "year": "first",
            "collected_at": "first"
        })
    )

    # Select a maximum of 800 films across the years
    target_size = min(800, len(df))
    years = sorted(df["year"].unique())

    base_quota, remainder = divmod(target_size, len(years))
    sampled_parts = []

    for index, year in enumerate(years):
        year_data = df[df["year"] == year]

        quota = base_quota + (1 if index < remainder else 0)
        sample_count = min(quota, len(year_data))

        if sample_count > 0:
            sampled_parts.append(
                year_data.sample(
                    n=sample_count,
                    random_state=42 + year
                )
            )

    sampled_df = pd.concat(sampled_parts, ignore_index=True)

    # Fill any remaining places if some years had too few records
    if len(sampled_df) < target_size:
        remaining = df[
            ~df["article_url"].isin(sampled_df["article_url"])
        ]

        extra = remaining.sample(
            n=target_size - len(sampled_df),
            random_state=42
        )

        sampled_df = pd.concat(
            [sampled_df, extra],
            ignore_index=True
        )

    sampled_df = sampled_df.sort_values("year")

    output_file = OUTPUT_DIR / "film_list_sample.csv"
    sampled_df.to_csv(output_file, index=False)

    print("\n========== COLLECTION SUMMARY ==========")
    print(f"Unique candidate films: {len(df)}")
    print(f"Selected sample size: {len(sampled_df)}")
    print("\nYear-wise sample:")
    print(sampled_df.groupby("year").size())
    print(f"\nSaved to: {output_file}")


if __name__ == "__main__":
    main()
