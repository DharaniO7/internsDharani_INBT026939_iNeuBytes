
import requests
import pandas as pd
import time
import hashlib
from pathlib import Path
from bs4 import BeautifulSoup
from datetime import datetime, timezone
from urllib.robotparser import RobotFileParser

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

CACHE_DIR = BASE_DIR / "scraping" / "cache" / "film_pages"
RAW_DIR = BASE_DIR / "data" / "raw"

INPUT_FILE = RAW_DIR / "film_list_sample.csv"
PARTIAL_FILE = RAW_DIR / "film_details_partial.csv"
OUTPUT_FILE = RAW_DIR / "film_details.csv"
LOG_FILE = RAW_DIR / "collection_log.csv"

CACHE_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# REQUEST SETTINGS
# --------------------------------------------------

HEADERS = {
    "User-Agent": "FilmHitPredictor/1.0 (educational; contact: dharanithiru07@gmail.com)"
}

session = requests.Session()
session.headers.update(HEADERS)

DELAY = 2
CHECKPOINT_INTERVAL = 50

# --------------------------------------------------
# CHECK ROBOTS.TXT
# --------------------------------------------------

def check_robots():
    robots_url = "https://en.wikipedia.org/robots.txt"

    try:
        response = session.get(robots_url, timeout=30)
        response.raise_for_status()

        parser = RobotFileParser()
        parser.parse(response.text.splitlines())

        print("Successfully checked Wikipedia robots.txt")
        return parser

    except requests.RequestException as error:
        print(f"Could not check robots.txt: {error}")
        return None


# --------------------------------------------------
# DOWNLOAD AND CACHE FILM PAGES
# --------------------------------------------------

def get_page(url):

    filename = hashlib.sha256(url.encode()).hexdigest() + ".html"
    cache_file = CACHE_DIR / filename

    # Reuse previously downloaded HTML
    if cache_file.exists():
        print("Using cached film page")
        return cache_file.read_text(encoding="utf-8"), "CACHED"

    for attempt in range(3):

        try:
            response = session.get(url, timeout=30)

            if response.status_code == 429:
                wait = int(response.headers.get("Retry-After", 30))
                print(f"Rate limited. Waiting {wait} seconds.")
                time.sleep(wait)
                continue

            if response.status_code >= 500:
                print(f"Server error: {response.status_code}")
                time.sleep(2 ** (attempt + 1))
                continue

            response.raise_for_status()

            cache_file.write_text(
                response.text,
                encoding="utf-8"
            )

            return response.text, response.status_code

        except requests.RequestException as error:
            print(f"Attempt {attempt + 1} failed: {error}")

            if attempt < 2:
                time.sleep(2 ** (attempt + 1))

    return None, "FAILED"


# --------------------------------------------------
# EXTRACT INFOBOX DETAILS
# --------------------------------------------------

FIELD_LABELS = {
    "director": ["directed by", "director", "directors"],
    "runtime": ["running time", "runtime"],
    "genre": ["genre", "genres"],
    "country": ["country", "countries"],
    "language": ["language", "languages"],
    "release_date": ["release date", "release dates"],
    "distributor": ["distributed by", "distributor"],
    "budget": ["budget"],
    "box_office": ["box office", "gross"],
    "starring": ["starring", "cast", "cast members"]
}


def normalize_label(label):
    return " ".join(label.lower().replace("\xa0", " ").split())


def extract_film_details(html, film_title, article_url):

    soup = BeautifulSoup(html, "lxml")

    details = {
        "film_title": film_title,
        "article_url": article_url,
        "director": "",
        "runtime": "",
        "genre": "",
        "country": "",
        "language": "",
        "release_date": "",
        "distributor": "",
        "budget": "",
        "box_office": "",
        "starring": "",
        "scrape_status": "success",
        "collected_at": datetime.now(timezone.utc).isoformat()
    }

    infobox = soup.find("table", class_="infobox")

    if infobox is None:
        details["scrape_status"] = "no_infobox"
        return details

    extracted = {field: [] for field in FIELD_LABELS}

    for row in infobox.find_all("tr"):

        cells = row.find_all(["th", "td"], recursive=False)

        if len(cells) < 2:
            continue

        label = normalize_label(
            cells[0].get_text(" ", strip=True)
        )

        value = cells[1].get_text(" ", strip=True)

        if not value:
            continue

        for field, possible_labels in FIELD_LABELS.items():

            if label in possible_labels:
                if value not in extracted[field]:
                    extracted[field].append(value)

    for field, values in extracted.items():
        details[field] = " | ".join(values)

    return details


# --------------------------------------------------
# SAVE COLLECTION LOG
# --------------------------------------------------

def save_log(url, status, details):

    log_entry = {
        "article_url": url,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "http_status": status,
        "budget_found": bool(details.get("budget", "").strip()),
        "box_office_found": bool(details.get("box_office", "").strip())
    }

    log_df = pd.DataFrame([log_entry])

    log_df.to_csv(
        LOG_FILE,
        mode="a",
        header=not LOG_FILE.exists(),
        index=False
    )


# --------------------------------------------------
# MAIN FUNCTION
# --------------------------------------------------

def main():

    if not INPUT_FILE.exists():
        print(f"Input file not found: {INPUT_FILE}")
        return

    films_df = pd.read_csv(INPUT_FILE)

    films_df = films_df.drop_duplicates(
        subset="article_url"
    )

    # Check scraping permissions before requests
    robots = check_robots()

    if robots is None:
        print("Stopping because robots.txt could not be checked.")
        return

    # Load previous progress
    results = {}

    if PARTIAL_FILE.exists():

        previous_df = pd.read_csv(PARTIAL_FILE)

        for record in previous_df.to_dict("records"):
            results[record["article_url"]] = record

    # Only skip successfully scraped films
    completed_urls = {
        url for url, record in results.items()
        if record.get("scrape_status") == "success"
    }

    print(f"\nTotal unique films: {len(films_df)}")
    print(f"Already completed: {len(completed_urls)}")

    processed = 0

    for _, film in films_df.iterrows():

        title = film["film_title"]
        url = film["article_url"]

        if url in completed_urls:
            continue

        print(f"\nProcessing: {title}")

        if not robots.can_fetch(HEADERS["User-Agent"], url):
            print("Disallowed by robots.txt. Skipping.")

            details = {
                "film_title": title,
                "article_url": url,
                "scrape_status": "robots_disallowed",
                "budget": "",
                "box_office": ""
            }

            results[url] = details
            save_log(url, "ROBOTS_DISALLOWED", details)
            processed += 1
            continue

        html, status = get_page(url)

        if html is None:

            details = {
                "film_title": title,
                "article_url": url,
                "scrape_status": "failed",
                "budget": "",
                "box_office": ""
            }

        else:
            details = extract_film_details(
                html,
                title,
                url
            )

        results[url] = details

        save_log(url, status, details)

        print(f"Budget found: {bool(details.get('budget', ''))}")
        print(f"Box office found: {bool(details.get('box_office', ''))}")

        processed += 1

        # Save progress every 50 processed films
        if processed % CHECKPOINT_INTERVAL == 0:

            pd.DataFrame(results.values()).to_csv(
                PARTIAL_FILE,
                index=False
            )

            print(f"\nCheckpoint saved: {len(results)} records")

        time.sleep(DELAY)

    # Final save
    final_df = pd.DataFrame(results.values())

    final_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # Also retain a progress copy
    final_df.to_csv(
        PARTIAL_FILE,
        index=False
    )

    print("\n========== SCRAPING SUMMARY ==========")
    print(f"Total records: {len(final_df)}")
    print(f"Successful: {(final_df['scrape_status'] == 'success').sum()}")
    print(f"Failed: {(final_df['scrape_status'] == 'failed').sum()}")
    print(f"Budget available: {final_df['budget'].fillna('').ne('').sum()}")
    print(f"Box office available: {final_df['box_office'].fillna('').ne('').sum()}")
    print(f"\nSaved dataset: {OUTPUT_FILE}")
    print(f"Collection log: {LOG_FILE}")


if __name__ == "__main__":
    main()
