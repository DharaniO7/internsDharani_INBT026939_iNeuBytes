
import pandas as pd
import hashlib
import re
from pathlib import Path
from bs4 import BeautifulSoup

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "raw" / "film_details.csv"
CACHE_DIR = BASE_DIR / "scraping" / "cache" / "film_pages"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "film_genre_enriched.csv"

# Map category keywords to standardized genre labels.
GENRE_KEYWORDS = {
    "science fiction": "Science Fiction",
    "sci-fi": "Science Fiction",
    "psychological thriller": "Psychological Thriller",
    "romantic comedy": "Romantic Comedy",
    "romantic drama": "Romantic Drama",
    "crime drama": "Crime Drama",
    "musical drama": "Musical Drama",
    "romantic musical": "Romantic Musical",
    "documentary": "Documentary",
    "comedy": "Comedy",
    "drama": "Drama",
    "thriller": "Thriller",
    "horror": "Horror",
    "action": "Action",
    "adventure": "Adventure",
    "fantasy": "Fantasy",
    "animation": "Animation",
    "animated": "Animation",
    "romance": "Romance",
    "musical": "Musical",
    "crime": "Crime",
    "mystery": "Mystery",
    "western": "Western",
    "war": "War",
    "biographical": "Biography",
    "biopic": "Biography",
    "family": "Family",
    "children's": "Children's",
    "sports": "Sports",
    "dance": "Dance",
    "buddy cop": "Buddy Cop",
    "film noir": "Film Noir",
    "superhero": "Superhero"
}


def extract_categories(html):
    soup = BeautifulSoup(html, "lxml")

    category_links = soup.select(
        "#mw-normal-catlinks ul li a"
    )

    return [
        link.get_text(" ", strip=True)
        for link in category_links
    ]


def extract_genres(categories):
    found_genres = set()

    for category in categories:

        category_lower = category.lower()

        # Ignore categories that aren't film-category descriptions.
        if "film" not in category_lower:
            continue

        for keyword, genre in GENRE_KEYWORDS.items():

            pattern = r"\b" + re.escape(keyword) + r"\b"

            if re.search(pattern, category_lower):
                found_genres.add(genre)

    return sorted(found_genres)


def main():

    df = pd.read_csv(DATA_FILE)

    genre_results = []
    category_results = []

    for index, film in df.iterrows():

        url = film["article_url"]

        filename = hashlib.sha256(
            url.encode()
        ).hexdigest() + ".html"

        cache_file = CACHE_DIR / filename

        print(
            f"[{index + 1}/{len(df)}] "
            f"Processing: {film['film_title']}"
        )

        if not cache_file.exists():
            categories = []
        else:
            html = cache_file.read_text(
                encoding="utf-8"
            )

            categories = extract_categories(html)

        genres = extract_genres(categories)

        genre_results.append("; ".join(genres))
        category_results.append("; ".join(categories))

    df["genre_from_categories"] = genre_results
    df["wikipedia_categories"] = category_results

    df.to_csv(OUTPUT_FILE, index=False)

    print("\n========== GENRE EXTRACTION SUMMARY ==========")

    available = df["genre_from_categories"].ne("").sum()

    print("Total films:", len(df))
    print("Films with extracted genres:", available)
    print("Films without genres:", len(df) - available)

    print("\nMost common genres:")

    genre_counts = (
        df["genre_from_categories"]
        .str.split("; ")
        .explode()
        .value_counts()
    )

    print(genre_counts.head(20))

    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
