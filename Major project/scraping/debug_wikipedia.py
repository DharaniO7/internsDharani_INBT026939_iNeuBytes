
from pathlib import Path
from bs4 import BeautifulSoup

# Load the cached Wikipedia HTML page
cache_file = Path(
    "scraping/cache/List_of_American_films_of_2015.html"
)

html = cache_file.read_text(encoding="utf-8")
soup = BeautifulSoup(html, "lxml")

# Inspect all Wikipedia tables
for table_number, table in enumerate(
    soup.select("table.wikitable"), start=1
):
    print("\n" + "=" * 70)
    print(f"TABLE {table_number}")

    rows = table.find_all("tr")

    # Display the first 10 rows
    for row_number, row in enumerate(rows[:10], start=1):
        cells = row.find_all(["th", "td"], recursive=False)

        print(f"\nROW {row_number}")

        for cell_number, cell in enumerate(cells):
            cell_text = cell.get_text(" ", strip=True)

            links = [
                (
                    link.get_text(" ", strip=True),
                    link.get("href")
                )
                for link in cell.find_all("a", href=True)
            ]

            print(f"  CELL {cell_number}: {cell_text}")
            print(f"    LINKS: {links}")
