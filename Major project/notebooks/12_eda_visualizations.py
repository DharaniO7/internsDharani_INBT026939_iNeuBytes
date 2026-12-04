
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "film_eda_ready.csv"
)

FIGURE_DIR = BASE_DIR / "reports" / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT_FILE)

# --------------------------------------------------
# BASIC DATA PREPARATION
# --------------------------------------------------

df["budget_amount"] = pd.to_numeric(
    df["budget_amount"], errors="coerce"
)

df["box_office_amount"] = pd.to_numeric(
    df["box_office_amount"], errors="coerce"
)

df["revenue_ratio"] = pd.to_numeric(
    df["revenue_ratio"], errors="coerce"
)

df["runtime_minutes"] = pd.to_numeric(
    df["runtime_minutes"], errors="coerce"
)

df["release_year"] = pd.to_numeric(
    df["release_year"], errors="coerce"
)

df = df[df["hit_status"].isin(["Hit", "Flop"])].copy()

print("\n========== EDA SUMMARY ==========")
print("Total films:", len(df))
print("\nHit/Flop distribution:")
print(df["hit_status"].value_counts())

# --------------------------------------------------
# 1. HIT VS FLOP DISTRIBUTION
# --------------------------------------------------

counts = df["hit_status"].value_counts()

plt.figure(figsize=(7, 5))
plt.bar(counts.index, counts.values)

plt.title("Distribution of Hit and Flop Films")
plt.xlabel("Film Performance")
plt.ylabel("Number of Films")

for i, value in enumerate(counts.values):
    plt.text(i, value + 2, str(value), ha="center")

plt.tight_layout()
plt.savefig(FIGURE_DIR / "01_hit_flop_distribution.png", dpi=300)
plt.close()

# --------------------------------------------------
# 2. BUDGET DISTRIBUTION BY HIT/FLOP
# --------------------------------------------------

budget_data = df[
    (df["budget_amount"] > 0)
    & df["budget_amount"].notna()
]

hit_budgets = budget_data.loc[
    budget_data["hit_status"] == "Hit",
    "budget_amount"
]

flop_budgets = budget_data.loc[
    budget_data["hit_status"] == "Flop",
    "budget_amount"
]

plt.figure(figsize=(8, 5))
plt.boxplot(
    [flop_budgets, hit_budgets],
    tick_labels=["Flop", "Hit"]
)

plt.yscale("log")
plt.title("Production Budget by Film Performance")
plt.xlabel("Film Performance")
plt.ylabel("Production Budget (USD, log scale)")

plt.tight_layout()
plt.savefig(FIGURE_DIR / "02_budget_by_performance.png", dpi=300)
plt.close()

# --------------------------------------------------
# 3. BUDGET VS BOX-OFFICE REVENUE
# --------------------------------------------------

financial = df[
    (df["budget_amount"] > 0)
    & (df["box_office_amount"] > 0)
].copy()

plt.figure(figsize=(8, 6))

for status in ["Flop", "Hit"]:
    subset = financial[
        financial["hit_status"] == status
    ]

    plt.scatter(
        subset["budget_amount"],
        subset["box_office_amount"],
        label=status,
        alpha=0.7
    )

plt.xscale("log")
plt.yscale("log")

plt.xlabel("Production Budget (USD, log scale)")
plt.ylabel("Box Office (USD, log scale)")
plt.title("Production Budget vs Box Office Revenue")
plt.legend()
plt.tight_layout()

plt.savefig(FIGURE_DIR / "03_budget_vs_boxoffice.png", dpi=300)
plt.close()

# --------------------------------------------------
# 4. GENRE-WISE HIT PERCENTAGE
# --------------------------------------------------

genre_records = []

for _, row in df.iterrows():

    raw_genres = row.get("genre_from_categories", "")

    if pd.isna(raw_genres):
        continue

    genres = [
        genre.strip()
        for genre in str(raw_genres).split(";")
        if genre.strip()
    ]

    for genre in set(genres):
        genre_records.append({
            "genre": genre,
            "hit_status": row["hit_status"]
        })

genre_df = pd.DataFrame(genre_records)

genre_summary = (
    genre_df.groupby("genre")
    .agg(
        film_count=("hit_status", "size"),
        hit_count=("hit_status", lambda x: (x == "Hit").sum())
    )
    .reset_index()
)

genre_summary["hit_percentage"] = (
    genre_summary["hit_count"]
    / genre_summary["film_count"]
    * 100
)

# Only display genres represented by at least 10 films
genre_summary = genre_summary[
    genre_summary["film_count"] >= 10
].sort_values("hit_percentage", ascending=False)

genre_summary.to_csv(
    BASE_DIR / "reports" / "genre_performance_summary.csv",
    index=False
)

plt.figure(figsize=(10, 7))

plt.barh(
    genre_summary["genre"],
    genre_summary["hit_percentage"]
)

plt.xlabel("Hit Films (%)")
plt.ylabel("Genre")
plt.title("Genre-wise Hit Percentage (Minimum 10 Films)")
plt.xlim(0, 100)
plt.gca().invert_yaxis()

plt.tight_layout()
plt.savefig(FIGURE_DIR / "04_genre_hit_percentage.png", dpi=300)
plt.close()

# --------------------------------------------------
# 5. YEAR-WISE HIT PERCENTAGE
# --------------------------------------------------

year_summary = (
    df.groupby("release_year")
    .agg(
        total_films=("hit_status", "size"),
        hit_count=("hit_status", lambda x: (x == "Hit").sum())
    )
    .reset_index()
)

year_summary["hit_percentage"] = (
    year_summary["hit_count"]
    / year_summary["total_films"]
    * 100
)

plt.figure(figsize=(10, 5))

plt.plot(
    year_summary["release_year"],
    year_summary["hit_percentage"],
    marker="o"
)

plt.xlabel("Sampled Film-List Year")
plt.ylabel("Hit Films (%)")
plt.title("Year-wise Hit Percentage")
plt.xticks(year_summary["release_year"], rotation=45)
plt.ylim(0, 100)
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(FIGURE_DIR / "05_year_wise_hit_percentage.png", dpi=300)
plt.close()

# Save year summary
year_summary.to_csv(
    BASE_DIR / "reports" / "year_performance_summary.csv",
    index=False
)

# --------------------------------------------------
# 6. RUNTIME DISTRIBUTION
# --------------------------------------------------

runtime_data = df[df["runtime_minutes"].notna()]

plt.figure(figsize=(8, 5))

for status in ["Flop", "Hit"]:
    subset = runtime_data.loc[
        runtime_data["hit_status"] == status,
        "runtime_minutes"
    ]

    plt.hist(
        subset,
        bins=15,
        alpha=0.6,
        label=status
    )

plt.xlabel("Runtime (minutes)")
plt.ylabel("Number of Films")
plt.title("Runtime Distribution by Film Performance")
plt.legend()

plt.tight_layout()
plt.savefig(FIGURE_DIR / "06_runtime_distribution.png", dpi=300)
plt.close()

# --------------------------------------------------
# FINAL REPORT
# --------------------------------------------------

print("\n========== GENRE PERFORMANCE ==========")
print(genre_summary.to_string(index=False))

print("\n========== YEAR PERFORMANCE ==========")
print(year_summary.to_string(index=False))

print("\n========== KEY STATISTICS ==========")

print("\nMedian budget by performance:")
print(
    df.groupby("hit_status")["budget_amount"].median()
)

print("\nMedian runtime by performance:")
print(
    df.groupby("hit_status")["runtime_minutes"].median()
)

print("\nAll visualizations saved in:")
print(FIGURE_DIR)

print("\n========== EDA COMPLETED ==========")
