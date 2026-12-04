
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "processed", "film_eda_ready.csv"
)

PREDICTIONS_PATH = os.path.join(
    BASE_DIR, "reports", "final_test_predictions.csv"
)

REPORT_DIR = os.path.join(BASE_DIR, "reports")
FIGURE_DIR = os.path.join(REPORT_DIR, "figures")

os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)

print("\n========== FILMHIT ERROR ANALYSIS ==========\n")


# ============================================================
# 2. LOAD DATA
# ============================================================

df = pd.read_csv(DATA_PATH)
predictions = pd.read_csv(PREDICTIONS_PATH)

# Support both possible language column names
if "language_clean" not in df.columns:
    if "language" in df.columns:
        df["language_clean"] = df["language"]
    else:
        df["language_clean"] = "Unknown"

# Check columns
required = [
    "film_title",
    "budget_amount",
    "runtime_minutes",
    "release_year",
    "genre_from_categories",
    "hit_label"
]

missing = [col for col in required if col not in df.columns]

if missing:
    raise ValueError(f"Missing dataset columns: {missing}")

prediction_required = [
    "film_title",
    "actual_label",
    "predicted_label",
    "predicted_probability"
]

missing_predictions = [
    col for col in prediction_required
    if col not in predictions.columns
]

if missing_predictions:
    raise ValueError(
        f"Missing prediction columns: {missing_predictions}"
    )


# ============================================================
# 3. MERGE TEST PREDICTIONS WITH ORIGINAL DATA
# ============================================================

# Use film title to connect prediction records with dataset.
# Validate that each test film has one matching dataset record.

if df["film_title"].duplicated().any():
    raise ValueError(
        "Duplicate film titles found in dataset. "
        "Use article_url as the merge key instead."
    )

analysis_df = predictions.merge(
    df,
    on="film_title",
    how="left",
    suffixes=("_prediction", "_data"),
    validate="one_to_one"
)

if analysis_df["budget_amount"].isna().all():
    raise ValueError(
        "Could not match test predictions to the dataset. "
        "Check film titles."
    )

analysis_df["actual_label"] = pd.to_numeric(
    analysis_df["actual_label"], errors="coerce"
)

analysis_df["predicted_label"] = pd.to_numeric(
    analysis_df["predicted_label"], errors="coerce"
)

analysis_df["predicted_probability"] = pd.to_numeric(
    analysis_df["predicted_probability"], errors="coerce"
)

analysis_df["budget_amount"] = pd.to_numeric(
    analysis_df["budget_amount"], errors="coerce"
)

analysis_df["runtime_minutes"] = pd.to_numeric(
    analysis_df["runtime_minutes"], errors="coerce"
)

analysis_df["release_year"] = pd.to_numeric(
    analysis_df["release_year"], errors="coerce"
)

analysis_df = analysis_df.dropna(
    subset=[
        "actual_label",
        "predicted_label",
        "predicted_probability"
    ]
).copy()

analysis_df["actual_label"] = analysis_df["actual_label"].astype(int)
analysis_df["predicted_label"] = analysis_df["predicted_label"].astype(int)


# ============================================================
# 4. IDENTIFY PREDICTION TYPES
# ============================================================

def classify_prediction(row):

    actual = row["actual_label"]
    predicted = row["predicted_label"]

    if actual == 1 and predicted == 1:
        return "True Hit"

    elif actual == 0 and predicted == 0:
        return "True Flop"

    elif actual == 1 and predicted == 0:
        return "Missed Hit"

    else:
        return "False Hit"


analysis_df["prediction_type"] = analysis_df.apply(
    classify_prediction,
    axis=1
)

print("========== PREDICTION SUMMARY ==========")

print(
    analysis_df["prediction_type"]
    .value_counts()
    .reindex(
        ["True Hit", "True Flop", "Missed Hit", "False Hit"],
        fill_value=0
    )
)


# ============================================================
# 5. ANALYSE MISSED HITS
# ============================================================

missed_hits = analysis_df[
    analysis_df["prediction_type"] == "Missed Hit"
].copy()

print("\n========== MISSED HIT FILMS ==========")

if len(missed_hits) > 0:

    missed_columns = [
        "film_title",
        "release_year",
        "budget_amount",
        "runtime_minutes",
        "genre_from_categories",
        "language_clean",
        "predicted_probability"
    ]

    print(
        missed_hits[missed_columns]
        .sort_values("predicted_probability")
        .to_string(index=False)
    )

else:
    print("No missed Hits found.")


# ============================================================
# 6. ANALYSE CORRECTLY IDENTIFIED HITS
# ============================================================

true_hits = analysis_df[
    analysis_df["prediction_type"] == "True Hit"
].copy()

print("\n========== CORRECTLY IDENTIFIED HITS ==========")

if len(true_hits) > 0:

    print(
        true_hits[
            [
                "film_title",
                "release_year",
                "budget_amount",
                "runtime_minutes",
                "predicted_probability"
            ]
        ]
        .sort_values("predicted_probability", ascending=False)
        .to_string(index=False)
    )


# ============================================================
# 7. PROBABILITY DISTRIBUTION ANALYSIS
# ============================================================

print("\n========== PROBABILITY DISTRIBUTION ==========")

print(
    analysis_df.groupby("actual_label")[
        "predicted_probability"
    ].describe().round(4)
)

print("\nMean predicted probability by actual class:")

print(
    analysis_df.groupby("actual_label")[
        "predicted_probability"
    ].mean().round(4)
)


# ============================================================
# 8. FEATURE COMPARISON
# ============================================================

print("\n========== FEATURE COMPARISON ==========")

feature_columns = [
    "budget_amount",
    "runtime_minutes",
    "release_year"
]

for feature in feature_columns:

    print(f"\n{feature}:")

    print(
        analysis_df.groupby("prediction_type")[feature]
        .agg(["count", "median", "mean"])
        .round(2)
    )


# ============================================================
# 9. GENRE ANALYSIS OF MISSED HITS
# ============================================================

print("\n========== MISSED HIT GENRE ANALYSIS ==========")

genre_counts = {}

for genres in missed_hits["genre_from_categories"].dropna():

    for genre in str(genres).split(";"):

        genre = genre.strip()

        if genre:
            genre_counts[genre] = genre_counts.get(genre, 0) + 1

if genre_counts:

    genre_summary = pd.DataFrame(
        list(genre_counts.items()),
        columns=["genre", "missed_hit_count"]
    ).sort_values(
        "missed_hit_count",
        ascending=False
    )

    print(genre_summary.to_string(index=False))

    genre_summary.to_csv(
        os.path.join(REPORT_DIR, "missed_hit_genres.csv"),
        index=False
    )

else:
    print("No genre information available.")


# ============================================================
# 10. YEAR-WISE ERROR ANALYSIS
# ============================================================

print("\n========== YEAR-WISE ERROR ANALYSIS ==========")

year_summary = analysis_df.groupby("release_year").agg(
    total_films=("film_title", "count"),
    actual_hits=("actual_label", "sum"),
    predicted_hits=("predicted_label", "sum"),
    missed_hits=(
        "prediction_type",
        lambda x: (x == "Missed Hit").sum()
    ),
    false_hits=(
        "prediction_type",
        lambda x: (x == "False Hit").sum()
    )
).reset_index()

print(year_summary.to_string(index=False))

year_summary.to_csv(
    os.path.join(REPORT_DIR, "year_wise_error_analysis.csv"),
    index=False
)


# ============================================================
# 11. SAVE COMPLETE ERROR ANALYSIS
# ============================================================

analysis_path = os.path.join(
    REPORT_DIR,
    "complete_error_analysis.csv"
)

analysis_df.to_csv(
    analysis_path,
    index=False
)


# ============================================================
# 12. VISUALIZATION 1: PROBABILITY DISTRIBUTION
# ============================================================

plt.figure(figsize=(9, 6))

for label, name in [(0, "Actual Flop"), (1, "Actual Hit")]:

    values = analysis_df.loc[
        analysis_df["actual_label"] == label,
        "predicted_probability"
    ]

    plt.hist(
        values,
        bins=10,
        alpha=0.6,
        label=name
    )

plt.axvline(
    0.45,
    linestyle="--",
    label="Classification threshold (0.45)"
)

plt.xlabel("Predicted Hit Probability")
plt.ylabel("Number of Films")
plt.title("Predicted Probability Distribution by Actual Class")
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_DIR, "07_test_probability_distribution.png"),
    dpi=300
)

plt.close()


# ============================================================
# 13. VISUALIZATION 2: PREDICTION TYPE DISTRIBUTION
# ============================================================

type_counts = analysis_df["prediction_type"].value_counts()

plt.figure(figsize=(9, 6))

type_counts.plot(kind="bar")

plt.xlabel("Prediction Type")
plt.ylabel("Number of Films")
plt.title("Test Set Prediction Error Distribution")
plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_DIR, "08_prediction_error_distribution.png"),
    dpi=300
)

plt.close()


# ============================================================
# 14. VISUALIZATION 3: BUDGET COMPARISON
# ============================================================

budget_data = analysis_df.dropna(
    subset=["budget_amount"]
)

if not budget_data.empty:

    plt.figure(figsize=(10, 6))

    budget_data.boxplot(
        column="budget_amount",
        by="prediction_type",
        grid=False
    )

    plt.title("Budget Distribution by Prediction Type")
    plt.suptitle("")
    plt.xlabel("Prediction Type")
    plt.ylabel("Production Budget (USD)")
    plt.xticks(rotation=20)
    plt.tight_layout()

    plt.savefig(
        os.path.join(FIGURE_DIR, "09_budget_by_prediction_type.png"),
        dpi=300
    )

    plt.close()


# ============================================================
# 15. FINAL SUMMARY
# ============================================================

print("\n========== ERROR ANALYSIS SUMMARY ==========")

print("Total test films:", len(analysis_df))
print("Missed Hits:", len(missed_hits))
print("Correctly identified Hits:", len(true_hits))

print(
    "Average probability of missed Hits:",
    round(missed_hits["predicted_probability"].mean(), 4)
    if len(missed_hits) else "N/A"
)

print(
    "Average probability of correctly identified Hits:",
    round(true_hits["predicted_probability"].mean(), 4)
    if len(true_hits) else "N/A"
)

print("\n========== SAVED FILES ==========")

print("Complete analysis:", analysis_path)

print(
    "Missed Hit genres:",
    os.path.join(REPORT_DIR, "missed_hit_genres.csv")
)

print(
    "Year-wise analysis:",
    os.path.join(REPORT_DIR, "year_wise_error_analysis.csv")
)

print("\nGenerated visualizations:")
print("07_test_probability_distribution.png")
print("08_prediction_error_distribution.png")
print("09_budget_by_prediction_type.png")

print("\n========== COMPLETED ==========")
