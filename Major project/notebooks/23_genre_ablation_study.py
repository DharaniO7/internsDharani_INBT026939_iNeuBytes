
import os
import warnings
import numpy as np
import pandas as pd

from scipy.sparse import hstack, csr_matrix

from sklearn.preprocessing import (
    MultiLabelBinarizer,
    StandardScaler,
    OneHotEncoder
)

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score
)

warnings.filterwarnings("ignore")


# ============================================================
# 1. PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "processed", "film_eda_ready.csv"
)

REPORT_DIR = os.path.join(BASE_DIR, "reports")

os.makedirs(REPORT_DIR, exist_ok=True)

print("\n========== GENRE ABLATION STUDY ==========\n")


# ============================================================
# 2. LOAD DATA
# ============================================================

df = pd.read_csv(DATA_PATH)

# Support both language column names
if "language_clean" not in df.columns:
    if "language" in df.columns:
        df["language_clean"] = df["language"]
    else:
        df["language_clean"] = "Unknown"

required_columns = [
    "film_title",
    "runtime_minutes",
    "release_year",
    "language_clean",
    "genre_from_categories",
    "hit_label"
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(f"Missing columns: {missing}")

for col in [
    "runtime_minutes",
    "release_year",
    "hit_label"
]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(
    subset=["release_year", "hit_label"]
).copy()

df = df[
    df["hit_label"].isin([0, 1])
].copy()

df["hit_label"] = df["hit_label"].astype(int)

df["language_clean"] = (
    df["language_clean"]
    .fillna("Unknown")
    .astype(str)
    .str.strip()
    .replace("", "Unknown")
)


# ============================================================
# 3. TIME-BASED SPLIT
# ============================================================

train_df = df[
    df["release_year"] <= 2018
].reset_index(drop=True)

validation_df = df[
    (df["release_year"] >= 2019) &
    (df["release_year"] <= 2021)
].reset_index(drop=True)

if train_df.empty or validation_df.empty:
    raise ValueError("Training or validation dataset is empty.")

y_train = train_df["hit_label"].to_numpy()
y_validation = validation_df["hit_label"].to_numpy()

print("========== DATASET ==========")
print("Total films:", len(df))
print("Training films:", len(train_df))
print("Validation films:", len(validation_df))

print("\nTraining class distribution:")
print(pd.Series(y_train).value_counts().sort_index())

print("\nValidation class distribution:")
print(pd.Series(y_validation).value_counts().sort_index())


# ============================================================
# 4. GENRE EXTRACTION
# ============================================================

def extract_genres(value):

    if pd.isna(value):
        return []

    return [
        genre.strip()
        for genre in str(value).split(";")
        if genre.strip()
    ]


train_genres = (
    train_df["genre_from_categories"]
    .apply(extract_genres)
    .tolist()
)

validation_genres = (
    validation_df["genre_from_categories"]
    .apply(extract_genres)
    .tolist()
)


# ============================================================
# 5. COMMON EXPERIMENT FUNCTION
# ============================================================

def run_experiment(include_genre):

    print("\n------------------------------------------")

    if include_genre:
        model_name = "With Genre"
    else:
        model_name = "Without Genre"

    print("Experiment:", model_name)

    # --------------------------------------------------------
    # NUMERIC FEATURES
    # --------------------------------------------------------

    numeric_features = [
        "runtime_minutes",
        "release_year"
    ]

    X_train_numeric = train_df[
        numeric_features
    ].copy()

    X_validation_numeric = validation_df[
        numeric_features
    ].copy()

    numeric_imputer = SimpleImputer(
        strategy="median"
    )

    X_train_numeric = numeric_imputer.fit_transform(
        X_train_numeric
    )

    X_validation_numeric = numeric_imputer.transform(
        X_validation_numeric
    )

    scaler = StandardScaler()

    X_train_numeric = scaler.fit_transform(
        X_train_numeric
    )

    X_validation_numeric = scaler.transform(
        X_validation_numeric
    )

    # --------------------------------------------------------
    # LANGUAGE FEATURES
    # --------------------------------------------------------

    language_imputer = SimpleImputer(
        strategy="constant",
        fill_value="Unknown"
    )

    X_train_language = language_imputer.fit_transform(
        train_df[["language_clean"]]
    )

    X_validation_language = language_imputer.transform(
        validation_df[["language_clean"]]
    )

    language_encoder = OneHotEncoder(
        handle_unknown="ignore",
        min_frequency=3
    )

    X_train_language = language_encoder.fit_transform(
        X_train_language
    )

    X_validation_language = language_encoder.transform(
        X_validation_language
    )

    # --------------------------------------------------------
    # COMBINE BASE FEATURES
    # --------------------------------------------------------

    train_matrices = [
        csr_matrix(X_train_numeric),
        X_train_language
    ]

    validation_matrices = [
        csr_matrix(X_validation_numeric),
        X_validation_language
    ]

    # --------------------------------------------------------
    # ADD GENRE FEATURES ONLY FOR MODEL A
    # --------------------------------------------------------

    if include_genre:

        genre_encoder = MultiLabelBinarizer(
            sparse_output=True
        )

        X_train_genres = genre_encoder.fit_transform(
            train_genres
        )

        X_validation_genres = genre_encoder.transform(
            validation_genres
        )

        train_matrices.append(X_train_genres)
        validation_matrices.append(X_validation_genres)

        print(
            "Number of genre features:",
            len(genre_encoder.classes_)
        )

    else:

        print("Number of genre features: 0")

    # --------------------------------------------------------
    # FINAL FEATURE MATRICES
    # --------------------------------------------------------

    X_train = hstack(
        train_matrices
    ).tocsr()

    X_validation = hstack(
        validation_matrices
    ).tocsr()

    print("Training shape:", X_train.shape)
    print("Validation shape:", X_validation.shape)

    # --------------------------------------------------------
    # TRAIN LOGISTIC REGRESSION
    # --------------------------------------------------------

    model = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    )

    model.fit(
        X_train,
        y_train
    )

    # --------------------------------------------------------
    # VALIDATION PROBABILITIES
    # --------------------------------------------------------

    probabilities = model.predict_proba(
        X_validation
    )[:, 1]

    # --------------------------------------------------------
    # METRICS AT DIFFERENT THRESHOLDS
    # --------------------------------------------------------

    results = []

    for threshold in [0.35, 0.45, 0.50]:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        results.append({
            "model": model_name,
            "threshold": threshold,
            "accuracy": accuracy_score(
                y_validation,
                predictions
            ),
            "precision": precision_score(
                y_validation,
                predictions,
                zero_division=0
            ),
            "recall": recall_score(
                y_validation,
                predictions,
                zero_division=0
            ),
            "f1_score": f1_score(
                y_validation,
                predictions,
                zero_division=0
            ),
            "balanced_accuracy": balanced_accuracy_score(
                y_validation,
                predictions
            ),
            "roc_auc": roc_auc_score(
                y_validation,
                probabilities
            )
        })

    return results, probabilities


# ============================================================
# 6. RUN BOTH EXPERIMENTS
# ============================================================

results_with_genre, probabilities_with_genre = (
    run_experiment(include_genre=True)
)

results_without_genre, probabilities_without_genre = (
    run_experiment(include_genre=False)
)

all_results = (
    results_with_genre +
    results_without_genre
)

results_df = pd.DataFrame(all_results)


# ============================================================
# 7. DISPLAY COMPARISON
# ============================================================

print("\n========== GENRE ABLATION RESULTS ==========")

print(
    results_df.round(4).to_string(index=False)
)


# ============================================================
# 8. ROC-AUC COMPARISON
# ============================================================

auc_with_genre = results_with_genre[0]["roc_auc"]
auc_without_genre = results_without_genre[0]["roc_auc"]

print("\n========== ROC-AUC COMPARISON ==========")

print(f"With Genre:    {auc_with_genre:.4f}")
print(f"Without Genre: {auc_without_genre:.4f}")

difference = auc_with_genre - auc_without_genre

print(f"ROC-AUC Difference: {difference:+.4f}")

if difference > 0:
    print("Genre features improved validation ROC-AUC.")

elif difference < 0:
    print("Removing genre improved validation ROC-AUC.")

else:
    print("Both models have equal validation ROC-AUC.")


# ============================================================
# 9. SAVE METRICS
# ============================================================

results_path = os.path.join(
    REPORT_DIR,
    "genre_ablation_results.csv"
)

results_df.to_csv(
    results_path,
    index=False
)


# ============================================================
# 10. SAVE VALIDATION PREDICTIONS
# ============================================================

prediction_comparison = pd.DataFrame({
    "film_title": validation_df["film_title"],
    "actual_label": y_validation,
    "probability_with_genre": probabilities_with_genre,
    "probability_without_genre": probabilities_without_genre
})

prediction_path = os.path.join(
    REPORT_DIR,
    "genre_ablation_predictions.csv"
)

prediction_comparison.to_csv(
    prediction_path,
    index=False
)


# ============================================================
# 11. COMPLETION
# ============================================================

print("\n========== SAVED FILES ==========")
print("Metrics:", results_path)
print("Predictions:", prediction_path)

print("\n========== COMPLETED ==========")
