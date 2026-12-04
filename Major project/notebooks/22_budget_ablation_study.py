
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

print("\n========== BUDGET ABLATION STUDY ==========\n")


# ============================================================
# 2. LOAD AND PREPARE DATA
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
    "budget_amount",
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
    "budget_amount",
    "runtime_minutes",
    "release_year",
    "hit_label"
]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(
    subset=["budget_amount", "release_year", "hit_label"]
).copy()

df = df[
    (df["budget_amount"] > 0) &
    (df["hit_label"].isin([0, 1]))
].copy()

df["hit_label"] = df["hit_label"].astype(int)

df["budget_log"] = np.log1p(df["budget_amount"])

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

y_train = train_df["hit_label"].to_numpy()
y_validation = validation_df["hit_label"].to_numpy()

if len(train_df) == 0 or len(validation_df) == 0:
    raise ValueError("Training or validation dataset is empty.")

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
# 5. COMMON MODEL TRAINING FUNCTION
# ============================================================

def run_experiment(include_budget):

    print("\n------------------------------------------")

    if include_budget:
        model_name = "With Budget"
        numeric_features = [
            "budget_log",
            "runtime_minutes",
            "release_year"
        ]
    else:
        model_name = "Without Budget"
        numeric_features = [
            "runtime_minutes",
            "release_year"
        ]

    print("Experiment:", model_name)

    # --------------------------------------------------------
    # NUMERIC FEATURES
    # --------------------------------------------------------

    X_train_numeric = train_df[numeric_features].copy()
    X_validation_numeric = validation_df[numeric_features].copy()

    numeric_imputer = SimpleImputer(strategy="median")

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
    # GENRE FEATURES
    # --------------------------------------------------------

    genre_encoder = MultiLabelBinarizer(
        sparse_output=True
    )

    X_train_genres = genre_encoder.fit_transform(
        train_genres
    )

    X_validation_genres = genre_encoder.transform(
        validation_genres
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
    # COMBINE FEATURES
    # --------------------------------------------------------

    X_train = hstack([
        csr_matrix(X_train_numeric),
        X_train_genres,
        X_train_language
    ]).tocsr()

    X_validation = hstack([
        csr_matrix(X_validation_numeric),
        X_validation_genres,
        X_validation_language
    ]).tocsr()

    print("Training shape:", X_train.shape)
    print("Validation shape:", X_validation.shape)

    # --------------------------------------------------------
    # TRAIN MODEL
    # --------------------------------------------------------

    model = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    )

    model.fit(X_train, y_train)

    # --------------------------------------------------------
    # VALIDATION PREDICTIONS
    # --------------------------------------------------------

    probabilities = model.predict_proba(
        X_validation
    )[:, 1]

    # Compare both models at the same thresholds
    results = []

    for threshold in [0.35, 0.45, 0.50]:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        results.append({
            "model": model_name,
            "threshold": threshold,
            "accuracy": accuracy_score(
                y_validation, predictions
            ),
            "precision": precision_score(
                y_validation, predictions,
                zero_division=0
            ),
            "recall": recall_score(
                y_validation, predictions,
                zero_division=0
            ),
            "f1_score": f1_score(
                y_validation, predictions,
                zero_division=0
            ),
            "balanced_accuracy": balanced_accuracy_score(
                y_validation, predictions
            ),
            "roc_auc": roc_auc_score(
                y_validation, probabilities
            )
        })

    return results, probabilities


# ============================================================
# 6. RUN BOTH EXPERIMENTS
# ============================================================

results_with_budget, probabilities_with_budget = (
    run_experiment(include_budget=True)
)

results_without_budget, probabilities_without_budget = (
    run_experiment(include_budget=False)
)

all_results = (
    results_with_budget + results_without_budget
)

results_df = pd.DataFrame(all_results)


# ============================================================
# 7. DISPLAY COMPARISON
# ============================================================

print("\n========== BUDGET ABLATION RESULTS ==========")

print(
    results_df.round(4).to_string(index=False)
)


# ============================================================
# 8. ROC-AUC COMPARISON
# ============================================================

auc_with_budget = results_with_budget[0]["roc_auc"]
auc_without_budget = results_without_budget[0]["roc_auc"]

print("\n========== ROC-AUC COMPARISON ==========")

print(f"With Budget:    {auc_with_budget:.4f}")
print(f"Without Budget: {auc_without_budget:.4f}")

difference = auc_with_budget - auc_without_budget

print(f"ROC-AUC Difference: {difference:+.4f}")

if difference > 0:
    print("Budget improved validation ROC-AUC.")
elif difference < 0:
    print("Removing budget improved validation ROC-AUC.")
else:
    print("Both models have equal validation ROC-AUC.")


# ============================================================
# 9. SAVE RESULTS
# ============================================================

results_path = os.path.join(
    REPORT_DIR,
    "budget_ablation_results.csv"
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
    "probability_with_budget": probabilities_with_budget,
    "probability_without_budget": probabilities_without_budget
})

prediction_path = os.path.join(
    REPORT_DIR,
    "budget_ablation_predictions.csv"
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
