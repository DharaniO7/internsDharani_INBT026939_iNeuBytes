
import os
import warnings
import joblib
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
    roc_auc_score,
    confusion_matrix,
    classification_report
)

warnings.filterwarnings("ignore")


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "processed", "film_eda_ready.csv"
)

MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

MODEL_PATH = os.path.join(
    MODEL_DIR, "filmhit_logistic_regression_final.joblib"
)

METRICS_PATH = os.path.join(
    REPORT_DIR, "final_model_metrics.csv"
)

PREDICTIONS_PATH = os.path.join(
    REPORT_DIR, "final_model_predictions.csv"
)

THRESHOLD = 0.50

print("\n========== FILMHIT FINAL MODEL TRAINING ==========\n")


# ============================================================
# 2. LOAD AND VALIDATE DATA
# ============================================================

df = pd.read_csv(DATA_PATH)

# Ensure language column exists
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

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

for col in [
    "runtime_minutes",
    "release_year",
    "hit_label"
]:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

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

print("Total eligible films:", len(df))


# ============================================================
# 3. TIME-BASED TRAIN-TEST SPLIT
# ============================================================

# Train: 2010-2021
# Test: 2022-2024

train_df = df[
    df["release_year"] <= 2021
].reset_index(drop=True)

test_df = df[
    df["release_year"] >= 2022
].reset_index(drop=True)

if train_df.empty or test_df.empty:
    raise ValueError(
        "Training or test dataset is empty. Check year values."
    )

y_train = train_df["hit_label"].to_numpy()
y_test = test_df["hit_label"].to_numpy()

if len(np.unique(y_train)) < 2:
    raise ValueError("Training data must contain both classes.")

if len(np.unique(y_test)) < 2:
    raise ValueError("Test data must contain both classes for ROC-AUC.")

print("\n========== DATASET SPLIT ==========")

print("Training films:", len(train_df))
print("Test films:", len(test_df))

print("\nTraining class distribution:")
print(pd.Series(y_train).value_counts().sort_index())

print("\nTest class distribution:")
print(pd.Series(y_test).value_counts().sort_index())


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

test_genres = (
    test_df["genre_from_categories"]
    .apply(extract_genres)
    .tolist()
)


# ============================================================
# 5. NUMERIC FEATURE PREPROCESSING
# ============================================================

numeric_features = [
    "runtime_minutes",
    "release_year"
]

X_train_numeric = train_df[
    numeric_features
].copy()

X_test_numeric = test_df[
    numeric_features
].copy()

numeric_imputer = SimpleImputer(
    strategy="median"
)

X_train_numeric = numeric_imputer.fit_transform(
    X_train_numeric
)

X_test_numeric = numeric_imputer.transform(
    X_test_numeric
)

scaler = StandardScaler()

X_train_numeric = scaler.fit_transform(
    X_train_numeric
)

X_test_numeric = scaler.transform(
    X_test_numeric
)


# ============================================================
# 6. LANGUAGE FEATURE PREPROCESSING
# ============================================================

language_imputer = SimpleImputer(
    strategy="constant",
    fill_value="Unknown"
)

X_train_language = language_imputer.fit_transform(
    train_df[["language_clean"]]
)

X_test_language = language_imputer.transform(
    test_df[["language_clean"]]
)

language_encoder = OneHotEncoder(
    handle_unknown="ignore",
    min_frequency=3
)

X_train_language = language_encoder.fit_transform(
    X_train_language
)

X_test_language = language_encoder.transform(
    X_test_language
)


# ============================================================
# 7. GENRE FEATURE PREPROCESSING
# ============================================================

genre_encoder = MultiLabelBinarizer(
    sparse_output=True
)

X_train_genres = genre_encoder.fit_transform(
    train_genres
)

X_test_genres = genre_encoder.transform(
    test_genres
)

print("\n========== FEATURE INFORMATION ==========")

print("Numeric features:", len(numeric_features))

print(
    "Language features:",
    X_train_language.shape[1]
)

print(
    "Genre features:",
    len(genre_encoder.classes_)
)


# ============================================================
# 8. COMBINE FEATURE MATRICES
# ============================================================

X_train = hstack([
    csr_matrix(X_train_numeric),
    X_train_language,
    X_train_genres
]).tocsr()

X_test = hstack([
    csr_matrix(X_test_numeric),
    X_test_language,
    X_test_genres
]).tocsr()

print("\nTraining feature matrix:", X_train.shape)
print("Test feature matrix:", X_test.shape)


# ============================================================
# 9. TRAIN FINAL LOGISTIC REGRESSION MODEL
# ============================================================

model = LogisticRegression(
    max_iter=2000,
    class_weight="balanced",
    random_state=42
)

model.fit(
    X_train,
    y_train
)

print("\n========== MODEL TRAINING ==========")
print("Algorithm: Logistic Regression")
print("Class weighting: Balanced")
print("Budget feature: Excluded")
print("Genre features: Included")
print("Training completed successfully.")


# ============================================================
# 10. TEST PREDICTIONS
# ============================================================

test_probabilities = model.predict_proba(
    X_test
)[:, 1]

test_predictions = (
    test_probabilities >= THRESHOLD
).astype(int)


# ============================================================
# 11. EVALUATION
# ============================================================

accuracy = accuracy_score(
    y_test,
    test_predictions
)

precision = precision_score(
    y_test,
    test_predictions,
    zero_division=0
)

recall = recall_score(
    y_test,
    test_predictions,
    zero_division=0
)

f1 = f1_score(
    y_test,
    test_predictions,
    zero_division=0
)

balanced_accuracy = balanced_accuracy_score(
    y_test,
    test_predictions
)

roc_auc = roc_auc_score(
    y_test,
    test_probabilities
)

cm = confusion_matrix(
    y_test,
    test_predictions,
    labels=[0, 1]
)

print("\n========== FINAL TEST RESULTS ==========")

print(f"Threshold:          {THRESHOLD:.2f}")
print(f"Accuracy:           {accuracy:.4f}")
print(f"Precision:          {precision:.4f}")
print(f"Recall:             {recall:.4f}")
print(f"F1 Score:           {f1:.4f}")
print(f"Balanced Accuracy:  {balanced_accuracy:.4f}")
print(f"ROC-AUC:            {roc_auc:.4f}")

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        test_predictions,
        target_names=["Flop", "Hit"],
        zero_division=0
    )
)


# ============================================================
# 12. SAVE METRICS
# ============================================================

metrics_df = pd.DataFrame([{
    "model": "Logistic Regression",
    "features": "Runtime + Year + Language + Genre",
    "budget_included": False,
    "threshold": THRESHOLD,
    "training_samples": len(train_df),
    "test_samples": len(test_df),
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1,
    "balanced_accuracy": balanced_accuracy,
    "roc_auc": roc_auc,
    "true_negatives": int(cm[0, 0]),
    "false_positives": int(cm[0, 1]),
    "false_negatives": int(cm[1, 0]),
    "true_positives": int(cm[1, 1])
}])

metrics_df.to_csv(
    METRICS_PATH,
    index=False
)


# ============================================================
# 13. SAVE FILM-WISE PREDICTIONS
# ============================================================

predictions_df = test_df[
    ["film_title", "release_year", "hit_label"]
].copy()

predictions_df["predicted_label"] = test_predictions

predictions_df["predicted_status"] = np.where(
    test_predictions == 1,
    "Hit",
    "Flop"
)

predictions_df["actual_status"] = np.where(
    y_test == 1,
    "Hit",
    "Flop"
)

predictions_df["hit_probability"] = test_probabilities

predictions_df["threshold"] = THRESHOLD

predictions_df.to_csv(
    PREDICTIONS_PATH,
    index=False
)


# ============================================================
# 14. SAVE MODEL AND PREPROCESSING OBJECTS
# ============================================================

model_bundle = {
    "model": model,

    "numeric_features": numeric_features,
    "numeric_imputer": numeric_imputer,
    "scaler": scaler,

    "language_imputer": language_imputer,
    "language_encoder": language_encoder,

    "genre_encoder": genre_encoder,

    "threshold": THRESHOLD,

    "feature_configuration": (
        "Runtime + Sampled/List Year + Language + Genre"
    ),

    "budget_included": False,

    "target_definition": (
        "Hit if box_office / budget >= 2; otherwise Flop"
    )
}

joblib.dump(
    model_bundle,
    MODEL_PATH
)


# ============================================================
# 15. COMPLETION SUMMARY
# ============================================================

print("\n========== SAVED OUTPUTS ==========")

print("Final model:", MODEL_PATH)
print("Metrics:", METRICS_PATH)
print("Predictions:", PREDICTIONS_PATH)

print("\n========== FINAL MODEL SUMMARY ==========")

print("Algorithm: Logistic Regression")
print("Training samples:", len(train_df))
print("Test samples:", len(test_df))
print("Features: Runtime, Year, Language, Genre")
print("Budget: Excluded")
print("Threshold:", THRESHOLD)

print("\nFINAL MODEL TRAINING COMPLETED SUCCESSFULLY!")
