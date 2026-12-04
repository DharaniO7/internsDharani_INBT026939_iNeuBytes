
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

REPORT_DIR = os.path.join(BASE_DIR, "reports")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

FINAL_THRESHOLD = 0.45

# Time-based split
TRAIN_END_YEAR = 2021
TEST_START_YEAR = 2022

print("\n========== FINAL TEST EVALUATION ==========\n")


# ============================================================
# 2. LOAD DATA
# ============================================================

df = pd.read_csv(DATA_PATH)
# Create cleaned language feature if it does not already exist
if "language_clean" not in df.columns:
    if "language" in df.columns:
        df["language_clean"] = df["language"]
    else:
        raise ValueError(
            "Neither 'language_clean' nor 'language' exists in the dataset."
        )
required_columns = [
    "film_title",
    "budget_amount",
    "runtime_minutes",
    "release_year",
    "language_clean",
    "genre_from_categories",
    "hit_label"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

df["budget_amount"] = pd.to_numeric(
    df["budget_amount"], errors="coerce"
)

df["runtime_minutes"] = pd.to_numeric(
    df["runtime_minutes"], errors="coerce"
)

df["release_year"] = pd.to_numeric(
    df["release_year"], errors="coerce"
)

df["hit_label"] = pd.to_numeric(
    df["hit_label"], errors="coerce"
)

# Keep records with valid target, budget and year.
df = df.dropna(
    subset=["hit_label", "budget_amount", "release_year"]
).copy()

df = df[
    (df["budget_amount"] > 0) &
    (df["hit_label"].isin([0, 1]))
].copy()

df["hit_label"] = df["hit_label"].astype(int)

# Budget transformation
df["budget_log"] = np.log1p(df["budget_amount"])

# Normalize language values
df["language_clean"] = (
    df["language_clean"]
    .fillna("Unknown")
    .astype(str)
    .str.strip()
    .replace("", "Unknown")
)

# ============================================================
# 3. TIME-BASED TRAIN / TEST SPLIT
# ============================================================

train_df = df[
    df["release_year"] <= TRAIN_END_YEAR
].copy()

test_df = df[
    df["release_year"] >= TEST_START_YEAR
].copy()

if train_df.empty or test_df.empty:
    raise ValueError("Training or test dataset is empty.")

X_train_df = train_df.reset_index(drop=True)
X_test_df = test_df.reset_index(drop=True)

y_train = X_train_df["hit_label"].to_numpy()
y_test = X_test_df["hit_label"].to_numpy()

print("========== DATASET ==========")
print("Total films:", len(df))
print("Training films:", len(X_train_df))
print("Test films:", len(X_test_df))

print("\nTraining class distribution:")
print(pd.Series(y_train).value_counts().sort_index())

print("\nTest class distribution:")
print(pd.Series(y_test).value_counts().sort_index())


# ============================================================
# 4. NUMERIC FEATURES
# ============================================================

numeric_features = [
    "budget_log",
    "runtime_minutes",
    "release_year"
]

X_train_numeric = X_train_df[numeric_features].copy()
X_test_numeric = X_test_df[numeric_features].copy()

numeric_imputer = SimpleImputer(strategy="median")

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
# 5. GENRE FEATURES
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
    X_train_df["genre_from_categories"]
    .apply(extract_genres)
    .tolist()
)

test_genres = (
    X_test_df["genre_from_categories"]
    .apply(extract_genres)
    .tolist()
)

genre_encoder = MultiLabelBinarizer(sparse_output=True)

X_train_genres = genre_encoder.fit_transform(
    train_genres
)

X_test_genres = genre_encoder.transform(
    test_genres
)

print("\nNumber of genre features:", len(genre_encoder.classes_))


# ============================================================
# 6. LANGUAGE FEATURES
# ============================================================

language_imputer = SimpleImputer(
    strategy="constant",
    fill_value="Unknown"
)

X_train_language = language_imputer.fit_transform(
    X_train_df[["language_clean"]]
)

X_test_language = language_imputer.transform(
    X_test_df[["language_clean"]]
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
# 7. COMBINE FEATURES
# ============================================================

X_train = hstack([
    csr_matrix(X_train_numeric),
    X_train_genres,
    X_train_language
]).tocsr()

X_test = hstack([
    csr_matrix(X_test_numeric),
    X_test_genres,
    X_test_language
]).tocsr()

print("\n========== FEATURE MATRIX ==========")
print("Training shape:", X_train.shape)
print("Test shape:", X_test.shape)


# ============================================================
# 8. TRAIN FINAL LOGISTIC REGRESSION MODEL
# ============================================================

model = LogisticRegression(
    max_iter=2000,
    class_weight="balanced",
    random_state=42
)

print("\nTraining final Logistic Regression model...")

model.fit(X_train, y_train)

print("Model training completed.")


# ============================================================
# 9. TEST PREDICTIONS
# ============================================================

test_probabilities = model.predict_proba(X_test)[:, 1]

# Fixed threshold selected using validation data
test_predictions = (
    test_probabilities >= FINAL_THRESHOLD
).astype(int)


# ============================================================
# 10. EVALUATION METRICS
# ============================================================

accuracy = accuracy_score(y_test, test_predictions)

precision = precision_score(
    y_test, test_predictions, zero_division=0
)

recall = recall_score(
    y_test, test_predictions, zero_division=0
)

f1 = f1_score(
    y_test, test_predictions, zero_division=0
)

balanced_accuracy = balanced_accuracy_score(
    y_test, test_predictions
)

if len(np.unique(y_test)) == 2:
    roc_auc = roc_auc_score(
        y_test, test_probabilities
    )
else:
    roc_auc = np.nan

cm = confusion_matrix(
    y_test,
    test_predictions,
    labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()


# ============================================================
# 11. PRINT RESULTS
# ============================================================

print("\n========== FINAL TEST RESULTS ==========")

print(f"Classification threshold: {FINAL_THRESHOLD:.2f}")
print(f"Accuracy:           {accuracy:.4f}")
print(f"Precision:          {precision:.4f}")
print(f"Recall:             {recall:.4f}")
print(f"F1-score:           {f1:.4f}")
print(f"Balanced Accuracy:  {balanced_accuracy:.4f}")
print(f"ROC-AUC:            {roc_auc:.4f}")

print("\n========== CONFUSION MATRIX ==========")
print("                 Predicted")
print("              Flop      Hit")
print(f"Actual Flop   {tn:4d}      {fp:4d}")
print(f"Actual Hit    {fn:4d}      {tp:4d}")

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_test,
        test_predictions,
        labels=[0, 1],
        target_names=["Flop", "Hit"],
        zero_division=0
    )
)


# ============================================================
# 12. SAVE METRICS
# ============================================================

metrics = {
    "model": "Logistic Regression",
    "threshold": FINAL_THRESHOLD,
    "training_films": len(X_train_df),
    "test_films": len(X_test_df),
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1,
    "balanced_accuracy": balanced_accuracy,
    "roc_auc": roc_auc,
    "true_negatives": tn,
    "false_positives": fp,
    "false_negatives": fn,
    "true_positives": tp
}

metrics_df = pd.DataFrame([metrics])

metrics_path = os.path.join(
    REPORT_DIR,
    "final_test_metrics.csv"
)

metrics_df.to_csv(metrics_path, index=False)


# ============================================================
# 13. SAVE TEST PREDICTIONS
# ============================================================

predictions_df = pd.DataFrame({
    "film_title": X_test_df["film_title"],
    "actual_label": y_test,
    "predicted_label": test_predictions,
    "predicted_probability": test_probabilities,
    "actual_status": np.where(y_test == 1, "Hit", "Flop"),
    "predicted_status": np.where(
        test_predictions == 1, "Hit", "Flop"
    )
})

predictions_path = os.path.join(
    REPORT_DIR,
    "final_test_predictions.csv"
)

predictions_df.to_csv(
    predictions_path,
    index=False
)


# ============================================================
# 14. SAVE FINAL MODEL AND PREPROCESSING OBJECTS
# ============================================================

model_bundle = {
    "model": model,
    "threshold": FINAL_THRESHOLD,
    "numeric_features": numeric_features,
    "numeric_imputer": numeric_imputer,
    "scaler": scaler,
    "genre_encoder": genre_encoder,
    "language_imputer": language_imputer,
    "language_encoder": language_encoder
}

model_path = os.path.join(
    MODEL_DIR,
    "filmhit_logistic_regression_final.joblib"
)

joblib.dump(model_bundle, model_path)


# ============================================================
# 15. COMPLETION
# ============================================================

print("\n========== SAVED FILES ==========")
print("Metrics:", metrics_path)
print("Predictions:", predictions_path)
print("Final model:", model_path)

print("\n========== COMPLETED ==========")
