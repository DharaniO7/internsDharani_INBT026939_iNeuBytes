
import pandas as pd
import numpy as np

from pathlib import Path
from scipy.sparse import csr_matrix, hstack

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, MultiLabelBinarizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score
)


# --------------------------------------------------
# 1. PATHS AND DATA
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = (
    BASE_DIR / "data" / "processed"
    / "film_eda_ready.csv"
)

REPORT_DIR = BASE_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_FILE)


# --------------------------------------------------
# 2. FEATURE PREPARATION
# --------------------------------------------------

df["budget_log"] = np.log1p(
    pd.to_numeric(df["budget_amount"], errors="coerce")
)

df["runtime_minutes"] = pd.to_numeric(
    df["runtime_minutes"], errors="coerce"
)

df["release_year"] = pd.to_numeric(
    df["release_year"], errors="coerce"
)

df["language_clean"] = (
    df["language"].fillna("Unknown").astype(str)
)

df["genre_list"] = (
    df["genre_from_categories"]
    .fillna("")
    .astype(str)
    .apply(
        lambda x: [
            item.strip()
            for item in x.split(";")
            if item.strip()
        ]
    )
)

df["hit_label"] = pd.to_numeric(
    df["hit_label"], errors="coerce"
)

df = df.dropna(
    subset=["hit_label", "release_year"]
).copy()

df["hit_label"] = df["hit_label"].astype(int)


# --------------------------------------------------
# 3. SAME TIME-BASED SPLIT
# --------------------------------------------------

train_df = df[df["release_year"] <= 2018].copy()

valid_df = df[
    (df["release_year"] >= 2019) &
    (df["release_year"] <= 2021)
].copy()

y_train = train_df["hit_label"]
y_valid = valid_df["hit_label"]

print("\n========== DATASET ==========")
print("Total films:", len(df))
print("Training films:", len(train_df))
print("Validation films:", len(valid_df))


# --------------------------------------------------
# 4. GENRE ENCODING
# --------------------------------------------------

mlb = MultiLabelBinarizer()

train_genres = mlb.fit_transform(
    train_df["genre_list"]
)

valid_genres = mlb.transform(
    valid_df["genre_list"]
)

print("Genre features:", len(mlb.classes_))


# --------------------------------------------------
# 5. PREPROCESSING
# --------------------------------------------------

numeric_features = [
    "budget_log",
    "runtime_minutes",
    "release_year"
]

categorical_features = [
    "language_clean"
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            numeric_features
        ),
        (
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        min_frequency=3
                    )
                )
            ]),
            categorical_features
        )
    ]
)

X_train_base = preprocessor.fit_transform(
    train_df[numeric_features + categorical_features]
)

X_valid_base = preprocessor.transform(
    valid_df[numeric_features + categorical_features]
)

X_train = hstack([
    csr_matrix(X_train_base),
    csr_matrix(train_genres)
]).tocsr()

X_valid = hstack([
    csr_matrix(X_valid_base),
    csr_matrix(valid_genres)
]).tocsr()


# --------------------------------------------------
# 6. TRAIN THE SAME LOGISTIC REGRESSION MODEL
# --------------------------------------------------

model = LogisticRegression(
    max_iter=2000,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)

probabilities = model.predict_proba(X_valid)[:, 1]

print("\nValidation ROC-AUC:",
      round(roc_auc_score(y_valid, probabilities), 4))


# --------------------------------------------------
# 7. THRESHOLD ANALYSIS
# --------------------------------------------------

results = []

thresholds = np.arange(0.20, 0.71, 0.05)

for threshold in thresholds:

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_valid,
        predictions,
        labels=[0, 1]
    ).ravel()

    results.append({
        "threshold": round(float(threshold), 2),
        "precision": precision_score(
            y_valid, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_valid, predictions, zero_division=0
        ),
        "f1_score": f1_score(
            y_valid, predictions, zero_division=0
        ),
        "balanced_accuracy": balanced_accuracy_score(
            y_valid, predictions
        ),
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp
    })


# --------------------------------------------------
# 8. DISPLAY RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n========== CORRECTED THRESHOLD ANALYSIS ==========")

print(
    results_df.to_string(
        index=False,
        formatters={
            col: "{:.4f}".format
            for col in [
                "precision",
                "recall",
                "f1_score",
                "balanced_accuracy"
            ]
        }
    )
)

best_index = results_df["f1_score"].idxmax()
best_row = results_df.loc[best_index]

print("\n========== BEST VALIDATION THRESHOLD ==========")
print("Threshold:", best_row["threshold"])
print("Precision:", round(best_row["precision"], 4))
print("Recall:", round(best_row["recall"], 4))
print("F1-score:", round(best_row["f1_score"], 4))
print("Balanced accuracy:",
      round(best_row["balanced_accuracy"], 4))


# --------------------------------------------------
# 9. SAVE RESULTS
# --------------------------------------------------

output_file = (
    REPORT_DIR / "corrected_threshold_analysis.csv"
)

results_df.to_csv(output_file, index=False)

print("\nSaved:", output_file)
print("\n========== COMPLETED ==========")
