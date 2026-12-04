
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    MultiLabelBinarizer
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score


# --------------------------------------------------
# 1. PATHS AND DATA
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "processed" / "film_eda_ready.csv"
OUTPUT_DIR = BASE_DIR / "reports"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_FILE)

print("\n========== DATASET ==========")
print("Total films:", len(df))


# --------------------------------------------------
# 2. FEATURE PREPARATION
# --------------------------------------------------

df["budget_log"] = np.log1p(df["budget_amount"])

df["runtime_minutes"] = pd.to_numeric(
    df["runtime_minutes"], errors="coerce"
)

df["release_year"] = pd.to_numeric(
    df["release_year"], errors="coerce"
)

df["language_clean"] = df["language"].fillna("Unknown")

df["genre_list"] = (
    df["genre"]
    .fillna("")
    .apply(
        lambda x: [
            item.strip()
            for item in str(x).split("|")
            if item.strip()
        ]
    )
)

# Target
df["hit_label"] = df["hit_label"].astype(int)

# Time-based split
train_df = df[df["release_year"] <= 2018].copy()
valid_df = df[
    (df["release_year"] >= 2019) &
    (df["release_year"] <= 2021)
].copy()

print("\n========== TIME-BASED SPLIT ==========")
print("Training films:", len(train_df))
print("Validation films:", len(valid_df))

print("\nTraining classes:")
print(train_df["hit_label"].value_counts())

print("\nValidation classes:")
print(valid_df["hit_label"].value_counts())


# --------------------------------------------------
# 3. GENRE ENCODING
# --------------------------------------------------

mlb = MultiLabelBinarizer()

X_train_genres = mlb.fit_transform(train_df["genre_list"])
X_valid_genres = mlb.transform(valid_df["genre_list"])

genre_columns = [
    "genre_" + str(g)
    for g in mlb.classes_
]

train_genres = pd.DataFrame(
    X_train_genres,
    columns=genre_columns,
    index=train_df.index
)

valid_genres = pd.DataFrame(
    X_valid_genres,
    columns=genre_columns,
    index=valid_df.index
)


# --------------------------------------------------
# 4. OTHER FEATURES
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

X_train_base = train_df[
    numeric_features + categorical_features
]

X_valid_base = valid_df[
    numeric_features + categorical_features
]

X_train_base = preprocessor.fit_transform(X_train_base)
X_valid_base = preprocessor.transform(X_valid_base)

# Combine encoded genres with other features
from scipy.sparse import csr_matrix, hstack

X_train = hstack([
    csr_matrix(X_train_base),
    csr_matrix(train_genres.values)
])

X_valid = hstack([
    csr_matrix(X_valid_base),
    csr_matrix(valid_genres.values)
])

y_train = train_df["hit_label"]
y_valid = valid_df["hit_label"]


# --------------------------------------------------
# 5. TRAIN LOGISTIC REGRESSION
# --------------------------------------------------

model = LogisticRegression(
    max_iter=2000,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)
probabilities = model.predict_proba(X_valid)[:, 1]
# --------------------------------------------------
# PROBABILITY DISTRIBUTION DIAGNOSTICS
# --------------------------------------------------

print("\n========== PROBABILITY DISTRIBUTION ==========")

for actual_class, class_name in [(0, "Flop"), (1, "Hit")]:

    scores = probabilities[
        y_valid.to_numpy() == actual_class
    ]

    print(f"\nActual {class_name}:")
    print("Count:", len(scores))
    print("Minimum:", round(scores.min(), 4))
    print("25th percentile:", round(np.percentile(scores, 25), 4))
    print("Median:", round(np.median(scores), 4))
    print("75th percentile:", round(np.percentile(scores, 75), 4))
    print("Maximum:", round(scores.max(), 4))

print("\n========== PREDICTION COUNTS ==========")

for threshold in [0.10, 0.25, 0.35, 0.50, 0.65]:

    predictions = (probabilities >= threshold).astype(int)

    print(
        f"Threshold {threshold:.2f}: "
        f"{predictions.sum()} predicted Hits, "
        f"{len(predictions) - predictions.sum()} predicted Flops"
    )


# --------------------------------------------------
# 6. THRESHOLD ANALYSIS
# --------------------------------------------------

results = []

thresholds = np.arange(0.10, 0.91, 0.05)

for threshold in thresholds:

    predictions = (
        probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        y_valid,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_valid,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_valid,
        predictions,
        zero_division=0
    )

    results.append({
        "threshold": round(threshold, 2),
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    })


# --------------------------------------------------
# 7. DISPLAY AND SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n========== THRESHOLD ANALYSIS ==========")
print(
    results_df.to_string(
        index=False,
        formatters={
            "precision": "{:.4f}".format,
            "recall": "{:.4f}".format,
            "f1_score": "{:.4f}".format
        }
    )
)

best_row = results_df.loc[
    results_df["f1_score"].idxmax()
]

print("\n========== BEST VALIDATION THRESHOLD ==========")
print("Threshold:", best_row["threshold"])
print("Precision:", round(best_row["precision"], 4))
print("Recall:", round(best_row["recall"], 4))
print("F1-score:", round(best_row["f1_score"], 4))

output_file = OUTPUT_DIR / "threshold_analysis.csv"
results_df.to_csv(output_file, index=False)

print("\nSaved results:", output_file)
print("\n========== COMPLETED ==========")
