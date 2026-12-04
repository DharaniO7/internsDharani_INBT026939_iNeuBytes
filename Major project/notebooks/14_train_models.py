
import re
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
    MultiLabelBinarizer
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "film_eda_ready.csv"
)

MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

print("\n========== MODEL DATA ==========")
print("Total films:", len(df))

# --------------------------------------------------
# PREPARE FEATURES
# --------------------------------------------------

# Convert numeric fields
for col in [
    "budget_amount",
    "runtime_minutes",
    "release_year",
    "hit_label"
]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Clean language text and remove Wikipedia citations
def clean_text(value):
    if pd.isna(value):
        return np.nan

    value = str(value)
    value = re.sub(r"\[\s*\d+\s*\]", "", value)
    value = re.sub(r"\s+", " ", value)

    return value.strip() if value.strip() else np.nan


df["language_clean"] = df["language"].apply(clean_text)

# Log transformation for highly skewed budget
df["budget_log"] = np.log1p(df["budget_amount"])

# Extract multi-label genres
def extract_genres(value):
    if pd.isna(value):
        return []

    return [
        genre.strip()
        for genre in str(value).split(";")
        if genre.strip()
    ]


df["genre_list"] = df["genre_from_categories"].apply(
    extract_genres
)

# --------------------------------------------------
# REMOVE INVALID TARGET / FEATURES
# --------------------------------------------------

df = df.dropna(
    subset=[
        "hit_label",
        "budget_log",
        "release_year"
    ]
).copy()

df["hit_label"] = df["hit_label"].astype(int)

# Explicitly retain only pre-release features
feature_columns = [
    "budget_log",
    "runtime_minutes",
    "release_year",
    "language_clean",
    "genre_list"
]

# --------------------------------------------------
# TIME-BASED TRAIN / TEST SPLIT
# --------------------------------------------------

train_df = df[df["release_year"] <= 2021].copy()
test_df = df[df["release_year"] >= 2022].copy()

print("\n========== DATA SPLIT ==========")
print("Training films:", len(train_df))
print("Testing films:", len(test_df))

print("\nTraining years:")
print(
    int(train_df["release_year"].min()),
    "to",
    int(train_df["release_year"].max())
)

print("\nTesting years:")
print(
    int(test_df["release_year"].min()),
    "to",
    int(test_df["release_year"].max())
)

print("\nTraining target distribution:")
print(train_df["hit_label"].value_counts())

print("\nTesting target distribution:")
print(test_df["hit_label"].value_counts())

if train_df.empty or test_df.empty:
    raise ValueError("Training or testing dataset is empty.")

if train_df["hit_label"].nunique() < 2:
    raise ValueError("Training data must contain both target classes.")

if test_df["hit_label"].nunique() < 2:
    raise ValueError(
        "Testing data must contain both Hit and Flop classes "
        "for meaningful ROC-AUC evaluation."
    )

# --------------------------------------------------
# GENRE MULTI-HOT ENCODING
# Fit only on training genres
# --------------------------------------------------

genre_encoder = MultiLabelBinarizer()

train_genres = genre_encoder.fit_transform(
    train_df["genre_list"]
)

test_genres = genre_encoder.transform(
    test_df["genre_list"]
)

genre_columns = [
    "genre_" + re.sub(r"\W+", "_", genre.lower()).strip("_")
    for genre in genre_encoder.classes_
]

train_genre_df = pd.DataFrame(
    train_genres,
    columns=genre_columns,
    index=train_df.index
)

test_genre_df = pd.DataFrame(
    test_genres,
    columns=genre_columns,
    index=test_df.index
)

# --------------------------------------------------
# BUILD MODEL INPUTS
# --------------------------------------------------

numeric_columns = [
    "budget_log",
    "runtime_minutes",
    "release_year"
]

categorical_columns = [
    "language_clean"
]

X_train = pd.concat(
    [
        train_df[numeric_columns + categorical_columns],
        train_genre_df
    ],
    axis=1
)

X_test = pd.concat(
    [
        test_df[numeric_columns + categorical_columns],
        test_genre_df
    ],
    axis=1
)

y_train = train_df["hit_label"]
y_test = test_df["hit_label"]

# --------------------------------------------------
# PREPROCESSING
# --------------------------------------------------

numeric_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                min_frequency=3,
                sparse_output=False
            )
        )
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns),
        ("genres", "passthrough", genre_columns)
    ],
    verbose_feature_names_out=False
)

# --------------------------------------------------
# DEFINE MODELS
# --------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=5,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=42
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=2,
        random_state=42
    )
}

# --------------------------------------------------
# TRAIN AND EVALUATE
# --------------------------------------------------

results = []
trained_models = {}

for model_name, model in models.items():

    print("\n" + "=" * 55)
    print("MODEL:", model_name)
    print("=" * 55)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", model)
        ]
    )

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )
    auc = roc_auc_score(y_test, probabilities)

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")
    print(f"ROC-AUC  : {auc:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Flop", "Hit"],
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    results.append({
        "model": model_name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "roc_auc": auc
    })

    trained_models[model_name] = pipeline

# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results).sort_values(
    by="f1_score",
    ascending=False
)

results_file = REPORT_DIR / "model_comparison.csv"

results_df.to_csv(results_file, index=False)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

# Save every trained model for later comparison
for model_name, pipeline in trained_models.items():

    filename = (
        model_name.lower()
        .replace(" ", "_")
        + ".joblib"
    )

    joblib.dump(
        pipeline,
        MODEL_DIR / filename
    )

# Save genre encoder
joblib.dump(
    genre_encoder,
    MODEL_DIR / "genre_encoder.joblib"
)

# Save test predictions for later error analysis
prediction_df = pd.DataFrame({
    "film_title": test_df["film_title"].values,
    "actual": y_test.values,
    "predicted": trained_models[
        results_df.iloc[0]["model"]
    ].predict(X_test),
})

prediction_df.to_csv(
    REPORT_DIR / "test_predictions.csv",
    index=False
)

print("\nSaved model comparison:", results_file)
print("Saved trained models:", MODEL_DIR)
print("Saved test predictions:", REPORT_DIR)
print("\n========== MODEL TRAINING COMPLETED ==========")
