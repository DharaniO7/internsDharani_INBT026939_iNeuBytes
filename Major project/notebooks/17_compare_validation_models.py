
import pandas as pd
import numpy as np

from pathlib import Path

from scipy.sparse import csr_matrix, hstack

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    MultiLabelBinarizer
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.dummy import DummyClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    balanced_accuracy_score,
    confusion_matrix
)


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = (
    BASE_DIR / "data" / "processed"
    / "film_eda_ready.csv"
)

REPORT_DIR = BASE_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_FILE)

print("\n========== DATASET ==========")
print("Total films:", len(df))


# --------------------------------------------------
# 2. FEATURE PREPARATION
# --------------------------------------------------

# Budget is available before release.
# Log transformation reduces the effect of large budgets.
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
    df["language"]
    .fillna("Unknown")
    .astype(str)
)

# Multi-label genre preparation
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
# 3. TIME-BASED SPLIT
# --------------------------------------------------

train_df = df[
    df["release_year"] <= 2018
].copy()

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

if train_df.empty or valid_df.empty:
    raise ValueError("Training or validation dataset is empty.")

y_train = train_df["hit_label"]
y_valid = valid_df["hit_label"]


# --------------------------------------------------
# 4. GENRE ENCODING
# --------------------------------------------------

# Fit genre encoder only on training data.
mlb = MultiLabelBinarizer()

train_genres = mlb.fit_transform(
    train_df["genre_list"]
)

valid_genres = mlb.transform(
    valid_df["genre_list"]
)

print("\nNumber of genre features:", len(mlb.classes_))


# --------------------------------------------------
# 5. NUMERIC AND CATEGORICAL FEATURES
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
                (
                    "imputer",
                    SimpleImputer(strategy="median")
                ),
                (
                    "scaler",
                    StandardScaler()
                )
            ]),
            numeric_features
        ),
        (
            "categorical",
            Pipeline([
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent")
                ),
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
    train_df[
        numeric_features + categorical_features
    ]
)

X_valid_base = preprocessor.transform(
    valid_df[
        numeric_features + categorical_features
    ]
)

# Combine numerical, language and genre features.
X_train = hstack([
    csr_matrix(X_train_base),
    csr_matrix(train_genres)
]).tocsr()

X_valid = hstack([
    csr_matrix(X_valid_base),
    csr_matrix(valid_genres)
]).tocsr()

print("\nTraining feature shape:", X_train.shape)
print("Validation feature shape:", X_valid.shape)


# --------------------------------------------------
# 6. DEFINE MODELS
# --------------------------------------------------

models = {
    "Dummy Classifier": DummyClassifier(
        strategy="most_frequent"
    ),

    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=5,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=2,
        min_samples_leaf=3,
        random_state=42
    )
}


# Gradient Boosting requires dense input.
X_train_dense = X_train.toarray()
X_valid_dense = X_valid.toarray()


# --------------------------------------------------
# 7. TRAIN AND EVALUATE
# --------------------------------------------------

results = []
prediction_records = []

print("\n========== MODEL TRAINING ==========")

for name, model in models.items():

    print(f"\nTraining: {name}")

    if name == "Gradient Boosting":
        model.fit(X_train_dense, y_train)
        probabilities = model.predict_proba(
            X_valid_dense
        )[:, 1]

    else:
        model.fit(X_train, y_train)
        probabilities = model.predict_proba(
            X_valid
        )[:, 1]

    # Use the same default threshold for every model.
    predictions = (
        probabilities >= 0.50
    ).astype(int)

    accuracy = accuracy_score(
        y_valid, predictions
    )

    precision = precision_score(
        y_valid, predictions,
        zero_division=0
    )

    recall = recall_score(
        y_valid, predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_valid, predictions,
        zero_division=0
    )

    balanced_accuracy = balanced_accuracy_score(
        y_valid, predictions
    )

    # ROC-AUC requires both classes and varying scores.
    if len(np.unique(y_valid)) == 2:
        roc_auc = roc_auc_score(
            y_valid, probabilities
        )
    else:
        roc_auc = np.nan

    cm = confusion_matrix(
        y_valid,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    results.append({
        "model": name,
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
    })

    for i, probability in enumerate(probabilities):
        prediction_records.append({
            "model": name,
            "film_title": valid_df.iloc[i]["film_title"],
            "actual_label": int(y_valid.iloc[i]),
            "predicted_label": int(predictions[i]),
            "hit_probability": float(probability)
        })

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-score:", round(f1, 4))
    print("Balanced accuracy:", round(balanced_accuracy, 4))
    print("ROC-AUC:", round(roc_auc, 4))
    print("Confusion matrix:")
    print(cm)


# --------------------------------------------------
# 8. SAVE COMPARISON RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="roc_auc",
    ascending=False,
    na_position="last"
)

comparison_file = (
    REPORT_DIR / "validation_model_comparison.csv"
)

results_df.to_csv(
    comparison_file,
    index=False
)

predictions_df = pd.DataFrame(
    prediction_records
)

predictions_file = (
    REPORT_DIR / "validation_model_predictions.csv"
)

predictions_df.to_csv(
    predictions_file,
    index=False
)


# --------------------------------------------------
# 9. DISPLAY FINAL COMPARISON
# --------------------------------------------------

print("\n========== VALIDATION MODEL COMPARISON ==========")

print(
    results_df[
        [
            "model",
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "balanced_accuracy",
            "roc_auc"
        ]
    ].to_string(
        index=False,
        formatters={
            column: "{:.4f}".format
            for column in [
                "accuracy",
                "precision",
                "recall",
                "f1_score",
                "balanced_accuracy",
                "roc_auc"
            ]
        }
    )
)

print("\nSaved comparison:", comparison_file)
print("Saved predictions:", predictions_file)

print("\n========== COMPLETED ==========")
