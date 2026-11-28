"""
Agricultural Drought Risk Prediction and Recommendation System in Ethiopia
Training script: Decision Tree, Random Forest and XGBoost with SMOTENC.

Usage (Colab or local):
    python train_model.py --data data.xlsx --sheet Enhanced_Dataset

Outputs are written to the model/ folder (used by app.py).
"""
import argparse
import json
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # save plots to files; works without a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from pipeline_utils import smote_strategy

warnings.filterwarnings("ignore", category=UserWarning)

# ----------------------------------------------------------------------------
# Settings (edit here)
# ----------------------------------------------------------------------------
PROJECT_NAME = "Agricultural Drought Risk Prediction and Recommendation System in Ethiopia"
TARGET_COLUMN = "Drought_Risk_Category"
EXPECTED_CLASSES = ["No Drought", "Moderate Drought", "Severe Drought"]

NUMERIC_FEATURES = [
    "Rainfall_mm",
    "Max_Temp_C",
    "Min_Temp_C",
    "Humidity_pct",
    "Evapotranspiration_mm",
    "Soil_Moisture_pct",
    # To use SPI-3, add its exact column name from your dataset, e.g. "SPI_3_Month"
]
CATEGORICAL_FEATURES = ["Region", "Agro_Ecological_Zone", "Previous_Crop"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
N_ITER_SEARCH = 20
OUTPUT_DIR = Path("model")


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_data(path: str, sheet: str) -> pd.DataFrame:
    try:
        df = pd.read_excel(path, sheet_name=sheet)
    except ValueError:
        print(f"Sheet '{sheet}' not found; using the first sheet instead.")
        df = pd.read_excel(path, sheet_name=0)

    df.columns = df.columns.astype(str).str.strip()
    df = df.drop_duplicates().copy()

    missing = [c for c in FEATURES + [TARGET_COLUMN] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in CATEGORICAL_FEATURES + [TARGET_COLUMN]:
        df[col] = df[col].astype("string").str.strip()

    df = df.dropna(subset=[TARGET_COLUMN])
    df = df[df[TARGET_COLUMN].isin(EXPECTED_CLASSES)].copy()
    return df


# ----------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------
def build_pipeline(model) -> ImbPipeline:
    n_num = len(NUMERIC_FEATURES)
    cat_idx = list(range(n_num, n_num + len(CATEGORICAL_FEATURES)))

    pre_smote = ColumnTransformer(
        [
            ("numeric", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OrdinalEncoder(
                                handle_unknown="use_encoded_value", unknown_value=-1
                            ),
                        ),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )

    post_smote = ColumnTransformer(
        [
            ("numeric", "passthrough", list(range(n_num))),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_idx,
            ),
        ],
        remainder="drop",
    )

    return ImbPipeline(
        [
            ("preprocess", pre_smote),
            (
                "balance",
                SMOTENC(
                    categorical_features=cat_idx,
                    sampling_strategy=smote_strategy,
                    random_state=RANDOM_STATE,
                ),
            ),
            ("encode", post_smote),
            ("model", model),
        ]
    )


def get_models():
    return {
        "Decision Tree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
            {
                "model__max_depth": [None, 5, 8, 12],
                "model__min_samples_split": [2, 5, 10],
                "model__min_samples_leaf": [1, 2, 4],
                "model__criterion": ["gini", "entropy"],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(
                class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=-1
            ),
            {
                "model__n_estimators": [200, 300, 500],
                "model__max_depth": [None, 10, 20],
                "model__min_samples_split": [2, 5],
                "model__min_samples_leaf": [1, 2],
                "model__max_features": ["sqrt", "log2"],
            },
        ),
        "XGBoost": (
            XGBClassifier(
                objective="multi:softprob",
                eval_metric="mlogloss",
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
            {
                "model__n_estimators": [200, 300],
                "model__max_depth": [3, 5, 7],
                "model__learning_rate": [0.03, 0.05, 0.1],
                "model__subsample": [0.8, 1.0],
                "model__colsample_bytree": [0.8, 1.0],
                "model__reg_lambda": [1, 3],
            },
        ),
    }


# ----------------------------------------------------------------------------
# Evaluation helpers
# ----------------------------------------------------------------------------
def score_predictions(y_true, y_pred, class_names):
    severe_idx = [i for i, c in enumerate(class_names) if "severe" in c.lower()]
    severe_recall = (
        recall_score(y_true, y_pred, labels=severe_idx, average="macro", zero_division=0)
        if severe_idx
        else np.nan
    )
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision_Macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Recall_Macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "F1_Macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "Severe_Drought_Recall": severe_recall,
    }


def save_plots(df, comparison_df, cm, class_names, best_name, importance_df):
    df[TARGET_COLUMN].value_counts().plot(
        kind="bar", title="Drought Risk Class Distribution", rot=0, figsize=(7, 4)
    )
    plt.ylabel("Records")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "class_distribution.png", dpi=150)
    plt.close()

    comparison_df.set_index("Model")[["Accuracy", "F1_Macro", "Severe_Drought_Recall"]].plot(
        kind="bar", figsize=(10, 5)
    )
    plt.title("Model Performance on the Test Set")
    plt.ylim(0, 1)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "model_comparison.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f"Confusion Matrix - {best_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.barplot(data=importance_df, x="Importance_Mean", y="Feature")
    plt.title("Permutation Feature Importance (test set)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "feature_importance.png", dpi=150)
    plt.close()


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main(data_path: str, sheet: str):
    from recommendations import generate_recommendations

    print(PROJECT_NAME)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data(data_path, sheet)
    print("Cleaned dataset shape:", df.shape)
    print(df[TARGET_COLUMN].value_counts(), "\n")

    X = df[FEATURES].copy()
    y = df[TARGET_COLUMN].copy()

    label_encoder = LabelEncoder()
    y_enc = label_encoder.fit_transform(y)
    class_names = list(label_encoder.classes_)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_enc
    )
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")

    if np.bincount(y_train).min() < CV_FOLDS:
        raise ValueError("Not enough samples in the smallest class for the CV folds.")

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # Baseline: always predicts the most common class
    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    baseline_scores = score_predictions(y_test, baseline.predict(X_test), class_names)
    print("Baseline (most frequent class) macro F1:", round(baseline_scores["F1_Macro"], 4))

    trained, rows = {}, []
    for name, (model, params) in get_models().items():
        print(f"\nTraining: {name}")
        search = RandomizedSearchCV(
            build_pipeline(model),
            param_distributions=params,
            n_iter=N_ITER_SEARCH,
            scoring="f1_macro",
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)
        trained[name] = search.best_estimator_

        scores = score_predictions(y_test, search.predict(X_test), class_names)
        rows.append({"Model": name, "CV_F1_Macro": search.best_score_, **scores,
                     "Best_Parameters": str(search.best_params_)})
        print("  CV macro F1:", round(search.best_score_, 4),
              "| Test macro F1:", round(scores["F1_Macro"], 4))

    comparison_df = pd.DataFrame(rows).sort_values("CV_F1_Macro", ascending=False)
    comparison_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    # The best model is chosen on cross-validation, NOT on the test set.
    best_name = comparison_df.iloc[0]["Model"]
    best_model = trained[best_name]
    print("\nSelected model (best CV macro F1):", best_name)

    y_pred = best_model.predict(X_test)
    print(classification_report(y_test, y_pred, target_names=class_names, zero_division=0))
    cm = confusion_matrix(y_test, y_pred, labels=list(range(len(class_names))))
    print("Confusion matrix:\n", cm)

    imp = permutation_importance(
        best_model, X_test, y_test, scoring="f1_macro",
        n_repeats=5, random_state=RANDOM_STATE, n_jobs=-1,
    )
    importance_df = pd.DataFrame(
        {"Feature": FEATURES, "Importance_Mean": imp.importances_mean,
         "Importance_Std": imp.importances_std}
    ).sort_values("Importance_Mean", ascending=False)
    importance_df.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)

    # Predictions with readable labels (decoded) and recommendations
    pred_df = X_test.copy()
    pred_df["Actual_Drought_Risk"] = label_encoder.inverse_transform(y_test)
    pred_df["Predicted_Drought_Risk"] = label_encoder.inverse_transform(y_pred)
    recs = pred_df["Predicted_Drought_Risk"].apply(generate_recommendations)
    pred_df["Recommended_Crops"] = [r["Recommended_Crops"] for r in recs]
    pred_df["Recommended_Actions"] = [r["Recommended_Actions"] for r in recs]
    pred_df.to_csv(OUTPUT_DIR / "drought_predictions.csv", index=False)

    save_plots(df, comparison_df, cm, class_names, best_name, importance_df)

    # Model + metadata for the dashboard
    joblib.dump(best_model, OUTPUT_DIR / "best_drought_model.joblib")
    metadata = {
        "project": PROJECT_NAME,
        "best_model": best_name,
        "sklearn_version": sklearn.__version__,
        "classes": class_names,
        "class_counts": df[TARGET_COLUMN].value_counts().to_dict(),
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_ranges": {
            c: [float(df[c].min()), float(df[c].median()), float(df[c].max())]
            for c in NUMERIC_FEATURES
        },
        "categories": {c: sorted(df[c].dropna().unique().tolist()) for c in CATEGORICAL_FEATURES},
        "baseline_f1_macro": float(baseline_scores["F1_Macro"]),
        "test_metrics": score_predictions(y_test, y_pred, class_names),
    }
    with open(OUTPUT_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, default=float)

    print(f"\nDone. Files saved in: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=PROJECT_NAME)
    parser.add_argument("--data", default="data.xlsx", help="Path to the Excel dataset")
    parser.add_argument("--sheet", default="Enhanced_Dataset", help="Sheet name")
    args = parser.parse_args()
    main(args.data, args.sheet)
