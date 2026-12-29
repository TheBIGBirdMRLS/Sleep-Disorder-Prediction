import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# Paths relative to this script
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "sleep_health_cleaned.csv"
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "sleep_disorder_model.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"

TARGET_COL = "sleep_disorder"
RANDOM_STATE = 42

CATEGORICAL_COLS = ["gender", "occupation", "bmi_category"]
NUMERIC_COLS = [
    "age",
    "sleep_duration",
    "quality_of_sleep",
    "physical_activity_level",
    "stress_level",
    "systolic_bp",
    "diastolic_bp",
    "heart_rate",
    "daily_steps",
]
FEATURE_COLS = CATEGORICAL_COLS + NUMERIC_COLS
CLASS_LABELS = ["None", "Insomnia", "Sleep Apnea"]


def load_cleaned_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load cleaned CSV while keeping 'None' as a valid target label."""
    if not path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at {path}. Run import_datancleaning.py first."
        )
    return pd.read_csv(path, keep_default_na=False)


def build_preprocessor() -> ColumnTransformer:
    """Build leak-free preprocessing pipeline for numeric and categorical features."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
        ]
    )


def get_candidate_models() -> dict:
    """Baseline + diverse candidate classifiers to compare fairly."""
    return {
        "Baseline (Most Frequent)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=4, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=6,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "SVM (RBF)": CalibratedClassifierCV(
            SVC(C=1.0, class_weight="balanced", random_state=RANDOM_STATE),
            ensemble=False,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.05,
            random_state=RANDOM_STATE,
        ),
    }


def make_profile_groups(X: pd.DataFrame) -> pd.Series:
    """Create a group ID for each unique feature combination (for leakage checks)."""
    return X[FEATURE_COLS].astype(str).agg("|".join, axis=1)


def count_split_profile_overlap(X_a: pd.DataFrame, X_b: pd.DataFrame) -> int:
    """Count unique feature profiles shared between two splits (conflicting-label rows)."""
    groups_a = set(make_profile_groups(X_a))
    groups_b = set(make_profile_groups(X_b))
    return len(groups_a & groups_b)


def evaluate_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_trainval: pd.DataFrame,
    y_trainval: pd.Series,
) -> pd.DataFrame:
    """Compare baseline and models using val split + 5-fold CV (never touching test)."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    group_cv = StratifiedGroupKFold(n_splits=5)
    groups_trainval = make_profile_groups(X_trainval)

    rows = []
    for name, estimator in get_candidate_models().items():
        # Fit on train only, score on validation split
        val_pipe = Pipeline(
            [("prep", build_preprocessor()), ("model", estimator)]
        )
        val_pipe.fit(X_train, y_train)
        val_preds = val_pipe.predict(X_val)

        # 5-fold stratified CV on train+val (more stable than a single 26-row val split)
        cv_pipe = Pipeline(
            [("prep", build_preprocessor()), ("model", estimator)]
        )
        cv_scores = cross_validate(
            cv_pipe,
            X_trainval,
            y_trainval,
            cv=cv,
            scoring=["accuracy", "precision_macro", "recall_macro", "f1_macro"],
        )

        # Group-aware CV check (prevents identical conflicting-label profiles spanning folds)
        grp_scores = cross_validate(
            cv_pipe,
            X_trainval,
            y_trainval,
            groups=groups_trainval,
            cv=group_cv,
            scoring=["accuracy", "f1_macro"],
        )

        rows.append(
            {
                "model": name,
                "val_acc": accuracy_score(y_val, val_preds),
                "val_f1_macro": f1_score(y_val, val_preds, average="macro"),
                "cv_acc_mean": cv_scores["test_accuracy"].mean(),
                "cv_acc_std": cv_scores["test_accuracy"].std(),
                "cv_precision_macro": cv_scores["test_precision_macro"].mean(),
                "cv_recall_macro": cv_scores["test_recall_macro"].mean(),
                "cv_f1_macro_mean": cv_scores["test_f1_macro"].mean(),
                "cv_f1_macro_std": cv_scores["test_f1_macro"].std(),
                "group_cv_f1_macro": grp_scores["test_f1_macro"].mean(),
            }
        )

    results = (
        pd.DataFrame(rows)
        .sort_values(by=["cv_f1_macro_mean", "cv_acc_mean"], ascending=False)
        .reset_index(drop=True)
    )
    return results


def get_feature_importances(pipeline: Pipeline, top_n: int = 10) -> pd.DataFrame | None:
    """Extract top feature importances for tree-based or linear models."""
    prep = pipeline.named_steps["prep"]
    model = pipeline.named_steps["model"]
    feature_names = prep.get_feature_names_out()

    if hasattr(model, "feature_importances_"):
        scores = model.feature_importances_
        label = "importance"
    elif hasattr(model, "coef_"):
        scores = np.mean(np.abs(model.coef_), axis=0)
        label = "mean_abs_coef"
    else:
        return None

    return (
        pd.DataFrame({"feature": feature_names, label: scores})
        .sort_values(by=label, ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )


def build_feature_metadata(df: pd.DataFrame) -> dict:
    """Save valid categories and numeric ranges to drive a future Streamlit form."""
    categories = {col: sorted(df[col].unique().tolist()) for col in CATEGORICAL_COLS}
    numeric_stats = {}
    for col in NUMERIC_COLS:
        numeric_stats[col] = {
            "min": float(df[col].min()),
            "max": float(df[col].max()),
            "median": float(df[col].median()),
            "dtype": str(df[col].dtype),
        }
    return {"categories": categories, "numeric": numeric_stats}


def main() -> None:
    df = load_cleaned_data()
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    # 1. Stratified 60% train / 20% validation / 20% test split
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval,
        y_trainval,
        test_size=0.25,  # 25% of 80% = 20% overall
        stratify=y_trainval,
        random_state=RANDOM_STATE,
    )

    print(f"Dataset size: {len(df)} rows | Features: {len(FEATURE_COLS)}")
    print(
        f"Split sizes -> Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}"
    )
    print(
        "Target counts (Test):",
        y_test.value_counts().reindex(CLASS_LABELS, fill_value=0).to_dict(),
    )
    print(
        "Identical feature profiles shared across Train/Val:",
        count_split_profile_overlap(X_train, X_val),
        "| Train+Val/Test:",
        count_split_profile_overlap(X_trainval, X_test),
    )

    # 2. Compare baseline and candidate models (without touching test set)
    print("\n=== Model Comparison (ranked by 5-fold CV Macro F1 on Train+Val) ===")
    results = evaluate_models(X_train, y_train, X_val, y_val, X_trainval, y_trainval)
    print(results.round(3).to_string(index=False))

    # Select best non-baseline model
    non_baseline = results[~results["model"].str.startswith("Baseline")]
    best_model_name = non_baseline.iloc[0]["model"]
    candidates = get_candidate_models()

    print(f"\nSelected model: {best_model_name}")

    # 3. Evaluate baseline and winner ONCE on the held-out Test set
    baseline_pipe = Pipeline(
        [("prep", build_preprocessor()), ("model", candidates["Baseline (Most Frequent)"])]
    )
    baseline_pipe.fit(X_trainval, y_trainval)
    baseline_test_preds = baseline_pipe.predict(X_test)
    baseline_test_acc = accuracy_score(y_test, baseline_test_preds)
    baseline_test_prec = precision_score(
        y_test, baseline_test_preds, average="macro", zero_division=0
    )
    baseline_test_rec = recall_score(
        y_test, baseline_test_preds, average="macro", zero_division=0
    )
    baseline_test_f1 = f1_score(
        y_test, baseline_test_preds, average="macro", zero_division=0
    )

    eval_pipe = Pipeline(
        [("prep", build_preprocessor()), ("model", candidates[best_model_name])]
    )
    eval_pipe.fit(X_trainval, y_trainval)
    test_preds = eval_pipe.predict(X_test)
    test_acc = accuracy_score(y_test, test_preds)
    test_prec = precision_score(y_test, test_preds, average="macro", zero_division=0)
    test_rec = recall_score(y_test, test_preds, average="macro", zero_division=0)
    test_f1 = f1_score(y_test, test_preds, average="macro", zero_division=0)

    report_dict = classification_report(
        y_test, test_preds, labels=CLASS_LABELS, zero_division=0, output_dict=True
    )
    per_class_metrics = [
        {
            "class": label,
            "precision": round(float(report_dict[label]["precision"]), 4),
            "recall": round(float(report_dict[label]["recall"]), 4),
            "f1_score": round(float(report_dict[label]["f1-score"]), 4),
            "support": int(report_dict[label]["support"]),
        }
        for label in CLASS_LABELS
    ]

    print("\n=== Held-Out Test Set Results ===")
    print(
        f"Baseline Test -> Accuracy: {baseline_test_acc:.3f} | "
        f"Precision: {baseline_test_prec:.3f} | Recall: {baseline_test_rec:.3f} | "
        f"Macro F1: {baseline_test_f1:.3f}"
    )
    print(
        f"Winner   Test -> Accuracy: {test_acc:.3f} | "
        f"Precision: {test_prec:.3f} | Recall: {test_rec:.3f} | "
        f"Macro F1: {test_f1:.3f}"
    )
    print(
        f"Improvement   -> Accuracy: {test_acc - baseline_test_acc:+.3f} | "
        f"Precision: {test_prec - baseline_test_prec:+.3f} | "
        f"Recall: {test_rec - baseline_test_rec:+.3f} | "
        f"Macro F1: {test_f1 - baseline_test_f1:+.3f}"
    )

    print("\nClassification Report (Test Set):")
    print(
        classification_report(
            y_test, test_preds, labels=CLASS_LABELS, zero_division=0
        )
    )

    print("Confusion Matrix (rows = actual, cols = predicted):")
    cm = confusion_matrix(y_test, test_preds, labels=CLASS_LABELS)
    print(
        pd.DataFrame(
            cm,
            index=[f"Actual {c}" for c in CLASS_LABELS],
            columns=[f"Pred {c}" for c in CLASS_LABELS],
        ).to_string()
    )

    top_features = get_feature_importances(eval_pipe, top_n=10)
    if top_features is not None:
        print("\nTop 10 Most Important Features:")
        print(top_features.round(4).to_string(index=False))

    # 4. Refit selected pipeline on all 132 cleaned rows for future Streamlit app
    final_pipe = Pipeline(
        [("prep", build_preprocessor()), ("model", candidates[best_model_name])]
    )
    final_pipe.fit(X, y)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipe, MODEL_PATH)

    metadata = {
        "selected_model": best_model_name,
        "dataset_rows": int(len(df)),
        "feature_cols": FEATURE_COLS,
        "categorical_cols": CATEGORICAL_COLS,
        "numeric_cols": NUMERIC_COLS,
        "classes": list(final_pipe.classes_),
        "split_sizes": {
            "train": int(len(X_train)),
            "val": int(len(X_val)),
            "test": int(len(X_test)),
        },
        "test_metrics": {
            "baseline_accuracy": round(float(baseline_test_acc), 4),
            "baseline_precision_macro": round(float(baseline_test_prec), 4),
            "baseline_recall_macro": round(float(baseline_test_rec), 4),
            "baseline_f1_macro": round(float(baseline_test_f1), 4),
            "model_accuracy": round(float(test_acc), 4),
            "model_precision_macro": round(float(test_prec), 4),
            "model_recall_macro": round(float(test_rec), 4),
            "model_f1_macro": round(float(test_f1), 4),
        },
        "per_class_test_metrics": per_class_metrics,
        "cv_comparison": results.round(4).to_dict(orient="records"),
        "feature_info": build_feature_metadata(df),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"\nSaved trained pipeline to: {MODEL_PATH}")
    print(f"Saved model metadata to:   {METADATA_PATH}")

    # 5. Quick sanity-check predictions on 3 example user profiles
    samples = pd.DataFrame(
        [
            {
                "gender": "Male",
                "age": 32,
                "occupation": "Engineer",
                "sleep_duration": 7.8,
                "quality_of_sleep": 8,
                "physical_activity_level": 75,
                "stress_level": 4,
                "bmi_category": "Normal",
                "systolic_bp": 120,
                "diastolic_bp": 80,
                "heart_rate": 68,
                "daily_steps": 8500,
            },
            {
                "gender": "Female",
                "age": 50,
                "occupation": "Nurse",
                "sleep_duration": 6.0,
                "quality_of_sleep": 6,
                "physical_activity_level": 90,
                "stress_level": 8,
                "bmi_category": "Overweight",
                "systolic_bp": 140,
                "diastolic_bp": 95,
                "heart_rate": 75,
                "daily_steps": 10000,
            },
            {
                "gender": "Male",
                "age": 44,
                "occupation": "Salesperson",
                "sleep_duration": 6.4,
                "quality_of_sleep": 6,
                "physical_activity_level": 45,
                "stress_level": 7,
                "bmi_category": "Overweight",
                "systolic_bp": 130,
                "diastolic_bp": 85,
                "heart_rate": 72,
                "daily_steps": 6000,
            },
        ]
    )
    preds = final_pipe.predict(samples)
    probs = final_pipe.predict_proba(samples)
    classes = final_pipe.classes_

    print("\n=== Sample Predictions ===")
    for i, pred in enumerate(preds):
        prob_str = ", ".join(
            f"{cls}: {p:.0%}" for cls, p in zip(classes, probs[i])
        )
        print(f"Sample {i + 1} -> {pred} ({prob_str})")


if __name__ == "__main__":
    main()
