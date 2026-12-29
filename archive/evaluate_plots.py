import argparse
from pathlib import Path
import sys

import numpy as np
import matplotlib

# Parse --no-show before importing pyplot so headless runs don't block on GUI windows.
_parser = argparse.ArgumentParser(
    description="Generate validation/test curve plots and confusion matrices."
)
_parser.add_argument(
    "--no-show",
    action="store_true",
    help="Save PNG images without opening interactive matplotlib windows.",
)
_args, _ = _parser.parse_known_args()
if _args.no_show:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import (
    StratifiedKFold,
    learning_curve,
    train_test_split,
    validation_curve,
)
from sklearn.pipeline import Pipeline

# Import shared helpers from train_model.py in the same folder
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from train_model import (
    CLASS_LABELS,
    FEATURE_COLS,
    RANDOM_STATE,
    TARGET_COL,
    build_preprocessor,
    evaluate_models,
    get_candidate_models,
    load_cleaned_data,
)

PLOTS_DIR = BASE_DIR / "plots"


def plot_learning_and_validation_curves(
    X_trainval,
    y_trainval,
    test_f1: float,
    baseline_f1: float,
    model_name: str,
    save_path: Path,
) -> None:
    """Plot Train vs. CV/Validation learning curve and C-regularization validation curve."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    pipe = Pipeline(
        [
            ("prep", build_preprocessor()),
            ("model", get_candidate_models()[model_name]),
        ]
    )

    # 1. Learning curve (Train vs. CV Validation Macro F1 as data grows)
    train_sizes, lc_train, lc_val = learning_curve(
        pipe,
        X_trainval,
        y_trainval,
        cv=cv,
        train_sizes=np.linspace(0.25, 1.0, 8),
        scoring="f1_macro",
    )
    lc_train_mean = lc_train.mean(axis=1)
    lc_train_std = lc_train.std(axis=1)
    lc_val_mean = lc_val.mean(axis=1)
    lc_val_std = lc_val.std(axis=1)

    # 2. Validation curve across regularization strength C
    c_values = np.logspace(-2, 2, 9)
    vc_train, vc_val = validation_curve(
        pipe,
        X_trainval,
        y_trainval,
        param_name="model__C",
        param_range=c_values,
        cv=cv,
        scoring="f1_macro",
    )
    vc_train_mean = vc_train.mean(axis=1)
    vc_train_std = vc_train.std(axis=1)
    vc_val_mean = vc_val.mean(axis=1)
    vc_val_std = vc_val.std(axis=1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=140)
    fig.patch.set_facecolor("white")

    # Left panel: Learning curve
    ax1.plot(
        train_sizes, lc_train_mean, "o-", color="#1f77b4", linewidth=2, label="Train (Macro F1)"
    )
    ax1.fill_between(
        train_sizes,
        np.clip(lc_train_mean - lc_train_std, 0, 1),
        np.clip(lc_train_mean + lc_train_std, 0, 1),
        color="#1f77b4",
        alpha=0.14,
    )
    ax1.plot(
        train_sizes,
        lc_val_mean,
        "s-",
        color="#ff7f0e",
        linewidth=2,
        label="5-Fold CV Val (Macro F1)",
    )
    ax1.fill_between(
        train_sizes,
        np.clip(lc_val_mean - lc_val_std, 0, 1),
        np.clip(lc_val_mean + lc_val_std, 0, 1),
        color="#ff7f0e",
        alpha=0.14,
    )
    ax1.axhline(
        test_f1,
        color="#2ca02c",
        linestyle="--",
        linewidth=1.8,
        label=f"Held-out Test ({test_f1:.3f})",
    )
    ax1.axhline(
        baseline_f1,
        color="#d62728",
        linestyle=":",
        linewidth=1.8,
        label=f"Baseline ({baseline_f1:.3f})",
    )
    ax1.set_title(f"Learning Curve — {model_name}", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Training Rows per Fold")
    ax1.set_ylabel("Macro F1 Score")
    ax1.set_ylim(0.15, 1.05)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8.5)

    # Right panel: Validation curve (regularization C)
    ax2.semilogx(
        c_values, vc_train_mean, "o-", color="#1f77b4", linewidth=2, label="Train (Macro F1)"
    )
    ax2.fill_between(
        c_values,
        np.clip(vc_train_mean - vc_train_std, 0, 1),
        np.clip(vc_train_mean + vc_train_std, 0, 1),
        color="#1f77b4",
        alpha=0.14,
    )
    ax2.semilogx(
        c_values,
        vc_val_mean,
        "s-",
        color="#ff7f0e",
        linewidth=2,
        label="5-Fold CV Val (Macro F1)",
    )
    ax2.fill_between(
        c_values,
        np.clip(vc_val_mean - vc_val_std, 0, 1),
        np.clip(vc_val_mean + vc_val_std, 0, 1),
        color="#ff7f0e",
        alpha=0.14,
    )
    ax2.axvline(
        1.0,
        color="#555555",
        linestyle="-.",
        linewidth=1.5,
        label="Chosen C = 1.0",
    )
    ax2.axhline(
        test_f1,
        color="#2ca02c",
        linestyle="--",
        linewidth=1.8,
        label=f"Held-out Test ({test_f1:.3f})",
    )
    ax2.set_title("Validation Curve — Regularization (C)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("C (log scale: smaller = stronger regularization)")
    ax2.set_ylabel("Macro F1 Score")
    ax2.set_ylim(0.15, 1.05)
    ax2.grid(True, which="both", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(save_path, dpi=140, bbox_inches="tight")


def draw_confusion_matrix(ax, y_true, y_pred, title: str) -> None:
    """Draw a clean matplotlib confusion matrix heatmap with counts and row %."""
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_LABELS)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)

    im = ax.imshow(cm_pct, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04, format=lambda x, _: f"{x:.0%}")

    ax.set(
        xticks=np.arange(len(CLASS_LABELS)),
        yticks=np.arange(len(CLASS_LABELS)),
        xticklabels=CLASS_LABELS,
        yticklabels=CLASS_LABELS,
        xlabel="Predicted Label",
        ylabel="Actual Label",
        title=title,
    )
    ax.title.set_fontsize(11.5)
    ax.title.set_fontweight("bold")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            text_color = "white" if cm_pct[i, j] > 0.55 else "#1a1a1a"
            ax.text(
                j,
                i,
                f"{cm[i, j]}\n({cm_pct[i, j]:.0%})",
                ha="center",
                va="center",
                color=text_color,
                fontsize=11,
                fontweight="bold",
            )


def plot_confusion_matrices(
    y_val,
    val_preds,
    y_test,
    test_preds,
    model_name: str,
    save_path: Path,
) -> None:
    """Save side-by-side Validation and Held-Out Test confusion matrices."""
    val_acc = accuracy_score(y_val, val_preds)
    val_f1 = f1_score(y_val, val_preds, average="macro")
    test_acc = accuracy_score(y_test, test_preds)
    test_f1 = f1_score(y_test, test_preds, average="macro")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.9), dpi=140)
    fig.patch.set_facecolor("white")

    draw_confusion_matrix(
        ax1,
        y_val,
        val_preds,
        f"Validation Set (n={len(y_val)})\nAcc: {val_acc:.1%} | Macro F1: {val_f1:.3f}",
    )
    draw_confusion_matrix(
        ax2,
        y_test,
        test_preds,
        f"Held-Out Test Set (n={len(y_test)})\nAcc: {test_acc:.1%} | Macro F1: {test_f1:.3f}",
    )

    fig.suptitle(f"Confusion Matrices — {model_name}", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(save_path, dpi=140, bbox_inches="tight")


def plot_model_comparison(results_df, test_acc: float, test_f1: float, save_path: Path) -> None:
    """Plot baseline vs candidate models (CV Accuracy, CV Macro F1, Group CV Macro F1)."""
    plot_df = results_df.iloc[::-1].reset_index(drop=True)  # best model at top
    y_pos = np.arange(len(plot_df))
    bar_h = 0.26

    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=140)
    fig.patch.set_facecolor("white")

    ax.barh(
        y_pos + bar_h,
        plot_df["cv_acc_mean"],
        height=bar_h,
        color="#4c78a8",
        label="5-Fold CV Accuracy",
    )
    ax.barh(
        y_pos,
        plot_df["cv_f1_macro_mean"],
        height=bar_h,
        color="#f58518",
        label="5-Fold CV Macro F1",
    )
    ax.barh(
        y_pos - bar_h,
        plot_df["group_cv_f1_macro"],
        height=bar_h,
        color="#54a24b",
        label="Group CV Macro F1",
    )

    ax.axvline(
        test_f1,
        color="#2ca02c",
        linestyle="--",
        linewidth=1.4,
        alpha=0.85,
        label=f"Winner Test Macro F1 ({test_f1:.3f})",
    )
    ax.axvline(
        test_acc,
        color="#1f4e79",
        linestyle=":",
        linewidth=1.4,
        alpha=0.85,
        label=f"Winner Test Acc ({test_acc:.3f})",
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["model"], fontsize=9.5)
    ax.set_xlabel("Score")
    ax.set_xlim(0, 1.0)
    ax.set_title("Model Comparison (Baseline vs Candidates)", fontsize=12.5, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(save_path, dpi=140, bbox_inches="tight")


def main() -> None:
    df = load_cleaned_data()
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    # Match the exact stratified 60 / 20 / 20 split from train_model.py
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval,
        y_trainval,
        test_size=0.25,
        stratify=y_trainval,
        random_state=RANDOM_STATE,
    )

    results = evaluate_models(X_train, y_train, X_val, y_val, X_trainval, y_trainval)
    best_model_name = "Logistic Regression"

    candidates = get_candidate_models()

    # Validation predictions (fit on Train only)
    val_pipe = Pipeline(
        [("prep", build_preprocessor()), ("model", candidates[best_model_name])]
    )
    val_pipe.fit(X_train, y_train)
    val_preds = val_pipe.predict(X_val)

    # Test predictions + baseline (fit on Train+Val)
    baseline_pipe = Pipeline(
        [("prep", build_preprocessor()), ("model", candidates["Baseline (Most Frequent)"])]
    )
    baseline_pipe.fit(X_trainval, y_trainval)
    baseline_test_preds = baseline_pipe.predict(X_test)
    baseline_f1 = f1_score(y_test, baseline_test_preds, average="macro")

    test_pipe = Pipeline(
        [("prep", build_preprocessor()), ("model", candidates[best_model_name])]
    )
    test_pipe.fit(X_trainval, y_trainval)
    test_preds = test_pipe.predict(X_test)
    test_acc = accuracy_score(y_test, test_preds)
    test_f1 = f1_score(y_test, test_preds, average="macro")

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    curves_path = PLOTS_DIR / "learning_and_validation_curves.png"
    cm_path = PLOTS_DIR / "confusion_matrices.png"
    comp_path = PLOTS_DIR / "model_comparison.png"

    plot_learning_and_validation_curves(
        X_trainval, y_trainval, test_f1, baseline_f1, best_model_name, curves_path
    )
    plot_confusion_matrices(y_val, val_preds, y_test, test_preds, best_model_name, cm_path)
    plot_model_comparison(results, test_acc, test_f1, comp_path)

    print("Saved plots:")
    print(f"  - {curves_path}")
    print(f"  - {cm_path}")
    print(f"  - {comp_path}")

    if not _args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
