"""
evaluation.py
-------------
Section 4 -- Model evaluation, confusion matrices, PR curves, and comparison plots.

Exports
-------
evaluate_model(name, y_true, y_pred, y_prob) -> dict
    Computes and prints all metrics; returns a result dict.

run_evaluation(results, rf_model, selected_feats) -> pd.DataFrame
    Generates all Section 4 plots and prints the comparison table.
"""

from __future__ import annotations

import os

import numpy  as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, fbeta_score,
    confusion_matrix, precision_recall_curve, auc, classification_report,
)

from config import OUTPUT_DIR
from utils  import save_fig, section, subsection


# ─────────────────────────────────────────────────────────────────────────────
#  METRIC COMPUTATION
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_model(
    name:   str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
) -> dict:
    """
    Compute all required metrics and print the classification report.

    Parameters
    ----------
    name   : Model name (used as a label in tables and plots).
    y_true : Ground-truth labels.
    y_pred : Hard predictions (0 / 1).
    y_prob : Predicted probabilities for the positive class (optional).

    Returns
    -------
    dict with keys: Model, Accuracy, Precision, Recall, F2 Score,
                    F2-Macro, AUC-PR, _y_true, _y_pred, _y_prob, _cm.
    """
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f2   = fbeta_score(y_true, y_pred, beta=2, zero_division=0)
    f2m  = fbeta_score(y_true, y_pred, beta=2, average="macro", zero_division=0)

    if y_prob is not None:
        p_curve, r_curve, _ = precision_recall_curve(y_true, y_prob)
        auc_pr = auc(r_curve, p_curve)
    else:
        auc_pr = float("nan")

    print(f"\n  [{name}]")
    print(classification_report(y_true, y_pred,
                                target_names=["Normal", "Attack"],
                                zero_division=0))
    return {
        "Model":     name,
        "Accuracy":  round(acc,  4),
        "Precision": round(prec, 4),
        "Recall":    round(rec,  4),
        "F2 Score":  round(f2,   4),
        "F2-Macro":  round(f2m,  4),
        "AUC-PR":    round(auc_pr, 4) if not np.isnan(auc_pr) else "N/A",
        # Private fields used by plotting helpers
        "_y_true":   y_true,
        "_y_pred":   y_pred,
        "_y_prob":   y_prob,
        "_cm":       confusion_matrix(y_true, y_pred),
    }


# ─────────────────────────────────────────────────────────────────────────────
#  PLOTTING HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _print_summary_table(results: list[dict]) -> pd.DataFrame:
    """Build and print a sorted comparison table; save to CSV."""
    subsection("4.1  Performance Summary Table")
    summary_cols = ["Model", "Accuracy", "Precision", "Recall",
                    "F2 Score", "F2-Macro", "AUC-PR"]
    df = pd.DataFrame([{c: r[c] for c in summary_cols} for r in results])
    df = df.sort_values("F2 Score", ascending=False).reset_index(drop=True)

    pd.set_option("display.max_columns", 10)
    pd.set_option("display.width", 120)
    print(df.to_string(index=False))

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df.to_csv(os.path.join(OUTPUT_DIR, "model_comparison.csv"), index=False)
    return df


def _plot_confusion_matrices(results: list[dict]) -> None:
    """One heat-map per model, arranged in a 4-column grid."""
    subsection("4.2  Confusion Matrices")
    n_models = len(results)
    nc2 = 4
    nr2 = (n_models + nc2 - 1) // nc2

    fig, axes = plt.subplots(nr2, nc2, figsize=(nc2 * 4.5, nr2 * 4))
    axes = axes.flatten()

    for i, res in enumerate(results):
        sns.heatmap(res["_cm"], annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Normal", "Attack"],
                    yticklabels=["Normal", "Attack"],
                    ax=axes[i], cbar=False, linewidths=0.5)
        axes[i].set_title(res["Model"], fontsize=10, fontweight="bold")
        axes[i].set_xlabel("Predicted")
        axes[i].set_ylabel("Actual")

    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.suptitle("Confusion Matrices -- All Models",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    save_fig("08_confusion_matrices.png")


def _plot_pr_curves(results: list[dict]) -> None:
    """Overlaid Precision-Recall curves for all models that provide probabilities."""
    subsection("4.3  Precision-Recall Curves")
    fig, ax = plt.subplots(figsize=(10, 7))
    colors  = plt.cm.tab10.colors

    for i, res in enumerate(results):
        if res["_y_prob"] is None:
            continue
        p, r, _ = precision_recall_curve(res["_y_true"], res["_y_prob"])
        auc_val  = auc(r, p)
        ax.plot(r, p, lw=2, color=colors[i % len(colors)],
                label=f"{res['Model']}  (AUC={auc_val:.3f})")

    ax.set_xlabel("Recall",    fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Precision-Recall Curves (Attack class)",
                 fontsize=13, fontweight="bold")
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    save_fig("09_pr_curves.png")


def _plot_metric_bars(summary_df: pd.DataFrame) -> None:
    """Grouped bar chart comparing all metrics across all models."""
    subsection("4.4  Metric Comparison Bar Chart")
    metrics  = ["Accuracy", "Precision", "Recall", "F2 Score", "F2-Macro"]
    x        = np.arange(len(summary_df))
    bar_w    = 0.15
    fig, ax  = plt.subplots(figsize=(16, 6))

    for k, m in enumerate(metrics):
        vals = summary_df[m].astype(float).values
        ax.bar(x + k * bar_w, vals, bar_w, label=m, zorder=3)

    ax.set_xticks(x + bar_w * (len(metrics) - 1) / 2)
    ax.set_xticklabels(summary_df["Model"], rotation=20, ha="right", fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_title("Model Performance Comparison", fontsize=13, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(axis="y", alpha=0.4, zorder=0)
    plt.tight_layout()
    save_fig("10_metric_comparison.png")


def _plot_feature_importance(rf_model, selected_feats: list[str]) -> None:
    """Horizontal bar chart of Random Forest feature importances."""
    subsection("4.5  Feature Importance -- Random Forest")
    fi = pd.Series(rf_model.feature_importances_, index=selected_feats)
    fi = fi.sort_values(ascending=False)
    print(fi.to_string())

    fig, ax = plt.subplots(figsize=(10, 5))
    fi.plot.bar(ax=ax, color="#7E57C2", edgecolor="white")
    ax.set_title("Feature Importance -- Random Forest",
                 fontsize=12, fontweight="bold")
    ax.set_ylabel("Importance")
    ax.set_xticklabels(fi.index, rotation=35, ha="right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    save_fig("11_feature_importance.png")


# ─────────────────────────────────────────────────────────────────────────────
#  PUBLIC ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def run_evaluation(
    results:        list[dict],
    rf_model,
    selected_feats: list[str],
) -> pd.DataFrame:
    """
    Generate all Section 4 evaluation outputs.

    Parameters
    ----------
    results        : list of result dicts from models.train_all_models().
    rf_model       : Fitted RandomForestClassifier (for feature importance).
    selected_feats : Feature names after selection step.

    Returns
    -------
    summary_df : pd.DataFrame  Metrics table, sorted by F2 Score descending.
    """
    section("SECTION 4 -- MODEL EVALUATION")

    summary_df = _print_summary_table(results)
    _plot_confusion_matrices(results)
    _plot_pr_curves(results)
    _plot_metric_bars(summary_df)
    _plot_feature_importance(rf_model, selected_feats)

    return summary_df
