"""
eda.py
------
Section 1 — Exploratory Data Analysis (EDA).

Exports
-------
run_eda(train_raw, test_raw) -> None
    Prints structure info and saves all EDA visualisations.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from config import CAT_COLS, NUM_COLS, TARGET
from utils  import save_fig, section, subsection


def _print_structure(train_raw: pd.DataFrame, test_raw: pd.DataFrame) -> None:
    """Display shape, head, info, and descriptive statistics."""
    subsection("1.1  Loading Data")
    print(f"Training set : {train_raw.shape[0]:,} rows x {train_raw.shape[1]} columns")
    print(f"Test set     : {test_raw.shape[0]:,} rows x {test_raw.shape[1]} columns")

    subsection("1.2  First 5 Rows")
    print(train_raw.head())

    subsection("1.3  Dataset Info")
    train_raw.info()

    subsection("1.4  Descriptive Statistics (numerical)")
    print(train_raw.describe().T.to_string())


def _check_missing(train_raw: pd.DataFrame) -> None:
    """Report missing values."""
    subsection("1.5  Missing Values")
    missing = train_raw.isnull().sum()
    print(
        missing[missing > 0]
        if missing.any()
        else "No missing values found [OK]"
    )


def _plot_class_distribution(train_raw: pd.DataFrame) -> None:
    """Bar chart + pie chart of Normal vs Attack."""
    subsection("1.6  Class Distribution")
    counts = train_raw[TARGET].value_counts().sort_index()
    labels = ["Normal (0)", "Attack (1)"]
    pcts   = counts.values / counts.values.sum() * 100

    print(f"  Normal : {counts[0]:,}  ({pcts[0]:.1f}%)")
    print(f"  Attack : {counts[1]:,}  ({pcts[1]:.1f}%)")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    fig.suptitle("Class Distribution -- Training Set", fontsize=13, fontweight="bold")

    # Bar chart
    axes[0].bar(labels, counts.values,
                color=["#4CAF50", "#E53935"], edgecolor="white", linewidth=0.8, zorder=3)
    for i, (v, p) in enumerate(zip(counts.values, pcts)):
        axes[0].text(i, v + 200, f"{v:,}\n({p:.1f}%)", ha="center", va="bottom", fontsize=10)
    axes[0].set_title("Bar Chart")
    axes[0].set_ylabel("Count")
    axes[0].grid(axis="y", alpha=0.4)

    # Pie chart
    axes[1].pie(counts.values, labels=labels, autopct="%1.1f%%",
                colors=["#4CAF50", "#E53935"], startangle=90,
                wedgeprops=dict(edgecolor="white", linewidth=1.5))
    axes[1].set_title("Pie Chart")

    plt.tight_layout()
    save_fig("01_class_distribution.png")


def _plot_categorical_features(train_raw: pd.DataFrame) -> None:
    """Horizontal bar charts for the top 15 values of each categorical column."""
    subsection("1.7  Categorical Feature Analysis")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Categorical Feature Distributions", fontsize=13, fontweight="bold")

    for ax, col in zip(axes, CAT_COLS):
        vc = train_raw[col].value_counts().head(15)
        ax.barh(vc.index[::-1], vc.values[::-1], color="#5C6BC0")
        ax.set_title(col)
        ax.set_xlabel("Count")
        print(f"\n  Top values in '{col}':\n{vc.head(8).to_string()}")

    plt.tight_layout()
    save_fig("02_categorical_distributions.png")


def _plot_numerical_distributions(train_raw: pd.DataFrame) -> None:
    """Histogram + KDE for each numerical feature."""
    subsection("1.8  Numerical Feature Distributions (histogram + KDE)")
    n, nc = len(NUM_COLS), 4
    nr    = (n + nc - 1) // nc

    fig, axes = plt.subplots(nr, nc, figsize=(17, nr * 3))
    axes = axes.flatten()

    for i, col in enumerate(NUM_COLS):
        data = train_raw[col]
        axes[i].hist(data, bins=50, color="#26A69A", edgecolor="none", density=True, alpha=0.7)
        data.plot.kde(ax=axes[i], color="#00695C", linewidth=1.8)
        axes[i].set_title(f"{col}  (skew={data.skew():.2f})")
        axes[i].set_xlabel("")
        axes[i].grid(alpha=0.3)

    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.suptitle("Numerical Feature Distributions", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    save_fig("03_numerical_distributions.png")


def _print_skewness(train_raw: pd.DataFrame) -> None:
    """Print skewness table for all numerical features."""
    subsection("1.9  Skewness of Numerical Features")
    skew = train_raw[NUM_COLS].skew().sort_values(ascending=False)
    print(skew.to_string())


def _plot_correlation_heatmap(train_raw: pd.DataFrame) -> None:
    """Lower-triangle Pearson correlation heatmap."""
    subsection("1.10  Correlation Heatmap")
    fig, ax  = plt.subplots(figsize=(13, 10))
    corr     = train_raw[NUM_COLS + [TARGET]].corr()
    mask     = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, linewidths=0.5, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Pearson Correlation Heatmap", fontsize=13, fontweight="bold")
    plt.tight_layout()
    save_fig("04_correlation_heatmap.png")


def _plot_boxplots_by_class(train_raw: pd.DataFrame) -> None:
    """Box plots for each numerical feature split by class label."""
    subsection("1.11  Numerical Features vs Label (Box Plots)")
    n, nc = len(NUM_COLS), 4
    nr    = (n + nc - 1) // nc

    fig, axes = plt.subplots(nr, nc, figsize=(17, nr * 3.5))
    axes = axes.flatten()

    for i, col in enumerate(NUM_COLS):
        temp = train_raw[[col, TARGET]].copy()
        temp[TARGET] = temp[TARGET].map({0: "Normal", 1: "Attack"})
        sns.boxplot(x=TARGET, y=col, data=temp,
                    palette={"Normal": "#66BB6A", "Attack": "#EF5350"},
                    ax=axes[i], fliersize=1.5)
        axes[i].set_title(col)
        axes[i].set_xlabel("")

    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.suptitle("Feature Distribution by Class", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    save_fig("05_boxplots_by_class.png")


def _print_insights() -> None:
    """Print a concise summary of EDA findings."""
    subsection("1.12  EDA Key Insights")
    print("""
  1. CLASS BALANCE  : Normal ~70%, Attack ~30% in training. SMOTE will balance.
  2. SKEWNESS       : sbytes, dbytes, sload, dload, smean, dmean are right-skewed
                      --> StandardScaler / IQR clipping needed.
  3. TTL FIELDS     : sttl and dttl are the strongest class separators.
  4. PROTOCOL MIX   : tcp dominates; exotic protocols appear mostly in attacks.
  5. CORRELATIONS   : sbytes<->smean, dbytes<->dmean are highly correlated (>0.8)
                      --> potential redundancy.
  6. sinpkt         : Inter-packet interval is a strong attack discriminator.
""")


# ─────────────────────────────────────────────────────────────────────────────
#  PUBLIC ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
def run_eda(train_raw: pd.DataFrame, test_raw: pd.DataFrame) -> None:
    """
    Run the full EDA pipeline.

    Parameters
    ----------
    train_raw : pd.DataFrame  Raw training DataFrame.
    test_raw  : pd.DataFrame  Raw test DataFrame.
    """
    section("SECTION 1 -- EXPLORATORY DATA ANALYSIS (EDA)")

    _print_structure(train_raw, test_raw)
    _check_missing(train_raw)
    _plot_class_distribution(train_raw)
    _plot_categorical_features(train_raw)
    _plot_numerical_distributions(train_raw)
    _print_skewness(train_raw)
    _plot_correlation_heatmap(train_raw)
    _plot_boxplots_by_class(train_raw)
    _print_insights()
