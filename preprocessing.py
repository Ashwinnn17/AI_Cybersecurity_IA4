"""
preprocessing.py
----------------
Section 2 -- Data Preprocessing pipeline.

Exports
-------
run_preprocessing(train_raw, test_raw)
    -> X_train_res, y_train_res, X_test_sc, y_test, selected_feats, scaler, encoders
"""

from __future__ import annotations

import numpy  as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder, StandardScaler

from config import (
    CAT_COLS, NUM_COLS, TARGET,
    RANDOM_STATE,
    OUTLIER_LOWER_QUANTILE, OUTLIER_UPPER_QUANTILE,
    CORR_THRESHOLD,
)
from utils import save_fig, section, subsection

# Optional SMOTE
try:
    from imblearn.over_sampling import SMOTE
    _SMOTE_AVAILABLE = True
except ImportError:
    _SMOTE_AVAILABLE = False
    print("[WARN] imbalanced-learn not found -- SMOTE step will be skipped.")


# ─────────────────────────────────────────────────────────────────────────────
#  STEP FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def _handle_missing(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Impute missing values: median for numerics, mode for categoricals."""
    subsection("2.1  Missing Value Handling")
    for df, name in [(train, "Train"), (test, "Test")]:
        mv = df.isnull().sum()
        if mv.any():
            for col in NUM_COLS:
                if df[col].isnull().any():
                    df[col].fillna(df[col].median(), inplace=True)
            for col in CAT_COLS:
                if df[col].isnull().any():
                    df[col].fillna(df[col].mode()[0], inplace=True)
            print(f"  {name}: imputation applied.")
        else:
            print(f"  {name}: no missing values -- nothing to impute [OK]")
    return train, test


def _encode_categoricals(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, LabelEncoder]]:
    """
    Label-encode categorical columns.
    Encoder is fitted on combined (train + test) unique values to avoid
    unseen-label errors at inference time.
    """
    subsection("2.2  Label Encoding Categorical Features")
    encoders: dict[str, LabelEncoder] = {}
    for col in CAT_COLS:
        le = LabelEncoder()
        combined = pd.concat([train[col], test[col]], ignore_index=True)
        le.fit(combined)
        train[col] = le.transform(train[col])
        test[col]  = le.transform(test[col])
        encoders[col] = le
        print(f"  '{col}' -> {len(le.classes_)} unique categories encoded")
    return train, test, encoders


def _clip_outliers(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Clip numerical columns to [p01, p99] of the training distribution.
    The same bounds are applied to the test set to prevent data leakage.
    """
    subsection("2.3  Outlier Handling (IQR clipping on training set)")
    clip_bounds: dict = {}
    for col in NUM_COLS:
        lo = train[col].quantile(OUTLIER_LOWER_QUANTILE)
        hi = train[col].quantile(OUTLIER_UPPER_QUANTILE)
        clip_bounds[col] = (lo, hi)
        orig_range = train[col].max() - train[col].min()
        train[col] = train[col].clip(lo, hi)
        test[col]  = test[col].clip(lo, hi)
        new_range  = train[col].max() - train[col].min()
        print(f"  {col:12s} : range {orig_range:.2f} -> {new_range:.2f}")
    return train, test, clip_bounds


def _select_features(train: pd.DataFrame) -> list[str]:
    """
    Keep features whose absolute Pearson correlation with the target
    exceeds CORR_THRESHOLD. Falls back to all features if too few survive.
    """
    subsection("2.4  Feature Selection (correlation with target)")
    all_feats = CAT_COLS + NUM_COLS
    corr = train[all_feats + [TARGET]].corr()[TARGET].drop(TARGET).abs()
    selected = corr[corr > CORR_THRESHOLD].index.tolist()

    print(f"\n  Features with |corr| > {CORR_THRESHOLD} ({len(selected)} selected):")
    for f in selected:
        print(f"    {f:15s}  corr = {corr[f]:.4f}")

    if len(selected) < 5:
        selected = all_feats
        print("  [WARN] Too few features selected -- reverting to all features.")
    return selected


def _scale_features(
    X_train: np.ndarray, X_test: np.ndarray
) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
    """Fit StandardScaler on training data and apply to both splits."""
    subsection("2.6  Feature Scaling (StandardScaler)")
    scaler     = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)
    print("  StandardScaler fitted on training set; applied to test set.")
    return X_train_sc, X_test_sc, scaler


def _apply_smote(
    X_train: np.ndarray, y_train: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Oversample the minority class with SMOTE.
    Falls back to the original arrays when imbalanced-learn is not installed.
    """
    subsection("2.7  Class Imbalance -- SMOTE")
    print(f"  Before SMOTE -- Normal: {(y_train==0).sum():,}  Attack: {(y_train==1).sum():,}")

    if _SMOTE_AVAILABLE:
        smote = SMOTE(random_state=RANDOM_STATE)
        X_res, y_res = smote.fit_resample(X_train, y_train)
        print(f"  After  SMOTE -- Normal: {(y_res==0).sum():,}  Attack: {(y_res==1).sum():,}")
    else:
        X_res, y_res = X_train, y_train
        print("  SMOTE skipped -- class_weight='balanced' used inside individual models.")

    # Visualise before / after
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, y, title in [
        (axes[0], y_train, "Before SMOTE"),
        (axes[1], y_res,   "After  SMOTE"),
    ]:
        vc = pd.Series(y).value_counts().sort_index()
        ax.bar(["Normal", "Attack"], vc.values, color=["#4CAF50", "#E53935"])
        ax.set_title(title)
        ax.set_ylabel("Count")
        ax.grid(axis="y", alpha=0.3)
        for i, v in enumerate(vc.values):
            ax.text(i, v + 100, f"{v:,}", ha="center")

    plt.suptitle("Class Balance: Before vs After SMOTE", fontsize=12, fontweight="bold")
    plt.tight_layout()
    save_fig("06_smote_balance.png")

    return X_res, y_res


# ─────────────────────────────────────────────────────────────────────────────
#  PUBLIC ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def run_preprocessing(train_raw: pd.DataFrame, test_raw: pd.DataFrame):
    """
    Full preprocessing pipeline.

    Parameters
    ----------
    train_raw, test_raw : pd.DataFrame  Raw DataFrames from CSV.

    Returns
    -------
    X_train_res  : np.ndarray  SMOTE-resampled, scaled training features.
    y_train_res  : np.ndarray  Corresponding labels.
    X_test_sc    : np.ndarray  Scaled test features.
    y_test       : np.ndarray  Test labels.
    selected_feats : list[str] Feature names after selection.
    scaler       : StandardScaler  Fitted scaler (for inference).
    encoders     : dict[str, LabelEncoder]  Fitted encoders (for inference).
    """
    section("SECTION 2 -- DATA PREPROCESSING")

    train, test = train_raw.copy(), test_raw.copy()

    # Step 1 – missing values
    train, test = _handle_missing(train, test)

    # Step 2 – encode categoricals
    train, test, encoders = _encode_categoricals(train, test)

    # Step 3 – outlier clipping
    train, test, _ = _clip_outliers(train, test)

    # Step 4 – feature selection
    selected_feats = _select_features(train)

    # Step 5 – build numpy arrays
    subsection("2.5  Build Feature Matrices")
    X_train_raw = train[selected_feats].values
    y_train     = train[TARGET].values
    X_test_raw  = test[selected_feats].values
    y_test      = test[TARGET].values
    print(f"  X_train: {X_train_raw.shape}   X_test: {X_test_raw.shape}")

    # Step 6 – scaling
    X_train_sc, X_test_sc, scaler = _scale_features(X_train_raw, X_test_raw)

    # Step 7 – SMOTE
    X_train_res, y_train_res = _apply_smote(X_train_sc, y_train)

    return X_train_res, y_train_res, X_test_sc, y_test, selected_feats, scaler, encoders
