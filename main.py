"""
main.py
-------
Entry point for the NIDS pipeline.

Run from the AICS_IA4 directory:
    python main.py

This script:
  1. Loads the raw CSV files.
  2. Calls eda.run_eda()           -- Section 1
  3. Calls preprocessing.run_preprocessing() -- Section 2
  4. Calls models.train_all_models()         -- Section 3
  5. Calls evaluation.run_evaluation()       -- Section 4
  6. Prints Section 5 conclusions.
"""

import os
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")           # non-interactive backend -- saves PNGs, no display needed

import pandas as pd
import numpy  as np

# ── Local modules ─────────────────────────────────────────────────────────────
from config        import TRAIN_FILE, TEST_FILE, OUTPUT_DIR, RANDOM_STATE
from utils         import section, subsection
from eda           import run_eda
from preprocessing import run_preprocessing
from models        import train_all_models
from evaluation    import run_evaluation

np.random.seed(RANDOM_STATE)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
#  SECTION 5 — CONCLUSIONS  (inline; no separate module needed)
# ─────────────────────────────────────────────────────────────────────────────

def print_conclusions(summary_df: pd.DataFrame) -> None:
    section("SECTION 5 -- ANALYSIS AND CONCLUSIONS")

    best = summary_df.iloc[0]
    print(f"""
  BEST MODEL : {best['Model']}
  Accuracy   = {best['Accuracy']:.4f}
  Precision  = {best['Precision']:.4f}
  Recall     = {best['Recall']:.4f}
  F2 Score   = {best['F2 Score']:.4f}
  AUC-PR     = {best['AUC-PR']}
""")

    print("""
5.1  BEST-PERFORMING MODEL
--------------------------
  Tree-based ensembles (Random Forest, Gradient Boosting) and the DNN typically
  outperform linear models on network traffic data because they capture non-linear
  interactions between protocol state, byte-count ratios, and TTL values.

5.2  PRECISION vs RECALL TRADE-OFF
------------------------------------
  In a NIDS context, Recall is more critical than Precision.
  A missed attack (False Negative) is far more dangerous than a false alarm.
  F2 Score weights Recall 2x more than Precision, hence chosen as primary metric.

5.3  IMPACT OF PREPROCESSING STEPS
-------------------------------------
  - Label Encoding   : Allowed tree/kernel models to use categorical features.
  - IQR Clipping     : Reduced extreme burst traffic influence on KNN / SVM.
  - StandardScaler   : Critical for LR, KNN, SVM, and DNN convergence.
  - SMOTE            : Balanced class distribution -- improved minority-class recall.
  - Feature Selection: Removed near-zero information features, reducing overfitting.

5.4  MODEL BEHAVIOUR INSIGHTS
-------------------------------
  - Logistic Regression : Fast, interpretable; misses non-linear patterns.
  - Naive Bayes         : Very fast; feature-independence assumption is violated
                          (sbytes<->smean), which hurts precision.
  - KNN (k=7)           : Competitive accuracy; slow inference at scale.
  - SVM (RBF)           : Strong recall; O(n^2) memory forces subset training.
  - Decision Tree       : Interpretable; prone to overfit without depth limits.
  - Random Forest       : Best overall balance (accuracy, AUC-PR, recall).
  - Gradient Boosting   : Strong; iterative correction helps minority class.
  - DNN                 : Best for complex non-linear patterns; needs GPU at scale.

5.5  REAL-WORLD DEPLOYMENT CONSIDERATIONS
-------------------------------------------
  - LATENCY         : DNN/SVM slowest at inference. RF best speed-vs-accuracy.
  - CONCEPT DRIFT   : Retrain monthly with fresh labelled traffic captures.
  - EXPLAINABILITY  : Use RF + SHAP values for regulatory compliance.
  - THRESHOLD TUNING: Lower from 0.5 to ~0.35 to increase Recall further.
  - PIPELINE EXPORT : Save scaler/encoders with joblib to prevent train-serve skew.
  - DATA PRIVACY    : Anonymise source/dest IPs before logging or retraining.

5.6  FURTHER IMPROVEMENTS
---------------------------
  [*] XGBoost / LightGBM / CatBoost  : Often 1-2pp better than sklearn GB.
  [*] Stacking / Blending             : Combine RF + DNN probabilities.
  [*] LSTM / Autoencoder              : Temporal anomaly detection.
  [*] Optuna / GridSearchCV           : Systematic hyperparameter search.
  [*] SHAP / LIME                     : Post-hoc model explainability.
  [*] Feature Engineering             : Ratio features (sbytes/dbytes, etc.).
  [*] Online Learning                 : River for streaming traffic data.
  [*] Federated Learning              : Train without centralising raw logs.
""")


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    # ── Load data ──────────────────────────────────────────────────────────────
    subsection("Loading CSV files")
    train_raw = pd.read_csv(TRAIN_FILE)
    test_raw  = pd.read_csv(TEST_FILE)

    # ── Section 1 — EDA ────────────────────────────────────────────────────────
    run_eda(train_raw, test_raw)

    # ── Section 2 — Preprocessing ──────────────────────────────────────────────
    (
        X_train, y_train,
        X_test,  y_test,
        selected_feats, scaler, encoders,
    ) = run_preprocessing(train_raw, test_raw)

    # ── Section 3 — Model Training ─────────────────────────────────────────────
    results, rf_model = train_all_models(X_train, y_train, X_test, y_test)

    # ── Section 4 — Evaluation ─────────────────────────────────────────────────
    summary_df = run_evaluation(results, rf_model, selected_feats)

    # ── Section 5 — Conclusions ────────────────────────────────────────────────
    print_conclusions(summary_df)

    # ── Final summary ──────────────────────────────────────────────────────────
    section("RUN COMPLETE -- OUTPUT SUMMARY")
    print(f"  All plots saved to   : ./{OUTPUT_DIR}/")
    print(f"  CSV comparison table : ./{OUTPUT_DIR}/model_comparison.csv\n")
    print("  Generated files:")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        print(f"    {f}")


if __name__ == "__main__":
    main()
