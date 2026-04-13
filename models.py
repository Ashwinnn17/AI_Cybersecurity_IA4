"""
models.py
---------
Section 3 -- Model definitions and training.

Exports
-------
train_all_models(X_train, y_train, X_test, y_test) -> list[dict]
    Returns a list of result dicts (one per model) produced by
    evaluation.evaluate_model().
"""

from __future__ import annotations

import numpy as np

from sklearn.linear_model  import LogisticRegression
from sklearn.naive_bayes   import GaussianNB
from sklearn.neighbors     import KNeighborsClassifier
from sklearn.svm           import SVC
from sklearn.tree          import DecisionTreeClassifier
from sklearn.ensemble      import RandomForestClassifier, GradientBoostingClassifier

from config import (
    RANDOM_STATE,
    KNN_K, SVM_SUBSET, GB_SUBSET,
    RF_N_TREES, GB_N_TREES,
    DNN_EPOCHS, DNN_BATCH_SIZE, DNN_PATIENCE,
)
from utils      import section, subsection
from evaluation import evaluate_model

# Optional TensorFlow / Keras
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    _TF_AVAILABLE = True
    print(f"[INFO] TensorFlow {tf.__version__} detected -- DNN will be trained.")
except ImportError:
    _TF_AVAILABLE = False
    print("[WARN] TensorFlow not found -- DNN step will be skipped.")


# ─────────────────────────────────────────────────────────────────────────────
#  INDIVIDUAL MODEL TRAINERS
# ─────────────────────────────────────────────────────────────────────────────

def _train_logistic_regression(
    X_train: np.ndarray, y_train: np.ndarray,
    X_test:  np.ndarray, y_test:  np.ndarray,
) -> dict:
    subsection("3.1  Logistic Regression")
    model = LogisticRegression(
        max_iter=500, class_weight="balanced", random_state=RANDOM_STATE
    )
    model.fit(X_train, y_train)
    return evaluate_model(
        "Logistic Regression",
        y_test, model.predict(X_test),
        model.predict_proba(X_test)[:, 1],
    )


def _train_naive_bayes(
    X_train: np.ndarray, y_train: np.ndarray,
    X_test:  np.ndarray, y_test:  np.ndarray,
) -> dict:
    subsection("3.2  Gaussian Naive Bayes")
    model = GaussianNB()
    model.fit(X_train, y_train)
    return evaluate_model(
        "Naive Bayes",
        y_test, model.predict(X_test),
        model.predict_proba(X_test)[:, 1],
    )


def _train_knn(
    X_train: np.ndarray, y_train: np.ndarray,
    X_test:  np.ndarray, y_test:  np.ndarray,
) -> dict:
    subsection(f"3.3  K-Nearest Neighbours (k={KNN_K})")
    model = KNeighborsClassifier(n_neighbors=KNN_K, n_jobs=-1)
    model.fit(X_train, y_train)
    return evaluate_model(
        "KNN",
        y_test, model.predict(X_test),
        model.predict_proba(X_test)[:, 1],
    )


def _train_svm(
    X_train: np.ndarray, y_train: np.ndarray,
    X_test:  np.ndarray, y_test:  np.ndarray,
) -> dict:
    subsection(f"3.4  Support Vector Machine (RBF, subset={SVM_SUBSET:,})")
    model = SVC(
        kernel="rbf", probability=True, class_weight="balanced",
        cache_size=500, random_state=RANDOM_STATE,
    )
    n    = min(SVM_SUBSET, len(X_train))
    idx  = np.random.choice(len(X_train), n, replace=False)
    model.fit(X_train[idx], y_train[idx])
    return evaluate_model(
        "SVM",
        y_test, model.predict(X_test),
        model.predict_proba(X_test)[:, 1],
    )


def _train_decision_tree(
    X_train: np.ndarray, y_train: np.ndarray,
    X_test:  np.ndarray, y_test:  np.ndarray,
) -> dict:
    subsection("3.5  Decision Tree")
    model = DecisionTreeClassifier(
        max_depth=10, min_samples_leaf=5,
        class_weight="balanced", random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)
    return evaluate_model(
        "Decision Tree",
        y_test, model.predict(X_test),
        model.predict_proba(X_test)[:, 1],
    )


def _train_random_forest(
    X_train: np.ndarray, y_train: np.ndarray,
    X_test:  np.ndarray, y_test:  np.ndarray,
) -> tuple[dict, RandomForestClassifier]:
    """Returns (result_dict, fitted_model) so main.py can access feature importances."""
    subsection(f"3.6  Random Forest ({RF_N_TREES} trees)")
    model = RandomForestClassifier(
        n_estimators=RF_N_TREES, max_depth=12, class_weight="balanced",
        n_jobs=-1, random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)
    result = evaluate_model(
        "Random Forest",
        y_test, model.predict(X_test),
        model.predict_proba(X_test)[:, 1],
    )
    return result, model


def _train_gradient_boosting(
    X_train: np.ndarray, y_train: np.ndarray,
    X_test:  np.ndarray, y_test:  np.ndarray,
) -> dict:
    subsection(f"3.7  Gradient Boosting (subset={GB_SUBSET:,})")
    model = GradientBoostingClassifier(
        n_estimators=GB_N_TREES, learning_rate=0.1,
        max_depth=5, subsample=0.8, random_state=RANDOM_STATE,
    )
    n    = min(GB_SUBSET, len(X_train))
    idx  = np.random.choice(len(X_train), n, replace=False)
    model.fit(X_train[idx], y_train[idx])
    return evaluate_model(
        "Gradient Boosting",
        y_test, model.predict(X_test),
        model.predict_proba(X_test)[:, 1],
    )


def _train_dnn(
    X_train: np.ndarray, y_train: np.ndarray,
    X_test:  np.ndarray, y_test:  np.ndarray,
) -> dict | None:
    """Build, train, and evaluate a deep neural network. Returns None if TF unavailable."""
    subsection("3.8  Deep Neural Network (DNN)")

    if not _TF_AVAILABLE:
        print("  TensorFlow not available -- DNN skipped.")
        return None

    import matplotlib.pyplot as plt
    from utils import save_fig

    n_feats = X_train.shape[1]
    tf.random.set_seed(RANDOM_STATE)

    dnn = keras.Sequential([
        layers.Input(shape=(n_feats,)),
        layers.Dense(256, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.35),
        layers.Dense(128, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.25),
        layers.Dense(64, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ], name="DNN_NIDS")

    dnn.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    dnn.summary()

    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=DNN_PATIENCE, restore_best_weights=True
    )
    history = dnn.fit(
        X_train, y_train,
        epochs=DNN_EPOCHS, batch_size=DNN_BATCH_SIZE,
        validation_split=0.15, callbacks=[early_stop], verbose=1,
    )

    # Plot training curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.history["loss"],     label="Train Loss")
    axes[0].plot(history.history["val_loss"], label="Val Loss")
    axes[0].set_title("DNN -- Loss"); axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(history.history["accuracy"],     label="Train Acc")
    axes[1].plot(history.history["val_accuracy"], label="Val Acc")
    axes[1].set_title("DNN -- Accuracy"); axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.suptitle("DNN Training History", fontsize=12, fontweight="bold")
    plt.tight_layout()
    save_fig("07_dnn_training_curves.png")

    prob = dnn.predict(X_test, verbose=0).ravel()
    pred = (prob >= 0.5).astype(int)
    return evaluate_model("DNN", y_test, pred, prob)


# ─────────────────────────────────────────────────────────────────────────────
#  PUBLIC ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def train_all_models(
    X_train: np.ndarray, y_train: np.ndarray,
    X_test:  np.ndarray, y_test:  np.ndarray,
) -> tuple[list[dict], RandomForestClassifier]:
    """
    Train every model and return results.

    Parameters
    ----------
    X_train, y_train : training features and labels (post-SMOTE, scaled).
    X_test,  y_test  : test features and labels (scaled).

    Returns
    -------
    results : list[dict]  One result dict per model (from evaluation.evaluate_model).
    rf_model : RandomForestClassifier  Fitted RF model (used for feature importance plot).
    """
    section("SECTION 3 -- MODEL DEVELOPMENT")

    np.random.seed(RANDOM_STATE)

    res_lr  = _train_logistic_regression(X_train, y_train, X_test, y_test)
    res_nb  = _train_naive_bayes(X_train, y_train, X_test, y_test)
    res_knn = _train_knn(X_train, y_train, X_test, y_test)
    res_svm = _train_svm(X_train, y_train, X_test, y_test)
    res_dt  = _train_decision_tree(X_train, y_train, X_test, y_test)
    res_rf, rf_model = _train_random_forest(X_train, y_train, X_test, y_test)
    res_gb  = _train_gradient_boosting(X_train, y_train, X_test, y_test)
    res_dnn = _train_dnn(X_train, y_train, X_test, y_test)

    results = [res_lr, res_nb, res_knn, res_svm, res_dt, res_rf, res_gb]
    if res_dnn is not None:
        results.append(res_dnn)

    return results, rf_model
