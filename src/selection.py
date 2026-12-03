# ============================================================
# MODEL SELECTION
# Holdout, repeated holdout (3x), and 3-fold CV using F1-score
# ============================================================

from copy import deepcopy
from time import perf_counter

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import f1_score


POSITIVE_CLASS = ">50K"


# ============================================================
# 1. SHARED SCORING & SUMMARIZATION HELPERS
# ============================================================

def _compute_f1(y_true, y_pred, pos_label=POSITIVE_CLASS):
    """Compute positive-class F1 score."""
    return float(
        f1_score(
            y_true,
            y_pred,
            pos_label=pos_label,
            zero_division=0
        )
    )


def _fit_and_score_split(
    estimator,
    configuration,
    X_tr,
    y_tr,
    X_val,
    y_val,
    X_test=None,
    y_test=None,
    pos_label=POSITIVE_CLASS
):
    """Fit one configuration on a training split and score train/val/test F1."""

    model = clone(estimator)
    model.set_params(**configuration)
    model.fit(X_tr, y_tr)

    train_f1 = _compute_f1(y_tr, model.predict(X_tr), pos_label)
    val_f1 = _compute_f1(y_val, model.predict(X_val), pos_label)

    test_f1 = (
        _compute_f1(y_test, model.predict(X_test), pos_label)
        if X_test is not None and y_test is not None
        else np.nan
    )

    return train_f1, val_f1, test_f1


def _summarize_scores(
    configuration,
    train_scores,
    val_scores,
    test_scores
):
    """Summarize train, validation, and test F1 scores for one configuration."""

    val_series = pd.Series(val_scores)

    return {
        "configuration": deepcopy(configuration),
        "mean_train_f1": float(pd.Series(train_scores).mean()),
        "mean_val_f1": float(val_series.mean()),
        "std_val_f1": (
            float(val_series.std(ddof=1))
            if len(val_scores) > 1 else None
        ),
        "mean_test_f1": (
            float(pd.Series(test_scores).mean())
            if not pd.Series(test_scores).isna().all() else np.nan
        ),
        "val_scores": [float(s) for s in val_scores]
    }


def _select_best(results):
    """Select the configuration with the highest mean validation F1."""

    results_df = pd.DataFrame(results)
    best_index = results_df["mean_val_f1"].idxmax()

    return results_df, results_df.loc[best_index].to_dict()


# ============================================================
# 2. MODEL SELECTION STRATEGIES
# ============================================================

def holdout_selection(
    estimator,
    configurations,
    X,
    y,
    X_test=None,
    y_test=None,
    validation_size=0.20,
    random_state=42,
    pos_label=POSITIVE_CLASS
):
    """Select a configuration using one stratified holdout split."""

    X_tr, X_val, y_tr, y_val = train_test_split(
        X,
        y,
        test_size=validation_size,
        random_state=random_state,
        stratify=y
    )

    results = []
    start_time = perf_counter()

    for configuration in configurations:
        train_f1, val_f1, test_f1 = _fit_and_score_split(
            estimator, configuration,
            X_tr, y_tr, X_val, y_val,
            X_test=X_test, y_test=y_test,
            pos_label=pos_label
        )
        results.append(
            _summarize_scores(
                configuration, [train_f1], [val_f1], [test_f1]
            )
        )

    runtime = perf_counter() - start_time
    results_df, best_config = _select_best(results)
    results_df["runtime_seconds"] = runtime
    best_config["runtime_seconds"] = runtime

    return results_df, best_config


def repeated_holdout_selection(
    estimator,
    configurations,
    X,
    y,
    X_test=None,
    y_test=None,
    validation_size=0.20,
    random_states=None,
    pos_label=POSITIVE_CLASS
):
    """Select a configuration using repeated stratified holdout."""

    if random_states is None or len(random_states) == 0:
        raise ValueError("Provide at least one random state.")

    results = []
    start_time = perf_counter()

    for configuration in configurations:
        train_scores, val_scores, test_scores = [], [], []

        for seed in random_states:
            X_tr, X_val, y_tr, y_val = train_test_split(
                X,
                y,
                test_size=validation_size,
                random_state=seed,
                stratify=y
            )
            train_f1, val_f1, test_f1 = _fit_and_score_split(
                estimator, configuration,
                X_tr, y_tr, X_val, y_val,
                X_test=X_test, y_test=y_test,
                pos_label=pos_label
            )
            train_scores.append(train_f1)
            val_scores.append(val_f1)
            test_scores.append(test_f1)

        results.append(
            _summarize_scores(
                configuration, train_scores, val_scores, test_scores
            )
        )

    runtime = perf_counter() - start_time
    results_df, best_config = _select_best(results)
    results_df["runtime_seconds"] = runtime
    best_config["runtime_seconds"] = runtime

    return results_df, best_config


def cross_validation_selection(
    estimator,
    configurations,
    X,
    y,
    X_test=None,
    y_test=None,
    n_splits=3,
    random_state=42,
    pos_label=POSITIVE_CLASS
):
    """Select a configuration using stratified K-fold CV."""

    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state
    )

    results = []
    start_time = perf_counter()

    for configuration in configurations:
        train_scores, val_scores, test_scores = [], [], []

        for train_idx, val_idx in cv.split(X, y):
            X_tr = X.iloc[train_idx]
            y_tr = y.iloc[train_idx]
            X_val = X.iloc[val_idx]
            y_val = y.iloc[val_idx]

            train_f1, val_f1, test_f1 = _fit_and_score_split(
                estimator, configuration,
                X_tr, y_tr, X_val, y_val,
                X_test=X_test, y_test=y_test,
                pos_label=pos_label
            )
            train_scores.append(train_f1)
            val_scores.append(val_f1)
            test_scores.append(test_f1)

        results.append(
            _summarize_scores(
                configuration, train_scores, val_scores, test_scores
            )
        )

    runtime = perf_counter() - start_time
    results_df, best_config = _select_best(results)
    results_df["runtime_seconds"] = runtime
    best_config["runtime_seconds"] = runtime

    return results_df, best_config
