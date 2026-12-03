from copy import deepcopy
from time import perf_counter

import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)
from sklearn.metrics import get_scorer


def _summarize_scores(configuration, scores):
    """Summarize the validation scores for one configuration."""

    return {
        "configuration": deepcopy(configuration),
        "mean_accuracy": float(pd.Series(scores).mean()),
        "std_accuracy": (
            float(pd.Series(scores).std(ddof=1))
            if len(scores) > 1 else None
        ),
        "scores": [float(score) for score in scores]
    }


def _select_best(results):
    """Select the configuration with the highest mean accuracy."""

    results_df = pd.DataFrame(results)

    best_index = results_df["mean_accuracy"].idxmax()

    return results_df, results_df.loc[best_index].to_dict()


def holdout_selection(
    estimator,
    configurations,
    X,
    y,
    validation_size=0.20,
    random_state=42,
    scoring="accuracy"
):
    """Select a configuration using one stratified holdout split."""

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=validation_size,
        random_state=random_state,
        stratify=y
    )

    scorer = get_scorer(scoring)

    results = []
    start_time = perf_counter()

    for configuration in configurations:

        model = clone(estimator)
        model.set_params(**configuration)

        model.fit(X_train, y_train)

        score = scorer(model, X_val, y_val)

        results.append(
            _summarize_scores(configuration, [score])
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
    validation_size=0.20,
    random_states=None,
    scoring="accuracy"
):
    """Select a configuration using repeated stratified holdout."""

    if random_states is None or len(random_states) == 0:
        raise ValueError(
            "Provide at least one random state."
        )

    scorer = get_scorer(scoring)

    results = []
    start_time = perf_counter()

    for configuration in configurations:

        configuration_scores = []

        for random_state in random_states:

            X_train, X_val, y_train, y_val = train_test_split(
                X,
                y,
                test_size=validation_size,
                random_state=random_state,
                stratify=y
            )

            model = clone(estimator)
            model.set_params(**configuration)

            model.fit(X_train, y_train)

            score = scorer(model, X_val, y_val)

            configuration_scores.append(score)

        results.append(
            _summarize_scores(
                configuration,
                configuration_scores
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
    n_splits=3,
    random_state=42,
    scoring="accuracy"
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

        model = clone(estimator)
        model.set_params(**configuration)

        fold_scores = cross_val_score(
            model,
            X,
            y,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            error_score="raise"
        )

        results.append(
            _summarize_scores(
                configuration,
                fold_scores.tolist()
            )
        )

    runtime = perf_counter() - start_time

    results_df, best_config = _select_best(results)

    results_df["runtime_seconds"] = runtime

    best_config["runtime_seconds"] = runtime

    return results_df, best_config
