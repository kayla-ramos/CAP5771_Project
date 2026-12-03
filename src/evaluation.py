# ============================================================
# EVALUATION
# Classification metrics, runtime, model complexity, and plots
# ============================================================

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    balanced_accuracy_score,
    confusion_matrix
)

POSITIVE_CLASS = ">50K"


# ============================================================
# 1. METRIC COMPUTATION
# ============================================================

def compute_classification_metrics(
    y_true,
    y_pred,
    y_proba=None,
    pos_label=POSITIVE_CLASS
):
    """
    Compute Accuracy, Precision, Recall, F1-score (positive class),
    and ROC-AUC (when predicted probabilities are available).
    """

    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true,
            y_pred,
            pos_label=pos_label,
            zero_division=0
        ),
        "Recall": recall_score(
            y_true,
            y_pred,
            pos_label=pos_label,
            zero_division=0
        ),
        "F1-Score": f1_score(
            y_true,
            y_pred,
            pos_label=pos_label,
            zero_division=0
        )
    }

    if y_proba is not None:
        y_true_binary = (y_true == pos_label).astype(int)
        metrics["ROC-AUC"] = roc_auc_score(y_true_binary, y_proba)
    else:
        metrics["ROC-AUC"] = np.nan

    return metrics


def _get_positive_class_proba(pipeline, X):
    """
    Return P(y == '>50K') if predict_proba is supported, else None.
    """

    if not hasattr(pipeline, "predict_proba"):
        return None

    classes = list(pipeline.classes_)
    if ">50K" in classes:
        pos_idx = classes.index(">50K")
    else:
        pos_idx = 1

    return pipeline.predict_proba(X)[:, pos_idx]


# ============================================================
# 2. MODEL COMPLEXITY INSPECTION
# ============================================================

def extract_model_complexity(classifier_name, pipeline):
    """
    Extract interpretable size/complexity attributes from a fitted
    Pipeline for RQ3 discussion (tree depth/leaves, forest size,
    encoded feature count, etc.).
    """

    preprocessor = pipeline.named_steps["preprocessing"]
    classifier = pipeline.named_steps["classifier"]

    try:
        n_features_encoded = len(preprocessor.get_feature_names_out())
    except Exception:
        n_features_encoded = np.nan

    info = {
        "Classifier": classifier_name,
        "Encoded Features": n_features_encoded,
        "Model Size / Complexity": ""
    }

    if classifier_name == "Decision Tree":
        depth = classifier.get_depth()
        n_leaves = classifier.get_n_leaves()
        n_nodes = classifier.tree_.node_count
        info["Model Size / Complexity"] = (
            f"depth={depth}, leaves={n_leaves}, nodes={n_nodes}"
        )

    elif classifier_name == "Random Forest":
        n_trees = len(classifier.estimators_)
        depths = [est.get_depth() for est in classifier.estimators_]
        total_leaves = sum(
            est.get_n_leaves() for est in classifier.estimators_
        )
        total_nodes = sum(
            est.tree_.node_count for est in classifier.estimators_
        )
        info["Model Size / Complexity"] = (
            f"trees={n_trees}, mean_depth={np.mean(depths):.1f}, "
            f"total_leaves={total_leaves}, total_nodes={total_nodes}"
        )

    elif classifier_name == "k-NN":
        n_samples = getattr(classifier, "n_samples_fit_", np.nan)
        info["Model Size / Complexity"] = (
            f"k={classifier.n_neighbors}, metric={classifier.metric}, "
            f"stored_samples={n_samples}"
        )

    elif classifier_name == "Majority Baseline":
        info["Model Size / Complexity"] = "constant prediction (1 rule)"

    elif classifier_name == "Random Baseline":
        info["Model Size / Complexity"] = (
            "class prior sampling (2 probabilities)"
        )

    return info


# ============================================================
# 3. FIT AND EVALUATE ONE MODEL PIPELINE
# ============================================================

def evaluate_model_pipeline(
    classifier_name,
    pipeline,
    X_train,
    X_test,
    y_train,
    y_test,
    pos_label=POSITIVE_CLASS
):
    """
    Fit a model pipeline on the full training set, measure fit and
    test-prediction runtime, and compute training & testing metrics.
    """

    # Measure training time.
    fit_start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    fit_time = time.perf_counter() - fit_start

    # Training predictions (for train vs. test accuracy comparison).
    train_pred = pipeline.predict(X_train)
    train_accuracy = accuracy_score(y_train, train_pred)
    train_f1 = f1_score(
        y_train,
        train_pred,
        pos_label=pos_label,
        zero_division=0
    )

    # Measure test inference time (predict + predict_proba).
    pred_start = time.perf_counter()
    test_pred = pipeline.predict(X_test)
    test_proba = _get_positive_class_proba(pipeline, X_test)
    predict_time = time.perf_counter() - pred_start

    test_metrics = compute_classification_metrics(
        y_true=y_test,
        y_pred=test_pred,
        y_proba=test_proba,
        pos_label=pos_label
    )

    result = {
        "Classifier": classifier_name,
        "Train Accuracy": train_accuracy,
        "Test Accuracy": test_metrics["Accuracy"],
        "Train F1": train_f1,
        "Test Precision": test_metrics["Precision"],
        "Test Recall": test_metrics["Recall"],
        "Test F1": test_metrics["F1-Score"],
        "Test ROC-AUC": test_metrics["ROC-AUC"],
        "Fit Time (s)": fit_time,
        "Predict Time (s)": predict_time,
        "Total Runtime (s)": fit_time + predict_time
    }

    complexity = extract_model_complexity(classifier_name, pipeline)

    return result, complexity


# ============================================================
# 4. RQ3 FIGURES
# ============================================================

def plot_train_vs_test_accuracy(results_df, output_path):
    """
    RQ3 Part (b): Grouped bar chart comparing Training Accuracy
    vs. Test Accuracy across all 5 classifiers.
    """

    classifiers = results_df["Classifier"].tolist()
    train_acc = results_df["Train Accuracy"].values
    test_acc = results_df["Test Accuracy"].values

    x = np.arange(len(classifiers))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10, 5.5))

    bars_train = ax.bar(
        x - width / 2,
        train_acc,
        width,
        label="Training Accuracy",
        color="#4C72B0"
    )
    bars_test = ax.bar(
        x + width / 2,
        test_acc,
        width,
        label="Test Accuracy",
        color="#DD8452"
    )

    ax.set_title(
        "RQ3: Training vs. Test Accuracy Across the Five Classifiers",
        fontsize=13,
        pad=12
    )
    ax.set_xlabel("Classifier", fontsize=11)
    ax.set_ylabel("Accuracy", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(classifiers, rotation=15, ha="right")
    ax.set_ylim(0.0, 1.08)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right")

    # Add value labels on top of each bar.
    for bars in [bars_train, bars_test]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_test_metrics_comparison(results_df, output_path):
    """
    RQ3 Part (a) visual: Grouped bar chart comparing Test Accuracy,
    Precision, Recall, F1-Score, and ROC-AUC across the 5 classifiers.
    """

    classifiers = results_df["Classifier"].tolist()
    metrics = [
        "Test Accuracy",
        "Test Precision",
        "Test Recall",
        "Test F1",
        "Test ROC-AUC"
    ]

    x = np.arange(len(classifiers))
    width = 0.15

    fig, ax = plt.subplots(figsize=(11.5, 6))

    for i, metric in enumerate(metrics):
        offset = (i - (len(metrics) - 1) / 2) * width
        ax.bar(
            x + offset,
            results_df[metric].values,
            width,
            label=metric.replace("Test ", "")
        )

    ax.set_title(
        "RQ3: Test Performance Metrics Across the Five Classifiers",
        fontsize=13,
        pad=12
    )
    ax.set_xlabel("Classifier", fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(classifiers, rotation=15, ha="right")
    ax.set_ylim(0.0, 1.05)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", ncol=5, fontsize=9)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


# ============================================================
# 5. SELECTED MODEL EVALUATION (RQ1)
# ============================================================

def evaluate_selected_model(
    estimator,
    configuration,
    X_train,
    y_train,
    X_test,
    y_test,
    strategy_name,
    classifier_name="Model",
    pos_label=POSITIVE_CLASS
):
    """Fit a selected configuration and evaluate on held-out test data."""

    model = clone(estimator)
    model.set_params(**configuration)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    base_metrics = compute_classification_metrics(
        y_true=y_test,
        y_pred=predictions,
        pos_label=pos_label
    )

    config_label = ", ".join(
        f"{k.replace('classifier__', '')}={v}"
        for k, v in configuration.items()
    )

    metrics = {
        "Classifier": classifier_name,
        "Strategy": strategy_name,
        "Configuration": config_label,
        "Accuracy": base_metrics["Accuracy"],
        "Precision": base_metrics["Precision"],
        "Recall": base_metrics["Recall"],
        "F1": base_metrics["F1-Score"],
        "Balanced Accuracy": balanced_accuracy_score(
            y_test,
            predictions
        )
    }

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=["<=50K", ">50K"]
    )

    confusion_df = pd.DataFrame(
        matrix,
        index=["Actual <=50K", "Actual >50K"],
        columns=["Predicted <=50K", "Predicted >50K"]
    )

    return model, metrics, confusion_df
