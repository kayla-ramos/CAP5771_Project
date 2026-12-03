# ============================================================
# RQ3: MODEL PERFORMANCE COMPARISON
# Compare 2 baselines + Decision Tree, k-NN, and Random Forest
# on the full 85% training set and 15% test set (equal_width_3)
# ============================================================

import json
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from src.paths import TABLES_DIR, FIGURES_DIR, RQ2_DATA_DIR, RQ3_DATA_DIR
from src.preprocessing import (
    numeric_cols,
    categorical_cols,
    target_col,
    RANDOM_STATE
)
from src.models import (
    CLASSIFIER_ORDER,
    POSITIVE_CLASS,
    build_model_pipeline
)
from src.evaluation import (
    evaluate_model_pipeline,
    plot_train_vs_test_accuracy,
    plot_test_metrics_comparison
)


# ============================================================
# 1. RQ3 CONFIGURATION (FROM RQ1 3-FOLD CV WINNERS)
# ============================================================

REPRESENTATION = "equal_width_3"
CHOSEN_STRATEGY = "3-Fold CV"

# Winning hyperparameters from RQ1 (3-Fold CV on equal_width_3).
CHOSEN_PARAMS = {
    "Decision Tree": {
        "max_leaf_nodes": 4
    },
    "k-NN": {
        "n_neighbors": 7,
        "weights": "uniform"
    },
    "Random Forest": {
        "n_estimators": 100,
        "max_depth": None
    }
}


# ============================================================
# 2. DATA LOADING & PREPROCESSING FOR EQUAL_WIDTH_3
# ============================================================

def load_equal_width_3_split():
    """
    Load the exact 85/15 equal_width_3 (d1) split saved by RQ2.py
    so RQ1, RQ2, and RQ3 share identical training and testing records.
    """

    train_path = RQ2_DATA_DIR / "rq2_d1_equal_width_3_train.csv"
    test_path = RQ2_DATA_DIR / "rq2_d1_equal_width_3_test.csv"

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col]
    X_test = test_df.drop(columns=[target_col])
    y_test = test_df[target_col]

    print(f"Loaded {REPRESENTATION} split:")
    print("Training shape:", X_train.shape)
    print("Testing shape:", X_test.shape)

    return X_train, X_test, y_train, y_test


def build_discretized_preprocessor():
    """
    One-hot encode all 14 discretized/categorical predictors,
    matching build_model_pipeline(d1) in experiments/RQ2.py.
    """

    all_categorical_cols = numeric_cols + categorical_cols
    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                all_categorical_cols
            )
        ]
    )


# ============================================================
# 3. RUN THE RQ3 EXPERIMENT
# ============================================================

def run_rq3(chosen_params=None, chosen_strategy=CHOSEN_STRATEGY):
    """
    Train all five classifiers on the full 85% training set
    (equal_width_3) and evaluate them on the held-out 15% test set.
    """

    if chosen_params is None:
        chosen_params = CHOSEN_PARAMS

    print("\n" + "=" * 70)
    print("RQ3: MODEL PERFORMANCE, RUNTIME, AND COMPLEXITY COMPARISON")
    print("=" * 70)
    print(f"Representation: {REPRESENTATION}")
    print(f"Validation strategy source: {chosen_strategy}")
    print(f"Positive class: {POSITIVE_CLASS}")
    print(f"Random state: {RANDOM_STATE}")

    # --------------------------------------------------------
    # Load the 85/15 equal_width_3 split.
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = load_equal_width_3_split()

    # --------------------------------------------------------
    # Train and evaluate all 5 classifiers.
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("MODEL TRAINING AND EVALUATION (FULL 85% TRAIN -> 15% TEST)")
    print("=" * 60)

    performance_results = []
    complexity_results = []

    for classifier_name in CLASSIFIER_ORDER:

        print("\n" + "-" * 60)
        print(f"Evaluating: {classifier_name}")
        print("-" * 60)

        params = chosen_params.get(classifier_name, None)
        if params is not None:
            print("Hyperparameters:", params)
        else:
            print("Hyperparameters: baseline (no tuning)")

        pipeline = build_model_pipeline(
            classifier_name=classifier_name,
            params=params,
            preprocessor=build_discretized_preprocessor(),
            random_state=RANDOM_STATE
        )

        result, complexity = evaluate_model_pipeline(
            classifier_name=classifier_name,
            pipeline=pipeline,
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            pos_label=POSITIVE_CLASS
        )

        performance_results.append(result)
        complexity_results.append(complexity)

        print(
            f"Train Acc = {result['Train Accuracy']:.4f}, "
            f"Test Acc = {result['Test Accuracy']:.4f}, "
            f"Precision = {result['Test Precision']:.4f}, "
            f"Recall = {result['Test Recall']:.4f}, "
            f"F1 = {result['Test F1']:.4f}, "
            f"ROC-AUC = {result['Test ROC-AUC']:.4f}, "
            f"Runtime = {result['Total Runtime (s)']:.4f}s"
        )
        print(f"Complexity: {complexity['Model Size / Complexity']}")

    # --------------------------------------------------------
    # Save RQ3 performance and complexity tables.
    # --------------------------------------------------------

    performance_df = pd.DataFrame(performance_results)

    performance_columns = [
        "Classifier",
        "Train Accuracy",
        "Test Accuracy",
        "Train F1",
        "Test Precision",
        "Test Recall",
        "Test F1",
        "Test ROC-AUC",
        "Fit Time (s)",
        "Predict Time (s)",
        "Total Runtime (s)"
    ]
    performance_df = performance_df[performance_columns]

    performance_path = TABLES_DIR / "rq3_performance.csv"
    performance_df.to_csv(performance_path, index=False)

    complexity_df = pd.DataFrame(complexity_results)
    complexity_path = TABLES_DIR / "rq3_model_complexity.csv"
    complexity_df.to_csv(complexity_path, index=False)

    # Record the exact hyperparameters used for reproducibility.
    config_record = {
        "representation": REPRESENTATION,
        "chosen_strategy": chosen_strategy,
        "positive_class": POSITIVE_CLASS,
        "random_state": RANDOM_STATE,
        "chosen_params": chosen_params
    }
    config_path = RQ3_DATA_DIR / "rq3_chosen_params.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config_record, f, indent=2)

    # --------------------------------------------------------
    # Generate RQ3 figures.
    # --------------------------------------------------------

    acc_fig_path = FIGURES_DIR / "rq3_train_vs_test_accuracy.png"
    plot_train_vs_test_accuracy(performance_df, acc_fig_path)

    metrics_fig_path = FIGURES_DIR / "rq3_test_metrics_comparison.png"
    plot_test_metrics_comparison(performance_df, metrics_fig_path)

    # --------------------------------------------------------
    # Print final summary tables.
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("RQ3 PERFORMANCE RESULTS")
    print("=" * 70)
    print(performance_df.round(4).to_string(index=False))

    print("\n" + "=" * 70)
    print("RQ3 MODEL COMPLEXITY SUMMARY")
    print("=" * 70)
    print(complexity_df.to_string(index=False))

    print(f"\nSaved performance table: {performance_path}")
    print(f"Saved complexity table:  {complexity_path}")
    print(f"Saved config record:     {config_path}")
    print(f"Saved accuracy figure:   {acc_fig_path}")
    print(f"Saved metrics figure:    {metrics_fig_path}")

    print("\n" + "=" * 70)
    print("RQ3 EXPERIMENT COMPLETED")
    print("=" * 70)

    return performance_df, complexity_df


# ============================================================
# 4. MAIN EXECUTION
# ============================================================

if __name__ == "__main__":
    run_rq3()
