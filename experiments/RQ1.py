import pandas as pd
import numpy as np

from src.preprocessing import (
    load_and_split_data,
    build_model_pipeline
)

from src.models import (
    build_decision_tree,
    DECISION_TREE_CONFIGURATIONS
)

from src.selection import (
    holdout_selection,
    repeated_holdout_selection,
    cross_validation_selection
)

from src.evaluation import evaluate_selected_model

from src.paths import TABLES_DIR


# ============================================================
# RQ1 EXPERIMENT CONFIGURATION
# ============================================================

RANDOM_STATE = 42

VALIDATION_SIZE = 0.20

N_SPLITS = 3

# Ten fixed seeds for repeated holdout.
REPEATED_HOLDOUT_SEEDS = [
    11, 21, 31, 41, 51,
    61, 71, 81, 91, 101
]


# ============================================================
# 1. LOAD DATA
# ============================================================

print("\n" + "=" * 80)
print("RQ1: MODEL SELECTION EXPERIMENT")
print("=" * 80)

X_train, X_test, y_train, y_test = load_and_split_data()

print("\nDevelopment data shape:", X_train.shape)
print("Final test data shape:", X_test.shape)


# ============================================================
# 2. BUILD CLASSIFIER PIPELINE
# ============================================================

classifier = build_decision_tree()

estimator = build_model_pipeline(
    classifier=classifier,
    representation="original",
    scale_numeric=False
)

print("\nClassifier: Decision Tree")
print("Candidate configurations:")

for configuration in DECISION_TREE_CONFIGURATIONS:
    print(configuration)


# ============================================================
# 3. SINGLE HOLDOUT
# ============================================================

print("\n" + "=" * 80)
print("SINGLE HOLDOUT")
print("=" * 80)

single_results, single_best = holdout_selection(
    estimator=estimator,
    configurations=DECISION_TREE_CONFIGURATIONS,
    X=X_train,
    y=y_train,
    validation_size=VALIDATION_SIZE,
    random_state=RANDOM_STATE,
    scoring="accuracy"
)

single_results["Strategy"] = "Single Holdout"

print(single_results[
    ["configuration", "mean_accuracy", "std_accuracy"]
].to_string(index=False))

print("\nSelected configuration:")
print(single_best["configuration"])


# ============================================================
# 4. REPEATED HOLDOUT
# ============================================================

print("\n" + "=" * 80)
print("REPEATED HOLDOUT")
print("=" * 80)

repeated_results, repeated_best = repeated_holdout_selection(
    estimator=estimator,
    configurations=DECISION_TREE_CONFIGURATIONS,
    X=X_train,
    y=y_train,
    validation_size=VALIDATION_SIZE,
    random_states=REPEATED_HOLDOUT_SEEDS,
    scoring="accuracy"
)

repeated_results["Strategy"] = "Repeated Holdout"

print(repeated_results[
    ["configuration", "mean_accuracy", "std_accuracy"]
].to_string(index=False))

print("\nSelected configuration:")
print(repeated_best["configuration"])


# ============================================================
# 5. STRATIFIED 3-FOLD CROSS-VALIDATION
# ============================================================

print("\n" + "=" * 80)
print("STRATIFIED 3-FOLD CROSS-VALIDATION")
print("=" * 80)

cv_results, cv_best = cross_validation_selection(
    estimator=estimator,
    configurations=DECISION_TREE_CONFIGURATIONS,
    X=X_train,
    y=y_train,
    n_splits=N_SPLITS,
    random_state=RANDOM_STATE,
    scoring="accuracy"
)

cv_results["Strategy"] = "3-Fold CV"

print(cv_results[
    ["configuration", "mean_accuracy", "std_accuracy"]
].to_string(index=False))

print("\nSelected configuration:")
print(cv_best["configuration"])


# ============================================================
# 6. COMBINE MODEL SELECTION RESULTS
# ============================================================

all_results = pd.concat(
    [
        single_results,
        repeated_results,
        cv_results
    ],
    ignore_index=True
)

all_results["max_leaf_nodes"] = all_results[
    "configuration"
].apply(
    lambda config: config["classifier__max_leaf_nodes"]
)

all_results["internal_nodes"] = (
    all_results["max_leaf_nodes"] - 1
)

all_results = all_results[
    [
        "Strategy",
        "max_leaf_nodes",
        "internal_nodes",
        "mean_accuracy",
        "std_accuracy",
        "scores",
        "runtime_seconds"
    ]
]

all_results = all_results.sort_values(
    ["Strategy", "max_leaf_nodes"]
)

all_results.to_csv(
    TABLES_DIR / "rq1_model_selection_results.csv",
    index=False
)


# ============================================================
# 7. SELECTED CONFIGURATION SUMMARY
# ============================================================

selected_models = [
    ("Single Holdout", single_best),
    ("Repeated Holdout", repeated_best),
    ("3-Fold CV", cv_best)
]

selected_rows = []

for strategy_name, best in selected_models:

    configuration = best["configuration"]

    leaf_nodes = configuration[
        "classifier__max_leaf_nodes"
    ]

    selected_rows.append({
        "Strategy": strategy_name,
        "Selected Leaf Nodes": leaf_nodes,
        "Internal Nodes": leaf_nodes - 1,
        "Validation Accuracy": best["mean_accuracy"],
        "Validation Std": best["std_accuracy"],
        "Runtime Seconds": best["runtime_seconds"]
    })

selected_summary = pd.DataFrame(selected_rows)

selected_summary.to_csv(
    TABLES_DIR / "rq1_selected_configurations.csv",
    index=False
)

print("\n" + "=" * 80)
print("RQ1 MODEL SELECTION SUMMARY")
print("=" * 80)

print(selected_summary.round(6).to_string(index=False))


# ============================================================
# 8. FINAL HELD-OUT TEST EVALUATION
# ============================================================

print("\n" + "=" * 80)
print("FINAL HELD-OUT TEST EVALUATION")
print("=" * 80)

test_results = []
confusion_matrices = []

for strategy_name, best in selected_models:

    configuration = best["configuration"]

    model, metrics, confusion_df = evaluate_selected_model(
        estimator=estimator,
        configuration=configuration,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        strategy_name=strategy_name
    )

    test_results.append(metrics)

    confusion_df.insert(
        0,
        "Strategy",
        strategy_name
    )

    confusion_matrices.append(confusion_df.reset_index())

    print(f"\n{strategy_name}")
    print("Selected configuration:", configuration)
    print(f"Test accuracy: {metrics['Accuracy']:.4f}")
    print(f"Test precision: {metrics['Precision']:.4f}")
    print(f"Test recall: {metrics['Recall']:.4f}")
    print(f"Test F1: {metrics['F1']:.4f}")
    print(
        "Test balanced accuracy: "
        f"{metrics['Balanced Accuracy']:.4f}"
    )

test_summary = pd.DataFrame(test_results)

test_summary.to_csv(
    TABLES_DIR / "rq1_final_test_results.csv",
    index=False
)

confusion_summary = pd.concat(
    confusion_matrices,
    ignore_index=True
)

confusion_summary.to_csv(
    TABLES_DIR / "rq1_confusion_matrices.csv",
    index=False
)


# ============================================================
# 9. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 80)
print("RQ1 FINAL TEST RESULTS")
print("=" * 80)

print(test_summary.round(6).to_string(index=False))

print("\nSaved experiment results:")

output_files = [
    "rq1_model_selection_results.csv",
    "rq1_selected_configurations.csv",
    "rq1_final_test_results.csv",
    "rq1_confusion_matrices.csv"
]

for filename in output_files:
    print(TABLES_DIR / filename)

print("\nRQ1 EXPERIMENT COMPLETED SUCCESSFULLY")
print("=" * 80)

# ============================================================
# 10. SELECTED TREE STRUCTURE DIAGNOSTICS
# ============================================================

print("\n" + "=" * 80)
print("SELECTED TREE STRUCTURE DIAGNOSTICS")
print("=" * 80)

test_predictions = {}

for strategy_name, best in selected_models:

    configuration = best["configuration"]

    model = build_model_pipeline(
        classifier=build_decision_tree(),
        representation="original",
        scale_numeric=False
    )

    model.set_params(**configuration)

    model.fit(X_train, y_train)

    test_predictions[strategy_name] = model.predict(X_test)

    tree = model.named_steps["classifier"]

    actual_leaves = tree.get_n_leaves()
    total_nodes = tree.tree_.node_count
    internal_nodes = total_nodes - actual_leaves

    print(f"\n{strategy_name}")
    print("-" * 60)

    print(
        "Maximum allowed leaves:",
        configuration["classifier__max_leaf_nodes"]
    )

    print("Actual leaves:", actual_leaves)
    print("Actual internal nodes:", internal_nodes)
    print("Total tree nodes:", total_nodes)
    print("Tree depth:", tree.tree_.max_depth)

print("\n" + "=" * 80)
print("PAIRWISE TEST PREDICTION AGREEMENT")
print("=" * 80)

strategy_names = list(test_predictions.keys())

for i in range(len(strategy_names)):
    for j in range(i + 1, len(strategy_names)):

        name_a = strategy_names[i]
        name_b = strategy_names[j]

        predictions_a = test_predictions[name_a]
        predictions_b = test_predictions[name_b]

        agreement = np.mean(
            predictions_a == predictions_b
        )

        print(f"\n{name_a} vs. {name_b}")
        print(f"Prediction agreement: {agreement:.4%}")
        print(
            "Identical predictions:",
            np.array_equal(predictions_a, predictions_b)
        )

agreement_results = []

for i in range(len(strategy_names)):
    for j in range(i + 1, len(strategy_names)):

        name_a = strategy_names[i]
        name_b = strategy_names[j]

        predictions_a = test_predictions[name_a]
        predictions_b = test_predictions[name_b]

        agreement = np.mean(predictions_a == predictions_b)

        agreement_results.append({
            "Strategy A": name_a,
            "Strategy B": name_b,
            "Prediction Agreement": agreement,
            "Identical Predictions": np.array_equal(
                predictions_a,
                predictions_b
            )
        })

agreement_df = pd.DataFrame(agreement_results)

agreement_df.to_csv(
    TABLES_DIR / "rq1_prediction_agreement.csv",
    index=False
)

print("\nSaved prediction agreement:")
print(TABLES_DIR / "rq1_prediction_agreement.csv")