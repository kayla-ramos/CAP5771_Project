# ============================================================
# RQ1: MODEL SELECTION EXPERIMENT
# Compare Holdout, Repeated Holdout (3x), and 3-Fold CV
# across Decision Tree, k-NN, and Random Forest using F1 (>50K)
# ============================================================

import json
import pandas as pd

from src.preprocessing import load_and_split_data, RANDOM_STATE
from src.models import (
    build_model_pipeline,
    RQ1_CONFIGURATIONS,
    POSITIVE_CLASS
)
from src.selection import (
    holdout_selection,
    repeated_holdout_selection,
    cross_validation_selection
)
from src.evaluation import evaluate_selected_model
from src.paths import TABLES_DIR, RQ1_DATA_DIR


# ============================================================
# 1. RQ1 EXPERIMENT CONFIGURATION
# ============================================================

VALIDATION_SIZE = 0.20
N_SPLITS = 3

# Three fixed seeds for repeated holdout (Deliverable 2 Item 5).
REPEATED_HOLDOUT_SEEDS = [11, 21, 31]

CLASSIFIER_PREFIX = {
    "Decision Tree": "DT",
    "k-NN": "KNN",
    "Random Forest": "RF"
}


def _format_config(configuration):
    """Format a pipeline hyperparameter dict cleanly."""
    return ", ".join(
        f"{k.replace('classifier__', '')}={v}"
        for k, v in configuration.items()
    )


def _strip_classifier_prefix(configuration):
    """Convert {'classifier__param': val} to {'param': val} for RQ3."""
    return {
        k.replace("classifier__", ""): v
        for k, v in configuration.items()
    }


# ============================================================
# 2. RUN RQ1 FOR ALL THREE CLASSIFIERS
# ============================================================

def run_rq1():

    print("\n" + "=" * 80)
    print("RQ1: MODEL SELECTION EXPERIMENT (DT, k-NN, RANDOM FOREST)")
    print("=" * 80)
    print(f"Scoring metric: Positive-class F1 ({POSITIVE_CLASS})")
    print(f"Repeated holdout seeds (3x): {REPEATED_HOLDOUT_SEEDS}")
    print(f"k-Fold CV splits: {N_SPLITS}")

    X_train, X_test, y_train, y_test = load_and_split_data()

    print("\nDevelopment data shape:", X_train.shape)
    print("Final test data shape:", X_test.shape)

    all_selection_rows = []
    selected_summary_rows = []
    final_test_rows = []
    confusion_matrices = []
    winners_by_strategy = {
        "Single Holdout": {},
        "Repeated Holdout": {},
        "3-Fold CV": {}
    }

    for classifier_name, configurations in RQ1_CONFIGURATIONS.items():

        print("\n" + "=" * 80)
        print(f"CLASSIFIER: {classifier_name.upper()}")
        print("=" * 80)

        # build_model_pipeline scales numeric features for k-NN only.
        estimator = build_model_pipeline(
            classifier_name=classifier_name,
            random_state=RANDOM_STATE
        )

        # ----------------------------------------------------
        # Strategy 1: Single Holdout
        # ----------------------------------------------------
        single_df, single_best = holdout_selection(
            estimator=estimator,
            configurations=configurations,
            X=X_train,
            y=y_train,
            X_test=X_test,
            y_test=y_test,
            validation_size=VALIDATION_SIZE,
            random_state=RANDOM_STATE,
            pos_label=POSITIVE_CLASS
        )

        # ----------------------------------------------------
        # Strategy 2: Repeated Holdout (3x)
        # ----------------------------------------------------
        repeated_df, repeated_best = repeated_holdout_selection(
            estimator=estimator,
            configurations=configurations,
            X=X_train,
            y=y_train,
            X_test=X_test,
            y_test=y_test,
            validation_size=VALIDATION_SIZE,
            random_states=REPEATED_HOLDOUT_SEEDS,
            pos_label=POSITIVE_CLASS
        )

        # ----------------------------------------------------
        # Strategy 3: Stratified 3-Fold Cross-Validation
        # ----------------------------------------------------
        cv_df, cv_best = cross_validation_selection(
            estimator=estimator,
            configurations=configurations,
            X=X_train,
            y=y_train,
            X_test=X_test,
            y_test=y_test,
            n_splits=N_SPLITS,
            random_state=RANDOM_STATE,
            pos_label=POSITIVE_CLASS
        )

        # ----------------------------------------------------
        # Combine per-configuration results (Item 5a table).
        # ----------------------------------------------------
        prefix = CLASSIFIER_PREFIX[classifier_name]

        for idx, configuration in enumerate(configurations, start=1):
            row_idx = idx - 1
            all_selection_rows.append({
                "combination-ID": f"{prefix}-{idx}",
                "Classifier": classifier_name,
                "Configuration": _format_config(configuration),
                "Holdout Train F1": single_df.loc[row_idx, "mean_train_f1"],
                "Holdout Val F1": single_df.loc[row_idx, "mean_val_f1"],
                "Holdout Test F1": single_df.loc[row_idx, "mean_test_f1"],
                "Repeated Holdout Train F1": repeated_df.loc[
                    row_idx, "mean_train_f1"
                ],
                "Repeated Holdout Val F1": repeated_df.loc[
                    row_idx, "mean_val_f1"
                ],
                "Repeated Holdout Test F1": repeated_df.loc[
                    row_idx, "mean_test_f1"
                ],
                "3-Fold CV Train F1": cv_df.loc[row_idx, "mean_train_f1"],
                "3-Fold CV Val F1": cv_df.loc[row_idx, "mean_val_f1"],
                "3-Fold CV Test F1": cv_df.loc[row_idx, "mean_test_f1"]
            })

        # ----------------------------------------------------
        # Summarize winning configurations & evaluate on test.
        # ----------------------------------------------------
        strategy_winners = [
            ("Single Holdout", single_best),
            ("Repeated Holdout", repeated_best),
            ("3-Fold CV", cv_best)
        ]

        for strategy_name, best in strategy_winners:
            configuration = best["configuration"]
            winners_by_strategy[strategy_name][classifier_name] = (
                _strip_classifier_prefix(configuration)
            )

            selected_summary_rows.append({
                "Classifier": classifier_name,
                "Strategy": strategy_name,
                "Selected Configuration": _format_config(configuration),
                "Validation F1": best["mean_val_f1"],
                "Validation Std": best["std_val_f1"],
                "Runtime Seconds": best["runtime_seconds"]
            })

            _, metrics, confusion_df = evaluate_selected_model(
                estimator=estimator,
                configuration=configuration,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                strategy_name=strategy_name,
                classifier_name=classifier_name,
                pos_label=POSITIVE_CLASS
            )
            final_test_rows.append(metrics)

            confusion_df.insert(0, "Strategy", strategy_name)
            confusion_df.insert(0, "Classifier", classifier_name)
            confusion_matrices.append(confusion_df.reset_index())

            print(
                f"[{strategy_name}] Best: {_format_config(configuration)} | "
                f"Val F1 = {best['mean_val_f1']:.4f} | "
                f"Test F1 = {metrics['F1']:.4f} | "
                f"Test Acc = {metrics['Accuracy']:.4f}"
            )

    # ========================================================
    # 3. SAVE TABLES AND RQ3 HANDOFF JSON
    # ========================================================

    selection_results_df = pd.DataFrame(all_selection_rows)
    selected_summary_df = pd.DataFrame(selected_summary_rows)
    final_test_df = pd.DataFrame(final_test_rows)
    confusion_summary_df = pd.concat(confusion_matrices, ignore_index=True)

    selection_results_df.to_csv(
        TABLES_DIR / "rq1_model_selection_results.csv", index=False
    )
    selected_summary_df.to_csv(
        TABLES_DIR / "rq1_selected_configurations.csv", index=False
    )
    final_test_df.to_csv(
        TABLES_DIR / "rq1_final_test_results.csv", index=False
    )
    confusion_summary_df.to_csv(
        TABLES_DIR / "rq1_confusion_matrices.csv", index=False
    )

    winners_path = RQ1_DATA_DIR / "rq1_winners_for_rq3.json"
    with open(winners_path, "w", encoding="utf-8") as f:
        json.dump(winners_by_strategy, f, indent=2)

    print("\n" + "=" * 80)
    print("RQ1 MODEL SELECTION RESULTS (ITEM 5A)")
    print("=" * 80)
    print(selection_results_df.round(4).to_string(index=False))

    print("\n" + "=" * 80)
    print("RQ1 SELECTED CONFIGURATIONS SUMMARY")
    print("=" * 80)
    print(selected_summary_df.round(4).to_string(index=False))

    print(f"\nSaved RQ3 handoff winners: {winners_path}")
    print("RQ1 EXPERIMENT COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    run_rq1()
