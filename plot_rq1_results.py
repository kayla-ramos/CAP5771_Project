
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ============================================================
# PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent
TABLES_DIR = PROJECT_DIR / "results" / "tables"
FIGURES_DIR = PROJECT_DIR / "results" / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# LOAD EXPERIMENT RESULTS
# ============================================================

selection_df = pd.read_csv(
    TABLES_DIR / "rq1_model_selection_results.csv"
)

selected_df = pd.read_csv(
    TABLES_DIR / "rq1_selected_configurations.csv"
)

test_df = pd.read_csv(
    TABLES_DIR / "rq1_final_test_results.csv"
)

agreement_df = pd.read_csv(
    TABLES_DIR / "rq1_prediction_agreement.csv"
)

# ============================================================
# FIGURE 1: VALIDATION ACCURACY BY TREE SIZE
# ============================================================

plt.figure(figsize=(9, 6))

for strategy in selection_df["Strategy"].unique():
    strategy_data = selection_df[
        selection_df["Strategy"] == strategy
    ]

    strategy_data = strategy_data.sort_values(
        "max_leaf_nodes"
    )

    plt.plot(
        strategy_data["max_leaf_nodes"],
        strategy_data["mean_accuracy"],
        marker="o",
        linewidth=2,
        label=strategy
    )

plt.xlabel("Maximum Number of Leaf Nodes")
plt.ylabel("Mean Validation Accuracy")
plt.title("RQ1: Validation Accuracy by Tree Configuration")
plt.xticks([2, 4, 6, 8, 10])
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "rq1_validation_accuracy.png",
    dpi=300
)
plt.close()

# ============================================================
# FIGURE 2: FINAL TEST PERFORMANCE
# ============================================================

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "Balanced Accuracy"
]

metric_columns = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "Balanced Accuracy"
]

x = np.arange(len(metrics))
width = 0.23

plt.figure(figsize=(11, 6))

for i, (_, row) in enumerate(test_df.iterrows()):
    values = [row[column] for column in metric_columns]

    plt.bar(
        x + (i - 1) * width,
        values,
        width,
        label=row["Strategy"]
    )

plt.xlabel("Evaluation Metric")
plt.ylabel("Score")
plt.title("RQ1: Final Test Performance by Selection Strategy")
plt.xticks(x, metrics)
plt.ylim(0, 1)
plt.grid(axis="y", alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "rq1_test_performance.png",
    dpi=300
)
plt.close()

# ============================================================
# FIGURE 3: PAIRWISE PREDICTION AGREEMENT
# ============================================================

strategies = list(test_df["Strategy"])

agreement_matrix = pd.DataFrame(
    np.eye(len(strategies)),
    index=strategies,
    columns=strategies
)

for _, row in agreement_df.iterrows():
    strategy_a = row["Strategy A"]
    strategy_b = row["Strategy B"]
    agreement = row["Prediction Agreement"]

    agreement_matrix.loc[strategy_a, strategy_b] = agreement
    agreement_matrix.loc[strategy_b, strategy_a] = agreement

plt.figure(figsize=(7, 6))

plt.imshow(
    agreement_matrix.values,
    vmin=0,
    vmax=1,
    aspect="auto"
)

plt.colorbar(label="Prediction Agreement")

plt.xticks(
    range(len(strategies)),
    strategies,
    rotation=20,
    ha="right"
)

plt.yticks(
    range(len(strategies)),
    strategies
)

for i in range(len(strategies)):
    for j in range(len(strategies)):
        plt.text(
            j,
            i,
            f"{agreement_matrix.iloc[i, j]:.1%}",
            ha="center",
            va="center"
        )

plt.title("RQ1: Pairwise Test Prediction Agreement")
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "rq1_prediction_agreement.png",
    dpi=300
)
plt.close()


# ============================================================
# FIGURE 4: MODEL SELECTION RUNTIME
# ============================================================

# Runtime is stored in the model selection results CSV.
# Each configuration row contains the same total runtime
# for its corresponding strategy, so keep one row per strategy.

runtime_df = (
    selection_df[
        ["Strategy", "runtime_seconds"]
    ]
    .drop_duplicates(subset="Strategy")
)

plt.figure(figsize=(9, 6))

plt.bar(
    runtime_df["Strategy"],
    runtime_df["runtime_seconds"]
)

plt.xlabel("Model Selection Strategy")
plt.ylabel("Runtime (Seconds)")
plt.title("RQ1: Computational Cost of Model Selection")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "rq1_runtime_comparison.png",
    dpi=300
)

plt.close()


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("RQ1 VISUALIZATIONS GENERATED")
print("=" * 60)

for figure in FIGURES_DIR.glob("rq1_*.png"):
    print(figure)

print("\nAll figures saved successfully.")
