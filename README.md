# CAP5771 — Principles of Data Mining (Fall 2026)

**Team Members:** Kayla, Gabriel, and Thomas

This repository contains the reproducible machine-learning pipelines and experiments for the Adult Income (`<=50K` vs. `>50K`) classification project, investigating:
- **RQ1 (Model Selection):** Holdout validation, Repeated Holdout (3x), and Stratified 3-Fold Cross-Validation across Decision Tree, k-NN, and Random Forest.
- **RQ2 (Discretization):** Equal-width, equal-depth, and 1D k-means discretization (`[3, 5, 8]` bins) vs. original continuous features (`d0`–`d9`) for Decision Tree and k-NN.
- **RQ3 (Model Performance, Runtime & Complexity):** Comparison of the two baselines (`Majority Baseline`, `Random Baseline`) and the three tuned classifiers (`Decision Tree`, `k-NN`, `Random Forest`) retrained on the full 85% training set and evaluated on the 15% held-out test set.

---

## Directory Organization

```text
CAP5771_Project-main/
│
├── README.md
├── RQ3_UPDATE_GUIDE.md
│
├── data/
│   ├── raw/
│   │   └── adult.data.txt            # Required raw UCI Adult dataset input
│   └── processed/
│       ├── rq1/                      # RQ1 handoff JSON (rq1_winners_for_rq3.json)
│       ├── rq2/                      # Discretized train/test splits (d0–d9)
│       └── rq3/                      # RQ3 parameter record (rq3_chosen_params.json)
│
├── src/
│   ├── paths.py                      # Centralized project directory paths
│   ├── preprocessing.py              # Loading, cleaning, audits, 85/15 split, ColumnTransformer
│   ├── discretization.py             # Equal-width, equal-depth, and 1D k-means implementations
│   ├── models.py                     # Classifiers, baselines, hyperparameter grids, and pipelines
│   ├── selection.py                  # Holdout, Repeated Holdout (3x), and 3-Fold CV selection
│   └── evaluation.py                 # Metrics, runtime, model complexity, and RQ3 plotting helpers
│
├── experiments/
│   ├── RQ1.py                        # Model selection experiment (DT, k-NN, RF)
│   ├── RQ2.py                        # Discretization experiment (d0–d9, DT & k-NN)
│   └── RQ3.py                        # Final 5-classifier comparison (baselines + tuned models)
│
├── results/
│   ├── tables/                       # Generated CSV result tables for RQ1, RQ2, and RQ3
│   └── figures/                      # Generated PNG figures for RQ1 and RQ3
│
└── archive/                          # Earlier exploratory scripts
```

---

## Environment Setup

Python 3.10+ is recommended. Install the required packages from the project root:

```bash
python3 -m pip install numpy pandas scikit-learn matplotlib
```

---

## Required Inputs

1. **Raw dataset (required for all preprocessing, RQ1, and RQ2 scripts):**
   - `data/raw/adult.data.txt`
2. **RQ3 input files (generated automatically by running `RQ2.py`):**
   - `data/processed/rq2/rq2_d1_equal_width_3_train.csv`
   - `data/processed/rq2/rq2_d1_equal_width_3_test.csv`

All experiments use the same stratified **85% training / 15% test** split (`random_state=42`), and all imputers, scalers, encoders, and discretizers are fitted strictly on training data to prevent data leakage.

---

## How to Run the Experiments

Run all commands from the **project root directory** (`CAP5771_Project-main/`):

### 1. Run RQ2 (Discretization Experiment)
Generates `d0`–`d9` splits in `data/processed/rq2/` (including the `equal_width_3` files used by RQ3), bin ranges, and performance results:

```bash
python3 -m experiments.RQ2
```

**Outputs:**
- `results/tables/rq2_bin_ranges.csv`
- `results/tables/rq2_performance.csv`
- `data/processed/rq2/rq2_d*.csv`

### 2. Run RQ1 (Model Selection Experiment)
Evaluates Holdout, Repeated Holdout (3 seeds), and Stratified 3-Fold CV across Decision Tree, k-NN, and Random Forest using positive-class F1 (`>50K`):

```bash
python3 -m experiments.RQ1
```

**Outputs:**
- `results/tables/rq1_model_selection_results.csv`
- `results/tables/rq1_selected_configurations.csv`
- `results/tables/rq1_final_test_results.csv`
- `results/tables/rq1_confusion_matrices.csv`
- `data/processed/rq1/rq1_winners_for_rq3.json`

### 3. Run RQ3 (5-Classifier Comparison)
Trains `Majority Baseline`, `Random Baseline`, `Decision Tree`, `k-NN`, and `Random Forest` (using the `3-Fold CV` winners on `equal_width_3`) on the full 85% training set and evaluates on the 15% test set:

```bash
python3 -m experiments.RQ3
```

**Outputs:**
- `results/tables/rq3_performance.csv`
- `results/tables/rq3_model_complexity.csv`
- `data/processed/rq3/rq3_chosen_params.json`
- `results/figures/rq3_train_vs_test_accuracy.png`
- `results/figures/rq3_test_metrics_comparison.png`
