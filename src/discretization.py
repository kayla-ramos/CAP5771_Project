# ============================================================
# DISCRETIZATION
# Reusable functions for equal-width, equal-depth, and k-means
# ============================================================

import numpy as np
import pandas as pd

from sklearn.preprocessing import KBinsDiscretizer


# ============================================================
# 1. DISCRETIZATION CONFIGURATION
# ============================================================

DISCRETIZATION_STRATEGIES = {
    "equal_width": "uniform",
    "equal_depth": "quantile",
    "kmeans": "kmeans"
}

BIN_COUNTS = [3, 5, 8]


# ============================================================
# 2. FIT AND APPLY ONE DISCRETIZATION METHOD
# ============================================================

def discretize_dataset(
    X_train,
    X_test,
    numeric_cols,
    n_bins,
    strategy,
    random_state=42
):
    """
    Fit a discretizer on training data and apply it to both splits.

    Parameters
    ----------
    X_train, X_test : pandas.DataFrame
        Predictor data. Numerical columns must already be imputed.
        Other predictor columns are retained unchanged.
    numeric_cols : list
        Names of the numerical columns to discretize.
    n_bins : int
        Requested number of bins per numerical feature.
    strategy : str
        One of: 'uniform', 'quantile', or 'kmeans'.
    random_state : int
        Random seed used by KBinsDiscretizer where applicable.

    Returns
    -------
    train_discretized, test_discretized : pandas.DataFrame
        Copies of the input data with numerical columns replaced by
        categorical bin labels.
    discretizer : KBinsDiscretizer
        Fitted discretizer, useful for extracting bin boundaries.
    bin_ranges : pandas.DataFrame
        Actual bin boundaries for each numerical feature.
    """

    if strategy not in ("uniform", "quantile", "kmeans"):
        raise ValueError(
            "strategy must be 'uniform', 'quantile', or 'kmeans'."
        )

    missing_train = X_train[numeric_cols].isna().sum()
    missing_test = X_test[numeric_cols].isna().sum()

    if missing_train.any() or missing_test.any():
        raise ValueError(
            "Numerical features must be imputed before discretization. "
            "Check missing values in the training and testing data."
        )

    # Fit discretization boundaries using training data only.
    discretizer = KBinsDiscretizer(
        n_bins=n_bins,
        encode="ordinal",
        strategy=strategy,
        random_state=random_state,
        subsample=None
    )

    train_bins = discretizer.fit_transform(
        X_train[numeric_cols]
    )

    # Apply the training boundaries to the testing data.
    test_bins = discretizer.transform(
        X_test[numeric_cols]
    )

    # Preserve all original predictors and replace only numeric columns.
    train_discretized = X_train.copy()
    test_discretized = X_test.copy()

    for i, col in enumerate(numeric_cols):
        train_discretized[col] = [
            f"bin_{int(value)}" for value in train_bins[:, i]
        ]

        test_discretized[col] = [
            f"bin_{int(value)}" for value in test_bins[:, i]
        ]

    # Record the actual bin boundaries learned from training data.
    bin_ranges = extract_bin_ranges(
        discretizer=discretizer,
        numeric_cols=numeric_cols,
        requested_bins=n_bins,
        strategy=strategy
    )

    return (
        train_discretized,
        test_discretized,
        discretizer,
        bin_ranges
    )


# ============================================================
# 3. EXTRACT ACTUAL BIN RANGES
# ============================================================

def extract_bin_ranges(
    discretizer,
    numeric_cols,
    requested_bins,
    strategy
):
    """
    Create a table of the actual bin boundaries learned per feature.

    The first and last edges are the outer boundaries. Intervals are
    interpreted as [lower, upper), except the final interval, which
    includes its upper endpoint. The table records numeric boundaries;
    it does not infer the observed test-set distribution.
    """

    rows = []

    for feature_index, col in enumerate(numeric_cols):
        edges = discretizer.bin_edges_[feature_index]
        actual_bins = len(edges) - 1

        for bin_index in range(actual_bins):
            rows.append({
                "Method": strategy,
                "Requested Bins": requested_bins,
                "Feature": col,
                "Bin": f"bin_{bin_index}",
                "Lower Bound": edges[bin_index],
                "Upper Bound": edges[bin_index + 1],
                "Actual Bins for Feature": actual_bins
            })

    return pd.DataFrame(rows)


# ============================================================
# 4. GENERATE ALL NINE DISCRETIZED DATASETS
# ============================================================

def generate_discretized_datasets(
    X_train,
    X_test,
    numeric_cols,
    bin_counts=None,
    strategies=None,
    random_state=42
):
    """
    Generate all combinations of discretization methods and bin counts.

    Returns
    -------
    datasets : dict
        Keys identify each representation, e.g. 'd1', 'd2', ..., 'd9'.
        Values contain training and testing DataFrames.
    discretizers : dict
        Fitted discretizer for each representation.
    bin_ranges : pandas.DataFrame
        Combined bin-boundary table for all nine representations.
    """

    if bin_counts is None:
        bin_counts = BIN_COUNTS

    if strategies is None:
        strategies = DISCRETIZATION_STRATEGIES

    datasets = {}
    discretizers = {}
    all_bin_ranges = []

    dataset_number = 1

    for method_name, strategy in strategies.items():

        for n_bins in bin_counts:

            dataset_id = f"d{dataset_number}"

            (
                train_discretized,
                test_discretized,
                discretizer,
                ranges
            ) = discretize_dataset(
                X_train=X_train,
                X_test=X_test,
                numeric_cols=numeric_cols,
                n_bins=n_bins,
                strategy=strategy,
                random_state=random_state
            )

            # Add the dataset ID and readable method name to the ranges.
            ranges.insert(0, "Dataset", dataset_id)
            ranges.insert(1, "Method Name", method_name)

            datasets[dataset_id] = (
                train_discretized,
                test_discretized
            )

            discretizers[dataset_id] = discretizer
            all_bin_ranges.append(ranges)

            print(
                f"{dataset_id}: {method_name}, {n_bins} requested bins"
            )
            print(
                f"  Training shape: {train_discretized.shape}"
            )
            print(
                f"  Testing shape:  {test_discretized.shape}"
            )

            dataset_number += 1

    combined_bin_ranges = pd.concat(
        all_bin_ranges,
        ignore_index=True
    )

    return datasets, discretizers, combined_bin_ranges


# ============================================================
# 5. CALCULATE PAIRWISE BIN-ASSIGNMENT AGREEMENT
# ============================================================

def calculate_discretization_agreement(
    bin_assignments,
    numeric_cols
):
    """
    Calculate pairwise percentage agreement between fitted methods.

    This function compares bin labels only when the assignments have
    compatible shapes and represent the same observations and features.
    It is intended for comparing methods at the same requested bin count.
    """

    method_names = list(bin_assignments.keys())
    agreement_results = []

    for i in range(len(method_names)):
        for j in range(i + 1, len(method_names)):

            method_1 = method_names[i]
            method_2 = method_names[j]

            bins_1 = np.asarray(bin_assignments[method_1])
            bins_2 = np.asarray(bin_assignments[method_2])

            if bins_1.shape != bins_2.shape:
                raise ValueError(
                    f"Cannot compare {method_1} and {method_2}: "
                    "bin assignment arrays have different shapes."
                )

            feature_agreements = {}

            for feature_index, col in enumerate(numeric_cols):
                feature_agreements[col] = (
                    np.mean(
                        bins_1[:, feature_index]
                        == bins_2[:, feature_index]
                    ) * 100
                )

            overall_agreement = np.mean(bins_1 == bins_2) * 100

            agreement_results.append({
                "Method 1": method_1,
                "Method 2": method_2,
                **{
                    f"{col} Agreement (%)": value
                    for col, value in feature_agreements.items()
                },
                "Overall Agreement (%)": overall_agreement
            })

    return pd.DataFrame(agreement_results)