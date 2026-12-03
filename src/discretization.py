# ============================================================
# DISCRETIZATION
# Reusable functions for equal-width, equal-depth, and k-means
# ============================================================

import numpy as np
import pandas as pd

from sklearn.preprocessing import KBinsDiscretizer
from sklearn.metrics import adjusted_rand_score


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

    Numerical columns must already be imputed.
    Bin boundaries are learned exclusively from training data.
    """

    if strategy not in ("uniform", "quantile", "kmeans"):
        raise ValueError(
            "strategy must be 'uniform', 'quantile', or 'kmeans'."
        )

    if n_bins not in BIN_COUNTS:
        raise ValueError("n_bins must be 3, 5, or 8.")

    if not X_train.index.equals(X_test.index):
        # Different train/test indices are expected after splitting.
        # We therefore do not require matching indices here.
        pass

    missing_train = X_train[numeric_cols].isna().sum()
    missing_test = X_test[numeric_cols].isna().sum()

    if missing_train.any() or missing_test.any():
        raise ValueError(
            "Numerical features must be imputed before discretization."
        )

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

    test_bins = discretizer.transform(
        X_test[numeric_cols]
    )

    train_discretized = X_train.copy()
    test_discretized = X_test.copy()

    for i, col in enumerate(numeric_cols):

        train_discretized[col] = [
            f"bin_{int(value)}" for value in train_bins[:, i]
        ]

        test_discretized[col] = [
            f"bin_{int(value)}" for value in test_bins[:, i]
        ]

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
# 4. GENERATE ALL TEN REPRESENTATIONS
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
    Generate:
        d0: Original continuous representation
        d1-d3: Equal-width, 3/5/8 bins
        d4-d6: Equal-depth, 3/5/8 bins
        d7-d9: K-means, 3/5/8 bins

    Note:
        Numerical columns must already be imputed before calling
        this function.

        For cross-validation experiments, use build_preprocessor()
        inside a complete sklearn Pipeline instead.
    """

    if bin_counts is None:
        bin_counts = BIN_COUNTS

    if strategies is None:
        strategies = DISCRETIZATION_STRATEGIES

    datasets = {
        "d0": (
            X_train.copy(),
            X_test.copy()
        )
    }

    discretizers = {
        "d0": None
    }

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

            ranges.insert(0, "Dataset", dataset_id)
            ranges.insert(1, "Method Name", method_name)

            datasets[dataset_id] = (
                train_discretized,
                test_discretized
            )

            discretizers[dataset_id] = discretizer

            all_bin_ranges.append(ranges)

            print(
                f"{dataset_id}: {method_name}, "
                f"{n_bins} requested bins"
            )

            print(
                f"  Training shape: {train_discretized.shape}"
            )

            print(
                f"  Testing shape: {test_discretized.shape}"
            )

            dataset_number += 1

    combined_bin_ranges = pd.concat(
        all_bin_ranges,
        ignore_index=True
    )

    return datasets, discretizers, combined_bin_ranges


# ============================================================
# 5. CALCULATE PAIRWISE PARTITION AGREEMENT
# ============================================================

def calculate_discretization_agreement(
    bin_assignments,
    numeric_cols
):
    """
    Calculate pairwise Adjusted Rand Index (ARI).

    Each value in bin_assignments should be a 2D array:
        rows = observations
        columns = numerical features

    All methods must use the same observations in the same order.

    ARI interpretation:
        1.0  = identical partitions
        0.0  = approximately random-level agreement
        <0   = less agreement than expected by chance

    Mean Feature ARI is the arithmetic mean of the individual
    feature ARIs. It is not an ARI calculated on the full matrix.
    """

    method_names = list(bin_assignments.keys())

    results = []

    for i in range(len(method_names)):

        for j in range(i + 1, len(method_names)):

            method_1 = method_names[i]
            method_2 = method_names[j]

            bins_1 = np.asarray(bin_assignments[method_1])
            bins_2 = np.asarray(bin_assignments[method_2])

            if bins_1.ndim != 2 or bins_2.ndim != 2:
                raise ValueError(
                    "Bin assignments must be two-dimensional arrays."
                )

            if bins_1.shape != bins_2.shape:
                raise ValueError(
                    "Bin assignment arrays must have identical shapes."
                )

            if bins_1.shape[1] != len(numeric_cols):
                raise ValueError(
                    "The number of assignment columns must match "
                    "the number of numerical features."
                )

            feature_results = []

            row = {
                "Method 1": method_1,
                "Method 2": method_2
            }

            for feature_index, col in enumerate(numeric_cols):

                ari = adjusted_rand_score(
                    bins_1[:, feature_index],
                    bins_2[:, feature_index]
                )

                row[f"{col} ARI"] = ari
                feature_results.append(ari)

            row["Mean Feature ARI"] = np.mean(feature_results)

            results.append(row)

    return pd.DataFrame(results)
