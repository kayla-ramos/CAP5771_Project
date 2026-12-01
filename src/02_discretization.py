# equal width, equal depth and k-means discretization
# ============================================================
# 9. DISCRETIZATION
# ============================================================

print("\n" + "=" * 60)
print("DISCRETIZATION EXPERIMENT")
print("=" * 60)

strategies = {
    "equal_width": "uniform",
    "equal_depth": "quantile",
    "kmeans": "kmeans"
}

discretized_datasets = {}
bin_assignments = {}

for method_name, strategy in strategies.items():

    print("\n" + "=" * 60)
    print(f"DISCRETIZATION: {method_name.upper()}")
    print("=" * 60)

    # Initialize discretizer.
    discretizer = KBinsDiscretizer(
        n_bins=3,
        encode="ordinal",
        strategy=strategy
    )

    # Fit using training data only.
    train_bins = discretizer.fit_transform(
        X_train_numeric
    )

    # Apply the same boundaries to testing data.
    test_bins = discretizer.transform(
        X_test_numeric
    )

    # Keep original datasets and replace numerical columns.
    train_discretized = X_train.copy()
    test_discretized = X_test.copy()

    for i, col in enumerate(numeric_cols):

        train_discretized[col] = [
            f"bin_{int(value)}"
            for value in train_bins[:, i]
        ]

        test_discretized[col] = [
            f"bin_{int(value)}"
            for value in test_bins[:, i]
        ]

    # Add target variable back.
    train_discretized["income"] = y_train
    test_discretized["income"] = y_test

    # Store results.
    discretized_datasets[method_name] = (
        train_discretized,
        test_discretized
    )

    bin_assignments[method_name] = train_bins

    print("Training shape:", train_discretized.shape)
    print("Testing shape:", test_discretized.shape)

    print("\nActual number of bins per feature:")

    for i, col in enumerate(numeric_cols):
        print(
            f"{col}: {discretizer.n_bins_[i]}"
        )

    # Save datasets.
    train_discretized.to_csv(
        f"adult_{method_name}_train.csv",
        index=False
    )

    test_discretized.to_csv(
        f"adult_{method_name}_test.csv",
        index=False
    )


# ============================================================
# 10. PAIRWISE BIN-ASSIGNMENT AGREEMENT
# ============================================================

print("\n" + "=" * 60)
print("PAIRWISE BIN-ASSIGNMENT AGREEMENT")
print("=" * 60)

method_names = list(strategies.keys())

agreement_results = []

for i in range(len(method_names)):

    for j in range(i + 1, len(method_names)):

        method_1 = method_names[i]
        method_2 = method_names[j]

        bins_1 = bin_assignments[method_1]
        bins_2 = bin_assignments[method_2]

        print(f"\n{method_1} vs {method_2}")
        print("-" * 40)

        feature_agreements = []

        for k, col in enumerate(numeric_cols):

            agreement = np.mean(
                bins_1[:, k] == bins_2[:, k]
            ) * 100

            feature_agreements.append(agreement)

            print(f"{col:20s} {agreement:.2f}%")

        overall_agreement = np.mean(
            bins_1 == bins_2
        ) * 100

        print(
            f"\nOverall agreement: {overall_agreement:.2f}%"
        )

        agreement_results.append({
            "Method 1": method_1,
            "Method 2": method_2,
            "Overall Agreement (%)": overall_agreement
        })


agreement_df = pd.DataFrame(agreement_results)

print("\nAGREEMENT SUMMARY:")
print(agreement_df.round(2).to_string(index=False))

agreement_df.to_csv(
    "discretization_agreement.csv",
    index=False
)


# ============================================================
# 11. DATASET INSPECTION
# ============================================================

for method_name, datasets in discretized_datasets.items():

    train_discretized, test_discretized = datasets

    print("\n" + "=" * 60)
    print(f"DATASET INSPECTION: {method_name.upper()}")
    print("=" * 60)

    print("\nFirst five rows:")
    print(
        train_discretized.head().to_string(index=False)
    )

    print("\nBin distribution:")

    for col in numeric_cols:

        print(f"\n{col}:")

        print(
            train_discretized[col]
            .value_counts()
            .sort_index()
            .to_string()
        )


# ============================================================
# 12. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("EXPERIMENT COMPLETED")
print("=" * 60)

print("Saved:")

output_files = [
    "dtype_audit.csv",
    "numerical_distribution_summary.csv",
    "adult_normalized_train.csv",
    "adult_normalized_test.csv",
    "adult_equal_width_train.csv",
    "adult_equal_width_test.csv",
    "adult_equal_depth_train.csv",
    "adult_equal_depth_test.csv",
    "adult_kmeans_train.csv",
    "adult_kmeans_test.csv",
    "discretization_agreement.csv"
]

for filename in output_files:
    print(f"- {filename}")

print("\nAll preprocessing experiments completed successfully!")