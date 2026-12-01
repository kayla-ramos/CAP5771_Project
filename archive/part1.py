import pandas as pd
import numpy as np
import warnings

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, KBinsDiscretizer


# ============================================================
# 1. LOAD DATASET
# ============================================================

column_names = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education-num",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "native-country",
    "income"
]

df = pd.read_csv(
    "../data/raw/adult.data.txt",
    header=None,
    names=column_names,
    skipinitialspace=True
)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

print("\nFirst five rows:")
print(df.head().to_string(index=False))


# ============================================================
# 2. INITIAL DATASET AUDIT
# ============================================================

print("\n" + "=" * 60)
print("INITIAL DATASET AUDIT")
print("=" * 60)

print("\nDataset dimensions:")
print(df.shape)

print("\nOriginal data types:")
print(df.dtypes)

print("\nData type distribution:")
print(df.dtypes.value_counts())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDataset information:")
df.info()


# ============================================================
# 3. DATA TYPE CLEANING
# ============================================================

adults_clean = df.copy()

numeric_cols = [
    "age",
    "fnlwgt",
    "education-num",
    "capital-gain",
    "capital-loss",
    "hours-per-week"
]

categorical_cols = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country"
]

# Convert numerical columns to numeric types.
# Invalid values become NaN.
for col in numeric_cols:
    adults_clean[col] = pd.to_numeric(
        adults_clean[col].astype(str).str.strip(),
        errors="coerce"
    )

# Convert categorical columns to Pandas string types.
# Remove whitespace and replace '?' with missing values.
for col in categorical_cols:
    adults_clean[col] = (
        adults_clean[col]
        .astype("string")
        .str.strip()
        .replace("?", pd.NA)
    )

# Clean target variable.
# Remove whitespace and trailing periods.
adults_clean["income"] = (
    adults_clean["income"]
    .astype("string")
    .str.strip()
    .str.rstrip(".")
)


# ============================================================
# 4. BEFORE-AND-AFTER DTYPE AUDIT
# ============================================================

print("\n" + "=" * 60)
print("BEFORE-AND-AFTER DTYPE AUDIT")
print("=" * 60)

dtype_audit = pd.DataFrame({
    "Original Dtype": df.dtypes.astype(str),
    "Cleaned Dtype": adults_clean.dtypes.astype(str),
    "Changed": (
        df.dtypes.astype(str) !=
        adults_clean.dtypes.astype(str)
    )
})

print(dtype_audit.to_string())

print("\nOriginal data type distribution:")
print(df.dtypes.value_counts())

print("\nCleaned data type distribution:")
print(adults_clean.dtypes.value_counts())

print("\nMissing values after cleaning:")
print(adults_clean.isnull().sum())

dtype_audit.to_csv("dtype_audit.csv")


# ============================================================
# 5. NUMERICAL DISTRIBUTION SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("NUMERICAL DISTRIBUTION SUMMARY")
print("=" * 60)

numeric_summary = adults_clean[numeric_cols].describe().T

# Add additional statistical measurements.
numeric_summary["range"] = (
    numeric_summary["max"] - numeric_summary["min"]
)

numeric_summary["variance"] = (
    adults_clean[numeric_cols].var()
)

numeric_summary["skewness"] = (
    adults_clean[numeric_cols].skew()
)

# Reorder columns.
numeric_summary = numeric_summary[
    [
        "count",
        "mean",
        "std",
        "min",
        "25%",
        "50%",
        "75%",
        "max",
        "range",
        "variance",
        "skewness"
    ]
]

print(numeric_summary.round(2).to_string())

numeric_summary.to_csv(
    "numerical_distribution_summary.csv"
)

print("\nSaved: numerical_distribution_summary.csv")


# ============================================================
# 6. TRAIN/TEST SPLIT
# ============================================================

X = adults_clean.drop(columns=["income"])
y = adults_clean["income"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.15,
    random_state=42,
    stratify=y
)

print("\n" + "=" * 60)
print("TRAIN/TEST SPLIT")
print("=" * 60)

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)


# ============================================================
# 7. NUMERICAL IMPUTATION
# ============================================================

# Fit the imputer on training data only.
imputer = SimpleImputer(strategy="median")

X_train_numeric = imputer.fit_transform(
    X_train[numeric_cols]
)

X_test_numeric = imputer.transform(
    X_test[numeric_cols]
)

print("\nNumerical missing values imputed using median.")


# ============================================================
# 8. NORMALIZATION
# ============================================================

print("\n" + "=" * 60)
print("NUMERICAL NORMALIZATION")
print("=" * 60)

normalize_cols = [
    "fnlwgt",
    "capital-gain",
    "capital-loss"
]

# Create copies of the original datasets.
X_train_normalized = X_train.copy()
X_test_normalized = X_test.copy()

# Identify the positions of the columns to normalize.
normalize_indices = [
    numeric_cols.index(col)
    for col in normalize_cols
]

# Extract imputed values for selected columns.
train_to_normalize = X_train_numeric[:, normalize_indices]
test_to_normalize = X_test_numeric[:, normalize_indices]

# Fit Min-Max scaler on training data only.
scaler = MinMaxScaler()

train_scaled = scaler.fit_transform(train_to_normalize)
test_scaled = scaler.transform(test_to_normalize)

# Replace original values with normalized values.
X_train_normalized[normalize_cols] = train_scaled
X_test_normalized[normalize_cols] = test_scaled

# Add target variable back.
X_train_normalized["income"] = y_train
X_test_normalized["income"] = y_test

print("\nNormalized attributes:")
print(normalize_cols)

print("\nTraining data distribution after normalization:")
print(
    X_train_normalized[normalize_cols]
    .describe()
    .round(4)
    .to_string()
)

print("\nTesting data distribution after normalization:")
print(
    X_test_normalized[normalize_cols]
    .describe()
    .round(4)
    .to_string()
)

# Save normalized datasets.
X_train_normalized.to_csv(
    "adult_normalized_train.csv",
    index=False
)

X_test_normalized.to_csv(
    "adult_normalized_test.csv",
    index=False
)

print("\nSaved normalized training and testing datasets.")


# ============================================================
# 9. NUMERICAL DISTRIBUTION SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("NUMERICAL DISTRIBUTION SUMMARY")
print("=" * 70)

# ------------------------------------------------------------
# Original numerical distributions
# ------------------------------------------------------------

print("\nORIGINAL NUMERICAL DISTRIBUTIONS")
print("-" * 70)

original_summary = X_train[numeric_cols].copy()

# Use imputed training values for consistent statistics.
original_summary[numeric_cols] = X_train_numeric

original_stats = original_summary.describe().T

original_stats["range"] = (
    original_stats["max"] - original_stats["min"]
)

original_stats["variance"] = original_summary.var()
original_stats["skewness"] = original_summary.skew()

original_stats = original_stats[
    [
        "count",
        "mean",
        "std",
        "min",
        "25%",
        "50%",
        "75%",
        "max",
        "range",
        "variance",
        "skewness"
    ]
]

print(original_stats.round(2).to_string())

original_stats.to_csv(
    "numerical_distribution_original.csv"
)


# ------------------------------------------------------------
# Normalized numerical distributions
# ------------------------------------------------------------

print("\nNORMALIZED NUMERICAL DISTRIBUTIONS")
print("-" * 70)

normalized_summary = X_train_normalized[
    numeric_cols
].copy()

normalized_stats = normalized_summary.describe().T

normalized_stats["range"] = (
    normalized_stats["max"] - normalized_stats["min"]
)

normalized_stats["variance"] = normalized_summary.var()
normalized_stats["skewness"] = normalized_summary.skew()

normalized_stats = normalized_stats[
    [
        "count",
        "mean",
        "std",
        "min",
        "25%",
        "50%",
        "75%",
        "max",
        "range",
        "variance",
        "skewness"
    ]
]

print(normalized_stats.round(4).to_string())

normalized_stats.to_csv(
    "numerical_distribution_normalized.csv"
)


# ------------------------------------------------------------
# Combined comparison for normalized attributes
# ------------------------------------------------------------

print("\nNORMALIZATION COMPARISON")
print("-" * 70)

normalize_cols = [
    "fnlwgt",
    "capital-gain",
    "capital-loss"
]

comparison = pd.concat(
    {
        "Original": original_stats.loc[normalize_cols],
        "Normalized": normalized_stats.loc[normalize_cols]
    },
    names=["Dataset", "Attribute"]
)

print(comparison.round(4).to_string())

comparison.to_csv(
    "numerical_distribution_comparison.csv"
)

print("\nSaved:")
print("- numerical_distribution_original.csv")
print("- numerical_distribution_normalized.csv")
print("- numerical_distribution_comparison.csv")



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
