# loading, cleaning, splitting, imputing, encoding, and scaling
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