# ============================================================
# PREPROCESSING
# Loading, cleaning, splitting, imputing, encoding, and scaling
# ============================================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, KBinsDiscretizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from src.discretization import DISCRETIZATION_STRATEGIES


import csv

from src.paths import (
    RAW_DATA_PATH,
    TABLES_DIR
)


# ============================================================
# 1. DATASET CONFIGURATION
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

target_col = "income"

RANDOM_STATE = 42


# ============================================================
# 2. LOAD DATASET
# ============================================================


# ============================================================
# CSV STRUCTURAL AUDIT
# ============================================================

def audit_csv_structure():

    malformed_rows = []
    blank_lines = 0
    valid_rows = 0

    with open(RAW_DATA_PATH, "r", newline="") as file:

        reader = csv.reader(file)

        for line_number, row in enumerate(reader, start=1):

            if not row or all(not field.strip() for field in row):
                blank_lines += 1
                continue

            if len(row) != len(column_names):

                malformed_rows.append({
                    "Line": line_number,
                    "Column Count": len(row)
                })

            else:
                valid_rows += 1

    print("\n" + "=" * 60)
    print("CSV STRUCTURAL AUDIT")
    print("=" * 60)

    print("Valid records:", valid_rows)
    print("Blank lines:", blank_lines)
    print("Malformed records:", len(malformed_rows))

    if malformed_rows:

        print(pd.DataFrame(malformed_rows).to_string(index=False))

        raise ValueError(
            "Malformed CSV records found. "
            "Resolve these before loading the dataset."
        )

    return {
        "valid_records": valid_rows,
        "blank_lines": blank_lines,
        "malformed_records": len(malformed_rows)
    }

def load_dataset():

    audit_csv_structure()

    df = pd.read_csv(
        RAW_DATA_PATH,
        header=None,
        names=column_names,
        skipinitialspace=True
    )

    print("Dataset loaded successfully!")
    print("Dataset shape:", df.shape)

    return df


# ============================================================
# 3. INITIAL DATASET AUDIT
# ============================================================

def audit_dataset(df):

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

    print("\nDuplicate observations:")
    print(df.duplicated().sum())

    print("\nDataset information:")
    df.info()


# ============================================================
# 4. DATA TYPE CLEANING
# ============================================================

def clean_dataset(df):

    adults_clean = df.copy()

    # Convert numerical columns to numeric types.
    # Invalid or missing values become NumPy NaN.
    for col in numeric_cols:
        adults_clean[col] = pd.to_numeric(
            adults_clean[col].astype(str).str.strip(),
            errors="coerce"
        )

    # Clean categorical columns and convert missing-value markers
    # to NumPy NaN so scikit-learn's SimpleImputer can process them.
    for col in categorical_cols:
        cleaned_col = (
            adults_clean[col]
            .astype("string")
            .str.strip()
            .replace("?", pd.NA)
        )

        adults_clean[col] = pd.Series(
            cleaned_col.to_numpy(dtype=object, na_value=np.nan),
            index=adults_clean.index,
            dtype=object
        )

    # Clean target variable.
    # Remove whitespace and trailing periods.
    adults_clean[target_col] = (
        adults_clean[target_col]
        .astype("string")
        .str.strip()
        .str.rstrip(".")
    )

    # Target values cannot be imputed as predictors.
    if adults_clean[target_col].isna().any():

        raise ValueError(
            "Missing values found in the target variable."
        )

    return adults_clean


# ============================================================
# 5. BEFORE-AND-AFTER DTYPE AUDIT
# ============================================================

def create_dtype_audit(df, adults_clean):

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

    print("\nMissing values after cleaning:")
    print(adults_clean.isnull().sum())

    dtype_audit.to_csv(
        TABLES_DIR / "dtype_audit.csv"
    )

    print("\nSaved: results/tables/dtype_audit.csv")

    return dtype_audit


# ============================================================
# 6. NUMERICAL DISTRIBUTION SUMMARY
# ============================================================

def create_numerical_summary(adults_clean):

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
        TABLES_DIR / "numerical_distribution_summary.csv"
    )

    print(
        "\nSaved: results/tables/"
        "numerical_distribution_summary.csv"
    )

    return numeric_summary


# ============================================================
# 7. TRAIN/TEST SPLIT
# ============================================================

def split_dataset(adults_clean):

    X = adults_clean.drop(columns=[target_col])
    y = adults_clean[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.15,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\n" + "=" * 60)
    print("TRAIN/TEST SPLIT")
    print("=" * 60)

    print("Training shape:", X_train.shape)
    print("Testing shape:", X_test.shape)

    print("\nTraining target distribution:")
    print(y_train.value_counts(normalize=True))

    print("\nTesting target distribution:")
    print(y_test.value_counts(normalize=True))

    return X_train, X_test, y_train, y_test


# ============================================================
# 8. PREPROCESSING PIPELINES
# Numerical imputation, categorical imputation,
# one-hot encoding, and optional normalization
# ============================================================

# ============================================================
# BUILD PREPROCESSING PIPELINE
# ============================================================

def build_preprocessor(
    representation="original",
    scale_numeric=False
):
    """
    Build a preprocessing pipeline for one numerical representation.

    All transformations are fitted only on the training data.
    This function is compatible with sklearn cross-validation.
    """

    # --------------------------------------------------------
    # Numerical preprocessing
    # --------------------------------------------------------

    numeric_steps = [
        (
            "imputer",
            SimpleImputer(strategy="median")
        )
    ]

    if representation == "original":

        if scale_numeric:
            numeric_steps.append(
                ("scaler", MinMaxScaler())
            )

    else:

        try:
            method_name, bins_string = representation.rsplit("_", 1)
            n_bins = int(bins_string)

            strategy = DISCRETIZATION_STRATEGIES[method_name]

        except (ValueError, KeyError):
            raise ValueError(
                f"Invalid representation: {representation}"
            )

        if n_bins not in [3, 5, 8]:
            raise ValueError(
                "Number of bins must be 3, 5, or 8."
            )

        if scale_numeric:
            raise ValueError(
                "Do not apply MinMaxScaler to one-hot "
                "discretized numerical features."
            )

        numeric_steps.append(
            (
                "discretizer",
                KBinsDiscretizer(
                    n_bins=n_bins,
                    encode="onehot",
                    strategy=strategy,
                    random_state=42,
                    subsample=None
                )
            )
        )

    numeric_pipeline = Pipeline(numeric_steps)

    # --------------------------------------------------------
    # Categorical preprocessing
    # --------------------------------------------------------

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ])

    # --------------------------------------------------------
    # Combine both pipelines
    # --------------------------------------------------------

    preprocessor = ColumnTransformer([
        (
            "numeric",
            numeric_pipeline,
            numeric_cols
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_cols
        )
    ])

    return preprocessor


# ============================================================
# BUILD COMPLETE MODEL PIPELINE
# Preprocessing + classifier
# ============================================================

def build_model_pipeline(
    classifier,
    representation="original",
    scale_numeric=False
):
    """
    Construct a complete machine-learning pipeline.

    All preprocessing steps are fitted independently within
    each training fold during cross-validation.

    Parameters
    ----------
    classifier:
        An sklearn classifier instance.

    representation:
        original
        equal_width_3
        equal_width_5
        equal_width_8
        equal_depth_3
        equal_depth_5
        equal_depth_8
        kmeans_3
        kmeans_5
        kmeans_8

    scale_numeric:
        Apply MinMaxScaler to original continuous numerical features.
    """

    preprocessor = build_preprocessor(
        representation=representation,
        scale_numeric=scale_numeric
    )

    model_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    return model_pipeline


# ============================================================
# 9. MAIN DATA PREPARATION FUNCTION
# ============================================================

def load_and_split_data():

    # Load original dataset.
    df = load_dataset()

    # Initial dataset audit.
    audit_dataset(df)

    # Clean data types and missing-value indicators.
    adults_clean = clean_dataset(df)

    # Create dtype audit.
    create_dtype_audit(df, adults_clean)

    # Create numerical distribution summary.
    create_numerical_summary(adults_clean)

    # Split into training and testing datasets.
    X_train, X_test, y_train, y_test = split_dataset(
        adults_clean
    )

    return X_train, X_test, y_train, y_test


# ============================================================
# 10. PREPROCESS DATA FOR A CLASSIFIER
# ============================================================

def preprocess_for_model(
    X_train,
    X_test,
    y_train,
    y_test,
    scale_numeric=False
):

    # Build preprocessing pipeline.
    preprocessor = build_preprocessor(
        scale_numeric=scale_numeric
    )

    # Fit preprocessing using training data only.
    X_train_processed = preprocessor.fit_transform(X_train)

    # Apply the same fitted transformations to test data.
    X_test_processed = preprocessor.transform(X_test)

    print("\nPreprocessing completed.")
    print("Numerical scaling:", scale_numeric)
    print("Training matrix shape:", X_train_processed.shape)
    print("Testing matrix shape:", X_test_processed.shape)

    return (
        X_train_processed,
        X_test_processed,
        y_train,
        y_test,
        preprocessor
    )


# ============================================================
# 11. MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    X_train, X_test, y_train, y_test = load_and_split_data()

    # Decision Tree preprocessing (no normalization).
    X_train_dt, X_test_dt, _, _, dt_preprocessor = (
        preprocess_for_model(
            X_train,
            X_test,
            y_train,
            y_test,
            scale_numeric=False
        )
    )

    # k-NN preprocessing (Min-Max normalization).
    X_train_knn, X_test_knn, _, _, knn_preprocessor = (
        preprocess_for_model(
            X_train,
            X_test,
            y_train,
            y_test,
            scale_numeric=True
        )
    )

    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETED")
    print("=" * 60)