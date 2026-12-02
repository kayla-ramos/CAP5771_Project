#run the complete RQ2 experiment
# ============================================================
# RQ2: EFFECT OF DISCRETIZATION ON CLASSIFICATION PERFORMANCE
# Compare Decision Tree and k-NN using 10 dataset representations
# ============================================================

import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import f1_score

from src.paths import RQ2_DATA_DIR, TABLES_DIR

from src.preprocessing import (
    load_and_split_data,
    numeric_cols,
    categorical_cols,
    target_col
)
from src.discretization import generate_discretized_datasets


# ============================================================
# 1. RQ2 CONFIGURATION
# ============================================================

BIN_COUNTS = [3, 5, 8]

# The positive class for the Adult Income classification task.
POSITIVE_CLASS = ">50K"

# Keep the same split and random state used in preprocessing.py.
RANDOM_STATE = 42


# ============================================================
# 2. IMPUTE MISSING VALUES BEFORE DISCRETIZATION
# ============================================================

def impute_features(X_train, X_test):
    """
    Fit imputers on training data and apply them to both splits.

    Numerical attributes use median imputation.
    Categorical attributes use most-frequent-value imputation.

    Returns complete training and testing DataFrames.
    """

    X_train_imputed = X_train.copy()
    X_test_imputed = X_test.copy()

    # Numerical imputation: fit on training data only.
    numeric_imputer = SimpleImputer(strategy="median")

    X_train_imputed[numeric_cols] = numeric_imputer.fit_transform(
        X_train[numeric_cols]
    )

    X_test_imputed[numeric_cols] = numeric_imputer.transform(
        X_test[numeric_cols]
    )

    # Categorical imputation: fit on training data only.
    categorical_imputer = SimpleImputer(strategy="most_frequent")

    X_train_imputed[categorical_cols] = (
        categorical_imputer.fit_transform(X_train[categorical_cols])
    )

    X_test_imputed[categorical_cols] = (
        categorical_imputer.transform(X_test[categorical_cols])
    )

    return X_train_imputed, X_test_imputed


# ============================================================
# 3. SAVE A DATASET REPRESENTATION
# ============================================================

def save_dataset_representation(
    dataset_id,
    dataset_name,
    X_train,
    X_test,
    y_train,
    y_test
):
    """
    Save one representation's training and testing predictors,
    with the income target included.
    """

    train_output = X_train.copy()
    test_output = X_test.copy()

    train_output[target_col] = y_train
    test_output[target_col] = y_test

    train_path = (
        RQ2_DATA_DIR
        / f"rq2_{dataset_id}_{dataset_name}_train.csv"
    )

    test_path = (
        RQ2_DATA_DIR
        / f"rq2_{dataset_id}_{dataset_name}_test.csv"
    )

    train_output.to_csv(train_path, index=False)
    test_output.to_csv(test_path, index=False)

    print(f"Saved: {train_path.name}")
    print(f"Saved: {test_path.name}")


# ============================================================
# 4. BUILD MODEL-SPECIFIC PREPROCESSING
# ============================================================

def build_model_pipeline(dataset_id, classifier_name):
    """
    Build preprocessing and classifier pipeline.

    d0:
      - Numerical features remain continuous.
      - k-NN numerical features are Min-Max scaled.
      - Categorical features are one-hot encoded.

    d1-d9:
      - Discretized numerical features are categorical bin labels.
      - All predictors are one-hot encoded.
      - No scaling is applied to bin labels.

    The classifiers use scikit-learn default settings.
    """

    if dataset_id == "d0":

        # Continuous numerical features.
        if classifier_name == "k-NN":
            numeric_transformer = MinMaxScaler()
        else:
            numeric_transformer = "passthrough"

        categorical_transformer = OneHotEncoder(
            handle_unknown="ignore"
        )

        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "numeric",
                    numeric_transformer,
                    numeric_cols
                ),
                (
                    "categorical",
                    categorical_transformer,
                    categorical_cols
                )
            ]
        )

    else:

        # After discretization, all predictors are categorical:
        # original categorical attributes + numerical bin labels.
        all_categorical_cols = numeric_cols + categorical_cols

        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "categorical",
                    OneHotEncoder(handle_unknown="ignore"),
                    all_categorical_cols
                )
            ]
        )

    # Use the requested classifiers with default hyperparameters.
    if classifier_name == "Decision Tree":
        classifier = DecisionTreeClassifier()

    elif classifier_name == "k-NN":
        classifier = KNeighborsClassifier()

    else:
        raise ValueError("Unknown classifier.")

    return Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", classifier)
    ])


# ============================================================
# 5. TRAIN AND EVALUATE ONE CLASSIFIER
# ============================================================

def evaluate_classifier(
    dataset_id,
    classifier_name,
    X_train,
    X_test,
    y_train,
    y_test
):
    """
    Fit one classifier and calculate training and testing F1-score.
    The positive class is income >50K.
    """

    model_pipeline = build_model_pipeline(
        dataset_id=dataset_id,
        classifier_name=classifier_name
    )

    model_pipeline.fit(X_train, y_train)

    # Predictions on training and testing data.
    train_predictions = model_pipeline.predict(X_train)
    test_predictions = model_pipeline.predict(X_test)

    # Positive-class F1 score.
    train_f1 = f1_score(
        y_train,
        train_predictions,
        pos_label=POSITIVE_CLASS
    )

    test_f1 = f1_score(
        y_test,
        test_predictions,
        pos_label=POSITIVE_CLASS
    )

    return train_f1, test_f1


# ============================================================
# 6. RUN THE RQ2 EXPERIMENT
# ============================================================

def run_rq2():

    print("\n" + "=" * 70)
    print("RQ2: DISCRETIZATION AND CLASSIFICATION PERFORMANCE")
    print("=" * 70)

    # --------------------------------------------------------
    # Load, clean, and split the Adult Income dataset.
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = load_and_split_data()

    # Impute missing values using training data only.
    X_train_imputed, X_test_imputed = impute_features(
        X_train,
        X_test
    )

    # --------------------------------------------------------
    # d0: Original continuous numerical attributes.
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("GENERATING d0: ORIGINAL CONTINUOUS DATA")
    print("=" * 60)

    save_dataset_representation(
        dataset_id="d0",
        dataset_name="original",
        X_train=X_train_imputed,
        X_test=X_test_imputed,
        y_train=y_train,
        y_test=y_test
    )

    # --------------------------------------------------------
    # d1-d9: Three discretization methods x three bin counts.
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("GENERATING d1-d9: DISCRETIZED DATASETS")
    print("=" * 60)

    discretized_datasets, _, bin_ranges = (
        generate_discretized_datasets(
            X_train=X_train_imputed,
            X_test=X_test_imputed,
            numeric_cols=numeric_cols,
            bin_counts=BIN_COUNTS,
            random_state=RANDOM_STATE
        )
    )

    # Save all nine discretized training/testing datasets.
    dataset_names = {
        "d1": "equal_width_3",
        "d2": "equal_width_5",
        "d3": "equal_width_8",
        "d4": "equal_depth_3",
        "d5": "equal_depth_5",
        "d6": "equal_depth_8",
        "d7": "kmeans_3",
        "d8": "kmeans_5",
        "d9": "kmeans_8"
    }

    for dataset_id, (train_data, test_data) in (
        discretized_datasets.items()
    ):

        save_dataset_representation(
            dataset_id=dataset_id,
            dataset_name=dataset_names[dataset_id],
            X_train=train_data,
            X_test=test_data,
            y_train=y_train,
            y_test=y_test
        )

    # Save actual bin ranges for the report.
    bin_ranges_path = TABLES_DIR / "rq2_bin_ranges.csv"
    bin_ranges.to_csv(bin_ranges_path, index=False)

    print(f"\nSaved bin ranges: {bin_ranges_path}")

    # --------------------------------------------------------
    # Evaluate Decision Tree and k-NN on d0-d9.
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("MODEL TRAINING AND EVALUATION")
    print("=" * 60)

    all_datasets = {
        "d0": (X_train_imputed, X_test_imputed)
    }

    all_datasets.update(discretized_datasets)

    performance_results = []

    for dataset_id, (train_data, test_data) in all_datasets.items():

        print("\n" + "-" * 60)
        print(f"Evaluating {dataset_id}")
        print("-" * 60)

        result = {"Dataset": dataset_id}

        for classifier_name, prefix in [
            ("Decision Tree", "DT"),
            ("k-NN", "kNN")
        ]:

            train_f1, test_f1 = evaluate_classifier(
                dataset_id=dataset_id,
                classifier_name=classifier_name,
                X_train=train_data,
                X_test=test_data,
                y_train=y_train,
                y_test=y_test
            )

            result[f"{prefix} Train F1"] = train_f1
            result[f"{prefix} Test F1"] = test_f1

            print(
                f"{classifier_name}: "
                f"Train F1 = {train_f1:.4f}, "
                f"Test F1 = {test_f1:.4f}"
            )

        performance_results.append(result)

    # --------------------------------------------------------
    # Save the required 10-row performance table.
    # --------------------------------------------------------

    performance_df = pd.DataFrame(performance_results)

    performance_columns = [
        "Dataset",
        "DT Train F1",
        "DT Test F1",
        "kNN Train F1",
        "kNN Test F1"
    ]

    performance_df = performance_df[performance_columns]

    performance_path = TABLES_DIR / "rq2_performance.csv"

    performance_df.to_csv(
        performance_path,
        index=False
    )

    print("\n" + "=" * 70)
    print("RQ2 PERFORMANCE RESULTS")
    print("=" * 70)
    print(performance_df.round(4).to_string(index=False))

    print(f"\nSaved performance table: {performance_path}")
    print(f"Saved bin ranges: {bin_ranges_path}")

    print("\n" + "=" * 70)
    print("RQ2 EXPERIMENT COMPLETED")
    print("=" * 70)

    return performance_df, bin_ranges


# ============================================================
# 7. MAIN EXECUTION
# ============================================================

if __name__ == "__main__":
    run_rq2()
