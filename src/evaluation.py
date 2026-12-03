import pandas as pd

from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report
)


POSITIVE_CLASS = ">50K"


def evaluate_selected_model(
    estimator,
    configuration,
    X_train,
    y_train,
    X_test,
    y_test,
    strategy_name
):
    """Fit a selected configuration and evaluate on held-out test data."""

    model = clone(estimator)
    model.set_params(**configuration)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = {
        "Strategy": strategy_name,
        "Selected Max Leaf Nodes": configuration[
            "classifier__max_leaf_nodes"
        ],
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test,
            predictions,
            pos_label=POSITIVE_CLASS,
            zero_division=0
        ),
        "Recall": recall_score(
            y_test,
            predictions,
            pos_label=POSITIVE_CLASS,
            zero_division=0
        ),
        "F1": f1_score(
            y_test,
            predictions,
            pos_label=POSITIVE_CLASS,
            zero_division=0
        ),
        "Balanced Accuracy": balanced_accuracy_score(
            y_test,
            predictions
        )
    }

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=["<=50K", ">50K"]
    )

    confusion_df = pd.DataFrame(
        matrix,
        index=["Actual <=50K", "Actual >50K"],
        columns=["Predicted <=50K", "Predicted >50K"]
    )

    return model, metrics, confusion_df
