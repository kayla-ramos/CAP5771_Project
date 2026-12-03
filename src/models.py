# ============================================================
# MODELS
# Classifier builders, baselines, and preprocessing pipelines
# ============================================================

from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.preprocessing import build_preprocessor, RANDOM_STATE


# ============================================================
# 1. MODEL CONFIGURATION
# ============================================================

POSITIVE_CLASS = ">50K"

CLASSIFIER_ORDER = [
    "Majority Baseline",
    "Random Baseline",
    "Decision Tree",
    "k-NN",
    "Random Forest"
]

# Placeholder hyperparameters for RQ3 (from Deliverable 1 grid).
# Replace these with the winning configuration from your chosen
# RQ1 validation strategy once RQ1 is finalized.
DEFAULT_RQ3_PARAMS = {
    "Decision Tree": {
        "max_depth": 10,
        "min_samples_leaf": 10,
        "ccp_alpha": 0.0
    },
    "k-NN": {
        "n_neighbors": 11,
        "metric": "euclidean",
        "leaf_size": 30
    },
    "Random Forest": {
        "n_estimators": 100,
        "max_features": "sqrt",
        "max_depth": 20
    }
}

# Candidate configurations used by RQ1 (from Deliverable 1 plan).
DECISION_TREE_CONFIGURATIONS = [
    {"classifier__max_leaf_nodes": n}
    for n in [2, 4, 6, 8, 10]
]

KNN_CONFIGURATIONS = [
    {"classifier__n_neighbors": k}
    for k in [3, 5, 7]
]

RANDOM_FOREST_CONFIGURATIONS = [
    {"classifier__max_features": f}
    for f in [0.2, 0.5, 0.8]
]

RQ1_CONFIGURATIONS = {
    "Decision Tree": DECISION_TREE_CONFIGURATIONS,
    "k-NN": KNN_CONFIGURATIONS,
    "Random Forest": RANDOM_FOREST_CONFIGURATIONS
}


def build_decision_tree(random_state=RANDOM_STATE):
    """Create the baseline Decision Tree classifier for RQ1."""
    return build_classifier(
        "Decision Tree",
        random_state=random_state
    )


# ============================================================
# 2. CLASSIFIER BUILDER
# ============================================================

def build_classifier(
    classifier_name,
    params=None,
    random_state=RANDOM_STATE
):
    """
    Instantiate one of the five RQ3 classifiers:
    - Majority Baseline (DummyClassifier, most_frequent)
    - Random Baseline (DummyClassifier, stratified)
    - Decision Tree (CART DecisionTreeClassifier)
    - k-NN (KNeighborsClassifier)
    - Random Forest (RandomForestClassifier)
    """

    model_params = dict(params) if params is not None else {}

    if classifier_name == "Majority Baseline":
        return DummyClassifier(strategy="most_frequent")

    if classifier_name == "Random Baseline":
        return DummyClassifier(
            strategy="stratified",
            random_state=random_state
        )

    if classifier_name == "Decision Tree":
        return DecisionTreeClassifier(
            random_state=random_state,
            **model_params
        )

    if classifier_name == "k-NN":
        return KNeighborsClassifier(**model_params)

    if classifier_name == "Random Forest":
        if "n_jobs" not in model_params:
            model_params["n_jobs"] = -1
        return RandomForestClassifier(
            random_state=random_state,
            **model_params
        )

    raise ValueError(f"Unknown classifier: {classifier_name}")


# ============================================================
# 3. FULL MODEL PIPELINE
# ============================================================

def build_model_pipeline(
    classifier_name,
    params=None,
    scale_numeric=None,
    preprocessor=None,
    random_state=RANDOM_STATE
):
    """
    Build a leak-free preprocessing + classifier Pipeline.

    Consistent with src/preprocessing.py and experiments/RQ2.py:
      - When preprocessor is None (d0 continuous features):
          * k-NN scales numeric features with MinMaxScaler().
          * Tree models and baselines leave numeric features unscaled.
          * Categorical features are imputed and one-hot encoded.
      - When preprocessor is provided (e.g., equal_width_3 from RQ2),
        it is used directly inside the Pipeline.
    """

    if preprocessor is None:
        if scale_numeric is None:
            scale_numeric = (classifier_name == "k-NN")

        preprocessor = build_preprocessor(
            scale_numeric=scale_numeric
        )

    classifier = build_classifier(
        classifier_name=classifier_name,
        params=params,
        random_state=random_state
    )

    return Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", classifier)
    ])
