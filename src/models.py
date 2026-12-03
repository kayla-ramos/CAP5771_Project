from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42

# Candidate model configurations for RQ1.
DECISION_TREE_CONFIGURATIONS = [
    {"classifier__max_leaf_nodes": n}
    for n in [2, 4, 6, 8, 10]
]


def build_decision_tree():
    """Create the baseline Decision Tree classifier."""
    return DecisionTreeClassifier(
        random_state=RANDOM_STATE
    )
