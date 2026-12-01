#prepping features for an ml model
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import KBinsDiscretizer

#separating features and target
target_var = "income"
X = adults_clean.drop(target_var)
Y = adults_clean[target_var]

#continuous columns will be discretized and others will be passed through
num_cols = [
    "age",
    "fnlwgt",
    "education_num"
    "capital_gain",
    "capital_loss",
    "hours_per_week",
]
other_cols = [c for c in X.columns if c not in num_cols]

#85/15 splitting
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.15, random_state=42, stratify=y)

#defining 3 discretization strategies
discretization_strategies = {
    "equal_width": "uniform",
    "equal_depth": "quantile",
    "kmeans": "kmeans",
}

datasets = {}

#fitting only on the X_train (85%) then transforming both the X_train and X_test

