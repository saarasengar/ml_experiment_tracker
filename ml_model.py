"""
ml_model.py
------------
This file is responsible for two things:
    1. Building a scikit-learn model based on the user's choice + hyperparameters.
    2. Training that model and calculating performance metrics.

Beginner note on the metrics we calculate:
    - Accuracy:  Out of all predictions, how many were correct?
    - Precision: When the model predicted "positive", how often was it right?
    - Recall:    Out of all real "positive" cases, how many did the model find?
    - F1-score:  A balance between Precision and Recall (their harmonic mean).
We use "weighted" averaging so these metrics work even if the target
has more than 2 classes, or the classes are imbalanced.
"""

import time
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Central place listing supported models.
# Adding a new model later (Future Scope) means adding one entry here.
SUPPORTED_MODELS = ["Logistic Regression", "Decision Tree", "Random Forest"]


class ModelTrainingError(Exception):
    """Custom error so app.py can show a friendly message instead of a crash."""
    pass


def get_model(model_name, hyperparameters=None):
    """
    Create (but don't train yet) a scikit-learn model based on the
    model_name and an optional dictionary of hyperparameters.
    """
    hyperparameters = hyperparameters or {}

    if model_name == "Logistic Regression":
        model = LogisticRegression(
            C=float(hyperparameters.get("C", 1.0)),
            max_iter=int(hyperparameters.get("max_iter", 1000)),
        )

    elif model_name == "Decision Tree":
        max_depth = hyperparameters.get("max_depth")
        model = DecisionTreeClassifier(
            max_depth=int(max_depth) if max_depth else None,
            random_state=42,
        )

    elif model_name == "Random Forest":
        max_depth = hyperparameters.get("max_depth")
        model = RandomForestClassifier(
            n_estimators=int(hyperparameters.get("n_estimators", 100)),
            max_depth=int(max_depth) if max_depth else None,
            random_state=42,
        )

    else:
        raise ModelTrainingError(f"Unsupported model type: {model_name}")

    return model


def train_and_evaluate(model, X_train, X_test, y_train, y_test):
    """
    Train the given model and calculate performance metrics on the test set.
    Returns a dictionary with accuracy, precision, recall, f1_score, and training_time.
    """
    try:
        start_time = time.time()
        model.fit(X_train, y_train)
        training_time = time.time() - start_time
    except Exception as e:
        raise ModelTrainingError(f"The model failed during training. Details: {e}")

    try:
        y_pred = model.predict(X_test)
        results = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
            "recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
            "f1_score": f1_score(y_test, y_pred, average="weighted", zero_division=0),
            "training_time": training_time,
        }
    except Exception as e:
        raise ModelTrainingError(f"The model failed during evaluation. Details: {e}")

    return results
