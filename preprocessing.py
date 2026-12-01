"""
preprocessing.py
------------------
This file turns a raw, messy CSV file into clean numeric data that a
machine learning model can actually learn from.

The steps it performs (in order) are:
    1. Load the CSV file safely (catch bad files early).
    2. Check that the chosen target column actually exists.
    3. Split columns into "numeric" and "categorical" groups.
    4. Fill in missing values (numeric -> median, categorical -> most common value).
    5. Encode categorical columns into numbers (One-Hot Encoding).
    6. Split the data into a training set and a testing set.

Beginner note: Models like Logistic Regression can only work with numbers,
not text like "Yes"/"No" or "DSL"/"Fiber optic". That's why encoding is required.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder


class DataValidationError(Exception):
    """Custom error type so app.py can show a friendly message to the user
    instead of a scary Python traceback."""
    pass


def load_csv(uploaded_file):
    """
    Load a CSV file uploaded through Streamlit's file_uploader into a
    pandas DataFrame, with basic validation.
    """
    try:
        df = pd.read_csv(uploaded_file)
    except Exception as e:
        raise DataValidationError(
            f"Could not read this file as a CSV. Please check the format. Details: {e}"
        )

    if df.empty:
        raise DataValidationError("The uploaded CSV file is empty.")

    if df.shape[1] < 2:
        raise DataValidationError(
            "The dataset needs at least 2 columns: one target column and one feature column."
        )

    return df


def validate_target_column(df, target_column):
    """Raise a friendly error if the chosen target column is invalid."""
    if target_column not in df.columns:
        raise DataValidationError(
            f"Column '{target_column}' was not found in the dataset."
        )

    # A classification target needs at least 2 distinct classes to be learnable.
    n_classes = df[target_column].nunique(dropna=True)
    if n_classes < 2:
        raise DataValidationError(
            f"The target column '{target_column}' only has {n_classes} unique value(s). "
            "Classification needs at least 2 classes (e.g. Yes/No)."
        )


def identify_column_types(df, target_column):
    """
    Look at the feature columns (everything except the target) and split
    them into numeric columns and categorical (text/object) columns.
    """
    feature_df = df.drop(columns=[target_column])

    numeric_cols = feature_df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_cols = feature_df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    # Any column that isn't numeric or "text-like" (e.g. datetime) isn't supported yet.
    unsupported_cols = [
        col for col in feature_df.columns
        if col not in numeric_cols and col not in categorical_cols
    ]

    return numeric_cols, categorical_cols, unsupported_cols


def preprocess_data(df, target_column, test_size=0.2, random_state=42):
    """
    Full preprocessing pipeline. Returns everything the model-training
    step needs, plus an `info` dictionary describing what was done
    (useful to display in the Streamlit UI).
    """
    df = df.copy()
    validate_target_column(df, target_column)

    # Rows where the target itself is missing can't be used for training.
    before_rows = len(df)
    df = df.dropna(subset=[target_column])
    dropped_rows = before_rows - len(df)

    X = df.drop(columns=[target_column])
    y = df[target_column]

    numeric_cols, categorical_cols, unsupported_cols = identify_column_types(df, target_column)

    if not numeric_cols and not categorical_cols:
        raise DataValidationError("No usable feature columns were found in the dataset.")

    # If the target is text (e.g. "Yes"/"No"), convert it to 0/1 style numbers.
    # LabelEncoder remembers the mapping so we could decode predictions later.
    label_encoder = None
    if y.dtype == "object" or str(y.dtype) == "category":
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y)

    # Split BEFORE fitting the encoders. This avoids "data leakage" -
    # a common beginner mistake where information from the test set
    # accidentally influences training.
    stratify_option = y if len(pd.Series(y).unique()) > 1 else None
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=stratify_option
        )
    except ValueError:
        # Stratifying can fail on very small/imbalanced datasets - fall back gracefully.
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

    # Numeric columns: fill missing values with the median, then scale them
    # so all numbers are on a similar range (helps Logistic Regression especially).
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    # Categorical columns: fill missing values with the most common category,
    # then One-Hot Encode (turns "DSL"/"Fiber optic"/"No" into separate 0/1 columns).
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_cols),
        ("cat", categorical_transformer, categorical_cols),
    ])

    # Fit the preprocessor ONLY on training data, then apply it to both sets.
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # OneHotEncoder can return a "sparse matrix" - convert to a normal dense array.
    if hasattr(X_train_processed, "toarray"):
        X_train_processed = X_train_processed.toarray()
    if hasattr(X_test_processed, "toarray"):
        X_test_processed = X_test_processed.toarray()

    info = {
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "unsupported_cols": unsupported_cols,
        "dropped_rows_missing_target": dropped_rows,
        "n_train": X_train_processed.shape[0],
        "n_test": X_test_processed.shape[0],
        "n_features_after_encoding": X_train_processed.shape[1],
        "label_encoder": label_encoder,
    }

    return X_train_processed, X_test_processed, y_train, y_test, info
