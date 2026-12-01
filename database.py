"""
database.py
------------
This file handles everything related to storing and retrieving
experiment results using SQLite.

SQLite is a lightweight, file-based database - it doesn't need a
separate server, which makes it perfect for a beginner MLOps project.
All the data lives in a single file: experiments.db

Beginner note: "MLOps" experiment tracking really just means:
  1. Every time you train a model, you save what you did and how well it worked.
  2. Later, you can look back and compare all your attempts.
That's exactly what this file lets us do.
"""

import sqlite3
import pandas as pd
from datetime import datetime

DB_PATH = "experiments.db"


def get_connection():
    """Create and return a connection to the SQLite database file."""
    return sqlite3.connect(DB_PATH)


def init_db():
    """
    Create the 'experiments' table if it doesn't already exist.
    This is safe to call every time the app starts.
    """
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS experiments (
            experiment_id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_name TEXT NOT NULL,
            dataset_name TEXT NOT NULL,
            target_column TEXT NOT NULL,
            hyperparameters TEXT,
            accuracy REAL,
            precision_score REAL,
            recall REAL,
            f1_score REAL,
            training_time REAL,
            timestamp TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()


def insert_experiment(model_name, dataset_name, target_column, hyperparameters,
                       accuracy, precision, recall, f1_score, training_time):
    """
    Save one experiment's results as a new row in the database.

    hyperparameters is expected to already be a JSON string (see app.py),
    since SQLite can only store simple data types (text, numbers, etc.)
    and not Python dictionaries directly.

    Returns the new experiment_id (the row's primary key).
    """
    conn = get_connection()
    cursor = conn.cursor()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    cursor.execute("""
        INSERT INTO experiments (
            model_name, dataset_name, target_column, hyperparameters,
            accuracy, precision_score, recall, f1_score, training_time, timestamp
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        model_name, dataset_name, target_column, hyperparameters,
        accuracy, precision, recall, f1_score, training_time, timestamp
    ))

    conn.commit()
    new_id = cursor.lastrowid
    conn.close()
    return new_id


def get_all_experiments():
    """
    Return every saved experiment as a pandas DataFrame,
    newest experiments first. Returns an empty DataFrame if
    no experiments have been run yet.
    """
    conn = get_connection()
    try:
        df = pd.read_sql_query(
            "SELECT * FROM experiments ORDER BY experiment_id DESC", conn
        )
    finally:
        conn.close()
    return df


def get_experiments_by_ids(experiment_ids):
    """
    Return only the experiments whose experiment_id is in the given list.
    Used for the "compare selected experiments" feature.
    """
    if not experiment_ids:
        return pd.DataFrame()

    conn = get_connection()
    try:
        placeholders = ",".join("?" for _ in experiment_ids)
        query = f"SELECT * FROM experiments WHERE experiment_id IN ({placeholders})"
        df = pd.read_sql_query(query, conn, params=experiment_ids)
    finally:
        conn.close()
    return df


def delete_all_experiments():
    """
    Utility function to clear the experiment history.
    Not wired to a button by default, but handy for testing/resetting the demo.
    """
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM experiments")
    conn.commit()
    conn.close()
