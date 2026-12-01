# 🧪 ML Experiment Tracker & Orchestrator

A beginner-friendly web app that lets you upload a dataset, train a
classification model, and automatically track and compare experiment
results — a simple, hands-on introduction to MLOps concepts, built with
nothing more exotic than Streamlit, scikit-learn, and SQLite.

---

## 1. Project Structure

```
ml-experiment-tracker/
│
├── app.py                    # Streamlit UI - the main entry point
├── ml_model.py                # Model creation, training, and evaluation
├── preprocessing.py           # Data cleaning, encoding, train/test split
├── database.py                # SQLite storage for experiment results
├── generate_sample_data.py    # One-time script that created the sample CSV
├── requirements.txt           # Python dependencies
├── README.md                  # This file
│
├── data/
│   └── sample_dataset.csv     # Ready-to-use sample dataset (customer churn)
│
└── experiments.db             # SQLite database (created automatically on first run)
```

### What each file is for

| File | Purpose |
|---|---|
| `app.py` | The Streamlit web app. Handles file upload, user inputs, and the dashboard. Contains **no** ML or database logic — it just calls the other modules. |
| `preprocessing.py` | Turns a raw CSV into clean, numeric, model-ready data: identifies column types, fills missing values, encodes categories, and splits into train/test sets. |
| `ml_model.py` | Builds the chosen scikit-learn model with the chosen hyperparameters, trains it, and calculates Accuracy/Precision/Recall/F1/training time. |
| `database.py` | All SQLite reads and writes: creating the table, saving a new experiment, and fetching experiment history. |
| `generate_sample_data.py` | A standalone script (not part of the running app) that generated `data/sample_dataset.csv`. Kept in the repo so you can see how the sample data was made, or regenerate it. |

This separation (UI vs. preprocessing vs. modeling vs. storage) is a small
but real example of clean software architecture — each file has **one job**.

---

## 2. Setup Instructions

**Requirements:** Python 3.9+

```bash
# 1. Navigate into the project folder
cd ml-experiment-tracker

# 2. (Recommended) Create a virtual environment
python3 -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py
```

Streamlit will open the app automatically in your browser
(usually at `http://localhost:8501`). If it doesn't, open that
URL manually.

The SQLite file `experiments.db` is created automatically the first
time you run the app — you don't need to set up any database yourself.

---

## 3. How the Project Works (End-to-End Walkthrough)

1. **Load data** — Use the included `data/sample_dataset.csv` (a synthetic
   customer-churn dataset) or upload your own CSV.
2. **Pick the target column** — the column you want the model to predict
   (e.g. `Churn`).
3. **Automatic analysis** — the app immediately shows how many numeric vs.
   categorical columns it found, and how many missing values exist.
4. **Pick a model** — Logistic Regression, Decision Tree, or Random Forest.
5. **(Optional) Set hyperparameters** — e.g. `C` for Logistic Regression,
   `max_depth` for the tree-based models.
6. **Click "Run Experiment"** — the app preprocesses the data, trains the
   model, evaluates it on a held-out test set, and saves everything to
   SQLite.
7. **Dashboard tab** — shows total experiments, the latest run, the best
   accuracy so far, a full history table, and Plotly charts comparing
   accuracy / F1-score / training time across all experiments. You can
   multi-select any set of experiments for a side-by-side comparison.

---

## 4. The Machine Learning Workflow (`preprocessing.py` + `ml_model.py`)

This is a standard, simplified supervised-learning classification pipeline:

1. **Validate input** — check the CSV parses correctly and the target
   column exists and has at least 2 classes.
2. **Identify column types** — numeric columns (`int64`/`float64`) vs.
   categorical columns (`object`/`category`/`bool`), based on pandas dtypes.
3. **Train/test split first** — the data is split into training (80%) and
   testing (20%) sets **before** any encoder is fit. This avoids "data
   leakage" (a common beginner mistake where information from the test set
   accidentally leaks into training, making results look better than they
   really are).
4. **Handle missing values**
   - Numeric columns → filled with the **median** (robust to outliers).
   - Categorical columns → filled with the **most frequent value**.
5. **Encode categorical columns** — using **One-Hot Encoding**, which turns
   a column like `ContractType` (`Month-to-month`/`One year`/`Two year`)
   into three separate 0/1 columns. This is necessary because models like
   Logistic Regression can only work with numbers.
6. **Scale numeric columns** — using `StandardScaler`, so features like
   `Age` (18–70) and `MonthlyCharges` (20–120) are on a comparable scale.
   This mainly helps Logistic Regression converge properly.
7. **Train the model** — using scikit-learn's `.fit()`.
8. **Evaluate the model** on the untouched test set:
   - **Accuracy** — overall % of correct predictions.
   - **Precision** — of predicted positives, how many were actually positive.
   - **Recall** — of actual positives, how many did the model catch.
   - **F1-score** — the harmonic mean of Precision and Recall.
   - (All calculated with `average="weighted"` so they still work correctly
     on multi-class or imbalanced targets.)
9. **Record training time** — wall-clock seconds for `model.fit()`.

---

## 5. How SQLite Stores Experiments (`database.py`)

SQLite is a **file-based** database — the entire database lives in a
single file (`experiments.db`), with no server to install or configure.
That makes it perfect for a small project like this while still teaching
real SQL concepts.

**Table schema:**

```sql
CREATE TABLE experiments (
    experiment_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name      TEXT NOT NULL,
    dataset_name    TEXT NOT NULL,
    target_column   TEXT NOT NULL,
    hyperparameters TEXT,      -- stored as a JSON string
    accuracy        REAL,
    precision_score REAL,
    recall          REAL,
    f1_score        REAL,
    training_time   REAL,
    timestamp       TEXT NOT NULL
);
```

A few implementation notes worth understanding for an interview:

- **`hyperparameters` is stored as a JSON string**, not a Python dictionary,
  because SQLite only understands simple types (text, numbers, etc.). The
  app uses `json.dumps()` when saving and could use `json.loads()` if it
  ever needed to reconstruct the dictionary (e.g. to re-run an experiment).
- **`experiment_id` auto-increments**, so every run gets a unique,
  ever-growing ID automatically — you never have to manage IDs manually.
- **Reads use pandas** (`pd.read_sql_query`), so experiment history comes
  back as a DataFrame that's trivial to display in Streamlit or feed into
  Plotly for charting.
- **Parameterized queries** (`?` placeholders) are used everywhere instead
  of string-formatting SQL, which protects against SQL injection — a good
  habit to mention in an interview even for a small project.

---

## 6. Suggestions for Testing the Project

- **Happy path:** Run all 3 models on the included sample dataset and
  confirm all 4 metrics + training time show up and get saved.
- **Missing target column:** Try selecting a column, then re-upload a
  different CSV that doesn't contain that column name — confirm the
  friendly error message appears instead of a crash.
- **Missing values:** The sample dataset already has some missing values
  in `Age` and `TechSupport` — confirm the app still runs successfully
  and check the "Preprocessing summary" panel.
- **Invalid file:** Try uploading a non-CSV file (e.g. a `.txt` or `.png`
  renamed to `.csv`) and confirm you get a clear error, not a crash.
- **Single-class target:** Try a CSV where the target column only has one
  unique value — confirm the app rejects it with an explanation.
- **Hyperparameter edge cases:** Set `max_depth` very low (e.g. 1) on the
  Decision Tree and confirm accuracy drops (this is a nice way to show the
  underfitting concept).
- **Dashboard comparison:** Run several experiments with different models,
  then use the multi-select comparison tool and confirm the chart and
  table only show the selected experiments.
- **Persistence check:** Close and re-open the app (`streamlit run app.py`
  again) and confirm previous experiments are still listed — this proves
  SQLite storage is actually persisting to disk, not just in memory.

---

## 7. Future Scope (Not Implemented Yet, By Design)

This project is intentionally kept simple. It's structured so these could
be added later without a rewrite:

- **MLflow integration** — swap/augment `database.py` with MLflow tracking
  for richer experiment metadata and a built-in comparison UI.
- **More models** — add entries to `ml_model.SUPPORTED_MODELS` and
  `ml_model.get_model()` (e.g. SVM, KNN, Gradient Boosting).
- **Hyperparameter tuning** — wrap training in `GridSearchCV` or
  `RandomizedSearchCV`.
- **Model downloading** — serialize the trained model with `joblib` and
  offer it via `st.download_button`.
- **Experiment versioning** — store the exact train/test split or dataset
  hash alongside each experiment for full reproducibility.
- **Model deployment** — wrap a saved model in a small FastAPI endpoint.
- **Cloud storage** — swap local SQLite/CSV for S3 + a hosted database.

---

## 8. Resume-Ready Project Description

> **ML Experiment Tracker & Orchestrator** — Built a full-stack, end-to-end
> machine learning application using Python, Streamlit, scikit-learn, and
> SQLite that lets users upload datasets, train classification models
> (Logistic Regression, Decision Tree, Random Forest), and automatically
> track, store, and compare experiment results. Implemented a modular
> preprocessing pipeline (missing-value imputation, one-hot encoding,
> feature scaling) using scikit-learn's `ColumnTransformer` and `Pipeline`
> to prevent data leakage, and built an interactive Plotly dashboard for
> comparing model performance (Accuracy, Precision, Recall, F1-score,
> training time) across experiments — demonstrating core MLOps concepts
> such as experiment tracking and reproducibility without relying on
> external infrastructure.

**Shorter version (for a resume bullet point):**
> Built a Streamlit-based ML experiment tracker with automated
> preprocessing, model training (scikit-learn), SQLite-backed experiment
> logging, and Plotly dashboards for comparing model performance across runs.

---

## 9. Possible Interview Questions & Answers

**Q: Why did you use SQLite instead of a "real" database like PostgreSQL?**
A: For a project of this scale, SQLite requires zero setup — it's just a
file — which keeps the project easy to run anywhere. It still uses real
SQL, so the same schema and queries would translate directly to
PostgreSQL/MySQL if the project needed to scale to concurrent multi-user
writes.

**Q: What is data leakage, and how did you avoid it?**
A: Data leakage happens when information from the test set influences
training, making evaluation metrics overly optimistic. I avoided it by
splitting the data into train/test sets **before** fitting the imputer,
scaler, and encoder — those are fit only on the training set and then
applied (`.transform()`, not `.fit_transform()`) to the test set.

**Q: Why "weighted" averaging for Precision/Recall/F1?**
A: Weighted averaging calculates the metric for each class and averages it
weighted by how many true instances of that class exist. It keeps the
metrics meaningful even if the target has more than two classes or the
classes are imbalanced, without requiring extra configuration from the user.

**Q: How would you extend this into a "real" MLOps pipeline?**
A: I'd introduce MLflow (or a similar tool) for richer experiment
metadata and artifact storage, add automated hyperparameter search, version
the exact dataset used per experiment (e.g. a content hash), containerize
the app for consistent deployment, and expose the trained model through an
API endpoint for serving.

**Q: What happens if the user uploads a dataset with a text column that
isn't the target, like a free-text comment field?**
A: It gets treated as a categorical column and one-hot encoded. For
high-cardinality text (like unique comments), that would create too many
columns — a known limitation. The natural next step would be to detect
high-cardinality columns and either drop them or apply NLP-specific
preprocessing (e.g. TF-IDF) instead.

**Q: Why split the code into four files instead of one big script?**
A: Separation of concerns — the UI (`app.py`), data preprocessing
(`preprocessing.py`), modeling (`ml_model.py`), and storage (`database.py`)
each change for different reasons and can be tested or reused
independently. For example, `preprocessing.py` and `ml_model.py` have no
dependency on Streamlit at all, so they could be reused in a script, a
notebook, or an API without modification.

**Q: How do you handle a model failing during training?**
A: `ml_model.train_and_evaluate()` wraps `.fit()` and `.predict()` in
try/except blocks and raises a custom `ModelTrainingError` with a
human-readable message, which `app.py` catches and displays with
`st.error()` instead of letting Streamlit crash with a raw traceback.

**Q: What's the trade-off of fitting the encoder before vs. after the
train/test split?**
A: Fitting after the split (what I did) is slightly more work but is
correct practice — it simulates truly unseen data at test time. Fitting
before the split is simpler but can leak information (e.g. the scaler's
mean/std would be influenced by test rows), inflating reported performance.

---

Happy experimenting! 🚀
