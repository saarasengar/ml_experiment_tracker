"""
app.py
-------
This is the main file that runs the Streamlit web application.
Run it with:  streamlit run app.py

What this file does:
    1. Lets the user upload a CSV file (or use the included sample dataset).
    2. Lets the user pick a target column, a model, and hyperparameters.
    3. Runs the ML experiment (preprocessing -> training -> evaluation).
    4. Saves the results to SQLite (via database.py).
    5. Shows a dashboard where past experiments can be viewed and compared.

This file does NOT contain any ML or database logic itself - it just
calls functions from preprocessing.py, ml_model.py and database.py.
Keeping the UI separate from the logic is a simple but real software
engineering practice (separation of concerns).
"""

import json
import pandas as pd
import streamlit as st
import plotly.express as px

import database
import preprocessing
import ml_model


# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="ML Experiment Tracker",
    page_icon="🧪",
    layout="wide",
)

# Make sure the experiments table exists before we do anything else.
database.init_db()

st.title("🧪 ML Experiment Tracker & Orchestrator")
st.caption(
    "Upload a dataset, train a model, and automatically track and compare "
    "your experiments — a simple, beginner-friendly take on MLOps."
)

# session_state lets values survive Streamlit's re-runs (it re-runs the whole
# script every time a widget is used). We use it to remember the loaded dataset.
if "df" not in st.session_state:
    st.session_state.df = None
if "dataset_name" not in st.session_state:
    st.session_state.dataset_name = None


tab_experiment, tab_dashboard = st.tabs(["🧪 Run Experiment", "📊 Dashboard"])


# ===========================================================================
# TAB 1: RUN EXPERIMENT
# ===========================================================================
with tab_experiment:

    st.subheader("1. Load a dataset")

    data_source = st.radio(
        "Choose a data source",
        ["Use the included sample dataset (customer churn)", "Upload my own CSV file"],
        horizontal=False,
    )

    if data_source == "Upload my own CSV file":
        uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])
        if uploaded_file is not None:
            try:
                st.session_state.df = preprocessing.load_csv(uploaded_file)
                st.session_state.dataset_name = uploaded_file.name
            except preprocessing.DataValidationError as e:
                st.error(f"❌ {e}")
                st.session_state.df = None
    else:
        try:
            st.session_state.df = pd.read_csv("data/sample_dataset.csv")
            st.session_state.dataset_name = "sample_dataset.csv"
        except FileNotFoundError:
            st.error(
                "❌ Sample dataset not found. Make sure data/sample_dataset.csv exists."
            )
            st.session_state.df = None

    df = st.session_state.df

    if df is not None:
        st.success(
            f"Loaded **{st.session_state.dataset_name}** — "
            f"{df.shape[0]} rows × {df.shape[1]} columns"
        )
        with st.expander("Preview dataset", expanded=False):
            st.dataframe(df.head(10), use_container_width=True)

        st.divider()
        st.subheader("2. Choose the target column")

        target_column = st.selectbox(
            "This is the column your model will try to predict:",
            options=df.columns.tolist(),
            index=len(df.columns) - 1,  # default to the last column
        )

        # Show a quick preview of feature types so beginners understand
        # what the app is about to do automatically.
        try:
            numeric_cols, categorical_cols, unsupported_cols = (
                preprocessing.identify_column_types(df, target_column)
            )
            info_cols = st.columns(3)
            info_cols[0].metric("Numeric features", len(numeric_cols))
            info_cols[1].metric("Categorical features", len(categorical_cols))
            info_cols[2].metric("Missing values (total)", int(df.isnull().sum().sum()))

            if unsupported_cols:
                st.warning(
                    f"⚠️ These columns have unsupported data types and will be "
                    f"ignored: {unsupported_cols}"
                )
        except Exception as e:
            st.error(f"❌ Could not analyze columns: {e}")

        st.divider()
        st.subheader("3. Choose a model")

        model_name = st.selectbox("Model", ml_model.SUPPORTED_MODELS)

        st.markdown("**Hyperparameters** (optional — sensible defaults are used otherwise)")
        hyperparameters = {}

        if model_name == "Logistic Regression":
            col1, col2 = st.columns(2)
            hyperparameters["C"] = col1.number_input(
                "C (inverse regularization strength)",
                min_value=0.01, max_value=100.0, value=1.0, step=0.1,
                help="Smaller values = stronger regularization (simpler model).",
            )
            hyperparameters["max_iter"] = col2.number_input(
                "max_iter (training iterations)",
                min_value=100, max_value=5000, value=1000, step=100,
            )

        elif model_name == "Decision Tree":
            max_depth = st.number_input(
                "max_depth (0 = unlimited depth)",
                min_value=0, max_value=100, value=0, step=1,
            )
            hyperparameters["max_depth"] = max_depth if max_depth > 0 else None

        elif model_name == "Random Forest":
            col1, col2 = st.columns(2)
            hyperparameters["n_estimators"] = col1.number_input(
                "n_estimators (number of trees)",
                min_value=10, max_value=1000, value=100, step=10,
            )
            max_depth = col2.number_input(
                "max_depth (0 = unlimited depth)",
                min_value=0, max_value=100, value=0, step=1,
            )
            hyperparameters["max_depth"] = max_depth if max_depth > 0 else None

        st.divider()
        st.subheader("4. Run the experiment")

        if st.button("🚀 Run Experiment", type="primary"):
            try:
                with st.spinner("Preprocessing data..."):
                    X_train, X_test, y_train, y_test, prep_info = preprocessing.preprocess_data(
                        df, target_column
                    )

                with st.spinner(f"Training {model_name}..."):
                    model = ml_model.get_model(model_name, hyperparameters)
                    results = ml_model.train_and_evaluate(
                        model, X_train, X_test, y_train, y_test
                    )

                # Save to SQLite. Hyperparameters must be stored as a string (JSON).
                experiment_id = database.insert_experiment(
                    model_name=model_name,
                    dataset_name=st.session_state.dataset_name,
                    target_column=target_column,
                    hyperparameters=json.dumps(hyperparameters),
                    accuracy=results["accuracy"],
                    precision=results["precision"],
                    recall=results["recall"],
                    f1_score=results["f1_score"],
                    training_time=results["training_time"],
                )

                st.success(f"✅ Experiment #{experiment_id} completed and saved!")

                metric_cols = st.columns(5)
                metric_cols[0].metric("Accuracy", f"{results['accuracy']:.3f}")
                metric_cols[1].metric("Precision", f"{results['precision']:.3f}")
                metric_cols[2].metric("Recall", f"{results['recall']:.3f}")
                metric_cols[3].metric("F1-score", f"{results['f1_score']:.3f}")
                metric_cols[4].metric("Training time", f"{results['training_time']:.3f}s")

                with st.expander("Preprocessing summary"):
                    st.write(
                        f"- Numeric columns used: {prep_info['numeric_cols']}\n"
                        f"- Categorical columns used: {prep_info['categorical_cols']}\n"
                        f"- Rows dropped (missing target): {prep_info['dropped_rows_missing_target']}\n"
                        f"- Training rows: {prep_info['n_train']}\n"
                        f"- Testing rows: {prep_info['n_test']}\n"
                        f"- Features after encoding: {prep_info['n_features_after_encoding']}"
                    )

                st.info("👉 Head to the **Dashboard** tab to see this experiment alongside past runs.")

            except preprocessing.DataValidationError as e:
                st.error(f"❌ Data problem: {e}")
            except ml_model.ModelTrainingError as e:
                st.error(f"❌ Model training problem: {e}")
            except Exception as e:
                st.error(f"❌ Unexpected error: {e}")

    else:
        st.info("⬆️ Load a dataset above to get started.")


# ===========================================================================
# TAB 2: DASHBOARD
# ===========================================================================
with tab_dashboard:

    experiments_df = database.get_all_experiments()

    if experiments_df.empty:
        st.info("No experiments yet. Run one in the **Run Experiment** tab first!")
    else:
        st.subheader("Overview")

        summary_cols = st.columns(3)
        summary_cols[0].metric("Total experiments", len(experiments_df))

        latest = experiments_df.iloc[0]  # already sorted newest-first
        summary_cols[1].metric(
            "Latest experiment",
            f"#{latest['experiment_id']} · {latest['model_name']}",
            help=f"Run at {latest['timestamp']}",
        )

        best = experiments_df.loc[experiments_df["accuracy"].idxmax()]
        summary_cols[2].metric(
            "Best accuracy",
            f"{best['accuracy']:.3f}",
            help=f"Experiment #{best['experiment_id']} ({best['model_name']} on {best['dataset_name']})",
        )

        st.divider()
        st.subheader("Experiment history")

        display_df = experiments_df.copy()
        display_df["accuracy"] = display_df["accuracy"].round(3)
        display_df["precision_score"] = display_df["precision_score"].round(3)
        display_df["recall"] = display_df["recall"].round(3)
        display_df["f1_score"] = display_df["f1_score"].round(3)
        display_df["training_time"] = display_df["training_time"].round(3)
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Model performance comparison")

        chart_tabs = st.tabs(["Accuracy", "F1-score", "Training time", "Avg. accuracy by model"])

        # Give every experiment a short, readable label for the x-axis of the charts.
        chart_df = experiments_df.copy()
        chart_df["label"] = "#" + chart_df["experiment_id"].astype(str) + " " + chart_df["model_name"]
        chart_df = chart_df.sort_values("experiment_id")

        with chart_tabs[0]:
            fig = px.bar(
                chart_df, x="label", y="accuracy", color="model_name",
                title="Accuracy by experiment", labels={"label": "Experiment", "accuracy": "Accuracy"},
            )
            st.plotly_chart(fig, use_container_width=True)

        with chart_tabs[1]:
            fig = px.bar(
                chart_df, x="label", y="f1_score", color="model_name",
                title="F1-score by experiment", labels={"label": "Experiment", "f1_score": "F1-score"},
            )
            st.plotly_chart(fig, use_container_width=True)

        with chart_tabs[2]:
            fig = px.bar(
                chart_df, x="label", y="training_time", color="model_name",
                title="Training time by experiment (seconds)",
                labels={"label": "Experiment", "training_time": "Training time (s)"},
            )
            st.plotly_chart(fig, use_container_width=True)

        with chart_tabs[3]:
            avg_by_model = experiments_df.groupby("model_name", as_index=False)["accuracy"].mean()
            fig = px.bar(
                avg_by_model, x="model_name", y="accuracy",
                title="Average accuracy per model type (across all experiments)",
                labels={"model_name": "Model", "accuracy": "Average accuracy"},
            )
            st.plotly_chart(fig, use_container_width=True)

        st.divider()
        st.subheader("Compare selected experiments")

        experiments_df["option_label"] = (
            "#" + experiments_df["experiment_id"].astype(str)
            + " · " + experiments_df["model_name"]
            + " · " + experiments_df["timestamp"]
        )

        selected_labels = st.multiselect(
            "Pick two or more experiments to compare side by side:",
            options=experiments_df["option_label"].tolist(),
        )

        if selected_labels:
            selected_ids = experiments_df.loc[
                experiments_df["option_label"].isin(selected_labels), "experiment_id"
            ].tolist()
            compare_df = database.get_experiments_by_ids(selected_ids)

            st.dataframe(
                compare_df[[
                    "experiment_id", "model_name", "dataset_name", "hyperparameters",
                    "accuracy", "precision_score", "recall", "f1_score", "training_time", "timestamp",
                ]],
                use_container_width=True,
                hide_index=True,
            )

            compare_melted = compare_df.melt(
                id_vars=["experiment_id", "model_name"],
                value_vars=["accuracy", "precision_score", "recall", "f1_score"],
                var_name="metric", value_name="value",
            )
            compare_melted["label"] = "#" + compare_melted["experiment_id"].astype(str) + " " + compare_melted["model_name"]

            fig = px.bar(
                compare_melted, x="metric", y="value", color="label", barmode="group",
                title="Metric comparison across selected experiments",
                labels={"metric": "Metric", "value": "Score"},
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.caption("Select experiments above to see a side-by-side comparison.")
