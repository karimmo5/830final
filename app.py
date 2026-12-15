import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

#BEGIN AI
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.metrics import (
    mean_squared_error, accuracy_score, balanced_accuracy_score, f1_score
)
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge, LogisticRegression

st.set_page_config(page_title="Animal Center Analysis", layout="wide")
sns.set_theme(style="whitegrid", context="paper", font_scale=0.82)
plt.rcParams.update({
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "figure.titlesize": 10,
})

st.markdown("""
<style>
[data-testid="stDataFrame"] { font-size: 0.82rem; }
[data-testid="stMetricValue"] { font-size: 1.35rem; }
[data-testid="stMetricLabel"] { font-size: 0.78rem; }
</style>
""", unsafe_allow_html=True)
#END AI

st.title("Austin Animal Center Analysis")
st.caption("Intake and outcome analysis, RBF modeling, and PCA")

@st.cache_data
def load_and_clean(intake_file, outcome_file):
    intake_raw = pd.read_csv(intake_file)
    outcome_raw = pd.read_csv(outcome_file)

    intake = intake_raw[
        ["Name", "Type", "Sex", "IsPreviouslySpayedNeutered",
         "Date of Birth", "Source Name", "Source Date", "Primary Breed",
         "Primary Color"]
    ].dropna().copy()
    intake.columns = [
        "Name", "Species", "Sex", "Spayed/Neutered", "DOB",
        "Intake Type", "Intake Date", "Primary Breed", "Primary Color"
    ]

    outcome = outcome_raw[
        ["Name", "Type", "Sex", "Spayed/Neutered", "Date of Birth",
         "Outcome Status", "Outcome Date", "Days in Shelter",
         "Primary Breed", "Primary Color"]
    ].dropna().copy()
    outcome.columns = [
        "Name", "Species", "Sex", "Spayed/Neutered", "DOB",
        "Outcome Type", "Outcome Date", "Days in Shelter",
        "Primary Breed", "Primary Color"
    ]

    species_map = {"Kitten": "Cat", "Cat": "Cat", "Puppy": "Dog", "Dog": "Dog"}
    intake["Species"] = intake["Species"].map(species_map)
    outcome["Species"] = outcome["Species"].map(species_map)
    intake = intake.dropna(subset=["Species"]).copy()
    outcome = outcome.dropna(subset=["Species"]).copy()

    intake["Spayed/Neutered"] = (
        intake["Spayed/Neutered"].astype(str).str.strip().str.upper()
        .map({"TRUE": True, "FALSE": False})
    )
    outcome["Spayed/Neutered"] = outcome["Spayed/Neutered"].map(
        {"Yes": True, "No": False}
    )
    outcome = outcome.dropna(subset=["Spayed/Neutered"]).copy()

    date_format = "%Y %b %d %I:%M:%S %p"
    for df, date_col in [(intake, "Intake Date"), (outcome, "Outcome Date")]:
        df["DOB"] = pd.to_datetime(df["DOB"], format=date_format, errors="coerce")
        df[date_col] = pd.to_datetime(df[date_col], format=date_format, errors="coerce")
        df.dropna(subset=["DOB", date_col], inplace=True)
        df["Spayed/Neutered"] = df["Spayed/Neutered"].astype(bool)
        df["Age (yrs)"] = (
            (df[date_col] - df["DOB"]).dt.days / 365.25
        ).round(3)
        df["DOB"] = df["DOB"].dt.strftime("%d-%m-%Y")
        df[date_col] = df[date_col].dt.strftime("%d-%m-%Y")
    return intake, outcome


def make_summary(left, right, column, left_name="Intakes", right_name="Outcomes"):
    a = left[column].value_counts(dropna=False)
    b = right[column].value_counts(dropna=False)
    result = pd.concat([a, b], axis=1).fillna(0).astype(int)
    result.columns = [left_name, right_name]
    result.index.name = column
    return result.reset_index()


def preprocess_features(X_train, X_test):
    categorical = X_train.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numerical = X_train.select_dtypes(include=["number"]).columns.tolist()
    transformers = []
    if categorical:
        transformers.append(("categorical", OneHotEncoder(handle_unknown="ignore"), categorical))
    if numerical:
        transformers.append(("numerical", StandardScaler(), numerical))
    preprocessor = ColumnTransformer(transformers=transformers)
    return preprocessor.fit_transform(X_train), preprocessor.transform(X_test)


def rbf_features(X, centers, gamma):
    return np.exp(-gamma * euclidean_distances(X, centers, squared=True))


def run_rbf(df, dataset_name, target, features, k, regression=False):
    model_df = df[features + [target]].dropna().copy()
    X = model_df[features]
    y = model_df[target]
    stratify = None
    if not regression and y.value_counts().min() >= 2:
        stratify = y
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=stratify
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

    X_train_p, X_test_p = preprocess_features(X_train, X_test)
    centers_count = min(int(k), X_train_p.shape[0])
    if centers_count < 1:
        raise ValueError("Not enough training data/features for RBF fitting.")
    km = KMeans(n_clusters=centers_count, random_state=42, n_init=10)
    km.fit(X_train_p)
    gamma = 1.0 / X_train_p.shape[1]
    train_rbf = rbf_features(X_train_p, km.cluster_centers_, gamma)
    test_rbf = rbf_features(X_test_p, km.cluster_centers_, gamma)

    if regression:
        model = Ridge(alpha=1.0)
        model.fit(train_rbf, y_train)
        train_pred, test_pred = model.predict(train_rbf), model.predict(test_rbf)
        return {
            "Dataset": dataset_name, "Variable": target, "Centers": centers_count,
            "Train MSE": mean_squared_error(y_train, train_pred),
            "Test MSE": mean_squared_error(y_test, test_pred)
        }
    model = LogisticRegression(max_iter=2000, random_state=42)
    model.fit(train_rbf, y_train)
    train_pred, test_pred = model.predict(train_rbf), model.predict(test_rbf)
    return {
        "Dataset": dataset_name, "Variable": target, "Centers": centers_count,
        "Train Accuracy": accuracy_score(y_train, train_pred),
        "Test Accuracy": accuracy_score(y_test, test_pred),
        "Train Balanced Accuracy": balanced_accuracy_score(y_train, train_pred),
        "Test Balanced Accuracy": balanced_accuracy_score(y_test, test_pred),
        "Train Macro F1": f1_score(y_train, train_pred, average="macro", zero_division=0),
        "Test Macro F1": f1_score(y_test, test_pred, average="macro", zero_division=0)
    }


def train_rbf_centers(split, k): # AI function from the notebook, written by hand
    X_train, X_test, y_train, y_test = split
    X_train_p, X_test_p = preprocess_features(X_train, X_test)
    centers_count = min(int(k), X_train_p.shape[0])
    if centers_count < 1:
        raise ValueError("Not enough centers.")
    km = KMeans(n_clusters=centers_count, random_state=42, n_init=10)
    km.fit(X_train_p)
    gamma = 1.0 / X_train_p.shape[1]
    train_rbf = rbf_features(X_train_p, km.cluster_centers_, gamma)
    test_rbf = rbf_features(X_test_p, km.cluster_centers_, gamma)
    model = Ridge(alpha=1.0)
    model.fit(train_rbf, y_train)
    train_pred = model.predict(train_rbf)
    test_pred = model.predict(test_rbf)
    return (
        mean_squared_error(y_train, train_pred),
        mean_squared_error(y_test, test_pred),
    )


def prepare_pca_data(df):
    categorical = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numerical = df.select_dtypes(include=["number"]).columns.tolist()
    transformers = []
    if categorical:
        transformers.append(("categorical", OneHotEncoder(handle_unknown="ignore"), categorical))
    if numerical:
        transformers.append(("numerical", StandardScaler(), numerical))
    return ColumnTransformer(transformers=transformers).fit_transform(df)

from pathlib import Path

INTAKE_FILENAME = "Austin_Animal_Center_Intakes_20261007.csv"
OUTCOME_FILENAME = "Austin_Animal_Center_Outcomes_20261007.csv"

@st.cache_data
def load_and_clean_from_paths(intake_path, intake_mtime, outcome_path, outcome_mtime):
    return load_and_clean(intake_path, outcome_path)

#BEGIN AI
def find_data_file(filename):
    app_dir = Path(__file__).resolve().parent
    candidates = [
        app_dir / filename,
        app_dir / "data" / filename,
        Path.cwd() / filename,
        Path.cwd() / "data" / filename,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    # Also search beneath the app directory, allowing a user to keep the
    # original CSVs in a nested folder without having to upload them.
    matches = list(app_dir.rglob(filename))
    return matches[0].resolve() if matches else None
#END AI

intake_path = find_data_file(INTAKE_FILENAME)
outcome_path = find_data_file(OUTCOME_FILENAME)

if intake_path is None or outcome_path is None:
    missing = []
    if intake_path is None:
        missing.append(INTAKE_FILENAME)
    if outcome_path is None:
        missing.append(OUTCOME_FILENAME)
    st.error(
        "Could not find the required data file(s): "
        + ", ".join(missing)
        + ". Place both CSV files in the same folder as app.py."
    )
    st.stop()

try:
    intake_df, outcome_df = load_and_clean_from_paths(
        str(intake_path), intake_path.stat().st_mtime,
        str(outcome_path), outcome_path.stat().st_mtime
    )
except Exception as exc:
    st.error(
        "Could not read the named CSV files. Please confirm they are either the same files, or sourced directly from the Austin Animal Shelter webpages."
    )
    st.stop()

intake_targets = ["Age (yrs)", "Species", "Sex", "Spayed/Neutered", "Intake Type"]
outcome_targets = ["Age (yrs)", "Species", "Sex", "Spayed/Neutered", "Outcome Type"]
intake_features = ["Species", "Age (yrs)", "Sex", "Spayed/Neutered", "Intake Type"]
outcome_features = ["Species", "Age (yrs)", "Sex", "Spayed/Neutered", "Outcome Type"]

tab_tables, tab_rbf, tab_pca = st.tabs(
    ["Tabulated Results", "RBF Fitting", "PCA Analysis"]
)

with tab_tables:
    st.subheader("Cleaned data")
    c1, c2 = st.columns(2)
    c1.metric("Intake records", f"{len(intake_df):,}")
    c2.metric("Outcome records", f"{len(outcome_df):,}")

    with st.expander("Intake data preview"):
        st.dataframe(intake_df, use_container_width=False)
    with st.expander("Outcome data preview"):
        st.dataframe(outcome_df, use_container_width=False)

    def paired_count_table_and_plot(df_left, df_right, column, title, xlabel):
        left_counts = df_left[column].value_counts()
        right_counts = df_right[column].value_counts()
        summary = pd.concat(
            [left_counts.rename("Intakes"), right_counts.rename("Outcomes")],
            axis=1
        ).fillna(0).astype(int).rename_axis(column).reset_index()

        st.markdown(f"#### {title}")
        st.dataframe(summary, use_container_width=False)

        plot_data = summary.melt(
            id_vars=column, var_name="Category", value_name="Count"
        )
        fig, ax = plt.subplots(figsize=(6, 3.6))
        sns.barplot(
            data=plot_data, x=column, y="Count", hue="Category",
            palette=["steelblue", "darkorange"], ax=ax
        )
        for container in ax.containers:
            ax.bar_label(container, fmt="{:,.0f}", padding=3)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Number of Animals")
        ax.tick_params(axis="x", rotation=25, labelsize=7)
        fig.tight_layout(pad=0.8)
        st.pyplot(fig, use_container_width=False)
        plt.close(fig)
        return summary

    species_summary = paired_count_table_and_plot(
        intake_df, outcome_df, "Species",
        "Animal Intake vs. Outcome by Species", "Species"
    )
    total_intakes = int(species_summary["Intakes"].sum())
    total_outcomes = int(species_summary["Outcomes"].sum())
    total_row = pd.DataFrame({
        "Species": ["Total"],
        "Intakes": [total_intakes],
        "Outcomes": [total_outcomes]
    })
    st.dataframe(pd.concat([species_summary, total_row], ignore_index=True),
                 use_container_width=False)
    st.write(
        "Total animal intakes − total animal outcomes: "
        f"**{total_intakes - total_outcomes:,}**"
    )

    paired_count_table_and_plot(
        intake_df, outcome_df, "Sex",
        "Animal Intake vs. Outcome by Sex", "Sex"
    )

    age_bins = [0, 1, 3, 7, 10, np.inf]
    age_labels = ["Under 1", "1-3", "3-7", "7-10", "10+"]
    intake_age = pd.cut(intake_df["Age (yrs)"], bins=age_bins,
                        labels=age_labels, right=False)
    outcome_age = pd.cut(outcome_df["Age (yrs)"], bins=age_bins,
                         labels=age_labels, right=False)
    age_summary = pd.concat([
        intake_age.value_counts().reindex(age_labels, fill_value=0).rename("Intakes"),
        outcome_age.value_counts().reindex(age_labels, fill_value=0).rename("Outcomes")
    ], axis=1).rename_axis("Age Bracket (yrs)").reset_index()
    st.markdown("#### Animal Intake vs. Outcome by Age Bracket")
    st.dataframe(age_summary, use_container_width=False)
    age_long = age_summary.melt(
        id_vars="Age Bracket (yrs)", var_name="Category", value_name="Count"
    )
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    sns.barplot(data=age_long, x="Age Bracket (yrs)", y="Count",
                hue="Category", palette=["steelblue", "darkorange"], ax=ax)
    for container in ax.containers:
        ax.bar_label(container, fmt="{:,.0f}", padding=3)
    ax.set_title("Animal Intake vs. Outcome by Age Bracket")
    ax.set_xlabel("Age Bracket (Years)")
    ax.set_ylabel("Number of Animals")
    fig.tight_layout(pad=0.8)
    st.pyplot(fig, use_container_width=False)
    plt.close(fig)

    paired_count_table_and_plot(
        intake_df, outcome_df, "Spayed/Neutered",
        "Animal Intake vs. Outcome by Spay/Neuter Status",
        "Spayed/Neutered"
    )

    intake_type_summary = (
        intake_df["Intake Type"].value_counts().rename_axis("Intake Type")
        .reset_index(name="Count")
    )
    intake_type_summary["Percentage"] = (
        intake_type_summary["Count"] / intake_type_summary["Count"].sum() * 100
    ).round(2)
    st.markdown("#### Distribution of Animal Intake Types")
    st.dataframe(intake_type_summary, use_container_width=False)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    sns.barplot(data=intake_type_summary, x="Intake Type", y="Count",
                hue="Intake Type", palette="Set2", legend=False, ax=ax)
    for container in ax.containers:
        ax.bar_label(container, fmt="{:,.0f}", padding=3)
    ax.set_title("Distribution of Animal Intake Types")
    ax.set_xlabel("Intake Type")
    ax.set_ylabel("Number of Animals")
    ax.tick_params(axis="x", rotation=30, labelsize=7)
    fig.tight_layout(pad=0.8)
    st.pyplot(fig, use_container_width=False)
    plt.close(fig)

    outcome_type_summary = (
        outcome_df["Outcome Type"].value_counts().rename_axis("Outcome Type")
        .reset_index(name="Count")
    )
    outcome_type_summary["Percentage"] = (
        outcome_type_summary["Count"] / outcome_type_summary["Count"].sum() * 100
    ).round(2)
    st.markdown("#### Distribution of Animal Outcome Types")
    st.dataframe(outcome_type_summary, use_container_width=False)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    sns.barplot(data=outcome_type_summary, x="Outcome Type", y="Count",
                hue="Outcome Type", palette="Set2", legend=False, ax=ax)
    for container in ax.containers:
        ax.bar_label(container, fmt="{:,.0f}", padding=3)
    ax.set_title("Distribution of Animal Outcome Types")
    ax.set_xlabel("Outcome Type")
    ax.set_ylabel("Number of Animals")
    ax.tick_params(axis="x", rotation=30, labelsize=7)
    fig.tight_layout(pad=0.8)
    st.pyplot(fig, use_container_width=False)
    plt.close(fig)

#BEGIN AI - DESPITE WRITING THIS IN THE NOTEBOOK AND UNDERSTANDING IT, I STRUGGLED TO IMPLEMENT THIS IN STREAMLIT. I ASKED CHATGPT 3.5 TO WALK ME THROUGH STEP BY STEP, CORRECTING MANY MISTAKES OVER THE COURSE OF A FEW HOURS.
# ---------------------------------------------------------------------
# Tab 2: RBF fitting
# ---------------------------------------------------------------------
with tab_rbf:
    st.subheader("RBF model fitting")
    centers = st.number_input(
        "Number of RBF centers for selected-model fitting",
        min_value=1, max_value=100, value=20, step=1
    )
    st.caption(
        "This selected center count is used for the regression and "
        "classification models below."
    )

    if st.button("Run selected RBF models", type="primary"):
        rows = []
        errors = []
        jobs = []
        for ds, df, targets, features in [
            ("Intake", intake_df, intake_targets, intake_features),
            ("Outcome", outcome_df, outcome_targets, outcome_features)
        ]:
            for target in targets:
                jobs.append((ds, df, target,
                             [f for f in features if f != target],
                             target == "Age (yrs)"))

        progress = st.progress(0)
        for i, (ds, df, target, features, regression) in enumerate(jobs):
            try:
                rows.append(run_rbf(df, ds, target, features, centers, regression))
            except Exception as exc:
                errors.append(f"{ds} — {target}: {exc}")
            progress.progress((i + 1) / len(jobs))

        st.session_state["rbf_selected_results"] = pd.DataFrame(rows)
        st.session_state["rbf_selected_errors"] = errors
        st.session_state["rbf_selected_centers"] = int(centers)

    if "rbf_selected_results" in st.session_state:
        results = st.session_state["rbf_selected_results"]
        chosen_centers = st.session_state["rbf_selected_centers"]

        st.markdown("#### Selected-center regression results")
        regression_results = results[results["Variable"] == "Age (yrs)"]
        if not regression_results.empty:
            st.dataframe(regression_results.round(4), use_container_width=False)
        else:
            st.info("No regression results were produced.")

        st.markdown("#### Selected-center classification results")
        classification_results = results[results["Variable"] != "Age (yrs)"]
        if not classification_results.empty:
            st.dataframe(classification_results.round(4), use_container_width=False)

        for err in st.session_state.get("rbf_selected_errors", []):
            st.warning(err)

        st.divider()
        st.markdown("### RBF regression: train/test MSE vs. number of centers")
        st.write(
            "This is a separate center-count experiment. It tests different number of "
            "RBF centers (5, 10, 20, 40, 60, 80, 100) independently of the "
            "single center count selected above."
        )

        if st.button("Run regression center sweep"):
            center_values = [5, 10, 20, 40, 60, 80, 100]
            sweep_rows = []
            sweep_errors = []
            sweep_progress = st.progress(0)
            sweep_jobs = [
                (ds, df, features, target)
                for ds, df, features, target in [
                    ("Intake", intake_df, intake_features, "Age (yrs)"),
                    ("Outcome", outcome_df, outcome_features, "Age (yrs)")
                ]
            ]
            total = len(sweep_jobs) * len(center_values)
            done = 0
            for ds, df, features, target in sweep_jobs:
                X = df[[f for f in features if f != target]]
                y = df[target]
                split = train_test_split(X, y, test_size=0.2, random_state=42)
                for k in center_values:
                    try:
                        train_mse, test_mse = train_rbf_centers(split, k)
                        sweep_rows.append({
                            "Dataset": ds, "Centers": k,
                            "Train MSE": train_mse, "Test MSE": test_mse
                        })
                    except Exception as exc:
                        sweep_errors.append(f"{ds}, {k} centers: {exc}")
                    done += 1
                    sweep_progress.progress(done / total)

            st.session_state["rbf_center_sweep"] = pd.DataFrame(sweep_rows)
            st.session_state["rbf_center_sweep_errors"] = sweep_errors

        if "rbf_center_sweep" in st.session_state:
            sweep_df = st.session_state["rbf_center_sweep"]
            st.markdown("#### Center-sweep results table")
            st.dataframe(sweep_df.round(4), use_container_width=False)
            if not sweep_df.empty:
                fig, axes = plt.subplots(1, 2, figsize=(14, 5))
                for ax, ds, color in [
                    (axes[0], "Intake", "steelblue"),
                    (axes[1], "Outcome", "darkorange")
                ]:
                    plot_data = sweep_df[sweep_df["Dataset"] == ds]
                    ax.plot(plot_data["Centers"], plot_data["Train MSE"],
                            marker="o", linewidth=2, color=color,
                            label="Training MSE")
                    ax.plot(plot_data["Centers"], plot_data["Test MSE"],
                            marker="s", linewidth=2, linestyle="--",
                            color="red", label="Testing MSE")
                    ax.set_title(f"{ds} RBF: Centers vs. MSE")
                    ax.set_xlabel("Number of RBF Centers")
                    ax.set_ylabel("Mean Squared Error")
                    ax.set_xticks([5, 10, 20, 40, 60, 80, 100])
                    ax.legend()
                    ax.grid(alpha=0.3)
                fig.suptitle("Age: RBF Network Performance vs. Number of Centers")
                fig.tight_layout()
                st.pyplot(fig, use_container_width=False)
                plt.close(fig)

                best_rows = sweep_df.loc[
                    sweep_df.groupby("Dataset")["Test MSE"].idxmin()
                ]
                st.markdown("#### Best center count by dataset")
                st.dataframe(best_rows[["Dataset", "Centers", "Test MSE"]].round(4),
                             use_container_width=False)
            for err in st.session_state.get("rbf_center_sweep_errors", []):
                st.warning(err)
    else:
        st.info(
            "Select a center count and click **Run selected RBF models**. "
            "The selected-model tables appear first; the separate regression "
            "center-sweep experiment is available below them."
        )
#END AI
with tab_pca:
    st.subheader("Principal component analysis")
    intake_pca_df = intake_df[["Species", "Age (yrs)", "Sex", "Spayed/Neutered", "Intake Type"]].copy()
    outcome_pca_df = outcome_df[["Species", "Age (yrs)", "Sex", "Spayed/Neutered", "Outcome Type"]].copy()
    intake_pca_X = prepare_pca_data(intake_pca_df)
    outcome_pca_X = prepare_pca_data(outcome_pca_df)
    intake_pca = PCA().fit(intake_pca_X)
    outcome_pca = PCA().fit(outcome_pca_X)

    max_k = min(len(intake_pca.explained_variance_ratio_), len(outcome_pca.explained_variance_ratio_))
    selected_k = st.selectbox("Number of principal components to retain (k)", options=list(range(1, max_k + 1)), index=min(4, max_k - 1))
    intake_retained = intake_pca.explained_variance_ratio_[:selected_k].sum() * 100
    outcome_retained = outcome_pca.explained_variance_ratio_[:selected_k].sum() * 100
    m1, m2 = st.columns(2)
    m1.metric(f"Intake variance retained (k={selected_k})", f"{intake_retained:.2f}%")
    m2.metric(f"Outcome variance retained (k={selected_k})", f"{outcome_retained:.2f}%")

    st.markdown("#### Explained variance by component")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3), dpi=100)
    for ax, model, label, color in [
        (axes[0], intake_pca, "Intake", "steelblue"),
        (axes[1], outcome_pca, "Outcome", "darkorange")
    ]:
        vals = model.explained_variance_ratio_ * 100
        ax.bar([f"PC{i+1}" for i in range(len(vals))], vals, color=color)
        ax.set_title(f"{label} PCA — explained variance")
        ax.set_xlabel("Principal component")
        ax.set_ylabel("Variance explained (%)")
        ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    st.pyplot(fig, width="content")
    plt.close(fig)

    #BEGIN AI
    st.markdown("#### Cumulative variance retained")

    k_values = np.arange(1, max_k + 1)
    intake_cum = np.cumsum(intake_pca.explained_variance_ratio_[:max_k]) * 100
    outcome_cum = np.cumsum(outcome_pca.explained_variance_ratio_[:max_k]) * 100

    variance_table = pd.DataFrame({
        "k Components": k_values,
        "Intake Variance (%)": intake_cum,
        "Outcome Variance (%)": outcome_cum
    })

    st.dataframe(variance_table.round(2), use_container_width=False)
    fig, ax = plt.subplots(figsize=(7, 3), dpi=100)
    ax.plot(k_values, intake_cum, marker="o", markersize=4,
            linewidth=1.5, label="Intake", color="steelblue")
    ax.plot(k_values, outcome_cum, marker="s", markersize=4,
            linewidth=1.5, label="Outcome", color="darkorange")
    ax.axhline(80, color="gray", linestyle="--",
            alpha=0.7, label="80% variance")
    ax.axhline(90, color="red", linestyle="--",
            alpha=0.7, label="90% variance")

    ax.set_title("Cumulative variance retained vs. number of components")
    ax.set_xlabel("Number of principal components k")
    ax.set_ylabel("Cumulative variance retained (%)")

    ax.set_xticks(k_values)
    ax.set_ylim(0, 101)
    ax.tick_params(labelsize=8)

    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()

    st.pyplot(fig, width="content")
    plt.close(fig)
#END AI