
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from pathlib import Path

# ---------------- PATHS ----------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data/processed/ai4i2020_cleaned.csv"
MODEL_FILE = BASE_DIR / "models/best_model.joblib"
COMPARISON_FILE = BASE_DIR / "reports/model_comparison_validation.csv"

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="MachineGuard | Predictive Maintenance",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"

)


# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
    .main {
        background-color: #f7f9fc;
    }

    h1 {
        color: #16324f;
        font-weight: 700;
    }

    h2, h3 {
        color: #24476b;
    }

    [data-testid="stMetric"] {
        background-color: white;
        border: 1px solid #e2e8f0;
        padding: 16px;
        border-radius: 12px;
    }

    [data-testid="stSidebar"] {
        background-color: #edf2f7;
    }

    .stButton button,
    .stDownloadButton button {
        border-radius: 8px;
        font-weight: 600;
    }


    /* Main content spacing */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1500px;
    }

    /* Sidebar branding */
    [data-testid="stSidebar"] h1 {
        font-size: 25px;
        letter-spacing: -0.5px;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        padding: 7px 10px;
        border-radius: 8px;
    }

    /* KPI cards */
    [data-testid="stMetric"] {
        border-radius: 14px;
        padding: 18px;
        transition: transform 0.2s ease;
    }

    [data-testid="stMetric"]:hover {
        transform: translateY(-3px);
    }

    [data-testid="stMetricLabel"] {
        font-size: 13px;
        font-weight: 600;
    }

    [data-testid="stMetricValue"] {
        font-size: 25px;
        font-weight: 700;
    }

    /* Buttons */
    .stButton button,
    .stDownloadButton button {
        border-radius: 9px;
        min-height: 42px;
        font-weight: 600;
        transition: all 0.2s ease;
    }

    .stButton button:hover,
    .stDownloadButton button:hover {
        transform: translateY(-2px);
    }

    /* Input fields */
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div {
        border-radius: 8px;
    }

    /* Charts and dataframes */
    [data-testid="stPlotlyChart"],
    [data-testid="stDataFrame"] {
        border-radius: 12px;
        overflow: hidden;
    }

    /* Section separators */
    hr {
        margin-top: 25px;
        margin-bottom: 25px;
        opacity: 0.35;
    }

    /* Footer */
    .dashboard-footer {
        text-align: center;
        padding: 22px;
        border-radius: 12px;
        margin-top: 30px;
        font-size: 13px;
    }

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD DATA ----------------

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_FILE)

    df.columns = df.columns.str.strip()

    df["Machine failure"] = pd.to_numeric(
        df["Machine failure"], errors="coerce"
    )

    df = df.dropna(subset=["Machine failure"])
    df["Machine failure"] = df["Machine failure"].astype(int)
    df = df.reset_index(drop=True)

    return df


@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)


df = load_data()
model = load_model()
comparison = pd.read_csv(COMPARISON_FILE)
# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.title("🏭 MachineGuard")

    st.caption("AI-Powered Predictive Maintenance")

    st.divider()

    st.subheader("Navigation")

    page = st.radio(
        "Select Section",
        [
            "Project Overview",
            "Dataset Analysis",
            "Failure Analysis",
            "Model Performance",
            "Machine Prediction"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.subheader("🎨 Appearance")

    theme = st.radio(
        "Choose Theme",
        ["Light Mode ☀️", "Dark Mode 🌙"],
        index=0
    )

    st.markdown("### Project Information")

    st.caption("Machine Learning Classification")

    st.caption("Dataset: AI4I 2020")

    st.caption("Model: Random Forest")

    st.divider()

    st.caption("Developed using Python & Streamlit")


# ---------------- THEME SETTINGS ----------------

if theme == "Dark Mode 🌙":

    background = "#0e1117"
    sidebar_bg = "#161b22"
    text_color = "#e6edf3"
    heading_color = "#58a6ff"
    card_bg = "#1c2430"
    border_color = "#30363d"

else:

    background = "#f7f9fc"
    sidebar_bg = "#edf2f7"
    text_color = "#263445"
    heading_color = "#16324f"
    card_bg = "#ffffff"
    border_color = "#e2e8f0"


# ---------------- APPLY THEME ----------------

st.markdown(
    f"""
    <style>

    .stApp {{
        background-color: {background};
        color: {text_color};
    }}

    [data-testid="stSidebar"] {{
        background-color: {sidebar_bg};
    }}

    h1, h2, h3, h4 {{
        color: {heading_color} !important;
    }}

    p, label, li, .stMarkdown {{
        color: {text_color};
    }}

    [data-testid="stMetric"] {{
        background-color: {card_bg};
        border: 1px solid {border_color};
        padding: 16px;
        border-radius: 12px;
    }}

    [data-testid="stDataFrame"] {{
        border: 1px solid {border_color};
        border-radius: 10px;
    }}

    div[data-testid="stForm"],
    div[data-testid="stExpander"] {{
        background-color: {card_bg};
        border: 1px solid {border_color};
        border-radius: 10px;
        padding: 10px;
    }}

    .stButton button,
    .stDownloadButton button {{
        border-radius: 8px;
        font-weight: 600;
    }}

    </style>
    """,
    unsafe_allow_html=True
)

# ---------------- DASHBOARD HEADER ----------------

header_col1, header_col2 = st.columns([3, 1])

with header_col1:
    st.caption("INDUSTRIAL AI / MACHINE MONITORING")

with header_col2:
    st.caption("● SYSTEM ONLINE")

st.divider()

# ---------------- OVERVIEW ----------------


if page == "Project Overview":

    st.title("🏭 MachineGuard")
    st.subheader("AI-Powered Predictive Maintenance System")

    st.markdown("""
    An intelligent machine learning application that analyzes
    industrial machine sensor readings to identify potential
    machine failures before they occur.
    """)

    st.divider()

    # DATASET STATISTICS
    total = len(df)
    failures = int(df["Machine failure"].sum())
    normal = total - failures
    failure_rate = (failures / total) * 100

    st.subheader("📊 Dataset Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Records", f"{total:,}")
    c2.metric("Normal Records", f"{normal:,}")
    c3.metric("Failure Records", f"{failures:,}")
    c4.metric("Failure Rate", f"{failure_rate:.2f}%")

    st.divider()

    # MODEL PERFORMANCE
    st.subheader("🤖 Machine Learning Model")

    st.write(
        "The Random Forest Classifier was selected based on "
        "validation F1-score and evaluated on a separate test dataset."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Selected Model", "Random Forest")
    c2.metric("Test Accuracy", "97.90%")
    c3.metric("Test Precision", "70.97%")
    c4.metric("Test Recall", "64.71%")

    st.divider()

    # PROJECT WORKFLOW
    st.subheader("⚙️ Project Workflow")

    steps = [
        ("01", "Data Collection", "AI4I 2020 Dataset"),
        ("02", "Data Cleaning", "Missing values and duplicates"),
        ("03", "Data Analysis", "EDA and visualization"),
        ("04", "Model Training", "ML classification models"),
        ("05", "Evaluation", "Performance metrics"),
        ("06", "Prediction", "Machine failure prediction")
    ]

    columns = st.columns(3)

    for i, (number, title, description) in enumerate(steps):
        with columns[i % 3]:
            st.markdown(f"### {number}. {title}")
            st.caption(description)

    st.divider()

    # DATASET DISTRIBUTION
    st.subheader("📈 Machine Condition Distribution")

    chart_col, info_col = st.columns([1.4, 1])

    with chart_col:

        distribution = pd.DataFrame({
            "Machine Condition": ["Normal", "Failure"],
            "Records": [normal, failures]
        })

        st.bar_chart(
            distribution.set_index("Machine Condition")
        )

    with info_col:

        st.markdown("**Dataset Insights**")

        st.write(f"• Normal machines: {normal:,}")
        st.write(f"• Failure records: {failures:,}")
        st.write(f"• Dataset size: {total:,} records")

        st.warning(
            "The dataset is imbalanced because failure records "
            "represent only a small portion of the total data."
        )

    st.divider()

    # PROJECT OBJECTIVES
    st.subheader("🎯 Project Objectives")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        - Analyze industrial sensor readings.
        - Identify patterns associated with failures.
        - Train machine learning classification models.
        """)

    with col2:
        st.markdown("""
        - Evaluate model performance.
        - Predict potential machine failures.
        - Support data-driven maintenance decisions.
        """)

    st.divider()

    # TECHNOLOGY STACK
    st.subheader("💻 Technology Stack")

    st.markdown("""
    **Programming:** Python

    **Data Processing:** Pandas, NumPy

    **Visualization:** Matplotlib, Seaborn

    **Machine Learning:** Scikit-learn, Random Forest

    **Dashboard:** Streamlit

    **Model Storage:** Joblib
    """)

    st.divider()

    # DATASET SOURCE
    st.subheader("📁 Dataset Information")

    st.write("**Dataset:** AI4I 2020 Predictive Maintenance Dataset")
    st.write("**Source:** UCI Machine Learning Repository")
    st.write("**Records:** 10,000")
    st.write("**Prediction Target:** Machine failure (0 = No, 1 = Yes)")

    st.caption(
        "Mini Project | MachineGuard Predictive Maintenance | 2026"
    )

# ---------------- DATASET ANALYSIS ----------------

elif page == "Dataset Analysis":

    st.title("📊 Dataset Analysis")
    st.write("Explore machine sensor data and understand its quality and distribution.")

    # DATASET SUMMARY
    total_rows = len(df)
    total_columns = len(df.columns)
    missing_values = int(df.isnull().sum().sum())
    duplicate_rows = int(df.duplicated().sum())

    st.subheader("Dataset Summary")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Records", f"{total_rows:,}")
    c2.metric("Total Columns", total_columns)
    c3.metric("Missing Values", missing_values)
    c4.metric("Duplicate Rows", duplicate_rows)

    st.divider()

    # DATA QUALITY
    st.subheader("🔍 Data Quality Report")

    quality = pd.DataFrame({
        "Data Quality Check": [
            "Original Records",
            "Cleaned Records",
            "Missing Values",
            "Duplicate Records"
        ],
        "Result": [
            10000,
            total_rows,
            missing_values,
            duplicate_rows
        ]
    })

    st.dataframe(quality, use_container_width=True, hide_index=True)

    if missing_values == 0 and duplicate_rows == 0:
        st.success("Dataset quality check passed: no missing or duplicate records.")
    else:
        st.warning("Dataset contains missing values or duplicate records.")

    st.divider()

    # DATA PREVIEW
    st.subheader("📋 Dataset Preview")

    st.caption("Select how many records you want to display.")

    preview_count = st.selectbox(
        "Number of records",
        [5, 10, 20, 50, 100],
        index=1
    )

    st.dataframe(
        df.head(preview_count),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # SENSOR ANALYSIS
    st.subheader("🌡️ Sensor Parameter Analysis")

    sensor_features = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ]

    selected_feature = st.selectbox(
        "Select sensor parameter",
        sensor_features
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("**Distribution of Sensor Readings**")

        fig, ax = plt.subplots(figsize=(7, 4))

        sns.histplot(
            df[selected_feature],
            bins=30,
            kde=True,
            ax=ax
        )

        ax.set_xlabel(selected_feature)
        ax.set_ylabel("Frequency")
        ax.set_title("Sensor Value Distribution")

        st.pyplot(fig)
        plt.close(fig)

    with col2:

        st.markdown("**Statistical Summary**")

        stats = df[selected_feature].describe().to_frame(
            name="Value"
        )

        st.dataframe(
            stats.style.format("{:.2f}"),
            use_container_width=True
        )

    st.divider()

    # NORMAL VS FAILURE COMPARISON
    st.subheader("⚖️ Sensor Readings: Normal vs Failure")

    comparison_data = (
        df.groupby("Machine failure")[selected_feature]
        .mean()
        .rename(index={
            0: "Normal Machine",
            1: "Machine Failure"
        })
        .to_frame("Average Reading")
    )

    st.bar_chart(comparison_data)

    st.caption(
        "This chart compares average sensor readings. "
        "A difference does not necessarily mean the sensor causes failure."
    )

    st.divider()

    # CORRELATION ANALYSIS
    st.subheader("🔗 Sensor Correlation Heatmap")

    correlation_features = sensor_features + ["Machine failure"]

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.heatmap(
        df[correlation_features].corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5,
        ax=ax
    )

    ax.set_title("Correlation Between Sensors and Machine Failure")

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "Correlation indicates statistical relationships, "
        "not direct cause-and-effect relationships."
    )

# ---------------- FAILURE ANALYSIS ----------------

elif page == "Failure Analysis":

    st.title("⚠️ Machine Failure Analysis")
    st.write(
        "Explore machine failures, failure categories and "
        "sensor patterns associated with machine breakdowns."
    )

    # FAILURE SUMMARY
    total_records = len(df)
    failure_records = df[df["Machine failure"] == 1]
    normal_records = df[df["Machine failure"] == 0]

    total_failures = len(failure_records)
    total_normal = len(normal_records)
    failure_rate = (total_failures / total_records) * 100

    st.subheader("Failure Summary")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Records", f"{total_records:,}")
    c2.metric("Failure Records", f"{total_failures:,}")
    c3.metric("Normal Records", f"{total_normal:,}")
    c4.metric("Failure Rate", f"{failure_rate:.2f}%")

    st.divider()

    # FAILURE CATEGORY ANALYSIS
    st.subheader("🔍 Failure Category Distribution")

    failure_categories = ["TWF", "HDF", "PWF", "OSF", "RNF"]

    category_counts = (
        failure_records[failure_categories].sum().sort_values(ascending=False)
    )

    col1, col2 = st.columns(2)

    with col1:

        fig, ax = plt.subplots(figsize=(7, 4))

        sns.barplot(
            x=category_counts.index,
            y=category_counts.values,
            hue=category_counts.index,
            legend=False,
            palette="viridis",
            ax=ax
        )

        ax.set_title("Failure Category Counts")
        ax.set_xlabel("Failure Category")
        ax.set_ylabel("Number of Records")

        st.pyplot(fig)
        plt.close(fig)

    with col2:

        category_table = pd.DataFrame({
            "Failure Category": category_counts.index,
            "Records": category_counts.values
        })

        st.dataframe(
            category_table,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "A record can contain more than one failure category, "
            "so category totals may exceed total failure records."
        )

    st.divider()

    # FAILURE BY MACHINE TYPE
    st.subheader("🏭 Failure Analysis by Machine Type")

    type_analysis = (
        df.groupby("Type")["Machine failure"]
        .agg(["count", "sum", "mean"])
        .reset_index()
    )

    type_analysis.columns = [
        "Machine Type",
        "Total Records",
        "Failure Records",
        "Failure Rate"
    ]

    type_analysis["Failure Rate"] *= 100

    col1, col2 = st.columns([1.2, 1])

    with col1:

        fig, ax = plt.subplots(figsize=(7, 4))

        sns.barplot(
            data=type_analysis,
            x="Machine Type",
            y="Failure Rate",
            hue="Machine Type",
            legend=False,
            palette="Set2",
            ax=ax
        )

        ax.set_title("Failure Rate by Machine Type")
        ax.set_ylabel("Failure Rate (%)")
        ax.set_xlabel("Machine Type")

        st.pyplot(fig)
        plt.close(fig)

    with col2:

        display_type = type_analysis.copy()
        display_type["Failure Rate"] = (
            display_type["Failure Rate"].map(lambda x: f"{x:.2f}%")
        )

        st.dataframe(
            display_type,
            use_container_width=True,
            hide_index=True
        )

    st.divider()

    # SENSOR COMPARISON
    st.subheader("🌡️ Sensor Readings Comparison")

    sensor_features = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ]

    selected_sensor = st.selectbox(
        "Choose a sensor parameter",
        sensor_features,
        key="failure_sensor"
    )

    sensor_comparison = pd.DataFrame({
        "Normal Machine": [
            normal_records[selected_sensor].mean()
        ],
        "Machine Failure": [
            failure_records[selected_sensor].mean()
        ]
    }).T

    sensor_comparison.columns = ["Average Reading"]

    st.bar_chart(sensor_comparison)

    st.dataframe(
        sensor_comparison.style.format("{:.2f}"),
        use_container_width=True
    )

    st.caption(
        "Average readings provide a descriptive comparison. "
        "They do not establish that a sensor value causes machine failure."
    )

    st.divider()

    # FAILURE INSIGHTS
    st.subheader("💡 Key Failure Insights")

    highest_category = category_counts.idxmax()
    highest_count = int(category_counts.max())

    highest_type = type_analysis.loc[
        type_analysis["Failure Rate"].idxmax()
    ]

    st.info(
        f"The most frequently recorded failure category is "
        f"{highest_category}, with {highest_count} category records."
    )

    st.info(
        f"Machine Type {highest_type['Machine Type']} has the highest "
        f"observed failure rate ({highest_type['Failure Rate']:.2f}%)."
    )

    st.warning(
        "These findings describe patterns in the AI4I dataset. "
        "They should not be treated as confirmed causes of machine failure."
    )

# ---------------- MODEL PERFORMANCE ----------------


# ---------------- MODEL PERFORMANCE ----------------

elif page == "Model Performance":

    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        roc_auc_score,
        confusion_matrix,
        roc_curve,
        ConfusionMatrixDisplay
    )
    from sklearn.inspection import permutation_importance

    st.title("🤖 Model Performance")
    st.write(
        "Evaluate the trained Random Forest model using "
        "test data and machine learning performance metrics."
    )

    # LOAD TEST DATA
    TEST_FILE = BASE_DIR / "data/processed/test.csv"
    test_df = pd.read_csv(TEST_FILE)

    features = [
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ]

    X_test = test_df[features]
    y_test = test_df["Machine failure"]

    # MODEL PREDICTIONS
    y_pred = model.predict(X_test)
    y_probability = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_probability)

    # PERFORMANCE METRICS
    st.subheader("📊 Test Performance Metrics")

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric("Accuracy", f"{accuracy * 100:.2f}%")
    c2.metric("Precision", f"{precision * 100:.2f}%")
    c3.metric("Recall", f"{recall * 100:.2f}%")
    c4.metric("F1-Score", f"{f1 * 100:.2f}%")
    c5.metric("ROC-AUC", f"{roc_auc * 100:.2f}%")

    st.caption(
        "Metrics are calculated on the separate 2,000-record test dataset."
    )

    st.divider()

    # MODEL COMPARISON
    st.subheader("⚖️ Model Comparison")

    st.write(
        "The following table compares the models using validation results."
    )

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )

    if "Model" in comparison.columns and "F1" in comparison.columns:

        st.markdown("**Validation F1-Score Comparison**")

        st.bar_chart(
            comparison.set_index("Model")[["F1"]]
        )

    st.caption(
        "Validation results are used for model selection. "
        "The metrics above show the selected model's separate test performance."
    )

    st.divider()

    # CONFUSION MATRIX
    st.subheader("🎯 Confusion Matrix")

    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(6, 4))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Normal", "Failure"]
    )

    display.plot(
        cmap="Blues",
        values_format="d",
        ax=ax,
        colorbar=False
    )

    ax.set_title("Random Forest - Confusion Matrix")

    st.pyplot(fig)
    plt.close(fig)

    tn, fp, fn, tp = cm.ravel()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Correct Normal", tn)
    c2.metric("Incorrect Failure Alert", fp)
    c3.metric("Missed Failures", fn)
    c4.metric("Correctly Detected Failures", tp)

    st.warning(
        f"The model missed {fn} actual failure records in the test dataset. "
        "This is important when evaluating a predictive maintenance system."
    )

    st.divider()

    # ROC CURVE
    st.subheader("📈 ROC Curve")

    fpr, tpr, thresholds = roc_curve(y_test, y_probability)

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.plot(
        fpr,
        tpr,
        label=f"Random Forest (AUC = {roc_auc:.3f})"
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Receiver Operating Characteristic (ROC)")
    ax.legend()
    ax.grid(alpha=0.3)

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "A higher ROC-AUC indicates better ability to distinguish "
        "between normal and failure records."
    )

    st.divider()

    # FEATURE IMPORTANCE
    st.subheader("🔍 Feature Importance")

    st.write(
        "Permutation importance measures how much model performance "
        "changes when one feature is shuffled."
    )

    importance = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="f1",
        n_repeats=5,
        random_state=42,
        n_jobs=-1
    )

    importance_df = pd.DataFrame({
        "Feature": features,
        "Importance": importance.importances_mean
    }).sort_values(
        by="Importance",
        ascending=False
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.barplot(
        data=importance_df,
        x="Importance",
        y="Feature",
        hue="Feature",
        legend=False,
        palette="viridis",
        ax=ax
    )

    ax.set_title("Feature Importance (Permutation Method)")
    ax.set_xlabel("Mean Decrease in F1-Score")
    ax.set_ylabel("Sensor Features")

    st.pyplot(fig)
    plt.close(fig)

    st.dataframe(
        importance_df,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # MODEL INTERPRETATION
    st.subheader("💡 Model Evaluation Insights")

    st.info(
        f"The model correctly classified {accuracy * 100:.2f}% "
        "of the test records."
    )

    st.info(
        f"Out of actual failure records, the model detected "
        f"{recall * 100:.2f}%."
    )

    st.info(
        f"Among records predicted as failures, "
        f"{precision * 100:.2f}% were actual failures."
    )

    st.warning(
        "Accuracy alone is not sufficient for predictive maintenance. "
        "Recall is particularly important because missed failures "
        "may lead to unexpected machine downtime."
    )

# ---------------- MACHINE PREDICTION ----------------


# ---------------- MACHINE PREDICTION ----------------

elif page == "Machine Prediction":

    st.title("🔮 Machine Failure Prediction")
    st.write(
        "Enter machine sensor readings or select an existing dataset "
        "record to estimate the probability of machine failure."
    )

    features = [
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ]

    # INPUT MODE
    input_mode = st.radio(
        "Select Input Method",
        ["Manual Sensor Input", "Select Dataset Sample"],
        horizontal=True
    )

    input_data = None
    actual_result = None
    record_number = None

    # ---------------- MANUAL INPUT ----------------

    if input_mode == "Manual Sensor Input":

        st.subheader("Enter Machine Sensor Readings")

        with st.form("manual_prediction_form"):

            c1, c2 = st.columns(2)

            with c1:

                machine_type = st.selectbox(
                    "Machine Type",
                    ["L", "M", "H"]
                )

                air_temp = st.number_input(
                    "Air Temperature (K)",
                    min_value=290.0,
                    max_value=310.0,
                    value=300.0
                )

                process_temp = st.number_input(
                    "Process Temperature (K)",
                    min_value=300.0,
                    max_value=320.0,
                    value=310.0
                )

            with c2:

                speed = st.number_input(
                    "Rotational Speed (rpm)",
                    min_value=500,
                    max_value=4000,
                    value=1500
                )

                torque = st.number_input(
                    "Torque (Nm)",
                    min_value=0.0,
                    max_value=100.0,
                    value=40.0
                )

                tool_wear = st.number_input(
                    "Tool Wear (minutes)",
                    min_value=0,
                    max_value=300,
                    value=100
                )

            predict_clicked = st.form_submit_button(
                "🔍 Predict Machine Failure",
                use_container_width=True
            )

        if predict_clicked:

            input_data = pd.DataFrame([{
                "Type": machine_type,
                "Air temperature [K]": air_temp,
                "Process temperature [K]": process_temp,
                "Rotational speed [rpm]": speed,
                "Torque [Nm]": torque,
                "Tool wear [min]": tool_wear
            }])

    # ---------------- DATASET SAMPLE ----------------

    else:

        st.subheader("Select an Existing Dataset Record")

        record_type = st.radio(
            "Filter Records",
            ["All Records", "Failure Records", "Non-Failure Records"],
            horizontal=True
        )

        if record_type == "Failure Records":
            available_records = df[df["Machine failure"] == 1]

        elif record_type == "Non-Failure Records":
            available_records = df[df["Machine failure"] == 0]

        else:
            available_records = df

        st.write(f"Available records: {len(available_records):,}")

        if not available_records.empty:

            sample_index = st.selectbox(
                "Select Dataset Record",
                options=available_records.index,
                format_func=lambda x: f"Record {x + 1}"
            )

            sample = available_records.loc[sample_index]

            input_data = pd.DataFrame([
                sample[features].to_dict()
            ])

            actual_result = int(sample["Machine failure"])
            record_number = int(sample_index) + 1

            st.markdown("**Selected Machine Sensor Readings**")

            st.dataframe(
                input_data,
                use_container_width=True,
                hide_index=True
            )

            if actual_result == 1:
                st.warning("Historical dataset label: Machine Failure")
            else:
                st.success("Historical dataset label: Normal Machine")

            predict_clicked = st.button(
                "🔍 Predict Selected Record",
                use_container_width=True
            )

        else:

            st.warning("No records available for this category.")
            predict_clicked = False

    # ---------------- PREDICTION RESULT ----------------

    if predict_clicked and input_data is not None:

        prediction = int(model.predict(input_data)[0])

        probability = float(
            model.predict_proba(input_data)[0][1]
        )

        risk_percentage = probability * 100

        # Dashboard-defined probability bands
        if risk_percentage < 30:
            risk_level = "Low"
        elif risk_percentage < 70:
            risk_level = "Medium"
        else:
            risk_level = "High"

        st.divider()

        st.subheader("📊 Prediction Results")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Failure Probability",
            f"{risk_percentage:.2f}%"
        )

        c2.metric(
            "Predicted Condition",
            "Failure" if prediction == 1 else "Normal"
        )

        c3.metric(
            "Risk Category",
            risk_level
        )

        st.progress(probability)

        if prediction == 1:
            st.error("⚠️ Machine Failure Predicted!")
        else:
            st.success("✅ Machine Failure Not Predicted.")

        st.caption(
            "Risk category is based on dashboard-defined probability "
            "bands. It is not a calibrated industrial safety threshold."
        )

        # SENSOR SUMMARY
        st.subheader("⚙️ Sensor Input Summary")

        st.dataframe(
            input_data,
            use_container_width=True,
            hide_index=True
        )

        # HISTORICAL COMPARISON
        if actual_result is not None:

            st.subheader("📋 Historical Result Comparison")

            actual_label = (
                "Failure" if actual_result == 1 else "Normal"
            )

            predicted_label = (
                "Failure" if prediction == 1 else "Normal"
            )

            st.write(f"Dataset record: {record_number}")
            st.write(f"Actual historical condition: **{actual_label}**")
            st.write(f"Model predicted condition: **{predicted_label}**")

            if prediction == actual_result:
                st.success("Model prediction matches the historical label.")
            else:
                st.warning("Model prediction differs from the historical label.")

        # DOWNLOAD REPORT
        st.subheader("📥 Download Prediction Report")

        report = input_data.copy()

        report["Predicted Failure"] = prediction
        report["Failure Probability (%)"] = round(risk_percentage, 2)
        report["Risk Category"] = risk_level

        if actual_result is not None:
            report["Actual Machine Failure"] = actual_result
            report["Dataset Record"] = record_number

        csv_data = report.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Prediction Report (CSV)",
            data=csv_data,
            file_name="machine_failure_prediction_report.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.caption(
            "This prediction is an ML-based estimate using the AI4I 2020 "
            "dataset. It should not replace industrial inspection."
        )

# ---------------- FOOTER ----------------

st.divider()

st.markdown(
    """
    <div style="text-align:center; padding:15px; color:#64748b;">
        <h4>🏭 MachineGuard – Predictive Maintenance</h4>
        <p>AI-powered machine failure prediction using Machine Learning</p>
        <p>Built with Python | Pandas | Scikit-learn | Streamlit</p>
        <small>Mini Project | 2026</small>
    </div>
    """,
    unsafe_allow_html=True
)