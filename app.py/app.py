
import os
import joblib
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# ==============================
# PAGE CONFIGURATION
# ==============================

st.set_page_config(
    page_title="SPD | Student Performance Dashboard & AI Predictor",
    page_icon="🎓",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "student_performance_model.pkl"
)

# ==============================
# SPD PROFESSIONAL UI THEME
# ==============================

st.markdown("""
<style>

/* Main background */
.stApp {
    background: #F5F7FC;
    color: #17233C;
}

/* Main content */
.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0B1730 0%, #142B50 100%);
}

[data-testid="stSidebar"] > div:first-child {
    background: transparent;
}

/* Sidebar text */
[data-testid="stSidebar"] * {
    color: #EAF1FF;
}

/* Sidebar brand */
.spd-brand {
    padding: 18px 12px 24px 12px;
    margin-bottom: 20px;
    border-bottom: 1px solid rgba(255,255,255,0.13);
}

.spd-brand h2 {
    color: #FFFFFF !important;
    font-size: 27px;
    margin: 0;
    font-weight: 800;
}

.spd-brand p {
    color: #A9BEDF !important;
    font-size: 12px;
    margin-top: 5px;
}

/* Navigation */
[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 8px;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    background: rgba(255,255,255,0.045);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 10px;
    padding: 11px 13px;
    transition: all 0.2s ease;
}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: rgba(59,130,246,0.22);
    border-color: #3B82F6;
}

/* Headings */
h1, h2, h3 {
    color: #172B4D !important;
    font-weight: 750 !important;
}

/* Paragraphs */
p {
    color: #64748B;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E5EAF3;
    border-radius: 16px;
    padding: 20px;
    box-shadow: 0 5px 18px rgba(25, 50, 90, 0.055);
}

/* Metric values */
[data-testid="stMetricValue"] {
    color: #2563EB;
    font-weight: 800;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(100deg, #2563EB, #3B82F6);
    color: white !important;
    border: none;
    border-radius: 10px;
    padding: 10px 22px;
    font-weight: 650;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background: #1D4ED8;
    transform: translateY(-2px);
}

/* Input fields */
.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"] {
    border-radius: 10px;
}

/* Alerts */
[data-testid="stAlert"] {
    border-radius: 12px;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    border: 1px solid #E2E8F0;
    border-radius: 12px;
}

/* Dividers */
hr {
    border-color: #E2E8F0;
}

/* Remove excessive top decoration */
header[data-testid="stHeader"] {
    background: transparent;
}
/* Shared SPD hero banner */
/* SPD Analytics Hero */
div.spd-hero {
    background: linear-gradient(115deg, #0B1730 0%, #142F5C 55%, #2563EB 100%) !important;
    padding: 42px 40px !important;
    border-radius: 22px !important;
    margin-bottom: 30px !important;
    box-shadow: 0 12px 35px rgba(37, 99, 235, 0.16) !important;
}

div.spd-hero-eyebrow {
    color: #BFDBFE !important;
    -webkit-text-fill-color: #BFDBFE !important;
    font-size: 12px !important;
    font-weight: 700 !important;
    letter-spacing: 2.5px !important;
    margin-bottom: 14px !important;
}

div.spd-hero-title {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    font-size: 38px !important;
    font-weight: 800 !important;
    line-height: 1.2 !important;
    margin: 0 0 14px 0 !important;
}

div.spd-hero p.spd-hero-description {
    color: #E2ECFF !important;
    -webkit-text-fill-color: #E2ECFF !important;
    font-size: 15px !important;
    line-height: 1.8 !important;
    margin: 0 !important;
}

</style>
""", unsafe_allow_html=True)

# ==============================
# LOAD MACHINE LEARNING MODEL
# ==============================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# ==============================
# SIDEBAR BRANDING & NAVIGATION
# ==============================

st.sidebar.markdown("""
<div class="spd-brand">
    <h2>🎓 SPD</h2>
    <p>STUDENT PERFORMANCE INTELLIGENCE</p>
</div>
""", unsafe_allow_html=True)

st.sidebar.caption("MAIN MENU")

page = st.sidebar.radio(
    "Choose a section",
    [
        "Dashboard",
        "Performance Analytics",
        "AI Grade Predictor",
        "Model Comparison",
        "Feature Insights",
        "About Project"
    ],
    label_visibility="collapsed"
)

if page == "Dashboard":

    # ==============================
    # DASHBOARD STYLING
    # ==============================

    st.markdown("""
    <style>
    .dashboard-hero {
        background: linear-gradient(115deg, #0B1730 0%, #142F5C 55%, #2563EB 100%);
        padding: 42px 40px;
        border-radius: 22px;
        margin-bottom: 30px;
        box-shadow: 0 12px 35px rgba(37, 99, 235, 0.16);
        position: relative;
        overflow: hidden;
    }

    .dashboard-eyebrow {
        color: #BFDBFE !important;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 2.5px;
        margin-bottom: 14px;
    }

    .dashboard-title {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        font-size: 38px !important;
        font-weight: 800 !important;
        line-height: 1.2 !important;
        margin: 0 0 14px 0 !important;
    }

    .dashboard-description {
        color: #E2ECFF !important;
        font-size: 15px;
        line-height: 1.8;
        max-width: 650px;
        margin-bottom: 0;
    }

    .section-heading {
        color: #172B4D;
        font-size: 21px;
        font-weight: 750;
        margin: 28px 0 5px 0;
    }

    .section-subtitle {
        color: #8492A8;
        font-size: 13px;
        margin-bottom: 18px;
    }

    .premium-kpi {
        background: #FFFFFF;
        border: 1px solid #E7ECF4;
        border-radius: 17px;
        padding: 23px;
        min-height: 155px;
        box-shadow: 0 5px 20px rgba(15, 35, 70, 0.045);
    }

    .kpi-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 19px;
    }

    .kpi-icon {
        background: #EAF1FF;
        color: #2563EB;
        border-radius: 11px;
        padding: 10px;
        font-size: 20px;
    }

    .kpi-tag {
        color: #16A36A;
        background: #E9F9F1;
        border-radius: 20px;
        padding: 5px 9px;
        font-size: 10px;
        font-weight: 700;
    }

    .kpi-label {
        color: #8290A5;
        font-size: 13px;
        font-weight: 600;
        margin-bottom: 7px;
    }

    .kpi-number {
        color: #172B4D;
        font-size: 31px;
        font-weight: 800;
        line-height: 1.2;
    }

    .kpi-description {
        color: #9AA6B7;
        font-size: 11px;
        margin-top: 7px;
    }

    .chart-panel {
        background: #FFFFFF;
        border: 1px solid #E7ECF4;
        border-radius: 18px;
        padding: 22px;
        box-shadow: 0 5px 20px rgba(15, 35, 70, 0.04);
    }

    .chart-panel-title {
        color: #172B4D;
        font-size: 17px;
        font-weight: 750;
        margin-bottom: 5px;
    }

    .chart-panel-subtitle {
        color: #94A3B8;
        font-size: 12px;
        margin-bottom: 15px;
    }

    .workflow-card {
        background: #FFFFFF;
        border: 1px solid #E7ECF4;
        border-radius: 15px;
        padding: 20px;
        min-height: 145px;
    }

    .workflow-number {
        color: #2563EB;
        font-size: 12px;
        font-weight: 800;
        letter-spacing: 1px;
        margin-bottom: 12px;
    }

    .workflow-title {
        color: #172B4D;
        font-size: 15px;
        font-weight: 750;
        margin-bottom: 8px;
    }

    .workflow-description {
        color: #8492A8;
        font-size: 12px;
        line-height: 1.7;
    }

    </style>
    """, unsafe_allow_html=True)

    # ==============================
    # HERO SECTION
    # ==============================

    st.markdown("""
    <div class="dashboard-hero">
        <div class="dashboard-eyebrow">
            STUDENT PERFORMANCE INTELLIGENCE PLATFORM
        </div>
        <div class="dashboard-title">
            Understand. Analyse. Predict.
        </div>
        <p class="dashboard-description">
            Discover academic patterns, explore student performance
            and leverage machine learning to predict final grades
            through data-driven insights.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ==============================
    # KPI OVERVIEW
    # ==============================

    st.markdown("""
    <div class="section-heading">Platform Overview</div>
    <div class="section-subtitle">
        A snapshot of the data and intelligence behind SPD.
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:
        st.markdown("""
        <div class="premium-kpi">
            <div class="kpi-top">
                <div class="kpi-icon">👩‍🎓</div>
                <div class="kpi-tag">DATASET</div>
            </div>
            <div class="kpi-label">Total Students</div>
            <div class="kpi-number">395</div>
            <div class="kpi-description">
                Student records available for analysis
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="premium-kpi">
            <div class="kpi-top">
                <div class="kpi-icon">📊</div>
                <div class="kpi-tag">FEATURES</div>
            </div>
            <div class="kpi-label">Input Features</div>
            <div class="kpi-number">30</div>
            <div class="kpi-description">
                Academic and personal factors used by the model
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="premium-kpi">
            <div class="kpi-top">
                <div class="kpi-icon">🎯</div>
                <div class="kpi-tag">ML TARGET</div>
            </div>
            <div class="kpi-label">Prediction Target</div>
            <div class="kpi-number">G3 / 20</div>
            <div class="kpi-description">
                Final mathematics grade prediction
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ==============================
    # GRADE DISTRIBUTION
    # ==============================

    st.markdown("""
    <div class="section-heading">Academic Performance</div>
    <div class="section-subtitle">
        Explore how final grades are distributed across the dataset.
    </div>
    """, unsafe_allow_html=True)

    image_path = os.path.join(
        BASE_DIR, "outputs", "grade_distribution.png"
    )

    if os.path.exists(image_path):

        st.markdown("""
        <div class="chart-panel">
            <div class="chart-panel-title">
                Final Grade Distribution
            </div>
            <div class="chart-panel-subtitle">
                Distribution of student mathematics grades (G3)
            </div>
        """, unsafe_allow_html=True)

        st.image(image_path, use_container_width=True)

        st.markdown("</div>", unsafe_allow_html=True)

    else:
        st.warning("Grade distribution chart not found.")

    # ==============================
    # HOW SPD WORKS
    # ==============================

    st.markdown("""
    <div class="section-heading">How SPD Works</div>
    <div class="section-subtitle">
        From raw student data to intelligent performance insights.
    </div>
    """, unsafe_allow_html=True)

    flow1, flow2, flow3 = st.columns(3, gap="medium")

    with flow1:
        st.markdown("""
        <div class="workflow-card">
            <div class="workflow-number">01 / ANALYSE</div>
            <div class="workflow-title">Explore Student Data</div>
            <div class="workflow-description">
                Examine academic records, identify patterns
                and understand performance trends.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with flow2:
        st.markdown("""
        <div class="workflow-card">
            <div class="workflow-number">02 / LEARN</div>
            <div class="workflow-title">Machine Learning</div>
            <div class="workflow-description">
                Use a trained Random Forest model to
                learn relationships between student features
                and final grades.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with flow3:
        st.markdown("""
        <div class="workflow-card">
            <div class="workflow-number">03 / PREDICT</div>
            <div class="workflow-title">Generate Insights</div>
            <div class="workflow-description">
                Estimate final student grades using
                individual input information.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div style="
        text-align:center;
        color:#94A3B8;
        font-size:11px;
        padding:25px 0 5px 0;
    ">
        SPD · STUDENT PERFORMANCE INTELLIGENCE
        <br>
        Dataset: UCI Student Performance — Mathematics
    </div>
    """, unsafe_allow_html=True)

elif page == "Performance Analytics":

    st.markdown("""
<div class="spd-hero">
<div class="spd-hero-eyebrow">
DATA EXPLORATION & INSIGHTS
</div>
<div class="spd-hero-title">
Performance Analytics
</div>
<p class="spd-hero-description">
Discover academic patterns, explore grade distributions
and understand the factors influencing student performance.
</p>
</div>
""", unsafe_allow_html=True)

    # CHART FILE PATHS
    chart1 = os.path.join(BASE_DIR, "outputs", "grade_distribution.png")
    chart2 = os.path.join(BASE_DIR, "outputs", "studytime_vs_grades.png")
    chart3 = os.path.join(BASE_DIR, "outputs", "absences_vs_grades.png")
    chart4 = os.path.join(BASE_DIR, "outputs", "gender_vs_grades.png")
    chart5 = os.path.join(BASE_DIR, "outputs", "correlation_heatmap.png")
    
    # ==============================
    # CHART FILE PATHS
    # ==============================

    chart1 = os.path.join(BASE_DIR, "outputs", "grade_distribution.png")
    chart2 = os.path.join(BASE_DIR, "outputs", "studytime_vs_grades.png")
    chart3 = os.path.join(BASE_DIR, "outputs", "absences_vs_grades.png")
    chart4 = os.path.join(BASE_DIR, "outputs", "gender_vs_grades.png")
    chart5 = os.path.join(BASE_DIR, "outputs", "correlation_heatmap.png")

    # ==============================
    # ANALYTICS INTRODUCTION
    # ==============================

    st.markdown("## Academic Performance Overview")
    st.caption("Explore five visual analyses of the UCI Mathematics student dataset.")

    st.write("")

    # ==============================
    # CHART 1 AND CHART 2
    # ==============================

    col1, col2 = st.columns(2, gap="large")

    with col1:
        with st.container(border=True):
            st.markdown("### Grade Distribution")
            st.caption("Distribution of final student mathematics grades.")

            if os.path.exists(chart1):
                st.image(chart1, use_container_width=True)
            else:
                st.warning("Grade distribution chart not found.")

    with col2:
        with st.container(border=True):
            st.markdown("### Study Time vs Grades")
            st.caption("Relationship between study time and academic performance.")

            if os.path.exists(chart2):
                st.image(chart2, use_container_width=True)
            else:
                st.warning("Study time chart not found.")

    st.write("")

    # ==============================
    # CHART 3 AND CHART 4
    # ==============================

    col3, col4 = st.columns(2, gap="large")

    with col3:
        with st.container(border=True):
            st.markdown("### Absences vs Grades")
            st.caption("Explore attendance patterns and student grades.")

            if os.path.exists(chart3):
                st.image(chart3, use_container_width=True)
            else:
                st.warning("Absences chart not found.")

    with col4:
        with st.container(border=True):
            st.markdown("### Gender vs Grades")
            st.caption("Compare grade distributions across gender groups.")

            if os.path.exists(chart4):
                st.image(chart4, use_container_width=True)
            else:
                st.warning("Gender chart not found.")

    # ==============================
    # CORRELATION ANALYSIS
    # ==============================

    st.write("")
    st.markdown("## Correlation Analysis")
    st.caption("Understand relationships between numerical student variables.")

    with st.container(border=True):
        st.markdown("### Student Feature Correlation Heatmap")

        if os.path.exists(chart5):
            st.image(chart5, use_container_width=True)
        else:
            st.warning("Correlation heatmap not found.")

    # ==============================
    # FOOTER
    # ==============================

    st.markdown("""
<div style="text-align:center;padding:25px 0 5px 0;color:#94A3B8;font-size:11px;letter-spacing:1px;">
SPD · STUDENT PERFORMANCE INTELLIGENCE
</div>
""", unsafe_allow_html=True)

elif page == "AI Grade Predictor":

    # ==============================
    # PREMIUM AI PREDICTOR HEADER
    # ==============================

    st.markdown("""
<div class="spd-hero">
<div class="spd-hero-eyebrow">
MACHINE LEARNING & INTELLIGENCE
</div>
<div class="spd-hero-title">
AI Grade Predictor
</div>
<p class="spd-hero-description">
Predict student academic performance using our trained
machine learning model and individual student information.
</p>
</div>
""", unsafe_allow_html=True)

    st.info(
        "Enter student information to estimate a final grade. "
        "This is an experimental estimate, not an actual grade."
    )

    # ==============================
    # LOAD REFERENCE DATA
    # ==============================

    @st.cache_data
    def load_reference_data():
        return pd.read_csv(
            os.path.join(BASE_DIR, "data", "student-mat.csv"),
            sep=";"
        )

    reference_df = load_reference_data()

    input_data = {}

    # ==============================
    # STUDENT INPUT SECTION
    # ==============================

    st.markdown("## Student Information")
    st.caption(
        "Complete the student profile below. "
        "All available model input features are included."
    )

    st.markdown("### Enter Student Details")

    input_columns = st.columns(3, gap="large")

    student_features = reference_df.drop(
        columns=["G1", "G2", "G3"]
    ).columns

    for index, column in enumerate(student_features):

        with input_columns[index % 3]:

            with st.container(border=True):

                if pd.api.types.is_numeric_dtype(reference_df[column]):

                    numeric_values = pd.to_numeric(
                        reference_df[column], errors="coerce"
                    ).dropna()

                    if numeric_values.empty:
                        input_data[column] = 0

                    else:
                        minimum = int(numeric_values.min())
                        maximum = int(numeric_values.max())
                        median_value = int(numeric_values.median())

                        if minimum == maximum:
                            input_data[column] = minimum

                        else:
                            input_data[column] = st.number_input(
                                column,
                                min_value=minimum,
                                max_value=maximum,
                                value=max(
                                    minimum,
                                    min(maximum, median_value)
                                )
                            )

                else:
                    options = sorted(
                        reference_df[column].dropna().unique().tolist()
                    )

                    input_data[column] = st.selectbox(
                        column,
                        options
                    )

    # ==============================
    # PREDICTION SECTION
    # ==============================

    st.markdown("---")

    st.markdown("## Generate AI Prediction")

    st.caption(
        "Once all student details are entered, "
        "click below to estimate the final mathematics grade."
    )

    if st.button(
        "Generate Final Grade Prediction",
        use_container_width=True
    ):

        input_df = pd.DataFrame([input_data])

        input_df = input_df.reindex(
            columns=model.feature_names_in_
        )

        categorical_columns = reference_df.select_dtypes(
            include=["object"]
        ).columns.tolist()

        for column in categorical_columns:
            input_df[column] = (
                input_df[column].astype(str).astype(object)
            )

        for column in input_df.columns:
            if column not in categorical_columns:
                input_df[column] = pd.to_numeric(
                    input_df[column]
                ).astype("int64")

        prediction = model.predict(input_df)[0]

        prediction = max(0, min(20, prediction))

        # ==============================
        # PREMIUM PREDICTION RESULT
        # ==============================

        st.markdown("---")

        st.markdown("## Prediction Result")

        with st.container(border=True):

            st.markdown(
                "### Estimated Final Mathematics Grade"
            )

            st.metric(
                label="AI Predicted Grade",
                value=f"{prediction:.2f} / 20"
            )

            st.progress(
                float(prediction) / 20
            )

            st.caption(
                "Prediction generated successfully using the trained "
                "machine learning model."
            )

        st.info(
            "Predictions are experimental estimates and may be inaccurate. "
            "They should not be treated as actual academic results."
        )

elif page == "Model Comparison":

    # ==============================
    # PREMIUM MODEL COMPARISON HEADER
    # ==============================

    st.markdown("""
<div class="spd-hero">
<div class="spd-hero-eyebrow">
MACHINE LEARNING EVALUATION
</div>
<div class="spd-hero-title">
Model Performance Dashboard
</div>
<p class="spd-hero-description">
Evaluate, compare and understand the performance of
different machine learning algorithms.
</p>
</div>
""", unsafe_allow_html=True)

    # ==============================
    # LOAD MODEL RESULTS
    # ==============================

    results_path = os.path.join(
        BASE_DIR,
        "outputs",
        "model_comparison.csv"
    )

    results = pd.read_csv(results_path)

    # Identify best model using lowest MAE
    best_row = results.loc[results["MAE"].idxmin()]

    # ==============================
    # PERFORMANCE OVERVIEW
    # ==============================

    st.markdown("## Performance Overview")

    st.caption(
        "A quick overview of the evaluated machine learning models."
    )

    c1, c2, c3 = st.columns(3, gap="large")

    with c1:
        st.metric(
            "Models Evaluated",
            len(results)
        )

    with c2:
        st.metric(
            "Best Performing Model",
            best_row["Model"]
        )

    with c3:
        st.metric(
            "Lowest MAE",
            f'{best_row["MAE"]:.4f}'
        )

    st.write("")

    # ==============================
    # BEST MODEL HIGHLIGHT
    # ==============================

    st.markdown("## 🏆 Best Performing Model")

    with st.container(border=True):

        st.markdown(f"### {best_row['Model']}")

        st.caption(
            "The model with the lowest Mean Absolute Error."
        )

        b1, b2 = st.columns(2)

        with b1:
            st.metric(
                "Mean Absolute Error",
                f'{best_row["MAE"]:.4f}'
            )

        with b2:
            st.metric(
                "Root Mean Squared Error",
                f'{best_row["RMSE"]:.4f}'
            )

        st.success(
            f'{best_row["Model"]} achieved the lowest MAE '
            f'of {best_row["MAE"]:.4f} and RMSE of '
            f'{best_row["RMSE"]:.4f}.'
        )

    st.write("")

    # ==============================
    # DETAILED MODEL COMPARISON
    # ==============================

    st.markdown("## Detailed Model Comparison")

    st.caption(
        "Compare the evaluation metrics of all tested algorithms."
    )

    display_results = results.copy()

    st.dataframe(
        display_results.style
        .format({
            "MAE": "{:.4f}",
            "RMSE": "{:.4f}",
            "R2 Score": "{:.4f}"
        })
        .set_properties(
            **{
                "color": "#172B4D",
                "background-color": "#FFFFFF"
            }
        ),
        use_container_width=True,
        hide_index=True
    )

    st.write("")

    # ==============================
    # MAE COMPARISON
    # ==============================

    st.markdown("## Mean Absolute Error")

    st.caption(
        "Lower MAE means predictions are closer to actual student grades."
    )

    with st.container(border=True):

        chart_data = results.set_index("Model")[["MAE"]]

        st.bar_chart(
            chart_data,
            color="#2563EB"
        )

    # ==============================
    # RMSE COMPARISON
    # ==============================

    st.markdown("## Root Mean Squared Error")

    st.caption(
        "Lower RMSE indicates smaller prediction errors, "
        "with larger errors penalized more heavily."
    )

    with st.container(border=True):

        st.bar_chart(
            results.set_index("Model")[["RMSE"]],
            color="#60A5FA"
        )

    # ==============================
    # R2 SCORE COMPARISON
    # ==============================

    st.markdown("## R² Score Comparison")

    st.caption(
        "Higher R² indicates that the model explains more "
        "variation in the target grades."
    )

    with st.container(border=True):

        st.bar_chart(
            results.set_index("Model")[["R2 Score"]],
            color="#2563EB"
        )

    # ==============================
    # FOOTER
    # ==============================

    st.markdown("""
<div style="text-align:center;padding:25px 0 5px 0;color:#94A3B8;font-size:11px;letter-spacing:1px;">
SPD · MACHINE LEARNING MODEL EVALUATION
</div>
""", unsafe_allow_html=True)

elif page == "Feature Insights":

    # ==============================
    # PREMIUM FEATURE INSIGHTS HEADER
    # ==============================

    st.markdown("""
<div class="spd-hero">
<div class="spd-hero-eyebrow">
MODEL INTERPRETABILITY
</div>
<div class="spd-hero-title">
Feature Insights
</div>
<p class="spd-hero-description">
Discover which student characteristics contribute most
to the predictions made by the machine learning model.
</p>
</div>
""", unsafe_allow_html=True)

    # ==============================
    # LOAD FEATURE IMPORTANCE DATA
    # ==============================

    feature_path = os.path.join(
        BASE_DIR,
        "outputs",
        "feature_importance.csv"
    )

    features = pd.read_csv(feature_path)

    features = features.sort_values(
        by="Importance",
        ascending=False
    ).reset_index(drop=True)

    # Clean technical feature names
    features["Feature"] = (
        features["Feature"]
        .str.replace("numerical__", "", regex=False)
        .str.replace("categorical__", "", regex=False)
        .str.replace("_", " ", regex=False)
        .str.title()
    )

    top_features = features.head(15).copy()

    # ==============================
    # FEATURE OVERVIEW
    # ==============================

    st.markdown("## Feature Importance Overview")

    st.caption(
        "Explore the features used by the trained prediction model."
    )

    c1, c2, c3 = st.columns(3, gap="large")

    with c1:
        st.metric(
            "Total Features",
            len(features)
        )

    with c2:
        st.metric(
            "Top Feature",
            features.iloc[0]["Feature"]
        )

    with c3:
        st.metric(
            "Top Importance",
            f'{features.iloc[0]["Importance"]:.4f}'
        )

    st.write("")

    # ==============================
    # TOP FEATURE HIGHLIGHT
    # ==============================

    st.markdown("## 🏆 Most Important Feature")

    with st.container(border=True):

        st.markdown(
            f"### {features.iloc[0]['Feature']}"
        )

        st.metric(
            "Feature Importance",
            f'{features.iloc[0]["Importance"]:.4f}'
        )

        st.success(
            f'{features.iloc[0]["Feature"]} has the highest '
            f'model importance score of '
            f'{features.iloc[0]["Importance"]:.4f}.'
        )

    st.write("")

    # ==============================
    # TOP 15 FEATURE CHART
    # ==============================

    st.markdown("## Top 15 Feature Importance")

    st.caption(
        "Higher values indicate greater contribution to the "
        "model's feature importance score."
    )

    with st.container(border=True):

        chart_data = top_features.set_index(
            "Feature"
        )[["Importance"]]

        st.bar_chart(
            chart_data,
            horizontal=True,
            color="#2563EB"
        )

    st.write("")

    # ==============================
    # DETAILED FEATURE RANKING
    # ==============================

    st.markdown("## Detailed Feature Ranking")

    st.caption(
        "Review the importance scores of the 15 highest-ranked features."
    )

    with st.container(border=True):

        st.dataframe(
            top_features.style
            .format({"Importance": "{:.4f}"})
            .set_properties(
                **{
                    "color": "#172B4D",
                    "background-color": "#FFFFFF"
                }
            ),
            use_container_width=True,
            hide_index=True
        )

    # ==============================
    # INTERPRETATION NOTE
    # ==============================

    st.info(
        "Feature importance describes the model's use of features. "
        "It does not establish cause and effect."
    )

    # ==============================
    # FOOTER
    # ==============================

    st.markdown("""
<div style="text-align:center;padding:25px 0 5px 0;color:#94A3B8;font-size:11px;letter-spacing:1px;">
SPD · MODEL INTERPRETABILITY
</div>
""", unsafe_allow_html=True)

elif page == "About Project":

    # ==============================
    # PREMIUM ABOUT HEADER
    # ==============================

    st.markdown("""
<div class="spd-hero">
<div class="spd-hero-eyebrow">
PROJECT OVERVIEW
</div>
<div class="spd-hero-title">
About SPD
</div>
<p class="spd-hero-description">
Student Performance Dashboard & AI Prediction
</p>
</div>
""", unsafe_allow_html=True)

    # ==============================
    # PROJECT INTRODUCTION
    # ==============================

    st.markdown("## 🎓 Project Introduction")

    with st.container(border=True):

        st.markdown("### Student Performance Dashboard & AI Prediction")

        st.write("""
SPD is a data analytics and machine learning project designed
to explore student academic performance and estimate final grades.

It combines interactive data visualization, statistical analysis,
feature importance, and machine learning predictions in one
Streamlit application.
""")

    st.write("")

    # ==============================
    # PROJECT OBJECTIVES
    # ==============================

    st.markdown("## 🎯 Project Objectives")

    col1, col2 = st.columns(2, gap="large")

    with col1:
        with st.container(border=True):
            st.markdown("### 📊 Data Analysis")
            st.write("Analyze student performance patterns.")
            st.divider()
            st.write("📈 Visualize academic data and relationships.")

    with col2:
        with st.container(border=True):
            st.markdown("### 🤖 Machine Learning")
            st.write("Compare machine learning models.")
            st.divider()
            st.write("🎯 Estimate final student grades.")

    st.write("")

    # ==============================
    # DATASET INFORMATION
    # ==============================

    st.markdown("## 📁 Dataset Information")

    c1, c2, c3 = st.columns(3, gap="large")

    with c1:
        st.metric("Total Students", "395")

    with c2:
        st.metric("Total Features", "30")

    with c3:
        st.metric("Prediction Target", "G3 / 20")

    with st.container(border=True):

        st.markdown("### UCI Student Performance Dataset")

        st.write("""
The project uses the UCI Student Performance – Mathematics dataset.

It contains student demographic, family, social,
and academic information for performance analysis.
""")

    st.write("")

    # ==============================
    # TECHNOLOGY STACK
    # ==============================

    st.markdown("## 🛠️ Technology Stack")

    tech_col1, tech_col2 = st.columns(2, gap="large")

    with tech_col1:
        with st.container(border=True):

            st.markdown("### 💻 Programming & Data Analysis")

            st.write("**Python**")
            st.caption("Core programming language")

            st.write("**Pandas & NumPy**")
            st.caption("Data manipulation and numerical analysis")

            st.write("**Matplotlib & Seaborn**")
            st.caption("Data visualization")

    with tech_col2:
        with st.container(border=True):

            st.markdown("### 🤖 Machine Learning & Deployment")

            st.write("**Scikit-learn**")
            st.caption("Machine learning and model evaluation")

            st.write("**Random Forest**")
            st.caption("Final grade prediction model")

            st.write("**Streamlit & GitHub**")
            st.caption("Application development and project hosting")

    st.write("")

    # ==============================
    # MACHINE LEARNING MODELS
    # ==============================

    st.markdown("## 🤖 Machine Learning Models")

    with st.container(border=True):

        st.write("Three regression models were evaluated:")

        model_col1, model_col2, model_col3 = st.columns(3)

        with model_col1:
            st.markdown("### 01")
            st.markdown("**Dummy Regressor**")
            st.caption("Baseline model")

        with model_col2:
            st.markdown("### 02")
            st.markdown("**Linear Regression**")
            st.caption("Linear prediction model")

        with model_col3:
            st.markdown("### 03")
            st.markdown("**Random Forest**")
            st.caption("Ensemble learning model")

        st.success(
            "Random Forest achieved the lowest MAE among the "
            "three evaluated models."
        )

    st.write("")

    # ==============================
    # PROJECT WORKFLOW
    # ==============================

    st.markdown("## 🔄 Project Workflow")

    with st.container(border=True):

        workflow = [
            "Dataset collection and exploration",
            "Data cleaning and preprocessing",
            "Exploratory data analysis",
            "Model training and evaluation",
            "Feature importance analysis",
            "Interactive grade prediction",
            "Streamlit deployment"
        ]

        for index, step in enumerate(workflow, start=1):

            st.markdown(f"**STEP {index:02d}**")

            st.write(step)

            if index != len(workflow):
                st.divider()

    st.write("")

    # ==============================
    # PROJECT DEVELOPER
    # ==============================

    st.markdown("## 👩‍💻 Project Developer")

    with st.container(border=True):

        st.markdown("### Meenal Singh")

        st.write("BS in Data Science and Applications")
        st.write("Indian Institute of Technology Madras")

        st.divider()

        st.caption(
            "PROJECT: STUDENT PERFORMANCE DASHBOARD & AI PREDICTION"
        )

    # ==============================
    # FOOTER
    # ==============================

    st.markdown("""
<div style="text-align:center;padding:30px 0 10px 0;color:#94A3B8;font-size:11px;letter-spacing:1px;">
SPD · STUDENT PERFORMANCE INTELLIGENCE
</div>
""", unsafe_allow_html=True)

    st.info(
        "SPD is an educational project. Predictions are estimates "
        "and should not be treated as actual academic results."
    )

