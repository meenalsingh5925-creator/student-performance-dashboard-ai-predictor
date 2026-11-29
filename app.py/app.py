
import os
import joblib
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# ==============================
# PAGE CONFIGURATION
# ==============================

st.set_page_config(
    page_title="SPD | Student Performance AI",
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

    st.markdown("""
    <div style="
        background: linear-gradient(120deg, #101B33, #2563EB);
        padding: 30px;
        border-radius: 16px;
        margin-bottom: 25px;
    ">
        <p style="color:#BFDBFE !important; font-size:13px; letter-spacing:2px;">
            STUDENT PERFORMANCE INTELLIGENCE
        </p>
        <h1 style="
            color:white !important;
            -webkit-text-fill-color:white !important;
            font-size:34px !important;
            font-weight:800 !important;
            line-height:1.4 !important;
            margin:10px 0 !important;
        ">
            Understand. Analyse. Predict.
        </h1>
        <p style="color:#FFFFFF !important; font-size:16px;">
            Explore academic patterns and use machine learning
            to estimate student performance.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### Dashboard Overview")

    st.markdown("""
        <style>
        .kpi-card {
            background: #FFFFFF;
            padding: 22px;
            border-radius: 15px;
            border: 1px solid #E2E8F0;
            border-top: 4px solid #2563EB;
            box-shadow: 0 5px 18px rgba(15,23,42,0.05);
            min-height: 125px;
        }
        .kpi-label {
            color: #64748B;
            font-size: 14px;
            margin-bottom: 12px;
        }
        .kpi-value {
            color: #172B4D;
            font-size: 29px;
            font-weight: 750;
        }
        .kpi-note {
            color: #94A3B8;
            font-size: 12px;
            margin-top: 5px;
        }
        </style>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
            <div class="kpi-card">
                <div class="kpi-label">👩‍🎓 Total Students</div>
                <div class="kpi-value">395</div>
                <div class="kpi-note">Students in the dataset</div>
            </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
            <div class="kpi-card">
                <div class="kpi-label">📊 Input Features</div>
                <div class="kpi-value">30</div>
                <div class="kpi-note">Factors used for prediction</div>
            </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
            <div class="kpi-card">
                <div class="kpi-label">🎯 Prediction Target</div>
                <div class="kpi-value">G3 / 20</div>
                <div class="kpi-note">Final student grade</div>
            </div>
        """, unsafe_allow_html=True)

    st.write("")

    st.markdown("### Explore Student Performance")

    image_path = os.path.join(
        BASE_DIR, "outputs", "grade_distribution.png"
    )

    if os.path.exists(image_path):
        st.image(image_path, use_container_width=True)
    else:
        st.warning("Grade distribution chart not found.")

    st.caption(
        "Dataset: UCI Student Performance — Mathematics (395 records)."
    )

elif page == "Performance Analytics":

        st.title("📊 Performance Analytics")
        st.caption(
            "Explore academic trends, grade patterns and student insights."
        )

        st.markdown("---")

        st.subheader("Academic Performance Analysis")

        chart1 = os.path.join(BASE_DIR, "outputs", "grade_distribution.png")
        chart2 = os.path.join(BASE_DIR, "outputs", "studytime_vs_grades.png")
        chart3 = os.path.join(BASE_DIR, "outputs", "absences_vs_grades.png")
        chart4 = os.path.join(BASE_DIR, "outputs", "gender_vs_grades.png")
        chart5 = os.path.join(BASE_DIR, "outputs", "correlation_heatmap.png")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Grade Distribution")
            if os.path.exists(chart1):
                st.image(chart1, use_container_width=True)
            else:
                st.warning("Grade distribution chart not found.")

        with col2:
            st.markdown("#### Study Time vs Grades")
            if os.path.exists(chart2):
                st.image(chart2, use_container_width=True)
            else:
                st.warning("Study time chart not found.")

        col3, col4 = st.columns(2)

        with col3:
            st.markdown("#### Absences vs Grades")
            if os.path.exists(chart3):
                st.image(chart3, use_container_width=True)
            else:
                st.warning("Absences chart not found.")

        with col4:
            st.markdown("#### Gender vs Grades")
            if os.path.exists(chart4):
                st.image(chart4, use_container_width=True)
            else:
                st.warning("Gender chart not found.")

        st.markdown("---")
        st.subheader("Correlation Analysis")

        if os.path.exists(chart5):
            st.image(chart5, use_container_width=True)
        else:
            st.warning("Correlation heatmap not found.")

elif page == "AI Grade Predictor":

        # Professional page heading
        st.markdown("""
            <div style="margin-bottom: 20px;">
                <p style="color: #2563EB; font-weight: 700; letter-spacing: 2px;">
                    MACHINE LEARNING
                </p>
                <h1 style="margin-bottom: 5px;">AI Grade Predictor</h1>
                <p style="color: #64748B; font-size: 16px;">
                    Estimate student academic performance using machine learning.
                </p>
            </div>
        """, unsafe_allow_html=True)

        st.info(
            "Enter student information to estimate a final grade. "
            "This is an experimental estimate, not an actual grade."
        )

        @st.cache_data
        def load_reference_data():
            return pd.read_csv(
                os.path.join(BASE_DIR, "data", "student-mat.csv"),
                sep=";"
            )

        reference_df = load_reference_data()

        input_data = {}

        st.markdown("### Student Information")
        st.caption("Enter the details below to generate an estimated final grade.")

        input_columns = st.columns(3)

        student_features = reference_df.drop(
            columns=["G1", "G2", "G3"]
        ).columns

        for index, column in enumerate(student_features):

            with input_columns[index % 3]:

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

        st.markdown("---")

        st.markdown("### Generate Prediction")

        if st.button("Predict Final Grade", use_container_width=True):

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

            st.success(
                f"Estimated Final Grade: {prediction:.2f} / 20"
            )

            st.caption(
                "Predictions are experimental estimates and may be inaccurate."
            )

elif page == "Model Comparison":

        # Page heading
        st.markdown("""
            <p style="color:#2563EB; font-weight:700; letter-spacing:2px;">
                MACHINE LEARNING EVALUATION
            </p>
            <h1>Model Performance Dashboard</h1>
            <p style="color:#64748B;">
                Evaluate and compare different machine learning algorithms.
            </p>
        """, unsafe_allow_html=True)

        # Load actual model results
        results_path = os.path.join(
            BASE_DIR,
            "outputs",
            "model_comparison.csv"
        )

        results = pd.read_csv(results_path)

        # Identify best model using lowest MAE
        best_row = results.loc[results["MAE"].idxmin()]

        st.markdown("---")
        st.markdown("### Performance Overview")

        # Metric cards
        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Models Evaluated",
            len(results)
        )

        c2.metric(
            "Best Performing Model",
            best_row["Model"]
        )

        c3.metric(
            "Lowest MAE",
            f'{best_row["MAE"]:.4f}'
        )

        st.markdown("---")

        # Best model highlight
        st.markdown("### 🏆 Best Model")

        st.success(
            f'{best_row["Model"]} achieved the lowest '
            f'MAE of {best_row["MAE"]:.4f} and RMSE of '
            f'{best_row["RMSE"]:.4f}.'
        )

        # Full comparison table
        st.markdown("### Detailed Model Comparison")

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

        st.markdown("---")

        # MAE comparison
        st.markdown("### Mean Absolute Error")

        st.caption(
            "Lower MAE means the model's predictions are closer "
            "to the actual student grades."
        )

        chart_data = results.set_index("Model")[["MAE"]]

        st.bar_chart(
            chart_data,
            color="#2563EB"
        )

        # RMSE comparison
        st.markdown("### Root Mean Squared Error")

        st.caption(
            "Lower RMSE indicates smaller prediction errors, "
            "with larger errors penalized more heavily."
        )

        st.bar_chart(
            results.set_index("Model")[["RMSE"]],
            color="#60A5FA"
        )

        # R2 comparison
        st.markdown("### R² Score Comparison")

        st.caption(
            "Higher R² indicates that the model explains more "
            "variation in the target grades."
        )

        st.bar_chart(
            results.set_index("Model")[["R2 Score"]],
            color="#2563EB"
        )

elif page == "Feature Insights":

        st.markdown("""
            <p style="color:#2563EB; font-weight:700; letter-spacing:2px;">
                MODEL INTERPRETABILITY
            </p>
            <h1>Feature Insights</h1>
            <p style="color:#64748B;">
                Explore the student features used by the prediction model.
            </p>
        """, unsafe_allow_html=True)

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

        st.markdown("---")
        st.markdown("### Feature Importance Overview")

        c1, c2, c3 = st.columns(3)

        c1.metric("Total Features", len(features))
        c2.metric("Top Feature", features.iloc[0]["Feature"])
        c3.metric(
            "Top Importance",
            f'{features.iloc[0]["Importance"]:.4f}'
        )

        st.markdown("---")

        st.markdown("### 🏆 Most Important Feature")

        st.success(
            f'{features.iloc[0]["Feature"]} has the highest '
            f'model importance ({features.iloc[0]["Importance"]:.4f}).'
        )

        st.markdown("### Top 15 Feature Importance")

        st.caption(
            "Higher values indicate greater contribution to the "
            "model's feature importance score."
        )

        # Horizontal bar chart
        chart_data = top_features.set_index("Feature")[["Importance"]]

        st.bar_chart(
            chart_data,
            horizontal=True,
            color="#2563EB"
        )

        st.markdown("---")
        st.markdown("### Detailed Feature Ranking")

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

        st.caption(
            "Note: Feature importance describes the model's use of "
            "features. It does not establish cause and effect."
        )
    
elif page == "About Project":

        st.markdown("""
            <p style="color:#2563EB; font-weight:700; letter-spacing:2px;">
                PROJECT OVERVIEW
            </p>
            <h1>About SPD</h1>
            <p style="color:#64748B; font-size:17px;">
                Student Performance Dashboard & AI Prediction
            </p>
        """, unsafe_allow_html=True)

        st.markdown("---")

        st.markdown("### 🎓 Project Introduction")

        st.write("""
        SPD is a data analytics and machine learning project designed
        to explore student academic performance and estimate final grades.

        It combines interactive data visualization, statistical analysis,
        feature importance, and machine learning predictions in one
        Streamlit application.
        """)

        st.markdown("### 🎯 Project Objectives")

        col1, col2 = st.columns(2)

        with col1:
            st.info("📊 Analyze student performance patterns")
            st.info("📈 Visualize academic data and relationships")

        with col2:
            st.info("🤖 Compare machine learning models")
            st.info("🎯 Estimate final student grades")

        st.markdown("---")

        st.markdown("### 📁 Dataset Information")

        c1, c2, c3 = st.columns(3)

        c1.metric("Total Students", "395")
        c2.metric("Total Features", "30")
        c3.metric("Prediction Target", "G3")

        st.write("""
        **Dataset:** UCI Student Performance – Mathematics dataset.

        The dataset contains student demographic, family, social,
        and academic information.
        """)

        st.markdown("---")

        st.markdown("### 🛠️ Technology Stack")

        tech_col1, tech_col2 = st.columns(2)

        with tech_col1:
            st.markdown("**Programming & Data Analysis**")
            st.write("- Python")
            st.write("- Pandas")
            st.write("- NumPy")
            st.write("- Matplotlib")
            st.write("- Seaborn")

        with tech_col2:
            st.markdown("**Machine Learning & Deployment**")
            st.write("- Scikit-learn")
            st.write("- Random Forest")
            st.write("- Streamlit")
            st.write("- GitHub")

        st.markdown("---")

        st.markdown("### 🤖 Machine Learning Models")

        st.write("""
        Three regression models were evaluated:
        - Dummy Regressor
        - Linear Regression
        - Random Forest Regressor
        """)

        st.success(
            "Random Forest achieved the lowest MAE among the "
            "three evaluated models."
        )

        st.markdown("---")

        st.markdown("### 🔄 Project Workflow")

        st.write("""
        1. Dataset collection and exploration
        2. Data cleaning and preprocessing
        3. Exploratory data analysis
        4. Model training and evaluation
        5. Feature importance analysis
        6. Interactive grade prediction
        7. Streamlit deployment
        """)

        st.markdown("---")

        st.markdown("### 👩‍💻 Project Developer")

        st.markdown("""
        **Meenal Singh**

        BS in Data Science and Applications  
        Indian Institute of Technology Madras

        **Project:** Student Performance Dashboard & AI Prediction
        """)

        st.markdown("---")

        st.caption(
            "SPD is an educational project. Predictions are estimates "
            "and should not be treated as actual academic results."
        )


