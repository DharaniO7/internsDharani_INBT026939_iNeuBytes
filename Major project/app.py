import streamlit as st
import joblib
import pandas as pd
import os
from scipy.sparse import hstack, csr_matrix


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="FilmHit Predictor",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# 2. CUSTOM CSS
# ============================================================

st.markdown("""
<style>
.stApp {
    background-color: #0e1117;
    color: #ffffff;
}
.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #ffffff;
    margin-bottom: 5px;
}
.subtitle {
    color: #aab4c3;
    font-size: 16px;
    margin-bottom: 25px;
}
.section-title {
    font-size: 23px;
    font-weight: 700;
    color: #ffffff;
    margin-top: 15px;
}
.result-card {
    background: #1b2433;
    padding: 25px;
    border-radius: 15px;
    border: 1px solid #344256;
    text-align: center;
}
.result-hit {
    color: #36d399;
    font-size: 38px;
    font-weight: 800;
}
.result-flop {
    color: #ff7373;
    font-size: 38px;
    font-weight: 800;
}
.small-note {
    color: #aab4c3;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. LOAD TRAINED MODEL
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "filmhit_logistic_regression_final.joblib"
)


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Trained model not found. Check the models folder."
        )
    return joblib.load(MODEL_PATH)


try:
    bundle = load_model()

    model = bundle["model"]
    numeric_imputer = bundle["numeric_imputer"]
    scaler = bundle["scaler"]
    language_imputer = bundle["language_imputer"]
    language_encoder = bundle["language_encoder"]
    genre_encoder = bundle["genre_encoder"]
    threshold = bundle["threshold"]

except Exception as error:
    st.error(f"Unable to load model: {error}")
    st.stop()


# ============================================================
# 4. SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:
    st.title("🎥 FilmHit")
    st.markdown("---")

    selected_page = st.radio(
        "Navigation",
        ["Film Predictor", "Model Insights", "About Project"]
    )

    st.markdown("---")
    st.subheader("About the Project")
    st.write(
        "FilmHit Predictor uses Machine Learning to estimate "
        "whether a film is likely to achieve the project's "
        "defined box-office performance target."
    )

    st.markdown("---")
    st.subheader("Model Information")
    st.write("**Algorithm:** Logistic Regression")
    st.write("**Training samples:** 351")
    st.write("**Test samples:** 36")
    st.write("**ROC-AUC:** 0.7090")
    st.write(f"**Threshold:** {threshold:.2f}")

    st.markdown("---")
    st.caption("Developed as an educational machine learning project.")


# ============================================================
# 5. PREDICTION FUNCTION
# ============================================================

def predict_film(runtime, film_year, language, selected_genres):

    # Numeric preprocessing
    numeric_data = pd.DataFrame(
        [[runtime, film_year]],
        columns=["runtime_minutes", "release_year"]
    )
    numeric_data = numeric_imputer.transform(numeric_data)
    numeric_data = scaler.transform(numeric_data)

    # Language preprocessing
    language_data = pd.DataFrame(
        [[language]],
        columns=["language_clean"]
    )
    language_data = language_imputer.transform(language_data)
    language_data = language_encoder.transform(language_data)

    # Genre preprocessing
    genre_data = genre_encoder.transform([selected_genres])

    # Combine all model features
    final_features = hstack([
        csr_matrix(numeric_data),
        language_data,
        genre_data
    ]).tocsr()

    probability = model.predict_proba(final_features)[0][1]
    prediction = int(probability >= threshold)

    return prediction, probability


# ============================================================
# 6. PAGE: FILM PREDICTOR
# ============================================================

if selected_page == "Film Predictor":

    st.markdown(
        '<div class="main-title">🎬 FilmHit Predictor</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'An AI-powered film performance prediction system'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    # Film inputs
    st.markdown(
        '<div class="section-title">Enter Film Details</div>',
        unsafe_allow_html=True
    )
    st.write("Provide the following information to generate a prediction.")

    col1, col2 = st.columns(2)

    with col1:
        runtime = st.number_input(
            "Film Runtime (minutes)",
            min_value=30,
            max_value=300,
            value=120,
            step=1
        )

        film_year = st.number_input(
            "Sampled/List Year",
            min_value=2010,
            max_value=2024,
            value=2024,
            step=1
        )

    with col2:
        language = st.selectbox(
            "Film Language",
            options=[
                "English",
                "Hindi",
                "Tamil",
                "French",
                "Spanish",
                "Other"
            ]
        )

        st.caption(
            "The year refers to the year represented by the dataset's "
            "annual film list, not necessarily the film's verified "
            "theatrical release year."
        )

    # Genre selection
    st.markdown(
        '<div class="section-title">Select Film Genres</div>',
        unsafe_allow_html=True
    )

    available_genres = sorted(list(genre_encoder.classes_))

    selected_genres = st.multiselect(
        "Choose one or more genres",
        options=available_genres,
        default=["Drama"] if "Drama" in available_genres else []
    )

    # Prediction button and results
    st.divider()

    predict_button = st.button(
        "🚀 Predict Film Performance",
        type="primary",
        use_container_width=True
    )

    if predict_button:
        if not selected_genres:
            st.warning("Please select at least one film genre.")

        else:
            prediction, probability = predict_film(
                runtime,
                film_year,
                language,
                selected_genres
            )

            st.divider()

            st.markdown(
                '<div class="section-title">Prediction Results</div>',
                unsafe_allow_html=True
            )

            result_col1, result_col2 = st.columns(2)

            if prediction == 1:
                with result_col1:
                    st.markdown(
                        """
                        <div class="result-card">
                            <div class="result-hit">HIT</div>
                            <p>Predicted Performance</p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
            else:
                with result_col1:
                    st.markdown(
                        """
                        <div class="result-card">
                            <div class="result-flop">FLOP</div>
                            <p>Predicted Performance</p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

            with result_col2:
                st.metric(
                    "Estimated Hit Probability",
                    f"{probability * 100:.2f}%"
                )

            st.write("### Probability Visualization")
            st.progress(float(probability))
            st.caption(
                "This probability is the model's estimated probability "
                "of the Hit class, not a guarantee of commercial success."
            )

            st.write("### Input Summary")

            summary = pd.DataFrame({
                "Feature": [
                    "Runtime",
                    "Sampled/List Year",
                    "Language",
                    "Genres"
                ],
                "Value": [
                    f"{runtime} minutes",
                    film_year,
                    language,
                    ", ".join(selected_genres)
                ]
            })

            st.dataframe(
                summary,
                use_container_width=True,
                hide_index=True
            )

            st.info(
                "Hit is defined in this project as a film whose reported "
                "box office is at least twice its reported production "
                "budget. This is a simplified performance proxy, not a "
                "complete measure of profitability."
            )


# ============================================================
# 7. PAGE: MODEL INSIGHTS
# ============================================================

elif selected_page == "Model Insights":

    st.title("Model Performance Dashboard")
    st.write("Evaluation results from the final test dataset.")

    col1, col2, col3 = st.columns(3)
    col1.metric("Accuracy", "61.11%")
    col2.metric("ROC-AUC", "0.7090")
    col3.metric("Precision", "100%")

    col4, col5, col6 = st.columns(3)
    col4.metric("Recall", "17.65%")
    col5.metric("F1 Score", "30.00%")
    col6.metric("Balanced Accuracy", "58.82%")

    st.subheader("Confusion Matrix")

    confusion_data = pd.DataFrame(
        [[19, 0], [14, 3]],
        index=["Actual Flop", "Actual Hit"],
        columns=["Predicted Flop", "Predicted Hit"]
    )

    st.dataframe(
        confusion_data,
        use_container_width=True
    )

    st.subheader("Training Dataset")
    st.write("Total eligible films: 387")
    st.write("Training films: 351")
    st.write("Test films: 36")

    st.subheader("Selected Model Features")
    st.markdown("""
    - Runtime
    - Sampled/List Year
    - Language
    - Genre

    **Budget is excluded** from the selected model.
    """)

    st.info(
        "The test dataset is small and was previously inspected during "
        "exploratory experiments. Metrics should be interpreted cautiously. "
        "The model correctly identified 3 of 17 actual Hits and missed 14."
    )


# ============================================================
# 8. PAGE: ABOUT PROJECT
# ============================================================

elif selected_page == "About Project":

    st.title("About FilmHit Predictor")

    st.write(
        "FilmHit Predictor is a machine learning project designed to "
        "classify films into Hit and Flop categories using pre-release "
        "film characteristics."
    )

    st.subheader("Project Objective")
    st.write(
        "To explore whether runtime, language, sampled/list year and "
        "genre information can help estimate a film's box-office "
        "performance category."
    )

    st.subheader("Technology Stack")
    st.markdown("""
    - Python
    - Pandas
    - Scikit-learn
    - BeautifulSoup
    - Streamlit
    - Matplotlib
    """)

    st.subheader("Target Definition")
    st.markdown("""
    - **Hit:** Box office / Production budget >= 2
    - **Flop:** Box office / Production budget < 2
    """)

    st.warning(
        "This is a simplified box-office performance proxy. It does not "
        "account for marketing expenses, distribution costs, cinema "
        "revenue sharing or other financial factors."
    )


# ============================================================
# 9. FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#8995a7;">
        FilmHit Predictor | Machine Learning Project
        <br>
        Educational Use Only
    </div>
    """,
    unsafe_allow_html=True
)
