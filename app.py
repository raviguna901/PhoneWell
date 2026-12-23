
import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
from pathlib import Path

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="PhoneWell | Phone Addiction Predictor",
    page_icon="📱",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "phone_addiction_model.keras"
SCALER_PATH = BASE_DIR / "scaler.pkl"

# Exact feature order used when training the no-gender model
FEATURE_COLUMNS = [
    "Age",
    "Daily_Usage_Hours",
    "Sleep_Hours",
    "Interllectual_Performance",
    "Social_Interactions",
    "Exercise_Hours",
    "Anxiety_Level",
    "Depression_Level",
    "Self_Esteem",
    "Screen_Time_Before_Bed",
    "Phone_Checks_Per_Day",
    "Apps_Used_Daily",
    "Time_on_Social_Media",
    "Time_on_Gaming",
    "Time_on_Education",
    "Family_Communication",
    "Weekend_Usage_Hours",
    "Phone_Usage_Purpose_Education",
    "Phone_Usage_Purpose_Gaming",
    "Phone_Usage_Purpose_Other",
    "Phone_Usage_Purpose_Social Media"
]


# --------------------------------------------------
# LOAD MODEL AND SCALER
# --------------------------------------------------

@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    if list(scaler.feature_names_in_) != FEATURE_COLUMNS:
        raise ValueError(
            "Scaler feature names or order do not match the app."
        )

    if model.input_shape[-1] != len(FEATURE_COLUMNS):
        raise ValueError(
            "Model input dimension does not match the 21 features."
        )

    return model, scaler


try:
    model, scaler = load_artifacts()
except Exception as e:
    st.error(f"Unable to load model or scaler: {e}")
    st.stop()


# --------------------------------------------------
# CUSTOM CSS - PHONEWELL UI
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #0E1117;
    color: #FAFAFA;
}

[data-testid="stSidebar"] {
    background-color: #151B2B;
}

.main-title {
    font-size: 38px;
    font-weight: 700;
    color: #60A5FA;
    text-align: center;
}

.subtitle {
    text-align: center;
    color: #AAB4C5;
    font-size: 17px;
    margin-bottom: 25px;
}

.section-title {
    font-size: 23px;
    font-weight: 600;
    color: #60A5FA;
    margin-top: 20px;
}

.result-card {
    background-color: #172033;
    padding: 25px;
    border-radius: 15px;
    border: 1px solid #263B5B;
    text-align: center;
}

.result-score {
    font-size: 42px;
    font-weight: bold;
    color: #60A5FA;
}

.footer {
    text-align: center;
    color: #8993A4;
    padding: 25px;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.markdown("## 📱 PhoneWell")

    st.write("AI-powered phone addiction analysis")

    st.divider()

    st.markdown("### About this project")

    st.write(
        "This application uses an Artificial Neural Network "
        "to estimate phone addiction levels from user behavior."
    )

    st.markdown("### Technology")

    st.write("🧠 Artificial Neural Network")
    st.write("⚙️ TensorFlow / Keras")
    st.write("📊 StandardScaler")
    st.write("🎨 Streamlit")

    st.divider()

    st.caption("Academic Machine Learning Project")


# --------------------------------------------------
# MAIN HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">📱 Phone Addiction Predictor</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Understand your phone usage patterns with an AI-powered prediction system.'
    '</div>',
    unsafe_allow_html=True
)

st.info(
    "Enter your details below. All inputs should reflect your typical daily habits."
)


# --------------------------------------------------
# INPUT FORM
# --------------------------------------------------

with st.form("prediction_form"):

    # PERSONAL INFORMATION
    st.markdown(
        '<div class="section-title">👤 Personal Information</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input(
            "Age",
            min_value=1,
            max_value=100,
            value=22
        )

    with col2:
        purpose = st.selectbox(
            "Primary Phone Usage Purpose",
            ["Browsing", "Education", "Gaming", "Other", "Social Media"]
        )

    apps_used = st.number_input(
        "Apps Used Daily",
        min_value=0,
        max_value=100,
        value=10
    )

    # PHONE USAGE PATTERNS
    st.markdown(
        '<div class="section-title">📊 Phone Usage Patterns</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        daily_usage = st.number_input(
            "Daily Usage Hours",
            min_value=0.0,
            max_value=24.0,
            value=8.0,
            step=0.1
        )

        phone_checks = st.number_input(
            "Phone Checks Per Day",
            min_value=0,
            max_value=1000,
            value=100
        )

        social_media = st.number_input(
            "Social Media Hours",
            min_value=0.0,
            max_value=24.0,
            value=4.0,
            step=0.1
        )

        gaming = st.number_input(
            "Gaming Hours",
            min_value=0.0,
            max_value=24.0,
            value=1.0,
            step=0.1
        )

    with col2:
        education = st.number_input(
            "Education Hours",
            min_value=0.0,
            max_value=24.0,
            value=1.0,
            step=0.1
        )

        weekend_usage = st.number_input(
            "Weekend Usage Hours",
            min_value=0.0,
            max_value=24.0,
            value=9.0,
            step=0.1
        )

    # LIFESTYLE AND WELL-BEING
    st.markdown(
        '<div class="section-title">🧠 Lifestyle & Well-being</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        sleep = st.number_input(
            "Sleep Hours",
            min_value=0.0,
            max_value=24.0,
            value=6.0,
            step=0.1
        )

        exercise = st.number_input(
            "Exercise Hours",
            min_value=0.0,
            max_value=24.0,
            value=1.0,
            step=0.1
        )

        screen_before_bed = st.number_input(
            "Screen Time Before Bed (Hours)",
            min_value=0.0,
            max_value=24.0,
            value=2.0,
            step=0.1
        )

        intellectual = st.number_input(
            "Intellectual Performance",
            min_value=0.0,
            max_value=100.0,
            value=70.0
        )

        anxiety = st.number_input(
            "Anxiety Level",
            min_value=0.0,
            max_value=10.0,
            value=5.0
        )

    with col2:
        depression = st.number_input(
            "Depression Level",
            min_value=0.0,
            max_value=10.0,
            value=4.0
        )

        social_interactions = st.number_input(
            "Social Interactions",
            min_value=0.0,
            max_value=10.0,
            value=6.0
        )

        self_esteem = st.number_input(
            "Self Esteem",
            min_value=0.0,
            max_value=10.0,
            value=7.0
        )

        family_communication = st.number_input(
            "Family Communication",
            min_value=0.0,
            max_value=10.0,
            value=7.0
        )

    predict_button = st.form_submit_button(
        "🎯 Predict Addiction Level",
        use_container_width=True
    )


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if predict_button:

    try:
        # Build the input dictionary
        input_dict = {
            "Age": age,
            "Daily_Usage_Hours": daily_usage,
            "Sleep_Hours": sleep,
            "Interllectual_Performance": intellectual,
            "Social_Interactions": social_interactions,
            "Exercise_Hours": exercise,
            "Anxiety_Level": anxiety,
            "Depression_Level": depression,
            "Self_Esteem": self_esteem,
            "Screen_Time_Before_Bed": screen_before_bed,
            "Phone_Checks_Per_Day": phone_checks,
            "Apps_Used_Daily": apps_used,
            "Time_on_Social_Media": social_media,
            "Time_on_Gaming": gaming,
            "Time_on_Education": education,
            "Family_Communication": family_communication,
            "Weekend_Usage_Hours": weekend_usage,

            "Phone_Usage_Purpose_Education":
                int(purpose == "Education"),

            "Phone_Usage_Purpose_Gaming":
                int(purpose == "Gaming"),

            "Phone_Usage_Purpose_Other":
                int(purpose == "Other"),

            "Phone_Usage_Purpose_Social Media":
                int(purpose == "Social Media")
        }

        # Create DataFrame in exact training feature order
        input_data = pd.DataFrame(
            [input_dict],
            columns=FEATURE_COLUMNS
        )

        # Validate input
        if input_data.isnull().any().any():
            raise ValueError("Input contains missing values.")

        # Apply the saved training scaler
        scaled_input = scaler.transform(input_data)

        # Verify scaled input
        if not np.isfinite(scaled_input).all():
            raise ValueError("Scaled input contains invalid values.")

        # ANN prediction
        prediction = model.predict(
            scaled_input,
            verbose=0
        )

        # Extract raw regression output
        predicted_score = float(np.asarray(prediction).reshape(-1)[0])

        if not np.isfinite(predicted_score):
            raise ValueError("Model returned an invalid prediction.")

        # RESULTS
        st.markdown("---")

        st.markdown(
            '<div class="section-title">🎯 Prediction Results</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            f"""
            <div class="result-card">
                <p>Predicted Addiction Score</p>
                <div class="result-score">
                    {predicted_score:.2f} / 10
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.write("")

        st.write(f"**Selected Usage Purpose:** {purpose}")

        st.markdown("### Prediction Scale")

        st.progress(
            float(np.clip(predicted_score / 10.0, 0.0, 1.0))
        )

        st.caption(
            "The score is a regression prediction on the dataset's "
            "1–10 target scale. It is not a clinical diagnosis."
        )

        if predicted_score < 1 or predicted_score > 10:
            st.warning(
                "The prediction is outside the training target range. "
                "Please inspect the input preprocessing and model."
            )
        else:
            st.success("Prediction completed successfully!")

        # Diagnostic information
        with st.expander("Model diagnostic information"):
            st.write("Input shape:", input_data.shape)
            st.write("Scaled input shape:", scaled_input.shape)
            st.write("Model output:", prediction)
            st.write("Feature order verified:", True)

    except Exception as e:
        st.error(f"Prediction failed: {e}")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown(
    """
    <div class="footer">
        PhoneWell | ANN-Based Phone Addiction Prediction<br>
        Built using Python, TensorFlow and Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
