
import streamlit as st
import tensorflow as tf
import numpy as np
import json
from pathlib import Path
from PIL import Image

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="FPrint AI",
    page_icon="🔬",
    layout="wide"
)

# ---------------- FILE PATHS ----------------
BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model" / "blood_group_cnn_30_epochs.keras"
CLASS_PATH = BASE_DIR / "model" / "class_names.json"

# ---------------- CUSTOM DESIGN ----------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #081426, #102b46);
    color: #ffffff;
}
h1, h2, h3, p, label {
    color: #ffffff !important;
}
.hero {
    padding: 30px;
    border-radius: 18px;
    background: linear-gradient(110deg, #123d5a, #176b78);
    margin-bottom: 25px;
}
.hero h1 {
    font-size: 42px;
    margin-bottom: 5px;
}
.hero p {
    font-size: 17px;
}
div.stButton > button {
    background: #20b8a6;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 10px 24px;
    font-weight: bold;
}
div.stButton > button:hover {
    background: #159888;
    color: white;
}
.result {
    padding: 22px;
    border-radius: 15px;
    background: #123d5a;
    border: 1px solid #20b8a6;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_cnn():
    return tf.keras.models.load_model(MODEL_PATH)

@st.cache_data
def load_classes():
    with open(CLASS_PATH, "r") as file:
        data = json.load(file)

    if isinstance(data, dict):
        return list(data.values())

    return data

# ---------------- SIDEBAR ----------------
st.sidebar.title("🔬 FPrint AI")
st.sidebar.caption("Fingerprint Classification System")

page = st.sidebar.radio(
    "NAVIGATION",
    ["Home", "Fingerprint Analysis", "About Project"]
)

st.sidebar.markdown("---")
st.sidebar.caption("CNN-based experimental project")

# ---------------- HOME PAGE ----------------
if page == "Home":

    st.markdown("""
    <div class="hero">
        <h1>FPrint AI 🔬</h1>
        <p>Exploring fingerprint pattern classification using
        Convolutional Neural Networks.</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Welcome to FPrint AI")

    st.write(
        "Upload a fingerprint image to explore how our trained "
        "CNN model classifies it among eight dataset categories."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Classification Classes", "8")
    col2.metric("Model", "CNN")
    col3.metric("Input Size", "128 × 128")

    st.markdown("---")
    st.info("Choose 'Fingerprint Analysis' from the sidebar to test an image.")

# ---------------- FINGERPRINT ANALYSIS ----------------
elif page == "Fingerprint Analysis":

    st.title("🧬 Fingerprint Analysis")
    st.write("Upload a fingerprint image to begin experimental classification.")

    uploaded_file = st.file_uploader(
        "Choose a fingerprint image",
        type=["jpg", "jpeg", "png", "bmp"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("L")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Uploaded Fingerprint")
            st.image(image, use_container_width=True)

        with col2:
            st.subheader("CNN Classification")

            if st.button("Analyse Fingerprint", use_container_width=True):

                try:
                    if not MODEL_PATH.exists():
                        st.error(f"Model file not found: {MODEL_PATH}")
                        st.stop()

                    if not CLASS_PATH.exists():
                        st.error(f"Class names file not found: {CLASS_PATH}")
                        st.stop()

                    with st.spinner("Analysing fingerprint..."):

                        model = load_cnn()
                        class_names = load_classes()

                        input_shape = model.input_shape
                        height = input_shape[1] or 128
                        width = input_shape[2] or 128

                        processed = image.resize((width, height))
                        image_array = np.array(processed, dtype=np.float32)
                        image_array = np.expand_dims(image_array, axis=-1)
                        image_array = np.expand_dims(image_array, axis=0)

                        predictions = model.predict(image_array, verbose=0)[0]

                        if len(predictions) != len(class_names):
                            st.error("Model output and class labels do not match.")
                            st.stop()

                        predicted_index = int(np.argmax(predictions))
                        predicted_class = class_names[predicted_index]
                        confidence = float(predictions[predicted_index]) * 100

                    st.markdown(
                        f"""
                        <div class="result">
                            <h3>Predicted Dataset Class</h3>
                            <h1>{predicted_class}</h1>
                            <p>Model confidence: {confidence:.2f}%</p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    st.progress(float(predictions[predicted_index]))

                    st.subheader("Class-wise Scores")

                    score_data = {
                        "Dataset Class": class_names,
                        "Score (%)": [
                            round(float(value) * 100, 2)
                            for value in predictions
                        ]
                    }

                    st.dataframe(
                        score_data,
                        use_container_width=True,
                        hide_index=True
                    )

                    st.warning(
                        "Experimental result only. This model predicts "
                        "dataset labels from fingerprint images. It cannot "
                        "determine or confirm a person's actual blood group. "
                        "Laboratory blood testing is required."
                    )

                except Exception as error:
                    st.error(f"Something went wrong: {error}")

# ---------------- ABOUT PROJECT ----------------
elif page == "About Project":

    st.title("About FPrint AI")

    st.write("""
    **Project:** Blood group detection using fingerprint

    This project explores the classification of fingerprint images
    into eight dataset categories using a Convolutional Neural Network (CNN).

    **Technologies Used**
    - Python
    - TensorFlow and Keras
    - Streamlit
    - NumPy and Pillow

    **Dataset Classes**
    A+, A-, AB+, AB-, B+, B-, O+, O-
    """)

    st.warning(
        "This is an experimental academic project, not a medical "
        "diagnostic tool. Actual blood group must be confirmed through "
        "laboratory testing."
    )

# ---------------- FOOTER ----------------
st.markdown("---")
st.caption("FPrint AI | Academic Mini Project | Experimental CNN Classification")
