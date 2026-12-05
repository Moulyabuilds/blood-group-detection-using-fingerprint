
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import csv
import io
from pathlib import Path
from datetime import datetime
from PIL import Image

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="BioPrint",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "blood_group_cnn_30_epochs.keras"
CLASS_PATH = BASE_DIR / "model" / "class_names.json"

st.write("App directory:", BASE_DIR)
st.write("Class file path:", CLASS_PATH)
st.write("Class file exists:", CLASS_PATH.exists())

st.write("Root files:", [p.name for p in BASE_DIR.iterdir()])
st.write("Model folder exists:", (BASE_DIR / "model").is_dir())

if (BASE_DIR / "model").exists():
    st.write("Model folder files:", [
        p.name for p in (BASE_DIR / "model").iterdir()
    ])

ASSET_DIR = BASE_DIR / "assets"

# =====================================================
# CUSTOM DESIGN
# =====================================================

st.markdown("""
<style>
.stApp {
    background: #0b1729;
    color: #f4f7fb;
}
[data-testid="stSidebar"] {
    background: #10243a;
}
[data-testid="stSidebar"] * {
    color: #f4f7fb;
}
h1, h2, h3 {
    color: #f4f7fb;
}
.hero {
    background: linear-gradient(120deg, #123d59, #147b7c);
    padding: 32px;
    border-radius: 20px;
    margin-bottom: 24px;
}
.hero h1 {
    font-size: 42px;
    margin: 0;
}
.hero p {
    font-size: 17px;
    margin-top: 10px;
}
.panel {
    background: #142b43;
    border: 1px solid #24465d;
    padding: 22px;
    border-radius: 15px;
    margin-bottom: 15px;
}
.result {
    background: linear-gradient(120deg, #123d59, #147b7c);
    padding: 25px;
    border-radius: 16px;
    text-align: center;
}
.small-note {
    color: #b9cbd8;
    font-size: 13px;
}
div.stButton > button {
    background: #19a997;
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 600;
}
div.stButton > button:hover {
    background: #128778;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# =====================================================
# MODEL AND LABEL LOADING
# =====================================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

@st.cache_data
def load_class_names():
    with open(CLASS_PATH, "r") as file:
        labels = json.load(file)

    if isinstance(labels, dict):
        try:
            labels = [
                labels[key]
                for key in sorted(labels, key=lambda x: int(x))
            ]
        except (ValueError, TypeError):
            labels = list(labels.values())

    return labels

# =====================================================
# SESSION STATE
# =====================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None

# =====================================================
# SIDEBAR NAVIGATION
# =====================================================

st.sidebar.markdown("# 🔬 BioPrint")
st.sidebar.caption("Fingerprint Classification System")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "MAIN MENU",
    [
        "Dashboard",
        "Fingerprint Analysis",
        "Model Analytics",
        "Scan History",
        "About Project"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Project Information**")
st.sidebar.caption("CNN-based experimental classification")
st.sidebar.caption("Input image: 128 × 128 pixels")
st.sidebar.markdown("---")
st.sidebar.caption("Academic Mini Project")

# =====================================================
# DASHBOARD
# =====================================================

if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <h1>BioPrint 🔬</h1>
        <p>Exploring fingerprint pattern classification
        using Convolutional Neural Networks.</p>
    </div>
    """, unsafe_allow_html=True)

    st.title("Dashboard")
    st.write("Welcome to the BioPrint classification system.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Dataset Classes", "8")
    c2.metric("CNN Model", "30 Epochs")
    c3.metric("Input Size", "128 × 128")

    st.markdown("### Explore BioPrint")

    a, b = st.columns(2)

    with a:
        st.markdown("""
        <div class="panel">
        <h3>🧬 Fingerprint Analysis</h3>
        Upload a fingerprint image and obtain an experimental
        classification across eight dataset categories.
        </div>
        """, unsafe_allow_html=True)

    with b:
        st.markdown("""
        <div class="panel">
        <h3>📊 Model Analytics</h3>
        Explore the model's reported test performance
        and available evaluation graphs.
        </div>
        """, unsafe_allow_html=True)

    a, b = st.columns(2)

    with a:
        st.markdown("""
        <div class="panel">
        <h3>🕘 Scan History</h3>
        View and download predictions from this session.
        </div>
        """, unsafe_allow_html=True)

    with b:
        st.markdown("""
        <div class="panel">
        <h3>ℹ️ About Project</h3>
        Learn about the project, methodology and technologies.
        </div>
        """, unsafe_allow_html=True)

    st.info(
        "Select a page from the navigation menu in the sidebar."
    )

# =====================================================
# FINGERPRINT ANALYSIS
# =====================================================

elif page == "Fingerprint Analysis":

    st.title("🧬 Fingerprint Analysis")
    st.write("Upload an image to perform CNN-based classification.")

    uploaded_file = st.file_uploader(
        "Upload fingerprint image",
        type=["jpg", "jpeg", "png", "bmp"]
    )

    if uploaded_file is not None:

        try:
            image = Image.open(uploaded_file).convert("L")

            left, right = st.columns(2)

            with left:
                st.subheader("Uploaded Image")
                st.image(
                    image,
                    use_container_width=True,
                    clamp=True
                )

            with right:
                st.subheader("Image Information")
                st.write("Format:", uploaded_file.type)
                st.write("Original dimensions:", image.size)
                st.write("Processing size: 128 × 128")

            if st.button("Analyse Fingerprint", use_container_width=True):

                if not MODEL_PATH.exists():
                    st.error("CNN model file is missing.")
                    st.stop()

                if not CLASS_PATH.exists():
                    st.error("Class names file is missing.")
                    st.stop()

                with st.spinner("Loading CNN and analysing image..."):

                    model = load_model()
                    class_names = load_class_names()

                    st.write("Loaded classes:", class_names)
                    
                    input_shape = model.input_shape
                    height = input_shape[1] or 128
                    width = input_shape[2] or 128

                    resized = image.resize((width, height))

                    # Model contains its own Rescaling layer.
                    # Do not divide pixel values by 255 again.
                    array = np.array(
                        resized,
                        dtype=np.float32
                    )

                    array = np.expand_dims(array, axis=-1)
                    array = np.expand_dims(array, axis=0)

                    predictions = model.predict(
                        array,
                        verbose=0
                    )[0]

                    if len(predictions) != len(class_names):
                        st.error("Output classes do not match class labels.")
                        st.stop()

                    predicted_index = int(np.argmax(predictions))
                    predicted_class = class_names[predicted_index]
                    confidence = float(predictions[predicted_index]) * 100

                    timestamp = datetime.now().strftime(
                        "%d-%m-%Y %I:%M:%S %p"
                    )

                    result = {
                        "time": timestamp,
                        "prediction": predicted_class,
                        "confidence": round(confidence, 2),
                        "filename": uploaded_file.name,
                        "scores": [
                            round(float(x) * 100, 2)
                            for x in predictions
                        ]
                    }

                    st.session_state.last_result = result
                    st.session_state.history.append(result)

                st.success("Analysis completed!")

                st.markdown(
                    f"""
                    <div class="result">
                        <h3>Predicted Dataset Class</h3>
                        <h1>{predicted_class}</h1>
                        <h3>{confidence:.2f}%</h3>
                        <p>Model output score</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.markdown("### Class-wise Prediction Scores")

                score_table = {
                    "Dataset Class": class_names,
                    "Score (%)": result["scores"]
                }

                st.dataframe(
                    score_table,
                    use_container_width=True,
                    hide_index=True
                )

                st.bar_chart(
                    {
                        "Prediction score (%)": {
                            name: float(score)
                            for name, score in zip(
                                class_names,
                                result["scores"]
                            )
                        }
                    }
                )

                st.warning(
                    "This is an experimental dataset classification result. "
                    "It cannot determine or confirm a person's actual blood "
                    "group. Laboratory blood testing is required."
                )
        except Exception as e:
            st.error(f"Fingerprint analysis failed: {e}")

    else:
        st.info("Upload a fingerprint image to begin.")

# =====================================================
# MODEL ANALYTICS
# =====================================================

elif page == "Model Analytics":

    st.title("📊 Model Analytics")
    st.write("Reported evaluation results of the 30-epoch CNN model.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Test Accuracy", "97.78%")
    c2.metric("Correct Predictions", "880 / 900")
    c3.metric("Macro F1-score", "97.83%")

    st.markdown("### Class-wise Evaluation")

    metrics = {
        "Class": ["A+", "A-", "AB+", "AB-", "B+", "B-", "O+", "O-"],
        "Precision (%)": [98.81, 96.77, 99.06, 98.21, 100.00, 97.35, 96.80, 96.36],
        "Recall (%)": [97.65, 99.34, 99.06, 96.49, 96.94, 99.10, 94.53, 99.07],
        "F1-score (%)": [98.22, 98.04, 99.06, 97.35, 98.45, 98.21, 95.65, 97.70]
    }

    st.dataframe(
        metrics,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Model Training Graphs")

    accuracy_image = ASSET_DIR / "accuracy_loss.png"
    confusion_image = ASSET_DIR / "confusion_matrix.png"

    if accuracy_image.exists():
        st.image(
            str(accuracy_image),
            caption="Training and Validation Accuracy and Loss",
            use_container_width=True
        )
    else:
        st.info(
            "Add your downloaded accuracy and loss graph as "
            "assets/accuracy_loss.png to display it here."
        )

    st.markdown("### Confusion Matrix")

    if confusion_image.exists():
        st.image(
            str(confusion_image),
            caption="CNN Model Confusion Matrix",
            use_container_width=True
        )
    else:
        st.info(
            "Add your matching 97.78% confusion matrix image as "
            "assets/confusion_matrix.png to display it here."
        )

    st.caption(
        "The 97.78% test result belongs to the recreated test split. "
        "Training graphs are from the earlier 30-epoch training run."
    )

# =====================================================
# SCAN HISTORY
# =====================================================

elif page == "Scan History":

    st.title("🕘 Scan History")
    st.write("Previous fingerprint analyses in the current session.")

    history = st.session_state.history

    if history:

        rows = []

        for item in history:
            rows.append({
                "Date and Time": item["time"],
                "Image": item["filename"],
                "Predicted Class": item["prediction"],
                "Score (%)": item["confidence"]
            })

        st.dataframe(
            rows,
            use_container_width=True,
            hide_index=True
        )

        output = io.StringIO()
        writer = csv.DictWriter(
            output,
            fieldnames=[
                "Date and Time",
                "Image",
                "Predicted Class",
                "Score (%)"
            ]
        )

        writer.writeheader()
        writer.writerows(rows)

        st.download_button(
            "⬇️ Download Scan History",
            data=output.getvalue(),
            file_name="bioprint_scan_history.csv",
            mime="text/csv",
            use_container_width=True
        )

        if st.button("Clear Scan History"):
            st.session_state.history = []
            st.session_state.last_result = None
            st.rerun()

    else:
        st.info(
            "No scans yet. Visit Fingerprint Analysis to upload an image."
        )

# =====================================================
# ABOUT PROJECT
# =====================================================

elif page == "About Project":

    st.title("ℹ️ About BioPrint")

    st.markdown("""
    ### Project Title
    **Blood group detection using fingerprint**

    ### Project Overview

    This academic project explores the classification of
    fingerprint images into eight blood-group-labelled
    dataset categories using a Convolutional Neural Network.

    ### Dataset Categories

    - A+
    - A-
    - AB+
    - AB-
    - B+
    - B-
    - O+
    - O-

    ### Methodology

    1. Collect and organise fingerprint images.
    2. Preprocess images into grayscale format.
    3. Resize images to 128 × 128 pixels.
    4. Train a CNN model using TensorFlow/Keras.
    5. Evaluate the model on a test dataset.
    6. Use Streamlit to demonstrate experimental classification.

    ### Technologies Used

    - Python
    - TensorFlow and Keras
    - Streamlit
    - NumPy
    - Pillow (PIL)

    ### Model Information

    - Model type: Convolutional Neural Network
    - Training duration: 30 epochs
    - Reported test accuracy: 97.78%
    - Number of output classes: 8
    """)

    st.markdown("---")

    st.warning(
        "Scientific limitation: Fingerprint patterns are not an "
        "established method for determining blood group. This model "
        "classifies images according to labels in its experimental "
        "dataset and must not be used for medical decisions. "
        "Actual blood group requires laboratory testing."
    )

# =====================================================
# FOOTER
# =====================================================

st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:#aabccc;'>"
    "BioPrint | Academic Mini Project | Experimental CNN Classification"
    "</p>",
    unsafe_allow_html=True
)
