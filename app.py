
from pathlib import Path
import hashlib

import streamlit as st
import cv2
import numpy as np
import pandas as pd
import joblib

from utils.image_processing import (
    preprocess_image,
    check_image_quality,
    segment_leaf,
    detect_infection,
    calculate_severity,
    get_severity_level,
    highlight_infection
)

from utils.feature_extraction import extract_features

from utils.database import (
    init_db,
    save_record,
    get_history,
    get_all_records
)

from utils.recommendations import get_recommendations


# Page configuration

st.set_page_config(
    page_title="LeafCare",
    page_icon="🌿",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "plant_model.joblib"

init_db()


# Load trained model

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


# Custom styling

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
}

[data-testid="stMetric"] {
    border: 1px solid #779b7c55;
    padding: 15px;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# Sidebar navigation

st.sidebar.title("🌿 LeafCare")

st.sidebar.caption(
    "Smart Plant Health Monitoring"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Disease Detection",
        "Progress Monitoring",
        "Analysis History"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Digital Image Processing Project"
)


# -----------------------------
# HOME PAGE
# -----------------------------

if page == "Home":

    st.title("🌿 Welcome to LeafCare")

    st.subheader(
        "Smart Plant Disease Detection "
        "and Progress Monitoring"
    )

    st.write("""
    LeafCare analyzes tomato leaf images
    using digital image processing and
    machine learning.

    It estimates visible affected regions,
    predicts possible diseases and tracks
    changes over time.
    """)

    col1, col2, col3 = st.columns(3)

    col1.metric("Supported classes", 4)
    col2.metric("Extracted features", 61)
    col3.metric("Extra hardware", "None")

    st.divider()

    st.subheader("Supported classes")

    st.write("""
    - Healthy Tomato Leaf
    - Early Blight
    - Late Blight
    - Septoria Leaf Spot
    """)

    st.subheader("How to use")

    st.write("""
    1. Open Disease Detection.
    2. Enter a unique leaf ID.
    3. Upload or capture a leaf image.
    4. Click Analyze Leaf.
    5. Review and save the result.
    6. Track changes in Progress Monitoring.
    """)

    st.info("""
    For best results, use a single tomato
    leaf against a plain background with
    consistent lighting.
    """)

    st.warning("""
    This is an educational prototype,
    not a professional diagnostic system.
    """)


# -----------------------------
# DISEASE DETECTION PAGE
# -----------------------------

elif page == "Disease Detection":

    st.title("🔍 Plant Disease Detection")

    if not MODEL_PATH.exists():

        st.error(
            "Model not found. Run "
            "python train_model.py first."
        )

        st.stop()

    model = load_model()

    plant_id = st.text_input(
        "Enter unique leaf ID",
        placeholder="TOMATO-001-LEAF-01"
    ).strip().upper()

    input_method = st.radio(
        "Choose image input method",
        ["Upload Image", "Use Camera"],
        horizontal=True
    )

    if input_method == "Upload Image":

        uploaded_file = st.file_uploader(
            "Upload a tomato leaf image",
            type=["jpg", "jpeg", "png"]
        )

    else:

        uploaded_file = st.camera_input(
            "Capture a leaf image"
        )

    if uploaded_file is not None:

        raw_bytes = uploaded_file.getvalue()

        file_bytes = np.frombuffer(
            raw_bytes, dtype=np.uint8
        )

        image = cv2.imdecode(
            file_bytes, cv2.IMREAD_COLOR
        )

        if image is None:

            st.error("Invalid image file.")
            st.stop()

        image_key = hashlib.sha256(
            raw_bytes
        ).hexdigest()

        result_key = (plant_id, image_key)

        old_result = st.session_state.get(
            "analysis_result"
        )

        if (
            old_result
            and old_result["key"] != result_key
        ):
            st.session_state.pop(
                "analysis_result", None
            )

        st.image(
            cv2.cvtColor(
                image, cv2.COLOR_BGR2RGB
            ),
            caption="Uploaded leaf image",
            width=300
        )

        quality_warnings = check_image_quality(
            image
        )

        for warning in quality_warnings:
            st.warning(warning)

        if st.button(
            "Analyze Leaf",
            type="primary"
        ):

            with st.spinner(
                "Analyzing leaf image..."
            ):

                processed = preprocess_image(
                    image
                )

                leaf_mask = segment_leaf(
                    processed
                )

                leaf_pixels = cv2.countNonZero(
                    leaf_mask
                )

                if leaf_pixels < 500:

                    st.error(
                        "Leaf not detected properly. "
                        "Try another image."
                    )

                    st.stop()

                infection_mask = detect_infection(
                    processed,
                    leaf_mask
                )

                severity = calculate_severity(
                    leaf_mask,
                    infection_mask
                )

                features = extract_features(
                    image
                )

                prediction = model.predict(
                    [features]
                )[0]

                probabilities = model.predict_proba(
                    [features]
                )[0]

                confidence = float(
                    np.max(probabilities) * 100
                )

                highlighted = highlight_infection(
                    processed,
                    infection_mask
                )

                st.session_state.analysis_result = {
                    "key": result_key,
                    "processed": processed,
                    "leaf_mask": leaf_mask,
                    "infection_mask": infection_mask,
                    "highlighted": highlighted,
                    "disease": str(prediction),
                    "severity": severity,
                    "confidence": confidence,
                    "saved": False
                }

        result = st.session_state.get(
            "analysis_result"
        )

        if result and result["key"] == result_key:

            st.divider()

            st.subheader("Image Processing Results")

            col1, col2, col3, col4 = st.columns(4)

            col1.image(
                cv2.cvtColor(
                    result["processed"],
                    cv2.COLOR_BGR2RGB
                ),
                caption="Preprocessed Image"
            )

            col2.image(
                result["leaf_mask"],
                caption="Leaf Segmentation"
            )

            col3.image(
                result["infection_mask"],
                caption="Affected Region Mask"
            )

            col4.image(
                cv2.cvtColor(
                    result["highlighted"],
                    cv2.COLOR_BGR2RGB
                ),
                caption="Highlighted Regions"
            )

            st.subheader("Analysis Report")

            disease = result["disease"]
            severity = result["severity"]
            confidence = result["confidence"]

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Predicted Class",
                disease
            )

            col2.metric(
                "Affected Area",
                f"{severity:.2f}%"
            )

            col3.metric(
                "Model Score",
                f"{confidence:.2f}%"
            )

            st.write(
                "**Estimated Severity:**",
                get_severity_level(severity)
            )

            st.progress(
                min(1.0, severity / 100)
            )

            if confidence < 60:

                st.warning(
                    "Low model score. "
                    "Prediction may be unreliable."
                )

            if disease == "Healthy" and severity > 10:

                st.warning(
                    "Classification and color-based "
                    "severity disagree. Retake the "
                    "image or seek expert advice."
                )

            st.caption(
                "Affected area is a color-based "
                "estimate, not confirmed infection. "
                "Model scores are not calibrated "
                "diagnostic probabilities."
            )

            # Recommendations

            st.subheader("Plant Care Suggestions")

            for recommendation in get_recommendations(
                disease
            ):
                st.write("•", recommendation)

            # Save result

            if st.button(
                "Save Analysis",
                disabled=result["saved"]
            ):

                if not plant_id:

                    st.error(
                        "Please enter a leaf ID "
                        "and analyze again."
                    )

                else:

                    save_record(
                        plant_id,
                        disease,
                        severity,
                        confidence
                    )

                    result["saved"] = True

                    st.session_state.analysis_result = (
                        result
                    )

                    st.rerun()

            if result["saved"]:

                st.success(
                    "Analysis saved successfully."
                )


# -----------------------------
# PROGRESS MONITORING PAGE
# -----------------------------

elif page == "Progress Monitoring":

    st.title("📈 Disease Progress Monitoring")

    plant_id = st.text_input(
        "Enter previously saved leaf ID"
    ).strip().upper()

    if plant_id:

        df = get_history(plant_id)

        if df.empty:

            st.warning(
                "No records found for this leaf."
            )

        else:

            df["recorded_at"] = pd.to_datetime(
                df["recorded_at"]
            )

            latest = float(
                df.iloc[-1]["severity"]
            )

            initial = float(
                df.iloc[0]["severity"]
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Initial Affected Area",
                f"{initial:.2f}%"
            )

            col2.metric(
                "Latest Affected Area",
                f"{latest:.2f}%"
            )

            col3.metric(
                "Total Records",
                len(df)
            )

            st.subheader(
                "Affected Area Over Time"
            )

            st.line_chart(
                df.set_index(
                    "recorded_at"
                )[["severity"]]
            )

            if len(df) >= 2:

                previous = float(
                    df.iloc[-2]["severity"]
                )

                change = latest - previous

                st.metric(
                    "Change Since Last Scan",
                    f"{change:+.2f} percentage points"
                )

                # Prototype tolerance
                if change > 2:

                    st.warning(
                        "Visible affected area "
                        "appears to be increasing."
                    )

                elif change < -2:

                    st.info(
                        "Visible affected area "
                        "appears to be decreasing."
                    )

                else:

                    st.info(
                        "Visible affected area "
                        "appears relatively stable."
                    )

            else:

                st.info(
                    "Save at least two scans "
                    "to compare progression."
                )

            st.caption(
                "Use the same leaf, lighting, "
                "distance and background. A decrease "
                "does not prove biological recovery."
            )

            st.subheader("Previous Records")

            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True
            )


# -----------------------------
# ANALYSIS HISTORY PAGE
# -----------------------------

elif page == "Analysis History":

    st.title("📋 Analysis History")

    df = get_all_records()

    if df.empty:

        st.info("No saved analysis records.")

    else:

        col1, col2 = st.columns(2)

        col1.metric(
            "Total Analyses",
            len(df)
        )

        col2.metric(
            "Unique Leaves",
            df["plant_id"].nunique()
        )

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        csv = df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download History as CSV",
            data=csv,
            file_name="leafcare_history.csv",
            mime="text/csv"
        )
