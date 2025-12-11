#app/app.py
import io
from pathlib import Path
import sys

import numpy as np
import streamlit as st
from PIL import Image

# --- Make project root importable ---
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from services.lung_ct_service import LungCTService
from services.brain_mri_service import BrainMRIService
from services.skinbench_service import SkinBenchService
from compliance.logging_utils import log_prediction

CKPT_ROOT = ROOT_DIR / "models_checkpoints"
LOG_PATH = ROOT_DIR / "compliance" / "prediction_log.csv"


# -------------------------------------------------------------------
# Helper functions
# -------------------------------------------------------------------
@st.cache_resource
def load_services():
    lung_service = LungCTService(CKPT_ROOT)
    brain_service = BrainMRIService(CKPT_ROOT)
    skin_service = SkinBenchService(CKPT_ROOT)
    return lung_service, brain_service, skin_service


def load_image(file_bytes) -> Image.Image:
    img = Image.open(io.BytesIO(file_bytes))
    return img


def overlay_gradcam_on_image(img: Image.Image, heatmap: np.ndarray, alpha: float = 0.4):
    """
    Resize heatmap to image size and blend.
    heatmap: numpy array (H, W, 3) from Grad-CAM.
    """
    img = img.convert("RGB").resize((heatmap.shape[1], heatmap.shape[0]))
    img_np = np.array(img).astype("float32")
    hm = heatmap.astype("float32")

    overlay = (1.0 - alpha) * img_np + alpha * hm
    overlay = np.clip(overlay, 0, 255).astype("uint8")
    return Image.fromarray(overlay)


# -------------------------------------------------------------------
# Streamlit UI
# -------------------------------------------------------------------
def main():
    st.set_page_config(
        page_title="MedXAI Hub",
        layout="wide",
    )

    st.title("MedXAI Hub – Multi-Modal Medical Imaging XAI Platform")
    st.markdown(
        """
        **Disclaimer:** This is a research prototype, not a medical device.  
        Do **not** use these results for real clinical decisions.
        """
    )

    lung_service, brain_service, skin_service = load_services()

    st.sidebar.header("Configuration")
    modality = st.sidebar.selectbox(
        "Select modality",
        ["Lung CT", "Brain MRI", "Skin Lesion"],
    )

    uploaded = st.file_uploader(
        "Upload image file (JPG/PNG – convert DICOM to image beforehand)",
        type=None,
    )

    if uploaded is None:
        st.info("Please upload an image to begin.")
        return

    img = load_image(uploaded.read())
    st.image(img, caption="Input image", use_column_width=True)

    # ----------------------------------------------------------------
    # Lung CT
    # ----------------------------------------------------------------
    if modality == "Lung CT":
        available_models = lung_service.available_models()
        if not available_models:
            st.error("No Lung CT models found in models_checkpoints/lung_ct.")
            return

        model_key = st.selectbox("Select model", available_models)

        if st.button("Analyze Lung CT"):
            with st.spinner("Running inference..."):
                result = lung_service.predict_with_gradcam(img, model_key)

            col_pred, col_cam = st.columns(2)

            with col_pred:
                st.subheader("Prediction")
                st.write(f"**Model:** {result['model_name']}")
                st.write(
                    f"**Class:** {result['pred_class']} "
                    f"(confidence {result['confidence']:.3f})"
                )
                st.json(result["probabilities"])

            with col_cam:
                st.subheader("Grad-CAM Explanation")
                overlay = overlay_gradcam_on_image(img, result["gradcam"])
                st.image(overlay, use_column_width=True)

            # log
            log_prediction(
                LOG_PATH,
                modality="lung_ct",
                model_name=result["model_name"],
                result=result,
            )

    # ----------------------------------------------------------------
    # Brain MRI
    # ----------------------------------------------------------------
    elif modality == "Brain MRI":
        available_models = brain_service.available_models()
        if not available_models:
            st.error("No Brain MRI models found in models_checkpoints/brain_mri.")
            return

        model_key = st.selectbox("Select model", available_models)

        if st.button("Analyze Brain MRI"):
            with st.spinner("Running inference..."):
                result = brain_service.predict_with_gradcam(img, model_key)

            col_pred, col_cam = st.columns(2)

            with col_pred:
                st.subheader("Prediction")
                st.write(f"**Model:** {result['model_name']}")
                st.write(
                    f"**Class:** {result['pred_class']} "
                    f"(confidence {result['confidence']:.3f})"
                )
                st.json(result["probabilities"])

            with col_cam:
                st.subheader("Grad-CAM Explanation")
                overlay = overlay_gradcam_on_image(img, result["gradcam"])
                st.image(overlay, use_column_width=True)

            # log
            log_prediction(
                LOG_PATH,
                modality="brain_mri",
                model_name=result["model_name"],
                result=result,
            )

    # ----------------------------------------------------------------
    # SkinBench (L1 → L2 → L3)
    # ----------------------------------------------------------------
    else:  # Skin Lesion
        st.markdown(
            """
            **SkinBench pipeline:**  
            L1 – Normal vs Abnormal →  
            L2 – 8 abnormal disease classes →  
            L3 – Subclasses for Eczema / Fungal / Pox.
            """
        )

        tau = st.slider(
            "L1 Normal threshold τ",
            min_value=0.5,
            max_value=0.95,
            value=0.70,
            step=0.01,
        )

        if st.button("Analyze Skin Lesion"):
            with st.spinner("Running multilayer SkinBench pipeline..."):
                outputs = skin_service.predict_full(img, tau=float(tau), with_gradcam=True)

            # L1 always present
            l1 = outputs["L1"]
            l2 = outputs["L2"]
            l3 = outputs["L3"]

            cols = st.columns(3)

            # ---------------- L1 ----------------
            with cols[0]:
                st.subheader(f"L1 – {l1['pred_class']}")
                st.write(f"Confidence: {l1['confidence']:.3f}")
                st.write(f"τ (Normal threshold): {l1['threshold_tau']:.2f}")
                st.json(l1["probabilities"])
                if "gradcam" in l1:
                    overlay = overlay_gradcam_on_image(img, l1["gradcam"])
                    st.image(overlay, caption="L1 Grad-CAM", use_container_width=True)

                log_prediction(
                    LOG_PATH,
                    modality="skinbench",
                    model_name="SkinBench_L1",
                    result=l1,
                    level="L1",
                )

            # ---------------- L2 ----------------
            if l2 is not None:
                with cols[1]:
                    st.subheader(f"L2 – {l2['pred_class']}")
                    st.write(f"Confidence: {l2['confidence']:.3f}")
                    st.json(l2["probabilities"])
                    if "gradcam" in l2:
                        overlay = overlay_gradcam_on_image(img, l2["gradcam"])
                        st.image(overlay, caption="L2 Grad-CAM", use_container_width=True)

                    log_prediction(
                        LOG_PATH,
                        modality="skinbench",
                        model_name="SkinBench_L2",
                        result=l2,
                        level="L2",
                    )

            # ---------------- L3 ----------------
            if l3 is not None:
                with cols[2]:
                    st.subheader(f"L3 – {l3['pred_class']}")
                    st.write(f"Parent class (L2): {l3['parent_l2_class']}")
                    st.write(f"Confidence: {l3['confidence']:.3f}")
                    st.json(l3["probabilities"])
                    if "gradcam" in l3:
                        overlay = overlay_gradcam_on_image(img, l3["gradcam"])
                        st.image(overlay, caption="L3 Grad-CAM", use_container_width=True)

                    log_prediction(
                        LOG_PATH,
                        modality="skinbench",
                        model_name="SkinBench_L3",
                        result=l3,
                        level="L3",
                    )

            if l2 is None:
                st.info("Prediction is Normal at L1, so L2 and L3 were not executed.")


if __name__ == "__main__":
    main()
