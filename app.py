"""Streamlit demo for the educational HAM10000 image classifier."""
from pathlib import Path

import streamlit as st
import torch
from PIL import Image

from dataset import make_transforms
from model import CLASS_NAMES, build_model
from predict import load_model, predict_image

st.set_page_config(page_title="Skin Lesion Classifier", page_icon="🔬", layout="centered")
st.title("Skin Lesion Image Classifier")
st.warning("Educational research demo only. This tool cannot diagnose or rule out skin cancer. "
           "Please consult a qualified dermatologist for any concerning lesion.")

checkpoint_path = Path("artifacts/best_model.pt")
if not checkpoint_path.is_file():
    st.info("No trained model found. Download HAM10000, follow the README training steps, "
            "and generate artifacts/best_model.pt first.")
    st.stop()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
@st.cache_resource
def get_model(path, device_name):
    return load_model(path, torch.device(device_name))

model, classes = get_model(str(checkpoint_path), str(device))
uploaded = st.file_uploader("Upload a dermoscopic image", type=["jpg", "jpeg", "png"])
if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)
    if st.button("Run model"):
        results = predict_image(image, model, classes, device)
        st.subheader("Model scores (not clinical probabilities)")
        for label, score in results:
            st.write(f"{label}: {score:.1%}")
            st.progress(float(score))
        st.caption("Scores reflect this model's output on this dataset, not an individual's cancer risk.")
