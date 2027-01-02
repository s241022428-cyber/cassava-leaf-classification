import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

MODEL_PATH = Path(__file__).parent / "models" / "deploy_efficientnetb0.keras"
SHORT = ["CBB", "CBSD", "CGM", "CMD", "Healthy"]
CLASSES = [
    "Cassava Bacterial Blight (CBB)",
    "Cassava Brown Streak Disease (CBSD)",
    "Cassava Green Mottle (CGM)",
    "Cassava Mosaic Disease (CMD)",
    "Healthy",
]
SIGNS = [
    "Angular water-soaked spots, browning and wilting.",
    "Yellowing along the veins; brown streaks on stems.",
    "Yellow speckles or mottling, some leaf distortion.",
    "Yellow-green mosaic pattern; twisted, smaller leaves.",
    "Even green colour and normal leaf shape.",
]
LOW_CONFIDENCE = 0.60

st.set_page_config(page_title="Cassava Leaf Disease Detector", page_icon="🌿", layout="wide")


@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    infer = tf.function(lambda x: model(x, training=False))
    infer(tf.zeros((1, 224, 224, 3), tf.uint8))  # warm-up
    return infer


def preprocess(image):
    # same as training: resize to 224x224, uint8
    x = tf.image.resize(np.array(image), (224, 224))
    return tf.cast(x, tf.uint8)[None, ...]


st.markdown(
    """
    <div style="background:linear-gradient(120deg,#1B5E20,#66BB6A);padding:28px 32px;
                border-radius:16px;margin-bottom:20px">
      <div style="color:#fff;font-size:2.2rem;font-weight:700">🌿 Cassava Leaf Disease Detector</div>
      <div style="color:#E8F5E9;font-size:1.05rem">
        Upload or capture a leaf photo to get an instant prediction.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("About the model")
    st.write("**EfficientNetB0** with transfer learning")
    st.metric("Test accuracy", "78.5%")
    st.metric("Macro F1-score", "0.680")
    st.caption("Measured on 3,210 unseen test images.")
    st.header("Photo tips")
    st.markdown("- Use good daylight\n- Keep the leaf in focus\n- Fill the frame with the leaf")

left, right = st.columns(2, gap="large")

with left:
    with st.container(border=True):
        st.subheader("1. Add a photo")
        source = st.radio("Input source", ["Upload image", "Camera"], horizontal=True)
        if source == "Upload image":
            file = st.file_uploader("Image file", type=["jpg", "jpeg", "png"])
        else:
            file = st.camera_input("Take a photo")

        image = None
        if file is not None:
            try:
                image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
            except Exception:
                st.error("This file could not be read as an image. Please try another JPG or PNG.")
            if image is not None and min(image.size) < 100:
                st.error("Image is too small. Use a photo of at least 100 x 100 pixels.")
                image = None
        if image is not None:
            st.image(image, caption="Input image", width="stretch")

with right:
    with st.container(border=True):
        st.subheader("2. Result")
        if image is None:
            st.info("Your prediction will appear here after you add a photo.")
        else:
            infer = load_model()
            x = preprocess(image)
            start = time.perf_counter()
            probs = infer(x).numpy()[0]
            elapsed_ms = (time.perf_counter() - start) * 1000
            best = int(probs.argmax())

            if probs[best] < LOW_CONFIDENCE:
                st.error("**Uncertain result.** This may not be a clear cassava leaf photo. "
                         f"Closest match: {CLASSES[best]}.")
            else:
                show = st.success if SHORT[best] == "Healthy" else st.warning
                show(f"**Prediction: {CLASSES[best]}**")
            col1, col2 = st.columns(2)
            col1.metric("Confidence", f"{probs[best]:.1%}")
            col2.metric("Inference time", f"{elapsed_ms:.0f} ms")
            if probs[best] < LOW_CONFIDENCE:
                st.caption("Try a clearer, closer photo of a single cassava leaf.")

            st.write("**Probability for each class**")
            st.bar_chart(pd.DataFrame({"Probability": probs}, index=SHORT),
                         horizontal=True, color="#2E7D32")

st.subheader("Disease guide")
for column, name, sign in zip(st.columns(5), SHORT, SIGNS):
    with column.container(border=True, height=170):
        st.markdown(f"**{name}**")
        st.caption(sign)

st.caption("For educational use. The model only knows these five classes and will "
           "still give an answer for images that are not cassava leaves.")
