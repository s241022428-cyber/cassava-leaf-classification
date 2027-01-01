import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

MODEL_PATH = Path(__file__).parent / "models" / "deploy_efficientnetb0.keras"
CLASSES = [
    "Cassava Bacterial Blight (CBB)",
    "Cassava Brown Streak Disease (CBSD)",
    "Cassava Green Mottle (CGM)",
    "Cassava Mosaic Disease (CMD)",
    "Healthy",
]
LOW_CONFIDENCE = 0.60

st.set_page_config(page_title="Cassava Leaf Disease Detector", page_icon="🌿")


@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    infer = tf.function(lambda x: model(x, training=False))
    infer(tf.zeros((1, 224, 224, 3), tf.uint8))  # warm-up
    return infer


def preprocess(image):
    # sama macam training: resize 224x224, uint8
    x = tf.image.resize(np.array(image), (224, 224))
    return tf.cast(x, tf.uint8)[None, ...]


st.title("🌿 Cassava Leaf Disease Detector")
st.write("Upload or capture a photo of a cassava leaf. Model: EfficientNetB0.")

source = st.radio("Input source", ["Upload image", "Camera"], horizontal=True)
if source == "Upload image":
    file = st.file_uploader("Image file", type=["jpg", "jpeg", "png"])
else:
    file = st.camera_input("Take a photo")

if file is None:
    st.info("Waiting for an image.")
    st.stop()

try:
    image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
except Exception:
    st.error("This file could not be read as an image. Please try another JPG or PNG.")
    st.stop()

if min(image.size) < 100:
    st.error("Image is too small. Use a photo of at least 100 x 100 pixels.")
    st.stop()

st.image(image, caption="Input image", width=400)

infer = load_model()
x = preprocess(image)
start = time.perf_counter()
probs = infer(x).numpy()[0]
elapsed_ms = (time.perf_counter() - start) * 1000

best = int(probs.argmax())
st.subheader(f"Prediction: {CLASSES[best]}")
col1, col2 = st.columns(2)
col1.metric("Confidence", f"{probs[best]:.1%}")
col2.metric("Inference time", f"{elapsed_ms:.0f} ms")

if probs[best] < LOW_CONFIDENCE:
    st.warning("Low confidence. Try a clearer, closer photo of a single leaf.")

st.write("**Probability for each class**")
st.bar_chart(pd.DataFrame({"Probability": probs}, index=CLASSES), horizontal=True)
st.caption("For educational use. The model only knows these five classes and will "
           "still give an answer for images that are not cassava leaves.")
