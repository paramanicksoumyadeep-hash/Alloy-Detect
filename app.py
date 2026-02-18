import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

IMG_SIZE = 256

# Load models
classifier = tf.keras.models.load_model("model/defect_classifier.h5")
restorer = tf.keras.models.load_model(
    "model/restoration_autoencoder.keras",
    compile=False
)


CLASS_NAMES = ["Normal", "Crack", "Corrosion", "Scratch"]

st.set_page_config(page_title="Alloy Defect Detection & Restoration")
st.title("🧠 Material Alloy Detect & Restore (CNN)")

uploaded_file = st.file_uploader("Upload Alloy Image", type=["jpg","png","jpeg"])

def preprocess(image):
    img = image.resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img) / 255.0
    return np.expand_dims(arr, axis=0)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Original Image", width="stretch")

    input_img = preprocess(image)

    # --- Defect Prediction ---
    preds = classifier.predict(input_img)
    class_idx = np.argmax(preds)
    confidence = np.max(preds)

    st.subheader("🔎 Detection Result")
    st.write(f"**Type:** {CLASS_NAMES[class_idx]}")
   

    # --- Restoration ---
    restored = restorer.predict(input_img)[0]
    restored_img = (restored * 255).astype(np.uint8)

    st.subheader("🛠️ Restored Image")
    st.image(restored_img, width="stretch")
