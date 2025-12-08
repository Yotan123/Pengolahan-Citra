import streamlit as st
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from PIL import Image


@st.cache_resource
def load_unet_model():
    model = load_model("unet_bccd_model_fast.h5", compile=False)
    return model

model = load_unet_model()

st.title("🧬 U-Net Image Segmentation App")
st.write("Upload gambar lalu model akan memprediksi mask segmentasi.")


uploaded_file = st.file_uploader("Upload Gambar:", type=["jpg", "jpeg", "png"])

if uploaded_file:
    # Baca gambar
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Gambar Asli", use_column_width=True)

    # Preprocessing
    img_resized = image.resize((128, 128))  # ukuran U-Net kamu
    img_array = np.array(img_resized) / 255.0
    img_input = img_array.reshape(1, 128, 128, 3)

    # PREDIKSI
    with st.spinner("Sedang memproses..."):
        pred = model.predict(img_input)[0]
        pred_mask = (pred > 0.5).astype(np.uint8) * 255

    # TAMPILKAN HASIL
    st.subheader("Hasil Segmentasi (Mask)")
    st.image(pred_mask, caption="Mask Prediksi", use_column_width=True)

    # Overlay mask ke gambar asli
    overlay = cv2.resize(np.array(image), (128, 128))
    mask_color = cv2.applyColorMap(pred_mask[:, :, 0], cv2.COLORMAP_JET)
    blended = cv2.addWeighted(overlay, 0.7, mask_color, 0.3, 0)

    st.subheader("Gambar + Mask Overlay")
    st.image(blended, caption="Overlay", use_column_width=True)
