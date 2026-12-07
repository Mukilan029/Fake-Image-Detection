from pathlib import Path
import os
from io import BytesIO
import streamlit as st
import numpy as np
from PIL import Image, ImageChops, ImageEnhance
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.applications import VGG16

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Image inspection", layout="wide")
st.markdown("""<style>
.block-container{max-width:1060px;padding-top:4rem}
h1{font-family:Georgia,serif;letter-spacing:-.04em}
[data-testid="stFileUploaderDropzone"]{border:1px dashed #809991;border-radius:6px;padding:1.4rem}
[data-testid="stImage"] img{border-radius:4px}
</style>""", unsafe_allow_html=True)
st.caption("IMAGE LAB    /    JPEG COMPRESSION")
st.title("Inspect an image")
st.write("Compare an original with its recompression map. Bright areas show where pixels changed most.")


# --- ELA FUNCTION ---
def convert_to_ela_image(path, quality):
    temp_filename = BytesIO()
    image = Image.open(path).convert('RGB')
    image.save(temp_filename, 'JPEG', quality=quality)
    resaved_image = Image.open(temp_filename)
    
    ela_image = ImageChops.difference(image, resaved_image)
    
    extrema = ela_image.getextrema()
    max_diff = max([ex[1] for ex in extrema])
    if max_diff == 0:
        max_diff = 1
    scale = 255.0 / max_diff
    
    ela_image = ImageEnhance.Brightness(ela_image).enhance(scale)
    return ela_image

# Load weights only when available.
@st.cache_resource
def load_my_model():
    model_path = os.getenv("IMAGE_MODEL_PATH", str(Path(__file__).parent / "models" / "fake_image_detector_finetuned.h5"))
    if not Path(model_path).is_file():
        return None
    base_model = VGG16(
        weights=None, 
        include_top=False, 
        input_shape=(224, 224, 3)
    )
    
    # 2. Rebuild the Classifier Head (The crucial fix!)
    # We use GlobalAveragePooling2D because that is what your train code uses.
    model = Sequential([
        base_model,
        GlobalAveragePooling2D(),
        Dense(256, activation="relu"),
        Dropout(0.5),
        Dense(2, activation="softmax")
    ])

    try:
        # We load weights (compile=False makes it safer/faster)
        model.load_weights(model_path)
    except OSError:
        st.error("Cannot load the model. Check IMAGE_MODEL_PATH and the weights file.")
        return None
    except Exception:
        # Fallback: Try loading the full model if weights fail
        try:
             from tensorflow.keras.models import load_model
             model = load_model(model_path, compile=False)
        except Exception:
             st.warning("The weights don’t match this classifier. You can still compare images.")
             return None

    return model

# --- MAIN APP LOGIC ---
model = load_my_model()

if model:
    st.caption("VGG16 loaded   /   JPEG quality 90")
    
else:
    st.caption("Comparison only · Add compatible weights and restart the app to see model scores.")

uploaded_file = st.file_uploader("Upload a JPEG or PNG", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    col1, col2 = st.columns(2)
    
    # Original Image
    try:
        image = Image.open(uploaded_file).convert('RGB')
    except (OSError, ValueError):
        st.error("This file could not be opened. Choose another JPEG or PNG.")
        st.stop()
    with col1:
        st.image(image, caption='Original image', use_column_width=True)
    
    # ELA Process
    temp_path = BytesIO()
    image.save(temp_path, format="JPEG")
    ela_image = convert_to_ela_image(temp_path, 90)
    
    with col2:
        st.image(ela_image, caption='Recompression differences', use_column_width=True)
        
    # Prediction
    if model is not None and ela_image is not None:
        # Resize to 224x224 (Standard for VGG16)
        ela_image = ela_image.resize((224, 224))
        img_array = np.array(ela_image).flatten() / 255.0
        img_array = img_array.reshape(-1, 224, 224, 3)
        
        prediction = model.predict(img_array)
        
        # Note: In flow_from_directory, classes are usually sorted alphabetically.
        # fake = 0, real = 1
        fake_prob = prediction[0][0] * 100
        real_prob = prediction[0][1] * 100
        
        st.divider()
        
        st.subheader("Model scores")
        left, right = st.columns(2)
        left.metric("Unaltered", f"{real_prob:.1f}%")
        right.metric("Manipulated", f"{fake_prob:.1f}%")
        st.progress(float(np.clip(fake_prob / 100, 0, 1)), text="Manipulation score")
        st.info("Compression and resizing can affect these scores. Check the original source before drawing conclusions.")
