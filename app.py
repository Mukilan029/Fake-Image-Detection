"""Inspect JPEG recompression differences, optionally scoring them with VGG16."""

from io import BytesIO
import os
from pathlib import Path

from PIL import Image, ImageChops, ImageEnhance


def difference_map(image, quality=90):
    """Use the original pixels as the baseline, exactly as prepare.py does."""
    buffer = BytesIO()
    image.save(buffer, "JPEG", quality=quality)
    buffer.seek(0)
    with Image.open(buffer) as compressed:
        difference = ImageChops.difference(image, compressed)
    peak = max(high for _, high in difference.getextrema())
    if peak == 0:
        return difference
    return ImageEnhance.Brightness(difference).enhance(255 / peak)


def read_upload(upload):
    with Image.open(upload, formats=["JPEG", "PNG"]) as source:
        return source.convert("RGB")


def load_classifier(path):
    # Keep the comparison view usable without the training environment.
    from tensorflow.keras.applications import VGG16
    from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
    from tensorflow.keras.models import Sequential

    model = Sequential([
        VGG16(weights=None, include_top=False, input_shape=(224, 224, 3)),
        GlobalAveragePooling2D(),
        Dense(256, activation="relu"),
        Dropout(0.5),
        Dense(2, activation="softmax"),
    ])
    model.load_weights(str(path))
    return model


def main():
    import streamlit as st

    st.set_page_config(page_title="Image inspection", layout="wide")
    st.markdown("""<style>
    .block-container{max-width:1060px;padding-top:4rem}
    h1{font-family:Georgia,serif;letter-spacing:-.04em}
    [data-testid="stFileUploaderDropzone"]{border:1px dashed #809991;border-radius:6px;padding:1.4rem}
    [data-testid="stImage"] img{border-radius:4px}
    </style>""", unsafe_allow_html=True)
    st.caption("IMAGE LAB    /    JPEG COMPRESSION")
    st.title("Inspect an image")
    st.write("Compare the original with a JPEG saved at quality 90. Brighter areas changed more.")

    default = Path(__file__).parent / "models" / "fake_image_detector_finetuned.h5"
    model_path = Path(os.getenv("IMAGE_MODEL_PATH") or default)
    if not model_path.is_file():
        st.caption("Comparison only · Add compatible weights to see model scores.")

    upload = st.file_uploader("Upload a JPEG or PNG", type=["jpg", "jpeg", "png"])
    if upload is None:
        return
    try:
        image = read_upload(upload)
        differences = difference_map(image)
    except (OSError, ValueError, Image.DecompressionBombError):
        st.error("Could not open this image. Try a smaller JPEG or PNG.")
        return

    left, right = st.columns(2)
    left.image(image, caption="Original image", width="stretch")
    right.image(differences, caption="Recompression differences", width="stretch")
    st.caption("Texture, sharp edges and earlier edits can all affect this map.")

    if not model_path.is_file():
        return

    import numpy as np

    try:
        model = st.cache_resource(load_classifier)(model_path)
        inputs = np.asarray(differences.resize((224, 224)), dtype=np.float32) / 255
        # The training folders are sorted alphabetically: fake, real.
        fake, real = model.predict(inputs[None, ...], verbose=0)[0]
    except (ImportError, OSError, ValueError, RuntimeError):
        st.warning("Scores unavailable. Check TensorFlow and the VGG16 weights file.")
        return

    st.divider()
    st.subheader("Model scores")
    left, right = st.columns(2)
    left.metric("Unaltered", f"{real:.1%}")
    right.metric("Manipulated", f"{fake:.1%}")
    st.progress(float(np.clip(fake, 0, 1)), text="Manipulation score")
    st.info("Compression and resizing can affect these scores. Check the original source before drawing conclusions.")


if __name__ == "__main__":
    main()
