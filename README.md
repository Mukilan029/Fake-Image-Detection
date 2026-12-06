![Image Lab — Image inspection](./cover.svg)

Save the same photo twice at different JPEG quality settings and compare the maps. Even a photo that has never been retouched can light up around text, hair or the edges of buildings.

> **Model required.** The trained weights are missing from this repository. The app needs a compatible `fake_image_detector_finetuned.h5` file to classify images.

## Start the viewer

Place the weights under `models/` at the project root or set `IMAGE_MODEL_PATH` to their location. From a Python virtual environment, run

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Why the two images look different

The left pane shows the input. The right pane highlights compression differences after saving at JPEG quality 90. Strong edges, textures and repeated compression can all create bright regions in an unedited photo.

The VGG16 classifier reads a 224 × 224 version of the difference map. Its two scores describe how closely the image matches the training labels. Check the original file and its provenance before drawing conclusions.

[Prepare data](prepare.py) · [Train](train_full.py) · [Inspect](app.py) · [Test](test_model.py)

The training scripts use local paths. Update them to match your dataset and output directory before training.
