# 🍅 Tomato Leaf Disease Detection

A compact, production-ready project that trains a CNN to classify tomato leaf images into 10 disease categories (plus healthy). Includes a training pipeline, evaluation scripts, and a small Flask app for uploading images and getting predictions.

**Dataset**
- Primary dataset: [Dataset of Tomato Leaves (Kaggle)](https://www.kaggle.com/datasets/sunilgautam/dataset-of-tomato-leaves)

---

**Quick Results (from training log)**
- Training accuracy: 93.91%
- Best validation accuracy: 92.52% (epoch 27)
- Test accuracy: 92.79%

---

**Training Curves**
If available in the results folder, the training curves are shown here:

![Training Curves](Leaf_Disease_Results/training_curves.png)

If the image is missing, regenerate it by running:

```bash
python plotting_graphs.py
```

(Ensure `Leaf_Disease_Results/training_history.pkl` exists or re-run training.)

---

## Project Structure

- [app.py](app.py) — Flask web app for single-image upload and prediction
- [Leaf_disease_classifier.py](Leaf_disease_classifier.py) — training script (builds model, trains, saves results)
- [testing.py](testing.py) — evaluation script for the test split and per-class accuracy
- [plotting_graphs.py](plotting_graphs.py) — regenerate training curves from saved history
- [templates/index.html](templates/index.html) — simple web UI template
- [Leaf_Disease_Results](Leaf_Disease_Results/) — model and result artifacts (model files, labels, logs)

---

## Quick Start

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Run the Flask app locally:

```bash
python app.py
```

3. Open a browser at `http://127.0.0.1:5000` and upload a tomato leaf image.

---

## Notes & Tips
- The training pipeline includes a `Rescaling(1./255)` layer. Do not manually divide images by 255 in the Flask app when the model already performs rescaling.
- During inference the model is called with `training=False` to ensure data-augmentation layers are disabled.
- Models saved with the legacy HDF5 format (`.h5`) are present; the native Keras format (`.keras`) is recommended for future saves.

---

## Example Results
Captured from the training log included in `Leaf_Disease_Results/terminal.txt`.

---

## License & Attribution
This project uses images from the Kaggle dataset linked above. Keep data licensing terms in mind when publishing.

---

## Repository
Dummy repo (replace with your real GitHub link): https://github.com/your-username/your-repo-name

---

Made with ❤️ — happy model-building!
