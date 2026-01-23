import os
import numpy as np
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from PIL import Image

app = Flask(__name__)

# Define paths for model and class labels
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'Leaf_Disease_Results', 'best_leaf_disease_model.keras')
LABELS_PATH = os.path.join(os.path.dirname(__file__), 'Leaf_Disease_Results', 'class_labels.npy')

# Load trained model and class labels at startup
model = load_model(MODEL_PATH)
class_labels = np.load(LABELS_PATH, allow_pickle=True)


def predict_disease(img_path):
    img = Image.open(img_path).convert('RGB')
    img = img.resize((128, 128))  # Model expects 128x128 images
    
    # Convert to array - keep values 0-255 (model has Rescaling layer)
    x = np.array(img, dtype=np.float32)
    x = np.expand_dims(x, axis=0)
    
    # Get prediction with training=False to disable data augmentation
    preds = model(x, training=False).numpy()
    
    # Extract predicted class and confidence
    idx = np.argmax(preds[0])
    confidence = float(np.max(preds[0]))
    
    return class_labels[idx], confidence

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    confidence = None
    error = None
    
    if request.method == 'POST':
        if 'file' not in request.files or request.files['file'].filename == '':
            error = 'Please select an image file'
        else:
            file = request.files['file']
            try:
                # Save uploaded file temporarily
                os.makedirs('uploads', exist_ok=True)
                filepath = os.path.join('uploads', file.filename)
                file.save(filepath)
                
                # Get prediction from model
                label, conf = predict_disease(filepath)
                prediction = label.replace('_', ' ').title()
                confidence = f"{conf*100:.2f}%"
                
                # Clean up temporary file
                os.remove(filepath)
                
            except Exception as e:
                error = f"Error: {str(e)}"
    
    return render_template('index.html', 
                         prediction=prediction, 
                         confidence=confidence,
                         error=error)


if __name__ == '__main__':
    app.run(debug=True)
