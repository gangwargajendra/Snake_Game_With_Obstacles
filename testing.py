import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model

TEST_DIR = r"dataset\plant_village\test"
RESULTS_DIR = "Leaf_Disease_Results"

# Configuration
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
SEED = 42

print("Loading model...")

# Load trained model and class labels
model = load_model(os.path.join(RESULTS_DIR, 'best_leaf_disease_model.keras'))
class_labels = np.load(os.path.join(RESULTS_DIR, 'class_labels.npy'), allow_pickle=True)
print("Model loaded\n")

print("Loading test dataset...")
# Load test dataset (shuffle=False to maintain order for per-class analysis)
test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='int',
    shuffle=False
)
print("Test dataset loaded\n")

print("Evaluating model...")
# Calculate overall test accuracy
# Important: Use training=False to disable data augmentation during inference
test_loss = 0
test_accuracy = 0
total_batches = 0

for images, labels in test_ds:
    preds = model(images, training=False) 
    loss = tf.keras.losses.sparse_categorical_crossentropy(labels, preds)
    accuracy = tf.keras.metrics.sparse_categorical_accuracy(labels, preds)
    
    test_loss += tf.reduce_mean(loss).numpy()
    test_accuracy += tf.reduce_mean(accuracy).numpy()
    total_batches += 1

test_loss /= total_batches
test_accuracy /= total_batches

print(f"\nTest Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy*100:.2f}%\n")

# Generate predictions for per-class accuracy breakdown
all_predictions = []
for images, _ in test_ds:
    preds = model(images, training=False).numpy()
    all_predictions.append(preds)

predictions = np.concatenate(all_predictions, axis=0)
predicted_classes = np.argmax(predictions, axis=1)

# Get true labels from dataset
true_labels = []
for images, labels in test_ds:
    true_labels.extend(labels.numpy())
true_labels = np.array(true_labels)

# Show accuracy for each disease class
print("Per-Class Accuracy:")
for i, class_name in enumerate(class_labels):
    class_mask = true_labels == i
    if np.sum(class_mask) > 0:
        class_acc = np.mean(predicted_classes[class_mask] == true_labels[class_mask])
        print(f"  {class_name:35s}: {class_acc*100:6.2f}% ({np.sum(class_mask)} images)")
