import tensorflow as tf
from tensorflow.keras import layers, models
import os
import numpy as np
import matplotlib.pyplot as plt
import pickle

TRAIN_DIR = r"dataset\plant_village\train"
VAL_DIR = r"dataset\plant_village\val"
TEST_DIR = r"dataset\plant_village\test"
RESULTS_DIR = "Leaf_Disease_Results"

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 30
SEED = 42

print("="*80)
print("TOMATO LEAF DISEASE DETECTION - TRAINING PIPELINE")
print("="*80)

# LOAD DATASETS
print("[1/5] Loading datasets...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR, seed=SEED, image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode='int')

val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR, seed=SEED, image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode='int')

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR, seed=SEED, image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode='int')

class_names = train_ds.class_names
num_classes = len(class_names)

print(f"✓ Loaded {num_classes} classes: {', '.join(class_names)}")
print(f"  Training: ~{tf.data.experimental.cardinality(train_ds).numpy() * BATCH_SIZE} images")
print(f"  Validation: ~{tf.data.experimental.cardinality(val_ds).numpy() * BATCH_SIZE} images")
print(f"  Test: ~{tf.data.experimental.cardinality(test_ds).numpy() * BATCH_SIZE} images\n")

# Optimize performance
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.shuffle(1000).prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)
test_ds = test_ds.prefetch(AUTOTUNE)

print("[2/5] Setting up data augmentation...")

# Random transformations to increase dataset diversity
data_augmentation = models.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
    layers.RandomContrast(0.1),
], name="data_augmentation")

print("[3/5] Building CNN model...")

def make_model(input_shape, num_classes):
    inputs = layers.Input(shape=input_shape)
    
    # Data augmentation (only active during training)
    x = data_augmentation(inputs)
    x = layers.Rescaling(1./255)(x)
    
    # Conv Block 1: 32 filters
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(0.25)(x)
    
    # Conv Block 2: 64 filters
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(0.30)(x)
    
    # Conv Block 3: 128 filters
    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(0.40)(x)
    
    # Dense layers
    x = layers.Flatten()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.50)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    
    return models.Model(inputs, outputs)

# Create and compile model
model = make_model(IMG_SIZE + (3,), num_classes)
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()
print()


# TRAIN MODEL
print(f"[4/5] Training model ({EPOCHS} epochs)...")

# Callbacks for better training
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy", patience=5, restore_best_weights=True, verbose=1),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.3, patience=3, verbose=1)
]

# Train the model
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=2
)

print("\n Training completed!\n")

# EVALUATE AND SAVE
print("[5/5] Evaluating and saving results...")

# Test evaluation
test_loss, test_acc = model.evaluate(test_ds, verbose=0)

# Get best metrics
best_val_acc = max(history.history['val_accuracy'])
best_epoch = history.history['val_accuracy'].index(best_val_acc) + 1
final_train_acc = history.history['accuracy'][-1]

# Create results directory
os.makedirs(RESULTS_DIR, exist_ok=True)

# Save model
model_path = os.path.join(RESULTS_DIR, "best_leaf_disease_model.keras")
model.save(model_path)

# Save class labels
np.save(os.path.join(RESULTS_DIR, "class_labels.npy"), class_names)

# Save training history
with open(os.path.join(RESULTS_DIR, "training_history.pkl"), 'wb') as f:
    pickle.dump(history.history, f)

# Generate and save training curves
plt.figure(figsize=(14, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training', marker='o')
plt.plot(history.history['val_accuracy'], label='Validation', marker='o')
plt.title('Model Accuracy', fontsize=14, fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training', marker='o')
plt.plot(history.history['val_loss'], label='Validation', marker='o')
plt.title('Model Loss', fontsize=14, fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "training_curves.png"), dpi=300, bbox_inches='tight')
plt.close()

print(f"All results saved to '{RESULTS_DIR}/' folder")

# Final summary
print("\n" + "="*80)
print("TRAINING COMPLETED SUCCESSFULLY!")
print("="*80)
print("RESULTS:")
print(f"  Training Accuracy:   {final_train_acc*100:.2f}%")
print(f"  Validation Accuracy: {best_val_acc*100:.2f}% (Best at epoch {best_epoch})")
print(f"  Test Accuracy:       {test_acc*100:.2f}%")
print(f"  Model saved as:      {model_path}")
print("="*80)
