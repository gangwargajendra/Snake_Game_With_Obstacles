import pickle
import os
import matplotlib.pyplot as plt

print("="*80)
print("GENERATING TRAINING CURVES FROM SAVED HISTORY")
print("="*80)
print()

# Load saved training history
RESULTS_DIR = "Leaf_Disease_Results"
history_path = os.path.join(RESULTS_DIR, 'training_history.pkl')

if not os.path.exists(history_path):
    print(f"Error: Training history not found at {history_path}")
    exit(1)

print(f"Loading training history from: {history_path}")
with open(history_path, 'rb') as f:
    history = pickle.load(f)

print("Training history loaded successfully")
print()

# Get metrics
epochs = range(1, len(history['accuracy']) + 1)
train_acc = history['accuracy']
val_acc = history['val_accuracy']
train_loss = history['loss']
val_loss = history['val_loss']

print(f"Total epochs trained: {len(epochs)}")
print(f"Best training accuracy: {max(train_acc)*100:.2f}%")
print(f"Best validation accuracy: {max(val_acc)*100:.2f}%")
print()

# Create plots
print("Generating plots...")
plt.figure(figsize=(16, 6))

# Plot 1: Accuracy
plt.subplot(1, 2, 1)
plt.plot(epochs, train_acc, 'b-o', label='Training Accuracy', linewidth=2, markersize=5)
plt.plot(epochs, val_acc, 'r-o', label='Validation Accuracy', linewidth=2, markersize=5)
plt.title('Model Accuracy Over Epochs', fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Epoch', fontsize=13)
plt.ylabel('Accuracy', fontsize=13)
plt.legend(loc='lower right', fontsize=11)
plt.grid(True, alpha=0.3, linestyle='--')
plt.xticks(epochs)

# Plot 2: Loss
plt.subplot(1, 2, 2)
plt.plot(epochs, train_loss, 'b-o', label='Training Loss', linewidth=2, markersize=5)
plt.plot(epochs, val_loss, 'r-o', label='Validation Loss', linewidth=2, markersize=5)
plt.title('Model Loss Over Epochs', fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Epoch', fontsize=13)
plt.ylabel('Loss', fontsize=13)
plt.legend(loc='upper right', fontsize=11)
plt.grid(True, alpha=0.3, linestyle='--')
plt.xticks(epochs)

plt.tight_layout()

# Save the plot
output_path = os.path.join(RESULTS_DIR, 'training_curves.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"Training curves saved to: {output_path}")

# Also save a high-quality version
output_path_hq = os.path.join(RESULTS_DIR, 'training_curves_hq.png')
plt.savefig(output_path_hq, dpi=600, bbox_inches='tight')
print(f"High-quality version saved to: {output_path_hq}")

print()
print("Displaying plot...")
plt.show()
