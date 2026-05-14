import os
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

MODEL_PATH = 'weather_model_advanced.keras'
TEST_DIR = os.path.join('dataset', 'test')
IMG_WIDTH, IMG_HEIGHT = 224, 224
BATCH_SIZE = 32

def main():
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model '{MODEL_PATH}' not found. Run train.py first to train the advanced model.")
        return

    print(f"Loading '{MODEL_PATH}'...")
    model = tf.keras.models.load_model(MODEL_PATH)

    print("Loading test dataset...")
    test_dataset = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR,
        shuffle=False,  # Important: keep False so true labels align with predictions
        batch_size=BATCH_SIZE,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        label_mode='categorical'
    )

    class_names = test_dataset.class_names
    
    print("Evaluating model on test dataset...")
    loss, accuracy = model.evaluate(test_dataset)
    print(f"\n========================================")
    print(f"Test Accuracy: {accuracy * 100:.2f}%")
    print(f"Test Loss: {loss:.4f}")
    print(f"========================================\n")

    print("Generating predictions for detailed metrics...")
    predictions = model.predict(test_dataset)
    y_pred = np.argmax(predictions, axis=1)
    
    # Get true categorical labels
    y_true = np.concatenate([y for x, y in test_dataset], axis=0)
    y_true_labels = np.argmax(y_true, axis=1)

    print("\nClassification Report:")
    print(classification_report(y_true_labels, y_pred, target_names=class_names))

    print("\nGenerating Confusion Matrix...")
    cm = confusion_matrix(y_true_labels, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix - Advanced Weather Model')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    cm_path = 'confusion_matrix.png'
    plt.savefig(cm_path)
    print(f"Confusion matrix visualizations successfully saved to {cm_path}")

if __name__ == "__main__":
    main()
