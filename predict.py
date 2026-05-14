import os
import sys
import numpy as np
import cv2
import tensorflow as tf

MODEL_PATH = 'weather_model.h5'
IMG_WIDTH, IMG_HEIGHT = 150, 150

# Made model loading modular to prevent multiple reloads when used in Web Apps
def load_weather_model(model_path=MODEL_PATH):
    if not os.path.exists(model_path):
        return None
    return tf.keras.models.load_model(model_path)

def predict_weather(image_path, model=None):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image '{image_path}' not found.")

    if model is None:
        model = load_weather_model()
        if model is None:
            raise FileNotFoundError(f"Model '{MODEL_PATH}' not found. Run train.py first.")

    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read '{image_path}'. Check file format.")

    # Convert BGR (OpenCV format) to RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Resize to model default dimensions
    img_resized = cv2.resize(img_rgb, (IMG_WIDTH, IMG_HEIGHT))
    
    # Add batch dimension and normalize pixel values to [0, 1]
    img_expanded = np.expand_dims(img_resized, axis=0).astype('float32') / 255.0

    # Predict
    predictions = model.predict(img_expanded)[0]
    
    # Class names map mapping directly what's generated in `train.py`
    class_names = ['cloudy', 'rain', 'shine', 'sunrise']
    
    predicted_idx = np.argmax(predictions)
    confidence = predictions[predicted_idx]
    predicted_label = class_names[predicted_idx]
    
    # Detailed probabilities map
    detailed_probs = {class_names[i]: float(predictions[i]) for i in range(len(class_names))}

    return {
        'label': predicted_label,
        'confidence': float(confidence),
        'detailed_probs': detailed_probs,
        'image': img_rgb
    }

if __name__ == '__main__':
    IMAGE_PATH = 'test.jpg'
    # Fallback to parse from arguments if given
    if len(sys.argv) > 1:
        IMAGE_PATH = sys.argv[1]

    try:
        results = predict_weather(IMAGE_PATH)
        print("========================================")
        print(f"Predicted Class : {results['label'].upper()}")
        print(f"Confidence      : {results['confidence'] * 100:.2f}%")
        print("========================================")
        
        print("\nDetailed Probabilities:")
        for cls_name, prob in results['detailed_probs'].items():
            print(f"{cls_name.capitalize()}: {prob * 100:.2f}%")

        # Display result interactively
        import matplotlib.pyplot as plt
        plt.figure(figsize=(6, 6))
        plt.imshow(results['image'])
        plt.title(f"Prediction: {results['label'].upper()} ({results['confidence'] * 100:.2f}%)")
        plt.axis('off')
        plt.show()

    except Exception as e:
        print(f"Prediction Error: {e}")
