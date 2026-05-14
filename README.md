# Advanced Weather Classification System 🌦️

This advanced deep learning project classifies images into one of 4 weather categories: **cloudy**, **rain**, **shine**, and **sunrise**. 
It utilizes **Transfer Learning via MobileNetV2** for state-of-the-art accuracy, complete with advanced training callbacks, an evaluation script, and a beautiful full-stack **Streamlit Web Application**.

## Key Upgrades
🚀 **Transfer Learning Architecture**: Uses `MobileNetV2` to extract high-level features, achieving much higher accuracy in fewer epochs than standard CNNs.
📈 **Advanced Training Mechanics**: Includes `EarlyStopping`, `ModelCheckpoint`, and `ReduceLROnPlateau` for optimal model convergence.
📊 **Detailed Evaluations**: Run `evaluate.py` to output full scikit-learn classification reports and seaborn confusion matrices.
🌐 **Streamlit Web UI**: An interactive, beautifully styled browser interface to upload and analyze your own images dynamically.

## Setup Instructions

1. Ensure your virtual environment is activated.
2. Install dependencies:
```bash
pip install -r requirements.txt
```
*(Optional) If any new dependencies are required, they have been appended to this file!*

## Workflow

### 1. Training the Neural Network
Ensure your dataset is stored properly inside the `dataset` folder as documented previously. Then run:
```bash
python train.py
```
*Because we use `tf.keras.utils.image_dataset_from_directory` and Transfer Learning, training should be very stable. The script generates an optimized model file: `weather_model_advanced.keras`.*

### 2. Evaluating the Model
To benchmark the model's performance on the validation set, run:
```bash
python evaluate.py
```
*This will print precision, recall, and f1-score metrics directly to the console, and save a generated `confusion_matrix.png` graphic to your folder.*

### 3. Web UI Prediction (Recommended)
To launch the beautiful, interactive Streamlit frontend application:
```bash
streamlit run app.py
```
*This will open a locally hosted web app where you can easily drag-and-drop weather images for instant predictions with confidence bar-charts.*

### 4. CLI Prediction
```bash
python predict.py test.jpg
```
