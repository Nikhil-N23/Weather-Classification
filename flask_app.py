import os
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
import predict

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'temp_uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load model once at startup
try:
    weather_model = predict.load_weather_model()
except Exception as e:
    print(f"Failed to load model: {e}")
    weather_model = None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict_endpoint():
    if weather_model is None:
        return jsonify({'error': 'Model not loaded. Please ensure the model file exists.'}), 500
        
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
        
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
        
    if file:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        try:
            results = predict.predict_weather(filepath, model=weather_model)
            # Remove the image array from results to avoid JSON serialization issues
            if 'image' in results:
                del results['image']
            
            # Clean up uploaded file
            os.remove(filepath)
            
            return jsonify(results)
        except Exception as e:
            if os.path.exists(filepath):
                os.remove(filepath)
            return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
