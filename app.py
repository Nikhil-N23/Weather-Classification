import streamlit as st
import numpy as np
from PIL import Image
import predict
import pandas as pd

st.set_page_config(
    page_title="Advanced Weather Classifier",
    page_icon="🌤️",
    layout="wide"
)

# Custom CSS for premium styling
st.markdown("""
<style>
    .main {
        background-color: #0d1117;
        color: #c9d1d9;
    }
    .stApp {
        background-image: radial-gradient(circle at 10% 20%, rgb(40, 44, 52) 0%, rgb(17, 17, 24) 90%);
        color: white;
    }
    .title {
        font-family: 'Inter', sans-serif;
        font-size: 3rem;
        font-weight: 800;
        text-align: center;
        background: -webkit-linear-gradient(45deg, #FF6B6B, #4ECDC4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 20px;
    }
    .subtitle {
        text-align: center;
        color: #8b9eb0;
        font-size: 1.2rem;
        margin-bottom: 50px;
    }
    .prediction-box {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 15px;
        padding: 30px;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.2);
        text-align: center;
        margin-top: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        transition: transform 0.3s ease;
    }
    .prediction-box:hover {
        transform: translateY(-5px);
    }
    .pred-title {
        font-size: 1.5rem;
        color: #8b9eb0;
    }
    .pred-result {
        font-size: 3.5rem;
        font-weight: 800;
        color: #4ECDC4;
        margin: 10px 0;
        text-transform: uppercase;
        letter-spacing: 2px;
    }
    .pred-confidence {
        font-size: 1.2rem;
        color: #FF6B6B;
    }
    
    /* Make file uploader look nicer */
    .stFileUploader > div {
        background-color: rgba(255,255,255,0.05);
        border-radius: 10px;
        padding: 20px;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="title">AI Weather Detection</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Upload a sky or landscape image to identify the weather pattern using an advanced Transfer Learning Neural Network.</div>', unsafe_allow_html=True)

col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.markdown("### Image Upload")
    uploaded_file = st.file_uploader("Choose a weather image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption='Uploaded Image', use_column_width=True)

with col2:
    if uploaded_file is not None:
        st.markdown("### Neural Network Analysis")
        
        # Save temp image for predict module compatibility
        temp_path = "temp_upload.jpg"
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        with st.spinner('Running deep learning inferences...'):
            try:
                # Load model optimally through predict file
                model = predict.load_weather_model()
                
                if model is None:
                    st.error("Model not found! Please train the model using train.py first.")
                else:
                    results = predict.predict_weather(temp_path, model=model)
                    
                    st.markdown(f"""
                    <div class="prediction-box">
                        <div class="pred-title">Detected Weather</div>
                        <div class="pred-result">{results['label']}</div>
                        <div class="pred-confidence">{results['confidence']*100:.1f}% Confidence</div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    st.markdown("<br><br>", unsafe_allow_html=True)
                    st.markdown("#### Probability Distribution")
                    
                    # Probability Bar chart
                    probs = results['detailed_probs']
                    df = pd.DataFrame(list(probs.items()), columns=['Weather', 'Probability'])
                    df['Probability'] = df['Probability'] * 100
                    st.bar_chart(df.set_index('Weather'))
                    
            except Exception as e:
                st.error(f"Analysis Failed: {e}")
    else:
        st.info("👈 Awaiting image upload to begin analysis...")
