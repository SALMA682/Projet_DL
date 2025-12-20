import numpy as np
from PIL import Image
import streamlit as st
import base64
from pathlib import Path

# -------------------- Preprocessing -------------------- #
def preprocess_image(image: Image.Image) -> np.ndarray:
    """
    Convert image to RGB, resize, normalize and add batch dimension
    """
    img = image.convert("RGB")  # ✅ RGB
    img = img.resize((224, 224))
    img_array = np.array(img, dtype="float32") / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # shape: (1, 224, 224, 3)
    return img_array

# -------------------- Classification -------------------- #
def classify(image: Image.Image, model, class_names: list) -> tuple:
    """
    Classify an image using the provided model
    """
    img_array = preprocess_image(image)
    predictions = model.predict(img_array, verbose=0)
    
    class_idx = np.argmax(predictions[0])
    confidence = float(predictions[0][class_idx])
    class_name = class_names[class_idx]
    
    return class_name, confidence

# -------------------- Full prediction with all probabilities -------------------- #
def get_prediction_with_confidence(model, image: Image.Image, class_names: list) -> dict:
    img_array = preprocess_image(image)
    predictions = model.predict(img_array, verbose=0)[0]
    return {class_names[i]: float(predictions[i]) for i in range(len(class_names))}

# -------------------- Utilities -------------------- #
def format_confidence(confidence: float, decimals: int = 2) -> str:
    return f"{round(confidence * 100, decimals)}%"

def get_color_for_confidence(confidence: float) -> str:
    if confidence >= 0.9:
        return "#2ecc71"
    elif confidence >= 0.7:
        return "#f39c12"
    else:
        return "#e74c3c"

def validate_image(image: Image.Image) -> tuple:
    if image.size[0] < 50 or image.size[1] < 50:
        return False, "Image trop petite (minimum 50x50 pixels)"
    if image.mode not in ['RGB', 'RGBA']:
        return False, "Format d'image non supporté (doit être RGB)"
    if image.size[0] > 5000 or image.size[1] > 5000:
        return False, "Image trop grande (maximum 5000x5000 pixels)"
    return True, "Image valide"

def set_background(image_path: str):
    try:
        if not Path(image_path).exists():
            return
        with open(image_path, "rb") as f:
            encoded_string = base64.b64encode(f.read()).decode()
        st.markdown(
            f"""
            <style>
            .stApp {{
                background-image: url(data:image/png;base64,{encoded_string});
                background-size: cover;
                background-position: center;
                background-repeat: no-repeat;
                background-attachment: fixed;
            }}
            </style>
            """, unsafe_allow_html=True
        )
    except:
        pass

def create_result_card(class_name: str, confidence: float, is_pneumonia: bool) -> str:
    color = "#eb3349" if is_pneumonia else "#56ab2f"
    icon = "⚠️" if is_pneumonia else "✅"
    conf_percent = round(confidence * 100, 2)
    html = f"""
    <div style='
        background: linear-gradient(135deg, {color} 0%, {color}dd 100%); 
        padding: 2rem; 
        border-radius: 15px; 
        color: white; 
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
        margin: 1rem 0;
    '>
        <h1 style='margin: 0; font-size: 3rem;'>{icon}</h1>
        <h2 style='margin: 1rem 0;'>{class_name}</h2>
        <p style='font-size: 1.2rem; margin: 1rem 0;'>
            Confiance: {conf_percent}%
        </p>
        <div style='background: rgba(255,255,255,0.3); height: 10px; border-radius: 5px; overflow: hidden; margin-top: 1rem;'>
            <div style='background: white; height: 100%; width: {conf_percent}%; border-radius: 5px;'></div>
        </div>
    </div>
    """
    return html
