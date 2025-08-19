import streamlit as st
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from PIL import Image

# Load your trained model
model = load_model("mask_detector_model.h5")

# Define class labels
class_names = ['With Mask', 'Without Mask']

# App title
st.title("😷 Face Mask Detection")

# Option to choose input method
input_option = st.selectbox("Choose image input method:", ("Upload Image", "Use Camera"))

image = None  # Default

# File uploader
if input_option == "Upload Image":
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        image = Image.open(uploaded_file)

# Camera input
elif input_option == "Use Camera":
    picture = st.camera_input("Take a picture")
    if picture is not None:
        image = Image.open(picture)

# If we have an image, show and predict
if image is not None:
    st.image(image, caption="Input Image", use_column_width=True)

    # Resize to model's expected input size
    image = image.resize((64, 64))
    img_array = np.array(image)

    # Handle grayscale or alpha
    if img_array.ndim == 2:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
    elif img_array.shape[-1] == 4:
        img_array = img_array[..., :3]

    # Normalize and reshape
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict using model
    prediction = model.predict(img_array)
    predicted_class = class_names[np.argmax(prediction)]

    # Show result
    st.subheader(f"Prediction: {predicted_class}")