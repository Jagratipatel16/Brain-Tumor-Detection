import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from keras.preprocessing.image import load_img, img_to_array
import os

# Load the trained model
model = load_model('model1.h5')

# Class labels
class_labels = ['pituitary', 'glioma', 'notumor', 'meningioma']

# Helper function for prediction
def predict_tumor(image):
    IMAGE_SIZE = 128
    img = load_img(image, target_size=(IMAGE_SIZE, IMAGE_SIZE))
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)
    predicted_class_index = np.argmax(predictions, axis=1)[0]
    confidence_score = np.max(predictions, axis=1)[0]

    if class_labels[predicted_class_index] == 'notumor':
        return "No Tumor", confidence_score
    else:
        return f"Tumor: {class_labels[predicted_class_index]}", confidence_score


# ---------------- STREAMLIT UI ---------------- #

st.set_page_config(page_title="MRI Tumor Detection", layout="centered")

st.title("🧠 MRI Brain Tumor Detection System")
st.write("Upload an MRI image to detect if there is a tumor and its type.")

# File uploader
uploaded_file = st.file_uploader("Choose MRI Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Display uploaded image
    st.image(uploaded_file, caption="Uploaded MRI Image", use_column_width=True)

    # Save temporarily to predict
    save_path = "temp.jpg"
    with open(save_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Predict
    result, confidence = predict_tumor(save_path)

    st.subheader("🔍 Detection Result")
    st.success(result)
    st.write(f"**Confidence:** {confidence*100:.2f}%")
