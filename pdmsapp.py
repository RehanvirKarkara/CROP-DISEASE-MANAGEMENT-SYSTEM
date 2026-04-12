import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(page_title="Plant Disease Detection System", page_icon="🌱", layout="centered")

st.markdown("""
    <style>
    /* Main Background with Dark Overlay */
    .stApp {
        background: linear-gradient(rgba(0,0,0,0.6), rgba(0,0,0,0.6)), 
                    url("https://images.unsplash.com/photo-1501004318641-b39e6451bec6") no-repeat center fixed;
        background-size: cover;
    }
    
    /* Global Text Color */
    html, body, [class*="css"], label, .stMarkdown, .stText { 
        color: white !important; 
    }

    /* Prediction Result Card */
    .result-card {
        background: linear-gradient(135deg, #1e3c72, #2a5298);
        padding: 25px;
        border-radius: 15px;
        text-align: center;
        color: white;
        box-shadow: 0px 4px 20px rgba(0,0,0,0.3);
        margin-top: 20px;
    }

    /* Warning Card for Disease Tips */
    .warning-card {
        background: linear-gradient(135deg, #ff512f, #dd2476);
        padding: 15px;
        border-radius: 10px;
        color: white;
        font-weight: 600;
        text-align: center;
        box-shadow: 0px 4px 15px rgba(0,0,0,0.2);
        margin-top: 20px;
        margin-bottom: 10px;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("plant_disease_model.h5")

model = load_model()

class_names = [
    "Apple Scab", "Apple Black Rot", "Apple Cedar Rust", "Healthy Apple",
    "Corn Leaf Blight", "Corn Rust", "Healthy Corn",
    "Potato Early Blight", "Potato Late Blight", "Healthy Potato",
    "Tomato Bacterial Spot", "Tomato Early Blight", "Tomato Late Blight",
    "Tomato Leaf Mold", "Tomato Mosaic Virus", "Healthy Tomato"
]

recommendations = {
    "Apple Scab": ["Apply fungicides early in the season.", "Rake and destroy fallen leaves.", "Prune trees to improve air circulation."],
    "Apple Black Rot": ["Prune out dead wood and cankers.", "Remove mummified fruit from trees.", "Apply labeled fungicides."],
    "Apple Cedar Rust": ["Remove nearby galls from cedar trees.", "Apply preventative fungicides.", "Plant rust-resistant varieties."],
    "Corn Leaf Blight": ["Use resistant corn hybrids.", "Practice crop rotation.", "Apply fungicides if detected early."],
    "Corn Rust": ["Plant resistant varieties.", "Apply fungicides at the first sign of pustules."],
    "Potato Early Blight": ["Maintain plant vigor via fertilization.", "Apply fungicides with copper.", "Rotate crops every 2-3 years."],
    "Potato Late Blight": ["Destroy all cull piles.", "Use certified disease-free seed tubers.", "Apply preventative fungicides weekly."],
    "Tomato Bacterial Spot": ["Use pathogen-free seeds.", "Avoid overhead irrigation.", "Apply copper-based bactericides."],
    "Tomato Early Blight": ["Remove lower leaves to prevent soil splash.", "Mulch around the base.", "Rotate crops."],
    "Tomato Late Blight": ["Remove and destroy infected plants immediately.", "Ensure good spacing.", "Apply copper fungicides."],
    "Tomato Leaf Mold": ["Increase ventilation.", "Avoid wetting foliage.", "Use resistant cultivars."],
    "Tomato Mosaic Virus": ["Remove and burn infected plants.", "Control aphids and whiteflies.", "Sanitize tools."]
}

st.markdown("<h1 style='text-align: center;'>🌿 Plant Disease Detection</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Upload a leaf image to receive a diagnosis and treatment plan</p>", unsafe_allow_html=True)

uploaded_file = st.file_uploader("📤 Upload Leaf Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("🔍 Detect"):
        with st.spinner("Analyzing Leaf Architecture..."):
            img = image.resize((224, 224))
            img_array = np.expand_dims(np.array(img) / 255.0, axis=0)
            
            predictions = model.predict(img_array)
            idx = np.argmax(predictions)
            result_label = class_names[idx].strip()
            confidence = np.max(predictions)

        st.markdown(f"""
            <div class="result-card">
                <div style="font-size: 24px; font-weight: bold;">🩺 Diagnosis: {result_label}</div>
                <div style="font-size: 18px; opacity: 0.9;">Confidence Score: {confidence:.2%}</div>
            </div>
        """, unsafe_allow_html=True)

        if "Healthy" in result_label:
            st.balloons()
            st.success(f"✨ Great news! The {result_label} appears to be in excellent health.")
        else:
            st.markdown('<div class="warning-card">⚠️ Recommended Treatment & Actions:</div>', unsafe_allow_html=True)
            
            tips = recommendations.get(result_label, ["Consult a local agricultural specialist for a detailed treatment plan."])
            for tip in tips:
                st.info(f"📍 {tip}")

st.divider()