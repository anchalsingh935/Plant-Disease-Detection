
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import os
import matplotlib.pyplot as plt
from PIL import Image

# App configuration
st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌱",
    layout="wide"
)

APP_DIR = os.path.dirname(os.path.abspath(__file__))

# Load model and class names
@st.cache_resource
def load_model():
    model_path = os.path.join(
        APP_DIR, "best_efficientnet_model.keras"
    )
    model = tf.keras.models.load_model(model_path)

    with open(os.path.join(APP_DIR, "class_names.json")) as f:
        classes = json.load(f)

    return model, classes

model, class_names = load_model()

# Grad-CAM model
base_model = model.get_layer("efficientnetb0")
last_conv_layer = base_model.get_layer("top_conv")

grad_model = tf.keras.Model(
    inputs=base_model.input,
    outputs=[last_conv_layer.output, base_model.output]
)

# Disease recommendations
recommendations = {
    "healthy": "Plant appears healthy. Continue regular watering and monitoring.",
    "Bacterial_spot": "Remove infected leaves, avoid overhead watering, and maintain good plant hygiene.",
    "Early_blight": "Remove affected leaves, improve airflow, and avoid wetting foliage.",
    "Late_blight": "Remove infected plant material and avoid overhead irrigation.",
    "Leaf_Mold": "Improve ventilation and reduce excessive humidity.",
    "Septoria_leaf_spot": "Remove infected leaves and keep foliage dry.",
    "Spider_mites": "Inspect leaf undersides and manage mites using an appropriate treatment.",
    "Target_Spot": "Remove infected leaves and improve airflow around plants.",
    "YellowLeaf_Curl_Virus": "Remove infected plants and control whitefly vectors.",
    "Tomato_mosaic_virus": "Remove infected plants and sanitize tools."
}

def get_recommendation(class_name):
    for key, advice in recommendations.items():
        if key.lower() in class_name.lower():
            return advice
    return "Monitor the plant regularly and consult a local agricultural expert."

# Grad-CAM function
def make_gradcam(img_tensor, pred_index):
    with tf.GradientTape() as tape:
        conv_outputs, base_outputs = grad_model(
            img_tensor, training=False
        )

        x = model.get_layer("global_average_pooling2d")(base_outputs)
        x = model.get_layer("dropout")(x, training=False)
        predictions = model.get_layer("dense")(x)

        class_score = predictions[:, pred_index]

    grads = tape.gradient(class_score, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(
        conv_outputs * pooled_grads, axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (
        tf.reduce_max(heatmap) + tf.keras.backend.epsilon()
    )

    return heatmap.numpy()

# Interface
st.title("🌱 Plant Disease Detection System")
st.write(
    "Upload a plant leaf image to identify its disease "
    "and view the Grad-CAM visualization."
)

uploaded_file = st.file_uploader(
    "Upload a leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")
    image = image.resize((224, 224))

    img_array = np.array(image).astype("float32")
    img_tensor = tf.expand_dims(img_array, axis=0)

    st.subheader("Uploaded Leaf Image")
    st.image(image, width=350)

    if st.button("Detect Disease"):

        with st.spinner("Analyzing leaf image..."):

            predictions = model.predict(img_tensor, verbose=0)[0]

            predicted_index = int(np.argmax(predictions))
            predicted_class = class_names[predicted_index]
            confidence = float(predictions[predicted_index]) * 100

            heatmap = make_gradcam(
                img_tensor, predicted_index
            )

            heatmap_resized = tf.image.resize(
                heatmap[..., np.newaxis], (224, 224)
            ).numpy().squeeze()

        st.success("Prediction completed!")

        st.subheader("Prediction Result")
        st.write("**Predicted Disease:**", predicted_class)
        st.metric("Confidence", f"{confidence:.2f}%")

        st.subheader("Grad-CAM Visualization")

        fig, ax = plt.subplots(figsize=(3, 2), dpi=100)

        ax.imshow(img_array.astype("uint8"))
        ax.imshow(heatmap_resized, cmap="jet", alpha=0.4)

        ax.axis("off")

        plt.tight_layout(pad=0)

        st.pyplot(fig, use_container_width=False)

        plt.close(fig)

        st.subheader("Plant Care Recommendation")
        st.info(get_recommendation(predicted_class))

st.caption(
    "Educational project | Plant Disease Detection using Deep Learning"
)
