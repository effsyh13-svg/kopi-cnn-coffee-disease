
# ==========================================
# KOPI-CNN AI DASHBOARD
# COFFEE LEAF DISEASE CLASSIFICATION
# ==========================================

import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import requests

from PIL import Image, ImageOps
from io import BytesIO


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="KOPI-CNN AI",
    page_icon="☕",
    layout="wide"
)

CLASS_NAMES = [
    "Cercospora",
    "Healthy",
    "Leaf Rust",
    "Miner",
    "Phoma"
]

IMG_SIZE = 224

MODEL_PATH = "KOPI_CNN_FINAL.keras"


# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_cnn_model():

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    return model


model = load_cnn_model()


# ==========================================
# IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image):

    image = ImageOps.exif_transpose(
        image
    ).convert("RGB")

    image_array = np.array(image)

    image_array = tf.image.resize(
        image_array,
        [IMG_SIZE, IMG_SIZE]
    )

    image_array = tf.cast(
        image_array,
        tf.float32
    ) / 255.0

    image_array = tf.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# ==========================================
# PREDICTION
# ==========================================

def predict_image(image):

    input_data = preprocess_image(image)

    probabilities = model.predict(
        input_data,
        verbose=0
    )[0]

    predicted_index = int(
        np.argmax(probabilities)
    )

    predicted_class = CLASS_NAMES[
        predicted_index
    ]

    score = float(
        probabilities[predicted_index]
    )

    return predicted_class, score, probabilities


# ==========================================
# HEADER
# ==========================================

st.title("☕ KOPI-CNN AI")
st.subheader(
    "Coffee Leaf Disease Classification System"
)

st.markdown(
    """
    Sistem klasifikasi lima kondisi daun kopi
    menggunakan Convolutional Neural Network
    berbasis Deep Learning.
    """
)

st.divider()


# ==========================================
# MODEL INFORMATION
# ==========================================

col1, col2, col3 = st.columns(3)

col1.metric(
    "Model Accuracy",
    "99.82%"
)

col2.metric(
    "Jumlah Kelas",
    "5"
)

col3.metric(
    "Image Input",
    "224 × 224"
)

st.caption(
    "Accuracy berasal dari pengujian testing "
    "564 gambar pada eksperimen Colab."
)

st.divider()


# ==========================================
# IMAGE INPUT
# ==========================================

st.header("🔍 Coffee Leaf Analysis")

col1, col2 = st.columns(2)

with col1:

    uploaded_file = st.file_uploader(
        "Upload gambar daun kopi",
        type=["jpg", "jpeg", "png"]
    )

with col2:

    image_url = st.text_input(
        "Atau masukkan URL gambar internet"
    )


# ==========================================
# PREDICTION INTERFACE
# ==========================================

if st.button(
    "ANALYZE COFFEE LEAF",
    type="primary",
    use_container_width=True
):

    try:

        if uploaded_file is not None:

            image = Image.open(
                uploaded_file
            ).convert("RGB")

        elif image_url.strip():

            response = requests.get(
                image_url.strip(),
                headers={
                    "User-Agent": "Mozilla/5.0"
                },
                timeout=20
            )

            response.raise_for_status()

            image = Image.open(
                BytesIO(response.content)
            ).convert("RGB")

        else:

            st.warning(
                "Upload gambar atau masukkan URL dahulu."
            )

            st.stop()


        # Prediction
        predicted_class, score, probabilities = (
            predict_image(image)
        )


        # Display result
        st.divider()

        left, right = st.columns(2)

        with left:

            st.image(
                image,
                caption="Uploaded Coffee Leaf",
                use_container_width=True
            )

        with right:

            st.success("Prediction Completed")

            st.subheader(predicted_class)

            st.metric(
                "Softmax Score",
                f"{score * 100:.2f}%"
            )


        # Probability table
        result_df = pd.DataFrame({

            "Coffee Leaf Class": CLASS_NAMES,

            "Probability (%)": [
                round(float(p) * 100, 2)
                for p in probabilities
            ]

        }).sort_values(
            "Probability (%)",
            ascending=False
        )


        st.subheader(
            "Prediction Probability"
        )

        st.dataframe(
            result_df,
            use_container_width=True,
            hide_index=True
        )


        # Probability chart
        fig, ax = plt.subplots(
            figsize=(9, 4)
        )

        plot_df = result_df.sort_values(
            "Probability (%)"
        )

        ax.barh(
            plot_df["Coffee Leaf Class"],
            plot_df["Probability (%)"]
        )

        ax.set_xlim(0, 100)

        ax.set_xlabel(
            "Softmax Score (%)"
        )

        ax.set_title(
            "Coffee Leaf Prediction Distribution"
        )

        st.pyplot(fig)

        plt.close(fig)


    except Exception as error:

        st.error(
            f"Prediction error: {error}"
        )


# ==========================================
# MODEL EVALUATION
# ==========================================

st.divider()

st.header("📊 Model Performance")

metrics_data = pd.DataFrame({

    "Class": CLASS_NAMES,

    "Precision": [
        1.0000, 1.0000, 1.0000, 1.0000, 0.9905
    ],

    "Recall": [
        1.0000, 1.0000, 1.0000, 0.9959, 1.0000
    ],

    "F1-Score": [
        1.0000, 1.0000, 1.0000, 0.9980, 0.9952
    ]

})

st.dataframe(
    metrics_data,
    use_container_width=True,
    hide_index=True
)


# Confusion matrix berdasarkan hasil testing
cm = np.array([
    [48, 0, 0, 0, 0],
    [0, 9, 0, 0, 0],
    [0, 0, 157, 0, 0],
    [0, 0, 0, 245, 1],
    [0, 0, 0, 0, 104]
])

st.subheader("Confusion Matrix")

fig, ax = plt.subplots(figsize=(8, 6))

import seaborn as sns

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES,
    ax=ax
)

ax.set_xlabel("Predicted Class")
ax.set_ylabel("Actual Class")

st.pyplot(fig)

plt.close(fig)


st.caption(
    "Hasil prediksi merupakan klasifikasi visual "
    "berdasarkan dataset penelitian. Bukan diagnosis "
    "definitif penyakit tanaman."
)

st.markdown(
    "---\n"
    "**KOPI-CNN | Deep Learning Research Project**"
)
