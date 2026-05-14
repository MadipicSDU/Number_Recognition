import streamlit as st
from streamlit_drawable_canvas import st_canvas
from PIL import Image
import numpy as np
import io
import requests

# ---- Page Config ----
st.set_page_config(page_title="MNIST Digit Recognizer", layout="wide")

# ---- Sidebar ----
st.sidebar.title("Instructions")
st.sidebar.write("""
1. Draw a digit (0-9) on the canvas.
2. Click **Predict** to send it to the model.
3. See the predicted class and probability distribution.
""")
st.sidebar.markdown("---")
st.sidebar.write("⚠ Brush width: 15px recommended. Background: black, stroke: white.")

# ---- Layout ----
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Draw here:")
    canvas_result = st_canvas(
        fill_color="black",
        stroke_width=15,
        stroke_color="white",
        background_color="black",
        height=280,
        width=280,
        drawing_mode="freedraw",
        key="canvas",
    )

with col2:
    st.subheader("Prediction:")
    if canvas_result.image_data is not None and st.button("Predict"):
        # Convert canvas to PIL image
        img = Image.fromarray(canvas_result.image_data.astype("uint8"))

        # Prepare image for FastAPI
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)

        # Send to FastAPI
        try:
            response = requests.post(
                "http://127.0.0.1:8000/predict",
                files={"image": buf}  # Must match FastAPI argument
            )
            response.raise_for_status()
            probs = response.json()["probabilities"]

            # Show predicted class
            pred_class = np.argmax(probs)
            st.metric(label="Predicted Class", value=pred_class)

            # Show probabilities as bar chart
            st.bar_chart(np.array(probs))
        except requests.exceptions.RequestException as e:
            st.error(f"Error: {e}")