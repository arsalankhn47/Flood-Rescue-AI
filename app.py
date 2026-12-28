import streamlit as st
from PIL import Image
from ultralytics import YOLO
import numpy as np
import os

st.set_page_config(
    page_title="Flood Rescue AI",
    page_icon="🛟",
    layout="wide"
)

RGB_MODEL_PATH = "models/rgb_best.pt"
THERMAL_MODEL_PATH = "models/thermal_best.pt"

@st.cache_resource
def load_model(model_path):
    return YOLO(model_path)

st.title("🛟 Flood Rescue AI")
st.subheader("Person Detection from RGB and Thermal Drone Images")
st.write(
    "Upload a drone image to detect people using the selected AI model. "
    "This is an academic demonstration tool; detections must be reviewed by a human "
    "and must not be treated as confirmed rescue locations."
)

with st.sidebar:
    st.header("Detection settings")
    image_type = st.selectbox("Choose image type", ["RGB / Daytime", "Thermal / Infrared"])
    confidence = st.slider("Confidence threshold", min_value=0.10, max_value=0.90, value=0.25, step=0.05)
    show_details = st.checkbox("Show detection details", value=True)

uploaded_file = st.file_uploader(
    "Upload a drone image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Original image")
        st.image(image, use_container_width=True)

    model_path = RGB_MODEL_PATH if image_type == "RGB / Daytime" else THERMAL_MODEL_PATH

    if not os.path.exists(model_path):
        st.error(f"Model file not found: {model_path}")
    else:
        with st.spinner("Loading model and detecting people..."):
            try:
                model = load_model(model_path)
                results = model.predict(
                    source=np.array(image),
                    conf=confidence,
                    imgsz=960 if image_type == "RGB / Daytime" else 640,
                    device="cpu",
                    verbose=False
                )
                result = results[0]
                annotated_bgr = result.plot()
                annotated_rgb = annotated_bgr[:, :, ::-1]
                detection_count = len(result.boxes) if result.boxes is not None else 0

                with col2:
                    st.markdown("### Detection result")
                    st.image(annotated_rgb, use_container_width=True)

                st.metric("People detected", detection_count)

                if detection_count == 0:
                    st.info("No person was detected above the selected confidence threshold.")
                else:
                    st.success(f"Detection completed. {detection_count} person(s) detected.")

                if show_details and detection_count > 0:
                    st.markdown("### Detection details")
                    rows = []
                    for i, box in enumerate(result.boxes, start=1):
                        conf = float(box.conf[0])
                        xyxy = [round(float(v), 1) for v in box.xyxy[0].tolist()]
                        rows.append({
                            "Detection": i,
                            "Class": "Person",
                            "Confidence": f"{conf:.1%}",
                            "Bounding box (x1, y1, x2, y2)": str(xyxy)
                        })
                    st.dataframe(rows, use_container_width=True, hide_index=True)

            except Exception as e:
                st.error("The model could not process this image.")
                st.exception(e)
else:
    st.info("Choose RGB or Thermal in the sidebar, then upload a JPG or PNG image.")

st.divider()
st.caption(
    "Flood Rescue AI | YOLO11-based academic prototype. "
    "Performance may vary on free CPU hosting. Always verify detections manually."
)
