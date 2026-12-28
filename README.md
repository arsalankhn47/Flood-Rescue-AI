# Flood Rescue AI

Streamlit demonstration app for person detection from RGB/daytime and thermal/infrared drone images.

## Files
- `app.py`: Streamlit application
- `models/rgb_best.pt`: trained RGB YOLO model
- `models/thermal_best.pt`: trained thermal YOLO model
- `requirements.txt`: Python dependencies

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy
Push this repository to GitHub, then deploy `app.py` from Streamlit Community Cloud.

## Important limitations
This is an academic prototype, not a certified emergency-response system. Detections require human verification. The free Streamlit hosting tier uses CPU resources, so inference may be slower than on a GPU.
