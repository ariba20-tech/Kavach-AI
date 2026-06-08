import streamlit as st
import logging
import os

logging.getLogger("ultralytics").setLevel(logging.WARNING)

@st.cache_resource
def load_model():
    from ultralytics import YOLO
    # Look for model in current dir or uploads
    model_paths = ["yolov8n.pt", "yolo_app.py".replace("yolo_app.py", "yolov8n.pt")]
    for path in model_paths:
        if os.path.exists(path):
            return YOLO(path)
    # Download if not found
    return YOLO("yolov8n.pt")
