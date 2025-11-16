import streamlit as st
from PIL import Image 
import numpy as np
import cv2
from ultralytics import YOLO
import os 
import winsound  # <-- We ONLY need this for the sound!

# --- 1. Page Configuration ---
st.set_page_config(
    page_title="My Super Fire Detector", 
    page_icon="🔥", 
    layout="wide"
)

# --- 2. Load YOUR "Super-Brain" ---
@st.cache_resource
def load_my_model():
    print("Loading YOUR custom 'Super-Brain'...")
    model_path = "runs/detect/train/weights/best.pt"
    
    if not os.path.exists(model_path):
        st.error("Model file not found! Did you run 'train.py' and let it finish?")
        st.stop()
        
    model = YOLO(model_path)
    return model

model = load_my_model()

# --- 3. Sidebar ---
with st.sidebar:
    st.title("About My App")
    st.info(
        "This app uses a **custom-trained YOLOv8 Detection** model. "
        "I trained this model on 10,000+ images to find and "
        "classify fire and smoke!"
    )

# --- 4. Main Page ---
st.title("🔥 My Super Fire & Smoke Detector 🔥")
st.subheader("Upload an image, and my new 'Super-Brain' will analyze it.")
st.divider() 

col1, col2 = st.columns(2)

# --- Column 1: Uploader ---
with col1:
    st.header("1. Upload Your Image")
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        image_np = np.array(image.convert('RGB')) 
        st.image(image_np, caption='Your Uploaded Image', use_column_width=True)

# --- Column 2: Analysis Result (WITH SOUND ALERT) ---
with col2:
    st.header("2. Analysis Result")
    
    if uploaded_file is not None:
        with st.spinner('Analyzing with my 10k-image brain...'):
            results = model(image_np) 
            result = results[0] 
            annotated_image_np = result.plot()
            annotated_image_rgb = cv2.cvtColor(annotated_image_np, cv2.COLOR_BGR2RGB) # Fixed typo

        st.image(annotated_image_rgb, caption='Analysis Complete', use_column_width=True)
        
        # --- NEW ALERT LOGIC (SOUND ONLY) ---
        fire_detected = False
        smoke_detected = False
        
        if len(result.boxes) > 0:
            for box in result.boxes:
                class_id = int(box.cls)
                class_name = model.names[class_id].lower() 
                confidence = float(box.conf)
                
                if 'fire' in class_name:
                    fire_detected = True
                if 'smoke' in class_name:
                    smoke_detected = True
                
                st.write(f"**Found:** `{class_name.upper()}` with **{confidence*100:.0f}%** confidence.")
            
            # --- Trigger alerts based on what we found ---
            
            # 1. Check for FIRE (Highest Priority)
            if fire_detected:
                st.error("## 🔥 DANGER: FIRE DETECTED! 🔥", icon="🚨")
                # Play a LOUD, long beep
                winsound.Beep(1200, 5000) # 1200 Hz for 1 second
            
            # 2. Check for SMOKE (if no fire was found)
            elif smoke_detected:
                st.warning("## ⚠️ WARNING: SMOKE DETECTED! ⚠️", icon="💨")
                # Play a shorter, lower beep
                winsound.Beep(800, 5000) # 800 Hz for 0.5 seconds

        else:
            st.success("## ✅ SAFE: NO FIRE OR SMOKE DETECTED ✅", icon="✔️")
        # --- END OF NEW LOGIC ---
    
    else:
        st.info("Waiting for you to upload an image...")