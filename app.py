import streamlit as st
import cv2
import time
from ultralytics import YOLO

# Load your trained YOLO classification model
model = YOLO("yolo_results\\lane_classification4\\weights\\best.pt")

# Counters
wrong_lane_count = 0
wrong_lane_start = None
wrong_lane_duration = 0
drowsiness_level = "Low"
traffic_light_violated = 0
traffic_signs_ignored = 0

# Streamlit layout
st.set_page_config(layout="wide")
st.title("Driver Monitoring System")

col1, col2 = st.columns([3, 2])  # live feed bigger

# Placeholders
video_placeholder = col1.empty()
report_placeholder = col2.empty()

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        st.write("Camera not accessible")
        break

    # Run YOLO classification
    results = model.predict(frame, imgsz=224, verbose=False)
    pred_class = results[0].names[results[0].probs.top1]
    conf = float(results[0].probs.top1conf)

    # Draw label
    color = (0, 255, 0) if pred_class == "correct-lane" else (0, 0, 255)
    cv2.putText(frame, f"{pred_class} ({conf:.2f})", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2, cv2.LINE_AA)

    # Wrong-lane counting
    if pred_class == "wrong-lane":
        if wrong_lane_start is None:
            wrong_lane_start = time.time()
            wrong_lane_count += 1  # new violation
        wrong_lane_duration = time.time() - wrong_lane_start
    else:
        wrong_lane_start = None

    # Show live feed
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    video_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)

    # Update violation report
    driving_behavior = "Risky" if wrong_lane_duration > 5 else "Normal"
    report_placeholder.markdown(f"""
    ### Violation Report
    - **Wrong Lane driving:** {wrong_lane_count}  
    - **Drowsiness Level:** {drowsiness_level}  
    - **Traffic Light Violated:** {traffic_light_violated}  
    - **Traffic Signs Ignored:** {traffic_signs_ignored}  
    - **Driving Behaviour:** {driving_behavior}  
    """)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
