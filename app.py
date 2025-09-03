import streamlit as st
import cv2
import numpy as np
import tempfile
import os
from ultralytics import YOLO

# -------------------------------
# Load models (keep best.pt next to this file)
# -------------------------------
road_model = YOLO("best.pt")          # your custom model: pothole/crack/speed breaker
vehicle_model = YOLO("yolov8s.pt")    # COCO model for people/vehicles (auto-download)

# UI
st.set_page_config(page_title="RoadGuard (Uploads)", layout="wide")
st.title("🚦 RoadGuard — Upload Image / Video")
st.caption("Detections: speed breaker (rectangle), pothole/crack (circle), humans & vehicles (rectangle).")

# Sidebar controls
st.sidebar.header("⚙️ Settings")
CONF_DEFAULT = 0.5
conf_thresh = st.sidebar.slider("Confidence", 0.1, 1.0, CONF_DEFAULT, 0.05)
show_road = st.sidebar.checkbox("Detect Road Damages", value=True)
show_veh  = st.sidebar.checkbox("Detect Humans & Vehicles", value=True)

# Drawing helpers
ROAD_CIRCLE_COLOR = (0, 0, 255)      # red
SPEED_RECT_COLOR  = (0, 255, 255)    # yellow
VEH_RECT_COLOR    = (0, 255, 0)      # green

# speed-breaker name variants you used while training
ROAD_LABELS_SPEED = {
    "speedbreaker", "speed breaker", "speed-bump", "speed_bump",
    "speed hump", "speedbreaker1"
}

VEH_ALLOWED = {"person","car","bus","truck","motorbike","bicycle"}

def draw_road(box, label, frame):
    """Draw rectangle for speed breaker, circle for pothole/crack, and label text without probability."""
    x1, y1, x2, y2 = map(int, box.xyxy[0])
    lab = label.lower()
    if any(k in lab for k in ROAD_LABELS_SPEED):
        # speed breaker → yellow rectangle
        cv2.rectangle(frame, (x1, y1), (x2, y2), SPEED_RECT_COLOR, 2)
        cv2.putText(frame, label, (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, SPEED_RECT_COLOR, 2)
    else:
        # pothole / crack → red circle
        cx, cy = (x1 + x2)//2, (y1 + y2)//2
        radius = max((x2 - x1)//2, (y2 - y1)//2)
        cv2.circle(frame, (cx, cy), max(8, radius), ROAD_CIRCLE_COLOR, 2)
        cv2.putText(frame, label, (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, ROAD_CIRCLE_COLOR, 2)

def run_detection_both(frame_bgr, conf):
    """Run road-damage + vehicle detection and draw results."""
    out = frame_bgr.copy()

    if show_road:
        rr = road_model.predict(out, conf=conf, device="cpu", verbose=False)
        for r in rr:
            for b in r.boxes:
                cls_id = int(b.cls[0])
                label = road_model.names.get(cls_id, "road")
                draw_road(b, label, out)

    if show_veh:
        vr = vehicle_model.predict(out, conf=conf, device="cpu", verbose=False)
        for r in vr:
            for b in r.boxes:
                cls_id = int(b.cls[0])
                label = vehicle_model.names.get(cls_id, "obj")
                if label in VEH_ALLOWED:
                    x1, y1, x2, y2 = map(int, b.xyxy[0])
                    cv2.rectangle(out, (x1, y1), (x2, y2), VEH_RECT_COLOR, 2)
                    cv2.putText(out, label, (x1, max(20, y1 - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, VEH_RECT_COLOR, 2)
    return out

mode = st.radio("Mode", ["🖼 Upload Image", "🎞 Upload Video"], horizontal=True)

# -------------------------------
# IMAGE UPLOAD
# -------------------------------
if mode == "🖼 Upload Image":
    up = st.file_uploader("Upload an image", type=["jpg","jpeg","png"])
    if up:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tf:
            tf.write(up.read())
            tmp_path = tf.name

        img = cv2.imread(tmp_path)
        if img is None:
            st.error("Could not read the image.")
        else:
            res = run_detection_both(img, conf_thresh)
            st.image(cv2.cvtColor(res, cv2.COLOR_BGR2RGB), use_column_width=True)

            out_path = "annotated_image.jpg"
            cv2.imwrite(out_path, res)
            with open(out_path, "rb") as f:
                st.download_button("⬇️ Download Result", f,
                                   file_name="annotated_image.jpg",
                                   mime="image/jpeg")

        try: os.remove(tmp_path)
        except: pass

# -------------------------------
# VIDEO UPLOAD
# -------------------------------
else:
    upv = st.file_uploader("Upload a video", type=["mp4","mov","avi","mkv"])
    if upv:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tf:
            tf.write(upv.read())
            vpath = tf.name

        cap = cv2.VideoCapture(vpath)
        if not cap.isOpened():
            st.error("Could not open the video file.")
        else:
            stframe = st.empty()
            pbar = st.progress(0)

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
            fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

            out_path = "annotated_video.mp4"
            out = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

            i = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                res = run_detection_both(frame, conf_thresh)
                out.write(res)
                stframe.image(cv2.cvtColor(res, cv2.COLOR_BGR2RGB),
                              use_column_width=True)

                i += 1
                if total > 0:
                    pbar.progress(min(100, int(i * 100 / total)))

            cap.release()
            out.release()
            pbar.empty()

            with open(out_path, "rb") as f:
                st.download_button("⬇️ Download Annotated Video", f,
                                   file_name="annotated_video.mp4",
                                   mime="video/mp4")

        try: os.remove(vpath)
        except: pass
