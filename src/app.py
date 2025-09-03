import os
import cv2
import av
import numpy as np
import streamlit as st
from ultralytics import YOLO
from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration

# -------------------------------
# Page
# -------------------------------
st.set_page_config(page_title="RoadGuard (WebRTC)", layout="wide")
st.title("🚦 RoadGuard — Real-Time Road Safety Detection")
st.caption("Modes: Live (WebRTC), Snapshot Webcam, Upload Image, Upload Video | "
           "Detections: speed breaker (yellow), pothole (red), humans & vehicles (green)")

# -------------------------------
# Models (put weights under models/)
# Tip: for faster FPS on CPU Spaces, use 'yolov8n.pt' instead of 'yolov8s.pt'
# -------------------------------
ROAD_WEIGHTS = "models/best.pt"          # your custom road-damage model
VEH_WEIGHTS  = "models/yolov8s.pt"       # COCO for people/vehicles

@st.cache_resource(show_spinner=True)
def load_models():
    road = YOLO(ROAD_WEIGHTS)     # potholes/speed breakers
    veh  = YOLO(VEH_WEIGHTS)      # cars/bikes/bus/truck/person
    return road, veh

try:
    road_model, vehicle_model = load_models()
    st.sidebar.success("Models loaded.")
except Exception as e:
    st.sidebar.error(f"Model load failed: {e}")
    st.stop()

# -------------------------------
# Sidebar controls
# -------------------------------
st.sidebar.header("⚙️ Settings")
conf_thresh = st.sidebar.slider("Confidence Threshold", 0.1, 1.0, 0.5, 0.05)
show_road = st.sidebar.checkbox("Detect Road Damages", value=True)
show_veh  = st.sidebar.checkbox("Detect Humans & Vehicles", value=True)

# Colors
COLOR_POTHOLE = (0, 0, 255)   # red
COLOR_SPEED   = (0, 255, 255) # yellow
COLOR_VEH     = (0, 255, 0)   # green

SPEED_LABELS = {"speedbreaker", "speed breaker", "speed-bump", "speed_bump", "speed hump", "speedbreaker1"}
VEH_ALLOWED = {"person","car","bus","truck","motorbike","bicycle"}

# -------------------------------
# Drawing helpers
# -------------------------------
def draw_road(box, label, frame):
    x1, y1, x2, y2 = map(int, box.xyxy[0])
    lab = label.lower()
    if any(lbl in lab for lbl in SPEED_LABELS):
        cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_SPEED, 2)
        cv2.putText(frame, label, (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_SPEED, 2)
    else:
        cx, cy = (x1 + x2)//2, (y1 + y2)//2
        radius = max((x2 - x1)//2, (y2 - y1)//2)
        cv2.circle(frame, (cx, cy), max(10, radius), COLOR_POTHOLE, 2)
        cv2.putText(frame, label, (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_POTHOLE, 2)

def run_detection(frame_bgr, conf):
    out = frame_bgr.copy()

    if show_road:
        rr = road_model.predict(out, conf=conf, device="cpu", verbose=False)
        for r in rr:
            for b in r.boxes:
                cid = int(b.cls[0])
                label = road_model.names.get(cid, "road")
                draw_road(b, label, out)

    if show_veh:
        vr = vehicle_model.predict(out, conf=conf, device="cpu", verbose=False)
        for r in vr:
            for b in r.boxes:
                cid = int(b.cls[0])
                label = vehicle_model.names.get(cid, "obj")
                if label in VEH_ALLOWED:
                    x1, y1, x2, y2 = map(int, b.xyxy[0])
                    cv2.rectangle(out, (x1, y1), (x2, y2), COLOR_VEH, 2)
                    cv2.putText(out, label, (x1, max(20, y1 - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_VEH, 2)
    return out

# -------------------------------
# WebRTC config (STUN). For tough networks, add a TURN server.
# -------------------------------
RTC_CONFIGURATION = RTCConfiguration({
    "iceServers": [
        {"urls": ["stun:stun.l.google.com:19302", "stun:stun1.l.google.com:19302"]}
        # For strict firewalls/NAT, add your TURN server here:
        # {"urls": ["turn:YOUR_TURN_HOST:3478"], "username": "user", "credential": "pass"}
    ]
})

# -------------------------------
# Modes
# -------------------------------
mode = st.radio(
    "Choose Mode",
    ["📡 Live (WebRTC)", "📷 Snapshot Webcam", "🖼 Upload Image", "🎞 Upload Video"],
    horizontal=True
)

# --- LIVE (WebRTC) ---
if mode == "📡 Live (WebRTC)":
    st.info("If the video does not appear, your network might require a TURN server. "
            "Try a different network or add a TURN server in RTC_CONFIGURATION.")

    def video_frame_callback(frame):
        img = frame.to_ndarray(format="bgr24")
        res = run_detection(img, conf_thresh)
        return av.VideoFrame.from_ndarray(res, format="bgr24")

    webrtc_streamer(
        key="roadguard-webrtc",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=RTC_CONFIGURATION,
        media_stream_constraints={"video": True, "audio": False},
        video_frame_callback=video_frame_callback,
        async_processing=True,
    )

# --- SNAPSHOT WEBCAM (simple) ---
elif mode == "📷 Snapshot Webcam":
    snap = st.camera_input("Use your webcam")
    if snap is not None:
        buf = np.asarray(bytearray(snap.read()), dtype=np.uint8)
        img = cv2.imdecode(buf, 1)
        if img is not None:
            res = run_detection(img, conf_thresh)
            st.image(cv2.cvtColor(res, cv2.COLOR_BGR2RGB), use_container_width=True)
            cv2.imwrite("live_snapshot.jpg", res)
            with open("live_snapshot.jpg", "rb") as f:
                st.download_button("⬇️ Download Snapshot", f, file_name="live_snapshot.jpg")

# --- IMAGE UPLOAD ---
elif mode == "🖼 Upload Image":
    up = st.file_uploader("Upload an image", type=["jpg","jpeg","png"])
    if up:
        file_bytes = np.frombuffer(up.read(), np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if img is None:
            st.error("Could not read the image.")
        else:
            res = run_detection(img, conf_thresh)
            st.image(cv2.cvtColor(res, cv2.COLOR_BGR2RGB), use_container_width=True)
            cv2.imwrite("annotated_image.jpg", res)
            with open("annotated_image.jpg", "rb") as f:
                st.download_button("⬇️ Download Result", f, file_name="annotated_image.jpg")

# --- VIDEO UPLOAD ---
else:
    upv = st.file_uploader("Upload a video", type=["mp4","mov","avi","mkv"])
    if upv:
        tfile = upv.read()
        tmp_in = "input_video.mp4"
        with open(tmp_in, "wb") as f:
            f.write(tfile)

        cap = cv2.VideoCapture(tmp_in)
        if not cap.isOpened():
            st.error("Could not open the video file.")
        else:
            stframe = st.empty()
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
            fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
            tmp_out = "annotated_video.mp4"
            outv = cv2.VideoWriter(tmp_out, fourcc, fps, (w, h))

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                res = run_detection(frame, conf_thresh)
                outv.write(res)
                stframe.image(cv2.cvtColor(res, cv2.COLOR_BGR2RGB), use_container_width=True)

            cap.release()
            outv.release()

            with open(tmp_out, "rb") as f:
                st.download_button("⬇️ Download Annotated Video", f, file_name="annotated_video.mp4")
        try:
            os.remove(tmp_in)
        except:
            pass
