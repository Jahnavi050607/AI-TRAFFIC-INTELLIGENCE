
import threading
import time

import av
import cv2
import streamlit as st
from ultralytics import YOLO
from streamlit_webrtc import webrtc_streamer, WebRtcMode


# =====================================================
# VEHICLE CONFIGURATION
# =====================================================

VEHICLE_CLASSES = {
    1: "Bicycle",
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    6: "Train",
    7: "Truck",
}

VEHICLE_CLASS_IDS = list(VEHICLE_CLASSES.keys())


# =====================================================
# SHARED LIVE STATISTICS
# =====================================================

stats_lock = threading.Lock()

live_stats = {
    "Bicycle": 0,
    "Car": 0,
    "Motorcycle": 0,
    "Bus": 0,
    "Train": 0,
    "Truck": 0,
    "Total": 0,
    "Unique": 0,
    "Traffic": "Waiting",
    "Green": 10,
    "Last_update": 0,
}

tracked_ids = set()


# =====================================================
# LOAD YOLO MODEL
# =====================================================

@st.cache_resource
def load_model():
    model = YOLO("yolo11s.pt")
    return model


st.title("📹 Real-Time Traffic Monitoring")

st.write(
    "Monitor road traffic through your webcam using "
    "AI-powered vehicle detection."
)

try:
    model = load_model()
    st.success("YOLO11 Small model loaded successfully.")
except Exception as e:
    st.error(f"Could not load the YOLO model: {e}")
    st.stop()


# =====================================================
# TRAFFIC ANALYSIS
# =====================================================

def calculate_traffic_level(total):
    if total >= 20:
        return "HIGH"
    elif total >= 10:
        return "MEDIUM"
    return "LOW"


def calculate_green_time(total):
    if total >= 20:
        return 45
    elif total >= 10:
        return 30
    return 15


# =====================================================
# VIDEO FRAME CALLBACK
# =====================================================

def video_frame_callback(frame):

    global tracked_ids

    image = frame.to_ndarray(format="bgr24")

    try:
        results = model.track(
            image,
            persist=True,
            classes=VEHICLE_CLASS_IDS,
            conf=0.35,
            tracker="bytetrack.yaml",
            verbose=False
        )

        result = results[0]

        counts = {
            "Bicycle": 0,
            "Car": 0,
            "Motorcycle": 0,
            "Bus": 0,
            "Train": 0,
            "Truck": 0,
        }

        current_ids = set()

        if result.boxes is not None:

            for box in result.boxes:

                class_id = int(box.cls[0])

                if class_id in VEHICLE_CLASSES:

                    vehicle_name = VEHICLE_CLASSES[class_id]
                    counts[vehicle_name] += 1

                    if box.id is not None:
                        track_id = int(box.id[0])
                        current_ids.add(track_id)

        total = sum(counts.values())

        traffic_level = calculate_traffic_level(total)
        green_time = calculate_green_time(total)

        with stats_lock:

            tracked_ids.update(current_ids)

            live_stats.update(counts)

            live_stats["Total"] = total
            live_stats["Unique"] = len(tracked_ids)
            live_stats["Traffic"] = traffic_level
            live_stats["Green"] = green_time
            live_stats["Last_update"] = time.time()

        annotated_frame = result.plot()

        return av.VideoFrame.from_ndarray(
            annotated_frame,
            format="bgr24"
        )

    except Exception as e:

        print("Detection error:", e)

        return av.VideoFrame.from_ndarray(
            image,
            format="bgr24"
        )


# =====================================================
# LIVE CAMERA
# =====================================================

st.subheader("📷 Live Camera Feed")

st.info(
    "Click START and allow your browser to access the webcam. "
    "Point the camera towards a road or moving vehicles."
)

ctx = webrtc_streamer(
    key="traffic-live-camera",
    mode=WebRtcMode.SENDRECV,
    video_frame_callback=video_frame_callback,

    rtc_configuration={
        "iceServers": [
            {
                "urls": [
                    "stun:stun.l.google.com:19302"
                ]
            }
        ]
    },

    media_stream_constraints={
        "video": {
            "width": {"ideal": 640},
            "height": {"ideal": 480},
            "frameRate": {"ideal": 15, "max": 20}
        },
        "audio": False
    },

    async_processing=True
)


# =====================================================
# LIVE STATISTICS
# =====================================================

st.divider()

st.subheader("📊 Live Traffic Statistics")


@st.fragment(run_every=2)
def display_live_statistics():

    with stats_lock:
        current_stats = live_stats.copy()

    if current_stats["Last_update"] == 0:
        st.info("Start the camera to view live vehicle statistics.")
        return

    if time.time() - current_stats["Last_update"] > 10:
        st.warning("Waiting for new camera frames...")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Vehicles",
        current_stats["Total"]
    )

    col2.metric(
        "Unique Tracked Vehicles",
        current_stats["Unique"]
    )

    col3.metric(
        "Traffic Level",
        current_stats["Traffic"]
    )

    st.markdown("### 🚘 Vehicle Category Counts")

    col1, col2, col3 = st.columns(3)

    col1.metric("🚲 Bicycles", current_stats["Bicycle"])
    col2.metric("🚗 Cars", current_stats["Car"])
    col3.metric("🏍️ Motorcycles", current_stats["Motorcycle"])

    col1, col2, col3 = st.columns(3)

    col1.metric("🚌 Buses", current_stats["Bus"])
    col2.metric("🚆 Trains", current_stats["Train"])
    col3.metric("🚚 Trucks", current_stats["Truck"])

    st.divider()

    st.subheader("🚦 Adaptive Traffic Signal")

    traffic = current_stats["Traffic"]
    green_time = current_stats["Green"]

    if traffic == "HIGH":
        st.error("HIGH TRAFFIC: Heavy vehicle movement detected.")

    elif traffic == "MEDIUM":
        st.warning("MEDIUM TRAFFIC: Moderate vehicle movement.")

    else:
        st.success("LOW TRAFFIC: Road traffic is relatively clear.")

    st.metric(
        "Recommended Green Signal Duration",
        f"{green_time} seconds"
    )

    st.caption(
        "This is a software-based recommendation, "
        "not a connection to a physical traffic signal."
    )


display_live_statistics()


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "AI Traffic Intelligence | YOLO11 + ByteTrack | "
    "Real-Time Vehicle Detection"
)
