
import cv2
import av
import streamlit as st
import threading
import time

from ultralytics import YOLO
from streamlit_webrtc import webrtc_streamer, WebRtcMode


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Real-Time Traffic Detection",
    page_icon="🚦",
    layout="wide"
)

st.title("🚦 Real-Time AI Traffic Intelligence")
st.caption("Live vehicle detection and traffic monitoring")


# =====================================================
# LOAD YOLO MODEL
# =====================================================

@st.cache_resource
def load_model():
    return YOLO("yolo11s.pt")


with st.spinner("Loading AI detection model..."):
    model = load_model()

st.success("AI model loaded successfully!")


# =====================================================
# VEHICLE CLASSES
# =====================================================

vehicle_classes = [1, 2, 3, 5, 6, 7]

vehicle_names = {
    1: "Bicycle",
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    6: "Train",
    7: "Truck"
}

category_names = [
    "Bicycle",
    "Car",
    "Motorcycle",
    "Bus",
    "Train",
    "Truck"
]


# =====================================================
# SHARED VARIABLES
# =====================================================

stats_lock = threading.Lock()
model_lock = threading.Lock()

stats = {
    "counts": {name: 0 for name in category_names},
    "total": 0,
    "unique": 0,
    "traffic": "WAITING",
    "frames": 0,
    "error": ""
}

unique_objects = set()

frame_counter = 0
last_annotated = None


# =====================================================
# LIVE VIDEO CALLBACK
# =====================================================

def video_frame_callback(frame):

    global frame_counter, last_annotated

    image = frame.to_ndarray(format="bgr24")

    # Reduce camera resolution for faster processing
    image = cv2.resize(
        image,
        (480, 360),
        interpolation=cv2.INTER_LINEAR
    )

    frame_counter += 1

    # Run detection on every third frame
    # Return the previous annotated frame between detections
    if frame_counter % 3 != 0 and last_annotated is not None:

        return av.VideoFrame.from_ndarray(
            last_annotated.copy(),
            format="bgr24"
        )

    try:

        # ---------------------------------------------
        # YOLO TRACKING
        # ---------------------------------------------

        with model_lock:

            results = model.track(
                image,
                persist=True,
                tracker="bytetrack.yaml",
                classes=vehicle_classes,
                conf=0.35,
                imgsz=416,
                max_det=50,
                verbose=False
            )

        result = results[0]

        counts = {
            name: 0 for name in category_names
        }

        current_ids = set()

        # ---------------------------------------------
        # COUNT VEHICLES
        # ---------------------------------------------

        if result.boxes is not None:

            for i, box in enumerate(result.boxes):

                class_id = int(box.cls[0])

                if class_id not in vehicle_names:
                    continue

                name = vehicle_names[class_id]
                counts[name] += 1

                if result.boxes.id is not None:

                    track_id = int(result.boxes.id[i])

                    current_ids.add(
                        (track_id, class_id)
                    )

        total = sum(counts.values())

        # ---------------------------------------------
        # TRAFFIC CONDITION
        # ---------------------------------------------

        if total <= 5:
            traffic = "LOW"
            color = (0, 220, 0)

        elif total <= 12:
            traffic = "MEDIUM"
            color = (0, 220, 255)

        else:
            traffic = "HIGH"
            color = (0, 0, 255)

        # ---------------------------------------------
        # UPDATE STATISTICS
        # ---------------------------------------------

        with stats_lock:

            stats["counts"] = counts.copy()
            stats["total"] = total
            stats["traffic"] = traffic
            stats["frames"] += 1
            stats["error"] = ""

            unique_objects.update(current_ids)

            stats["unique"] = len(unique_objects)

        # ---------------------------------------------
        # DRAW DETECTION BOXES
        # ---------------------------------------------

        annotated = result.plot(
            line_width=2,
            font_size=10
        )

        # Information panel
        cv2.rectangle(
            annotated,
            (5, 5),
            (290, 235),
            (0, 0, 0),
            -1
        )

        information = [
            (f"Traffic: {traffic}", color),
            (f"Total Vehicles: {total}", (255, 255, 255)),
            (f"Bicycles: {counts['Bicycle']}", (255, 255, 255)),
            (f"Cars: {counts['Car']}", (255, 255, 255)),
            (f"Motorcycles: {counts['Motorcycle']}", (255, 255, 255)),
            (f"Buses: {counts['Bus']}", (255, 255, 255)),
            (f"Trains: {counts['Train']}", (255, 255, 255)),
            (f"Trucks: {counts['Truck']}", (255, 255, 255))
        ]

        y = 28

        for text, text_color in information:

            cv2.putText(
                annotated,
                text,
                (13, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                text_color,
                1
            )

            y += 28

        last_annotated = annotated.copy()

        return av.VideoFrame.from_ndarray(
            annotated,
            format="bgr24"
        )

    except Exception as error:

        with stats_lock:
            stats["error"] = str(error)

        # Keep returning the camera frame if detection fails
        return av.VideoFrame.from_ndarray(
            image,
            format="bgr24"
        )


# =====================================================
# LIVE CAMERA
# =====================================================

st.subheader("📹 Live Camera Feed")

st.write(
    "Click START and allow webcam access. "
    "Keep the camera pointed towards a road or moving vehicles."
)

ctx = webrtc_streamer(
    key="traffic-live-camera",

    mode=WebRtcMode.SENDRECV,

    video_frame_callback=video_frame_callback,
    rtc_configuration={
    "iceServers": [
        {"urls": ["stun:stun.l.google.com:19302"]}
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

    rtc_configuration={
        "iceServers": [
            {
                "urls": ["stun:stun.l.google.com:19302"]
            }
        ]
    },

    async_processing=True
)

# =====================================================
# LIVE STATISTICS
# =====================================================

st.subheader("📊 Live Traffic Analytics")


@st.fragment(run_every=2)
def show_live_statistics():

    with stats_lock:

        current = {
            "counts": stats["counts"].copy(),
            "total": stats["total"],
            "unique": stats["unique"],
            "traffic": stats["traffic"],
            "frames": stats["frames"],
            "error": stats["error"]
        }

    if current["error"]:

        st.error(
            "Detection error: " + current["error"]
        )

    if not ctx.state.playing:

        st.info(
            "Start the camera to see live vehicle counts."
        )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Vehicles in Current Frame",
        current["total"]
    )

    c2.metric(
        "Unique Vehicles Tracked",
        current["unique"]
    )

    c3.metric(
        "Traffic Condition",
        current["traffic"]
    )

    c4.metric(
        "Detection Frames",
        current["frames"]
    )

    st.markdown("### 🚘 Vehicle Categories")

    counts = current["counts"]

    a, b, c = st.columns(3)

    a.metric("🚲 Bicycles", counts["Bicycle"])
    b.metric("🚗 Cars", counts["Car"])
    c.metric("🏍️ Motorcycles", counts["Motorcycle"])

    d, e, f = st.columns(3)

    d.metric("🚌 Buses", counts["Bus"])
    e.metric("🚆 Trains", counts["Train"])
    f.metric("🚚 Trucks", counts["Truck"])


show_live_statistics()


# =====================================================
# ADAPTIVE SIGNAL RECOMMENDATION
# =====================================================

st.subheader("🚦 Adaptive Signal Recommendation")


@st.fragment(run_every=2)
def show_signal():

    with stats_lock:
        total = stats["total"]
        traffic = stats["traffic"]

    if traffic == "LOW":
        green_time = 15

    elif traffic == "MEDIUM":
        green_time = 30

    elif traffic == "HIGH":
        green_time = 45

    else:
        green_time = 0

    a, b = st.columns(2)

    a.metric(
        "Current Traffic",
        traffic
    )

    b.metric(
        "Suggested Green Time",
        f"{green_time} seconds"
    )

    if traffic == "WAITING":
        st.info("Start the camera to calculate signal timing.")
    else:
        st.success(
            f"{traffic} traffic detected. "
            f"Suggested green time: {green_time} seconds."
        )


show_signal()


# =====================================================
# FOOTER
# =====================================================

st.caption(
    "Real-time webcam demonstration. "
    "Signal timing is a software recommendation, "
    "not physical traffic signal control."
)
