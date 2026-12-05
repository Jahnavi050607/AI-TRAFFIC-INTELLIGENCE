
import cv2
import pandas as pd
from pathlib import Path
from ultralytics import YOLO

# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent

VIDEO_PATH = ROOT_DIR / "datasets" / "videos" / "traffic.mp4"
OUTPUT_DIR = ROOT_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

VIDEO_OUTPUT = OUTPUT_DIR / "vehicle_detection.mp4"
CSV_OUTPUT = OUTPUT_DIR / "traffic_analytics.csv"

# ==========================================
# LOAD YOLO MODEL
# ==========================================

print("Loading YOLO11n model...")

model = YOLO("yolo11n.pt")

# ==========================================
# ALL COCO VEHICLE CLASSES
# ==========================================

vehicle_names = {
    1: "bicycles",
    2: "cars",
    3: "motorcycles",
    4: "airplanes",
    5: "buses",
    6: "trains",
    7: "trucks",
    8: "boats"
}

vehicle_classes = list(vehicle_names.keys())

# ==========================================
# OPEN VIDEO
# ==========================================

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError("Cannot open traffic video!")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

if fps <= 0:
    fps = 30

print("Video opened successfully!")
print("Total frames:", total_frames)

# ==========================================
# CREATE OUTPUT VIDEO
# ==========================================

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    str(VIDEO_OUTPUT),
    fourcc,
    fps,
    (width, height)
)

if not out.isOpened():
    cap.release()
    raise RuntimeError("Cannot create output video!")

# ==========================================
# TRACKING INITIALIZATION
# ==========================================

unique_ids = {
    name: set()
    for name in vehicle_names.values()
}

analytics = []
frame_count = 0

print("\nStarting vehicle detection...\n")

# ==========================================
# PROCESS VIDEO
# ==========================================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        conf=0.35,
        classes=vehicle_classes,
        verbose=False
    )

    result = results[0]

    frame_counts = {
        name: 0
        for name in vehicle_names.values()
    }

    if result.boxes is not None:

        class_ids = result.boxes.cls.cpu().tolist()

        if result.boxes.id is not None:
            track_ids = result.boxes.id.cpu().tolist()
        else:
            track_ids = [None] * len(class_ids)

        for class_id, track_id in zip(class_ids, track_ids):

            vehicle = vehicle_names.get(int(class_id))

            if vehicle is None:
                continue

            frame_counts[vehicle] += 1

            if track_id is not None:
                unique_ids[vehicle].add(int(track_id))

    # Current frame vehicle count
    total_current = sum(frame_counts.values())

    # Traffic density
    if total_current < 5:
        traffic_level = "LOW"
    elif total_current < 15:
        traffic_level = "MEDIUM"
    else:
        traffic_level = "HIGH"

    frame_count += 1

    # Analytics record
    record = {
        "frame": frame_count,
        "time_seconds": round(frame_count / fps, 2)
    }

    # Save per-frame and unique counts for every class
    for vehicle in vehicle_names.values():

        record[vehicle] = frame_counts[vehicle]

        record["unique_" + vehicle] = len(
            unique_ids[vehicle]
        )

    record["total_vehicles"] = total_current

    record["unique_tracked"] = sum(
        len(ids) for ids in unique_ids.values()
    )

    record["traffic_level"] = traffic_level

    analytics.append(record)

    # Draw detection boxes
    annotated_frame = result.plot()

    out.write(annotated_frame)

    if frame_count % 100 == 0:
        print(
            f"Processed {frame_count}/{total_frames} frames"
        )

# ==========================================
# RELEASE VIDEO
# ==========================================

cap.release()
out.release()

# ==========================================
# SAVE ANALYTICS CSV
# ==========================================

df = pd.DataFrame(analytics)

df.to_csv(CSV_OUTPUT, index=False)

# ==========================================
# FINAL RESULTS
# ==========================================

print("\n========== VEHICLE DETECTION RESULTS ==========")

for vehicle, ids in unique_ids.items():
    print(f"{vehicle.capitalize()}: {len(ids)}")

total_unique = sum(
    len(ids) for ids in unique_ids.values()
)

print("\nTotal unique vehicles:", total_unique)
print("Frames processed:", frame_count)

print("\nProcessed video saved:", VIDEO_OUTPUT)
print("Analytics CSV saved:", CSV_OUTPUT)

print("\nAll vehicle detection completed successfully!")
