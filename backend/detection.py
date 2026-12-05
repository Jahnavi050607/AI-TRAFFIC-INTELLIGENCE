
import cv2
import csv
import argparse
from ultralytics import YOLO
from pathlib import Path


# =====================================================
# PROJECT PATHS
# =====================================================

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "outputs"

DEFAULT_VIDEO = ROOT / "datasets" / "videos" / "traffic.mp4"
OUTPUT_VIDEO = OUTPUTS / "vehicle_detection.mp4"
OUTPUT_CSV = OUTPUTS / "traffic_analytics.csv"


# =====================================================
# COMMAND LINE ARGUMENTS
# =====================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "video",
    nargs="?",
    default=str(DEFAULT_VIDEO),
    help="Path of the traffic video"
)

parser.add_argument(
    "--no-display",
    action="store_true",
    help="Do not open an OpenCV display window"
)

args = parser.parse_args()

video_path = Path(args.video).expanduser().resolve()
show_display = not args.no_display

OUTPUTS.mkdir(parents=True, exist_ok=True)

if not video_path.exists():
    raise FileNotFoundError(
        f"Input video not found: {video_path}"
    )

print("Input video:", video_path)


# =====================================================
# LOAD YOLO MODEL
# =====================================================

print("Loading YOLO11 Small model...")

model = YOLO("yolo11s.pt")


# =====================================================
# VEHICLE CLASS CONFIGURATION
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

# CSV column names for each category
vehicle_columns = {
    "Bicycle": "bicycles",
    "Car": "cars",
    "Motorcycle": "motorcycles",
    "Bus": "buses",
    "Train": "trains",
    "Truck": "trucks"
}


# =====================================================
# OPEN INPUT VIDEO
# =====================================================

cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise RuntimeError("Cannot open the selected video!")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 25

print("Video resolution:", width, "x", height)
print("FPS:", fps)


# =====================================================
# CREATE OUTPUT VIDEO
# =====================================================

writer = cv2.VideoWriter(
    str(OUTPUT_VIDEO),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

if not writer.isOpened():
    cap.release()
    raise RuntimeError("Cannot create output video!")


# =====================================================
# TRACKING VARIABLES
# =====================================================

unique_objects = set()
frame_count = 0

print("\nStarting AI Traffic Detection...")
print("Detecting: Bicycle, Car, Motorcycle, Bus, Train, Truck")


# =====================================================
# PROCESS VIDEO
# =====================================================

try:

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        csv_writer = csv.DictWriter(
            file,
            fieldnames=[
                "frame",
                "time_seconds",
                "bicycles",
                "cars",
                "motorcycles",
                "buses",
                "trains",
                "trucks",
                "total_vehicles",
                "unique_tracked",
                "traffic_level"
            ]
        )

        csv_writer.writeheader()

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            frame_count += 1

            if frame_count % 30 == 0:
                print(
                    f"Processed {frame_count} frames",
                    flush=True
                )

            # -----------------------------------------
            # YOLO DETECTION AND TRACKING
            # -----------------------------------------

            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=vehicle_classes,
                conf=0.15,
                imgsz=1280,
                max_det=300,
                verbose=False
            )

            result = results[0]

            # -----------------------------------------
            # INITIALIZE CATEGORY COUNTS
            # -----------------------------------------

            counts = {
                "Bicycle": 0,
                "Car": 0,
                "Motorcycle": 0,
                "Bus": 0,
                "Train": 0,
                "Truck": 0
            }

            # -----------------------------------------
            # COUNT DETECTED VEHICLES
            # -----------------------------------------

            if result.boxes is not None:

                for i, box in enumerate(result.boxes):

                    class_id = int(box.cls[0])

                    if class_id not in vehicle_names:
                        continue

                    name = vehicle_names[class_id]

                    counts[name] += 1

                    # Track unique vehicles
                    if result.boxes.id is not None:

                        track_id = int(result.boxes.id[i])

                        unique_objects.add(
                            (track_id, class_id)
                        )

            total = sum(counts.values())

            # -----------------------------------------
            # TRAFFIC CLASSIFICATION
            # -----------------------------------------

            if total <= 5:

                level = "LOW"
                color = (0, 255, 0)

            elif total <= 12:

                level = "MEDIUM"
                color = (0, 255, 255)

            else:

                level = "HIGH"
                color = (0, 0, 255)

            # -----------------------------------------
            # DRAW DETECTION BOXES
            # -----------------------------------------

            annotated = result.plot(
                line_width=2,
                font_size=10
            )

            # -----------------------------------------
            # INFORMATION PANEL
            # -----------------------------------------

            cv2.rectangle(
                annotated,
                (10, 10),
                (390, 285),
                (0, 0, 0),
                -1
            )

            information = [
                (f"Traffic: {level}", color),
                (f"Total Vehicles: {total}", (255, 255, 255)),
                (f"Bicycles: {counts['Bicycle']}", (255, 255, 255)),
                (f"Cars: {counts['Car']}", (255, 255, 255)),
                (f"Motorcycles: {counts['Motorcycle']}", (255, 255, 255)),
                (f"Buses: {counts['Bus']}", (255, 255, 255)),
                (f"Trains: {counts['Train']}", (255, 255, 255)),
                (f"Trucks: {counts['Truck']}", (255, 255, 255))
            ]

            y = 40

            for text, text_color in information:

                cv2.putText(
                    annotated,
                    text,
                    (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.60,
                    text_color,
                    2
                )

                y += 30

            # -----------------------------------------
            # SAVE ANALYTICS TO CSV
            # -----------------------------------------

            csv_writer.writerow({

                "frame": frame_count,

                "time_seconds": round(
                    frame_count / fps,
                    2
                ),

                "bicycles": counts["Bicycle"],
                "cars": counts["Car"],
                "motorcycles": counts["Motorcycle"],
                "buses": counts["Bus"],
                "trains": counts["Train"],
                "trucks": counts["Truck"],

                "total_vehicles": total,

                "unique_tracked": len(unique_objects),

                "traffic_level": level
            })

            # -----------------------------------------
            # SAVE PROCESSED VIDEO
            # -----------------------------------------

            writer.write(annotated)

            # -----------------------------------------
            # DISPLAY VIDEO
            # -----------------------------------------

            if show_display:

                cv2.imshow(
                    "AI Traffic Intelligence",
                    annotated
                )

                if cv2.waitKey(1) & 0xFF == ord("q"):

                    print("Detection stopped by user.")
                    break


finally:

    cap.release()
    writer.release()

    if show_display:
        cv2.destroyAllWindows()


# =====================================================
# FINAL RESULTS
# =====================================================

print("\n===================================")
print("     TRAFFIC ANALYSIS COMPLETED")
print("===================================")

print("Frames processed:", frame_count)

print("\nVehicle Categories:")

for name, count in counts.items():
    print(f"{name}: {count}")

print("\nUnique tracked vehicles:", len(unique_objects))

print("\nVideo saved:", OUTPUT_VIDEO)
print("Analytics saved:", OUTPUT_CSV)

print("===================================")
