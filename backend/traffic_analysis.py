
import cv2
import csv
from pathlib import Path
from ultralytics import YOLO

# Project paths
ROOT = Path(__file__).resolve().parent.parent

VIDEO_PATH = ROOT / "datasets" / "videos" / "traffic.mp4"
OUTPUT_PATH = ROOT / "outputs" / "lane_density.mp4"
CSV_PATH = ROOT / "outputs" / "lane_density.csv"

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# Load YOLO model
print("Loading YOLO model...")
model = YOLO("yolo11s.pt")

# Vehicle classes
VEHICLE_CLASSES = [2, 3, 5, 7]

# Vehicle names
VEHICLE_NAMES = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}

# Congestion classification
def get_traffic_level(count):
    if count <= 5:
        return "LOW"
    elif count <= 12:
        return "MEDIUM"
    else:
        return "HIGH"


# Open video
cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError("Cannot open traffic video!")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS) or 25

# Output video
writer = cv2.VideoWriter(
    str(OUTPUT_PATH),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

if not writer.isOpened():
    cap.release()
    raise RuntimeError("Cannot create output video!")

# Tracking information
unique_vehicles = set()
frame_number = 0

print("Starting Single-Lane Traffic Analysis...")

with open(CSV_PATH, "w", newline="", encoding="utf-8") as file:

    csv_writer = csv.DictWriter(
        file,
        fieldnames=[
            "frame",
            "time_seconds",
            "cars",
            "motorcycles",
            "buses",
            "trucks",
            "total_vehicles",
            "unique_vehicles",
            "traffic_level"
        ]
    )

    csv_writer.writeheader()

    try:
        while True:

            ret, frame = cap.read()

            if not ret:
                break

            frame_number += 1

            # YOLO + ByteTrack
            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=VEHICLE_CLASSES,
                conf=0.15,
                verbose=False
            )

            result = results[0]

            counts = {
                "Car": 0,
                "Motorcycle": 0,
                "Bus": 0,
                "Truck": 0
            }

            if result.boxes is not None:

                for i, box in enumerate(result.boxes):

                    class_id = int(box.cls[0])

                    if class_id not in VEHICLE_NAMES:
                        continue

                    name = VEHICLE_NAMES[class_id]
                    counts[name] += 1

                    if result.boxes.id is not None:
                        track_id = int(result.boxes.id[i])
                        unique_vehicles.add((track_id, class_id))

            total = sum(counts.values())
            traffic_level = get_traffic_level(total)

            # Draw bounding boxes
            annotated = result.plot()

            # Display traffic information
            cv2.rectangle(
                annotated,
                (10, 10),
                (400, 210),
                (0, 0, 0),
                -1
            )

            information = [
                "SINGLE LANE TRAFFIC ANALYSIS",
                f"Cars: {counts['Car']}",
                f"Motorcycles: {counts['Motorcycle']}",
                f"Buses: {counts['Bus']}",
                f"Trucks: {counts['Truck']}",
                f"Total Vehicles: {total}",
                f"Traffic Level: {traffic_level}"
            ]

            y = 38

            for text in information:

                cv2.putText(
                    annotated,
                    text,
                    (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

                y += 25

            # Save CSV
            csv_writer.writerow({
                "frame": frame_number,
                "time_seconds": round(frame_number / fps, 2),
                "cars": counts["Car"],
                "motorcycles": counts["Motorcycle"],
                "buses": counts["Bus"],
                "trucks": counts["Truck"],
                "total_vehicles": total,
                "unique_vehicles": len(unique_vehicles),
                "traffic_level": traffic_level
            })

            writer.write(annotated)

            if frame_number % 50 == 0:
                print(f"Processed {frame_number} frames", flush=True)

            cv2.imshow("Single Lane Traffic Analysis", annotated)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()

print("\nSingle-Lane Analysis Completed!")
print("Frames processed:", frame_number)
print("Unique tracked vehicles:", len(unique_vehicles))
print("Video saved:", OUTPUT_PATH)
print("CSV saved:", CSV_PATH)
