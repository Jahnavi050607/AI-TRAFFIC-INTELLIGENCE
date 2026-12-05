
import pandas as pd
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "outputs" / "lane_density.csv"

def calculate_green_time(vehicle_count):
    if vehicle_count <= 5:
        return 15
    elif vehicle_count <= 12:
        return 30
    else:
        return 45

def run_signal_control():

    if not CSV_PATH.exists():
        print("Traffic data file not found!")
        return

    data = pd.read_csv(CSV_PATH)

    if data.empty or "total_vehicles" not in data.columns:
        print("No valid traffic data available!")
        return

    # Get the latest 30 frames
    recent_data = data.tail(30)

    vehicle_count = recent_data["total_vehicles"].mean()

    # Compare earlier and latest traffic
    if len(recent_data) >= 2:
        midpoint = len(recent_data) // 2

        earlier_avg = recent_data.iloc[:midpoint]["total_vehicles"].mean()
        latest_avg = recent_data.iloc[midpoint:]["total_vehicles"].mean()

        if latest_avg > earlier_avg + 1:
            trend = "INCREASING"
        elif latest_avg < earlier_avg - 1:
            trend = "DECREASING"
        else:
            trend = "STABLE"
    else:
        trend = "STABLE"

    green_time = calculate_green_time(vehicle_count)

    # Adjust green time based on traffic trend
    if trend == "INCREASING":
        green_time += 5
    elif trend == "DECREASING":
        green_time -= 5

    green_time = max(10, min(green_time, 50))

    print("\n===== ADAPTIVE TRAFFIC SIGNAL =====")
    print(f"Average Vehicles: {vehicle_count:.2f}")
    print(f"Traffic Trend: {trend}")
    print(f"Green Time: {green_time} seconds")

    print("\nGREEN SIGNAL ON")

    for remaining in range(green_time, 0, -1):
        print(f"Green time remaining: {remaining} seconds")
        time.sleep(1)

    print("\nYELLOW SIGNAL ON")
    time.sleep(3)

    print("\nRED SIGNAL ON")
    print("Signal cycle completed!")

if __name__ == "__main__":
    run_signal_control()
