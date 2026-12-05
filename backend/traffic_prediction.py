
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "outputs" / "lane_density.csv"

def predict_traffic():

    if not CSV_PATH.exists():
        print("Traffic data file not found!")
        return

    data = pd.read_csv(CSV_PATH)

    if len(data) < 10:
        print("Not enough traffic data!")
        return

    # Take the previous 10 frames
    recent = data.tail(10)

    # Compare the first 5 and last 5 frames
    previous_avg = recent.iloc[:5]["total_vehicles"].mean()
    current_avg = recent.iloc[5:]["total_vehicles"].mean()

    print("\n===== TRAFFIC PREDICTION =====")
    print(f"Previous Average: {previous_avg:.2f}")
    print(f"Current Average: {current_avg:.2f}")

    if current_avg > previous_avg + 1:
        print("Prediction: Traffic may INCREASE")
        prediction = "HIGH"
    elif current_avg < previous_avg - 1:
        print("Prediction: Traffic may DECREASE")
        prediction = "LOW"
    else:
        print("Prediction: Traffic may remain STABLE")
        prediction = "MEDIUM"

    print(f"Predicted Traffic Condition: {prediction}")

if __name__ == "__main__":
    predict_traffic()
