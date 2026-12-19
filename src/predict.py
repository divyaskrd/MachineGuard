
import joblib
import pandas as pd
from pathlib import Path

# Load saved model
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"

model = joblib.load(MODEL_PATH)

print("\n===== MachineGuard  PREDICTION =====")

# Take machine inputs
machine_type = input("Machine Type (L/M/H): ").upper()

air_temp = float(input("Air Temperature (K): "))
process_temp = float(input("Process Temperature (K): "))
speed = float(input("Rotational Speed (rpm): "))
torque = float(input("Torque (Nm): "))
tool_wear = float(input("Tool Wear (minutes): "))

# Prepare input in the same format used during training
machine_data = pd.DataFrame([{
    "Type": machine_type,
    "Air temperature [K]": air_temp,
    "Process temperature [K]": process_temp,
    "Rotational speed [rpm]": speed,
    "Torque [Nm]": torque,
    "Tool wear [min]": tool_wear
}])

# Generate prediction
prediction = model.predict(machine_data)[0]
probability = model.predict_proba(machine_data)[0][1]

print("\n========== PREDICTION RESULT ==========")

if prediction == 1:
    print("WARNING: Potential Machine Failure Detected!")
else:
    print("Machine Failure Not Predicted.")

print(f"Predicted Failure Probability: {probability * 100:.2f}%")

print("\nNote: This is an ML prediction,")
print("not confirmation of actual machine condition.")
