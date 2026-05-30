from pathlib import Path
import numpy as np
import pandas as pd

np.random.seed(42)

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

machines = ["M-01", "M-02", "M-03", "M-04", "M-05"]
n_rows = 1200

timestamps = pd.date_range("2026-05-01", periods=n_rows, freq="h")
rows = []

for ts in timestamps:
    machine_id = np.random.choice(machines)

    temperature = np.random.normal(72, 5)
    vibration = np.random.normal(2.5, 0.6)
    pressure = np.random.normal(6.2, 0.8)
    rpm = np.random.normal(1500, 120)
    output_qty = max(0, int(np.random.normal(420, 60)))
    defect_count = max(0, int(np.random.normal(5, 3)))
    downtime_min = max(0, int(np.random.normal(8, 6)))

    status = "normal operation"

    if np.random.rand() < 0.08:
        anomaly_type = np.random.choice([
            "high_temperature",
            "high_vibration",
            "low_output",
            "high_defect",
            "downtime_spike"
        ])

        if anomaly_type == "high_temperature":
            temperature += np.random.uniform(15, 28)
            status = "temperature spike detected"
        elif anomaly_type == "high_vibration":
            vibration += np.random.uniform(2.0, 4.0)
            status = "abnormal vibration pattern detected"
        elif anomaly_type == "low_output":
            output_qty = max(0, output_qty - np.random.randint(150, 280))
            status = "production output dropped"
        elif anomaly_type == "high_defect":
            defect_count += np.random.randint(15, 35)
            status = "defect count increased"
        elif anomaly_type == "downtime_spike":
            downtime_min += np.random.randint(40, 120)
            status = "machine downtime increased"

    log_message = (
        f"Machine {machine_id} recorded temperature {temperature:.1f}C, "
        f"vibration {vibration:.2f}mm/s, pressure {pressure:.2f}bar, "
        f"rpm {rpm:.0f}, output {output_qty}, defects {defect_count}, "
        f"downtime {downtime_min} minutes. Status: {status}."
    )

    rows.append({
        "timestamp": ts,
        "machine_id": machine_id,
        "temperature": round(temperature, 2),
        "vibration": round(vibration, 2),
        "pressure": round(pressure, 2),
        "rpm": round(rpm, 2),
        "output_qty": output_qty,
        "defect_count": defect_count,
        "downtime_min": downtime_min,
        "status": status,
        "log_message": log_message,
    })

df = pd.DataFrame(rows)
output_path = DATA_DIR / "production_logs.csv"
df.to_csv(output_path, index=False)

print(f"[OK] Generated dataset: {output_path}")
print(df.head())
