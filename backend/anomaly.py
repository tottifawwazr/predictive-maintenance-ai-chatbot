import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    "temperature",
    "vibration",
    "pressure",
    "rpm",
    "output_qty",
    "defect_count",
    "downtime_min",
]


def load_production_logs(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def add_anomaly_scores(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(result[FEATURE_COLUMNS])

    model = IsolationForest(
        n_estimators=120,
        contamination=0.08,
        random_state=42
    )

    anomaly_prediction = model.fit_predict(scaled_features)
    anomaly_raw_score = model.decision_function(scaled_features)

    result["is_anomaly"] = anomaly_prediction == -1
    result["model_anomaly_score"] = -anomaly_raw_score

    for col in FEATURE_COLUMNS:
        mean = result[col].mean()
        std = result[col].std()
        result[f"{col}_zscore"] = 0 if std == 0 else (result[col] - mean) / std

    result["rule_risk_score"] = (
        result["temperature_zscore"].abs() * 0.18
        + result["vibration_zscore"].abs() * 0.25
        + result["pressure_zscore"].abs() * 0.10
        + result["rpm_zscore"].abs() * 0.10
        + result["output_qty_zscore"].abs() * 0.12
        + result["defect_count_zscore"].abs() * 0.15
        + result["downtime_min_zscore"].abs() * 0.10
    )

    result["risk_score"] = (
        result["rule_risk_score"] * 0.65
        + result["model_anomaly_score"] * 0.35
    )

    result["anomaly_status"] = result.apply(
        lambda row: "high_risk"
        if row["is_anomaly"] or row["risk_score"] >= 1.8
        else "watchlist"
        if row["risk_score"] >= 1.2
        else "normal",
        axis=1,
    )

    return result


def get_top_anomalies(df: pd.DataFrame, limit: int = 10):
    scored_df = add_anomaly_scores(df)
    top = scored_df.sort_values("risk_score", ascending=False).head(limit)

    records = []
    for _, row in top.iterrows():
        records.append({
            "timestamp": str(row["timestamp"]),
            "machine_id": row["machine_id"],
            "temperature": float(row["temperature"]),
            "vibration": float(row["vibration"]),
            "pressure": float(row["pressure"]),
            "rpm": float(row["rpm"]),
            "output_qty": int(row["output_qty"]),
            "defect_count": int(row["defect_count"]),
            "downtime_min": int(row["downtime_min"]),
            "risk_score": round(float(row["risk_score"]), 4),
            "anomaly_status": row["anomaly_status"],
            "log_message": row["log_message"],
        })

    return records

def get_machine_risk_summary(df: pd.DataFrame, limit: int = 5):
    scored_df = add_anomaly_scores(df)

    def detect_driver(row):
        drivers = []

        if row["vibration"] >= 5.0:
            drivers.append("abnormal vibration")

        if row["defect_count"] >= 20:
            drivers.append("high defect count")

        if row["downtime_min"] >= 40:
            drivers.append("downtime spike")

        if row["temperature"] >= 85:
            drivers.append("high temperature")

        if row["output_qty"] <= 250:
            drivers.append("low production output")

        if row["pressure"] >= 8.0 or row["pressure"] <= 4.5:
            drivers.append("pressure deviation")

        if not drivers:
            drivers.append("general anomaly pattern")

        return drivers

    machine_summaries = []

    for machine_id, group in scored_df.groupby("machine_id"):
        high_risk_rows = group[group["anomaly_status"] == "high_risk"]
        top_row = group.sort_values("risk_score", ascending=False).iloc[0]

        all_drivers = []
        for _, row in high_risk_rows.sort_values("risk_score", ascending=False).head(5).iterrows():
            all_drivers.extend(detect_driver(row))

        unique_drivers = list(dict.fromkeys(all_drivers))

        machine_summaries.append({
            "machine_id": machine_id,
            "max_risk_score": round(float(group["risk_score"].max()), 4),
            "avg_risk_score": round(float(group["risk_score"].mean()), 4),
            "high_risk_count": int((group["anomaly_status"] == "high_risk").sum()),
            "avg_vibration": round(float(group["vibration"].mean()), 2),
            "max_vibration": round(float(group["vibration"].max()), 2),
            "avg_defect_count": round(float(group["defect_count"].mean()), 2),
            "max_defect_count": int(group["defect_count"].max()),
            "avg_downtime_min": round(float(group["downtime_min"].mean()), 2),
            "max_downtime_min": int(group["downtime_min"].max()),
            "main_risk_drivers": unique_drivers[:4],
            "top_risk_log": top_row["log_message"],
        })

    machine_summaries = sorted(
        machine_summaries,
        key=lambda item: (
            item["max_risk_score"],
            item["high_risk_count"],
            item["max_downtime_min"],
        ),
        reverse=True,
    )

    return machine_summaries[:limit]