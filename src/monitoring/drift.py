import glob
import hashlib
import json
import os
import requests
import numpy as np
import pandas as pd
from evidently.legacy.report import Report
from evidently.legacy.metric_preset import DataDriftPreset

DEFAULT_PARQUET = (glob.glob("data/processed/*.parquet") or ["data/processed/pm25_features.parquet"])[0]
REF_PARQUET = os.getenv("FEATURE_PARQUET_PATH", DEFAULT_PARQUET)
OUT_HTML = "reports/monitoring/drift_report.html"
OUT_JSON = "reports/monitoring/drift_summary.json"
DRIFT_THRESHOLD = 0.35
AIRFLOW_URL = os.getenv("AIRFLOW_API_URL", "http://127.0.0.1:8080/api/v1/dags/ml_orchestrator_dag/dagRuns")


def main():
    os.makedirs("reports/monitoring", exist_ok=True)
    df = pd.read_parquet(REF_PARQUET)
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in {"target_pm25", "PM2.5_target"}]
    ref_df = df[num_cols].dropna().head(500)

    # Controlled simulated shift (signals investigation/retraining — NEVER auto-promotes)
    cur_df = ref_df.sample(n=min(150, len(ref_df)), random_state=42).copy()
    for col in num_cols[:6]:
        cur_df[col] = cur_df[col] * 1.40 + 15.0

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=ref_df, current_data=cur_df)
    report.save_html(OUT_HTML)

    res = report.as_dict()["metrics"][0]["result"]
    drift_share = float(res.get("share_of_drifted_columns", 0.0))
    detected = bool(res.get("dataset_drift", False))
    dedup_key = hashlib.sha256(f"Aotizhongxin:{drift_share:.4f}".encode()).hexdigest()[:16]

    summary = {
        "station_id": "Aotizhongxin",
        "model_version": "air-quality-pm25-aotizhongxin/1",
        "dataset_drift_detected": detected,
        "share_of_drifted_columns": round(drift_share, 4),
        "threshold": DRIFT_THRESHOLD,
        "dedup_event_id": dedup_key,
        "retraining_event_emitted": drift_share >= DRIFT_THRESHOLD,
        "note": "Drift triggers investigation/retraining only; never auto-promotes to production.",
    }
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))

    if drift_share >= DRIFT_THRESHOLD:
        payload = {"dag_run_id": f"drift_{dedup_key}", "conf": summary}
        try:
            r = requests.post(
                AIRFLOW_URL,
                json=payload,
                auth=(os.getenv("AIRFLOW_USER", "airflow"), os.getenv("AIRFLOW_PASS", "airflow")),
                timeout=5,
            )
            print(f"[RETRAINING] Sent authenticated event to Airflow: HTTP {r.status_code}")
        except Exception as exc:
            print(f"[RETRAINING] Deduplicated event prepared (dag_run_id=drift_{dedup_key}); Airflow offline locally ({exc})")


if __name__ == "__main__":
    main()