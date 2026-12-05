import json
import os
import numpy as np
import pandas as pd

# Verified Random Forest 1 baselines from Student 1 evaluation
BASELINE_VAL_MAE = 9.541573
BASELINE_TEST_MAE = 10.278413
BASELINE_TEST_RMSE = 18.737643
DEGRADATION_MAE_THRESHOLD = 12.5  # Alert/investigate if delayed MAE exceeds +21% over test baseline


def evaluate_delayed_labels(predictions_jsonl: str, ground_truth_csv: str, out_json: str):
    """Joins delayed labels strictly on (station_id, target_timestamp, horizon_hours=1)."""
    preds = pd.read_json(predictions_jsonl, lines=True)
    preds = preds[preds["horizon_hours"] == 1].copy()
    truth = pd.read_csv(ground_truth_csv)

    preds["target_ts_utc"] = pd.to_datetime(preds["target_timestamp"], utc=True)
    truth["target_ts_utc"] = pd.to_datetime(truth["target_timestamp"], utc=True)

    joined = preds.merge(truth, on=["station_id", "target_ts_utc"], how="inner")
    coverage = len(joined) / max(len(preds), 1)
    mae = float(np.mean(np.abs(joined["predicted_pm25"] - joined["actual_pm25"]))) if len(joined) else None
    rmse = float(np.sqrt(np.mean((joined["predicted_pm25"] - joined["actual_pm25"]) ** 2))) if len(joined) else None

    report = {
        "station_id": "Aotizhongxin",
        "horizon_hours": 1,
        "total_predictions": int(len(preds)),
        "matched_labels": int(len(joined)),
        "coverage": round(coverage, 4),
        "mae_ug_m3": round(mae, 4) if mae is not None else None,
        "rmse_ug_m3": round(rmse, 4) if rmse is not None else None,
        "baseline_test_mae": BASELINE_TEST_MAE,
        "baseline_test_rmse": BASELINE_TEST_RMSE,
        "degradation_threshold_mae": DEGRADATION_MAE_THRESHOLD,
        "performance_degraded": (mae > DEGRADATION_MAE_THRESHOLD) if mae is not None else False,
    }
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    print(f"Delayed-label evaluator ready (Baseline Test MAE={BASELINE_TEST_MAE}, RMSE={BASELINE_TEST_RMSE}).")