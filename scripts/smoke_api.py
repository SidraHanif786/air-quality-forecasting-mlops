import json
import os
import sys
import requests

BASE_URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
TOKEN = os.getenv("API_AUTH_TOKEN", "")
HEADERS = {"Authorization": f"Bearer {TOKEN}"} if TOKEN else {}

with open("reports/models/prediction_example.json", encoding="utf-8") as fh:
    example = json.load(fh)

origin = example["forecast_origins"][0]
if "+" not in origin and "Z" not in origin:
    origin += "+08:00"

assert requests.get(f"{BASE_URL}/health", timeout=5).status_code == 200
assert requests.get(f"{BASE_URL}/ready", timeout=5).status_code == 200
info = requests.get(f"{BASE_URL}/model-info", timeout=5).json()

res = requests.post(
    f"{BASE_URL}/predict",
    json={"mode": "historical_replay", "station_id": "Aotizhongxin", "forecast_origin": origin},
    headers=HEADERS,
    timeout=10,
)
assert res.status_code == 200, f"Predict failed: {res.status_code} {res.text}"
body = res.json()
diff = abs(body["predicted_pm25"] - example["expected_predictions"][0])
assert diff < 1e-2, f"Mismatch: {diff}"

print(f"SMOKE TEST PASSED on {BASE_URL} | model={info['model_name']}:{info['model_version']} | "
      f"pm25={body['predicted_pm25']} (diff={diff:.2e})")