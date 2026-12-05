import glob
import json
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import pytest
from src.serving.app import create_app


@pytest.fixture
def example_data():
    with open("reports/models/prediction_example.json", encoding="utf-8") as fh:
        return json.load(fh)


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_health_and_ready(client):
    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code == 200


def test_model_info_metadata(client):
    res = client.get("/model-info")
    assert res.status_code == 200, res.get_json()
    body = res.get_json()
    assert body["model_name"] == "air-quality-pm25-aotizhongxin"
    assert body["feature_count"] == 19
    assert body["horizon_hours"] == 1
    assert abs(body["baseline_test_mae"] - 10.278413) < 1e-5


def test_historical_replay_matches_example(client, example_data):
    origin = example_data["forecast_origins"][0]
    if "+" not in origin and "Z" not in origin:
        origin += "+08:00"
    res = client.post("/predict", json={
        "mode": "historical_replay",
        "station_id": "Aotizhongxin",
        "forecast_origin": origin,
    })
    assert res.status_code == 200, res.get_json()
    body = res.get_json()
    assert body["mode"] == "historical_replay"
    assert body["units"] == "micrograms/m3"
    assert abs(body["predicted_pm25"] - example_data["expected_predictions"][0]) < 1e-2


def test_malformed_json_returns_400(client):
    assert client.post("/predict", data="{bad json", content_type="application/json").status_code == 400


def test_unsupported_station_returns_400(client):
    res = client.post("/predict", json={
        "mode": "historical_replay", "station_id": "UnknownStation", "forecast_origin": "2015-03-01T00:00:00+08:00"
    })
    assert res.status_code == 400


def test_naive_or_non_hourly_timestamp_returns_400(client):
    assert client.post("/predict", json={
        "mode": "historical_replay", "station_id": "Aotizhongxin", "forecast_origin": "2015-03-01T00:00:00"
    }).status_code == 400
    assert client.post("/predict", json={
        "mode": "historical_replay", "station_id": "Aotizhongxin", "forecast_origin": "2015-03-01T00:15:00+08:00"
    }).status_code == 400


def test_out_of_range_historical_hour_returns_422(client):
    res = client.post("/predict", json={
        "mode": "historical_replay", "station_id": "Aotizhongxin", "forecast_origin": "2010-01-01T00:00:00+08:00"
    })
    assert res.status_code == 422


def test_in_range_missing_pm25_hour_returns_422(client):
    """Finds one of the 925 missing/incomplete hours inside 2013-2017 and verifies 422 rejection."""
    parquets = glob.glob("data/processed/*.parquet")
    if not parquets:
        pytest.skip("Processed feature parquet not present locally.")
    df = pd.read_parquet(parquets[0])
    # Check for any row containing NaN in feature columns
    null_rows = df[df.isna().any(axis=1)]
    if null_rows.empty:
        # Early 2013-03-01T00:00:00+08:00 lacks causal 24h lag features -> should be 422
        missing_ts = "2013-03-01T00:00:00+08:00"
    else:
        ts_col = "event_timestamp" if "event_timestamp" in df.columns else df.columns[0]
        missing_ts = pd.Timestamp(null_rows[ts_col].iloc[0]).tz_convert("UTC").isoformat()
    res = client.post("/predict", json={
        "mode": "historical_replay", "station_id": "Aotizhongxin", "forecast_origin": missing_ts
    })
    assert res.status_code == 422


def test_live_mode_rejects_stale_archive_503(client):
    assert client.post("/predict", json={"mode": "live", "station_id": "Aotizhongxin"}).status_code == 503


def test_oversized_payload_returns_413(client):
    assert client.post("/predict", data="x" * 20000, content_type="application/json").status_code == 413


def test_auth_required_when_configured(monkeypatch):
    monkeypatch.setenv("API_AUTH_TOKEN", "secret-token-check")
    app = create_app()
    with app.test_client() as c:
        assert c.post("/predict", json={"mode": "live", "station_id": "Aotizhongxin"}).status_code == 401


def test_concurrent_requests_stable(example_data):
    app = create_app()
    origin = example_data["forecast_origins"][0]
    if "+" not in origin and "Z" not in origin:
        origin += "+08:00"

    def _call(_):
        with app.test_client() as c:
            return c.post("/predict", json={
                "mode": "historical_replay", "station_id": "Aotizhongxin", "forecast_origin": origin
            }).status_code

    with ThreadPoolExecutor(max_workers=4) as ex:
        assert all(code == 200 for code in ex.map(_call, range(8)))

@pytest.fixture(scope="session", autouse=True)
def _apply_feast_registry_for_ci():
    import os
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    feast_bin = shutil.which("feast") or os.path.join(
        os.path.dirname(sys.executable), "feast"
    )
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{repo_root}{os.pathsep}{existing}" if existing else str(repo_root)
    )
    subprocess.run(
        [feast_bin, "apply"],
        cwd=repo_root / "feature_store" / "feature_repo",
        env=env,
        check=True,
    )
