import os
import uuid
import bentoml
import bentoml.mlflow
from pydantic import BaseModel
from src.serving.feature_provider import FeastFeatureProvider
from src.serving.schemas import build_prediction_response, validate_predict_request

PINNED_BENTO_MODEL_TAG = os.getenv("BENTO_MODEL_TAG", "air_quality_pm25:latest")


class ReplayRequest(BaseModel):
    mode: str = "historical_replay"
    station_id: str = "Aotizhongxin"
    forecast_origin: str


@bentoml.service(name="air_quality_service", traffic={"timeout": 30})
class AirQualityService:
    bento_model = bentoml.models.BentoModel(PINNED_BENTO_MODEL_TAG)

    def __init__(self) -> None:
        self.model = bentoml.mlflow.load_model(self.bento_model)
        feature_columns = self.model.metadata.get_input_schema().input_names()
        self.provider = FeastFeatureProvider(feature_columns=feature_columns)
        self.threshold = float(os.getenv("PM25_ALERT_THRESHOLD", "75.0"))
        self.meta = {
            "model_name": "air-quality-pm25-aotizhongxin",
            "model_version": "1",
            "feature_version": "pm25_forecasting_v1",
            "bento_model_tag": str(self.bento_model.tag),
        }

    @bentoml.api
    def predict(self, payload: ReplayRequest) -> dict:
        validated = validate_predict_request(payload.model_dump())
        vec = self.provider.get_historical_vector(
            validated["station_id"], validated["forecast_origin_utc"]
        )
        pred_val = float(self.model.predict(vec)[0])
        body, _ = build_prediction_response(
            str(uuid.uuid4()),
            validated,
            pred_val,
            self.meta,
            self.threshold,
            "Historical replay via BentoML AirQualityService.",
        )
        body["serving_framework"] = "BentoML"
        return body