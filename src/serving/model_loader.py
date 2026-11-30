import json
import os
import mlflow.sklearn


class ModelLoader:
    """Loads Random Forest 1 (150 trees, depth 12, min_leaf 3) once during startup."""

    def __init__(self):
        self.model = None
        self.model_uri = os.getenv("MLFLOW_MODEL_URI", "artifacts/staged_model")
        self.model_name = os.getenv("MODEL_NAME", "air-quality-pm25-aotizhongxin")
        self.model_version = os.getenv("MODEL_VERSION", "1")
        self.approval_status = os.getenv("APPROVAL_STATUS", "pending_review")
        self.deployment_approved = os.getenv("DEPLOYMENT_APPROVED", "false").lower() == "true"
        self.serving_mode = os.getenv("SERVING_MODE", "historical_replay")
        self.feature_version = os.getenv("FEATURE_VERSION", "pm25_forecasting_v1")
        self.feature_columns = None
        self._load_candidate_meta()
        self.load()

    def _load_candidate_meta(self):
        meta_path = os.getenv("REGISTRY_CANDIDATE_PATH", "reports/models/registry_candidate.json")
        if os.path.exists(meta_path):
            with open(meta_path, encoding="utf-8") as fh:
                data = json.load(fh)
            self.model_name = data.get("model_name", self.model_name)
            self.model_version = str(data.get("model_version", self.model_version))
            self.feature_columns = data.get("feature_columns")

    def load(self):
        if not os.path.exists(self.model_uri) and self.model_uri.startswith("models:/"):
            from src.models.tracking import configure_tracking
            configure_tracking()
        self.model = mlflow.sklearn.load_model(self.model_uri)

    def metadata(self) -> dict:
        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "model_uri": self.model_uri,
            "algorithm": "RandomForestRegressor (150 trees, max_depth=12, min_samples_leaf=3)",
            "station_id": "Aotizhongxin",
            "horizon_hours": 1,
            "feature_count": 19,
            "serving_mode": self.serving_mode,
            "feature_version": self.feature_version,
            "baseline_test_mae": 10.278413,
            "baseline_test_rmse": 18.737643,
            "approval_status": self.approval_status,
            "deployment_approved": self.deployment_approved,
        }