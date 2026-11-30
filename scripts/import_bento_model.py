import os
import bentoml.mlflow

model_uri = os.getenv("MLFLOW_MODEL_URI", "artifacts/staged_model")
if model_uri.startswith("models:/"):
    from src.models.tracking import configure_tracking
    configure_tracking()

saved = bentoml.mlflow.import_model(name="air_quality_pm25", model_uri=model_uri)
print(f"PIN THIS EXACT BENTO MODEL TAG: {saved.tag}")