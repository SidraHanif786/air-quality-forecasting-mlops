import json
import logging
import os
import time
import uuid
from datetime import datetime, timezone
from flask import Flask, Response, jsonify, request
from prometheus_client import Counter, Gauge, Histogram, CONTENT_TYPE_LATEST, generate_latest
from src.serving.feature_provider import FeastFeatureProvider, FeatureUnavailableError
from src.serving.model_loader import ModelLoader
from src.serving.schemas import ValidationError, build_prediction_response, validate_predict_request

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(message)s")
logger = logging.getLogger("air-quality-api")

REQ_COUNT = Counter("api_requests_total", "Total HTTP requests", ["endpoint", "method", "status"])
ERR_COUNT = Counter("api_errors_total", "Total HTTP error responses", ["endpoint", "status"])
FEATURE_FAILS = Counter("feature_retrieval_failures_total", "Feature retrieval failures", ["reason"])
POLLUTION_ALERTS = Counter("pm25_threshold_exceeded_total", "Predictions exceeding educational PM2.5 threshold")
PRED_LATENCY = Histogram("prediction_latency_seconds", "Prediction latency in seconds")
PRED_VALUE = Histogram(
    "predicted_pm25_concentration", "Predicted PM2.5 distribution (ug/m3)",
    buckets=(10, 25, 50, 75, 100, 150, 250, 500)
)
READY_GAUGE = Gauge("service_ready_status", "1 when model and feature store are ready, else 0")
MODEL_INFO_GAUGE = Gauge("deployed_model_info", "Deployed model metadata", ["model_name", "model_version"])


def _log_json(event: str, **fields):
    fields["event"] = event
    fields["ts"] = datetime.now(timezone.utc).isoformat()
    fields["pod"] = os.getenv("HOSTNAME", "local")
    logger.info(json.dumps(fields))


def create_app(loader=None, provider=None) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = int(os.getenv("MAX_REQUEST_BYTES", 16384))

    api_token = os.getenv("API_AUTH_TOKEN", "")
    metrics_token = os.getenv("METRICS_AUTH_TOKEN", "")
    pm25_threshold = float(os.getenv("PM25_ALERT_THRESHOLD", "75.0"))
    pred_log_path = os.getenv("PREDICTION_LOG_PATH", "reports/monitoring/prediction_logs.jsonl")

    app.loader = loader if loader is not None else ModelLoader()
    app.provider = provider if provider is not None else FeastFeatureProvider(
        feature_columns=app.loader.feature_columns
    )

    is_ready = app.loader.model is not None and app.provider.is_ready()
    READY_GAUGE.set(1 if is_ready else 0)
    meta = app.loader.metadata()
    MODEL_INFO_GAUGE.labels(meta["model_name"], meta["model_version"]).set(1)

    @app.errorhandler(413)
    def handle_413(_err):
        ERR_COUNT.labels(request.path, "413").inc()
        REQ_COUNT.labels(request.path, request.method, "413").inc()
        return jsonify({"error": "Request payload too large."}), 413

    @app.route("/health", methods=["GET"])
    def health():
        REQ_COUNT.labels("/health", "GET", "200").inc()
        return jsonify({"status": "alive", "pod": os.getenv("HOSTNAME", "local")}), 200

    @app.route("/ready", methods=["GET"])
    def ready():
        ok = app.loader.model is not None and app.provider.is_ready()
        READY_GAUGE.set(1 if ok else 0)
        code = 200 if ok else 503
        REQ_COUNT.labels("/ready", "GET", str(code)).inc()
        return jsonify({"ready": ok, "model_loaded": app.loader.model is not None}), code

    @app.route("/model-info", methods=["GET"])
    def model_info():
        REQ_COUNT.labels("/model-info", "GET", "200").inc()
        return jsonify(app.loader.metadata()), 200

    @app.route("/predict", methods=["POST"])
    def predict():
        req_id = str(uuid.uuid4())
        start = time.perf_counter()

        if api_token:
            if request.headers.get("Authorization", "") != f"Bearer {api_token}":
                ERR_COUNT.labels("/predict", "401").inc()
                REQ_COUNT.labels("/predict", "POST", "401").inc()
                return jsonify({"request_id": req_id, "error": "Unauthorized"}), 401

        if app.loader.model is None or not app.provider.is_ready():
            ERR_COUNT.labels("/predict", "503").inc()
            REQ_COUNT.labels("/predict", "POST", "503").inc()
            return jsonify({"request_id": req_id, "error": "Model or feature store unavailable"}), 503

        payload = request.get_json(silent=True)
        if payload is None:
            ERR_COUNT.labels("/predict", "400").inc()
            REQ_COUNT.labels("/predict", "POST", "400").inc()
            return jsonify({"request_id": req_id, "error": "Malformed or missing JSON body."}), 400

        try:
            validated = validate_predict_request(payload)
            if validated["mode"] == "historical_replay":
                vec = app.provider.get_historical_vector(
                    validated["station_id"], validated["forecast_origin_utc"]
                )
                note = "Historical replay: features aligned to event-time origin t (archive 2013-03-01 to 2017-02-28)."
            else:
                vec = app.provider.get_live_vector(validated["station_id"])
                note = "Live mode: validated against trusted server clock."

            pred_val = float(app.loader.model.predict(vec)[0])
            elapsed = time.perf_counter() - start
            PRED_LATENCY.observe(elapsed)
            PRED_VALUE.observe(pred_val)
            REQ_COUNT.labels("/predict", "POST", "200").inc()

            body, exceeded = build_prediction_response(
                req_id, validated, pred_val, app.loader.metadata(), pm25_threshold, note
            )
            if exceeded:
                POLLUTION_ALERTS.inc()

            try:
                os.makedirs(os.path.dirname(pred_log_path), exist_ok=True)
                with open(pred_log_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(body) + "\n")
            except OSError:
                pass

            _log_json(
                "prediction_served",
                request_id=req_id,
                mode=validated["mode"],
                station_id=validated["station_id"],
                predicted_pm25=body["predicted_pm25"],
                threshold_exceeded=exceeded,
                model_version=body["model_version"],
                latency_s=round(elapsed, 4),
            )
            return jsonify(body), 200

        except ValidationError as exc:
            ERR_COUNT.labels("/predict", str(exc.status_code)).inc()
            REQ_COUNT.labels("/predict", "POST", str(exc.status_code)).inc()
            return jsonify({"request_id": req_id, "error": exc.message}), exc.status_code
        except FeatureUnavailableError as exc:
            FEATURE_FAILS.labels(str(exc.status_code)).inc()
            ERR_COUNT.labels("/predict", str(exc.status_code)).inc()
            REQ_COUNT.labels("/predict", "POST", str(exc.status_code)).inc()
            return jsonify({"request_id": req_id, "error": exc.message}), exc.status_code
        except Exception:
            ERR_COUNT.labels("/predict", "500").inc()
            REQ_COUNT.labels("/predict", "POST", "500").inc()
            _log_json("prediction_internal_error", request_id=req_id)
            return jsonify({"request_id": req_id, "error": "Internal serving error."}), 500

    @app.route("/metrics", methods=["GET"])
    def metrics():
        if metrics_token and request.headers.get("X-Metrics-Token") != metrics_token:
            return jsonify({"error": "Forbidden"}), 403
        return Response(generate_latest(), mimetype=CONTENT_TYPE_LATEST)

    return app