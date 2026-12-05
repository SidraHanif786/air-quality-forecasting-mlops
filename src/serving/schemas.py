from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Tuple

SUPPORTED_STATIONS = {"Aotizhongxin"}
SUPPORTED_MODES = {"historical_replay", "live"}
HORIZON_HOURS = 1
UNITS = "micrograms/m3"
ARCHIVE_START_UTC = datetime(2013, 3, 1, 0, 0, tzinfo=timezone.utc)
ARCHIVE_END_UTC = datetime(2017, 2, 28, 23, 0, tzinfo=timezone.utc)


class ValidationError(Exception):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def validate_predict_request(payload: Any) -> Dict[str, Any]:
    """Shared request validator used by both Flask API and BentoML AirQualityService."""
    if not isinstance(payload, dict):
        raise ValidationError("Request body must be a JSON object.", 400)

    allowed_fields = {"mode", "station_id", "forecast_origin"}
    extra = set(payload.keys()) - allowed_fields
    if extra:
        raise ValidationError(f"Unexpected fields: {sorted(extra)}", 400)

    mode = payload.get("mode")
    if mode not in SUPPORTED_MODES:
        raise ValidationError(f"Unsupported mode '{mode}'. Allowed: {sorted(SUPPORTED_MODES)}", 400)

    station_id = payload.get("station_id")
    if station_id not in SUPPORTED_STATIONS:
        raise ValidationError(f"Unsupported station_id '{station_id}'. Allowed: {sorted(SUPPORTED_STATIONS)}", 400)

    if mode == "historical_replay":
        raw_origin = payload.get("forecast_origin")
        if not isinstance(raw_origin, str) or not raw_origin.strip():
            raise ValidationError("'forecast_origin' is required for historical_replay.", 400)
        try:
            origin_dt = datetime.fromisoformat(raw_origin)
        except ValueError as exc:
            raise ValidationError(f"Invalid ISO-8601 timestamp: {exc}", 400)

        if origin_dt.tzinfo is None or origin_dt.utcoffset() is None:
            raise ValidationError("'forecast_origin' must include timezone offset (e.g. +08:00).", 400)
        if origin_dt.minute != 0 or origin_dt.second != 0 or origin_dt.microsecond != 0:
            raise ValidationError("'forecast_origin' must be on an exact hourly boundary (MM:SS = 00:00).", 400)

        origin_utc = origin_dt.astimezone(timezone.utc)
        target_dt = origin_dt + timedelta(hours=HORIZON_HOURS)
        return {
            "mode": mode,
            "station_id": station_id,
            "forecast_origin_iso": origin_dt.isoformat(),
            "forecast_origin_utc": origin_utc,
            "target_timestamp_iso": target_dt.isoformat(),
        }

    # live mode: caller NEVER supplies freshness reference time
    return {"mode": "live", "station_id": station_id}


def build_prediction_response(
    request_id: str,
    validated: Dict[str, Any],
    predicted_pm25: float,
    model_meta: Dict[str, Any],
    threshold: float,
    freshness_note: str,
) -> Tuple[Dict[str, Any], bool]:
    exceeded = bool(predicted_pm25 >= threshold)
    body = {
        "request_id": request_id,
        "mode": validated["mode"],
        "station_id": validated["station_id"],
        "forecast_origin": validated.get("forecast_origin_iso"),
        "target_timestamp": validated.get("target_timestamp_iso"),
        "horizon_hours": HORIZON_HOURS,
        "predicted_pm25": round(float(predicted_pm25), 4),
        "units": UNITS,
        "model_name": model_meta["model_name"],
        "model_version": model_meta["model_version"],
        "feature_version": model_meta["feature_version"],
        "educational_threshold_ug_m3": threshold,
        "threshold_exceeded": exceeded,
        "threshold_disclaimer": "Educational concentration threshold; not an official AQI or health advisory.",
        "event_time_eligibility": freshness_note,
    }
    return body, exceeded