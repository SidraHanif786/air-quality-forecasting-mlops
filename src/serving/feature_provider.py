import os
import threading
from datetime import datetime
import numpy as np
import pandas as pd
from feast import FeatureStore


class FeatureUnavailableError(Exception):
    def __init__(self, message: str, status_code: int = 422):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class FeastFeatureProvider:
    """Thread-safe Feast retrieval via FeatureService pm25_forecasting_v1."""

    def __init__(self, repo_path: str = None, feature_columns=None):
        self.repo_path = repo_path or os.getenv("FEAST_REPO_PATH", "feature_store/feature_repo")
        self.feature_service_name = os.getenv("FEAST_FEATURE_SERVICE", "pm25_forecasting_v1")
        self.feature_version = self.feature_service_name
        self.store = FeatureStore(repo_path=self.repo_path)
        self.feature_service = self.store.get_feature_service(self.feature_service_name)
        self._lock = threading.Lock()

        if feature_columns is not None:
            self.feature_columns = list(feature_columns)
        else:
            from src.features.preprocessing import FEATURE_COLUMNS
            self.feature_columns = list(FEATURE_COLUMNS)

    def is_ready(self) -> bool:
        return self.store is not None and self.feature_service is not None and os.path.isdir(self.repo_path)

    def get_historical_vector(self, station_id: str, origin_utc: datetime) -> pd.DataFrame:
        entity_df = pd.DataFrame(
            {"station_id": [station_id], "event_timestamp": [pd.Timestamp(origin_utc)]}
        )
        try:
            with self._lock:
                result_df = self.store.get_historical_features(
                    entity_df=entity_df,
                    features=self.feature_service,
                ).to_df()
        except Exception as exc:
            raise FeatureUnavailableError(f"Feast historical lookup failed: {exc}", 503)

        if result_df.empty:
            raise FeatureUnavailableError("No historical features found for requested hour.", 422)

        if "pm25_current" in result_df.columns and "PM2.5" not in result_df.columns:
            result_df = result_df.rename(columns={"pm25_current": "PM2.5"})

        missing_cols = [c for c in self.feature_columns if c not in result_df.columns]
        if missing_cols:
            raise FeatureUnavailableError(f"Missing feature columns: {missing_cols}", 422)

        vec = result_df[self.feature_columns].iloc[[0]].copy()
        arr = vec.to_numpy(dtype=float)
        if np.isnan(arr).any() or not np.isfinite(arr).all():
            raise FeatureUnavailableError(
                "Requested historical hour has missing/null or non-finite feature values.",
                422,
            )
        return vec

    def get_live_vector(self, station_id: str) -> pd.DataFrame:
        """Uses trusted real clock via Student 1's validator; rejects 2017 archive as stale (503)."""
        try:
            with self._lock:
                online = self.store.get_online_features(
                    features=self.feature_service,
                    entity_rows=[{"station_id": station_id}],
                ).to_df()
        except Exception as exc:
            raise FeatureUnavailableError(f"Online feature store unavailable: {exc}", 503)

        try:
            from feature_store.validation import validate_online_features
            validate_online_features(online)
        except ImportError:
            raise FeatureUnavailableError(
                "Live mode rejected: historical 2013-2017 archive snapshot is stale relative to real clock.", 503
            )
        except Exception as exc:
            raise FeatureUnavailableError(f"Live features failed freshness check: {exc}", 503)

        if "pm25_current" in online.columns and "PM2.5" not in online.columns:
            online = online.rename(columns={"pm25_current": "PM2.5"})
        return online[self.feature_columns].iloc[[0]].copy()