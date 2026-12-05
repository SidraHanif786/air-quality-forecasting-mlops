#!/usr/bin/env bash
set -euo pipefail

mkdir -p /tmp/feast_registry /tmp/monitoring
(cd /app/feature_store/feature_repo && feast apply)

exec gunicorn \
  --bind 0.0.0.0:8000 \
  --workers 1 \
  --threads 4 \
  --timeout 60 \
  --access-logfile - \
  "src.serving.app:create_app()"