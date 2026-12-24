#!/bin/sh
set -e

PORT="${PORT:-7860}"

if [ "$RUN_INFERENCE" = "1" ]; then
    echo "[ENTRYPOINT] RUN_INFERENCE=1 detected — running eval.py"
    exec python eval.py --agent baseline --tasks suppression,deterioration,triage --seeds 42
else
    echo "[ENTRYPOINT] Starting uvicorn server.app:app on 0.0.0.0:${PORT}"
    exec uvicorn server.app:app --host 0.0.0.0 --port "${PORT}"
fi
