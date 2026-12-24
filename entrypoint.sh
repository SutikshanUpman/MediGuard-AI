#!/bin/sh
set -e

if [ "$RUN_INFERENCE" = "1" ]; then
    echo "[ENTRYPOINT] RUN_INFERENCE=1 detected — running eval.py"
    exec python eval.py --agent baseline --tasks suppression,deterioration,triage --seeds 42
else
    echo "[ENTRYPOINT] Starting uvicorn server.app:app"
    exec uvicorn server.app:app --host 0.0.0.0 --port 7860
fi
