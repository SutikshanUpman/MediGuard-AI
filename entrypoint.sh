#!/bin/sh
set -e

if [ "$RUN_INFERENCE" = "1" ]; then
    echo "[ENTRYPOINT] RUN_INFERENCE=1 detected — running baseline smoke evaluation"
    exec python -c "from mediguard import MediGuardEnv; from agents.baseline import baseline_agent, triage_baseline; [print(t, (lambda e: (lambda o: ([e.step(triage_baseline(o, e.get_feature_summary()) if t=='triage' else baseline_agent(o, e.get_feature_summary())) for _ in range(e.episode_length)], e.get_task_metrics()['score']))(e.reset()))(MediGuardEnv(t))[1]) for t in ('suppression','deterioration','triage')]"
else
    echo "[ENTRYPOINT] Starting uvicorn server.app:app"
    exec uvicorn server.app:app --host 0.0.0.0 --port 7860
fi
