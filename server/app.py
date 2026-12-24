"""
MediGuard-AI — OpenEnv FastAPI server and zero-build clinical telemetry console.

Serves:
  - Clinical bedside/central-station console at ``GET /`` (static HTML/CSS/JS
    under ``server/static/``, zero Gradio runtime overhead or theme collisions).
  - Console JSON API under ``/api/ui/*`` (``status``, ``reset``, ``step``, ``run``).
  - OpenEnv REST endpoints: ``/health``, ``/reset``, ``/step``, ``/state``, ``/score``.
  - Backward-compatible ``demo_reset`` / ``demo_step`` helpers used by tests.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from agents.baseline import baseline_agent, triage_baseline
from agents.llm_agent import LLMAgent
from agents.rl_agent import RLPolicyAgent, resolve_checkpoint
from mediguard.config import (
    ACTION_LABELS,
    ACTIVITY_NAMES,
    DEFAULT_SEED,
    EPISODE_LENGTH,
    NORM_RANGES,
    TASKS,
    VITAL_KEYS,
    denormalize_vital,
)
from mediguard.env import MediGuardEnv
from mediguard.gym_wrapper import MediGuardGymEnv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
MODELS_DIR = PROJECT_ROOT / "models"

MODE_RL = "RL Agent (PPO)"
MODE_RULE = "Rule-Based"
MODE_LLM = "Groq LLM"
MODE_MANUAL = "Manual"
MODE_CHOICES = (MODE_RL, MODE_RULE, MODE_LLM, MODE_MANUAL)

_SHIFT_META: List[Tuple[str, str, str, int]] = [
    ("heart_rate", "HR", " bpm", 0),
    ("systolic_bp", "SysBP", "", 0),
    ("diastolic_bp", "DiaBP", "", 0),
    ("spo2", "SpO2", "%", 1),
    ("respiratory_rate", "RR", "", 0),
    ("temperature", "Temp", "C", 1),
]

# Thread-safe shared episode state
_state_lock = threading.Lock()
_env: Optional[Union[MediGuardEnv, MediGuardGymEnv]] = None
_current_task: str = "deterioration"
_current_mode: str = MODE_RL
_current_seed: int = 30000
_current_randomize: bool = True
_step_count: int = 0
_total_reward: float = 0.0
_last_reward: Optional[float] = None
_last_action: Optional[Union[int, List[int]]] = None
_last_probs: Optional[Any] = None
_last_latency_ms: Optional[float] = None
_last_reason: str = ""
_last_notice: str = ""
_recent_actions: List[Any] = []
_series: List[Dict[str, Any]] = []
_events: List[Dict[str, Any]] = []
_episode_log: List[str] = []
_last_obs: Optional[Any] = None
_last_summary: Optional[Any] = None
_rl_cache: Dict[str, Tuple[RLPolicyAgent, str]] = {}
_llm_agent: Optional[LLMAgent] = None


def _has_groq_key() -> bool:
    return bool(os.getenv("GROQ_API_KEY") or os.getenv("API_KEY"))


def _canonical_mode(mode: str) -> str:
    if mode in ("RL Agent", MODE_RL):
        return MODE_RL
    if mode in (MODE_RULE, MODE_LLM, MODE_MANUAL):
        return mode
    return MODE_RULE


def _core_env(env: Union[MediGuardEnv, MediGuardGymEnv]) -> MediGuardEnv:
    return env._env if isinstance(env, MediGuardGymEnv) else env  # noqa: SLF001


def _available_rl_tasks() -> List[str]:
    return [t for t in TASKS if list(MODELS_DIR.glob(f"{t}/seed_*/best.pt"))]


def _get_rl_agent(task: str) -> Tuple[Optional[RLPolicyAgent], Optional[str], Optional[str]]:
    """Return ``(agent, ckpt_path, error_notice)`` without raising on missing weights."""
    if task in _rl_cache:
        agent, path_str = _rl_cache[task]
        return agent, path_str, None

    if list(MODELS_DIR.glob(f"{task}/seed_*/best.pt")):
        try:
            from eval import _load_best_rl_agent

            agent, path_str = _load_best_rl_agent(task, models_dir=MODELS_DIR)
            _rl_cache[task] = (agent, path_str)
            return agent, path_str, None
        except Exception as exc:
            return None, None, f"RL load failed for {task}: {type(exc).__name__}"

    ckpt = resolve_checkpoint(task, models_dir=MODELS_DIR)
    if ckpt is None:
        return (
            None,
            None,
            f"RL weights unavailable for {task}. Add models/{task}/seed_0/best.pt or set MEDIGUARD_HF_MODEL_REPO.",
        )

    try:
        agent = RLPolicyAgent(ckpt, device="cpu")
        path_str = str(ckpt)
        _rl_cache[task] = (agent, path_str)
        return agent, path_str, None
    except Exception as exc:
        return None, None, f"RL load failed for {task}: {type(exc).__name__}"


def _get_llm_agent(task: str) -> LLMAgent:
    global _llm_agent
    interval = 7.0 if task == "triage" else 6.5
    if _llm_agent is None:
        _llm_agent = LLMAgent(provider="groq", min_interval=interval)
    else:
        _llm_agent.min_interval = interval
    return _llm_agent


def _parse_action(action_raw: Any, task: str) -> Union[int, List[int]]:
    label_map = {"IGNORE": 0, "VERIFY": 1, "ALERT": 2}
    if task == "triage":
        if isinstance(action_raw, list):
            parsed = [max(0, min(2, int(label_map.get(str(a).upper(), a)))) for a in action_raw]
        elif isinstance(action_raw, str) and "," in action_raw:
            parts = [p.strip() for p in action_raw.split(",") if p.strip()]
            parsed = [max(0, min(2, int(label_map.get(p.upper(), p)))) for p in parts]
        elif isinstance(action_raw, (int, float)):
            parsed = [max(0, min(2, int(action_raw)))] * 4
        else:
            parsed = [1, 1, 1, 1]
        while len(parsed) < 4:
            parsed.append(0)
        return parsed[:4]

    if isinstance(action_raw, list) and action_raw:
        return _parse_action(action_raw[0], "suppression")
    if isinstance(action_raw, str):
        token = action_raw.strip().upper()
        if token in label_map:
            return label_map[token]
        return max(0, min(2, int(token[0])))
    return max(0, min(2, int(action_raw)))


def _clinical_triplet(summary: Dict[str, Any], key: str, prec: int = 0) -> Tuple[float, float, float]:
    idx = VITAL_KEYS.index(key)
    lo, hi = NORM_RANGES[key]
    span = hi - lo
    val = denormalize_vital(key, float(summary["vitals"][idx]))
    med = denormalize_vital(key, float(summary["rolling_median"][idx]))
    dlt = float(summary["signed_deltas"][idx]) * span
    return round(val, prec), round(dlt, prec), round(med, prec)


def _format_key_shift(summary: Dict[str, Any]) -> str:
    """Return the largest causal normalized deviation in physical units (label-free)."""
    deltas = summary["signed_deltas"]
    best_i = max(range(len(deltas)), key=lambda i: abs(float(deltas[i])))
    key, short, unit, prec = _SHIFT_META[best_i]
    lo, hi = NORM_RANGES[key]
    phys = float(deltas[best_i]) * (hi - lo)
    return f"{short} {phys:+.{prec}f}{unit}"


def _serialize_patient(summary: Dict[str, Any], idx: int) -> Dict[str, Any]:
    hr, d_hr, m_hr = _clinical_triplet(summary, "heart_rate", 0)
    sbp, d_sbp, m_sbp = _clinical_triplet(summary, "systolic_bp", 0)
    dbp, d_dbp, _ = _clinical_triplet(summary, "diastolic_bp", 0)
    spo2, d_spo2, m_spo2 = _clinical_triplet(summary, "spo2", 1)
    rr, d_rr, _ = _clinical_triplet(summary, "respiratory_rate", 0)
    temp, d_temp, _ = _clinical_triplet(summary, "temperature", 1)
    act_id = int(summary["activity"])
    return {
        "id": f"P{idx}",
        "hr": hr,
        "d_hr": d_hr,
        "med_hr": m_hr,
        "sbp": sbp,
        "d_sbp": d_sbp,
        "med_sbp": m_sbp,
        "dbp": dbp,
        "d_dbp": d_dbp,
        "spo2": spo2,
        "d_spo2": d_spo2,
        "med_spo2": m_spo2,
        "rr": rr,
        "d_rr": d_rr,
        "temp": temp,
        "d_temp": d_temp,
        "baseline_delta": round(float(summary["baseline_delta"]), 4),
        "activity": act_id,
        "activity_name": ACTIVITY_NAMES.get(act_id, "unknown"),
        "key_shift": _format_key_shift(summary),
    }


def _serialize_summaries(summary: Any, task: str) -> List[Dict[str, Any]]:
    if task == "triage":
        return [_serialize_patient(s, i) for i, s in enumerate(summary)]
    return [_serialize_patient(summary, 0)]


def _summaries_to_obs(summary: Any, task: str) -> Any:
    def _one(s: Dict[str, Any]) -> Dict[str, Any]:
        v = s["vitals"]
        return {
            "heart_rate": float(v[0]),
            "systolic_bp": float(v[1]),
            "diastolic_bp": float(v[2]),
            "spo2": float(v[3]),
            "respiratory_rate": float(v[4]),
            "temperature": float(v[5]),
            "baseline_delta": float(s["baseline_delta"]),
            "hours_observed": float(s["step"]) / 10.0,
            "activity": int(s["activity"]),
        }

    return [_one(item) for item in summary] if task == "triage" else _one(summary)


def _initial_notice(task: str, mode: str) -> str:
    if mode == MODE_LLM and not _has_groq_key():
        return "GROQ_API_KEY is not set. Add it in .env or Space secrets to enable Groq LLM."
    if mode == MODE_RL:
        _, _, err = _get_rl_agent(task)
        return err or ""
    return ""


def _record_series_point(
    summary: Any,
    task: str,
    step: int,
    action: Optional[Union[int, List[int]]],
    reward: Optional[float],
    latency_ms: Optional[float],
) -> List[Dict[str, Any]]:
    patients = _serialize_summaries(summary, task)
    _series.append(
        {
            "step": step,
            "action": action,
            "reward": round(reward, 4) if reward is not None else None,
            "latency_ms": round(latency_ms, 2) if latency_ms is not None else None,
            "patients": patients,
        }
    )
    if len(_series) > EPISODE_LENGTH + 1:
        del _series[: -(EPISODE_LENGTH + 1)]
    return patients


def _serialize_probs(probs: Any) -> Optional[Any]:
    if probs is None:
        return None
    return probs.tolist() if hasattr(probs, "tolist") else probs


def _capabilities() -> Dict[str, Any]:
    rl_tasks = _available_rl_tasks()
    hf_repo = os.getenv("MEDIGUARD_HF_MODEL_REPO", "").strip() or None
    return {
        "groq_key_present": _has_groq_key(),
        "rl_tasks_local": rl_tasks,
        "rl_available": bool(rl_tasks or hf_repo),
        "hf_model_repo": hf_repo,
        "modes": list(MODE_CHOICES),
        "tasks": list(TASKS),
    }


def _build_ui_snapshot() -> Dict[str, Any]:
    """Build JSON snapshot for the console (caller must hold ``_state_lock``)."""
    metrics = _core_env(_env).get_task_metrics() if (_env is not None and _step_count > 0) else None
    current = _serialize_summaries(_last_summary, _current_task) if _last_summary is not None else []
    mean_r = round(_total_reward / _step_count, 4) if _step_count > 0 else None
    return {
        "task": _current_task,
        "agent_mode": _current_mode,
        "seed": _current_seed,
        "randomize": _current_randomize,
        "step": _step_count,
        "episode_length": EPISODE_LENGTH,
        "done": _step_count >= EPISODE_LENGTH,
        "last_action": _last_action,
        "last_probs": _serialize_probs(_last_probs),
        "last_reward": round(_last_reward, 4) if _last_reward is not None else None,
        "mean_reward": mean_r,
        "last_latency_ms": round(_last_latency_ms, 2) if _last_latency_ms is not None else None,
        "last_reason": _last_reason,
        "notice": _last_notice,
        "current": current,
        "series": list(_series),
        "events": list(_events),
        "metrics": metrics,
        "capabilities": _capabilities(),
    }


def _reset_episode(task: str, seed: int, mode: str, randomize: bool) -> None:
    """Initialize episode state (caller must hold ``_state_lock``)."""
    global _env, _current_task, _current_mode, _current_seed, _current_randomize
    global _step_count, _total_reward, _last_reward, _last_action, _last_probs
    global _last_latency_ms, _last_reason, _last_notice, _recent_actions
    global _series, _events, _episode_log, _last_obs, _last_summary

    _current_task = task
    _current_mode = mode
    _current_seed = seed
    _current_randomize = randomize
    _step_count = 0
    _total_reward = 0.0
    _last_reward = None
    _last_action = None
    _last_probs = None
    _last_latency_ms = None
    _last_reason = ""
    _last_notice = _initial_notice(task, mode)
    _recent_actions = []
    _series = []
    _events = []
    _episode_log = [f"[RESET] task={task} seed={seed} randomize={randomize} agent={mode}"]

    if mode == MODE_RL:
        gym_env = MediGuardGymEnv(task=task, seed=seed, randomize=randomize)
        vec_obs, _ = gym_env.reset(seed=seed)
        _env = gym_env
        _last_obs = vec_obs
    else:
        raw_env = MediGuardEnv(task=task, seed=seed, randomize=randomize)
        obs = raw_env.reset(seed=seed)
        _env = raw_env
        _last_obs = obs

    _last_summary = _core_env(_env).get_feature_summary()
    _record_series_point(_last_summary, task, 0, None, None, None)


def _select_step_action(
    env: Union[MediGuardEnv, MediGuardGymEnv],
    obs: Any,
    task: str,
    mode: str,
    manual_action: Any,
    manual_triage: Any,
) -> Tuple[Union[int, List[int]], Optional[Any], str, str, float]:
    summaries = _core_env(env).get_feature_summary()
    t0 = time.perf_counter()

    if mode == MODE_MANUAL:
        raw = manual_triage if task == "triage" else (manual_action if manual_action is not None else "VERIFY")
        try:
            act = _parse_action(raw, task)
        except Exception:
            act = [0, 0, 0, 0] if task == "triage" else 1
        return act, None, "Manual input", "", (time.perf_counter() - t0) * 1000.0

    if mode == MODE_RL:
        rl_agent, ckpt_path, err = _get_rl_agent(task)
        if rl_agent is not None and isinstance(env, MediGuardGymEnv):
            act, probs = rl_agent.act(obs, deterministic=True)
            note = f"PPO ({Path(ckpt_path).parent.name})" if ckpt_path else "PPO"
            return act, probs, note, "", (time.perf_counter() - t0) * 1000.0
        dict_obs = _summaries_to_obs(summaries, task)
        act = triage_baseline(dict_obs, summaries) if task == "triage" else baseline_agent(dict_obs, summaries)
        return (
            act,
            None,
            "Rule-based fallback",
            err or "RL weights unavailable — used rule-based fallback.",
            (time.perf_counter() - t0) * 1000.0,
        )

    if mode == MODE_LLM:
        if not _has_groq_key():
            dict_obs = _summaries_to_obs(summaries, task)
            act = triage_baseline(dict_obs, summaries) if task == "triage" else baseline_agent(dict_obs, summaries)
            return (
                act,
                None,
                "Rule-based fallback",
                "GROQ_API_KEY is not set. Add it in .env or Space secrets to enable Groq LLM.",
                (time.perf_counter() - t0) * 1000.0,
            )
        try:
            llm = _get_llm_agent(task)
            act, reason = llm.act(task, summaries, _recent_actions)
            return act, None, reason or "Groq response", "", (time.perf_counter() - t0) * 1000.0
        except Exception as exc:
            dict_obs = _summaries_to_obs(summaries, task)
            act = triage_baseline(dict_obs, summaries) if task == "triage" else baseline_agent(dict_obs, summaries)
            return (
                act,
                None,
                "Rule-based fallback",
                f"Groq call unavailable ({type(exc).__name__}); used rule-based fallback.",
                (time.perf_counter() - t0) * 1000.0,
            )

    dict_obs = _summaries_to_obs(summaries, task)
    act = triage_baseline(dict_obs, summaries) if task == "triage" else baseline_agent(dict_obs, summaries)
    return act, None, "Causal threshold heuristic", "", (time.perf_counter() - t0) * 1000.0


def _advance_one_step(manual_action: Any, manual_triage: Any) -> bool:
    """Advance episode by one step (caller must hold ``_state_lock``). Returns ``done``."""
    global _step_count, _total_reward, _last_reward, _last_action, _last_probs
    global _last_latency_ms, _last_reason, _last_notice, _last_obs, _last_summary

    assert _env is not None and _last_obs is not None
    task = _current_task
    mode = _current_mode
    action, probs, note, notice, lat_ms = _select_step_action(
        _env, _last_obs, task, mode, manual_action, manual_triage
    )
    core = _core_env(_env)

    if isinstance(_env, MediGuardGymEnv):
        obs_next, reward, terminated, _truncated, _info = _env.step(action)
        done = bool(terminated)
    else:
        obs_next, reward, done, _info = _env.step(action)

    _step_count += 1
    _total_reward += float(reward)
    _last_reward = float(reward)
    _last_action = action
    _last_probs = probs
    _last_latency_ms = lat_ms
    _last_reason = note
    _last_notice = notice
    _last_obs = obs_next
    _last_summary = core.get_feature_summary()
    _recent_actions.append(action)
    if len(_recent_actions) > 3:
        del _recent_actions[:-3]

    patients = _record_series_point(_last_summary, task, _step_count, action, float(reward), lat_ms)
    if task == "triage":
        lead = max(patients, key=lambda p: p["baseline_delta"])
        ev_context = f"{lead['id']} {lead['key_shift']}"
        act_str = ",".join(ACTION_LABELS[int(a)] for a in action)
    else:
        p0 = patients[0]
        ev_context = f"{p0['activity_name']} · {p0['key_shift']}"
        act_str = ACTION_LABELS[int(action)]

    _events.insert(
        0,
        {
            "step": _step_count,
            "action": action,
            "reward": round(float(reward), 4),
            "latency_ms": round(lat_ms, 2),
            "context": ev_context,
            "note": note,
        },
    )
    if len(_events) > EPISODE_LENGTH:
        del _events[EPISODE_LENGTH:]

    _episode_log.append(f"[{_step_count:02d}] {mode} | {act_str} | r={float(reward):.3f} | {lat_ms:.1f}ms | {note}")
    if len(_episode_log) > 200:
        del _episode_log[:-200]
    return bool(done)


# ------------------------------------------------------------------ #
# Backward-compatible Python callbacks imported by tests/            #
# ------------------------------------------------------------------ #


def demo_reset(task: str, seed: float, agent_mode: str, randomize: Optional[bool] = None):
    mode = _canonical_mode(agent_mode)
    seed_i = int(seed if seed is not None else DEFAULT_SEED)
    use_rand = (seed_i != DEFAULT_SEED) if randomize is None else bool(randomize)
    with _state_lock:
        _reset_episode(task, seed_i, mode, use_rand)
        snap = _build_ui_snapshot()
        log_txt = "\n".join(_episode_log)
    return (f"READY {task} seed={seed_i} agent={mode}", snap, task, 0, None, None, log_txt)


def demo_step(action_radio: str, triage_txt: str, agent_mode: str):
    with _state_lock:
        if _env is None or _last_obs is None:
            return ("Reset the environment first.", None, _current_task, 0, None, None, "")
        done = _advance_one_step(action_radio, triage_txt)
        snap = _build_ui_snapshot()
        log_txt = "\n".join(_episode_log)
        if done and snap["metrics"] is not None:
            status = f"COMPLETE score={float(snap['metrics']['score']):.4f} mean_r={snap['mean_reward']:.3f}"
        else:
            status = f"Step {_step_count}/{EPISODE_LENGTH} r={_last_reward:.3f} mean_r={snap['mean_reward']:.3f}"
    return (status, snap, snap["task"], snap["step"], snap["last_reward"], snap["metrics"], log_txt)


# ------------------------------------------------------------------ #
# FastAPI app: console static assets + UI JSON API + OpenEnv REST    #
# ------------------------------------------------------------------ #

app = FastAPI(title="MediGuard-AI")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.middleware("http")
async def _no_store_ui_assets(request: Request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/")
async def serve_console():
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html")


@app.get("/health")
async def api_health():
    return JSONResponse(
        {
            "status": "ok",
            "task": _current_task,
            "groq_key_present": _has_groq_key(),
            "rl_checkpoints_present": bool(_available_rl_tasks()),
            "hf_model_repo": os.getenv("MEDIGUARD_HF_MODEL_REPO", "") or None,
        }
    )


@app.post("/reset")
async def api_reset(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}

    task = str(body.get("task", "suppression"))
    seed = int(body.get("seed", DEFAULT_SEED))
    randomize = bool(body.get("randomize", False))
    if task not in TASKS:
        return JSONResponse({"error": f"unknown task: {task}"}, status_code=400)

    with _state_lock:
        _reset_episode(task, seed, "REST", randomize)
        obs = _last_obs

    return JSONResponse({"observation": obs, "info": {"task": task, "seed": seed}})


@app.post("/step")
async def api_step(request: Request):
    global _step_count, _total_reward, _last_reward, _last_action, _last_obs, _last_summary
    try:
        body = await request.json()
    except Exception:
        body = {}

    with _state_lock:
        if _env is None:
            return JSONResponse({"error": "call /reset first"}, status_code=400)
        core = _core_env(_env)
        task = _current_task
        try:
            action = _parse_action(body.get("action", 1), task)
        except Exception:
            action = [1, 1, 1, 1] if task == "triage" else 1
        obs_next, reward, done, info = core.step(action)
        _step_count += 1
        _total_reward += float(reward)
        _last_reward = float(reward)
        _last_action = action
        _last_obs = obs_next
        _last_summary = core.get_feature_summary()
        _record_series_point(_last_summary, task, _step_count, action, float(reward), None)

    return JSONResponse({"observation": obs_next, "reward": reward, "done": done, "info": info})


@app.get("/state")
async def api_state():
    with _state_lock:
        if _env is None:
            return JSONResponse({"error": "call /reset first"}, status_code=400)
        return JSONResponse(_core_env(_env).state())


@app.get("/score")
async def api_score():
    with _state_lock:
        if _env is None:
            return JSONResponse({"error": "call /reset first"}, status_code=400)
        task = _current_task
        metrics = _core_env(_env).get_task_metrics()
    scores = {t: (float(metrics["score"]) if t == task else None) for t in TASKS}
    return JSONResponse({"scores": scores, "task": task, "metrics": metrics})


@app.get("/api/ui/status")
async def ui_status():
    with _state_lock:
        if _env is None:
            return JSONResponse({"initialized": False, "capabilities": _capabilities()})
        snap = _build_ui_snapshot()
        snap["initialized"] = True
        return JSONResponse(snap)


@app.post("/api/ui/reset")
async def ui_reset(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}

    task = str(body.get("task", "deterioration"))
    if task not in TASKS:
        return JSONResponse({"error": f"unknown task: {task}"}, status_code=400)
    try:
        seed = int(body.get("seed", 30000))
    except (TypeError, ValueError):
        seed = 30000
    mode = _canonical_mode(str(body.get("agent_mode", MODE_RL)))
    randomize = bool(body.get("randomize", True))

    with _state_lock:
        _reset_episode(task, seed, mode, randomize)
        return JSONResponse(_build_ui_snapshot())


@app.post("/api/ui/step")
async def ui_step(request: Request):
    global _last_notice
    try:
        body = await request.json()
    except Exception:
        body = {}

    try:
        req_steps = max(1, min(EPISODE_LENGTH, int(body.get("steps", 1))))
    except (TypeError, ValueError):
        req_steps = 1

    manual_action = body.get("manual_action", "VERIFY")
    manual_triage = body.get("manual_triage", [0, 0, 1, 0])

    with _state_lock:
        if _env is None or _last_obs is None:
            return JSONResponse({"error": "call /api/ui/reset first"}, status_code=400)
        if _step_count >= EPISODE_LENGTH:
            return JSONResponse(_build_ui_snapshot())
        if _current_mode == MODE_LLM and req_steps > 1:
            req_steps = 1
        for _ in range(req_steps):
            if _advance_one_step(manual_action, manual_triage):
                break
        return JSONResponse(_build_ui_snapshot())


@app.post("/api/ui/run")
async def ui_run(request: Request):
    global _last_notice
    try:
        body = await request.json()
    except Exception:
        body = {}

    manual_action = body.get("manual_action", "VERIFY")
    manual_triage = body.get("manual_triage", [0, 0, 1, 0])

    with _state_lock:
        if _env is None or _last_obs is None:
            return JSONResponse({"error": "call /api/ui/reset first"}, status_code=400)
        if _current_mode == MODE_LLM:
            _last_notice = "Run Full is disabled for Groq LLM to protect free-tier quota. Use Step +1 or eval.py."
            return JSONResponse(_build_ui_snapshot())
        if _current_mode == MODE_MANUAL:
            _last_notice = "Run Full is disabled in Manual mode. Select actions step-by-step below."
            return JSONResponse(_build_ui_snapshot())
        while _step_count < EPISODE_LENGTH:
            if _advance_one_step(manual_action, manual_triage):
                break
        return JSONResponse(_build_ui_snapshot())


def main() -> None:
    port = int(os.getenv("PORT", 7860))
    host = (
        "0.0.0.0"
        if (os.getenv("SPACE_ID") or os.getenv("HF_SPACE_ID") or os.getenv("SYSTEM_SPACES"))
        else "127.0.0.1"
    )
    print(f"[STARTUP] MediGuard-AI starting on {host}:{port}", flush=True)
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
